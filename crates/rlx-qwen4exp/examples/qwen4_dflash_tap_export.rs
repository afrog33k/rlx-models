// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, version 3.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program. If not, see <https://www.gnu.org/licenses/>.

//! Opt-in offline hidden-state tap and target weight exporter for `qwen4exp` / DFlash2.

use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use rlx_qwen4exp::attention::KvQuantMode;
use rlx_qwen4exp::tap_export::{
    Qwen4TapExporter, TapDtype, TapExportOptions, export_target_embed_and_head,
};
use rlx_qwen4exp::{ChatTurn, Qwen4Tokenizer, ReasoningEffort};
use rlx_runtime::Device;
use serde::Deserialize;
use serde_json::json;

#[derive(Debug, Deserialize)]
struct InputMessage {
    role: String,
    content: String,
}

#[derive(Debug, Deserialize)]
struct InputRecord {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    tokens: Option<Vec<u32>>,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    messages: Option<Vec<InputMessage>>,
}

struct CliArgs {
    weights: PathBuf,
    ple_table: Option<PathBuf>,
    ple_ram: bool,
    host_embed: bool,
    device: Device,
    cap: usize,
    prefill_chunk: usize,
    tokenizer_dir: Option<PathBuf>,
    tap_layers: Vec<usize>,
    tap_shift: usize,
    dtype: TapDtype,
    export_weights: Option<PathBuf>,
    input: Option<PathBuf>,
    out_dir: Option<PathBuf>,
}

fn print_help() {
    eprintln!(
        "qwen4_dflash_tap_export — export target embed/head weights and layer taps for DFlash2

Usage:
  qwen4_dflash_tap_export --weights PATH [OPTIONS]

Options:
  --weights PATH          Path to Qwen4Exp GGUF (or shard 1 of split GGUF)
  --ple-table PATH        Explicit n-gram table GGUF shard
  --ple-ram               Keep per_layer_token_embd.weight in host RAM
  --host-embed            Keep token_embd.weight in host RAM
  --device cpu|rocm|...   Execution device (default: cpu)
  --cap N                 Sequence/KV capacity override (default: 0 = auto)
  --prefill-chunk N       Prefill tokens per step (default: 64)
  --tokenizer-dir DIR     Tokenizer directory or tokenizer.json path
  --tap-layers LIST       Target layer IDs (default: 19,23,27,31,35)
  --tap-shift N           Shift added to target layers for capture (default: 1)
  --dtype bf16|f32        Output floating-point dtype (default: bf16)
  --export-weights PATH   Export token_embd.weight + output.weight to safetensors
  --input JSONL           Input JSONL with id + tokens|text|messages
  --out-dir DIR           Output directory for <id>.safetensors + manifest.jsonl
"
    );
}

fn parse_tap_layers(raw: &str) -> Result<Vec<usize>> {
    let mut out = Vec::new();
    for part in raw.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        out.push(
            trimmed
                .parse::<usize>()
                .with_context(|| format!("invalid layer id `{trimmed}` in --tap-layers"))?,
        );
    }
    if out.is_empty() {
        bail!("--tap-layers must contain at least one layer id");
    }
    Ok(out)
}

fn parse_args(args: &[String]) -> Result<CliArgs> {
    let mut weights: Option<PathBuf> = None;
    let mut ple_table: Option<PathBuf> = None;
    let mut ple_ram = false;
    let mut host_embed = false;
    let mut device = Device::Cpu;
    let mut cap = 0usize;
    let mut prefill_chunk = 64usize;
    let mut tokenizer_dir: Option<PathBuf> = None;
    let mut tap_layers = vec![19usize, 23, 27, 31, 35];
    let mut tap_shift = 1usize;
    let mut dtype = TapDtype::Bf16;
    let mut export_weights: Option<PathBuf> = None;
    let mut input: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--help" | "-h" => {
                print_help();
                std::process::exit(0);
            }
            "--weights" => {
                i += 1;
                weights = Some(PathBuf::from(
                    args.get(i).context("--weights requires PATH")?,
                ));
            }
            "--ple-table" => {
                i += 1;
                ple_table = Some(PathBuf::from(
                    args.get(i).context("--ple-table requires PATH")?,
                ));
            }
            "--ple-ram" => ple_ram = true,
            "--host-embed" => host_embed = true,
            "--device" => {
                i += 1;
                let d = args.get(i).context("--device requires a value")?;
                device = Device::from_str(d).map_err(|e| anyhow::anyhow!("{e}"))?;
            }
            "--cap" => {
                i += 1;
                cap = args
                    .get(i)
                    .context("--cap requires a value")?
                    .parse()
                    .context("--cap")?;
            }
            "--prefill-chunk" => {
                i += 1;
                prefill_chunk = args
                    .get(i)
                    .context("--prefill-chunk requires a value")?
                    .parse()
                    .context("--prefill-chunk")?;
                if prefill_chunk == 0 {
                    bail!("--prefill-chunk must be >= 1");
                }
            }
            "--tokenizer-dir" => {
                i += 1;
                tokenizer_dir = Some(PathBuf::from(
                    args.get(i).context("--tokenizer-dir requires DIR")?,
                ));
            }
            "--tap-layers" => {
                i += 1;
                tap_layers = parse_tap_layers(args.get(i).context("--tap-layers requires LIST")?)?;
            }
            "--tap-shift" => {
                i += 1;
                tap_shift = args
                    .get(i)
                    .context("--tap-shift requires a value")?
                    .parse()
                    .context("--tap-shift")?;
            }
            "--dtype" => {
                i += 1;
                dtype = args
                    .get(i)
                    .context("--dtype requires bf16|f32")?
                    .parse()
                    .context("--dtype")?;
            }
            "--export-weights" => {
                i += 1;
                export_weights = Some(PathBuf::from(
                    args.get(i).context("--export-weights requires PATH")?,
                ));
            }
            "--input" => {
                i += 1;
                input = Some(PathBuf::from(
                    args.get(i).context("--input requires JSONL")?,
                ));
            }
            "--out-dir" => {
                i += 1;
                out_dir = Some(PathBuf::from(
                    args.get(i).context("--out-dir requires DIR")?,
                ));
            }
            other => bail!("unknown arg `{other}` (see --help)"),
        }
        i += 1;
    }

    let weights = weights.context("--weights PATH is required")?;
    if export_weights.is_none() && input.is_none() {
        bail!("pass --export-weights PATH and/or --input JSONL --out-dir DIR");
    }
    if input.is_some() && out_dir.is_none() {
        bail!("--out-dir DIR is required when --input JSONL is passed");
    }

    Ok(CliArgs {
        weights,
        ple_table,
        ple_ram,
        host_embed,
        device,
        cap,
        prefill_chunk,
        tokenizer_dir,
        tap_layers,
        tap_shift,
        dtype,
        export_weights,
        input,
        out_dir,
    })
}

fn open_tokenizer(weights: &Path, tokenizer_dir: Option<&Path>) -> Qwen4Tokenizer {
    let tok = Qwen4Tokenizer::open(weights);
    if let Some(dir) = tokenizer_dir {
        let candidate = if dir.is_dir() {
            dir.join("tokenizer.json")
        } else {
            dir.to_path_buf()
        };
        tok.with_tokenizer_json(candidate)
    } else {
        tok
    }
}

fn validate_sample_id(id: &str) -> Result<()> {
    if id.is_empty()
        || id == "."
        || id == ".."
        || id.contains('/')
        || id.contains('\\')
        || id.contains("..")
    {
        bail!("invalid sample id `{id}`");
    }
    Ok(())
}

fn resolve_tokens(rec: &InputRecord, tok: &Qwen4Tokenizer) -> Result<Vec<u32>> {
    if let Some(ref ids) = rec.tokens {
        return Ok(ids.clone());
    }
    if let Some(ref msgs) = rec.messages {
        let turns: Vec<ChatTurn<'_>> = msgs
            .iter()
            .map(|m| ChatTurn {
                role: m.role.as_str(),
                content: m.content.as_str(),
            })
            .collect();
        return tok.encode_chat(&turns, ReasoningEffort::High, true);
    }
    if let Some(ref text) = rec.text {
        return tok.encode(text);
    }
    bail!("JSONL record must provide `tokens`, `messages`, or `text`")
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        print_help();
        std::process::exit(2);
    }
    let cli = parse_args(&args)?;

    if let Some(ref weights_out) = cli.export_weights {
        let t0 = Instant::now();
        eprintln!(
            "[qwen4_dflash_tap_export] exporting target embed+head ({}) to {}",
            cli.dtype.as_str(),
            weights_out.display()
        );
        export_target_embed_and_head(&cli.weights, weights_out, cli.dtype)?;
        eprintln!(
            "[qwen4_dflash_tap_export] exported target weights in {:.2}s",
            t0.elapsed().as_secs_f64()
        );
    }

    let (Some(input_path), Some(out_dir)) = (cli.input.as_ref(), cli.out_dir.as_ref()) else {
        return Ok(());
    };

    fs::create_dir_all(out_dir)
        .with_context(|| format!("creating output dir {}", out_dir.display()))?;

    let opts = TapExportOptions {
        device: cli.device,
        cap: cli.cap,
        prefill_chunk: cli.prefill_chunk,
        packed: true,
        ple_table: cli.ple_table.clone(),
        ple_ram_resident: cli.ple_ram,
        host_embed: cli.host_embed,
        tap_layers: cli.tap_layers.clone(),
        tap_shift: cli.tap_shift,
        dtype: cli.dtype,
        kv_quant: KvQuantMode::F32,
    };
    let t_open = Instant::now();
    let mut exporter = Qwen4TapExporter::open(&cli.weights, opts)?;
    eprintln!(
        "[qwen4_dflash_tap_export] compiled tap graph in {:.2}s (cap={}, chunk={}, target_layers={:?}, capture_layers={:?}, tap_shift={})",
        t_open.elapsed().as_secs_f64(),
        exporter.capacity(),
        cli.prefill_chunk,
        exporter.target_layers(),
        exporter.capture_layers(),
        exporter.tap_shift()
    );

    let tokenizer = open_tokenizer(&cli.weights, cli.tokenizer_dir.as_deref());
    let infile = File::open(input_path)
        .with_context(|| format!("opening input JSONL {}", input_path.display()))?;
    let reader = BufReader::new(infile);

    let manifest_path = out_dir.join("manifest.jsonl");
    let mut manifest = BufWriter::new(
        File::create(&manifest_path)
            .with_context(|| format!("creating {}", manifest_path.display()))?,
    );

    let mut count = 0usize;
    for (line_idx, line_res) in reader.lines().enumerate() {
        let line = line_res.with_context(|| format!("reading line {}", line_idx + 1))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let rec: InputRecord = serde_json::from_str(trimmed)
            .with_context(|| format!("parsing JSONL line {}", line_idx + 1))?;
        let id = rec
            .id
            .clone()
            .unwrap_or_else(|| format!("seq_{line_idx:06}"));
        validate_sample_id(&id)?;
        let tokens = resolve_tokens(&rec, &tokenizer)
            .with_context(|| format!("resolving tokens for `{id}`"))?;

        let file_name = format!("{id}.safetensors");
        let out_file = out_dir.join(&file_name);
        let t0 = Instant::now();
        let exported = exporter
            .export_sequence(&tokens, &out_file)
            .with_context(|| format!("exporting `{id}`"))?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
        count += 1;

        let entry = json!({
            "id": id,
            "file": file_name,
            "seq_len": exported.input_ids.len(),
            "hidden_size": exported.hidden_size,
            "dtype": cli.dtype.as_str(),
            "target_layers": exported.target_layers,
            "capture_layers": exported.capture_layers,
            "tap_shift": exported.tap_shift,
            "elapsed_ms": elapsed_ms,
        });
        writeln!(manifest, "{entry}")?;
        eprintln!(
            "[qwen4_dflash_tap_export] wrote {} (seq={}, {:.1} ms)",
            out_file.display(),
            exported.input_ids.len(),
            elapsed_ms
        );
    }
    manifest.flush()?;
    eprintln!(
        "[qwen4_dflash_tap_export] finished {count} sequence(s); manifest={}",
        manifest_path.display()
    );
    Ok(())
}
