// RLX models — OpenAI-compatible multi-model server.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
//
// SPDX-License-Identifier: GPL-3.0-only

//! Load chat LM engines for [`rlx_openai`](crate).

use crate::adapters::{load_tokenizer_or_gguf, resolve_chat_template};
use anyhow::{Context, Result, bail};
use rlx_runtime::Device;
use rlx_serve::Engine;
use rlx_serve::engine::SingleEngine;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::Arc;

/// One `--engine …` block from the CLI.
#[derive(Debug, Clone)]
pub struct EngineSpec {
    pub kind: String,
    pub weights: PathBuf,
    pub tokenizer_dir: Option<PathBuf>,
    pub model_id: String,
    pub device: String,
    pub eos: Vec<u32>,
    pub prompt_cache_mb: usize,
    pub continuous: bool,
    pub fused: bool,
    pub max_batch: usize,
    pub batch_tokens: usize,
    pub kv_bits: u32,
    pub ple_table: Option<PathBuf>,
    pub ple_ram: bool,
    pub host_embed: bool,
    pub single_sequence: bool,
    pub prefill_only: bool,
    pub prefill_chunk: Option<usize>,
    pub dflash: Option<PathBuf>,
    pub dflash_remote: Option<String>,
    pub dflash_rdma_devices: Vec<String>,
    pub dflash_tap_layers: Option<String>,
    pub dflash_taps_from: Option<PathBuf>,
    pub dflash_tap_window: Option<usize>,
    pub short_prefill_max: Option<usize>,
    pub mmproj: Option<PathBuf>,
    pub cap: Option<usize>,
    pub qsa_long_ctx: bool,
    pub tap_export_dir: Option<PathBuf>,
}

impl EngineSpec {
    pub fn new(kind: impl Into<String>) -> Self {
        let kind = kind.into();
        let model_id = kind.clone();
        Self {
            kind,
            weights: PathBuf::new(),
            tokenizer_dir: None,
            model_id,
            device: "cpu".into(),
            eos: Vec::new(),
            prompt_cache_mb: 0,
            continuous: false,
            fused: false,
            max_batch: 8,
            batch_tokens: 2048,
            kv_bits: 0,
            ple_table: None,
            ple_ram: false,
            host_embed: false,
            single_sequence: false,
            prefill_only: false,
            prefill_chunk: None,
            dflash: None,
            dflash_remote: None,
            dflash_rdma_devices: Vec::new(),
            dflash_tap_layers: None,
            dflash_taps_from: None,
            dflash_tap_window: None,
            short_prefill_max: None,
            mmproj: None,
            cap: None,
            qsa_long_ctx: false,
            tap_export_dir: None,
        }
    }

    fn tok_path(&self) -> PathBuf {
        let p = self
            .tokenizer_dir
            .clone()
            .unwrap_or_else(|| self.weights.join("tokenizer.json"));
        if p.is_dir() {
            p.join("tokenizer.json")
        } else {
            p
        }
    }

    /// `--eos`, else the checkpoint's own `eos_token_id`s from
    /// `config.json` and `generation_config.json` (number or list). Without
    /// this an HF directory served with no `--eos` never stopped early: the
    /// stop list was empty, so replies ran to `--max-tokens` and on into
    /// invented turns.
    fn eos_ids(&self) -> Vec<u32> {
        if !self.eos.is_empty() {
            return self.eos.clone();
        }
        let dir = if self.weights.is_dir() {
            self.weights.clone()
        } else {
            self.weights
                .parent()
                .map(Path::to_path_buf)
                .unwrap_or_default()
        };
        let mut ids = Vec::new();
        for f in ["config.json", "generation_config.json"] {
            let Some(v) = std::fs::read_to_string(dir.join(f))
                .ok()
                .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
            else {
                continue;
            };
            let e = &v["eos_token_id"];
            let found = e.as_u64().into_iter().chain(
                e.as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(serde_json::Value::as_u64),
            );
            for id in found {
                if !ids.contains(&(id as u32)) {
                    ids.push(id as u32);
                }
            }
        }
        ids
    }

    fn template_dir(&self) -> PathBuf {
        self.tokenizer_dir
            .clone()
            .unwrap_or_else(|| self.weights.clone())
    }
}

/// Human-readable list of `--engine` kinds compiled into this binary.
pub fn enabled_engine_kinds() -> Vec<&'static str> {
    let mut v = vec!["qwen3"];
    if cfg!(feature = "laguna") {
        v.push("laguna");
    }
    if cfg!(feature = "qwen35") {
        v.push("qwen35");
    }
    if cfg!(feature = "gemma") {
        v.push("gemma");
    }
    if cfg!(feature = "llama32") {
        v.push("llama32");
    }
    if cfg!(feature = "lfm") {
        v.push("lfm");
    }
    if cfg!(feature = "kimi-k3") {
        v.push("kimi-k3");
    }
    if cfg!(feature = "inkling2") {
        v.push("inkling2");
    }
    if cfg!(feature = "qwen4exp") {
        v.push("qwen4exp");
    }
    v
}

pub fn load_engine(spec: &EngineSpec) -> Result<Arc<dyn Engine>> {
    load_engine_with_rdma(spec, &crate::rdma::RdmaConfig::default())
}

pub fn load_engine_with_rdma(
    spec: &EngineSpec,
    rdma_cfg: &crate::rdma::RdmaConfig,
) -> Result<Arc<dyn Engine>> {
    if spec.weights.as_os_str().is_empty() {
        bail!("--engine {} requires --weights PATH", spec.kind);
    }
    match spec.kind.as_str() {
        "qwen3" => load_qwen3(spec),
        "laguna" => load_laguna(spec),
        "qwen35" => load_qwen35(spec),
        "gemma" => load_gemma(spec),
        "llama32" => load_llama32(spec),
        "lfm" => load_lfm(spec),
        "kimi-k3" => load_kimi_k3(spec),
        "inkling2" => load_inkling2(spec),
        "qwen4exp" => load_qwen4exp(spec, rdma_cfg),
        other => bail!(
            "unknown --engine {other:?}; enabled in this build: {}",
            enabled_engine_kinds().join(", ")
        ),
    }
}

fn parse_device(s: &str) -> Result<Device> {
    Device::from_str(s).map_err(|e| anyhow::anyhow!("{e}"))
}

/// The chat template of a Hugging Face checkpoint directory:
/// `tokenizer_config.json`'s `chat_template`, else `chat_template.jinja`,
/// with its BOS/EOS strings. `auto_chat_template` reads GGUF metadata only,
/// so without this every safetensors directory fell back to plain roles and
/// instruct models answered by echoing the prompt.
fn hf_chat_template(dir: &Path) -> Option<rlx_text::ChatTemplate> {
    let dir = if dir.is_dir() { dir } else { dir.parent()? };
    let cfg: serde_json::Value = std::fs::read_to_string(dir.join("tokenizer_config.json"))
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default();
    let source = cfg["chat_template"]
        .as_str()
        .map(String::from)
        .or_else(|| std::fs::read_to_string(dir.join("chat_template.jinja")).ok())?;
    // Special tokens are strings or `{"content": …}` objects.
    let token = |k: &str| {
        let v = &cfg[k];
        v.as_str()
            .or_else(|| v["content"].as_str())
            .map(String::from)
    };
    let t = rlx_text::ChatTemplate::from_source(source).ok()?;
    eprintln!("[rlx-openai] chat template from {dir:?}");
    Some(t.with_tokens(token("bos_token"), token("eos_token")))
}

fn load_tokenizer_and_template(
    spec: &EngineSpec,
) -> Result<(rlx_text::TokenizerHandle, Option<rlx_text::ChatTemplate>)> {
    let tok_path = spec.tok_path();
    let template_dir = spec.template_dir();
    let tokenizer =
        load_tokenizer_or_gguf(&spec.weights, spec.tokenizer_dir.as_deref(), &tok_path)?;
    let chat_template = resolve_chat_template(&spec.weights, &template_dir, hf_chat_template);
    if chat_template.is_none() {
        eprintln!("[rlx-openai] no chat template under {template_dir:?}; plain roles");
    }
    Ok((tokenizer, chat_template))
}

fn single_lm(
    runner: Box<dyn rlx_runtime::LmRunner>,
    spec: &EngineSpec,
    eos_ids: Vec<u32>,
    tokenizer: rlx_text::TokenizerHandle,
    chat_template: Option<rlx_text::ChatTemplate>,
) -> Arc<dyn Engine> {
    let mut engine = SingleEngine::new(
        runner,
        tokenizer,
        chat_template,
        eos_ids,
        spec.model_id.clone(),
    );
    if spec.prompt_cache_mb > 0 {
        engine = engine.with_prompt_cache(spec.prompt_cache_mb << 20);
        eprintln!(
            "[rlx-openai] {}: prompt cache {} MiB",
            spec.model_id, spec.prompt_cache_mb
        );
    }
    Arc::new(engine)
}

fn reject_qwen4_only_flags(spec: &EngineSpec) -> Result<()> {
    if spec.ple_table.is_some() {
        bail!("--ple-table is only supported for --engine qwen4exp");
    }
    if spec.ple_ram {
        bail!("--ple-ram is only supported for --engine qwen4exp");
    }
    if spec.host_embed {
        bail!("--host-embed is only supported for --engine qwen4exp");
    }
    if spec.single_sequence {
        bail!("--single-sequence is only supported for --engine qwen4exp");
    }
    if spec.prefill_only {
        bail!("--prefill-only is only supported for --engine qwen4exp");
    }
    if spec.dflash.is_some() {
        bail!("--dflash is only supported for --engine qwen4exp");
    }
    if spec.dflash_remote.is_some() {
        bail!("--dflash-remote is only supported for --engine qwen4exp");
    }
    if !spec.dflash_rdma_devices.is_empty() {
        bail!("--dflash-rdma-device is only supported for --engine qwen4exp");
    }
    if spec.dflash_tap_layers.is_some() {
        bail!("--dflash-tap-layers is only supported for --engine qwen4exp");
    }
    if spec.dflash_taps_from.is_some() {
        bail!("--dflash-taps-from is only supported for --engine qwen4exp");
    }
    if spec.dflash_tap_window.is_some() {
        bail!("--dflash-tap-window is only supported for --engine qwen4exp");
    }
    if spec.short_prefill_max.is_some() {
        bail!("--short-prefill-max is only supported for --engine qwen4exp");
    }
    if spec.mmproj.is_some() {
        bail!("--mmproj is only supported for --engine qwen4exp");
    }
    if spec.cap.is_some() {
        bail!("--cap is only supported for --engine qwen4exp");
    }
    if spec.qsa_long_ctx {
        bail!("--qsa-long-ctx is only supported for --engine qwen4exp");
    }
    if spec.tap_export_dir.is_some() {
        bail!("--tap-export-dir is only supported for --engine qwen4exp --dflash");
    }
    Ok(())
}

fn load_qwen3(spec: &EngineSpec) -> Result<Arc<dyn Engine>> {
    use rlx_qwen3::Qwen3Runner;
    use rlx_runtime::quantized_kv::KvQuant;
    use rlx_serve::{BatchedEngine, FusedBatchRunner, RunnerBatchRunner};

    reject_qwen4_only_flags(spec)?;
    let device = parse_device(&spec.device)?;
    eprintln!(
        "[rlx-openai] loading qwen3 {} on {device:?} as {}",
        spec.weights.display(),
        spec.model_id
    );
    let runner = Qwen3Runner::builder()
        .weights(spec.weights.clone())
        .device(device)
        .build()
        .context("building Qwen3Runner")?;
    let (tokenizer, chat_template) = load_tokenizer_and_template(spec)?;
    let eos_ids = spec.eos_ids();

    if spec.continuous && spec.fused {
        let generator = runner
            .into_generator()
            .context("--fused requires F32 weights (not packed/quantized)")?;
        let kv_quant = match spec.kv_bits {
            0 => None,
            16 => Some(KvQuant::F16),
            8 => Some(KvQuant::Q8_0),
            5 => Some(KvQuant::Q5_0),
            4 => Some(KvQuant::Q4_0),
            other => bail!("--kv-bits must be one of 0,4,5,8,16 (got {other})"),
        };
        eprintln!(
            "[rlx-openai] {}: continuous+fused max_batch={} batch_tokens={} kv_bits={}",
            spec.model_id, spec.max_batch, spec.batch_tokens, spec.kv_bits
        );
        return Ok(Arc::new(BatchedEngine::new(
            Box::new(FusedBatchRunner::with_kv_quant(generator, kv_quant)),
            tokenizer,
            chat_template,
            eos_ids,
            spec.model_id.clone(),
            spec.batch_tokens,
            spec.max_batch,
        )));
    }
    if spec.continuous {
        let br = RunnerBatchRunner::new(Box::new(runner)).context("RunnerBatchRunner")?;
        eprintln!(
            "[rlx-openai] {}: continuous batching max_batch={} batch_tokens={}",
            spec.model_id, spec.max_batch, spec.batch_tokens
        );
        return Ok(Arc::new(BatchedEngine::new(
            Box::new(br),
            tokenizer,
            chat_template,
            eos_ids,
            spec.model_id.clone(),
            spec.batch_tokens,
            spec.max_batch,
        )));
    }
    Ok(single_lm(
        Box::new(runner),
        spec,
        eos_ids,
        tokenizer,
        chat_template,
    ))
}

fn load_laguna(spec: &EngineSpec) -> Result<Arc<dyn Engine>> {
    #[cfg(not(feature = "laguna"))]
    {
        let _ = spec;
        bail!("rebuild with --features laguna for --engine laguna");
    }
    #[cfg(feature = "laguna")]
    {
        use rlx_laguna::{
            DeviceMatmul, LagunaChat, LagunaEngine, LagunaPackedRunner, parse_device,
        };

        reject_qwen4_only_flags(spec)?;
        let tok_dir = spec
            .tokenizer_dir
            .clone()
            .ok_or_else(|| anyhow::anyhow!("--engine laguna requires --tokenizer-dir DIR"))?;
        eprintln!(
            "[rlx-openai] loading laguna {} as {} (device={})",
            spec.weights.display(),
            spec.model_id,
            spec.device
        );
        let runner = LagunaPackedRunner::from_gguf_packed(&spec.weights)?;
        let chat = LagunaChat::from_dir(&tok_dir)?;
        let accel = match parse_device(&spec.device)? {
            Some(d) => Some(DeviceMatmul::try_new(d)?),
            None => None,
        };
        Ok(Arc::new(LagunaEngine::new(
            runner,
            chat,
            accel,
            spec.model_id.clone(),
        )))
    }
}

fn load_qwen35(spec: &EngineSpec) -> Result<Arc<dyn Engine>> {
    #[cfg(not(feature = "qwen35"))]
    {
        let _ = spec;
        bail!("rebuild with --features qwen35 for --engine qwen35");
    }
    #[cfg(feature = "qwen35")]
    {
        reject_qwen4_only_flags(spec)?;
        let device = parse_device(&spec.device)?;
        eprintln!(
            "[rlx-openai] loading qwen35 {} on {device:?} as {}",
            spec.weights.display(),
            spec.model_id
        );
        let runner = rlx_qwen35::Qwen35Runner::builder()
            .weights(spec.weights.clone())
            .device(device)
            .build()
            .context("building Qwen35Runner")?;
        let (tokenizer, chat_template) = load_tokenizer_and_template(spec)?;
        let eos_ids = spec.eos_ids();
        Ok(single_lm(
            Box::new(runner),
            spec,
            eos_ids,
            tokenizer,
            chat_template,
        ))
    }
}

fn load_gemma(spec: &EngineSpec) -> Result<Arc<dyn Engine>> {
    #[cfg(not(feature = "gemma"))]
    {
        let _ = spec;
        bail!("rebuild with --features gemma for --engine gemma");
    }
    #[cfg(feature = "gemma")]
    {
        reject_qwen4_only_flags(spec)?;
        let device = parse_device(&spec.device)?;
        eprintln!(
            "[rlx-openai] loading gemma {} on {device:?} as {}",
            spec.weights.display(),
            spec.model_id
        );
        let runner = rlx_gemma::GemmaRunner::builder()
            .weights(spec.weights.clone())
            .device(device)
            .build()
            .context("building GemmaRunner")?;
        let (tokenizer, chat_template) = load_tokenizer_and_template(spec)?;
        let eos_ids = spec.eos_ids();
        Ok(single_lm(
            Box::new(runner),
            spec,
            eos_ids,
            tokenizer,
            chat_template,
        ))
    }
}

fn load_llama32(spec: &EngineSpec) -> Result<Arc<dyn Engine>> {
    #[cfg(not(feature = "llama32"))]
    {
        let _ = spec;
        bail!("rebuild with --features llama32 for --engine llama32");
    }
    #[cfg(feature = "llama32")]
    {
        reject_qwen4_only_flags(spec)?;
        let device = parse_device(&spec.device)?;
        eprintln!(
            "[rlx-openai] loading llama32 {} on {device:?} as {}",
            spec.weights.display(),
            spec.model_id
        );
        let runner = rlx_llama32::Llama32Runner::builder()
            .weights(spec.weights.clone())
            .device(device)
            .build()
            .context("building Llama32Runner")?;
        let (tokenizer, chat_template) = load_tokenizer_and_template(spec)?;
        let eos_ids = spec.eos_ids();
        Ok(single_lm(
            Box::new(runner),
            spec,
            eos_ids,
            tokenizer,
            chat_template,
        ))
    }
}

fn load_lfm(spec: &EngineSpec) -> Result<Arc<dyn Engine>> {
    #[cfg(not(feature = "lfm"))]
    {
        let _ = spec;
        bail!("rebuild with --features lfm for --engine lfm");
    }
    #[cfg(feature = "lfm")]
    {
        reject_qwen4_only_flags(spec)?;
        let device = parse_device(&spec.device)?;
        eprintln!(
            "[rlx-openai] loading lfm {} on {device:?} as {}",
            spec.weights.display(),
            spec.model_id
        );
        let runner = rlx_lfm::LfmRunner::builder()
            .weights(spec.weights.clone())
            .device(device)
            .build()
            .context("building LfmRunner")?;
        let (tokenizer, chat_template) = load_tokenizer_and_template(spec)?;
        let eos_ids = spec.eos_ids();
        Ok(single_lm(
            Box::new(runner),
            spec,
            eos_ids,
            tokenizer,
            chat_template,
        ))
    }
}

/// Kimi-K3 / K3.1 from a checkpoint directory (`tiktoken.model` and the
/// bundled chat template are picked up from it); experts are paged from disk.
fn load_kimi_k3(spec: &EngineSpec) -> Result<Arc<dyn Engine>> {
    #[cfg(not(feature = "kimi-k3"))]
    {
        let _ = spec;
        bail!("rebuild with --features kimi-k3 for --engine kimi-k3");
    }
    #[cfg(feature = "kimi-k3")]
    {
        reject_qwen4_only_flags(spec)?;
        let device = parse_device(&spec.device)?;
        eprintln!(
            "[rlx-openai] loading kimi-k3 {} on {device:?} as {}",
            spec.weights.display(),
            spec.model_id
        );
        let runner = rlx_kimi_k3::serve::KimiRunner::open(&spec.weights, device)
            .context("opening KimiRunner")?;
        let (tokenizer, chat_template) = load_tokenizer_and_template(spec)?;
        let eos_ids = spec.eos_ids();
        Ok(single_lm(
            Box::new(runner),
            spec,
            eos_ids,
            tokenizer,
            chat_template,
        ))
    }
}

/// Inkling 2 (`inkling2` / `inkling2_loop`) from a GGUF or HF checkpoint directory.
fn load_inkling2(spec: &EngineSpec) -> Result<Arc<dyn Engine>> {
    #[cfg(not(feature = "inkling2"))]
    {
        let _ = spec;
        bail!("rebuild with --features inkling2 for --engine inkling2");
    }
    #[cfg(feature = "inkling2")]
    {
        use rlx_inkling::inkling2::{Inkling2Options, Inkling2Runner};

        reject_qwen4_only_flags(spec)?;
        if spec.continuous || spec.fused {
            bail!(
                "--engine inkling2 does not support --continuous-batching or --fused \
                 (Inkling2Runner has no session export/restore)"
            );
        }
        let device = parse_device(&spec.device)?;
        let mut opts = Inkling2Options {
            device,
            ..Default::default()
        };
        if let Some(chunk) = spec.prefill_chunk {
            opts.prefill_chunk = chunk;
        }
        eprintln!(
            "[rlx-openai] loading inkling2 {} on {device:?} (prefill_chunk={}) as {}",
            spec.weights.display(),
            opts.prefill_chunk,
            spec.model_id
        );
        let runner = Inkling2Runner::open(&spec.weights, opts).context("opening Inkling2Runner")?;
        let (tokenizer, mut chat_template) = load_tokenizer_and_template(spec)?;
        if chat_template.is_none() {
            chat_template = crate::adapters::inkling2::fallback_chat_template();
            if chat_template.is_some() {
                eprintln!(
                    "[rlx-openai] {}: using built-in Inkling 2 chat template",
                    spec.model_id
                );
            }
        }
        let mut eos_ids = spec.eos_ids();
        if eos_ids.is_empty() {
            if let Some(id) = runner.model().cfg.eos {
                eos_ids.push(id);
            }
            if let Some(end_msg) = tokenizer.raw().token_to_id("<|end_message|>")
                && !eos_ids.contains(&end_msg)
            {
                eos_ids.push(end_msg);
            }
        }
        Ok(single_lm(
            Box::new(runner),
            spec,
            eos_ids,
            tokenizer,
            chat_template,
        ))
    }
}

/// Resolve whether `qwen4exp` must enable position-ordered long-context QSA
/// (`cap + max_chunk` past `indexer_budget`), preserving dense QSA for small
/// explicit caps such as `--dflash --cap 2040 --prefill-chunk 64`.
fn resolve_qwen4_qsa_long_ctx(
    explicit: bool,
    cap: Option<usize>,
    prefill_chunk: Option<usize>,
    dflash: bool,
    indexer_budget: usize,
    compress_ratio: usize,
) -> bool {
    if explicit {
        return true;
    }
    let Some(c) = cap else {
        return false;
    };
    if dflash {
        c > indexer_budget
    } else {
        let ratio = compress_ratio.max(1);
        let max_chunk = prefill_chunk.unwrap_or(1).max(1);
        (c + max_chunk) / ratio > indexer_budget / ratio
    }
}

#[cfg(feature = "qwen4exp")]
const QWEN4_DEFAULT_DFLASH_TARGET_LAYERS: [usize; 5] = [19, 23, 27, 31, 35];

#[cfg(feature = "qwen4exp")]
fn resolve_qwen4_dflash_tap_layers(
    dflash_tap_layers: Option<&str>,
    dflash_taps_from: Option<&Path>,
    num_hidden_layers: usize,
    tap_shift: usize,
) -> Result<Vec<usize>> {
    let target_layers: Vec<usize> = if let Some(raw) = dflash_tap_layers {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("none") || trimmed.eq_ignore_ascii_case("off") {
            return Ok(Vec::new());
        } else if trimmed.eq_ignore_ascii_case("auto") {
            QWEN4_DEFAULT_DFLASH_TARGET_LAYERS.to_vec()
        } else {
            let mut parsed = Vec::new();
            for part in trimmed.split(',') {
                let p = part.trim();
                if p.is_empty() {
                    continue;
                }
                let idx: usize = p
                    .parse()
                    .with_context(|| format!("invalid layer index {p:?} in --dflash-tap-layers"))?;
                parsed.push(idx);
            }
            if parsed.is_empty() {
                bail!("--dflash-tap-layers produced an empty layer list");
            }
            parsed
        }
    } else if let Some(path) = dflash_taps_from {
        let cfg_path = if path.is_dir() {
            path.join("config.json")
        } else {
            path.to_path_buf()
        };
        let raw = std::fs::read_to_string(&cfg_path)
            .with_context(|| format!("reading --dflash-taps-from config {}", cfg_path.display()))?;
        let val: serde_json::Value = serde_json::from_str(&raw)
            .with_context(|| format!("parsing --dflash-taps-from config {}", cfg_path.display()))?;
        let arr = val
            .get("dflash_config")
            .and_then(|d| d.get("target_layers"))
            .or_else(|| val.get("target_layers"))
            .and_then(serde_json::Value::as_array)
            .with_context(|| {
                format!(
                    "--dflash-taps-from {} missing target_layers array",
                    cfg_path.display()
                )
            })?;
        let mut parsed = Vec::with_capacity(arr.len());
        for entry in arr {
            let l = entry
                .as_u64()
                .with_context(|| format!("non-integer target_layer in {}", cfg_path.display()))?;
            parsed.push(l as usize);
        }
        if parsed.is_empty() {
            bail!("--dflash-taps-from {} has empty target_layers", cfg_path.display());
        }
        parsed
    } else {
        return Ok(Vec::new());
    };

    let capture_layers: Vec<usize> = target_layers.iter().map(|&l| l + tap_shift).collect();
    for &l in &capture_layers {
        if l > num_hidden_layers {
            bail!(
                "qwen4exp: DFlash tap capture layer {l} (tap_shift={tap_shift}) > num_hidden_layers {num_hidden_layers}"
            );
        }
    }
    Ok(capture_layers)
}

#[cfg(feature = "qwen4exp")]
fn parse_qwen4_kv_quant(kv_bits: u32) -> Result<rlx_qwen4exp::attention::KvQuantMode> {
    match kv_bits {
        0 => Ok(rlx_qwen4exp::attention::KvQuantMode::F32),
        8 => Ok(rlx_qwen4exp::attention::KvQuantMode::Int8),
        other => bail!("--kv-bits on --engine qwen4exp supports only 0 or 8 (got {other})"),
    }
}

/// Opens a standalone [`Qwen4ExpRunner`], entering `TpScope` when `tp_group` is supplied.
#[cfg(feature = "qwen4exp")]
pub fn open_qwen4exp_runner(
    spec: &EngineSpec,
    tp_group: Option<&rlx_collectives::tp::TpGroup>,
) -> Result<rlx_qwen4exp::runner::Qwen4ExpRunner> {
    use rlx_qwen4exp::config::Qwen4ExpConfig;
    use rlx_qwen4exp::runner::{Qwen4ExpRunner, RunnerOptions};

    if spec.weights.as_os_str().is_empty() {
        bail!("--engine qwen4exp requires --weights PATH");
    }
    if spec.continuous || spec.fused {
        bail!(
            "--engine qwen4exp does not support --continuous-batching or --fused \
             (Qwen4ExpRunner has no session export/restore)"
        );
    }
    let device = parse_device(&spec.device)?;
    let kv_quant = parse_qwen4_kv_quant(spec.kv_bits)?;
    let mut opts = RunnerOptions::new(device).kv_quant(kv_quant);
    if let Some(ref table) = spec.ple_table {
        opts = opts.ple_table(table);
    }
    if spec.ple_ram {
        opts = opts.ple_ram_resident(true);
    }
    if spec.host_embed || spec.mmproj.is_some() {
        if spec.mmproj.is_some() && !spec.host_embed {
            eprintln!("[rlx-openai] --mmproj enables --host-embed automatically");
        }
        opts = opts.host_embed(true);
    }
    if spec.prefill_only {
        opts = opts.prefill_only(true);
        opts.scan = Some(rlx_qwen4exp::runner::scan_state_for(device));
    } else if spec.single_sequence {
        opts = opts.single_sequence();
    } else {
        opts.scan = Some(rlx_qwen4exp::ScanState::Portable);
    }
    if let Some(chunk) = spec.prefill_chunk {
        opts = opts.prefill_chunk(chunk);
    }
    if let Some(cap) = spec.cap {
        opts.cap = cap;
    }
    let qsa_long_ctx = if spec.qsa_long_ctx {
        true
    } else if spec.cap.is_some() {
        let cfg = Qwen4ExpConfig::from_gguf_path(&spec.weights)
            .with_context(|| format!("qwen4exp: reading metadata from {:?}", spec.weights))?;
        let auto = resolve_qwen4_qsa_long_ctx(
            false,
            spec.cap,
            spec.prefill_chunk,
            spec.dflash.is_some() || spec.dflash_remote.is_some(),
            cfg.indexer_budget,
            cfg.indexer_compress_ratio,
        );
        if auto {
            eprintln!(
                "[rlx-openai] {}: auto-enabling --qsa-long-ctx for cap={} (indexer_budget={})",
                spec.model_id,
                spec.cap.unwrap_or(0),
                cfg.indexer_budget
            );
        }
        auto
    } else {
        false
    };
    opts = opts.qsa_long_ctx(qsa_long_ctx);
    if let Some(m) = spec.short_prefill_max {
        opts = opts.short_prefill_max(m);
    }
    if let Some(w) = spec.dflash_tap_window {
        opts = opts.tap_window(w);
    }
    if spec.dflash_tap_layers.is_some() || spec.dflash_taps_from.is_some() {
        let cfg = Qwen4ExpConfig::from_gguf_path(&spec.weights)
            .with_context(|| format!("qwen4exp: reading metadata from {:?}", spec.weights))?;
        let tap_shift: usize = std::env::var("RLX_DFLASH_TAP_SHIFT")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(1);
        let capture_layers = resolve_qwen4_dflash_tap_layers(
            spec.dflash_tap_layers.as_deref(),
            spec.dflash_taps_from.as_deref(),
            cfg.num_hidden_layers,
            tap_shift,
        )?;
        if !capture_layers.is_empty() {
            eprintln!(
                "[rlx-openai] {}: target-only DFlash2 tap capture layers={capture_layers:?} (tap_shift={tap_shift}, window={})",
                spec.model_id, opts.tap_window
            );
            opts = opts.tap_layers(capture_layers);
        }
    }
    if tp_group.is_some_and(|g| g.rank() > 0) {
        opts = opts.skip_lm_head(true);
    }
    eprintln!(
        "[rlx-openai] loading qwen4exp {} on {device:?} (cap={}, prefill_chunk={}, qsa_long_ctx={}, kv_quant={kv_quant:?}, ple_ram={}, host_embed={}, single_sequence={}, prefill_only={}, tap_layers={:?}, tap_window={}, tp_world={}, skip_lm_head={}) as {}",
        spec.weights.display(),
        opts.cap,
        opts.prefill_chunk,
        opts.qsa_long_ctx,
        opts.ple_ram_resident,
        opts.host_embed,
        spec.single_sequence,
        spec.prefill_only,
        opts.tap_layers,
        opts.tap_window,
        tp_group.map_or(1, |g| g.world()),
        opts.skip_lm_head,
        spec.model_id
    );
    let _tp_scope = tp_group.map(rlx_qwen4exp::TpScope::enter);
    Qwen4ExpRunner::open(&spec.weights, opts).context("opening Qwen4ExpRunner")
}

/// Qwen4Exp (`Qwen3.8-Flash-Next` / `Qwen4-35B-A3B`) from a GGUF file or first split shard.
fn load_qwen4exp(spec: &EngineSpec, rdma_cfg: &crate::rdma::RdmaConfig) -> Result<Arc<dyn Engine>> {
    load_qwen4exp_with_tp(spec, rdma_cfg, None)
}

pub fn load_qwen4exp_with_tp(
    spec: &EngineSpec,
    rdma_cfg: &crate::rdma::RdmaConfig,
    tp: Option<(rlx_collectives::tp::TpGroup, Arc<dyn rlx_driver::Transport>)>,
) -> Result<Arc<dyn Engine>> {
    #[cfg(not(feature = "qwen4exp"))]
    {
        let _ = (spec, rdma_cfg, tp);
        bail!("rebuild with --features qwen4exp for --engine qwen4exp");
    }
    #[cfg(feature = "qwen4exp")]
    {
        use crate::adapters::qwen4exp::{
            Qwen4DflashEngine, Qwen4ExpServeRunner, Qwen4ExpVisionEngine, default_eos_ids_for_cfg,
            fallback_chat_template,
        };
        use rlx_qwen4exp::config::Qwen4ExpConfig;
        use rlx_qwen4exp::dflash::Qwen4DflashRunner;
        use rlx_qwen4exp::runner::RunnerOptions;
        use rlx_qwen4exp::vision::VisionEncoder;

        if tp.is_some()
            && (spec.dflash_remote.is_some() || spec.dflash.is_some() || spec.mmproj.is_some())
        {
            bail!("--tp-world > 1 currently supports text --engine qwen4exp without --dflash/--mmproj");
        }
        if let Some((tp_group, tp_transport)) = tp {
            let (tokenizer, mut chat_template) = load_tokenizer_and_template(spec)?;
            if chat_template.is_none() {
                chat_template = fallback_chat_template();
                if chat_template.is_some() {
                    eprintln!(
                        "[rlx-openai] {}: using built-in Qwen4 chat template",
                        spec.model_id
                    );
                }
            }
            let runner = open_qwen4exp_runner(spec, Some(&tp_group))?;
            let mut eos_ids = spec.eos_ids();
            if eos_ids.is_empty() {
                eos_ids = default_eos_ids_for_cfg(runner.config());
            }
            let engine = SingleEngine::new(
                Box::new(crate::tp::TpQwen4ExpServeRunner::new(
                    runner,
                    tp_transport,
                    tp_group,
                )),
                tokenizer,
                chat_template,
                eos_ids,
                spec.model_id.clone(),
            )
            .with_default_thinking_none(true);
            return Ok(Arc::new(engine));
        }

        if spec.continuous && spec.fused {
            if spec.dflash_remote.is_some() || spec.mmproj.is_some() || spec.prefill_only {
                bail!(
                    "--engine qwen4exp --continuous-batching --fused supports text-only without --dflash-remote/--mmproj/--prefill-only"
                );
            }
            let device = parse_device(&spec.device)?;
            let kv_quant = parse_qwen4_kv_quant(spec.kv_bits)?;
            let mut opts = RunnerOptions::new(device).kv_quant(kv_quant);
            if let Some(ref table) = spec.ple_table {
                opts = opts.ple_table(table);
            }
            if spec.ple_ram {
                opts = opts.ple_ram_resident(true);
            }
            if spec.host_embed {
                opts = opts.host_embed(true);
            }
            if let Some(chunk) = spec.prefill_chunk {
                opts = opts.prefill_chunk(chunk);
            }
            if let Some(cap) = spec.cap {
                opts.cap = cap;
            }
            let max_batch = spec.max_batch.max(1);
            let (tokenizer, mut chat_template) = load_tokenizer_and_template(spec)?;
            if chat_template.is_none() {
                chat_template = fallback_chat_template();
                if chat_template.is_some() {
                    eprintln!(
                        "[rlx-openai] {}: using built-in Qwen4 chat template",
                        spec.model_id
                    );
                }
            }
            if let Some(ref dflash_path) = spec.dflash {
                eprintln!(
                    "[rlx-openai] loading qwen4exp+fused+dflash {} + {} on {device:?} (max_batch={max_batch}, cap={}, prefill_chunk={}, kv_quant={kv_quant:?}, ple_ram={}, host_embed={}) as {}",
                    spec.weights.display(),
                    dflash_path.display(),
                    opts.cap,
                    opts.prefill_chunk,
                    opts.ple_ram_resident,
                    opts.host_embed,
                    spec.model_id
                );
                let runner = rlx_qwen4exp::batched::Qwen4BatchedDflashRunner::open(
                    &spec.weights,
                    dflash_path,
                    opts,
                    max_batch,
                )
                .context("opening Qwen4BatchedDflashRunner")?;
                let mut eos_ids = spec.eos_ids();
                if eos_ids.is_empty() {
                    eos_ids = default_eos_ids_for_cfg(runner.config());
                }
                let engine = crate::adapters::qwen4exp::Qwen4BatchedDflashEngine::new(
                    runner,
                    tokenizer,
                    chat_template,
                    eos_ids,
                    spec.model_id.clone(),
                );
                return Ok(Arc::new(engine));
            }
            eprintln!(
                "[rlx-openai] loading qwen4exp+fused {} on {device:?} (max_batch={max_batch}, cap={}, prefill_chunk={}, kv_quant={kv_quant:?}, ple_ram={}, host_embed={}) as {}",
                spec.weights.display(),
                opts.cap,
                opts.prefill_chunk,
                opts.ple_ram_resident,
                opts.host_embed,
                spec.model_id
            );
            let runner =
                rlx_qwen4exp::batched::Qwen4BatchedRunner::open(&spec.weights, opts, max_batch)
                    .context("opening Qwen4BatchedRunner")?;
            let mut eos_ids = spec.eos_ids();
            if eos_ids.is_empty() {
                eos_ids = default_eos_ids_for_cfg(runner.config());
            }
            let batch_tokens = spec.batch_tokens.max(runner.cap());
            let engine = rlx_serve::BatchedEngine::new(
                Box::new(crate::adapters::qwen4exp::Qwen4FusedBatchRunner::new(runner)),
                tokenizer,
                chat_template,
                eos_ids,
                spec.model_id.clone(),
                batch_tokens,
                max_batch,
            )
            .with_default_thinking_none(true);
            return Ok(Arc::new(engine));
        }

        if spec.continuous || spec.fused {
            bail!(
                "--engine qwen4exp requires both --continuous-batching and --fused together"
            );
        }
        let device = parse_device(&spec.device)?;
        let kv_quant = parse_qwen4_kv_quant(spec.kv_bits)?;
        let mut opts = RunnerOptions::new(device).kv_quant(kv_quant);
        if let Some(ref table) = spec.ple_table {
            opts = opts.ple_table(table);
        }
        if spec.ple_ram {
            opts = opts.ple_ram_resident(true);
        }
        if spec.host_embed || spec.mmproj.is_some() {
            if spec.mmproj.is_some() && !spec.host_embed {
                eprintln!("[rlx-openai] --mmproj enables --host-embed automatically");
            }
            opts = opts.host_embed(true);
        }
        if spec.prefill_only {
            opts = opts.prefill_only(true);
            opts.scan = Some(rlx_qwen4exp::runner::scan_state_for(device));
        } else if spec.single_sequence {
            opts = opts.single_sequence();
        } else {
            opts.scan = Some(rlx_qwen4exp::ScanState::Portable);
        }
        if let Some(chunk) = spec.prefill_chunk {
            opts = opts.prefill_chunk(chunk);
        }
        if let Some(cap) = spec.cap {
            opts.cap = cap;
        }
        let qsa_long_ctx = if spec.qsa_long_ctx {
            true
        } else if spec.cap.is_some() {
            let cfg = Qwen4ExpConfig::from_gguf_path(&spec.weights)
                .with_context(|| format!("qwen4exp: reading metadata from {:?}", spec.weights))?;
            let auto = resolve_qwen4_qsa_long_ctx(
                false,
                spec.cap,
                spec.prefill_chunk,
                spec.dflash.is_some() || spec.dflash_remote.is_some(),
                cfg.indexer_budget,
                cfg.indexer_compress_ratio,
            );
            if auto {
                eprintln!(
                    "[rlx-openai] {}: auto-enabling --qsa-long-ctx for cap={} (indexer_budget={})",
                    spec.model_id,
                    spec.cap.unwrap_or(0),
                    cfg.indexer_budget
                );
            }
            auto
        } else {
            false
        };
        opts = opts.qsa_long_ctx(qsa_long_ctx);
        let (tokenizer, mut chat_template) = load_tokenizer_and_template(spec)?;
        if chat_template.is_none() {
            chat_template = fallback_chat_template();
            if chat_template.is_some() {
                eprintln!(
                    "[rlx-openai] {}: using built-in Qwen4 chat template",
                    spec.model_id
                );
            }
        }
        let remote_or_local_dflash = if let Some(ref remote_url) = spec.dflash_remote {
            if spec.prefill_only {
                bail!("--dflash-remote does not support --prefill-only");
            }
            if spec.single_sequence {
                bail!("--dflash-remote does not support --single-sequence");
            }
            let cfg_path = spec
                .dflash_taps_from
                .as_deref()
                .or(spec.dflash.as_deref())
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "--dflash-remote requires --dflash DIR or --dflash-taps-from CONFIG_JSON"
                    )
                })?;
            let mut remote_rdma = rdma_cfg.clone();
            if !spec.dflash_rdma_devices.is_empty() {
                remote_rdma.devices = spec.dflash_rdma_devices.clone();
            } else if let Ok(raw) = std::env::var("RLX_DFLASH_RDMA_DEVICE")
                && !raw.trim().is_empty()
            {
                remote_rdma.devices = raw
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
                    .collect();
            }
            eprintln!(
                "[rlx-openai] loading qwen4exp+remote-dflash {} (remote={}, cfg={}, rdma_devices={:?}) on {device:?} (cap={}, prefill_chunk={}, qsa_long_ctx={}, kv_quant={kv_quant:?}, ple_ram={}, host_embed={}) as {}",
                spec.weights.display(),
                remote_url,
                cfg_path.display(),
                remote_rdma.devices,
                opts.cap,
                opts.prefill_chunk,
                opts.qsa_long_ctx,
                opts.ple_ram_resident,
                opts.host_embed,
                spec.model_id
            );
            let backend = crate::rdma::RdmaRemoteDflashClient::connect(remote_url, &remote_rdma)
                .with_context(|| format!("connecting --dflash-remote {remote_url}"))?;
            Some(
                Qwen4DflashRunner::open_with_remote_drafter(
                    &spec.weights,
                    cfg_path,
                    opts.clone(),
                    Box::new(backend),
                )
                .context("opening Qwen4DflashRunner with remote RDMA drafter")?,
            )
        } else if let Some(ref dflash_dir) = spec.dflash {
            if spec.prefill_only {
                bail!("--dflash does not support --prefill-only");
            }
            if spec.single_sequence {
                bail!("--dflash does not support --single-sequence");
            }
            eprintln!(
                "[rlx-openai] loading qwen4exp+dflash {} (dflash={}) on {device:?} (cap={}, prefill_chunk={}, qsa_long_ctx={}, kv_quant={kv_quant:?}, ple_ram={}, host_embed={}) as {}",
                spec.weights.display(),
                dflash_dir.display(),
                opts.cap,
                opts.prefill_chunk,
                opts.qsa_long_ctx,
                opts.ple_ram_resident,
                opts.host_embed,
                spec.model_id
            );
            Some(
                Qwen4DflashRunner::open(&spec.weights, dflash_dir, opts.clone())
                    .context("opening Qwen4DflashRunner")?,
            )
        } else {
            None
        };
        if let Some(runner) = remote_or_local_dflash {
            let mut eos_ids = spec.eos_ids();
            if eos_ids.is_empty() {
                eos_ids = default_eos_ids_for_cfg(runner.config());
            }
            let vision = if let Some(ref mmproj_path) = spec.mmproj {
                let mp = mmproj_path.to_str().ok_or_else(|| {
                    anyhow::anyhow!("non-UTF-8 --mmproj path: {}", mmproj_path.display())
                })?;
                eprintln!(
                    "[rlx-openai] loading qwen4exp vision tower {} on {device:?}",
                    mmproj_path.display()
                );
                Some(
                    VisionEncoder::open(runner.config(), mp, device)
                        .with_context(|| format!("opening mmproj {}", mmproj_path.display()))?,
                )
            } else {
                None
            };
            let mut engine = Qwen4DflashEngine::new(
                runner,
                spec.model_id.clone(),
                eos_ids,
                tokenizer,
                chat_template,
            )
            .with_tap_export_dir(spec.tap_export_dir.clone());
            if let Some(v) = vision {
                engine = engine.with_vision(v);
            }
            return Ok(Arc::new(engine));
        }
        if spec.tap_export_dir.is_some() {
            bail!("--tap-export-dir requires --dflash DIR on --engine qwen4exp");
        }
        let runner = open_qwen4exp_runner(spec, None)?;
        let mut eos_ids = spec.eos_ids();
        if eos_ids.is_empty() {
            eos_ids = default_eos_ids_for_cfg(runner.config());
        }
        if let Some(ref mmproj_path) = spec.mmproj {
            let mp = mmproj_path.to_str().ok_or_else(|| {
                anyhow::anyhow!("non-UTF-8 --mmproj path: {}", mmproj_path.display())
            })?;
            eprintln!(
                "[rlx-openai] loading qwen4exp vision tower {} on {device:?}",
                mmproj_path.display()
            );
            let vision = VisionEncoder::open(runner.config(), mp, device)
                .with_context(|| format!("opening mmproj {}", mmproj_path.display()))?;
            return Ok(Arc::new(Qwen4ExpVisionEngine::new(
                runner,
                vision,
                spec.model_id.clone(),
                eos_ids,
                tokenizer,
                chat_template,
            )));
        }
        let mut engine = SingleEngine::new(
            Box::new(Qwen4ExpServeRunner::new(runner)),
            tokenizer,
            chat_template,
            eos_ids,
            spec.model_id.clone(),
        )
        .with_default_thinking_none(true);
        if spec.prompt_cache_mb > 0 {
            engine = engine.with_prompt_cache(spec.prompt_cache_mb << 20);
            eprintln!(
                "[rlx-openai] {}: prompt cache {} MiB",
                spec.model_id, spec.prompt_cache_mb
            );
        }
        Ok(Arc::new(engine))
    }
}

#[cfg(feature = "qwen4exp")]
pub fn open_qwen4_standalone_drafter(spec: &EngineSpec) -> Result<rlx_qwen4exp::dflash::DflashDrafter> {
    if spec.kind != "qwen4exp" {
        bail!("--dflash-worker requires --engine qwen4exp (got {})", spec.kind);
    }
    if spec.weights.as_os_str().is_empty() {
        bail!("--dflash-worker requires --weights PATH (target GGUF for shared emb/lm_head)");
    }
    let dflash_dir = spec
        .dflash
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("--dflash-worker requires --dflash DIR"))?;
    let device = parse_device(&spec.device)?;
    let cap = spec.cap.unwrap_or(0);
    eprintln!(
        "[rlx-openai] opening standalone qwen4exp DFlash2 drafter {} (target_weights={}, device={device:?}, cap={cap}, host_embed={})",
        dflash_dir.display(),
        spec.weights.display(),
        spec.host_embed,
    );
    rlx_qwen4exp::dflash::open_standalone_drafter(
        dflash_dir,
        &spec.weights,
        device,
        cap,
        spec.host_embed,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reject_qwen4_only_flags_blocks_dflash_and_cap_on_other_engines() {
        let mut spec = EngineSpec::new("qwen3");
        spec.weights = PathBuf::from("/tmp/model.gguf");
        spec.dflash = Some(PathBuf::from("/tmp/dflash2"));
        assert!(reject_qwen4_only_flags(&spec).is_err());
        let err = load_engine(&spec).err().expect("expected error");
        assert!(format!("{err:#}").contains("--dflash"));

        let mut cap_spec = EngineSpec::new("qwen3");
        cap_spec.weights = PathBuf::from("/tmp/model.gguf");
        cap_spec.cap = Some(2040);
        assert!(reject_qwen4_only_flags(&cap_spec).is_err());

        let mut qsa_spec = EngineSpec::new("qwen3");
        qsa_spec.weights = PathBuf::from("/tmp/model.gguf");
        qsa_spec.qsa_long_ctx = true;
        assert!(reject_qwen4_only_flags(&qsa_spec).is_err());
        let qsa_err = load_engine(&qsa_spec).err().expect("expected error");
        assert!(format!("{qsa_err:#}").contains("--qsa-long-ctx"));
    }

    #[test]
    fn resolve_qwen4_qsa_long_ctx_handles_large_caps_and_dflash() {
        assert!(!resolve_qwen4_qsa_long_ctx(
            false,
            Some(1984),
            Some(64),
            false,
            2048,
            4
        ));
        assert!(resolve_qwen4_qsa_long_ctx(
            false,
            Some(2048),
            Some(64),
            false,
            2048,
            4
        ));
        assert!(resolve_qwen4_qsa_long_ctx(
            false,
            Some(16384),
            Some(64),
            false,
            2048,
            4
        ));
        assert!(resolve_qwen4_qsa_long_ctx(
            false,
            Some(32768),
            Some(64),
            true,
            2048,
            4
        ));
        assert!(!resolve_qwen4_qsa_long_ctx(
            false,
            Some(2040),
            Some(64),
            true,
            2048,
            4
        ));
        assert!(resolve_qwen4_qsa_long_ctx(
            true,
            Some(512),
            Some(1),
            false,
            2048,
            4
        ));
    }

    #[cfg(feature = "qwen4exp")]
    #[test]
    fn parse_qwen4_kv_quant_accepts_zero_and_eight_only() {
        use rlx_qwen4exp::attention::KvQuantMode;
        assert_eq!(parse_qwen4_kv_quant(0).unwrap(), KvQuantMode::F32);
        assert_eq!(parse_qwen4_kv_quant(8).unwrap(), KvQuantMode::Int8);
        assert!(parse_qwen4_kv_quant(4).is_err());
    }

    #[cfg(feature = "qwen4exp")]
    #[test]
    fn resolve_qwen4_dflash_tap_layers_handles_auto_csv_and_config() {
        assert_eq!(
            resolve_qwen4_dflash_tap_layers(Some("auto"), None, 40, 1).unwrap(),
            vec![20, 24, 28, 32, 36]
        );
        assert_eq!(
            resolve_qwen4_dflash_tap_layers(Some("19, 23, 27, 31, 35"), None, 40, 1).unwrap(),
            vec![20, 24, 28, 32, 36]
        );
        assert!(resolve_qwen4_dflash_tap_layers(Some("off"), None, 40, 1).unwrap().is_empty());
        assert!(resolve_qwen4_dflash_tap_layers(Some("40"), None, 40, 1).is_err());

        let tmp = std::env::temp_dir().join(format!(
            "rlx_dflash_taps_from_{}.json",
            std::process::id()
        ));
        std::fs::write(
            &tmp,
            r#"{"dflash_config":{"target_layers":[1, 3, 5]}}"#,
        )
        .unwrap();
        let got = resolve_qwen4_dflash_tap_layers(None, Some(&tmp), 40, 1).unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(got, vec![2, 4, 6]);
    }
}
