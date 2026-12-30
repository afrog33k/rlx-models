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

//! Opt-in hidden-state tap and weight exporter for `qwen4exp` (DFlash2 training / offline analysis).
//!
//! Provides:
//! - A zero-dependency `.safetensors` writer (`BF16`, `F32`, `I32`, plus `__metadata__`)
//!   with IEEE-754 `f32 -> bf16` round-to-nearest-even conversion.
//! - [`export_target_embed_and_head`]: dequantizes and exports `token_embd.weight` and
//!   `output.weight` directly from a GGUF checkpoint (handling tied embeddings cleanly).
//! - [`Qwen4TapExporter`]: runs chunked prefill on `qwen4exp` with `tap_layers` (mirroring
//!   `Qwen4DflashRunner`'s `tap_shift` convention) and exports per-sequence `.safetensors`
//!   files containing `layer_<L>.gates_mixed`, `input_ids`, `target_tokens`, and metadata.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::str::FromStr;

use anyhow::{Context, Result, bail};
use rlx_core::flow_util::compile_built;
use rlx_core::weight_loader::WeightLoader;
use rlx_flow::WeightSource;
use rlx_runtime::{CompiledGraph, Device};
use serde_json::{Map, Value, json};

use crate::attention::KvQuantMode;
use crate::config::{PleHash, Qwen4ExpConfig};
use crate::decode::{
    DecodeLayout, DecodeNames, DecodeSession, DecodeStepOpts, ScanState,
    build_qwen4exp_step_flow_with_gpu_ops, commit_qsa_kv_gpu_step,
};
use crate::flow::{EMBED_KEY, OutputKind, ROPE_COS_INPUT, ROPE_SIN_INPUT};
use crate::ple::{GgufPleRows, PleRowSource, RamPleRows, ngram_embeddings_batch, ple_embed_input};
use crate::rope::{mrope_tables, text_section_pos};
use crate::runner::{
    SharedPackedLoader, discover_split_ple_shard, host_embeds_for, next_param_scope, path_str,
    with_weight_source,
};

/// Output floating-point dtype for exported tap and weight tensors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TapDtype {
    #[default]
    Bf16,
    F32,
}

impl TapDtype {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::F32 => "f32",
        }
    }

    pub fn safetensors_dtype(self) -> &'static str {
        match self {
            Self::Bf16 => "BF16",
            Self::F32 => "F32",
        }
    }
}

impl FromStr for TapDtype {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "bf16" | "bfloat16" => Ok(Self::Bf16),
            "f32" | "float32" => Ok(Self::F32),
            other => bail!("unsupported tap dtype `{other}` (expected `bf16` or `f32`)"),
        }
    }
}

/// Convert an IEEE-754 `f32` to `bf16` bits using round-to-nearest-even.
#[inline]
pub fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    // Preserve NaNs without overflowing into +/-Inf.
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

/// Borrowed tensor payload for [`write_safetensors`].
pub enum TensorData<'a> {
    F32(&'a [f32]),
    Bf16FromF32(&'a [f32]),
    I32(&'a [i32]),
}

impl<'a> TensorData<'a> {
    pub fn from_f32(dtype: TapDtype, slice: &'a [f32]) -> Self {
        match dtype {
            TapDtype::Bf16 => Self::Bf16FromF32(slice),
            TapDtype::F32 => Self::F32(slice),
        }
    }

    fn dtype_str(&self) -> &'static str {
        match self {
            Self::F32(_) => "F32",
            Self::Bf16FromF32(_) => "BF16",
            Self::I32(_) => "I32",
        }
    }

    fn elem_count(&self) -> usize {
        match self {
            Self::F32(s) | Self::Bf16FromF32(s) => s.len(),
            Self::I32(s) => s.len(),
        }
    }

    fn byte_len(&self) -> usize {
        match self {
            Self::F32(s) => s.len() * 4,
            Self::Bf16FromF32(s) => s.len() * 2,
            Self::I32(s) => s.len() * 4,
        }
    }

    fn write_le_bytes(&self, out: &mut impl Write) -> Result<()> {
        const CHUNK_ELEMS: usize = 65_536;
        match self {
            Self::F32(slice) => {
                let mut buf = Vec::with_capacity(CHUNK_ELEMS * 4);
                for chunk in slice.chunks(CHUNK_ELEMS) {
                    buf.clear();
                    for &v in chunk {
                        buf.extend_from_slice(&v.to_le_bytes());
                    }
                    out.write_all(&buf)?;
                }
            }
            Self::Bf16FromF32(slice) => {
                let mut buf = Vec::with_capacity(CHUNK_ELEMS * 2);
                for chunk in slice.chunks(CHUNK_ELEMS) {
                    buf.clear();
                    for &v in chunk {
                        buf.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
                    }
                    out.write_all(&buf)?;
                }
            }
            Self::I32(slice) => {
                let mut buf = Vec::with_capacity(CHUNK_ELEMS * 4);
                for chunk in slice.chunks(CHUNK_ELEMS) {
                    buf.clear();
                    for &v in chunk {
                        buf.extend_from_slice(&v.to_le_bytes());
                    }
                    out.write_all(&buf)?;
                }
            }
        }
        Ok(())
    }
}

/// One named tensor entry for [`write_safetensors`].
pub struct SafetensorEntry<'a> {
    pub name: String,
    pub shape: Vec<usize>,
    pub data: TensorData<'a>,
}

/// Write tensors and optional `__metadata__` to `out_path` in HuggingFace `.safetensors` format.
pub fn write_safetensors(
    out_path: &Path,
    entries: &[SafetensorEntry<'_>],
    metadata: &BTreeMap<String, String>,
) -> Result<()> {
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .with_context(|| format!("creating parent directory for {}", out_path.display()))?;
    }

    let mut ordered: BTreeMap<&str, &SafetensorEntry<'_>> = BTreeMap::new();
    for entry in entries {
        let expected_elems = entry
            .shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d));
        let Some(expected) = expected_elems else {
            bail!(
                "tensor `{}` shape {:?} overflows usize",
                entry.name,
                entry.shape
            );
        };
        if entry.data.elem_count() != expected {
            bail!(
                "tensor `{}` has {} elements, expected {} for shape {:?}",
                entry.name,
                entry.data.elem_count(),
                expected,
                entry.shape
            );
        }
        if ordered.insert(entry.name.as_str(), entry).is_some() {
            bail!(
                "duplicate tensor name `{}` in safetensors write",
                entry.name
            );
        }
    }

    let mut header = Map::new();
    if !metadata.is_empty() {
        let mut meta_map = Map::new();
        for (k, v) in metadata {
            meta_map.insert(k.clone(), Value::String(v.clone()));
        }
        header.insert("__metadata__".to_string(), Value::Object(meta_map));
    }

    let mut cursor = 0usize;
    for (&name, entry) in &ordered {
        let end = cursor
            .checked_add(entry.data.byte_len())
            .context("safetensors payload byte offset overflow")?;
        header.insert(
            name.to_string(),
            json!({
                "dtype": entry.data.dtype_str(),
                "shape": entry.shape,
                "data_offsets": [cursor, end],
            }),
        );
        cursor = end;
    }

    let mut header_bytes = serde_json::to_vec(&Value::Object(header))
        .context("serializing safetensors JSON header")?;
    while !header_bytes.len().is_multiple_of(8) {
        header_bytes.push(b' ');
    }

    let file = File::create(out_path)
        .with_context(|| format!("creating safetensors file {}", out_path.display()))?;
    let mut writer = BufWriter::with_capacity(1 << 20, file);
    writer.write_all(&(header_bytes.len() as u64).to_le_bytes())?;
    writer.write_all(&header_bytes)?;
    for entry in ordered.values() {
        entry.data.write_le_bytes(&mut writer)?;
    }
    writer.flush()?;
    Ok(())
}

/// Dequantize and export `token_embd.weight` (`[vocab, hidden]`) and `output.weight`
/// (`[vocab, hidden]`) directly from a `qwen4exp` GGUF checkpoint.
///
/// Works even when `output.weight` is tied to `token_embd.weight` (`tie_word_embeddings = true`
/// and `output.weight` absent from the GGUF).
pub fn export_target_embed_and_head(
    gguf_path: &Path,
    out_path: &Path,
    dtype: TapDtype,
) -> Result<()> {
    let cfg = Qwen4ExpConfig::from_gguf_path(gguf_path).with_context(|| {
        format!(
            "reading qwen4exp GGUF metadata from {}",
            gguf_path.display()
        )
    })?;
    let mut loader = rlx_core::weight_loader::load_from_path(path_str(gguf_path)?)
        .with_context(|| format!("opening GGUF weight loader at {}", gguf_path.display()))?;

    let (embed, embed_shape) = loader
        .take(EMBED_KEY)
        .with_context(|| format!("loading `{EMBED_KEY}` from {}", gguf_path.display()))?;
    let expected_shape = vec![cfg.vocab_size, cfg.hidden_size];
    if embed_shape != expected_shape {
        bail!("`{EMBED_KEY}` shape {embed_shape:?} does not match expected {expected_shape:?}");
    }

    let owned_head: Option<Vec<f32>> = match loader.take("output.weight") {
        Ok((head, head_shape)) => {
            if head_shape != expected_shape {
                bail!(
                    "`output.weight` shape {head_shape:?} does not match expected {expected_shape:?}"
                );
            }
            Some(head)
        }
        Err(err) => {
            if cfg.tie_word_embeddings {
                None
            } else {
                return Err(err).context("loading untied `output.weight`");
            }
        }
    };

    let head_slice = owned_head.as_deref().unwrap_or(embed.as_slice());

    let entries = vec![
        SafetensorEntry {
            name: EMBED_KEY.to_string(),
            shape: expected_shape.clone(),
            data: TensorData::from_f32(dtype, &embed),
        },
        SafetensorEntry {
            name: "output.weight".to_string(),
            shape: expected_shape,
            data: TensorData::from_f32(dtype, head_slice),
        },
    ];

    let mut metadata = BTreeMap::new();
    metadata.insert("model_type".to_string(), "qwen4exp".to_string());
    metadata.insert("hidden_size".to_string(), cfg.hidden_size.to_string());
    metadata.insert("vocab_size".to_string(), cfg.vocab_size.to_string());
    metadata.insert(
        "tie_word_embeddings".to_string(),
        cfg.tie_word_embeddings.to_string(),
    );
    metadata.insert(
        "tied_output_used".to_string(),
        owned_head.is_none().to_string(),
    );
    metadata.insert("dtype".to_string(), dtype.as_str().to_string());
    metadata.insert("weights".to_string(), gguf_path.display().to_string());

    write_safetensors(out_path, &entries, &metadata)
}

/// Configuration for [`Qwen4TapExporter`].
#[derive(Debug, Clone)]
pub struct TapExportOptions {
    pub device: Device,
    /// Sequence capacity (`0` uses the largest QSA-dense capacity for `prefill_chunk`).
    pub cap: usize,
    /// Tokens processed per prefill step (`>= 1`, default `64`).
    pub prefill_chunk: usize,
    pub packed: bool,
    pub ple_table: Option<PathBuf>,
    pub ple_ram_resident: bool,
    pub host_embed: bool,
    /// Target layer IDs as named by the drafter (`19,23,27,31,35`).
    pub tap_layers: Vec<usize>,
    /// Offset added to each target layer ID when tapping `gates.mixed` (default `1`).
    pub tap_shift: usize,
    pub dtype: TapDtype,
    pub kv_quant: KvQuantMode,
}

impl Default for TapExportOptions {
    fn default() -> Self {
        Self {
            device: Device::Cpu,
            cap: 0,
            prefill_chunk: 64,
            packed: true,
            ple_table: None,
            ple_ram_resident: false,
            host_embed: false,
            tap_layers: vec![19, 23, 27, 31, 35],
            tap_shift: 1,
            dtype: TapDtype::Bf16,
            kv_quant: KvQuantMode::F32,
        }
    }
}

/// Extracted hidden-state taps and token arrays for one prefilled sequence.
#[derive(Debug, Clone)]
pub struct ExportedTaps {
    pub target_layers: Vec<usize>,
    pub capture_layers: Vec<usize>,
    pub tap_shift: usize,
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub input_ids: Vec<i32>,
    pub target_tokens: Vec<i32>,
    /// Per target layer `[seq * hidden_size]` row-major `f32`, aligned with `target_layers`.
    pub layers: Vec<Vec<f32>>,
}

impl ExportedTaps {
    /// Save these taps to `out_path` in `.safetensors` format.
    pub fn write_safetensors(
        &self,
        out_path: &Path,
        dtype: TapDtype,
        weights_label: &str,
    ) -> Result<()> {
        let seq = self.input_ids.len();
        let mut entries = Vec::with_capacity(self.target_layers.len() + 2);
        for (idx, &layer_id) in self.target_layers.iter().enumerate() {
            let data = match dtype {
                TapDtype::Bf16 => TensorData::Bf16FromF32(&self.layers[idx]),
                TapDtype::F32 => TensorData::F32(&self.layers[idx]),
            };
            entries.push(SafetensorEntry {
                name: format!("layer_{layer_id}.gates_mixed"),
                shape: vec![seq, self.hidden_size],
                data,
            });
        }
        entries.push(SafetensorEntry {
            name: "input_ids".to_string(),
            shape: vec![seq],
            data: TensorData::I32(&self.input_ids),
        });
        entries.push(SafetensorEntry {
            name: "target_tokens".to_string(),
            shape: vec![seq],
            data: TensorData::I32(&self.target_tokens),
        });

        let metadata = tap_metadata(
            &self.target_layers,
            &self.capture_layers,
            self.tap_shift,
            self.hidden_size,
            self.vocab_size,
            weights_label,
        );
        write_safetensors(out_path, &entries, &metadata)
    }
}

/// Build the standard `__metadata__` map for exported tap `.safetensors` files.
pub fn tap_metadata(
    target_layers: &[usize],
    capture_layers: &[usize],
    tap_shift: usize,
    hidden_size: usize,
    vocab_size: usize,
    weights_label: &str,
) -> BTreeMap<String, String> {
    let join = |vals: &[usize]| -> String {
        vals.iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(",")
    };
    let mut meta = BTreeMap::new();
    meta.insert("target_layers".to_string(), join(target_layers));
    meta.insert("capture_layers".to_string(), join(capture_layers));
    meta.insert("tap_shift".to_string(), tap_shift.to_string());
    meta.insert("model_type".to_string(), "qwen4exp".to_string());
    meta.insert("hidden_size".to_string(), hidden_size.to_string());
    meta.insert("vocab_size".to_string(), vocab_size.to_string());
    meta.insert("weights".to_string(), weights_label.to_string());
    meta
}

/// Chunked-prefill hidden-state tap exporter for `qwen4exp`.
pub struct Qwen4TapExporter {
    cfg: Qwen4ExpConfig,
    cap: usize,
    chunk: usize,
    target_layers: Vec<usize>,
    capture_layers: Vec<usize>,
    tap_shift: usize,
    dtype: TapDtype,
    weights_label: String,
    names: DecodeNames,
    layout: DecodeLayout,
    session: DecodeSession,
    graph: CompiledGraph,
    ple: Option<Box<dyn PleRowSource + Send>>,
    ple_modules: Vec<usize>,
    ple_hashes: Vec<PleHash>,
    embed_host: Option<Vec<f32>>,
    handles_prepared: bool,
}

fn resolve_tap_layers(
    cfg: &Qwen4ExpConfig,
    target_layers: &[usize],
    tap_shift: usize,
) -> Result<Vec<usize>> {
    if target_layers.is_empty() {
        bail!("qwen4exp(tap-export): tap_layers must be non-empty");
    }
    let mut capture = Vec::with_capacity(target_layers.len());
    for &l in target_layers {
        let cap_l = l
            .checked_add(tap_shift)
            .context("qwen4exp(tap-export): tap layer + tap_shift overflow")?;
        if cap_l > cfg.num_hidden_layers {
            bail!(
                "qwen4exp(tap-export): capture layer {cap_l} (target {l} + tap_shift {tap_shift}) > num_hidden_layers {}",
                cfg.num_hidden_layers
            );
        }
        capture.push(cap_l);
    }
    Ok(capture)
}

fn resolve_export_cap(
    cfg: &Qwen4ExpConfig,
    requested_cap: usize,
    chunk: usize,
) -> Result<(usize, bool)> {
    let cap = if requested_cap == 0 {
        cfg.indexer_budget.saturating_sub(chunk.saturating_sub(1))
    } else {
        requested_cap
    };
    if cap == 0 {
        bail!("qwen4exp(tap-export): capacity must be >= 1");
    }
    let qsa_long_ctx = !cfg.qsa_is_dense(cap + chunk);
    Ok((cap, qsa_long_ctx))
}

impl Qwen4TapExporter {
    /// Open a GGUF checkpoint (single file or split shard 1) and compile the chunked prefill tap graph.
    pub fn open(gguf_path: impl AsRef<Path>, opts: TapExportOptions) -> Result<Self> {
        let gguf = gguf_path.as_ref();
        let cfg = Qwen4ExpConfig::from_gguf_path(gguf)
            .with_context(|| format!("qwen4exp(tap-export): reading metadata from {gguf:?}"))?;
        let chunk = opts.prefill_chunk.max(1);
        let capture_layers = resolve_tap_layers(&cfg, &opts.tap_layers, opts.tap_shift)?;
        let (cap, qsa_long_ctx) = resolve_export_cap(&cfg, opts.cap, chunk)?;
        let fused = crate::common::qwen4_fused_ops_for(opts.device);
        let rocm_fused = crate::common::qwen4_rocm_fused_ops_for(opts.device);
        let gpu_qsa_kv = crate::common::qwen4_gpu_qsa_kv_for(opts.device);

        let mut raw_loader = rlx_core::weight_loader::load_from_path(path_str(gguf)?)
            .with_context(|| format!("qwen4exp(tap-export): opening {gguf:?}"))?;
        let mut shared_loader = SharedPackedLoader::new(raw_loader.as_mut());

        let embed_host = if opts.host_embed {
            let (emb, shape) = shared_loader
                .take(EMBED_KEY)
                .with_context(|| format!("qwen4exp(tap-export): loading host {EMBED_KEY}"))?;
            if shape != [cfg.vocab_size, cfg.hidden_size] {
                bail!(
                    "qwen4exp(tap-export): {EMBED_KEY} has shape {shape:?}, expected [{}, {}]",
                    cfg.vocab_size,
                    cfg.hidden_size
                );
            }
            Some(emb)
        } else {
            None
        };

        let step_opts = DecodeStepOpts {
            host_embed: opts.host_embed,
            resident_kv: false,
            resident_conv: false,
            verify_resident: false,
            lazy_gdn_ring: false,
            argmax_logits: false,
            last_row_logits: false,
            tap_layers: capture_layers.clone(),
            qsa_long_ctx,
            kv_quant: opts.kv_quant,
        };
        let (built, layout) = with_weight_source(&cfg, &mut shared_loader, opts.packed, |src| {
            build_qwen4exp_step_flow_with_gpu_ops(
                &cfg,
                src,
                cap,
                chunk,
                OutputKind::Hidden,
                ScanState::Portable,
                step_opts,
                fused,
                rocm_fused,
                gpu_qsa_kv,
            )
        })?;
        let scope = next_param_scope(gguf);
        let graph =
            rlx_runtime::with_param_sharing_scope(&scope, || compile_built(built, opts.device))?;

        let ple_modules: Vec<usize> = (0..cfg.num_hidden_layers)
            .filter_map(|l| cfg.ple_layer_index(l))
            .collect();
        let ple_hashes: Vec<PleHash> = ple_modules
            .iter()
            .map(|&idx| PleHash::derive(&cfg, idx))
            .collect();
        let mut ple: Option<Box<dyn PleRowSource + Send>> = None;
        if !ple_modules.is_empty() {
            let hd = cfg.ple_head_dim;
            let open_ple = |p: &Path| -> Result<Box<dyn PleRowSource + Send>> {
                if opts.ple_ram_resident {
                    Ok(Box::new(RamPleRows::open(p, hd)?))
                } else {
                    Ok(Box::new(GgufPleRows::open(p, hd)?))
                }
            };
            match opts.ple_table.as_deref() {
                Some(explicit) => ple = Some(open_ple(explicit)?),
                None => {
                    if let Ok(rows) = open_ple(gguf) {
                        ple = Some(rows);
                    } else if let Some(sibling) = discover_split_ple_shard(gguf, hd) {
                        ple = Some(open_ple(&sibling)?);
                    }
                }
            }
        }

        let names = DecodeNames::new(&cfg);
        let session = DecodeSession::with_chunk(&cfg, layout.clone(), cap, chunk);
        Ok(Self {
            cfg,
            cap,
            chunk,
            target_layers: opts.tap_layers,
            capture_layers,
            tap_shift: opts.tap_shift,
            dtype: opts.dtype,
            weights_label: gguf.display().to_string(),
            names,
            layout,
            session,
            graph,
            ple,
            ple_modules,
            ple_hashes,
            embed_host,
            handles_prepared: false,
        })
    }

    /// Build from an in-memory [`WeightSource`] (primarily for CPU tests on synthetic weights).
    pub fn from_source(
        cfg: Qwen4ExpConfig,
        weights: &mut dyn WeightSource,
        opts: TapExportOptions,
    ) -> Result<Self> {
        let chunk = opts.prefill_chunk.max(1);
        let capture_layers = resolve_tap_layers(&cfg, &opts.tap_layers, opts.tap_shift)?;
        let (cap, qsa_long_ctx) = resolve_export_cap(&cfg, opts.cap, chunk)?;
        let fused = crate::common::qwen4_fused_ops_for(opts.device);
        let rocm_fused = crate::common::qwen4_rocm_fused_ops_for(opts.device);
        let gpu_qsa_kv = crate::common::qwen4_gpu_qsa_kv_for(opts.device);

        let step_opts = DecodeStepOpts {
            host_embed: false,
            resident_kv: false,
            resident_conv: false,
            verify_resident: false,
            lazy_gdn_ring: false,
            argmax_logits: false,
            last_row_logits: false,
            tap_layers: capture_layers.clone(),
            qsa_long_ctx,
            kv_quant: opts.kv_quant,
        };
        let mut split = crate::merged::SplitMergedSource::new(&cfg, weights);
        let (built, layout) = build_qwen4exp_step_flow_with_gpu_ops(
            &cfg,
            &mut split,
            cap,
            chunk,
            OutputKind::Hidden,
            ScanState::Portable,
            step_opts,
            fused,
            rocm_fused,
            gpu_qsa_kv,
        )?;
        let scope = next_param_scope(Path::new("tap-export-source"));
        let graph =
            rlx_runtime::with_param_sharing_scope(&scope, || compile_built(built, opts.device))?;
        let ple_modules: Vec<usize> = (0..cfg.num_hidden_layers)
            .filter_map(|l| cfg.ple_layer_index(l))
            .collect();
        let ple_hashes: Vec<PleHash> = ple_modules
            .iter()
            .map(|&idx| PleHash::derive(&cfg, idx))
            .collect();
        let names = DecodeNames::new(&cfg);
        let session = DecodeSession::with_chunk(&cfg, layout.clone(), cap, chunk);
        Ok(Self {
            cfg,
            cap,
            chunk,
            target_layers: opts.tap_layers,
            capture_layers,
            tap_shift: opts.tap_shift,
            dtype: opts.dtype,
            weights_label: "memory".to_string(),
            names,
            layout,
            session,
            graph,
            ple: None,
            ple_modules,
            ple_hashes,
            embed_host: None,
            handles_prepared: false,
        })
    }

    pub fn with_ple_rows(mut self, rows: Box<dyn PleRowSource + Send>) -> Self {
        self.ple = Some(rows);
        self
    }

    pub fn config(&self) -> &Qwen4ExpConfig {
        &self.cfg
    }

    pub fn capacity(&self) -> usize {
        self.cap
    }

    pub fn target_layers(&self) -> &[usize] {
        &self.target_layers
    }

    pub fn capture_layers(&self) -> &[usize] {
        &self.capture_layers
    }

    pub fn tap_shift(&self) -> usize {
        self.tap_shift
    }

    pub fn dtype(&self) -> TapDtype {
        self.dtype
    }

    /// Reset recurrent, KV, and PLE state so the next [`Self::capture_sequence`] starts clean.
    pub fn reset(&mut self) {
        if let Some(rows) = self.ple.as_mut() {
            rows.reset_prefetch();
        }
        self.session =
            DecodeSession::with_chunk(&self.cfg, self.layout.clone(), self.cap, self.chunk);
    }

    fn prepare_gpu_handles(&mut self) -> Result<()> {
        if self.handles_prepared || !self.layout.gpu_lowered_qsa_kv {
            return Ok(());
        }
        for ai in 0..self.names.attn.len() {
            let kv_names: Vec<&str> = if self.layout.kv_quant == KvQuantMode::Int8 {
                vec![
                    self.names.attn_q[ai][0].as_str(),
                    self.names.attn_q[ai][1].as_str(),
                    self.names.attn_scale[ai][0].as_str(),
                    self.names.attn_scale[ai][1].as_str(),
                ]
            } else {
                vec![
                    self.names.attn[ai][0].as_str(),
                    self.names.attn[ai][1].as_str(),
                ]
            };
            for hn in kv_names {
                if !self.graph.prepare_resident_gpu_handle(hn) {
                    bail!("qwen4exp(tap-export): prepare_resident_gpu_handle failed for {hn}");
                }
            }
            if self.layout.qsa_long_ctx {
                for hn in [
                    self.names.idx_pooled[ai].as_str(),
                    self.names.idx_tail[ai].as_str(),
                ] {
                    if !self.graph.prepare_resident_gpu_handle(hn) {
                        bail!("qwen4exp(tap-export): prepare_resident_gpu_handle failed for {hn}");
                    }
                }
            }
        }
        self.handles_prepared = true;
        Ok(())
    }

    fn ple_inputs(&mut self, toks: &[u32]) -> Result<Vec<(String, Vec<f32>)>> {
        let mut ple_bufs = Vec::with_capacity(self.ple_modules.len());
        if !self.ple_modules.is_empty() {
            let rows = self.ple.as_mut().context(
                "qwen4exp(tap-export): checkpoint has a PLE layer but no n-gram row source was opened",
            )?;
            let history = self.session.ngram_history().to_vec();
            for (pos, &idx) in self.ple_modules.iter().enumerate() {
                let hash = &self.ple_hashes[pos];
                let emb = ngram_embeddings_batch(
                    hash,
                    toks,
                    &history,
                    self.cfg.ple_head_dim,
                    rows.as_mut(),
                )?;
                ple_bufs.push((ple_embed_input(idx), emb));
            }
        }
        Ok(ple_bufs)
    }

    /// Reset state, prefill `tokens` in chunks, and return extracted per-layer hidden taps.
    pub fn capture_sequence(&mut self, tokens: &[u32]) -> Result<ExportedTaps> {
        if tokens.is_empty() {
            bail!("qwen4exp(tap-export): sequence must be non-empty");
        }
        if tokens.len() > self.cap {
            bail!(
                "qwen4exp(tap-export): sequence length {} exceeds capacity {}",
                tokens.len(),
                self.cap
            );
        }
        self.reset();
        self.prepare_gpu_handles()?;

        let taps_idx = self
            .layout
            .taps_out_index
            .context("qwen4exp(tap-export): compiled graph missing taps output")?;
        let hidden = self.cfg.hidden_size;
        let n_taps = self.target_layers.len();
        let tap_width = self.layout.tap_width;
        let mut per_layer: Vec<Vec<f32>> = (0..n_taps)
            .map(|_| Vec::with_capacity(tokens.len() * hidden))
            .collect();

        let mut at = 0usize;
        while at < tokens.len() {
            let real = (tokens.len() - at).min(self.chunk);
            let mut toks = vec![self.cfg.ple_eos_token_id; self.chunk];
            toks[..real].copy_from_slice(&tokens[at..at + real]);
            let ids: Vec<f32> = toks.iter().map(|&t| t as f32).collect();
            let pos = self.session.position();
            let positions: Vec<[usize; 4]> =
                (0..self.chunk).map(|i| text_section_pos(pos + i)).collect();
            let (cos, sin) = mrope_tables(&self.cfg, self.chunk, Some(&positions));
            let ple_bufs = self.ple_inputs(&toks)?;
            let host_embeds = host_embeds_for(
                self.embed_host.as_deref(),
                self.cfg.vocab_size,
                hidden,
                &toks,
            );
            self.session.set_real_len(real)?;
            if self.layout.gpu_lowered_qsa_kv {
                self.session.prepare_qsa_gpu_ctrl(&self.cfg)?;
            } else if self.layout.qsa_long_ctx {
                self.session.prepare_qsa_step(&self.cfg)?;
            }

            let mut inputs: Vec<(&str, &[f32])> = vec![
                ("input_ids", ids.as_slice()),
                (ROPE_COS_INPUT, cos.as_slice()),
                (ROPE_SIN_INPUT, sin.as_slice()),
            ];
            if let Some(embeds) = host_embeds.as_ref() {
                inputs.push(("inputs_embeds", embeds.as_slice()));
            }
            for (name, buf) in &ple_bufs {
                inputs.push((name.as_str(), buf.as_slice()));
            }
            inputs.extend(self.session.inputs(&self.cfg, &self.names));

            let mut outs = self.graph.run_read_outputs(&inputs, Some(&[0, taps_idx]));
            if outs.len() != 2 {
                bail!(
                    "qwen4exp(tap-export): expected 2 outputs, got {}",
                    outs.len()
                );
            }
            let taps = outs.pop().unwrap();
            let packed = outs.pop().unwrap();
            self.session.commit(&packed)?;
            if self.layout.gpu_lowered_qsa_kv {
                commit_qsa_kv_gpu_step(
                    &mut self.graph,
                    &self.layout,
                    &self.names,
                    &self.cfg,
                    pos,
                    real,
                    self.chunk,
                )?;
            }
            for &t in &toks[..real] {
                self.session.push_token(t);
            }

            for t in 0..real {
                let row = &taps[t * tap_width..(t + 1) * tap_width];
                for ti in 0..n_taps {
                    per_layer[ti].extend_from_slice(&row[ti * hidden..(ti + 1) * hidden]);
                }
            }
            at += real;
        }

        let input_ids: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        let mut target_tokens = Vec::with_capacity(tokens.len());
        for i in 0..tokens.len() {
            if i + 1 < tokens.len() {
                target_tokens.push(tokens[i + 1] as i32);
            } else {
                target_tokens.push(-100);
            }
        }

        Ok(ExportedTaps {
            target_layers: self.target_layers.clone(),
            capture_layers: self.capture_layers.clone(),
            tap_shift: self.tap_shift,
            hidden_size: hidden,
            vocab_size: self.cfg.vocab_size,
            input_ids,
            target_tokens,
            layers: per_layer,
        })
    }

    /// Run [`Self::capture_sequence`] and immediately write the `.safetensors` file to `out_path`.
    pub fn export_sequence(&mut self, tokens: &[u32], out_path: &Path) -> Result<ExportedTaps> {
        let exported = self.capture_sequence(tokens)?;
        exported.write_safetensors(out_path, self.dtype, &self.weights_label)?;
        Ok(exported)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rlx_core::flow_util::WeightMapSource;
    use rlx_core::weight_map::WeightMap;

    #[test]
    fn f32_to_bf16_round_to_nearest_even_handles_ties_and_specials() {
        assert_eq!(f32_to_bf16_bits(0.0), 0x0000);
        assert_eq!(f32_to_bf16_bits(-0.0), 0x8000);
        assert_eq!(f32_to_bf16_bits(1.0), 0x3F80);
        assert_eq!(f32_to_bf16_bits(-2.0), 0xC000);
        assert_eq!(f32_to_bf16_bits(f32::INFINITY), 0x7F80);
        assert_eq!(f32_to_bf16_bits(f32::NEG_INFINITY), 0xFF80);
        assert_ne!(f32_to_bf16_bits(f32::NAN) & 0x7FFF, 0x7F80);

        // Even LSB tie: 0x3F80_8000 -> 0x3F80 (rounds down to even).
        assert_eq!(f32_to_bf16_bits(f32::from_bits(0x3F80_8000)), 0x3F80);
        // Odd LSB tie: 0x3F81_8000 -> 0x3F82 (rounds up to even).
        assert_eq!(f32_to_bf16_bits(f32::from_bits(0x3F81_8000)), 0x3F82);
        // Strictly above midpoint rounds up even with even LSB.
        assert_eq!(f32_to_bf16_bits(f32::from_bits(0x3F80_8001)), 0x3F81);
        // Strictly below midpoint rounds down even with odd LSB.
        assert_eq!(f32_to_bf16_bits(f32::from_bits(0x3F81_7FFF)), 0x3F81);
    }

    #[test]
    fn safetensors_writer_writes_valid_header_offsets_and_roundtrips() {
        let dir = std::env::temp_dir().join(format!("rlx-st-test-{}", std::process::id()));
        let path = dir.join("sample.safetensors");
        let floats = [1.0f32, -2.5, 3.25, 0.0];
        let ids = [10i32, 20, -100];
        let entries = vec![
            SafetensorEntry {
                name: "layer_19.gates_mixed".to_string(),
                shape: vec![2, 2],
                data: TensorData::Bf16FromF32(&floats),
            },
            SafetensorEntry {
                name: "input_ids".to_string(),
                shape: vec![3],
                data: TensorData::I32(&ids),
            },
        ];
        let mut meta = BTreeMap::new();
        meta.insert("tap_shift".to_string(), "1".to_string());
        write_safetensors(&path, &entries, &meta).unwrap();

        let bytes = fs::read(&path).unwrap();
        let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        assert_eq!(header_len % 8, 0);
        let header: Value = serde_json::from_slice(&bytes[8..8 + header_len]).unwrap();
        assert_eq!(header["__metadata__"]["tap_shift"], "1");
        assert_eq!(header["input_ids"]["dtype"], "I32");
        assert_eq!(header["input_ids"]["shape"], json!([3]));
        assert_eq!(header["input_ids"]["data_offsets"], json!([0, 12]));
        assert_eq!(header["layer_19.gates_mixed"]["dtype"], "BF16");
        assert_eq!(header["layer_19.gates_mixed"]["shape"], json!([2, 2]));
        assert_eq!(
            header["layer_19.gates_mixed"]["data_offsets"],
            json!([12, 20])
        );

        let payload = &bytes[8 + header_len..];
        assert_eq!(payload.len(), 20);
        let got_ids: Vec<i32> = payload[..12]
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(i32::from_le_bytes)
            .collect();
        assert_eq!(got_ids, ids);

        let got_bf16: Vec<u16> = payload[12..20]
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(u16::from_le_bytes)
            .collect();
        let want_bf16: Vec<u16> = floats.iter().copied().map(f32_to_bf16_bits).collect();
        assert_eq!(got_bf16, want_bf16);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn tap_exporter_captures_and_resets_cleanly_on_synthetic_model() {
        let cfg = crate::synth::tiny_config(2048);
        let mut tensors = crate::synth::synth_tensors(&cfg, 19);
        tensors.remove("per_layer_token_embd.weight");
        let mut wm = WeightMap::from_tensors(tensors);
        let rows = PleHash::derive(&cfg, 0).padded_rows as usize;
        let hd = cfg.ple_head_dim;
        let ple = crate::ple::DensePleTable {
            data: (0..rows * hd)
                .map(|i| ((i % 83) as f32 - 41.0) * 0.003)
                .collect(),
            rows,
            head_dim: hd,
        };
        let opts = TapExportOptions {
            device: Device::Cpu,
            cap: 32,
            prefill_chunk: 3,
            tap_layers: vec![0, 2],
            tap_shift: 1,
            dtype: TapDtype::Bf16,
            ..Default::default()
        };
        let mut exporter =
            Qwen4TapExporter::from_source(cfg.clone(), &mut WeightMapSource(&mut wm), opts)
                .unwrap()
                .with_ple_rows(Box::new(ple));

        let seq1 = [11u32, 2048, 7, 13, 5];
        let taps1 = exporter.capture_sequence(&seq1).unwrap();
        assert_eq!(taps1.capture_layers, vec![1, 3]);
        assert_eq!(taps1.input_ids, vec![11, 2048, 7, 13, 5]);
        assert_eq!(taps1.target_tokens, vec![2048, 7, 13, 5, -100]);
        assert_eq!(taps1.layers.len(), 2);
        assert_eq!(taps1.layers[0].len(), 5 * cfg.hidden_size);
        assert_eq!(taps1.layers[1].len(), 5 * cfg.hidden_size);

        // Running another sequence then repeating seq1 must produce bit-identical taps.
        let _other = exporter.capture_sequence(&[99, 100, 101]).unwrap();
        let taps1_again = exporter.capture_sequence(&seq1).unwrap();
        assert_eq!(taps1.layers, taps1_again.layers);
    }
}
