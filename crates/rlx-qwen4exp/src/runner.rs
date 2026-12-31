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

//! Tokens in, logits out — the [`rlx_runtime::LmRunner`] side of this crate.
//!
//! Everything else here hands back a [`BuiltModel`](rlx_flow::BuiltModel) and
//! leaves the driving to the caller: compile it, derive the M-RoPE tables,
//! gather the n-gram rows against the right history, thread 36 layers of
//! recurrent state, pad the chunk, re-read the exported state. That is the
//! right seam for a port under test and the wrong one for running the model,
//! so this module closes it.
//!
//! ```no_run
//! use rlx_qwen4exp::runner::{Qwen4ExpRunner, RunnerOptions};
//! use rlx_runtime::Device;
//!
//! let mut run = Qwen4ExpRunner::open("model.gguf", RunnerOptions::new(Device::Metal))?;
//! let out = run.generate_greedy(&[9707, 11], 32, |t| {
//!     print!("{t} ");
//!     true
//! })?;
//! # Ok::<(), anyhow::Error>(())
//! ```
//!
//! ## What makes it fast
//!
//! * **One compile, many steps.** The step graph is compiled once in
//!   [`Qwen4ExpRunner::open`] and reused for every token. Compiling per step is
//!   the single easiest way to lose an order of magnitude here, and it is not a
//!   hypothetical — a sibling port did exactly that and paid 50×.
//! * **Prefill in chunks, decode one at a time.** With
//!   [`RunnerOptions::prefill_chunk`] above 1 the prompt goes through a second
//!   graph that processes `chunk` positions per `run()`, right-padding the last
//!   one — the arrangement `tests/decode_equivalence.rs` pins against a
//!   single-shot prefill. The trade is explicit: a second compiled graph means
//!   the weights are resident **twice**, so the default is 1 (share the decode
//!   graph, no extra memory).
//! * **The scan state can stay on the device.** 96% of this model's per-token
//!   host traffic is the GatedDeltaNet scan — `48 · 128²` f32 per linear layer,
//!   113 MB across 36 layers. [`ScanState::InPlace`] keeps it in a persistent
//!   param instead, but it only survives to the next `run()` on CPU, Metal and
//!   wgpu, and the param cannot be re-zeroed without rebuilding the graph — so
//!   one compiled graph then serves exactly one sequence. [`scan_state_for`]
//!   encodes which devices qualify; [`RunnerOptions::single_sequence`] opts in.
//!
//! ## What it does not do
//!
//! * **No tokenizer.** [`LmRunner`] is defined over token ids and so is this;
//!   the GGUF's `qwen35`-pre BPE vocabulary and chat template are not wired.
//! * **The n-gram table is the caller's.** One layer of this model reads a
//!   51-billion-parameter hashed embedding table (~28 GB packed). It is never a
//!   graph parameter — rows are gathered on the host through
//!   [`PleRowSource`] — so a runner for the real checkpoint needs a row source
//!   that reads them lazily. [`Qwen4ExpRunner::with_ple_rows`] takes one, and
//!   [`Qwen4ExpRunner::open`] refuses rather than pretending the rows are zero.
//! * **Context is capped at the QSA budget** (2048 positions), for the reason
//!   [`crate::decode`] gives: past it the indexer genuinely selects.

use anyhow::{Context, Result, bail};
use std::path::Path;

use rlx_core::flow_util::compile_built;
use rlx_core::weight_loader::WeightLoader;
use rlx_flow::WeightSource;
use rlx_runtime::lm::{
    SessionExtraState, SessionSnapshot, SessionWireExportParts, SnapshotWireFormat,
};
use rlx_runtime::{CompiledGraph, Device, LmRunner};

use crate::attention::KvQuantMode;
use crate::config::{PleHash, Qwen4ExpConfig};
use crate::decode::{
    DecodeNames, DecodeSession, DecodeStepOpts, LAST_ROW_INPUT, ScanState,
    build_qwen4exp_step_flow_with_gpu_ops, commit_qsa_kv_gpu_step,
};
use crate::flow::{EMBED_KEY, OutputKind, ROPE_COS_INPUT, ROPE_SIN_INPUT};
use crate::merged::SplitMergedSource;
use crate::mtp::{
    HC_RESIDUAL_INPUT, build_qwen4exp_head_flow_with, build_qwen4exp_mtp_logits_flow_with,
    build_qwen4exp_mtp_step_flow_with, verify_greedy_draft,
};
use crate::ple::{
    GgufPleRows, PLE_TABLE_TENSOR, PleRowSource, PleTelemetry, RamPleRows, ngram_embeddings_batch,
    ple_embed_input,
};
use crate::rope::{mrope_tables, text_section_pos};

/// Where the scan state can live on `device`.
///
/// [`ScanState::InPlace`] needs the in-place `Op::GatedDeltaNet` carry write to
/// still be there on the next `run()`. CPU, Metal and wgpu keep it; MLX and
/// CoreML substitute the new state into a per-evaluation environment, where it
/// silently freezes at zero — which is a wrong answer, not a slow one, so
/// everything else gets [`ScanState::Portable`].
pub fn scan_state_for(device: Device) -> ScanState {
    match device {
        Device::Cpu | Device::Metal | Device::Gpu | Device::Cuda | Device::Rocm => {
            ScanState::InPlace
        }
        _ => ScanState::Portable,
    }
}

fn resolve_scan(opts: &RunnerOptions) -> ScanState {
    match opts.scan {
        Some(s) => s,
        None if opts.mtp.is_some() => ScanState::Portable,
        None => scan_state_for(opts.device),
    }
}

/// Snapshot of a [`Qwen4ExpRunner`]'s decode position and session state for
/// speculative rollback.
#[derive(Clone)]
pub struct RunnerSnapshot {
    session: crate::decode::DecodeSnapshot,
    consumed: usize,
    mrope_pos: usize,
    tokens: Vec<u32>,
    last_hc: Option<Vec<f32>>,
    captured_taps: Vec<f32>,
    captured_taps_start_pos: usize,
    last_argmax_token: Option<u32>,
    last_logits: Option<Vec<f32>>,
}

/// Outcome of one speculative MTP round (`draft K -> verify K+1 -> reconcile`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MtpStepOutcome {
    /// Draft tokens accepted by the trunk in this round (`0..=drafted`), in
    /// emission order.
    pub accepted_tokens: Vec<u32>,
    /// Exact greedy trunk token immediately following `[y0, accepted_tokens...]`.
    pub bonus: u32,
    /// Number of draft tokens proposed in this round.
    pub drafted: usize,
}

/// How to build the runner.
#[derive(Debug, Clone)]
pub struct RunnerOptions {
    pub device: Device,
    /// Decode capacity in positions. `0` takes the config's QSA budget, which
    /// is the most this model can decode without a position-ordered indexer
    /// key cache.
    pub cap: usize,
    /// Positions per prefill `run()`. `1` shares the decode graph; above 1
    /// compiles a second graph and holds the weights twice.
    pub prefill_chunk: usize,
    /// Read quantized weights packed (fused `DequantMatMul`, no f32 weight
    /// materialized). Ignored for an already-f32 checkpoint.
    pub packed: bool,
    /// `None` uses [`scan_state_for`]`(device)` (unless `mtp` is set, which
    /// defaults to [`ScanState::Portable`] until on-device rollback is wired).
    /// `Some` is taken verbatim.
    pub scan: Option<ScanState>,
    /// Where the n-gram table lives, when it is not in the file being opened.
    ///
    /// [`Qwen4ExpRunner::open`] attaches a [`GgufPleRows`] (or [`RamPleRows`]
    /// when [`Self::ple_ram_resident`] is set) over the model file itself or a
    /// sibling `-0000N-of-000MM.gguf` shard when it carries
    /// `per_layer_token_embd.weight`. An explicit path that cannot be opened is
    /// an error, not a silent fallback.
    pub ple_table: Option<std::path::PathBuf>,
    /// Keep the quantized `per_layer_token_embd.weight` table resident in host
    /// RAM ([`RamPleRows`]) instead of seeking on disk ([`GgufPleRows`]).
    pub ple_ram_resident: bool,
    /// Keep `token_embd.weight` in host RAM and pass `inputs_embeds` into the
    /// step graph, saving ~1.9–2.5 GiB of device VRAM.
    pub host_embed: bool,
    /// Optional path to an MTP (`blk.{num_hidden_layers}.*`) GGUF checkpoint
    /// for speculative decoding.
    pub mtp: Option<std::path::PathBuf>,
    /// Draft horizon `K` per speculative round when [`Self::mtp`] is set
    /// (default `1`).
    pub mtp_k: usize,
    /// Return a single GPU-computed argmax token id from the `chunk == 1`
    /// decode graph instead of copying the full vocab logits vector back to
    /// host, enabling the Paiton `r2.2` 4-bit LM-head screen + exact Q6_K verify.
    pub argmax_decode: bool,
    /// Enable the position-ordered QSA indexer key cache so `cap` can exceed
    /// `indexer_budget`.
    pub qsa_long_ctx: bool,
    /// KV cache storage precision (`F32` or `Int8`).
    pub kv_quant: KvQuantMode,
    /// Optional target capture layer indices (`target_layer + tap_shift`, e.g.
    /// `[20, 24, 28, 32, 36]`) for lightweight target-only DFlash2 tap capture
    /// without loading any drafter weights on the prefill node.
    pub tap_layers: Vec<usize>,
    /// Maximum number of trailing token tap rows retained in RAM and exported in
    /// `RLXQ4SN1` (`dflash.taps`) when [`Self::tap_layers`] is non-empty (default `64`).
    pub tap_window: usize,
    /// Short-suffix prefill downshift threshold (`0` uses `RLX_QWEN4_SHORT_PREFILL_MAX`
    /// or `16`). When `prefill_chunk > 1` and a continuation suffix has `<= threshold`
    /// tokens, runs on the `chunk = 1` decode graph instead of padding into the large
    /// prefill chunk (e.g. `512`).
    pub short_prefill_max: usize,
    /// Build ONLY the prefill graph (skipping the `chunk = 1` decode graph and
    /// `SharedPackedLoader` weight duplication) for prefill-only P/D workers.
    pub prefill_only: bool,
    /// Skip building/evaluating the final LM-head projection (returning `hc_residual`),
    /// used on TP worker ranks (`tp_rank > 0`) whose logits are discarded.
    pub skip_lm_head: bool,
}

impl RunnerOptions {
    /// Defaults: the config's QSA budget, unchunked prefill, packed weights,
    /// portable scan state.
    pub fn new(device: Device) -> Self {
        RunnerOptions {
            device,
            cap: 0,
            prefill_chunk: 1,
            packed: true,
            scan: None,
            ple_table: None,
            ple_ram_resident: false,
            host_embed: false,
            mtp: None,
            mtp_k: 1,
            argmax_decode: false,
            qsa_long_ctx: false,
            kv_quant: KvQuantMode::F32,
            tap_layers: Vec::new(),
            tap_window: 64,
            short_prefill_max: 0,
            prefill_only: false,
            skip_lm_head: false,
        }
    }

    /// Capture hidden-state taps at `capture_layers` (`target_layer + tap_shift`)
    /// for disaggregated target-only prefill -> remote DFlash2 decode.
    pub fn tap_layers(mut self, layers: Vec<usize>) -> Self {
        self.tap_layers = layers;
        self
    }

    /// Maximum trailing tap rows retained and exported in `RLXQ4SN1` (`>= 1`).
    pub fn tap_window(mut self, window: usize) -> Self {
        self.tap_window = window.max(1);
        self
    }

    /// Override the short-suffix prefill downshift threshold (`0` = env/default `16`).
    pub fn short_prefill_max(mut self, max_len: usize) -> Self {
        self.short_prefill_max = max_len;
        self
    }

    /// Enable position-ordered QSA long-context caching (`cap > indexer_budget`).
    pub fn qsa_long_ctx(mut self, yes: bool) -> Self {
        self.qsa_long_ctx = yes;
        self
    }

    /// Set the KV cache storage precision.
    pub fn kv_quant(mut self, mode: KvQuantMode) -> Self {
        self.kv_quant = mode;
        self
    }

    /// Enable symmetric `int8` KV cache storage.
    pub fn kv_int8(mut self, yes: bool) -> Self {
        self.kv_quant = if yes {
            KvQuantMode::Int8
        } else {
            KvQuantMode::F32
        };
        self
    }

    /// Read the n-gram table from `path` rather than from the model file.
    pub fn ple_table(mut self, path: impl Into<std::path::PathBuf>) -> Self {
        self.ple_table = Some(path.into());
        self
    }

    /// Load `per_layer_token_embd.weight` into packed host RAM instead of
    /// seeking on disk per step.
    pub fn ple_ram_resident(mut self, yes: bool) -> Self {
        self.ple_ram_resident = yes;
        self
    }

    /// Keep `token_embd.weight` on the host and feed `inputs_embeds` into the
    /// graph instead of keeping the embedding table in device memory.
    pub fn host_embed(mut self, yes: bool) -> Self {
        self.host_embed = yes;
        self
    }

    /// Enable speculative MTP drafting from the checkpoint at `path`.
    pub fn mtp(mut self, path: impl Into<std::path::PathBuf>) -> Self {
        self.mtp = Some(path.into());
        self
    }

    /// Draft horizon `K` per speculative MTP round (`>= 1`, default `1`).
    pub fn mtp_k(mut self, k: usize) -> Self {
        self.mtp_k = k.max(1);
        self
    }

    /// Chunk the prompt `chunk` positions at a time. Costs a second compiled
    /// graph, and with it a second resident copy of the weights.
    ///
    /// ```no_run
    /// use rlx_qwen4exp::runner::{Qwen4ExpRunner, RunnerOptions};
    /// use rlx_runtime::Device;
    ///
    /// let opts = RunnerOptions::new(Device::Metal).prefill_chunk(64);
    /// let mut run = Qwen4ExpRunner::open("model.gguf", opts)?;
    /// let logits = run.prefill_logits(&[9707, 11, 1879])?;
    /// let next = run.decode_logits(0)?;
    /// # let _ = (logits, next);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn prefill_chunk(mut self, chunk: usize) -> Self {
        self.prefill_chunk = chunk.max(1);
        self
    }

    /// Keep the scan state on the device where that is sound, trading the
    /// ability to [`Qwen4ExpRunner::reset`] for ~96% of the per-token host
    /// traffic. One such runner serves one sequence.
    pub fn single_sequence(mut self) -> Self {
        self.scan = Some(scan_state_for(self.device));
        self
    }

    /// Enable on-device argmax output for `chunk == 1` greedy decoding.
    pub fn argmax_decode(mut self, yes: bool) -> Self {
        self.argmax_decode = yes;
        self
    }

    /// Compile ONLY the prefill graph without building a `chunk = 1` decode graph.
    pub fn prefill_only(mut self, yes: bool) -> Self {
        self.prefill_only = yes;
        self
    }

    /// Skip building/evaluating the final LM-head projection (returning `hc_residual`).
    pub fn skip_lm_head(mut self, yes: bool) -> Self {
        self.skip_lm_head = yes;
        self
    }
}

struct Graph {
    compiled: CompiledGraph,
    chunk: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StepGraph {
    Decode,
    Prefill,
    Verify,
}

struct MtpRunner {
    k: usize,
    mtp: CompiledGraph,
    mtp_has_next_h: bool,
    verify: Graph,
    verify_layout: crate::decode::DecodeLayout,
    head_1: CompiledGraph,
    head_verify: CompiledGraph,
}

/// A compiled Qwen4 (`qwen4exp`) model ready to be driven token by token.
pub struct Qwen4ExpRunner {
    cfg: Qwen4ExpConfig,
    device: Device,
    cap: usize,
    names: DecodeNames,
    session: DecodeSession,
    decode: Option<Graph>,
    prefill: Option<Graph>,
    prefill_only: bool,
    skip_lm_head: bool,
    ple: Option<Box<dyn PleRowSource + Send>>,
    /// `ple_layer_index` for each PLE module, in layer order.
    ple_modules: Vec<usize>,
    /// Cumulative f32 bytes transferred into `ple_embeddings.*` graph inputs.
    ple_bytes_transferred: u64,
    /// Optional host-resident token embedding table `[vocab_size, hidden_size]`.
    embed_host: Option<Vec<f32>>,
    consumed: usize,
    mrope_pos: usize,
    tokens: Vec<u32>,
    scan: ScanState,
    /// Kept so [`Qwen4ExpRunner::reset`] can rebuild the session without
    /// rebuilding the graph, and so the session can be re-pointed between the
    /// chunked prefill graph, verify graph, and one-token decode graph.
    layout: crate::decode::DecodeLayout,
    prefill_layout: Option<crate::decode::DecodeLayout>,
    kv_handles_dirty: bool,
    conv_handles_dirty: bool,
    prefill_kv_dirty: bool,
    scope: String,
    mtp: Option<MtpRunner>,
    /// Last trunk `hc_residual` (`[hc_dim]`), tracked when `mtp` is active.
    last_hc: Option<Vec<f32>>,
    /// Rolling trailing target hidden-state taps `[rows * tap_width]` for
    /// lightweight target-only P/D export (`dflash.taps`).
    tap_window: usize,
    tap_width: usize,
    captured_taps: Vec<f32>,
    captured_taps_start_pos: usize,
    /// Greedy argmax token predicted at the end of the last prefill/decode step,
    /// enabling zero-prefill single-turn P/D handoff on exact prompt match.
    last_argmax_token: Option<u32>,
    /// Optional last logits vector (exported when `RLX_SESSION_EXPORT_LOGITS=1`).
    last_logits: Option<Vec<f32>>,
    /// Configured short-suffix prefill downshift threshold (`0` = env/default).
    short_prefill_max: usize,
    /// Diagnostic counters for unit-testing prefill vs decode graph dispatch.
    prefill_graph_calls: u64,
    decode_graph_calls: u64,
}

pub(crate) fn next_param_scope(path: &Path) -> String {
    static NEXT_SCOPE_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let id = NEXT_SCOPE_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    format!("qwen4exp:{}:{id}", path.display())
}

/// Non-destructive [`WeightLoader`] shim shared across `decode`/`verify`,
/// `burst_verify`, and `prefill` graphs so split GGUF files are opened once.
///
/// Only small dense F32 tensors (`take`/`take_transposed`) are memoized;
/// quantized linear/expert weights (`take_packed`) read via the backing
/// loader's non-destructive `packed_meta` + `tensor_bytes_borrowed` /
/// `read_tensor_bytes_into` without marking `taken` or caching tens of GiB.
pub(crate) struct SharedPackedLoader<'a> {
    inner: &'a mut dyn rlx_core::weight_loader::WeightLoader,
    plain: std::collections::HashMap<String, (Vec<f32>, Vec<usize>)>,
    transposed: std::collections::HashMap<String, (Vec<f32>, Vec<usize>)>,
    non_packed: std::collections::HashSet<String>,
}

impl<'a> SharedPackedLoader<'a> {
    pub(crate) fn new(inner: &'a mut dyn rlx_core::weight_loader::WeightLoader) -> Self {
        Self {
            inner,
            plain: std::collections::HashMap::new(),
            transposed: std::collections::HashMap::new(),
            non_packed: std::collections::HashSet::new(),
        }
    }
}

impl rlx_core::weight_loader::WeightLoader for SharedPackedLoader<'_> {
    fn format_id(&self) -> &'static str {
        self.inner.format_id()
    }
    fn read_tensor_bytes_into(&self, key: &str, buf: &mut Vec<u8>) -> Result<bool> {
        self.inner.read_tensor_bytes_into(key, buf)
    }
    fn release_mapped_pages(&self) {
        self.inner.release_mapped_pages();
    }
    fn len(&self) -> usize {
        self.inner.len()
    }
    fn remaining_keys(&self) -> Vec<String> {
        self.inner.remaining_keys()
    }
    fn take(&mut self, key: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        if let Some(hit) = self.plain.get(key) {
            return Ok(hit.clone());
        }
        let got = self.inner.take(key)?;
        self.plain.insert(key.to_string(), got.clone());
        Ok(got)
    }
    fn take_transposed(&mut self, key: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        if let Some(hit) = self.transposed.get(key) {
            return Ok(hit.clone());
        }
        let got = self.inner.take_transposed(key)?;
        self.transposed.insert(key.to_string(), got.clone());
        Ok(got)
    }
    fn take_packed(
        &mut self,
        key: &str,
    ) -> Result<Option<rlx_core::weight_map::PackedWeightTensor>> {
        if self.non_packed.contains(key)
            || self.plain.contains_key(key)
            || self.transposed.contains_key(key)
        {
            return Ok(None);
        }
        if let Some((scheme, shape)) = self.inner.packed_meta(key) {
            if let Some(bytes) = self.inner.tensor_bytes_borrowed(key) {
                return Ok(Some((bytes.to_vec(), scheme, shape)));
            }
            let mut buf = Vec::new();
            if self.inner.read_tensor_bytes_into(key, &mut buf)? {
                return Ok(Some((buf, scheme, shape)));
            }
        }
        let res = self.inner.take_packed(key)?;
        if res.is_none() {
            self.non_packed.insert(key.to_string());
        }
        Ok(res)
    }
    fn tensor_bytes_borrowed(&self, key: &str) -> Option<&[u8]> {
        self.inner.tensor_bytes_borrowed(key)
    }
    fn packed_meta(&self, key: &str) -> Option<(rlx_ir::quant::QuantScheme, Vec<usize>)> {
        self.inner.packed_meta(key)
    }
    fn gguf_file(&self) -> Option<&rlx_gguf::GgufFile> {
        self.inner.gguf_file()
    }
    fn stored_dtype(&self, key: &str) -> Option<rlx_ir::DType> {
        self.inner.stored_dtype(key)
    }
    fn prewarm(&self, keys: &[&str]) {
        self.inner.prewarm(keys);
    }
    fn arch_hint(&self) -> Option<&str> {
        self.inner.arch_hint()
    }
}

pub(crate) fn with_weight_source<T>(
    cfg: &Qwen4ExpConfig,
    loader: &mut dyn rlx_core::weight_loader::WeightLoader,
    packed: bool,
    f: impl FnOnce(&mut dyn WeightSource) -> Result<T>,
) -> Result<T> {
    if packed {
        let mut inner = rlx_core::flow_bridge::PackedWeightLoaderSource(loader);
        let mut sharded = crate::tp::ShardedExpertWeightSource::new(&mut inner, crate::tp::current());
        let mut src = SplitMergedSource::new(cfg, &mut sharded);
        f(&mut src)
    } else {
        let mut map = rlx_core::weight_map::WeightMap::from_weight_loader_dequant_all(loader)?;
        let mut inner = rlx_core::flow_util::WeightMapSource(&mut map);
        let mut sharded = crate::tp::ShardedExpertWeightSource::new(&mut inner, crate::tp::current());
        let mut src = SplitMergedSource::new(cfg, &mut sharded);
        f(&mut src)
    }
}

/// [`WeightSource`] that reads MTP-block tensors from `primary` and falls
/// back to `fallback` for trunk-shared weights (`output.weight`, `token_embd.weight`).
struct FallbackWeightSource<'a> {
    primary: &'a mut dyn WeightSource,
    fallback: &'a mut dyn WeightSource,
}

impl WeightSource for FallbackWeightSource<'_> {
    fn take(&mut self, key: &str, transpose: bool) -> Result<(Vec<f32>, Vec<usize>)> {
        match self.primary.take(key, transpose) {
            Ok(v) => Ok(v),
            Err(primary_err) => self.fallback.take(key, transpose).map_err(|fallback_err| {
                anyhow::anyhow!(
                    "{primary_err}; fallback source also missed `{key}`: {fallback_err}"
                )
            }),
        }
    }

    fn has(&self, key: &str) -> bool {
        self.primary.has(key) || self.fallback.has(key)
    }

    fn take_packed(&mut self, key: &str) -> Result<Option<rlx_flow::GgufPackedLinear>> {
        match self.primary.take_packed(key) {
            Ok(Some(v)) => Ok(Some(v)),
            Ok(None) if self.primary.stored_dtype(key).is_some() => Ok(None),
            Ok(None) | Err(_) => self.fallback.take_packed(key),
        }
    }

    fn has_packed(&self, key: &str) -> bool {
        self.primary.has_packed(key) || self.fallback.has_packed(key)
    }

    fn take_packed_bank(&mut self, key: &str) -> Result<Option<rlx_flow::GgufPackedBank>> {
        match self.primary.take_packed_bank(key) {
            Ok(Some(v)) => Ok(Some(v)),
            Ok(None) if self.primary.stored_dtype(key).is_some() => Ok(None),
            Ok(None) | Err(_) => self.fallback.take_packed_bank(key),
        }
    }

    fn keys(&self) -> Vec<String> {
        let mut all: std::collections::BTreeSet<String> = self.primary.keys().into_iter().collect();
        all.extend(self.fallback.keys());
        all.into_iter().collect()
    }

    fn stored_dtype(&self, key: &str) -> Option<rlx_ir::DType> {
        self.primary
            .stored_dtype(key)
            .or_else(|| self.fallback.stored_dtype(key))
    }
}

pub(crate) fn host_embeds_for(
    embed_host: Option<&[f32]>,
    vocab_size: usize,
    hidden_size: usize,
    toks: &[u32],
) -> Option<Vec<f32>> {
    embed_host.map(|table| {
        let mut out = Vec::with_capacity(toks.len() * hidden_size);
        for &tok in toks {
            let row = (tok as usize).min(vocab_size.saturating_sub(1));
            let off = row * hidden_size;
            out.extend_from_slice(&table[off..off + hidden_size]);
        }
        out
    })
}

struct MultimodalPrefill<'a> {
    inputs_embeds: &'a [f32],
    ple_token_ids: &'a [u32],
    section_positions: &'a [[usize; 4]],
    next_mrope_pos: usize,
}

impl Qwen4ExpRunner {
    /// Open a GGUF (single file or the first shard of a split) and compile it.
    pub fn open(path: impl AsRef<Path>, opts: RunnerOptions) -> Result<Self> {
        let path = path.as_ref();
        let cfg = Qwen4ExpConfig::from_gguf_path(path)
            .with_context(|| format!("qwen4exp: reading metadata from {path:?}"))?;
        Self::open_with_config(path, cfg, opts)
    }

    /// [`Self::open`] with the config supplied — for a checkpoint whose
    /// metadata needs a correction the loader cannot make for itself.
    pub fn open_with_config(
        path: impl AsRef<Path>,
        cfg: Qwen4ExpConfig,
        opts: RunnerOptions,
    ) -> Result<Self> {
        let path = path.as_ref();
        let cap = Self::resolve_cap(&cfg, &opts)?;
        let scan = resolve_scan(&opts);
        if opts.mtp.is_some() && scan == ScanState::InPlace {
            bail!(
                "qwen4exp: speculative MTP requires ScanState::Portable \
                 (cannot snapshot/rollback ScanState::InPlace)"
            );
        }
        if opts.prefill_only && opts.mtp.is_some() {
            bail!("qwen4exp: --prefill-only cannot be combined with speculative MTP");
        }

        let trunk_output = if opts.mtp.is_some() || opts.skip_lm_head {
            OutputKind::HcResidual
        } else {
            OutputKind::Logits
        };

        let rocm_fused_ops = crate::common::qwen4_rocm_fused_ops_for(opts.device);
        let gpu_qsa_kv_ops = crate::common::qwen4_gpu_qsa_kv_for(opts.device);
        let use_gpu_argmax = opts.argmax_decode
            && opts.mtp.is_none()
            && !opts.skip_lm_head
            && (rocm_fused_ops || opts.device == rlx_runtime::Device::Metal)
            && !rlx_ir::env::flag("RLX_QWEN4_NO_GPU_ARGMAX");
        let gpu_lowered_qsa_kv =
            gpu_qsa_kv_ops && (opts.qsa_long_ctx || opts.kv_quant == KvQuantMode::Int8);
        if opts.prefill_only {
            for &l in &opts.tap_layers {
                if l > cfg.num_hidden_layers {
                    bail!(
                        "qwen4exp: tap capture layer {l} exceeds num_hidden_layers {}",
                        cfg.num_hidden_layers
                    );
                }
            }
            let chunk = opts.prefill_chunk.max(1);
            let scope = next_param_scope(path);
            let pre_single_opts = DecodeStepOpts {
                host_embed: opts.host_embed,
                resident_kv: gpu_lowered_qsa_kv,
                resident_conv: false,
                verify_resident: false,
                lazy_gdn_ring: false,
                argmax_logits: false,
                last_row_logits: chunk > 1 && !opts.skip_lm_head,
                tap_layers: opts.tap_layers.clone(),
                qsa_long_ctx: opts.qsa_long_ctx,
                kv_quant: opts.kv_quant,
            };
            let (embed_host, built) = {
                let mut raw_loader = rlx_core::weight_loader::load_from_path(path_str(path)?)
                    .with_context(|| format!("qwen4exp: opening {path:?}"))?;
                let embed_host = if opts.host_embed {
                    let (emb, shape) = raw_loader
                        .take(EMBED_KEY)
                        .with_context(|| format!("qwen4exp: loading host {EMBED_KEY}"))?;
                    if shape != [cfg.vocab_size, cfg.hidden_size] {
                        bail!(
                            "qwen4exp: {EMBED_KEY} has shape {shape:?}, expected [{}, {}]",
                            cfg.vocab_size,
                            cfg.hidden_size
                        );
                    }
                    Some(emb)
                } else {
                    None
                };
                let built = Self::build(
                    &cfg,
                    raw_loader.as_mut(),
                    opts.packed,
                    cap,
                    chunk,
                    trunk_output,
                    scan,
                    pre_single_opts,
                    crate::common::qwen4_fused_ops_for(opts.device),
                    rocm_fused_ops,
                    gpu_qsa_kv_ops,
                )?;
                (embed_host, built)
            };
            let mut me = Self::assemble_with_graph(cfg, &opts, cap, built, chunk, &scope, true)?;
            me.embed_host = embed_host;
            Self::attach_ple_rows(&mut me, path, &opts)?;
            return Ok(me);
        }
        let resident_kv = if gpu_lowered_qsa_kv {
            true
        } else {
            scan == ScanState::InPlace
                && !opts.qsa_long_ctx
                && opts.kv_quant == KvQuantMode::F32
                && rlx_core::gpu_kv::device_supports_resident_kv_row_feed(opts.device)
        };
        for &l in &opts.tap_layers {
            if l > cfg.num_hidden_layers {
                bail!(
                    "qwen4exp: tap capture layer {l} exceeds num_hidden_layers {}",
                    cfg.num_hidden_layers
                );
            }
        }
        let dec_opts = DecodeStepOpts {
            host_embed: opts.host_embed,
            resident_kv,
            resident_conv: resident_kv,
            verify_resident: false,
            lazy_gdn_ring: false,
            argmax_logits: use_gpu_argmax,
            last_row_logits: false,
            tap_layers: opts.tap_layers.clone(),
            qsa_long_ctx: opts.qsa_long_ctx,
            kv_quant: opts.kv_quant,
        };
        let pre_opts = DecodeStepOpts {
            host_embed: opts.host_embed,
            resident_kv: false,
            resident_conv: false,
            verify_resident: false,
            lazy_gdn_ring: false,
            argmax_logits: false,
            last_row_logits: opts.mtp.is_none() && !opts.skip_lm_head,
            tap_layers: opts.tap_layers.clone(),
            qsa_long_ctx: opts.qsa_long_ctx,
            kv_quant: opts.kv_quant,
        };

        let mut raw_loader = rlx_core::weight_loader::load_from_path(path_str(path)?)
            .with_context(|| format!("qwen4exp: opening {path:?}"))?;
        let mut shared_loader = SharedPackedLoader::new(raw_loader.as_mut());

        let mut me = {
            let embed_host = if opts.host_embed {
                let (emb, shape) = shared_loader
                    .take(EMBED_KEY)
                    .with_context(|| format!("qwen4exp: loading host {EMBED_KEY}"))?;
                if shape != [cfg.vocab_size, cfg.hidden_size] {
                    bail!(
                        "qwen4exp: {EMBED_KEY} has shape {shape:?}, expected [{}, {}]",
                        cfg.vocab_size,
                        cfg.hidden_size
                    );
                }
                Some(emb)
            } else {
                None
            };
            let built = Self::build(
                &cfg,
                &mut shared_loader,
                opts.packed,
                cap,
                1,
                trunk_output,
                scan,
                dec_opts,
                crate::common::qwen4_fused_ops_for(opts.device),
                crate::common::qwen4_rocm_fused_ops_for(opts.device),
                gpu_qsa_kv_ops,
            )?;
            let scope = next_param_scope(path);
            let mut r = Self::assemble(cfg, &opts, cap, built, 1, &scope)?;
            r.embed_host = embed_host;
            r
        };

        if opts.prefill_chunk > 1 {
            let mut owned_pre_loader;
            let pre_loader_ref: &mut dyn rlx_core::weight_loader::WeightLoader = if opts.packed {
                &mut shared_loader
            } else {
                owned_pre_loader = rlx_core::weight_loader::load_from_path(path_str(path)?)
                    .with_context(|| format!("qwen4exp: re-opening {path:?} for prefill"))?;
                owned_pre_loader.as_mut()
            };
            let chunk = opts.prefill_chunk;
            // Chunked prefill runs only a handful of chunks per prompt and its
            // compiled graph lives in a separate arena from decode; keeping it
            // `Portable` lets it return the post-prefill scan state so we can
            // hand it off to an `InPlace` decode graph via `set_param`.
            let (model, layout) = Self::build(
                &me.cfg,
                pre_loader_ref,
                opts.packed,
                cap,
                chunk,
                trunk_output,
                ScanState::Portable,
                pre_opts,
                crate::common::qwen4_fused_ops_for(opts.device),
                crate::common::qwen4_rocm_fused_ops_for(opts.device),
                gpu_qsa_kv_ops,
            )?;
            let compiled = rlx_runtime::with_param_sharing_scope(&me.scope, || {
                compile_built(model, opts.device)
            })?;
            me.prefill = Some(Graph { compiled, chunk });
            me.prefill_layout = Some(layout);
        }

        if let Some(mtp_path) = opts.mtp.as_deref() {
            let mtp_k = opts.mtp_k.max(1);
            let verify_chunk = mtp_k + 1;
            let mtp_cfg = Qwen4ExpConfig::from_gguf_path(mtp_path)
                .with_context(|| format!("qwen4exp: reading MTP metadata from {mtp_path:?}"))?;
            if mtp_cfg.num_nextn_predict_layers == 0 {
                bail!("qwen4exp: MTP checkpoint {mtp_path:?} declares nextn_predict_layers = 0");
            }
            if mtp_cfg.num_hidden_layers != me.cfg.num_hidden_layers
                || mtp_cfg.hidden_size != me.cfg.hidden_size
                || mtp_cfg.vocab_size != me.cfg.vocab_size
                || mtp_cfg.hc_count != me.cfg.hc_count
            {
                bail!(
                    "qwen4exp: MTP checkpoint {mtp_path:?} dimensions \
                     (layers={}, hidden={}, vocab={}, hc={}) do not match trunk \
                     (layers={}, hidden={}, vocab={}, hc={})",
                    mtp_cfg.num_hidden_layers,
                    mtp_cfg.hidden_size,
                    mtp_cfg.vocab_size,
                    mtp_cfg.hc_count,
                    me.cfg.num_hidden_layers,
                    me.cfg.hidden_size,
                    me.cfg.vocab_size,
                    me.cfg.hc_count
                );
            }

            let verify_opts = DecodeStepOpts {
                host_embed: opts.host_embed,
                resident_kv: false,
                resident_conv: false,
                verify_resident: false,
                lazy_gdn_ring: false,
                argmax_logits: false,
                last_row_logits: false,
                tap_layers: Vec::new(),
                qsa_long_ctx: opts.qsa_long_ctx,
                kv_quant: opts.kv_quant,
            };
            let mut owned_verify_loader;
            let verify_loader_ref: &mut dyn rlx_core::weight_loader::WeightLoader = if opts.packed {
                &mut shared_loader
            } else {
                owned_verify_loader = rlx_core::weight_loader::load_from_path(path_str(path)?)
                    .with_context(|| format!("qwen4exp: re-opening {path:?} for MTP verify"))?;
                owned_verify_loader.as_mut()
            };
            let (verify_model, verify_layout) = Self::build(
                &me.cfg,
                verify_loader_ref,
                opts.packed,
                cap,
                verify_chunk,
                OutputKind::HcResidual,
                ScanState::Portable,
                verify_opts,
                crate::common::qwen4_fused_ops_for(opts.device),
                crate::common::qwen4_rocm_fused_ops_for(opts.device),
                gpu_qsa_kv_ops,
            )?;
            let verify_compiled = rlx_runtime::with_param_sharing_scope(&me.scope, || {
                compile_built(verify_model, opts.device)
            })?;

            let mut owned_head1_loader;
            let head1_loader_ref: &mut dyn rlx_core::weight_loader::WeightLoader = if opts.packed {
                &mut shared_loader
            } else {
                owned_head1_loader = rlx_core::weight_loader::load_from_path(path_str(path)?)
                    .with_context(|| format!("qwen4exp: re-opening {path:?} for head(1)"))?;
                owned_head1_loader.as_mut()
            };
            let head1_model = with_weight_source(&me.cfg, head1_loader_ref, opts.packed, |src| {
                build_qwen4exp_head_flow_with(&me.cfg, src, 1)
            })?;
            let head_1 = rlx_runtime::with_param_sharing_scope(&me.scope, || {
                compile_built(head1_model, opts.device)
            })?;

            let mut owned_headv_loader;
            let headv_loader_ref: &mut dyn rlx_core::weight_loader::WeightLoader = if opts.packed {
                &mut shared_loader
            } else {
                owned_headv_loader = rlx_core::weight_loader::load_from_path(path_str(path)?)
                    .with_context(|| {
                        format!("qwen4exp: re-opening {path:?} for head({verify_chunk})")
                    })?;
                owned_headv_loader.as_mut()
            };
            let headv_model = with_weight_source(&me.cfg, headv_loader_ref, opts.packed, |src| {
                build_qwen4exp_head_flow_with(&me.cfg, src, verify_chunk)
            })?;
            let head_verify = rlx_runtime::with_param_sharing_scope(&me.scope, || {
                compile_built(headv_model, opts.device)
            })?;

            let mut mtp_loader =
                rlx_core::weight_loader::GgufLoader::from_file(path_str(mtp_path)?)
                    .with_context(|| format!("qwen4exp: opening MTP weights {mtp_path:?}"))?;
            mtp_loader.include_mtp(true);
            let mut owned_mtp_trunk_loader;
            let mtp_trunk_ref: &mut dyn rlx_core::weight_loader::WeightLoader = if opts.packed {
                &mut shared_loader
            } else {
                owned_mtp_trunk_loader = rlx_core::weight_loader::load_from_path(path_str(path)?)
                    .with_context(|| {
                    format!("qwen4exp: re-opening {path:?} for MTP shared weights")
                })?;
                owned_mtp_trunk_loader.as_mut()
            };
            let mtp_has_next_h = mtp_k > 1;
            let mtp_model =
                with_weight_source(&mtp_cfg, &mut mtp_loader, opts.packed, |mtp_src| {
                    with_weight_source(&me.cfg, mtp_trunk_ref, opts.packed, |trunk_src| {
                        let mut merged = FallbackWeightSource {
                            primary: mtp_src,
                            fallback: trunk_src,
                        };
                        if mtp_has_next_h {
                            build_qwen4exp_mtp_step_flow_with(
                                &mtp_cfg,
                                &mut merged,
                                1,
                                opts.host_embed,
                            )
                        } else {
                            build_qwen4exp_mtp_logits_flow_with(
                                &mtp_cfg,
                                &mut merged,
                                1,
                                opts.host_embed,
                            )
                        }
                    })
                })?;
            let mtp_compiled = rlx_runtime::with_param_sharing_scope(&me.scope, || {
                compile_built(mtp_model, opts.device)
            })?;

            me.mtp = Some(MtpRunner {
                k: mtp_k,
                mtp: mtp_compiled,
                mtp_has_next_h,
                verify: Graph {
                    compiled: verify_compiled,
                    chunk: verify_chunk,
                },
                verify_layout,
                head_1,
                head_verify,
            });
        }

        Self::attach_ple_rows(&mut me, path, &opts)?;
        Ok(me)
    }

    pub(crate) fn open_ple_rows(
        cfg: &Qwen4ExpConfig,
        path: &Path,
        opts: &RunnerOptions,
    ) -> Result<Option<Box<dyn PleRowSource + Send>>> {
        if cfg.ple_layers.is_empty() {
            return Ok(None);
        }
        let hd = cfg.ple_head_dim;
        let open_ple = |p: &Path| -> Result<Box<dyn PleRowSource + Send>> {
            if opts.ple_ram_resident {
                Ok(Box::new(RamPleRows::open(p, hd)?))
            } else {
                Ok(Box::new(GgufPleRows::open(p, hd)?))
            }
        };
        match opts.ple_table.as_deref() {
            Some(explicit) => Ok(Some(open_ple(explicit).with_context(|| {
                format!("qwen4exp: opening the n-gram table at {explicit:?}")
            })?)),
            None => {
                if let Ok(rows) = open_ple(path) {
                    Ok(Some(rows))
                } else if let Some(sibling) = discover_split_ple_shard(path, hd) {
                    Ok(Some(open_ple(&sibling).with_context(|| {
                        format!("qwen4exp: opening sibling n-gram shard {sibling:?}")
                    })?))
                } else {
                    Ok(None)
                }
            }
        }
    }

    pub(crate) fn attach_ple_rows(me: &mut Self, path: &Path, opts: &RunnerOptions) -> Result<()> {
        // The table is 11.5–28 GB and only n_heads rows are wanted per step,
        // so it is never a graph parameter — attach a lazy or RAM-resident
        // reader over it instead.
        if !me.ple_modules.is_empty() {
            me.ple = Self::open_ple_rows(&me.cfg, path, opts)?;
        }
        Ok(())
    }

    /// Build from a caller-held [`WeightSource`] — one graph, so
    /// [`RunnerOptions::prefill_chunk`] must be 1. For synthetic weights and
    /// for callers that already hold a loader.
    pub fn from_source(
        cfg: Qwen4ExpConfig,
        weights: &mut dyn WeightSource,
        opts: RunnerOptions,
    ) -> Result<Self> {
        if opts.mtp.is_some() {
            bail!(
                "qwen4exp: RunnerOptions::mtp requires `Qwen4ExpRunner::open` \
                 (needs additional verify, head, and MTP graphs)"
            );
        }
        if !opts.prefill_only && opts.prefill_chunk > 1 {
            bail!(
                "qwen4exp: prefill_chunk = {} needs a second graph, and building \
                 one consumes a second copy of the weights; use `open`, which \
                 can re-read the file",
                opts.prefill_chunk
            );
        }
        let chunk = if opts.prefill_only {
            opts.prefill_chunk.max(1)
        } else {
            1
        };
        let cap = Self::resolve_cap(&cfg, &opts)?;
        let scan = resolve_scan(&opts);
        let gpu_qsa_kv_ops = crate::common::qwen4_gpu_qsa_kv_for(opts.device);
        let gpu_lowered_qsa_kv =
            gpu_qsa_kv_ops && (opts.qsa_long_ctx || opts.kv_quant == KvQuantMode::Int8);
        let resident_kv = if gpu_lowered_qsa_kv {
            true
        } else if opts.prefill_only {
            false
        } else {
            scan == ScanState::InPlace
                && !opts.qsa_long_ctx
                && opts.kv_quant == KvQuantMode::F32
                && rlx_core::gpu_kv::device_supports_resident_kv_row_feed(opts.device)
        };
        let embed_host = if opts.host_embed {
            let (emb, _) = weights.take("token_embd.weight", false)?;
            Some(emb)
        } else {
            None
        };
        for &l in &opts.tap_layers {
            if l > cfg.num_hidden_layers {
                bail!(
                    "qwen4exp: tap capture layer {l} exceeds num_hidden_layers {}",
                    cfg.num_hidden_layers
                );
            }
        }
        let mut sharded = crate::tp::ShardedExpertWeightSource::new(weights, crate::tp::current());
        let mut split = SplitMergedSource::new(&cfg, &mut sharded);
        let trunk_output = if opts.skip_lm_head {
            OutputKind::HcResidual
        } else {
            OutputKind::Logits
        };
        let built = build_qwen4exp_step_flow_with_gpu_ops(
            &cfg,
            &mut split,
            cap,
            chunk,
            trunk_output,
            scan,
            DecodeStepOpts {
                host_embed: opts.host_embed,
                resident_kv,
                resident_conv: resident_kv,
                verify_resident: false,
                lazy_gdn_ring: false,
                argmax_logits: false,
                last_row_logits: opts.prefill_only && chunk > 1 && !opts.skip_lm_head,
                tap_layers: opts.tap_layers.clone(),
                qsa_long_ctx: opts.qsa_long_ctx,
                kv_quant: opts.kv_quant,
            },
            crate::common::qwen4_fused_ops_for(opts.device),
            crate::common::qwen4_rocm_fused_ops_for(opts.device),
            gpu_qsa_kv_ops,
        )?;
        let scope = next_param_scope(Path::new("source"));
        let mut runner = Self::assemble_with_graph(
            cfg,
            &opts,
            cap,
            built,
            chunk,
            &scope,
            opts.prefill_only,
        )?;
        runner.embed_host = embed_host;
        Ok(runner)
    }

    /// Like [`Self::from_source`], with a second source for the chunked
    /// prefill graph.
    ///
    /// Building a graph consumes the weights out of its source, so a caller
    /// that wants chunked prefill has to provide them twice — and pays for a
    /// second resident copy. [`Self::open`] does this for you by re-reading the
    /// file.
    pub fn from_sources(
        cfg: Qwen4ExpConfig,
        decode_weights: &mut dyn WeightSource,
        prefill_weights: &mut dyn WeightSource,
        opts: RunnerOptions,
    ) -> Result<Self> {
        if opts.mtp.is_some() {
            bail!(
                "qwen4exp: RunnerOptions::mtp requires `Qwen4ExpRunner::open` \
                 (needs additional verify, head, and MTP graphs)"
            );
        }
        let chunk = opts.prefill_chunk;
        if chunk < 2 {
            bail!("qwen4exp: from_sources is for prefill_chunk >= 2; use from_source");
        }
        let cap = Self::resolve_cap(&cfg, &opts)?;
        let scan = resolve_scan(&opts);
        let gpu_qsa_kv_ops = crate::common::qwen4_gpu_qsa_kv_for(opts.device);
        let gpu_lowered_qsa_kv =
            gpu_qsa_kv_ops && (opts.qsa_long_ctx || opts.kv_quant == KvQuantMode::Int8);
        let resident_kv = if gpu_lowered_qsa_kv {
            true
        } else {
            scan == ScanState::InPlace
                && !opts.qsa_long_ctx
                && opts.kv_quant == KvQuantMode::F32
                && rlx_core::gpu_kv::device_supports_resident_kv_row_feed(opts.device)
        };
        let embed_host = if opts.host_embed {
            let (emb, _) = decode_weights.take("token_embd.weight", false)?;
            Some(emb)
        } else {
            None
        };
        for &l in &opts.tap_layers {
            if l > cfg.num_hidden_layers {
                bail!(
                    "qwen4exp: tap capture layer {l} exceeds num_hidden_layers {}",
                    cfg.num_hidden_layers
                );
            }
        }
        let mut sharded_dec =
            crate::tp::ShardedExpertWeightSource::new(decode_weights, crate::tp::current());
        let mut split_dec = SplitMergedSource::new(&cfg, &mut sharded_dec);
        let fused_gpu_ops = crate::common::qwen4_fused_ops_for(opts.device);
        let rocm_fused_ops = crate::common::qwen4_rocm_fused_ops_for(opts.device);
        let trunk_output = if opts.skip_lm_head {
            OutputKind::HcResidual
        } else {
            OutputKind::Logits
        };
        let decode = build_qwen4exp_step_flow_with_gpu_ops(
            &cfg,
            &mut split_dec,
            cap,
            1,
            trunk_output,
            scan,
            DecodeStepOpts {
                host_embed: opts.host_embed,
                resident_kv,
                resident_conv: resident_kv,
                verify_resident: false,
                lazy_gdn_ring: false,
                argmax_logits: false,
                last_row_logits: false,
                tap_layers: opts.tap_layers.clone(),
                qsa_long_ctx: opts.qsa_long_ctx,
                kv_quant: opts.kv_quant,
            },
            fused_gpu_ops,
            rocm_fused_ops,
            gpu_qsa_kv_ops,
        )?;
        let mut sharded_pre =
            crate::tp::ShardedExpertWeightSource::new(prefill_weights, crate::tp::current());
        let mut split_pre = SplitMergedSource::new(&cfg, &mut sharded_pre);
        let (pmodel, plarge) = build_qwen4exp_step_flow_with_gpu_ops(
            &cfg,
            &mut split_pre,
            cap,
            chunk,
            trunk_output,
            ScanState::Portable,
            DecodeStepOpts {
                host_embed: opts.host_embed,
                resident_kv: false,
                resident_conv: false,
                verify_resident: false,
                lazy_gdn_ring: false,
                argmax_logits: false,
                last_row_logits: !opts.skip_lm_head,
                tap_layers: opts.tap_layers.clone(),
                qsa_long_ctx: opts.qsa_long_ctx,
                kv_quant: opts.kv_quant,
            },
            fused_gpu_ops,
            rocm_fused_ops,
            gpu_qsa_kv_ops,
        )?;
        let scope = next_param_scope(Path::new("sources"));
        let mut me = Self::assemble(cfg, &opts, cap, decode, 1, &scope)?;
        me.embed_host = embed_host;
        let compiled = rlx_runtime::with_param_sharing_scope(&me.scope, || {
            compile_built(pmodel, opts.device)
        })?;
        me.prefill = Some(Graph { compiled, chunk });
        me.prefill_layout = Some(plarge);
        Ok(me)
    }

    /// Supply the n-gram row source this model's PLE layer reads.
    pub fn with_ple_rows(mut self, rows: Box<dyn PleRowSource + Send>) -> Self {
        self.ple = Some(rows);
        self
    }

    pub(crate) fn ple_mut(&mut self) -> Option<&mut (dyn PleRowSource + Send)> {
        match self.ple.as_deref_mut() {
            Some(r) => Some(r),
            None => None,
        }
    }

    pub(crate) fn take_ple(&mut self) -> Option<Box<dyn PleRowSource + Send>> {
        self.ple.take()
    }

    pub(crate) fn set_ple(&mut self, ple: Option<Box<dyn PleRowSource + Send>>) {
        self.ple = ple;
    }

    pub(crate) fn embed_host(&self) -> Option<&[f32]> {
        self.embed_host.as_deref()
    }

    pub(crate) fn take_embed_host(&mut self) -> Option<Vec<f32>> {
        self.embed_host.take()
    }

    pub(crate) fn set_embed_host(&mut self, emb: Option<Vec<f32>>) {
        self.embed_host = emb;
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open_prefill_shared(
        cfg: Qwen4ExpConfig,
        opts: &RunnerOptions,
        cap: usize,
        loader: &mut dyn rlx_core::weight_loader::WeightLoader,
        scope: &str,
    ) -> Result<Self> {
        let chunk = opts.prefill_chunk.max(1);
        let pre_opts = DecodeStepOpts {
            host_embed: opts.host_embed,
            resident_kv: false,
            resident_conv: false,
            verify_resident: false,
            lazy_gdn_ring: false,
            argmax_logits: false,
            last_row_logits: chunk > 1 && !opts.skip_lm_head,
            tap_layers: opts.tap_layers.clone(),
            qsa_long_ctx: false,
            kv_quant: KvQuantMode::F32,
        };
        let built = Self::build(
            &cfg,
            loader,
            opts.packed,
            cap,
            chunk,
            OutputKind::Logits,
            ScanState::Portable,
            pre_opts,
            crate::common::qwen4_fused_ops_for(opts.device),
            crate::common::qwen4_rocm_fused_ops_for(opts.device),
            false,
        )?;
        let mut pre_runner_opts = opts.clone();
        pre_runner_opts.scan = Some(ScanState::Portable);
        pre_runner_opts.prefill_only = true;
        pre_runner_opts.qsa_long_ctx = false;
        pre_runner_opts.kv_quant = KvQuantMode::F32;
        Self::assemble_with_graph(cfg, &pre_runner_opts, cap, built, chunk, scope, true)
    }

    pub fn config(&self) -> &Qwen4ExpConfig {
        &self.cfg
    }

    pub fn device(&self) -> Device {
        self.device
    }

    /// Positions already in the cache.
    pub fn position(&self) -> usize {
        self.consumed
    }

    /// Token ids accumulated in the live session (`tokens.len() == position()`).
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// Next M-RoPE `t` position (diverges from [`Self::position`] after images).
    pub fn mrope_position(&self) -> usize {
        self.mrope_pos
    }

    pub fn has_host_embed(&self) -> bool {
        self.embed_host.is_some()
    }

    /// How many positions this runner can hold.
    pub fn capacity(&self) -> usize {
        self.cap
    }

    /// Whether speculative MTP drafting is enabled on this runner.
    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// Configured speculative draft horizon `K` (`0` when MTP is disabled).
    pub fn mtp_k(&self) -> usize {
        self.mtp.as_ref().map(|m| m.k).unwrap_or(0)
    }

    /// Per-token host traffic for the recurrent state, in bytes. `0` once the
    /// scan is [`ScanState::InPlace`].
    pub fn state_bytes(&self) -> usize {
        self.session.state_bytes()
    }

    /// Host-side attention K/V cache footprint in bytes across all indexed layers.
    pub fn kv_cache_bytes(&self) -> usize {
        self.session.kv_cache_bytes()
    }

    /// Cumulative PLE lookup & transfer telemetry.
    pub fn ple_telemetry(&self) -> PleTelemetry {
        let mut tel = self.ple.as_ref().map(|p| p.telemetry()).unwrap_or_default();
        if tel.bytes_transferred == 0 {
            tel.bytes_transferred = self.ple_bytes_transferred;
        }
        tel
    }

    /// Total f32 PLE embedding bytes transferred into step graph inputs so far.
    pub fn ple_bytes_transferred(&self) -> u64 {
        self.ple_bytes_transferred
    }

    /// Greedy argmax token predicted at the end of the most recent prefill or
    /// decode step (or restored from an imported `RLXQ4SN1` snapshot).
    pub fn pending_anchor(&self) -> Option<u32> {
        self.last_argmax_token
    }

    /// Last full logits vector when available (restored or captured).
    pub fn last_logits(&self) -> Option<&[f32]> {
        self.last_logits.as_deref()
    }

    /// Trailing captured target hidden-state taps `(data, start_pos, tap_width)`.
    pub fn captured_taps(&self) -> (&[f32], usize, usize) {
        (
            self.captured_taps.as_slice(),
            self.captured_taps_start_pos,
            self.tap_width,
        )
    }

    /// Diagnostic `(prefill_graph_calls, decode_graph_calls)` counts.
    pub fn graph_call_counts(&self) -> (u64, u64) {
        (self.prefill_graph_calls, self.decode_graph_calls)
    }

    /// Reset diagnostic graph-call counters.
    pub fn reset_graph_call_counts(&mut self) {
        self.prefill_graph_calls = 0;
        self.decode_graph_calls = 0;
    }

    /// Clear the cache, the n-gram history, and any on-device GDN scan state.
    pub fn reset(&mut self) -> Result<()> {
        if self.scan == ScanState::InPlace {
            let scan_w = self.cfg.n_v_heads() * self.cfg.ssm_state_size * self.cfg.ssm_state_size;
            if scan_w > 0 && !self.names.gdn.is_empty() {
                let zeros = vec![0.0f32; scan_w];
                for [_, scan_name] in &self.names.gdn {
                    if let Some(ref mut dec) = self.decode {
                        dec.compiled.set_param(scan_name, &zeros);
                    }
                    if self.prefill_only
                        && let Some(ref mut pre) = self.prefill
                    {
                        pre.compiled.set_param(scan_name, &zeros);
                    }
                }
            }
        }
        if let Some(rows) = self.ple.as_mut() {
            rows.reset_prefetch();
        }
        let reset_chunk = if self.prefill_only {
            self.prefill.as_ref().map(|g| g.chunk).unwrap_or(1)
        } else {
            1
        };
        self.session = if reset_chunk == 1 {
            DecodeSession::new(&self.cfg, self.layout.clone(), self.cap)
        } else {
            DecodeSession::with_chunk(&self.cfg, self.layout.clone(), self.cap, reset_chunk)
        };
        self.consumed = 0;
        self.mrope_pos = 0;
        self.tokens.clear();
        self.ple_bytes_transferred = 0;
        self.kv_handles_dirty = true;
        self.conv_handles_dirty = true;
        self.prefill_kv_dirty = true;
        self.last_hc = None;
        self.captured_taps.clear();
        self.captured_taps_start_pos = 0;
        self.last_argmax_token = None;
        self.last_logits = None;
        Ok(())
    }

    /// Capture the current decode position and [`DecodeSession`] state for rollback.
    pub fn snapshot(&self) -> Result<RunnerSnapshot> {
        Ok(RunnerSnapshot {
            session: self.session.snapshot()?,
            consumed: self.consumed,
            mrope_pos: self.mrope_pos,
            tokens: self.tokens.clone(),
            last_hc: self.last_hc.clone(),
            captured_taps: self.captured_taps.clone(),
            captured_taps_start_pos: self.captured_taps_start_pos,
            last_argmax_token: self.last_argmax_token,
            last_logits: self.last_logits.clone(),
        })
    }

    /// Rewind this runner and its [`DecodeSession`] back to `snap`.
    pub fn rollback(&mut self, snap: &RunnerSnapshot) {
        self.session.rollback(&snap.session);
        self.consumed = snap.consumed;
        self.mrope_pos = snap.mrope_pos;
        self.tokens.clone_from(&snap.tokens);
        self.last_hc = snap.last_hc.clone();
        self.captured_taps.clone_from(&snap.captured_taps);
        self.captured_taps_start_pos = snap.captured_taps_start_pos;
        self.last_argmax_token = snap.last_argmax_token;
        self.last_logits.clone_from(&snap.last_logits);
        self.kv_handles_dirty = true;
        self.conv_handles_dirty = true;
    }

    /// Export this runner's full session state (KV prefix slice, GDN conv+scan,
    /// PLE conv+n-gram history, MTP residual, and token history) into a
    /// [`SessionSnapshot`], reusing `recycle` buffers when provided.
    ///
    /// Returns `None` when no tokens have been consumed or when the runner uses
    /// non-portable on-device scan / resident handles.
    fn borrow_in_place_gdn_scans(&self) -> Option<Vec<&[f32]>> {
        let g = self.prefill.as_ref().or(self.decode.as_ref())?;
        let mut scans = Vec::with_capacity(self.names.gdn.len());
        for [_, scan_name] in &self.names.gdn {
            let scan = g.compiled.read_gpu_handle_f32_slice(scan_name)?;
            if scan.is_empty() {
                return None;
            }
            scans.push(scan);
        }
        Some(scans)
    }

    fn read_in_place_gdn_scans(&self) -> Option<Vec<Vec<f32>>> {
        let g = self.prefill.as_ref().or(self.decode.as_ref())?;
        let mut scans = Vec::with_capacity(self.names.gdn.len());
        for [_, scan_name] in &self.names.gdn {
            let scan = g.compiled.read_gpu_handle(scan_name)?;
            if scan.is_empty() {
                return None;
            }
            scans.push(scan);
        }
        Some(scans)
    }

    pub fn export_session_into(&self, recycle: &mut Vec<Vec<f32>>) -> Option<SessionSnapshot> {
        if !self.supports_session_snapshot()
            || self.consumed == 0
            || self.tokens.len() != self.consumed
        {
            return None;
        }
        let n = self.consumed;
        let kv_w = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let span = n * kv_w;
        let n_attn = self.names.attn.len();
        let gpu_qsa_export = self.layout.gpu_lowered_qsa_kv && self.layout.kv_quant == KvQuantMode::F32;
        let mut layers_k = Vec::with_capacity(n_attn);
        let mut layers_v = Vec::with_capacity(n_attn);
        for ai in 0..n_attn {
            if gpu_qsa_export {
                let pre = self.prefill.as_ref()?;
                let mut k = pre.compiled.read_gpu_handle(&self.names.attn[ai][0])?;
                let mut v = pre.compiled.read_gpu_handle(&self.names.attn[ai][1])?;
                if k.len() < span || v.len() < span {
                    return None;
                }
                k.truncate(span);
                v.truncate(span);
                layers_k.push(k);
                layers_v.push(v);
            } else {
                let (k_src, v_src) = self.session.attn_cache(ai);
                if k_src.len() < span || v_src.len() < span {
                    return None;
                }
                layers_k.push(crate::decode::take_f32_buf(recycle, &k_src[..span]));
                layers_v.push(crate::decode::take_f32_buf(recycle, &v_src[..span]));
            }
        }

        let n_gdn = self.names.gdn.len();
        let n_ple = self.names.ple.len();
        let in_place_scans = if self.scan == ScanState::InPlace {
            Some(self.read_in_place_gdn_scans()?)
        } else {
            None
        };
        let qsa_extra = usize::from(gpu_qsa_export && self.layout.qsa_long_ctx) * n_attn * 2;
        let mut tensors = Vec::with_capacity(
            n_gdn * 2 + n_ple + qsa_extra + usize::from(self.last_hc.is_some()),
        );
        if gpu_qsa_export && self.layout.qsa_long_ctx {
            let pre = self.prefill.as_ref()?;
            let r = self.cfg.indexer_compress_ratio.max(1);
            let p_past = n / r;
            let hd_idx = self.cfg.indexer_head_dim;
            let pooled_span = p_past * hd_idx;
            let tail_span = r.saturating_sub(1) * hd_idx;
            for ai in 0..n_attn {
                if pooled_span > 0 {
                    let mut pooled = pre
                        .compiled
                        .read_gpu_handle(&self.names.idx_pooled[ai])?;
                    if pooled.len() < pooled_span {
                        return None;
                    }
                    pooled.truncate(pooled_span);
                    tensors.push((format!("attn.{ai}.idx_pooled"), pooled));
                }
                if tail_span > 0 {
                    let mut tail = pre
                        .compiled
                        .read_gpu_handle(&self.names.idx_tail[ai])?;
                    if tail.len() < tail_span {
                        return None;
                    }
                    tail.truncate(tail_span);
                    tensors.push((format!("attn.{ai}.idx_tail"), tail));
                }
            }
        }
        for gi in 0..n_gdn {
            let conv = self.session.gdn_conv(gi);
            let scan: Vec<f32> = match in_place_scans.as_ref() {
                Some(scans) => crate::decode::take_f32_buf(recycle, &scans[gi]),
                None => {
                    let s = self.session.gdn_scan(gi);
                    if s.is_empty() {
                        return None;
                    }
                    crate::decode::take_f32_buf(recycle, s)
                }
            };
            tensors.push((
                format!("gdn.{gi}.conv"),
                crate::decode::take_f32_buf(recycle, conv),
            ));
            tensors.push((format!("gdn.{gi}.scan"), scan));
        }
        for pi in 0..n_ple {
            let ple = self.session.ple_conv(pi);
            tensors.push((
                format!("ple.{pi}.conv"),
                crate::decode::take_f32_buf(recycle, ple),
            ));
        }
        if let Some(ref hc) = self.last_hc {
            tensors.push((
                "last_hc".to_string(),
                crate::decode::take_f32_buf(recycle, hc),
            ));
        }

        let mut scalars = vec![
            ("consumed".to_string(), n as u64),
            ("mrope_pos".to_string(), self.mrope_pos as u64),
        ];
        if let Some(tok) = self.last_argmax_token {
            scalars.push(("last_argmax_token".to_string(), tok as u64));
        }
        if self.tap_width > 0 && !self.captured_taps.is_empty() {
            let rows = self.captured_taps.len() / self.tap_width;
            if rows > 0 && rows * self.tap_width == self.captured_taps.len() {
                tensors.push((
                    "dflash.taps".to_string(),
                    crate::decode::take_f32_buf(recycle, &self.captured_taps),
                ));
                scalars.push(("dflash.taps.rows".to_string(), rows as u64));
                scalars.push(("dflash.taps.width".to_string(), self.tap_width as u64));
                scalars.push((
                    "dflash.taps.start_pos".to_string(),
                    self.captured_taps_start_pos as u64,
                ));
            }
        }
        let export_logits = rlx_ir::env::flag("RLX_SESSION_EXPORT_LOGITS")
            .then(|| self.last_logits.clone())
            .flatten();

        let extra = SessionExtraState {
            tensors,
            u32_vecs: vec![(
                "ple.history".to_string(),
                self.session.ngram_history().to_vec(),
            )],
            scalars,
            last_logits: export_logits,
        };
        Some(SessionSnapshot::with_extra(
            rlx_runtime::kv_cache::LayerKvCache {
                past_len: n,
                layers_k,
                layers_v,
                layers_kv_base: vec![0; n_attn],
            },
            self.tokens.clone(),
            extra,
        ))
    }

    /// Whether [`Self::export_session`] / [`Self::restore_session`] can snapshot state.
    pub fn supports_session_snapshot(&self) -> bool {
        let base_ok = (self.scan == ScanState::Portable
            || (self.prefill_only && self.scan == ScanState::InPlace))
            && !self.layout.resident_conv;
        if !base_ok {
            return false;
        }
        if self.layout.resident_kv {
            self.prefill_only
                && self.layout.gpu_lowered_qsa_kv
                && self.layout.kv_quant == KvQuantMode::F32
                && self.prefill.is_some()
        } else {
            true
        }
    }

    fn export_wire_inner(
        &self,
        include_taps: bool,
        fmt: SnapshotWireFormat,
        out: &mut Vec<u8>,
    ) -> Option<usize> {
        if !self.supports_session_snapshot()
            || self.consumed == 0
            || self.tokens.len() != self.consumed
        {
            return None;
        }
        let n = self.consumed;
        let kv_w = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let span = n * kv_w;
        let n_attn = self.names.attn.len();
        let gpu_qsa_export = self.layout.gpu_lowered_qsa_kv && self.layout.kv_quant == KvQuantMode::F32;
        let mut kv_borrowed: Vec<&[f32]> = Vec::new();
        let mut kv_owned: Vec<Vec<f32>> = Vec::new();
        let mut kv_is_borrowed = true;
        let mut qsa_names: Vec<String> = Vec::new();
        let mut qsa_borrowed: Vec<&[f32]> = Vec::new();
        let mut qsa_owned: Vec<Vec<f32>> = Vec::new();
        let mut qsa_is_borrowed = true;

        if gpu_qsa_export {
            let pre = self.prefill.as_ref()?;
            // Try zero-copy borrow across all attention layers first (unified memory).
            kv_borrowed.reserve(n_attn * 2);
            for ai in 0..n_attn {
                if let (Some(k_sl), Some(v_sl)) = (
                    pre.compiled.read_gpu_handle_f32_slice(&self.names.attn[ai][0]),
                    pre.compiled.read_gpu_handle_f32_slice(&self.names.attn[ai][1]),
                ) {
                    if k_sl.len() < span || v_sl.len() < span {
                        return None;
                    }
                    kv_borrowed.push(&k_sl[..span]);
                    kv_borrowed.push(&v_sl[..span]);
                } else {
                    kv_is_borrowed = false;
                    kv_borrowed.clear();
                    break;
                }
            }
            if !kv_is_borrowed {
                kv_owned.reserve(n_attn * 2);
                for ai in 0..n_attn {
                    let mut k = pre.compiled.read_gpu_handle(&self.names.attn[ai][0])?;
                    let mut v = pre.compiled.read_gpu_handle(&self.names.attn[ai][1])?;
                    if k.len() < span || v.len() < span {
                        return None;
                    }
                    k.truncate(span);
                    v.truncate(span);
                    kv_owned.push(k);
                    kv_owned.push(v);
                }
            }
            if self.layout.qsa_long_ctx {
                let r = self.cfg.indexer_compress_ratio.max(1);
                let p_past = n / r;
                let hd_idx = self.cfg.indexer_head_dim;
                let pooled_span = p_past * hd_idx;
                let tail_span = r.saturating_sub(1) * hd_idx;
                qsa_names.reserve(n_attn * 2);
                qsa_borrowed.reserve(n_attn * 2);
                for ai in 0..n_attn {
                    if pooled_span > 0 {
                        if let Some(sl) = pre
                            .compiled
                            .read_gpu_handle_f32_slice(&self.names.idx_pooled[ai])
                        {
                            if sl.len() < pooled_span {
                                return None;
                            }
                            qsa_borrowed.push(&sl[..pooled_span]);
                        } else {
                            qsa_is_borrowed = false;
                            qsa_borrowed.clear();
                            break;
                        }
                    }
                    if tail_span > 0 {
                        if let Some(sl) = pre
                            .compiled
                            .read_gpu_handle_f32_slice(&self.names.idx_tail[ai])
                        {
                            if sl.len() < tail_span {
                                return None;
                            }
                            qsa_borrowed.push(&sl[..tail_span]);
                        } else {
                            qsa_is_borrowed = false;
                            qsa_borrowed.clear();
                            break;
                        }
                    }
                }
                if !qsa_is_borrowed {
                    qsa_owned.reserve(n_attn * 2);
                    for ai in 0..n_attn {
                        if pooled_span > 0 {
                            let mut pooled = pre
                                .compiled
                                .read_gpu_handle(&self.names.idx_pooled[ai])?;
                            if pooled.len() < pooled_span {
                                return None;
                            }
                            pooled.truncate(pooled_span);
                            qsa_owned.push(pooled);
                        }
                        if tail_span > 0 {
                            let mut tail = pre
                                .compiled
                                .read_gpu_handle(&self.names.idx_tail[ai])?;
                            if tail.len() < tail_span {
                                return None;
                            }
                            tail.truncate(tail_span);
                            qsa_owned.push(tail);
                        }
                    }
                }
                for ai in 0..n_attn {
                    if pooled_span > 0 {
                        qsa_names.push(format!("attn.{ai}.idx_pooled"));
                    }
                    if tail_span > 0 {
                        qsa_names.push(format!("attn.{ai}.idx_tail"));
                    }
                }
            }
        }

        let mut layers_k: Vec<&[f32]> = Vec::with_capacity(n_attn);
        let mut layers_v: Vec<&[f32]> = Vec::with_capacity(n_attn);
        if gpu_qsa_export {
            if kv_is_borrowed {
                for ai in 0..n_attn {
                    layers_k.push(kv_borrowed[ai * 2]);
                    layers_v.push(kv_borrowed[ai * 2 + 1]);
                }
            } else {
                for ai in 0..n_attn {
                    layers_k.push(kv_owned[ai * 2].as_slice());
                    layers_v.push(kv_owned[ai * 2 + 1].as_slice());
                }
            }
        } else {
            for ai in 0..n_attn {
                let (k_src, v_src) = self.session.attn_cache(ai);
                if k_src.len() < span || v_src.len() < span {
                    return None;
                }
                layers_k.push(&k_src[..span]);
                layers_v.push(&v_src[..span]);
            }
        }
        let layers_kv_base = vec![0usize; n_attn];

        let n_gdn = self.names.gdn.len();
        let n_ple = self.names.ple.len();
        let mut in_place_borrowed: Option<Vec<&[f32]>> = None;
        let mut in_place_owned: Option<Vec<Vec<f32>>> = None;
        if self.scan == ScanState::InPlace {
            if let Some(borrowed) = self.borrow_in_place_gdn_scans() {
                in_place_borrowed = Some(borrowed);
            } else {
                in_place_owned = Some(self.read_in_place_gdn_scans()?);
            }
        }
        let mut tensor_names: Vec<String> = Vec::with_capacity(
            n_gdn * 2 + n_ple + qsa_names.len() + usize::from(self.last_hc.is_some()) + 1,
        );
        let mut tensor_slices: Vec<&[f32]> = Vec::with_capacity(tensor_names.capacity());
        if !qsa_names.is_empty() {
            if qsa_is_borrowed {
                for (nm, sl) in qsa_names.into_iter().zip(qsa_borrowed.into_iter()) {
                    tensor_names.push(nm);
                    tensor_slices.push(sl);
                }
            } else {
                for (nm, vec) in qsa_names.into_iter().zip(qsa_owned.iter()) {
                    tensor_names.push(nm);
                    tensor_slices.push(vec.as_slice());
                }
            }
        }
        for gi in 0..n_gdn {
            let conv = self.session.gdn_conv(gi);
            let scan = if let Some(scans) = in_place_borrowed.as_ref() {
                scans[gi]
            } else if let Some(scans) = in_place_owned.as_ref() {
                scans[gi].as_slice()
            } else {
                let s = self.session.gdn_scan(gi);
                if s.is_empty() {
                    return None;
                }
                s
            };
            tensor_names.push(format!("gdn.{gi}.conv"));
            tensor_slices.push(conv);
            tensor_names.push(format!("gdn.{gi}.scan"));
            tensor_slices.push(scan);
        }
        for pi in 0..n_ple {
            let ple = self.session.ple_conv(pi);
            tensor_names.push(format!("ple.{pi}.conv"));
            tensor_slices.push(ple);
        }
        if let Some(ref hc) = self.last_hc {
            tensor_names.push("last_hc".to_string());
            tensor_slices.push(hc.as_slice());
        }

        let mut scalars: Vec<(&str, u64)> = Vec::with_capacity(6);
        scalars.push(("consumed", n as u64));
        scalars.push(("mrope_pos", self.mrope_pos as u64));
        if let Some(tok) = self.last_argmax_token {
            scalars.push(("last_argmax_token", tok as u64));
        }
        if include_taps && self.tap_width > 0 && !self.captured_taps.is_empty() {
            let rows = self.captured_taps.len() / self.tap_width;
            if rows > 0 && rows * self.tap_width == self.captured_taps.len() {
                tensor_names.push("dflash.taps".to_string());
                tensor_slices.push(self.captured_taps.as_slice());
                scalars.push(("dflash.taps.rows", rows as u64));
                scalars.push(("dflash.taps.width", self.tap_width as u64));
                scalars.push(("dflash.taps.start_pos", self.captured_taps_start_pos as u64));
            }
        }
        let extra_tensors: Vec<(&str, &[f32])> = tensor_names
            .iter()
            .zip(tensor_slices.iter().copied())
            .map(|(k, v)| (k.as_str(), v))
            .collect();
        let u32_vecs = [("ple.history", self.session.ngram_history())];
        let last_logits = rlx_ir::env::flag("RLX_SESSION_EXPORT_LOGITS")
            .then(|| self.last_logits.as_deref())
            .flatten();

        let parts = SessionWireExportParts {
            past_len: n,
            layers_k: &layers_k,
            layers_v: &layers_v,
            layers_kv_base: &layers_kv_base,
            tokens: &self.tokens,
            extra_tensors: &extra_tensors,
            u32_vecs: &u32_vecs,
            scalars: &scalars,
            last_logits,
            has_extra: true,
        };
        Some(SessionSnapshot::write_wire_parts_into(&parts, fmt, out))
    }

    /// Zero-copy serialize this runner's full session directly into `out`.
    pub fn export_session_wire_into(
        &self,
        fmt: SnapshotWireFormat,
        out: &mut Vec<u8>,
    ) -> Option<usize> {
        self.export_wire_inner(true, fmt, out)
    }

    /// Zero-copy serialize only captured `dflash.taps` and token history for pipelined push.
    pub fn export_taps_preseed_wire_into(
        &self,
        fmt: SnapshotWireFormat,
        out: &mut Vec<u8>,
    ) -> Option<usize> {
        if !self.supports_session_snapshot()
            || self.consumed == 0
            || self.tokens.len() != self.consumed
            || self.tap_width == 0
            || self.captured_taps.is_empty()
        {
            return None;
        }
        let rows = self.captured_taps.len() / self.tap_width;
        if rows == 0 || rows * self.tap_width != self.captured_taps.len() {
            return None;
        }
        let extra_tensors = [("dflash.taps", self.captured_taps.as_slice())];
        let scalars = [
            ("dflash.taps.rows", rows as u64),
            ("dflash.taps.width", self.tap_width as u64),
            ("dflash.taps.start_pos", self.captured_taps_start_pos as u64),
        ];
        let parts = SessionWireExportParts {
            past_len: self.consumed,
            layers_k: &[],
            layers_v: &[],
            layers_kv_base: &[],
            tokens: &self.tokens,
            extra_tensors: &extra_tensors,
            u32_vecs: &[],
            scalars: &scalars,
            last_logits: None,
            has_extra: true,
        };
        Some(SessionSnapshot::write_wire_parts_into(&parts, fmt, out))
    }

    /// Zero-copy serialize session without `dflash.taps` after [`Self::export_taps_preseed_wire_into`].
    pub fn export_session_wire_without_taps_into(
        &self,
        fmt: SnapshotWireFormat,
        out: &mut Vec<u8>,
    ) -> Option<usize> {
        self.export_wire_inner(false, fmt, out)
    }

    /// Export this runner's full session state into a [`SessionSnapshot`].
    pub fn export_session(&self) -> Option<SessionSnapshot> {
        let mut empty = Vec::new();
        self.export_session_into(&mut empty)
    }

    /// Restore a previously exported [`SessionSnapshot`], returning `true` if
    /// all layer counts and state shapes match this runner.
    pub fn restore_session(&mut self, snap: &SessionSnapshot) -> bool {
        if self.scan != ScanState::Portable || self.layout.resident_kv || self.layout.resident_conv
        {
            return false;
        }
        let Some(ref extra) = snap.extra else {
            return false;
        };
        let n = snap.tokens.len();
        if n == 0 || n > self.cap || snap.kv.past_len != n {
            return false;
        }
        let Some(&(_, saved_consumed)) = extra.scalars.iter().find(|(k, _)| k == "consumed") else {
            return false;
        };
        if saved_consumed as usize != n {
            return false;
        }
        let Some(history) = extra
            .u32_vecs
            .iter()
            .find(|(k, _)| k == "ple.history")
            .map(|(_, v)| v.as_slice())
        else {
            return false;
        };

        let scalar = |key: &str| -> Option<u64> {
            extra
                .scalars
                .iter()
                .find(|(k, _)| k == key)
                .map(|(_, v)| *v)
        };
        let n_gdn = self.names.gdn.len();
        let n_ple = self.names.ple.len();
        let conv_dim = self.cfg.gdn_conv_dim();
        let conv_hist = self.cfg.ssm_conv_kernel - 1;
        let conv_w = conv_hist * conv_dim;
        let ring_w = crate::decode::GDN_CONV_RING_SLOTS * conv_dim;
        let saved_conv_write = scalar("gdn_conv_write")
            .map(|v| v as usize)
            .unwrap_or(conv_hist);
        let mut unwrapped_conv: Vec<Vec<f32>> = Vec::new();
        let mut gdn_conv_raw: Vec<&[f32]> = Vec::with_capacity(n_gdn);
        let mut gdn_scan: Vec<&[f32]> = Vec::with_capacity(n_gdn);
        for gi in 0..n_gdn {
            let ck = format!("gdn.{gi}.conv");
            let sk = format!("gdn.{gi}.scan");
            let Some(c) = extra
                .tensors
                .iter()
                .find(|(k, _)| k == &ck)
                .map(|(_, v)| v.as_slice())
            else {
                return false;
            };
            let Some(s) = extra
                .tensors
                .iter()
                .find(|(k, _)| k == &sk)
                .map(|(_, v)| v.as_slice())
            else {
                return false;
            };
            if c.len() == ring_w && ring_w > conv_w {
                let Some(unwrapped) = crate::dflash::unwrap_gdn_conv_ring(
                    c,
                    conv_dim,
                    conv_hist,
                    saved_conv_write,
                ) else {
                    return false;
                };
                unwrapped_conv.push(unwrapped);
            }
            gdn_conv_raw.push(c);
            gdn_scan.push(s);
        }
        let gdn_conv: Vec<&[f32]> = if unwrapped_conv.len() == n_gdn {
            unwrapped_conv.iter().map(Vec::as_slice).collect()
        } else {
            gdn_conv_raw
        };
        let mut ple_conv: Vec<&[f32]> = Vec::with_capacity(n_ple);
        for pi in 0..n_ple {
            let pk = format!("ple.{pi}.conv");
            let Some(p) = extra
                .tensors
                .iter()
                .find(|(k, _)| k == &pk)
                .map(|(_, v)| v.as_slice())
            else {
                return false;
            };
            ple_conv.push(p);
        }
        let last_hc = extra
            .tensors
            .iter()
            .find(|(k, _)| k == "last_hc")
            .map(|(_, v)| v.clone());
        if self.mtp.is_some()
            && last_hc
                .as_ref()
                .is_some_and(|v| v.len() != self.cfg.hc_dim())
        {
            return false;
        }

        let kv_w = self.cfg.num_key_value_heads * self.cfg.head_dim;
        if !self.session.restore_from_parts(
            n,
            kv_w,
            &snap.kv.layers_k,
            &snap.kv.layers_v,
            &gdn_conv,
            &gdn_scan,
            &ple_conv,
            history,
        ) {
            return false;
        }
        if let Some(rows) = self.ple.as_mut() {
            rows.reset_prefetch();
        }
        let mrope_pos = scalar("mrope_pos").map(|v| v as usize).unwrap_or(n);
        self.session.set_mrope_delta(n.saturating_sub(mrope_pos));
        self.consumed = n;
        self.mrope_pos = mrope_pos;
        self.tokens.clone_from(&snap.tokens);
        self.last_hc = last_hc;
        self.last_argmax_token = scalar("last_argmax_token").map(|v| v as u32);
        self.last_logits = extra.last_logits.clone();
        self.captured_taps.clear();
        self.captured_taps_start_pos = n;
        if self.tap_width > 0
            && let Some(taps) = extra
                .tensors
                .iter()
                .find(|(k, _)| k == "dflash.taps")
                .map(|(_, v)| v.as_slice())
            && taps.len().is_multiple_of(self.tap_width)
        {
            let rows = taps.len() / self.tap_width;
            let start_pos = scalar("dflash.taps.start_pos")
                .map(|v| v as usize)
                .unwrap_or_else(|| n.saturating_sub(rows));
            let keep = rows.min(self.tap_window.max(1));
            let drop_rows = rows.saturating_sub(keep);
            self.captured_taps
                .extend_from_slice(&taps[drop_rows * self.tap_width..]);
            self.captured_taps_start_pos = start_pos + drop_rows;
        }
        self.kv_handles_dirty = true;
        self.conv_handles_dirty = true;
        true
    }

    /// Prefill `prompt` reusing a cached [`SessionSnapshot`] covering its first
    /// `reuse_len` tokens (`0 < reuse_len < prompt.len()`). Falls back to a
    /// reset + full prefill if `snap` is incompatible or covers the entire prompt.
    pub fn prefill_logits_reusing(
        &mut self,
        prompt: &[u32],
        snap: &SessionSnapshot,
        reuse_len: usize,
    ) -> Result<Vec<f32>> {
        if prompt.is_empty() {
            bail!("qwen4exp: prefill needs at least one token");
        }
        let reusable = reuse_len > 0
            && reuse_len < prompt.len()
            && reuse_len == snap.tokens.len()
            && prompt[..reuse_len] == snap.tokens[..]
            && self.restore_session(snap);
        if !reusable {
            self.reset()?;
            return self.prefill_logits(prompt);
        }
        self.prefill_logits(&prompt[reuse_len..])
    }

    /// Continue directly from the runner's live state when it already holds the
    /// first `live_len` tokens of `prompt` (`0 < live_len < prompt.len()`).
    pub fn continue_from_live(
        &mut self,
        prompt: &[u32],
        live_len: usize,
    ) -> Result<Option<Vec<f32>>> {
        if !self.supports_session_snapshot()
            || live_len == 0
            || live_len >= prompt.len()
            || self.consumed != live_len
            || self.tokens.len() != live_len
            || prompt[..live_len] != self.tokens[..]
        {
            return Ok(None);
        }
        Ok(Some(self.prefill_logits(&prompt[live_len..])?))
    }

    /// Prefill `ids` and return the logits at the last position.
    pub fn prefill_logits(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        self.run_prefill_with(ids, None)
    }

    /// Prefill `ids` with image embeddings spliced at `images`, advancing
    /// M-RoPE by `max(nx, ny)` per image and keeping subsequent decode steps
    /// aligned to the resulting `mrope_pos`. Requires `RunnerOptions::host_embed(true)`.
    #[cfg(feature = "vision")]
    pub fn prefill_multimodal_logits(
        &mut self,
        ids: &[u32],
        images: &[crate::vision::ImageSpan<'_>],
    ) -> Result<Vec<f32>> {
        if images.is_empty() {
            return self.prefill_logits(ids);
        }
        let embed_table = self.embed_host.as_deref().ok_or_else(|| {
            anyhow::anyhow!("qwen4exp: multimodal prefill requires RunnerOptions::host_embed(true)")
        })?;
        let (batch, next_mrope) = crate::vision::assemble_multimodal_at(
            &self.cfg,
            ids,
            embed_table,
            images,
            self.mrope_pos,
        )?;
        self.run_prefill_with(
            ids,
            Some(MultimodalPrefill {
                inputs_embeds: &batch.inputs_embeds,
                ple_token_ids: &batch.ple_token_ids,
                section_positions: &batch.section_positions,
                next_mrope_pos: next_mrope,
            }),
        )
    }

    fn effective_short_prefill_max(&self) -> usize {
        if self.short_prefill_max > 0 {
            return self.short_prefill_max;
        }
        if let Some(v) = rlx_ir::env::var("RLX_QWEN4_SHORT_PREFILL_MAX")
            .and_then(|s| s.trim().parse::<usize>().ok())
        {
            return v;
        }
        let chunk = self.prefill.as_ref().map(|g| g.chunk).unwrap_or(1);
        if chunk >= 128 { 32 } else { 16 }
    }

    fn run_prefill_with(
        &mut self,
        ids: &[u32],
        multimodal: Option<MultimodalPrefill<'_>>,
    ) -> Result<Vec<f32>> {
        if ids.is_empty() {
            bail!("qwen4exp: prefill needs at least one token");
        }
        let mut chunk = self.prefill.as_ref().map(|g| g.chunk).unwrap_or(1);
        let short_max = self.effective_short_prefill_max();
        if self.prefill_only {
            // Single-graph prefill-only runner stays on `self.prefill` for every
            // turn; `ScanState::InPlace` keeps scan state in place across chunks.
        } else if chunk > 1 && self.scan == ScanState::InPlace && self.consumed > 0 {
            // Resident in-place GDN/KV state only carries the chunk-1 decode path
            // once tokens have already been consumed into the sequence.
            chunk = 1;
        } else if chunk > 1 && self.mtp.is_none() && ids.len() <= short_max {
            // Short continuation suffixes (e.g. disaggregated Turn-2 follow-ups)
            // bypass the large padded prefill graph (e.g. chunk=512) and step on
            // the chunk-1 decode graph instead.
            chunk = 1;
        }

        // For long text prompts whose final remainder is tiny (<= short_max),
        // run full chunks on the prefill graph and finish the tail on chunk-1
        // decode so we do not pay an extra full 512-token chunk for a few tokens.
        let tail_split = if !self.prefill_only
            && chunk > 1
            && self.mtp.is_none()
            && multimodal.is_none()
            && ids.len() > chunk
            && short_max > 0
        {
            let rem = ids.len() % chunk;
            if rem > 0 && rem <= short_max {
                Some(ids.len() - rem)
            } else {
                None
            }
        } else {
            None
        };

        let (prefill_ids, tail_ids) = match tail_split {
            Some(split) => (&ids[..split], Some(&ids[split..])),
            None => (ids, None),
        };

        if !self.prefill_only && chunk > 1 {
            let layout = self
                .prefill_layout
                .clone()
                .expect("a chunked prefill graph always carries its layout");
            self.session.set_chunk(layout, chunk)?;
        }
        let mut out = self.prefill_chunks_inner(prefill_ids, chunk, multimodal);
        if !self.prefill_only && chunk > 1 {
            if out.is_ok() && self.scan == ScanState::InPlace {
                let dec = self
                    .decode
                    .as_mut()
                    .expect("non-prefill-only runner always has decode graph");
                for (i, [_, scan_name]) in self.names.gdn.iter().enumerate() {
                    dec.compiled.set_param(scan_name, self.session.gdn_scan(i));
                }
            }
            if out.is_ok() && self.layout.gpu_lowered_qsa_kv {
                let mut hnames: Vec<&str> = Vec::new();
                for ai in 0..self.names.attn.len() {
                    if self.layout.kv_quant == KvQuantMode::Int8 {
                        hnames.push(self.names.attn_q[ai][0].as_str());
                        hnames.push(self.names.attn_q[ai][1].as_str());
                        hnames.push(self.names.attn_scale[ai][0].as_str());
                        hnames.push(self.names.attn_scale[ai][1].as_str());
                    } else {
                        hnames.push(self.names.attn[ai][0].as_str());
                        hnames.push(self.names.attn[ai][1].as_str());
                    }
                    if self.layout.qsa_long_ctx {
                        hnames.push(self.names.idx_pooled[ai].as_str());
                        hnames.push(self.names.idx_tail[ai].as_str());
                    }
                }
                if !hnames.is_empty()
                    && let Some(pre) = self.prefill.as_ref()
                    && let Some(dec) = self.decode.as_mut()
                {
                    if !dec.compiled.copy_gpu_handles_from(&pre.compiled, &hnames) {
                        bail!("qwen4exp: D2D sync prefill -> decode QSA/KV handles failed");
                    }
                    self.kv_handles_dirty = false;
                }
            } else {
                self.kv_handles_dirty = true;
            }
            self.conv_handles_dirty = true;
            // Back onto the one-token layout even if a chunk failed, so the
            // session is never left parsing the wrong graph's output.
            self.session.set_chunk(self.layout.clone(), 1)?;
        }
        if out.is_ok()
            && let Some(tail) = tail_ids
        {
            out = self.prefill_chunks_inner(tail, 1, None);
        }
        if self.mtp.is_none() {
            if let Ok(ref logits) = out {
                self.record_prediction(logits);
            }
            return out;
        }
        let hc = out?;
        self.last_hc = Some(hc.clone());
        let logits = self.run_head_1(&hc)?;
        self.record_prediction(&logits);
        Ok(logits)
    }

    fn record_prediction(&mut self, logits_or_argmax: &[f32]) {
        if self.skip_lm_head {
            return;
        }
        if self.layout.argmax_logits && logits_or_argmax.len() == 1 {
            self.last_argmax_token = Some(logits_or_argmax[0] as u32);
            self.last_logits = None;
        } else if logits_or_argmax.len() == self.cfg.vocab_size {
            self.last_argmax_token = Some(argmax(logits_or_argmax));
            if rlx_ir::env::flag("RLX_SESSION_EXPORT_LOGITS") {
                self.last_logits = Some(logits_or_argmax.to_vec());
            } else {
                self.last_logits = None;
            }
        }
    }

    fn prefill_chunks(&mut self, ids: &[u32], chunk: usize) -> Result<Vec<f32>> {
        self.prefill_chunks_inner(ids, chunk, None)
    }

    fn prefill_chunks_inner(
        &mut self,
        ids: &[u32],
        chunk: usize,
        multimodal: Option<MultimodalPrefill<'_>>,
    ) -> Result<Vec<f32>> {
        let which = if self.prefill_only || chunk > 1 {
            StepGraph::Prefill
        } else {
            StepGraph::Decode
        };
        let last_row = which == StepGraph::Prefill
            && self
                .prefill_layout
                .as_ref()
                .is_some_and(|l| l.last_row_logits);
        let row_width = if self.mtp.is_some() || self.skip_lm_head {
            self.cfg.hc_dim()
        } else if which == StepGraph::Decode && self.layout.argmax_logits {
            1
        } else {
            self.cfg.vocab_size
        };
        let hidden = self.cfg.hidden_size;
        let mut last = Vec::new();
        let mut at = 0usize;
        while at < ids.len() {
            let real = (ids.len() - at).min(chunk);
            let out = match multimodal.as_ref() {
                Some(mm) => self.step_on_inner(
                    which,
                    &ids[at..at + real],
                    Some(&mm.ple_token_ids[at..at + real]),
                    Some(&mm.inputs_embeds[at * hidden..(at + real) * hidden]),
                    Some(&mm.section_positions[at..at + real]),
                    real,
                )?,
                None => self.step_on(which, &ids[at..at + real])?,
            };
            // The chunk's own last real position.
            last = if last_row {
                out
            } else {
                out[(real - 1) * row_width..real * row_width].to_vec()
            };
            at += real;
        }
        if let Some(mm) = multimodal {
            self.mrope_pos = mm.next_mrope_pos;
            self.session
                .set_mrope_delta(self.consumed.saturating_sub(self.mrope_pos));
        }
        Ok(last)
    }

    /// Whether the `chunk == 1` decode graph outputs a single argmax token id.
    pub fn argmax_decode_enabled(&self) -> bool {
        self.layout.argmax_logits
    }

    /// Prefill `ids` and return the greedy next token id.
    pub fn prefill_argmax(&mut self, ids: &[u32]) -> Result<u32> {
        let chunk = self.prefill.as_ref().map(|g| g.chunk).unwrap_or(1);
        if chunk == 1 && self.layout.argmax_logits && self.mtp.is_none() {
            let out = self.prefill_chunks(ids, 1)?;
            return Ok(out.first().copied().unwrap_or(0.0) as u32);
        }
        let logits = self.prefill_logits(ids)?;
        Ok(argmax(&logits))
    }

    /// Feed one token and return the greedy next token id.
    pub fn decode_argmax(&mut self, token: u32) -> Result<u32> {
        if self.layout.argmax_logits && self.mtp.is_none() {
            let out = self.step_on(StepGraph::Decode, &[token])?;
            let tok = out.first().copied().unwrap_or(0.0) as u32;
            self.last_argmax_token = Some(tok);
            self.last_logits = None;
            return Ok(tok);
        }
        let logits = self.decode_logits(token)?;
        Ok(argmax(&logits))
    }

    /// Whether single-token decode is enabled (`false` when built with `--prefill-only`).
    pub fn supports_decode(&self) -> bool {
        !self.prefill_only
    }

    /// Feed one token and return the next-position logits.
    pub fn decode_logits(&mut self, token: u32) -> Result<Vec<f32>> {
        let out = self.step_on(StepGraph::Decode, &[token])?;
        if self.mtp.is_none() {
            self.record_prediction(&out);
            return Ok(out);
        }
        self.last_hc = Some(out.clone());
        let logits = self.run_head_1(&out)?;
        self.record_prediction(&logits);
        Ok(logits)
    }

    /// Run one speculative MTP round starting from `y0` (the last emitted token,
    /// not yet committed into the trunk) with up to `max_draft` draft tokens.
    ///
    /// On return, `y0` and `outcome.accepted_tokens` are committed in the trunk
    /// and [`Self::position`], [`DecodeSession`], and the internal trunk
    /// residual reflect `y0` + `outcome.accepted_tokens`, ready for the next
    /// round starting at `outcome.bonus`.
    pub fn mtp_step(&mut self, y0: u32, max_draft: usize) -> Result<MtpStepOutcome> {
        let Some(mtp_k) = self.mtp.as_ref().map(|m| m.k) else {
            bail!("qwen4exp: mtp_step called on a runner built without RunnerOptions::mtp");
        };
        let hc_cur = self
            .last_hc
            .clone()
            .ok_or_else(|| anyhow::anyhow!("qwen4exp: call prefill_logits before mtp_step"))?;
        if self.consumed >= self.cap {
            bail!(
                "qwen4exp: position {} reached capacity {}",
                self.consumed,
                self.cap
            );
        }

        let room = self.cap - self.consumed;
        let draft_n = max_draft.min(mtp_k).min(room.saturating_sub(1));
        if draft_n == 0 {
            let hc_next = self.step_on(StepGraph::Decode, &[y0])?;
            self.last_hc = Some(hc_next.clone());
            let logits = self.run_head_1(&hc_next)?;
            return Ok(MtpStepOutcome {
                accepted_tokens: Vec::new(),
                bonus: argmax(&logits),
                drafted: 0,
            });
        }

        let drafted = self.draft_mtp_tokens(y0, &hc_cur, draft_n)?;
        let mut verify_tokens = Vec::with_capacity(1 + draft_n);
        verify_tokens.push(y0);
        verify_tokens.extend_from_slice(&drafted);

        let snap = self.snapshot()?;
        let (verify_layout, verify_chunk) = {
            let m = self.mtp.as_ref().expect("checked above");
            (m.verify_layout.clone(), m.verify.chunk)
        };
        self.session.set_chunk(verify_layout, verify_chunk)?;

        let verify_res = self.verify_draft_chunk(&verify_tokens, &drafted);
        let (hc_verify, outcome) = match verify_res {
            Ok(res) => res,
            Err(err) => {
                let _ = self.session.set_chunk(self.layout.clone(), 1);
                self.rollback(&snap);
                return Err(err);
            }
        };

        let hc_dim = self.cfg.hc_dim();
        let accepted = outcome.accepted;
        if accepted == draft_n {
            self.session.set_chunk(self.layout.clone(), 1)?;
            self.last_hc = Some(hc_verify[draft_n * hc_dim..(draft_n + 1) * hc_dim].to_vec());
            Ok(MtpStepOutcome {
                accepted_tokens: drafted,
                bonus: outcome.bonus,
                drafted: draft_n,
            })
        } else if accepted == 0 {
            self.session.set_chunk(self.layout.clone(), 1)?;
            self.rollback(&snap);
            let hc_after_y0 = self.step_on(StepGraph::Decode, &[y0])?;
            self.last_hc = Some(hc_after_y0);
            Ok(MtpStepOutcome {
                accepted_tokens: Vec::new(),
                bonus: outcome.bonus,
                drafted: draft_n,
            })
        } else {
            // Partial acceptance (`0 < accepted < draft_n`): rewind the rejected
            // suffix and replay `[y0, d_1..=d_accepted]` as one right-padded
            // verify-chunk step while the session is still on `verify_layout`.
            self.rollback(&snap);
            let replay_res = self.step_on(StepGraph::Verify, &verify_tokens[..=accepted]);
            self.session.set_chunk(self.layout.clone(), 1)?;
            let hc_replay = match replay_res {
                Ok(v) => v,
                Err(err) => {
                    self.rollback(&snap);
                    return Err(err);
                }
            };
            self.last_hc = Some(hc_replay[accepted * hc_dim..(accepted + 1) * hc_dim].to_vec());
            Ok(MtpStepOutcome {
                accepted_tokens: drafted[..accepted].to_vec(),
                bonus: outcome.bonus,
                drafted: draft_n,
            })
        }
    }

    /// Greedy generation after `prompt_ids`.
    ///
    /// Stops when `on_token` returns `false`, at `n_new`, or at capacity. There
    /// is deliberately no built-in EOS rule: the only end-of-text id this crate
    /// reads is `qwen4exp.ple.eos_token_id`, which is the token the n-gram hash
    /// resets on, and inferring a sampling policy from it would be a guess.
    pub fn generate_greedy<F: FnMut(u32) -> bool>(
        &mut self,
        prompt_ids: &[u32],
        n_new: usize,
        mut on_token: F,
    ) -> Result<Vec<u32>> {
        if self.mtp.is_none() && self.layout.argmax_logits {
            let mut next = self.prefill_argmax(prompt_ids)?;
            let mut out = Vec::with_capacity(n_new);
            for i in 0..n_new {
                out.push(next);
                if !on_token(next) || self.consumed >= self.cap || i + 1 >= n_new {
                    break;
                }
                next = self.decode_argmax(next)?;
            }
            return Ok(out);
        }
        let mut logits = self.prefill_logits(prompt_ids)?;
        let mut out = Vec::with_capacity(n_new);
        if self.mtp.is_none() {
            for _ in 0..n_new {
                let next = argmax(&logits);
                out.push(next);
                if !on_token(next) {
                    break;
                }
                if self.consumed >= self.cap {
                    break;
                }
                logits = self.decode_logits(next)?;
            }
            return Ok(out);
        }

        if n_new == 0 {
            return Ok(out);
        }
        let mut y0 = argmax(&logits);
        out.push(y0);
        if !on_token(y0) || out.len() >= n_new || self.consumed >= self.cap {
            return Ok(out);
        }
        while out.len() < n_new && self.consumed < self.cap {
            let max_draft = n_new - out.len() - 1;
            let step = self.mtp_step(y0, max_draft)?;
            let mut stopped = false;
            for tok in step.accepted_tokens {
                out.push(tok);
                if !on_token(tok) || out.len() >= n_new {
                    stopped = true;
                    break;
                }
            }
            if stopped {
                break;
            }
            out.push(step.bonus);
            if !on_token(step.bonus) || out.len() >= n_new || self.consumed >= self.cap {
                break;
            }
            y0 = step.bonus;
        }
        Ok(out)
    }

    // ───────────────────────────── internals ─────────────────────────────

    fn run_head_1(&mut self, hc: &[f32]) -> Result<Vec<f32>> {
        let m = self
            .mtp
            .as_mut()
            .expect("run_head_1 called without MtpRunner");
        m.head_1
            .run(&[(HC_RESIDUAL_INPUT, hc)])
            .pop()
            .ok_or_else(|| anyhow::anyhow!("qwen4exp: MTP head(1) produced no output"))
    }

    fn draft_mtp_tokens(&mut self, y0: u32, hc_init: &[f32], count: usize) -> Result<Vec<u32>> {
        let vocab = self.cfg.vocab_size;
        let hidden = self.cfg.hidden_size;
        let embed_host = self.embed_host.as_deref();
        let m = self
            .mtp
            .as_mut()
            .expect("draft_mtp_tokens called without MtpRunner");

        let mut drafted = Vec::with_capacity(count);
        let mut tok = y0;
        let mut h_cur = hc_init.to_vec();
        for j in 0..count {
            let id_buf = [tok as f32];
            let host_emb = host_embeds_for(embed_host, vocab, hidden, &[tok]);
            let mut inputs: Vec<(&str, &[f32])> = vec![
                ("input_ids", id_buf.as_slice()),
                (HC_RESIDUAL_INPUT, h_cur.as_slice()),
            ];
            if let Some(emb) = host_emb.as_ref() {
                inputs.push(("inputs_embeds", emb.as_slice()));
            }
            let outs = m.mtp.run(&inputs);
            let logits = outs
                .first()
                .ok_or_else(|| anyhow::anyhow!("qwen4exp: MTP graph produced no logits"))?;
            let next_tok = argmax(logits);
            drafted.push(next_tok);
            if j + 1 < count {
                if !m.mtp_has_next_h {
                    bail!("qwen4exp: multi-step MTP drafting requires next_h output");
                }
                let next_h = outs
                    .get(1)
                    .ok_or_else(|| anyhow::anyhow!("qwen4exp: MTP graph produced no next_h"))?;
                h_cur.clone_from(next_h);
                tok = next_tok;
            }
        }
        Ok(drafted)
    }

    fn verify_draft_chunk(
        &mut self,
        verify_tokens: &[u32],
        drafted: &[u32],
    ) -> Result<(Vec<f32>, crate::mtp::GreedyVerifyOutcome)> {
        let hc_verify = self.step_on(StepGraph::Verify, verify_tokens)?;
        let vocab = self.cfg.vocab_size;
        let logits_verify = {
            let m = self
                .mtp
                .as_mut()
                .expect("verify_draft_chunk called without MtpRunner");
            m.head_verify
                .run(&[(HC_RESIDUAL_INPUT, hc_verify.as_slice())])
                .pop()
                .ok_or_else(|| anyhow::anyhow!("qwen4exp: MTP head(verify) produced no output"))?
        };
        let need = (drafted.len() + 1) * vocab;
        let outcome = verify_greedy_draft(drafted, &logits_verify[..need], vocab)?;
        Ok((hc_verify, outcome))
    }

    /// All compiled step graphs share one cache capacity `cap` — one session
    /// serves them, and its buffers are sized by `cap`. The largest step chunk
    /// (`prefill_chunk` or MTP verify `K + 1`) reaches `cap + max_chunk`, which
    /// must stay inside the QSA budget.
    fn resolve_cap(cfg: &Qwen4ExpConfig, opts: &RunnerOptions) -> Result<usize> {
        let prefill_chunk = opts.prefill_chunk.max(1);
        let verify_chunk = if opts.mtp.is_some() {
            opts.mtp_k.max(1) + 1
        } else {
            1
        };
        let max_chunk = prefill_chunk.max(verify_chunk);
        // `qsa_is_dense` compares *blocks*, so one step of `max_chunk`
        // positions past the budget is free up to the compression ratio; the
        // default is the largest cap that still leaves room for a step.
        let cap = if opts.cap == 0 {
            cfg.indexer_budget.saturating_sub(max_chunk - 1)
        } else {
            opts.cap
        };
        if cap == 0 {
            bail!("qwen4exp: capacity must be > 0");
        }
        if !opts.qsa_long_ctx && !cfg.qsa_is_dense(cap + max_chunk) {
            bail!(
                "qwen4exp: a capacity of {cap} with a max step chunk of {max_chunk} \
                 reaches {} positions, past indexer_budget = {}",
                cap + max_chunk,
                cfg.indexer_budget
            );
        }
        Ok(cap)
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        cfg: &Qwen4ExpConfig,
        loader: &mut dyn rlx_core::weight_loader::WeightLoader,
        packed: bool,
        cap: usize,
        chunk: usize,
        output: OutputKind,
        scan: ScanState,
        opts: DecodeStepOpts,
        fused_gpu_ops: bool,
        rocm_fused_ops: bool,
        gpu_qsa_kv_ops: bool,
    ) -> Result<(rlx_flow::BuiltModel, crate::decode::DecodeLayout)> {
        with_weight_source(cfg, loader, packed, |src| {
            build_qwen4exp_step_flow_with_gpu_ops(
                cfg,
                src,
                cap,
                chunk,
                output,
                scan,
                opts,
                fused_gpu_ops,
                rocm_fused_ops,
                gpu_qsa_kv_ops,
            )
        })
    }

    fn assemble(
        cfg: Qwen4ExpConfig,
        opts: &RunnerOptions,
        cap: usize,
        built: (rlx_flow::BuiltModel, crate::decode::DecodeLayout),
        chunk: usize,
        scope: &str,
    ) -> Result<Self> {
        Self::assemble_with_graph(cfg, opts, cap, built, chunk, scope, false)
    }

    fn assemble_with_graph(
        cfg: Qwen4ExpConfig,
        opts: &RunnerOptions,
        cap: usize,
        built: (rlx_flow::BuiltModel, crate::decode::DecodeLayout),
        chunk: usize,
        scope: &str,
        prefill_only: bool,
    ) -> Result<Self> {
        let (model, layout) = built;
        let compiled =
            rlx_runtime::with_param_sharing_scope(scope, || compile_built(model, opts.device))?;
        let scan = resolve_scan(opts);
        let names = DecodeNames::new(&cfg);
        let session = if chunk == 1 {
            DecodeSession::new(&cfg, layout.clone(), cap)
        } else {
            DecodeSession::with_chunk(&cfg, layout.clone(), cap, chunk)
        };
        let ple_modules = (0..cfg.num_hidden_layers)
            .filter_map(|l| cfg.ple_layer_index(l))
            .collect();
        let tap_width = layout.tap_width;
        let tap_window = opts.tap_window.max(1);
        let graph = Graph { compiled, chunk };
        let (decode, prefill, prefill_layout) = if prefill_only {
            (None, Some(graph), Some(layout.clone()))
        } else {
            (Some(graph), None, None)
        };
        Ok(Qwen4ExpRunner {
            cfg,
            device: opts.device,
            cap,
            names,
            session,
            decode,
            prefill,
            prefill_only,
            skip_lm_head: opts.skip_lm_head,
            ple: None,
            ple_modules,
            ple_bytes_transferred: 0,
            embed_host: None,
            consumed: 0,
            mrope_pos: 0,
            tokens: Vec::new(),
            scan,
            layout,
            prefill_layout,
            kv_handles_dirty: true,
            conv_handles_dirty: true,
            prefill_kv_dirty: true,
            scope: scope.to_string(),
            mtp: None,
            last_hc: None,
            tap_window,
            tap_width,
            captured_taps: Vec::new(),
            captured_taps_start_pos: 0,
            last_argmax_token: None,
            last_logits: None,
            short_prefill_max: opts.short_prefill_max,
            prefill_graph_calls: 0,
            decode_graph_calls: 0,
        })
    }

    /// One `run()` on `which`: `real` tokens right-padded into `which`'s chunk.
    fn step_on(&mut self, which: StepGraph, tokens: &[u32]) -> Result<Vec<f32>> {
        self.step_on_inner(which, tokens, None, None, None, tokens.len())
    }

    fn step_on_inner(
        &mut self,
        which: StepGraph,
        tokens: &[u32],
        ple_tokens_override: Option<&[u32]>,
        host_embeds_override: Option<&[f32]>,
        positions_override: Option<&[[usize; 4]]>,
        mrope_advance: usize,
    ) -> Result<Vec<f32>> {
        let chunk = match which {
            StepGraph::Decode => {
                self.decode
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("qwen4exp: decode is disabled on a --prefill-only runner"))?
                    .chunk
            }
            StepGraph::Prefill => {
                self.prefill
                    .as_ref()
                    .expect("chunked prefill step without a graph")
                    .chunk
            }
            StepGraph::Verify => {
                self.mtp
                    .as_ref()
                    .expect("verify step without MTP")
                    .verify
                    .chunk
            }
        };
        let real = tokens.len();
        if real == 0 || real > chunk {
            bail!("qwen4exp: {real} tokens do not fit a chunk of {chunk}");
        }
        if self.consumed + real > self.cap {
            bail!(
                "qwen4exp: {} + {real} positions exceed the capacity of {} — \
                 past the QSA budget the indexer genuinely selects, which needs \
                 a position-ordered indexer key cache",
                self.consumed,
                self.cap
            );
        }
        if !self.ple_modules.is_empty() && self.ple.is_none() {
            bail!(
                "qwen4exp: this config has {} PLE module(s) whose n-gram rows \
                 are gathered on the host, and {PLE_TABLE_TENSOR} was not in \
                 the file opened — point `RunnerOptions::ple_table` at the \
                 shard that holds it, or supply any `with_ple_rows` source",
                self.ple_modules.len()
            );
        }

        // Right-pad with the EOS the reference substitutes at masked PLE
        // positions, so the padding is the same no-op the tests pin.
        let mut ids: Vec<f32> = Vec::with_capacity(chunk);
        let mut toks: Vec<u32> = Vec::with_capacity(chunk);
        for i in 0..chunk {
            let t = if i < real {
                ple_tokens_override.map_or(tokens[i], |p| p[i])
            } else {
                self.cfg.ple_eos_token_id
            };
            toks.push(t);
            ids.push(t as f32);
        }

        let positions: Vec<[usize; 4]> = match positions_override {
            Some(pos_slice) => {
                self.session
                    .record_mrope_positions(self.consumed, &pos_slice[..real]);
                let pad_base = pos_slice.last().map(|p| p[0] + 1).unwrap_or(self.mrope_pos);
                (0..chunk)
                    .map(|i| {
                        if i < real {
                            pos_slice[i]
                        } else {
                            text_section_pos(pad_base + (i - real))
                        }
                    })
                    .collect()
            }
            None => (0..chunk)
                .map(|i| text_section_pos(self.mrope_pos + i))
                .collect(),
        };
        let (cos, sin) = mrope_tables(&self.cfg, chunk, Some(&positions));

        // n-gram rows, hashed against the history as it stands *before* this
        // step's tokens join it.
        let mut ple_bufs: Vec<(String, Vec<f32>)> = Vec::with_capacity(self.ple_modules.len());
        if let Some(rows) = self.ple.as_mut() {
            let history = self.session.ngram_history().to_vec();
            for &idx in &self.ple_modules {
                let hash = PleHash::derive(&self.cfg, idx);
                let emb = ngram_embeddings_batch(
                    &hash,
                    &toks,
                    &history,
                    self.cfg.ple_head_dim,
                    rows.as_mut(),
                )?;
                self.ple_bytes_transferred += (emb.len() * std::mem::size_of::<f32>()) as u64;
                ple_bufs.push((ple_embed_input(idx), emb));
            }
        }

        let host_embeds = match host_embeds_override {
            Some(embs) => {
                let hidden = self.cfg.hidden_size;
                let mut buf = vec![0.0f32; chunk * hidden];
                buf[..real * hidden].copy_from_slice(&embs[..real * hidden]);
                Some(buf)
            }
            None => host_embeds_for(
                self.embed_host.as_deref(),
                self.cfg.vocab_size,
                self.cfg.hidden_size,
                &toks,
            ),
        };

        self.session.set_real_len(real)?;
        let is_gpu_qsa_prefill =
            which == StepGraph::Prefill && self.session.layout.gpu_lowered_qsa_kv;
        let use_resident_kv =
            is_gpu_qsa_prefill || (which == StepGraph::Decode && self.layout.resident_kv);
        let use_resident_conv = which == StepGraph::Decode && self.layout.resident_conv;
        if is_gpu_qsa_prefill && self.prefill_kv_dirty {
            let pre = self.prefill.as_mut().expect("chunked step without a graph");
            for ai in 0..self.names.attn.len() {
                let names_for_layer: Vec<&str> = if self.layout.kv_quant == KvQuantMode::Int8 {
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
                for hn in names_for_layer {
                    if !pre.compiled.prepare_resident_gpu_handle(hn) {
                        bail!("qwen4exp: prepare_resident_gpu_handle({hn}) failed on prefill");
                    }
                }
                if self.layout.qsa_long_ctx {
                    for hn in [
                        self.names.idx_pooled[ai].as_str(),
                        self.names.idx_tail[ai].as_str(),
                    ] {
                        if !pre.compiled.prepare_resident_gpu_handle(hn) {
                            bail!("qwen4exp: prepare_resident_gpu_handle({hn}) failed on prefill");
                        }
                    }
                }
            }
            self.prefill_kv_dirty = false;
        }
        if which == StepGraph::Decode && use_resident_kv && self.kv_handles_dirty {
            let dec = self
                .decode
                .as_mut()
                .expect("decode graph checked above");
            if self.layout.gpu_lowered_qsa_kv {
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
                        if !dec.compiled.prepare_resident_gpu_handle(hn) {
                            bail!("qwen4exp: prepare_resident_gpu_handle({hn}) failed");
                        }
                    }
                    if self.layout.qsa_long_ctx {
                        for hn in [
                            self.names.idx_pooled[ai].as_str(),
                            self.names.idx_tail[ai].as_str(),
                        ] {
                            if !dec.compiled.prepare_resident_gpu_handle(hn) {
                                bail!("qwen4exp: prepare_resident_gpu_handle({hn}) failed");
                            }
                        }
                    }
                }
            } else {
                for ai in 0..self.names.attn.len() {
                    let (k_buf, v_buf) = self.session.attn_cache(ai);
                    let kn = &self.names.attn[ai][0];
                    let vn = &self.names.attn[ai][1];
                    let (k_out, v_out) = self.layout.kv_out_indices[ai];
                    if !dec.compiled.bind_gpu_handle(kn, k_buf)
                        || !dec.compiled.bind_gpu_handle(vn, v_buf)
                        || !dec.compiled.register_kv_row_feed(kn, k_out)
                        || !dec.compiled.register_kv_row_feed(vn, v_out)
                    {
                        bail!("qwen4exp: resident GPU KV binding failed on layer {ai}");
                    }
                }
            }
            self.kv_handles_dirty = false;
        }
        if which == StepGraph::Decode && use_resident_conv && self.conv_handles_dirty {
            let dec = self
                .decode
                .as_mut()
                .expect("decode graph checked above");
            for gi in 0..self.names.gdn.len() {
                let cn = &self.names.gdn[gi][0];
                if !dec.compiled.bind_gpu_handle(cn, self.session.gdn_conv(gi))
                    || !dec
                        .compiled
                        .set_gpu_handle_feed(cn, self.layout.gdn_conv_out_indices[gi])
                {
                    bail!("qwen4exp: resident GPU GDN conv binding failed on linear layer {gi}");
                }
            }
            for pi in 0..self.names.ple.len() {
                let pn = &self.names.ple[pi];
                if !dec.compiled.bind_gpu_handle(pn, self.session.ple_conv(pi))
                    || !dec
                        .compiled
                        .set_gpu_handle_feed(pn, self.layout.ple_conv_out_indices[pi])
                {
                    bail!("qwen4exp: resident GPU PLE conv binding failed on PLE layer {pi}");
                }
            }
            self.conv_handles_dirty = false;
        }
        let use_last_row = which == StepGraph::Prefill
            && self
                .prefill_layout
                .as_ref()
                .is_some_and(|l| l.last_row_logits);
        let last_row_buf = [(real - 1) as f32];
        let taps_idx = self.session.layout.taps_out_index;
        let tap_width = self.tap_width;
        match which {
            StepGraph::Prefill => self.prefill_graph_calls += 1,
            StepGraph::Decode => self.decode_graph_calls += 1,
            StepGraph::Verify => {}
        }
        let graph = match which {
            StepGraph::Decode => self.decode.as_mut().expect("decode graph checked above"),
            StepGraph::Prefill => self.prefill.as_mut().expect("chunked step without a graph"),
            StepGraph::Verify => &mut self.mtp.as_mut().expect("verify step without MTP").verify,
        };

        let (out, step_taps) = if use_resident_kv || use_resident_conv {
            if self.session.layout.gpu_lowered_qsa_kv {
                self.session.prepare_qsa_gpu_ctrl(&self.cfg)?;
            } else if self.session.layout.qsa_long_ctx {
                self.session.prepare_qsa_step(&self.cfg)?;
            }
            let mut inputs: Vec<(&str, &[f32])> = vec![
                ("input_ids", ids.as_slice()),
                (ROPE_COS_INPUT, cos.as_slice()),
                (ROPE_SIN_INPUT, sin.as_slice()),
            ];
            if use_last_row {
                inputs.push((LAST_ROW_INPUT, last_row_buf.as_slice()));
            }
            if let Some(embeds) = host_embeds.as_ref() {
                inputs.push(("inputs_embeds", embeds.as_slice()));
            }
            for (name, buf) in &ple_bufs {
                inputs.push((name.as_str(), buf.as_slice()));
            }
            inputs.extend(self.session.inputs_for_resident(
                &self.cfg,
                &self.names,
                !use_resident_kv,
                !use_resident_conv,
            ));
            let write_pos = self.session.position();
            let kv_w = self.cfg.num_key_value_heads * self.cfg.head_dim;
            let (packed, taps_opt) = if let Some(tidx) = taps_idx {
                let mut outs = graph.compiled.run_read_outputs(&inputs, Some(&[0, tidx]));
                if outs.len() != 2 {
                    bail!(
                        "qwen4exp: expected 2 outputs with taps_out_index={tidx}, got {}",
                        outs.len()
                    );
                }
                let taps = outs.pop().unwrap();
                let packed = outs.pop().unwrap();
                (packed, Some(taps))
            } else {
                let mut outs = graph.compiled.run_read_outputs(&inputs, Some(&[0]));
                let packed = outs
                    .pop()
                    .ok_or_else(|| anyhow::anyhow!("qwen4exp: the step graph produced no output"))?;
                (packed, None)
            };
            let out = self.session.commit(&packed)?.to_vec();
            if self.session.layout.gpu_lowered_qsa_kv {
                commit_qsa_kv_gpu_step(
                    &mut graph.compiled,
                    &self.session.layout,
                    &self.names,
                    &self.cfg,
                    write_pos,
                    real,
                    chunk,
                )?;
            } else if use_resident_kv && !graph.compiled.feed_kv_row(0, write_pos, kv_w) {
                bail!("qwen4exp: feed_kv_row failed at pos {write_pos}");
            }
            (out, taps_opt)
        } else if let Some(tidx) = taps_idx
            && self.session.layout.kv_quant != KvQuantMode::Int8
        {
            if self.session.layout.qsa_long_ctx {
                self.session.prepare_qsa_step(&self.cfg)?;
            }
            let mut inputs: Vec<(&str, &[f32])> = vec![
                ("input_ids", ids.as_slice()),
                (ROPE_COS_INPUT, cos.as_slice()),
                (ROPE_SIN_INPUT, sin.as_slice()),
            ];
            if use_last_row {
                inputs.push((LAST_ROW_INPUT, last_row_buf.as_slice()));
            }
            if let Some(embeds) = host_embeds.as_ref() {
                inputs.push(("inputs_embeds", embeds.as_slice()));
            }
            for (name, buf) in &ple_bufs {
                inputs.push((name.as_str(), buf.as_slice()));
            }
            inputs.extend(self.session.inputs_for_resident(&self.cfg, &self.names, true, true));
            let mut outs = graph.compiled.run_read_outputs(&inputs, Some(&[0, tidx]));
            if outs.len() != 2 {
                bail!(
                    "qwen4exp: expected 2 outputs with taps_out_index={tidx}, got {}",
                    outs.len()
                );
            }
            let taps = outs.pop().unwrap();
            let packed = outs.pop().unwrap();
            let out = self.session.commit(&packed)?.to_vec();
            (out, Some(taps))
        } else {
            let mut extra_inputs: Vec<(&str, &[f32])> = vec![
                ("input_ids", ids.as_slice()),
                (ROPE_COS_INPUT, cos.as_slice()),
                (ROPE_SIN_INPUT, sin.as_slice()),
            ];
            if use_last_row {
                extra_inputs.push((LAST_ROW_INPUT, last_row_buf.as_slice()));
            }
            if let Some(embeds) = host_embeds.as_ref() {
                extra_inputs.push(("inputs_embeds", embeds.as_slice()));
            }
            for (name, buf) in &ple_bufs {
                extra_inputs.push((name.as_str(), buf.as_slice()));
            }
            let out = self.session
                .run_step(&self.cfg, &self.names, &mut graph.compiled, &extra_inputs)?;
            (out, None)
        };

        if let Some(taps) = step_taps
            && tap_width > 0
            && taps.len() >= real * tap_width
        {
            if self.captured_taps.is_empty() {
                self.captured_taps_start_pos = self.consumed;
            }
            self.captured_taps
                .extend_from_slice(&taps[..real * tap_width]);
            let max_elems = self.tap_window.max(1) * tap_width;
            if self.captured_taps.len() > max_elems {
                let excess_elems = self.captured_taps.len() - max_elems;
                let excess_rows = excess_elems / tap_width;
                self.captured_taps.drain(..excess_rows * tap_width);
                self.captured_taps_start_pos += excess_rows;
            }
        }

        for &t in &toks[..real] {
            self.session.push_token(t);
        }
        self.tokens.extend_from_slice(&tokens[..real]);
        self.consumed += real;
        self.mrope_pos += mrope_advance;
        Ok(out)
    }
}

fn argmax(logits: &[f32]) -> u32 {
    rlx_runtime::search::argmax_u32(logits)
}

impl LmRunner for Qwen4ExpRunner {
    fn family(&self) -> &'static str {
        "qwen4exp"
    }

    fn vocab_size(&self) -> usize {
        self.cfg.vocab_size
    }

    fn predict_logits(&mut self, prompt_ids: &[u32]) -> Result<Vec<f32>> {
        Qwen4ExpRunner::prefill_logits(self, prompt_ids)
    }

    fn prefill_logits(&mut self, prompt_ids: &[u32]) -> Result<Vec<f32>> {
        Qwen4ExpRunner::prefill_logits(self, prompt_ids)
    }

    fn decode_logits(&mut self, token: u32) -> Result<Vec<f32>> {
        Qwen4ExpRunner::decode_logits(self, token)
    }

    fn supports_decode(&self) -> bool {
        Qwen4ExpRunner::supports_decode(self)
    }

    fn generate(
        &mut self,
        prompt_ids: &[u32],
        n_new: usize,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<Vec<u32>> {
        Qwen4ExpRunner::generate_greedy(self, prompt_ids, n_new, on_token)
    }

    fn prefill_logits_reusing(
        &mut self,
        prompt: &[u32],
        snap: &SessionSnapshot,
        reuse_len: usize,
    ) -> Result<Vec<f32>> {
        Qwen4ExpRunner::prefill_logits_reusing(self, prompt, snap, reuse_len)
    }

    fn export_session(&self) -> Option<SessionSnapshot> {
        Qwen4ExpRunner::export_session(self)
    }

    fn export_session_into(&self, recycle: &mut Vec<Vec<f32>>) -> Option<SessionSnapshot> {
        Qwen4ExpRunner::export_session_into(self, recycle)
    }

    fn export_session_wire_into(&self, fmt: SnapshotWireFormat, out: &mut Vec<u8>) -> Option<usize> {
        Qwen4ExpRunner::export_session_wire_into(self, fmt, out)
    }

    fn export_taps_preseed_wire_into(
        &self,
        fmt: SnapshotWireFormat,
        out: &mut Vec<u8>,
    ) -> Option<usize> {
        Qwen4ExpRunner::export_taps_preseed_wire_into(self, fmt, out)
    }

    fn export_session_wire_without_taps_into(
        &self,
        fmt: SnapshotWireFormat,
        out: &mut Vec<u8>,
    ) -> Option<usize> {
        Qwen4ExpRunner::export_session_wire_without_taps_into(self, fmt, out)
    }

    fn restore_session(&mut self, snap: &SessionSnapshot) -> bool {
        Qwen4ExpRunner::restore_session(self, snap)
    }

    fn continue_from_live(&mut self, prompt: &[u32], live_len: usize) -> Result<Option<Vec<f32>>> {
        Qwen4ExpRunner::continue_from_live(self, prompt, live_len)
    }
}

pub(crate) fn path_str(p: &Path) -> Result<&str> {
    p.to_str()
        .ok_or_else(|| anyhow::anyhow!("qwen4exp: {p:?} is not valid UTF-8"))
}

/// Probe sibling split GGUF shards (`-00001-of-000NN.gguf` -> `-00002-of-000NN.gguf`, …)
/// for [`PLE_TABLE_TENSOR`] when shard 1 does not carry it directly.
pub(crate) fn discover_split_ple_shard(
    first_shard: &Path,
    head_dim: usize,
) -> Option<std::path::PathBuf> {
    let name = first_shard.file_name()?.to_str()?;
    let stem = name.strip_suffix(".gguf")?;
    let of_pos = stem.rfind("-of-")?;
    let total_str = &stem[of_pos + 4..];
    let total: usize = total_str.parse().ok()?;
    let prefix_and_idx = &stem[..of_pos];
    let dash_pos = prefix_and_idx.rfind('-')?;
    let prefix = &prefix_and_idx[..dash_pos + 1];
    let idx_width = prefix_and_idx.len() - (dash_pos + 1);
    let dir = first_shard.parent()?;
    for shard in 2..=total {
        let candidate = dir.join(format!("{prefix}{shard:0idx_width$}-of-{total_str}.gguf"));
        if candidate.is_file()
            && let Ok(hdr) = rlx_gguf::GgufFile::header_from_path(&candidate)
            && let Some(t) = hdr.get(PLE_TABLE_TENSOR)
            && t.shape.first().copied() == Some(head_dim)
        {
            return Some(candidate);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::SharedPackedLoader;
    use anyhow::{Result, bail};
    use rlx_core::weight_loader::WeightLoader;
    use rlx_ir::quant::QuantScheme;
    use std::collections::{HashMap, HashSet};

    struct MockPackedLoader {
        dense: HashMap<String, (Vec<f32>, Vec<usize>)>,
        packed: HashMap<String, (Vec<u8>, QuantScheme, Vec<usize>)>,
        taken: HashSet<String>,
        use_streaming: bool,
        take_packed_calls: usize,
    }

    impl WeightLoader for MockPackedLoader {
        fn len(&self) -> usize {
            self.dense.len() + self.packed.len()
        }
        fn remaining_keys(&self) -> Vec<String> {
            self.dense
                .keys()
                .chain(self.packed.keys())
                .filter(|k| !self.taken.contains(*k))
                .cloned()
                .collect()
        }
        fn take(&mut self, key: &str) -> Result<(Vec<f32>, Vec<usize>)> {
            if !self.taken.insert(key.to_string()) {
                bail!("duplicate take on {key}");
            }
            self.dense
                .get(key)
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("missing {key}"))
        }
        fn take_transposed(&mut self, key: &str) -> Result<(Vec<f32>, Vec<usize>)> {
            if !self.taken.insert(key.to_string()) {
                bail!("duplicate take_transposed on {key}");
            }
            let (v, s) = self
                .dense
                .get(key)
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("missing {key}"))?;
            Ok((v.into_iter().rev().collect(), vec![s[1], s[0]]))
        }
        fn packed_meta(&self, key: &str) -> Option<(QuantScheme, Vec<usize>)> {
            self.packed.get(key).map(|(_, q, s)| (*q, s.clone()))
        }
        fn read_tensor_bytes_into(&self, key: &str, buf: &mut Vec<u8>) -> Result<bool> {
            if !self.use_streaming {
                return Ok(false);
            }
            if let Some((b, _, _)) = self.packed.get(key) {
                buf.clear();
                buf.extend_from_slice(b);
                return Ok(true);
            }
            Ok(false)
        }
        fn tensor_bytes_borrowed(&self, key: &str) -> Option<&[u8]> {
            self.packed.get(key).map(|(b, _, _)| b.as_slice())
        }
        fn take_packed(
            &mut self,
            key: &str,
        ) -> Result<Option<rlx_core::weight_map::PackedWeightTensor>> {
            if self.taken.contains(key) {
                bail!("weight already taken: {key}");
            }
            self.take_packed_calls += 1;
            if let Some(v) = self.packed.get(key) {
                self.taken.insert(key.to_string());
                return Ok(Some(v.clone()));
            }
            if self.dense.contains_key(key) {
                return Ok(None);
            }
            bail!("missing {key}")
        }
    }

    #[test]
    fn shared_packed_loader_memoizes_dense_and_reads_packed_nondestructively() -> Result<()> {
        let mut inner = MockPackedLoader {
            dense: HashMap::from([
                ("norm.weight".into(), (vec![1.0, 2.0, 3.0, 4.0], vec![2, 2])),
                ("proj.weight".into(), (vec![5.0, 6.0, 7.0, 8.0], vec![2, 2])),
            ]),
            packed: HashMap::from([(
                "blk.0.attn_q.weight".into(),
                (vec![0xaa, 0xbb, 0xcc], QuantScheme::GgufQ4K, vec![64, 64]),
            )]),
            taken: HashSet::new(),
            use_streaming: true,
            take_packed_calls: 0,
        };
        {
            let mut shared = SharedPackedLoader::new(&mut inner);
            assert!(shared.take_packed("norm.weight")?.is_none());
            let a = shared.take("norm.weight")?;
            assert!(shared.take_packed("norm.weight")?.is_none());
            let b = shared.take("norm.weight")?;
            assert_eq!(a, b);
            let t1 = shared.take_transposed("proj.weight")?;
            assert!(shared.take_packed("proj.weight")?.is_none());
            let t2 = shared.take_transposed("proj.weight")?;
            assert_eq!(t1, t2);
            let p1 = shared.take_packed("blk.0.attn_q.weight")?.expect("packed");
            let p2 = shared.take_packed("blk.0.attn_q.weight")?.expect("packed");
            assert_eq!(p1, p2);
        }
        assert_eq!(inner.take_packed_calls, 1);
        assert!(
            inner
                .remaining_keys()
                .contains(&"blk.0.attn_q.weight".to_string())
        );
        inner.use_streaming = false;
        let mut shared2 = SharedPackedLoader::new(&mut inner);
        let p3 = shared2
            .take_packed("blk.0.attn_q.weight")?
            .expect("borrowed");
        assert_eq!(p3.0, vec![0xaa, 0xbb, 0xcc]);
        Ok(())
    }
}
