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

//! The DFlash propose/verify loop.
//!
//! ## Who owns what
//!
//! [`DflashDrafter`] owns the three compiled graphs and the drafter's KV cache
//! and knows nothing about any particular target. [`DflashTarget`] is the small
//! surface a target model must expose: run one verification pass and hand back
//! per-slot distributions *and* the residual taps those slots produced.
//! [`DflashLoop`] drives the two.
//!
//! Keeping the taps in the same return value as the distributions is not
//! incidental — the target's verification forward is exactly the forward that
//! produces the taps for the tokens it just committed, so asking for them
//! separately would mean running the target twice.
//!
//! ## One round
//!
//! ```text
//!   drafter: [anchor, MASK, …] --decode--> draft tokens (+ slate dists)
//!   target:  [anchor, draft…]  --verify--> per-slot dists + per-slot taps
//!   accept:  maximal coupling over the slates -> accepted prefix + 1 bonus
//!   inject:  taps for slots 0..=accepted  ->  drafter KV cache
//!   next anchor = the bonus token (its taps arrive with the NEXT verify)
//! ```
//!
//! Slot 0 of the verify pass is the *previous* anchor: it was in the noise
//! block, so its KV never came from the injection path and it is still missing
//! from the drafter's cache. Injecting `0..=accepted` closes that gap exactly.
//!
//! ## Shapes are fixed up front
//!
//! Every graph is compiled in [`DflashDrafter::new`], never mid-generation:
//! the encoder and injection run at a fixed chunk width (short batches are
//! zero-padded, which is safe because injection is per-position), and the
//! decoder gets one graph per power-of-two cache bucket with the slack hidden
//! by `attn_mask`. A graph keyed on the exact `past_seq` would recompile once
//! per accepted token.
//!
//! ## Two limits that come out of that choice
//!
//! **Sliding-window attention is not supported past the window.** Padding the
//! cache breaks the identity `key index == absolute position` (real keys sit at
//! `0..n_past`, the block at `cap..cap+block`), and rlx derives a positional
//! mask's origin from `k_seq - q_seq`. So `MaskKind::SlidingWindow` would
//! measure the window from the wrong place, and a `[batch, key_len]` value mask
//! cannot express a per-query window at all. Inside the window the padding mask
//! is exact and the two agree, so [`DflashDrafter::new`] refuses a
//! `max_context` larger than the checkpoint's window rather than quietly
//! attending outside it.
//!
//! **Shared params are held once per bucket.** `token_embd.weight` and
//! `output.weight` come from the target and are uploaded into every decoder
//! graph, so N buckets cost N copies. On a 248k-vocab target that is ~5 GB
//! each; set `min_bucket == max_context` for a single bucket when memory-bound.

use std::collections::HashMap;

use anyhow::{Context, Result, bail};
use rlx_core::weight_loader::WeightLoader;
use rlx_ir::{DType, Philox4x32};
use rlx_runtime::spec_decode::{AcceptDecision, SparseDist, speculative_accept_sparse};
use rlx_runtime::{CompiledGraph, Device, Session};

use crate::builder::{
    DecoderOutputs, ShortlistPlan, build_decoder_graph_batched_rope,
    build_decoder_graph_with_rocm_windowed, build_enc_kv_inject_graph_with_rocm_opts,
};
use crate::config::{DflashConfig, hf_to_dflash_name};
use crate::selector::{
    DinkelbachConfig, OnlineAcceptCalibrator, RatePruneConfig, SelectorLattice, SelectorSampling,
    VerifyCostModel, row_top2_margin, verify_bucket_for_width, walk_lattice_dinkelbach_at_pos,
    walk_lattice_rate_prune_calibrated, walk_lattice_with_min_conf,
};
use crate::speculate::SpecStats;

/// One verification pass from the target.
#[derive(Debug, Clone, Default)]
pub struct TargetStep {
    /// Post-sampler distribution at each of the `draft.len() + 1` slots:
    /// slot 0 conditions on the anchor, slot `i` on `draft[..i]`. Sparse
    /// because a target with top-k/top-p applied is sparse anyway.
    pub dists: Vec<SparseDist>,
    /// Residual taps for the same slots, row-major
    /// `[(draft.len() + 1), n_taps * hidden]`, layers concatenated in
    /// `cfg.target_layers` order.
    pub taps: Vec<f32>,
}

/// What a target model must expose to be drafted for.
pub trait DflashTarget {
    /// `target_layers.len() * hidden` — the width of one tap row.
    fn tap_dim(&self) -> usize;

    /// Run the prompt through the target.
    ///
    /// Returns taps for **every** prompt token (`prompt.len()` rows) and at
    /// least one distribution, the last of which is the target's choice for
    /// the token that follows the prompt. That token becomes the first anchor;
    /// its own taps arrive with the first verification pass, exactly as they do
    /// for every later anchor.
    fn prefill(&mut self, prompt: &[u32]) -> Result<TargetStep>;

    /// Run `[anchor] ++ draft` through the target in one forward.
    ///
    /// `draft` may be empty, in which case this is a plain single-token step
    /// and the result has exactly one slot.
    fn step(&mut self, anchor: u32, draft: &[u32]) -> Result<TargetStep>;

    /// Drop everything the target speculatively appended past `keep` of the
    /// drafted tokens. Called after every round, since the target ran over the
    /// whole draft but only a prefix was accepted.
    fn rollback(&mut self, keep: usize) -> Result<()>;
}

/// A [`DflashTarget`] assembled from closures.
///
/// The drafter deliberately does not depend on any model crate: a target is
/// whatever can run tokens and hand back taps. This lets a caller who already
/// drives, say, an rlx-qwen3 decode loop plug it in without writing an impl,
/// and keeps the model wiring on the model's side of the fence.
///
/// The two closures must agree with [`DflashTarget`]'s contract — `prefill`
/// returns one tap row per prompt token, `step` returns `draft.len() + 1` slots
/// of both taps and distributions. [`DflashLoop`] checks the widths and refuses
/// rather than fusing mismatched taps through `fc`.
pub struct CallbackTarget<P, S, R> {
    tap_dim: usize,
    prefill: P,
    step: S,
    rollback: R,
}

impl<P, S, R> CallbackTarget<P, S, R>
where
    P: FnMut(&[u32]) -> Result<TargetStep>,
    S: FnMut(u32, &[u32]) -> Result<TargetStep>,
    R: FnMut(usize) -> Result<()>,
{
    pub fn new(tap_dim: usize, prefill: P, step: S, rollback: R) -> Self {
        Self {
            tap_dim,
            prefill,
            step,
            rollback,
        }
    }
}

impl<P, S, R> DflashTarget for CallbackTarget<P, S, R>
where
    P: FnMut(&[u32]) -> Result<TargetStep>,
    S: FnMut(u32, &[u32]) -> Result<TargetStep>,
    R: FnMut(usize) -> Result<()>,
{
    fn tap_dim(&self) -> usize {
        self.tap_dim
    }
    fn prefill(&mut self, prompt: &[u32]) -> Result<TargetStep> {
        (self.prefill)(prompt)
    }
    fn step(&mut self, anchor: u32, draft: &[u32]) -> Result<TargetStep> {
        (self.step)(anchor, draft)
    }
    fn rollback(&mut self, keep: usize) -> Result<()> {
        (self.rollback)(keep)
    }
}

/// Knobs that change what gets compiled, so they are fixed at construction.
#[derive(Debug, Clone)]
pub struct DrafterOptions {
    pub device: Device,
    /// Largest committed context the drafter will ever hold. Decides the
    /// bucket ladder; exceeding it is an error rather than a silent truncation.
    pub max_context: usize,
    /// Smallest cache bucket. Rounds below this still pad up to it.
    pub min_bucket: usize,
    /// Greedy, or sample the selector path at this temperature. Sampling is
    /// what makes the sparse-coupling verify meaningful; greedy drafts are
    /// verified by prefix agreement instead.
    pub sampling: SelectorSampling,
    /// Drop a draft shorter than this rather than spend a target forward on it.
    pub n_min: usize,
    /// Greedy confidence early-stop threshold (`0.0` disables early-stop).
    pub min_conf: f32,
    pub seed: u64,
    /// Feed pre-gathered `[batch, block, hidden]` noise embeddings from the host
    /// instead of uploading `token_embd.weight` onto the device.
    pub host_embed: bool,
    /// Maximum verify/burst block size (`16` enables `B=8 -> B=16`, `K_max=15`).
    pub max_block_size: usize,
    /// Use Logistic Dinkelbach verify-width selector (Ciru v6.0).
    pub use_dinkelbach: bool,
    /// Use TensorFold `ratePruneTree` adaptive verify-width pruning (`M in {1,2,4,8}`).
    pub use_rate_prune: bool,
    /// Calibrated hardware verify latency model for Dinkelbach / ratePrune width selection.
    pub cost_model: VerifyCostModel,
    /// Logistic Dinkelbach hyperparameters.
    pub dinkelbach: DinkelbachConfig,
    /// TensorFold `ratePruneTree` hyperparameters.
    pub rate_prune: RatePruneConfig,
    /// Enable online per-request logistic calibration over draft margins (`RLX_DFLASH_ONLINE_CAL=1`).
    pub online_cal: bool,
}

impl Default for DrafterOptions {
    fn default() -> Self {
        let n_min = std::env::var("RLX_DFLASH_N_MIN")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(1);
        let min_conf = std::env::var("RLX_DFLASH_MIN_CONF")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .unwrap_or(0.20);
        let no_burst = std::env::var("RLX_DFLASH_NO_BURST")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "on"));
        let max_block_size = if no_burst {
            0
        } else {
            std::env::var("RLX_DFLASH_MAX_BLOCK")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(16)
        };
        let use_dinkelbach = std::env::var("RLX_DFLASH_NO_DINKELBACH")
            .ok()
            .is_none_or(|v| !matches!(v.trim(), "1" | "true" | "on"));
        let use_rate_prune = rlx_ir::env::flag("RLX_DFLASH_RATE_PRUNE");
        let online_cal = rlx_ir::env::flag("RLX_DFLASH_ONLINE_CAL");
        Self {
            device: Device::Cpu,
            max_context: 4096,
            min_bucket: 128,
            sampling: SelectorSampling::Greedy,
            n_min,
            min_conf,
            seed: 0x5eed,
            host_embed: false,
            max_block_size,
            use_dinkelbach,
            use_rate_prune,
            cost_model: VerifyCostModel::from_env(),
            dinkelbach: DinkelbachConfig::from_env(),
            rate_prune: RatePruneConfig::from_env(),
            online_cal,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DraftWeightQuant {
    None,
    Q8_0,
    Q4K,
}

impl DraftWeightQuant {
    fn from_env() -> Self {
        match rlx_ir::env::var("RLX_DFLASH_WEIGHT_QUANT") {
            Some(v) => match v.trim().to_ascii_lowercase().as_str() {
                "none" | "f32" | "0" | "off" | "false" => Self::None,
                "q4_k" | "q4k" => Self::Q4K,
                _ => Self::Q8_0,
            },
            None => Self::Q8_0,
        }
    }
}

fn is_dflash_linear_proj(key: &str) -> bool {
    if matches!(key, "fc.weight" | "selector_hidden.weight") {
        return true;
    }
    let Some(rest) = key.strip_prefix("blk.") else {
        return false;
    };
    let Some((_, tail)) = rest.split_once('.') else {
        return false;
    };
    matches!(
        tail,
        "attn_q.weight"
            | "attn_k.weight"
            | "attn_v.weight"
            | "attn_output.weight"
            | "ffn_gate.weight"
            | "ffn_up.weight"
            | "ffn_down.weight"
            | "attn_conv_proj.weight"
            | "ffn_conv_proj.weight"
    )
}

fn transpose_2d_f32(data: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let src_row = &data[r * cols..(r + 1) * cols];
        for (c, &v) in src_row.iter().enumerate() {
            out[c * rows + r] = v;
        }
    }
    out
}

/// Adapts an HF safetensors drafter [`WeightLoader`] via [`hf_to_dflash_name`],
/// optionally forwarding `"output.weight"` from a target [`WeightLoader`] so
/// quantized LM heads remain packed instead of expanding to F32, and packing
/// 2D drafter projections on load (`RLX_DFLASH_WEIGHT_QUANT`, default `q8_0`).
pub struct HfDflashLoader {
    draft: Box<dyn WeightLoader>,
    target: Option<Box<dyn WeightLoader>>,
    map: HashMap<String, String>,
    packed_draft: HashMap<String, (rlx_ir::quant::QuantScheme, Vec<usize>, Vec<u8>)>,
    fallback_f32: HashMap<String, (Vec<f32>, Vec<usize>)>,
}

impl HfDflashLoader {
    pub fn new(draft: Box<dyn WeightLoader>, target: Option<Box<dyn WeightLoader>>) -> Self {
        Self::with_quant(draft, target, DraftWeightQuant::from_env())
    }

    fn with_quant(
        mut draft: Box<dyn WeightLoader>,
        target: Option<Box<dyn WeightLoader>>,
        quant: DraftWeightQuant,
    ) -> Self {
        let map: HashMap<String, String> = draft
            .remaining_keys()
            .into_iter()
            .filter_map(|k| hf_to_dflash_name(&k).map(|v| (v, k)))
            .collect();
        let mut packed_draft = HashMap::new();
        let mut fallback_f32 = HashMap::new();
        if let Some((ggml_ty, scheme, k_align)) = match quant {
            DraftWeightQuant::None => None,
            DraftWeightQuant::Q8_0 => Some((
                rlx_gguf::GgmlType::Q8_0,
                rlx_ir::quant::QuantScheme::GgufQ8_0,
                128usize,
            )),
            DraftWeightQuant::Q4K => Some((
                rlx_gguf::GgmlType::Q4K,
                rlx_ir::quant::QuantScheme::GgufQ4K,
                256usize,
            )),
        } {
            let mut total_bytes = 0usize;
            for (dflash_key, hf_key) in &map {
                if !is_dflash_linear_proj(dflash_key) {
                    continue;
                }
                if let Ok((data, shape)) = draft.take(hf_key) {
                    let can_pack = shape.len() == 2
                        && shape[1] >= k_align
                        && shape[1].is_multiple_of(k_align)
                        && data.len() == shape[0] * shape[1];
                    if can_pack
                        && let Ok(bytes) = rlx_gguf::quantize::quantize(&data, ggml_ty)
                    {
                        total_bytes += bytes.len();
                        packed_draft.insert(dflash_key.clone(), (scheme, shape, bytes));
                    } else {
                        fallback_f32.insert(dflash_key.clone(), (data, shape));
                    }
                }
            }
            if rlx_ir::env::flag("RLX_DFLASH_PROF") {
                eprintln!(
                    "[rlx-dflash] quantized {} HF drafter projections to {:?} ({:.1} MiB packed)",
                    packed_draft.len(),
                    quant,
                    total_bytes as f64 / (1024.0 * 1024.0)
                );
            }
        }
        Self {
            draft,
            target,
            map,
            packed_draft,
            fallback_f32,
        }
    }

    fn src(&self, key: &str) -> Result<&str> {
        self.map
            .get(key)
            .map(String::as_str)
            .with_context(|| format!("dflash: HF checkpoint has no tensor for {key}"))
    }
}

impl WeightLoader for HfDflashLoader {
    fn len(&self) -> usize {
        self.map.len() + usize::from(self.target.is_some())
    }
    fn remaining_keys(&self) -> Vec<String> {
        let mut keys: Vec<String> = self.map.keys().cloned().collect();
        if self.target.is_some() {
            keys.push("output.weight".to_string());
        }
        keys
    }
    fn take(&mut self, key: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        if key == "output.weight"
            && let Some(ref mut tgt) = self.target
        {
            return tgt.take("output.weight");
        }
        if let Some(v) = self.fallback_f32.remove(key) {
            return Ok(v);
        }
        let s = self.src(key)?.to_string();
        self.draft.take(&s)
    }
    fn take_transposed(&mut self, key: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        if key == "output.weight"
            && let Some(ref mut tgt) = self.target
        {
            return tgt.take_transposed("output.weight");
        }
        if let Some((data, shape)) = self.fallback_f32.remove(key) {
            if shape.len() == 2 {
                let (r, c) = (shape[0], shape[1]);
                return Ok((transpose_2d_f32(&data, r, c), vec![c, r]));
            }
            return Ok((data, shape));
        }
        let s = self.src(key)?.to_string();
        self.draft.take_transposed(&s)
    }
    fn packed_meta(&self, key: &str) -> Option<(rlx_ir::quant::QuantScheme, Vec<usize>)> {
        if key == "output.weight" {
            return self
                .target
                .as_ref()
                .and_then(|t| t.packed_meta("output.weight"));
        }
        self.packed_draft
            .get(key)
            .map(|(scheme, shape, _)| (*scheme, shape.clone()))
    }
    fn tensor_bytes_borrowed(&self, key: &str) -> Option<&[u8]> {
        if key == "output.weight" {
            return self
                .target
                .as_ref()
                .and_then(|t| t.tensor_bytes_borrowed("output.weight"));
        }
        self.packed_draft.get(key).map(|(_, _, bytes)| bytes.as_slice())
    }
    fn read_tensor_bytes_into(&self, key: &str, buf: &mut Vec<u8>) -> Result<bool> {
        if key == "output.weight"
            && let Some(ref tgt) = self.target
        {
            return tgt.read_tensor_bytes_into("output.weight", buf);
        }
        Ok(false)
    }
}

/// Memoizing loader shim — public because *any* caller building more than one
/// DFlash graph from one checkpoint needs it.
///
/// Building N graphs from one checkpoint means reading each weight N times,
/// but `WeightLoader::take` is destructive by design (so callers can spot
/// weights they never used). This remembers what it handed out.
///
/// The packed K-quant path is *not* memoized and does not need to be —
/// `packed_meta` / `tensor_bytes_borrowed` are non-destructive borrows, so on a
/// K-quant checkpoint the big tensors cost nothing extra here. Only dense F32
/// tensors are held, which on an all-F32 checkpoint is one full copy.
pub struct ReplayLoader<'a> {
    inner: &'a mut dyn WeightLoader,
    plain: HashMap<String, (Vec<f32>, Vec<usize>)>,
    transposed: HashMap<String, (Vec<f32>, Vec<usize>)>,
}

impl<'a> ReplayLoader<'a> {
    pub fn new(inner: &'a mut dyn WeightLoader) -> Self {
        Self {
            inner,
            plain: HashMap::new(),
            transposed: HashMap::new(),
        }
    }
}

impl WeightLoader for ReplayLoader<'_> {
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
    fn tensor_bytes_borrowed(&self, key: &str) -> Option<&[u8]> {
        self.inner.tensor_bytes_borrowed(key)
    }
    /// Forwarded so `bind` can `pread` instead of borrowing the mmap. Without
    /// this the trait default returns `false` and the streaming upload
    /// silently falls back to the borrow.
    fn read_tensor_bytes_into(&self, key: &str, buf: &mut Vec<u8>) -> Result<bool> {
        self.inner.read_tensor_bytes_into(key, buf)
    }
    fn packed_meta(&self, key: &str) -> Option<(rlx_ir::quant::QuantScheme, Vec<usize>)> {
        self.inner.packed_meta(key)
    }
    fn arch_hint(&self) -> Option<&str> {
        self.inner.arch_hint()
    }
}

fn bind(
    compiled: &mut CompiledGraph,
    params: HashMap<String, Vec<f32>>,
    packed: &HashMap<String, (rlx_ir::quant::QuantScheme, Vec<usize>)>,
    weights: &dyn WeightLoader,
    shortlist: Option<ShortlistPlan>,
) -> Result<()> {
    for (name, data) in &params {
        if compiled.param_already_set(name) {
            continue;
        }
        compiled.set_param(name, data);
    }
    // `pread` into one reused scratch rather than borrowing the mmap:
    // `set_param_typed` copies through the slice it is given, so a borrow
    // faults in every page of the checkpoint and leaves a second full-size
    // copy resident (unreclaimable on macOS short of `munmap`). Falls back to
    // the borrow when the loader has no streaming backing. Revert:
    // RLX_DFLASH_MMAP_UPLOAD=1.
    let stream = !rlx_ir::env::flag("RLX_DFLASH_MMAP_UPLOAD");
    let mut scratch: Vec<u8> = Vec::new();
    for (name, (scheme, shape)) in packed {
        if compiled.param_already_set(name) {
            continue;
        }
        let want_elems: usize = shape.iter().product();
        let want_bytes = crate::builder::packed_byte_len(*scheme, want_elems);
        let is_shortlist_lm = name == "output.weight" && shortlist.is_some();
        if stream && weights.read_tensor_bytes_into(name, &mut scratch)? {
            if is_shortlist_lm && let Some(sl) = shortlist {
                let h = shape.get(1).copied().unwrap_or(0);
                if let Some(row_bytes) = crate::builder::packed_byte_len(*scheme, h)
                    && scratch.len() >= sl.ctrl_end * row_bytes
                {
                    let mut spliced = Vec::with_capacity(sl.total_rows() * row_bytes);
                    spliced.extend_from_slice(&scratch[..sl.common_end * row_bytes]);
                    spliced.extend_from_slice(
                        &scratch[sl.ctrl_start * row_bytes..sl.ctrl_end * row_bytes],
                    );
                    compiled.set_param_typed(name, &spliced, DType::U8);
                    continue;
                }
            }
            let slice = want_bytes
                .and_then(|n| scratch.get(..n))
                .unwrap_or(&scratch);
            compiled.set_param_typed(name, slice, DType::U8);
            continue;
        }
        let bytes = weights
            .tensor_bytes_borrowed(name)
            .with_context(|| format!("dflash: packed bytes for {name}"))?;
        if is_shortlist_lm && let Some(sl) = shortlist {
            let h = shape.get(1).copied().unwrap_or(0);
            if let Some(row_bytes) = crate::builder::packed_byte_len(*scheme, h)
                && bytes.len() >= sl.ctrl_end * row_bytes
            {
                let mut spliced = Vec::with_capacity(sl.total_rows() * row_bytes);
                spliced.extend_from_slice(&bytes[..sl.common_end * row_bytes]);
                spliced
                    .extend_from_slice(&bytes[sl.ctrl_start * row_bytes..sl.ctrl_end * row_bytes]);
                compiled.set_param_typed(name, &spliced, DType::U8);
                continue;
            }
        }
        let slice = want_bytes.and_then(|n| bytes.get(..n)).unwrap_or(bytes);
        compiled.set_param_typed(name, slice, DType::U8);
    }
    Ok(())
}

/// Rolling `k=15` prompt + committed-output suffix matcher (Ciru v6.0),
/// backed by O(1) hash-chained [`crate::edit_copy::PromptLookup`] and online
/// edit-replacement learning [`crate::edit_copy::EditCopy`] (ported from
/// HelgeMagnusKeck/Nibbler-Kernel-Nvidia-Qwen4-35B-A3B, MIT License).
#[derive(Debug, Clone)]
pub struct VerbatimLookup {
    pub k_max: usize,
    pub min_match: usize,
    pub max_match: usize,
    lookup: crate::edit_copy::PromptLookup,
    edit_copy: crate::edit_copy::EditCopy,
    last_pushed_len: usize,
}

impl VerbatimLookup {
    pub fn new(k_max: usize) -> Self {
        Self {
            k_max,
            min_match: 3,
            max_match: 8,
            lookup: crate::edit_copy::PromptLookup::new(),
            edit_copy: crate::edit_copy::EditCopy::new(),
            last_pushed_len: 0,
        }
    }

    pub fn clear(&mut self) {
        self.lookup.clear();
        self.edit_copy.clear();
        self.min_match = 3;
        self.last_pushed_len = 0;
    }

    pub fn push(&mut self, toks: &[u32]) {
        self.lookup.push(toks);
        self.last_pushed_len = toks.len();
    }

    pub fn history(&self) -> &[u32] {
        self.lookup.tokens()
    }

    pub fn set_history(&mut self, toks: &[u32]) {
        self.lookup.set_history(toks);
        self.edit_copy.clear();
        self.min_match = 3;
        self.last_pushed_len = toks.len();
    }

    /// Adapt `min_match` upward on false-positive hits (`accepted < 2`) up to 5,
    /// and relax back to 3 on strong verbatim hits (`accepted >= 4`).
    pub fn record_outcome(&mut self, accepted: usize) {
        if accepted < 2 {
            self.min_match = (self.min_match + 1).min(5);
        } else if accepted >= 4 {
            self.min_match = 3;
        }
    }

    /// Update `EditCopy` state after committed tokens have been pushed.
    pub fn observe_round(
        &mut self,
        drafted: bool,
        offered: usize,
        kept: usize,
        rejected: bool,
        emitted: usize,
    ) {
        if std::env::var("RLX_DFLASH_NO_EDIT_COPY")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "on"))
        {
            return;
        }
        self.edit_copy
            .observe(&self.lookup, drafted, offered, kept, rejected, emitted);
    }

    #[inline]
    pub fn last_pushed_len(&self) -> usize {
        self.last_pushed_len
    }

    /// Match the longest recent suffix `[min_match..=max_match]` ending at `anchor`
    /// earlier in `history` and return up to `k_max` continuation tokens.
    pub fn match_tokens(&self, anchor: u32, max_k: usize) -> Option<Vec<u32>> {
        let cap_k = max_k.min(self.k_max);
        if cap_k == 0 || self.lookup.tokens().is_empty() {
            return None;
        }
        let m = self.lookup.find_with_anchor(anchor);
        if m.length < self.min_match {
            return None;
        }
        let toks = self.lookup.proposal_tokens(&m, cap_k);
        (!toks.is_empty()).then_some(toks)
    }

    /// Match with `EditCopy` enhancement (learns renames/edits across copy runs).
    /// Set `RLX_DFLASH_NO_EDIT_COPY=1` to fall back to plain [`Self::match_tokens`].
    pub fn match_tokens_edit(&mut self, anchor: u32, max_k: usize) -> Option<Vec<u32>> {
        let cap_k = max_k.min(self.k_max);
        if cap_k == 0 || self.lookup.tokens().is_empty() {
            return None;
        }
        let plain = self.lookup.find_with_anchor(anchor);
        let edit_disabled = std::env::var("RLX_DFLASH_NO_EDIT_COPY")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "on"));
        if edit_disabled {
            if plain.length < self.min_match {
                return None;
            }
            let toks = self.lookup.proposal_tokens(&plain, cap_k);
            return (!toks.is_empty()).then_some(toks);
        }
        let enhanced = self.edit_copy.propose(&mut self.lookup, plain, cap_k);
        if enhanced.length < self.min_match {
            return None;
        }
        let toks = self.lookup.proposal_tokens(&enhanced, cap_k);
        (!toks.is_empty()).then_some(toks)
    }
}

/// Burst-gating controller (`B=8 -> B=16`, `K_max=15`) driven by acceptance streaks.
#[derive(Debug, Clone)]
pub struct BurstState {
    base_block: usize,
    burst_block: usize,
    in_burst: bool,
    high_streak: usize,
}

impl BurstState {
    pub fn new(base_block: usize, burst_block: usize) -> Self {
        Self {
            base_block,
            burst_block: burst_block.max(base_block),
            in_burst: false,
            high_streak: 0,
        }
    }

    pub fn reset(&mut self) {
        self.in_burst = false;
        self.high_streak = 0;
    }

    #[inline]
    pub fn active_block(&self) -> usize {
        if self.in_burst {
            self.burst_block
        } else {
            self.base_block
        }
    }

    #[inline]
    pub fn is_burst(&self) -> bool {
        self.in_burst
    }

    pub fn parts(&self) -> (bool, usize) {
        (self.in_burst, self.high_streak)
    }

    pub fn restore_parts(&mut self, in_burst: bool, high_streak: usize) {
        self.in_burst = in_burst && self.burst_block > self.base_block;
        self.high_streak = high_streak;
    }

    pub fn record(&mut self, draft_len: usize, accepted: usize) {
        if self.burst_block <= self.base_block {
            return;
        }
        if !self.in_burst {
            if draft_len >= self.base_block.saturating_sub(1) && accepted + 1 >= self.base_block {
                self.high_streak += 1;
                if self.high_streak >= 2 {
                    self.in_burst = true;
                    self.high_streak = 0;
                }
            } else if accepted + 1 < self.base_block {
                self.high_streak = 0;
            }
        } else if accepted < (self.base_block / 2).max(2) {
            self.in_burst = false;
            self.high_streak = 0;
        }
    }
}

/// Pre-allocated host scratch buffers sized once to `(max_context, max_block_size)`
/// so proposing never reallocates or resizes during generation.
struct ScratchBufs {
    past_bufs: Vec<Vec<f32>>,
    attn_mask: Vec<f32>,
    tokens: Vec<f32>,
    noise_embeds: Vec<f32>,
    /// Pre-gathered `(max_block - 1)` copies of the `[MASK]` embedding row (`mask_x_`).
    mask_x: Vec<f32>,
    mask_x_ready: bool,
    /// Precomputed RoPE inverse frequencies `1 / theta^(2*i / head_dim)` (length `half_hd`).
    inv_freq: Vec<f64>,
    cos: Vec<f32>,
    sin: Vec<f32>,
    positions: Vec<usize>,
    /// Reusable per-round `inject()` staging buffers (zero heap allocation per round).
    inject_padded: Vec<f32>,
    inject_cos: Vec<f32>,
    inject_sin: Vec<f32>,
}

impl ScratchBufs {
    #[allow(clippy::too_many_arguments)]
    fn new(
        n_layers: usize,
        cache_cap: usize,
        kv_dim: usize,
        max_block: usize,
        max_inject_chunk: usize,
        tap_dim: usize,
        hidden: usize,
        head_dim: usize,
        rope_theta: f64,
        resident_kv: bool,
        rolling_window: bool,
        mask_token_id: Option<u32>,
    ) -> Self {
        let half_hd = head_dim / 2;
        let inv_freq: Vec<f64> = (0..half_hd)
            .map(|i| 1.0f64 / rope_theta.powf(2.0 * i as f64 / head_dim as f64))
            .collect();
        let past_bufs = if resident_kv {
            Vec::new()
        } else {
            vec![vec![0f32; cache_cap * kv_dim]; n_layers * 2]
        };
        let attn_mask_rows = if rolling_window { max_block } else { 1 };
        let mask_embed_rows = max_block.saturating_sub(1);
        Self {
            past_bufs,
            attn_mask: vec![0f32; attn_mask_rows * (cache_cap + max_block)],
            tokens: vec![mask_token_id.unwrap_or(0) as f32; max_block],
            noise_embeds: vec![0f32; max_block * hidden],
            mask_x: vec![0f32; mask_embed_rows * hidden],
            mask_x_ready: false,
            inv_freq,
            cos: vec![0f32; max_block * half_hd],
            sin: vec![0f32; max_block * half_hd],
            positions: vec![0usize; max_block],
            inject_padded: vec![0f32; max_inject_chunk * tap_dim],
            inject_cos: vec![0f32; max_inject_chunk * half_hd],
            inject_sin: vec![0f32; max_inject_chunk * half_hd],
        }
    }
}

/// Smallest power-of-two bucket at or above `n`, floored at `min`.
fn bucket_for(n: usize, min: usize) -> usize {
    let mut b = min.max(1);
    while b < n {
        b *= 2;
    }
    b
}

/// Serializable snapshot of a [`DflashDrafter`]'s mutable session state
/// (KV cache, `n_past`, verbatim context ring history, burst controller, RNG).
#[derive(Debug, Clone)]
pub struct DflashDrafterState {
    pub n_past: usize,
    pub kv_dim: usize,
    pub cache: Vec<Vec<f32>>,
    pub verbatim_history: Vec<u32>,
    pub burst_in: bool,
    pub burst_streak: usize,
    pub rng_words: [u32; 11],
    pub calibrator_words: Vec<f64>,
}

/// Batched prefill chunk width used when `DflashDrafter::inject` processes
/// at least 64 rows at once (turns ~149 sequential inject pairs into ~19).
const PREFILL_INJECT_CHUNK: usize = 64;

/// The drafter: fused encoder+inject graph, decoder buckets, and a KV cache.
pub struct DflashDrafter {
    cfg: DflashConfig,
    opts: DrafterOptions,
    /// Positions injected per fused encoder/inject call. Short batches zero-pad.
    chunk: usize,
    inject: CompiledGraph,
    /// Optional wider `(prefill_chunk, enc_inject)` pair for long tap injections.
    prefill_inject: Option<(usize, CompiledGraph)>,
    /// Decoder per cache bucket, ascending (`block = cfg.block_size`, e.g. 8).
    decoders: Vec<(usize, CompiledGraph, DecoderOutputs)>,
    /// Optional burst decoders (`block = max_block_size`, e.g. 16), ascending.
    burst_decoders: Vec<(usize, CompiledGraph, DecoderOutputs)>,
    /// `2 * n_layers` tensors, each `n_past * kv_proj_dim`.
    cache: Vec<Vec<f32>>,
    /// True when `past_k_i`/`past_v_i` and `dflash_fused` stay device-resident via GPU handles.
    resident_kv: bool,
    rolling_window: bool,
    ring_cap: usize,
    kv_handle_names: Vec<String>,
    n_past: usize,
    rng: Philox4x32,
    /// Shared params still waiting on the target's copy.
    missing_shared: Vec<String>,
    /// Host-resident embedding table when [`DrafterOptions::host_embed`] is enabled.
    host_embed: Option<std::sync::Arc<Vec<f32>>>,
    /// Host-resident DFlash2 selector codebooks `(sel_prev, sel_next)` when
    /// [`DrafterOptions::host_embed`] is enabled (`[vocab, selector_rank]` each).
    host_selector_codebooks: Option<(Vec<f32>, Vec<f32>)>,
    /// Pre-allocated host scratch sized to `(max_context, max_block_size)`.
    scratch: ScratchBufs,
    /// Burst width controller (`B=8 -> B=16`).
    burst_state: BurstState,
    /// Rolling `k=15` prompt/history verbatim matcher.
    verbatim: VerbatimLookup,
    last_was_verbatim: bool,
    /// Online logistic acceptance calibrator and most recent draft margins.
    calibrator: OnlineAcceptCalibrator,
    last_margins: Vec<f32>,
    max_block: usize,
}

impl DflashDrafter {
    /// Compile every graph the drafter will use.
    pub fn new(
        cfg: DflashConfig,
        weights: &mut dyn WeightLoader,
        opts: DrafterOptions,
    ) -> Result<Self> {
        if cfg.block_size < 2 {
            bail!(
                "dflash: block_size {} leaves no draft slots after the anchor",
                cfg.block_size
            );
        }
        let rolling_window = cfg.sliding_window.is_some_and(|w| opts.max_context > w);
        let ring_cap = cfg.sliding_window.filter(|_| rolling_window).unwrap_or(0);
        if rolling_window && ring_cap == 0 {
            bail!("dflash: sliding_window must be > 0 when rolling_window is active");
        }
        let mut w = ReplayLoader::new(weights);
        let device = opts.device;
        let chunk = cfg.block_size;

        let rocm_fused = matches!(device, Device::Rocm | Device::Cuda)
            && !rlx_ir::env::flag("RLX_DFLASH_ROCM_FUSED_DISABLE");

        let max_block = opts.max_block_size.max(cfg.block_size);
        let mut packed = HashMap::new();
        let (g, p) = build_enc_kv_inject_graph_with_rocm_opts(
            &cfg,
            &mut w,
            1,
            chunk,
            rocm_fused,
            &mut packed,
        )?;
        let mut inject = Session::new(device).compile(g);
        bind(&mut inject, p, &packed, &w, None)?;

        let prefill_inject = if opts.max_context >= PREFILL_INJECT_CHUNK
            && PREFILL_INJECT_CHUNK > chunk
        {
            let mut p_inj_packed = HashMap::new();
            let (pg_inj, pp_inj) = build_enc_kv_inject_graph_with_rocm_opts(
                &cfg,
                &mut w,
                1,
                PREFILL_INJECT_CHUNK,
                rocm_fused,
                &mut p_inj_packed,
            )?;
            let mut p_inj = Session::new(device).compile(pg_inj);
            bind(&mut p_inj, pp_inj, &p_inj_packed, &w, None)?;
            Some((PREFILL_INJECT_CHUNK, p_inj))
        } else {
            None
        };
        // Bucket ladder: one decoder per power-of-two cache capacity, or a single
        // O(1) modular ring bucket at `ring_cap = sliding_window` when `max_context > w`.
        let mut decoders = Vec::new();
        let mut burst_decoders = Vec::new();
        let mut missing_shared: Vec<String> = Vec::new();
        let mut cap = if rolling_window {
            ring_cap
        } else {
            opts.min_bucket.max(1)
        };
        loop {
            let mut packed = HashMap::new();
            let (g, p, meta) = build_decoder_graph_with_rocm_windowed(
                &cfg,
                &mut w,
                1,
                cfg.block_size,
                cap,
                opts.host_embed,
                rocm_fused,
                rolling_window,
                &mut packed,
            )?;
            let mut c = Session::new(device).compile(g);
            bind(&mut c, p, &packed, &w, meta.shortlist)?;
            if decoders.is_empty() {
                missing_shared = meta.shared_params.clone();
            }
            decoders.push((cap, c, meta));

            if max_block > cfg.block_size {
                let mut b_packed = HashMap::new();
                let (bg, bp, bmeta) = build_decoder_graph_with_rocm_windowed(
                    &cfg,
                    &mut w,
                    1,
                    max_block,
                    cap,
                    opts.host_embed,
                    rocm_fused,
                    rolling_window,
                    &mut b_packed,
                )?;
                let mut bc = Session::new(device).compile(bg);
                bind(&mut bc, bp, &b_packed, &w, bmeta.shortlist)?;
                burst_decoders.push((cap, bc, bmeta));
            }
            if rolling_window || cap >= opts.max_context {
                break;
            }
            cap = (cap * 2).min(opts.max_context);
        }

        let kv_handle_names: Vec<String> = (0..cfg.num_hidden_layers)
            .flat_map(|i| [format!("past_k_{i}"), format!("past_v_{i}")])
            .collect();
        let resident_kv = matches!(device, Device::Rocm | Device::Cuda | Device::Metal)
            && !rlx_ir::env::flag("RLX_DFLASH_NO_RESIDENT_KV")
            && decoders.iter_mut().all(|(_, dec, _)| {
                kv_handle_names
                    .iter()
                    .all(|n| dec.prepare_resident_gpu_handle(n))
            })
            && burst_decoders.iter_mut().all(|(_, dec, _)| {
                kv_handle_names
                    .iter()
                    .all(|n| dec.prepare_resident_gpu_handle(n))
            });

        let host_selector_codebooks = if opts.host_embed && cfg.dflash2.is_some() {
            let (prev, _) = w
                .take("selector_predecessor.weight")
                .context("dflash: loading selector_predecessor.weight on host")?;
            let (next, _) = w
                .take("selector_successor.weight")
                .context("dflash: loading selector_successor.weight on host")?;
            Some((prev, next))
        } else {
            None
        };

        let n_layers = cfg.num_hidden_layers;
        let max_inject_chunk = prefill_inject
            .as_ref()
            .map_or(chunk, |(p_chunk, _)| (*p_chunk).max(chunk));
        let scratch = ScratchBufs::new(
            n_layers,
            cap,
            cfg.kv_proj_dim(),
            max_block,
            max_inject_chunk,
            cfg.fused_input_dim(),
            cfg.hidden_size,
            cfg.head_dim,
            cfg.rope_theta,
            resident_kv,
            rolling_window,
            cfg.mask_token_id,
        );
        let burst_state = BurstState::new(cfg.block_size, max_block);
        let verbatim = VerbatimLookup::new(max_block.saturating_sub(1).min(15));
        Ok(Self {
            rng: Philox4x32::new(opts.seed),
            cfg,
            opts,
            chunk,
            inject,
            prefill_inject,
            decoders,
            burst_decoders,
            cache: vec![Vec::new(); n_layers * 2],
            resident_kv,
            rolling_window,
            ring_cap,
            kv_handle_names,
            n_past: 0,
            missing_shared,
            host_embed: None,
            host_selector_codebooks,
            scratch,
            burst_state,
            verbatim,
            last_was_verbatim: false,
            calibrator: OnlineAcceptCalibrator::default(),
            last_margins: Vec::new(),
            max_block,
        })
    }

    pub fn set_host_embed(&mut self, table: std::sync::Arc<Vec<f32>>) {
        let h = self.cfg.hidden_size;
        self.scratch.mask_x_ready = false;
        if let Some(mask_id) = self.cfg.mask_token_id {
            let m_off = (mask_id as usize) * h;
            if m_off + h <= table.len() {
                let mask_row = &table[m_off..m_off + h];
                for pos in 0..self.max_block.saturating_sub(1) {
                    let dst = pos * h;
                    self.scratch.mask_x[dst..dst + h].copy_from_slice(mask_row);
                    self.scratch.noise_embeds[(pos + 1) * h..(pos + 2) * h]
                        .copy_from_slice(mask_row);
                }
                self.scratch.mask_x_ready = true;
            }
        }
        self.host_embed = Some(table);
    }

    pub fn n_past(&self) -> usize {
        self.n_past
    }

    pub fn config(&self) -> &DflashConfig {
        &self.cfg
    }

    /// Tensors the drafter shares with the target and does not carry itself —
    /// `token_embd.weight`, `output.weight`. Every released DFlash checkpoint
    /// leaves both out, since an Eagle-style head has neither.
    ///
    /// Feed each to [`Self::set_shared_param`] before drafting. Until then
    /// [`Self::propose`] refuses: an unset param does not fail, it drafts
    /// noise, and noise is indistinguishable from a badly-trained drafter.
    pub fn missing_shared(&self) -> &[String] {
        &self.missing_shared
    }

    /// Upload the target's copy of a shared tensor into every graph that
    /// declared it.
    ///
    /// `token_embd.weight` is `[vocab, hidden]` (row-indexed by `Gather`);
    /// `output.weight` is `[hidden, vocab]` (right-multiplied). Getting those
    /// the wrong way round is a shape error, not silent, so it is safe to try.
    pub fn set_shared_param(&mut self, name: &str, data: &[f32]) -> Result<()> {
        if !self.missing_shared.iter().any(|n| n == name) {
            bail!(
                "dflash: {name} is not a shared param of this checkpoint (needs {:?})",
                self.missing_shared
            );
        }
        for (_, dec, _) in &mut self.decoders {
            dec.set_param(name, data);
        }
        for (_, dec, _) in &mut self.burst_decoders {
            dec.set_param(name, data);
        }
        self.missing_shared.retain(|n| n != name);
        Ok(())
    }

    pub fn max_block_size(&self) -> usize {
        self.max_block
    }

    pub fn active_block_size(&self) -> usize {
        self.burst_state.active_block()
    }

    pub fn is_burst_active(&self) -> bool {
        self.burst_state.is_burst()
    }

    pub fn record_history(&mut self, tokens: &[u32]) {
        self.verbatim.push(tokens);
    }

    pub fn notify_accepted(&mut self, draft_len: usize, accepted: usize) {
        let was_verb = self.last_was_verbatim;
        let emitted = self.verbatim.last_pushed_len();
        self.verbatim
            .observe_round(was_verb, draft_len, accepted, accepted < draft_len, emitted);
        if was_verb {
            self.last_was_verbatim = false;
            self.verbatim.record_outcome(accepted);
            if accepted >= 2 {
                self.burst_state.record(draft_len, accepted);
            }
            self.last_margins.clear();
            return;
        }
        self.burst_state.record(draft_len, accepted);
        if self.opts.online_cal && !self.last_margins.is_empty() {
            self.calibrator.observe_round(&self.last_margins, accepted);
        }
        self.last_margins.clear();
    }

    /// Power-of-two verify bucket `M in {1, 2, 4, 8}` (or up to `16` during
    /// `B=8->16` burst) for a proposed draft of `draft_len` tokens.
    pub fn recommended_verify_bucket(&self, draft_len: usize) -> usize {
        let max_m = if self.burst_state.is_burst() {
            self.max_block
        } else {
            self.cfg.block_size
        };
        verify_bucket_for_width(1 + draft_len, max_m)
    }

    /// Advance the logical cache cursor by `n` already-evicted prompt positions
    /// (when the target only returned the trailing `sliding_window` taps).
    pub fn skip_past(&mut self, n: usize) {
        self.n_past += n;
    }

    /// Forget everything; the next `inject` starts a fresh sequence.
    pub fn reset(&mut self) {
        for c in &mut self.cache {
            c.clear();
        }
        if self.resident_kv {
            for (_, dec, _) in &mut self.decoders {
                for n in &self.kv_handle_names {
                    if !dec.mark_gpu_handle_resident(n) {
                        let _ = dec.prepare_resident_gpu_handle(n);
                    }
                }
            }
            for (_, dec, _) in &mut self.burst_decoders {
                for n in &self.kv_handle_names {
                    if !dec.mark_gpu_handle_resident(n) {
                        let _ = dec.prepare_resident_gpu_handle(n);
                    }
                }
            }
        }
        self.n_past = 0;
        self.burst_state.reset();
        self.verbatim.clear();
        self.last_was_verbatim = false;
        self.calibrator.reset();
        self.last_margins.clear();
    }

    #[inline]
    fn active_bucket(&self) -> usize {
        if self.rolling_window {
            self.ring_cap
        } else {
            bucket_for(self.n_past, self.opts.min_bucket)
                .min(self.opts.max_context.max(self.opts.min_bucket))
        }
    }

    /// Snapshot the drafter's KV cache, `n_past`, verbatim context ring history,
    /// burst state, and RNG state for multi-turn session parking.
    pub fn export_session_state(&self) -> Option<DflashDrafterState> {
        let mut out = DflashDrafterState {
            n_past: 0,
            kv_dim: self.cfg.kv_proj_dim(),
            cache: vec![Vec::new(); self.cfg.num_hidden_layers * 2],
            verbatim_history: Vec::new(),
            burst_in: false,
            burst_streak: 0,
            rng_words: [0; 11],
            calibrator_words: Vec::new(),
        };
        self.export_session_state_into(&mut out).then_some(out)
    }

    /// Update an existing [`DflashDrafterState`] in place, reusing its KV and
    /// history buffers once warmed and copying only the live `[..need]` prefix.
    pub fn export_session_state_into(&self, dst: &mut DflashDrafterState) -> bool {
        let expected_slots = self.cfg.num_hidden_layers * 2;
        let kv_dim = self.cfg.kv_proj_dim();
        if dst.cache.len() != expected_slots {
            dst.cache.resize_with(expected_slots, Vec::new);
        }
        if self.resident_kv {
            if self.n_past == 0 {
                for slot in &mut dst.cache {
                    slot.clear();
                }
            } else {
                let cap = self.active_bucket();
                let Some(dec) = self
                    .decoders
                    .iter()
                    .find(|(c, _, _)| *c == cap)
                    .map(|(_, d, _)| d)
                else {
                    return false;
                };
                let need_rows = if self.rolling_window {
                    self.n_past.min(self.ring_cap)
                } else {
                    self.n_past
                };
                let need = need_rows * kv_dim;
                for (slot, name) in self.kv_handle_names.iter().enumerate() {
                    if let Some(slice) = dec.read_gpu_handle_f32_slice(name) {
                        if slice.len() < need {
                            return false;
                        }
                        let buf = &mut dst.cache[slot];
                        buf.clear();
                        buf.extend_from_slice(&slice[..need]);
                    } else if let Some(v) = dec.read_gpu_handle(name) {
                        if v.len() < need {
                            return false;
                        }
                        let buf = &mut dst.cache[slot];
                        buf.clear();
                        buf.extend_from_slice(&v[..need]);
                    } else {
                        return false;
                    }
                }
            }
        } else {
            if self.cache.len() != expected_slots {
                return false;
            }
            for (buf, src) in dst.cache.iter_mut().zip(&self.cache) {
                buf.clone_from(src);
            }
        }
        let (burst_in, burst_streak) = self.burst_state.parts();
        dst.n_past = self.n_past;
        dst.kv_dim = kv_dim;
        dst.verbatim_history.clear();
        dst.verbatim_history
            .extend_from_slice(self.verbatim.history());
        dst.burst_in = burst_in;
        dst.burst_streak = burst_streak;
        dst.rng_words = self.rng.state_words();
        dst.calibrator_words = self.calibrator.to_words();
        true
    }

    /// Restore drafter KV cache, `n_past`, verbatim context ring history,
    /// burst state, and RNG state from [`Self::export_session_state`].
    pub fn restore_session_state(&mut self, state: &DflashDrafterState) -> bool {
        let expected_slots = self.cfg.num_hidden_layers * 2;
        let kv_dim = self.cfg.kv_proj_dim();
        if state.kv_dim != kv_dim
            || state.cache.len() != expected_slots
            || state.n_past > self.opts.max_context
        {
            return false;
        }
        let need_rows = if self.rolling_window {
            state.n_past.min(self.ring_cap)
        } else {
            state.n_past
        };
        let need = need_rows * kv_dim;
        if state.cache.iter().any(|c| c.len() != need) {
            return false;
        }
        if self.resident_kv {
            let handle_refs: Vec<&str> = self.kv_handle_names.iter().map(String::as_str).collect();
            let items: Vec<(&str, usize)> = handle_refs.iter().map(|&n| (n, need)).collect();
            for (cap, dec, _) in self
                .decoders
                .iter_mut()
                .chain(self.burst_decoders.iter_mut())
            {
                if *cap < need_rows {
                    continue;
                }
                let wrote_in_place = if need == 0 {
                    dec.write_gpu_handles_f32_in_place(&[], &handle_refs, &mut |_| {})
                } else {
                    dec.write_gpu_handles_f32_in_place(&items, &[], &mut |slices| {
                        for (dst, src) in slices.iter_mut().zip(&state.cache) {
                            dst.copy_from_slice(src);
                        }
                    })
                };
                if !wrote_in_place {
                    let mut buf = vec![0.0f32; *cap * kv_dim];
                    for (slot, name) in self.kv_handle_names.iter().enumerate() {
                        let src = &state.cache[slot];
                        let copy = src.len().min(buf.len());
                        buf[..copy].copy_from_slice(&src[..copy]);
                        buf[copy..].fill(0.0);
                        if !dec.bind_gpu_handle(name, &buf) {
                            return false;
                        }
                    }
                }
            }
        } else {
            for (dst, src) in self.cache.iter_mut().zip(&state.cache) {
                dst.clone_from(src);
            }
        }
        self.n_past = state.n_past;
        self.verbatim.set_history(&state.verbatim_history);
        self.last_was_verbatim = false;
        self.burst_state
            .restore_parts(state.burst_in, state.burst_streak);
        self.rng = Philox4x32::from_state_words(state.rng_words);
        if state.calibrator_words.len() == OnlineAcceptCalibrator::WORDS {
            let _ = self.calibrator.restore_words(&state.calibrator_words);
        } else {
            self.calibrator.reset();
        }
        self.last_margins.clear();
        true
    }

    /// Fuse `taps` and append the resulting K/V to the cache.
    ///
    /// `taps` is `[n_rows, tap_dim]` for the tokens at positions
    /// `[n_past, n_past + n_rows)`. Rows are processed in fixed-width chunks
    /// and zero-padded; injection is per-position, so the padding cannot leak
    /// into a real row.
    pub fn inject(&mut self, taps: &[f32]) -> Result<()> {
        let prof = rlx_ir::env::flag("RLX_DFLASH_PROF");
        let t_inject = prof.then(std::time::Instant::now);
        let tap_dim = self.cfg.fused_input_dim();
        if !taps.len().is_multiple_of(tap_dim) {
            bail!(
                "dflash: taps length {} is not a multiple of tap width {tap_dim}",
                taps.len()
            );
        }
        let rows = taps.len() / tap_dim;
        let kv_dim = self.cfg.kv_proj_dim();
        let mut cur_past = self.n_past;
        let keep_from = if self.rolling_window {
            (cur_past + rows).saturating_sub(self.ring_cap)
        } else {
            0
        };

        let mut prep_ms = 0.0f64;
        let mut gpu_run_ms = 0.0f64;
        let mut d2d_copy_ms = 0.0f64;
        let mut iters = 0usize;
        let mut last_c_width = 0usize;
        let mut first_active_start = None;

        let mut start = 0usize;
        while start < rows {
            if self.rolling_window && cur_past < keep_from {
                let skip = (keep_from - cur_past).min(rows - start);
                start += skip;
                cur_past += skip;
                continue;
            }
            if first_active_start.is_none() {
                first_active_start = Some(start);
            }
            let t_prep = prof.then(std::time::Instant::now);
            let (c_width, inj, n) = if rows - start >= PREFILL_INJECT_CHUNK
                && let Some((p_chunk, p_inj)) = self.prefill_inject.as_mut()
            {
                (*p_chunk, p_inj, *p_chunk)
            } else {
                (self.chunk, &mut self.inject, (rows - start).min(self.chunk))
            };
            last_c_width = c_width;
            iters += 1;
            let pad_len = c_width * tap_dim;
            let live_len = n * tap_dim;
            let padded = &mut self.scratch.inject_padded[..pad_len];
            padded[..live_len].copy_from_slice(&taps[start * tap_dim..(start + n) * tap_dim]);
            if live_len < pad_len {
                padded[live_len..pad_len].fill(0.0);
            }

            let half_hd = self.cfg.head_dim / 2;
            let rope_len = c_width * half_hd;
            {
                let ScratchBufs {
                    inv_freq,
                    inject_cos,
                    inject_sin,
                    ..
                } = &mut self.scratch;
                for row in 0..c_width {
                    let p_f = (cur_past + row) as f64;
                    let row_off = row * half_hd;
                    for (i, &inv) in inv_freq.iter().enumerate() {
                        let a = p_f * inv;
                        inject_cos[row_off + i] = a.cos() as f32;
                        inject_sin[row_off + i] = a.sin() as f32;
                    }
                }
            }
            if let Some(tp) = t_prep {
                prep_ms += tp.elapsed().as_secs_f64() * 1e3;
            }
            let padded_slice = &self.scratch.inject_padded[..pad_len];
            let cos_slice = &self.scratch.inject_cos[..rope_len];
            let sin_slice = &self.scratch.inject_sin[..rope_len];

            if self.resident_kv {
                let t_gpu = prof.then(std::time::Instant::now);
                inj.run_read_outputs(
                    &[
                        ("dflash_taps", padded_slice),
                        ("rope_cos", cos_slice),
                        ("rope_sin", sin_slice),
                    ],
                    Some(&[]),
                );
                if let Some(tg) = t_gpu {
                    gpu_run_ms += tg.elapsed().as_secs_f64() * 1e3;
                }
                let t_copy = prof.then(std::time::Instant::now);
                if self.rolling_window {
                    let r_start = keep_from.saturating_sub(cur_past);
                    let w_pos = cur_past + r_start;
                    let w_n = n - r_start;
                    let off = w_pos % self.ring_cap;
                    let first = w_n.min(self.ring_cap - off);
                    let second = w_n - first;
                    let mut items: Vec<(&str, usize, usize, usize, usize)> = Vec::with_capacity(
                        self.kv_handle_names.len() * if second > 0 { 2 } else { 1 },
                    );
                    for (slot, name) in self.kv_handle_names.iter().enumerate() {
                        items.push((
                            name.as_str(),
                            off * kv_dim,
                            slot,
                            r_start * kv_dim,
                            first * kv_dim,
                        ));
                        if second > 0 {
                            items.push((
                                name.as_str(),
                                0,
                                slot,
                                (r_start + first) * kv_dim,
                                second * kv_dim,
                            ));
                        }
                    }
                    for (_, dec, _) in &mut self.decoders {
                        if !dec.copy_outputs_to_handles_from(inj, &items) {
                            bail!("dflash: D2D copy inject -> rolling decoder KV cache failed");
                        }
                    }
                    for (_, dec, _) in &mut self.burst_decoders {
                        if !dec.copy_outputs_to_handles_from(inj, &items) {
                            bail!(
                                "dflash: D2D copy inject -> rolling burst decoder KV cache failed"
                            );
                        }
                    }
                } else {
                    let span = n * kv_dim;
                    let items: Vec<(&str, usize, usize, usize, usize)> = self
                        .kv_handle_names
                        .iter()
                        .enumerate()
                        .map(|(slot, name)| (name.as_str(), cur_past * kv_dim, slot, 0, span))
                        .collect();
                    for (cap, dec, _) in &mut self.decoders {
                        if cur_past + n <= *cap && !dec.copy_outputs_to_handles_from(inj, &items) {
                            bail!("dflash: D2D copy inject -> decoder KV cache failed");
                        }
                    }
                    for (cap, dec, _) in &mut self.burst_decoders {
                        if cur_past + n <= *cap && !dec.copy_outputs_to_handles_from(inj, &items) {
                            bail!("dflash: D2D copy inject -> burst decoder KV cache failed");
                        }
                    }
                }
                if let Some(tc) = t_copy {
                    d2d_copy_ms += tc.elapsed().as_secs_f64() * 1e3;
                }
            } else {
                let t_gpu = prof.then(std::time::Instant::now);
                let out = inj.run(&[
                    ("dflash_taps", padded_slice),
                    ("rope_cos", cos_slice),
                    ("rope_sin", sin_slice),
                ]);
                if let Some(tg) = t_gpu {
                    gpu_run_ms += tg.elapsed().as_secs_f64() * 1e3;
                }

                let t_copy = prof.then(std::time::Instant::now);
                if self.rolling_window {
                    let r_start = keep_from.saturating_sub(cur_past);
                    for (slot, tensor) in out.iter().enumerate() {
                        for r in r_start..n {
                            let pos = cur_past + r;
                            let ring_slot = pos % self.ring_cap;
                            let need_len = (pos + 1).min(self.ring_cap) * kv_dim;
                            if self.cache[slot].len() < need_len {
                                self.cache[slot].resize(need_len, 0.0);
                            }
                            let dst =
                                &mut self.cache[slot][ring_slot * kv_dim..(ring_slot + 1) * kv_dim];
                            dst.copy_from_slice(&tensor[r * kv_dim..(r + 1) * kv_dim]);
                        }
                    }
                } else {
                    for (slot, tensor) in out.iter().enumerate() {
                        self.cache[slot].extend_from_slice(&tensor[..n * kv_dim]);
                    }
                }
                if let Some(tc) = t_copy {
                    d2d_copy_ms += tc.elapsed().as_secs_f64() * 1e3;
                }
            }
            start += n;
            cur_past += n;
        }

        self.n_past = cur_past;
        if self.n_past > self.opts.max_context {
            bail!(
                "dflash: cache holds {} tokens, past max_context {}",
                self.n_past,
                self.opts.max_context
            );
        }
        if let Some(t0) = t_inject {
            let dec_cnt = self.decoders.len() + self.burst_decoders.len();
            eprintln!(
                "[rlx-dflash-inject-prof] rows={rows} start_after_skip={} cur_past={cur_past} iters={iters} c_width={last_c_width} decoders={dec_cnt} resident_kv={} prep_ms={prep_ms:.2} gpu_run_ms={gpu_run_ms:.2} d2d_copy_ms={d2d_copy_ms:.2} total_ms={:.2}",
                first_active_start.unwrap_or(rows),
                self.resident_kv,
                t0.elapsed().as_secs_f64() * 1e3
            );
        }
        Ok(())
    }

    /// Draft one block continuing from `anchor`.
    ///
    /// Returns the proposed tokens and, when sampling, the slate distribution
    /// behind each one. An empty result means the drafter declined (shorter
    /// than `n_min`) and the caller should decode normally this step.
    pub fn propose(&mut self, anchor: u32) -> Result<(Vec<u32>, Vec<SparseDist>)> {
        let mask_id = self
            .cfg
            .mask_token_id
            .context("dflash: checkpoint has no mask token id — cannot build a noise block")?;

        if !self.missing_shared.is_empty() {
            bail!(
                "dflash: drafting without the target's {:?} would emit noise — \
                 upload them with set_shared_param first",
                self.missing_shared
            );
        }

        // k=15 verbatim prompt/history lookup ahead of neural drafting (greedy parity).
        self.last_was_verbatim = false;
        let verbatim_disabled = std::env::var("RLX_DFLASH_NO_VERBATIM")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "on"));
        if !verbatim_disabled && matches!(self.opts.sampling, SelectorSampling::Greedy) {
            let max_k = self.max_block.saturating_sub(1).min(15);
            if let Some(v_draft) = self.verbatim.match_tokens_edit(anchor, max_k)
                && v_draft.len() >= self.opts.n_min
            {
                self.last_was_verbatim = true;
                self.last_margins.clear();
                return Ok((v_draft, Vec::new()));
            }
        }

        let use_burst = self.burst_state.is_burst() && !self.burst_decoders.is_empty();
        let block = if use_burst {
            self.max_block
        } else {
            self.cfg.block_size
        };
        let cap = self.active_bucket();
        let pool = if use_burst {
            &mut self.burst_decoders
        } else {
            &mut self.decoders
        };
        let idx = pool
            .iter()
            .position(|(c, _, _)| *c == cap)
            .with_context(|| format!("dflash: no decoder compiled for cache bucket {cap}"))?;
        let kv_dim = self.cfg.kv_proj_dim();

        // Zero-resize scratch reuse across rounds.
        if !self.resident_kv {
            for (slot, c) in self.cache.iter().enumerate() {
                let buf = &mut self.scratch.past_bufs[slot];
                let need = cap * kv_dim;
                buf[..c.len()].copy_from_slice(c);
                buf[c.len()..need].fill(0.0);
            }
        }
        let attn_len = cap + block;
        let attn_out_len = if self.rolling_window {
            let mask = &mut self.scratch.attn_mask[..block * attn_len];
            mask.fill(-1.0e30);
            let w = self
                .cfg
                .sliding_window
                .expect("rolling_window requires sliding_window");
            let cache_start = self.n_past.saturating_sub(cap);
            for qi in 0..block {
                let row_off = qi * attn_len;
                mask[row_off + cap..row_off + attn_len].fill(0.0);
                let q_pos = self.n_past + qi;
                let win_start = (q_pos + 1).saturating_sub(w).max(cache_start);
                for k_pos in win_start..self.n_past {
                    mask[row_off + (k_pos % cap)] = 0.0;
                }
            }
            block * attn_len
        } else {
            let mask = &mut self.scratch.attn_mask[..attn_len];
            mask[..self.n_past].fill(1.0);
            mask[self.n_past..cap].fill(0.0);
            mask[cap..attn_len].fill(1.0);
            attn_len
        };

        let anchor_in = [anchor as f32];
        let half_hd = self.cfg.head_dim / 2;
        for (i, slot) in self.scratch.positions[..block].iter_mut().enumerate() {
            *slot = self.n_past + i;
        }
        let cos_len = block * half_hd;
        {
            let ScratchBufs {
                positions,
                inv_freq,
                cos,
                sin,
                ..
            } = &mut self.scratch;
            for (row, &p) in positions[..block].iter().enumerate() {
                let p_f = p as f64;
                let row_off = row * half_hd;
                for (i, &inv) in inv_freq.iter().enumerate() {
                    let a = p_f * inv;
                    cos[row_off + i] = a.cos() as f32;
                    sin[row_off + i] = a.sin() as f32;
                }
            }
        }
        let attn = &self.scratch.attn_mask[..attn_out_len];
        let cos = &self.scratch.cos[..cos_len];
        let sin = &self.scratch.sin[..cos_len];

        let mut inputs: Vec<(&str, &[f32])> = if self.opts.host_embed {
            let table = self.host_embed.as_ref().context(
                "dflash: DrafterOptions::host_embed requires set_host_embed() before propose()",
            )?;
            let h = self.cfg.hidden_size;
            let a_off = (anchor as usize) * h;
            if a_off + h > table.len() || !self.scratch.mask_x_ready {
                bail!(
                    "dflash: host_embed table too short ({}) for token anchor={anchor} mask={mask_id} (h={h})",
                    table.len()
                );
            }
            let ne = &mut self.scratch.noise_embeds[..block * h];
            ne[..h].copy_from_slice(&table[a_off..a_off + h]);
            debug_assert_eq!(&ne[h..block * h], &self.scratch.mask_x[..(block - 1) * h]);
            vec![
                ("noise_embeds", ne as &[f32]),
                ("rope_cos", cos),
                ("rope_sin", sin),
                ("attn_mask", attn),
            ]
        } else {
            let tokens = &mut self.scratch.tokens[..block];
            tokens[0] = anchor as f32;
            vec![
                ("noise_tokens", tokens as &[f32]),
                ("rope_cos", cos),
                ("rope_sin", sin),
                ("attn_mask", attn),
            ]
        };
        let need_anchor_input = pool[idx].2.selector.is_some();
        if need_anchor_input {
            inputs.push(("anchor_ids", &anchor_in));
        }
        if !self.resident_kv {
            let past_len = cap * kv_dim;
            for (i, n) in self.kv_handle_names.iter().enumerate() {
                inputs.push((n.as_str(), &self.scratch.past_bufs[i][..past_len]));
            }
        }

        let (_, decoder, meta) = &mut pool[idx];
        let shortlist = meta.shortlist;
        let lattice = match (meta.selector, meta.host_selector, meta.logits) {
            (Some((ci, si)), _, _) => {
                let mut read_idx = [ci, si];
                read_idx.sort_unstable();
                let out = decoder.run_read_outputs(&inputs, Some(&read_idx));
                let pos_ci = read_idx.iter().position(|&x| x == ci).unwrap();
                let pos_si = read_idx.iter().position(|&x| x == si).unwrap();
                let d2 = self.cfg.dflash2.expect("selector implies dflash2");
                SelectorLattice {
                    batch: 1,
                    block,
                    top_k: d2.selector_top_k,
                    cand_ids: out[pos_ci].iter().map(|v| *v as u32).collect(),
                    scores: out[pos_si].clone(),
                }
            }
            (_, Some((ci, ui, hi)), _) => {
                let mut read_idx = [ci, ui, hi];
                read_idx.sort_unstable();
                let out = decoder.run_read_outputs(&inputs, Some(&read_idx));
                let pos_ci = read_idx.iter().position(|&x| x == ci).unwrap();
                let pos_ui = read_idx.iter().position(|&x| x == ui).unwrap();
                let pos_hi = read_idx.iter().position(|&x| x == hi).unwrap();
                let d2 = self.cfg.dflash2.expect("host_selector implies dflash2");
                let (sel_prev, sel_next) = self
                    .host_selector_codebooks
                    .as_ref()
                    .context("dflash: host_selector requires host selector codebooks")?;
                let k = d2.selector_top_k;
                let rank = d2.selector_rank;
                let mut cand_ids: Vec<u32> = out[pos_ci].iter().map(|v| *v as u32).collect();
                if let Some(sl) = shortlist {
                    for id in &mut cand_ids {
                        *id = sl.remap_id(*id);
                    }
                }
                let unary = &out[pos_ui];
                let hgate = &out[pos_hi];
                let scores = score_host_lattice(
                    anchor, block, k, rank, &cand_ids, unary, hgate, sel_prev, sel_next,
                )?;
                SelectorLattice {
                    batch: 1,
                    block,
                    top_k: k,
                    cand_ids,
                    scores,
                }
            }
            (_, _, Some(li)) => {
                let out = decoder.run_read_outputs(&inputs, Some(&[li]));
                // DFlash v1: no lattice, so each slot is its own argmax and
                // there is no proposal distribution to verify against.
                let v = out[0].len() / block;
                let mut tokens = Vec::with_capacity(block - 1);
                for pos in 1..block {
                    let row = &out[0][pos * v..(pos + 1) * v];
                    let best = row
                        .iter()
                        .enumerate()
                        .fold((0usize, f32::NEG_INFINITY), |acc, (i, x)| {
                            if *x > acc.1 { (i, *x) } else { acc }
                        })
                        .0;
                    let tok = shortlist
                        .map(|sl| sl.remap_id(best as u32))
                        .unwrap_or(best as u32);
                    tokens.push(tok);
                }
                if tokens.len() < self.opts.n_min {
                    tokens.clear();
                }
                return Ok((tokens, Vec::new()));
            }
            _ => bail!("dflash: decoder produced neither logits nor a lattice"),
        };

        let max_m = block.min(16);
        let (mut blocks, mut step_margins) = if self.opts.use_rate_prune || self.opts.online_cal {
            let cal = self.opts.online_cal.then_some(&self.calibrator);
            let (dec, margins) = walk_lattice_rate_prune_calibrated(
                &lattice,
                self.opts.sampling,
                &self.opts.rate_prune,
                &self.opts.cost_model,
                self.n_past,
                max_m,
                cal,
                &mut self.rng,
            );
            (dec.blocks, margins)
        } else if self.opts.use_dinkelbach {
            let b = walk_lattice_dinkelbach_at_pos(
                &lattice,
                self.opts.sampling,
                &self.opts.dinkelbach,
                &self.opts.cost_model,
                self.n_past,
                &mut self.rng,
            );
            (b, Vec::new())
        } else {
            let b = walk_lattice_with_min_conf(
                &lattice,
                self.opts.sampling,
                self.opts.n_min,
                self.opts.min_conf,
                &mut self.rng,
            );
            (b, Vec::new())
        };
        let b = blocks.remove(0);
        if self.opts.online_cal {
            self.last_margins = if !step_margins.is_empty() {
                step_margins.remove(0)
            } else {
                let mut m = Vec::with_capacity(b.tokens.len());
                let mut pred = 0usize;
                let k = lattice.top_k;
                for pos in 1..=b.tokens.len().min(block.saturating_sub(1)) {
                    let row = &lattice.scores[(pos - 1) * k * k + pred * k..][..k];
                    m.push(row_top2_margin(row));
                    pred = rlx_runtime::search::argmax(row);
                }
                m
            };
        } else {
            self.last_margins.clear();
        }
        let dists = b
            .dists
            .into_iter()
            .map(|d| SparseDist {
                ids: d.ids,
                probs: d.probs,
            })
            .collect();
        Ok((b.tokens, dists))
    }
}

#[allow(clippy::too_many_arguments)]
fn score_host_lattice(
    anchor: u32,
    block: usize,
    k: usize,
    rank: usize,
    cand_ids: &[u32],
    unary: &[f32],
    hgate: &[f32],
    sel_prev: &[f32],
    sel_next: &[f32],
) -> Result<Vec<f32>> {
    let mut scores = vec![0.0f32; (block - 1) * k * k];
    for pos in 1..block {
        let h_row = &hgate[pos * rank..(pos + 1) * rank];
        let base = (pos - 1) * k * k;
        let a_count = if pos == 1 { 1 } else { k };
        for a in 0..a_count {
            let pid = if pos == 1 {
                anchor as usize
            } else {
                cand_ids[(pos - 1) * k + a] as usize
            };
            let a_row = sel_prev
                .get(pid * rank..(pid + 1) * rank)
                .with_context(|| {
                    format!("dflash: predecessor token {pid} out of sel_prev range")
                })?;
            for b in 0..k {
                let nid = cand_ids[pos * k + b] as usize;
                let b_row = sel_next
                    .get(nid * rank..(nid + 1) * rank)
                    .with_context(|| {
                        format!("dflash: successor token {nid} out of sel_next range")
                    })?;
                let dot: f32 = (0..rank).map(|r| (a_row[r] * h_row[r]) * b_row[r]).sum();
                scores[base + a * k + b] = dot + unary[pos * k + b];
            }
        }
        if pos == 1 {
            let (first_row, rest) = scores[base..base + k * k].split_at_mut(k);
            for dst in rest.chunks_exact_mut(k) {
                dst.copy_from_slice(first_row);
            }
        }
    }
    Ok(scores)
}

/// Single-graph batched DFlash2 drafter for concurrent speculative decoding.
///
/// Compiles ONE `inject` graph (`batch=1, chunk=cfg.block_size`), an optional
/// wider `prefill_inject` (`chunk=64`), and ONE `decoder` graph
/// (`batch=max_batch, past_seq=cap, rope_per_batch=true`) whose resident GPU
/// KV handles hold `[max_batch, cap, kv_dim]` per layer. Every active slot
/// sits at its own `n_past[slot]` and all neural proposals run in ONE GPU
/// dispatch instead of `max_batch` sequential launches.
pub struct BatchedDflashDrafter {
    cfg: DflashConfig,
    opts: DrafterOptions,
    max_batch: usize,
    cap: usize,
    chunk: usize,
    block: usize,
    rolling_window: bool,
    ring_cap: usize,
    inject: CompiledGraph,
    prefill_inject: Option<(usize, CompiledGraph)>,
    decoder: CompiledGraph,
    decoder_meta: DecoderOutputs,
    kv_handle_names: Vec<String>,
    host_embed: Option<std::sync::Arc<Vec<f32>>>,
    host_selector_codebooks: (Vec<f32>, Vec<f32>),
    mask_x: Vec<f32>,
    mask_x_ready: bool,
    inv_freq: Vec<f64>,
    n_past: Vec<usize>,
    verbatim: Vec<VerbatimLookup>,
    last_was_verbatim: Vec<bool>,
    inject_padded: Vec<f32>,
    inject_cos: Vec<f32>,
    inject_sin: Vec<f32>,
    noise_embeds: Vec<f32>,
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
    attn_mask: Vec<f32>,
}

impl BatchedDflashDrafter {
    pub fn new(
        cfg: DflashConfig,
        max_batch: usize,
        weights: &mut dyn WeightLoader,
        opts: DrafterOptions,
    ) -> Result<Self> {
        if max_batch == 0 {
            bail!("dflash batched: max_batch must be >= 1");
        }
        if !opts.host_embed {
            bail!("dflash batched: requires DrafterOptions::host_embed = true");
        }
        if cfg.dflash2.is_none() {
            bail!("dflash batched: currently requires a DFlash2 checkpoint (host selector)");
        }
        if cfg.block_size < 2 {
            bail!("dflash batched: block_size {} < 2", cfg.block_size);
        }
        let rolling_window = cfg.sliding_window.is_some_and(|w| opts.max_context > w);
        let ring_cap = cfg.sliding_window.filter(|_| rolling_window).unwrap_or(0);
        if rolling_window && ring_cap == 0 {
            bail!("dflash batched: sliding_window must be > 0 when rolling_window is active");
        }
        let cap = if rolling_window {
            ring_cap
        } else {
            opts.max_context.max(1)
        };
        let mut w = ReplayLoader::new(weights);
        let device = opts.device;
        let chunk = cfg.block_size;
        let block = cfg.block_size;
        let rocm_fused = matches!(device, Device::Rocm | Device::Cuda)
            && !rlx_ir::env::flag("RLX_DFLASH_ROCM_FUSED_DISABLE");

        let mut inj_packed = HashMap::new();
        let (ig, ip) = build_enc_kv_inject_graph_with_rocm_opts(
            &cfg,
            &mut w,
            1,
            chunk,
            rocm_fused,
            &mut inj_packed,
        )?;
        let mut inject = Session::new(device).compile(ig);
        bind(&mut inject, ip, &inj_packed, &w, None)?;

        let prefill_inject = if opts.max_context >= PREFILL_INJECT_CHUNK
            && PREFILL_INJECT_CHUNK > chunk
        {
            let mut p_inj_packed = HashMap::new();
            let (pg_inj, pp_inj) = build_enc_kv_inject_graph_with_rocm_opts(
                &cfg,
                &mut w,
                1,
                PREFILL_INJECT_CHUNK,
                rocm_fused,
                &mut p_inj_packed,
            )?;
            let mut p_inj = Session::new(device).compile(pg_inj);
            bind(&mut p_inj, pp_inj, &p_inj_packed, &w, None)?;
            Some((PREFILL_INJECT_CHUNK, p_inj))
        } else {
            None
        };

        let mut dec_packed = HashMap::new();
        let (dg, dp, decoder_meta) = build_decoder_graph_batched_rope(
            &cfg,
            &mut w,
            max_batch,
            block,
            cap,
            true,
            rocm_fused,
            rolling_window,
            &mut dec_packed,
        )?;
        if decoder_meta.host_selector.is_none() {
            bail!("dflash batched: expected host_selector decoder outputs");
        }
        let mut decoder = Session::new(device).compile(dg);
        bind(&mut decoder, dp, &dec_packed, &w, decoder_meta.shortlist)?;

        let kv_handle_names: Vec<String> = (0..cfg.num_hidden_layers)
            .flat_map(|i| [format!("past_k_{i}"), format!("past_v_{i}")])
            .collect();
        let all_res = matches!(device, Device::Rocm | Device::Cuda | Device::Metal)
            && !rlx_ir::env::flag("RLX_DFLASH_NO_RESIDENT_KV")
            && kv_handle_names
                .iter()
                .all(|n| decoder.prepare_resident_gpu_handle(n));
        if !all_res {
            bail!("dflash batched: requires resident GPU KV handles");
        }

        let (prev, _) = w
            .take("selector_predecessor.weight")
            .context("dflash batched: loading selector_predecessor.weight on host")?;
        let (next, _) = w
            .take("selector_successor.weight")
            .context("dflash batched: loading selector_successor.weight on host")?;

        let h = cfg.hidden_size;
        let half_hd = cfg.head_dim / 2;
        let inv_freq: Vec<f64> = (0..half_hd)
            .map(|i| 1.0f64 / cfg.rope_theta.powf(2.0 * i as f64 / cfg.head_dim as f64))
            .collect();
        let max_inj_chunk = prefill_inject
            .as_ref()
            .map_or(chunk, |(p_chunk, _)| (*p_chunk).max(chunk));
        let tap_dim = cfg.fused_input_dim();
        let mask_rows_per_slot = if rolling_window { block } else { 1 };
        let k_max = block.saturating_sub(1).min(15);

        Ok(Self {
            cfg,
            opts,
            max_batch,
            cap,
            chunk,
            block,
            rolling_window,
            ring_cap,
            inject,
            prefill_inject,
            decoder,
            decoder_meta,
            kv_handle_names,
            host_embed: None,
            host_selector_codebooks: (prev, next),
            mask_x: vec![0.0f32; block.saturating_sub(1) * h],
            mask_x_ready: false,
            inv_freq,
            n_past: vec![0usize; max_batch],
            verbatim: (0..max_batch).map(|_| VerbatimLookup::new(k_max)).collect(),
            last_was_verbatim: vec![false; max_batch],
            inject_padded: vec![0.0f32; max_inj_chunk * tap_dim],
            inject_cos: vec![0.0f32; max_inj_chunk * half_hd],
            inject_sin: vec![0.0f32; max_inj_chunk * half_hd],
            noise_embeds: vec![0.0f32; max_batch * block * h],
            rope_cos: vec![0.0f32; max_batch * block * half_hd],
            rope_sin: vec![0.0f32; max_batch * block * half_hd],
            attn_mask: vec![0.0f32; max_batch * mask_rows_per_slot * (cap + block)],
        })
    }

    pub fn set_host_embed(&mut self, table: std::sync::Arc<Vec<f32>>) {
        let h = self.cfg.hidden_size;
        self.mask_x_ready = false;
        if let Some(mask_id) = self.cfg.mask_token_id {
            let m_off = (mask_id as usize) * h;
            if m_off + h <= table.len() {
                let mask_row = &table[m_off..m_off + h];
                for pos in 0..self.block.saturating_sub(1) {
                    self.mask_x[pos * h..(pos + 1) * h].copy_from_slice(mask_row);
                }
                for s in 0..self.max_batch {
                    let s_base = s * self.block * h;
                    for pos in 1..self.block {
                        self.noise_embeds[s_base + pos * h..s_base + (pos + 1) * h]
                            .copy_from_slice(mask_row);
                    }
                }
                self.mask_x_ready = true;
            }
        }
        self.host_embed = Some(table);
    }

    pub fn reset_slot(&mut self, slot: usize) {
        if slot < self.max_batch {
            self.n_past[slot] = 0;
            self.verbatim[slot].clear();
            self.last_was_verbatim[slot] = false;
        }
    }

    pub fn record_history(&mut self, slot: usize, tokens: &[u32]) {
        if slot < self.max_batch {
            self.verbatim[slot].push(tokens);
        }
    }

    /// Update `EditCopy` / adaptive `min_match` after `record_history(slot, &emitted)`.
    pub fn notify_slot_accepted(
        &mut self,
        slot: usize,
        draft_len: usize,
        accepted: usize,
        emitted: usize,
    ) {
        if slot >= self.max_batch {
            return;
        }
        let was_verb = self.last_was_verbatim[slot];
        self.last_was_verbatim[slot] = false;
        self.verbatim[slot].observe_round(
            was_verb,
            draft_len,
            accepted,
            accepted < draft_len,
            emitted,
        );
        if was_verb {
            self.verbatim[slot].record_outcome(accepted);
        }
    }

    pub fn inject_slot(&mut self, slot: usize, taps: &[f32]) -> Result<()> {
        if slot >= self.max_batch {
            bail!("dflash batched: slot {slot} >= max_batch {}", self.max_batch);
        }
        let tap_dim = self.cfg.fused_input_dim();
        if !taps.len().is_multiple_of(tap_dim) {
            bail!(
                "dflash batched: taps len {} not multiple of {tap_dim}",
                taps.len()
            );
        }
        let rows = taps.len() / tap_dim;
        let kv_dim = self.cfg.kv_proj_dim();
        let half_hd = self.cfg.head_dim / 2;
        let mut cur_past = self.n_past[slot];
        let keep_from = if self.rolling_window {
            (cur_past + rows).saturating_sub(self.ring_cap)
        } else {
            0
        };
        let slot_base = slot * self.cap * kv_dim;
        let mut start = 0usize;
        while start < rows {
            if self.rolling_window && cur_past < keep_from {
                let skip = (keep_from - cur_past).min(rows - start);
                start += skip;
                cur_past += skip;
                continue;
            }
            let (c_width, inj, n) = if rows - start >= PREFILL_INJECT_CHUNK
                && let Some((p_chunk, p_inj)) = self.prefill_inject.as_mut()
            {
                (*p_chunk, p_inj, *p_chunk)
            } else {
                (self.chunk, &mut self.inject, (rows - start).min(self.chunk))
            };
            let pad_len = c_width * tap_dim;
            let live_len = n * tap_dim;
            self.inject_padded[..live_len]
                .copy_from_slice(&taps[start * tap_dim..(start + n) * tap_dim]);
            if live_len < pad_len {
                self.inject_padded[live_len..pad_len].fill(0.0);
            }
            let rope_len = c_width * half_hd;
            for row in 0..c_width {
                let p_f = (cur_past + row) as f64;
                let row_off = row * half_hd;
                for (i, &inv) in self.inv_freq.iter().enumerate() {
                    let a = p_f * inv;
                    self.inject_cos[row_off + i] = a.cos() as f32;
                    self.inject_sin[row_off + i] = a.sin() as f32;
                }
            }
            inj.run_read_outputs(
                &[
                    ("dflash_taps", &self.inject_padded[..pad_len]),
                    ("rope_cos", &self.inject_cos[..rope_len]),
                    ("rope_sin", &self.inject_sin[..rope_len]),
                ],
                Some(&[]),
            );
            if self.rolling_window {
                let r_start = keep_from.saturating_sub(cur_past);
                let w_pos = cur_past + r_start;
                let w_n = n - r_start;
                let off = w_pos % self.ring_cap;
                let first = w_n.min(self.ring_cap - off);
                let second = w_n - first;
                let mut items: Vec<(&str, usize, usize, usize, usize)> = Vec::with_capacity(
                    self.kv_handle_names.len() * if second > 0 { 2 } else { 1 },
                );
                for (li, name) in self.kv_handle_names.iter().enumerate() {
                    items.push((
                        name.as_str(),
                        slot_base + off * kv_dim,
                        li,
                        r_start * kv_dim,
                        first * kv_dim,
                    ));
                    if second > 0 {
                        items.push((
                            name.as_str(),
                            slot_base,
                            li,
                            (r_start + first) * kv_dim,
                            second * kv_dim,
                        ));
                    }
                }
                if !self.decoder.copy_outputs_to_handles_from(inj, &items) {
                    bail!("dflash batched: D2D copy inject -> rolling decoder KV failed");
                }
            } else if cur_past + n <= self.cap {
                let span = n * kv_dim;
                let items: Vec<(&str, usize, usize, usize, usize)> = self
                    .kv_handle_names
                    .iter()
                    .enumerate()
                    .map(|(li, name)| (name.as_str(), slot_base + cur_past * kv_dim, li, 0, span))
                    .collect();
                if !self.decoder.copy_outputs_to_handles_from(inj, &items) {
                    bail!("dflash batched: D2D copy inject -> decoder KV failed");
                }
            }
            cur_past += n;
            start += n;
        }
        self.n_past[slot] = cur_past;
        Ok(())
    }

    /// Inject target taps for multiple distinct slots in a single GPU forward pass
    /// when total rows fit in `self.chunk` or `self.prefill_inject`.
    pub fn inject_batch(&mut self, jobs: &[(usize, &[f32])]) -> Result<()> {
        if jobs.is_empty() {
            return Ok(());
        }
        if jobs.len() == 1 {
            return self.inject_slot(jobs[0].0, jobs[0].1);
        }
        let tap_dim = self.cfg.fused_input_dim();
        let mut seen = vec![false; self.max_batch];
        let mut dup = false;
        let mut total_rows = 0usize;
        let mut over_ring = false;
        for &(slot, taps) in jobs {
            if slot >= self.max_batch {
                bail!("dflash batched: slot {slot} >= max_batch {}", self.max_batch);
            }
            if !taps.len().is_multiple_of(tap_dim) {
                bail!(
                    "dflash batched: taps len {} not multiple of {tap_dim}",
                    taps.len()
                );
            }
            if seen[slot] {
                dup = true;
            }
            seen[slot] = true;
            let rows_i = taps.len() / tap_dim;
            if self.rolling_window && rows_i > self.ring_cap {
                over_ring = true;
            }
            total_rows += rows_i;
        }
        if total_rows == 0 {
            return Ok(());
        }
        let (c_width, use_prefill) = if !dup && !over_ring && total_rows <= self.chunk {
            (self.chunk, false)
        } else if !dup
            && !over_ring
            && let Some((p_chunk, _)) = self.prefill_inject.as_ref()
            && total_rows <= *p_chunk
        {
            (*p_chunk, true)
        } else {
            for &(slot, taps) in jobs {
                self.inject_slot(slot, taps)?;
            }
            return Ok(());
        };

        let kv_dim = self.cfg.kv_proj_dim();
        let half_hd = self.cfg.head_dim / 2;
        let mut packed_jobs: Vec<(usize, usize, usize)> = Vec::with_capacity(jobs.len());
        let mut cursor = 0usize;
        for &(slot, taps) in jobs {
            let rows_i = taps.len() / tap_dim;
            if rows_i == 0 {
                continue;
            }
            self.inject_padded[cursor * tap_dim..(cursor + rows_i) * tap_dim]
                .copy_from_slice(taps);
            let base_past = self.n_past[slot];
            for local_row in 0..rows_i {
                let p_f = (base_past + local_row) as f64;
                let row_off = (cursor + local_row) * half_hd;
                for (i, &inv) in self.inv_freq.iter().enumerate() {
                    let a = p_f * inv;
                    self.inject_cos[row_off + i] = a.cos() as f32;
                    self.inject_sin[row_off + i] = a.sin() as f32;
                }
            }
            packed_jobs.push((slot, cursor, rows_i));
            cursor += rows_i;
        }
        let pad_len = c_width * tap_dim;
        let live_len = cursor * tap_dim;
        if live_len < pad_len {
            self.inject_padded[live_len..pad_len].fill(0.0);
        }
        let rope_len = c_width * half_hd;
        let live_rope = cursor * half_hd;
        if live_rope < rope_len {
            self.inject_cos[live_rope..rope_len].fill(0.0);
            self.inject_sin[live_rope..rope_len].fill(0.0);
        }

        let inj = if use_prefill {
            &mut self.prefill_inject.as_mut().unwrap().1
        } else {
            &mut self.inject
        };
        inj.run_read_outputs(
            &[
                ("dflash_taps", &self.inject_padded[..pad_len]),
                ("rope_cos", &self.inject_cos[..rope_len]),
                ("rope_sin", &self.inject_sin[..rope_len]),
            ],
            Some(&[]),
        );

        let mut items: Vec<(&str, usize, usize, usize, usize)> =
            Vec::with_capacity(self.kv_handle_names.len() * packed_jobs.len() * 2);
        for &(slot, r_start_out, rows_i) in &packed_jobs {
            let cur_past = self.n_past[slot];
            let slot_base = slot * self.cap * kv_dim;
            if self.rolling_window {
                let off = cur_past % self.ring_cap;
                let first = rows_i.min(self.ring_cap - off);
                let second = rows_i - first;
                for (li, name) in self.kv_handle_names.iter().enumerate() {
                    items.push((
                        name.as_str(),
                        slot_base + off * kv_dim,
                        li,
                        r_start_out * kv_dim,
                        first * kv_dim,
                    ));
                    if second > 0 {
                        items.push((
                            name.as_str(),
                            slot_base,
                            li,
                            (r_start_out + first) * kv_dim,
                            second * kv_dim,
                        ));
                    }
                }
            } else if cur_past + rows_i <= self.cap {
                let span = rows_i * kv_dim;
                let src_off = r_start_out * kv_dim;
                for (li, name) in self.kv_handle_names.iter().enumerate() {
                    items.push((name.as_str(), slot_base + cur_past * kv_dim, li, src_off, span));
                }
            }
        }
        if !items.is_empty() && !self.decoder.copy_outputs_to_handles_from(inj, &items) {
            bail!("dflash batched: D2D copy inject_batch -> decoder KV failed");
        }
        for &(slot, _, rows_i) in &packed_jobs {
            self.n_past[slot] += rows_i;
        }
        Ok(())
    }

    /// Draft blocks for all `(slot, anchor)` pairs in a single GPU forward pass
    /// (verbatim hits bypass the GPU entirely).
    pub fn propose_batch(&mut self, reqs: &[(usize, u32)]) -> Result<Vec<Vec<u32>>> {
        let mut out_drafts: Vec<Vec<u32>> = vec![Vec::new(); reqs.len()];
        let mut neural_idxs: Vec<usize> = Vec::with_capacity(reqs.len());
        let verbatim_disabled = std::env::var("RLX_DFLASH_NO_VERBATIM")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "on"));
        let max_k = self.block.saturating_sub(1).min(15);

        for (i, &(slot, anchor)) in reqs.iter().enumerate() {
            if slot >= self.max_batch {
                bail!("dflash batched: slot {slot} >= max_batch {}", self.max_batch);
            }
            self.last_was_verbatim[slot] = false;
            if !verbatim_disabled && matches!(self.opts.sampling, SelectorSampling::Greedy)
                && let Some(v_draft) = self.verbatim[slot].match_tokens_edit(anchor, max_k)
                && v_draft.len() >= self.opts.n_min
            {
                self.last_was_verbatim[slot] = true;
                out_drafts[i] = v_draft;
                continue;
            }
            neural_idxs.push(i);
        }
        if neural_idxs.is_empty() {
            return Ok(out_drafts);
        }
        let table = self
            .host_embed
            .as_ref()
            .context("dflash batched: requires set_host_embed() before propose_batch()")?;
        if !self.mask_x_ready {
            bail!("dflash batched: mask_x not initialized");
        }
        let h = self.cfg.hidden_size;
        let half_hd = self.cfg.head_dim / 2;
        let attn_len = self.cap + self.block;
        let mask_rows_per_slot = if self.rolling_window { self.block } else { 1 };
        let mask_slot_stride = mask_rows_per_slot * attn_len;

        // Fill safe default masks for unused batch slots (prevent all-masked softmax NaNs).
        if self.rolling_window {
            self.attn_mask.fill(-1.0e30);
            for s in 0..self.max_batch {
                let s_off = s * mask_slot_stride;
                for qi in 0..self.block {
                    let row_off = s_off + qi * attn_len;
                    self.attn_mask[row_off + self.cap..row_off + attn_len].fill(0.0);
                }
            }
        } else {
            self.attn_mask.fill(0.0);
            for s in 0..self.max_batch {
                let s_off = s * attn_len;
                self.attn_mask[s_off + self.cap..s_off + attn_len].fill(1.0);
            }
        }

        let w_opt = self.cfg.sliding_window;
        for &ri in &neural_idxs {
            let (slot, anchor) = reqs[ri];
            let a_off = (anchor as usize) * h;
            if a_off + h > table.len() {
                bail!("dflash batched: anchor {anchor} out of host_embed bounds");
            }
            let s_ne = slot * self.block * h;
            self.noise_embeds[s_ne..s_ne + h].copy_from_slice(&table[a_off..a_off + h]);

            let np = self.n_past[slot];
            let s_rope = slot * self.block * half_hd;
            for row in 0..self.block {
                let p_f = (np + row) as f64;
                let r_off = s_rope + row * half_hd;
                for (j, &inv) in self.inv_freq.iter().enumerate() {
                    let a = p_f * inv;
                    self.rope_cos[r_off + j] = a.cos() as f32;
                    self.rope_sin[r_off + j] = a.sin() as f32;
                }
            }
            if self.rolling_window {
                let win = w_opt.expect("rolling_window requires sliding_window");
                let cache_start = np.saturating_sub(self.cap);
                let s_mask = slot * mask_slot_stride;
                for qi in 0..self.block {
                    let row_off = s_mask + qi * attn_len;
                    let q_pos = np + qi;
                    let win_start = (q_pos + 1).saturating_sub(win).max(cache_start);
                    for k_pos in win_start..np {
                        self.attn_mask[row_off + (k_pos % self.cap)] = 0.0;
                    }
                }
            } else {
                let s_mask = slot * attn_len;
                let valid = np.min(self.cap);
                self.attn_mask[s_mask..s_mask + valid].fill(1.0);
            }
        }

        let (ci, ui, hi) = self
            .decoder_meta
            .host_selector
            .expect("dflash batched: checked host_selector");
        let mut read_idx = [ci, ui, hi];
        read_idx.sort_unstable();
        let pos_ci = read_idx.iter().position(|&x| x == ci).unwrap();
        let pos_ui = read_idx.iter().position(|&x| x == ui).unwrap();
        let pos_hi = read_idx.iter().position(|&x| x == hi).unwrap();
        let inputs: [(&str, &[f32]); 4] = [
            ("noise_embeds", &self.noise_embeds),
            ("rope_cos", &self.rope_cos),
            ("rope_sin", &self.rope_sin),
            ("attn_mask", &self.attn_mask),
        ];
        let outs = self.decoder.run_read_outputs(&inputs, Some(&read_idx));
        let d2 = self.cfg.dflash2.expect("dflash batched: checked dflash2");
        let k = d2.selector_top_k;
        let rank = d2.selector_rank;
        let shortlist = self.decoder_meta.shortlist;
        let (ref sel_prev, ref sel_next) = self.host_selector_codebooks;
        let ck_stride = self.block * k;
        let h_stride = self.block * rank;

        for &ri in &neural_idxs {
            let (slot, anchor) = reqs[ri];
            let mut cand_ids: Vec<u32> = outs[pos_ci][slot * ck_stride..(slot + 1) * ck_stride]
                .iter()
                .map(|v| *v as u32)
                .collect();
            if let Some(sl) = shortlist {
                for id in &mut cand_ids {
                    *id = sl.remap_id(*id);
                }
            }
            let unary = &outs[pos_ui][slot * ck_stride..(slot + 1) * ck_stride];
            let hgate = &outs[pos_hi][slot * h_stride..(slot + 1) * h_stride];
            let scores = score_host_lattice(
                anchor,
                self.block,
                k,
                rank,
                &cand_ids,
                unary,
                hgate,
                sel_prev,
                sel_next,
            )?;
            let lattice = SelectorLattice {
                batch: 1,
                block: self.block,
                top_k: k,
                cand_ids,
                scores,
            };
            let mut blocks = walk_lattice_with_min_conf(
                &lattice,
                self.opts.sampling,
                self.opts.n_min,
                self.opts.min_conf,
                &mut Philox4x32::new(0),
            );
            out_drafts[ri] = blocks.remove(0).tokens;
        }
        Ok(out_drafts)
    }
}

/// Drives a [`DflashDrafter`] against a [`DflashTarget`].
pub struct DflashLoop<T: DflashTarget> {
    pub drafter: DflashDrafter,
    pub target: T,
    pub stats: SpecStats,
    rng: Philox4x32,
}

impl<T: DflashTarget> DflashLoop<T> {
    pub fn new(drafter: DflashDrafter, target: T, seed: u64) -> Result<Self> {
        let want = drafter.config().fused_input_dim();
        let got = target.tap_dim();
        if want != got {
            bail!(
                "dflash: target emits {got}-wide taps but this drafter fuses {want} \
                 ({} layers x {} hidden) — target_layers do not match",
                drafter.config().target_layers.len(),
                drafter.config().hidden_size
            );
        }
        Ok(Self {
            drafter,
            target,
            stats: SpecStats::default(),
            rng: Philox4x32::new(seed ^ 0x85eb_ca6b),
        })
    }

    /// Prefill the prompt and return the first anchor.
    ///
    /// Every prompt token is injected; the returned anchor is *not*, because it
    /// occupies slot 0 of the first noise block. Getting that off by one leaves
    /// the drafter attending to a cache that disagrees with the target's by one
    /// position for the whole generation.
    pub fn seed(&mut self, prompt: &[u32]) -> Result<u32> {
        if prompt.is_empty() {
            bail!("dflash: cannot seed from an empty prompt");
        }
        let step = self.target.prefill(prompt)?;
        self.seed_with_step(prompt, step)
    }

    /// Seed the drafter from a target prefill step already produced by the
    /// caller (for example a multimodal prefill with spliced vision rows).
    pub fn seed_with_step(&mut self, history_tokens: &[u32], step: TargetStep) -> Result<u32> {
        if history_tokens.is_empty() {
            bail!("dflash: cannot seed from an empty prompt");
        }
        self.drafter.reset();

        let tap_dim = self.target.tap_dim();
        let want = history_tokens.len() * tap_dim;
        if step.taps.len() != want {
            bail!(
                "dflash: prefill returned {} tap values for a {}-token prompt (want {want})",
                step.taps.len(),
                history_tokens.len()
            );
        }
        let last = step
            .dists
            .last()
            .context("dflash: prefill returned no distribution for the first token")?;
        let anchor = self
            .pick(last)
            .context("dflash: prefill's final distribution is empty")?;

        self.drafter.inject(&step.taps)?;
        self.drafter.record_history(history_tokens);
        self.drafter.record_history(&[anchor]);
        Ok(anchor)
    }

    /// Seed from `prompt`, then run rounds until `max_new` tokens are produced
    /// or `stop` accepts one.
    ///
    /// Returns the generated tokens, not including the prompt. Because every
    /// round commits at least one token, this always terminates.
    pub fn generate(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        mut stop: impl FnMut(u32) -> bool,
    ) -> Result<Vec<u32>> {
        let mut anchor = self.seed(prompt)?;
        let mut out = vec![anchor];
        if stop(anchor) || out.len() >= max_new {
            out.truncate(max_new);
            return Ok(out);
        }
        while out.len() < max_new {
            let committed = self.step(anchor)?;
            anchor = *committed
                .last()
                .context("dflash: a round committed nothing — cannot advance")?;
            for t in committed {
                out.push(t);
                if stop(t) || out.len() >= max_new {
                    return Ok(out);
                }
            }
        }
        Ok(out)
    }

    /// Resolve one token from a target distribution, under the same rule the
    /// accept path uses: argmax when the drafter is greedy, else a draw.
    fn pick(&mut self, d: &SparseDist) -> Option<u32> {
        match self.drafter.opts.sampling {
            SelectorSampling::Greedy => argmax_id(d),
            SelectorSampling::Temperature(_) => sample_sparse(d, &mut self.rng),
        }
    }

    /// One speculative round. Returns the tokens committed this step —
    /// always at least one, so speculation never loses ground to plain
    /// decoding.
    pub fn step(&mut self, anchor: u32) -> Result<Vec<u32>> {
        let (draft, dists) = self.drafter.propose(anchor)?;
        let step = self.target.step(anchor, &draft)?;

        if step.dists.len() != draft.len() + 1 {
            bail!(
                "dflash: target returned {} slots for a {}-token draft (want {})",
                step.dists.len(),
                draft.len(),
                draft.len() + 1
            );
        }

        // Sampled drafts carry their slates, so verify by maximal coupling and
        // stay exactly on the target's distribution. A greedy draft has no
        // slate to couple against, so fall back to prefix agreement.
        let decision = if dists.len() == draft.len() && !draft.is_empty() {
            speculative_accept_sparse(&draft, &dists, &step.dists, &mut self.rng)
        } else {
            greedy_accept(&draft, &step.dists)
        };

        let accepted = decision.accepted.len();
        self.target.rollback(accepted)?;

        // Slot 0 is the previous anchor, which sat in the noise block and so
        // never went through injection; slots 1..=accepted are the accepted
        // draft tokens. The bonus becomes the next anchor and its taps arrive
        // with the next verify.
        let tap_dim = self.target.tap_dim();
        let inject_rows = accepted + 1;
        if step.taps.len() < inject_rows * tap_dim {
            bail!(
                "dflash: target returned {} tap values, need {} for {inject_rows} slots",
                step.taps.len(),
                inject_rows * tap_dim
            );
        }
        self.drafter.inject(&step.taps[..inject_rows * tap_dim])?;

        let mut out = decision.accepted;
        if let Some(bonus) = decision.corrected {
            out.push(bonus);
        }
        self.drafter.record_history(&out);
        self.drafter.notify_accepted(draft.len(), accepted);
        self.stats.record(draft.len(), accepted, out.len());
        Ok(out)
    }
}

/// Prefix agreement against the target's argmax, plus the bonus token.
///
/// This is the exact rule for a greedy draft: `draft[i]` is kept iff the target
/// would have emitted it, so the output is identical to plain greedy decoding.
fn greedy_accept(draft: &[u32], target: &[SparseDist]) -> AcceptDecision {
    let mut accepted = Vec::with_capacity(draft.len());
    for (i, d) in draft.iter().enumerate() {
        if argmax_id(&target[i]) == Some(*d) {
            accepted.push(*d);
        } else {
            return AcceptDecision {
                accepted,
                corrected: argmax_id(&target[i]),
            };
        }
    }
    AcceptDecision {
        corrected: argmax_id(&target[draft.len()]),
        accepted,
    }
}

fn sample_sparse(d: &SparseDist, rng: &mut Philox4x32) -> Option<u32> {
    let sum: f32 = d.probs.iter().sum();
    if d.ids.is_empty() {
        return None;
    }
    if sum <= f32::MIN_POSITIVE {
        return Some(d.ids[0]);
    }
    let r = rng.next_f32() * sum;
    let mut acc = 0f32;
    for (id, p) in d.ids.iter().zip(&d.probs) {
        acc += *p;
        if r <= acc {
            return Some(*id);
        }
    }
    d.ids.last().copied()
}

fn argmax_id(d: &SparseDist) -> Option<u32> {
    d.ids
        .iter()
        .zip(&d.probs)
        .fold(None::<(u32, f32)>, |acc, (id, p)| match acc {
            Some((_, best)) if best >= *p => acc,
            _ => Some((*id, *p)),
        })
        .map(|(id, _)| id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Dflash2Config;

    fn dist(ids: &[u32], probs: &[f32]) -> SparseDist {
        SparseDist {
            ids: ids.to_vec(),
            probs: probs.to_vec(),
        }
    }

    #[test]
    fn buckets_are_powers_of_two_above_the_floor() {
        assert_eq!(bucket_for(0, 128), 128);
        assert_eq!(bucket_for(128, 128), 128);
        assert_eq!(bucket_for(129, 128), 256);
        assert_eq!(bucket_for(1000, 128), 1024);
    }

    /// A target that wants the sequence `1, 2, 3, …`.
    ///
    /// It advances on `rollback`, which is the only signal telling it how much
    /// of the speculative batch survived — so it exercises the same state
    /// machine a real target has to run.
    struct CountingTarget {
        tap_dim: usize,
        /// Tokens the target considers committed so far.
        emitted: u32,
        /// Every `(anchor, draft)` the loop asked about.
        calls: Vec<(u32, Vec<u32>)>,
        rollbacks: Vec<usize>,
    }

    impl CountingTarget {
        fn new(tap_dim: usize) -> Self {
            Self {
                tap_dim,
                emitted: 0,
                calls: Vec::new(),
                rollbacks: Vec::new(),
            }
        }
    }

    impl DflashTarget for CountingTarget {
        fn tap_dim(&self) -> usize {
            self.tap_dim
        }
        fn prefill(&mut self, prompt: &[u32]) -> Result<TargetStep> {
            self.emitted = 1;
            Ok(TargetStep {
                dists: vec![dist(&[1, 101], &[0.9, 0.1])],
                taps: vec![0.05f32; prompt.len() * self.tap_dim],
            })
        }
        fn step(&mut self, anchor: u32, draft: &[u32]) -> Result<TargetStep> {
            self.calls.push((anchor, draft.to_vec()));
            let slots = draft.len() + 1;
            let mut dists = Vec::with_capacity(slots);
            for i in 0..slots {
                // Slot i conditions on `draft[..i]`, so it wants the token
                // that follows the anchor plus i.
                let want = self.emitted + 1 + i as u32;
                dists.push(dist(&[want, want + 100], &[0.9, 0.1]));
            }
            Ok(TargetStep {
                dists,
                taps: vec![0.25f32; slots * self.tap_dim],
            })
        }
        fn rollback(&mut self, keep: usize) -> Result<()> {
            self.rollbacks.push(keep);
            self.emitted += keep as u32 + 1;
            Ok(())
        }
    }

    /// The loop must reject a target whose taps are the wrong width rather
    /// than fuse garbage through `fc`.
    #[test]
    fn mismatched_tap_width_is_refused() {
        let cfg = crate::builder::tests::cfg(None);
        let mut w = crate::builder::tests::synth(&cfg);
        let drafter = DflashDrafter::new(
            cfg,
            &mut w,
            DrafterOptions {
                max_context: 128,
                min_bucket: 32,
                ..Default::default()
            },
        )
        .unwrap();
        let target = CountingTarget::new(3);
        let err = match DflashLoop::new(drafter, target, 1) {
            Err(e) => e,
            Ok(_) => panic!("a 3-wide tap must not be accepted by this drafter"),
        };
        assert!(format!("{err}").contains("target_layers"), "got: {err}");
    }

    fn loop_over(dflash2: Option<Dflash2Config>) -> DflashLoop<CountingTarget> {
        loop_with(dflash2, SelectorSampling::Greedy)
    }

    fn loop_with(
        dflash2: Option<Dflash2Config>,
        sampling: SelectorSampling,
    ) -> DflashLoop<CountingTarget> {
        let cfg = crate::builder::tests::cfg(dflash2);
        let mut w = crate::builder::tests::synth(&cfg);
        let tap_dim = cfg.fused_input_dim();
        let drafter = DflashDrafter::new(
            cfg,
            &mut w,
            DrafterOptions {
                max_context: 128,
                min_bucket: 32,
                sampling,
                ..Default::default()
            },
        )
        .unwrap();
        DflashLoop::new(drafter, CountingTarget::new(tap_dim), 7).unwrap()
    }

    /// Under `Temperature` the drafter carries its slates, so the loop must
    /// route through `speculative_accept_sparse` rather than prefix agreement
    /// — that is the only path that keeps a *sampled* draft on the target's
    /// exact distribution. Every committed token must still be one the target
    /// itself put mass on.
    #[test]
    fn sampled_drafts_verify_against_the_target_distribution() {
        let d2 = Dflash2Config {
            conv_kernel_size: 2,
            conv_group_size: 2,
            selector_rank: 3,
            selector_top_k: 2,
        };
        let mut l = loop_with(Some(d2), SelectorSampling::Temperature(1.0));
        let mut anchor = l.seed(&[10, 11, 12]).unwrap();

        let (draft, dists) = l.drafter.propose(anchor).unwrap();
        assert_eq!(
            dists.len(),
            draft.len(),
            "a sampled walk must record one slate per proposed token"
        );
        assert!(
            dists.iter().all(|d| d.ids.len() == d2.selector_top_k),
            "each slate is the position's top-k"
        );
        for (t, d) in draft.iter().zip(&dists) {
            assert!(d.ids.contains(t), "token {t} is not in its own slate");
        }

        for _ in 0..3 {
            let out = l.step(anchor).unwrap();
            assert!(!out.is_empty());
            // The mock target only ever puts mass on `next + i` and `+100`;
            // anything else would mean the verifier leaked a draft token.
            let allowed: Vec<u32> = (1..40u32).flat_map(|i| [i, 100 + i]).collect();
            for t in &out {
                assert!(allowed.contains(t), "committed {t} outside target support");
            }
            anchor = *out.last().unwrap();
        }
    }

    /// The floor that makes speculation safe: however wrong the drafter is,
    /// a round still commits at least one token and the cache still advances.
    #[test]
    fn every_round_commits_at_least_one_token() {
        let mut l = loop_over(None);
        let mut anchor = l.seed(&[10, 11, 12]).unwrap();

        for round in 0..4 {
            let before = l.drafter.n_past();
            let out = l.step(anchor).unwrap();
            assert!(!out.is_empty(), "round {round} committed nothing");
            assert!(
                l.drafter.n_past() > before,
                "round {round} did not grow the cache"
            );
            anchor = *out.last().unwrap();
        }
        assert_eq!(l.stats.steps, 4);
        assert!(l.stats.tokens_per_target_forward() >= 1.0);
    }

    /// Injection must cover the previous anchor plus the accepted prefix —
    /// `accepted + 1` rows. Dropping the anchor row leaves a permanent hole in
    /// the cache that no later round repairs.
    #[test]
    fn cache_grows_by_accepted_plus_the_previous_anchor() {
        let mut l = loop_over(None);
        let anchor = l.seed(&[10, 11, 12]).unwrap();

        let before = l.drafter.n_past();
        let out = l.step(anchor).unwrap();
        // out = accepted ++ [bonus]; the bonus is NOT injected this round.
        let accepted = out.len() - 1;
        assert_eq!(
            l.drafter.n_past() - before,
            accepted + 1,
            "expected anchor + {accepted} accepted"
        );
        assert_eq!(l.target.rollbacks, vec![accepted]);
    }

    /// A DFlash2 checkpoint drafts through the selector and still round-trips
    /// the loop's bookkeeping.
    #[test]
    fn dflash2_round_trips_the_loop() {
        let d2 = Dflash2Config {
            conv_kernel_size: 2,
            conv_group_size: 2,
            selector_rank: 3,
            selector_top_k: 2,
        };
        let mut l = loop_over(Some(d2));
        let seeded = l.seed(&[10, 11, 12]).unwrap();

        let out = l.step(seeded).unwrap();
        assert!(!out.is_empty());
        // The target was asked to verify exactly what the drafter proposed.
        let (anchor, draft) = &l.target.calls[0];
        assert_eq!(*anchor, seeded);
        assert!(draft.len() < l.drafter.config().block_size);
    }

    /// The prompt is injected in full; the first anchor is NOT, because it
    /// sits in slot 0 of the first noise block. An off-by-one here desyncs the
    /// drafter's cache from the target's for the whole generation.
    #[test]
    fn seed_injects_the_prompt_but_not_the_anchor() {
        let mut l = loop_over(None);
        let prompt = [10u32, 11, 12, 13, 14];
        let anchor = l.seed(&prompt).unwrap();
        assert_eq!(
            l.drafter.n_past(),
            prompt.len(),
            "cache must cover exactly the prompt"
        );
        // The anchor is the target's own next-token choice, unseen by the cache.
        assert_eq!(anchor, 1, "mock target starts its sequence at 1");

        // The block therefore starts right after the prompt.
        let (_draft, _) = l.drafter.propose(anchor).unwrap();
        assert_eq!(l.drafter.n_past(), prompt.len(), "propose must not inject");
    }

    /// A target whose prefill taps do not cover every prompt token would leave
    /// a silent hole in the cache; refuse instead.
    #[test]
    fn short_prefill_taps_are_refused() {
        let mut l = loop_over(None);
        l.target.tap_dim = l.drafter.config().fused_input_dim();
        // Ask for 5 tokens but the mock returns rows for what it was given —
        // so lie about the prompt length by seeding through a truncated view.
        let err = {
            struct ShortPrefill(usize);
            impl DflashTarget for ShortPrefill {
                fn tap_dim(&self) -> usize {
                    self.0
                }
                fn prefill(&mut self, _p: &[u32]) -> Result<TargetStep> {
                    Ok(TargetStep {
                        dists: vec![dist(&[1], &[1.0])],
                        taps: vec![0.0; self.0], // one row, not five
                    })
                }
                fn step(&mut self, _a: u32, _d: &[u32]) -> Result<TargetStep> {
                    unreachable!()
                }
                fn rollback(&mut self, _k: usize) -> Result<()> {
                    Ok(())
                }
            }
            let cfg = crate::builder::tests::cfg(None);
            let mut w = crate::builder::tests::synth(&cfg);
            let tap_dim = cfg.fused_input_dim();
            let drafter = DflashDrafter::new(
                cfg,
                &mut w,
                DrafterOptions {
                    max_context: 128,
                    min_bucket: 32,
                    ..Default::default()
                },
            )
            .unwrap();
            let mut l2 = DflashLoop::new(drafter, ShortPrefill(tap_dim), 1).unwrap();
            l2.seed(&[1, 2, 3, 4, 5]).unwrap_err()
        };
        assert!(format!("{err}").contains("tap values"), "got: {err}");
    }

    /// `generate` must terminate and honour both bounds. Every round commits at
    /// least one token, so a bounded loop cannot hang.
    #[test]
    fn generate_respects_max_new_and_stop() {
        let mut l = loop_over(None);
        let out = l.generate(&[10, 11, 12], 7, |_| false).unwrap();
        assert_eq!(out.len(), 7, "must stop exactly at max_new");

        let mut l = loop_over(None);
        let out = l.generate(&[10, 11, 12], 100, |t| t == 3).unwrap();
        assert_eq!(*out.last().unwrap(), 3, "stop token must be included");
        assert!(out.len() < 100);
    }

    /// **The correctness property of greedy speculation**: the output is
    /// exactly what the target would have produced on its own, no matter how
    /// wrong the drafter is. The drafter here runs on synthetic weights, so its
    /// proposals are noise — and the result must still be the target's own
    /// sequence, token for token.
    #[test]
    fn greedy_speculation_reproduces_plain_decoding_exactly() {
        let mut l = loop_over(None);
        let out = l.generate(&[10, 11, 12], 12, |_| false).unwrap();
        let want: Vec<u32> = (1..=12).collect();
        assert_eq!(out, want, "speculation changed the target's output");

        // And it did cost real draft attempts, so the property is not vacuous.
        assert!(l.stats.drafted > 0, "no drafting happened");
    }

    /// The closure adapter is the documented way to plug a real decode loop in
    /// without this crate depending on a model.
    #[test]
    fn callback_target_drives_the_loop() {
        let cfg = crate::builder::tests::cfg(None);
        let mut w = crate::builder::tests::synth(&cfg);
        let tap_dim = cfg.fused_input_dim();
        let drafter = DflashDrafter::new(
            cfg,
            &mut w,
            DrafterOptions {
                max_context: 128,
                min_bucket: 32,
                ..Default::default()
            },
        )
        .unwrap();

        let target = CallbackTarget::new(
            tap_dim,
            move |p: &[u32]| {
                Ok(TargetStep {
                    dists: vec![dist(&[42], &[1.0])],
                    taps: vec![0.1; p.len() * tap_dim],
                })
            },
            move |_a: u32, d: &[u32]| {
                let slots = d.len() + 1;
                Ok(TargetStep {
                    dists: vec![dist(&[42], &[1.0]); slots],
                    taps: vec![0.1; slots * tap_dim],
                })
            },
            |_k: usize| Ok(()),
        );

        let mut l = DflashLoop::new(drafter, target, 3).unwrap();
        let out = l.generate(&[1, 2, 3], 5, |_| false).unwrap();
        assert_eq!(out, vec![42; 5], "this target only ever wants 42");
        assert!(l.stats.steps > 0);
    }

    /// Greedy acceptance is exact: keep the prefix the target's argmax agrees
    /// with, then emit the target's own next token.
    #[test]
    fn greedy_accept_keeps_the_agreeing_prefix() {
        let target = vec![
            dist(&[5, 9], &[0.8, 0.2]),
            dist(&[6, 9], &[0.8, 0.2]),
            dist(&[7, 9], &[0.8, 0.2]),
        ];
        let d = greedy_accept(&[5, 99], &target);
        assert_eq!(d.accepted, vec![5]);
        assert_eq!(d.corrected, Some(6), "must emit the target's own choice");

        let d = greedy_accept(&[5, 6], &target);
        assert_eq!(d.accepted, vec![5, 6]);
        assert_eq!(d.corrected, Some(7), "bonus from the extra slot");
    }

    #[test]
    fn host_embed_dflash2_selector_matches_device_selector_exactly() {
        let d2 = crate::config::Dflash2Config {
            conv_kernel_size: 2,
            conv_group_size: 2,
            selector_rank: 4,
            selector_top_k: 4,
        };
        let cfg = crate::builder::tests::cfg(Some(d2));
        let tap_dim = cfg.fused_input_dim();
        let (embed_table, _) = crate::builder::tests::synth(&cfg)
            .take("token_embd.weight")
            .unwrap();
        let embed_arc = std::sync::Arc::new(embed_table);

        let mut w_dev = crate::builder::tests::synth(&cfg);
        let mut d_dev = DflashDrafter::new(
            cfg.clone(),
            &mut w_dev,
            DrafterOptions {
                max_context: 64,
                min_bucket: 32,
                host_embed: false,
                ..Default::default()
            },
        )
        .unwrap();

        let mut w_host = crate::builder::tests::synth(&cfg);
        let mut d_host = DflashDrafter::new(
            cfg,
            &mut w_host,
            DrafterOptions {
                max_context: 64,
                min_bucket: 32,
                host_embed: true,
                ..Default::default()
            },
        )
        .unwrap();
        d_host.set_host_embed(embed_arc);

        let taps = vec![0.05f32; 3 * tap_dim];
        d_dev.inject(&taps).unwrap();
        d_host.inject(&taps).unwrap();

        let (toks_dev, _) = d_dev.propose(7).unwrap();
        let (toks_host, _) = d_host.propose(7).unwrap();
        assert_eq!(toks_host, toks_dev);
        assert!(!toks_host.is_empty());

        // Subsequent rounds with a new anchor and burst width keep cached [MASK] rows exact.
        d_dev.notify_accepted(3, 3);
        d_host.notify_accepted(3, 3);
        d_dev.notify_accepted(3, 3);
        d_host.notify_accepted(3, 3);
        assert!(d_dev.is_burst_active());
        assert!(d_host.is_burst_active());
        let (burst_dev, _) = d_dev.propose(9).unwrap();
        let (burst_host, _) = d_host.propose(9).unwrap();
        assert_eq!(burst_host, burst_dev);
    }

    #[test]
    fn verbatim_k15_and_burst_gating_work_deterministically() {
        let mut v = VerbatimLookup::new(15);
        v.push(&[10, 20, 30, 40, 50, 60, 70, 80, 90, 100]);
        v.push(&[10, 20, 30]);
        let hit = v.match_tokens(30, 15).expect("suffix [10,20,30] matches");
        assert_eq!(hit, vec![40, 50, 60, 70, 80, 90, 100, 10, 20, 30]);

        let mut b = BurstState::new(8, 16);
        assert_eq!(b.active_block(), 8);
        b.record(7, 7);
        assert!(!b.is_burst());
        b.record(7, 7);
        assert!(b.is_burst());
        assert_eq!(b.active_block(), 16);
        b.record(15, 2);
        assert!(!b.is_burst());
        assert_eq!(b.active_block(), 8);
    }

    #[test]
    fn verbatim_backoff_raises_min_match_on_miss_and_recovers_on_hit() {
        let mut v = VerbatimLookup::new(15);
        assert_eq!(v.min_match, 3);
        v.record_outcome(0);
        assert_eq!(v.min_match, 4);
        v.record_outcome(1);
        assert_eq!(v.min_match, 5);
        v.record_outcome(0);
        assert_eq!(v.min_match, 5);
        v.record_outcome(3);
        assert_eq!(v.min_match, 5);
        v.record_outcome(4);
        assert_eq!(v.min_match, 3);
        v.record_outcome(0);
        assert_eq!(v.min_match, 4);
        v.clear();
        assert_eq!(v.min_match, 3);
    }

    #[test]
    fn dflash_drafter_session_state_round_trip() {
        let d2 = crate::config::Dflash2Config {
            conv_kernel_size: 2,
            conv_group_size: 2,
            selector_rank: 4,
            selector_top_k: 4,
        };
        let cfg = crate::builder::tests::cfg(Some(d2));
        let tap_dim = cfg.fused_input_dim();
        let mut w = crate::builder::tests::synth(&cfg);
        let mut drafter = DflashDrafter::new(
            cfg,
            &mut w,
            DrafterOptions {
                max_context: 64,
                min_bucket: 32,
                ..Default::default()
            },
        )
        .unwrap();

        let taps = vec![0.05f32; 3 * tap_dim];
        drafter.inject(&taps).unwrap();
        drafter.record_history(&[10, 20, 30, 40, 50]);
        drafter.notify_accepted(7, 7);
        let (want_toks, _) = drafter.propose(7).unwrap();
        let snap = drafter.export_session_state().expect("export drafter");
        assert_eq!(snap.n_past, 3);
        assert_eq!(snap.verbatim_history, vec![10, 20, 30, 40, 50]);

        // Displace with a different sequence, then restore.
        drafter.reset();
        let other = vec![-0.11f32; 2 * tap_dim];
        drafter.inject(&other).unwrap();
        drafter.record_history(&[99, 98, 97]);
        let _ = drafter.propose(99).unwrap();

        assert!(drafter.restore_session_state(&snap));
        assert_eq!(drafter.n_past(), 3);
        let (got_toks, _) = drafter.propose(7).unwrap();
        assert_eq!(got_toks, want_toks);
    }

    #[test]
    fn rate_prune_and_burst_gating_run_end_to_end() {
        let d2 = crate::config::Dflash2Config {
            conv_kernel_size: 2,
            conv_group_size: 2,
            selector_rank: 4,
            selector_top_k: 4,
        };
        let cfg = crate::builder::tests::cfg(Some(d2));
        let tap_dim = cfg.fused_input_dim();
        let mut w = crate::builder::tests::synth(&cfg);
        let mut drafter = DflashDrafter::new(
            cfg,
            &mut w,
            DrafterOptions {
                max_context: 64,
                min_bucket: 32,
                max_block_size: 16,
                use_rate_prune: true,
                cost_model: VerifyCostModel::strix_halo(),
                ..Default::default()
            },
        )
        .unwrap();
        let taps = vec![0.05f32; 3 * tap_dim];
        drafter.inject(&taps).unwrap();

        let (toks_b8, _) = drafter.propose(7).unwrap();
        let bucket_b8 = drafter.recommended_verify_bucket(toks_b8.len());
        assert!(matches!(bucket_b8, 1 | 2 | 4 | 8));

        // Two full-accept B=8 rounds engage B=16 burst mode.
        drafter.notify_accepted(7, 7);
        drafter.notify_accepted(7, 7);
        assert!(drafter.is_burst_active());
        assert_eq!(drafter.active_block_size(), 16);
        let (toks_b16, _) = drafter.propose(7).unwrap();
        let bucket_b16 = drafter.recommended_verify_bucket(toks_b16.len());
        assert!(matches!(bucket_b16, 1 | 2 | 4 | 8 | 16));
    }

    #[test]
    fn rolling_window_ring_cache_matches_unrolled_sliding_window_cpu_parity() {
        use crate::builder::{build_encoder_graph, build_kv_inject_graph, rope_tables};
        use crate::runner::DflashDrafter;

        let mut cfg = crate::builder::tests::cfg(None);
        cfg.block_size = 4;
        cfg.sliding_window = Some(6);
        cfg.target_layers = vec![0, 1];
        let tap_dim = cfg.fused_input_dim();
        let kv_dim = cfg.kv_proj_dim();
        let n_layers = cfg.num_hidden_layers;

        let taps: Vec<f32> = (0..(10 * tap_dim))
            .map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.02)
            .collect();

        // 1. Rolling-window drafter with full inject (skips evicted chunks).
        let mut w_full = crate::builder::tests::synth(&cfg);
        let mut d_full = DflashDrafter::new(
            cfg.clone(),
            &mut w_full,
            DrafterOptions {
                max_context: 14,
                min_bucket: 6,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(d_full.rolling_window);
        assert_eq!(d_full.decoders.len(), 1);
        assert_eq!(d_full.decoders[0].0, 6);
        d_full.inject(&taps).unwrap();
        let (toks_full, _) = d_full.propose(7).unwrap();

        // 2. Rolling-window drafter with target-side tap skipping (`skip_past`).
        let mut w_skip = crate::builder::tests::synth(&cfg);
        let mut d_skip = DflashDrafter::new(
            cfg.clone(),
            &mut w_skip,
            DrafterOptions {
                max_context: 14,
                min_bucket: 6,
                ..Default::default()
            },
        )
        .unwrap();
        d_skip.skip_past(4);
        d_skip.inject(&taps[4 * tap_dim..]).unwrap();
        let (toks_skip, _) = d_skip.propose(7).unwrap();
        assert_eq!(toks_skip, toks_full);

        // 3. Unrolled reference decoder at past_seq=10 with exact sliding_window=6 bias.
        let mut w_ref = crate::builder::tests::synth(&cfg);
        let mut rw = ReplayLoader::new(&mut w_ref);
        let mut enc_packed = HashMap::new();
        let (enc_g, enc_p) = build_encoder_graph(&cfg, &mut rw, 1, 10, &mut enc_packed).unwrap();
        let mut enc = Session::new(Device::Cpu).compile(enc_g);
        bind(&mut enc, enc_p, &enc_packed, &rw, None).unwrap();
        let fused = enc.run(&[("dflash_taps", taps.as_slice())]).remove(0);

        let mut inj_packed = HashMap::new();
        let (inj_g, inj_p) = build_kv_inject_graph(&cfg, &mut rw, 1, 10, &mut inj_packed).unwrap();
        let mut inj = Session::new(Device::Cpu).compile(inj_g);
        bind(&mut inj, inj_p, &inj_packed, &rw, None).unwrap();
        let pos_10: Vec<usize> = (0..10).collect();
        let (cos_10, sin_10) = rope_tables(&pos_10, cfg.head_dim, cfg.rope_theta);
        let kv_10 = inj.run(&[
            ("dflash_fused", fused.as_slice()),
            ("rope_cos", cos_10.as_slice()),
            ("rope_sin", sin_10.as_slice()),
        ]);

        let mut dec_packed = HashMap::new();
        let (dec_g, dec_p, dec_meta) = build_decoder_graph_with_rocm_windowed(
            &cfg,
            &mut rw,
            1,
            cfg.block_size,
            10,
            false,
            false,
            true,
            &mut dec_packed,
        )
        .unwrap();
        let mut dec = Session::new(Device::Cpu).compile(dec_g);
        bind(&mut dec, dec_p, &dec_packed, &rw, dec_meta.shortlist).unwrap();

        let mut ref_mask = vec![-1.0e30_f32; cfg.block_size * (10 + cfg.block_size)];
        for qi in 0..cfg.block_size {
            let row_off = qi * (10 + cfg.block_size);
            ref_mask[row_off + 10..row_off + 10 + cfg.block_size].fill(0.0);
            let q_pos = 10 + qi;
            let win_start = (q_pos + 1).saturating_sub(6);
            for k_pos in win_start..10 {
                ref_mask[row_off + k_pos] = 0.0;
            }
        }
        let mask_tok = cfg.mask_token_id.unwrap_or(0) as f32;
        let noise_toks = [7f32, mask_tok, mask_tok, mask_tok];
        let q_pos: Vec<usize> = (10..14).collect();
        let (q_cos, q_sin) = rope_tables(&q_pos, cfg.head_dim, cfg.rope_theta);
        let mut ref_inputs: Vec<(&str, &[f32])> = vec![
            ("noise_tokens", &noise_toks),
            ("rope_cos", &q_cos),
            ("rope_sin", &q_sin),
            ("attn_mask", &ref_mask),
        ];
        let names: Vec<String> = (0..n_layers)
            .flat_map(|i| [format!("past_k_{i}"), format!("past_v_{i}")])
            .collect();
        for (i, n) in names.iter().enumerate() {
            ref_inputs.push((n.as_str(), &kv_10[i][..10 * kv_dim]));
        }
        let logits_idx = dec_meta.logits.expect("standard logits output");
        let ref_logits = dec
            .run_read_outputs(&ref_inputs, Some(&[logits_idx]))
            .remove(0);
        let v = cfg.vocab_size;
        let ref_toks: Vec<u32> = (1..cfg.block_size)
            .map(|s| {
                let row = &ref_logits[s * v..(s + 1) * v];
                row.iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(i, _)| i as u32)
                    .unwrap()
            })
            .collect();
        assert_eq!(toks_full, ref_toks);
    }

    #[cfg(feature = "rocm")]
    #[test]
    fn rolling_window_ring_cache_rocm_matches_cpu_parity() {
        if !rlx_runtime::is_available(Device::Rocm) {
            eprintln!(
                "skipping rolling_window_ring_cache_rocm_matches_cpu_parity: ROCm unavailable"
            );
            return;
        }

        let mut cfg = crate::builder::tests::cfg(None);
        cfg.block_size = 4;
        cfg.sliding_window = Some(6);
        cfg.target_layers = vec![0, 1];
        let tap_dim = cfg.fused_input_dim();
        let taps: Vec<f32> = (0..(10 * tap_dim))
            .map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.02)
            .collect();

        let mut w_cpu = crate::builder::tests::synth(&cfg);
        let mut d_cpu = DflashDrafter::new(
            cfg.clone(),
            &mut w_cpu,
            DrafterOptions {
                device: Device::Cpu,
                max_context: 14,
                min_bucket: 6,
                ..Default::default()
            },
        )
        .unwrap();
        d_cpu.inject(&taps).unwrap();
        let (toks_cpu, _) = d_cpu.propose(7).unwrap();

        let mut w_rocm = crate::builder::tests::synth(&cfg);
        let mut d_rocm = DflashDrafter::new(
            cfg.clone(),
            &mut w_rocm,
            DrafterOptions {
                device: Device::Rocm,
                max_context: 14,
                min_bucket: 6,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(d_rocm.rolling_window);
        d_rocm.inject(&taps).unwrap();
        let (toks_rocm, _) = d_rocm.propose(7).unwrap();
        assert_eq!(toks_rocm, toks_cpu);
    }

    #[test]
    fn online_cal_preserves_greedy_parity_and_session_roundtrip() {
        let d2 = crate::config::Dflash2Config {
            conv_kernel_size: 2,
            conv_group_size: 2,
            selector_rank: 4,
            selector_top_k: 4,
        };
        let cfg = crate::builder::tests::cfg(Some(d2));
        let tap_dim = cfg.fused_input_dim();
        let mut w = crate::builder::tests::synth(&cfg);
        let mut drafter = DflashDrafter::new(
            cfg,
            &mut w,
            DrafterOptions {
                max_context: 64,
                min_bucket: 32,
                online_cal: true,
                use_rate_prune: true,
                ..Default::default()
            },
        )
        .unwrap();
        let taps = vec![0.05f32; 3 * tap_dim];
        drafter.inject(&taps).unwrap();
        let (toks1, _) = drafter.propose(7).unwrap();
        drafter.notify_accepted(toks1.len(), toks1.len());
        let snap = drafter.export_session_state().expect("export");
        assert_eq!(
            snap.calibrator_words.len(),
            crate::selector::OnlineAcceptCalibrator::WORDS
        );
        let (want_toks, _) = drafter.propose(7).unwrap();

        drafter.reset();
        drafter.inject(&taps).unwrap();
        let (cold_toks, _) = drafter.propose(7).unwrap();
        assert!(drafter.restore_session_state(&snap));
        let (restored_toks, _) = drafter.propose(7).unwrap();
        assert_eq!(restored_toks, want_toks);
        let min_len = cold_toks.len().min(restored_toks.len());
        assert_eq!(&cold_toks[..min_len], &restored_toks[..min_len]);
    }

    #[test]
    fn batched_prefill_inject_and_rolling_window_session_roundtrip() {
        let mut cfg = crate::builder::tests::cfg(None);
        cfg.block_size = 4;
        cfg.sliding_window = Some(64);
        cfg.target_layers = vec![0, 1];
        let tap_dim = cfg.fused_input_dim();
        let rows = 150usize;
        let taps: Vec<f32> = (0..(rows * tap_dim))
            .map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.02)
            .collect();

        // Reference: inject in chunk-sized steps so `prefill_inject` (64) is never triggered.
        let mut w_ref = crate::builder::tests::synth(&cfg);
        let mut d_ref = DflashDrafter::new(
            cfg.clone(),
            &mut w_ref,
            DrafterOptions {
                device: Device::Cpu,
                max_context: 256,
                min_bucket: 64,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(d_ref.prefill_inject.is_some());
        let step_chunk = d_ref.chunk;
        for start in (0..rows).step_by(step_chunk) {
            let end = (start + step_chunk).min(rows);
            d_ref.inject(&taps[start * tap_dim..end * tap_dim]).unwrap();
        }
        let (ref_toks, _) = d_ref.propose(7).unwrap();

        // Batched inject (rows = 150 triggers skip + 64-wide prefill_inject + tail).
        let mut w_batched = crate::builder::tests::synth(&cfg);
        let mut d_batched = DflashDrafter::new(
            cfg,
            &mut w_batched,
            DrafterOptions {
                device: Device::Cpu,
                max_context: 256,
                min_bucket: 64,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(d_batched.rolling_window);
        d_batched.inject(&taps).unwrap();
        let (batched_toks, _) = d_batched.propose(7).unwrap();
        assert_eq!(batched_toks, ref_toks);

        // Rolling-window export/restore round-trip when `n_past > ring_cap`.
        let snap = d_batched.export_session_state().expect("rolling export");
        assert_eq!(snap.n_past, rows);
        assert_eq!(snap.cache[0].len(), 64 * d_batched.cfg.kv_proj_dim());
        let (want_next, _) = d_batched.propose(9).unwrap();
        d_batched.reset();
        assert!(d_batched.restore_session_state(&snap));
        let (got_next, _) = d_batched.propose(9).unwrap();
        assert_eq!(got_next, want_next);
    }

    #[test]
    fn hf_dflash_loader_quantizes_linear_projections_to_q8_0_and_q4k() {
        use rlx_ir::GraphExt;

        struct MemLoader(HashMap<String, (Vec<f32>, Vec<usize>)>);
        impl WeightLoader for MemLoader {
            fn len(&self) -> usize {
                self.0.len()
            }
            fn take(&mut self, key: &str) -> Result<(Vec<f32>, Vec<usize>)> {
                self.0
                    .remove(key)
                    .with_context(|| format!("missing test tensor {key}"))
            }
            fn take_transposed(&mut self, key: &str) -> Result<(Vec<f32>, Vec<usize>)> {
                let (data, shape) = self.take(key)?;
                if shape.len() == 2 {
                    Ok((transpose_2d_f32(&data, shape[0], shape[1]), vec![shape[1], shape[0]]))
                } else {
                    Ok((data, shape))
                }
            }
            fn remaining_keys(&self) -> Vec<String> {
                self.0.keys().cloned().collect()
            }
        }

        let make_synth = || {
            let mut m = HashMap::new();
            let fc: Vec<f32> = (0..16 * 256)
                .map(|i| (((i * 23 + 5) % 199) as f32 - 99.0) * 0.01)
                .collect();
            let qproj: Vec<f32> = (0..16 * 256)
                .map(|i| (((i * 19 + 11) % 179) as f32 - 89.0) * 0.01)
                .collect();
            let norm: Vec<f32> = (0..256).map(|i| 1.0 + (i as f32) * 0.001).collect();
            let pred: Vec<f32> = (0..32 * 256)
                .map(|i| (((i * 7 + 3) % 113) as f32 - 56.0) * 0.01)
                .collect();
            m.insert("fc.weight".to_string(), (fc, vec![16, 256]));
            m.insert(
                "model.layers.0.self_attn.q_proj.weight".to_string(),
                (qproj, vec![16, 256]),
            );
            m.insert(
                "model.layers.0.input_layernorm.weight".to_string(),
                (norm, vec![256]),
            );
            m.insert(
                "candidate_selector.predecessor_codebook".to_string(),
                (pred, vec![32, 256]),
            );
            m
        };

        // 1. Default Q8_0 packs linear projections while keeping norms & codebooks F32.
        let mut q8_loader = HfDflashLoader::with_quant(
            Box::new(MemLoader(make_synth())),
            None,
            DraftWeightQuant::Q8_0,
        );
        assert_eq!(
            q8_loader.packed_meta("fc.weight"),
            Some((rlx_ir::quant::QuantScheme::GgufQ8_0, vec![16, 256]))
        );
        assert_eq!(
            q8_loader.packed_meta("blk.0.attn_q.weight"),
            Some((rlx_ir::quant::QuantScheme::GgufQ8_0, vec![16, 256]))
        );
        assert!(q8_loader.packed_meta("blk.0.attn_norm.weight").is_none());
        assert!(q8_loader.packed_meta("selector_predecessor.weight").is_none());

        // CPU DequantMatMul parity check for quantized `fc.weight` vs dense F32.
        let packed_fc = q8_loader.tensor_bytes_borrowed("fc.weight").unwrap().to_vec();
        let (fc_f32, _) = MemLoader(make_synth()).take_transposed("fc.weight").unwrap();
        let x: Vec<f32> = (0..4 * 256)
            .map(|i| (((i * 13 + 7) % 151) as f32 - 75.0) * 0.01)
            .collect();
        let mut g_ref = rlx_ir::Graph::new("fc_f32");
        let gx = g_ref.input("x", rlx_ir::Shape::new(&[4, 256], DType::F32));
        let gw = g_ref.param("w", rlx_ir::Shape::new(&[256, 16], DType::F32));
        let gy = g_ref.mm(gx, gw);
        g_ref.set_outputs(vec![gy]);
        let mut c_ref = Session::new(Device::Cpu).compile(g_ref);
        c_ref.set_param("w", &fc_f32);
        let y_ref = c_ref.run(&[("x", x.as_slice())]).remove(0);

        let mut g_q8 = rlx_ir::Graph::new("fc_q8");
        let qx = g_q8.input("x", rlx_ir::Shape::new(&[4, 256], DType::F32));
        let qw = g_q8.param("w", rlx_ir::Shape::new(&[packed_fc.len()], DType::U8));
        let qy = g_q8.add_node(
            rlx_ir::op::Op::DequantMatMul {
                scheme: rlx_ir::quant::QuantScheme::GgufQ8_0,
            },
            vec![qx, qw],
            rlx_ir::Shape::new(&[4, 16], DType::F32),
        );
        g_q8.set_outputs(vec![qy]);
        let mut c_q8 = Session::new(Device::Cpu).compile(g_q8);
        c_q8.set_param_typed("w", &packed_fc, DType::U8);
        let y_q8 = c_q8.run(&[("x", x.as_slice())]).remove(0);
        let peak = y_ref.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let max_abs = y_ref
            .iter()
            .zip(&y_q8)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_abs <= 5e-2 && max_abs <= 1e-2 * (1.0 + peak),
            "Q8_0 DequantMatMul max_abs={max_abs} peak={peak}"
        );

        let (_, norm_shape) = q8_loader.take("blk.0.attn_norm.weight").unwrap();
        assert_eq!(norm_shape, vec![256]);
        let (_, pred_shape) = q8_loader.take("selector_predecessor.weight").unwrap();
        assert_eq!(pred_shape, vec![32, 256]);

        // 2. Q4K via env var packs projections to GgufQ4K.
        let q4_loader = {
            let _q = rlx_ir::env::scoped("RLX_DFLASH_WEIGHT_QUANT", "q4_k");
            HfDflashLoader::new(Box::new(MemLoader(make_synth())), None)
        };
        assert_eq!(
            q4_loader.packed_meta("fc.weight"),
            Some((rlx_ir::quant::QuantScheme::GgufQ4K, vec![16, 256]))
        );

        // 3. None via env var leaves all projections unpacked F32.
        let none_loader = {
            let _q = rlx_ir::env::scoped("RLX_DFLASH_WEIGHT_QUANT", "none");
            HfDflashLoader::new(Box::new(MemLoader(make_synth())), None)
        };
        assert!(none_loader.packed_meta("fc.weight").is_none());
        assert!(none_loader.packed_meta("blk.0.attn_q.weight").is_none());
    }

    #[test]
    fn non_power_of_two_bucket_ladder_clamps_to_max_context_cleanly() {
        let cfg = crate::builder::tests::cfg(None);
        let tap_dim = cfg.fused_input_dim();
        let mut w_multi = crate::builder::tests::synth(&cfg);
        let mut d_multi = DflashDrafter::new(
            cfg.clone(),
            &mut w_multi,
            DrafterOptions {
                device: Device::Cpu,
                max_context: 300,
                min_bucket: 64,
                ..Default::default()
            },
        )
        .unwrap();
        let caps: Vec<usize> = d_multi.decoders.iter().map(|(c, _, _)| *c).collect();
        assert_eq!(caps, vec![64, 128, 256, 300]);

        let mut w_ref = crate::builder::tests::synth(&cfg);
        let mut d_ref = DflashDrafter::new(
            cfg,
            &mut w_ref,
            DrafterOptions {
                device: Device::Cpu,
                max_context: 300,
                min_bucket: 300,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            d_ref.decoders.iter().map(|(c, _, _)| *c).collect::<Vec<_>>(),
            vec![300]
        );

        for (step, n_rows) in [(0usize, 10usize), (1usize, 60usize), (2usize, 70usize), (3usize, 130usize)] {
            let taps: Vec<f32> = (0..(n_rows * tap_dim))
                .map(|i| (((i * 11 + step * 7 + 3) % 41) as f32 - 20.0) * 0.015)
                .collect();
            d_multi.inject(&taps).unwrap();
            d_ref.inject(&taps).unwrap();
            let (tm, _) = d_multi.propose(5).unwrap();
            let (tr, _) = d_ref.propose(5).unwrap();
            assert_eq!(tm, tr, "mismatch at step {step} (n_past={})", d_multi.n_past());
        }
        let snap_m = d_multi.export_session_state().expect("multi export");
        let snap_r = d_ref.export_session_state().expect("ref export");
        assert_eq!(snap_m.n_past, snap_r.n_past);
        assert_eq!(snap_m.cache, snap_r.cache);
    }
}
