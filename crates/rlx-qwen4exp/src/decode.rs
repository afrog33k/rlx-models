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

//! Whole-model incremental decode: one token per `run()`, O(1) in prefix length.
//!
//! Every piece of recurrent state is an explicit graph **input** that comes back
//! out in one packed **output**, and [`DecodeSession`] feeds it forward.
//! Deliberately not params-with-in-place-update: `Op::GatedDeltaNet` documents
//! that CPU/Metal/wgpu honour a carried state buffer, but MLX substitutes the
//! new state into its per-evaluation environment where it does not survive to
//! the next `run()`, so a param-bound state silently freezes at its initial
//! value there. [`ScanState::InPlace`] is the opt-in for backends that do.
//!
//! Layout of the packed output (all f32, concatenated on one axis):
//!
//! ```text
//!   [ logits (vocab)                               ]   (or hidden, or the hc residual)
//!   [ per linear layer: conv, scan                 ]
//!   [ per attention layer: k row, v row            ]
//!   [ the PLE layer's conv history                 ]
//! ```
//!
//! ## This model's state budget is dominated by one thing
//!
//! | piece | per layer | × layers | per token |
//! |---|--:|--:|--:|
//! | GatedDeltaNet scan (`48 · 128²`) | 786 432 f32 | 36 | **113 MB** |
//! | GatedDeltaNet conv (`3 · 10240`) | 30 720 f32 | 36 | 4.4 MB |
//! | attention k+v row (`2 · 512`) | 1 024 f32 | 12 | 49 KB |
//! | PLE conv (`9 · 10240`) | 92 160 f32 | 1 | 369 KB |
//!
//! The scan state is 96% of it, and that is the price of routing state through
//! graph I/O rather than mutating it in place. [`DecodeSession::state_bytes`]
//! reports the total; [`ScanState::InPlace`] removes the scan half of it where
//! the backend supports that.
//!
//! ## Three pieces of state, not two
//!
//! A PLE layer keeps **three** cache rows, which is what
//! `Qwen4ExpTextConfig.number_of_conv_states = 3` counts: the GatedDeltaNet
//! convolution window, the PLE convolution window, and the trailing
//! `ngram_size − 1` **token ids** the hash needs. The third is not a tensor —
//! it lives on the host in [`DecodeSession`], because the hash runs there (see
//! [`crate::ple`]). Forgetting it makes every n-gram at a chunk boundary hash
//! as if the sequence had just started.
//!
//! ## Why decode stops at the QSA budget
//!
//! QSA selection is the identity only while the context fits the block budget
//! (see [`crate::indexer`]). Past 2048 tokens the indexer genuinely selects, and
//! reproducing that at decode needs a per-layer cache of indexer keys kept in
//! *position* order — which the append-at-the-end KV cache deliberately is not
//! (see [`crate::attention::AttnCache`]). [`build_qwen4exp_decode_flow`]
//! therefore *rejects* a capacity beyond the budget rather than quietly running
//! dense attention, which would be a different model from the one the weights
//! were trained for.

use anyhow::{Result, anyhow, bail};
use rlx_core::flow_util::WeightMapSource;
use rlx_core::weight_map::WeightMap;
use rlx_flow::{BuiltModel, CompileProfile, ModelFlow, WeightSource};
use rlx_ir::hir::HirMut;
use rlx_ir::op::Op;
use rlx_ir::{DType, HirGraphExt, HirNodeId, Shape};

use crate::attention::{AttnCache, AttnDims, emit_attention_with_cache_and_bias_opts};
use crate::common::ChunkInputs;
use crate::config::{LayerKind, PleHash, Qwen4ExpConfig};
use crate::flow::{EMBED_KEY, OutputKind, ROPE_COS_INPUT, ROPE_SIN_INPUT};
use crate::gdn::{GdnDims, GdnLazyRing, GdnState, emit_gdn_with_state_lazy_opts};
use crate::hc::{HcDims, emit_hc_combine_with, emit_hc_mix_with, emit_hc_split};
use crate::indexer::QsaDims;
use crate::moe::{MoeDims, emit_moe_with};
use crate::ple::{PleDims, emit_ple_with_state_opts, ple_embed_input};

/// Where the GatedDeltaNet scan state lives between decode steps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScanState {
    /// Threaded through graph I/O. Correct on every backend, and 3.1 MB per
    /// linear layer per token of host traffic.
    Portable,
    /// Kept in a persistent param that `Op::GatedDeltaNet { carry_state }`
    /// updates in place, so it never crosses the host boundary.
    ///
    /// Only valid where that in-place update survives to the next `run()` —
    /// CPU, Metal and wgpu do; **MLX and CoreML do not** (they substitute the
    /// new state into a per-evaluation env), and there the state silently
    /// freezes at zero. The param also starts zeroed at compile time and cannot
    /// be reset without rebuilding, so one compiled graph serves one sequence.
    InPlace,
}

/// Input name for a linear-attention layer's conv or scan state.
pub fn gdn_state_input(layer: usize, which: &str) -> String {
    format!("state.gdn{layer}.{which}")
}
/// Input name for an attention layer's key or value cache.
pub fn attn_cache_input(layer: usize, which: &str) -> String {
    format!("state.attn{layer}.{which}")
}
/// Input name for a PLE layer's convolution history.
pub fn ple_state_input(layer: usize) -> String {
    format!("state.ple{layer}.conv")
}
/// Shared key-validity mask across all attention layers, `[1, cap + chunk]`.
pub const ATTN_MASK_INPUT: &str = "state.attn.mask";
/// `[1, chunk]` — `1.0` real, `0.0` right-padding. See
/// [`crate::common::ChunkInputs`].
pub const PAD_MASK_INPUT: &str = "pad_mask";
/// `[1, 1]` — `real_len - chunk`, so `<= 0`. See
/// [`crate::common::ChunkInputs`].
pub const CONV_SHIFT_INPUT: &str = "conv_shift";
/// `[1]` — last valid token index (`real_len - 1`) when `last_row_logits` is enabled.
pub const LAST_ROW_INPUT: &str = "last_row";
/// `[5]` — lazy GDN ring control: `[replay_start, replay_count, write_start, flush_flag, conv_write]`.
pub const GDN_RING_CTRL_INPUT: &str = "state.gdn.ring_ctrl";
/// Number of slots in the lazy GDN conv ring (`>= max_verify_chunk + conv_hist`).
pub const GDN_CONV_RING_SLOTS: usize = 32;
/// Number of slots in the lazy GDN update-word ring (`>= max_unflushed + max_verify_chunk`).
pub const GDN_SCAN_RING_SLOTS: usize = 48;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DecodeStepOpts {
    pub host_embed: bool,
    pub resident_kv: bool,
    pub resident_conv: bool,
    pub verify_resident: bool,
    pub lazy_gdn_ring: bool,
    pub argmax_logits: bool,
    pub last_row_logits: bool,
    pub tap_layers: Vec<usize>,
}

/// Byte offsets and widths of everything packed into the decode output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodeLayout {
    /// Width of the leading logits / hidden / residual block.
    pub head_width: usize,
    /// Per linear layer, in layer order: `(offset, conv_width, scan_width)`.
    /// `conv_width` is still recorded when `resident_conv` is true, and
    /// `scan_width` is 0 under [`ScanState::InPlace`] or `verify_resident`.
    pub gdn: Vec<(usize, usize, usize)>,
    /// Per attention layer, in layer order: `(offset, kv_width)` — the `k` row
    /// is at `offset`, the `v` row at `offset + kv_width`.
    pub attn: Vec<(usize, usize)>,
    /// Per PLE layer, in `ple_layers` order: `(offset, conv_width)`.
    pub ple: Vec<(usize, usize)>,
    /// True when attention K/V rows are emitted as separate side outputs for
    /// resident GPU handle updates rather than packed into `outputs[0]`.
    pub resident_kv: bool,
    /// True when GDN and PLE convolution states are emitted as separate side
    /// outputs for resident GPU handle updates rather than packed into `outputs[0]`.
    pub resident_conv: bool,
    /// True when chunked speculative verification exports padded conv histories,
    /// per-token GDN scan checkpoints, and KV rows on side outputs for O(1) GPU commit.
    pub verify_resident: bool,
    /// True when linear layers use the lazy GDN update-word ring + conv ring.
    pub lazy_gdn_ring: bool,
    /// True when `OutputKind::Logits` outputs GPU-computed argmax token IDs (`[1, rows]`).
    pub argmax_logits: bool,
    /// 1-based extra output `(k_idx, v_idx)` pairs per attention layer when `resident_kv`.
    pub kv_out_indices: Vec<(usize, usize)>,
    /// 1-based extra output index per GDN layer when `resident_conv`.
    pub gdn_conv_out_indices: Vec<usize>,
    /// 1-based extra output index per GDN layer holding packed `[out, checkpoints]` when `verify_resident`.
    pub gdn_scan_ckpt_out_indices: Vec<usize>,
    /// Leading output elements `[1, chunk, n_v_heads, state_size]` before checkpoints in packed GDN output.
    pub gdn_scan_out_elems: usize,
    /// 1-based extra output index per PLE layer when `resident_conv`.
    pub ple_conv_out_indices: Vec<usize>,
    /// 1-based extra output index of concatenated residual taps `[1, chunk, tap_width]`.
    pub taps_out_index: Option<usize>,
    /// Width (`tap_layers.len() * hidden_size`) of each token's residual tap row.
    pub tap_width: usize,
    /// True when chunked logits projection slices only `LAST_ROW_INPUT`.
    pub last_row_logits: bool,
    /// Total packed width.
    pub total: usize,
}

impl DecodeLayout {
    #[cfg(test)]
    fn build(
        cfg: &Qwen4ExpConfig,
        per_token_head: usize,
        chunk: usize,
        scan_mode: ScanState,
    ) -> Self {
        Self::build_with_opts(
            cfg,
            per_token_head,
            chunk,
            scan_mode,
            false,
            false,
            false,
            false,
            false,
            false,
            &[],
        )
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn build_with(
        cfg: &Qwen4ExpConfig,
        per_token_head: usize,
        chunk: usize,
        scan_mode: ScanState,
        resident_kv: bool,
        resident_conv: bool,
        verify_resident: bool,
        last_row_logits: bool,
        tap_layers: &[usize],
    ) -> Self {
        Self::build_with_opts(
            cfg,
            per_token_head,
            chunk,
            scan_mode,
            resident_kv,
            resident_conv,
            verify_resident,
            false,
            false,
            last_row_logits,
            tap_layers,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build_with_opts(
        cfg: &Qwen4ExpConfig,
        per_token_head: usize,
        chunk: usize,
        scan_mode: ScanState,
        resident_kv: bool,
        resident_conv: bool,
        verify_resident: bool,
        lazy_gdn_ring: bool,
        argmax_logits: bool,
        last_row_logits: bool,
        tap_layers: &[usize],
    ) -> Self {
        let head_width = if last_row_logits && chunk > 1 {
            per_token_head
        } else {
            per_token_head * chunk
        };
        let kv_resident = resident_kv || verify_resident;
        let conv_resident = resident_conv || verify_resident;
        let conv_w = (cfg.ssm_conv_kernel - 1) * cfg.gdn_conv_dim();
        let scan_w = cfg.n_v_heads() * cfg.ssm_state_size * cfg.ssm_state_size;
        // One row per token in the chunk — a chunk of N appends N cache cells.
        let kv_w = cfg.num_key_value_heads * cfg.head_dim * chunk;
        let ple_w = cfg.ple_conv_state_len() * cfg.hc_dim();
        let mut off = head_width;
        let mut next_side_out: usize = 1;
        let (mut gdn, mut attn, mut ple) = (Vec::new(), Vec::new(), Vec::new());
        let (
            mut kv_out_indices,
            mut gdn_conv_out_indices,
            mut gdn_scan_ckpt_out_indices,
            mut ple_conv_out_indices,
        ) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for i in 0..cfg.num_hidden_layers {
            if cfg.ple_layer_index(i).is_some() {
                if conv_resident {
                    ple_conv_out_indices.push(next_side_out);
                    next_side_out += 1;
                    ple.push((0, ple_w));
                } else {
                    ple.push((off, ple_w));
                    off += ple_w;
                }
            }
            match cfg.layer_kind(i) {
                LayerKind::Linear => {
                    let sw = if scan_mode == ScanState::InPlace || verify_resident {
                        0
                    } else {
                        scan_w
                    };
                    if conv_resident && !lazy_gdn_ring {
                        gdn_conv_out_indices.push(next_side_out);
                        next_side_out += 1;
                    }
                    if verify_resident && !lazy_gdn_ring {
                        gdn_scan_ckpt_out_indices.push(next_side_out);
                        next_side_out += 1;
                    }
                    if conv_resident {
                        gdn.push((if sw > 0 { off } else { 0 }, conv_w, sw));
                        off += sw;
                    } else {
                        gdn.push((off, conv_w, sw));
                        off += conv_w + sw;
                    }
                }
                LayerKind::Indexed => {
                    if kv_resident {
                        kv_out_indices.push((next_side_out, next_side_out + 1));
                        next_side_out += 2;
                        attn.push((0, kv_w));
                    } else {
                        attn.push((off, kv_w));
                        off += 2 * kv_w;
                    }
                }
            }
        }
        let tap_width = tap_layers.len() * cfg.hidden_size;
        let taps_out_index = if tap_layers.is_empty() {
            None
        } else {
            let idx = next_side_out;
            Some(idx)
        };
        Self {
            head_width,
            gdn,
            attn,
            ple,
            resident_kv: kv_resident,
            resident_conv: conv_resident,
            verify_resident,
            lazy_gdn_ring,
            argmax_logits,
            kv_out_indices,
            gdn_conv_out_indices,
            gdn_scan_ckpt_out_indices,
            gdn_scan_out_elems: chunk * cfg.n_v_heads() * cfg.ssm_state_size,
            ple_conv_out_indices,
            taps_out_index,
            tap_width,
            last_row_logits,
            total: off,
        }
    }
}

/// Build the single-token decode graph for a cache capacity of `cap` positions.
pub fn build_qwen4exp_decode_flow(
    cfg: &Qwen4ExpConfig,
    weights: &mut WeightMap,
    cap: usize,
    with_lm_head: bool,
) -> Result<(BuiltModel, DecodeLayout)> {
    let out = if with_lm_head {
        OutputKind::Logits
    } else {
        OutputKind::Hidden
    };
    build_qwen4exp_decode_flow_with(
        cfg,
        &mut WeightMapSource(weights),
        cap,
        out,
        ScanState::Portable,
    )
}

/// As [`build_qwen4exp_decode_flow`], over any [`WeightSource`] and choosing
/// where the scan state lives and what the head produces.
pub fn build_qwen4exp_decode_flow_with(
    cfg: &Qwen4ExpConfig,
    weights: &mut dyn WeightSource,
    cap: usize,
    output: OutputKind,
    scan_mode: ScanState,
) -> Result<(BuiltModel, DecodeLayout)> {
    build_qwen4exp_step_flow(cfg, weights, cap, 1, output, scan_mode)
}

/// Build a graph that advances the model by `chunk` tokens against a cache of
/// `cap` already-seen positions.
///
/// `chunk = 1` is decode. `chunk > 1` is **chunked prefill**: a long prompt is
/// consumed `chunk` tokens at a time, which bounds the activation memory (and
/// the `[chunk, cap+chunk]` attention bias) instead of scaling it with the
/// whole prompt. The two are one builder on purpose — every stateful piece has
/// a different spelling from the stateless prefill, and sharing the code means
/// `tests/decode_equivalence.rs` covers both at once.
///
/// A short final chunk is handled by padding on the **right** and binding
/// [`PAD_MASK_INPUT`] / [`CONV_SHIFT_INPUT`]; see [`crate::common::ChunkInputs`]
/// for why only the exported state needs them.
///
/// [`OutputKind::HcResidual`] is what a speculative loop wants: the MTP block
/// reads the trunk's hyper-connection residual, *not* the collapsed hidden
/// state (see [`crate::mtp`]).
pub fn build_qwen4exp_step_flow(
    cfg: &Qwen4ExpConfig,
    weights: &mut dyn WeightSource,
    cap: usize,
    chunk: usize,
    output: OutputKind,
    scan_mode: ScanState,
) -> Result<(BuiltModel, DecodeLayout)> {
    build_qwen4exp_step_flow_with(cfg, weights, cap, chunk, output, scan_mode, false)
}

/// [`build_qwen4exp_step_flow`], optionally taking `inputs_embeds` instead of
/// gathering the embedding table in the graph — the multimodal seam, and the
/// way to decode without a 1.2 GB resident `token_embd`. See
/// [`crate::FlowOptions::host_embed`].
#[allow(clippy::too_many_arguments)]
pub fn build_qwen4exp_step_flow_with(
    cfg: &Qwen4ExpConfig,
    weights: &mut dyn WeightSource,
    cap: usize,
    chunk: usize,
    output: OutputKind,
    scan_mode: ScanState,
    host_embed: bool,
) -> Result<(BuiltModel, DecodeLayout)> {
    build_qwen4exp_step_flow_opts(
        cfg,
        weights,
        cap,
        chunk,
        output,
        scan_mode,
        DecodeStepOpts {
            host_embed,
            resident_kv: false,
            resident_conv: false,
            verify_resident: false,
            lazy_gdn_ring: false,
            argmax_logits: false,
            last_row_logits: false,
            tap_layers: Vec::new(),
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub fn build_qwen4exp_step_flow_opts(
    cfg: &Qwen4ExpConfig,
    weights: &mut dyn WeightSource,
    cap: usize,
    chunk: usize,
    output: OutputKind,
    scan_mode: ScanState,
    opts: DecodeStepOpts,
) -> Result<(BuiltModel, DecodeLayout)> {
    build_qwen4exp_step_flow_with_fused(cfg, weights, cap, chunk, output, scan_mode, opts, false)
}

/// [`build_qwen4exp_step_flow_opts`] with explicit control over Phase-1 native
/// CUDA fused ops (`hc.rs` + `moe.rs`). Keep `false` on non-CUDA devices and
/// when `RLX_QWEN4_FUSED_OPS=0`.
#[allow(clippy::too_many_arguments)]
pub fn build_qwen4exp_step_flow_with_fused(
    cfg: &Qwen4ExpConfig,
    weights: &mut dyn WeightSource,
    cap: usize,
    chunk: usize,
    output: OutputKind,
    scan_mode: ScanState,
    opts: DecodeStepOpts,
    fused_gpu_ops: bool,
) -> Result<(BuiltModel, DecodeLayout)> {
    build_qwen4exp_step_flow_with_rocm_fused(
        cfg,
        weights,
        cap,
        chunk,
        output,
        scan_mode,
        opts,
        fused_gpu_ops,
        false,
    )
}

/// [`build_qwen4exp_step_flow_with_fused`] with explicit control over Wave 2B
/// ROCm-only fused ops (`carried_conv1d`, `gdn_prep`, `gdn_gated_rms_norm`,
/// `per_head_rms_rope`). Keep `rocm_fused_ops = false` on non-ROCm devices.
#[allow(clippy::too_many_arguments)]
pub fn build_qwen4exp_step_flow_with_rocm_fused(
    cfg: &Qwen4ExpConfig,
    weights: &mut dyn WeightSource,
    cap: usize,
    chunk: usize,
    output: OutputKind,
    scan_mode: ScanState,
    opts: DecodeStepOpts,
    fused_gpu_ops: bool,
    rocm_fused_ops: bool,
) -> Result<(BuiltModel, DecodeLayout)> {
    let host_embed = opts.host_embed;
    let verify_resident = opts.verify_resident;
    let lazy_gdn_ring = opts.lazy_gdn_ring;
    let argmax_logits = opts.argmax_logits && matches!(output, OutputKind::Logits);
    let resident_kv = (opts.resident_kv && chunk == 1) || verify_resident;
    let resident_conv = (opts.resident_conv && chunk == 1) || verify_resident;
    let last_row_logits = opts.last_row_logits && chunk > 1 && matches!(output, OutputKind::Logits);
    let tap_layers = opts.tap_layers.clone();
    cfg.validate()?;
    if verify_resident && scan_mode != ScanState::Portable {
        bail!("qwen4exp: verify_resident requires ScanState::Portable input handles");
    }
    if lazy_gdn_ring && (!verify_resident || !rocm_fused_ops) {
        bail!("qwen4exp: lazy_gdn_ring requires verify_resident and rocm_fused_ops");
    }
    for &tl in &tap_layers {
        if tl > cfg.num_hidden_layers
            || (tl == cfg.num_hidden_layers && matches!(output, OutputKind::HcResidual))
        {
            bail!(
                "qwen4exp: tap_layer {tl} out of range for {} layers (output={output:?})",
                cfg.num_hidden_layers
            );
        }
    }
    if chunk == 0 {
        bail!("qwen4exp: chunk must be >= 1");
    }
    if cfg.with_mtp {
        bail!(
            "qwen4exp: the MTP block is built by `mtp::build_qwen4exp_mtp_flow`, \
             not by the trunk decode flow"
        );
    }
    // See the module docs: past the budget the QSA indexer genuinely selects,
    // and running dense attention instead would be a different model.
    if !cfg.qsa_is_dense(cap + chunk) {
        bail!(
            "qwen4exp: capacity {cap} (+{chunk} for this chunk) exceeds \
             indexer_budget = {}, where the QSA indexer stops being the \
             identity. Decoding past that needs a position-ordered indexer key \
             cache, which is not emitted yet — running dense attention here \
             would silently be a different model.",
            cfg.indexer_budget
        );
    }
    let f = DType::F32;
    let hidden = cfg.hidden_size;
    let rope_width = crate::rope::table_width(cfg);
    let per_token_head = match output {
        OutputKind::Logits => {
            if argmax_logits {
                1
            } else {
                cfg.vocab_size
            }
        }
        OutputKind::Hidden => hidden,
        OutputKind::HcResidual => cfg.hc_dim(),
    };
    let layout = DecodeLayout::build_with_opts(
        cfg,
        per_token_head,
        chunk,
        scan_mode,
        resident_kv,
        resident_conv,
        verify_resident,
        lazy_gdn_ring,
        argmax_logits,
        last_row_logits,
        &tap_layers,
    );

    let hc = HcDims::from_config(cfg, chunk);
    let gdn = GdnDims::from_config(cfg, chunk);
    let attn = AttnDims::from_config(cfg, chunk);
    // Passed so the layer can assert the selection really is the identity here;
    // `emit_attention_with_cache` refuses a cache otherwise.
    // The indexer sees the whole cache plus this step, not just the step.
    let qsa = QsaDims::from_config(cfg, cap + chunk);
    let moe = MoeDims::from_config(cfg, chunk);
    let ple = PleDims::from_config(cfg, chunk);

    let conv_w = (cfg.ssm_conv_kernel - 1) * cfg.gdn_conv_dim();
    let scan_w = cfg.n_v_heads() * cfg.ssm_state_size * cfg.ssm_state_size;
    let kv_row = cfg.num_key_value_heads * cfg.head_dim;
    let kv_w = kv_row * chunk;
    let ple_w = cfg.ple_conv_state_len() * cfg.hc_dim();

    let mut flow = ModelFlow::new("qwen4exp_step")
        .with_profile(CompileProfile::llama32_prefill())
        .input("input_ids", Shape::new(&[1, chunk], f))
        // A continued run's positions are never `0..seq`, so the M-RoPE tables
        // are always inputs here.
        .input(ROPE_COS_INPUT, Shape::new(&[chunk, rope_width], f))
        .input(ROPE_SIN_INPUT, Shape::new(&[chunk, rope_width], f))
        .input(PAD_MASK_INPUT, Shape::new(&[1, chunk], f))
        .input(CONV_SHIFT_INPUT, Shape::new(&[1, 1], f));
    if last_row_logits {
        flow = flow.input(LAST_ROW_INPUT, Shape::new(&[1], f));
    }
    if lazy_gdn_ring {
        flow = flow.input(GDN_RING_CTRL_INPUT, Shape::new(&[5], f));
    }
    for idx in 0..cfg.ple_layers.len() {
        flow = flow.input(
            ple_embed_input(idx),
            Shape::new(&[chunk, cfg.ple_embed_dim()], f),
        );
    }
    let gdn_ring_stride = 2 * cfg.n_v_heads() * cfg.ssm_state_size + cfg.n_v_heads();
    for i in 0..cfg.num_hidden_layers {
        if cfg.ple_layer_index(i).is_some() {
            flow = flow.input(
                ple_state_input(i),
                Shape::new(&[1, cfg.ple_conv_state_len(), cfg.hc_dim()], f),
            );
        }
        match cfg.layer_kind(i) {
            LayerKind::Linear => {
                if lazy_gdn_ring {
                    flow = flow.input(
                        gdn_state_input(i, "conv"),
                        Shape::new(&[1, GDN_CONV_RING_SLOTS, cfg.gdn_conv_dim()], f),
                    );
                    flow = flow.input(
                        gdn_state_input(i, "ring"),
                        Shape::new(&[GDN_SCAN_RING_SLOTS, gdn_ring_stride], f),
                    );
                } else {
                    flow = flow.input(
                        gdn_state_input(i, "conv"),
                        Shape::new(&[1, cfg.ssm_conv_kernel - 1, cfg.gdn_conv_dim()], f),
                    );
                }
                if scan_mode == ScanState::Portable {
                    flow = flow.input(
                        gdn_state_input(i, "scan"),
                        Shape::new(
                            &[1, cfg.n_v_heads(), cfg.ssm_state_size, cfg.ssm_state_size],
                            f,
                        ),
                    );
                }
            }
            LayerKind::Indexed => {
                for which in ["k", "v"] {
                    flow = flow.input(attn_cache_input(i, which), Shape::new(&[1, cap, kv_row], f));
                }
            }
        }
    }
    flow = flow.input(ATTN_MASK_INPUT, Shape::new(&[1, cap + chunk], f));
    flow = if host_embed {
        flow.embed_host(EMBED_KEY, hidden)
    } else {
        flow.embed(EMBED_KEY)
    };

    // One plugin builds the whole stack: the per-layer state outputs have to be
    // collected in one place to be packed into a single graph output.
    let num_hidden_layers = cfg.num_hidden_layers;
    let kinds: Vec<LayerKind> = (0..cfg.num_hidden_layers)
        .map(|i| cfg.layer_kind(i))
        .collect();
    let ple_idx: Vec<Option<usize>> = (0..cfg.num_hidden_layers)
        .map(|i| cfg.ple_layer_index(i))
        .collect();
    let total = layout.total;
    let head_width = layout.head_width;
    let hc_dim = cfg.hc_dim();
    let (nv, st) = (cfg.n_v_heads(), cfg.ssm_state_size);

    let kv_side_out: std::sync::Arc<std::sync::Mutex<Vec<HirNodeId>>> =
        std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let kv_side_sink = std::sync::Arc::clone(&kv_side_out);

    flow = flow.plugin_named("decode", move |emit, prev| {
        let embed = prev
            .ok_or_else(|| anyhow!("decode flow needs the embedding output"))?
            .hir_id();
        let mut packed: Vec<HirNodeId> = Vec::new();
        let mask = emit.flow_input(ATTN_MASK_INPUT)?.hir_id();
        let cos = emit.flow_input(ROPE_COS_INPUT)?.hir_id();
        let sin = emit.flow_input(ROPE_SIN_INPUT)?.hir_id();
        let chunk_in = ChunkInputs {
            pad_mask: Some(emit.flow_input(PAD_MASK_INPUT)?.hir_id()),
            conv_shift: Some(emit.flow_input(CONV_SHIFT_INPUT)?.hir_id()),
        };
        let gdn_ring_ctrl = if lazy_gdn_ring {
            Some(emit.flow_input(GDN_RING_CTRL_INPUT)?.hir_id())
        } else {
            None
        };

        let shared_cached_bias =
            if chunk > 1 && kinds.iter().any(|k| matches!(k, LayerKind::Indexed)) {
                Some(crate::attention::build_cached_chunk_bias(
                    emit,
                    mask,
                    cap,
                    chunk,
                    attn.n_heads,
                ))
            } else {
                None
            };

        // Hyper-connections carry no state across tokens, only across depth, so
        // the split is exactly prefill's.
        let mut x = emit_hc_split(emit, embed, hc);
        let mut captured_taps: Vec<Option<HirNodeId>> = vec![None; tap_layers.len()];

        for (i, kind) in kinds.iter().enumerate() {
            let prefix = format!("blk.{i}");

            if let Some(pi) = ple_idx[i] {
                let emb = emit.flow_input(&ple_embed_input(pi))?.hir_id();
                let st_in = emit.flow_input(&ple_state_input(i))?.hir_id();
                let (out, next) = emit_ple_with_state_opts(
                    emit,
                    &prefix,
                    x,
                    emb,
                    ple,
                    Some(st_in),
                    chunk_in,
                    !verify_resident,
                    verify_resident,
                    rocm_fused_ops,
                )?;
                x = out;
                let st_out = next.expect("a PLE state in gives a state out");
                if verify_resident {
                    kv_side_sink.lock().unwrap().push(st_out.padded);
                } else if resident_conv {
                    kv_side_sink.lock().unwrap().push(st_out.next);
                } else {
                    let mut gb = HirMut::new(emit.hir());
                    packed.push(gb.reshape_(st_out.next, vec![1, ple_w as i64]));
                }
            }

            // ── token mixer ──
            let gates = emit_hc_mix_with(
                emit,
                &format!("{prefix}.hc_attn"),
                x,
                hc,
                true,
                fused_gpu_ops,
            )?;
            for (ti, &tl) in tap_layers.iter().enumerate() {
                if tl == i {
                    captured_taps[ti] = Some(gates.mixed);
                }
            }
            let branch = match kind {
                LayerKind::Linear => {
                    let state = GdnState {
                        conv: emit.flow_input(&gdn_state_input(i, "conv"))?.hir_id(),
                        scan: match scan_mode {
                            ScanState::Portable => {
                                emit.flow_input(&gdn_state_input(i, "scan"))?.hir_id()
                            }
                            ScanState::InPlace => emit.synth_param(
                                &gdn_state_input(i, "scan"),
                                vec![0.0; scan_w],
                                Shape::new(&[1, nv, st, st], f),
                            ),
                        },
                    };
                    let lazy_ring = if let Some(ctrl) = gdn_ring_ctrl {
                        Some(GdnLazyRing {
                            ring: emit.flow_input(&gdn_state_input(i, "ring"))?.hir_id(),
                            ctrl,
                            conv_slots: GDN_CONV_RING_SLOTS,
                            gdn_slots: GDN_SCAN_RING_SLOTS,
                        })
                    } else {
                        None
                    };
                    let (out, next) = emit_gdn_with_state_lazy_opts(
                        emit,
                        &prefix,
                        gates.mixed,
                        gdn,
                        Some(state),
                        chunk_in,
                        verify_resident && !lazy_gdn_ring,
                        rocm_fused_ops,
                        lazy_ring,
                    )?;
                    let next = next.expect("a GDN state in gives a state out");
                    let mut gb = HirMut::new(emit.hir());
                    if lazy_gdn_ring {
                        // In lazy-ring mode, conv and GDN state live in persistent ring handles.
                    } else if verify_resident {
                        let padded_conv = next
                            .padded_conv
                            .expect("verify_resident exports padded_conv");
                        let mut sink = kv_side_sink.lock().unwrap();
                        sink.push(padded_conv);
                        sink.push(
                            next.scan_ckpt_packed
                                .expect("verify_resident exports scan_ckpt_packed"),
                        );
                    } else {
                        if resident_conv {
                            kv_side_sink.lock().unwrap().push(next.conv);
                        } else {
                            packed.push(gb.reshape_(next.conv, vec![1, conv_w as i64]));
                        }
                        if scan_mode == ScanState::Portable {
                            packed.push(gb.reshape_(next.scan, vec![1, scan_w as i64]));
                        }
                    }
                    out
                }
                LayerKind::Indexed => {
                    let cache = AttnCache {
                        k: emit.flow_input(&attn_cache_input(i, "k"))?.hir_id(),
                        v: emit.flow_input(&attn_cache_input(i, "v"))?.hir_id(),
                        mask,
                        cap,
                    };
                    let (out, rows) = emit_attention_with_cache_and_bias_opts(
                        emit,
                        &prefix,
                        gates.mixed,
                        cos,
                        sin,
                        attn,
                        Some(qsa),
                        Some(cache),
                        shared_cached_bias,
                        rocm_fused_ops,
                    )?;
                    let rows = rows.expect("a cache in gives cache rows out");
                    let mut gb = HirMut::new(emit.hir());
                    let k_node = gb.reshape_(rows.k, vec![1, kv_w as i64]);
                    let v_node = gb.reshape_(rows.v, vec![1, kv_w as i64]);
                    if resident_kv {
                        let mut sink = kv_side_sink.lock().unwrap();
                        sink.push(k_node);
                        sink.push(v_node);
                    } else {
                        packed.push(k_node);
                        packed.push(v_node);
                    }
                    out
                }
            };
            let x_mid = emit_hc_combine_with(emit, branch, x, gates, hc, fused_gpu_ops);

            // ── MoE ──
            let gates = emit_hc_mix_with(
                emit,
                &format!("{prefix}.hc_ffn"),
                x_mid,
                hc,
                true,
                fused_gpu_ops,
            )?;
            let branch = emit_moe_with(emit, &prefix, gates.mixed, moe, fused_gpu_ops)?;
            x = emit_hc_combine_with(emit, branch, x_mid, gates, hc, fused_gpu_ops);
        }

        // The final mixer collapses the streams AND is the output norm.
        let head = match output {
            OutputKind::HcResidual => {
                let mut gb = HirMut::new(emit.hir());
                gb.reshape_(x, vec![1, (chunk * hc_dim) as i64])
            }
            OutputKind::Hidden => {
                let gates = emit_hc_mix_with(emit, "output_hc", x, hc, false, fused_gpu_ops)?;
                for (ti, &tl) in tap_layers.iter().enumerate() {
                    if tl == num_hidden_layers {
                        captured_taps[ti] = Some(gates.mixed);
                    }
                }
                let mut gb = HirMut::new(emit.hir());
                gb.reshape_(gates.mixed, vec![1, (chunk * hidden) as i64])
            }
            OutputKind::Logits => {
                let gates = emit_hc_mix_with(emit, "output_hc", x, hc, false, fused_gpu_ops)?;
                for (ti, &tl) in tap_layers.iter().enumerate() {
                    if tl == num_hidden_layers {
                        captured_taps[ti] = Some(gates.mixed);
                    }
                }
                let x2d = {
                    let mut gb = HirMut::new(emit.hir());
                    gb.reshape_(gates.mixed, vec![chunk as i64, hidden as i64])
                };
                let proj_in = if last_row_logits {
                    let idx = emit.flow_input(LAST_ROW_INPUT)?.hir_id();
                    let mut gb = HirMut::new(emit.hir());
                    gb.gather_(x2d, idx, 0)
                } else {
                    x2d
                };
                let y = crate::common::linear(emit, "output.weight", proj_in)?;
                let mut gb = HirMut::new(emit.hir());
                let out_head = if argmax_logits {
                    let rows = if last_row_logits { 1 } else { chunk };
                    gb.add_node(
                        Op::Sample {
                            top_k: 0,
                            top_p: 1.0,
                            temperature: 1.0,
                            seed: 0,
                        },
                        vec![y],
                        Shape::new(&[rows], f),
                    )
                } else {
                    y
                };
                gb.reshape_(out_head, vec![1, head_width as i64])
            }
        };

        if !tap_layers.is_empty() {
            let nodes: Vec<HirNodeId> = captured_taps
                .into_iter()
                .map(|n| n.expect("validated tap layer"))
                .collect();
            let mut gb = HirMut::new(emit.hir());
            let taps = if nodes.len() == 1 {
                nodes[0]
            } else {
                gb.concat_(nodes, 2)
            };
            kv_side_sink.lock().unwrap().push(taps);
        }

        let mut gb = HirMut::new(emit.hir());
        let mut all = vec![head];
        all.extend(packed);
        let out = gb.concat_(all, 1);
        Ok(Some(emit.wrap(out, Shape::new(&[1, total], f))))
    });

    let built = flow.output("packed").build_with(weights, None)?;
    let extra = kv_side_out.lock().unwrap().split_off(0);
    let built = if extra.is_empty() {
        built
    } else {
        built.with_extra_hir_outputs(extra)
    };
    Ok((built, layout))
}

/// Host-side decode state: what gets fed in and read back each step.
/// Saved host-side recurrent and KV cache state of a [`DecodeSession`], used to
/// rewind rejected speculative tokens back to a verified prefix position.
#[derive(Clone)]
pub struct DecodeSnapshot {
    pos: usize,
    gdn: Vec<(Vec<f32>, Vec<f32>)>,
    attn: Vec<(Vec<f32>, Vec<f32>)>,
    ple: Vec<Vec<f32>>,
    mask_prefix: Vec<f32>,
    history: Vec<u32>,
}

/// Host-side recurrent and cache state across one decoding session.
#[derive(Clone)]
pub struct DecodeSession {
    pub layout: DecodeLayout,
    cap: usize,
    chunk: usize,
    pos: usize,
    /// `[1, chunk]` validity row and the `[1, 1]` conv shift for this step.
    pad: Vec<f32>,
    shift: [f32; 1],
    /// `(conv, scan)` per linear layer.
    gdn: Vec<(Vec<f32>, Vec<f32>)>,
    /// `(k, v)` per attention layer, each `[cap * kv_width]`.
    attn: Vec<(Vec<f32>, Vec<f32>)>,
    /// Convolution history per PLE layer.
    ple: Vec<Vec<f32>>,
    mask: Vec<f32>,
    /// The trailing `ngram_size - 1` token ids, oldest first — the third cache
    /// row a PLE layer needs, and the only one that is not a tensor.
    history: Vec<u32>,
    ngram_context: usize,
}

impl DecodeSession {
    /// A single-token decode session.
    pub fn new(cfg: &Qwen4ExpConfig, layout: DecodeLayout, cap: usize) -> Self {
        Self::with_chunk(cfg, layout, cap, 1)
    }

    /// A session for a graph built with [`build_qwen4exp_step_flow`]'s `chunk`.
    pub fn with_chunk(
        cfg: &Qwen4ExpConfig,
        layout: DecodeLayout,
        cap: usize,
        chunk: usize,
    ) -> Self {
        let conv_w = (cfg.ssm_conv_kernel - 1) * cfg.gdn_conv_dim();
        // Zero-width when the graph keeps the scan state in a param; preserve a
        // host mirror buffer under `verify_resident` so post-prefill state can
        // be uploaded into the resident GPU handle.
        let scan_w = if layout.verify_resident {
            cfg.n_v_heads() * cfg.ssm_state_size * cfg.ssm_state_size
        } else {
            layout.gdn.first().map(|&(_, _, s)| s).unwrap_or(0)
        };
        let kv_row = cfg.num_key_value_heads * cfg.head_dim;
        let ple_w = cfg.ple_conv_state_len() * cfg.hc_dim();
        let mut mask = vec![0f32; cap + chunk];
        // This step's own tokens are always live; causality among them is the
        // graph's `[chunk, cap+chunk]` bias, not this row.
        for m in mask[cap..].iter_mut() {
            *m = 1.0;
        }
        Self {
            cap,
            chunk,
            pos: 0,
            pad: vec![1.0; chunk],
            shift: [0.0],
            gdn: (0..layout.gdn.len())
                .map(|_| (vec![0f32; conv_w], vec![0f32; scan_w]))
                .collect(),
            attn: (0..layout.attn.len())
                .map(|_| (vec![0f32; cap * kv_row], vec![0f32; cap * kv_row]))
                .collect(),
            ple: (0..layout.ple.len()).map(|_| vec![0f32; ple_w]).collect(),
            mask,
            history: Vec::new(),
            ngram_context: cfg.ple_ngram_size.saturating_sub(1),
            layout,
        }
    }

    /// Bytes of state moved in+out per token — the portability tax of threading
    /// state through I/O instead of mutating it in place.
    pub fn state_bytes(&self) -> usize {
        if self.layout.verify_resident {
            return self.mask.len() * 4;
        }
        let gdn: usize = self
            .gdn
            .iter()
            .map(|(c, s)| {
                let c_len = if self.layout.resident_conv {
                    0
                } else {
                    c.len()
                };
                c_len + s.len()
            })
            .sum();
        let attn: usize = if self.layout.resident_kv {
            0
        } else {
            self.attn.iter().map(|(k, v)| k.len() + v.len()).sum()
        };
        let ple: usize = if self.layout.resident_conv {
            0
        } else {
            self.ple.iter().map(|v| v.len()).sum()
        };
        (gdn + attn + ple + self.mask.len()) * 4
    }

    /// Tokens this session's graph advances per `run()`.
    pub fn chunk(&self) -> usize {
        self.chunk
    }

    /// Re-point this session at a graph with a different `chunk`, keeping the
    /// state it has accumulated.
    ///
    /// This is what lets one session serve a chunked prefill and then a
    /// one-token-at-a-time decode: the recurrent state (GatedDeltaNet conv and
    /// scan, the attention cache, the PLE convolution window, the n-gram token
    /// history) does not depend on how many positions a step advances. What
    /// does is the *packed output layout* and the two chunk-shaped inputs, so
    /// only those are rebuilt. Pass the [`DecodeLayout`] that
    /// [`build_qwen4exp_step_flow`] returned for `chunk`.
    pub fn set_chunk(&mut self, layout: DecodeLayout, chunk: usize) -> Result<()> {
        if chunk == 0 {
            bail!("qwen4exp: chunk must be >= 1");
        }
        // A mismatched layout would parse the next `commit` at the wrong
        // offsets and quietly corrupt the cache, so check it against `chunk`
        // rather than trusting the pairing.
        if let Some(&(_, kv_w)) = layout.attn.first()
            && !kv_w.is_multiple_of(chunk)
        {
            bail!(
                "qwen4exp: a layout whose kv width is {kv_w} does not belong to \
                 a chunk of {chunk}"
            );
        }
        if !layout.last_row_logits && !layout.head_width.is_multiple_of(chunk) {
            bail!(
                "qwen4exp: a layout whose head width is {} does not belong to a \
                 chunk of {chunk}",
                layout.head_width
            );
        }
        let mut mask = vec![0f32; self.cap + chunk];
        mask[..self.cap].copy_from_slice(&self.mask[..self.cap]);
        for m in mask[self.cap..].iter_mut() {
            *m = 1.0;
        }
        self.mask = mask;
        self.pad = vec![1.0; chunk];
        self.shift = [0.0];
        self.chunk = chunk;
        for ((_, s), &(_, _, scan_w)) in self.gdn.iter_mut().zip(&layout.gdn) {
            if scan_w == 0 {
                if !layout.verify_resident {
                    s.clear();
                    s.shrink_to_fit();
                }
            } else if s.len() != scan_w {
                s.clear();
                s.resize(scan_w, 0.0);
            }
        }
        self.layout = layout;
        Ok(())
    }

    /// Declare how many of the next step's `chunk` tokens are real.
    ///
    /// Only a short final chunk needs this. It drives
    /// [`PAD_MASK_INPUT`] and [`CONV_SHIFT_INPUT`], which exist solely to keep
    /// the exported state from advancing over padding — see
    /// [`crate::common::ChunkInputs`].
    pub fn set_real_len(&mut self, real: usize) -> Result<()> {
        if real == 0 || real > self.chunk {
            bail!(
                "qwen4exp: real_len {real} must be in 1..={} for this graph",
                self.chunk
            );
        }
        for (i, p) in self.pad.iter_mut().enumerate() {
            *p = if i < real { 1.0 } else { 0.0 };
        }
        self.shift[0] = real as f32 - self.chunk as f32;
        // A padded key must not be attended by a later chunk either.
        for (i, m) in self.mask[self.cap..].iter_mut().enumerate() {
            *m = if i < real { 1.0 } else { 0.0 };
        }
        Ok(())
    }

    /// How many real tokens the next step will consume.
    pub fn real_len(&self) -> usize {
        self.pad.iter().filter(|p| **p > 0.5).count()
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    /// The trailing token window the PLE hash needs, oldest first.
    ///
    /// Pass this to [`crate::ple::ngram_rows_with_history`] (or
    /// [`Self::ple_embeddings`]) when hashing the next token: without it, every
    /// decoded token hashes as if it began a fresh sequence.
    pub fn ngram_history(&self) -> &[u32] {
        &self.history
    }

    /// Gather the `ple_embeddings.{i}` input for `token` at this position.
    ///
    /// Uses [`Self::ngram_history`], so stepping a decode reproduces the row
    /// indices a single-shot prefill of the same tokens would compute.
    pub fn ple_embeddings(
        &self,
        cfg: &Qwen4ExpConfig,
        ple_layer_index: usize,
        token: u32,
        table: &mut dyn crate::ple::PleRowSource,
    ) -> Result<Vec<f32>> {
        let hash = PleHash::derive(cfg, ple_layer_index);
        crate::ple::ngram_embeddings(&hash, &[token], &self.history, cfg.ple_head_dim, |r| {
            table.row(r)
        })
    }

    /// Record the token being decoded, so the next step's hash sees it.
    ///
    /// Call this once per step, before or after `run()` but exactly once; the
    /// embeddings for *this* step must be gathered with the history as it was
    /// **before** the call.
    pub fn push_token(&mut self, token: u32) {
        if self.ngram_context == 0 {
            return;
        }
        self.history.push(token);
        let excess = self.history.len().saturating_sub(self.ngram_context);
        if excess > 0 {
            self.history.drain(..excess);
        }
    }

    /// Named input bindings for the next `run()`.
    pub fn inputs<'a>(
        &'a self,
        cfg: &Qwen4ExpConfig,
        names: &'a DecodeNames,
    ) -> Vec<(&'a str, &'a [f32])> {
        self.inputs_for(cfg, names, true)
    }

    pub fn inputs_for<'a>(
        &'a self,
        cfg: &Qwen4ExpConfig,
        names: &'a DecodeNames,
        include_kv: bool,
    ) -> Vec<(&'a str, &'a [f32])> {
        self.inputs_for_resident(cfg, names, include_kv, true)
    }

    pub fn inputs_for_resident<'a>(
        &'a self,
        cfg: &Qwen4ExpConfig,
        names: &'a DecodeNames,
        include_kv: bool,
        include_conv: bool,
    ) -> Vec<(&'a str, &'a [f32])> {
        let mut v: Vec<(&str, &[f32])> = Vec::new();
        let (mut gi, mut ai, mut pi) = (0usize, 0usize, 0usize);
        for i in 0..cfg.num_hidden_layers {
            if cfg.ple_layer_index(i).is_some() {
                if include_conv {
                    v.push((names.ple[pi].as_str(), self.ple[pi].as_slice()));
                }
                pi += 1;
            }
            match cfg.layer_kind(i) {
                LayerKind::Linear => {
                    let (c, s) = &self.gdn[gi];
                    if include_conv {
                        v.push((names.gdn[gi][0].as_str(), c.as_slice()));
                    }
                    if !s.is_empty() && (include_conv || !self.layout.verify_resident) {
                        v.push((names.gdn[gi][1].as_str(), s.as_slice()));
                    }
                    gi += 1;
                }
                LayerKind::Indexed => {
                    if include_kv {
                        let (k, val) = &self.attn[ai];
                        v.push((names.attn[ai][0].as_str(), k.as_slice()));
                        v.push((names.attn[ai][1].as_str(), val.as_slice()));
                    }
                    ai += 1;
                }
            }
        }
        v.push((ATTN_MASK_INPUT, self.mask.as_slice()));
        v.push((PAD_MASK_INPUT, self.pad.as_slice()));
        v.push((CONV_SHIFT_INPUT, self.shift.as_slice()));
        v
    }

    pub fn attn_cache(&self, layer_idx: usize) -> (&[f32], &[f32]) {
        let (k, v) = &self.attn[layer_idx];
        (k.as_slice(), v.as_slice())
    }

    /// Host-tracked GatedDeltaNet convolution window for linear layer `layer_idx`.
    pub fn gdn_conv(&self, layer_idx: usize) -> &[f32] {
        self.gdn[layer_idx].0.as_slice()
    }

    /// Host-tracked PLE convolution window for PLE layer `layer_idx`.
    pub fn ple_conv(&self, layer_idx: usize) -> &[f32] {
        self.ple[layer_idx].as_slice()
    }

    /// Host-tracked GatedDeltaNet scan state for linear layer `layer_idx`
    /// (empty under [`ScanState::InPlace`]).
    pub fn gdn_scan(&self, layer_idx: usize) -> &[f32] {
        self.gdn[layer_idx].1.as_slice()
    }

    /// Consume a step's packed output: store the new states and return the
    /// leading logits / hidden / residual slice.
    pub fn commit<'a>(&mut self, packed: &'a [f32]) -> Result<&'a [f32]> {
        if packed.len() < self.layout.total {
            bail!(
                "decode output is {} wide, expected at least {}",
                packed.len(),
                self.layout.total
            );
        }
        let real = self.real_len();
        if self.pos + real > self.cap {
            bail!(
                "decode ran past the compiled cache capacity of {} positions \
                 ({} stored + {real} new)",
                self.cap,
                self.pos
            );
        }
        for (li, &(off, conv_w, scan_w)) in self.layout.gdn.iter().enumerate() {
            let (c, s) = &mut self.gdn[li];
            if !self.layout.resident_conv {
                c.copy_from_slice(&packed[off..off + conv_w]);
                if scan_w > 0 {
                    s.copy_from_slice(&packed[off + conv_w..off + conv_w + scan_w]);
                }
            } else if scan_w > 0 {
                s.copy_from_slice(&packed[off..off + scan_w]);
            }
        }
        if !self.layout.resident_conv {
            for (li, &(off, w)) in self.layout.ple.iter().enumerate() {
                self.ple[li].copy_from_slice(&packed[off..off + w]);
            }
        }
        // The cache rows for this step's tokens go to slots `pos..pos+real`,
        // and the mask turns them on. Storing at `pos` rather than appending at
        // the end is what keeps the cache in position order for a future
        // indexer, even though attention itself does not need it to be.
        if !self.layout.resident_kv {
            for (li, &(off, w)) in self.layout.attn.iter().enumerate() {
                let row = w / self.chunk;
                let (k, v) = &mut self.attn[li];
                let dst = self.pos * row;
                k[dst..dst + real * row].copy_from_slice(&packed[off..off + real * row]);
                v[dst..dst + real * row].copy_from_slice(&packed[off + w..off + w + real * row]);
            }
        }
        for t in 0..real {
            self.mask[self.pos + t] = 1.0;
        }
        self.pos += real;
        Ok(&packed[..self.layout.head_width])
    }

    /// Advance host-side position, mask, and n-gram history after
    /// `committed_tokens` have been committed on-device under `verify_resident`.
    pub fn advance_resident(&mut self, committed_tokens: &[u32]) -> Result<()> {
        let n = committed_tokens.len();
        if self.pos + n > self.cap {
            bail!(
                "qwen4exp: advance_resident({n}) at pos {} exceeds capacity {}",
                self.pos,
                self.cap
            );
        }
        for (i, &tok) in committed_tokens.iter().enumerate() {
            self.mask[self.pos + i] = 1.0;
            self.push_token(tok);
        }
        self.pos += n;
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn attn_cache_mut(&mut self, layer_idx: usize) -> (&mut [f32], &mut [f32]) {
        let (k, v) = &mut self.attn[layer_idx];
        (k.as_mut_slice(), v.as_mut_slice())
    }

    #[cfg(test)]
    pub(crate) fn gdn_conv_mut(&mut self, layer_idx: usize) -> &mut [f32] {
        self.gdn[layer_idx].0.as_mut_slice()
    }

    #[cfg(test)]
    pub(crate) fn gdn_scan_mut(&mut self, layer_idx: usize) -> &mut [f32] {
        self.gdn[layer_idx].1.as_mut_slice()
    }

    #[cfg(test)]
    pub(crate) fn ple_conv_mut(&mut self, layer_idx: usize) -> &mut [f32] {
        self.ple[layer_idx].as_mut_slice()
    }

    /// Capture the session's mutable state (`pos`, GDN conv+scan, attention KV,
    /// PLE conv, mask, n-gram history) for speculative-decode rollback.
    ///
    /// Refuses [`ScanState::InPlace`] where the GDN scan state lives in an
    /// opaque device param that the host session does not mirror.
    pub fn snapshot(&self) -> Result<DecodeSnapshot> {
        if self.gdn.iter().any(|(_, s)| s.is_empty()) {
            bail!(
                "qwen4exp: DecodeSession::snapshot requires ScanState::Portable \
                 (cannot snapshot on-device scan state)"
            );
        }
        if self.layout.resident_kv {
            bail!(
                "qwen4exp: DecodeSession::snapshot requires host-tracked KV \
                 (resident GPU KV handles cannot be rewound via DecodeSession alone)"
            );
        }
        if self.layout.resident_conv {
            bail!(
                "qwen4exp: DecodeSession::snapshot requires host-tracked conv \
                 (resident GPU conv handles cannot be rewound via DecodeSession alone)"
            );
        }
        Ok(DecodeSnapshot {
            pos: self.pos,
            gdn: self.gdn.clone(),
            attn: self.attn.clone(),
            ple: self.ple.clone(),
            mask_prefix: self.mask[..self.cap].to_vec(),
            history: self.history.clone(),
        })
    }

    /// Rewind this session to `snap`, restoring `pos`, recurrent states, KV
    /// cache, validity mask and n-gram history without reallocating buffers.
    pub fn rollback(&mut self, snap: &DecodeSnapshot) {
        self.pos = snap.pos;
        for (dst, src) in self.gdn.iter_mut().zip(&snap.gdn) {
            dst.0.clone_from(&src.0);
            dst.1.clone_from(&src.1);
        }
        for (dst, src) in self.attn.iter_mut().zip(&snap.attn) {
            dst.0.clone_from(&src.0);
            dst.1.clone_from(&src.1);
        }
        for (dst, src) in self.ple.iter_mut().zip(&snap.ple) {
            dst.clone_from(src);
        }
        self.mask[..self.cap].copy_from_slice(&snap.mask_prefix);
        for m in self.mask[self.cap..].iter_mut() {
            *m = 1.0;
        }
        self.pad.fill(1.0);
        self.shift = [0.0];
        self.history.clone_from(&snap.history);
    }

    /// Restore host-tracked KV slices, recurrent GDN/PLE states, mask, and
    /// n-gram history from validated snapshot parts. Returns `false` (without
    /// mutating `self`) if any shape or layer count does not match.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn restore_from_parts(
        &mut self,
        pos: usize,
        kv_w: usize,
        layers_k: &[Vec<f32>],
        layers_v: &[Vec<f32>],
        gdn_conv: &[&[f32]],
        gdn_scan: &[&[f32]],
        ple_conv: &[&[f32]],
        history: &[u32],
    ) -> bool {
        if pos > self.cap
            || layers_k.len() != self.attn.len()
            || layers_v.len() != self.attn.len()
            || gdn_conv.len() != self.gdn.len()
            || gdn_scan.len() != self.gdn.len()
            || ple_conv.len() != self.ple.len()
        {
            return false;
        }
        let need_kv = pos * kv_w;
        for (ai, (dst_k, dst_v)) in self.attn.iter().enumerate() {
            if layers_k[ai].len() != need_kv
                || layers_v[ai].len() != need_kv
                || need_kv > dst_k.len()
                || need_kv > dst_v.len()
            {
                return false;
            }
        }
        for (gi, (dst_c, dst_s)) in self.gdn.iter().enumerate() {
            if gdn_conv[gi].len() != dst_c.len() || gdn_scan[gi].len() != dst_s.len() {
                return false;
            }
        }
        for (pi, dst_p) in self.ple.iter().enumerate() {
            if ple_conv[pi].len() != dst_p.len() {
                return false;
            }
        }
        if history.len() > self.ngram_context {
            return false;
        }

        // All invariants verified — mutate in place without reallocating.
        self.pos = pos;
        for (ai, (dst_k, dst_v)) in self.attn.iter_mut().enumerate() {
            dst_k[..need_kv].copy_from_slice(&layers_k[ai]);
            dst_k[need_kv..].fill(0.0);
            dst_v[..need_kv].copy_from_slice(&layers_v[ai]);
            dst_v[need_kv..].fill(0.0);
        }
        for (gi, (dst_c, dst_s)) in self.gdn.iter_mut().enumerate() {
            dst_c.copy_from_slice(gdn_conv[gi]);
            dst_s.copy_from_slice(gdn_scan[gi]);
        }
        for (pi, dst_p) in self.ple.iter_mut().enumerate() {
            dst_p.copy_from_slice(ple_conv[pi]);
        }
        self.mask[..pos].fill(1.0);
        self.mask[pos..self.cap].fill(0.0);
        self.mask[self.cap..].fill(1.0);
        self.pad.fill(1.0);
        self.shift = [0.0];
        self.history.clear();
        self.history.extend_from_slice(history);
        true
    }
}

/// Pop a reusable `Vec<f32>` buffer from `recycle` (preferring the smallest
/// capacity `>= src.len()`), clear it, and copy `src` into it.
pub(crate) fn take_f32_buf(recycle: &mut Vec<Vec<f32>>, src: &[f32]) -> Vec<f32> {
    let mut best: Option<usize> = None;
    let mut best_cap = usize::MAX;
    for (i, b) in recycle.iter().enumerate() {
        let cap = b.capacity();
        if cap >= src.len() && cap < best_cap {
            best = Some(i);
            best_cap = cap;
        }
    }
    let mut buf = if let Some(idx) = best {
        recycle.swap_remove(idx)
    } else if !recycle.is_empty() {
        recycle.pop().unwrap()
    } else {
        Vec::with_capacity(src.len())
    };
    buf.clear();
    buf.extend_from_slice(src);
    buf
}

/// Pre-formatted input names, so the hot loop does no string formatting.
pub struct DecodeNames {
    /// `[conv, scan]` per linear layer.
    pub gdn: Vec<[String; 2]>,
    /// Lazy update-word ring name per linear layer.
    pub gdn_ring: Vec<String>,
    /// `[k, v]` per attention layer.
    pub attn: Vec<[String; 2]>,
    /// One per PLE layer.
    pub ple: Vec<String>,
}

impl DecodeNames {
    pub fn new(cfg: &Qwen4ExpConfig) -> Self {
        let mut gdn = Vec::new();
        let mut gdn_ring = Vec::new();
        let mut attn = Vec::new();
        let mut ple = Vec::new();
        for i in 0..cfg.num_hidden_layers {
            if cfg.ple_layer_index(i).is_some() {
                ple.push(ple_state_input(i));
            }
            match cfg.layer_kind(i) {
                LayerKind::Linear => {
                    gdn.push([gdn_state_input(i, "conv"), gdn_state_input(i, "scan")]);
                    gdn_ring.push(gdn_state_input(i, "ring"));
                }
                LayerKind::Indexed => {
                    attn.push([attn_cache_input(i, "k"), attn_cache_input(i, "v")])
                }
            }
        }
        Self {
            gdn,
            gdn_ring,
            attn,
            ple,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::tiny_config;

    #[test]
    fn the_layout_accounts_for_every_byte() {
        let cfg = tiny_config(2048);
        let layout = DecodeLayout::build(&cfg, cfg.vocab_size, 1, ScanState::Portable);
        let conv_w = (cfg.ssm_conv_kernel - 1) * cfg.gdn_conv_dim();
        let scan_w = cfg.n_v_heads() * cfg.ssm_state_size * cfg.ssm_state_size;
        let kv_w = cfg.num_key_value_heads * cfg.head_dim;
        let ple_w = cfg.ple_conv_state_len() * cfg.hc_dim();
        let want = cfg.vocab_size
            + layout.gdn.len() * (conv_w + scan_w)
            + layout.attn.len() * 2 * kv_w
            + layout.ple.len() * ple_w;
        assert_eq!(layout.total, want);
        assert_eq!(layout.gdn.len(), 3);
        assert_eq!(layout.attn.len(), 1);
        assert_eq!(layout.ple.len(), 1);
    }

    /// Nothing may overlap: two layers writing the same slice of the packed
    /// output would make one of them silently read the other's state.
    #[test]
    fn packed_slices_are_disjoint_and_contiguous() {
        let cfg = tiny_config(2048);
        let layout = DecodeLayout::build(&cfg, 7, 1, ScanState::Portable);
        let mut spans: Vec<(usize, usize)> = vec![(0, 7)];
        for &(off, c, s) in &layout.gdn {
            spans.push((off, c + s));
        }
        for &(off, w) in &layout.attn {
            spans.push((off, 2 * w));
        }
        for &(off, w) in &layout.ple {
            spans.push((off, w));
        }
        spans.sort();
        let mut cursor = 0;
        for (off, len) in spans {
            assert_eq!(off, cursor, "gap or overlap at offset {off}");
            cursor += len;
        }
        assert_eq!(cursor, layout.total);
    }

    #[test]
    fn in_place_scan_drops_the_scan_from_the_packed_output() {
        let cfg = tiny_config(2048);
        let portable = DecodeLayout::build(&cfg, 1, 1, ScanState::Portable);
        let in_place = DecodeLayout::build(&cfg, 1, 1, ScanState::InPlace);
        let scan_w = cfg.n_v_heads() * cfg.ssm_state_size * cfg.ssm_state_size;
        assert_eq!(portable.total - in_place.total, portable.gdn.len() * scan_w);
        assert!(in_place.gdn.iter().all(|&(_, _, s)| s == 0));
    }

    /// The hash history is a sliding window of exactly `ngram_size - 1` tokens,
    /// oldest first — the order [`crate::ple::ngram_rows_with_history`] expects.
    /// A chunk of N appends N cache rows and produces N head rows; everything
    /// else (the convolution windows, the scan matrix) is a window and does not
    /// scale with the chunk.
    #[test]
    fn a_chunked_layout_scales_only_the_per_token_parts() {
        let cfg = tiny_config(2048);
        let one = DecodeLayout::build(&cfg, 5, 1, ScanState::Portable);
        let four = DecodeLayout::build(&cfg, 5, 4, ScanState::Portable);
        assert_eq!(four.head_width, 4 * one.head_width);
        for (a, b) in one.gdn.iter().zip(&four.gdn) {
            assert_eq!((a.1, a.2), (b.1, b.2), "conv/scan must not scale");
        }
        for (a, b) in one.attn.iter().zip(&four.attn) {
            assert_eq!(4 * a.1, b.1, "kv rows scale with the chunk");
        }
        for (a, b) in one.ple.iter().zip(&four.ple) {
            assert_eq!(a.1, b.1, "the PLE window must not scale");
        }
    }

    #[test]
    fn the_token_history_slides() {
        let cfg = tiny_config(2048);
        let layout = DecodeLayout::build(&cfg, 1, 1, ScanState::Portable);
        let mut s = DecodeSession::new(&cfg, layout, 8);
        assert_eq!(s.ngram_history(), &[] as &[u32]);
        s.push_token(5);
        assert_eq!(s.ngram_history(), &[5]);
        s.push_token(6);
        assert_eq!(s.ngram_history(), &[5, 6]);
        s.push_token(7);
        assert_eq!(s.ngram_history(), &[6, 7], "window is ngram_size - 1 = 2");
    }

    #[test]
    fn decode_past_the_capacity_is_an_error_not_a_wrap() {
        let cfg = tiny_config(2048);
        let layout = DecodeLayout::build(&cfg, 1, 1, ScanState::Portable);
        let total = layout.total;
        let mut s = DecodeSession::new(&cfg, layout, 2);
        let packed = vec![0.0f32; total];
        s.commit(&packed).unwrap();
        s.commit(&packed).unwrap();
        assert!(s.commit(&packed).is_err());
    }

    #[test]
    fn resident_kv_and_conv_drop_packed_states_and_assign_disjoint_side_outputs() {
        let cfg = tiny_config(2048);
        let layout = DecodeLayout::build_with(
            &cfg,
            cfg.vocab_size,
            1,
            ScanState::InPlace,
            true,
            true,
            false,
            false,
            &[],
        );
        assert_eq!(layout.total, layout.head_width);
        let mut indices: Vec<usize> = Vec::new();
        indices.extend(layout.ple_conv_out_indices.iter().copied());
        indices.extend(layout.gdn_conv_out_indices.iter().copied());
        for &(k, v) in &layout.kv_out_indices {
            indices.push(k);
            indices.push(v);
        }
        indices.sort_unstable();
        let expected: Vec<usize> = (1..=indices.len()).collect();
        assert_eq!(indices, expected);
        assert_eq!(layout.ple_conv_out_indices.len(), layout.ple.len());
        assert_eq!(layout.gdn_conv_out_indices.len(), layout.gdn.len());
        assert_eq!(layout.kv_out_indices.len(), layout.attn.len());

        let s = DecodeSession::new(&cfg, layout, 8);
        assert_eq!(s.state_bytes(), (8 + 1) * 4);
    }

    #[test]
    fn verify_resident_layout_assigns_checkpoints_and_taps_disjointly() {
        let cfg = tiny_config(2048);
        let chunk = 4usize;
        let taps = [1usize, 3usize];
        let layout = DecodeLayout::build_with(
            &cfg,
            cfg.vocab_size,
            chunk,
            ScanState::Portable,
            false,
            false,
            true,
            false,
            &taps,
        );
        assert_eq!(layout.total, layout.head_width);
        assert!(layout.verify_resident);
        assert!(layout.resident_kv);
        assert!(layout.resident_conv);
        assert_eq!(layout.tap_width, taps.len() * cfg.hidden_size);
        let mut indices: Vec<usize> = Vec::new();
        indices.extend(layout.ple_conv_out_indices.iter().copied());
        indices.extend(layout.gdn_conv_out_indices.iter().copied());
        indices.extend(layout.gdn_scan_ckpt_out_indices.iter().copied());
        for &(k, v) in &layout.kv_out_indices {
            indices.push(k);
            indices.push(v);
        }
        indices.push(layout.taps_out_index.expect("expected taps output"));
        indices.sort_unstable();
        let expected: Vec<usize> = (1..=indices.len()).collect();
        assert_eq!(indices, expected);
    }

    #[test]
    fn verify_resident_chunk4_reproduces_step_by_step_for_all_commits() {
        use crate::config::PleHash;
        use crate::ple::{DensePleTable, PleRowSource, ngram_embeddings, ple_embed_input};
        use crate::rope::{mrope_tables, text_section_pos};
        use rlx_core::flow_util::compile_built;
        use rlx_runtime::Device;

        let cfg = tiny_config(2048);
        let cap = 16usize;
        let chunk = 4usize;
        let taps = [1usize, 3usize];
        let prefix = [3u32, 11, 7];
        let draft = [19u32, 5, 13, 2];
        let next_tok = 23u32;

        let ple_rows_count = PleHash::derive(&cfg, 0).padded_rows as usize;
        let hd = cfg.ple_head_dim;
        let mut tbl = DensePleTable {
            data: (0..ple_rows_count * hd)
                .map(|i| ((i % 97) as f32 - 48.0) * 0.004)
                .collect(),
            rows: ple_rows_count,
            head_dim: hd,
        };
        let hash = PleHash::derive(&cfg, 0);
        let make_weights = || {
            let mut t = crate::synth::synth_tensors(&cfg, 11);
            t.remove("per_layer_token_embd.weight");
            WeightMap::from_tensors(t)
        };

        let mut w_ref = make_weights();
        let (ref_built, ref_layout) = build_qwen4exp_step_flow_opts(
            &cfg,
            &mut WeightMapSource(&mut w_ref),
            cap,
            1,
            OutputKind::Logits,
            ScanState::Portable,
            DecodeStepOpts {
                tap_layers: taps.to_vec(),
                ..Default::default()
            },
        )
        .expect("build ref");
        let ref_names = DecodeNames::new(&cfg);
        let mut ref_compiled = compile_built(ref_built, Device::Cpu).expect("compile ref");

        let mut w_ver = make_weights();
        let (ver_built, ver_layout) = build_qwen4exp_step_flow_opts(
            &cfg,
            &mut WeightMapSource(&mut w_ver),
            cap,
            chunk,
            OutputKind::Logits,
            ScanState::Portable,
            DecodeStepOpts {
                verify_resident: true,
                tap_layers: taps.to_vec(),
                ..Default::default()
            },
        )
        .expect("build verify_resident");
        let mut ver_compiled =
            compile_built(ver_built, Device::Cpu).expect("compile verify_resident");

        let ple_idx = (0..cfg.num_hidden_layers)
            .find_map(|i| cfg.ple_layer_index(i))
            .expect("tiny_config must have a PLE layer");
        let ple_in_name = ple_embed_input(ple_idx);

        let step_ref = |compiled: &mut rlx_runtime::CompiledGraph,
                        session: &mut DecodeSession,
                        tok: u32,
                        tbl: &mut DensePleTable|
         -> (Vec<f32>, Vec<f32>) {
            let pos = session.position();
            let positions = [text_section_pos(pos)];
            let (cos, sin) = mrope_tables(&cfg, 1, Some(&positions));
            let hist = session.ngram_history().to_vec();
            let emb = ngram_embeddings(&hash, &[tok], &hist, hd, |r| tbl.row(r)).unwrap();
            let id = [tok as f32];
            session.set_real_len(1).unwrap();
            let mut inputs: Vec<(&str, &[f32])> = vec![
                ("input_ids", &id),
                (ROPE_COS_INPUT, &cos),
                (ROPE_SIN_INPUT, &sin),
                (ple_in_name.as_str(), &emb),
            ];
            inputs.extend(session.inputs(&cfg, &ref_names));
            let outs = compiled.run(&inputs);
            let logits = session.commit(&outs[0]).unwrap().to_vec();
            session.push_token(tok);
            let taps_vec = ref_layout
                .taps_out_index
                .map(|idx| outs[idx].clone())
                .unwrap_or_default();
            (logits, taps_vec)
        };

        let mut base_session = DecodeSession::new(&cfg, ref_layout.clone(), cap);
        for &tok in &prefix {
            step_ref(&mut ref_compiled, &mut base_session, tok, &mut tbl);
        }
        let snap = base_session.snapshot().unwrap();

        let kv_w = cfg.num_key_value_heads * cfg.head_dim;
        let gdn_conv_dim = cfg.gdn_conv_dim();
        let ple_conv_dim = cfg.hc_dim();

        for commit in 1..=chunk {
            let mut ref_sess = DecodeSession::new(&cfg, ref_layout.clone(), cap);
            ref_sess.rollback(&snap);
            let mut ref_logits = Vec::new();
            let mut ref_taps = Vec::new();
            for &tok in &draft[..commit] {
                let (lg, tp) = step_ref(&mut ref_compiled, &mut ref_sess, tok, &mut tbl);
                ref_logits.push(lg);
                ref_taps.push(tp);
            }
            let (ref_next_logits, _) =
                step_ref(&mut ref_compiled, &mut ref_sess, next_tok, &mut tbl);

            // Seed verify_resident session from the exact post-prefill state.
            let mut ver_sess = DecodeSession::new(&cfg, ref_layout.clone(), cap);
            ver_sess.rollback(&snap);
            ver_sess.set_chunk(ver_layout.clone(), chunk).unwrap();
            let start_pos = ver_sess.position();
            let positions: Vec<[usize; 4]> = (0..chunk)
                .map(|i| text_section_pos(start_pos + i))
                .collect();
            let (cos, sin) = mrope_tables(&cfg, chunk, Some(&positions));
            let hist = ver_sess.ngram_history().to_vec();
            let emb = ngram_embeddings(&hash, &draft, &hist, hd, |r| tbl.row(r)).unwrap();
            let ids: Vec<f32> = draft.iter().map(|&t| t as f32).collect();
            ver_sess.set_real_len(chunk).unwrap();
            let mut ver_inputs: Vec<(&str, &[f32])> = vec![
                ("input_ids", &ids),
                (ROPE_COS_INPUT, &cos),
                (ROPE_SIN_INPUT, &sin),
                (ple_in_name.as_str(), &emb),
            ];
            // Supply all state buffers directly since CPU compiled graph reads inputs by slice.
            ver_inputs.extend(ver_sess.inputs(&cfg, &ref_names));
            let outs = ver_compiled.run(&ver_inputs);

            let ver_logits = &outs[0];
            for row in 0..commit {
                let got = &ver_logits[row * cfg.vocab_size..(row + 1) * cfg.vocab_size];
                let max_diff = got
                    .iter()
                    .zip(&ref_logits[row])
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_diff < 1e-4,
                    "commit={commit} row={row} logits max_diff={max_diff}"
                );
            }

            let taps_idx = ver_layout.taps_out_index.expect("verify taps index");
            let ver_taps = &outs[taps_idx];
            let ref_tap_w = ref_layout.tap_width;
            for row in 0..commit {
                let got = &ver_taps[row * ver_layout.tap_width..(row + 1) * ver_layout.tap_width];
                let max_diff = got
                    .iter()
                    .zip(&ref_taps[row])
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert_eq!(got.len(), ref_tap_w);
                assert!(
                    max_diff < 1e-4,
                    "commit={commit} row={row} taps max_diff={max_diff}"
                );
            }

            // Simulate GPU D2D slice copy rollback onto ref_sess, then run `next_tok`.
            let mut rolled = DecodeSession::new(&cfg, ref_layout.clone(), cap);
            rolled.rollback(&snap);
            for (gi, &conv_idx) in ver_layout.gdn_conv_out_indices.iter().enumerate() {
                let padded = &outs[conv_idx];
                let dst = rolled.gdn_conv_mut(gi);
                let len = dst.len();
                let off = commit * gdn_conv_dim;
                dst.copy_from_slice(&padded[off..off + len]);
            }
            for (gi, &ckpt_idx) in ver_layout.gdn_scan_ckpt_out_indices.iter().enumerate() {
                let packed = &outs[ckpt_idx];
                let dst = rolled.gdn_scan_mut(gi);
                let off = ver_layout.gdn_scan_out_elems + (commit - 1) * dst.len();
                dst.copy_from_slice(&packed[off..off + dst.len()]);
            }
            for (pi, &conv_idx) in ver_layout.ple_conv_out_indices.iter().enumerate() {
                let padded = &outs[conv_idx];
                let dst = rolled.ple_conv_mut(pi);
                let len = dst.len();
                let off = commit * ple_conv_dim;
                dst.copy_from_slice(&padded[off..off + len]);
            }
            for (ai, &(k_idx, v_idx)) in ver_layout.kv_out_indices.iter().enumerate() {
                let (k_dst, v_dst) = rolled.attn_cache_mut(ai);
                let k_src = &outs[k_idx];
                let v_src = &outs[v_idx];
                let start = start_pos * kv_w;
                let span = commit * kv_w;
                k_dst[start..start + span].copy_from_slice(&k_src[..span]);
                v_dst[start..start + span].copy_from_slice(&v_src[..span]);
            }
            rolled.advance_resident(&draft[..commit]).unwrap();
            let (got_next_logits, _) = step_ref(&mut ref_compiled, &mut rolled, next_tok, &mut tbl);
            let max_diff = got_next_logits
                .iter()
                .zip(&ref_next_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-4,
                "commit={commit} post-rollback next_tok logits max_diff={max_diff}"
            );
        }
    }
}
