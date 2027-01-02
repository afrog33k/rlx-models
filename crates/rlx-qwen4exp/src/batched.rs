// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
//
// SPDX-License-Identifier: GPL-3.0-only

//! Fused batched decode for Qwen4Exp (`m = max_batch`).
//!
//! Shares all dense, hyper-connection, MoE, and LM-head matmuls across every
//! active sequence in a single compiled graph step, while keeping per-slot
//! KV caches, GDN conv/scan states, PLE conv windows, M-RoPE rows, and
//! attention validity masks isolated per batch index `b in 0..max_batch`.
//!
//! Zero new GPU kernels are required:
//! - `gated_delta_net_sg` runs `batch = max_batch, seq = 1, use_carry = true`
//!   in parallel across `B * n_v_heads` heads.
//! - `Op::Attention` (`MaskKind::Custom`) reads `[B, cap + 1]` per-slot masks.
//! - `Op::Rope` reads `[B, rope_width]` per-slot M-RoPE rows.
//! - `pad_mask` (`[1, B]`) zeroes `gate_g`/`beta` on idle slots so their GDN
//!   scan matrices remain untouched, while `attn_mask[b, cap] = 1.0` keeps
//!   idle-slot softmax denominators non-zero.

use anyhow::{Context, Result, anyhow, bail};
use std::path::Path;

use rlx_core::flow_util::compile_built;
use rlx_core::weight_loader::WeightLoader;
use rlx_flow::{BuiltModel, CompileProfile, Emit, ModelFlow, WeightSource};
use rlx_ir::hir::HirMut;
use rlx_ir::op::{Activation, BinaryOp, MaskKind, Op};
use rlx_ir::{DType, HirGraphExt, HirNodeId, Shape};
use rlx_runtime::{CompiledGraph, Device};

use crate::attention::KvQuantMode;
use crate::common::{
    OP_CARRIED_CONV1D_RING, OP_GDN_LAZY, OP_KV_Q8_ATTEND, act, ensure_qwen4_fused_ops_registered,
    grouped_rms_norm_with, linear, rms_gamma, scalar, sigmoid, unit_rms_norm,
};
use crate::config::{LayerKind, PleHash, Qwen4ExpConfig};
use crate::decode::{
    ATTN_MASK_INPUT, DecodeNames, GDN_CONV_RING_SLOTS, GDN_RING_CTRL_INPUT, GDN_SCAN_RING_SLOTS,
    LAST_ROW_INPUT, PAD_MASK_INPUT, ScanState, attn_cache_input, gdn_state_input, ple_state_input,
};
use crate::flow::{EMBED_KEY, ROPE_COS_INPUT, ROPE_SIN_INPUT};
use crate::gdn::GdnDims;
use crate::hc::{HcDims, emit_hc_combine_with, emit_hc_mix_with, emit_hc_split};
use crate::merged::SplitMergedSource;
use crate::moe::{MoeDims, emit_moe_with, emit_moe_with_pad_mask};
use crate::ple::{PleDims, PleRowSource, ngram_embeddings_batch, ple_embed_input};
use crate::rope::{mrope_row, table_width, text_section_pos};
use crate::runner::{
    Qwen4ExpRunner, RunnerOptions, SharedPackedLoader, host_embeds_for, next_param_scope,
    path_str, scan_state_for, with_weight_source,
};

/// Output indices (1-based for side outputs; `outputs[0]` is `[1, B, vocab]` logits)
/// and per-slot element widths for [`build_qwen4exp_batched_decode_flow`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchedDecodeLayout {
    pub max_batch: usize,
    pub cap: usize,
    pub vocab: usize,
    pub scan: ScanState,
    /// Per attention layer `(k_out_idx, v_out_idx)` (`[B, 1, kv_w]`).
    pub kv_out_indices: Vec<(usize, usize)>,
    /// Per GDN layer `conv_out_idx` (`[B, gdn_hist, conv_dim]`).
    pub gdn_conv_out_indices: Vec<usize>,
    /// Per GDN layer `scan_out_idx` (`[B, nv, state, state]`), populated only
    /// when `scan == ScanState::Portable`.
    pub gdn_scan_out_indices: Vec<usize>,
    /// Per PLE layer `conv_out_idx` (`[B, ple_hist, hc_dim]`).
    pub ple_conv_out_indices: Vec<usize>,
    pub kv_w: usize,
    pub gdn_hist: usize,
    pub gdn_conv_dim: usize,
    pub gdn_conv_slot: usize,
    pub gdn_scan_slot: usize,
    pub ple_hist: usize,
    pub ple_conv_slot: usize,
}

/// Output indices (1-based for side outputs; `outputs[0]` is `[1, B, vocab]` logits)
/// and per-slot element widths for [`build_qwen4exp_batched_prefill_flow`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchedPrefillLayout {
    pub batch: usize,
    pub chunk: usize,
    pub vocab: usize,
    pub kv_w: usize,
    pub gdn_hist: usize,
    pub gdn_conv_dim: usize,
    pub gdn_scan_slot: usize,
    pub ple_hist: usize,
    pub hc_dim: usize,
    /// Per attention layer `(k_out_idx, v_out_idx)` (`[batch, chunk, kv_w]`).
    pub kv_out_indices: Vec<(usize, usize)>,
    /// Per GDN layer `padded_conv_out_idx` (`[batch, gdn_hist + chunk, conv_dim]`).
    pub gdn_conv_padded_out_indices: Vec<usize>,
    /// Per GDN layer `scan_out_idx` (`[batch, nv, state, state]`).
    pub gdn_scan_out_indices: Vec<usize>,
    /// Per PLE layer `padded_conv_out_idx` (`[batch, ple_hist + chunk, hc_dim]`).
    pub ple_conv_padded_out_indices: Vec<usize>,
    pub tap_layers: Vec<usize>,
    pub tap_width: usize,
    pub taps_out_index: Option<usize>,
}

/// Output indices (1-based for side outputs; `outputs[0]` is `[1, B*K, vocab]` logits
/// or `[1, B*K]` argmax token IDs) and per-slot element widths for
/// [`build_qwen4exp_batched_verify_flow`].
/// Input name for per-slot attention control pairs `[pos_0, real_len]` (`[max_batch * 2]`).
pub const ATTN_CTRL_INPUT: &str = "state.attn.ctrl";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchedVerifyLayout {
    pub max_batch: usize,
    pub block_k: usize,
    pub cap: usize,
    pub vocab: usize,
    pub num_heads: usize,
    pub kv_w: usize,
    pub gdn_conv_ring_slots: usize,
    pub gdn_scan_ring_slots: usize,
    pub gdn_conv_dim: usize,
    pub gdn_ring_stride: usize,
    pub gdn_scan_slot: usize,
    pub ple_hist: usize,
    pub hc_dim: usize,
    pub tap_layers: Vec<usize>,
    pub tap_width: usize,
    pub argmax_logits: bool,
    pub use_kv_attend: bool,
    pub taps_out_index: Option<usize>,
    /// Per attention layer `(k_out_idx, v_out_idx)` (`[B, K, kv_w]`).
    pub kv_out_indices: Vec<(usize, usize)>,
    /// Per PLE layer `padded_conv_out_idx` (`[B, ple_hist + K, hc_dim]`).
    pub ple_conv_padded_out_indices: Vec<usize>,
}

/// Pure-IR batched depthwise causal dilated conv1d over `seq` steps.
///
/// - `x`: `[B, seq, channels]`
/// - `state`: `[B, hist, channels]` where `hist = (k - 1) * dilation`
///
/// Returns `(conv_out: [B, seq, channels], next_state: [B, hist, channels], padded: [B, hist + seq, channels])`.
#[allow(clippy::too_many_arguments)]
fn batched_carried_conv1d_chunk(
    emit: &mut Emit<'_>,
    key: &str,
    x: HirNodeId,
    state: HirNodeId,
    seq: usize,
    channels: usize,
    k: usize,
    dilation: usize,
    apply_silu: bool,
) -> Result<(HirNodeId, HirNodeId, HirNodeId)> {
    let hist = k.saturating_sub(1) * dilation;
    let w = emit.load_param(key, false)?;
    let mut gb = HirMut::new(emit.hir());
    let w2 = gb.reshape_(w, vec![channels as i64, k as i64]);
    let padded = gb.concat_(vec![state, x], 1); // [B, hist + seq, channels]
    let mut acc: Option<HirNodeId> = None;
    for j in 0..k {
        let tap = gb.narrow_(w2, 1, j, 1);
        let tap = gb.reshape_(tap, vec![1, 1, channels as i64]);
        let start = hist - (k - 1 - j) * dilation;
        let slice = gb.narrow_(padded, 1, start, seq); // [B, seq, channels]
        let term = gb.mul(slice, tap);
        acc = Some(match acc {
            Some(a) => gb.add(a, term),
            None => term,
        });
    }
    let conv_raw = acc.expect("conv kernel >= 1");
    let conv = if apply_silu {
        gb.silu(conv_raw)
    } else {
        conv_raw
    };
    let next = gb.narrow_(padded, 1, seq, hist); // [B, hist, channels]
    Ok((conv, next, padded))
}

/// Pure-IR batched 1-step depthwise causal dilated conv1d.
///
/// - `x`: `[B, 1, channels]`
/// - `state`: `[B, hist, channels]` where `hist = (k - 1) * dilation`
///
/// Returns `(conv_out: [B, 1, channels], next_state: [B, hist, channels])`,
/// matching `common::carried_conv1d_with_padded_opts` tap order for `seq = 1`.
#[allow(clippy::too_many_arguments)]
fn batched_carried_conv1d_step(
    emit: &mut Emit<'_>,
    key: &str,
    x: HirNodeId,
    state: HirNodeId,
    channels: usize,
    k: usize,
    dilation: usize,
    apply_silu: bool,
) -> Result<(HirNodeId, HirNodeId)> {
    let (conv, next, _) =
        batched_carried_conv1d_chunk(emit, key, x, state, 1, channels, k, dilation, apply_silu)?;
    Ok((conv, next))
}

fn batched_per_head_rms(
    emit: &mut Emit<'_>,
    key: &str,
    x: HirNodeId,
    seq: usize,
    heads: usize,
    head_dim: usize,
    eps: f32,
    offset: bool,
) -> Result<HirNodeId> {
    let gain = rms_gamma(emit, &format!("{key}.weight"), head_dim, offset)?;
    let zb = emit.synth_zeros(&format!("{key}.zb"), head_dim);
    let mut gb = HirMut::new(emit.hir());
    let r = gb.reshape_(x, vec![1, seq as i64, heads as i64, head_dim as i64]);
    let n = gb.rms_norm(r, gain, zb, eps);
    Ok(gb.reshape_(n, vec![1, seq as i64, (heads * head_dim) as i64]))
}

fn batched_l2_norm(emit: &mut Emit<'_>, name: &str, x: HirNodeId, n: usize, eps: f32) -> HirNodeId {
    let normed = unit_rms_norm(emit, name, x, n, eps / n as f32);
    let inv = scalar(emit, &format!("{name}.inv_sqrt_n"), 1.0 / (n as f32).sqrt());
    let mut gb = HirMut::new(emit.hir());
    gb.mul(normed, inv)
}

fn tile_heads_axis2(gb: &mut HirMut<'_>, x: HirNodeId, factor: usize) -> HirNodeId {
    if factor <= 1 {
        return x;
    }
    gb.concat_(vec![x; factor], 2)
}

fn repeat_kv_axis2(
    gb: &mut HirMut<'_>,
    x: HirNodeId,
    in_heads: usize,
    head_dim: usize,
    factor: usize,
) -> HirNodeId {
    if factor <= 1 {
        return x;
    }
    let mut pieces = Vec::with_capacity(in_heads * factor);
    for h in 0..in_heads {
        let slice = gb.narrow_(x, 2, h * head_dim, head_dim);
        for _ in 0..factor {
            pieces.push(slice);
        }
    }
    gb.concat_(pieces, 2)
}

fn scalar_in(gb: &mut HirMut<'_>, v: f32) -> HirNodeId {
    gb.add_node(
        Op::Constant {
            data: v.to_le_bytes().to_vec(),
        },
        vec![],
        Shape::new(&[1], DType::F32),
    )
}

#[allow(clippy::too_many_arguments)]
fn emit_batched_ple_chunk(
    emit: &mut Emit<'_>,
    prefix: &str,
    hidden: HirNodeId, // [1, B*seq, hc, D]
    emb: HirNodeId,    // [B*seq, ple_embed_dim]
    d: PleDims,        // d.seq == B*seq
    batch: usize,
    seq: usize,
    st_conv: HirNodeId,  // [B, ple_hist, hc*D]
    pad_mask: HirNodeId, // [B, seq] or [1, B]
) -> Result<(HirNodeId, HirNodeId, HirNodeId)> {
    let f = DType::F32;
    let (total, h) = (d.seq, d.streams);
    let (ti, hi, di) = (total as i64, h as i64, d.hidden as i64);
    let width = d.streams * d.hidden;

    let key = linear(emit, &format!("{prefix}.ple_key.weight"), emb)?; // [total, hc*D]
    let value = linear(emit, &format!("{prefix}.ple_value.weight"), emb)?; // [total, D]

    let hidden_flat = {
        let mut gb = HirMut::new(emit.hir());
        gb.reshape_(hidden, vec![ti, width as i64])
    };

    let key_n = grouped_rms_norm_with(
        emit,
        &format!("{prefix}.ple_norm_key"),
        key,
        h,
        d.hidden,
        d.eps,
        d.norm_offset,
        false,
    )?;
    let query_n = grouped_rms_norm_with(
        emit,
        &format!("{prefix}.ple_norm_query"),
        hidden_flat,
        h,
        d.hidden,
        d.eps,
        d.norm_offset,
        false,
    )?;

    let inv_sqrt_d = scalar(
        emit,
        &format!("{prefix}.ple.inv_sqrt_d"),
        1.0 / (d.hidden as f32).sqrt(),
    );
    let floor = scalar(emit, &format!("{prefix}.ple.floor"), 1e-6);

    let gated_flat = {
        let mut gb = HirMut::new(emit.hir());
        let k3 = gb.reshape_(key_n, vec![ti, hi, di]);
        let q3 = gb.reshape_(query_n, vec![ti, hi, di]);
        let prod = gb.mul(k3, q3);
        let dot = gb.sum(prod, vec![2], true); // [total, hc, 1]
        let dot = gb.mul(dot, inv_sqrt_d);

        let mag = act(&mut gb, Activation::Abs, dot);
        let mag = gb.add_node(
            Op::Binary(BinaryOp::Max),
            vec![mag, floor],
            Shape::new(&[total, h, 1], f),
        );
        let mag = gb.sqrt(mag);
        let sgn = act(&mut gb, Activation::Sign, dot);
        let signed = gb.mul(sgn, mag);
        let gate = act(&mut gb, Activation::Sigmoid, signed);

        let v3 = gb.reshape_(value, vec![ti, 1, di]);
        let gated = gb.mul(v3, gate);
        gb.reshape_(gated, vec![ti, width as i64])
    };

    let normed = grouped_rms_norm_with(
        emit,
        &format!("{prefix}.ple_norm_conv"),
        gated_flat,
        h,
        d.hidden,
        d.eps,
        d.norm_offset,
        false,
    )?;

    let (gated_flat, normed) = {
        let mut gb = HirMut::new(emit.hir());
        let keep = gb.reshape_(pad_mask, vec![ti, 1]);
        (gb.mul(gated_flat, keep), gb.mul(normed, keep))
    };

    let conv_in = {
        let mut gb = HirMut::new(emit.hir());
        gb.reshape_(normed, vec![batch as i64, seq as i64, width as i64])
    };
    let (conv_b, next_conv, padded) = batched_carried_conv1d_chunk(
        emit,
        &format!("{prefix}.ple_conv1d.weight"),
        conv_in,
        st_conv,
        seq,
        width,
        d.conv_kernel,
        d.dilation,
        true,
    )?;

    let mut gb = HirMut::new(emit.hir());
    let gated4 = gb.reshape_(gated_flat, vec![1, ti, hi, di]);
    let conv4 = gb.reshape_(conv_b, vec![1, ti, hi, di]);
    let sum = gb.add(gated4, conv4);
    Ok((gb.add(hidden, sum), next_conv, padded))
}

#[allow(clippy::too_many_arguments)]
fn emit_batched_ple(
    emit: &mut Emit<'_>,
    prefix: &str,
    hidden: HirNodeId, // [1, B, hc, D]
    emb: HirNodeId,    // [B, ple_embed_dim]
    d: PleDims,
    st_conv: HirNodeId,  // [B, ple_hist, hc*D]
    pad_mask: HirNodeId, // [1, B]
) -> Result<(HirNodeId, HirNodeId)> {
    let (out, next_conv, _) =
        emit_batched_ple_chunk(emit, prefix, hidden, emb, d, d.seq, 1, st_conv, pad_mask)?;
    Ok((out, next_conv))
}

/// Build the fused batched decode graph for `max_batch` concurrent sequences
/// at fixed cache capacity `cap` (`cap + 1 <= cfg.indexer_budget`).
#[allow(clippy::too_many_arguments)]
pub fn build_qwen4exp_batched_decode_flow(
    cfg: &Qwen4ExpConfig,
    weights: &mut dyn WeightSource,
    max_batch: usize,
    cap: usize,
    host_embed: bool,
    scan_mode: ScanState,
) -> Result<(BuiltModel, BatchedDecodeLayout)> {
    cfg.validate()?;
    if max_batch == 0 {
        bail!("qwen4exp batched: max_batch must be >= 1");
    }
    if cap == 0 {
        bail!("qwen4exp batched: cap must be >= 1");
    }
    if cfg.with_mtp {
        bail!("qwen4exp batched: MTP is not supported in batched decode");
    }
    if !cfg.qsa_is_dense(cap + 1) {
        bail!(
            "qwen4exp batched: cap + 1 = {} exceeds dense QSA budget ({})",
            cap + 1,
            cfg.indexer_budget
        );
    }

    let f = DType::F32;
    let b = max_batch;
    let bi = b as i64;
    let hidden = cfg.hidden_size;
    let rope_width = table_width(cfg);
    let hc = HcDims::from_config(cfg, b);
    let gdn = GdnDims::from_config(cfg, b);
    let moe = MoeDims::from_config(cfg, b);
    let ple = PleDims::from_config(cfg, b);
    let nh = cfg.num_attention_heads;
    let nkv = cfg.num_key_value_heads;
    let hd = cfg.head_dim;
    let q_dim = nh * hd;
    let kv_w = nkv * hd;
    let (nk, nv, n) = (gdn.n_k_heads, gdn.n_v_heads, gdn.state);
    let (key_dim, value_dim, conv_dim) = (gdn.key_dim(), gdn.value_dim(), gdn.conv_dim());
    let gdn_hist = cfg.ssm_conv_kernel - 1;
    let gdn_conv_slot = gdn_hist * conv_dim;
    let gdn_scan_slot = nv * n * n;
    let ple_hist = cfg.ple_conv_state_len();
    let hc_dim = cfg.hc_dim();
    let ple_conv_slot = ple_hist * hc_dim;

    let mut kv_out_indices = Vec::new();
    let mut gdn_conv_out_indices = Vec::new();
    let mut gdn_scan_out_indices = Vec::new();
    let mut ple_conv_out_indices = Vec::new();

    let mut next_out_idx = 1usize; // 0 is logits
    for i in 0..cfg.num_hidden_layers {
        if cfg.ple_layer_index(i).is_some() {
            ple_conv_out_indices.push(next_out_idx);
            next_out_idx += 1;
        }
        match cfg.layer_kind(i) {
            LayerKind::Linear => {
                gdn_conv_out_indices.push(next_out_idx);
                next_out_idx += 1;
                if scan_mode == ScanState::Portable {
                    gdn_scan_out_indices.push(next_out_idx);
                    next_out_idx += 1;
                }
            }
            LayerKind::Indexed => {
                let k_idx = next_out_idx;
                let v_idx = next_out_idx + 1;
                kv_out_indices.push((k_idx, v_idx));
                next_out_idx += 2;
            }
        }
    }

    let layout = BatchedDecodeLayout {
        max_batch: b,
        cap,
        vocab: cfg.vocab_size,
        scan: scan_mode,
        kv_out_indices,
        gdn_conv_out_indices,
        gdn_scan_out_indices,
        ple_conv_out_indices,
        kv_w,
        gdn_hist,
        gdn_conv_dim: conv_dim,
        gdn_conv_slot,
        gdn_scan_slot,
        ple_hist,
        ple_conv_slot,
    };

    let mut flow = ModelFlow::new("qwen4exp_batched")
        .with_profile(CompileProfile::llama32_prefill())
        .input("input_ids", Shape::new(&[1, b], f));
    flow = flow
        .input(ROPE_COS_INPUT, Shape::new(&[b, rope_width], f))
        .input(ROPE_SIN_INPUT, Shape::new(&[b, rope_width], f))
        .input(PAD_MASK_INPUT, Shape::new(&[1, b], f))
        .input(ATTN_MASK_INPUT, Shape::new(&[b, cap + 1], f));

    for idx in 0..cfg.ple_layers.len() {
        flow = flow.input(
            ple_embed_input(idx),
            Shape::new(&[b, cfg.ple_embed_dim()], f),
        );
    }
    for i in 0..cfg.num_hidden_layers {
        if cfg.ple_layer_index(i).is_some() {
            flow = flow.input(ple_state_input(i), Shape::new(&[b, ple_hist, hc_dim], f));
        }
        match cfg.layer_kind(i) {
            LayerKind::Linear => {
                flow = flow.input(
                    gdn_state_input(i, "conv"),
                    Shape::new(&[b, gdn_hist, conv_dim], f),
                );
                if scan_mode == ScanState::Portable {
                    flow = flow.input(
                        gdn_state_input(i, "scan"),
                        Shape::new(&[b, nv, n, n], f),
                    );
                }
            }
            LayerKind::Indexed => {
                flow = flow.input(attn_cache_input(i, "k"), Shape::new(&[b, cap, kv_w], f));
                flow = flow.input(attn_cache_input(i, "v"), Shape::new(&[b, cap, kv_w], f));
            }
        }
    }
    flow = if host_embed {
        flow.embed_host(EMBED_KEY, hidden)
    } else {
        flow.embed(EMBED_KEY)
    };

    let kinds: Vec<LayerKind> = (0..cfg.num_hidden_layers)
        .map(|i| cfg.layer_kind(i))
        .collect();
    let ple_idx: Vec<Option<usize>> = (0..cfg.num_hidden_layers)
        .map(|i| cfg.ple_layer_index(i))
        .collect();
    let n_rot = cfg.rope_dim_count;
    let rms_eps = cfg.rms_norm_eps;
    let norm_offset = cfg.rms_norm_offset;
    let gdn_conv_kernel = cfg.ssm_conv_kernel;
    let gate_sigmoid = cfg.output_gate_sigmoid;
    let vocab = cfg.vocab_size;

    let side_out: std::sync::Arc<std::sync::Mutex<Vec<HirNodeId>>> =
        std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let side_sink = std::sync::Arc::clone(&side_out);

    flow = flow.plugin_named("batched_decode", move |emit, prev| {
        let embed = prev
            .ok_or_else(|| anyhow!("batched decode flow needs embedding output"))?
            .hir_id();
        let cos = emit.flow_input(ROPE_COS_INPUT)?.hir_id();
        let sin = emit.flow_input(ROPE_SIN_INPUT)?.hir_id();
        let pad_mask = emit.flow_input(PAD_MASK_INPUT)?.hir_id();
        let attn_mask = emit.flow_input(ATTN_MASK_INPUT)?.hir_id();

        let mut x = emit_hc_split(emit, embed, hc);

        for (i, kind) in kinds.iter().enumerate() {
            let prefix = format!("blk.{i}");

            if let Some(pi) = ple_idx[i] {
                let emb = emit.flow_input(&ple_embed_input(pi))?.hir_id();
                let st_in = emit.flow_input(&ple_state_input(i))?.hir_id();
                let (out, next_ple) = emit_batched_ple(emit, &prefix, x, emb, ple, st_in, pad_mask)?;
                x = out;
                side_sink.lock().unwrap().push(next_ple);
            }

            let gates = emit_hc_mix_with(emit, &format!("{prefix}.hc_attn"), x, hc, true, false)?;

            let branch = match kind {
                LayerKind::Linear => {
                    let x2d = {
                        let mut gb = HirMut::new(emit.hir());
                        gb.reshape_(gates.mixed, vec![bi, hidden as i64])
                    };
                    let qkv = linear(emit, &format!("{prefix}.attn_qkv.weight"), x2d)?;
                    let z = linear(emit, &format!("{prefix}.attn_gate.weight"), x2d)?;
                    let merged_ba_key = format!("{prefix}.ssm_beta_alpha.weight");
                    let (beta_pre, alpha) = if emit.weights.stored_dtype(&merged_ba_key).is_some() {
                        let ba = linear(emit, &merged_ba_key, x2d)?;
                        let mut gb = HirMut::new(emit.hir());
                        (gb.narrow_(ba, 1, 0, nv), gb.narrow_(ba, 1, nv, nv))
                    } else {
                        (
                            linear(emit, &format!("{prefix}.ssm_beta.weight"), x2d)?,
                            linear(emit, &format!("{prefix}.ssm_alpha.weight"), x2d)?,
                        )
                    };
                    let ssm_a = emit.load_param(&format!("{prefix}.ssm_a"), false)?;
                    let dt_bias = emit.load_param(&format!("{prefix}.ssm_dt.bias"), false)?;

                    let (gate_g, beta) = {
                        let mut gb = HirMut::new(emit.hir());
                        let biased = gb.add(alpha, dt_bias);
                        let sp = act(&mut gb, Activation::Softplus, biased);
                        let g = gb.mul(ssm_a, sp);
                        let bt = sigmoid(&mut gb, beta_pre);
                        // Zero gate & beta on idle slots so GDN scan is an exact no-op.
                        let keep = gb.reshape_(pad_mask, vec![bi, 1]);
                        let g = gb.mul(g, keep);
                        let bt = gb.mul(bt, keep);
                        (
                            gb.reshape_(g, vec![bi, 1, nv as i64]),
                            gb.reshape_(bt, vec![bi, 1, nv as i64]),
                        )
                    };

                    let st_conv = emit.flow_input(&gdn_state_input(i, "conv"))?.hir_id();
                    let st_scan = match scan_mode {
                        ScanState::Portable => emit.flow_input(&gdn_state_input(i, "scan"))?.hir_id(),
                        ScanState::InPlace => emit.synth_param(
                            &gdn_state_input(i, "scan"),
                            vec![0.0; b * gdn_scan_slot],
                            Shape::new(&[b, nv, n, n], f),
                        ),
                    };

                    let qkv_b = {
                        let mut gb = HirMut::new(emit.hir());
                        gb.reshape_(qkv, vec![bi, 1, conv_dim as i64])
                    };
                    let (conv_out, next_conv) = batched_carried_conv1d_step(
                        emit,
                        &format!("{prefix}.ssm_conv1d.weight"),
                        qkv_b,
                        st_conv,
                        conv_dim,
                        gdn_conv_kernel,
                        1,
                        false,
                    )?;
                    let (q4, k4, v4) = {
                        let mut gb = HirMut::new(emit.hir());
                        let silu = gb.silu(conv_out);
                        let q_part = gb.narrow_(silu, 2, 0, key_dim);
                        let k_part = gb.narrow_(silu, 2, key_dim, key_dim);
                        let v_part = gb.narrow_(silu, 2, 2 * key_dim, value_dim);
                        (
                            gb.reshape_(q_part, vec![bi, 1, nk as i64, n as i64]),
                            gb.reshape_(k_part, vec![bi, 1, nk as i64, n as i64]),
                            gb.reshape_(v_part, vec![bi, 1, nv as i64, n as i64]),
                        )
                    };

                    let q_l2 = batched_l2_norm(emit, &format!("{prefix}.gdn.q_l2"), q4, n, rms_eps);
                    let k_l2 = batched_l2_norm(emit, &format!("{prefix}.gdn.k_l2"), k4, n, rms_eps);
                    let (q_rep, k_rep) = {
                        let mut gb = HirMut::new(emit.hir());
                        let factor = nv / nk;
                        (
                            tile_heads_axis2(&mut gb, q_l2, factor),
                            tile_heads_axis2(&mut gb, k_l2, factor),
                        )
                    };

                    let (y_b, next_scan) = {
                        let mut gb = HirMut::new(emit.hir());
                        let out_shape = Shape::new(&[b, 1, nv, n], f);
                        let y = gb.gated_delta_net_carry(
                            q_rep, k_rep, v4, gate_g, beta, st_scan, n, out_shape,
                        );
                        let ns = if scan_mode == ScanState::Portable {
                            let total = gb.sum(y, vec![0, 1, 2, 3], false);
                            let zero = scalar_in(&mut gb, 0.0);
                            let one = scalar_in(&mut gb, 1.0);
                            let dep = gb.mul(total, zero);
                            let keep = gb.add(one, dep);
                            Some(gb.mul(st_scan, keep))
                        } else {
                            None
                        };
                        (y, ns)
                    };

                    {
                        let mut sink = side_sink.lock().unwrap();
                        sink.push(next_conv);
                        if let Some(ns) = next_scan {
                            sink.push(ns);
                        }
                    }

                    let ssm_norm = rms_gamma(emit, &format!("{prefix}.ssm_norm.weight"), n, false)?;
                    let ssm_zb = emit.synth_zeros(&format!("{prefix}.ssm_norm.zb"), n);
                    let flat = {
                        let gate_kind = if gate_sigmoid {
                            Activation::Sigmoid
                        } else {
                            Activation::Silu
                        };
                        let mut gb = HirMut::new(emit.hir());
                        let y_seq = gb.reshape_(y_b, vec![1, bi, nv as i64, n as i64]);
                        let normed = gb.rms_norm(y_seq, ssm_norm, ssm_zb, rms_eps);
                        let z4 = gb.reshape_(z, vec![1, bi, nv as i64, n as i64]);
                        let g = act(&mut gb, gate_kind, z4);
                        let gated = gb.mul(normed, g);
                        gb.reshape_(gated, vec![bi, value_dim as i64])
                    };
                    let out = linear(emit, &format!("{prefix}.ssm_out.weight"), flat)?;
                    let mut gb = HirMut::new(emit.hir());
                    gb.reshape_(out, vec![1, bi, hidden as i64])
                }
                LayerKind::Indexed => {
                    let x2d = {
                        let mut gb = HirMut::new(emit.hir());
                        gb.reshape_(gates.mixed, vec![bi, hidden as i64])
                    };
                    let q_gate = linear(emit, &format!("{prefix}.attn_q.weight"), x2d)?;
                    let k_proj = linear(emit, &format!("{prefix}.attn_k.weight"), x2d)?;
                    let v_proj = linear(emit, &format!("{prefix}.attn_v.weight"), x2d)?;

                    let (q_packed, gate_packed, k_packed, v_packed) = {
                        let mut gb = HirMut::new(emit.hir());
                        let qg = gb.reshape_(q_gate, vec![1, bi, nh as i64, 2 * hd as i64]);
                        let q = gb.narrow_(qg, 3, 0, hd);
                        let g = gb.narrow_(qg, 3, hd, hd);
                        (
                            gb.reshape_(q, vec![1, bi, q_dim as i64]),
                            gb.reshape_(g, vec![1, bi, q_dim as i64]),
                            gb.reshape_(k_proj, vec![1, bi, kv_w as i64]),
                            gb.reshape_(v_proj, vec![1, bi, kv_w as i64]),
                        )
                    };

                    let q_normed = batched_per_head_rms(
                        emit,
                        &format!("{prefix}.attn_q_norm"),
                        q_packed,
                        b,
                        nh,
                        hd,
                        rms_eps,
                        norm_offset,
                    )?;
                    let k_normed = batched_per_head_rms(
                        emit,
                        &format!("{prefix}.attn_k_norm"),
                        k_packed,
                        b,
                        nkv,
                        hd,
                        rms_eps,
                        norm_offset,
                    )?;

                    let st_k = emit.flow_input(&attn_cache_input(i, "k"))?.hir_id();
                    let st_v = emit.flow_input(&attn_cache_input(i, "v"))?.hir_id();

                    let (y, k_b, v_b) = {
                        let mut gb = HirMut::new(emit.hir());
                        let q_rot = gb.rope_n(q_normed, cos, sin, hd, n_rot);
                        let k_rot = gb.rope_n(k_normed, cos, sin, hd, n_rot);
                        let q_b = gb.reshape_(q_rot, vec![bi, 1, q_dim as i64]);
                        let k_b = gb.reshape_(k_rot, vec![bi, 1, kv_w as i64]);
                        let v_b = gb.reshape_(v_packed, vec![bi, 1, kv_w as i64]);
                        let k_seq = gb.concat_(vec![st_k, k_b], 1); // [B, cap + 1, kv_w]
                        let v_seq = gb.concat_(vec![st_v, v_b], 1);
                        let factor = nh / nkv.max(1);
                        let (k_full, v_full) = if nkv > 1 || factor <= 1 {
                            (k_seq, v_seq)
                        } else {
                            (
                                repeat_kv_axis2(&mut gb, k_seq, nkv, hd, factor),
                                repeat_kv_axis2(&mut gb, v_seq, nkv, hd, factor),
                            )
                        };
                        let y_b = gb.attention(
                            q_b,
                            k_full,
                            v_full,
                            attn_mask,
                            nh,
                            hd,
                            Shape::new(&[b, 1, q_dim], f),
                        );
                        (y_b, k_b, v_b)
                    };

                    {
                        let mut sink = side_sink.lock().unwrap();
                        sink.push(k_b);
                        sink.push(v_b);
                    }

                    let gated2d = {
                        let mut gb = HirMut::new(emit.hir());
                        let y_seq = gb.reshape_(y, vec![1, bi, q_dim as i64]);
                        let g = sigmoid(&mut gb, gate_packed);
                        let gated = gb.mul(y_seq, g);
                        gb.reshape_(gated, vec![bi, q_dim as i64])
                    };
                    let out = linear(emit, &format!("{prefix}.attn_output.weight"), gated2d)?;
                    let mut gb = HirMut::new(emit.hir());
                    gb.reshape_(out, vec![1, bi, hidden as i64])
                }
            };

            let x_mid = emit_hc_combine_with(emit, branch, x, gates, hc, false);

            let gates = emit_hc_mix_with(emit, &format!("{prefix}.hc_ffn"), x_mid, hc, true, false)?;
            let branch = emit_moe_with(emit, &prefix, gates.mixed, moe, false)?;
            x = emit_hc_combine_with(emit, branch, x_mid, gates, hc, false);
        }

        let gates = emit_hc_mix_with(emit, "output_hc", x, hc, false, false)?;
        let x2d = {
            let mut gb = HirMut::new(emit.hir());
            gb.reshape_(gates.mixed, vec![bi, hidden as i64])
        };
        let logits2d = linear(emit, "output.weight", x2d)?;
        let mut gb = HirMut::new(emit.hir());
        let logits = gb.reshape_(logits2d, vec![1, bi, vocab as i64]);
        let _ = gb;
        Ok(Some(emit.wrap(logits, Shape::new(&[1, b, vocab], f))))
    });

    let built = flow.output("logits").build_with(weights, None)?;
    let extra = side_out.lock().unwrap().split_off(0);
    let built = if extra.is_empty() {
        built
    } else {
        built.with_extra_hir_outputs(extra)
    };
    Ok((built, layout))
}

/// Build a batched causal prefill graph packing `batch` sequences of up to `chunk`
/// tokens (`total = batch * chunk`) into one shared-weight forward pass.
#[allow(clippy::too_many_arguments)]
pub fn build_qwen4exp_batched_prefill_flow(
    cfg: &Qwen4ExpConfig,
    weights: &mut dyn WeightSource,
    batch: usize,
    chunk: usize,
    host_embed: bool,
) -> Result<(BuiltModel, BatchedPrefillLayout)> {
    build_qwen4exp_batched_prefill_flow_with_taps(cfg, weights, batch, chunk, &[], host_embed)
}

/// Same as [`build_qwen4exp_batched_prefill_flow`], additionally exporting
/// concatenated residual taps `[1, batch * chunk, tap_layers.len() * hidden]`
/// when `tap_layers` is non-empty.
#[allow(clippy::too_many_arguments)]
pub fn build_qwen4exp_batched_prefill_flow_with_taps(
    cfg: &Qwen4ExpConfig,
    weights: &mut dyn WeightSource,
    batch: usize,
    chunk: usize,
    tap_layers: &[usize],
    host_embed: bool,
) -> Result<(BuiltModel, BatchedPrefillLayout)> {
    cfg.validate()?;
    if batch == 0 {
        bail!("qwen4exp batched prefill: batch must be >= 1");
    }
    if chunk == 0 {
        bail!("qwen4exp batched prefill: chunk must be >= 1");
    }
    if cfg.with_mtp {
        bail!("qwen4exp batched prefill: MTP is not supported");
    }
    if !cfg.qsa_is_dense(chunk) {
        bail!(
            "qwen4exp batched prefill: chunk={chunk} exceeds dense QSA budget ({})",
            cfg.indexer_budget
        );
    }
    for &tl in tap_layers {
        if tl > cfg.num_hidden_layers {
            bail!(
                "qwen4exp batched prefill: tap layer {tl} > num_hidden_layers {}",
                cfg.num_hidden_layers
            );
        }
    }

    let f = DType::F32;
    let total = batch * chunk;
    let bi = batch as i64;
    let ci = chunk as i64;
    let ti = total as i64;
    let hidden = cfg.hidden_size;
    let rope_width = table_width(cfg);
    let hc = HcDims::from_config(cfg, total);
    let gdn = GdnDims::from_config(cfg, total);
    let moe = MoeDims::from_config(cfg, total);
    let ple = PleDims::from_config(cfg, total);
    let nh = cfg.num_attention_heads;
    let nkv = cfg.num_key_value_heads;
    let hd = cfg.head_dim;
    let q_dim = nh * hd;
    let kv_w = nkv * hd;
    let (nk, nv, n) = (gdn.n_k_heads, gdn.n_v_heads, gdn.state);
    let (key_dim, value_dim, conv_dim) = (gdn.key_dim(), gdn.value_dim(), gdn.conv_dim());
    let gdn_hist = cfg.ssm_conv_kernel - 1;
    let gdn_scan_slot = nv * n * n;
    let ple_hist = cfg.ple_conv_state_len();
    let hc_dim = cfg.hc_dim();
    let tap_layers_vec = tap_layers.to_vec();
    let tap_width = tap_layers_vec.len() * hidden;

    let mut kv_out_indices = Vec::new();
    let mut gdn_conv_padded_out_indices = Vec::new();
    let mut gdn_scan_out_indices = Vec::new();
    let mut ple_conv_padded_out_indices = Vec::new();

    let mut next_out_idx = 1usize; // 0 is logits
    for i in 0..cfg.num_hidden_layers {
        if cfg.ple_layer_index(i).is_some() {
            ple_conv_padded_out_indices.push(next_out_idx);
            next_out_idx += 1;
        }
        match cfg.layer_kind(i) {
            LayerKind::Linear => {
                gdn_conv_padded_out_indices.push(next_out_idx);
                next_out_idx += 1;
                gdn_scan_out_indices.push(next_out_idx);
                next_out_idx += 1;
            }
            LayerKind::Indexed => {
                let k_idx = next_out_idx;
                let v_idx = next_out_idx + 1;
                kv_out_indices.push((k_idx, v_idx));
                next_out_idx += 2;
            }
        }
    }
    let taps_out_index = if tap_layers_vec.is_empty() {
        None
    } else {
        Some(next_out_idx)
    };

    let layout = BatchedPrefillLayout {
        batch,
        chunk,
        vocab: cfg.vocab_size,
        kv_w,
        gdn_hist,
        gdn_conv_dim: conv_dim,
        gdn_scan_slot,
        ple_hist,
        hc_dim,
        kv_out_indices,
        gdn_conv_padded_out_indices,
        gdn_scan_out_indices,
        ple_conv_padded_out_indices,
        tap_layers: tap_layers_vec.clone(),
        tap_width,
        taps_out_index,
    };

    let mut flow = ModelFlow::new("qwen4exp_batched_prefill")
        .with_profile(CompileProfile::llama32_prefill())
        .input("input_ids", Shape::new(&[1, total], f))
        .input(ROPE_COS_INPUT, Shape::new(&[total, rope_width], f))
        .input(ROPE_SIN_INPUT, Shape::new(&[total, rope_width], f))
        .input(PAD_MASK_INPUT, Shape::new(&[batch, chunk], f))
        .input(LAST_ROW_INPUT, Shape::new(&[batch], f));

    for idx in 0..cfg.ple_layers.len() {
        flow = flow.input(
            ple_embed_input(idx),
            Shape::new(&[total, cfg.ple_embed_dim()], f),
        );
    }
    for i in 0..cfg.num_hidden_layers {
        if matches!(cfg.layer_kind(i), LayerKind::Linear) {
            flow = flow.input(
                gdn_state_input(i, "scan"),
                Shape::new(&[batch, nv, n, n], f),
            );
        }
    }
    flow = if host_embed {
        flow.embed_host(EMBED_KEY, hidden)
    } else {
        flow.embed(EMBED_KEY)
    };

    let kinds: Vec<LayerKind> = (0..cfg.num_hidden_layers)
        .map(|i| cfg.layer_kind(i))
        .collect();
    let ple_idx: Vec<Option<usize>> = (0..cfg.num_hidden_layers)
        .map(|i| cfg.ple_layer_index(i))
        .collect();
    let num_hidden_layers = cfg.num_hidden_layers;
    let n_rot = cfg.rope_dim_count;
    let rms_eps = cfg.rms_norm_eps;
    let norm_offset = cfg.rms_norm_offset;
    let gdn_conv_kernel = cfg.ssm_conv_kernel;
    let gate_sigmoid = cfg.output_gate_sigmoid;
    let vocab = cfg.vocab_size;

    let side_out: std::sync::Arc<std::sync::Mutex<Vec<HirNodeId>>> =
        std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let side_sink = std::sync::Arc::clone(&side_out);

    flow = flow.plugin_named("batched_prefill", move |emit, prev| {
        let embed = prev
            .ok_or_else(|| anyhow!("batched prefill flow needs embedding output"))?
            .hir_id();
        let cos = emit.flow_input(ROPE_COS_INPUT)?.hir_id();
        let sin = emit.flow_input(ROPE_SIN_INPUT)?.hir_id();
        let pad_mask = emit.flow_input(PAD_MASK_INPUT)?.hir_id();
        let last_row = emit.flow_input(LAST_ROW_INPUT)?.hir_id();

        let mut x = emit_hc_split(emit, embed, hc);
        let mut captured_taps: Vec<Option<HirNodeId>> = vec![None; tap_layers_vec.len()];

        for (i, kind) in kinds.iter().enumerate() {
            let prefix = format!("blk.{i}");

            if let Some(pi) = ple_idx[i] {
                let emb = emit.flow_input(&ple_embed_input(pi))?.hir_id();
                let st_zero = emit.synth_param(
                    &format!("{prefix}.ple_zero_conv_b{batch}"),
                    vec![0.0; batch * ple_hist * hc_dim],
                    Shape::new(&[batch, ple_hist, hc_dim], f),
                );
                let (out, _next_ple, padded_ple) = emit_batched_ple_chunk(
                    emit, &prefix, x, emb, ple, batch, chunk, st_zero, pad_mask,
                )?;
                x = out;
                side_sink.lock().unwrap().push(padded_ple);
            }

            let gates = emit_hc_mix_with(emit, &format!("{prefix}.hc_attn"), x, hc, true, false)?;
            for (t_idx, &tl) in tap_layers_vec.iter().enumerate() {
                if tl == i {
                    captured_taps[t_idx] = Some(gates.mixed);
                }
            }

            let branch = match kind {
                LayerKind::Linear => {
                    let x2d = {
                        let mut gb = HirMut::new(emit.hir());
                        gb.reshape_(gates.mixed, vec![ti, hidden as i64])
                    };
                    let qkv = linear(emit, &format!("{prefix}.attn_qkv.weight"), x2d)?;
                    let z = linear(emit, &format!("{prefix}.attn_gate.weight"), x2d)?;
                    let merged_ba_key = format!("{prefix}.ssm_beta_alpha.weight");
                    let (beta_pre, alpha) = if emit.weights.stored_dtype(&merged_ba_key).is_some() {
                        let ba = linear(emit, &merged_ba_key, x2d)?;
                        let mut gb = HirMut::new(emit.hir());
                        (gb.narrow_(ba, 1, 0, nv), gb.narrow_(ba, 1, nv, nv))
                    } else {
                        (
                            linear(emit, &format!("{prefix}.ssm_beta.weight"), x2d)?,
                            linear(emit, &format!("{prefix}.ssm_alpha.weight"), x2d)?,
                        )
                    };
                    let ssm_a = emit.load_param(&format!("{prefix}.ssm_a"), false)?;
                    let dt_bias = emit.load_param(&format!("{prefix}.ssm_dt.bias"), false)?;

                    let (gate_g, beta) = {
                        let mut gb = HirMut::new(emit.hir());
                        let biased = gb.add(alpha, dt_bias);
                        let sp = act(&mut gb, Activation::Softplus, biased);
                        let g = gb.mul(ssm_a, sp);
                        let bt = sigmoid(&mut gb, beta_pre);
                        let keep = gb.reshape_(pad_mask, vec![ti, 1]);
                        let g = gb.mul(g, keep);
                        let bt = gb.mul(bt, keep);
                        (
                            gb.reshape_(g, vec![bi, ci, nv as i64]),
                            gb.reshape_(bt, vec![bi, ci, nv as i64]),
                        )
                    };

                    let st_conv = emit.synth_param(
                        &format!("{prefix}.gdn_zero_conv_b{batch}"),
                        vec![0.0; batch * gdn_hist * conv_dim],
                        Shape::new(&[batch, gdn_hist, conv_dim], f),
                    );
                    let st_scan = emit.flow_input(&gdn_state_input(i, "scan"))?.hir_id();

                    let qkv_b = {
                        let mut gb = HirMut::new(emit.hir());
                        gb.reshape_(qkv, vec![bi, ci, conv_dim as i64])
                    };
                    let (conv_out, _next_conv, padded_conv) = batched_carried_conv1d_chunk(
                        emit,
                        &format!("{prefix}.ssm_conv1d.weight"),
                        qkv_b,
                        st_conv,
                        chunk,
                        conv_dim,
                        gdn_conv_kernel,
                        1,
                        false,
                    )?;
                    let (q4, k4, v4) = {
                        let mut gb = HirMut::new(emit.hir());
                        let silu = gb.silu(conv_out);
                        let q_part = gb.narrow_(silu, 2, 0, key_dim);
                        let k_part = gb.narrow_(silu, 2, key_dim, key_dim);
                        let v_part = gb.narrow_(silu, 2, 2 * key_dim, value_dim);
                        (
                            gb.reshape_(q_part, vec![bi, ci, nk as i64, n as i64]),
                            gb.reshape_(k_part, vec![bi, ci, nk as i64, n as i64]),
                            gb.reshape_(v_part, vec![bi, ci, nv as i64, n as i64]),
                        )
                    };

                    let q_l2 = batched_l2_norm(emit, &format!("{prefix}.gdn.q_l2"), q4, n, rms_eps);
                    let k_l2 = batched_l2_norm(emit, &format!("{prefix}.gdn.k_l2"), k4, n, rms_eps);
                    let (q_rep, k_rep) = {
                        let mut gb = HirMut::new(emit.hir());
                        let factor = nv / nk;
                        (
                            tile_heads_axis2(&mut gb, q_l2, factor),
                            tile_heads_axis2(&mut gb, k_l2, factor),
                        )
                    };

                    let (y_b, next_scan) = {
                        let mut gb = HirMut::new(emit.hir());
                        let out_shape = Shape::new(&[batch, chunk, nv, n], f);
                        let y = gb.gated_delta_net_carry(
                            q_rep, k_rep, v4, gate_g, beta, st_scan, n, out_shape,
                        );
                        let total_sum = gb.sum(y, vec![0, 1, 2, 3], false);
                        let zero = scalar_in(&mut gb, 0.0);
                        let one = scalar_in(&mut gb, 1.0);
                        let dep = gb.mul(total_sum, zero);
                        let keep = gb.add(one, dep);
                        (y, gb.mul(st_scan, keep))
                    };

                    {
                        let mut sink = side_sink.lock().unwrap();
                        sink.push(padded_conv);
                        sink.push(next_scan);
                    }

                    let ssm_norm = rms_gamma(emit, &format!("{prefix}.ssm_norm.weight"), n, false)?;
                    let ssm_zb = emit.synth_zeros(&format!("{prefix}.ssm_norm.zb"), n);
                    let flat = {
                        let gate_kind = if gate_sigmoid {
                            Activation::Sigmoid
                        } else {
                            Activation::Silu
                        };
                        let mut gb = HirMut::new(emit.hir());
                        let y_seq = gb.reshape_(y_b, vec![1, ti, nv as i64, n as i64]);
                        let normed = gb.rms_norm(y_seq, ssm_norm, ssm_zb, rms_eps);
                        let z4 = gb.reshape_(z, vec![1, ti, nv as i64, n as i64]);
                        let g = act(&mut gb, gate_kind, z4);
                        let gated = gb.mul(normed, g);
                        gb.reshape_(gated, vec![ti, value_dim as i64])
                    };
                    let out = linear(emit, &format!("{prefix}.ssm_out.weight"), flat)?;
                    let mut gb = HirMut::new(emit.hir());
                    gb.reshape_(out, vec![1, ti, hidden as i64])
                }
                LayerKind::Indexed => {
                    let x2d = {
                        let mut gb = HirMut::new(emit.hir());
                        gb.reshape_(gates.mixed, vec![ti, hidden as i64])
                    };
                    let q_gate = linear(emit, &format!("{prefix}.attn_q.weight"), x2d)?;
                    let k_proj = linear(emit, &format!("{prefix}.attn_k.weight"), x2d)?;
                    let v_proj = linear(emit, &format!("{prefix}.attn_v.weight"), x2d)?;

                    let (q_packed, gate_packed, k_packed, v_packed) = {
                        let mut gb = HirMut::new(emit.hir());
                        let qg = gb.reshape_(q_gate, vec![1, ti, nh as i64, 2 * hd as i64]);
                        let q = gb.narrow_(qg, 3, 0, hd);
                        let g = gb.narrow_(qg, 3, hd, hd);
                        (
                            gb.reshape_(q, vec![1, ti, q_dim as i64]),
                            gb.reshape_(g, vec![1, ti, q_dim as i64]),
                            gb.reshape_(k_proj, vec![1, ti, kv_w as i64]),
                            gb.reshape_(v_proj, vec![1, ti, kv_w as i64]),
                        )
                    };

                    let q_normed = batched_per_head_rms(
                        emit,
                        &format!("{prefix}.attn_q_norm"),
                        q_packed,
                        total,
                        nh,
                        hd,
                        rms_eps,
                        norm_offset,
                    )?;
                    let k_normed = batched_per_head_rms(
                        emit,
                        &format!("{prefix}.attn_k_norm"),
                        k_packed,
                        total,
                        nkv,
                        hd,
                        rms_eps,
                        norm_offset,
                    )?;

                    let (y, k_b, v_b) = {
                        let mut gb = HirMut::new(emit.hir());
                        let q_rot = gb.rope_n(q_normed, cos, sin, hd, n_rot);
                        let k_rot = gb.rope_n(k_normed, cos, sin, hd, n_rot);
                        let q_b = gb.reshape_(q_rot, vec![bi, ci, q_dim as i64]);
                        let k_b = gb.reshape_(k_rot, vec![bi, ci, kv_w as i64]);
                        let v_b = gb.reshape_(v_packed, vec![bi, ci, kv_w as i64]);
                        let factor = nh / nkv.max(1);
                        let (k_full, v_full) = if nkv > 1 || factor <= 1 {
                            (k_b, v_b)
                        } else {
                            (
                                repeat_kv_axis2(&mut gb, k_b, nkv, hd, factor),
                                repeat_kv_axis2(&mut gb, v_b, nkv, hd, factor),
                            )
                        };
                        let y_b = gb.add_node(
                            Op::Attention {
                                num_heads: nh,
                                head_dim: hd,
                                v_head_dim: None,
                                mask_kind: MaskKind::Causal,
                                score_scale: None,
                                attn_logit_softcap: None,
                            },
                            vec![q_b, k_full, v_full],
                            Shape::new(&[batch, chunk, q_dim], f),
                        );
                        (y_b, k_b, v_b)
                    };

                    {
                        let mut sink = side_sink.lock().unwrap();
                        sink.push(k_b);
                        sink.push(v_b);
                    }

                    let gated2d = {
                        let mut gb = HirMut::new(emit.hir());
                        let y_seq = gb.reshape_(y, vec![1, ti, q_dim as i64]);
                        let g = sigmoid(&mut gb, gate_packed);
                        let gated = gb.mul(y_seq, g);
                        gb.reshape_(gated, vec![ti, q_dim as i64])
                    };
                    let out = linear(emit, &format!("{prefix}.attn_output.weight"), gated2d)?;
                    let mut gb = HirMut::new(emit.hir());
                    gb.reshape_(out, vec![1, ti, hidden as i64])
                }
            };

            let x_mid = emit_hc_combine_with(emit, branch, x, gates, hc, false);

            let gates = emit_hc_mix_with(emit, &format!("{prefix}.hc_ffn"), x_mid, hc, true, false)?;
            let branch = emit_moe_with(emit, &prefix, gates.mixed, moe, false)?;
            x = emit_hc_combine_with(emit, branch, x_mid, gates, hc, false);
        }

        let gates = emit_hc_mix_with(emit, "output_hc", x, hc, false, false)?;
        for (t_idx, &tl) in tap_layers_vec.iter().enumerate() {
            if tl == num_hidden_layers {
                captured_taps[t_idx] = Some(gates.mixed);
            }
        }
        let x2d = {
            let mut gb = HirMut::new(emit.hir());
            gb.reshape_(gates.mixed, vec![ti, hidden as i64])
        };
        let proj_in = {
            let mut gb = HirMut::new(emit.hir());
            gb.gather_(x2d, last_row, 0)
        };
        let logits2d = linear(emit, "output.weight", proj_in)?;
        if !tap_layers_vec.is_empty() {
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
            side_sink.lock().unwrap().push(taps);
        }
        let mut gb = HirMut::new(emit.hir());
        let logits = gb.reshape_(logits2d, vec![1, bi, vocab as i64]);
        let _ = gb;
        Ok(Some(emit.wrap(logits, Shape::new(&[1, batch, vocab], f))))
    });

    let built = flow.output("logits").build_with(weights, None)?;
    let extra = side_out.lock().unwrap().split_off(0);
    let built = if extra.is_empty() {
        built
    } else {
        built.with_extra_hir_outputs(extra)
    };
    Ok((built, layout))
}

/// Build a fused batched speculative-verify graph (`B = max_batch`, `seq = block_k`)
/// using the batched `qwen4_gdn_lazy_ring_fused3` kernel for O(1) per-slot GDN
/// commit/rollback, 4D `MaskKind::Bias` `[B, nh, K, cap + K]` attention masks,
/// and optional residual tap capture (`tap_layers`, matching `decode.rs` conventions).
#[allow(clippy::too_many_arguments)]
pub fn build_qwen4exp_batched_verify_flow(
    cfg: &Qwen4ExpConfig,
    weights: &mut dyn WeightSource,
    max_batch: usize,
    block_k: usize,
    cap: usize,
    tap_layers: &[usize],
    host_embed: bool,
    argmax_logits: bool,
    use_kv_attend: bool,
) -> Result<(BuiltModel, BatchedVerifyLayout)> {
    cfg.validate()?;
    if max_batch == 0 {
        bail!("qwen4exp batched verify: max_batch must be >= 1");
    }
    if block_k == 0 || block_k > 8 {
        bail!("qwen4exp batched verify: block_k={block_k} must be in 1..=8");
    }
    if cap == 0 || !cfg.qsa_is_dense(cap + block_k) {
        bail!(
            "qwen4exp batched verify: cap={cap} + block_k={block_k} exceeds dense QSA budget ({})",
            cfg.indexer_budget
        );
    }
    if cfg.with_mtp {
        bail!("qwen4exp batched verify: MTP is not supported");
    }
    for &tl in tap_layers {
        if tl > cfg.num_hidden_layers {
            bail!(
                "qwen4exp batched verify: tap layer {tl} > num_hidden_layers {}",
                cfg.num_hidden_layers
            );
        }
    }

    ensure_qwen4_fused_ops_registered();

    let f = DType::F32;
    let total = max_batch * block_k;
    let bi = max_batch as i64;
    let ki = block_k as i64;
    let ti = total as i64;
    let hidden = cfg.hidden_size;
    let rope_width = table_width(cfg);
    let hc = HcDims::from_config(cfg, total);
    let gdn = GdnDims::from_config(cfg, total);
    let moe = MoeDims::from_config(cfg, total);
    let ple = PleDims::from_config(cfg, total);
    let nh = cfg.num_attention_heads;
    let nkv = cfg.num_key_value_heads;
    let hd = cfg.head_dim;
    let q_dim = nh * hd;
    let kv_w = nkv * hd;
    let (nk, nv, n) = (gdn.n_k_heads, gdn.n_v_heads, gdn.state);
    let (key_dim, value_dim, conv_dim) = (gdn.key_dim(), gdn.value_dim(), gdn.conv_dim());
    let gdn_conv_ring_slots = GDN_CONV_RING_SLOTS;
    let gdn_scan_ring_slots = GDN_SCAN_RING_SLOTS;
    let gdn_ring_stride = 2 * nv * n + nv;
    let gdn_scan_slot = nv * n * n;
    let ple_hist = cfg.ple_conv_state_len();
    let hc_dim = cfg.hc_dim();
    let tap_layers_vec = tap_layers.to_vec();
    let tap_width = tap_layers_vec.len() * hidden;

    let mut kv_out_indices = Vec::new();
    let mut ple_conv_padded_out_indices = Vec::new();
    let mut next_out_idx = 1usize; // 0 is logits/argmax
    for i in 0..cfg.num_hidden_layers {
        if cfg.ple_layer_index(i).is_some() {
            ple_conv_padded_out_indices.push(next_out_idx);
            next_out_idx += 1;
        }
        if matches!(cfg.layer_kind(i), LayerKind::Indexed) {
            kv_out_indices.push((next_out_idx, next_out_idx + 1));
            next_out_idx += 2;
        }
    }
    let taps_out_index = if tap_layers_vec.is_empty() {
        None
    } else {
        Some(next_out_idx)
    };

    let layout = BatchedVerifyLayout {
        max_batch,
        block_k,
        cap,
        vocab: cfg.vocab_size,
        num_heads: nh,
        kv_w,
        gdn_conv_ring_slots,
        gdn_scan_ring_slots,
        gdn_conv_dim: conv_dim,
        gdn_ring_stride,
        gdn_scan_slot,
        ple_hist,
        hc_dim,
        tap_layers: tap_layers_vec.clone(),
        tap_width,
        argmax_logits,
        use_kv_attend,
        taps_out_index,
        kv_out_indices,
        ple_conv_padded_out_indices,
    };

    let mut flow = ModelFlow::new("qwen4exp_batched_verify")
        .with_profile(CompileProfile::llama32_decode())
        .input("input_ids", Shape::new(&[1, total], f))
        .input(ROPE_COS_INPUT, Shape::new(&[total, rope_width], f))
        .input(ROPE_SIN_INPUT, Shape::new(&[total, rope_width], f))
        .input(PAD_MASK_INPUT, Shape::new(&[max_batch, block_k], f));
    flow = if use_kv_attend {
        flow.input(ATTN_CTRL_INPUT, Shape::new(&[max_batch * 2], f))
    } else {
        flow.input(
            ATTN_MASK_INPUT,
            Shape::new(&[max_batch, nh, block_k, cap + block_k], f),
        )
    };
    flow = flow.input(GDN_RING_CTRL_INPUT, Shape::new(&[max_batch * 5], f));

    for idx in 0..cfg.ple_layers.len() {
        flow = flow.input(
            ple_embed_input(idx),
            Shape::new(&[total, cfg.ple_embed_dim()], f),
        );
    }
    for i in 0..cfg.num_hidden_layers {
        if cfg.ple_layer_index(i).is_some() {
            flow = flow.input(
                ple_state_input(i),
                Shape::new(&[max_batch, ple_hist, hc_dim], f),
            );
        }
        match cfg.layer_kind(i) {
            LayerKind::Linear => {
                flow = flow.input(
                    gdn_state_input(i, "conv"),
                    Shape::new(&[max_batch, gdn_conv_ring_slots, conv_dim], f),
                );
                flow = flow.input(
                    gdn_state_input(i, "ring"),
                    Shape::new(&[max_batch, gdn_scan_ring_slots, gdn_ring_stride], f),
                );
            }
            LayerKind::Indexed => {
                flow = flow.input(attn_cache_input(i, "k"), Shape::new(&[max_batch, cap, kv_w], f));
                flow = flow.input(attn_cache_input(i, "v"), Shape::new(&[max_batch, cap, kv_w], f));
            }
        }
    }
    flow = if host_embed {
        flow.embed_host(EMBED_KEY, hidden)
    } else {
        flow.embed(EMBED_KEY)
    };

    let kinds: Vec<LayerKind> = (0..cfg.num_hidden_layers)
        .map(|i| cfg.layer_kind(i))
        .collect();
    let ple_idx: Vec<Option<usize>> = (0..cfg.num_hidden_layers)
        .map(|i| cfg.ple_layer_index(i))
        .collect();
    let num_hidden_layers = cfg.num_hidden_layers;
    let n_rot = cfg.rope_dim_count;
    let rms_eps = cfg.rms_norm_eps;
    let norm_offset = cfg.rms_norm_offset;
    let gdn_conv_kernel = cfg.ssm_conv_kernel;
    let gate_sigmoid = cfg.output_gate_sigmoid;
    let vocab = cfg.vocab_size;

    let side_out: std::sync::Arc<std::sync::Mutex<Vec<HirNodeId>>> =
        std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let side_sink = std::sync::Arc::clone(&side_out);

    flow = flow.plugin_named("batched_verify", move |emit, prev| {
        let embed = prev
            .ok_or_else(|| anyhow!("batched verify flow needs embedding output"))?
            .hir_id();
        let cos = emit.flow_input(ROPE_COS_INPUT)?.hir_id();
        let sin = emit.flow_input(ROPE_SIN_INPUT)?.hir_id();
        let pad_mask = emit.flow_input(PAD_MASK_INPUT)?.hir_id();
        let attn_mask_or_ctrl = emit
            .flow_input(if use_kv_attend {
                ATTN_CTRL_INPUT
            } else {
                ATTN_MASK_INPUT
            })?
            .hir_id();
        let gdn_ctrl = emit.flow_input(GDN_RING_CTRL_INPUT)?.hir_id();

        let mut x = emit_hc_split(emit, embed, hc);
        let mut captured_taps: Vec<Option<HirNodeId>> = vec![None; tap_layers_vec.len()];

        for (i, kind) in kinds.iter().enumerate() {
            let prefix = format!("blk.{i}");

            if let Some(pi) = ple_idx[i] {
                let emb = emit.flow_input(&ple_embed_input(pi))?.hir_id();
                let st_ple = emit.flow_input(&ple_state_input(i))?.hir_id();
                let (out, _next_ple, padded_ple) = emit_batched_ple_chunk(
                    emit, &prefix, x, emb, ple, max_batch, block_k, st_ple, pad_mask,
                )?;
                x = out;
                side_sink.lock().unwrap().push(padded_ple);
            }

            let gates = emit_hc_mix_with(emit, &format!("{prefix}.hc_attn"), x, hc, true, false)?;
            for (t_idx, &tl) in tap_layers_vec.iter().enumerate() {
                if tl == i {
                    captured_taps[t_idx] = Some(gates.mixed);
                }
            }

            let branch = match kind {
                LayerKind::Linear => {
                    let x2d = {
                        let mut gb = HirMut::new(emit.hir());
                        gb.reshape_(gates.mixed, vec![ti, hidden as i64])
                    };
                    let qkv = linear(emit, &format!("{prefix}.attn_qkv.weight"), x2d)?;
                    let z = linear(emit, &format!("{prefix}.attn_gate.weight"), x2d)?;
                    let merged_ba_key = format!("{prefix}.ssm_beta_alpha.weight");
                    let (beta_pre, alpha) = if emit.weights.stored_dtype(&merged_ba_key).is_some() {
                        let ba = linear(emit, &merged_ba_key, x2d)?;
                        let mut gb = HirMut::new(emit.hir());
                        (gb.narrow_(ba, 1, 0, nv), gb.narrow_(ba, 1, nv, nv))
                    } else {
                        (
                            linear(emit, &format!("{prefix}.ssm_beta.weight"), x2d)?,
                            linear(emit, &format!("{prefix}.ssm_alpha.weight"), x2d)?,
                        )
                    };
                    let ssm_a = emit.load_param(&format!("{prefix}.ssm_a"), false)?;
                    let dt_bias = emit.load_param(&format!("{prefix}.ssm_dt.bias"), false)?;
                    let conv_w = emit.load_param(&format!("{prefix}.ssm_conv1d.weight"), false)?;

                    let (gate_g, beta) = {
                        let mut gb = HirMut::new(emit.hir());
                        let biased = gb.add(alpha, dt_bias);
                        let sp = act(&mut gb, Activation::Softplus, biased);
                        let g = gb.mul(ssm_a, sp);
                        let bt = sigmoid(&mut gb, beta_pre);
                        let keep = gb.reshape_(pad_mask, vec![ti, 1]);
                        let g = gb.mul(g, keep);
                        let bt = gb.mul(bt, keep);
                        (
                            gb.reshape_(g, vec![bi, ki, nv as i64]),
                            gb.reshape_(bt, vec![bi, ki, nv as i64]),
                        )
                    };

                    let conv_ring = emit.flow_input(&gdn_state_input(i, "conv"))?.hir_id();
                    let gdn_ring = emit.flow_input(&gdn_state_input(i, "ring"))?.hir_id();
                    let st_scan = emit.synth_param(
                        &gdn_state_input(i, "scan"),
                        vec![0.0; max_batch * gdn_scan_slot],
                        Shape::new(&[max_batch, nv, n, n], f),
                    );

                    let qkv_b = {
                        let mut gb = HirMut::new(emit.hir());
                        gb.reshape_(qkv, vec![bi, ki, conv_dim as i64])
                    };
                    let conv_raw = {
                        let mut conv_attrs = Vec::with_capacity(24);
                        for v in [
                            block_k,
                            conv_dim,
                            gdn_conv_kernel,
                            1usize,
                            0usize,
                            gdn_conv_ring_slots,
                        ] {
                            conv_attrs.extend_from_slice(&(v as u32).to_le_bytes());
                        }
                        let mut gb = HirMut::new(emit.hir());
                        gb.add_node(
                            Op::Custom {
                                name: OP_CARRIED_CONV1D_RING.to_string(),
                                num_inputs: 4,
                                attrs: conv_attrs,
                            },
                            vec![qkv_b, conv_ring, conv_w, gdn_ctrl],
                            Shape::new(&[max_batch, block_k, conv_dim], f),
                        )
                    };
                    let (q4, k4, v4) = {
                        let mut gb = HirMut::new(emit.hir());
                        let silu = gb.silu(conv_raw);
                        let q_part = gb.narrow_(silu, 2, 0, key_dim);
                        let k_part = gb.narrow_(silu, 2, key_dim, key_dim);
                        let v_part = gb.narrow_(silu, 2, 2 * key_dim, value_dim);
                        (
                            gb.reshape_(q_part, vec![bi, ki, nk as i64, n as i64]),
                            gb.reshape_(k_part, vec![bi, ki, nk as i64, n as i64]),
                            gb.reshape_(v_part, vec![bi, ki, nv as i64, n as i64]),
                        )
                    };

                    let q_l2 = batched_l2_norm(emit, &format!("{prefix}.gdn.q_l2"), q4, n, rms_eps);
                    let k_l2 = batched_l2_norm(emit, &format!("{prefix}.gdn.k_l2"), k4, n, rms_eps);
                    let (q_rep, k_rep) = {
                        let mut gb = HirMut::new(emit.hir());
                        let factor = nv / nk;
                        (
                            tile_heads_axis2(&mut gb, q_l2, factor),
                            tile_heads_axis2(&mut gb, k_l2, factor),
                        )
                    };

                    let y_b = {
                        let mut gdn_attrs = Vec::with_capacity(12);
                        for v in [n, gdn_conv_ring_slots, gdn_scan_ring_slots] {
                            gdn_attrs.extend_from_slice(&(v as u32).to_le_bytes());
                        }
                        let mut gb = HirMut::new(emit.hir());
                        gb.add_node(
                            Op::Custom {
                                name: OP_GDN_LAZY.to_string(),
                                num_inputs: 8,
                                attrs: gdn_attrs,
                            },
                            vec![q_rep, k_rep, v4, gate_g, beta, st_scan, gdn_ring, gdn_ctrl],
                            Shape::new(&[max_batch, block_k, nv, n], f),
                        )
                    };

                    let ssm_norm = rms_gamma(emit, &format!("{prefix}.ssm_norm.weight"), n, false)?;
                    let ssm_zb = emit.synth_zeros(&format!("{prefix}.ssm_norm.zb"), n);
                    let flat = {
                        let gate_kind = if gate_sigmoid {
                            Activation::Sigmoid
                        } else {
                            Activation::Silu
                        };
                        let mut gb = HirMut::new(emit.hir());
                        let y_seq = gb.reshape_(y_b, vec![1, ti, nv as i64, n as i64]);
                        let normed = gb.rms_norm(y_seq, ssm_norm, ssm_zb, rms_eps);
                        let z4 = gb.reshape_(z, vec![1, ti, nv as i64, n as i64]);
                        let g = act(&mut gb, gate_kind, z4);
                        let gated = gb.mul(normed, g);
                        gb.reshape_(gated, vec![ti, value_dim as i64])
                    };
                    let out = linear(emit, &format!("{prefix}.ssm_out.weight"), flat)?;
                    let mut gb = HirMut::new(emit.hir());
                    gb.reshape_(out, vec![1, ti, hidden as i64])
                }
                LayerKind::Indexed => {
                    let x2d = {
                        let mut gb = HirMut::new(emit.hir());
                        gb.reshape_(gates.mixed, vec![ti, hidden as i64])
                    };
                    let q_gate = linear(emit, &format!("{prefix}.attn_q.weight"), x2d)?;
                    let k_proj = linear(emit, &format!("{prefix}.attn_k.weight"), x2d)?;
                    let v_proj = linear(emit, &format!("{prefix}.attn_v.weight"), x2d)?;

                    let (q_packed, gate_packed, k_packed, v_packed) = {
                        let mut gb = HirMut::new(emit.hir());
                        let qg = gb.reshape_(q_gate, vec![1, ti, nh as i64, 2 * hd as i64]);
                        let q = gb.narrow_(qg, 3, 0, hd);
                        let g = gb.narrow_(qg, 3, hd, hd);
                        (
                            gb.reshape_(q, vec![1, ti, q_dim as i64]),
                            gb.reshape_(g, vec![1, ti, q_dim as i64]),
                            gb.reshape_(k_proj, vec![1, ti, kv_w as i64]),
                            gb.reshape_(v_proj, vec![1, ti, kv_w as i64]),
                        )
                    };

                    let q_normed = batched_per_head_rms(
                        emit,
                        &format!("{prefix}.attn_q_norm"),
                        q_packed,
                        total,
                        nh,
                        hd,
                        rms_eps,
                        norm_offset,
                    )?;
                    let k_normed = batched_per_head_rms(
                        emit,
                        &format!("{prefix}.attn_k_norm"),
                        k_packed,
                        total,
                        nkv,
                        hd,
                        rms_eps,
                        norm_offset,
                    )?;

                    let st_k = emit.flow_input(&attn_cache_input(i, "k"))?.hir_id();
                    let st_v = emit.flow_input(&attn_cache_input(i, "v"))?.hir_id();

                    let (y, k_b, v_b) = {
                        let mut gb = HirMut::new(emit.hir());
                        let q_rot = gb.rope_n(q_normed, cos, sin, hd, n_rot);
                        let k_rot = gb.rope_n(k_normed, cos, sin, hd, n_rot);
                        let q_b = gb.reshape_(q_rot, vec![bi, ki, q_dim as i64]);
                        let k_b = gb.reshape_(k_rot, vec![bi, ki, kv_w as i64]);
                        let v_b = gb.reshape_(v_packed, vec![bi, ki, kv_w as i64]);
                        let y_b = if use_kv_attend {
                            let scale = 1.0_f32 / (hd as f32).sqrt();
                            let mut a_attrs = Vec::with_capacity(48);
                            a_attrs.extend_from_slice(&(nh as u32).to_le_bytes());
                            a_attrs.extend_from_slice(&(nkv as u32).to_le_bytes());
                            a_attrs.extend_from_slice(&(block_k as u32).to_le_bytes());
                            a_attrs.extend_from_slice(&(hd as u32).to_le_bytes());
                            a_attrs.extend_from_slice(&1u32.to_le_bytes());
                            a_attrs.extend_from_slice(&1u32.to_le_bytes());
                            a_attrs.extend_from_slice(&0u32.to_le_bytes());
                            a_attrs.extend_from_slice(&0u32.to_le_bytes());
                            a_attrs.extend_from_slice(&((cap + block_k) as u32).to_le_bytes());
                            a_attrs.extend_from_slice(&scale.to_le_bytes());
                            a_attrs.extend_from_slice(&(max_batch as u32).to_le_bytes());
                            a_attrs.extend_from_slice(&(cap as u32).to_le_bytes());
                            gb.add_node(
                                Op::Custom {
                                    name: OP_KV_Q8_ATTEND.to_string(),
                                    num_inputs: 8,
                                    attrs: a_attrs,
                                },
                                vec![q_b, st_k, st_v, k_b, v_b, q_b, q_b, attn_mask_or_ctrl],
                                Shape::new(&[max_batch, block_k, q_dim], f),
                            )
                        } else {
                            let k_seq = gb.concat_(vec![st_k, k_b], 1); // [B, cap + K, kv_w]
                            let v_seq = gb.concat_(vec![st_v, v_b], 1);
                            let factor = nh / nkv.max(1);
                            let (k_full, v_full) = if nkv > 1 || factor <= 1 {
                                (k_seq, v_seq)
                            } else {
                                (
                                    repeat_kv_axis2(&mut gb, k_seq, nkv, hd, factor),
                                    repeat_kv_axis2(&mut gb, v_seq, nkv, hd, factor),
                                )
                            };
                            gb.add_node(
                                Op::Attention {
                                    num_heads: nh,
                                    head_dim: hd,
                                    v_head_dim: None,
                                    mask_kind: MaskKind::Bias,
                                    score_scale: None,
                                    attn_logit_softcap: None,
                                },
                                vec![q_b, k_full, v_full, attn_mask_or_ctrl],
                                Shape::new(&[max_batch, block_k, q_dim], f),
                            )
                        };
                        (y_b, k_b, v_b)
                    };

                    {
                        let mut sink = side_sink.lock().unwrap();
                        sink.push(k_b);
                        sink.push(v_b);
                    }

                    let gated2d = {
                        let mut gb = HirMut::new(emit.hir());
                        let y_seq = gb.reshape_(y, vec![1, ti, q_dim as i64]);
                        let g = sigmoid(&mut gb, gate_packed);
                        let gated = gb.mul(y_seq, g);
                        gb.reshape_(gated, vec![ti, q_dim as i64])
                    };
                    let out = linear(emit, &format!("{prefix}.attn_output.weight"), gated2d)?;
                    let mut gb = HirMut::new(emit.hir());
                    gb.reshape_(out, vec![1, ti, hidden as i64])
                }
            };

            let x_mid = emit_hc_combine_with(emit, branch, x, gates, hc, false);

            let gates = emit_hc_mix_with(emit, &format!("{prefix}.hc_ffn"), x_mid, hc, true, false)?;
            let moe_pad = (use_kv_attend && !rlx_ir::env::flag("RLX_BATCHED_VERIFY_NO_MOE_PAD_MASK"))
                .then_some(pad_mask);
            let branch = emit_moe_with_pad_mask(emit, &prefix, gates.mixed, moe, false, moe_pad)?;
            x = emit_hc_combine_with(emit, branch, x_mid, gates, hc, false);
        }

        let gates = emit_hc_mix_with(emit, "output_hc", x, hc, false, false)?;
        for (t_idx, &tl) in tap_layers_vec.iter().enumerate() {
            if tl == num_hidden_layers {
                captured_taps[t_idx] = Some(gates.mixed);
            }
        }
        let x2d = {
            let mut gb = HirMut::new(emit.hir());
            gb.reshape_(gates.mixed, vec![ti, hidden as i64])
        };
        let logits2d = linear(emit, "output.weight", x2d)?;
        let out_shape = if argmax_logits {
            Shape::new(&[1, total], f)
        } else {
            Shape::new(&[1, total, vocab], f)
        };
        let head = {
            let mut gb = HirMut::new(emit.hir());
            if argmax_logits {
                let top1 = gb.add_node(Op::TopK { k: 1 }, vec![logits2d], Shape::new(&[total, 1], f));
                gb.reshape_(top1, vec![1, ti])
            } else {
                gb.reshape_(logits2d, vec![1, ti, vocab as i64])
            }
        };
        if !tap_layers_vec.is_empty() {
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
            side_sink.lock().unwrap().push(taps);
        }
        Ok(Some(emit.wrap(head, out_shape)))
    });

    let built = flow.output("logits").build_with(weights, None)?;
    let extra = side_out.lock().unwrap().split_off(0);
    let built = if extra.is_empty() {
        built
    } else {
        built.with_extra_hir_outputs(extra)
    };
    Ok((built, layout))
}

/// Output of one slot from [`Qwen4BatchedVerifyRunner::verify_step_slots`].
#[derive(Debug, Clone)]
pub struct BatchedVerifyOut {
    /// Length `real * vocab` when `!argmax_logits`, else `real` token IDs as `f32`.
    pub logits_or_toks: Vec<f32>,
    /// Length `real * tap_width` when `tap_layers` is non-empty, else empty.
    pub taps: Vec<f32>,
    pub real: usize,
}

#[derive(Clone)]
struct VerifySlotState {
    seq_id: u64,
    pos: usize,
    mrope_pos: usize,
    ngram_history: Vec<u32>,
    gdn_conv_write: usize,
    gdn_state_base: usize,
    gdn_unflushed: usize,
    pending_toks: Vec<u32>,
}

/// Fused batched speculative-verify runner (`B = max_batch`, `seq = block_k`)
/// backed by GPU-resident KV/PLE handles and batched lazy GDN rings.
pub struct Qwen4BatchedVerifyRunner {
    cfg: Qwen4ExpConfig,
    verify: CompiledGraph,
    layout: BatchedVerifyLayout,
    names: DecodeNames,
    embed_host: Option<std::sync::Arc<Vec<f32>>>,
    ple: Option<Box<dyn PleRowSource + Send>>,
    ple_modules: Vec<usize>,
    ple_hashes: Vec<PleHash>,
    max_ngram: usize,
    slots: Vec<Option<VerifySlotState>>,
    ids_buf: Vec<f32>,
    emb_buf: Vec<f32>,
    cos_buf: Vec<f32>,
    sin_buf: Vec<f32>,
    pad_buf: Vec<f32>,
    mask_buf: Vec<f32>,
    attn_ctrl_buf: Vec<f32>,
    ctrl_buf: Vec<f32>,
    ple_bufs: Vec<Vec<f32>>,
}

impl Qwen4BatchedVerifyRunner {
    #[allow(clippy::too_many_arguments)]
    pub fn from_sources(
        cfg: Qwen4ExpConfig,
        verify_weights: &mut dyn WeightSource,
        max_batch: usize,
        block_k: usize,
        cap: usize,
        tap_layers: &[usize],
        host_embed: bool,
        argmax_logits: bool,
        device: Device,
    ) -> Result<Self> {
        let use_kv_attend = matches!(device, Device::Metal)
            && !rlx_ir::env::flag("RLX_BATCHED_VERIFY_NO_KV_ATTEND");
        let (built, layout) = build_qwen4exp_batched_verify_flow(
            &cfg,
            verify_weights,
            max_batch,
            block_k,
            cap,
            tap_layers,
            host_embed,
            argmax_logits,
            use_kv_attend,
        )?;
        let mut verify = compile_built(built, device)?;
        let names = DecodeNames::new(&cfg);
        if device != Device::Metal {
            bail!("qwen4exp batched verify: lazy GDN ring currently requires Device::Metal");
        }
        for ai in 0..names.attn.len() {
            if !verify.bind_gpu_handle_zeroed(&names.attn[ai][0])
                || !verify.bind_gpu_handle_zeroed(&names.attn[ai][1])
            {
                bail!("qwen4exp batched verify: bind_gpu_handle_zeroed failed on attn {ai}");
            }
        }
        for gi in 0..names.gdn.len() {
            if !verify.bind_gpu_handle_zeroed(&names.gdn[gi][0])
                || !verify.bind_gpu_handle_zeroed(&names.gdn_ring[gi])
            {
                bail!("qwen4exp batched verify: bind_gpu_handle_zeroed failed on gdn {gi}");
            }
        }
        for pi in 0..names.ple.len() {
            if !verify.bind_gpu_handle_zeroed(&names.ple[pi]) {
                bail!("qwen4exp batched verify: bind_gpu_handle_zeroed failed on ple {pi}");
            }
        }
        let ple_modules: Vec<usize> = (0..cfg.num_hidden_layers)
            .filter_map(|l| cfg.ple_layer_index(l))
            .collect();
        let ple_hashes: Vec<PleHash> = ple_modules
            .iter()
            .map(|&pi| PleHash::derive(&cfg, pi))
            .collect();
        let max_ngram = ple_hashes.iter().map(|h| h.ngram_size).max().unwrap_or(1);
        let total = max_batch * block_k;
        let rope_w = table_width(&cfg);
        let ple_bufs = (0..ple_modules.len())
            .map(|_| vec![0.0f32; total * cfg.ple_embed_dim()])
            .collect();
        Ok(Self {
            embed_host: None,
            ple: None,
            ple_modules,
            ple_hashes,
            max_ngram,
            slots: vec![None; max_batch],
            ids_buf: vec![0.0f32; total],
            emb_buf: if host_embed {
                vec![0.0f32; total * cfg.hidden_size]
            } else {
                Vec::new()
            },
            cos_buf: vec![0.0f32; total * rope_w],
            sin_buf: vec![0.0f32; total * rope_w],
            pad_buf: vec![0.0f32; total],
            mask_buf: if layout.use_kv_attend {
                Vec::new()
            } else {
                vec![-1.0e9f32; max_batch * cfg.num_attention_heads * block_k * (cap + block_k)]
            },
            attn_ctrl_buf: if layout.use_kv_attend {
                vec![0.0f32; max_batch * 2]
            } else {
                Vec::new()
            },
            ctrl_buf: vec![0.0f32; max_batch * 5],
            ple_bufs,
            cfg,
            verify,
            layout,
            names,
        })
    }

    pub fn with_embed_host(mut self, embed_host: std::sync::Arc<Vec<f32>>) -> Self {
        self.embed_host = Some(embed_host);
        self
    }

    pub fn with_ple_rows(mut self, rows: Box<dyn PleRowSource + Send>) -> Self {
        self.ple = Some(rows);
        self
    }

    pub fn layout(&self) -> &BatchedVerifyLayout {
        &self.layout
    }

    fn find_slot(&self, seq_id: u64) -> Option<usize> {
        self.slots
            .iter()
            .position(|s| s.as_ref().is_some_and(|st| st.seq_id == seq_id))
    }

    /// Initialize an empty (or existing) slot directly from zeroed state so
    /// callers can drive prompt chunks or synthetic verify rounds directly.
    pub fn reset_slot(&mut self, seq_id: u64) -> Result<usize> {
        let b = if let Some(existing) = self.find_slot(seq_id) {
            existing
        } else {
            self.slots
                .iter()
                .position(Option::is_none)
                .ok_or_else(|| {
                    anyhow!(
                        "qwen4exp batched verify: all {} slots are occupied",
                        self.layout.max_batch
                    )
                })?
        };
        let hist = self.cfg.ssm_conv_kernel - 1;
        let b_max = self.layout.max_batch;
        let conv_slot = self.layout.gdn_conv_ring_slots * self.layout.gdn_conv_dim;
        let ring_slot = self.layout.gdn_scan_ring_slots * self.layout.gdn_ring_stride;
        let scan_slot = self.layout.gdn_scan_slot;
        let ple_slot = self.layout.ple_hist * self.layout.hc_dim;
        let attn_slot = self.layout.cap * self.layout.kv_w;
        let n_attn = self.names.attn.len();
        let n_gdn = self.names.gdn.len();
        let n_ple = self.names.ple.len();

        let z_scan = vec![0.0f32; scan_slot];
        for gi in 0..n_gdn {
            if !self.verify.set_param_range(
                &self.names.gdn[gi][1],
                b * scan_slot * 4,
                f32_slice_as_bytes(&z_scan),
            ) {
                bail!("qwen4exp batched verify: reset_slot failed on gdn scan {gi} slot {b}");
            }
        }
        let mut items: Vec<(&str, usize)> = Vec::with_capacity(n_attn * 2 + n_gdn * 2 + n_ple);
        for ai in 0..n_attn {
            items.push((&self.names.attn[ai][0], b_max * attn_slot));
            items.push((&self.names.attn[ai][1], b_max * attn_slot));
        }
        for gi in 0..n_gdn {
            items.push((&self.names.gdn[gi][0], b_max * conv_slot));
            items.push((&self.names.gdn_ring[gi], b_max * ring_slot));
        }
        for pi in 0..n_ple {
            items.push((&self.names.ple[pi], b_max * ple_slot));
        }
        let ok = self.verify.write_gpu_handles_f32_in_place(
            &items,
            &[],
            &mut |slices: &mut [&mut [f32]]| {
                let mut idx = 0;
                for _ in 0..n_attn {
                    slices[idx][b * attn_slot..(b + 1) * attn_slot].fill(0.0);
                    idx += 1;
                    slices[idx][b * attn_slot..(b + 1) * attn_slot].fill(0.0);
                    idx += 1;
                }
                for _ in 0..n_gdn {
                    slices[idx][b * conv_slot..(b + 1) * conv_slot].fill(0.0);
                    idx += 1;
                    slices[idx][b * ring_slot..(b + 1) * ring_slot].fill(0.0);
                    idx += 1;
                }
                for _ in 0..n_ple {
                    slices[idx][b * ple_slot..(b + 1) * ple_slot].fill(0.0);
                    idx += 1;
                }
            },
        );
        if !ok {
            bail!("qwen4exp batched verify: reset_slot write_gpu_handles failed for slot {b}");
        }
        self.slots[b] = Some(VerifySlotState {
            seq_id,
            pos: 0,
            mrope_pos: 0,
            ngram_history: Vec::new(),
            gdn_conv_write: hist,
            gdn_state_base: 0,
            gdn_unflushed: 0,
            pending_toks: Vec::new(),
        });
        Ok(b)
    }

    /// Seed a slot from a prefill `SessionSnapshot` (same schema as `Qwen4BatchedRunner::seed_slot`).
    pub fn seed_slot_from_snapshot(
        &mut self,
        seq_id: u64,
        snap: &rlx_runtime::lm::SessionSnapshot,
    ) -> Result<usize> {
        let b = self.reset_slot(seq_id)?;
        let pos = snap.tokens.len();
        if pos > self.layout.cap {
            bail!(
                "qwen4exp batched verify: snapshot len {pos} exceeds cap {}",
                self.layout.cap
            );
        }
        let extra = snap
            .extra
            .as_ref()
            .ok_or_else(|| anyhow!("qwen4exp batched verify: snapshot missing extra state"))?;
        let tensor_map: std::collections::HashMap<&str, &[f32]> = extra
            .tensors
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_slice()))
            .collect();
        let b_max = self.layout.max_batch;
        let kv_w = self.layout.kv_w;
        let kv_span = pos * kv_w;
        let attn_slot = self.layout.cap * kv_w;
        let gdn_hist = self.cfg.ssm_conv_kernel - 1;
        let conv_dim = self.layout.gdn_conv_dim;
        let conv_slot = self.layout.gdn_conv_ring_slots * conv_dim;
        let scan_slot = self.layout.gdn_scan_slot;
        let ple_slot = self.layout.ple_hist * self.layout.hc_dim;
        let n_attn = self.names.attn.len();
        let n_gdn = self.names.gdn.len();
        let n_ple = self.names.ple.len();

        let mut gdn_conv_packed: Vec<Vec<f32>> = Vec::with_capacity(n_gdn);
        for gi in 0..n_gdn {
            let conv_key = format!("gdn.{gi}.conv");
            let scan_key = format!("gdn.{gi}.scan");
            let linear = tensor_map
                .get(conv_key.as_str())
                .copied()
                .ok_or_else(|| anyhow!("qwen4exp batched verify: missing {conv_key}"))?;
            let packed = crate::dflash::pack_gdn_conv_to_ring(linear, conv_dim, gdn_hist)
                .ok_or_else(|| anyhow!("qwen4exp batched verify: invalid {conv_key} len"))?;
            gdn_conv_packed.push(packed);
            let scan = tensor_map
                .get(scan_key.as_str())
                .copied()
                .ok_or_else(|| anyhow!("qwen4exp batched verify: missing {scan_key}"))?;
            if !self.verify.set_param_range(
                &self.names.gdn[gi][1],
                b * scan_slot * 4,
                f32_slice_as_bytes(scan),
            ) {
                bail!("qwen4exp batched verify: seed_slot failed on gdn scan {gi} slot {b}");
            }
        }
        let ple_srcs: Vec<&[f32]> = (0..n_ple)
            .map(|pi| {
                let key = format!("ple.{pi}.conv");
                tensor_map
                    .get(key.as_str())
                    .copied()
                    .ok_or_else(|| anyhow!("qwen4exp batched verify: missing {key}"))
            })
            .collect::<Result<_>>()?;

        let mut items: Vec<(&str, usize)> = Vec::with_capacity(n_attn * 2 + n_gdn + n_ple);
        for ai in 0..n_attn {
            items.push((&self.names.attn[ai][0], b_max * attn_slot));
            items.push((&self.names.attn[ai][1], b_max * attn_slot));
        }
        for gi in 0..n_gdn {
            items.push((&self.names.gdn[gi][0], b_max * conv_slot));
        }
        for pi in 0..n_ple {
            items.push((&self.names.ple[pi], b_max * ple_slot));
        }
        let ok = self.verify.write_gpu_handles_f32_in_place(
            &items,
            &[],
            &mut |slices: &mut [&mut [f32]]| {
                let mut idx = 0;
                for ai in 0..n_attn {
                    let off = b * attn_slot;
                    slices[idx][off..off + kv_span]
                        .copy_from_slice(&snap.kv.layers_k[ai][..kv_span]);
                    idx += 1;
                    slices[idx][off..off + kv_span]
                        .copy_from_slice(&snap.kv.layers_v[ai][..kv_span]);
                    idx += 1;
                }
                for packed in &gdn_conv_packed {
                    let off = b * conv_slot;
                    slices[idx][off..off + conv_slot].copy_from_slice(packed);
                    idx += 1;
                }
                for src in &ple_srcs {
                    let off = b * ple_slot;
                    slices[idx][off..off + ple_slot].copy_from_slice(src);
                    idx += 1;
                }
            },
        );
        if !ok {
            bail!("qwen4exp batched verify: seed_slot write_gpu_handles failed for slot {b}");
        }
        let mrope_pos = extra
            .scalars
            .iter()
            .find(|(k, _)| k == "mrope_pos")
            .map(|(_, v)| *v as usize)
            .unwrap_or(pos);
        let ngram_history = extra
            .u32_vecs
            .iter()
            .find(|(k, _)| k == "ple.history")
            .map(|(_, v)| v.clone())
            .unwrap_or_default();
        self.slots[b] = Some(VerifySlotState {
            seq_id,
            pos,
            mrope_pos,
            ngram_history,
            gdn_conv_write: gdn_hist,
            gdn_state_base: 0,
            gdn_unflushed: 0,
            pending_toks: Vec::new(),
        });
        Ok(b)
    }

    /// Run one fused speculative-verify forward over up to `max_batch` active slots.
    /// Each slot provides `1..=block_k` tokens (`[anchor, draft...]`).
    /// Call [`Self::commit_verify_slots`] with per-slot `keep` counts before the next round.
    pub fn verify_step_slots(
        &mut self,
        items: &[(u64, &[u32])],
    ) -> Result<Vec<(u64, BatchedVerifyOut)>> {
        self.verify_step_slots_with_ple(items, None)
    }

    pub(crate) fn verify_step_slots_with_ple(
        &mut self,
        items: &[(u64, &[u32])],
        mut external_ple: Option<&mut (dyn PleRowSource + Send)>,
    ) -> Result<Vec<(u64, BatchedVerifyOut)>> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        let b_max = self.layout.max_batch;
        let k_max = self.layout.block_k;
        let cap = self.layout.cap;
        let nh = self.layout.num_heads;
        let kv_len = cap + k_max;
        let rope_w = table_width(&self.cfg);
        let hidden = self.cfg.hidden_size;
        let vocab = self.layout.vocab;
        let ple_emb_dim = self.cfg.ple_embed_dim();
        let flush_at = self
            .layout
            .gdn_scan_ring_slots
            .saturating_sub(k_max * 2)
            .max(1);

        self.ids_buf.fill(0.0);
        if !self.emb_buf.is_empty() {
            self.emb_buf.fill(0.0);
        }
        self.cos_buf.fill(0.0);
        self.sin_buf.fill(0.0);
        self.pad_buf.fill(0.0);
        if self.layout.use_kv_attend {
            self.attn_ctrl_buf.fill(0.0);
        } else {
            self.mask_buf.fill(-1.0e9);
        }
        for b in 0..b_max {
            if !self.layout.use_kv_attend {
                for h in 0..nh {
                    for qi in 0..k_max {
                        let row = ((b * nh + h) * k_max + qi) * kv_len;
                        self.mask_buf[row + cap + qi] = 0.0;
                    }
                }
            }
            let (st_base, cw) = match &self.slots[b] {
                Some(st) => (st.gdn_state_base, st.gdn_conv_write),
                None => (0, self.cfg.ssm_conv_kernel - 1),
            };
            self.ctrl_buf[b * 5] = st_base as f32;
            self.ctrl_buf[b * 5 + 1] = 0.0;
            self.ctrl_buf[b * 5 + 2] = st_base as f32;
            self.ctrl_buf[b * 5 + 3] = 0.0;
            self.ctrl_buf[b * 5 + 4] = cw as f32;
        }
        for pb in &mut self.ple_bufs {
            pb.fill(0.0);
        }

        let mut active: Vec<(usize, u64, usize, Option<usize>)> = Vec::with_capacity(items.len());
        let mut seen = vec![false; b_max];
        for &(seq_id, toks) in items {
            let b = self
                .find_slot(seq_id)
                .ok_or_else(|| anyhow!("qwen4exp batched verify: unknown seq {seq_id}"))?;
            if seen[b] {
                bail!("qwen4exp batched verify: duplicate entry for seq {seq_id}");
            }
            seen[b] = true;
            if toks.is_empty() || toks.len() > k_max {
                bail!(
                    "qwen4exp batched verify: slot {seq_id} token count {} outside 1..={k_max}",
                    toks.len()
                );
            }
            let st = self.slots[b].as_ref().expect("slot exists");
            if st.pos + toks.len() > cap {
                bail!(
                    "qwen4exp batched verify: seq {seq_id} pos {} + {} exceeds cap {cap}",
                    st.pos,
                    toks.len()
                );
            }
            let real = toks.len();
            let pos = st.pos;
            let mpos = st.mrope_pos;
            let tok_base = b * k_max;
            for (t, &tok) in toks.iter().enumerate() {
                self.ids_buf[tok_base + t] = tok as f32;
                let (c, s) = mrope_row(&self.cfg, text_section_pos(mpos + t), rope_w);
                let r_off = (tok_base + t) * rope_w;
                self.cos_buf[r_off..r_off + rope_w].copy_from_slice(&c);
                self.sin_buf[r_off..r_off + rope_w].copy_from_slice(&s);
                self.pad_buf[tok_base + t] = 1.0;
            }
            if !self.emb_buf.is_empty() {
                let emb_table = self.embed_host.as_deref().ok_or_else(|| {
                    anyhow!("qwen4exp batched verify: host_embed enabled without table")
                })?;
                let rows = host_embeds_for(Some(emb_table), vocab, hidden, toks)
                    .expect("table is Some");
                self.emb_buf[tok_base * hidden..(tok_base + real) * hidden].copy_from_slice(&rows);
            }
            if self.layout.use_kv_attend {
                self.attn_ctrl_buf[b * 2] = pos as f32;
                self.attn_ctrl_buf[b * 2 + 1] = real as f32;
            } else {
                for h in 0..nh {
                    for qi in 0..real {
                        let row = ((b * nh + h) * k_max + qi) * kv_len;
                        self.mask_buf[row..row + pos].fill(0.0);
                        self.mask_buf[row + cap..row + cap + qi + 1].fill(0.0);
                    }
                }
            }
            if !self.ple_modules.is_empty() {
                let hd_ple = self.cfg.ple_head_dim;
                let history = st.ngram_history.clone();
                let ple_src: &mut (dyn PleRowSource + Send) = match external_ple.as_deref_mut() {
                    Some(p) => p,
                    None => self.ple.as_deref_mut().ok_or_else(|| {
                        anyhow!("qwen4exp batched verify: PLE row source not attached")
                    })?,
                };
                for (mi, hash) in self.ple_hashes.iter().enumerate() {
                    let emb = ngram_embeddings_batch(hash, toks, &history, hd_ple, ple_src)?;
                    let off = tok_base * ple_emb_dim;
                    self.ple_bufs[mi][off..off + real * ple_emb_dim].copy_from_slice(&emb);
                }
            }
            let replay_start = st.gdn_state_base;
            let replay_count = st.gdn_unflushed;
            let write_start = (st.gdn_state_base + st.gdn_unflushed) % self.layout.gdn_scan_ring_slots;
            let flush = usize::from(st.gdn_unflushed >= flush_at);
            self.ctrl_buf[b * 5] = replay_start as f32;
            self.ctrl_buf[b * 5 + 1] = replay_count as f32;
            self.ctrl_buf[b * 5 + 2] = write_start as f32;
            self.ctrl_buf[b * 5 + 3] = flush as f32;
            self.ctrl_buf[b * 5 + 4] = st.gdn_conv_write as f32;
            let new_base = (flush != 0).then_some(write_start);
            active.push((b, seq_id, real, new_base));
            self.slots[b].as_mut().unwrap().pending_toks = toks.to_vec();
        }

        let ple_names: Vec<String> = (0..self.ple_modules.len())
            .map(ple_embed_input)
            .collect();
        let mut inputs: Vec<(&str, &[f32])> = Vec::with_capacity(6 + ple_names.len());
        inputs.push(("input_ids", &self.ids_buf));
        if !self.emb_buf.is_empty() {
            inputs.push(("inputs_embeds", &self.emb_buf));
        }
        inputs.push((ROPE_COS_INPUT, &self.cos_buf));
        inputs.push((ROPE_SIN_INPUT, &self.sin_buf));
        inputs.push((PAD_MASK_INPUT, &self.pad_buf));
        if self.layout.use_kv_attend {
            inputs.push((ATTN_CTRL_INPUT, &self.attn_ctrl_buf));
        } else {
            inputs.push((ATTN_MASK_INPUT, &self.mask_buf));
        }
        inputs.push((GDN_RING_CTRL_INPUT, &self.ctrl_buf));
        for (mi, name) in ple_names.iter().enumerate() {
            inputs.push((name.as_str(), &self.ple_bufs[mi]));
        }

        let want_outs: Vec<usize> = match self.layout.taps_out_index {
            Some(ti) => vec![0, ti],
            None => vec![0],
        };
        let outs = self.verify.run_read_outputs(&inputs, Some(&want_outs));
        if outs.len() != want_outs.len() {
            bail!(
                "qwen4exp batched verify: expected {} outputs, got {}",
                want_outs.len(),
                outs.len()
            );
        }
        let head_out = &outs[0];
        let taps_out = self.layout.taps_out_index.map(|_| &outs[1]);
        let row_w = if self.layout.argmax_logits { 1 } else { vocab };
        let tap_w = self.layout.tap_width;

        let mut results = Vec::with_capacity(active.len());
        for (b, seq_id, real, new_base) in active {
            if let Some(nb) = new_base {
                let st = self.slots[b].as_mut().unwrap();
                st.gdn_state_base = nb;
                st.gdn_unflushed = 0;
            }
            let h_off = b * k_max * row_w;
            let logits_or_toks = head_out[h_off..h_off + real * row_w].to_vec();
            let taps = match taps_out {
                Some(t) => {
                    let t_off = b * k_max * tap_w;
                    t[t_off..t_off + real * tap_w].to_vec()
                }
                None => Vec::new(),
            };
            results.push((
                seq_id,
                BatchedVerifyOut {
                    logits_or_toks,
                    taps,
                    real,
                },
            ));
        }
        Ok(results)
    }

    /// Commit `keep + 1` tokens (anchor + `keep` accepted draft tokens) per slot
    /// from the most recent [`Self::verify_step_slots`] call, copying KV & PLE
    /// slices device-to-device and advancing each slot's lazy GDN ring cursors.
    pub fn commit_verify_slots(&mut self, commits: &[(u64, usize)]) -> Result<()> {
        let k_max = self.layout.block_k;
        let kv_w = self.layout.kv_w;
        let attn_slot = self.layout.cap * kv_w;
        let ple_hist = self.layout.ple_hist;
        let hc_dim = self.layout.hc_dim;
        let ple_slot = ple_hist * hc_dim;
        let keep_hist = self.max_ngram.saturating_sub(1);

        for &(seq_id, keep) in commits {
            let b = self
                .find_slot(seq_id)
                .ok_or_else(|| anyhow!("qwen4exp batched verify: unknown commit seq {seq_id}"))?;
            let (pos, commit, pending) = {
                let st = self.slots[b].as_ref().unwrap();
                let commit = keep + 1;
                if commit > st.pending_toks.len() {
                    bail!(
                        "qwen4exp batched verify: commit={commit} exceeds pending {} for seq {seq_id}",
                        st.pending_toks.len()
                    );
                }
                (st.pos, commit, st.pending_toks[..commit].to_vec())
            };
            for (ai, &(k_out, v_out)) in self.layout.kv_out_indices.iter().enumerate() {
                let src_off = b * k_max * kv_w;
                let dst_off = b * attn_slot + pos * kv_w;
                let len = commit * kv_w;
                if !self
                    .verify
                    .copy_output_to_handle(&self.names.attn[ai][0], k_out, src_off, dst_off, len)
                    || !self
                        .verify
                        .copy_output_to_handle(&self.names.attn[ai][1], v_out, src_off, dst_off, len)
                {
                    bail!(
                        "qwen4exp batched verify: copy_output_to_handle failed on attn {ai} slot {b}"
                    );
                }
            }
            for (pi, &p_out) in self.layout.ple_conv_padded_out_indices.iter().enumerate() {
                let src_off = (b * (ple_hist + k_max) + commit) * hc_dim;
                let dst_off = b * ple_slot;
                if !self.verify.copy_output_to_handle(
                    &self.names.ple[pi],
                    p_out,
                    src_off,
                    dst_off,
                    ple_slot,
                ) {
                    bail!(
                        "qwen4exp batched verify: copy_output_to_handle failed on ple {pi} slot {b}"
                    );
                }
            }
            let st = self.slots[b].as_mut().unwrap();
            st.pos += commit;
            st.mrope_pos += commit;
            st.gdn_conv_write = (st.gdn_conv_write + commit) % self.layout.gdn_conv_ring_slots;
            st.gdn_unflushed += commit;
            if keep_hist > 0 {
                st.ngram_history.extend_from_slice(&pending);
                if st.ngram_history.len() > keep_hist {
                    let drop_n = st.ngram_history.len() - keep_hist;
                    st.ngram_history.drain(..drop_n);
                }
            }
            st.pending_toks.clear();
        }
        Ok(())
    }

    pub fn release_slot(&mut self, seq_id: u64) {
        if let Some(b) = self.find_slot(seq_id) {
            self.slots[b] = None;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn seed_slot_from_parts(
        &mut self,
        seq_id: u64,
        tokens: &[u32],
        k_slices: &[&[f32]],
        v_slices: &[&[f32]],
        gdn_conv_linear: &[&[f32]],
        gdn_scans: &[&[f32]],
        ple_convs: &[&[f32]],
    ) -> Result<usize> {
        let b = self.reset_slot(seq_id)?;
        let pos = tokens.len();
        if pos > self.layout.cap {
            bail!(
                "qwen4exp batched verify: prompt len {pos} exceeds cap {}",
                self.layout.cap
            );
        }
        let b_max = self.layout.max_batch;
        let kv_w = self.layout.kv_w;
        let kv_span = pos * kv_w;
        let attn_slot = self.layout.cap * kv_w;
        let gdn_hist = self.cfg.ssm_conv_kernel - 1;
        let conv_dim = self.layout.gdn_conv_dim;
        let conv_slot = self.layout.gdn_conv_ring_slots * conv_dim;
        let scan_slot = self.layout.gdn_scan_slot;
        let ple_slot = self.layout.ple_hist * self.layout.hc_dim;
        let n_attn = self.names.attn.len();
        let n_gdn = self.names.gdn.len();
        let n_ple = self.names.ple.len();

        let mut gdn_conv_packed: Vec<Vec<f32>> = Vec::with_capacity(n_gdn);
        for gi in 0..n_gdn {
            let packed = crate::dflash::pack_gdn_conv_to_ring(gdn_conv_linear[gi], conv_dim, gdn_hist)
                .ok_or_else(|| anyhow!("qwen4exp batched verify: invalid gdn.{gi}.conv len"))?;
            gdn_conv_packed.push(packed);
            if !self.verify.set_param_range(
                &self.names.gdn[gi][1],
                b * scan_slot * 4,
                f32_slice_as_bytes(gdn_scans[gi]),
            ) {
                bail!("qwen4exp batched verify: seed_slot_from_parts failed on gdn scan {gi}");
            }
        }
        let mut items: Vec<(&str, usize)> = Vec::with_capacity(n_attn * 2 + n_gdn + n_ple);
        for ai in 0..n_attn {
            items.push((&self.names.attn[ai][0], b_max * attn_slot));
            items.push((&self.names.attn[ai][1], b_max * attn_slot));
        }
        for gi in 0..n_gdn {
            items.push((&self.names.gdn[gi][0], b_max * conv_slot));
        }
        for pi in 0..n_ple {
            items.push((&self.names.ple[pi], b_max * ple_slot));
        }
        let ok = self.verify.write_gpu_handles_f32_in_place(
            &items,
            &[],
            &mut |slices: &mut [&mut [f32]]| {
                let mut idx = 0;
                for ai in 0..n_attn {
                    let off = b * attn_slot;
                    slices[idx][off..off + kv_span].copy_from_slice(&k_slices[ai][..kv_span]);
                    idx += 1;
                    slices[idx][off..off + kv_span].copy_from_slice(&v_slices[ai][..kv_span]);
                    idx += 1;
                }
                for packed in &gdn_conv_packed {
                    let off = b * conv_slot;
                    slices[idx][off..off + conv_slot].copy_from_slice(packed);
                    idx += 1;
                }
                for src in ple_convs {
                    let off = b * ple_slot;
                    slices[idx][off..off + ple_slot].copy_from_slice(src);
                    idx += 1;
                }
            },
        );
        if !ok {
            bail!("qwen4exp batched verify: seed_slot_from_parts write_gpu_handles failed");
        }
        let keep_hist = self.max_ngram.saturating_sub(1);
        let ngram_history = if keep_hist == 0 {
            Vec::new()
        } else if pos > keep_hist {
            tokens[pos - keep_hist..].to_vec()
        } else {
            tokens.to_vec()
        };
        self.slots[b] = Some(VerifySlotState {
            seq_id,
            pos,
            mrope_pos: pos,
            ngram_history,
            gdn_conv_write: gdn_hist,
            gdn_state_base: 0,
            gdn_unflushed: 0,
            pending_toks: Vec::new(),
        });
        Ok(b)
    }

    pub(crate) fn from_compiled_parts(
        cfg: Qwen4ExpConfig,
        mut verify: CompiledGraph,
        layout: BatchedVerifyLayout,
        embed_host: Option<std::sync::Arc<Vec<f32>>>,
        ple: Option<Box<dyn PleRowSource + Send>>,
    ) -> Result<Self> {
        let names = DecodeNames::new(&cfg);
        let max_batch = layout.max_batch;
        let block_k = layout.block_k;
        let cap = layout.cap;
        for ai in 0..names.attn.len() {
            if !verify.bind_gpu_handle_zeroed(&names.attn[ai][0])
                || !verify.bind_gpu_handle_zeroed(&names.attn[ai][1])
            {
                bail!("qwen4exp batched verify: bind_gpu_handle_zeroed failed on attn {ai}");
            }
        }
        for gi in 0..names.gdn.len() {
            if !verify.bind_gpu_handle_zeroed(&names.gdn[gi][0])
                || !verify.bind_gpu_handle_zeroed(&names.gdn_ring[gi])
            {
                bail!("qwen4exp batched verify: bind_gpu_handle_zeroed failed on gdn {gi}");
            }
        }
        for pi in 0..names.ple.len() {
            if !verify.bind_gpu_handle_zeroed(&names.ple[pi]) {
                bail!("qwen4exp batched verify: bind_gpu_handle_zeroed failed on ple {pi}");
            }
        }
        let ple_modules: Vec<usize> = (0..cfg.num_hidden_layers)
            .filter_map(|l| cfg.ple_layer_index(l))
            .collect();
        let ple_hashes: Vec<PleHash> = ple_modules
            .iter()
            .map(|&pi| PleHash::derive(&cfg, pi))
            .collect();
        let max_ngram = ple_hashes.iter().map(|h| h.ngram_size).max().unwrap_or(1);
        let total = max_batch * block_k;
        let rope_w = table_width(&cfg);
        let ple_bufs = (0..ple_modules.len())
            .map(|_| vec![0.0f32; total * cfg.ple_embed_dim()])
            .collect();
        Ok(Self {
            embed_host,
            ple,
            ple_modules,
            ple_hashes,
            max_ngram,
            slots: vec![None; max_batch],
            ids_buf: vec![0.0f32; total],
            emb_buf: if cfg.hidden_size > 0 && layout.max_batch > 0 && total > 0 {
                vec![0.0f32; total * cfg.hidden_size]
            } else {
                Vec::new()
            },
            cos_buf: vec![0.0f32; total * rope_w],
            sin_buf: vec![0.0f32; total * rope_w],
            pad_buf: vec![0.0f32; total],
            mask_buf: if layout.use_kv_attend {
                Vec::new()
            } else {
                vec![-1.0e9f32; max_batch * cfg.num_attention_heads * block_k * (cap + block_k)]
            },
            attn_ctrl_buf: if layout.use_kv_attend {
                vec![0.0f32; max_batch * 2]
            } else {
                Vec::new()
            },
            ctrl_buf: vec![0.0f32; max_batch * 5],
            ple_bufs,
            cfg,
            verify,
            layout,
            names,
        })
    }
}

/// Fused continuous-batching + DFlash2 speculative decoding runner for Qwen4Exp.
///
/// Shares one set of packed target weights across:
/// - `prefill` (`chunk = opts.prefill_chunk`, with tap export)
/// - optional `batched_prefill` (`B = max_batch.min(4), chunk = 128`, with tap export)
/// - `verify` (`Qwen4BatchedVerifyRunner`, `B = max_batch, K = RLX_BATCHED_VERIFY_K`, default 4)
enum DraftPool {
    Shared(rlx_dflash::runner::BatchedDflashDrafter),
    PerSlot(Vec<rlx_dflash::runner::DflashDrafter>),
}

/// Batched DFlash2 runner combining one `Qwen4ExpRunner` (prefill + taps),
/// one `Qwen4BatchedVerifyRunner` (fused `B * K` verify + ring rollback),
/// and either one shared `BatchedDflashDrafter` (`batch=max_batch`, default
/// when `host_embed` + DFlash2) or `max_batch` per-slot `DflashDrafter`s.
pub struct Qwen4BatchedDflashRunner {
    cfg: Qwen4ExpConfig,
    max_batch: usize,
    block_k: usize,
    cap: usize,
    host_embed: bool,
    dflash_window: Option<usize>,
    tap_width: usize,
    prof: bool,
    prefill: Qwen4ExpRunner,
    batched_prefill: Option<(CompiledGraph, BatchedPrefillLayout)>,
    bp_zero_scan: Vec<f32>,
    verify: Qwen4BatchedVerifyRunner,
    drafters: DraftPool,
    ple_modules: Vec<usize>,
    ple_hashes: Vec<PleHash>,
    names: DecodeNames,
}

impl Qwen4BatchedDflashRunner {
    pub fn open(
        gguf_path: impl AsRef<Path>,
        dflash_path: impl AsRef<Path>,
        opts: RunnerOptions,
        max_batch: usize,
    ) -> Result<Self> {
        use rlx_dflash::config::DflashConfig;
        use rlx_dflash::runner::{DflashDrafter, DrafterOptions, HfDflashLoader};

        let gguf = gguf_path.as_ref();
        let dflash = dflash_path.as_ref();
        if max_batch == 0 {
            bail!("qwen4exp batched dflash: max_batch must be >= 1");
        }
        if opts.device != Device::Metal {
            bail!("qwen4exp batched dflash: currently requires Device::Metal");
        }
        if opts.kv_quant != KvQuantMode::F32 {
            bail!("qwen4exp batched dflash: currently requires F32 KV (--kv-bits 0)");
        }
        let block_k = rlx_ir::env::var("RLX_BATCHED_VERIFY_K")
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(4)
            .clamp(2, 8);
        let argmax_logits = !rlx_ir::env::flag("RLX_BATCHED_VERIFY_LOGITS");

        let (cfg_path, weights_path) = if dflash.is_dir() {
            (dflash.join("config.json"), dflash.join("model.safetensors"))
        } else {
            let parent = dflash
                .parent()
                .context("qwen4exp batched dflash: weights path has no parent dir")?;
            (parent.join("config.json"), dflash.to_path_buf())
        };
        let dflash_json: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(&cfg_path)
                .with_context(|| format!("qwen4exp batched dflash: reading {cfg_path:?}"))?,
        )?;
        let dflash_cfg = DflashConfig::from_hf_json(&dflash_json)?;
        let tap_shift: usize = rlx_ir::env::var("RLX_DFLASH_TAP_SHIFT")
            .and_then(|s| s.parse().ok())
            .unwrap_or(1);

        let cfg = Qwen4ExpConfig::from_gguf_path(gguf)
            .with_context(|| format!("qwen4exp batched dflash: reading metadata from {gguf:?}"))?;
        let capture_layers: Vec<usize> = dflash_cfg
            .target_layers
            .iter()
            .map(|&l| l + tap_shift)
            .collect();
        let tap_width = capture_layers.len() * cfg.hidden_size;

        let max_cap = cfg.indexer_budget.saturating_sub(block_k);
        let cap = if opts.cap == 0 {
            max_cap
        } else {
            opts.cap.min(max_cap)
        };
        if cap == 0 || !cfg.qsa_is_dense(cap + block_k) {
            bail!(
                "qwen4exp batched dflash: cap={cap} + block_k={block_k} exceeds indexer_budget {}",
                cfg.indexer_budget
            );
        }

        let mut pre_opts = opts.clone();
        pre_opts.cap = cap;
        pre_opts.tap_layers = capture_layers.clone();
        pre_opts.tap_window = dflash_cfg.sliding_window.unwrap_or(cap).max(1);
        let scope = next_param_scope(gguf);

        let mut raw_loader = rlx_core::weight_loader::load_from_path(path_str(gguf)?)?;
        let mut shared_loader = SharedPackedLoader::new(raw_loader.as_mut());

        let t0 = std::time::Instant::now();
        let embed_host = if opts.host_embed {
            let (emb, shape) = shared_loader.take(EMBED_KEY)?;
            if shape != [cfg.vocab_size, cfg.hidden_size] {
                bail!("qwen4exp batched dflash: unexpected {EMBED_KEY} shape {shape:?}");
            }
            Some(std::sync::Arc::new(emb))
        } else {
            None
        };
        eprintln!(
            "[qwen4exp-batched-dflash] embed_host {:.2}s",
            t0.elapsed().as_secs_f64()
        );

        let t0 = std::time::Instant::now();
        let mut prefill = Qwen4ExpRunner::open_prefill_shared(
            cfg.clone(),
            &pre_opts,
            cap,
            &mut shared_loader,
            &scope,
        )?;
        if let Some(ref emb) = embed_host {
            prefill.set_embed_host(Some(emb.as_ref().clone()));
        }
        eprintln!(
            "[qwen4exp-batched-dflash] prefill {:.2}s",
            t0.elapsed().as_secs_f64()
        );

        let t0 = std::time::Instant::now();
        Qwen4ExpRunner::attach_ple_rows(&mut prefill, gguf, &opts)?;
        eprintln!(
            "[qwen4exp-batched-dflash] ple {:.2}s",
            t0.elapsed().as_secs_f64()
        );

        let t0 = std::time::Instant::now();
        let batched_prefill = if rlx_ir::env::flag("RLX_BATCHED_DFLASH_BP")
            && max_batch >= 2
            && opts.prefill_chunk >= 128
        {
            let bp_batch = rlx_ir::env::var("RLX_BATCHED_DFLASH_BP_BATCH")
                .and_then(|v| v.trim().parse::<usize>().ok())
                .filter(|&n| n >= 2)
                .unwrap_or_else(|| max_batch.min(4))
                .min(max_batch);
            let bp_chunk = rlx_ir::env::var("RLX_BATCHED_DFLASH_BP_CHUNK")
                .and_then(|v| v.trim().parse::<usize>().ok())
                .filter(|&n| n >= 64)
                .unwrap_or(128usize)
                .min(opts.prefill_chunk);
            let (bp_built, bp_layout) =
                with_weight_source(&cfg, &mut shared_loader, opts.packed, |src| {
                    build_qwen4exp_batched_prefill_flow_with_taps(
                        &cfg,
                        src,
                        bp_batch,
                        bp_chunk,
                        &capture_layers,
                        opts.host_embed,
                    )
                })?;
            let bp_graph = rlx_runtime::with_param_sharing_scope(&scope, || {
                compile_built(bp_built, opts.device)
            })?;
            Some((bp_graph, bp_layout))
        } else {
            None
        };
        eprintln!(
            "[qwen4exp-batched-dflash] batched_prefill {:.2}s (enabled={})",
            t0.elapsed().as_secs_f64(),
            batched_prefill.is_some()
        );

        let t0 = std::time::Instant::now();
        let use_kv_attend = matches!(opts.device, Device::Metal)
            && !rlx_ir::env::flag("RLX_BATCHED_VERIFY_NO_KV_ATTEND");
        let (ver_built, ver_layout) =
            with_weight_source(&cfg, &mut shared_loader, opts.packed, |src| {
                build_qwen4exp_batched_verify_flow(
                    &cfg,
                    src,
                    max_batch,
                    block_k,
                    cap,
                    &capture_layers,
                    opts.host_embed,
                    argmax_logits,
                    use_kv_attend,
                )
            })?;
        let ver_graph = rlx_runtime::with_param_sharing_scope(&scope, || {
            compile_built(ver_built, opts.device)
        })?;
        let mut verify = Qwen4BatchedVerifyRunner::from_compiled_parts(
            cfg.clone(),
            ver_graph,
            ver_layout,
            embed_host.clone(),
            None,
        )?;
        if !opts.host_embed {
            verify.emb_buf.clear();
        }
        eprintln!(
            "[qwen4exp-batched-dflash] verify {:.2}s",
            t0.elapsed().as_secs_f64()
        );

        let t0 = std::time::Instant::now();
        let dflash_window = dflash_cfg.sliding_window;
        let drafter_opts = DrafterOptions {
            device: opts.device,
            max_context: cap,
            min_bucket: if let Some(w) = dflash_window
                && cap > w
            {
                w
            } else {
                cap
            },
            host_embed: opts.host_embed,
            max_block_size: 0,
            ..Default::default()
        };
        let use_shared_drafter = opts.host_embed
            && dflash_cfg.dflash2.is_some()
            && rlx_ir::env::var("RLX_BATCHED_DFLASH_SHARED").as_deref() != Some("0");
        let drafters: DraftPool = {
            let target_loader = rlx_core::weight_loader::load_from_path(path_str(gguf)?)?;
            let draft_loader = rlx_core::weight_loader::load_from_path(path_str(&weights_path)?)?;
            let mut hf_loader = HfDflashLoader::new(draft_loader, Some(target_loader));
            let mut shared_hf = SharedPackedLoader::new(&mut hf_loader);
            if use_shared_drafter {
                let mut shared_d = rlx_runtime::with_param_sharing_scope(&scope, || {
                    rlx_dflash::runner::BatchedDflashDrafter::new(
                        dflash_cfg.clone(),
                        max_batch,
                        &mut shared_hf,
                        drafter_opts.clone(),
                    )
                })?;
                if let Some(ref emb) = embed_host {
                    shared_d.set_host_embed(std::sync::Arc::clone(emb));
                }
                DraftPool::Shared(shared_d)
            } else {
                rlx_runtime::with_param_sharing_scope(&scope, || {
                    let mut list = Vec::with_capacity(max_batch);
                    for slot in 0..max_batch {
                        let mut d = DflashDrafter::new(
                            dflash_cfg.clone(),
                            &mut shared_hf,
                            drafter_opts.clone(),
                        )
                        .with_context(|| {
                            format!("qwen4exp batched dflash: building drafter for slot {slot}")
                        })?;
                        if let Some(ref emb) = embed_host {
                            d.set_host_embed(std::sync::Arc::clone(emb));
                        }
                        list.push(d);
                    }
                    Ok::<_, anyhow::Error>(DraftPool::PerSlot(list))
                })?
            }
        };
        let prof = rlx_ir::env::flag("RLX_BATCHED_DFLASH_PROF");
        eprintln!(
            "[qwen4exp-batched-dflash] drafters({max_batch}, shared={}, min_bucket={}) {:.2}s",
            matches!(drafters, DraftPool::Shared(_)),
            drafter_opts.min_bucket,
            t0.elapsed().as_secs_f64()
        );

        let bp_zero_scan = batched_prefill
            .as_ref()
            .map(|(_, l)| vec![0.0f32; l.batch * l.gdn_scan_slot])
            .unwrap_or_default();
        let ple_modules: Vec<usize> = (0..cfg.num_hidden_layers)
            .filter_map(|l| cfg.ple_layer_index(l))
            .collect();
        let ple_hashes: Vec<PleHash> = ple_modules
            .iter()
            .map(|&pi| PleHash::derive(&cfg, pi))
            .collect();
        let names = DecodeNames::new(&cfg);
        Ok(Self {
            cfg,
            max_batch,
            block_k,
            cap,
            host_embed: opts.host_embed,
            dflash_window,
            tap_width,
            prof,
            prefill,
            batched_prefill,
            bp_zero_scan,
            verify,
            drafters,
            ple_modules,
            ple_hashes,
            names,
        })
    }

    pub fn config(&self) -> &Qwen4ExpConfig {
        &self.cfg
    }

    pub fn max_batch(&self) -> usize {
        self.max_batch
    }

    pub fn block_k(&self) -> usize {
        self.block_k
    }

    pub fn cap(&self) -> usize {
        self.cap
    }

    fn seed_drafter(&mut self, slot_idx: usize, tokens: &[u32], taps_all: &[f32]) -> Result<()> {
        let total_rows = if self.tap_width == 0 {
            0
        } else {
            taps_all.len() / self.tap_width
        };
        let keep_rows = self
            .dflash_window
            .map(|w| total_rows.min(w))
            .unwrap_or(total_rows);
        let start = (total_rows - keep_rows) * self.tap_width;
        match &mut self.drafters {
            DraftPool::Shared(d) => {
                d.reset_slot(slot_idx);
                d.record_history(slot_idx, tokens);
                if keep_rows > 0 {
                    d.inject_slot(slot_idx, &taps_all[start..])?;
                }
            }
            DraftPool::PerSlot(list) => {
                let drafter = list.get_mut(slot_idx).ok_or_else(|| {
                    anyhow!("qwen4exp batched dflash: invalid drafter slot {slot_idx}")
                })?;
                drafter.reset();
                drafter.record_history(tokens);
                if keep_rows > 0 {
                    drafter.inject(&taps_all[start..])?;
                }
            }
        }
        Ok(())
    }

    /// Prefill one or more prompts (packing `len <= 128` cohorts through `batched_prefill`),
    /// seed each slot's target verify state and DFlash2 drafter KV state, and return
    /// `(seq_id, first_anchor_token)`.
    pub fn prefill_slots(&mut self, reqs: &[(u64, &[u32])]) -> Result<Vec<(u64, u32)>> {
        if reqs.is_empty() {
            return Ok(Vec::new());
        }
        let mut results: Vec<Option<(u64, u32)>> = vec![None; reqs.len()];
        let bp_meta = self
            .batched_prefill
            .as_ref()
            .map(|(_, l)| (l.batch, l.chunk, l.taps_out_index));
        let mut eligible = Vec::new();
        let mut singletons = Vec::new();
        for (ri, &(_, toks)) in reqs.iter().enumerate() {
            if toks.is_empty() {
                bail!("qwen4exp batched dflash: empty prompt");
            }
            if toks.len() > self.cap {
                bail!(
                    "qwen4exp batched dflash: prompt len {} exceeds cap {}",
                    toks.len(),
                    self.cap
                );
            }
            if let Some((_, bp_chunk, Some(_))) = bp_meta
                && toks.len() <= bp_chunk
            {
                eligible.push(ri);
            } else {
                singletons.push(ri);
            }
        }
        if eligible.len() < 2 {
            singletons.extend(eligible.drain(..));
        }

        if let Some((bp_batch, bp_chunk, Some(taps_idx))) = bp_meta {
            let rope_w = table_width(&self.cfg);
            let hidden = self.cfg.hidden_size;
            let vocab = self.cfg.vocab_size;
            let ple_emb_dim = self.cfg.ple_embed_dim();
            let total = bp_batch * bp_chunk;
            let n_gdn = self.names.gdn.len();
            let gdn_hist = self.cfg.ssm_conv_kernel - 1;
            let gdn_conv_dim = self.verify.layout.gdn_conv_dim;
            let gdn_conv_slot = gdn_hist * gdn_conv_dim;
            let gdn_scan_slot = self.verify.layout.gdn_scan_slot;
            let ple_hist = self.verify.layout.ple_hist;
            let hc_dim = self.verify.layout.hc_dim;
            let ple_slot = ple_hist * hc_dim;
            let kv_w = self.verify.layout.kv_w;

            // kJointSpread = 4 guard (ported from HelgeMagnusKeck/Nibbler-Kernel-Nvidia-Qwen4-35B-A3B,
            // engine/batch.cpp, MIT License): group prompts of similar length so short prompts do not
            // pay extreme padding overhead alongside long prompts.
            const K_JOINT_SPREAD: usize = 4;
            eligible.sort_by_key(|&ri| reqs[ri].1.len());
            let mut off = 0usize;
            while off < eligible.len() {
                let min_len = reqs[eligible[off]].1.len().max(1);
                let mut k = 1usize;
                while k < bp_batch
                    && off + k < eligible.len()
                    && reqs[eligible[off + k]].1.len() <= min_len.saturating_mul(K_JOINT_SPREAD)
                {
                    k += 1;
                }
                if k == 1 {
                    singletons.push(eligible[off]);
                    off += 1;
                    continue;
                }
                let batch_idxs = &eligible[off..off + k];
                off += k;

                let mut ids_buf = vec![0.0f32; total];
                let mut emb_buf = if self.host_embed {
                    vec![0.0f32; total * hidden]
                } else {
                    Vec::new()
                };
                let mut cos_buf = vec![0.0f32; total * rope_w];
                let mut sin_buf = vec![0.0f32; total * rope_w];
                let mut pad_buf = vec![0.0f32; total];
                let mut last_row_buf = vec![0.0f32; bp_batch];
                let mut ple_bufs: Vec<Vec<f32>> = (0..self.ple_modules.len())
                    .map(|_| vec![0.0f32; total * ple_emb_dim])
                    .collect();

                for (i, &ri) in batch_idxs.iter().enumerate() {
                    let tokens = reqs[ri].1;
                    let len_i = tokens.len();
                    let seq_base = i * bp_chunk;
                    if self.host_embed {
                        let emb_table = self
                            .prefill
                            .embed_host()
                            .ok_or_else(|| anyhow!("qwen4exp batched dflash: missing host embed"))?;
                        let rows = host_embeds_for(Some(emb_table), vocab, hidden, tokens)
                            .expect("table is Some");
                        emb_buf[seq_base * hidden..(seq_base + len_i) * hidden]
                            .copy_from_slice(&rows);
                    } else {
                        for (t, &tok) in tokens.iter().enumerate() {
                            ids_buf[seq_base + t] = tok as f32;
                        }
                    }
                    for t in 0..len_i {
                        let (c, s) = mrope_row(&self.cfg, text_section_pos(t), rope_w);
                        let r_off = (seq_base + t) * rope_w;
                        cos_buf[r_off..r_off + rope_w].copy_from_slice(&c);
                        sin_buf[r_off..r_off + rope_w].copy_from_slice(&s);
                        pad_buf[seq_base + t] = 1.0;
                    }
                    last_row_buf[i] = (seq_base + len_i - 1) as f32;
                    if !self.ple_modules.is_empty() {
                        let hd_ple = self.cfg.ple_head_dim;
                        let ple_src = self
                            .prefill
                            .ple_mut()
                            .ok_or_else(|| anyhow!("qwen4exp batched dflash: missing PLE rows"))?;
                        for (mi, hash) in self.ple_hashes.iter().enumerate() {
                            let emb = ngram_embeddings_batch(hash, tokens, &[], hd_ple, ple_src)?;
                            let p_off = seq_base * ple_emb_dim;
                            ple_bufs[mi][p_off..p_off + len_i * ple_emb_dim].copy_from_slice(&emb);
                        }
                    }
                }
                let ple_names: Vec<String> =
                    (0..self.ple_modules.len()).map(ple_embed_input).collect();
                let (bp_graph, bp_layout) = self.batched_prefill.as_mut().unwrap();
                let mut inputs: Vec<(&str, &[f32])> =
                    Vec::with_capacity(6 + ple_names.len() + n_gdn);
                inputs.push(("input_ids", &ids_buf));
                if self.host_embed {
                    inputs.push(("inputs_embeds", &emb_buf));
                }
                inputs.push((ROPE_COS_INPUT, &cos_buf));
                inputs.push((ROPE_SIN_INPUT, &sin_buf));
                inputs.push((PAD_MASK_INPUT, &pad_buf));
                inputs.push((LAST_ROW_INPUT, &last_row_buf));
                for (mi, name) in ple_names.iter().enumerate() {
                    inputs.push((name.as_str(), &ple_bufs[mi]));
                }
                for gi in 0..n_gdn {
                    inputs.push((self.names.gdn[gi][1].as_str(), &self.bp_zero_scan));
                }
                let outs = bp_graph.run(&inputs);
                let kv_outs = bp_layout.kv_out_indices.clone();
                let gdn_conv_outs = bp_layout.gdn_conv_padded_out_indices.clone();
                let gdn_scan_outs = bp_layout.gdn_scan_out_indices.clone();
                let ple_outs = bp_layout.ple_conv_padded_out_indices.clone();
                let tap_w = self.tap_width;

                for (i, &ri) in batch_idxs.iter().enumerate() {
                    let (seq_id, tokens) = reqs[ri];
                    let len_i = tokens.len();
                    let kv_src_off = i * bp_chunk * kv_w;
                    let k_slices: Vec<&[f32]> = kv_outs
                        .iter()
                        .map(|&(k_o, _)| &outs[k_o][kv_src_off..kv_src_off + len_i * kv_w])
                        .collect();
                    let v_slices: Vec<&[f32]> = kv_outs
                        .iter()
                        .map(|&(_, v_o)| &outs[v_o][kv_src_off..kv_src_off + len_i * kv_w])
                        .collect();
                    let gdn_src_off = (i * (gdn_hist + bp_chunk) + len_i) * gdn_conv_dim;
                    let gdn_convs: Vec<&[f32]> = gdn_conv_outs
                        .iter()
                        .map(|&c_o| &outs[c_o][gdn_src_off..gdn_src_off + gdn_conv_slot])
                        .collect();
                    let scan_off = i * gdn_scan_slot;
                    let gdn_scans: Vec<&[f32]> = gdn_scan_outs
                        .iter()
                        .map(|&s_o| &outs[s_o][scan_off..scan_off + gdn_scan_slot])
                        .collect();
                    let ple_src_off = (i * (ple_hist + bp_chunk) + len_i) * hc_dim;
                    let ple_convs: Vec<&[f32]> = ple_outs
                        .iter()
                        .map(|&p_o| &outs[p_o][ple_src_off..ple_src_off + ple_slot])
                        .collect();
                    let slot_idx = self.verify.seed_slot_from_parts(
                        seq_id, tokens, &k_slices, &v_slices, &gdn_convs, &gdn_scans, &ple_convs,
                    )?;
                    let t_off = i * bp_chunk * tap_w;
                    let taps = outs[taps_idx][t_off..t_off + len_i * tap_w].to_vec();
                    self.seed_drafter(slot_idx, tokens, &taps)?;
                    let l_off = i * vocab;
                    let first = rlx_runtime::search::argmax_u32(&outs[0][l_off..l_off + vocab]);
                    results[ri] = Some((seq_id, first));
                }
            }
        }

        for ri in singletons {
            let (seq_id, tokens) = reqs[ri];
            self.prefill.reset()?;
            let logits = self.prefill.prefill_logits(tokens)?;
            let snap = self
                .prefill
                .export_session()
                .ok_or_else(|| anyhow!("qwen4exp batched dflash: prefill export_session failed"))?;
            let slot_idx = self.verify.seed_slot_from_snapshot(seq_id, &snap)?;
            let taps = self.prefill.captured_taps().0.to_vec();
            self.seed_drafter(slot_idx, tokens, &taps)?;
            let first = rlx_runtime::search::argmax_u32(&logits);
            results[ri] = Some((seq_id, first));
        }

        Ok(results.into_iter().map(|r| r.expect("all filled")).collect())
    }

    /// Run one batched speculative round across all active slots.
    /// Returns `(seq_id, emitted_tokens, drafted_count, accepted_count)` per slot,
    /// where `emitted_tokens` has length `accepted + 1` (accepted drafts + bonus token).
    pub fn spec_step_slots(
        &mut self,
        active: &[(u64, u32)],
    ) -> Result<Vec<(u64, Vec<u32>, usize, usize)>> {
        if active.is_empty() {
            return Ok(Vec::new());
        }
        let t_total = self.prof.then(std::time::Instant::now);
        let max_draft = self.block_k.saturating_sub(1);
        let tap_w = self.tap_width;
        let vocab = self.cfg.vocab_size;
        let argmax_mode = self.verify.layout.argmax_logits;

        let t_prop = self.prof.then(std::time::Instant::now);
        let mut slot_idxs: Vec<usize> = Vec::with_capacity(active.len());
        let mut prop_reqs: Vec<(usize, u32)> = Vec::with_capacity(active.len());
        for &(seq_id, anchor) in active {
            let slot_idx = self
                .verify
                .find_slot(seq_id)
                .ok_or_else(|| anyhow!("qwen4exp batched dflash: missing slot for {seq_id}"))?;
            slot_idxs.push(slot_idx);
            prop_reqs.push((slot_idx, anchor));
        }
        let raw_drafts: Vec<Vec<u32>> = match &mut self.drafters {
            DraftPool::Shared(d) => d.propose_batch(&prop_reqs)?,
            DraftPool::PerSlot(list) => {
                let mut v = Vec::with_capacity(prop_reqs.len());
                for &(slot_idx, anchor) in &prop_reqs {
                    let (draft, _) = list[slot_idx].propose(anchor)?;
                    v.push(draft);
                }
                v
            }
        };
        let mut drafts: Vec<Vec<u32>> = Vec::with_capacity(active.len());
        let mut verify_seqs: Vec<Vec<u32>> = Vec::with_capacity(active.len());
        for (idx, (&(_, anchor), mut draft)) in active.iter().zip(raw_drafts).enumerate() {
            let slot_idx = slot_idxs[idx];
            let remaining = self.verify.slots[slot_idx]
                .as_ref()
                .map(|s| self.cap.saturating_sub(s.pos + 1))
                .unwrap_or(0);
            draft.truncate(max_draft.min(remaining));
            let mut seq = Vec::with_capacity(1 + draft.len());
            seq.push(anchor);
            seq.extend_from_slice(&draft);
            drafts.push(draft);
            verify_seqs.push(seq);
        }
        let propose_ms = t_prop.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);

        let t_ver = self.prof.then(std::time::Instant::now);
        let items: Vec<(u64, &[u32])> = active
            .iter()
            .zip(verify_seqs.iter())
            .map(|(&(seq_id, _), seq)| (seq_id, seq.as_slice()))
            .collect();
        let ver_outs = self
            .verify
            .verify_step_slots_with_ple(&items, self.prefill.ple_mut())?;
        let verify_ms = t_ver.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);
        let out_map: std::collections::HashMap<u64, BatchedVerifyOut> =
            ver_outs.into_iter().collect();

        let mut commits: Vec<(u64, usize)> = Vec::with_capacity(active.len());
        let mut out_rows: Vec<(u64, Vec<u32>, usize, usize)> = Vec::with_capacity(active.len());
        let mut inject_jobs: Vec<(usize, Vec<f32>, Vec<u32>, usize, usize)> =
            Vec::with_capacity(active.len());
        let mut total_accepted = 0usize;

        for (idx, &(seq_id, _)) in active.iter().enumerate() {
            let slot_idx = slot_idxs[idx];
            let draft = &drafts[idx];
            let vo = &out_map[&seq_id];
            let mut target_toks = Vec::with_capacity(vo.real);
            if argmax_mode {
                for &v in &vo.logits_or_toks {
                    target_toks.push(v as u32);
                }
            } else {
                for t in 0..vo.real {
                    let row = &vo.logits_or_toks[t * vocab..(t + 1) * vocab];
                    target_toks.push(rlx_runtime::search::argmax_u32(row));
                }
            }
            let mut accepted = 0usize;
            while accepted < draft.len() && target_toks[accepted] == draft[accepted] {
                accepted += 1;
            }
            total_accepted += accepted;
            let bonus = target_toks[accepted];
            let commit = accepted + 1;
            let mut emitted = Vec::with_capacity(commit);
            emitted.extend_from_slice(&draft[..accepted]);
            emitted.push(bonus);
            commits.push((seq_id, accepted));
            if tap_w > 0 {
                let taps = vo.taps[..commit * tap_w].to_vec();
                let committed_seq = verify_seqs[idx][..commit].to_vec();
                inject_jobs.push((slot_idx, taps, committed_seq, draft.len(), accepted));
            }
            out_rows.push((seq_id, emitted, draft.len(), accepted));
        }

        let t_commit = self.prof.then(std::time::Instant::now);
        self.verify.commit_verify_slots(&commits)?;
        let commit_ms = t_commit.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);

        let t_inj = self.prof.then(std::time::Instant::now);
        match &mut self.drafters {
            DraftPool::Shared(d) => {
                for (slot_idx, _, emitted, draft_len, accepted) in &inject_jobs {
                    let em_len = emitted.len();
                    d.record_history(*slot_idx, emitted);
                    d.notify_slot_accepted(*slot_idx, *draft_len, *accepted, em_len);
                }
                let batch_taps: Vec<(usize, &[f32])> = inject_jobs
                    .iter()
                    .map(|(slot_idx, taps, _, _, _)| (*slot_idx, taps.as_slice()))
                    .collect();
                d.inject_batch(&batch_taps)?;
            }
            DraftPool::PerSlot(list) => {
                for (slot_idx, taps, emitted, draft_len, accepted) in inject_jobs {
                    list[slot_idx].record_history(&emitted);
                    list[slot_idx].notify_accepted(draft_len, accepted);
                    list[slot_idx].inject(&taps)?;
                }
            }
        }
        let inject_ms = t_inj.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);
        if let Some(t) = t_total {
            eprintln!(
                "[qwen4exp-batched-dflash-step] n={} accepted={} propose_ms={:.2} verify_ms={:.2} commit_ms={:.2} inject_ms={:.2} total_ms={:.2}",
                active.len(),
                total_accepted,
                propose_ms,
                verify_ms,
                commit_ms,
                inject_ms,
                t.elapsed().as_secs_f64() * 1e3,
            );
        }

        Ok(out_rows)
    }

    pub fn release_slot(&mut self, seq_id: u64) {
        let slot = self.verify.find_slot(seq_id);
        self.verify.release_slot(seq_id);
        if let Some(b) = slot {
            match &mut self.drafters {
                DraftPool::Shared(d) => d.reset_slot(b),
                DraftPool::PerSlot(list) => {
                    if let Some(d) = list.get_mut(b) {
                        d.reset();
                    }
                }
            }
        }
    }
}

#[derive(Clone)]
struct SlotState {
    seq_id: u64,
    pos: usize,
    mrope_pos: usize,
    ngram_history: Vec<u32>,
}

/// Fused continuous-batching runner for Qwen4Exp.
///
/// Prefills run through a shared-weight `Qwen4ExpRunner` (`prefill_only = true`,
/// `ScanState::Portable`), and all active decodes execute together in one
/// `m = max_batch` graph step.
pub struct Qwen4BatchedRunner {
    cfg: Qwen4ExpConfig,
    device: Device,
    max_batch: usize,
    cap: usize,
    scan: ScanState,
    host_embed: bool,
    resident_handles: bool,
    prefill: Qwen4ExpRunner,
    short_prefill: Option<Qwen4ExpRunner>,
    short_prefill_chunk: usize,
    batched_prefill: Option<(CompiledGraph, BatchedPrefillLayout)>,
    bp_zero_scan: Vec<f32>,
    decode: CompiledGraph,
    layout: BatchedDecodeLayout,
    names: DecodeNames,
    ple_modules: Vec<usize>,
    ple_hashes: Vec<PleHash>,
    max_ngram: usize,
    slots: Vec<Option<SlotState>>,
    snap_recycle: Vec<Vec<f32>>,
    // Host-side state backing when `!resident_handles` (or `scan == Portable`).
    attn_k: Vec<Vec<f32>>,
    attn_v: Vec<Vec<f32>>,
    gdn_conv: Vec<Vec<f32>>,
    gdn_scan: Vec<Vec<f32>>,
    ple_conv: Vec<Vec<f32>>,
    // Reusable step input buffers.
    ids_buf: Vec<f32>,
    emb_buf: Vec<f32>,
    cos_buf: Vec<f32>,
    sin_buf: Vec<f32>,
    pad_buf: Vec<f32>,
    mask_buf: Vec<f32>,
    ple_bufs: Vec<Vec<f32>>,
}

fn f32_slice_as_bytes(s: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

impl Qwen4BatchedRunner {
    /// Open a GGUF checkpoint for fused batched serving with `max_batch` slots.
    pub fn open(path: impl AsRef<Path>, opts: RunnerOptions, max_batch: usize) -> Result<Self> {
        let path = path.as_ref();
        let cfg = Qwen4ExpConfig::from_gguf_path(path)
            .with_context(|| format!("qwen4exp batched: reading metadata from {path:?}"))?;
        if max_batch == 0 {
            bail!("qwen4exp batched: max_batch must be >= 1");
        }
        if opts.mtp.is_some() {
            bail!("qwen4exp batched: MTP is not supported with --fused");
        }
        if opts.qsa_long_ctx {
            bail!("qwen4exp batched: --qsa-long-ctx is not yet supported with --fused");
        }
        if opts.kv_quant != KvQuantMode::F32 {
            bail!("qwen4exp batched: --fused currently requires F32 KV (--kv-bits 0)");
        }
        let max_cap = cfg.indexer_budget.saturating_sub(1);
        let cap = if opts.cap == 0 { max_cap } else { opts.cap };
        if cap == 0 || !cfg.qsa_is_dense(cap + 1) {
            bail!(
                "qwen4exp batched: cap={cap} requires cap + 1 <= indexer_budget ({})",
                cfg.indexer_budget
            );
        }
        let scan = opts.scan.unwrap_or_else(|| scan_state_for(opts.device));
        let scope = next_param_scope(path);

        let mut raw_loader = rlx_core::weight_loader::load_from_path(path_str(path)?)
            .with_context(|| format!("qwen4exp batched: opening {path:?}"))?;
        let mut shared_loader = SharedPackedLoader::new(raw_loader.as_mut());

        let embed_host = if opts.host_embed {
            let (emb, shape) = shared_loader
                .take(EMBED_KEY)
                .with_context(|| format!("qwen4exp batched: loading host {EMBED_KEY}"))?;
            if shape != [cfg.vocab_size, cfg.hidden_size] {
                bail!(
                    "qwen4exp batched: {EMBED_KEY} has shape {shape:?}, expected [{}, {}]",
                    cfg.vocab_size,
                    cfg.hidden_size
                );
            }
            Some(emb)
        } else {
            None
        };

        let mut prefill = Qwen4ExpRunner::open_prefill_shared(
            cfg.clone(),
            &opts,
            cap,
            &mut shared_loader,
            &scope,
        )?;
        prefill.set_embed_host(embed_host);
        Qwen4ExpRunner::attach_ple_rows(&mut prefill, path, &opts)?;

        let short_prefill_chunk = if opts.prefill_chunk > 128 { 128 } else { 0 };
        let short_prefill = if short_prefill_chunk > 0 {
            let mut short_opts = opts.clone();
            short_opts.prefill_chunk = short_prefill_chunk;
            Some(Qwen4ExpRunner::open_prefill_shared(
                cfg.clone(),
                &short_opts,
                cap,
                &mut shared_loader,
                &scope,
            )?)
        } else {
            None
        };

        let batched_prefill = if max_batch >= 2 && opts.prefill_chunk >= 128 {
            let bp_batch = rlx_ir::env::var("RLX_BATCHED_DFLASH_BP_BATCH")
                .and_then(|v| v.trim().parse::<usize>().ok())
                .filter(|&n| n >= 2)
                .unwrap_or_else(|| max_batch.min(4))
                .min(max_batch);
            let bp_chunk = rlx_ir::env::var("RLX_BATCHED_DFLASH_BP_CHUNK")
                .and_then(|v| v.trim().parse::<usize>().ok())
                .filter(|&n| n >= 64)
                .unwrap_or(128usize)
                .min(opts.prefill_chunk);
            let (bp_built, bp_layout) =
                with_weight_source(&cfg, &mut shared_loader, opts.packed, |src| {
                    build_qwen4exp_batched_prefill_flow(
                        &cfg,
                        src,
                        bp_batch,
                        bp_chunk,
                        opts.host_embed,
                    )
                })?;
            let bp_graph = rlx_runtime::with_param_sharing_scope(&scope, || {
                compile_built(bp_built, opts.device)
            })?;
            Some((bp_graph, bp_layout))
        } else {
            None
        };

        let (decode_built, layout) = with_weight_source(&cfg, &mut shared_loader, opts.packed, |src| {
            build_qwen4exp_batched_decode_flow(&cfg, src, max_batch, cap, opts.host_embed, scan)
        })?;
        let decode = rlx_runtime::with_param_sharing_scope(&scope, || {
            compile_built(decode_built, opts.device)
        })?;

        Ok(Self::finish(
            cfg,
            opts.device,
            max_batch,
            cap,
            scan,
            opts.host_embed,
            prefill,
            short_prefill,
            short_prefill_chunk,
            batched_prefill,
            decode,
            layout,
        ))
    }

    /// Build from caller-supplied synthetic [`WeightSource`]s (for unit tests).
    pub fn from_sources(
        cfg: Qwen4ExpConfig,
        prefill_weights: &mut dyn WeightSource,
        decode_weights: &mut dyn WeightSource,
        opts: RunnerOptions,
        max_batch: usize,
    ) -> Result<Self> {
        Self::from_sources_inner(
            cfg,
            prefill_weights,
            None,
            decode_weights,
            opts,
            max_batch,
            0,
            0,
        )
    }

    /// Build from caller-supplied synthetic [`WeightSource`]s including a
    /// [`build_qwen4exp_batched_prefill_flow`] graph (for unit tests).
    #[allow(clippy::too_many_arguments)]
    pub fn from_sources_with_batched_prefill(
        cfg: Qwen4ExpConfig,
        prefill_weights: &mut dyn WeightSource,
        batched_prefill_weights: &mut dyn WeightSource,
        decode_weights: &mut dyn WeightSource,
        opts: RunnerOptions,
        max_batch: usize,
        bp_batch: usize,
        bp_chunk: usize,
    ) -> Result<Self> {
        Self::from_sources_inner(
            cfg,
            prefill_weights,
            Some(batched_prefill_weights),
            decode_weights,
            opts,
            max_batch,
            bp_batch,
            bp_chunk,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_sources_inner(
        cfg: Qwen4ExpConfig,
        prefill_weights: &mut dyn WeightSource,
        batched_prefill_weights: Option<&mut dyn WeightSource>,
        decode_weights: &mut dyn WeightSource,
        opts: RunnerOptions,
        max_batch: usize,
        bp_batch: usize,
        bp_chunk: usize,
    ) -> Result<Self> {
        if max_batch == 0 {
            bail!("qwen4exp batched: max_batch must be >= 1");
        }
        let max_cap = cfg.indexer_budget.saturating_sub(1);
        let cap = if opts.cap == 0 { max_cap } else { opts.cap };
        if cap == 0 || !cfg.qsa_is_dense(cap + 1) {
            bail!(
                "qwen4exp batched: cap={cap} requires cap + 1 <= indexer_budget ({})",
                cfg.indexer_budget
            );
        }
        let scan = opts.scan.unwrap_or_else(|| scan_state_for(opts.device));
        let mut pre_opts = opts.clone();
        pre_opts.cap = cap;
        pre_opts.prefill_chunk = 1;
        pre_opts.prefill_only = true;
        pre_opts.scan = Some(ScanState::Portable);
        pre_opts.qsa_long_ctx = false;
        pre_opts.kv_quant = KvQuantMode::F32;
        let prefill = Qwen4ExpRunner::from_source(cfg.clone(), prefill_weights, pre_opts)?;

        let batched_prefill = if let Some(bp_w) = batched_prefill_weights {
            let mut sharded = crate::tp::ShardedExpertWeightSource::new(bp_w, crate::tp::current());
            let mut split = SplitMergedSource::new(&cfg, &mut sharded);
            let (bp_built, bp_layout) = build_qwen4exp_batched_prefill_flow(
                &cfg,
                &mut split,
                bp_batch,
                bp_chunk,
                opts.host_embed,
            )?;
            let bp_graph = compile_built(bp_built, opts.device)?;
            Some((bp_graph, bp_layout))
        } else {
            None
        };

        let mut sharded = crate::tp::ShardedExpertWeightSource::new(decode_weights, crate::tp::current());
        let mut split = SplitMergedSource::new(&cfg, &mut sharded);
        let (decode_built, layout) = build_qwen4exp_batched_decode_flow(
            &cfg,
            &mut split,
            max_batch,
            cap,
            opts.host_embed,
            scan,
        )?;
        let decode = compile_built(decode_built, opts.device)?;
        Ok(Self::finish(
            cfg,
            opts.device,
            max_batch,
            cap,
            scan,
            opts.host_embed,
            prefill,
            None,
            0,
            batched_prefill,
            decode,
            layout,
        ))
    }

    pub fn with_ple_rows(mut self, rows: Box<dyn PleRowSource + Send>) -> Self {
        self.prefill = self.prefill.with_ple_rows(rows);
        self
    }

    #[allow(clippy::too_many_arguments)]
    fn finish(
        cfg: Qwen4ExpConfig,
        device: Device,
        max_batch: usize,
        cap: usize,
        scan: ScanState,
        host_embed: bool,
        prefill: Qwen4ExpRunner,
        short_prefill: Option<Qwen4ExpRunner>,
        short_prefill_chunk: usize,
        batched_prefill: Option<(CompiledGraph, BatchedPrefillLayout)>,
        mut decode: CompiledGraph,
        layout: BatchedDecodeLayout,
    ) -> Self {
        let names = DecodeNames::new(&cfg);
        let n_attn = names.attn.len();
        let n_gdn = names.gdn.len();
        let n_ple = names.ple.len();

        let resident_handles = device == Device::Metal
            && scan == ScanState::InPlace
            && rlx_core::gpu_kv::device_supports_resident_kv_row_feed(device);
        if resident_handles {
            for ai in 0..n_attn {
                let _ = decode.bind_gpu_handle_zeroed(&names.attn[ai][0]);
                let _ = decode.bind_gpu_handle_zeroed(&names.attn[ai][1]);
            }
            for gi in 0..n_gdn {
                let _ = decode.bind_gpu_handle_zeroed(&names.gdn[gi][0]);
            }
            for pi in 0..n_ple {
                let _ = decode.bind_gpu_handle_zeroed(&names.ple[pi]);
            }
        }

        let attn_slot = cap * layout.kv_w;
        let attn_k = if resident_handles {
            Vec::new()
        } else {
            vec![vec![0.0f32; max_batch * attn_slot]; n_attn]
        };
        let attn_v = if resident_handles {
            Vec::new()
        } else {
            vec![vec![0.0f32; max_batch * attn_slot]; n_attn]
        };
        let gdn_conv = if resident_handles {
            Vec::new()
        } else {
            vec![vec![0.0f32; max_batch * layout.gdn_conv_slot]; n_gdn]
        };
        let gdn_scan = if scan == ScanState::Portable {
            vec![vec![0.0f32; max_batch * layout.gdn_scan_slot]; n_gdn]
        } else {
            Vec::new()
        };
        let ple_conv = if resident_handles {
            Vec::new()
        } else {
            vec![vec![0.0f32; max_batch * layout.ple_conv_slot]; n_ple]
        };

        let ple_modules: Vec<usize> = (0..cfg.num_hidden_layers)
            .filter_map(|l| cfg.ple_layer_index(l))
            .collect();
        let ple_hashes: Vec<PleHash> = ple_modules
            .iter()
            .map(|&pi| PleHash::derive(&cfg, pi))
            .collect();
        let max_ngram = ple_hashes
            .iter()
            .map(|h| h.ngram_size)
            .max()
            .unwrap_or(1);

        let rope_w = table_width(&cfg);
        let ple_bufs = (0..ple_modules.len())
            .map(|_| vec![0.0f32; max_batch * cfg.ple_embed_dim()])
            .collect();

        let bp_zero_scan = batched_prefill
            .as_ref()
            .map(|(_, l)| vec![0.0f32; l.batch * l.gdn_scan_slot])
            .unwrap_or_default();

        Self {
            cfg: cfg.clone(),
            device,
            max_batch,
            cap,
            scan,
            host_embed,
            resident_handles,
            prefill,
            short_prefill,
            short_prefill_chunk,
            batched_prefill,
            bp_zero_scan,
            decode,
            layout,
            names,
            ple_modules,
            ple_hashes,
            max_ngram,
            slots: vec![None; max_batch],
            snap_recycle: Vec::new(),
            attn_k,
            attn_v,
            gdn_conv,
            gdn_scan,
            ple_conv,
            ids_buf: vec![0.0f32; max_batch],
            emb_buf: vec![0.0f32; if host_embed { max_batch * cfg.hidden_size } else { 0 }],
            cos_buf: vec![0.0f32; max_batch * rope_w],
            sin_buf: vec![0.0f32; max_batch * rope_w],
            pad_buf: vec![0.0f32; max_batch],
            mask_buf: vec![0.0f32; max_batch * (cap + 1)],
            ple_bufs,
        }
    }

    pub fn config(&self) -> &Qwen4ExpConfig {
        &self.cfg
    }

    pub fn device(&self) -> Device {
        self.device
    }

    pub fn vocab_size(&self) -> usize {
        self.cfg.vocab_size
    }

    pub fn max_batch(&self) -> usize {
        self.max_batch
    }

    pub fn cap(&self) -> usize {
        self.cap
    }

    pub fn active_slots(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }

    fn find_slot(&self, seq_id: u64) -> Option<usize> {
        self.slots
            .iter()
            .position(|s| s.as_ref().is_some_and(|st| st.seq_id == seq_id))
    }

    fn alloc_slot(&self, seq_id: u64) -> Result<usize> {
        if let Some(b) = self.find_slot(seq_id) {
            return Ok(b);
        }
        self.slots
            .iter()
            .position(|s| s.is_none())
            .ok_or_else(|| anyhow!("qwen4exp batched: all {} slots are occupied", self.max_batch))
    }

    /// Prefill `tokens` into a free slot and return first-token logits.
    pub fn prefill_slot(&mut self, seq_id: u64, tokens: &[u32]) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            bail!("qwen4exp batched: prefill needs at least one token");
        }
        if tokens.len() > self.cap {
            bail!(
                "qwen4exp batched: prompt length {} exceeds cap {}",
                tokens.len(),
                self.cap
            );
        }
        let b = self.alloc_slot(seq_id)?;
        let use_short = self.short_prefill.is_some() && tokens.len() <= self.short_prefill_chunk;
        let (logits, snap) = if use_short {
            let ple = self.prefill.take_ple();
            let emb = self.prefill.take_embed_host();
            let short = self.short_prefill.as_mut().expect("checked is_some");
            short.set_ple(ple);
            short.set_embed_host(emb);
            let res = (|| -> Result<_> {
                short.reset()?;
                let logits = short.prefill_logits(tokens)?;
                let snap = short.export_session_into(&mut self.snap_recycle).ok_or_else(|| {
                    anyhow!("qwen4exp batched: short_prefill export_session returned None")
                })?;
                Ok((logits, snap))
            })();
            let ple_back = short.take_ple();
            let emb_back = short.take_embed_host();
            self.prefill.set_ple(ple_back);
            self.prefill.set_embed_host(emb_back);
            res?
        } else {
            self.prefill.reset()?;
            let logits = self.prefill.prefill_logits(tokens)?;
            let snap = self
                .prefill
                .export_session_into(&mut self.snap_recycle)
                .ok_or_else(|| anyhow!("qwen4exp batched: prefill export_session returned None"))?;
            (logits, snap)
        };

        let pos = snap.kv.past_len;
        let kv_w = self.layout.kv_w;
        let attn_slot = self.cap * kv_w;
        let n_attn = self.names.attn.len();
        let n_gdn = self.names.gdn.len();
        let n_ple = self.names.ple.len();

        let extra = snap
            .extra
            .as_ref()
            .ok_or_else(|| anyhow!("qwen4exp batched: snapshot missing extra state"))?;
        let tensor_map: std::collections::HashMap<&str, &[f32]> = extra
            .tensors
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_slice()))
            .collect();

        // Update GDN scan state (InPlace param or Portable host vec).
        let gdn_scan_slot = self.layout.gdn_scan_slot;
        for gi in 0..n_gdn {
            let key = format!("gdn.{gi}.scan");
            let src = tensor_map
                .get(key.as_str())
                .ok_or_else(|| anyhow!("qwen4exp batched: missing snapshot tensor {key}"))?;
            if src.len() != gdn_scan_slot {
                bail!(
                    "qwen4exp batched: {key} len {} != expected {gdn_scan_slot}",
                    src.len()
                );
            }
            if self.scan == ScanState::InPlace {
                let name = &self.names.gdn[gi][1];
                let byte_off = b * gdn_scan_slot * std::mem::size_of::<f32>();
                if !self
                    .decode
                    .set_param_range(name, byte_off, f32_slice_as_bytes(src))
                {
                    let mut whole = self
                        .decode
                        .read_gpu_handle(name)
                        .unwrap_or_else(|| vec![0.0f32; self.max_batch * gdn_scan_slot]);
                    let start = b * gdn_scan_slot;
                    whole[start..start + gdn_scan_slot].copy_from_slice(src);
                    self.decode.set_param(name, &whole);
                }
            } else {
                let start = b * gdn_scan_slot;
                self.gdn_scan[gi][start..start + gdn_scan_slot].copy_from_slice(src);
            }
        }

        let gdn_conv_slot = self.layout.gdn_conv_slot;
        let ple_conv_slot = self.layout.ple_conv_slot;

        // Collect all slices to write for slot `b`.
        let gdn_conv_srcs: Vec<&[f32]> = (0..n_gdn)
            .map(|gi| {
                let key = format!("gdn.{gi}.conv");
                tensor_map
                    .get(key.as_str())
                    .copied()
                    .ok_or_else(|| anyhow!("qwen4exp batched: missing snapshot tensor {key}"))
            })
            .collect::<Result<_>>()?;
        let ple_conv_srcs: Vec<&[f32]> = (0..n_ple)
            .map(|pi| {
                let key = format!("ple.{pi}.conv");
                tensor_map
                    .get(key.as_str())
                    .copied()
                    .ok_or_else(|| anyhow!("qwen4exp batched: missing snapshot tensor {key}"))
            })
            .collect::<Result<_>>()?;

        if self.resident_handles {
            let mut items: Vec<(&str, usize)> = Vec::with_capacity(n_attn * 2 + n_gdn + n_ple);
            for ai in 0..n_attn {
                items.push((&self.names.attn[ai][0], self.max_batch * attn_slot));
                items.push((&self.names.attn[ai][1], self.max_batch * attn_slot));
            }
            for gi in 0..n_gdn {
                items.push((&self.names.gdn[gi][0], self.max_batch * gdn_conv_slot));
            }
            for pi in 0..n_ple {
                items.push((&self.names.ple[pi], self.max_batch * ple_conv_slot));
            }
            let kv_span = pos * kv_w;
            let attn_off = b * attn_slot;
            let gdn_off = b * gdn_conv_slot;
            let ple_off = b * ple_conv_slot;
            let ok = self.decode.write_gpu_handles_f32_in_place(
                &items,
                &[],
                &mut |slices: &mut [&mut [f32]]| {
                    let mut idx = 0;
                    for ai in 0..n_attn {
                        slices[idx][attn_off..attn_off + kv_span]
                            .copy_from_slice(&snap.kv.layers_k[ai][..kv_span]);
                        if kv_span < attn_slot {
                            slices[idx][attn_off + kv_span..attn_off + attn_slot].fill(0.0);
                        }
                        idx += 1;
                        slices[idx][attn_off..attn_off + kv_span]
                            .copy_from_slice(&snap.kv.layers_v[ai][..kv_span]);
                        if kv_span < attn_slot {
                            slices[idx][attn_off + kv_span..attn_off + attn_slot].fill(0.0);
                        }
                        idx += 1;
                    }
                    for gi in 0..n_gdn {
                        slices[idx][gdn_off..gdn_off + gdn_conv_slot]
                            .copy_from_slice(gdn_conv_srcs[gi]);
                        idx += 1;
                    }
                    for pi in 0..n_ple {
                        slices[idx][ple_off..ple_off + ple_conv_slot]
                            .copy_from_slice(ple_conv_srcs[pi]);
                        idx += 1;
                    }
                },
            );
            if !ok {
                bail!("qwen4exp batched: write_gpu_handles_f32_in_place failed for slot {b}");
            }
        } else {
            let kv_span = pos * kv_w;
            let attn_off = b * attn_slot;
            for ai in 0..n_attn {
                self.attn_k[ai][attn_off..attn_off + kv_span]
                    .copy_from_slice(&snap.kv.layers_k[ai][..kv_span]);
                self.attn_k[ai][attn_off + kv_span..attn_off + attn_slot].fill(0.0);
                self.attn_v[ai][attn_off..attn_off + kv_span]
                    .copy_from_slice(&snap.kv.layers_v[ai][..kv_span]);
                self.attn_v[ai][attn_off + kv_span..attn_off + attn_slot].fill(0.0);
            }
            let gdn_off = b * gdn_conv_slot;
            for gi in 0..n_gdn {
                self.gdn_conv[gi][gdn_off..gdn_off + gdn_conv_slot]
                    .copy_from_slice(gdn_conv_srcs[gi]);
            }
            let ple_off = b * ple_conv_slot;
            for pi in 0..n_ple {
                self.ple_conv[pi][ple_off..ple_off + ple_conv_slot]
                    .copy_from_slice(ple_conv_srcs[pi]);
            }
        }

        let mrope_pos = extra
            .scalars
            .iter()
            .find(|(k, _)| k == "mrope_pos")
            .map(|(_, v)| *v as usize)
            .unwrap_or(pos);
        let ngram_history = extra
            .u32_vecs
            .iter()
            .find(|(k, _)| k == "ple.history")
            .map(|(_, v)| v.clone())
            .unwrap_or_default();

        self.slots[b] = Some(SlotState {
            seq_id,
            pos,
            mrope_pos,
            ngram_history,
        });
        drop(tensor_map);
        drop(gdn_conv_srcs);
        drop(ple_conv_srcs);
        const MAX_RECYCLE_BUFS: usize = 256;
        let mut recycle_buf = |v: Vec<f32>| {
            if self.snap_recycle.len() < MAX_RECYCLE_BUFS && v.capacity() > 0 {
                self.snap_recycle.push(v);
            }
        };
        for v in snap.kv.layers_k {
            recycle_buf(v);
        }
        for v in snap.kv.layers_v {
            recycle_buf(v);
        }
        if let Some(ex) = snap.extra {
            for (_, v) in ex.tensors {
                recycle_buf(v);
            }
        }
        Ok(logits)
    }

    /// Prefill multiple prompts, packing eligible prompts (`len <= bp_chunk`) into
    /// shared-weight [`build_qwen4exp_batched_prefill_flow`] passes so weights are
    /// read once per batch of `bp_batch` sequences instead of once per prompt.
    pub fn prefill_slots_batched(
        &mut self,
        reqs: &[(u64, &[u32])],
    ) -> Result<Vec<(u64, Vec<f32>)>> {
        if reqs.is_empty() {
            return Ok(Vec::new());
        }
        let Some((_, bp_layout)) = self.batched_prefill.as_ref() else {
            let mut out = Vec::with_capacity(reqs.len());
            for &(seq_id, tokens) in reqs {
                out.push((seq_id, self.prefill_slot(seq_id, tokens)?));
            }
            return Ok(out);
        };
        let bp_batch = bp_layout.batch;
        let bp_chunk = bp_layout.chunk;

        let mut results: Vec<Option<(u64, Vec<f32>)>> = vec![None; reqs.len()];
        let mut eligible: Vec<usize> = Vec::new();
        let mut ineligible: Vec<usize> = Vec::new();
        for (ri, &(_, tokens)) in reqs.iter().enumerate() {
            if tokens.is_empty() {
                bail!("qwen4exp batched prefill: prefill needs at least one token");
            }
            if tokens.len() > self.cap {
                bail!(
                    "qwen4exp batched prefill: prompt length {} exceeds cap {}",
                    tokens.len(),
                    self.cap
                );
            }
            if tokens.len() <= bp_chunk {
                eligible.push(ri);
            } else {
                ineligible.push(ri);
            }
        }

        if eligible.len() < 2 {
            let mut out = Vec::with_capacity(reqs.len());
            for &(seq_id, tokens) in reqs {
                out.push((seq_id, self.prefill_slot(seq_id, tokens)?));
            }
            return Ok(out);
        }

        let rope_w = table_width(&self.cfg);
        let hidden = self.cfg.hidden_size;
        let vocab = self.cfg.vocab_size;
        let kv_w = self.layout.kv_w;
        let attn_slot = self.cap * kv_w;
        let gdn_hist = self.layout.gdn_hist;
        let gdn_conv_dim = self.layout.gdn_conv_dim;
        let gdn_conv_slot = self.layout.gdn_conv_slot;
        let gdn_scan_slot = self.layout.gdn_scan_slot;
        let ple_hist = self.layout.ple_hist;
        let hc_dim = self.cfg.hc_dim();
        let ple_conv_slot = self.layout.ple_conv_slot;
        let ple_emb_dim = self.cfg.ple_embed_dim();
        let n_attn = self.names.attn.len();
        let n_gdn = self.names.gdn.len();
        let n_ple = self.names.ple.len();
        let total = bp_batch * bp_chunk;
        let keep_hist = self.max_ngram.saturating_sub(1);

        let mut offset = 0usize;
        while offset < eligible.len() {
            let rem = eligible.len() - offset;
            if rem == 1 {
                let ri = eligible[offset];
                let (seq_id, tokens) = reqs[ri];
                results[ri] = Some((seq_id, self.prefill_slot(seq_id, tokens)?));
                break;
            }
            let k = rem.min(bp_batch);
            let batch_indices = &eligible[offset..offset + k];
            offset += k;

            // Reserve distinct decode slots before running the batch forward.
            let mut b_slots: Vec<usize> = Vec::with_capacity(k);
            for &ri in batch_indices {
                let seq_id = reqs[ri].0;
                let b = if let Some(existing) = self.find_slot(seq_id) {
                    existing
                } else {
                    self.slots
                        .iter()
                        .enumerate()
                        .position(|(idx, s)| s.is_none() && !b_slots.contains(&idx))
                        .ok_or_else(|| {
                            anyhow!("qwen4exp batched: all {} slots are occupied", self.max_batch)
                        })?
                };
                b_slots.push(b);
            }

            let mut ids_buf = vec![0.0f32; total];
            let mut emb_buf = if self.host_embed {
                vec![0.0f32; total * hidden]
            } else {
                Vec::new()
            };
            let mut cos_buf = vec![0.0f32; total * rope_w];
            let mut sin_buf = vec![0.0f32; total * rope_w];
            let mut pad_buf = vec![0.0f32; total];
            let mut last_row_buf = vec![0.0f32; bp_batch];
            let mut ple_bufs: Vec<Vec<f32>> = (0..self.ple_modules.len())
                .map(|_| vec![0.0f32; total * ple_emb_dim])
                .collect();

            for (i, &ri) in batch_indices.iter().enumerate() {
                let tokens = reqs[ri].1;
                let len_i = tokens.len();
                let seq_base = i * bp_chunk;
                if self.host_embed {
                    let emb_table = self.prefill.embed_host().ok_or_else(|| {
                        anyhow!("qwen4exp batched prefill: host_embed enabled but table is missing")
                    })?;
                    let rows = host_embeds_for(Some(emb_table), vocab, hidden, tokens)
                        .expect("table is Some");
                    emb_buf[seq_base * hidden..(seq_base + len_i) * hidden].copy_from_slice(&rows);
                } else {
                    for (t, &tok) in tokens.iter().enumerate() {
                        ids_buf[seq_base + t] = tok as f32;
                    }
                }
                for t in 0..len_i {
                    let (c, s) = mrope_row(&self.cfg, text_section_pos(t), rope_w);
                    let r_off = (seq_base + t) * rope_w;
                    cos_buf[r_off..r_off + rope_w].copy_from_slice(&c);
                    sin_buf[r_off..r_off + rope_w].copy_from_slice(&s);
                    pad_buf[seq_base + t] = 1.0;
                }
                last_row_buf[i] = (seq_base + len_i - 1) as f32;

                if !self.ple_modules.is_empty() {
                    let hd_ple = self.cfg.ple_head_dim;
                    let ple_src = self.prefill.ple_mut().ok_or_else(|| {
                        anyhow!("qwen4exp batched prefill: PLE row source not attached")
                    })?;
                    for (mi, hash) in self.ple_hashes.iter().enumerate() {
                        let emb = ngram_embeddings_batch(hash, tokens, &[], hd_ple, ple_src)?;
                        let off = seq_base * ple_emb_dim;
                        ple_bufs[mi][off..off + len_i * ple_emb_dim].copy_from_slice(&emb);
                    }
                }
            }

            let ple_names: Vec<String> = (0..self.ple_modules.len())
                .map(ple_embed_input)
                .collect();
            let (bp_graph, bp_layout) = self.batched_prefill.as_mut().expect("checked is_some");
            let mut inputs: Vec<(&str, &[f32])> =
                Vec::with_capacity(6 + self.ple_modules.len() + n_gdn);
            inputs.push(("input_ids", &ids_buf));
            if self.host_embed {
                inputs.push(("inputs_embeds", &emb_buf));
            }
            inputs.push((ROPE_COS_INPUT, &cos_buf));
            inputs.push((ROPE_SIN_INPUT, &sin_buf));
            inputs.push((PAD_MASK_INPUT, &pad_buf));
            inputs.push((LAST_ROW_INPUT, &last_row_buf));
            for (mi, name) in ple_names.iter().enumerate() {
                inputs.push((name.as_str(), &ple_bufs[mi]));
            }
            for gi in 0..n_gdn {
                inputs.push((self.names.gdn[gi][1].as_str(), &self.bp_zero_scan));
            }

            let outs = bp_graph.run(&inputs);
            if outs.is_empty() {
                bail!("qwen4exp batched prefill: forward returned no outputs");
            }

            // Scatter GDN scan states into decode.
            for (i, &ri) in batch_indices.iter().enumerate() {
                let b = b_slots[i];
                for (gi, &scan_out) in bp_layout.gdn_scan_out_indices.iter().enumerate() {
                    let s_start = i * gdn_scan_slot;
                    let src = &outs[scan_out][s_start..s_start + gdn_scan_slot];
                    if self.scan == ScanState::InPlace {
                        let name = &self.names.gdn[gi][1];
                        let byte_off = b * gdn_scan_slot * std::mem::size_of::<f32>();
                        if !self
                            .decode
                            .set_param_range(name, byte_off, f32_slice_as_bytes(src))
                        {
                            let mut whole = self
                                .decode
                                .read_gpu_handle(name)
                                .unwrap_or_else(|| vec![0.0f32; self.max_batch * gdn_scan_slot]);
                            let dst_start = b * gdn_scan_slot;
                            whole[dst_start..dst_start + gdn_scan_slot].copy_from_slice(src);
                            self.decode.set_param(name, &whole);
                        }
                    } else {
                        let dst_start = b * gdn_scan_slot;
                        self.gdn_scan[gi][dst_start..dst_start + gdn_scan_slot]
                            .copy_from_slice(src);
                    }
                }
                let _ = ri;
            }

            // Scatter KV caches, GDN conv states, and PLE conv states.
            if self.resident_handles {
                let mut items: Vec<(&str, usize)> = Vec::with_capacity(n_attn * 2 + n_gdn + n_ple);
                for ai in 0..n_attn {
                    items.push((&self.names.attn[ai][0], self.max_batch * attn_slot));
                    items.push((&self.names.attn[ai][1], self.max_batch * attn_slot));
                }
                for gi in 0..n_gdn {
                    items.push((&self.names.gdn[gi][0], self.max_batch * gdn_conv_slot));
                }
                for pi in 0..n_ple {
                    items.push((&self.names.ple[pi], self.max_batch * ple_conv_slot));
                }
                let kv_outs = &bp_layout.kv_out_indices;
                let gdn_conv_outs = &bp_layout.gdn_conv_padded_out_indices;
                let ple_conv_outs = &bp_layout.ple_conv_padded_out_indices;
                let ok = self.decode.write_gpu_handles_f32_in_place(
                    &items,
                    &[],
                    &mut |slices: &mut [&mut [f32]]| {
                        for (i, &ri) in batch_indices.iter().enumerate() {
                            let len_i = reqs[ri].1.len();
                            let b = b_slots[i];
                            let kv_span = len_i * kv_w;
                            let attn_off = b * attn_slot;
                            let kv_src_off = i * bp_chunk * kv_w;
                            let mut idx = 0;
                            for &(k_out, v_out) in kv_outs {
                                slices[idx][attn_off..attn_off + kv_span]
                                    .copy_from_slice(&outs[k_out][kv_src_off..kv_src_off + kv_span]);
                                if kv_span < attn_slot {
                                    slices[idx][attn_off + kv_span..attn_off + attn_slot].fill(0.0);
                                }
                                idx += 1;
                                slices[idx][attn_off..attn_off + kv_span]
                                    .copy_from_slice(&outs[v_out][kv_src_off..kv_src_off + kv_span]);
                                if kv_span < attn_slot {
                                    slices[idx][attn_off + kv_span..attn_off + attn_slot].fill(0.0);
                                }
                                idx += 1;
                            }
                            let gdn_off = b * gdn_conv_slot;
                            let gdn_src_off = (i * (gdn_hist + bp_chunk) + len_i) * gdn_conv_dim;
                            for &c_out in gdn_conv_outs {
                                slices[idx][gdn_off..gdn_off + gdn_conv_slot].copy_from_slice(
                                    &outs[c_out][gdn_src_off..gdn_src_off + gdn_conv_slot],
                                );
                                idx += 1;
                            }
                            let ple_off = b * ple_conv_slot;
                            let ple_src_off = (i * (ple_hist + bp_chunk) + len_i) * hc_dim;
                            for &p_out in ple_conv_outs {
                                slices[idx][ple_off..ple_off + ple_conv_slot].copy_from_slice(
                                    &outs[p_out][ple_src_off..ple_src_off + ple_conv_slot],
                                );
                                idx += 1;
                            }
                        }
                    },
                );
                if !ok {
                    bail!("qwen4exp batched prefill: write_gpu_handles_f32_in_place failed");
                }
            } else {
                for (i, &ri) in batch_indices.iter().enumerate() {
                    let len_i = reqs[ri].1.len();
                    let b = b_slots[i];
                    let kv_span = len_i * kv_w;
                    let attn_off = b * attn_slot;
                    let kv_src_off = i * bp_chunk * kv_w;
                    for (ai, &(k_out, v_out)) in bp_layout.kv_out_indices.iter().enumerate() {
                        self.attn_k[ai][attn_off..attn_off + kv_span]
                            .copy_from_slice(&outs[k_out][kv_src_off..kv_src_off + kv_span]);
                        self.attn_k[ai][attn_off + kv_span..attn_off + attn_slot].fill(0.0);
                        self.attn_v[ai][attn_off..attn_off + kv_span]
                            .copy_from_slice(&outs[v_out][kv_src_off..kv_src_off + kv_span]);
                        self.attn_v[ai][attn_off + kv_span..attn_off + attn_slot].fill(0.0);
                    }
                    let gdn_off = b * gdn_conv_slot;
                    let gdn_src_off = (i * (gdn_hist + bp_chunk) + len_i) * gdn_conv_dim;
                    for (gi, &c_out) in bp_layout.gdn_conv_padded_out_indices.iter().enumerate() {
                        self.gdn_conv[gi][gdn_off..gdn_off + gdn_conv_slot]
                            .copy_from_slice(&outs[c_out][gdn_src_off..gdn_src_off + gdn_conv_slot]);
                    }
                    let ple_off = b * ple_conv_slot;
                    let ple_src_off = (i * (ple_hist + bp_chunk) + len_i) * hc_dim;
                    for (pi, &p_out) in bp_layout.ple_conv_padded_out_indices.iter().enumerate() {
                        self.ple_conv[pi][ple_off..ple_off + ple_conv_slot]
                            .copy_from_slice(&outs[p_out][ple_src_off..ple_src_off + ple_conv_slot]);
                    }
                }
            }

            for (i, &ri) in batch_indices.iter().enumerate() {
                let (seq_id, tokens) = reqs[ri];
                let len_i = tokens.len();
                let b = b_slots[i];
                let ngram_history = if keep_hist == 0 {
                    Vec::new()
                } else if len_i > keep_hist {
                    tokens[len_i - keep_hist..].to_vec()
                } else {
                    tokens.to_vec()
                };
                self.slots[b] = Some(SlotState {
                    seq_id,
                    pos: len_i,
                    mrope_pos: len_i,
                    ngram_history,
                });
                let l_off = i * vocab;
                results[ri] = Some((seq_id, outs[0][l_off..l_off + vocab].to_vec()));
            }
        }

        for ri in ineligible {
            let (seq_id, tokens) = reqs[ri];
            results[ri] = Some((seq_id, self.prefill_slot(seq_id, tokens)?));
        }

        Ok(results.into_iter().map(|r| r.expect("all filled")).collect())
    }

    /// Run one fused decode forward covering all `(seq_id, next_token)` pairs.
    pub fn decode_step_slots(&mut self, items: &[(u64, u32)]) -> Result<Vec<(u64, Vec<f32>)>> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        let b_max = self.max_batch;
        let rope_w = table_width(&self.cfg);
        let hidden = self.cfg.hidden_size;
        let vocab = self.cfg.vocab_size;
        let cap = self.cap;
        let kv_w = self.layout.kv_w;
        let attn_slot = cap * kv_w;
        let gdn_conv_slot = self.layout.gdn_conv_slot;
        let gdn_scan_slot = self.layout.gdn_scan_slot;
        let ple_conv_slot = self.layout.ple_conv_slot;
        let ple_emb_dim = self.cfg.ple_embed_dim();

        // Reset step buffers to safe idle defaults:
        // - pad_mask = 0.0 (GDN gate_g = 0, beta = 0 -> scan untouched)
        // - attn_mask[b, cap] = 1.0 (softmax denominator > 0, never NaN)
        self.ids_buf.fill(0.0);
        if self.host_embed {
            self.emb_buf.fill(0.0);
        }
        self.cos_buf.fill(0.0);
        self.sin_buf.fill(0.0);
        self.pad_buf.fill(0.0);
        self.mask_buf.fill(0.0);
        for b in 0..b_max {
            self.mask_buf[b * (cap + 1) + cap] = 1.0;
        }
        for pb in &mut self.ple_bufs {
            pb.fill(0.0);
        }

        let mut active: Vec<(usize, u64, u32, usize)> = Vec::with_capacity(items.len());
        let mut seen = vec![false; b_max];
        for &(seq_id, tok) in items {
            let b = self
                .find_slot(seq_id)
                .ok_or_else(|| anyhow!("qwen4exp batched: unknown decode seq {seq_id}"))?;
            if seen[b] {
                bail!("qwen4exp batched: duplicate decode entry for seq {seq_id} (slot {b})");
            }
            seen[b] = true;
            let st = self.slots[b].as_ref().expect("slot exists");
            if st.pos >= cap {
                bail!(
                    "qwen4exp batched: seq {seq_id} reached capacity ({} >= {cap})",
                    st.pos
                );
            }
            let pos = st.pos;
            let mpos = st.mrope_pos;

            if self.host_embed {
                let emb_table = self.prefill.embed_host().ok_or_else(|| {
                    anyhow!("qwen4exp batched: host_embed enabled but table is missing")
                })?;
                let row = host_embeds_for(Some(emb_table), vocab, hidden, &[tok])
                    .expect("table is Some");
                self.emb_buf[b * hidden..(b + 1) * hidden].copy_from_slice(&row);
            } else {
                self.ids_buf[b] = tok as f32;
            }
            let (c, s) = mrope_row(&self.cfg, text_section_pos(mpos), rope_w);
            self.cos_buf[b * rope_w..(b + 1) * rope_w].copy_from_slice(&c);
            self.sin_buf[b * rope_w..(b + 1) * rope_w].copy_from_slice(&s);
            self.pad_buf[b] = 1.0;
            let m_base = b * (cap + 1);
            self.mask_buf[m_base..m_base + pos].fill(1.0);
            self.mask_buf[m_base + cap] = 1.0;

            if !self.ple_modules.is_empty() {
                let hd_ple = self.cfg.ple_head_dim;
                let history = st.ngram_history.clone();
                let ple_src = self
                    .prefill
                    .ple_mut()
                    .ok_or_else(|| anyhow!("qwen4exp batched: PLE row source not attached"))?;
                for (mi, hash) in self.ple_hashes.iter().enumerate() {
                    let emb = ngram_embeddings_batch(hash, &[tok], &history, hd_ple, ple_src)?;
                    let off = b * ple_emb_dim;
                    self.ple_bufs[mi][off..off + ple_emb_dim].copy_from_slice(&emb);
                }
            }
            active.push((b, seq_id, tok, pos));
        }

        let ple_names: Vec<String> = (0..self.ple_modules.len())
            .map(ple_embed_input)
            .collect();
        let mut inputs: Vec<(&str, &[f32])> = Vec::with_capacity(
            5 + self.ple_modules.len()
                + self.names.ple.len()
                + self.names.gdn.len() * 2
                + self.names.attn.len() * 2,
        );
        inputs.push(("input_ids", &self.ids_buf));
        if self.host_embed {
            inputs.push(("inputs_embeds", &self.emb_buf));
        }
        inputs.push((ROPE_COS_INPUT, &self.cos_buf));
        inputs.push((ROPE_SIN_INPUT, &self.sin_buf));
        inputs.push((PAD_MASK_INPUT, &self.pad_buf));
        inputs.push((ATTN_MASK_INPUT, &self.mask_buf));
        for (mi, name) in ple_names.iter().enumerate() {
            inputs.push((name.as_str(), &self.ple_bufs[mi]));
        }
        if !self.resident_handles {
            for (pi, name) in self.names.ple.iter().enumerate() {
                inputs.push((name.as_str(), &self.ple_conv[pi]));
            }
            for (gi, [conv_name, _]) in self.names.gdn.iter().enumerate() {
                inputs.push((conv_name.as_str(), &self.gdn_conv[gi]));
            }
            for (ai, [k_name, v_name]) in self.names.attn.iter().enumerate() {
                inputs.push((k_name.as_str(), &self.attn_k[ai]));
                inputs.push((v_name.as_str(), &self.attn_v[ai]));
            }
        }
        if self.scan == ScanState::Portable {
            for (gi, [_, scan_name]) in self.names.gdn.iter().enumerate() {
                inputs.push((scan_name.as_str(), &self.gdn_scan[gi]));
            }
        }

        let logits_all = if self.resident_handles {
            let mut outs = self.decode.run_read_outputs(&inputs, Some(&[0]));
            if outs.is_empty() {
                bail!("qwen4exp batched: decode returned no logits");
            }
            let full_batch = active.len() == b_max;
            for &(b, _, _, pos) in &active {
                for (ai, &(k_out, v_out)) in self.layout.kv_out_indices.iter().enumerate() {
                    let src_off = b * kv_w;
                    let dst_off = b * attn_slot + pos * kv_w;
                    if !self
                        .decode
                        .copy_output_to_handle(&self.names.attn[ai][0], k_out, src_off, dst_off, kv_w)
                        || !self
                            .decode
                            .copy_output_to_handle(&self.names.attn[ai][1], v_out, src_off, dst_off, kv_w)
                    {
                        bail!(
                            "qwen4exp batched: copy_output_to_handle failed on attn layer {ai} slot {b}"
                        );
                    }
                }
            }
            if full_batch {
                let gdn_all = b_max * gdn_conv_slot;
                for (gi, &conv_out) in self.layout.gdn_conv_out_indices.iter().enumerate() {
                    if !self
                        .decode
                        .copy_output_to_handle(&self.names.gdn[gi][0], conv_out, 0, 0, gdn_all)
                    {
                        bail!(
                            "qwen4exp batched: copy_output_to_handle failed on gdn layer {gi} full batch"
                        );
                    }
                }
                let ple_all = b_max * ple_conv_slot;
                for (pi, &ple_out) in self.layout.ple_conv_out_indices.iter().enumerate() {
                    if !self
                        .decode
                        .copy_output_to_handle(&self.names.ple[pi], ple_out, 0, 0, ple_all)
                    {
                        bail!(
                            "qwen4exp batched: copy_output_to_handle failed on ple layer {pi} full batch"
                        );
                    }
                }
            } else {
                for &(b, _, _, _) in &active {
                    for (gi, &conv_out) in self.layout.gdn_conv_out_indices.iter().enumerate() {
                        let off = b * gdn_conv_slot;
                        if !self.decode.copy_output_to_handle(
                            &self.names.gdn[gi][0],
                            conv_out,
                            off,
                            off,
                            gdn_conv_slot,
                        ) {
                            bail!(
                                "qwen4exp batched: copy_output_to_handle failed on gdn layer {gi} slot {b}"
                            );
                        }
                    }
                    for (pi, &ple_out) in self.layout.ple_conv_out_indices.iter().enumerate() {
                        let off = b * ple_conv_slot;
                        if !self.decode.copy_output_to_handle(
                            &self.names.ple[pi],
                            ple_out,
                            off,
                            off,
                            ple_conv_slot,
                        ) {
                            bail!(
                                "qwen4exp batched: copy_output_to_handle failed on ple layer {pi} slot {b}"
                            );
                        }
                    }
                }
            }
            outs.swap_remove(0)
        } else {
            let outs = self.decode.run(&inputs);
            if outs.is_empty() {
                bail!("qwen4exp batched: decode returned no outputs");
            }
            for &(b, _, _, pos) in &active {
                for (ai, &(k_out, v_out)) in self.layout.kv_out_indices.iter().enumerate() {
                    let src_off = b * kv_w;
                    let dst_off = b * attn_slot + pos * kv_w;
                    self.attn_k[ai][dst_off..dst_off + kv_w]
                        .copy_from_slice(&outs[k_out][src_off..src_off + kv_w]);
                    self.attn_v[ai][dst_off..dst_off + kv_w]
                        .copy_from_slice(&outs[v_out][src_off..src_off + kv_w]);
                }
                for (gi, &conv_out) in self.layout.gdn_conv_out_indices.iter().enumerate() {
                    let off = b * gdn_conv_slot;
                    self.gdn_conv[gi][off..off + gdn_conv_slot]
                        .copy_from_slice(&outs[conv_out][off..off + gdn_conv_slot]);
                }
                if self.scan == ScanState::Portable {
                    for (gi, &scan_out) in self.layout.gdn_scan_out_indices.iter().enumerate() {
                        let off = b * gdn_scan_slot;
                        self.gdn_scan[gi][off..off + gdn_scan_slot]
                            .copy_from_slice(&outs[scan_out][off..off + gdn_scan_slot]);
                    }
                }
                for (pi, &ple_out) in self.layout.ple_conv_out_indices.iter().enumerate() {
                    let off = b * ple_conv_slot;
                    self.ple_conv[pi][off..off + ple_conv_slot]
                        .copy_from_slice(&outs[ple_out][off..off + ple_conv_slot]);
                }
            }
            outs[0].clone()
        };

        let keep_hist = self.max_ngram.saturating_sub(1);
        let mut out = Vec::with_capacity(active.len());
        for (b, seq_id, tok, _) in active {
            let st = self.slots[b].as_mut().expect("slot exists");
            st.pos += 1;
            st.mrope_pos += 1;
            if keep_hist > 0 {
                st.ngram_history.push(tok);
                if st.ngram_history.len() > keep_hist {
                    let drop_n = st.ngram_history.len() - keep_hist;
                    st.ngram_history.drain(..drop_n);
                }
            }
            let off = b * vocab;
            out.push((seq_id, logits_all[off..off + vocab].to_vec()));
        }
        Ok(out)
    }

    pub fn release_slot(&mut self, seq_id: u64) {
        if let Some(b) = self.find_slot(seq_id) {
            self.slots[b] = None;
        }
    }
}
