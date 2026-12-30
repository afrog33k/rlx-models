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

//! Gated GQA attention — `Qwen4ExpTextAttention`, every fourth layer.
//!
//! ```text
//!   [q | gate] = x @ attn_qᵀ                 [s, n_head, 2·head_dim]  interleaved
//!   q          = RMSNorm(q);  k = RMSNorm(x @ attn_kᵀ)
//!   q, k       = M-RoPE(q), M-RoPE(k)        partial: 64 of 256 dims
//!   y          = SDPA(q, k, v, QSA mask)     24 q heads over 2 kv heads
//!   out        = (y · σ(gate)) @ attn_outputᵀ
//! ```
//!
//! Two layout details:
//!
//! * **`attn_q` is one projection holding query *and* gate, interleaved per
//!   head** — `[q₀ | g₀ | q₁ | g₁ | …]`, not `[all q | all gate]`. Splitting it
//!   the other way silently pairs each head's query with the next head's gate.
//! * **The GQA expansion interleaves** — key/value head `h / (n_head/n_kv)`
//!   serves query head `h`, matching `repeat_kv` and ggml's `mul_mat`
//!   broadcast. This is the *opposite* of the GatedDeltaNet layers' tiled
//!   repeat (see [`crate::gdn`]), because only the linear-attention tensors
//!   were permuted by the converter.
//!
//! The score scale is the default `head_dim^-0.5`, which `Op::Attention`
//! applies itself, so `score_scale` stays `None`.

use anyhow::{Result, bail};
use rlx_flow::Emit;
use rlx_ir::hir::HirMut;
use rlx_ir::number_format::{FloatFormat, FormatScaling};
use rlx_ir::op::{Activation, BinaryOp, MaskKind, Op, ReduceOp};
use rlx_ir::{DType, HirGraphExt, HirNodeId, Shape};

use crate::common::{
    OP_KV_Q8_ATTEND, OP_KV_Q8_QUANTIZE, OP_PER_HEAD_RMS_ROPE, ensure_qwen4_fused_ops_registered,
    linear, rms_gamma, scalar, sigmoid,
};
use crate::config::Qwen4ExpConfig;
use crate::indexer::{
    QsaCacheIn, QsaCacheOut, QsaDims, QsaGpuIn, QsaGpuOut, emit_qsa_bias, emit_qsa_cached_bias,
    emit_qsa_gpu_append_and_select,
};

/// The key/value cache a gated-attention layer reads at decode.
///
/// The new token's rotated key and value are appended at the **end** of the
/// cache and the mask decides what is live, so the cache does not have to be
/// kept in position order. That is safe because attention is
/// permutation-invariant over keys once the mask is applied — and the position
/// is already baked into the key by the rotation before it is stored.
///
/// It is *not* safe for the QSA indexer, whose blocks are groups of four
/// consecutive cache cells. [`emit_attention_with_cache`] therefore only
/// accepts a cache while the selection is provably the identity, where the
/// indexer is skipped entirely.
#[derive(Debug, Clone, Copy)]
pub struct AttnCache {
    /// `[1, cap, n_kv_heads · head_dim]` — rotated keys for the prefix.
    pub k: HirNodeId,
    /// `[1, cap, n_kv_heads · head_dim]`.
    pub v: HirNodeId,
    /// `[1, cap + 1]` — `1.0` live, `0.0` ignored. The last slot is this token,
    /// which is always live.
    pub mask: HirNodeId,
    pub cap: usize,
}

/// Additive penalty standing in for `-inf`; finite so an all-masked row cannot
/// produce NaN, large enough to vanish under softmax.
const MASK_PENALTY: f32 = -1.0e30;

/// KV cache storage precision.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvQuantMode {
    #[default]
    F32,
    /// Symmetric per-group-of-64 `int8` codes with IEEE `f16` scales.
    Int8,
}

/// Group size along `head_dim` for symmetric `int8` KV quantization.
///
/// Matches Basalt's `KV_Q8_GROUP = 64` for `head_dim = 256` while gracefully
/// handling narrow synthetic test heads (e.g. `head_dim = 8`).
pub fn kv_group_size(head_dim: usize) -> usize {
    head_dim.clamp(1, 64)
}

/// The new token's cache row, to be written back by the caller.
#[derive(Debug, Clone, Copy)]
pub struct AttnCacheOut {
    /// `[1, 1, n_kv_heads · head_dim]` — **rotated**. Storing the unrotated key
    /// and rotating on read would need the whole cache re-rotated every step.
    pub k: HirNodeId,
    pub v: HirNodeId,
}

/// Symmetric `int8` KV cache prefix inputs for one gated-attention layer.
#[derive(Debug, Clone, Copy)]
pub struct Int8KvCacheIn {
    /// `[1, cap, n_kv_heads · head_dim]` (`DType::I8`).
    pub k_q: HirNodeId,
    /// `[1, cap, n_kv_heads · head_dim]` (`DType::I8`).
    pub v_q: HirNodeId,
    /// `[1, cap, n_kv_heads · (head_dim / group_size)]` (`DType::F16`).
    pub k_scale: HirNodeId,
    /// `[1, cap, n_kv_heads · (head_dim / group_size)]` (`DType::F16`).
    pub v_scale: HirNodeId,
    pub group_size: usize,
    pub mask: HirNodeId,
    pub cap: usize,
}

/// Newly quantized `int8` KV rows emitted for one gated-attention step.
#[derive(Debug, Clone, Copy)]
pub struct Int8KvCacheOut {
    pub k_q: HirNodeId,
    pub v_q: HirNodeId,
    pub k_scale: HirNodeId,
    pub v_scale: HirNodeId,
}

/// Resident GPU KV inputs for [`emit_attention_gpu_qsa_kv`].
#[derive(Debug, Clone, Copy)]
pub enum GpuKvCacheIn {
    F32 {
        k: HirNodeId,
        v: HirNodeId,
        ctrl: HirNodeId,
        cap: usize,
    },
    Int8 {
        k_q: HirNodeId,
        v_q: HirNodeId,
        k_scale: HirNodeId,
        v_scale: HirNodeId,
        group_size: usize,
        ctrl: HirNodeId,
        cap: usize,
    },
}

impl GpuKvCacheIn {
    pub fn ctrl(&self) -> HirNodeId {
        match self {
            Self::F32 { ctrl, .. } | Self::Int8 { ctrl, .. } => *ctrl,
        }
    }
}

/// Result of [`emit_attention_gpu_qsa_kv`].
#[derive(Debug, Clone, Copy)]
pub struct GpuAttnOut {
    pub out: HirNodeId,
    pub kv_q8_stage: Option<HirNodeId>,
    pub f32_kv: Option<AttnCacheOut>,
    pub qsa_gpu: Option<QsaGpuOut>,
}

/// Packed byte size of the per-step `kv_q_stage` output of `rlx.qwen4_kv_q8_quantize`.
pub fn kv_q8_stage_bytes(seq: usize, n_kv: usize, head_dim: usize, group_size: usize) -> usize {
    let groups = (head_dim / group_size.max(1)).max(1);
    let q_blk = (seq * n_kv * head_dim).div_ceil(16) * 16;
    let s_blk = (seq * n_kv * groups * 2).div_ceil(16) * 16;
    2 * q_blk + 2 * s_blk
}

/// Unified cache input for [`emit_attention_longctx`].
#[derive(Debug, Clone, Copy)]
pub enum AttnKvIn {
    F32(AttnCache),
    Int8(Int8KvCacheIn),
}

impl AttnKvIn {
    pub fn mask(&self) -> HirNodeId {
        match self {
            Self::F32(c) => c.mask,
            Self::Int8(c) => c.mask,
        }
    }

    pub fn cap(&self) -> usize {
        match self {
            Self::F32(c) => c.cap,
            Self::Int8(c) => c.cap,
        }
    }
}

/// Result of [`emit_attention_longctx`].
#[derive(Debug, Clone, Copy)]
pub struct LongCtxAttnOut {
    pub out: HirNodeId,
    pub f32_kv: Option<AttnCacheOut>,
    pub int8_kv: Option<Int8KvCacheOut>,
    pub qsa: Option<QsaCacheOut>,
}

/// Static shape/hyper-parameters of one gated-attention layer.
#[derive(Debug, Clone, Copy)]
pub struct AttnDims {
    pub hidden: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    /// `rope_dim_count` — only this many of `head_dim` rotate.
    pub n_rot: usize,
    pub eps: f32,
    pub norm_offset: bool,
    pub seq: usize,
}

impl AttnDims {
    /// Derive from the model config, for a step of `seq` positions.
    ///
    /// There is exactly one statement of how a config becomes these dimensions, so
    /// prefill, chunked prefill, the decode step, the MTP block and the tests
    /// cannot disagree about what model they are building. They used to hold four
    /// copies of it.
    pub fn from_config(cfg: &Qwen4ExpConfig, seq: usize) -> Self {
        AttnDims {
            hidden: cfg.hidden_size,
            n_heads: cfg.num_attention_heads,
            n_kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            n_rot: cfg.rope_dim_count,
            eps: cfg.rms_norm_eps,
            norm_offset: cfg.rms_norm_offset,
            seq,
        }
    }
}

/// Per-head RMSNorm on a packed `[1, seq, heads · head_dim]` tensor.
fn per_head_rms(
    emit: &mut Emit<'_>,
    key: &str,
    x: HirNodeId,
    heads: usize,
    head_dim: usize,
    eps: f32,
    offset: bool,
) -> Result<HirNodeId> {
    let gain = rms_gamma(emit, &format!("{key}.weight"), head_dim, offset)?;
    let zb = emit.synth_zeros(&format!("{key}.zb"), head_dim);
    let mut gb = HirMut::new(emit.hir());
    let seq = gb.shape(x).dim(1).unwrap_static() as i64;
    let r = gb.reshape_(x, vec![1, seq, heads as i64, head_dim as i64]);
    let n = gb.rms_norm(r, gain, zb, eps);
    Ok(gb.reshape_(n, vec![1, seq, (heads * head_dim) as i64]))
}

/// Widen `[1, seq, in_heads · head_dim]` to `out_heads` by repeating each head
/// `factor` times in place — the `repeat_kv` / ggml broadcast order.
fn repeat_kv(
    gb: &mut HirMut<'_>,
    x: HirNodeId,
    in_heads: usize,
    head_dim: usize,
    factor: usize,
) -> HirNodeId {
    if factor <= 1 {
        return x;
    }
    let last = gb.shape(x).rank() - 1;
    let mut pieces = Vec::with_capacity(in_heads * factor);
    for h in 0..in_heads {
        let slice = gb.narrow_(x, last, h * head_dim, head_dim);
        for _ in 0..factor {
            pieces.push(slice);
        }
    }
    gb.concat_(pieces, last)
}

/// Emit the gated-attention branch for GGUF block `prefix` over
/// `[1, seq, hidden]`, returning `[1, seq, hidden]`.
///
/// `qsa` is `None` on a layer with no indexer (nothing in the published
/// checkpoint, but the metadata permits it); otherwise the selection runs and
/// its bias replaces the causal mask — the bias already *contains* the causal
/// mask, because an unselected key and a future key are both `MASK_PENALTY`.
pub fn emit_attention(
    emit: &mut Emit<'_>,
    prefix: &str,
    x: HirNodeId,
    cos: HirNodeId,
    sin: HirNodeId,
    d: AttnDims,
    qsa: Option<QsaDims>,
) -> Result<HirNodeId> {
    let (out, _) = emit_attention_with_cache(emit, prefix, x, cos, sin, d, qsa, None)?;
    Ok(out)
}

/// [`emit_attention`] reading a key/value cache.
///
/// `None` is the stateless prefill. `Some(cache)` attends over
/// `[prefix | this token]` and returns the new token's rows; the QSA indexer
/// must then be `None`, because block membership is defined over consecutive
/// cache cells and this path appends out of order (see [`AttnCache`]). The
/// caller is responsible for only taking this path where selection is the
/// identity — [`crate::decode`] refuses a capacity past the budget rather than
/// quietly running dense attention, which would be a different model.
#[allow(clippy::too_many_arguments)]
pub fn emit_attention_with_cache(
    emit: &mut Emit<'_>,
    prefix: &str,
    x: HirNodeId,
    cos: HirNodeId,
    sin: HirNodeId,
    d: AttnDims,
    qsa: Option<QsaDims>,
    cache: Option<AttnCache>,
) -> Result<(HirNodeId, Option<AttnCacheOut>)> {
    emit_attention_with_cache_opts(emit, prefix, x, cos, sin, d, qsa, cache, false)
}

/// Precompute the `[1, nh, s, cap + s]` causal + prefix-validity bias for
/// multi-token cached attention (`s > 1`). Safe to build once per graph and
/// share across all full-attention layers that share `mask`, `cap`, `s`, `nh`.
pub fn build_cached_chunk_bias(
    emit: &mut Emit<'_>,
    mask: HirNodeId,
    cap: usize,
    s: usize,
    nh: usize,
) -> HirNodeId {
    let f = DType::F32;
    let si = s as i64;
    let len = cap + s;
    let tri: Vec<f32> = (0..s)
        .flat_map(|q| {
            (0..len).map(move |k| {
                if k < cap || k - cap <= q {
                    0.0
                } else {
                    MASK_PENALTY
                }
            })
        })
        .collect();
    let tri = emit.synth_param("attn.chunk_tri", tri, Shape::new(&[s, len], f));
    let one = crate::common::scalar(emit, "attn.one", 1.0);
    let pen = crate::common::scalar(emit, "attn.neg", MASK_PENALTY);
    let mut gb = HirMut::new(emit.hir());
    let inv = gb.sub(one, mask);
    let key_pen = gb.mul(inv, pen);
    let b = gb.add(tri, key_pen);
    let b = gb.reshape_(b, vec![1, 1, si, len as i64]);
    gb.expand_(b, vec![1, nh as i64, si, len as i64])
}

/// [`emit_attention_with_cache`] with optional Wave 2B ROCm fused per-head
/// RMSNorm + partial NeoX RoPE (`rlx.qwen4_per_head_rms_rope`).
#[allow(clippy::too_many_arguments)]
pub fn emit_attention_with_cache_opts(
    emit: &mut Emit<'_>,
    prefix: &str,
    x: HirNodeId,
    cos: HirNodeId,
    sin: HirNodeId,
    d: AttnDims,
    qsa: Option<QsaDims>,
    cache: Option<AttnCache>,
    rocm_fused_ops: bool,
) -> Result<(HirNodeId, Option<AttnCacheOut>)> {
    emit_attention_with_cache_and_bias_opts(
        emit,
        prefix,
        x,
        cos,
        sin,
        d,
        qsa,
        cache,
        None,
        rocm_fused_ops,
    )
}

fn quantize_kv_int8(
    emit: &mut Emit<'_>,
    tag: &str,
    x: HirNodeId,
    s: usize,
    nkv: usize,
    hd: usize,
    group_size: usize,
) -> (HirNodeId, HirNodeId, HirNodeId) {
    let f = DType::F32;
    let groups = hd / group_size;
    let rows = s * nkv * groups;
    let inv_127 = scalar(emit, &format!("{tag}.inv127"), 1.0 / 127.0);
    let tiny = scalar(emit, &format!("{tag}.tiny"), 1.0e-30);
    let one = scalar(emit, &format!("{tag}.one"), 1.0);
    let qmin = scalar(emit, &format!("{tag}.qmin"), -127.0);
    let qmax = scalar(emit, &format!("{tag}.qmax"), 127.0);

    let mut gb = HirMut::new(emit.hir());
    let x2 = gb.reshape_(x, vec![rows as i64, group_size as i64]);
    let abs_x = gb.add_node(
        Op::Activation(Activation::Abs),
        vec![x2],
        Shape::new(&[rows, group_size], f),
    );
    let amax = gb.add_node(
        Op::Reduce {
            op: ReduceOp::Max,
            axes: vec![1],
            keep_dim: true,
        },
        vec![abs_x],
        Shape::new(&[rows, 1], f),
    );
    let scale_raw = gb.mul(amax, inv_127);
    let scale_val = gb.add_node(
        Op::RoundToFormat {
            format: FloatFormat::F16,
            scaling: FormatScaling::None,
        },
        vec![scale_raw],
        Shape::new(&[rows, 1], f),
    );
    let safe_scale = gb.add_node(
        Op::Binary(BinaryOp::Max),
        vec![scale_val, tiny],
        Shape::new(&[rows, 1], f),
    );
    let inv_scale = gb.add_node(
        Op::Binary(BinaryOp::Div),
        vec![one, safe_scale],
        Shape::new(&[rows, 1], f),
    );
    let scaled = gb.mul(x2, inv_scale);
    let rounded = gb.add_node(
        Op::Activation(Activation::Round),
        vec![scaled],
        Shape::new(&[rows, group_size], f),
    );
    let ge_min = gb.add_node(
        Op::Binary(BinaryOp::Max),
        vec![rounded, qmin],
        Shape::new(&[rows, group_size], f),
    );
    let clamped = gb.add_node(
        Op::Binary(BinaryOp::Min),
        vec![ge_min, qmax],
        Shape::new(&[rows, group_size], f),
    );
    let q_f32 = gb.reshape_(clamped, vec![1, s as i64, (nkv * hd) as i64]);
    let q_i8 = gb.add_node(
        Op::Cast { to: DType::I8 },
        vec![q_f32],
        Shape::new(&[1, s, nkv * hd], DType::I8),
    );
    let q_deq_f32 = gb.add_node(
        Op::Cast { to: DType::F32 },
        vec![q_i8],
        Shape::new(&[1, s, nkv * hd], f),
    );
    let q_deq2 = gb.reshape_(q_deq_f32, vec![rows as i64, group_size as i64]);
    let deq2 = gb.mul(q_deq2, scale_val);
    let deq_f32 = gb.reshape_(deq2, vec![1, s as i64, (nkv * hd) as i64]);

    let scale_flat = gb.reshape_(scale_val, vec![1, s as i64, (nkv * groups) as i64]);
    let scale_f16 = gb.add_node(
        Op::Cast { to: DType::F16 },
        vec![scale_flat],
        Shape::new(&[1, s, nkv * groups], DType::F16),
    );
    (q_i8, scale_f16, deq_f32)
}

fn dequantize_kv_int8(
    gb: &mut HirMut<'_>,
    q_i8: HirNodeId,
    scale_f16: HirNodeId,
    seq_len: usize,
    nkv: usize,
    hd: usize,
    group_size: usize,
) -> HirNodeId {
    let f = DType::F32;
    let groups = hd / group_size;
    let rows = seq_len * nkv * groups;
    let q_f32 = gb.add_node(
        Op::Cast { to: DType::F32 },
        vec![q_i8],
        Shape::new(&[1, seq_len, nkv * hd], f),
    );
    let s_f32 = gb.add_node(
        Op::Cast { to: DType::F32 },
        vec![scale_f16],
        Shape::new(&[1, seq_len, nkv * groups], f),
    );
    let q2 = gb.reshape_(q_f32, vec![rows as i64, group_size as i64]);
    let s2 = gb.reshape_(s_f32, vec![rows as i64, 1]);
    let deq2 = gb.mul(q2, s2);
    gb.reshape_(deq2, vec![1, seq_len as i64, (nkv * hd) as i64])
}

/// [`emit_attention_with_cache_opts`] accepting an optional pre-built
/// `cached_bias` (from [`build_cached_chunk_bias`]) so decode graphs with many
/// attention layers share one bias tensor instead of recomputing it per layer.
#[allow(clippy::too_many_arguments)]
pub fn emit_attention_with_cache_and_bias_opts(
    emit: &mut Emit<'_>,
    prefix: &str,
    x: HirNodeId,
    cos: HirNodeId,
    sin: HirNodeId,
    d: AttnDims,
    qsa: Option<QsaDims>,
    cache: Option<AttnCache>,
    shared_cached_bias: Option<HirNodeId>,
    rocm_fused_ops: bool,
) -> Result<(HirNodeId, Option<AttnCacheOut>)> {
    if cache.is_some() && qsa.is_some_and(|q| !q.is_dense() || q.force_emit) {
        bail!(
            "qwen4exp: the QSA indexer cannot run against a key/value cache — \
             its blocks are groups of {} consecutive cells and a cached decode \
             appends out of order. Only the dense short-circuit is cached.",
            qsa.map(|q| q.ratio).unwrap_or(0)
        );
    }
    let res = emit_attention_longctx(
        emit,
        prefix,
        x,
        cos,
        sin,
        d,
        qsa,
        None,
        cache.map(AttnKvIn::F32),
        shared_cached_bias,
        rocm_fused_ops,
    )?;
    Ok((res.out, res.f32_kv))
}

/// Emit gated GQA attention supporting optional cached sparse QSA selection
/// (`qsa_cache`) and optional symmetric `int8` KV cache (`AttnKvIn::Int8`).
#[allow(clippy::too_many_arguments)]
pub fn emit_attention_longctx(
    emit: &mut Emit<'_>,
    prefix: &str,
    x: HirNodeId,
    cos: HirNodeId,
    sin: HirNodeId,
    d: AttnDims,
    qsa: Option<QsaDims>,
    qsa_cache: Option<QsaCacheIn>,
    kv_cache: Option<AttnKvIn>,
    shared_cached_bias: Option<HirNodeId>,
    rocm_fused_ops: bool,
) -> Result<LongCtxAttnOut> {
    let f = DType::F32;
    let (s, si) = (d.seq, d.seq as i64);
    let (nh, nkv, hd) = (d.n_heads, d.n_kv_heads, d.head_dim);
    let q_dim = nh * hd;

    if let Some(AttnKvIn::Int8(c)) = kv_cache
        && (c.group_size == 0 || !hd.is_multiple_of(c.group_size))
    {
        bail!(
            "qwen4exp: head_dim ({hd}) must be divisible by int8 KV group_size ({})",
            c.group_size
        );
    }

    // The indexer reads the same block input as q/k/v, so it must run before
    // anything consumes `x`.
    let (prefill_bias, cached_qsa_bias, qsa_out) = match (qsa, qsa_cache, kv_cache) {
        (Some(q), None, None) => (emit_qsa_bias(emit, prefix, x, cos, sin, q, nh)?, None, None),
        (Some(q), Some(qc), Some(_)) => {
            let (qb, qo) = emit_qsa_cached_bias(emit, prefix, x, cos, sin, q, nh, qc)?;
            (None, Some(qb), Some(qo))
        }
        (None, Some(_), _) => bail!("qwen4exp: qsa_cache provided without QsaDims"),
        (_, Some(_), None) => bail!("qwen4exp: qsa_cache requires a KV cache"),
        _ => (None, None, None),
    };

    let cached_bias = match (cached_qsa_bias, shared_cached_bias, kv_cache) {
        (Some(qb), _, Some(_)) => Some(qb),
        (None, Some(b), Some(_)) if s > 1 => Some(b),
        (None, None, Some(c)) if s > 1 => {
            Some(build_cached_chunk_bias(emit, c.mask(), c.cap(), s, nh))
        }
        _ => None,
    };

    let x2d = {
        let mut gb = HirMut::new(emit.hir());
        gb.reshape_(x, vec![si, d.hidden as i64])
    };

    let q_gate = linear(emit, &format!("{prefix}.attn_q.weight"), x2d)?;
    let (q_rot, k_rot, gate_packed, v_packed) = if rocm_fused_ops && hd <= 256 {
        ensure_qwen4_fused_ops_registered();
        let q_norm_w = rms_gamma(
            emit,
            &format!("{prefix}.attn_q_norm.weight"),
            hd,
            d.norm_offset,
        )?;
        let k_norm_w = rms_gamma(
            emit,
            &format!("{prefix}.attn_k_norm.weight"),
            hd,
            d.norm_offset,
        )?;
        let k_proj = linear(emit, &format!("{prefix}.attn_k.weight"), x2d)?;
        let v_proj = linear(emit, &format!("{prefix}.attn_v.weight"), x2d)?;

        let mut gb = HirMut::new(emit.hir());
        // `[s, n_head, 2·head_dim]`: query first, gate second, per head.
        let qg4 = gb.reshape_(q_gate, vec![1, si, nh as i64, 2 * hd as i64]);
        let g = gb.narrow_(qg4, 3, hd, hd);
        let gate_packed = gb.reshape_(g, vec![1, si, q_dim as i64]);
        let rot_half = d.n_rot / 2;

        let mut q_attrs = Vec::with_capacity(24);
        q_attrs.extend_from_slice(&(s as u32).to_le_bytes());
        q_attrs.extend_from_slice(&(nh as u32).to_le_bytes());
        q_attrs.extend_from_slice(&(hd as u32).to_le_bytes());
        q_attrs.extend_from_slice(&(rot_half as u32).to_le_bytes());
        q_attrs.extend_from_slice(&((2 * hd) as u32).to_le_bytes());
        q_attrs.extend_from_slice(&d.eps.to_le_bytes());
        let q_rot = gb.add_node(
            Op::Custom {
                name: OP_PER_HEAD_RMS_ROPE.to_string(),
                num_inputs: 4,
                attrs: q_attrs,
            },
            vec![qg4, q_norm_w, cos, sin],
            Shape::new(&[1, s, q_dim], f),
        );

        let mut k_attrs = Vec::with_capacity(24);
        k_attrs.extend_from_slice(&(s as u32).to_le_bytes());
        k_attrs.extend_from_slice(&(nkv as u32).to_le_bytes());
        k_attrs.extend_from_slice(&(hd as u32).to_le_bytes());
        k_attrs.extend_from_slice(&(rot_half as u32).to_le_bytes());
        k_attrs.extend_from_slice(&(hd as u32).to_le_bytes());
        k_attrs.extend_from_slice(&d.eps.to_le_bytes());
        let k_rot = gb.add_node(
            Op::Custom {
                name: OP_PER_HEAD_RMS_ROPE.to_string(),
                num_inputs: 4,
                attrs: k_attrs,
            },
            vec![k_proj, k_norm_w, cos, sin],
            Shape::new(&[1, s, nkv * hd], f),
        );
        let v_packed = gb.reshape_(v_proj, vec![1, si, (nkv * hd) as i64]);
        (q_rot, k_rot, gate_packed, v_packed)
    } else {
        let (q_packed, gate_packed) = {
            let mut gb = HirMut::new(emit.hir());
            // `[s, n_head, 2·head_dim]`: query first, gate second, per head.
            let qg = gb.reshape_(q_gate, vec![1, si, nh as i64, 2 * hd as i64]);
            let q = gb.narrow_(qg, 3, 0, hd);
            let g = gb.narrow_(qg, 3, hd, hd);
            (
                gb.reshape_(q, vec![1, si, q_dim as i64]),
                gb.reshape_(g, vec![1, si, q_dim as i64]),
            )
        };

        let k_proj = linear(emit, &format!("{prefix}.attn_k.weight"), x2d)?;
        let v_proj = linear(emit, &format!("{prefix}.attn_v.weight"), x2d)?;
        let (k_packed, v_packed) = {
            let mut gb = HirMut::new(emit.hir());
            (
                gb.reshape_(k_proj, vec![1, si, (nkv * hd) as i64]),
                gb.reshape_(v_proj, vec![1, si, (nkv * hd) as i64]),
            )
        };

        let q_normed = per_head_rms(
            emit,
            &format!("{prefix}.attn_q_norm"),
            q_packed,
            nh,
            hd,
            d.eps,
            d.norm_offset,
        )?;
        let k_normed = per_head_rms(
            emit,
            &format!("{prefix}.attn_k_norm"),
            k_packed,
            nkv,
            hd,
            d.eps,
            d.norm_offset,
        )?;

        let mut gb = HirMut::new(emit.hir());
        let q_rot = gb.rope_n(q_normed, cos, sin, hd, d.n_rot);
        let k_rot = gb.rope_n(k_normed, cos, sin, hd, d.n_rot);
        (q_rot, k_rot, gate_packed, v_packed)
    };

    // With a cache, attend over `[prefix | these tokens]`.
    let (k_seq, v_seq, f32_kv, int8_kv) = match kv_cache {
        Some(AttnKvIn::F32(c)) => {
            let mut gb = HirMut::new(emit.hir());
            (
                gb.concat_(vec![c.k, k_rot], 1),
                gb.concat_(vec![c.v, v_packed], 1),
                Some(AttnCacheOut {
                    k: k_rot,
                    v: v_packed,
                }),
                None,
            )
        }
        Some(AttnKvIn::Int8(c)) => {
            let (k_q, k_scale, k_cur_deq) = quantize_kv_int8(
                emit,
                &format!("{prefix}.kv_q8_k"),
                k_rot,
                s,
                nkv,
                hd,
                c.group_size,
            );
            let (v_q, v_scale, v_cur_deq) = quantize_kv_int8(
                emit,
                &format!("{prefix}.kv_q8_v"),
                v_packed,
                s,
                nkv,
                hd,
                c.group_size,
            );
            let mut gb = HirMut::new(emit.hir());
            let k_pre = dequantize_kv_int8(&mut gb, c.k_q, c.k_scale, c.cap, nkv, hd, c.group_size);
            let v_pre = dequantize_kv_int8(&mut gb, c.v_q, c.v_scale, c.cap, nkv, hd, c.group_size);
            (
                gb.concat_(vec![k_pre, k_cur_deq], 1),
                gb.concat_(vec![v_pre, v_cur_deq], 1),
                None,
                Some(Int8KvCacheOut {
                    k_q,
                    v_q,
                    k_scale,
                    v_scale,
                }),
            )
        }
        None => (k_rot, v_packed, None, None),
    };

    let mut gb = HirMut::new(emit.hir());
    let factor = nh / nkv.max(1);
    let (k_full, v_full) = if nkv > 1 || factor <= 1 {
        (k_seq, v_seq)
    } else {
        (
            repeat_kv(&mut gb, k_seq, nkv, hd, factor),
            repeat_kv(&mut gb, v_seq, nkv, hd, factor),
        )
    };

    let attn_shape = Shape::new(&[1, s, q_dim], f);
    let y = match (prefill_bias, kv_cache, cached_bias) {
        // Cached QSA or chunk > 1 uses explicit `[1, nh, s, cap + s]` bias.
        (_, Some(_), Some(b)) => gb.attention_bias(q_rot, k_full, v_full, b, nh, hd, attn_shape),
        // Single-token dense decode uses per-key validity row `[1, cap + 1]`.
        (_, Some(c), None) => gb.attention(q_rot, k_full, v_full, c.mask(), nh, hd, attn_shape),
        (Some(bias), None, _) => gb.attention_bias(q_rot, k_full, v_full, bias, nh, hd, attn_shape),
        (None, None, _) => gb.add_node(
            Op::Attention {
                num_heads: nh,
                head_dim: hd,
                v_head_dim: None,
                mask_kind: MaskKind::Causal,
                score_scale: None,
                attn_logit_softcap: None,
            },
            vec![q_rot, k_full, v_full],
            attn_shape,
        ),
    };

    let g = sigmoid(&mut gb, gate_packed);
    let gated = gb.mul(y, g);
    let gated2d = gb.reshape_(gated, vec![si, q_dim as i64]);
    let _ = gb;

    let out = linear(emit, &format!("{prefix}.attn_output.weight"), gated2d)?;
    let mut gb = HirMut::new(emit.hir());
    Ok(LongCtxAttnOut {
        out: gb.reshape_(out, vec![1, si, d.hidden as i64]),
        f32_kv,
        int8_kv,
        qsa: qsa_out,
    })
}

/// Emit GPU-lowered QSA + resident `Int8`/`F32` KV attention (`rlx.qwen4_qsa_append_and_select`,
/// `rlx.qwen4_kv_q8_quantize`, and `rlx.qwen4_kv_q8_attend`).
#[allow(clippy::too_many_arguments)]
pub fn emit_attention_gpu_qsa_kv(
    emit: &mut Emit<'_>,
    prefix: &str,
    x: HirNodeId,
    cos: HirNodeId,
    sin: HirNodeId,
    d: AttnDims,
    qsa: Option<QsaDims>,
    qsa_gpu: Option<QsaGpuIn>,
    kv_in: GpuKvCacheIn,
    rocm_fused_ops: bool,
) -> Result<GpuAttnOut> {
    ensure_qwen4_fused_ops_registered();
    let f = DType::F32;
    let (s, si) = (d.seq, d.seq as i64);
    let (nh, nkv, hd) = (d.n_heads, d.n_kv_heads, d.head_dim);
    let q_dim = nh * hd;
    if let GpuKvCacheIn::Int8 { group_size, .. } = kv_in
        && (group_size == 0 || !hd.is_multiple_of(group_size))
    {
        bail!("qwen4exp: head_dim ({hd}) must be divisible by int8 KV group_size ({group_size})");
    }
    let qsa_out = match (qsa, qsa_gpu) {
        (Some(qd), Some(qg)) => Some(emit_qsa_gpu_append_and_select(
            emit, prefix, x, cos, sin, qd, qg,
        )?),
        (None, Some(_)) => bail!("qwen4exp: qsa_gpu provided without QsaDims"),
        _ => None,
    };
    let x2d = {
        let mut gb = HirMut::new(emit.hir());
        gb.reshape_(x, vec![si, d.hidden as i64])
    };
    let q_gate = linear(emit, &format!("{prefix}.attn_q.weight"), x2d)?;
    let (q_rot, k_rot, gate_packed, v_packed) = if rocm_fused_ops && hd <= 256 {
        let q_norm_w = rms_gamma(
            emit,
            &format!("{prefix}.attn_q_norm.weight"),
            hd,
            d.norm_offset,
        )?;
        let k_norm_w = rms_gamma(
            emit,
            &format!("{prefix}.attn_k_norm.weight"),
            hd,
            d.norm_offset,
        )?;
        let k_proj = linear(emit, &format!("{prefix}.attn_k.weight"), x2d)?;
        let v_proj = linear(emit, &format!("{prefix}.attn_v.weight"), x2d)?;
        let mut gb = HirMut::new(emit.hir());
        let qg4 = gb.reshape_(q_gate, vec![1, si, nh as i64, 2 * hd as i64]);
        let g = gb.narrow_(qg4, 3, hd, hd);
        let gate_packed = gb.reshape_(g, vec![1, si, q_dim as i64]);
        let rot_half = d.n_rot / 2;
        let mut q_attrs = Vec::with_capacity(24);
        q_attrs.extend_from_slice(&(s as u32).to_le_bytes());
        q_attrs.extend_from_slice(&(nh as u32).to_le_bytes());
        q_attrs.extend_from_slice(&(hd as u32).to_le_bytes());
        q_attrs.extend_from_slice(&(rot_half as u32).to_le_bytes());
        q_attrs.extend_from_slice(&((2 * hd) as u32).to_le_bytes());
        q_attrs.extend_from_slice(&d.eps.to_le_bytes());
        let q_rot = gb.add_node(
            Op::Custom {
                name: OP_PER_HEAD_RMS_ROPE.to_string(),
                num_inputs: 4,
                attrs: q_attrs,
            },
            vec![qg4, q_norm_w, cos, sin],
            Shape::new(&[1, s, q_dim], f),
        );
        let mut k_attrs = Vec::with_capacity(24);
        k_attrs.extend_from_slice(&(s as u32).to_le_bytes());
        k_attrs.extend_from_slice(&(nkv as u32).to_le_bytes());
        k_attrs.extend_from_slice(&(hd as u32).to_le_bytes());
        k_attrs.extend_from_slice(&(rot_half as u32).to_le_bytes());
        k_attrs.extend_from_slice(&(hd as u32).to_le_bytes());
        k_attrs.extend_from_slice(&d.eps.to_le_bytes());
        let k_rot = gb.add_node(
            Op::Custom {
                name: OP_PER_HEAD_RMS_ROPE.to_string(),
                num_inputs: 4,
                attrs: k_attrs,
            },
            vec![k_proj, k_norm_w, cos, sin],
            Shape::new(&[1, s, nkv * hd], f),
        );
        let v_packed = gb.reshape_(v_proj, vec![1, si, (nkv * hd) as i64]);
        (q_rot, k_rot, gate_packed, v_packed)
    } else {
        let (q_packed, gate_packed) = {
            let mut gb = HirMut::new(emit.hir());
            let qg = gb.reshape_(q_gate, vec![1, si, nh as i64, 2 * hd as i64]);
            let q = gb.narrow_(qg, 3, 0, hd);
            let g = gb.narrow_(qg, 3, hd, hd);
            (
                gb.reshape_(q, vec![1, si, q_dim as i64]),
                gb.reshape_(g, vec![1, si, q_dim as i64]),
            )
        };
        let k_proj = linear(emit, &format!("{prefix}.attn_k.weight"), x2d)?;
        let v_proj = linear(emit, &format!("{prefix}.attn_v.weight"), x2d)?;
        let (k_packed, v_packed) = {
            let mut gb = HirMut::new(emit.hir());
            (
                gb.reshape_(k_proj, vec![1, si, (nkv * hd) as i64]),
                gb.reshape_(v_proj, vec![1, si, (nkv * hd) as i64]),
            )
        };
        let q_normed = per_head_rms(
            emit,
            &format!("{prefix}.attn_q_norm"),
            q_packed,
            nh,
            hd,
            d.eps,
            d.norm_offset,
        )?;
        let k_normed = per_head_rms(
            emit,
            &format!("{prefix}.attn_k_norm"),
            k_packed,
            nkv,
            hd,
            d.eps,
            d.norm_offset,
        )?;
        let mut gb = HirMut::new(emit.hir());
        let q_rot = gb.rope_n(q_normed, cos, sin, hd, d.n_rot);
        let k_rot = gb.rope_n(k_normed, cos, sin, hd, d.n_rot);
        (q_rot, k_rot, gate_packed, v_packed)
    };

    let mut gb = HirMut::new(emit.hir());
    let (has_qsa, sel_stride, sel_node) = match qsa_out {
        Some(qo) => (1u32, qo.sel_stride as u32, qo.qsa_out),
        None => (0u32, 1u32, kv_in.ctrl()),
    };
    let scale = 1.0_f32 / (hd as f32).sqrt();
    let (y, kv_q8_stage, f32_kv) = match kv_in {
        GpuKvCacheIn::Int8 {
            k_q,
            v_q,
            k_scale,
            v_scale,
            group_size,
            ctrl,
            cap,
        } => {
            let stage_bytes = kv_q8_stage_bytes(s, nkv, hd, group_size);
            let mut q_attrs = Vec::with_capacity(16);
            q_attrs.extend_from_slice(&(s as u32).to_le_bytes());
            q_attrs.extend_from_slice(&(nkv as u32).to_le_bytes());
            q_attrs.extend_from_slice(&(hd as u32).to_le_bytes());
            q_attrs.extend_from_slice(&(group_size as u32).to_le_bytes());
            let stage = gb.add_node(
                Op::Custom {
                    name: OP_KV_Q8_QUANTIZE.to_string(),
                    num_inputs: 2,
                    attrs: q_attrs,
                },
                vec![k_rot, v_packed],
                Shape::new(&[stage_bytes], DType::U8),
            );
            let max_cells = if let Some(qd) = qsa
                && has_qsa != 0
            {
                qd.budget + qd.ratio.saturating_sub(1)
            } else {
                cap + s
            };
            let mut a_attrs = Vec::with_capacity(40);
            a_attrs.extend_from_slice(&(nh as u32).to_le_bytes());
            a_attrs.extend_from_slice(&(nkv as u32).to_le_bytes());
            a_attrs.extend_from_slice(&(s as u32).to_le_bytes());
            a_attrs.extend_from_slice(&(hd as u32).to_le_bytes());
            a_attrs.extend_from_slice(&(group_size as u32).to_le_bytes());
            a_attrs.extend_from_slice(&sel_stride.to_le_bytes());
            a_attrs.extend_from_slice(&has_qsa.to_le_bytes());
            a_attrs.extend_from_slice(&1u32.to_le_bytes());
            a_attrs.extend_from_slice(&(max_cells as u32).to_le_bytes());
            a_attrs.extend_from_slice(&scale.to_le_bytes());
            let y = gb.add_node(
                Op::Custom {
                    name: OP_KV_Q8_ATTEND.to_string(),
                    num_inputs: 8,
                    attrs: a_attrs,
                },
                vec![q_rot, k_q, v_q, k_scale, v_scale, stage, sel_node, ctrl],
                Shape::new(&[1, s, q_dim], f),
            );
            (y, Some(stage), None)
        }
        GpuKvCacheIn::F32 { k, v, ctrl, cap } => {
            let max_cells = if let Some(qd) = qsa
                && has_qsa != 0
            {
                qd.budget + qd.ratio.saturating_sub(1)
            } else {
                cap + s
            };
            let mut a_attrs = Vec::with_capacity(40);
            a_attrs.extend_from_slice(&(nh as u32).to_le_bytes());
            a_attrs.extend_from_slice(&(nkv as u32).to_le_bytes());
            a_attrs.extend_from_slice(&(s as u32).to_le_bytes());
            a_attrs.extend_from_slice(&(hd as u32).to_le_bytes());
            a_attrs.extend_from_slice(&1u32.to_le_bytes());
            a_attrs.extend_from_slice(&sel_stride.to_le_bytes());
            a_attrs.extend_from_slice(&has_qsa.to_le_bytes());
            a_attrs.extend_from_slice(&0u32.to_le_bytes());
            a_attrs.extend_from_slice(&(max_cells as u32).to_le_bytes());
            a_attrs.extend_from_slice(&scale.to_le_bytes());
            let y = gb.add_node(
                Op::Custom {
                    name: OP_KV_Q8_ATTEND.to_string(),
                    num_inputs: 8,
                    attrs: a_attrs,
                },
                vec![q_rot, k, v, k_rot, v_packed, q_rot, sel_node, ctrl],
                Shape::new(&[1, s, q_dim], f),
            );
            (
                y,
                None,
                Some(AttnCacheOut {
                    k: k_rot,
                    v: v_packed,
                }),
            )
        }
    };

    let g = sigmoid(&mut gb, gate_packed);
    let gated = gb.mul(y, g);
    let gated2d = gb.reshape_(gated, vec![si, q_dim as i64]);
    let _ = gb;
    let out = linear(emit, &format!("{prefix}.attn_output.weight"), gated2d)?;
    let mut gb = HirMut::new(emit.hir());
    Ok(GpuAttnOut {
        out: gb.reshape_(out, vec![1, si, d.hidden as i64]),
        kv_q8_stage,
        f32_kv,
        qsa_gpu: qsa_out,
    })
}
