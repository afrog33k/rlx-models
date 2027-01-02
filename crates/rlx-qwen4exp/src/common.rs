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

//! Small shared emitters.

use anyhow::Result;
use rlx_flow::{Emit, GgufPackedBank, GgufPackedLinear};
use rlx_ir::hir::HirMut;
use rlx_ir::op::{Activation, Op};
use rlx_ir::quant::QuantScheme;
use rlx_ir::{
    DType, HirGraphExt, HirNodeId, Node, NodeId, OpExtension, Shape, VjpContext, register_op,
};
use std::sync::{Arc, OnceLock};

pub const OP_HC_GROUPED_RMS_NORM: &str = "rlx.qwen4_hc_grouped_rms_norm";
pub const OP_HC_LO_SILU: &str = "rlx.qwen4_hc_lo_silu";
pub const OP_HC_MIX_COLLAPSE: &str = "rlx.qwen4_hc_mix_collapse";
pub const OP_HC_COMBINE: &str = "rlx.qwen4_hc_combine";
pub const OP_SWIGLU2: &str = "rlx.qwen4_swiglu2";
pub const OP_MOE_COMBINE: &str = "rlx.qwen4_moe_combine";
pub const OP_CARRIED_CONV1D: &str = "rlx.qwen4_carried_conv1d";
pub const OP_CARRIED_CONV1D_SHIFT: &str = "rlx.qwen4_carried_conv1d_shift";
pub const OP_CARRIED_CONV1D_RING: &str = "rlx.qwen4_carried_conv1d_ring";
pub const OP_GDN_LAZY: &str = "rlx.qwen4_gdn_lazy";
pub const OP_GDN_PREP: &str = "rlx.qwen4_gdn_prep";
pub const OP_GDN_PREP_MASKED: &str = "rlx.qwen4_gdn_prep_masked";
pub const OP_GDN_GATED_RMS_NORM: &str = "rlx.qwen4_gdn_gated_rms_norm";
pub const OP_PER_HEAD_RMS_ROPE: &str = "rlx.qwen4_per_head_rms_rope";
pub const OP_QSA_APPEND_AND_SELECT: &str = "rlx.qwen4_qsa_append_and_select";
pub const OP_KV_Q8_QUANTIZE: &str = "rlx.qwen4_kv_q8_quantize";
pub const OP_KV_Q8_ATTEND: &str = "rlx.qwen4_kv_q8_attend";

/// Parse `RLX_QWEN4_FUSED_OPS` raw value: enabled unless `"0"`, `"false"`, or `"off"`.
pub fn parse_fused_ops_env(val: Option<&str>) -> bool {
    !matches!(
        val.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "false" | "off")
    )
}

/// True unless `RLX_QWEN4_FUSED_OPS` is explicitly disabled (`0`, `false`, `off`).
pub fn qwen4_fused_ops_env_enabled() -> bool {
    parse_fused_ops_env(std::env::var("RLX_QWEN4_FUSED_OPS").ok().as_deref())
}

/// True when `device` supports the Phase-1 native CUDA/ROCm fused ops and
/// `RLX_QWEN4_FUSED_OPS` is not disabled.
pub fn qwen4_fused_ops_for(device: rlx_runtime::Device) -> bool {
    matches!(
        device,
        rlx_runtime::Device::Cuda | rlx_runtime::Device::Rocm
    ) && qwen4_fused_ops_env_enabled()
}

/// True when `device` supports the Wave 2B / Wave 4D-5/6/7A CUDA+ROCm fused kernels
/// (carried conv1d, GDN prep/gated-norm, per-head RMS+RoPE) and
/// `RLX_QWEN4_FUSED_OPS` is not disabled.
pub fn qwen4_rocm_fused_ops_for(device: rlx_runtime::Device) -> bool {
    matches!(
        device,
        rlx_runtime::Device::Cuda | rlx_runtime::Device::Rocm
    ) && qwen4_fused_ops_env_enabled()
}

/// True when `device` supports the GPU-lowered QSA long-context + int8 KV ops
/// (`rlx.qwen4_qsa_append_and_select`, `rlx.qwen4_kv_q8_quantize`, `rlx.qwen4_kv_q8_attend`).
pub fn qwen4_gpu_qsa_kv_for(device: rlx_runtime::Device) -> bool {
    matches!(
        device,
        rlx_runtime::Device::Cuda | rlx_runtime::Device::Rocm | rlx_runtime::Device::Metal
    ) && qwen4_fused_ops_env_enabled()
        && !rlx_ir::env::flag("RLX_QWEN4_NO_GPU_QSA_KV")
}

#[derive(Clone, Copy)]
enum Qwen4CustomOpKind {
    HcGroupedRmsNorm,
    HcLoSilu,
    HcMixCollapse,
    HcCombine,
    SwiGlu2,
    MoeCombine,
    CarriedConv1d,
    CarriedConv1dShift,
    CarriedConv1dRing,
    GdnLazy,
    GdnPrep,
    GdnPrepMasked,
    GdnGatedRmsNorm,
    PerHeadRmsRope,
    QsaAppendAndSelect,
    KvQ8Quantize,
    KvQ8Attend,
}

struct Qwen4CustomOpIr {
    name: &'static str,
    n_inputs: usize,
    kind: Qwen4CustomOpKind,
}

fn read_u32_le(attrs: &[u8], off: usize) -> Option<u32> {
    attrs
        .get(off..off + 4)
        .and_then(|s| s.try_into().ok())
        .map(u32::from_le_bytes)
}

impl OpExtension for Qwen4CustomOpIr {
    fn name(&self) -> &str {
        self.name
    }

    fn num_inputs(&self) -> usize {
        self.n_inputs
    }

    fn infer_shape(&self, inputs: &[&Shape], attrs: &[u8]) -> Shape {
        match self.kind {
            Qwen4CustomOpKind::HcGroupedRmsNorm
            | Qwen4CustomOpKind::HcLoSilu
            | Qwen4CustomOpKind::HcCombine
            | Qwen4CustomOpKind::SwiGlu2 => inputs[0].clone(),
            Qwen4CustomOpKind::HcMixCollapse => {
                let s = read_u32_le(attrs, 0).unwrap_or(1) as usize;
                let d = read_u32_le(attrs, 8).unwrap_or(1) as usize;
                Shape::new(&[1, s, d], DType::F32)
            }
            Qwen4CustomOpKind::MoeCombine => {
                let s = read_u32_le(attrs, 0).unwrap_or(1) as usize;
                let d = read_u32_le(attrs, 8).unwrap_or(1) as usize;
                Shape::new(&[s, d], DType::F32)
            }
            Qwen4CustomOpKind::CarriedConv1d | Qwen4CustomOpKind::CarriedConv1dShift => {
                let seq = read_u32_le(attrs, 0).unwrap_or(1) as usize;
                let channels = read_u32_le(attrs, 4).unwrap_or(1) as usize;
                let k = read_u32_le(attrs, 8).unwrap_or(1) as usize;
                let dilation = read_u32_le(attrs, 12).unwrap_or(1) as usize;
                let flags = read_u32_le(attrs, 16).unwrap_or(0);
                let hist = k.saturating_sub(1) * dilation;
                let next_rows = if (flags & 4) != 0 { hist } else { 0 };
                let pad_rows = if (flags & 8) != 0 { hist + seq } else { 0 };
                Shape::new(&[1, seq + next_rows + pad_rows, channels], DType::F32)
            }
            Qwen4CustomOpKind::CarriedConv1dRing => inputs[0].clone(),
            Qwen4CustomOpKind::GdnLazy => inputs[0].clone(),
            Qwen4CustomOpKind::GdnPrep | Qwen4CustomOpKind::GdnPrepMasked => {
                let s = read_u32_le(attrs, 0).unwrap_or(1) as usize;
                let nv = read_u32_le(attrs, 8).unwrap_or(1) as usize;
                let state = read_u32_le(attrs, 12).unwrap_or(1) as usize;
                let s_nv_al = (s * nv).div_ceil(64) * 64;
                Shape::new(&[2 * s * nv * state + 2 * s_nv_al], DType::F32)
            }
            Qwen4CustomOpKind::GdnGatedRmsNorm => inputs[1].clone(),
            Qwen4CustomOpKind::PerHeadRmsRope => {
                let seq = read_u32_le(attrs, 0).unwrap_or(1) as usize;
                let heads = read_u32_le(attrs, 4).unwrap_or(1) as usize;
                let head_dim = read_u32_le(attrs, 8).unwrap_or(1) as usize;
                Shape::new(&[1, seq, heads * head_dim], DType::F32)
            }
            Qwen4CustomOpKind::QsaAppendAndSelect => {
                let s = read_u32_le(attrs, 0).unwrap_or(1) as usize;
                let r = read_u32_le(attrs, 4).unwrap_or(1).max(1) as usize;
                let hd_idx = read_u32_le(attrs, 12).unwrap_or(1) as usize;
                let k_sel = read_u32_le(attrs, 20).unwrap_or(1) as usize;
                let b_new_max = read_u32_le(attrs, 28).unwrap_or(1) as usize;
                let max_sel = k_sel * r + r.saturating_sub(1);
                let sel_stride = (1 + max_sel).div_ceil(4) * 4;
                Shape::new(&[s * sel_stride + b_new_max * hd_idx], DType::F32)
            }
            Qwen4CustomOpKind::KvQ8Quantize => {
                let s = read_u32_le(attrs, 0).unwrap_or(1) as usize;
                let n_kv = read_u32_le(attrs, 4).unwrap_or(1) as usize;
                let head_dim = read_u32_le(attrs, 8).unwrap_or(1) as usize;
                let group_size = read_u32_le(attrs, 12).unwrap_or(1).max(1) as usize;
                let groups = (head_dim / group_size).max(1);
                let q_blk = (s * n_kv * head_dim).div_ceil(16) * 16;
                let s_blk = (s * n_kv * groups * 2).div_ceil(16) * 16;
                Shape::new(&[2 * q_blk + 2 * s_blk], DType::U8)
            }
            Qwen4CustomOpKind::KvQ8Attend => {
                let heads = read_u32_le(attrs, 0).unwrap_or(1) as usize;
                let seq_q = read_u32_le(attrs, 8).unwrap_or(1) as usize;
                let head_dim = read_u32_le(attrs, 12).unwrap_or(1) as usize;
                let batch = if attrs.len() >= 48 {
                    read_u32_le(attrs, 40).unwrap_or(1).max(1) as usize
                } else {
                    1
                };
                Shape::new(&[batch, seq_q, heads * head_dim], DType::F32)
            }
        }
    }

    fn verify(&self, node: &Node, inputs: &[&Shape]) -> Vec<String> {
        let mut errs = Vec::new();
        if !matches!(self.kind, Qwen4CustomOpKind::KvQ8Attend) {
            for (idx, s) in inputs.iter().enumerate() {
                if s.dtype() != DType::F32 {
                    errs.push(format!("input[{idx}] must be F32, got {}", s.dtype()));
                }
            }
        } else if let Some(q) = inputs.first()
            && q.dtype() != DType::F32
        {
            errs.push(format!("input[0] must be F32, got {}", q.dtype()));
        }
        let Op::Custom { attrs, .. } = &node.op else {
            return errs;
        };
        match self.kind {
            Qwen4CustomOpKind::HcGroupedRmsNorm => {
                if attrs.len() != 12 {
                    errs.push(format!("expected 12 attr bytes, got {}", attrs.len()));
                    return errs;
                }
                let hc = read_u32_le(attrs, 0).unwrap_or(0) as usize;
                let d = read_u32_le(attrs, 4).unwrap_or(0) as usize;
                if hc == 0 || d == 0 {
                    errs.push("hc and d must be > 0".into());
                } else {
                    if let Some(n_x) = inputs[0].num_elements()
                        && n_x % (hc * d) != 0
                    {
                        errs.push(format!("x elements {n_x} not divisible by hc*d={}", hc * d));
                    }
                    if let Some(n_g) = inputs[1].num_elements()
                        && n_g != hc * d
                    {
                        errs.push(format!("gamma elements {n_g} != hc*d={}", hc * d));
                    }
                }
            }
            Qwen4CustomOpKind::HcLoSilu => {
                if attrs.len() != 4 {
                    errs.push(format!("expected 4 attr bytes, got {}", attrs.len()));
                }
            }
            Qwen4CustomOpKind::HcMixCollapse => {
                if attrs.len() != 12 {
                    errs.push(format!("expected 12 attr bytes, got {}", attrs.len()));
                    return errs;
                }
                let s = read_u32_le(attrs, 0).unwrap_or(0) as usize;
                let hc = read_u32_le(attrs, 4).unwrap_or(0) as usize;
                let d = read_u32_le(attrs, 8).unwrap_or(0) as usize;
                let expected = s * hc * d;
                for (i, label) in [(0, "xn"), (1, "gate")] {
                    if let Some(n) = inputs[i].num_elements()
                        && n != expected
                    {
                        errs.push(format!("{label} elements {n} != s*hc*d={expected}"));
                    }
                }
            }
            Qwen4CustomOpKind::HcCombine => {
                if attrs.len() != 16 {
                    errs.push(format!("expected 16 attr bytes, got {}", attrs.len()));
                    return errs;
                }
                let s = read_u32_le(attrs, 0).unwrap_or(0) as usize;
                let hc = read_u32_le(attrs, 4).unwrap_or(0) as usize;
                let d = read_u32_le(attrs, 8).unwrap_or(0) as usize;
                if let Some(n) = inputs[0].num_elements()
                    && n != s * hc * d
                {
                    errs.push(format!("residual elements {n} != {}", s * hc * d));
                }
                if let Some(n) = inputs[1].num_elements()
                    && n != s * d
                {
                    errs.push(format!("y elements {n} != {}", s * d));
                }
                if let Some(n) = inputs[2].num_elements()
                    && n != s * hc
                {
                    errs.push(format!("inject elements {n} != {}", s * hc));
                }
            }
            Qwen4CustomOpKind::SwiGlu2 => {
                if inputs[0] != inputs[1] {
                    errs.push(format!(
                        "gate shape {} != up shape {}",
                        inputs[0], inputs[1]
                    ));
                }
            }
            Qwen4CustomOpKind::MoeCombine => {
                if attrs.len() != 12 {
                    errs.push(format!("expected 12 attr bytes, got {}", attrs.len()));
                    return errs;
                }
                let s = read_u32_le(attrs, 0).unwrap_or(0) as usize;
                let top_k = read_u32_le(attrs, 4).unwrap_or(0) as usize;
                let d = read_u32_le(attrs, 8).unwrap_or(0) as usize;
                if let Some(n) = inputs[0].num_elements()
                    && n != s * top_k * d
                {
                    errs.push(format!("down_3d elements {n} != {}", s * top_k * d));
                }
                if let Some(n) = inputs[1].num_elements()
                    && n != s * top_k
                {
                    errs.push(format!("top_probs elements {n} != {}", s * top_k));
                }
                if let Some(n) = inputs[2].num_elements()
                    && n != s * d
                {
                    errs.push(format!("shared elements {n} != {}", s * d));
                }
                if let Some(n) = inputs[3].num_elements()
                    && n != s
                {
                    errs.push(format!("sgate elements {n} != {s}"));
                }
            }
            Qwen4CustomOpKind::CarriedConv1d | Qwen4CustomOpKind::CarriedConv1dShift => {
                if attrs.len() != 20 {
                    errs.push(format!("expected 20 attr bytes, got {}", attrs.len()));
                }
            }
            Qwen4CustomOpKind::CarriedConv1dRing => {
                if attrs.len() != 24 {
                    errs.push(format!("expected 24 attr bytes, got {}", attrs.len()));
                }
            }
            Qwen4CustomOpKind::GdnLazy => {
                if attrs.len() != 12 {
                    errs.push(format!("expected 12 attr bytes, got {}", attrs.len()));
                }
            }
            Qwen4CustomOpKind::GdnPrep | Qwen4CustomOpKind::GdnPrepMasked => {
                if attrs.len() != 28 {
                    errs.push(format!("expected 28 attr bytes, got {}", attrs.len()));
                }
            }
            Qwen4CustomOpKind::GdnGatedRmsNorm => {
                if attrs.len() != 12 {
                    errs.push(format!("expected 12 attr bytes, got {}", attrs.len()));
                }
            }
            Qwen4CustomOpKind::PerHeadRmsRope => {
                if attrs.len() != 24 {
                    errs.push(format!("expected 24 attr bytes, got {}", attrs.len()));
                }
            }
            Qwen4CustomOpKind::QsaAppendAndSelect => {
                if attrs.len() != 36 {
                    errs.push(format!("expected 36 attr bytes, got {}", attrs.len()));
                }
            }
            Qwen4CustomOpKind::KvQ8Quantize => {
                if attrs.len() != 16 {
                    errs.push(format!("expected 16 attr bytes, got {}", attrs.len()));
                }
            }
            Qwen4CustomOpKind::KvQ8Attend => {
                if attrs.len() != 40 && attrs.len() != 48 {
                    errs.push(format!("expected 40 or 48 attr bytes, got {}", attrs.len()));
                }
            }
        }
        errs
    }

    fn vjp(&self, _node: &Node, _ctx: &mut VjpContext) -> Vec<(usize, NodeId)> {
        vec![]
    }
}

/// Register the Phase-1 Qwen4 custom ops in `rlx-ir` once per process.
pub fn ensure_qwen4_fused_ops_registered() {
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| {
        for (name, n_inputs, kind) in [
            (
                OP_HC_GROUPED_RMS_NORM,
                2,
                Qwen4CustomOpKind::HcGroupedRmsNorm,
            ),
            (OP_HC_LO_SILU, 1, Qwen4CustomOpKind::HcLoSilu),
            (OP_HC_MIX_COLLAPSE, 2, Qwen4CustomOpKind::HcMixCollapse),
            (OP_HC_COMBINE, 3, Qwen4CustomOpKind::HcCombine),
            (OP_SWIGLU2, 2, Qwen4CustomOpKind::SwiGlu2),
            (OP_MOE_COMBINE, 4, Qwen4CustomOpKind::MoeCombine),
            (OP_CARRIED_CONV1D, 3, Qwen4CustomOpKind::CarriedConv1d),
            (
                OP_CARRIED_CONV1D_SHIFT,
                4,
                Qwen4CustomOpKind::CarriedConv1dShift,
            ),
            (
                OP_CARRIED_CONV1D_RING,
                4,
                Qwen4CustomOpKind::CarriedConv1dRing,
            ),
            (OP_GDN_LAZY, 8, Qwen4CustomOpKind::GdnLazy),
            (OP_GDN_PREP, 5, Qwen4CustomOpKind::GdnPrep),
            (OP_GDN_PREP_MASKED, 6, Qwen4CustomOpKind::GdnPrepMasked),
            (OP_GDN_GATED_RMS_NORM, 3, Qwen4CustomOpKind::GdnGatedRmsNorm),
            (OP_PER_HEAD_RMS_ROPE, 4, Qwen4CustomOpKind::PerHeadRmsRope),
            (
                OP_QSA_APPEND_AND_SELECT,
                8,
                Qwen4CustomOpKind::QsaAppendAndSelect,
            ),
            (OP_KV_Q8_QUANTIZE, 2, Qwen4CustomOpKind::KvQ8Quantize),
            (OP_KV_Q8_ATTEND, 8, Qwen4CustomOpKind::KvQ8Attend),
        ] {
            register_op(Arc::new(Qwen4CustomOpIr {
                name,
                n_inputs,
                kind,
            }));
        }
    });
}

/// `x @ Wᵀ` for a GGUF-stored weight, packed when the source offers it.
///
/// Two paths, chosen by the [`rlx_flow::WeightSource`]:
///
/// * **Packed.** When the source hands out a GGUF quant blob for `key` (i.e.
///   the flow was built through `rlx_core::flow_bridge::PackedWeightLoaderSource`),
///   the U8 blob becomes a graph param and the projection a fused
///   `Op::DequantMatMul` — no f32 weight is ever materialized.
/// * **Dense.** Otherwise the weight loads as f32. The GGUF loader reverses
///   GGML's innermost-first dims, so it arrives in torch `[out, in]` order and
///   `transpose = true` turns it into the `[in, out]` operand `mm` contracts
///   against.
///
/// The packed blob is already `[out_dim, in_dim]` and `DequantMatMul`
/// transposes internally, so the two agree without the caller knowing which
/// ran. This mirrors `FlowCtx::linear`, which hand-rolled `HirMut` blocks like
/// this crate's cannot use directly.
pub fn linear(emit: &mut Emit<'_>, key: &str, x: HirNodeId) -> Result<HirNodeId> {
    // A projection already registered by an earlier stage: reuse the param
    // rather than re-`take_packed`-ing a consuming loader.
    if let Some(&(wq, out_dim, scheme)) = emit.state.packed_linears.get(key) {
        let mut gb = HirMut::new(emit.hir());
        return Ok(emit_dequant(&mut gb, x, wq, out_dim, scheme));
    }
    if let Some(packed) = emit.weights.take_packed(key)? {
        let GgufPackedLinear {
            w_q,
            scheme,
            out_dim,
            ..
        } = packed;
        // `\0q` keeps the blob's param name distinct from the f32 key.
        let wq_key = format!("{key}\0q");
        let wq = emit
            .hir()
            .param(&wq_key, Shape::new(&[w_q.len()], DType::U8));
        emit.state.typed_params.push((wq_key, w_q, DType::U8));
        emit.state
            .packed_linears
            .insert(key.to_string(), (wq, out_dim, scheme));
        let mut gb = HirMut::new(emit.hir());
        return Ok(emit_dequant(&mut gb, x, wq, out_dim, scheme));
    }
    let w = emit.load_param(key, true)?;
    let mut gb = HirMut::new(emit.hir());
    Ok(gb.mm(x, w))
}

/// `DequantMatMul` with `x`'s shape, last dim replaced by `out_dim` — leading
/// dims are preserved, so one packed graph runs at any sequence length.
fn emit_dequant(
    gb: &mut HirMut<'_>,
    x: HirNodeId,
    wq: HirNodeId,
    out_dim: usize,
    scheme: QuantScheme,
) -> HirNodeId {
    let mut dims: Vec<usize> = gb
        .shape(x)
        .dims()
        .iter()
        .map(|d| d.unwrap_static())
        .collect();
    let last = dims.len() - 1;
    dims[last] = out_dim;
    let out = Shape::new(&dims, DType::F32);
    gb.0.dequant_matmul(x, wq, None, None, scheme, out)
}

/// A scalar `[1]` synthetic parameter.
pub fn scalar(emit: &mut Emit<'_>, name: &str, v: f32) -> HirNodeId {
    emit.synth_param(name, vec![v], Shape::new(&[1], DType::F32))
}

/// Load an RMSNorm gain, applying the `1 +` the reference folds into every
/// `Qwen4ExpTextRMSNorm`.
///
/// `offset` is [`crate::Qwen4ExpConfig::rms_norm_offset`]: the GGUF converter
/// already added the 1 (`modify_tensors` does it for the norms the inherited
/// rule misses, and the shared rule for the rest), so a GGUF loads the tensor
/// verbatim while a HF checkpoint needs the shift. Getting this backwards does
/// not fail — it scales every activation by roughly the wrong constant.
///
/// `ssm_norm` is NOT one of these. It is a `Qwen4ExpTextRMSNormGated`, whose
/// weight is initialized to ones and used directly; pass `offset = false` for
/// it whatever the checkpoint format.
pub fn rms_gamma(emit: &mut Emit<'_>, key: &str, width: usize, offset: bool) -> Result<HirNodeId> {
    if !offset {
        return emit.load_param(key, false);
    }
    let (data, _) = emit.weights.take(key, false)?;
    if data.len() != width {
        anyhow::bail!(
            "qwen4exp: norm gain `{key}` has {} elements, expected {width}",
            data.len()
        );
    }
    let shifted: Vec<f32> = data.into_iter().map(|w| w + 1.0).collect();
    Ok(emit.synth_param(key, shifted, Shape::new(&[width], DType::F32)))
}

/// RMSNorm over the last axis with a GGUF gain and no bias.
pub fn rms_norm(
    emit: &mut Emit<'_>,
    key: &str,
    x: HirNodeId,
    width: usize,
    eps: f32,
    offset: bool,
) -> Result<HirNodeId> {
    let g = rms_gamma(emit, &format!("{key}.weight"), width, offset)?;
    let zb = emit.synth_zeros(&format!("{key}.zb"), width);
    let mut gb = HirMut::new(emit.hir());
    Ok(gb.rms_norm(x, g, zb, eps))
}

/// `x · rsqrt(mean(x²) + eps)` over the last axis, with no learned gain.
///
/// `Op::RmsNorm` carries the gain and bias as operands, so a unit gain and a
/// zero bias reproduce the parameter-free form exactly while still riding the
/// backends' fused RMSNorm kernels.
pub fn unit_rms_norm(
    emit: &mut Emit<'_>,
    name: &str,
    x: HirNodeId,
    width: usize,
    eps: f32,
) -> HirNodeId {
    let ones = emit.synth_param(
        &format!("{name}.ones"),
        vec![1.0; width],
        Shape::new(&[width], DType::F32),
    );
    let zeros = emit.synth_zeros(&format!("{name}.zb"), width);
    let mut gb = HirMut::new(emit.hir());
    gb.rms_norm(x, ones, zeros, eps)
}

/// The **grouped** RMSNorm `Qwen4ExpTextRMSNorm(dim = groups·width,
/// group_size = width)`.
///
/// Normalization reduces over one group (`width`), but the gain is the full
/// `groups·width` vector — one gamma per (stream, channel). `Op::RmsNorm`'s
/// gain broadcasts over the last axis only, so this is a unit-gain norm on a
/// `[.., groups, width]` view followed by an explicit multiply, exactly as
/// llama.cpp's `ggml_mul(ggml_rms_norm(x), w_norm)` with `w_norm` loaded as
/// `[n_embd, hc]`.
///
/// `x` is `[.., groups · width]` (any leading dims); the result has the same
/// shape.
pub fn grouped_rms_norm(
    emit: &mut Emit<'_>,
    key: &str,
    x: HirNodeId,
    groups: usize,
    width: usize,
    eps: f32,
    offset: bool,
) -> Result<HirNodeId> {
    grouped_rms_norm_with(emit, key, x, groups, width, eps, offset, false)
}

/// Like [`grouped_rms_norm`], optionally emitting `rlx.qwen4_hc_grouped_rms_norm`
/// when `fused_gpu_ops` is enabled (CUDA Phase-1 fused kernel).
#[allow(clippy::too_many_arguments)]
pub fn grouped_rms_norm_with(
    emit: &mut Emit<'_>,
    key: &str,
    x: HirNodeId,
    groups: usize,
    width: usize,
    eps: f32,
    offset: bool,
    fused_gpu_ops: bool,
) -> Result<HirNodeId> {
    let gamma = rms_gamma(emit, &format!("{key}.weight"), groups * width, offset)?;
    if fused_gpu_ops {
        ensure_qwen4_fused_ops_registered();
        let mut attrs = Vec::with_capacity(12);
        attrs.extend_from_slice(&(groups as u32).to_le_bytes());
        attrs.extend_from_slice(&(width as u32).to_le_bytes());
        attrs.extend_from_slice(&eps.to_le_bytes());
        let mut gb = HirMut::new(emit.hir());
        let out_shape = gb.shape(x).clone();
        return Ok(gb.add_node(
            Op::Custom {
                name: OP_HC_GROUPED_RMS_NORM.to_string(),
                num_inputs: 2,
                attrs,
            },
            vec![x, gamma],
            out_shape,
        ));
    }
    let leading: Vec<i64> = {
        let gb = HirMut::new(emit.hir());
        let dims = gb.shape(x).dims();
        dims[..dims.len() - 1]
            .iter()
            .map(|d| d.unwrap_static() as i64)
            .collect()
    };
    let mut grouped_shape = leading.clone();
    grouped_shape.push(groups as i64);
    grouped_shape.push(width as i64);
    let flat = {
        let mut gb = HirMut::new(emit.hir());
        gb.reshape_(x, grouped_shape.clone())
    };
    let normed = unit_rms_norm(emit, &format!("{key}.gn"), flat, width, eps);
    let mut gb = HirMut::new(emit.hir());
    let g = gb.reshape_(gamma, vec![groups as i64, width as i64]);
    let scaled = gb.mul(normed, g);
    let mut flat_shape = leading;
    flat_shape.push((groups * width) as i64);
    Ok(gb.reshape_(scaled, flat_shape))
}

/// `sigmoid(x)` with `x`'s shape.
pub fn sigmoid(gb: &mut HirMut<'_>, x: HirNodeId) -> HirNodeId {
    let s = gb.shape(x).clone();
    gb.add_node(Op::Activation(Activation::Sigmoid), vec![x], s)
}

/// An activation node with `x`'s shape.
pub fn act(gb: &mut HirMut<'_>, kind: Activation, x: HirNodeId) -> HirNodeId {
    let s = gb.shape(x).clone();
    gb.add_node(Op::Activation(kind), vec![x], s)
}

/// A packed MoE expert bank registered as a graph param, if the source has one.
///
/// The grouped sibling of [`linear`]: returns the U8 blob's node plus the dims
/// `Op::DequantGroupedMatMul` needs. `None` means the caller should fall back
/// to an F32 `GroupedMatMul` over a dequantized bank.
///
/// GGUF's `[experts, out, in]` order is already the op's slab layout, so unlike
/// the F32 path there is no `[E, N, K] → [E, K, N]` transpose — which also
/// avoids constant-folding a second copy of the bank into the arena.
pub fn packed_bank(
    emit: &mut Emit<'_>,
    key: &str,
) -> Result<Option<(HirNodeId, QuantScheme, usize)>> {
    if let Some(&(wq, out_dim, scheme)) = emit.state.packed_linears.get(key) {
        return Ok(Some((wq, scheme, out_dim)));
    }
    let Some(bank) = emit.weights.take_packed_bank(key)? else {
        return Ok(None);
    };
    let GgufPackedBank {
        w_q,
        scheme,
        out_dim,
        ..
    } = bank;
    let wq_key = format!("{key}\0q");
    let wq = emit
        .hir()
        .param(&wq_key, Shape::new(&[w_q.len()], DType::U8));
    emit.state.typed_params.push((wq_key, w_q, DType::U8));
    // Reuse `packed_linears` as the registry: a bank is keyed the same way and
    // only ever read back as (node, out_dim, scheme).
    emit.state
        .packed_linears
        .insert(key.to_string(), (wq, out_dim, scheme));
    Ok(Some((wq, scheme, out_dim)))
}

/// Runtime tensors a layer needs when its input is a *chunk* of a longer
/// sequence rather than the whole thing.
///
/// Both are `[1, …]` graph inputs, so one compiled graph serves every chunk.
/// A fully-real chunk can leave both `None`, which is bit-identical to the
/// unpadded path.
#[derive(Debug, Clone, Copy, Default)]
pub struct ChunkInputs {
    /// `[1, seq]` — `1.0` real, `0.0` padding.
    ///
    /// Only the recurrent pieces read this, and only to keep their *exported
    /// state* from advancing over padding: a GatedDeltaNet step with
    /// `gate = 0` and `beta = 0` is an exact no-op, because the recurrence is
    /// `S ← S·exp(g) + k ⊗ ((v − Sᵀk)·β)`. The per-token outputs at real
    /// positions never need it — the convolution and the scan are both causal,
    /// so with **right** padding a real position has only real history.
    pub pad_mask: Option<HirNodeId>,
    /// `[1, 1]` — `real_len − seq`, so `≤ 0`.
    ///
    /// Where the exported convolution window ends. The obvious
    /// `narrow(padded, seq, hist)` takes the *last* `hist` positions, which are
    /// padding when the chunk is short; the next chunk would then resume its
    /// convolution from tokens the prompt never contained. An unbound input
    /// reads `0` and reproduces that narrow exactly.
    pub conv_shift: Option<HirNodeId>,
}

/// A depthwise causal 1-D convolution that **carries** its left context across
/// calls, as a sum of shifted copies.
///
/// `out[c, t] = Σ_j w[j, c] · padded[c, t + j·?]` — precisely,
/// `tap j` reads `(k − 1 − j) · dilation` positions back, with the carried
/// `state` supplying everything before `x`:
///
/// ```text
///   padded = [state (hist) | x (seq)]          hist = (k − 1) · dilation
///   out[t] = Σ_j w[j] · padded[hist − (k−1−j)·dilation + t]
///   next   = padded[seq ..]                    the trailing `hist` positions
/// ```
///
/// Used by the decode path, where `seq = 1` and `k` is 4, so the shifted-copy
/// form costs four broadcast multiplies. The stateless prefill path uses a
/// single grouped `Op::Conv` instead — same function, one kernel instead of
/// `2k − 1` elementwise nodes over a `[1, seq, 10240]` tensor.
///
/// A zero `state` reproduces the stateless path's causal zero-pad exactly,
/// which is what makes a chunked prefill agree with a single-shot one.
#[allow(clippy::too_many_arguments)]
pub fn carried_conv1d(
    emit: &mut Emit<'_>,
    key: &str,
    x: HirNodeId,     // [1, seq, channels]
    state: HirNodeId, // [1, hist, channels]
    seq: usize,
    channels: usize,
    k: usize,
    dilation: usize,
    shift: Option<HirNodeId>,
) -> Result<(HirNodeId, HirNodeId)> {
    let (conv, next, _padded) =
        carried_conv1d_with_padded(emit, key, x, state, seq, channels, k, dilation, shift)?;
    Ok((conv, next))
}

/// [`carried_conv1d`] also returning the `[1, hist + seq, channels]` concatenated
/// history buffer so a resident speculative-verify pass can slice any prefix
/// window `[commit .. commit + hist]` in O(1) without re-running the conv.
#[allow(clippy::too_many_arguments)]
pub fn carried_conv1d_with_padded(
    emit: &mut Emit<'_>,
    key: &str,
    x: HirNodeId,     // [1, seq, channels]
    state: HirNodeId, // [1, hist, channels]
    seq: usize,
    channels: usize,
    k: usize,
    dilation: usize,
    shift: Option<HirNodeId>,
) -> Result<(HirNodeId, HirNodeId, HirNodeId)> {
    let (conv, next, padded) = carried_conv1d_with_padded_opts(
        emit, key, x, state, seq, channels, k, dilation, shift, false, true, true, false,
    )?;
    Ok((
        conv,
        next.expect("export_next=true returns next"),
        padded.expect("export_padded=true returns padded"),
    ))
}

/// Fused/optional variant of [`carried_conv1d_with_padded`] allowing native
/// ROCm single-kernel execution, folded SiLU activation, and selective export
/// of `next` / `padded` slices.
#[allow(clippy::too_many_arguments)]
pub fn carried_conv1d_ring(
    emit: &mut Emit<'_>,
    key: &str,
    x: HirNodeId,
    conv_ring: HirNodeId,
    ctrl: HirNodeId,
    seq: usize,
    channels: usize,
    k: usize,
    dilation: usize,
    apply_silu: bool,
    ring_slots: usize,
) -> Result<HirNodeId> {
    ensure_qwen4_fused_ops_registered();
    let w = emit.load_param(key, false)?;
    let flags = u32::from(apply_silu);
    let mut attrs = Vec::with_capacity(24);
    attrs.extend_from_slice(&(seq as u32).to_le_bytes());
    attrs.extend_from_slice(&(channels as u32).to_le_bytes());
    attrs.extend_from_slice(&(k as u32).to_le_bytes());
    attrs.extend_from_slice(&(dilation as u32).to_le_bytes());
    attrs.extend_from_slice(&flags.to_le_bytes());
    attrs.extend_from_slice(&(ring_slots as u32).to_le_bytes());
    let mut gb = HirMut::new(emit.hir());
    Ok(gb.add_node(
        Op::Custom {
            name: OP_CARRIED_CONV1D_RING.to_string(),
            num_inputs: 4,
            attrs,
        },
        vec![x, conv_ring, w, ctrl],
        Shape::new(&[1, seq, channels], DType::F32),
    ))
}

#[allow(clippy::too_many_arguments)]
pub fn carried_conv1d_with_padded_opts(
    emit: &mut Emit<'_>,
    key: &str,
    x: HirNodeId,     // [1, seq, channels]
    state: HirNodeId, // [1, hist, channels]
    seq: usize,
    channels: usize,
    k: usize,
    dilation: usize,
    shift: Option<HirNodeId>,
    apply_silu: bool,
    export_next: bool,
    export_padded: bool,
    rocm_fused_ops: bool,
) -> Result<(HirNodeId, Option<HirNodeId>, Option<HirNodeId>)> {
    let hist = (k - 1) * dilation;
    if rocm_fused_ops {
        ensure_qwen4_fused_ops_registered();
        let w = emit.load_param(key, false)?;
        let flags = u32::from(apply_silu)
            | (u32::from(shift.is_some()) << 1)
            | (u32::from(export_next) << 2)
            | (u32::from(export_padded) << 3);
        let next_rows = if export_next { hist } else { 0 };
        let pad_rows = if export_padded { hist + seq } else { 0 };
        let total_rows = seq + next_rows + pad_rows;
        let mut attrs = Vec::with_capacity(20);
        attrs.extend_from_slice(&(seq as u32).to_le_bytes());
        attrs.extend_from_slice(&(channels as u32).to_le_bytes());
        attrs.extend_from_slice(&(k as u32).to_le_bytes());
        attrs.extend_from_slice(&(dilation as u32).to_le_bytes());
        attrs.extend_from_slice(&flags.to_le_bytes());
        let (op_name, inputs) = match shift {
            Some(sh) => (OP_CARRIED_CONV1D_SHIFT, vec![x, state, w, sh]),
            None => (OP_CARRIED_CONV1D, vec![x, state, w]),
        };
        let mut gb = HirMut::new(emit.hir());
        let packed = gb.add_node(
            Op::Custom {
                name: op_name.to_string(),
                num_inputs: inputs.len() as u32,
                attrs,
            },
            inputs,
            Shape::new(&[1, total_rows, channels], DType::F32),
        );
        let conv = if next_rows == 0 && pad_rows == 0 {
            packed
        } else {
            gb.narrow_(packed, 1, 0, seq)
        };
        let next = export_next.then(|| gb.narrow_(packed, 1, seq, hist));
        let padded = export_padded.then(|| gb.narrow_(packed, 1, seq + next_rows, hist + seq));
        return Ok((conv, next, padded));
    }

    let w = emit.load_param(key, false)?;
    // The window-base indices, hoisted before the graph borrow.
    let base = shift.map(|_| {
        let data: Vec<f32> = (0..hist).map(|j| (seq + j) as f32).collect();
        emit.synth_param(
            &format!("{key}.window_base"),
            data,
            Shape::new(&[1, hist], DType::F32),
        )
    });
    let mut gb = HirMut::new(emit.hir());
    let w2 = gb.reshape_(w, vec![channels as i64, k as i64]);
    let padded = gb.concat_(vec![state, x], 1); // [1, hist + seq, channels]
    let mut acc: Option<HirNodeId> = None;
    for j in 0..k {
        let tap = gb.narrow_(w2, 1, j, 1);
        let tap = gb.reshape_(tap, vec![1, 1, channels as i64]);
        let start = hist - (k - 1 - j) * dilation;
        let slice = gb.narrow_(padded, 1, start, seq);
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
    let next = export_next.then(|| match (base, shift) {
        // Gather the window ending at the last REAL position, rather than the
        // last compiled one.
        (Some(base), Some(shift)) => {
            let idx = gb.add(base, shift);
            let w = gb.gather_(padded, idx, 1);
            gb.reshape_(w, vec![1, hist as i64, channels as i64])
        }
        _ => gb.narrow_(padded, 1, seq, hist),
    });
    Ok((conv, next, export_padded.then_some(padded)))
}
