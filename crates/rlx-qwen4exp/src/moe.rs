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

//! `Qwen4ExpTextSparseMoeBlock` — 512 routed experts, 10 active, one always-on
//! shared expert behind its own scalar gate.
//!
//! ```text
//!   probs  = softmax(x @ ffn_gate_inpᵀ)                     f32, [s, 512]
//!   idx, w = topk(probs, 10);  w /= Σ w                     norm_topk_prob
//!   routed = Σ_k w_k · down_{idx_k}(silu(gate_{idx_k}(x)) · up_{idx_k}(x))
//!   shared = σ(x @ ffn_gate_inp_shexpᵀ) · down_s(silu(gate_s(x)) · up_s(x))
//!   out    = routed + shared
//! ```
//!
//! The router is a plain **softmax** top-k with renormalization — no sigmoid,
//! no `e_score_correction_bias`, no expert groups, no `routed_scaling_factor`.
//! That is the degenerate case of [`rlx_llada2`]'s `group_limited_gate` kernel
//! (`n_group = topk_group = 1`, `routed_scaling = 1`), and this reuses it
//! rather than open-coding a second top-k: both inputs are the same softmax
//! probabilities, so selection and weighting read one tensor.
//!
//! Using the shared kernel is not just code economy. Top-k is a comparison, so
//! it is only as stable as the gap between the 10th and 11th score; at 512
//! experts over a 2560-wide dot product that gap can be smaller than the
//! difference between two valid f32 summation orders. A second implementation
//! would agree only while it happened to accumulate the way the graph's
//! lowering does — and nothing announces a BLAS threshold or fusion change.
//!
//! One deliberate deviation: the kernel divides by `Σ w + 1e-20` where the
//! reference divides by `Σ w`. With 10 softmax probabilities the sum is
//! comfortably positive, so the floor never engages; it is there to keep an
//! all-zero row finite.

use anyhow::Result;
use rlx_flow::Emit;
use rlx_ir::hir::HirMut;
use rlx_ir::quant::QuantScheme;
use rlx_ir::{DType, HirGraphExt, HirNodeId, Shape};
use rlx_llada2::llada2::gate_op::{
    OP_NAME, ensure_group_limited_gate_registered, gate_attrs_bytes,
};

use crate::common::{
    OP_MOE_COMBINE, OP_SWIGLU2, ensure_qwen4_fused_ops_registered, linear, packed_bank, sigmoid,
};
use crate::config::Qwen4ExpConfig;
use crate::tp::HirTpExt;

fn const_f32_fill(gb: &mut HirMut<'_>, dims: &[usize], v: f32) -> HirNodeId {
    let numel: usize = dims.iter().product();
    let bytes = v.to_le_bytes();
    let mut data = Vec::with_capacity(numel * 4);
    for _ in 0..numel {
        data.extend_from_slice(&bytes);
    }
    gb.add_node(
        rlx_ir::op::Op::Constant { data },
        vec![],
        Shape::new(dims, DType::F32),
    )
}

fn const_f32_broadcast_1d(gb: &mut HirMut<'_>, n: usize, v: f32) -> HirNodeId {
    let s = const_f32_fill(gb, &[1], v);
    gb.expand_(s, vec![n as i64])
}

/// Maps global expert indices `eidx` (`[n]`) into rank-local indices in
/// `0..local_e` for owned experts `[lo, hi)`, and sentinel `local_e` for
/// non-owned experts, returning `(local_eidx, in_slice)` (both `[n]` F32).
fn shard_expert_indices(
    gb: &mut HirMut<'_>,
    eidx: HirNodeId,
    n: usize,
    lo: usize,
    hi: usize,
) -> (HirNodeId, HirNodeId) {
    let f = DType::F32;
    let local_e = hi - lo;
    let lo_c = const_f32_broadcast_1d(gb, n, (lo as f32) - 0.5);
    let hi_c = const_f32_broadcast_1d(gb, n, (hi as f32) - 0.5);
    let ge_lo = gb.lt(lo_c, eidx);
    let lt_hi = gb.lt(eidx, hi_c);
    let ones = const_f32_broadcast_1d(gb, n, 1.0);
    let zeros = const_f32_broadcast_1d(gb, n, 0.0);
    let ge_lo_f = gb.add_node(
        rlx_ir::op::Op::Where,
        vec![ge_lo, ones, zeros],
        Shape::new(&[n], f),
    );
    let in_slice = gb.add_node(
        rlx_ir::op::Op::Where,
        vec![lt_hi, ge_lo_f, zeros],
        Shape::new(&[n], f),
    );

    let lo_off = const_f32_broadcast_1d(gb, n, lo as f32);
    let shifted = gb.sub(eidx, lo_off);
    let junk_idx = const_f32_broadcast_1d(gb, n, local_e as f32);
    let local_eidx = gb.add_node(
        rlx_ir::op::Op::Where,
        vec![in_slice, shifted, junk_idx],
        Shape::new(&[n], f),
    );
    (local_eidx, in_slice)
}

/// Masks `[n, hidden]` expert output with `in_slice` (`[n]`) via `Op::Where`
/// so non-owned rows become exact `0.0` instead of `NaN * 0`.
fn mask_routed_output(
    gb: &mut HirMut<'_>,
    out: HirNodeId,
    in_slice: HirNodeId,
    n: usize,
    hidden: usize,
) -> HirNodeId {
    let f = DType::F32;
    let cond_2d = gb.reshape_(in_slice, vec![n as i64, 1]);
    let cond = gb.expand_(cond_2d, vec![n as i64, hidden as i64]);
    let zero_scalar = const_f32_fill(gb, &[1, 1], 0.0);
    let zeros = gb.expand_(zero_scalar, vec![n as i64, hidden as i64]);
    gb.add_node(
        rlx_ir::op::Op::Where,
        vec![cond, out, zeros],
        Shape::new(&[n, hidden], f),
    )
}

#[derive(Debug, Clone, Copy)]
pub struct MoeDims {
    pub hidden: usize,
    /// `moe_intermediate_size` — one routed expert's FFN width.
    pub expert_ffn: usize,
    /// `shared_expert_intermediate_size`.
    pub shared_ffn: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub seq: usize,
    /// Read the expert banks as **pre-gathered slots** rather than as all
    /// `num_experts` of them.
    ///
    /// `false` is the resident path: the banks are the model's, indexed by the
    /// router's global expert ids. `true` is the paged path — the banks hold
    /// exactly `seq * top_k` experts, slot `r * top_k + k` being the expert row
    /// `r` fired at position `k`, gathered by [`rlx_distributed::ExpertPager`]
    /// before the graph ran.
    ///
    /// The point of the slot layout is that it makes the expert index a
    /// **constant** (`arange(seq) * top_k + k`) instead of router output. A
    /// data-dependent index would force the gather inside the graph, which is
    /// the thing paging exists to avoid: the layer would have to hold all 512
    /// experts to index into them.
    ///
    /// Costs `seq * top_k` slices per bank instead of `num_experts` — for this
    /// model's decode, 10 experts instead of 512.
    pub paged: bool,
}

impl MoeDims {
    /// Derive from the model config, for a step of `seq` positions.
    ///
    /// There is exactly one statement of how a config becomes these dimensions, so
    /// prefill, chunked prefill, the decode step, the MTP block and the tests
    /// cannot disagree about what model they are building. They used to hold four
    /// copies of it.
    /// `paged` defaults off — the banks are the model's own.
    pub fn from_config(cfg: &Qwen4ExpConfig, seq: usize) -> Self {
        MoeDims {
            hidden: cfg.hidden_size,
            expert_ffn: cfg.expert_ffn_size,
            shared_ffn: cfg.shared_expert_ffn_size,
            num_experts: cfg.num_experts,
            top_k: cfg.num_experts_per_tok,
            seq,
            paged: false,
        }
    }
}

fn emit_swiglu2(
    gb: &mut HirMut<'_>,
    gate: HirNodeId,
    up: HirNodeId,
    fused_gpu_ops: bool,
) -> HirNodeId {
    if fused_gpu_ops {
        let shape = gb.shape(gate).clone();
        gb.add_node(
            rlx_ir::op::Op::Custom {
                name: OP_SWIGLU2.to_string(),
                num_inputs: 2,
                attrs: Vec::new(),
            },
            vec![gate, up],
            shape,
        )
    } else {
        let a = gb.silu(gate);
        gb.mul(a, up)
    }
}

/// Emit the MoE FFN for GGUF block `prefix` over `[1, seq, hidden]`.
pub fn emit_moe(
    emit: &mut Emit<'_>,
    prefix: &str,
    hidden: HirNodeId,
    d: MoeDims,
) -> Result<HirNodeId> {
    emit_moe_with(emit, prefix, hidden, d, false)
}

/// Like [`emit_moe`], optionally emitting `rlx.qwen4_swiglu2` and
/// `rlx.qwen4_moe_combine` when `fused_gpu_ops` is enabled.
pub fn emit_moe_with(
    emit: &mut Emit<'_>,
    prefix: &str,
    hidden: HirNodeId,
    d: MoeDims,
    fused_gpu_ops: bool,
) -> Result<HirNodeId> {
    emit_moe_with_pad_mask(emit, prefix, hidden, d, fused_gpu_ops, None)
}

/// Like [`emit_moe_with`], optionally routing padded rows (`pad_mask == 0`)
/// to sentinel expert `d.num_experts` with zero probability so grouped MoE
/// kernels skip weight reads for inactive batch slots.
pub fn emit_moe_with_pad_mask(
    emit: &mut Emit<'_>,
    prefix: &str,
    hidden: HirNodeId,
    d: MoeDims,
    fused_gpu_ops: bool,
    pad_mask: Option<HirNodeId>,
) -> Result<HirNodeId> {
    ensure_group_limited_gate_registered();
    if fused_gpu_ops {
        ensure_qwen4_fused_ops_registered();
    }
    let tp = crate::tp::current();
    if tp.world() > 1 && d.paged {
        anyhow::bail!("qwen4exp: paged MoE is not supported with TP world > 1");
    }
    let shard_range = if tp.world() > 1 {
        Some(crate::tp::expert_range(d.num_experts, &tp)?)
    } else {
        None
    };
    let f = DType::F32;
    let rows = d.seq;

    // The routed banks are most of the model's weight budget — 512 experts ×
    // 3 banks × 48 layers. Take them packed when the source has them; the F32
    // alternative is tens of gigabytes for a single layer.
    let banks = ExpertBanks::load(emit, prefix)?;

    let h2d = {
        let mut gb = HirMut::new(emit.hir());
        gb.reshape_(hidden, vec![rows as i64, d.hidden as i64])
    };

    // ── router: softmax over all experts, then the shared top-k gate ──
    let logits = linear(emit, &format!("{prefix}.ffn_gate_inp.weight"), h2d)?;
    // `Linear(hidden, 1)` — a 1-D GGUF tensor, so it cannot go through
    // `linear`'s `mm` (a rank-1 operand is not a matrix).
    let shared_gate_w = emit.load_param(&format!("{prefix}.ffn_gate_inp_shexp.weight"), false)?;

    // ── shared expert projections (packed when offered) ──
    let sg_lin = linear(emit, &format!("{prefix}.ffn_gate_shexp.weight"), h2d)?;
    let su_lin = linear(emit, &format!("{prefix}.ffn_up_shexp.weight"), h2d)?;

    // The paged path's expert index, materialized before the graph borrow.
    let slot_idx: Option<Vec<HirNodeId>> = d.paged.then(|| {
        (0..d.top_k)
            .map(|ki| {
                let slots: Vec<f32> = (0..rows).map(|r| (r * d.top_k + ki) as f32).collect();
                emit.synth_param(
                    &format!("{prefix}.moe.slot_idx.{ki}"),
                    slots,
                    Shape::new(&[rows], f),
                )
            })
            .collect()
    });

    let mut gb = HirMut::new(emit.hir());
    // ── shared expert gate+up SwiGLU right next to sg_lin/su_lin so the
    // fusion pass sees consecutive thunks before routed MoE reuses h2d's slot ──
    let got = gb.shape(sg_lin).dim(1).unwrap_static();
    if got != d.shared_ffn {
        anyhow::bail!(
            "qwen4exp: {prefix}.ffn_gate_shexp projects to {got}, but \
             shared_expert_intermediate_size is {}",
            d.shared_ffn
        );
    }
    let sh = emit_swiglu2(&mut gb, sg_lin, su_lin, fused_gpu_ops);
    let (top_idx, top_probs) = emit_router_from_logits(&mut gb, logits, d);

    let prepared = banks.prepare(&mut gb);
    let (top_idx, top_probs) = if let Some(pm) = pad_mask {
        if !d.paged && (prepared.is_packed() || fused_gpu_ops) {
            let pad_col = gb.reshape_(pm, vec![rows as i64, 1]);
            let pad_2d = gb.expand_(pad_col, vec![rows as i64, d.top_k as i64]);
            let one_s = const_f32_fill(&mut gb, &[1, 1], 1.0);
            let one_2d = gb.expand_(one_s, vec![rows as i64, d.top_k as i64]);
            let sent_s = const_f32_fill(&mut gb, &[1, 1], d.num_experts as f32);
            let sent_2d = gb.expand_(sent_s, vec![rows as i64, d.top_k as i64]);
            let inv_pad = gb.sub(one_2d, pad_2d);
            let kept_idx = gb.mul(top_idx, pad_2d);
            let sent_idx = gb.mul(inv_pad, sent_2d);
            let masked_idx = gb.add(kept_idx, sent_idx);
            let masked_probs = gb.mul(top_probs, pad_2d);
            (masked_idx, masked_probs)
        } else {
            (top_idx, top_probs)
        }
    } else {
        (top_idx, top_probs)
    };

    enum RoutedOut {
        Summed(HirNodeId),
        Down3d(HirNodeId),
    }

    let routed = if !d.paged && (prepared.is_packed() || fused_gpu_ops) {
        let total = rows * d.top_k;
        let eidx_flat = gb.reshape_(top_idx, vec![total as i64]);
        let (local_eidx_flat, in_slice) = match shard_range {
            Some((lo, hi)) => {
                let (le, mask) = shard_expert_indices(&mut gb, eidx_flat, total, lo, hi);
                (le, Some(mask))
            }
            None => (eidx_flat, None),
        };
        let h3 = gb.reshape_(h2d, vec![rows as i64, 1, d.hidden as i64]);
        let h_exp = gb.expand_(h3, vec![rows as i64, d.top_k as i64, d.hidden as i64]);
        let h_flat = gb.reshape_(h_exp, vec![total as i64, d.hidden as i64]);

        let g = prepared.gate(&mut gb, h_flat, local_eidx_flat, total, d.expert_ffn);
        let u = prepared.up(&mut gb, h_flat, local_eidx_flat, total, d.expert_ffn);
        let hx = emit_swiglu2(&mut gb, g, u, fused_gpu_ops);
        let down_flat = prepared.down(&mut gb, hx, local_eidx_flat, total, d.hidden);
        let down_flat = match in_slice {
            Some(mask) => mask_routed_output(&mut gb, down_flat, mask, total, d.hidden),
            None => down_flat,
        };
        let down_3d = gb.reshape_(
            down_flat,
            vec![rows as i64, d.top_k as i64, d.hidden as i64],
        );
        if fused_gpu_ops && tp.world() <= 1 {
            RoutedOut::Down3d(down_3d)
        } else {
            let probs_3d = gb.reshape_(top_probs, vec![rows as i64, d.top_k as i64, 1]);
            let probs_exp =
                gb.expand_(probs_3d, vec![rows as i64, d.top_k as i64, d.hidden as i64]);
            let weighted = gb.mul(down_3d, probs_exp);
            let summed = gb.sum(weighted, vec![1], false);
            RoutedOut::Summed(summed)
        }
    } else {
        let mut acc: Option<HirNodeId> = None;
        for ki in 0..d.top_k {
            let eidx = match &slot_idx {
                Some(slots) => slots[ki],
                None => {
                    let idx_col = gb.narrow_(top_idx, 1, ki, 1);
                    gb.reshape_(idx_col, vec![rows as i64])
                }
            };
            let (local_eidx, in_slice) = match shard_range {
                Some((lo, hi)) => {
                    let (le, mask) = shard_expert_indices(&mut gb, eidx, rows, lo, hi);
                    (le, Some(mask))
                }
                None => (eidx, None),
            };
            let prob_col = gb.narrow_(top_probs, 1, ki, 1);
            let prob = gb.reshape_(prob_col, vec![rows as i64, 1]);

            let g = prepared.gate(&mut gb, h2d, local_eidx, rows, d.expert_ffn);
            let u = prepared.up(&mut gb, h2d, local_eidx, rows, d.expert_ffn);
            let hx = emit_swiglu2(&mut gb, g, u, fused_gpu_ops);
            let down = prepared.down(&mut gb, hx, local_eidx, rows, d.hidden);
            let down = match in_slice {
                Some(mask) => mask_routed_output(&mut gb, down, mask, rows, d.hidden),
                None => down,
            };
            let weighted = gb.mul(down, prob);
            acc = Some(match acc {
                Some(prev) => gb.add(prev, weighted),
                None => weighted,
            });
        }
        let summed = acc.expect("top_k >= 1");
        RoutedOut::Summed(summed)
    };

    // ── shared expert gate (scalar) ──
    let gw = gb.reshape_(shared_gate_w, vec![d.hidden as i64, 1]);
    let sgate_raw = gb.mm(h2d, gw); // [rows, 1]
    let sgate_act = match routed {
        RoutedOut::Down3d(_) => None,
        RoutedOut::Summed(_) => Some(sigmoid(&mut gb, sgate_raw)),
    };
    // `gb` borrows the graph; the down projection needs `emit` back to consult
    // the packed weight source.
    let _ = gb;
    let shared = linear(emit, &format!("{prefix}.ffn_down_shexp.weight"), sh)?;

    let mut gb = HirMut::new(emit.hir());
    let out2d = match (routed, sgate_act) {
        (RoutedOut::Down3d(down_3d), None) => {
            let mut attrs = Vec::with_capacity(12);
            attrs.extend_from_slice(&(rows as u32).to_le_bytes());
            attrs.extend_from_slice(&(d.top_k as u32).to_le_bytes());
            attrs.extend_from_slice(&(d.hidden as u32).to_le_bytes());
            gb.add_node(
                rlx_ir::op::Op::Custom {
                    name: OP_MOE_COMBINE.to_string(),
                    num_inputs: 4,
                    attrs,
                },
                vec![down_3d, top_probs, shared, sgate_raw],
                Shape::new(&[rows, d.hidden], f),
            )
        }
        (RoutedOut::Summed(routed), Some(sgate)) => {
            let shared = gb.mul(shared, sgate);
            let routed = if tp.world() > 1 {
                gb.tp_all_reduce(routed, &tp)
            } else {
                routed
            };
            gb.add(routed, shared)
        }
        _ => unreachable!(),
    };
    Ok(gb.reshape_(out2d, vec![1, d.seq as i64, d.hidden as i64]))
}

/// `softmax(x @ W_g)` through the group-limited top-k gate, giving
/// `(top_idx, top_probs)` — both `[rows, top_k]`, ids f32-encoded.
///
/// Extracted so that **anything** needing this model's routing runs this exact
/// code rather than a second implementation of it. Paged inference has to know
/// which experts a token fires before it can page them, so the routing has to
/// be reachable outside the layer graph.
///
/// Why it is shared rather than re-derived on the host: top-k is a comparison,
/// so it is only as stable as the gap between the k-th and (k+1)-th score. With
/// 512 experts and `top_k = 10` those gaps are small, while two f32 orderings
/// of the same dot product — a host loop against a BLAS GEMM — differ by more
/// than that. A flipped pick weights the token by another expert's matrix and
/// looks entirely normal.
fn emit_router_from_logits(
    gb: &mut HirMut<'_>,
    logits: HirNodeId,
    d: MoeDims,
) -> (HirNodeId, HirNodeId) {
    let f = DType::F32;
    let attrs = gate_attrs_bytes(1, 1, d.top_k, 1.0, d.num_experts);
    let probs = gb.sm(logits, -1);
    let packed = gb.add_node(
        rlx_ir::op::Op::Custom {
            name: OP_NAME.to_string(),
            num_inputs: 2,
            attrs,
        },
        // Selection scores and weighting scores are the same tensor: there is
        // no correction bias in this router.
        vec![probs, probs],
        Shape::new(&[d.seq, d.top_k * 2], f),
    );
    let top_idx = gb.narrow_(packed, 1, 0, d.top_k);
    let top_probs = gb.narrow_(packed, 1, d.top_k, d.top_k);
    (top_idx, top_probs)
}

/// Experts per routed bank as the **tensors** report it.
///
/// The authoritative source for this number is the bank's own shape, not
/// `qwen4exp.expert_count` in the metadata: a checkpoint can be sliced (the
/// repo's own `scripts/qwen4exp_subset.py` keeps `--experts N` of 512 and
/// leaves the metadata describing all of them), and configuring the metadata's
/// count against sliced banks indexes weights that are not there — or, worse,
/// the wrong ones, which still runs.
///
/// GGUF stores dimensions innermost-first, so the expert count is the **last**
/// entry: `[2560, 640, 8]` is 8 experts of a 2560x640 projection, not 2560 of
/// anything. Reads the header only.
///
/// `None` when the file carries no routed expert bank at all.
pub fn gguf_expert_count(path: impl AsRef<std::path::Path>) -> Result<Option<usize>> {
    let path = path.as_ref();
    let g = rlx_gguf::GgufFile::header_from_path(path)
        .map_err(|e| anyhow::anyhow!("qwen4exp: reading {path:?} header: {e}"))?;
    let mut seen: Option<(String, usize)> = None;
    for t in g.tensors.values() {
        if !t.name.ends_with(".ffn_gate_exps.weight") {
            continue;
        }
        let n = *t
            .shape
            .last()
            .ok_or_else(|| anyhow::anyhow!("qwen4exp: {} has an empty shape", t.name))?;
        match &seen {
            // Every block must agree, or "the expert count" is not a number.
            Some((first, m)) if *m != n => {
                anyhow::bail!("qwen4exp: {first} has {m} experts but {} has {n}", t.name)
            }
            _ => seen = Some((t.name.clone(), n)),
        }
    }
    Ok(seen.map(|(_, n)| n))
}

/// The routing half alone: `[rows, top_k]` global expert ids, f32-encoded.
///
/// The graph a paged runner evaluates before it pages. Same emitter as the
/// layer's, so the ids are the layer graph's by construction rather than by
/// agreement.
pub fn emit_qwen4exp_router(
    emit: &mut Emit<'_>,
    prefix: &str,
    hidden: HirNodeId,
    d: MoeDims,
) -> Result<HirNodeId> {
    ensure_group_limited_gate_registered();
    let h2d = {
        let mut gb = HirMut::new(emit.hir());
        gb.reshape_(hidden, vec![d.seq as i64, d.hidden as i64])
    };
    let logits = linear(emit, &format!("{prefix}.ffn_gate_inp.weight"), h2d)?;
    let mut gb = HirMut::new(emit.hir());
    let (top_idx, _) = emit_router_from_logits(&mut gb, logits, d);
    Ok(top_idx)
}

/// The three routed expert banks, packed or dense.
///
/// Packed and dense differ in more than precision, which is why this is a type
/// rather than an `if`: `Op::DequantGroupedMatMul` reads GGUF's native
/// `[experts, out, in]` slabs directly, while `Op::GroupedMatMul` wants
/// `[experts, in, out]` and so needs an in-graph transpose — which
/// constant-folding then materializes as a *second* copy of the bank.
enum ExpertBanks {
    Dense {
        gate: HirNodeId,
        up: HirNodeId,
        down: HirNodeId,
    },
    Packed {
        gate: (HirNodeId, QuantScheme),
        up: (HirNodeId, QuantScheme),
        down: (HirNodeId, QuantScheme),
    },
}

/// [`ExpertBanks`] after any in-graph reshaping, ready to issue per-slot GEMMs.
enum PreparedBanks {
    Dense {
        gate: HirNodeId,
        up: HirNodeId,
        down: HirNodeId,
    },
    Packed {
        gate: (HirNodeId, QuantScheme),
        up: (HirNodeId, QuantScheme),
        down: (HirNodeId, QuantScheme),
    },
}

impl ExpertBanks {
    fn load(emit: &mut Emit<'_>, prefix: &str) -> Result<Self> {
        let keys = [
            format!("{prefix}.ffn_gate_exps.weight"),
            format!("{prefix}.ffn_up_exps.weight"),
            format!("{prefix}.ffn_down_exps.weight"),
        ];
        // All three must agree: a half-packed layer would silently mix layouts.
        let mut packed = Vec::with_capacity(3);
        for k in &keys {
            match packed_bank(emit, k)? {
                Some((node, scheme, _)) => packed.push((node, scheme)),
                None => {
                    packed.clear();
                    break;
                }
            }
        }
        if packed.len() == 3 {
            return Ok(Self::Packed {
                gate: packed[0],
                up: packed[1],
                down: packed[2],
            });
        }
        Ok(Self::Dense {
            gate: emit.load_param(&keys[0], false)?,
            up: emit.load_param(&keys[1], false)?,
            down: emit.load_param(&keys[2], false)?,
        })
    }

    fn prepare(self, gb: &mut HirMut<'_>) -> PreparedBanks {
        match self {
            // Banks arrive as [E, out, in]; `GroupedMatMul` contracts [E, in, out].
            Self::Dense { gate, up, down } => PreparedBanks::Dense {
                gate: gb.transpose_(gate, vec![0, 2, 1]),
                up: gb.transpose_(up, vec![0, 2, 1]),
                down: gb.transpose_(down, vec![0, 2, 1]),
            },
            // Packed slabs are already [E, out, in] — the op transposes internally.
            Self::Packed { gate, up, down } => PreparedBanks::Packed { gate, up, down },
        }
    }
}

impl PreparedBanks {
    fn is_packed(&self) -> bool {
        matches!(self, Self::Packed { .. })
    }

    fn issue(
        gb: &mut HirMut<'_>,
        bank: Result<HirNodeId, (HirNodeId, QuantScheme)>,
        x: HirNodeId,
        eidx: HirNodeId,
        rows: usize,
        out: usize,
    ) -> HirNodeId {
        match bank {
            Ok(dense) => gb.grouped_matmul(x, dense, eidx),
            Err((wq, scheme)) => gb.0.dequant_grouped_matmul_packed(
                x,
                wq,
                eidx,
                scheme,
                Shape::new(&[rows, out], DType::F32),
            ),
        }
    }
    fn gate(
        &self,
        gb: &mut HirMut<'_>,
        x: HirNodeId,
        eidx: HirNodeId,
        rows: usize,
        out: usize,
    ) -> HirNodeId {
        let b = match self {
            Self::Dense { gate, .. } => Ok(*gate),
            Self::Packed { gate, .. } => Err(*gate),
        };
        Self::issue(gb, b, x, eidx, rows, out)
    }
    fn up(
        &self,
        gb: &mut HirMut<'_>,
        x: HirNodeId,
        eidx: HirNodeId,
        rows: usize,
        out: usize,
    ) -> HirNodeId {
        let b = match self {
            Self::Dense { up, .. } => Ok(*up),
            Self::Packed { up, .. } => Err(*up),
        };
        Self::issue(gb, b, x, eidx, rows, out)
    }
    fn down(
        &self,
        gb: &mut HirMut<'_>,
        x: HirNodeId,
        eidx: HirNodeId,
        rows: usize,
        out: usize,
    ) -> HirNodeId {
        let b = match self {
            Self::Dense { down, .. } => Ok(*down),
            Self::Packed { down, .. } => Err(*down),
        };
        Self::issue(gb, b, x, eidx, rows, out)
    }
}
