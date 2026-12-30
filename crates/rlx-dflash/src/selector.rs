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

//! DFlash2 candidate selector — a low-rank bilinear lattice over adjacent
//! block positions.
//!
//! ```text
//! S_t(a, b) = U_t(b) + ⟨A[a] ⊙ H(h_t), B[b]⟩
//! ```
//!
//! A block drafter picks each position's token independently, so it will
//! happily emit a locally-plausible pair that reads as nonsense together. The
//! selector keeps the top `k` candidates per position and scores every
//! *adjacent pair* — `A` and `B` are rank-256 codebooks for the predecessor and
//! successor, `H(h_t)` is a context gate deciding which codebook components
//! matter here, and `U_t` is the drafter's own logit for the candidate. A cheap
//! chain walk over that lattice then picks a coherent path.
//!
//! ## Two outputs, not one packed row
//!
//! The reference concatenates ids and scores into an `n_embd`-wide row and
//! pads, because the lattice has to ride the fixed `h_nextn` embeddings
//! channel back to the host — which is where its load-time constraint
//! `n_embd >= top_k * (top_k + 1)` comes from. rlx graphs declare their own
//! outputs, so this emits `cand` and `scores` as separate tensors and the
//! constraint disappears.
//!
//! What it keeps is the part that actually matters: **full-vocab logits never
//! leave the device.** The host sees `k + k²` floats per position instead of
//! `n_vocab`.

use rlx_ir::infer::GraphExt;
use rlx_ir::op::CmpOp;
use rlx_ir::{DType, Graph, NodeId, Op, Philox4x32, Shape};

use crate::config::Dflash2Config;

/// One block position's proposal distribution, over the selector's slate.
///
/// Mirrors `rlx_runtime::spec_decode::SparseDist`, which is what the verifier
/// consumes. It is restated here so this crate keeps building against the
/// published rlx; convert at the call site once that type is released.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CandidateDist {
    pub ids: Vec<u32>,
    pub probs: Vec<f32>,
}

/// How the chain walk resolves each step.
#[derive(Debug, Clone, Copy)]
pub enum SelectorSampling {
    /// Take the highest-scoring successor. No proposal distributions are
    /// produced, so verification falls back to the greedy prefix rule.
    Greedy,
    /// Sample `softmax(scores / temperature)`, recording the distribution so
    /// the target can verify by maximal coupling and stay exact.
    Temperature(f32),
}

/// Host-side view of the selector's two output tensors, for one batch of
/// blocks.
#[derive(Debug, Clone)]
pub struct SelectorLattice {
    /// Blocks in flight.
    pub batch: usize,
    /// Tokens per block, slot 0 being the anchor.
    pub block: usize,
    /// Candidates per position.
    pub top_k: usize,
    /// `[batch, block, top_k]` — token ids, as read back from `Op::TopK`
    /// (f32-encoded, rounded here).
    pub cand_ids: Vec<u32>,
    /// `[batch, block - 1, top_k, top_k]` — `scores[.., pos-1, a, b]` is the
    /// score of successor `b` at `pos` given predecessor `a` at `pos - 1`.
    pub scores: Vec<f32>,
}

/// One block's drafted continuation.
#[derive(Debug, Clone, Default)]
pub struct DraftBlock {
    /// `block - 1` proposed tokens (the anchor is already committed).
    pub tokens: Vec<u32>,
    /// One distribution per proposed token; empty under [`SelectorSampling::Greedy`].
    pub dists: Vec<CandidateDist>,
}

/// Emit the selector lattice.
///
/// * `logits`     — `[batch, block, vocab]`, the drafter's own logits.
/// * `hgate`      — `H(h_t)`, `[batch, block, rank]`: the hidden states already
///   projected through the selector's `H`. Taking the *projection* rather than
///   the weight keeps this emitter out of the quantization business — in the
///   released checkpoints `selector_hidden.weight` ships as Q4_K, so it reaches
///   the graph as a packed U8 blob that only `Op::DequantMatMul` can consume.
/// * `anchor`     — `[batch, 1]`, f32-encoded id of each block's committed
///   last token. It seeds position 1's predecessor, which is what ties the
///   drafted block to what the target already accepted.
/// * `sel_prev`   — `A`, `[vocab, rank]`, dequantized.
/// * `sel_next`   — `B`, `[vocab, rank]`, dequantized.
///
/// Returns `(cand, scores)` with shapes `[batch, block, k]` and
/// `[batch, block - 1, k, k]`. Position 1 has a single predecessor (the
/// anchor); its scores are broadcast across all `k` predecessor rows so
/// [`walk_lattice`] can index every position identically.
#[allow(clippy::too_many_arguments)]
pub fn emit_selector_lattice(
    g: &mut Graph,
    logits: NodeId,
    hgate: NodeId,
    anchor: NodeId,
    sel_prev: NodeId,
    sel_next: NodeId,
    cfg: &Dflash2Config,
) -> (NodeId, NodeId) {
    emit_selector_lattice_with_remap(g, logits, hgate, anchor, sel_prev, sel_next, cfg, None)
}

/// Like [`emit_selector_lattice`], optionally remapping shortlist column ids
/// `col >= common_end` by `+ctrl_delta` after gathering unary logits.
#[allow(clippy::too_many_arguments)]
pub fn emit_selector_lattice_with_remap(
    g: &mut Graph,
    logits: NodeId,
    hgate: NodeId,
    anchor: NodeId,
    sel_prev: NodeId,
    sel_next: NodeId,
    cfg: &Dflash2Config,
    shortlist_remap: Option<(usize, usize)>,
) -> (NodeId, NodeId) {
    let ls = g.shape(logits).clone();
    assert_eq!(
        ls.rank(),
        3,
        "selector expects logits [batch, block, vocab]"
    );
    let (b, s) = (ls.dim(0).unwrap_static(), ls.dim(1).unwrap_static());
    assert!(
        s >= 2,
        "a selector lattice needs an anchor plus at least one draft slot"
    );
    let k = cfg.selector_top_k;
    let rank = cfg.selector_rank;
    let f = DType::F32;

    // Top-k slate per position, and the drafter's own logit for each — the
    // unary term. `Op::TopK` yields f32-encoded indices, which both `Gather`
    // and `GatherElements` accept directly.
    let cand_col = g.add_node(Op::TopK { k }, vec![logits], Shape::new(&[b, s, k], f));
    let unary = g.gather_elements(logits, cand_col, 2); // [B, S, k]
    let cand = if let Some((common_end, ctrl_delta)) = shortlist_remap {
        let c_shape = Shape::new(&[b, s, k], f);
        let thr_s = g.constant(common_end as f64, f);
        let thr = g.add_node(
            Op::Expand {
                target_shape: vec![b as i64, s as i64, k as i64],
            },
            vec![thr_s],
            c_shape.clone(),
        );
        let is_ctrl = g.add_node(
            Op::Compare(CmpOp::Ge),
            vec![cand_col, thr],
            Shape::new(&[b, s, k], DType::Bool),
        );
        let delta_s = g.constant(ctrl_delta as f64, f);
        let delta = g.add_node(
            Op::Expand {
                target_shape: vec![b as i64, s as i64, k as i64],
            },
            vec![delta_s],
            c_shape.clone(),
        );
        let shifted = g.add(cand_col, delta);
        g.add_node(Op::Where, vec![is_ctrl, shifted, cand_col], c_shape)
    } else {
        cand_col
    };

    let expand = |g: &mut Graph, x: NodeId, to: Vec<usize>| -> NodeId {
        let target: Vec<i64> = to.iter().map(|d| *d as i64).collect();
        g.add_node(
            Op::Expand {
                target_shape: target,
            },
            vec![x],
            Shape::new(&to, f),
        )
    };

    let mut rows: Vec<NodeId> = Vec::with_capacity(s - 1);
    for pos in 1..s {
        // Successors: this position's slate.
        let ids = g.narrow_(cand, 1, pos, 1);
        let ids = g.reshape_(ids, vec![b as i64, k as i64]);
        let brows = g.gather_(sel_next, ids, 0); // [B, k, rank]
        let brows = g.transpose_(brows, vec![0, 2, 1]); // [B, rank, k]

        // Predecessors: the anchor at pos 1, the previous slate after that.
        let (prev, kp) = if pos == 1 {
            (anchor, 1)
        } else {
            let p = g.narrow_(cand, 1, pos - 1, 1);
            (g.reshape_(p, vec![b as i64, k as i64]), k)
        };
        let arows = g.gather_(sel_prev, prev, 0); // [B, kp, rank]

        // A[a] ⊙ H(h_t): the context gate masks the codebook per position.
        let hp = g.narrow_(hgate, 1, pos, 1);
        let hp = g.reshape_(hp, vec![b as i64, 1, rank as i64]);
        let hp = expand(g, hp, vec![b, kp, rank]);
        let cond = g.mul(arows, hp); // [B, kp, rank]

        // ⟨·, B[b]⟩ + U_t(b)
        let sc = g.mm(cond, brows); // [B, kp, k]
        let un = g.narrow_(unary, 1, pos, 1);
        let un = g.reshape_(un, vec![b as i64, 1, k as i64]);
        let un = expand(g, un, vec![b, kp, k]);
        let sc = g.add(sc, un);

        let sc = if kp == k {
            sc
        } else {
            expand(g, sc, vec![b, k, k])
        };
        rows.push(g.reshape_(sc, vec![b as i64, 1, k as i64, k as i64]));
    }

    let scores = if rows.len() == 1 {
        rows[0]
    } else {
        g.concat_(rows, 1)
    };
    (cand, scores)
}

/// Walk the lattice, one path per block.
///
/// Greedy takes the best successor at each step; `Temperature` samples and
/// records the slate's distribution so the target can verify by maximal
/// coupling. Either way the predecessor index carries forward, which is the
/// whole point — position `t + 1` is scored against the token actually chosen
/// at `t`, not against `t`'s independent argmax.
///
/// `n_min` drops a block whose path came out shorter than the caller considers
/// worth verifying; the reference does the same, since a 1-token draft costs a
/// target forward and repays almost nothing.
pub fn walk_lattice(
    lattice: &SelectorLattice,
    mode: SelectorSampling,
    n_min: usize,
    rng: &mut Philox4x32,
) -> Vec<DraftBlock> {
    walk_lattice_with_min_conf(lattice, mode, n_min, 0.0, rng)
}

/// [`walk_lattice`] with an optional greedy confidence early-stop (`min_conf`).
/// When `mode == SelectorSampling::Greedy` and `min_conf > 0.0`, once `blk.tokens`
/// has at least one token, stop extending if the softmax probability over the
/// top-k slate at the chosen predecessor falls below `min_conf`.
pub fn walk_lattice_with_min_conf(
    lattice: &SelectorLattice,
    mode: SelectorSampling,
    n_min: usize,
    min_conf: f32,
    rng: &mut Philox4x32,
) -> Vec<DraftBlock> {
    let (bs, block, k) = (lattice.batch, lattice.block, lattice.top_k);
    assert_eq!(
        lattice.cand_ids.len(),
        bs * block * k,
        "cand_ids must be [batch, block, top_k]"
    );
    assert_eq!(
        lattice.scores.len(),
        bs * (block - 1) * k * k,
        "scores must be [batch, block - 1, top_k, top_k]"
    );

    let mut out = Vec::with_capacity(bs);
    for bi in 0..bs {
        let mut blk = DraftBlock::default();
        let mut predecessor = 0usize;

        for pos in 1..block {
            let row =
                &lattice.scores[((bi * (block - 1)) + (pos - 1)) * k * k + predecessor * k..][..k];
            let ids = &lattice.cand_ids[(bi * block + pos) * k..][..k];

            match mode {
                SelectorSampling::Greedy => {
                    let best = argmax(row);
                    if min_conf > 0.0 && !blk.tokens.is_empty() {
                        let max_v = row[best];
                        let denom: f32 = row.iter().map(|&v| (v - max_v).exp()).sum();
                        let conf = if denom > 0.0 { 1.0 / denom } else { 0.0 };
                        if conf < min_conf {
                            break;
                        }
                    }
                    predecessor = best;
                }
                SelectorSampling::Temperature(t) => {
                    let probs = softmax(row, t);
                    predecessor = sample(&probs, rng);
                    blk.dists.push(CandidateDist {
                        ids: ids.to_vec(),
                        probs,
                    });
                }
            }
            blk.tokens.push(ids[predecessor]);
        }

        if blk.tokens.len() < n_min {
            blk = DraftBlock::default();
        }
        out.push(blk);
    }
    out
}

/// Calibrated piecewise verify latency curve `c(M)` normalized to `c(1) = 1.0`
/// for batch sizes `M = 1..=16` (`M = w + 1` where `w` is drafted width), plus
/// normalized drafter overhead `c_draft` and optional QSA context-length slope.
#[derive(Debug, Clone, PartialEq)]
pub struct VerifyCostModel {
    /// Latency multiplier for verify width `M = 1..=16` (`costs[m - 1]`).
    pub costs: [f32; 16],
    /// Normalized drafter forward overhead `c_draft`.
    pub draft_overhead: f32,
    /// Baseline `M=1` verify latency in milliseconds (used to normalize `qsa_slope_ms`).
    pub c0_base_ms: f32,
    /// Additional verify latency in ms per 1K context tokens (`pos_k`, clamped at 16K).
    pub qsa_slope_ms: f32,
}

impl Default for VerifyCostModel {
    fn default() -> Self {
        Self::r9700()
    }
}

impl VerifyCostModel {
    /// Piecewise linear verify latency curve from `(M, c)` anchor points.
    pub fn from_anchors(anchors: &[(usize, f32)], draft_overhead: f32) -> Self {
        let mut costs = [1.0f32; 16];
        for (m, cost_slot) in costs.iter_mut().enumerate() {
            let m1 = m + 1;
            let mut val = anchors.last().map(|a| a.1).unwrap_or(1.0);
            for w in anchors.windows(2) {
                let (m_lo, c_lo) = w[0];
                let (m_hi, c_hi) = w[1];
                if m1 <= m_lo {
                    val = c_lo;
                    break;
                }
                if m1 <= m_hi && m_hi > m_lo {
                    let frac = (m1 - m_lo) as f32 / (m_hi - m_lo) as f32;
                    val = c_lo + frac * (c_hi - c_lo);
                    break;
                }
            }
            *cost_slot = val.max(0.01);
        }
        Self {
            costs,
            draft_overhead: draft_overhead.max(0.0),
            c0_base_ms: 22.52,
            qsa_slope_ms: 0.0,
        }
    }

    /// Hardware-calibrated default for AMD Radeon AI PRO R9700 (`gfx1201`).
    pub fn r9700() -> Self {
        Self::from_anchors(
            &[
                (1, 1.00),
                (2, 1.07),
                (4, 1.19),
                (8, 1.48),
                (12, 1.98),
                (16, 2.55),
            ],
            0.15,
        )
    }

    /// Hardware-calibrated preset for Apple M2 Ultra (76 GPU cores, 800 GB/s,
    /// Metal 3.2, Shuffle-Row FP32 + Grouped MoE UD-IQ4_XS + DFlash2:
    /// `m<=4 ~20.5ms`, `m=5..8 ~24.6ms` (1.20×), `m=9..16 ~35.9ms` (1.75×),
    /// `draft ~2.86ms` (~0.14×), mild QSA slope `0.08 ms/1K`).
    pub fn m2_ultra() -> Self {
        Self {
            costs: [
                1.00, 1.00, 1.00, 1.00, 1.20, 1.20, 1.20, 1.20, 1.75, 1.75, 1.75, 1.75, 1.75,
                1.75, 1.75, 1.75,
            ],
            draft_overhead: 0.14,
            c0_base_ms: 20.5,
            qsa_slope_ms: 0.08,
        }
    }

    /// Hardware-calibrated preset for AMD Strix Halo (`gfx1151`), using
    /// Ciru-CROWN's piecewise verify model (`dflash_selector.loom`):
    /// - `M=1` (`w=0`): `c0_base = 22.52` ms
    /// - `M=2..=4` (`w=1..=3`): `22.52 + 1.96 * w` ms
    /// - `M=5..=8` (`w=4..=7`): `24.82 + 1.68 * w` ms
    /// - `M=9..=16` (`w=8..=15`): `31.31 + 1.11 * w` ms
    /// - QSA context penalty: `qsa_slope = 0.21` ms per 1K tokens (clamped at 16K).
    pub fn strix_halo() -> Self {
        const C0_BASE: f32 = 22.52;
        const I_LE4: f32 = 22.52;
        const S_LE4: f32 = 1.96;
        const I_LE8: f32 = 24.82;
        const S_LE8: f32 = 1.68;
        const I_M16: f32 = 31.31;
        const S_M16: f32 = 1.11;
        const QSA_SLOPE: f32 = 0.21;

        let mut costs = [1.0f32; 16];
        for (m_idx, slot) in costs.iter_mut().enumerate() {
            let w = m_idx as f32;
            let ms = if m_idx == 0 {
                C0_BASE
            } else if m_idx <= 3 {
                I_LE4 + S_LE4 * w
            } else if m_idx <= 7 {
                I_LE8 + S_LE8 * w
            } else {
                I_M16 + S_M16 * w
            };
            *slot = ms / C0_BASE;
        }
        Self {
            costs,
            draft_overhead: 0.15,
            c0_base_ms: C0_BASE,
            qsa_slope_ms: QSA_SLOPE,
        }
    }

    /// Resolve verify cost curve from `RLX_DFLASH_VERIFY_COSTS` / `RLX_DFLASH_DRAFT_COST`.
    pub fn from_env() -> Self {
        let mut model = match std::env::var("RLX_DFLASH_VERIFY_COSTS") {
            Ok(raw) => {
                let s = raw.trim().to_ascii_lowercase();
                if s == "strix_halo" || s == "strix" || s == "gfx1151" {
                    Self::strix_halo()
                } else if s == "m2_ultra" || s == "m2u" {
                    Self::m2_ultra()
                } else if s == "r9700" || s == "gfx1201" {
                    Self::r9700()
                } else {
                    let vals: Vec<f32> = raw
                        .split(',')
                        .filter_map(|p| p.trim().parse::<f32>().ok())
                        .collect();
                    if vals.len() == 16 {
                        let mut costs = [1.0f32; 16];
                        for (dst, src) in costs.iter_mut().zip(vals.iter()) {
                            *dst = src.max(0.01);
                        }
                        Self {
                            costs,
                            draft_overhead: 0.15,
                            c0_base_ms: 22.52,
                            qsa_slope_ms: 0.0,
                        }
                    } else if vals.len() >= 2 {
                        let step = 15.0 / (vals.len() - 1) as f32;
                        let anchors: Vec<(usize, f32)> = vals
                            .into_iter()
                            .enumerate()
                            .map(|(i, c)| ((1.0 + i as f32 * step).round() as usize, c))
                            .collect();
                        Self::from_anchors(&anchors, 0.15)
                    } else {
                        Self::r9700()
                    }
                }
            }
            Err(_) => {
                let is_strix = std::env::var("RLX_ROCM_ARCH")
                    .ok()
                    .is_some_and(|a| a.starts_with("gfx115"));
                if is_strix {
                    Self::strix_halo()
                } else if cfg!(target_os = "macos") {
                    Self::m2_ultra()
                } else {
                    Self::r9700()
                }
            }
        };
        if let Ok(d) = std::env::var("RLX_DFLASH_DRAFT_COST")
            && let Ok(v) = d.trim().parse::<f32>()
            && v >= 0.0
        {
            model.draft_overhead = v;
        }
        if let Ok(q) = std::env::var("RLX_DFLASH_QSA_COST_SLOPE")
            && let Ok(v) = q.trim().parse::<f32>()
            && v >= 0.0
        {
            model.qsa_slope_ms = v;
        }
        model
    }

    /// Total normalized step cost for verifying `w` draft tokens (`M = w + 1`)
    /// at zero context offset.
    #[inline]
    pub fn step_cost(&self, w: usize) -> f32 {
        self.step_cost_at_pos(w, 0)
    }

    /// Total normalized step cost for verifying `w` draft tokens (`M = w + 1`)
    /// at committed context length `past_seq` (adds Ciru-CROWN's `pos_k * qsa_slope_ms`
    /// clamped at `16,384` tokens).
    #[inline]
    pub fn step_cost_at_pos(&self, w: usize, past_seq: usize) -> f32 {
        let m = (w + 1).clamp(1, 16);
        let pos_k = (past_seq.min(16_384) as f32) * (1.0 / 1024.0);
        let qsa_norm = if self.c0_base_ms > 0.0 {
            (pos_k * self.qsa_slope_ms) / self.c0_base_ms
        } else {
            0.0
        };
        self.costs[m - 1] + qsa_norm + self.draft_overhead
    }
}

/// Logistic Dinkelbach verify-width selector parameters (Ciru v6.0).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DinkelbachConfig {
    pub w_slope: f32,
    pub b_0: f32,
    pub b_decay: f32,
    pub qsa_slope: f32,
    pub n_min: usize,
    pub max_w: usize,
    pub use_gumbel_max: bool,
}

impl Default for DinkelbachConfig {
    fn default() -> Self {
        Self::from_env()
    }
}

impl DinkelbachConfig {
    pub fn from_env() -> Self {
        let parse_f32 = |k: &str, def: f32| -> f32 {
            std::env::var(k)
                .ok()
                .and_then(|v| v.trim().parse::<f32>().ok())
                .unwrap_or(def)
        };
        let n_min = std::env::var("RLX_DFLASH_N_MIN")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(1);
        let max_w = std::env::var("RLX_DFLASH_MAX_W")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(15)
            .clamp(1, 15);
        let use_gumbel_max = std::env::var("RLX_DFLASH_GUMBEL_MAX")
            .ok()
            .map(|v| !matches!(v.trim(), "0" | "false" | "off"))
            .unwrap_or(true);
        Self {
            w_slope: parse_f32("RLX_DFLASH_DK_W_SLOPE", 0.68),
            b_0: parse_f32("RLX_DFLASH_DK_B0", -0.10),
            b_decay: parse_f32("RLX_DFLASH_DK_B_DECAY", -0.045),
            qsa_slope: parse_f32("RLX_DFLASH_DK_QSA_SLOPE", 0.16),
            n_min,
            max_w,
            use_gumbel_max,
        }
    }

    /// Logistic acceptance probability for draft offset `j_0based` (`0..15`) from
    /// the top-k candidate score row.
    pub fn step_accept_prob(&self, row: &[f32], j_0based: usize) -> f32 {
        let probs = softmax(row, 1.0);
        let p_top1 = probs
            .iter()
            .copied()
            .fold(0.0f32, f32::max)
            .clamp(1e-5, 1.0 - 1e-5);
        let qsa: f32 = probs.iter().map(|&p| p * p).sum();
        let logit_p = (p_top1 / (1.0 - p_top1)).ln();
        let z = self.w_slope * logit_p
            + self.b_0
            + self.b_decay * (j_0based as f32)
            + self.qsa_slope * qsa;
        1.0 / (1.0 + (-z).exp())
    }

    /// Pick `w in n_min..=avail_w` maximizing `(1 + sum_{j=1..w} P_acc(j)) / (c(w) + c_draft)`.
    pub fn optimal_width(&self, step_probs: &[f32], cost_model: &VerifyCostModel) -> usize {
        self.optimal_width_at_pos(step_probs, cost_model, 0)
    }

    /// [`Self::optimal_width`] incorporating `past_seq` into `VerifyCostModel::step_cost_at_pos`.
    pub fn optimal_width_at_pos(
        &self,
        step_probs: &[f32],
        cost_model: &VerifyCostModel,
        past_seq: usize,
    ) -> usize {
        let avail_w = step_probs.len().min(self.max_w);
        if avail_w < self.n_min.max(1) {
            return 0;
        }
        let min_w = self.n_min.max(1);
        let mut best_w = min_w;
        let mut best_ratio = f32::NEG_INFINITY;
        let mut cum_prod = 1.0f32;
        let mut expected_acc = 1.0f32;
        for (idx, &p) in step_probs.iter().take(avail_w).enumerate() {
            let w = idx + 1;
            cum_prod *= p.clamp(0.0, 1.0);
            expected_acc += cum_prod;
            if w >= min_w {
                let ratio = expected_acc / cost_model.step_cost_at_pos(w, past_seq);
                if ratio > best_ratio {
                    best_ratio = ratio;
                    best_w = w;
                }
            }
        }
        // Only emit if drafting beats running AR M=1 (`expected_acc / step_cost(w) > 1.0 / 1.0`).
        // Always keep at least `min_w` when `n_min > 0` so optimistic drafts still run.
        if best_ratio < 1.0 && self.n_min == 0 {
            0
        } else {
            best_w
        }
    }
}

/// TensorFold `ratePruneTree`-style adaptive verify width configuration.
///
/// Sweeps candidate prefix lengths `k in min_k..=avail_w` using temperature-calibrated
/// conditional probabilities (`tau = 1.5`) and per-step decay (`gamma = 0.95`), then
/// maps `M = k + 1` to pre-captured verify buckets (`M in {1, 2, 4, 8}`, or up to
/// `16` during `B=8->16` burst mode).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RatePruneConfig {
    pub gamma: f32,
    pub tau: f32,
    pub min_k: usize,
    pub mtp_add_ms: f32,
}

impl Default for RatePruneConfig {
    fn default() -> Self {
        Self::from_env()
    }
}

impl RatePruneConfig {
    pub fn from_env() -> Self {
        let parse_f32 = |k: &str, def: f32| -> f32 {
            std::env::var(k)
                .ok()
                .and_then(|v| v.trim().parse::<f32>().ok())
                .unwrap_or(def)
        };
        let min_k = std::env::var("RLX_DFLASH_RATE_MIN_K")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(0);
        Self {
            gamma: parse_f32("RLX_DFLASH_RATE_GAMMA", 0.95).clamp(0.0, 1.0),
            tau: parse_f32("RLX_DFLASH_RATE_TAU", 1.5).max(1e-3),
            min_k,
            mtp_add_ms: parse_f32("RLX_DFLASH_RATE_MTP_MS", 0.0).max(0.0),
        }
    }

    /// Optimal drafted token count `k` (`M = k + 1`) maximizing
    /// `(1 + sum_{i=0..k-1} q[i]) / cost(k + 1)` with `q[0] = p[0]` and
    /// `q[i] = q[i-1] * p[i] * gamma`.
    pub fn optimal_k(
        &self,
        cond_probs: &[f32],
        cost_model: &VerifyCostModel,
        past_seq: usize,
    ) -> usize {
        let n = cond_probs.len().min(15);
        let min_k = self.min_k.min(n);
        let mtp_norm = if cost_model.c0_base_ms > 0.0 {
            self.mtp_add_ms / cost_model.c0_base_ms
        } else {
            0.0
        };
        let mut best_k = min_k;
        let mut best_rate = if min_k == 0 {
            1.0 / (cost_model.step_cost_at_pos(0, past_seq) + mtp_norm)
        } else {
            f32::NEG_INFINITY
        };
        let mut q_prev = 1.0f32;
        let mut expected = 1.0f32;
        for (i, &p) in cond_probs.iter().take(n).enumerate() {
            let p_c = p.clamp(0.0, 1.0);
            let q_i = if i == 0 {
                p_c
            } else {
                q_prev * p_c * self.gamma
            };
            q_prev = q_i;
            expected += q_i;
            let k = i + 1;
            if k >= min_k {
                let cost = cost_model.step_cost_at_pos(k, past_seq) + mtp_norm;
                let rate = expected / cost;
                if rate > best_rate {
                    best_rate = rate;
                    best_k = k;
                }
            }
        }
        best_k
    }
}

/// Snap an unaligned verify row count `m_raw` (`1 + draft_len`) up to the
/// smallest fixed verify bucket in `{1, 2, 4, 8}` (or `{1, 2, 4, 8, 16}` when
/// `max_m > 8`).
#[inline]
pub fn verify_bucket_for_width(m_raw: usize, max_m: usize) -> usize {
    let cap = max_m.clamp(1, 16);
    let b = match m_raw {
        0 | 1 => 1,
        2 => 2,
        3 | 4 => 4,
        5..=8 => 8,
        _ => 16,
    };
    b.min(match cap {
        0 | 1 => 1,
        2 => 2,
        3 | 4 => 4,
        5..=8 => 8,
        _ => 16,
    })
}

/// Result of walking a lattice with [`walk_lattice_rate_prune`].
#[derive(Debug, Clone, Default)]
pub struct RatePruneDecision {
    pub blocks: Vec<DraftBlock>,
    pub verify_buckets: Vec<usize>,
}

/// Online per-request conditional acceptance calibrator over top1-top2 logit margins.
///
/// Maintains a 32-bin empirical acceptance histogram regularized toward a 2-parameter
/// logistic prior `sigmoid(prior_w0 + prior_w1 * margin)` via damped Newton steps.
/// Recording an `accepted` prefix of length `a` out of `draft_len` proposed tokens adds
/// `a` positive labels and (when `a < draft_len`) one negative label at index `a`,
/// preserving the conditional distribution `P(right_k | prefix_{0..k-1} right)`.
#[derive(Debug, Clone, PartialEq)]
pub struct OnlineAcceptCalibrator {
    accepted: [f64; Self::BINS],
    total: [f64; Self::BINS],
    margin_sum: [f64; Self::BINS],
    pub w0: f64,
    pub w1: f64,
    prior_w0: f64,
    prior_w1: f64,
    observations: f64,
}

impl Default for OnlineAcceptCalibrator {
    fn default() -> Self {
        Self::new(-0.5, 0.8)
    }
}

impl OnlineAcceptCalibrator {
    pub const BINS: usize = 32;
    pub const BIN_WIDTH: f64 = 0.5;
    pub const PRIOR_WEIGHT: f64 = 10.0;
    pub const WORDS: usize = 3 * Self::BINS + 3;

    pub fn new(prior_w0: f64, prior_w1: f64) -> Self {
        let p0 = if prior_w0.is_finite() { prior_w0 } else { -0.5 };
        let p1 = if prior_w1.is_finite() { prior_w1 } else { 0.8 };
        Self {
            accepted: [0.0; Self::BINS],
            total: [0.0; Self::BINS],
            margin_sum: [0.0; Self::BINS],
            w0: p0,
            w1: p1,
            prior_w0: p0,
            prior_w1: p1,
            observations: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.accepted.fill(0.0);
        self.total.fill(0.0);
        self.margin_sum.fill(0.0);
        self.w0 = self.prior_w0;
        self.w1 = self.prior_w1;
        self.observations = 0.0;
    }

    pub fn observations(&self) -> f64 {
        self.observations
    }

    #[inline]
    fn sigmoid(z: f64) -> f64 {
        if z >= 0.0 {
            1.0 / (1.0 + (-z).exp())
        } else {
            let ez = z.exp();
            ez / (1.0 + ez)
        }
    }

    #[inline]
    fn softplus(z: f64) -> f64 {
        if z > 0.0 {
            z + (-z).exp().ln_1p()
        } else {
            z.exp().ln_1p()
        }
    }

    #[inline]
    fn clamp_margin(margin: f32) -> f64 {
        if margin.is_finite() && margin > 0.0 {
            (margin as f64).min(32.0)
        } else {
            0.0
        }
    }

    /// Predicted conditional probability `P(accept | margin)`.
    pub fn predict_prob(&self, margin: f32) -> f32 {
        let x = Self::clamp_margin(margin);
        Self::sigmoid(self.w0 + self.w1 * x) as f32
    }

    fn push_sample(&mut self, margin: f32, ok: bool) {
        let m = Self::clamp_margin(margin);
        let b = ((m / Self::BIN_WIDTH) as usize).min(Self::BINS - 1);
        if ok {
            self.accepted[b] += 1.0;
        }
        self.total[b] += 1.0;
        self.margin_sum[b] += m;
        self.observations += 1.0;
    }

    /// Record one verified speculative round and re-fit `(w0, w1)`.
    pub fn observe_round(&mut self, margins: &[f32], accepted: usize) {
        if margins.is_empty() {
            return;
        }
        let n_ok = accepted.min(margins.len());
        for &m in &margins[..n_ok] {
            self.push_sample(m, true);
        }
        if accepted < margins.len() {
            self.push_sample(margins[accepted], false);
        }
        self.fit();
    }

    fn loss(&self, a: f64, b: f64) -> f64 {
        let pw = Self::PRIOR_WEIGHT / 5.0;
        let mut l = 0.0f64;
        for j in 0..5 {
            let x = 2.0 * (j as f64);
            let y_prior = Self::sigmoid(self.prior_w0 + self.prior_w1 * x);
            let z = a + b * x;
            l += pw * (Self::softplus(z) - y_prior * z);
        }
        for i in 0..Self::BINS {
            let t = self.total[i];
            if t > 0.0 {
                let x = self.margin_sum[i] / t;
                let z = a + b * x;
                l += t * Self::softplus(z) - self.accepted[i] * z;
            }
        }
        l
    }

    fn fit(&mut self) {
        let pw = Self::PRIOR_WEIGHT / 5.0;
        for _ in 0..4 {
            let (mut neg_g0, mut neg_g1) = (0.0f64, 0.0f64);
            let (mut h00, mut h01, mut h11) = (0.0f64, 0.0f64, 0.0f64);
            let mut accum = |x: f64, y_share: f64, w: f64| {
                let p = Self::sigmoid(self.w0 + self.w1 * x);
                let d = w * p * (1.0 - p);
                neg_g0 += w * (y_share - p);
                neg_g1 += w * (y_share - p) * x;
                h00 += d;
                h01 += d * x;
                h11 += d * x * x;
            };
            for j in 0..5 {
                let x = 2.0 * (j as f64);
                let y_prior = Self::sigmoid(self.prior_w0 + self.prior_w1 * x);
                accum(x, y_prior, pw);
            }
            for i in 0..Self::BINS {
                let t = self.total[i];
                if t > 0.0 {
                    accum(self.margin_sum[i] / t, self.accepted[i] / t, t);
                }
            }
            let det = h00 * h11 - h01 * h01;
            if !det.is_finite() || det <= 1e-12 {
                return;
            }
            let d0 = (h11 * neg_g0 - h01 * neg_g1) / det;
            let d1 = (h00 * neg_g1 - h01 * neg_g0) / det;
            if !d0.is_finite() || !d1.is_finite() {
                return;
            }
            let l0 = self.loss(self.w0, self.w1);
            let mut step = 1.0f64;
            while step > 1e-9 {
                let cand_loss = self.loss(self.w0 + step * d0, self.w1 + step * d1);
                if cand_loss.is_finite() && cand_loss <= l0 {
                    break;
                }
                step *= 0.5;
            }
            if step <= 1e-9 {
                return;
            }
            self.w0 += step * d0;
            self.w1 += step * d1;
        }
    }

    pub fn to_words(&self) -> Vec<f64> {
        let mut out = Vec::with_capacity(Self::WORDS);
        out.extend_from_slice(&self.accepted);
        out.extend_from_slice(&self.total);
        out.extend_from_slice(&self.margin_sum);
        out.push(self.w0);
        out.push(self.w1);
        out.push(self.observations);
        out
    }

    pub fn restore_words(&mut self, words: &[f64]) -> bool {
        if words.len() != Self::WORDS || words.iter().any(|w| !w.is_finite()) {
            return false;
        }
        self.accepted.copy_from_slice(&words[..Self::BINS]);
        self.total
            .copy_from_slice(&words[Self::BINS..2 * Self::BINS]);
        self.margin_sum
            .copy_from_slice(&words[2 * Self::BINS..3 * Self::BINS]);
        self.w0 = words[3 * Self::BINS];
        self.w1 = words[3 * Self::BINS + 1];
        self.observations = words[3 * Self::BINS + 2];
        true
    }
}

/// Top1-minus-top2 margin of one row of candidate scores, clamped to `>= 0.0`.
#[inline]
pub fn row_top2_margin(row: &[f32]) -> f32 {
    if row.len() < 2 {
        return 0.0;
    }
    let mut top1 = f32::NEG_INFINITY;
    let mut top2 = f32::NEG_INFINITY;
    for &s in row {
        if !s.is_finite() {
            continue;
        }
        if s >= top1 {
            top2 = top1;
            top1 = s;
        } else if s > top2 {
            top2 = s;
        }
    }
    if top1.is_finite() && top2.is_finite() {
        (top1 - top2).max(0.0)
    } else {
        0.0
    }
}

/// Walk the selector lattice and prune each block with [`RatePruneConfig`],
/// returning both the truncated [`DraftBlock`]s and the selected power-of-two
/// verify bucket `M in {1, 2, 4, 8}` (or `{1, 2, 4, 8, 16}` under burst).
pub fn walk_lattice_rate_prune(
    lattice: &SelectorLattice,
    mode: SelectorSampling,
    cfg: &RatePruneConfig,
    cost_model: &VerifyCostModel,
    past_seq: usize,
    max_verify_m: usize,
    rng: &mut Philox4x32,
) -> RatePruneDecision {
    walk_lattice_rate_prune_calibrated(
        lattice,
        mode,
        cfg,
        cost_model,
        past_seq,
        max_verify_m,
        None,
        rng,
    )
    .0
}

/// [`walk_lattice_rate_prune`] with optional [`OnlineAcceptCalibrator`] overriding
/// the static softmax probability curve and returning per-batch step margins for
/// post-verify feedback.
#[allow(clippy::too_many_arguments)]
pub fn walk_lattice_rate_prune_calibrated(
    lattice: &SelectorLattice,
    mode: SelectorSampling,
    cfg: &RatePruneConfig,
    cost_model: &VerifyCostModel,
    past_seq: usize,
    max_verify_m: usize,
    calibrator: Option<&OnlineAcceptCalibrator>,
    rng: &mut Philox4x32,
) -> (RatePruneDecision, Vec<Vec<f32>>) {
    let (bs, block, k) = (lattice.batch, lattice.block, lattice.top_k);
    assert_eq!(
        lattice.cand_ids.len(),
        bs * block * k,
        "cand_ids must be [batch, block, top_k]"
    );
    assert_eq!(
        lattice.scores.len(),
        bs * (block - 1) * k * k,
        "scores must be [batch, block - 1, top_k, top_k]"
    );
    let max_pos = block.min(max_verify_m.clamp(1, 16));
    let mut blocks = Vec::with_capacity(bs);
    let mut verify_buckets = Vec::with_capacity(bs);
    let mut batch_margins = Vec::with_capacity(bs);
    let mut cond_probs = Vec::with_capacity(max_pos.saturating_sub(1));

    for bi in 0..bs {
        let mut blk = DraftBlock::default();
        let mut step_margins = Vec::with_capacity(max_pos.saturating_sub(1));
        let mut predecessor = 0usize;
        cond_probs.clear();

        for pos in 1..max_pos {
            let row =
                &lattice.scores[((bi * (block - 1)) + (pos - 1)) * k * k + predecessor * k..][..k];
            let ids = &lattice.cand_ids[(bi * block + pos) * k..][..k];
            let margin = row_top2_margin(row);
            step_margins.push(margin);

            let picked = match mode {
                SelectorSampling::Greedy => argmax(row),
                SelectorSampling::Temperature(t) => {
                    let probs = softmax(row, t);
                    let choice = if t > 0.0 {
                        gumbel_max_sample(row, t, rng)
                    } else {
                        argmax(row)
                    };
                    blk.dists.push(CandidateDist {
                        ids: ids.to_vec(),
                        probs,
                    });
                    choice
                }
            };
            predecessor = picked;
            let p_step = match calibrator {
                Some(cal) => cal.predict_prob(margin),
                None => softmax(row, cfg.tau)[picked],
            };
            cond_probs.push(p_step);
            blk.tokens.push(ids[picked]);
        }

        let best_k = cfg.optimal_k(&cond_probs, cost_model, past_seq);
        blk.tokens.truncate(best_k);
        step_margins.truncate(best_k);
        if !blk.dists.is_empty() {
            blk.dists.truncate(best_k);
        }
        verify_buckets.push(verify_bucket_for_width(best_k + 1, max_verify_m));
        blocks.push(blk);
        batch_margins.push(step_margins);
    }

    (
        RatePruneDecision {
            blocks,
            verify_buckets,
        },
        batch_margins,
    )
}

/// Walk the 16-slot selector lattice using Logistic Dinkelbach verify-width
/// selection and optional coupled `Philox4x32` Gumbel-Max sampling.
pub fn walk_lattice_dinkelbach(
    lattice: &SelectorLattice,
    mode: SelectorSampling,
    dk: &DinkelbachConfig,
    cost_model: &VerifyCostModel,
    rng: &mut Philox4x32,
) -> Vec<DraftBlock> {
    walk_lattice_dinkelbach_at_pos(lattice, mode, dk, cost_model, 0, rng)
}

/// [`walk_lattice_dinkelbach`] incorporating `past_seq` into `VerifyCostModel::step_cost_at_pos`.
pub fn walk_lattice_dinkelbach_at_pos(
    lattice: &SelectorLattice,
    mode: SelectorSampling,
    dk: &DinkelbachConfig,
    cost_model: &VerifyCostModel,
    past_seq: usize,
    rng: &mut Philox4x32,
) -> Vec<DraftBlock> {
    let (bs, block, k) = (lattice.batch, lattice.block, lattice.top_k);
    assert_eq!(
        lattice.cand_ids.len(),
        bs * block * k,
        "cand_ids must be [batch, block, top_k]"
    );
    assert_eq!(
        lattice.scores.len(),
        bs * (block - 1) * k * k,
        "scores must be [batch, block - 1, top_k, top_k]"
    );

    let max_pos = block.min(dk.max_w + 1);
    let mut out = Vec::with_capacity(bs);
    let mut step_probs = Vec::with_capacity(max_pos.saturating_sub(1));
    for bi in 0..bs {
        let mut blk = DraftBlock::default();
        let mut predecessor = 0usize;
        step_probs.clear();

        for pos in 1..max_pos {
            let row =
                &lattice.scores[((bi * (block - 1)) + (pos - 1)) * k * k + predecessor * k..][..k];
            let ids = &lattice.cand_ids[(bi * block + pos) * k..][..k];
            step_probs.push(dk.step_accept_prob(row, pos - 1));

            match mode {
                SelectorSampling::Greedy => {
                    predecessor = argmax(row);
                }
                SelectorSampling::Temperature(t) => {
                    let probs = softmax(row, t);
                    predecessor = if dk.use_gumbel_max && t > 0.0 {
                        gumbel_max_sample(row, t, rng)
                    } else {
                        sample(&probs, rng)
                    };
                    blk.dists.push(CandidateDist {
                        ids: ids.to_vec(),
                        probs,
                    });
                }
            }
            blk.tokens.push(ids[predecessor]);
        }

        let opt_w = dk.optimal_width_at_pos(&step_probs, cost_model, past_seq);
        blk.tokens.truncate(opt_w);
        if !blk.dists.is_empty() {
            blk.dists.truncate(opt_w);
        }
        out.push(blk);
    }
    out
}

fn gumbel_max_sample(scores: &[f32], t: f32, rng: &mut Philox4x32) -> usize {
    let mut best_i = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &s) in scores.iter().enumerate() {
        let u = rng.next_f32().clamp(1e-7, 1.0 - 1e-7);
        let g = -(-u.ln()).ln();
        let v = s / t + g;
        if v > best_val {
            best_val = v;
            best_i = i;
        }
    }
    best_i
}

fn argmax(xs: &[f32]) -> usize {
    rlx_runtime::search::argmax(xs)
}

/// `softmax(x / t)`, max-shifted. A non-positive temperature would divide by
/// zero, so it degenerates to a one-hot on the argmax — the greedy answer.
fn softmax(xs: &[f32], t: f32) -> Vec<f32> {
    if t <= 0.0 {
        let mut p = vec![0f32; xs.len()];
        p[argmax(xs)] = 1.0;
        return p;
    }
    let max = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut p: Vec<f32> = xs.iter().map(|v| ((v - max) / t).exp()).collect();
    let sum: f32 = p.iter().sum();
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for v in p.iter_mut() {
            *v *= inv;
        }
    }
    p
}

fn sample(probs: &[f32], rng: &mut Philox4x32) -> usize {
    let r = rng.next_f32();
    let mut acc = 0f32;
    for (i, p) in probs.iter().enumerate() {
        acc += *p;
        if r <= acc {
            return i;
        }
    }
    probs.len() - 1
}

#[cfg(test)]
mod tests {
    use super::*;
    use rlx_runtime::{Device, Session};

    const V: usize = 8;

    fn cfg() -> Dflash2Config {
        Dflash2Config {
            conv_kernel_size: 2,
            conv_group_size: 2,
            selector_rank: 3,
            selector_top_k: 2,
        }
    }

    fn deterministic(n: usize, seed: u64) -> Vec<f32> {
        let mut st = seed;
        (0..n)
            .map(|_| {
                st = st.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                (((st >> 33) as f64 / (1u64 << 30) as f64) - 1.0) as f32 * 0.5
            })
            .collect()
    }

    /// `S_t(a,b) = U_t(b) + ⟨A[a] ⊙ H(h_t), B[b]⟩`, written straight from the
    /// paper rather than from the emitter.
    #[allow(clippy::too_many_arguments)]
    fn oracle(
        logits: &[f32],
        embd: &[f32],
        anchor: &[f32],
        a_cb: &[f32],
        b_cb: &[f32],
        h_w: &[f32],
        b: usize,
        s: usize,
        h: usize,
        c: &Dflash2Config,
    ) -> (Vec<u32>, Vec<f32>) {
        let (k, rank) = (c.selector_top_k, c.selector_rank);
        let mut cand = vec![0u32; b * s * k];
        for bi in 0..b {
            for p in 0..s {
                let row = &logits[(bi * s + p) * V..][..V];
                let mut order: Vec<usize> = (0..V).collect();
                // Ties break towards the smaller index, matching Op::TopK.
                order.sort_by(|x, y| row[*y].partial_cmp(&row[*x]).unwrap().then(x.cmp(y)));
                for j in 0..k {
                    cand[(bi * s + p) * k + j] = order[j] as u32;
                }
            }
        }

        let mut scores = vec![0f32; b * (s - 1) * k * k];
        for bi in 0..b {
            for p in 1..s {
                // H(h_t) = embd[p] @ h_w
                let mut hg = vec![0f32; rank];
                for r in 0..rank {
                    for j in 0..h {
                        hg[r] += embd[(bi * s + p) * h + j] * h_w[j * rank + r];
                    }
                }
                let preds: Vec<u32> = if p == 1 {
                    vec![anchor[bi] as u32]
                } else {
                    cand[(bi * s + p - 1) * k..][..k].to_vec()
                };
                for a in 0..k {
                    // Position 1's single anchor row is repeated across a.
                    let pid = preds[if p == 1 { 0 } else { a }] as usize;
                    for bb in 0..k {
                        let sid = cand[(bi * s + p) * k + bb] as usize;
                        let mut dot = 0f32;
                        for r in 0..rank {
                            dot += a_cb[pid * rank + r] * hg[r] * b_cb[sid * rank + r];
                        }
                        let unary = logits[(bi * s + p) * V + sid];
                        scores[((bi * (s - 1)) + (p - 1)) * k * k + a * k + bb] = dot + unary;
                    }
                }
            }
        }
        (cand, scores)
    }

    #[test]
    fn lattice_matches_oracle() {
        let c = cfg();
        let (b, s, h) = (2usize, 4usize, 4usize);
        let (k, rank) = (c.selector_top_k, c.selector_rank);

        let logits = deterministic(b * s * V, 0x243f_6a88_85a3_08d3);
        let embd = deterministic(b * s * h, 0x1319_8a2e_0370_7344);
        let a_cb = deterministic(V * rank, 0xa409_3822_299f_31d0);
        let b_cb = deterministic(V * rank, 0x082e_fa98_ec4e_6c89);
        let h_w = deterministic(h * rank, 0x4528_21e6_38d0_1377);
        let anchor: Vec<f32> = (0..b).map(|i| (i * 3 + 1) as f32).collect();

        let mut g = Graph::new("selector_test");
        let li = g.input("logits", Shape::new(&[b, s, V], DType::F32));
        let ei = g.input("embd", Shape::new(&[b, s, h], DType::F32));
        let ai = g.input("anchor", Shape::new(&[b, 1], DType::F32));
        let ap = g.param("A", Shape::new(&[V, rank], DType::F32));
        let bp = g.param("B", Shape::new(&[V, rank], DType::F32));
        let hp = g.param("H", Shape::new(&[h, rank], DType::F32));
        let hgate = g.mm(ei, hp);
        let (cand, scores) = emit_selector_lattice(&mut g, li, hgate, ai, ap, bp, &c);
        g.set_outputs(vec![cand, scores]);

        let mut compiled = Session::new(Device::Cpu).compile(g);
        compiled.set_param("A", &a_cb);
        compiled.set_param("B", &b_cb);
        compiled.set_param("H", &h_w);
        let out = compiled.run(&[
            ("logits", logits.as_slice()),
            ("embd", embd.as_slice()),
            ("anchor", anchor.as_slice()),
        ]);

        let (want_cand, want_scores) =
            oracle(&logits, &embd, &anchor, &a_cb, &b_cb, &h_w, b, s, h, &c);

        assert_eq!(out[0].len(), b * s * k);
        for (i, (got, exp)) in out[0].iter().zip(&want_cand).enumerate() {
            assert_eq!(*got as u32, *exp, "candidate {i}");
        }
        assert_eq!(out[1].len(), b * (s - 1) * k * k);
        for (i, (got, exp)) in out[1].iter().zip(&want_scores).enumerate() {
            assert!(
                (got - exp).abs() < 1e-4,
                "score {i}: graph {got} vs oracle {exp}"
            );
        }
    }

    /// The chain must follow the predecessor it actually chose. A walk that
    /// re-read row 0 every step would pick `[1, 1]` here instead of `[1, 3]`.
    #[test]
    fn walk_conditions_on_the_chosen_predecessor() {
        // block = 3 (anchor + 2 draft slots), k = 2.
        let lattice = SelectorLattice {
            batch: 1,
            block: 3,
            top_k: 2,
            cand_ids: vec![
                0, 0, // anchor slot, unused
                1, 2, // pos 1 slate
                3, 4, // pos 2 slate
            ],
            scores: vec![
                // pos 1: predecessor rows identical (anchor), successor 0 wins
                9.0, 1.0, 9.0, 1.0, //
                // pos 2: row 0 prefers successor 0 (id 3), row 1 prefers 1 (id 4)
                5.0, 0.0, 0.0, 5.0,
            ],
        };
        let mut rng = Philox4x32::new(1);
        let got = walk_lattice(&lattice, SelectorSampling::Greedy, 0, &mut rng);
        assert_eq!(got[0].tokens, vec![1, 3]);
        assert!(got[0].dists.is_empty(), "greedy records no distributions");
    }

    /// Sampling must record the slate it sampled from, or the verifier cannot
    /// run maximal coupling and the draft stops being distribution-exact.
    #[test]
    fn temperature_walk_records_slate_distributions() {
        let lattice = SelectorLattice {
            batch: 1,
            block: 3,
            top_k: 2,
            cand_ids: vec![0, 0, 1, 2, 3, 4],
            // Equal scores → uniform over the slate at every step.
            scores: vec![0.0; 2 * 2 * 2],
        };
        let mut rng = Philox4x32::new(7);
        let got = walk_lattice(&lattice, SelectorSampling::Temperature(1.0), 0, &mut rng);
        assert_eq!(got[0].tokens.len(), 2);
        assert_eq!(got[0].dists.len(), 2);
        assert_eq!(got[0].dists[0].ids, vec![1, 2]);
        for p in &got[0].dists[0].probs {
            assert!((p - 0.5).abs() < 1e-6, "uniform slate expected, got {p}");
        }
        // Every emitted token must come from its own position's slate.
        assert!(got[0].dists[1].ids.contains(&got[0].tokens[1]));
    }

    #[test]
    fn n_min_drops_a_draft_too_short_to_pay_for_itself() {
        let lattice = SelectorLattice {
            batch: 1,
            block: 3,
            top_k: 2,
            cand_ids: vec![0, 0, 1, 2, 3, 4],
            scores: vec![0.0; 2 * 2 * 2],
        };
        let mut rng = Philox4x32::new(1);
        let got = walk_lattice(&lattice, SelectorSampling::Greedy, 5, &mut rng);
        assert!(got[0].tokens.is_empty());
    }

    #[test]
    fn greedy_min_conf_stops_low_confidence_suffix_after_pos1() {
        let lattice = SelectorLattice {
            batch: 1,
            block: 4,
            top_k: 4,
            cand_ids: vec![
                0, 0, 0, 0, // anchor
                10, 11, 12, 13, // pos 1 (always kept even if flat)
                20, 21, 22, 23, // pos 2 (uniform -> conf 0.25)
                30, 31, 32, 33, // pos 3
            ],
            scores: vec![0.0; 3 * 4 * 4],
        };
        let mut rng = Philox4x32::new(1);
        // conf at pos 2 is 0.25 >= 0.20, so let's make threshold 0.30 to stop before pos 2.
        let got = walk_lattice_with_min_conf(&lattice, SelectorSampling::Greedy, 1, 0.30, &mut rng);
        assert_eq!(got[0].tokens, vec![10]);
        let got_keep =
            walk_lattice_with_min_conf(&lattice, SelectorSampling::Greedy, 1, 0.20, &mut rng);
        assert_eq!(got_keep[0].tokens, vec![10, 20, 30]);
    }

    #[test]
    fn dinkelbach_narrows_width_when_confidence_decays_and_widens_when_sharp() {
        // Sharp high-confidence 16-slot lattice -> keeps wide draft (up to 15).
        let k = 4usize;
        let block = 16usize;
        let mut sharp_scores = vec![-10.0f32; (block - 1) * k * k];
        for pos in 0..(block - 1) {
            for a in 0..k {
                sharp_scores[pos * k * k + a * k] = 12.0;
            }
        }
        let mut cands = vec![0u32; block * k];
        for p in 1..block {
            for c in 0..k {
                cands[p * k + c] = (p * 10 + c) as u32;
            }
        }
        let sharp = SelectorLattice {
            batch: 1,
            block,
            top_k: k,
            cand_ids: cands.clone(),
            scores: sharp_scores,
        };
        let dk = DinkelbachConfig {
            n_min: 1,
            max_w: 15,
            ..DinkelbachConfig::default()
        };
        let r9700 = VerifyCostModel::r9700();
        let mut rng = Philox4x32::new(42);
        let got_sharp =
            walk_lattice_dinkelbach(&sharp, SelectorSampling::Greedy, &dk, &r9700, &mut rng);
        assert!(
            got_sharp[0].tokens.len() >= 10,
            "sharp lattice should draft wide, got {}",
            got_sharp[0].tokens.len()
        );

        // First 3 tokens sharp, remaining 12 uniform (low confidence) -> truncates near 3..4.
        let mut mixed_scores = vec![0.0f32; (block - 1) * k * k];
        for pos in 0..3 {
            for a in 0..k {
                for b in 0..k {
                    mixed_scores[pos * k * k + a * k + b] = if b == 0 { 12.0 } else { -10.0 };
                }
            }
        }
        let mixed = SelectorLattice {
            batch: 1,
            block,
            top_k: k,
            cand_ids: cands,
            scores: mixed_scores,
        };
        let got_mixed =
            walk_lattice_dinkelbach(&mixed, SelectorSampling::Greedy, &dk, &r9700, &mut rng);
        assert!(
            (2..=5).contains(&got_mixed[0].tokens.len()),
            "mixed lattice should cut tail at 2..=5, got {}",
            got_mixed[0].tokens.len()
        );
    }

    #[test]
    fn strix_halo_cost_curve_is_cheaper_than_r9700_at_m16() {
        let r97 = VerifyCostModel::r9700();
        let stx = VerifyCostModel::strix_halo();
        assert!((r97.costs[0] - 1.0).abs() < 1e-6);
        assert!((r97.costs[15] - 2.55).abs() < 1e-6);
        let expected_m4 = (22.52 + 1.96 * 3.0) / 22.52;
        let expected_m8 = (24.82 + 1.68 * 7.0) / 22.52;
        let expected_m16 = (31.31 + 1.11 * 15.0) / 22.52;
        assert!((stx.costs[3] - expected_m4).abs() < 1e-5);
        assert!((stx.costs[7] - expected_m8).abs() < 1e-5);
        assert!((stx.costs[15] - expected_m16).abs() < 1e-5);
        assert!(stx.step_cost(15) < r97.step_cost(15));
        assert!(stx.step_cost_at_pos(7, 8192) > stx.step_cost_at_pos(7, 0));
    }

    #[test]
    fn rate_prune_adapts_verify_buckets_for_high_and_low_confidence() {
        let block = 8usize;
        let k = 4usize;
        let cands: Vec<u32> = (0..block * k).map(|i| (i + 10) as u32).collect();
        let mut sharp_scores = vec![-12.0f32; (block - 1) * k * k];
        let mut flat_scores = vec![0.0f32; (block - 1) * k * k];
        for pos in 0..(block - 1) {
            for a in 0..k {
                sharp_scores[pos * k * k + a * k] = 12.0;
                flat_scores[pos * k * k + a * k] = 0.05;
            }
        }
        let sharp = SelectorLattice {
            batch: 1,
            block,
            top_k: k,
            cand_ids: cands.clone(),
            scores: sharp_scores,
        };
        let flat = SelectorLattice {
            batch: 1,
            block,
            top_k: k,
            cand_ids: cands,
            scores: flat_scores,
        };
        let cfg = RatePruneConfig::default();
        let stx = VerifyCostModel::strix_halo();
        let mut rng = Philox4x32::new(7);

        let high = walk_lattice_rate_prune(
            &sharp,
            SelectorSampling::Greedy,
            &cfg,
            &stx,
            1024,
            8,
            &mut rng,
        );
        assert_eq!(high.verify_buckets[0], 8);
        assert_eq!(high.blocks[0].tokens.len(), 7);

        let low = walk_lattice_rate_prune(
            &flat,
            SelectorSampling::Greedy,
            &cfg,
            &stx,
            1024,
            8,
            &mut rng,
        );
        assert!(
            matches!(low.verify_buckets[0], 1 | 2 | 4),
            "low-confidence prose should prune to M<=4, got {}",
            low.verify_buckets[0]
        );
        assert!(low.blocks[0].tokens.len() <= 3);
    }

    #[test]
    fn online_calibrator_adapts_up_and_down_safely() {
        let mut cal = OnlineAcceptCalibrator::default();
        let p_cold = cal.predict_prob(1.0);
        assert!((p_cold - 0.5744425).abs() < 1e-4);

        // High acceptance rounds push predictions upward.
        let high_margins = [1.0f32, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        for _ in 0..8 {
            cal.observe_round(&high_margins, 7);
        }
        assert!(cal.predict_prob(1.0) > p_cold + 0.15);

        // Low acceptance rounds push predictions back down.
        let mut cal_low = OnlineAcceptCalibrator::default();
        let med_margins = [2.0f32, 2.0, 2.0, 2.0];
        for _ in 0..10 {
            cal_low.observe_round(&med_margins, 0);
        }
        assert!(cal_low.predict_prob(2.0) < 0.65);

        // Adversarial NaN / negative margins remain finite and bounded.
        cal_low.observe_round(&[f32::NAN, -5.0, f32::INFINITY], 2);
        let p_nan = cal_low.predict_prob(f32::NAN);
        assert!(p_nan.is_finite() && (0.0..=1.0).contains(&p_nan));

        // Serialization round-trip & invalid length rejection.
        let words = cal.to_words();
        assert_eq!(words.len(), OnlineAcceptCalibrator::WORDS);
        let mut restored = OnlineAcceptCalibrator::default();
        assert!(restored.restore_words(&words));
        assert_eq!(restored, cal);
        assert!(!restored.restore_words(&words[..10]));
    }

    #[test]
    fn calibrated_rate_prune_adapts_verify_width_without_changing_tokens() {
        let block = 8usize;
        let k = 4usize;
        let cands: Vec<u32> = (0..block * k).map(|i| (i + 100) as u32).collect();
        // Moderate top1-top2 margin (~1.2) across all positions.
        let mut scores = vec![0.0f32; (block - 1) * k * k];
        for pos in 0..(block - 1) {
            for a in 0..k {
                scores[pos * k * k + a * k] = 1.2;
            }
        }
        let lattice = SelectorLattice {
            batch: 1,
            block,
            top_k: k,
            cand_ids: cands,
            scores,
        };
        let cfg = RatePruneConfig::default();
        let stx = VerifyCostModel::strix_halo();
        let mut rng = Philox4x32::new(11);

        let mut cal_hi = OnlineAcceptCalibrator::default();
        for _ in 0..12 {
            cal_hi.observe_round(&[1.2; 7], 7);
        }
        let mut cal_lo = OnlineAcceptCalibrator::default();
        for _ in 0..12 {
            cal_lo.observe_round(&[1.2; 7], 0);
        }

        let (dec_hi, margins_hi) = walk_lattice_rate_prune_calibrated(
            &lattice,
            SelectorSampling::Greedy,
            &cfg,
            &stx,
            512,
            8,
            Some(&cal_hi),
            &mut rng,
        );
        let (dec_lo, _) = walk_lattice_rate_prune_calibrated(
            &lattice,
            SelectorSampling::Greedy,
            &cfg,
            &stx,
            512,
            8,
            Some(&cal_lo),
            &mut rng,
        );
        assert!(dec_hi.blocks[0].tokens.len() > dec_lo.blocks[0].tokens.len());
        assert_eq!(margins_hi[0].len(), dec_hi.blocks[0].tokens.len());
        // Greedy prefix tokens stay identical at overlapping positions.
        assert_eq!(
            &dec_hi.blocks[0].tokens[..dec_lo.blocks[0].tokens.len()],
            dec_lo.blocks[0].tokens.as_slice()
        );
    }

    #[test]
    fn m2_ultra_bucket_flat_selects_full_slim_or_base_buckets() {
        let cfg = RatePruneConfig::default();
        let m2u = VerifyCostModel::m2_ultra();
        let uncertain = [0.60, 0.50, 0.40, 0.30, 0.25, 0.20, 0.15];
        assert_eq!(cfg.optimal_k(&uncertain, &m2u, 512), 3);

        let confident = [0.95; 7];
        assert_eq!(cfg.optimal_k(&confident, &m2u, 512), 7);
    }
}
