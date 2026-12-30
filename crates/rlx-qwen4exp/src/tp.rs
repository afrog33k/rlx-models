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

//! Asymmetric Expert Tensor Parallelism (Expert-TP) for Qwen4-35B-A3B (`rlx-qwen4exp`).
//!
//! Because routed experts make up ~89% of Qwen4-35B-A3B's weight budget
//! (`17.45 GiB` packed across 256 experts x 40 layers vs `~2.1 GiB` for norms,
//! embeddings, routers, shared experts, GDN, and QSA), sharding routed expert
//! banks `[lo..hi)` by rank across heterogeneous nodes (e.g., `zeus` M2 Ultra +
//! `terminus` M4 Max proportional to `TpGroup` shares) leaves the small backbone
//! replicated and reduces collective traffic to a single `tp_all_reduce` per
//! MoE block on `[rows, hidden]`.

use anyhow::{Result, bail, ensure};
use rlx_flow::{GgufPackedBank, GgufPackedLinear, WeightSource};
use rlx_ir::DType;
use std::cell::RefCell;

pub use rlx_collectives::tp::{HirTpExt, TpGroup, run_local_ranks};

thread_local! {
    static CURRENT: RefCell<TpGroup> = RefCell::new(TpGroup::single());
}

/// Active tensor-parallel group on this thread ([`TpGroup::single`] outside a
/// [`TpScope`]).
pub fn current() -> TpGroup {
    CURRENT.with(|c| c.borrow().clone())
}

/// Binds `tp` for the lifetime of this guard, restoring the previous group on
/// drop (including unwinds).
pub struct TpScope {
    prev: Option<TpGroup>,
}

impl TpScope {
    /// Enter a tensor-parallel scope for `tp` on the current thread.
    pub fn enter(tp: &TpGroup) -> Self {
        let prev = CURRENT.with(|c| c.replace(tp.clone()));
        Self { prev: Some(prev) }
    }
}

impl Drop for TpScope {
    fn drop(&mut self) {
        if let Some(prev) = self.prev.take() {
            CURRENT.with(|c| {
                *c.borrow_mut() = prev;
            });
        }
    }
}

/// Expert index range `[lo, hi)` owned by `tp.rank()` out of `num_experts`.
pub fn expert_range(num_experts: usize, tp: &TpGroup) -> Result<(usize, usize)> {
    if tp.world() <= 1 {
        return Ok((0, num_experts));
    }
    let ranges = tp.split(num_experts)?;
    let r = ranges
        .get(tp.rank() as usize)
        .ok_or_else(|| anyhow::anyhow!("qwen4exp tp: rank {} out of range", tp.rank()))?;
    ensure!(
        r.end > r.start,
        "qwen4exp tp: rank {} received empty expert slice [{}, {}) out of {num_experts}",
        tp.rank(),
        r.start,
        r.end
    );
    Ok((r.start, r.end))
}

/// Whether `key` names one of the three routed MoE expert banks (`gate`, `up`,
/// `down`) that are sharded across ranks when `tp.world() > 1`.
pub fn is_routed_expert_bank_key(key: &str) -> bool {
    key.ends_with(".ffn_gate_exps.weight")
        || key.ends_with(".ffn_up_exps.weight")
        || key.ends_with(".ffn_down_exps.weight")
}

/// [`WeightSource`] adapter that slices routed expert banks `[E, out, in]` to
/// `[lo..hi)` on rank `tp.rank()`, forwarding all replicated tensors unchanged.
pub struct ShardedExpertWeightSource<'a> {
    inner: &'a mut dyn WeightSource,
    tp: TpGroup,
}

impl<'a> ShardedExpertWeightSource<'a> {
    /// Wrap `inner` to serve only `tp`'s routed expert slice.
    pub fn new(inner: &'a mut dyn WeightSource, tp: TpGroup) -> Self {
        Self { inner, tp }
    }

    fn should_shard(&self, key: &str) -> bool {
        self.tp.world() > 1 && is_routed_expert_bank_key(key)
    }
}

impl WeightSource for ShardedExpertWeightSource<'_> {
    fn take(&mut self, key: &str, transpose: bool) -> Result<(Vec<f32>, Vec<usize>)> {
        let (data, shape) = self.inner.take(key, transpose)?;
        if !self.should_shard(key) {
            return Ok((data, shape));
        }
        if transpose {
            bail!("qwen4exp tp: cannot transpose 3D routed expert bank {key}");
        }
        if shape.len() != 3 {
            bail!("qwen4exp tp: expected 3D bank [E, out, in] for {key}, got {shape:?}");
        }
        let num_experts = shape[0];
        let (lo, hi) = expert_range(num_experts, &self.tp)?;
        let local_e = hi - lo;
        let stride = shape[1] * shape[2];
        ensure!(
            data.len() == num_experts * stride,
            "qwen4exp tp: bank {key} len {} != shape product {}",
            data.len(),
            num_experts * stride
        );
        let sliced = data[lo * stride..hi * stride].to_vec();
        Ok((sliced, vec![local_e, shape[1], shape[2]]))
    }

    fn has(&self, key: &str) -> bool {
        self.inner.has(key)
    }

    fn take_packed(&mut self, key: &str) -> Result<Option<GgufPackedLinear>> {
        self.inner.take_packed(key)
    }

    fn has_packed(&self, key: &str) -> bool {
        self.inner.has_packed(key)
    }

    fn take_packed_bank(&mut self, key: &str) -> Result<Option<GgufPackedBank>> {
        let Some(mut bank) = self.inner.take_packed_bank(key)? else {
            return Ok(None);
        };
        if !self.should_shard(key) {
            return Ok(Some(bank));
        }
        ensure!(
            bank.num_experts > 0 && bank.w_q.len() % bank.num_experts == 0,
            "qwen4exp tp: packed bank {key} len {} not divisible by {} experts",
            bank.w_q.len(),
            bank.num_experts
        );
        let (lo, hi) = expert_range(bank.num_experts, &self.tp)?;
        let local_e = hi - lo;
        let slab_bytes = bank.w_q.len() / bank.num_experts;
        bank.w_q = bank.w_q[lo * slab_bytes..hi * slab_bytes].to_vec();
        bank.num_experts = local_e;
        Ok(Some(bank))
    }

    fn keys(&self) -> Vec<String> {
        self.inner.keys()
    }

    fn stored_dtype(&self, key: &str) -> Option<DType> {
        self.inner.stored_dtype(key)
    }

    fn take_half(&mut self, key: &str, transpose: bool) -> Result<Option<(Vec<u8>, Vec<usize>)>> {
        if !self.should_shard(key) {
            return self.inner.take_half(key, transpose);
        }
        // Routed banks stay in take_packed_bank or f32 take().
        let _ = transpose;
        Ok(None)
    }
}
