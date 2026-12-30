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

//! DFlash2 speculative decoding for `Qwen4Exp` (`RadixArk/Qwen4-35B-A3B-Dflash2`).
//!
//! Pairs [`rlx_dflash::runner::DflashDrafter`] with two compiled target graphs
//! sharing one parameter-sharing scope:
//! - optional chunked `prefill` graph (`last_row_logits: true`, `tap_layers`)
//! - `verify` graph (`chunk = block_size = 8`, `verify_resident: true`,
//!   `tap_layers`) with GPU-resident KV caches, GDN conv/scan, and PLE conv
//!   handles committed/rolled back in-place via [`CompiledGraph::copy_output_to_handle`].

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use rlx_core::flow_util::compile_built;
use rlx_dflash::config::DflashConfig;
use rlx_dflash::runner::{
    DflashDrafterState, DflashTarget, DrafterOptions, HfDflashLoader, TargetStep,
};
pub use rlx_dflash::runner::DflashDrafter;
use rlx_dflash::speculate::{SpecStats, accepted_prefix};
use rlx_runtime::lm::{
    SESSION_SNAPSHOT_Q8_BLOCK, SessionExtraState, SessionSnapshot, SessionWireView,
    SnapshotWireFormat, WirePayloadSource, WireTensorSlice, decode_wire_floats_into_slice,
};
use rlx_runtime::model::json_schema::{JsonSchema, SchemaPrefix};
use rlx_runtime::spec_decode::SparseDist;
use rlx_runtime::{CompiledGraph, search::argmax_u32};

/// Incremental JSON schema constraint driver for [`Qwen4DflashRunner`].
pub struct DflashSchemaConstraint<'a> {
    pub prefix: SchemaPrefix,
    pub stop_ids: Vec<u32>,
    pub detok: &'a mut dyn FnMut(u32) -> Result<String>,
}

impl<'a> DflashSchemaConstraint<'a> {
    pub fn new(
        schema: &JsonSchema,
        stop_ids: Vec<u32>,
        detok: &'a mut dyn FnMut(u32) -> Result<String>,
    ) -> Self {
        Self {
            prefix: schema.prefix(),
            stop_ids,
            detok,
        }
    }

    pub fn is_stop(&self, id: u32) -> bool {
        self.stop_ids.contains(&id)
    }

    /// Select the highest-scoring token allowed by `self.prefix` (or a stop
    /// token once complete) and advance `self.prefix` with its piece.
    pub fn select_and_advance(&mut self, logits: &[f32]) -> Result<u32> {
        let best = argmax_u32(logits);
        if self.prefix.complete() {
            if self.is_stop(best) {
                return Ok(best);
            }
            let best_stop = self
                .stop_ids
                .iter()
                .copied()
                .filter(|&id| (id as usize) < logits.len() && logits[id as usize].is_finite())
                .max_by(|&a, &b| logits[a as usize].total_cmp(&logits[b as usize]));
            if let Some(id) = best_stop {
                return Ok(id);
            }
        } else {
            let best_piece = (self.detok)(best)?;
            if !best_piece.is_empty() {
                let mut probe = self.prefix.clone();
                if probe.feed_str(&best_piece) {
                    self.prefix = probe;
                    return Ok(best);
                }
            }
        }

        let mut ranked: Vec<u32> = (0..logits.len() as u32)
            .filter(|&id| logits[id as usize].is_finite())
            .collect();
        if ranked.is_empty() {
            return Ok(best);
        }
        let cmp_desc = |&a: &u32, &b: &u32| logits[b as usize].total_cmp(&logits[a as usize]);
        let top_k = 64.min(ranked.len());
        let (head, pivot, tail) = ranked.select_nth_unstable_by(top_k - 1, cmp_desc);
        head.sort_unstable_by(cmp_desc);
        for &id in head.iter() {
            if let Some(chosen) = self.try_candidate(id)? {
                return Ok(chosen);
            }
        }
        if let Some(chosen) = self.try_candidate(*pivot)? {
            return Ok(chosen);
        }
        tail.sort_unstable_by(cmp_desc);
        for &id in tail.iter() {
            if let Some(chosen) = self.try_candidate(id)? {
                return Ok(chosen);
            }
        }
        Ok(self.stop_ids.first().copied().unwrap_or(best))
    }

    fn try_candidate(&mut self, id: u32) -> Result<Option<u32>> {
        if self.prefix.complete() {
            return Ok(self.is_stop(id).then_some(id));
        }
        let piece = (self.detok)(id)?;
        if piece.is_empty() {
            return Ok(None);
        }
        let mut probe = self.prefix.clone();
        if probe.feed_str(&piece) {
            self.prefix = probe;
            return Ok(Some(id));
        }
        Ok(None)
    }
}

use crate::attention::KvQuantMode;
use crate::config::{PleHash, Qwen4ExpConfig};
use crate::decode::{
    DecodeLayout, DecodeNames, DecodeSession, DecodeStepOpts, GDN_CONV_RING_SLOTS,
    GDN_RING_CTRL_INPUT, GDN_SCAN_RING_SLOTS, LAST_ROW_INPUT, ScanState,
    build_qwen4exp_step_flow_with_gpu_ops, commit_qsa_kv_gpu_step,
};
use crate::flow::{EMBED_KEY, OutputKind, ROPE_COS_INPUT, ROPE_SIN_INPUT};
use crate::ple::{GgufPleRows, PleRowSource, RamPleRows, ngram_embeddings_batch, ple_embed_input};
use crate::rope::{mrope_tables, text_section_pos};
use crate::runner::{
    RunnerOptions, SharedPackedLoader, discover_split_ple_shard, host_embeds_for, next_param_scope,
    path_str, with_weight_source,
};

/// Unwrap a `GDN_CONV_RING_SLOTS × conv_dim` lazy-ring conv buffer into linear
/// chronological order `(hist_slots × conv_dim)` ending just before `conv_write`.
pub(crate) fn unwrap_gdn_conv_ring(
    ring: &[f32],
    conv_dim: usize,
    hist_slots: usize,
    conv_write: usize,
) -> Option<Vec<f32>> {
    if conv_dim == 0
        || hist_slots == 0
        || hist_slots > GDN_CONV_RING_SLOTS
        || ring.len() != GDN_CONV_RING_SLOTS * conv_dim
    {
        return None;
    }
    let write = conv_write % GDN_CONV_RING_SLOTS;
    let mut out = vec![0.0f32; hist_slots * conv_dim];
    for t in 0..hist_slots {
        let slot = (write + GDN_CONV_RING_SLOTS - hist_slots + t) % GDN_CONV_RING_SLOTS;
        out[t * conv_dim..(t + 1) * conv_dim]
            .copy_from_slice(&ring[slot * conv_dim..(slot + 1) * conv_dim]);
    }
    Some(out)
}

/// Pack a chronological linear GDN conv buffer (`hist_slots × conv_dim`) into a
/// `GDN_CONV_RING_SLOTS × conv_dim` lazy-ring buffer with write cursor at `hist_slots`.
pub(crate) fn pack_gdn_conv_to_ring(
    linear: &[f32],
    conv_dim: usize,
    hist_slots: usize,
) -> Option<Vec<f32>> {
    let need = hist_slots.checked_mul(conv_dim)?;
    if conv_dim == 0 || hist_slots == 0 || hist_slots > GDN_CONV_RING_SLOTS || linear.len() != need {
        return None;
    }
    let mut ring = vec![0.0f32; GDN_CONV_RING_SLOTS * conv_dim];
    ring[..need].copy_from_slice(linear);
    Some(ring)
}

/// Telemetry and acceptance statistics from [`Qwen4DflashRunner::generate_greedy`].
#[derive(Debug, Clone)]
pub struct Qwen4DflashStats {
    pub rounds: usize,
    pub drafted: usize,
    pub accepted: usize,
    pub emitted: usize,
    pub al: f64,
    pub acceptance_rate: f64,
    pub prefill_ms: f64,
    pub draft_ms: f64,
    pub verify_ms: f64,
    pub commit_ms: f64,
    pub inject_ms: f64,
    pub bucket_switches: usize,
    pub bucket_switch_ms: f64,
    pub slim_rounds: usize,
    pub base_rounds: usize,
    pub warm_tok_s: f64,
    pub tap_shift: usize,
    pub capture_layers: Vec<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VerifyBucket {
    Slim,
    Base,
    Burst,
}

#[derive(Debug, Clone)]
struct AdaptiveVerifyController {
    enabled: bool,
    ema_accept: f64,
    prefer_slim: bool,
    low_streak: usize,
    full_streak: usize,
    probe_countdown: usize,
}

impl AdaptiveVerifyController {
    fn new(enabled: bool) -> Self {
        Self {
            enabled,
            ema_accept: 6.0,
            prefer_slim: false,
            low_streak: 0,
            full_streak: 0,
            probe_countdown: 0,
        }
    }

    fn draft_cap(&self, base_block: usize) -> usize {
        if self.enabled && self.prefer_slim && self.probe_countdown > 0 {
            3usize.min(base_block.saturating_sub(1))
        } else {
            base_block.saturating_sub(1)
        }
    }

    fn record(&mut self, drafted: usize, accepted: usize) {
        if !self.enabled || drafted == 0 {
            return;
        }
        let eff_accept = if drafted <= 3 && accepted == drafted {
            6.0
        } else {
            accepted as f64
        };
        self.ema_accept = 0.7 * self.ema_accept + 0.3 * eff_accept;
        if self.prefer_slim {
            if self.probe_countdown == 0 {
                if accepted >= 4 {
                    self.prefer_slim = false;
                    self.ema_accept = self.ema_accept.max(4.5);
                    self.low_streak = 0;
                    self.full_streak = 0;
                } else {
                    self.probe_countdown = 6;
                }
            } else if drafted <= 3 && accepted == drafted {
                self.full_streak += 1;
                if self.full_streak >= 2 {
                    self.prefer_slim = false;
                    self.ema_accept = self.ema_accept.max(4.5);
                    self.low_streak = 0;
                    self.full_streak = 0;
                    self.probe_countdown = 0;
                }
            } else {
                self.full_streak = 0;
                self.probe_countdown = self.probe_countdown.saturating_sub(1);
            }
        } else if self.ema_accept < 3.2 && accepted < 4 {
            self.low_streak += 1;
            if self.low_streak >= 2 {
                self.prefer_slim = true;
                self.probe_countdown = 6;
                self.full_streak = 0;
            }
        } else {
            self.low_streak = 0;
        }
    }
}

struct Qwen4DflashTarget {
    cfg: Qwen4ExpConfig,
    cap: usize,
    block_size: usize,
    tap_width: usize,
    names: DecodeNames,
    session: DecodeSession,
    verify: CompiledGraph,
    verify_layout: DecodeLayout,
    slim_verify: Option<(CompiledGraph, DecodeLayout, usize)>,
    burst_verify: Option<(CompiledGraph, DecodeLayout, usize)>,
    active_verify_bucket: VerifyBucket,
    resident_handle_names: Vec<String>,
    prefill: Option<(CompiledGraph, DecodeLayout, usize)>,
    prefill_tail: Option<(CompiledGraph, DecodeLayout, usize)>,
    ple: Option<Box<dyn PleRowSource + Send>>,
    ple_modules: Vec<usize>,
    ple_hashes: Vec<PleHash>,
    embed_host: Option<Arc<Vec<f32>>>,
    device: rlx_runtime::Device,
    consumed: usize,
    mrope_pos: usize,
    tokens: Vec<u32>,
    handles_bound: bool,
    kv_handles_bound: bool,
    host_session_stale: bool,
    prefill_handles_prepared: bool,
    prefill_tail_handles_prepared: bool,
    dflash_window: Option<usize>,
    gdn_conv_write: usize,
    gdn_state_base: usize,
    gdn_unflushed: usize,
    gdn_ring_ctrl: [f32; 5],
    verify_toks: Vec<u32>,
    verify_ids: Vec<f32>,
    verify_pos: Vec<[usize; 4]>,
    last_step: Option<(usize, Vec<u32>)>,
    last_argmax_token: Option<u32>,
    prefill_ms: f64,
    verify_ms: f64,
    commit_ms: f64,
    bucket_switches: usize,
    bucket_switch_ms: f64,
    slim_rounds: usize,
    base_rounds: usize,
}

fn copy_output_to_handle_or_cpu(
    graph: &mut CompiledGraph,
    device: rlx_runtime::Device,
    handle: &str,
    out_idx: usize,
    src_off: usize,
    dst_off: usize,
    len: usize,
) -> bool {
    if graph.copy_output_to_handle(handle, out_idx, src_off, dst_off, len) {
        return true;
    }
    if device != rlx_runtime::Device::Cpu {
        return false;
    }
    let Some(out_vals) = graph.read_output_row(out_idx, 0, src_off + len) else {
        return false;
    };
    let Some(mut dst_vals) = graph.read_gpu_handle(handle) else {
        return false;
    };
    if dst_off + len > dst_vals.len() || src_off + len > out_vals.len() {
        return false;
    }
    dst_vals[dst_off..dst_off + len].copy_from_slice(&out_vals[src_off..src_off + len]);
    graph.bind_gpu_handle(handle, &dst_vals)
}

impl Qwen4DflashTarget {
    fn prefetch_ple(&mut self, toks: &[u32]) {
        if self.ple_hashes.is_empty() || toks.is_empty() {
            return;
        }
        if let Some(rows) = self.ple.as_mut() {
            let history = self.session.ngram_history();
            rows.set_ngram_context(&self.ple_hashes, history, self.cfg.ple_eos_token_id);
            rows.prefetch_batch(toks);
        }
    }

    fn ple_inputs(&mut self, toks: &[u32]) -> Result<Vec<(String, Vec<f32>)>> {
        let mut ple_bufs = Vec::with_capacity(self.ple_modules.len());
        if !self.ple_modules.is_empty() {
            let rows = self.ple.as_mut().context(
                "qwen4exp: checkpoint has a PLE layer but no n-gram row source was opened",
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

    fn sync_host_session_from_gpu(&mut self) -> Result<()> {
        if !self.host_session_stale {
            return Ok(());
        }
        if !self.handles_bound || self.consumed == 0 {
            self.host_session_stale = false;
            return Ok(());
        }
        let active_graph = match self.active_verify_bucket {
            VerifyBucket::Slim => self
                .slim_verify
                .as_ref()
                .map(|(g, _, _)| g)
                .unwrap_or(&self.verify),
            VerifyBucket::Base => &self.verify,
            VerifyBucket::Burst => self
                .burst_verify
                .as_ref()
                .map(|(g, _, _)| g)
                .unwrap_or(&self.verify),
        };
        let n = self.consumed;
        let kv_w = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let span = n * kv_w;
        let mut layers_k = Vec::with_capacity(self.names.attn.len());
        let mut layers_v = Vec::with_capacity(self.names.attn.len());
        for ai in 0..self.names.attn.len() {
            let mut k = active_graph
                .read_gpu_handle(&self.names.attn[ai][0])
                .with_context(|| format!("sync host K handle layer {ai}"))?;
            let mut v = active_graph
                .read_gpu_handle(&self.names.attn[ai][1])
                .with_context(|| format!("sync host V handle layer {ai}"))?;
            if k.len() < span || v.len() < span {
                bail!("sync_host_session_from_gpu: truncated KV on layer {ai}");
            }
            k.truncate(span);
            v.truncate(span);
            layers_k.push(k);
            layers_v.push(v);
        }
        let conv_dim = self.cfg.gdn_conv_dim();
        let hist_slots = self.cfg.ssm_conv_kernel - 1;
        let mut gdn_conv_owned = Vec::with_capacity(self.names.gdn.len());
        let mut gdn_scan_owned = Vec::with_capacity(self.names.gdn.len());
        for gi in 0..self.names.gdn.len() {
            let c = active_graph
                .read_gpu_handle(&self.names.gdn[gi][0])
                .with_context(|| format!("sync host GDN conv handle {gi}"))?;
            let lin = if self.verify_layout.lazy_gdn_ring {
                unwrap_gdn_conv_ring(&c, conv_dim, hist_slots, self.gdn_conv_write)
                    .context("sync host GDN conv ring unwrap")?
            } else {
                c
            };
            let s = active_graph
                .read_gpu_handle(&self.names.gdn[gi][1])
                .with_context(|| format!("sync host GDN scan handle {gi}"))?;
            gdn_conv_owned.push(lin);
            gdn_scan_owned.push(s);
        }
        let mut ple_owned = Vec::with_capacity(self.names.ple.len());
        for pi in 0..self.names.ple.len() {
            let p = active_graph
                .read_gpu_handle(&self.names.ple[pi])
                .with_context(|| format!("sync host PLE handle {pi}"))?;
            ple_owned.push(p);
        }
        let gdn_conv_refs: Vec<&[f32]> = gdn_conv_owned.iter().map(Vec::as_slice).collect();
        let gdn_scan_refs: Vec<&[f32]> = gdn_scan_owned.iter().map(Vec::as_slice).collect();
        let ple_refs: Vec<&[f32]> = ple_owned.iter().map(Vec::as_slice).collect();
        let history = self.session.ngram_history().to_vec();
        if !self.session.restore_from_parts(
            n,
            kv_w,
            &layers_k,
            &layers_v,
            &gdn_conv_refs,
            &gdn_scan_refs,
            &ple_refs,
            &history,
        ) {
            bail!("sync_host_session_from_gpu: host DecodeSession shape mismatch");
        }
        self.host_session_stale = false;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_restored_bookkeeping(
        &mut self,
        n: usize,
        mrope_pos: usize,
        last_argmax_token: Option<u32>,
        tokens: &[u32],
        src_is_ring: bool,
        hist_slots: usize,
        src_conv_write: usize,
        gdn_state_base: usize,
        gdn_unflushed: usize,
        host_session_stale: bool,
    ) {
        if let Some(rows) = self.ple.as_mut() {
            rows.reset_prefetch();
        }
        self.session.set_mrope_delta(n.saturating_sub(mrope_pos));
        self.consumed = n;
        self.mrope_pos = mrope_pos;
        self.tokens.clear();
        self.tokens.extend_from_slice(tokens);
        self.last_step = None;
        self.last_argmax_token = last_argmax_token;
        self.active_verify_bucket = VerifyBucket::Base;
        self.host_session_stale = host_session_stale;
        if self.verify_layout.lazy_gdn_ring && !src_is_ring {
            self.gdn_conv_write = hist_slots;
            self.gdn_state_base = 0;
            self.gdn_unflushed = 0;
        } else {
            self.gdn_conv_write = src_conv_write;
            self.gdn_state_base = gdn_state_base;
            self.gdn_unflushed = gdn_unflushed;
        }
    }

    fn bind_resident_handles(&mut self) -> Result<()> {
        if self.handles_bound {
            return Ok(());
        }
        if self.host_session_stale {
            self.sync_host_session_from_gpu()?;
        }
        if self.verify_layout.gpu_lowered_qsa_kv {
            if !self.kv_handles_bound {
                for ai in 0..self.names.attn.len() {
                    let kv_names: Vec<&str> = if self.verify_layout.kv_quant == KvQuantMode::Int8 {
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
                        if !self.verify.prepare_resident_gpu_handle(hn)
                            || self
                                .slim_verify
                                .as_mut()
                                .is_some_and(|(sv, _, _)| !sv.prepare_resident_gpu_handle(hn))
                            || self
                                .burst_verify
                                .as_mut()
                                .is_some_and(|(bv, _, _)| !bv.prepare_resident_gpu_handle(hn))
                        {
                            bail!("qwen4exp(dflash): resident KV handle prep failed for {hn}");
                        }
                    }
                    if self.verify_layout.qsa_long_ctx {
                        for hn in [
                            self.names.idx_pooled[ai].as_str(),
                            self.names.idx_tail[ai].as_str(),
                        ] {
                            if !self.verify.prepare_resident_gpu_handle(hn)
                                || self
                                    .slim_verify
                                    .as_mut()
                                    .is_some_and(|(sv, _, _)| !sv.prepare_resident_gpu_handle(hn))
                                || self
                                    .burst_verify
                                    .as_mut()
                                    .is_some_and(|(bv, _, _)| !bv.prepare_resident_gpu_handle(hn))
                            {
                                bail!("qwen4exp(dflash): resident QSA handle prep failed for {hn}");
                            }
                        }
                    }
                }
                self.kv_handles_bound = true;
            }
        } else {
            // Bind only the Base verify graph eagerly; `slim_verify` / `burst_verify`
            // synchronize lazily via `switch_verify_bucket` on demand.
            for ai in 0..self.names.attn.len() {
                let (k_buf, v_buf) = self.session.attn_cache(ai);
                if !self.verify.bind_gpu_handle(&self.names.attn[ai][0], k_buf)
                    || !self.verify.bind_gpu_handle(&self.names.attn[ai][1], v_buf)
                {
                    bail!("qwen4exp(dflash): resident KV handle binding failed on layer {ai}");
                }
            }
            self.kv_handles_bound = true;
        }
        let gdn_ring_stride =
            2 * self.cfg.n_v_heads() * self.cfg.ssm_state_size + self.cfg.n_v_heads();
        let mut zero_gdn_ring: Option<Vec<f32>> = None;
        for gi in 0..self.names.gdn.len() {
            if self.verify_layout.lazy_gdn_ring {
                let gdn_conv_dim = self.cfg.gdn_conv_dim();
                let mut conv_ring = vec![0.0f32; GDN_CONV_RING_SLOTS * gdn_conv_dim];
                let hist = self.session.gdn_conv(gi);
                conv_ring[..hist.len()].copy_from_slice(hist);
                let ring_bound = self
                    .verify
                    .bind_gpu_handle_zeroed(&self.names.gdn_ring[gi])
                    || {
                        let zeros = zero_gdn_ring
                            .get_or_insert_with(|| vec![0.0f32; GDN_SCAN_RING_SLOTS * gdn_ring_stride]);
                        self.verify.bind_gpu_handle(&self.names.gdn_ring[gi], zeros)
                    };
                if !self
                    .verify
                    .bind_gpu_handle(&self.names.gdn[gi][0], &conv_ring)
                    || !self
                        .verify
                        .bind_gpu_handle(&self.names.gdn[gi][1], self.session.gdn_scan(gi))
                    || !ring_bound
                {
                    bail!(
                        "qwen4exp(dflash): resident lazy-ring GDN handle binding failed on linear layer {gi}"
                    );
                }
            } else if !self
                .verify
                .bind_gpu_handle(&self.names.gdn[gi][0], self.session.gdn_conv(gi))
                || !self
                    .verify
                    .bind_gpu_handle(&self.names.gdn[gi][1], self.session.gdn_scan(gi))
            {
                bail!(
                    "qwen4exp(dflash): resident GDN handle binding failed on linear layer {gi}"
                );
            }
        }
        for pi in 0..self.names.ple.len() {
            if !self
                .verify
                .bind_gpu_handle(&self.names.ple[pi], self.session.ple_conv(pi))
            {
                bail!("qwen4exp(dflash): resident PLE handle binding failed on PLE layer {pi}");
            }
        }
        self.active_verify_bucket = VerifyBucket::Base;
        self.handles_bound = true;
        Ok(())
    }

    fn switch_verify_bucket(&mut self, target_bucket: VerifyBucket) -> Result<()> {
        if target_bucket == self.active_verify_bucket {
            return Ok(());
        }
        match target_bucket {
            VerifyBucket::Slim if self.slim_verify.is_none() => return Ok(()),
            VerifyBucket::Burst if self.burst_verify.is_none() => return Ok(()),
            _ => {}
        }
        let kv_w = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let kv_prefix_bytes = self.consumed * kv_w * std::mem::size_of::<f32>();
        let gdn_ring_stride =
            2 * self.cfg.n_v_heads() * self.cfg.ssm_state_size + self.cfg.n_v_heads();
        let gdn_ring_cap_bytes = if self.gdn_unflushed == 0 {
            0
        } else if self.gdn_state_base + self.gdn_unflushed <= GDN_SCAN_RING_SLOTS {
            (self.gdn_state_base + self.gdn_unflushed)
                * gdn_ring_stride
                * std::mem::size_of::<f32>()
        } else {
            usize::MAX
        };
        let mut items: Vec<(&str, usize)> = Vec::with_capacity(self.resident_handle_names.len());
        if !self.verify_layout.gpu_lowered_qsa_kv {
            for ai in 0..self.names.attn.len() {
                items.push((self.names.attn[ai][0].as_str(), kv_prefix_bytes));
                items.push((self.names.attn[ai][1].as_str(), kv_prefix_bytes));
            }
        } else {
            for ai in 0..self.names.attn.len() {
                if self.verify_layout.kv_quant == KvQuantMode::Int8 {
                    items.push((self.names.attn_q[ai][0].as_str(), usize::MAX));
                    items.push((self.names.attn_q[ai][1].as_str(), usize::MAX));
                    items.push((self.names.attn_scale[ai][0].as_str(), usize::MAX));
                    items.push((self.names.attn_scale[ai][1].as_str(), usize::MAX));
                } else {
                    items.push((self.names.attn[ai][0].as_str(), usize::MAX));
                    items.push((self.names.attn[ai][1].as_str(), usize::MAX));
                }
                if self.verify_layout.qsa_long_ctx {
                    items.push((self.names.idx_pooled[ai].as_str(), usize::MAX));
                    items.push((self.names.idx_tail[ai].as_str(), usize::MAX));
                }
            }
        }
        for (gi, g) in self.names.gdn.iter().enumerate() {
            items.push((g[0].as_str(), usize::MAX));
            items.push((g[1].as_str(), usize::MAX));
            if self.verify_layout.lazy_gdn_ring {
                items.push((self.names.gdn_ring[gi].as_str(), gdn_ring_cap_bytes));
            }
        }
        for p in &self.names.ple {
            items.push((p.as_str(), usize::MAX));
        }
        let src_bucket = self.active_verify_bucket;
        let t_sw = Instant::now();
        let (ok, new_layout, new_chunk) = match (src_bucket, target_bucket) {
            (VerifyBucket::Base, VerifyBucket::Burst) => {
                let (b_verify, b_layout, b_chunk) = self.burst_verify.as_mut().unwrap();
                (
                    b_verify.copy_gpu_handles_capped_from(&self.verify, &items),
                    b_layout.clone(),
                    *b_chunk,
                )
            }
            (VerifyBucket::Burst, VerifyBucket::Base) => {
                let (b_verify, _, _) = self.burst_verify.as_ref().unwrap();
                (
                    self.verify.copy_gpu_handles_capped_from(b_verify, &items),
                    self.verify_layout.clone(),
                    self.block_size,
                )
            }
            (VerifyBucket::Base, VerifyBucket::Slim) => {
                let (s_verify, s_layout, s_chunk) = self.slim_verify.as_mut().unwrap();
                (
                    s_verify.copy_gpu_handles_capped_from(&self.verify, &items),
                    s_layout.clone(),
                    *s_chunk,
                )
            }
            (VerifyBucket::Slim, VerifyBucket::Base) => {
                let (s_verify, _, _) = self.slim_verify.as_ref().unwrap();
                (
                    self.verify.copy_gpu_handles_capped_from(s_verify, &items),
                    self.verify_layout.clone(),
                    self.block_size,
                )
            }
            (VerifyBucket::Slim, VerifyBucket::Burst) => {
                let s_verify = &self.slim_verify.as_ref().unwrap().0;
                let (b_verify, b_layout, b_chunk) = self.burst_verify.as_mut().unwrap();
                (
                    b_verify.copy_gpu_handles_capped_from(s_verify, &items),
                    b_layout.clone(),
                    *b_chunk,
                )
            }
            (VerifyBucket::Burst, VerifyBucket::Slim) => {
                let b_verify = &self.burst_verify.as_ref().unwrap().0;
                let (s_verify, s_layout, s_chunk) = self.slim_verify.as_mut().unwrap();
                (
                    s_verify.copy_gpu_handles_capped_from(b_verify, &items),
                    s_layout.clone(),
                    *s_chunk,
                )
            }
            _ => unreachable!(),
        };
        if !ok {
            bail!(
                "qwen4exp(dflash): D2D resident handle sync failed switching {:?} -> {:?}",
                src_bucket,
                target_bucket
            );
        }
        self.session.set_chunk(new_layout, new_chunk)?;
        self.active_verify_bucket = target_bucket;
        self.bucket_switches += 1;
        self.bucket_switch_ms += t_sw.elapsed().as_secs_f64() * 1e3;
        Ok(())
    }

    fn commit_resident(&mut self, start_pos: usize, committed: &[u32]) -> Result<()> {
        let commit = committed.len();
        let active_bucket = self.active_verify_bucket;
        let max_commit = match active_bucket {
            VerifyBucket::Slim => self
                .slim_verify
                .as_ref()
                .map(|(_, _, c)| *c)
                .unwrap_or(self.block_size),
            VerifyBucket::Base => self.block_size,
            VerifyBucket::Burst => self
                .burst_verify
                .as_ref()
                .map(|(_, _, c)| *c)
                .unwrap_or(self.block_size),
        };
        if commit == 0 || commit > max_commit {
            bail!("qwen4exp(dflash): invalid commit length {commit} (max_commit={max_commit})");
        }
        let gdn_conv_dim = self.cfg.gdn_conv_dim();
        let ple_conv_dim = self.cfg.hc_dim();
        let kv_w = self.cfg.num_key_value_heads * self.cfg.head_dim;

        let (active_graph, active_layout, active_chunk) = match active_bucket {
            VerifyBucket::Slim => {
                let (sg, sl, sc) = self
                    .slim_verify
                    .as_mut()
                    .context("qwen4exp(dflash): active slim verify missing")?;
                (sg, sl.clone(), *sc)
            }
            VerifyBucket::Base => (&mut self.verify, self.verify_layout.clone(), self.block_size),
            VerifyBucket::Burst => {
                let (bg, bl, bc) = self
                    .burst_verify
                    .as_mut()
                    .context("qwen4exp(dflash): active burst verify missing")?;
                (bg, bl.clone(), *bc)
            }
        };

        let device = self.device;
        if active_layout.lazy_gdn_ring {
            self.gdn_unflushed += commit;
            self.gdn_conv_write = (self.gdn_conv_write + commit) % GDN_CONV_RING_SLOTS;
        } else {
            for gi in 0..self.names.gdn.len() {
                let conv_len = self.session.gdn_conv(gi).len();
                let conv_out = active_layout.gdn_conv_out_indices[gi];
                if !copy_output_to_handle_or_cpu(
                    active_graph,
                    device,
                    &self.names.gdn[gi][0],
                    conv_out,
                    commit * gdn_conv_dim,
                    0,
                    conv_len,
                ) {
                    bail!("qwen4exp(dflash): GDN conv D2D rollback failed on layer {gi}");
                }

                let scan_len = self.session.gdn_scan(gi).len();
                let ckpt_out = active_layout.gdn_scan_ckpt_out_indices[gi];
                let ckpt_src = active_layout.gdn_scan_out_elems + (commit - 1) * scan_len;
                if !copy_output_to_handle_or_cpu(
                    active_graph,
                    device,
                    &self.names.gdn[gi][1],
                    ckpt_out,
                    ckpt_src,
                    0,
                    scan_len,
                ) {
                    bail!("qwen4exp(dflash): GDN scan D2D rollback failed on layer {gi}");
                }
            }
        }

        for pi in 0..self.names.ple.len() {
            let ple_len = self.session.ple_conv(pi).len();
            let ple_out = active_layout.ple_conv_out_indices[pi];
            if !copy_output_to_handle_or_cpu(
                active_graph,
                device,
                &self.names.ple[pi],
                ple_out,
                commit * ple_conv_dim,
                0,
                ple_len,
            ) {
                bail!("qwen4exp(dflash): PLE conv D2D rollback failed on layer {pi}");
            }
        }

        if active_layout.gpu_lowered_qsa_kv {
            commit_qsa_kv_gpu_step(
                active_graph,
                &active_layout,
                &self.names,
                &self.cfg,
                start_pos,
                commit,
                active_chunk,
            )?;
        } else {
            for ai in 0..self.names.attn.len() {
                let (k_out, v_out) = active_layout.kv_out_indices[ai];
                let dst_off = start_pos * kv_w;
                let span = commit * kv_w;
                if !copy_output_to_handle_or_cpu(
                    active_graph,
                    device,
                    &self.names.attn[ai][0],
                    k_out,
                    0,
                    dst_off,
                    span,
                ) || !copy_output_to_handle_or_cpu(
                    active_graph,
                    device,
                    &self.names.attn[ai][1],
                    v_out,
                    0,
                    dst_off,
                    span,
                ) {
                    bail!("qwen4exp(dflash): KV D2D commit failed on attention layer {ai}");
                }
            }
        }

        self.session.advance_resident(committed)?;
        self.tokens.extend_from_slice(committed);
        self.consumed += commit;
        self.mrope_pos += commit;
        self.session
            .set_mrope_delta(self.consumed.saturating_sub(self.mrope_pos));
        Ok(())
    }

    fn run_verify_chunk(&mut self, batch: &[u32]) -> Result<(Vec<f32>, Vec<f32>, bool)> {
        self.run_verify_chunk_batch(batch, None, None, None)
    }

    fn run_verify_chunk_batch(
        &mut self,
        batch: &[u32],
        ple_toks_override: Option<&[u32]>,
        host_embeds_override: Option<&[f32]>,
        positions_override: Option<&[[usize; 4]]>,
    ) -> Result<(Vec<f32>, Vec<f32>, bool)> {
        let real = batch.len();
        let max_chunk = self
            .burst_verify
            .as_ref()
            .map(|(_, _, c)| *c)
            .unwrap_or(self.block_size);
        if real == 0 || real > max_chunk {
            bail!("qwen4exp(dflash): verify batch len {real} out of range 1..={max_chunk}",);
        }
        let start_pos = self.session.position();
        if start_pos + real > self.cap {
            bail!(
                "qwen4exp(dflash): verify at pos {start_pos} + {real} exceeds capacity {}",
                self.cap
            );
        }
        let prof = rlx_ir::env::flag("RLX_DFLASH_PROF");
        let t_bind = Instant::now();
        self.bind_resident_handles()?;
        let target_bucket = if self.burst_verify.is_some() && real > self.block_size {
            VerifyBucket::Burst
        } else if let Some((_, _, slim_chunk)) = self.slim_verify.as_ref()
            && real <= *slim_chunk
        {
            VerifyBucket::Slim
        } else {
            VerifyBucket::Base
        };
        self.switch_verify_bucket(target_bucket)?;
        let bind_ms = if prof { t_bind.elapsed().as_secs_f64() * 1e3 } else { 0.0 };

        let active_chunk = match target_bucket {
            VerifyBucket::Slim => self.slim_verify.as_ref().map(|(_, _, c)| *c).unwrap_or(self.block_size),
            VerifyBucket::Base => self.block_size,
            VerifyBucket::Burst => max_chunk,
        };
        let t_ple = Instant::now();
        self.verify_toks[..active_chunk].fill(self.cfg.ple_eos_token_id);
        match ple_toks_override {
            Some(ple_src) => self.verify_toks[..real].copy_from_slice(&ple_src[..real]),
            None => self.verify_toks[..real].copy_from_slice(batch),
        }
        for (dst, &src) in self.verify_ids[..active_chunk]
            .iter_mut()
            .zip(self.verify_toks[..active_chunk].iter())
        {
            *dst = src as f32;
        }
        match positions_override {
            Some(pos_slice) => {
                self.session
                    .record_mrope_positions(start_pos, &pos_slice[..real]);
                let pad_base = pos_slice.last().map(|p| p[0] + 1).unwrap_or(self.mrope_pos);
                for (i, pos_slot) in self.verify_pos[..active_chunk].iter_mut().enumerate() {
                    *pos_slot = if i < real {
                        pos_slice[i]
                    } else {
                        text_section_pos(pad_base + (i - real))
                    };
                }
            }
            None => {
                for (i, pos_slot) in self.verify_pos[..active_chunk].iter_mut().enumerate() {
                    *pos_slot = text_section_pos(self.mrope_pos + i);
                }
            }
        }
        let (cos, sin) = mrope_tables(
            &self.cfg,
            active_chunk,
            Some(&self.verify_pos[..active_chunk]),
        );
        let toks_copy = self.verify_toks[..active_chunk].to_vec();
        let ple_bufs = self.ple_inputs(&toks_copy)?;
        let ple_ms = if prof { t_ple.elapsed().as_secs_f64() * 1e3 } else { 0.0 };
        let t_prep = Instant::now();
        let host_embeds = match host_embeds_override {
            Some(embs) => {
                let hidden = self.cfg.hidden_size;
                let mut buf = vec![0.0f32; active_chunk * hidden];
                buf[..real * hidden].copy_from_slice(&embs[..real * hidden]);
                Some(buf)
            }
            None => host_embeds_for(
                self.embed_host.as_deref().map(Vec::as_slice),
                self.cfg.vocab_size,
                self.cfg.hidden_size,
                &toks_copy,
            ),
        };
        self.session.set_real_len(real)?;
        if self.session.layout.gpu_lowered_qsa_kv {
            self.session.prepare_qsa_gpu_ctrl(&self.cfg)?;
        } else if self.session.layout.qsa_long_ctx {
            self.session.prepare_qsa_step(&self.cfg)?;
        }

        let mut inputs: Vec<(&str, &[f32])> = vec![
            ("input_ids", &self.verify_ids[..active_chunk]),
            (ROPE_COS_INPUT, cos.as_slice()),
            (ROPE_SIN_INPUT, sin.as_slice()),
        ];
        if let Some(embeds) = host_embeds.as_ref() {
            inputs.push(("inputs_embeds", embeds.as_slice()));
        }
        for (name, buf) in &ple_bufs {
            inputs.push((name.as_str(), buf.as_slice()));
        }
        inputs.extend(
            self.session
                .inputs_for_resident(&self.cfg, &self.names, false, false),
        );
        let lazy_gdn = self.verify_layout.lazy_gdn_ring;
        let lazy_flush = if lazy_gdn {
            let replay_start = self.gdn_state_base;
            let replay_count = self.gdn_unflushed;
            let write_start = (self.gdn_state_base + self.gdn_unflushed) % GDN_SCAN_RING_SLOTS;
            let flush_at = GDN_SCAN_RING_SLOTS.saturating_sub(max_chunk * 2).max(1);
            let flush = usize::from(self.gdn_unflushed >= flush_at);
            self.gdn_ring_ctrl = [
                replay_start as f32,
                replay_count as f32,
                write_start as f32,
                flush as f32,
                self.gdn_conv_write as f32,
            ];
            inputs.push((GDN_RING_CTRL_INPUT, self.gdn_ring_ctrl.as_slice()));
            if flush != 0 { Some(write_start) } else { None }
        } else {
            None
        };
        let prep_ms = if prof { t_prep.elapsed().as_secs_f64() * 1e3 } else { 0.0 };

        let (active_graph, active_layout) = match target_bucket {
            VerifyBucket::Slim => {
                let (sg, sl, _) = self
                    .slim_verify
                    .as_mut()
                    .context("qwen4exp(dflash): slim verify missing")?;
                (sg, sl as &DecodeLayout)
            }
            VerifyBucket::Base => (&mut self.verify, &self.verify_layout),
            VerifyBucket::Burst => {
                let (bg, bl, _) = self
                    .burst_verify
                    .as_mut()
                    .context("qwen4exp(dflash): burst verify missing")?;
                (bg, bl as &DecodeLayout)
            }
        };
        let argmax_logits = active_layout.argmax_logits;
        let taps_idx = active_layout
            .taps_out_index
            .context("qwen4exp(dflash): verify graph missing taps output")?;
        let t_gpu = Instant::now();
        let mut outs = active_graph.run_read_outputs(&inputs, Some(&[0, taps_idx]));
        let gpu_ms = if prof { t_gpu.elapsed().as_secs_f64() * 1e3 } else { 0.0 };
        if prof {
            eprintln!(
                "[rlx-dflash-chunk-prof] pos={} real={} bind_ms={:.2} ple_ms={:.2} prep_ms={:.2} gpu_ms={:.2}",
                start_pos, real, bind_ms, ple_ms, prep_ms, gpu_ms
            );
        }
        if outs.len() != 2 {
            bail!(
                "qwen4exp(dflash): expected 2 verify outputs, got {}",
                outs.len()
            );
        }
        if let Some(new_base) = lazy_flush {
            self.gdn_state_base = new_base;
            self.gdn_unflushed = 0;
        }
        let taps = outs.pop().unwrap();
        let logits = outs.pop().unwrap();
        Ok((logits, taps, argmax_logits))
    }
}

struct DflashMultimodalPrefill<'a> {
    inputs_embeds: &'a [f32],
    ple_token_ids: &'a [u32],
    section_positions: &'a [[usize; 4]],
    next_mrope_pos: usize,
    image_spans: Vec<(usize, usize)>,
}

impl Qwen4DflashTarget {
    fn prefill_impl(
        &mut self,
        prompt: &[u32],
        keep_tail_rows: Option<usize>,
    ) -> Result<(TargetStep, usize, Option<Vec<f32>>)> {
        self.prefill_batch_impl(prompt, None, None, None, None, keep_tail_rows)
    }

    fn prefill_batch_impl(
        &mut self,
        prompt: &[u32],
        host_embeds_all: Option<&[f32]>,
        ple_tokens_all: Option<&[u32]>,
        sections_all: Option<&[[usize; 4]]>,
        next_mrope_pos: Option<usize>,
        keep_tail_rows: Option<usize>,
    ) -> Result<(TargetStep, usize, Option<Vec<f32>>)> {
        if prompt.is_empty() {
            bail!("qwen4exp(dflash): prefill requires non-empty prompt");
        }
        if self.consumed + prompt.len() > self.cap {
            bail!(
                "qwen4exp(dflash): {} + {} positions exceeds capacity {}",
                self.consumed,
                prompt.len(),
                self.cap
            );
        }
        if let Some(rows) = self.ple.as_mut() {
            rows.reset_prefetch();
        }
        let t0 = Instant::now();
        let keep_start = keep_tail_rows
            .map(|w| prompt.len().saturating_sub(w))
            .unwrap_or(0);
        let mut all_taps = Vec::with_capacity((prompt.len() - keep_start) * self.tap_width);
        let mut last_logits = Vec::new();

        let mut first_tok = 0u32;
        let short_min = rlx_ir::env::var("RLX_DFLASH_PREFILL_MIN_LEN")
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(64);
        let mut verify_from = 0usize;
        let mut prof_chunks = 0usize;
        let mut prof_verify_ms = 0.0f64;
        let mut prof_commit_ms = 0.0f64;
        if prompt.len() > short_min
            && self.prefill.is_some()
        {
            if self.consumed > 0 && self.host_session_stale {
                self.sync_host_session_from_gpu()?;
            }
            if self.handles_bound && self.active_verify_bucket != VerifyBucket::Base {
                self.switch_verify_bucket(VerifyBucket::Base)?;
            }
            let mut prefill_slot = self.prefill.take().expect("prefill checked");
            let mut tail_slot = self.prefill_tail.take();
            let big_chunk = prefill_slot.2;
            let tail_chunk = tail_slot.as_ref().map(|(_, _, c)| *c);
            let min_chunk = tail_chunk.unwrap_or(big_chunk);
            let rem = if prompt.len() > min_chunk {
                prompt.len() % min_chunk
            } else {
                0
            };
            let prefill_end = if rem > 0 && rem <= short_min {
                prompt.len() - rem
            } else {
                prompt.len()
            };
            let tail_threshold = tail_chunk.unwrap_or(0);
            let gpu_qsa_kv = prefill_slot.1.gpu_lowered_qsa_kv;
            let qsa_hnames: Vec<String> = if gpu_qsa_kv {
                let layout = &prefill_slot.1;
                let mut hnames = Vec::new();
                for ai in 0..self.names.attn.len() {
                    if layout.kv_quant == KvQuantMode::Int8 {
                        hnames.push(self.names.attn_q[ai][0].clone());
                        hnames.push(self.names.attn_q[ai][1].clone());
                        hnames.push(self.names.attn_scale[ai][0].clone());
                        hnames.push(self.names.attn_scale[ai][1].clone());
                    } else {
                        hnames.push(self.names.attn[ai][0].clone());
                        hnames.push(self.names.attn[ai][1].clone());
                    }
                    if layout.qsa_long_ctx {
                        hnames.push(self.names.idx_pooled[ai].clone());
                        hnames.push(self.names.idx_tail[ai].clone());
                    }
                }
                hnames
            } else {
                Vec::new()
            };
            let qsa_refs: Vec<&str> = qsa_hnames.iter().map(String::as_str).collect();
            let mut active_is_tail: Option<bool> = None;
            let mut last_gpu_source_is_tail: Option<Option<bool>> = Some(None);
            let mut prof_big_chunks = 0usize;
            let mut prof_tail_chunks = 0usize;
            let res: Result<()> = (|| {
                let mut at = 0usize;
                while at < prefill_end {
                    let want_tail = tail_slot.is_some() && (prefill_end - at) <= tail_threshold;
                    if active_is_tail != Some(want_tail) {
                        if want_tail {
                            let (tg, tl, tc) = tail_slot.as_mut().expect("tail checked");
                            if gpu_qsa_kv && !self.prefill_tail_handles_prepared {
                                for hn in &qsa_refs {
                                    if !tg.prepare_resident_gpu_handle(hn) {
                                        bail!("qwen4exp(dflash): prefill handle prep failed for {hn}");
                                    }
                                }
                                self.prefill_tail_handles_prepared = true;
                            }
                            self.session.set_chunk(tl.clone(), *tc)?;
                            if gpu_qsa_kv && self.consumed > 0 && !qsa_refs.is_empty() {
                                let synced = match last_gpu_source_is_tail {
                                    Some(None) => tg.copy_gpu_handles_from(&self.verify, &qsa_refs),
                                    Some(Some(false)) => {
                                        tg.copy_gpu_handles_from(&prefill_slot.0, &qsa_refs)
                                    }
                                    _ => true,
                                };
                                if !synced {
                                    bail!(
                                        "qwen4exp(dflash): D2D sync prefill tail QSA/KV handles failed"
                                    );
                                }
                            }
                        } else {
                            let (pg, pl, pc) = &mut prefill_slot;
                            if gpu_qsa_kv && !self.prefill_handles_prepared {
                                for hn in &qsa_refs {
                                    if !pg.prepare_resident_gpu_handle(hn) {
                                        bail!("qwen4exp(dflash): prefill handle prep failed for {hn}");
                                    }
                                }
                                self.prefill_handles_prepared = true;
                            }
                            self.session.set_chunk(pl.clone(), *pc)?;
                            if gpu_qsa_kv && self.consumed > 0 && !qsa_refs.is_empty() {
                                let synced = match last_gpu_source_is_tail {
                                    Some(None) => pg.copy_gpu_handles_from(&self.verify, &qsa_refs),
                                    Some(Some(true)) => pg.copy_gpu_handles_from(
                                        &tail_slot.as_ref().expect("tail checked").0,
                                        &qsa_refs,
                                    ),
                                    _ => true,
                                };
                                if !synced {
                                    bail!("qwen4exp(dflash): D2D sync prefill QSA/KV handles failed");
                                }
                            }
                        }
                        active_is_tail = Some(want_tail);
                    }
                    let (prefill_graph, prefill_layout, chunk) = if want_tail {
                        prof_tail_chunks += 1;
                        tail_slot.as_mut().expect("tail checked")
                    } else {
                        prof_big_chunks += 1;
                        &mut prefill_slot
                    };
                    let chunk = *chunk;
                    let taps_idx = prefill_layout
                        .taps_out_index
                        .context("qwen4exp(dflash): prefill graph missing taps output")?;
                    let real = (prefill_end - at).min(chunk);
                    let mut toks = vec![self.cfg.ple_eos_token_id; chunk];
                    match ple_tokens_all {
                        Some(ple_src) => toks[..real].copy_from_slice(&ple_src[at..at + real]),
                        None => toks[..real].copy_from_slice(&prompt[at..at + real]),
                    }
                    let ids: Vec<f32> = toks.iter().map(|&t| t as f32).collect();
                    let pos = self.session.position();
                    let positions: Vec<[usize; 4]> = match sections_all {
                        Some(sec_all) => {
                            let sec_slice = &sec_all[at..at + real];
                            self.session.record_mrope_positions(pos, sec_slice);
                            let pad_base =
                                sec_slice.last().map(|p| p[0] + 1).unwrap_or(self.mrope_pos);
                            (0..chunk)
                                .map(|i| {
                                    if i < real {
                                        sec_slice[i]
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
                    let ple_bufs = self.ple_inputs(&toks)?;
                    let hidden = self.cfg.hidden_size;
                    let host_embeds = match host_embeds_all {
                        Some(all_embs) => {
                            let mut buf = vec![0.0f32; chunk * hidden];
                            buf[..real * hidden]
                                .copy_from_slice(&all_embs[at * hidden..(at + real) * hidden]);
                            Some(buf)
                        }
                        None => host_embeds_for(
                            self.embed_host.as_deref().map(Vec::as_slice),
                            self.cfg.vocab_size,
                            hidden,
                            &toks,
                        ),
                    };
                    self.session.set_real_len(real)?;
                    if gpu_qsa_kv {
                        self.session.prepare_qsa_gpu_ctrl(&self.cfg)?;
                    } else if prefill_layout.qsa_long_ctx {
                        self.session.prepare_qsa_step(&self.cfg)?;
                    }
                    let last_row_buf = [(real - 1) as f32];

                    let mut inputs: Vec<(&str, &[f32])> = vec![
                        ("input_ids", ids.as_slice()),
                        (ROPE_COS_INPUT, cos.as_slice()),
                        (ROPE_SIN_INPUT, sin.as_slice()),
                        (LAST_ROW_INPUT, last_row_buf.as_slice()),
                    ];
                    if let Some(embeds) = host_embeds.as_ref() {
                        inputs.push(("inputs_embeds", embeds.as_slice()));
                    }
                    for (name, buf) in &ple_bufs {
                        inputs.push((name.as_str(), buf.as_slice()));
                    }
                    inputs.extend(self.session.inputs(&self.cfg, &self.names));

                    let mut outs = prefill_graph.run_read_outputs(&inputs, Some(&[0, taps_idx]));
                    if outs.len() != 2 {
                        bail!(
                            "qwen4exp(dflash): expected 2 prefill outputs, got {}",
                            outs.len()
                        );
                    }
                    let taps = outs.pop().unwrap();
                    let packed = outs.pop().unwrap();
                    last_logits = self.session.commit(&packed)?.to_vec();
                    if gpu_qsa_kv {
                        commit_qsa_kv_gpu_step(
                            prefill_graph,
                            prefill_layout,
                            &self.names,
                            &self.cfg,
                            pos,
                            real,
                            chunk,
                        )?;
                        last_gpu_source_is_tail = Some(Some(want_tail));
                    }
                    for &t in &toks[..real] {
                        self.session.push_token(t);
                    }
                    self.tokens.extend_from_slice(&prompt[at..at + real]);
                    let chunk_end = at + real;
                    if chunk_end > keep_start {
                        let s_tok = keep_start.saturating_sub(at);
                        all_taps.extend_from_slice(
                            &taps[s_tok * self.tap_width..real * self.tap_width],
                        );
                    }
                    self.consumed += real;
                    if sections_all.is_none() {
                        self.mrope_pos += real;
                    }
                    at += real;
                }
                if prefill_end == prompt.len()
                    && let Some(next_m) = next_mrope_pos
                {
                    self.mrope_pos = next_m;
                    self.session
                        .set_mrope_delta(self.consumed.saturating_sub(self.mrope_pos));
                }
                Ok(())
            })();
            let sync_back = if res.is_ok()
                && gpu_qsa_kv
                && !qsa_hnames.is_empty()
                && let Some(Some(src_is_tail)) = last_gpu_source_is_tail
            {
                let src_graph = if src_is_tail {
                    &tail_slot.as_ref().expect("tail source").0
                } else {
                    &prefill_slot.0
                };
                if !self.verify.copy_gpu_handles_from(src_graph, &qsa_refs) {
                    Err(anyhow::anyhow!(
                        "qwen4exp(dflash): D2D sync prefill -> verify QSA/KV handles failed"
                    ))
                } else {
                    self.active_verify_bucket = VerifyBucket::Base;
                    self.kv_handles_bound = true;
                    Ok(())
                }
            } else {
                Ok(())
            };
            self.prefill = Some(prefill_slot);
            self.prefill_tail = tail_slot;
            res?;
            sync_back?;
            if rlx_ir::env::flag("RLX_DFLASH_PROF") {
                eprintln!(
                    "[rlx-dflash-prefill-buckets] prompt_len={} prefill_end={} big={}x{} tail={}x{}",
                    prompt.len(),
                    prefill_end,
                    prof_big_chunks,
                    big_chunk,
                    prof_tail_chunks,
                    tail_chunk.unwrap_or(0),
                );
            }
            self.session
                .set_chunk(self.verify_layout.clone(), self.block_size)?;
            self.handles_bound = false;
            self.bind_resident_handles()?;
            if prefill_end == prompt.len() {
                first_tok = argmax_u32(&last_logits);
                verify_from = prompt.len();
            } else {
                verify_from = prefill_end;
            }
        }
        if verify_from < prompt.len() {
            if !self.session.layout.verify_resident || self.session.chunk() != self.block_size {
                self.session
                    .set_chunk(self.verify_layout.clone(), self.block_size)?;
            }
            let hidden = self.cfg.hidden_size;
            let verify_step = self
                .burst_verify
                .as_ref()
                .map(|(_, _, c)| *c)
                .unwrap_or(self.block_size);
            let mut at = verify_from;
            while at < prompt.len() {
                prof_chunks += 1;
                let real = (prompt.len() - at).min(verify_step);
                let batch = &prompt[at..at + real];
                let start_pos = self.session.position();
                let ple_slice = ple_tokens_all.map(|p| &p[at..at + real]);
                let emb_slice = host_embeds_all.map(|e| &e[at * hidden..(at + real) * hidden]);
                let pos_slice = sections_all.map(|s| &s[at..at + real]);
                let tv = Instant::now();
                let (logits_or_toks, taps, argmax_logits) =
                    self.run_verify_chunk_batch(batch, ple_slice, emb_slice, pos_slice)?;
                prof_verify_ms += tv.elapsed().as_secs_f64() * 1e3;
                if argmax_logits {
                    first_tok = logits_or_toks[real - 1] as u32;
                } else {
                    let row_off = (real - 1) * self.cfg.vocab_size;
                    last_logits = logits_or_toks[row_off..row_off + self.cfg.vocab_size].to_vec();
                    first_tok = argmax_u32(&last_logits);
                }
                let tc = Instant::now();
                self.commit_resident(start_pos, batch)?;
                prof_commit_ms += tc.elapsed().as_secs_f64() * 1e3;
                let chunk_end = at + real;
                if chunk_end > keep_start {
                    let s_tok = keep_start.saturating_sub(at);
                    all_taps
                        .extend_from_slice(&taps[s_tok * self.tap_width..real * self.tap_width]);
                }
                at += real;
            }
            if let Some(next_m) = next_mrope_pos {
                self.mrope_pos = next_m;
                self.session
                    .set_mrope_delta(self.consumed.saturating_sub(self.mrope_pos));
            }
        }
        let total_ms = t0.elapsed().as_secs_f64() * 1e3;
        self.prefill_ms += total_ms;
        self.last_argmax_token = Some(first_tok);
        if rlx_ir::env::flag("RLX_DFLASH_PROF") {
            eprintln!(
                "[rlx-dflash-prefill-prof] prompt_len={} short_min={} verify_from={} chunks={} verify_ms={:.2} commit_ms={:.2} total_ms={:.2}",
                prompt.len(),
                short_min,
                verify_from,
                prof_chunks,
                prof_verify_ms,
                prof_commit_ms,
                total_ms,
            );
        }
        Ok((
            TargetStep {
                dists: vec![SparseDist {
                    ids: vec![first_tok],
                    probs: vec![1.0],
                }],
                taps: all_taps,
            },
            keep_start,
            (!last_logits.is_empty()).then_some(last_logits),
        ))
    }

    fn step_with_logits(
        &mut self,
        anchor: u32,
        draft: &[u32],
        need_raw_logits: bool,
    ) -> Result<(TargetStep, Option<Vec<f32>>)> {
        let t0 = Instant::now();
        let mut batch = Vec::with_capacity(1 + draft.len());
        batch.push(anchor);
        batch.extend_from_slice(draft);
        let start_pos = self.session.position();
        let (logits_or_toks, taps, argmax_logits) = self.run_verify_chunk(&batch)?;
        let vocab = self.cfg.vocab_size;
        let mut dists = Vec::with_capacity(batch.len());
        for row in 0..batch.len() {
            let tok = if argmax_logits {
                logits_or_toks[row] as u32
            } else {
                argmax_u32(&logits_or_toks[row * vocab..(row + 1) * vocab])
            };
            dists.push(SparseDist {
                ids: vec![tok],
                probs: vec![1.0],
            });
        }
        let need_taps = batch.len() * self.tap_width;
        let raw_logits = (need_raw_logits && !argmax_logits)
            .then(|| logits_or_toks[..batch.len() * vocab].to_vec());
        self.verify_ms += t0.elapsed().as_secs_f64() * 1e3;
        match self.active_verify_bucket {
            VerifyBucket::Slim => self.slim_rounds += 1,
            VerifyBucket::Base => self.base_rounds += 1,
            VerifyBucket::Burst => {}
        }
        self.last_step = Some((start_pos, batch));
        Ok((
            TargetStep {
                dists,
                taps: taps[..need_taps].to_vec(),
            },
            raw_logits,
        ))
    }
}

impl DflashTarget for Qwen4DflashTarget {
    fn tap_dim(&self) -> usize {
        self.tap_width
    }

    fn prefill(&mut self, prompt: &[u32]) -> Result<TargetStep> {
        Ok(self.prefill_impl(prompt, None)?.0)
    }

    fn step(&mut self, anchor: u32, draft: &[u32]) -> Result<TargetStep> {
        Ok(self.step_with_logits(anchor, draft, false)?.0)
    }

    fn rollback(&mut self, keep: usize) -> Result<()> {
        let t0 = Instant::now();
        let (start_pos, batch) = self
            .last_step
            .take()
            .context("qwen4exp(dflash): rollback called without a preceding step")?;
        let commit = keep + 1;
        if commit > batch.len() {
            bail!(
                "qwen4exp(dflash): rollback keep={keep} exceeds last batch len {}",
                batch.len()
            );
        }
        self.commit_resident(start_pos, &batch[..commit])?;
        self.commit_ms += t0.elapsed().as_secs_f64() * 1e3;
        Ok(())
    }
}

/// Minimal-activation remote DFlash2 drafter interface.
///
/// Tap activations are packed as IEEE-754 F16 bytes (`rows * tap_dim * 2` B =
/// `20 KiB` per committed row for Qwen4-35B-A3B) before crossing the wire.
pub trait RemoteDflashBackend: Send {
    fn n_past(&self) -> usize;
    fn reset(&mut self) -> Result<()>;
    fn skip_past(&mut self, n: usize) -> Result<()>;
    fn inject_f16(&mut self, rows: usize, tap_dim: usize, f16_bytes: &[u8]) -> Result<()>;
    fn propose(&mut self, anchor: u32) -> Result<Vec<u32>>;
    fn record_history(&mut self, tokens: &[u32]);
    fn notify_accepted(&mut self, drafted: usize, accepted: usize);
    fn inject_and_propose_f16(
        &mut self,
        rows: usize,
        tap_dim: usize,
        f16_bytes: &[u8],
        committed: &[u32],
        drafted: usize,
        accepted: usize,
        next_anchor: u32,
    ) -> Result<Vec<u32>> {
        self.inject_f16(rows, tap_dim, f16_bytes)?;
        self.record_history(committed);
        self.notify_accepted(drafted, accepted);
        self.propose(next_anchor)
    }
    fn log_request_summary(&self) {}
}

#[inline]
pub fn pack_taps_f32_to_f16_bytes(taps: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(taps.len() * 2);
    for &v in taps {
        out.extend_from_slice(&half::f16::from_f32(v).to_le_bytes());
    }
    out
}

#[inline]
pub fn unpack_taps_f16_bytes_to_f32(bytes: &[u8]) -> Result<Vec<f32>> {
    if !bytes.len().is_multiple_of(2) {
        bail!("dflash f16 tap buffer length {} is not even", bytes.len());
    }
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for ch in bytes.chunks_exact(2) {
        out.push(half::f16::from_le_bytes([ch[0], ch[1]]).to_f32());
    }
    Ok(out)
}

enum DrafterImpl {
    Local(DflashDrafter),
    Remote(Box<dyn RemoteDflashBackend>),
}

impl DrafterImpl {
    fn n_past(&self) -> usize {
        match self {
            Self::Local(d) => d.n_past(),
            Self::Remote(r) => r.n_past(),
        }
    }

    fn reset(&mut self) -> Result<()> {
        match self {
            Self::Local(d) => {
                d.reset();
                Ok(())
            }
            Self::Remote(r) => r.reset(),
        }
    }

    fn skip_past(&mut self, n: usize) -> Result<()> {
        match self {
            Self::Local(d) => {
                d.skip_past(n);
                Ok(())
            }
            Self::Remote(r) => r.skip_past(n),
        }
    }

    fn inject(&mut self, taps: &[f32], tap_dim: usize) -> Result<()> {
        match self {
            Self::Local(d) => d.inject(taps),
            Self::Remote(r) => {
                if taps.is_empty() {
                    return Ok(());
                }
                if tap_dim == 0 || !taps.len().is_multiple_of(tap_dim) {
                    bail!(
                        "dflash remote: taps len {} not divisible by tap_dim {tap_dim}",
                        taps.len()
                    );
                }
                let rows = taps.len() / tap_dim;
                let f16_bytes = pack_taps_f32_to_f16_bytes(taps);
                r.inject_f16(rows, tap_dim, &f16_bytes)
            }
        }
    }

    fn propose(&mut self, anchor: u32) -> Result<Vec<u32>> {
        match self {
            Self::Local(d) => d.propose(anchor).map(|(toks, _)| toks),
            Self::Remote(r) => r.propose(anchor),
        }
    }

    fn record_history(&mut self, tokens: &[u32]) {
        match self {
            Self::Local(d) => d.record_history(tokens),
            Self::Remote(r) => r.record_history(tokens),
        }
    }

    fn notify_accepted(&mut self, drafted: usize, accepted: usize) {
        match self {
            Self::Local(d) => d.notify_accepted(drafted, accepted),
            Self::Remote(r) => r.notify_accepted(drafted, accepted),
        }
    }

    fn is_remote(&self) -> bool {
        matches!(self, Self::Remote(_))
    }

    fn inject_and_propose(
        &mut self,
        taps: &[f32],
        tap_dim: usize,
        committed: &[u32],
        drafted: usize,
        accepted: usize,
        next_anchor: u32,
    ) -> Result<Vec<u32>> {
        match self {
            Self::Local(d) => {
                d.inject(taps)?;
                d.record_history(committed);
                d.notify_accepted(drafted, accepted);
                d.propose(next_anchor).map(|(toks, _)| toks)
            }
            Self::Remote(r) => {
                if taps.is_empty() {
                    r.record_history(committed);
                    r.notify_accepted(drafted, accepted);
                    return r.propose(next_anchor);
                }
                if tap_dim == 0 || !taps.len().is_multiple_of(tap_dim) {
                    bail!(
                        "dflash remote: taps len {} not divisible by tap_dim {tap_dim}",
                        taps.len()
                    );
                }
                let rows = taps.len() / tap_dim;
                let f16_bytes = pack_taps_f32_to_f16_bytes(taps);
                r.inject_and_propose_f16(
                    rows,
                    tap_dim,
                    &f16_bytes,
                    committed,
                    drafted,
                    accepted,
                    next_anchor,
                )
            }
        }
    }

    fn log_request_summary(&self) {
        if let Self::Remote(r) = self {
            r.log_request_summary();
        }
    }

    fn export_session_state(&self) -> Option<DflashDrafterState> {
        match self {
            Self::Local(d) => d.export_session_state(),
            Self::Remote(_) => None,
        }
    }

    fn restore_session_state(&mut self, state: &DflashDrafterState) -> bool {
        match self {
            Self::Local(d) => d.restore_session_state(state),
            Self::Remote(_) => false,
        }
    }
}

enum DrafterRestoreWork<'a> {
    Full(DflashDrafterState),
    TargetTaps(&'a [f32]),
    TargetTapsOwned(Vec<f32>),
    TargetCold,
}

fn run_drafter_restore(
    drafter: &mut DrafterImpl,
    plan: DrafterRestoreWork<'_>,
    tokens: &[u32],
    cap: usize,
    dflash_window: Option<usize>,
    tap_width: usize,
    prof: bool,
) -> Option<(&'static str, f64)> {
    match plan {
        DrafterRestoreWork::Full(state) => {
            if !drafter.restore_session_state(&state) {
                return None;
            }
            Some(("full", 0.0))
        }
        DrafterRestoreWork::TargetTaps(taps) => seed_drafter_taps(
            drafter,
            taps,
            tokens,
            cap,
            dflash_window,
            tap_width,
            prof,
        ),
        DrafterRestoreWork::TargetTapsOwned(ref taps) => seed_drafter_taps(
            drafter,
            taps,
            tokens,
            cap,
            dflash_window,
            tap_width,
            prof,
        ),
        DrafterRestoreWork::TargetCold => {
            if drafter.reset().is_err() {
                return None;
            }
            drafter.record_history(tokens);
            Some(("target_cold", 0.0))
        }
    }
}

fn seed_drafter_taps(
    drafter: &mut DrafterImpl,
    taps: &[f32],
    tokens: &[u32],
    cap: usize,
    dflash_window: Option<usize>,
    tap_width: usize,
    prof: bool,
) -> Option<(&'static str, f64)> {
    let td = Instant::now();
    let t_reset = prof.then(Instant::now);
    if drafter.reset().is_err() {
        return None;
    }
    let reset_ms = t_reset.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);
    let rows = taps.len() / tap_width;
    let max_rows = dflash_window.unwrap_or(cap).min(cap);
    let keep = rows.min(max_rows);
    let skip_rows = rows.saturating_sub(keep);
    let slice = &taps[skip_rows * tap_width..];
    let t_inj = prof.then(Instant::now);
    if keep > 0 && drafter.inject(slice, tap_width).is_err() {
        return None;
    }
    let inject_ms = t_inj.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);
    let t_hist = prof.then(Instant::now);
    drafter.record_history(tokens);
    let hist_ms = t_hist.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);
    let seed_ms = if prof {
        let elapsed = td.elapsed().as_secs_f64() * 1e3;
        if rlx_ir::env::flag("RLX_DFLASH_TAP_AUDIT") {
            let (mut nonfinite, mut subnormal) = (0usize, 0usize);
            for &v in slice {
                if !v.is_finite() {
                    nonfinite += 1;
                } else if v != 0.0 && v.abs() < 1e-30 {
                    subnormal += 1;
                }
            }
            eprintln!(
                "[rlx-dflash-tap-seed-prof] rows={rows} keep={keep} tap_width={tap_width} reset_ms={reset_ms:.2} inject_ms={inject_ms:.2} hist_ms={hist_ms:.2} nonfinite={nonfinite} subnormal={subnormal}"
            );
        } else {
            eprintln!(
                "[rlx-dflash-tap-seed-prof] rows={rows} keep={keep} tap_width={tap_width} reset_ms={reset_ms:.2} inject_ms={inject_ms:.2} hist_ms={hist_ms:.2}"
            );
        }
        elapsed
    } else {
        0.0
    };
    Some(("target_taps", seed_ms))
}

fn bind_verify_handles_from_parts(
    target: &mut Qwen4DflashTarget,
    gpu_gdn_conv: &[&[f32]],
    gdn_scan: &[&[f32]],
    gdn_ring: &[Option<&[f32]>],
    ple_conv: &[&[f32]],
) -> bool {
    for ai in 0..target.names.attn.len() {
        let (k_buf, v_buf) = target.session.attn_cache(ai);
        if !target.verify.bind_gpu_handle(&target.names.attn[ai][0], k_buf)
            || !target.verify.bind_gpu_handle(&target.names.attn[ai][1], v_buf)
        {
            return false;
        }
    }
    let gdn_ring_stride =
        2 * target.cfg.n_v_heads() * target.cfg.ssm_state_size + target.cfg.n_v_heads();
    let mut zero_gdn_ring: Option<Vec<f32>> = None;
    for gi in 0..target.names.gdn.len() {
        if !target
            .verify
            .bind_gpu_handle(&target.names.gdn[gi][0], gpu_gdn_conv[gi])
            || !target
                .verify
                .bind_gpu_handle(&target.names.gdn[gi][1], gdn_scan[gi])
        {
            return false;
        }
        if target.verify_layout.lazy_gdn_ring {
            let bound = match gdn_ring[gi] {
                Some(ring) => target
                    .verify
                    .bind_gpu_handle(&target.names.gdn_ring[gi], ring),
                None => {
                    target
                        .verify
                        .bind_gpu_handle_zeroed(&target.names.gdn_ring[gi])
                        || {
                            let zeros = zero_gdn_ring.get_or_insert_with(|| {
                                vec![0.0f32; GDN_SCAN_RING_SLOTS * gdn_ring_stride]
                            });
                            target
                                .verify
                                .bind_gpu_handle(&target.names.gdn_ring[gi], zeros)
                        }
                }
            };
            if !bound {
                return false;
            }
        }
    }
    for pi in 0..target.names.ple.len() {
        if !target
            .verify
            .bind_gpu_handle(&target.names.ple[pi], ple_conv[pi])
        {
            return false;
        }
    }
    true
}

/// Integrated Qwen4Exp + DFlash2 speculative decoding runner.
pub struct Qwen4DflashRunner {
    drafter: DrafterImpl,
    target: Qwen4DflashTarget,
    target_layers: Vec<usize>,
    tap_shift: usize,
    capture_layers: Vec<usize>,
}

fn resolve_dflash_cfg_path(dflash_path: &Path) -> Result<PathBuf> {
    if dflash_path.is_dir() {
        let cfg = dflash_path.join("config.json");
        if !cfg.is_file() {
            bail!("qwen4exp(dflash): expected config.json inside {dflash_path:?}");
        }
        return Ok(cfg);
    }
    if dflash_path.extension().and_then(|e| e.to_str()) == Some("json") && dflash_path.is_file() {
        return Ok(dflash_path.to_path_buf());
    }
    let parent = dflash_path
        .parent()
        .context("qwen4exp(dflash): weights path has no parent directory")?;
    let cfg = parent.join("config.json");
    if !cfg.is_file() {
        bail!("qwen4exp(dflash): config.json not found beside {dflash_path:?}");
    }
    Ok(cfg)
}

fn resolve_dflash_paths(dflash_path: &Path) -> Result<(PathBuf, PathBuf)> {
    if dflash_path.is_dir() {
        let cfg = dflash_path.join("config.json");
        let weights = dflash_path.join("model.safetensors");
        if !cfg.is_file() || !weights.is_file() {
            bail!(
                "qwen4exp(dflash): expected config.json and model.safetensors inside {dflash_path:?}"
            );
        }
        return Ok((cfg, weights));
    }
    let parent = dflash_path
        .parent()
        .context("qwen4exp(dflash): weights path has no parent directory")?;
    let cfg = parent.join("config.json");
    if !cfg.is_file() {
        bail!("qwen4exp(dflash): config.json not found beside {dflash_path:?}");
    }
    Ok((cfg, dflash_path.to_path_buf()))
}

fn is_env_truthy(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| {
        let trimmed = v.trim();
        trimmed == "1" || trimmed.eq_ignore_ascii_case("true") || trimmed.eq_ignore_ascii_case("on")
    })
}

fn qwen4_dflash_burst_enabled(burst_env: Option<&str>, no_burst_env: Option<&str>) -> bool {
    is_env_truthy(burst_env) && !is_env_truthy(no_burst_env)
}

/// Open a lightweight standalone [`DflashDrafter`] (for `--dflash-worker` RDMA drafting).
/// Loads only the 754 MB DFlash2 checkpoint plus shared `token_embd`/`lm_head` from
/// `target_weights` without compiling or allocating the 35B MoE target layers.
pub fn open_standalone_drafter(
    dflash_path: impl AsRef<Path>,
    target_weights: impl AsRef<Path>,
    device: rlx_runtime::Device,
    cap: usize,
    host_embed: bool,
) -> Result<DflashDrafter> {
    let dflash = dflash_path.as_ref();
    let gguf = target_weights.as_ref();
    let (cfg_path, weights_path) = resolve_dflash_paths(dflash)?;
    let dflash_json: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(&cfg_path)
            .with_context(|| format!("qwen4exp(dflash worker): reading {cfg_path:?}"))?,
    )
    .with_context(|| format!("qwen4exp(dflash worker): parsing {cfg_path:?}"))?;
    let dflash_cfg = DflashConfig::from_hf_json(&dflash_json)?;
    let cfg = Qwen4ExpConfig::from_gguf_path(gguf)
        .with_context(|| format!("qwen4exp(dflash worker): reading GGUF metadata from {gguf:?}"))?;

    let mut drafter_opts = DrafterOptions {
        device,
        max_context: 0,
        min_bucket: 0,
        host_embed,
        ..Default::default()
    };
    let enable_burst = qwen4_dflash_burst_enabled(
        std::env::var("RLX_DFLASH_BURST").ok().as_deref(),
        std::env::var("RLX_DFLASH_NO_BURST").ok().as_deref(),
    );
    if !enable_burst {
        drafter_opts.max_block_size = 0;
    }
    let eff_cap = if cap == 0 { cfg.indexer_budget } else { cap };
    let dflash_window = dflash_cfg.sliding_window;
    drafter_opts.max_context = eff_cap;
    drafter_opts.min_bucket = if let Some(w) = dflash_window
        && eff_cap > w
    {
        w
    } else if let Some(raw_min) = rlx_ir::env::var("RLX_DFLASH_MIN_BUCKET")
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
    {
        raw_min.min(eff_cap)
    } else if device == rlx_runtime::Device::Metal
        && host_embed
        && dflash_window.is_none_or(|w| eff_cap <= w)
    {
        256usize.min(eff_cap)
    } else {
        eff_cap
    };

    let scope = next_param_scope(gguf);
    let embed_host = if host_embed {
        let mut owned_emb_loader = rlx_core::weight_loader::load_from_path(path_str(gguf)?)?;
        let (emb, _) = with_weight_source(&cfg, owned_emb_loader.as_mut(), true, |src| {
            src.take(EMBED_KEY, false)
        })?;
        Some(Arc::new(emb))
    } else {
        None
    };
    let mut drafter = {
        let target_loader = rlx_core::weight_loader::load_from_path(path_str(gguf)?)?;
        let draft_loader = rlx_core::weight_loader::load_from_path(path_str(&weights_path)?)?;
        let mut hf_loader = HfDflashLoader::new(draft_loader, Some(target_loader));
        rlx_runtime::with_param_sharing_scope(&scope, || {
            DflashDrafter::new(dflash_cfg, &mut hf_loader, drafter_opts)
        })?
    };
    if let Some(emb) = embed_host.as_ref() {
        drafter.set_host_embed(Arc::clone(emb));
    } else if !drafter.missing_shared().is_empty() {
        let missing: Vec<String> = drafter.missing_shared().to_vec();
        let mut shared_loader = rlx_core::weight_loader::load_from_path(path_str(gguf)?)?;
        for name in missing {
            let transpose = name == "output.weight";
            let (tensor, _) = with_weight_source(&cfg, shared_loader.as_mut(), true, |src| {
                src.take(&name, transpose)
            })?;
            drafter.set_shared_param(&name, &tensor)?;
        }
    }
    Ok(drafter)
}

impl Qwen4DflashRunner {
    pub fn open(
        gguf_path: impl AsRef<Path>,
        dflash_path: impl AsRef<Path>,
        opts: RunnerOptions,
    ) -> Result<Self> {
        Self::open_impl(gguf_path.as_ref(), dflash_path.as_ref(), opts, None)
    }

    pub fn open_with_remote_drafter(
        gguf_path: impl AsRef<Path>,
        dflash_cfg_path: impl AsRef<Path>,
        opts: RunnerOptions,
        remote: Box<dyn RemoteDflashBackend>,
    ) -> Result<Self> {
        Self::open_impl(
            gguf_path.as_ref(),
            dflash_cfg_path.as_ref(),
            opts,
            Some(remote),
        )
    }

    fn open_impl(
        gguf: &Path,
        dflash: &Path,
        opts: RunnerOptions,
        remote_drafter: Option<Box<dyn RemoteDflashBackend>>,
    ) -> Result<Self> {
        let (cfg_path, maybe_weights_path) = if remote_drafter.is_some() {
            (resolve_dflash_cfg_path(dflash)?, None)
        } else {
            let (c, w) = resolve_dflash_paths(dflash)?;
            (c, Some(w))
        };
        let dflash_json: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(&cfg_path)
                .with_context(|| format!("qwen4exp(dflash): reading {cfg_path:?}"))?,
        )
        .with_context(|| format!("qwen4exp(dflash): parsing {cfg_path:?}"))?;
        let dflash_cfg = DflashConfig::from_hf_json(&dflash_json)?;
        let target_layers = dflash_cfg.target_layers.clone();

        let tap_shift: usize = std::env::var("RLX_DFLASH_TAP_SHIFT")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(1);
        let cfg = Qwen4ExpConfig::from_gguf_path(gguf)
            .with_context(|| format!("qwen4exp(dflash): reading GGUF metadata from {gguf:?}"))?;
        let capture_layers: Vec<usize> = dflash_cfg
            .target_layers
            .iter()
            .map(|&l| l + tap_shift)
            .collect();
        for &l in &capture_layers {
            if l > cfg.num_hidden_layers {
                bail!(
                    "qwen4exp(dflash): capture layer {l} (tap_shift={tap_shift}) > num_hidden_layers {}",
                    cfg.num_hidden_layers
                );
            }
        }
        let tap_sources: Vec<(usize, usize, &'static str)> = dflash_cfg
            .target_layers
            .iter()
            .zip(capture_layers.iter())
            .map(|(&l, &tl)| {
                let src = if tl == cfg.num_hidden_layers {
                    "output_hc.mixed"
                } else {
                    "gates.mixed"
                };
                (l, tl, src)
            })
            .collect();
        eprintln!("[rlx-qwen4exp(dflash)] tap_shift={tap_shift} tap_sources={tap_sources:?}");

        let block_size = dflash_cfg.block_size;
        let mut drafter_opts = DrafterOptions {
            device: opts.device,
            max_context: 0,
            min_bucket: 0,
            host_embed: opts.host_embed,
            ..Default::default()
        };
        // `burst_verify` (B=8->16) diverged on live ROCm greedy decode even under
        // `RLX_DFLASH_NO_LAZY_GDN=1` and `RLX_ROCM_EXEC=eager`, whereas `B=8` matched
        // AR bit-for-bit at AL=7.5 / 92.9% acceptance while saving ~1.5 GiB VRAM and
        // ~80s cold graph compile; set `RLX_DFLASH_BURST=1` to opt into burst debugging.
        let enable_burst = qwen4_dflash_burst_enabled(
            std::env::var("RLX_DFLASH_BURST").ok().as_deref(),
            std::env::var("RLX_DFLASH_NO_BURST").ok().as_deref(),
        );
        if !enable_burst {
            drafter_opts.max_block_size = 0;
        }
        let burst_block = drafter_opts.max_block_size.max(block_size);
        let max_chunk = if opts.prefill_chunk > 1 {
            burst_block.max(opts.prefill_chunk)
        } else {
            burst_block
        };
        let raw_cap = if opts.cap == 0 {
            cfg.indexer_budget
        } else {
            opts.cap
        };
        let qsa_long_ctx = opts.qsa_long_ctx || raw_cap > cfg.indexer_budget;
        let cap = if qsa_long_ctx {
            raw_cap
        } else {
            let max_cap_for_budget = cfg.indexer_budget.saturating_sub(max_chunk);
            if raw_cap > max_cap_for_budget {
                eprintln!(
                    "[rlx-qwen4exp(dflash)] clamping cap={raw_cap} -> {max_cap_for_budget} for max_chunk={max_chunk} (burst_block={burst_block}, indexer_budget={})",
                    cfg.indexer_budget
                );
                max_cap_for_budget
            } else {
                raw_cap
            }
        };
        let dflash_window = dflash_cfg.sliding_window;
        drafter_opts.max_context = cap;
        drafter_opts.min_bucket = if let Some(w) = dflash_window
            && cap > w
        {
            w
        } else if let Some(raw_min) = rlx_ir::env::var("RLX_DFLASH_MIN_BUCKET")
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&v| v > 0)
        {
            raw_min.min(cap)
        } else if opts.device == rlx_runtime::Device::Metal
            && opts.host_embed
            && dflash_window.is_none_or(|w| cap <= w)
        {
            256usize.min(cap)
        } else {
            cap
        };
        let scope = next_param_scope(gguf);
        let fused = crate::common::qwen4_fused_ops_for(opts.device);
        let rocm_fused = crate::common::qwen4_rocm_fused_ops_for(opts.device);
        let gpu_qsa_kv = crate::common::qwen4_gpu_qsa_kv_for(opts.device);

        let mut target_loader = rlx_core::weight_loader::load_from_path(path_str(gguf)?)?;

        let (
            embed_host,
            verify_compiled,
            verify_layout,
            prefill,
            prefill_tail,
            slim_verify,
            burst_verify,
        ) = {
            let mut shared_target = SharedPackedLoader::new(target_loader.as_mut());

            let embed_host = if opts.host_embed {
                let mut owned_emb_loader;
                let loader_ref: &mut dyn rlx_core::weight_loader::WeightLoader = if opts.packed {
                    &mut shared_target
                } else {
                    owned_emb_loader = rlx_core::weight_loader::load_from_path(path_str(gguf)?)?;
                    owned_emb_loader.as_mut()
                };
                let (emb, _) = with_weight_source(&cfg, loader_ref, opts.packed, |src| {
                    src.take(EMBED_KEY, false)
                })?;
                Some(Arc::new(emb))
            } else {
                None
            };

            let use_lazy_gdn = (rocm_fused || opts.device == rlx_runtime::Device::Metal)
                && !rlx_ir::env::flag("RLX_QWEN4_NO_LAZY_GDN");
            let use_gpu_argmax = (rocm_fused || opts.device == rlx_runtime::Device::Metal)
                && !rlx_ir::env::flag("RLX_QWEN4_NO_GPU_ARGMAX");
            let verify_opts = DecodeStepOpts {
                host_embed: opts.host_embed,
                resident_kv: true,
                resident_conv: true,
                verify_resident: true,
                lazy_gdn_ring: use_lazy_gdn,
                argmax_logits: use_gpu_argmax,
                last_row_logits: false,
                tap_layers: capture_layers.clone(),
                qsa_long_ctx,
                kv_quant: opts.kv_quant,
            };
            let mut owned_verify_loader;
            let verify_loader_ref: &mut dyn rlx_core::weight_loader::WeightLoader = if opts.packed {
                &mut shared_target
            } else {
                owned_verify_loader = rlx_core::weight_loader::load_from_path(path_str(gguf)?)?;
                owned_verify_loader.as_mut()
            };
            let (verify_built, verify_layout) =
                with_weight_source(&cfg, verify_loader_ref, opts.packed, |src| {
                    build_qwen4exp_step_flow_with_gpu_ops(
                        &cfg,
                        src,
                        cap,
                        block_size,
                        OutputKind::Logits,
                        ScanState::Portable,
                        verify_opts.clone(),
                        fused,
                        rocm_fused,
                        gpu_qsa_kv,
                    )
                })?;
            let verify_compiled = rlx_runtime::with_param_sharing_scope(&scope, || {
                compile_built(verify_built, opts.device)
            })?;

            let mut compile_prefill_bucket =
                |chunk: usize| -> Result<(CompiledGraph, DecodeLayout, usize)> {
                    let pre_opts = DecodeStepOpts {
                        host_embed: opts.host_embed,
                        resident_kv: false,
                        resident_conv: false,
                        verify_resident: false,
                        lazy_gdn_ring: false,
                        argmax_logits: false,
                        last_row_logits: true,
                        tap_layers: capture_layers.clone(),
                        qsa_long_ctx,
                        kv_quant: opts.kv_quant,
                    };
                    let mut owned_pre_loader;
                    let pre_loader_ref: &mut dyn rlx_core::weight_loader::WeightLoader =
                        if opts.packed {
                            &mut shared_target
                        } else {
                            owned_pre_loader =
                                rlx_core::weight_loader::load_from_path(path_str(gguf)?)?;
                            owned_pre_loader.as_mut()
                        };
                    let (pre_built, pre_layout) =
                        with_weight_source(&cfg, pre_loader_ref, opts.packed, |src| {
                            build_qwen4exp_step_flow_with_gpu_ops(
                                &cfg,
                                src,
                                cap,
                                chunk,
                                OutputKind::Logits,
                                ScanState::Portable,
                                pre_opts,
                                fused,
                                rocm_fused,
                                gpu_qsa_kv,
                            )
                        })?;
                    let pre_compiled = rlx_runtime::with_param_sharing_scope(&scope, || {
                        compile_built(pre_built, opts.device)
                    })?;
                    Ok((pre_compiled, pre_layout, chunk))
                };

            let prefill = if opts.prefill_chunk > 1 {
                Some(compile_prefill_bucket(opts.prefill_chunk)?)
            } else {
                None
            };
            let tail_chunk_cfg = rlx_ir::env::var("RLX_DFLASH_PREFILL_TAIL_CHUNK")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(128);
            let prefill_tail = if opts.prefill_chunk > tail_chunk_cfg && tail_chunk_cfg > 1 {
                Some(compile_prefill_bucket(tail_chunk_cfg)?)
            } else {
                None
            };

            let adaptive_m_on = rlx_ir::env::flag("RLX_DFLASH_ADAPTIVE_M")
                || rlx_ir::env::flag("RLX_DFLASH_SLIM_VERIFY");
            let slim_verify = if adaptive_m_on && block_size >= 8 {
                let slim_chunk = 4usize;
                let mut owned_slim_loader;
                let slim_loader_ref: &mut dyn rlx_core::weight_loader::WeightLoader = if opts.packed
                {
                    &mut shared_target
                } else {
                    owned_slim_loader = rlx_core::weight_loader::load_from_path(path_str(gguf)?)?;
                    owned_slim_loader.as_mut()
                };
                let (s_built, s_layout) =
                    with_weight_source(&cfg, slim_loader_ref, opts.packed, |src| {
                        build_qwen4exp_step_flow_with_gpu_ops(
                            &cfg,
                            src,
                            cap,
                            slim_chunk,
                            OutputKind::Logits,
                            ScanState::Portable,
                            verify_opts.clone(),
                            fused,
                            rocm_fused,
                            gpu_qsa_kv,
                        )
                    })?;
                let s_compiled = rlx_runtime::with_param_sharing_scope(&scope, || {
                    compile_built(s_built, opts.device)
                })?;
                Some((s_compiled, s_layout, slim_chunk))
            } else {
                None
            };

            let burst_verify = if burst_block > block_size {
                let mut owned_burst_loader;
                let burst_loader_ref: &mut dyn rlx_core::weight_loader::WeightLoader = if opts
                    .packed
                {
                    &mut shared_target
                } else {
                    owned_burst_loader = rlx_core::weight_loader::load_from_path(path_str(gguf)?)?;
                    owned_burst_loader.as_mut()
                };
                let (b_built, b_layout) =
                    with_weight_source(&cfg, burst_loader_ref, opts.packed, |src| {
                        build_qwen4exp_step_flow_with_gpu_ops(
                            &cfg,
                            src,
                            cap,
                            burst_block,
                            OutputKind::Logits,
                            ScanState::Portable,
                            verify_opts.clone(),
                            fused,
                            rocm_fused,
                            gpu_qsa_kv,
                        )
                    })?;
                let b_compiled = rlx_runtime::with_param_sharing_scope(&scope, || {
                    compile_built(b_built, opts.device)
                })?;
                Some((b_compiled, b_layout, burst_block))
            } else {
                None
            };

            (
                embed_host,
                verify_compiled,
                verify_layout,
                prefill,
                prefill_tail,
                slim_verify,
                burst_verify,
            )
        };

        let drafter = match remote_drafter {
            Some(remote) => DrafterImpl::Remote(remote),
            None => {
                let weights_path = maybe_weights_path.expect("local drafter weights path");
                let draft_loader = rlx_core::weight_loader::load_from_path(path_str(&weights_path)?)?;
                let mut hf_loader = HfDflashLoader::new(draft_loader, Some(target_loader));
                let mut local = rlx_runtime::with_param_sharing_scope(&scope, || {
                    DflashDrafter::new(dflash_cfg, &mut hf_loader, drafter_opts)
                })?;
                if let Some(emb) = embed_host.as_ref() {
                    local.set_host_embed(Arc::clone(emb));
                } else if !local.missing_shared().is_empty() {
                    let missing: Vec<String> = local.missing_shared().to_vec();
                    let mut shared_loader = rlx_core::weight_loader::load_from_path(path_str(gguf)?)?;
                    for name in missing {
                        let transpose = name == "output.weight";
                        let (tensor, _) =
                            with_weight_source(&cfg, shared_loader.as_mut(), true, |src| {
                                src.take(&name, transpose)
                            })?;
                        local.set_shared_param(&name, &tensor)?;
                    }
                }
                DrafterImpl::Local(local)
            }
        };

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

        let session_layout = prefill
            .as_ref()
            .map(|(_, l, _)| l.clone())
            .unwrap_or_else(|| verify_layout.clone());
        let session_chunk = prefill.as_ref().map(|(_, _, c)| *c).unwrap_or(block_size);
        let session = DecodeSession::with_chunk(&cfg, session_layout, cap, session_chunk);
        let names = DecodeNames::new(&cfg);
        let tap_width = verify_layout.tap_width;
        let mut resident_handle_names = Vec::new();
        for ai in 0..names.attn.len() {
            if verify_layout.kv_quant == KvQuantMode::Int8 {
                resident_handle_names.push(names.attn_q[ai][0].clone());
                resident_handle_names.push(names.attn_q[ai][1].clone());
                resident_handle_names.push(names.attn_scale[ai][0].clone());
                resident_handle_names.push(names.attn_scale[ai][1].clone());
            } else {
                resident_handle_names.push(names.attn[ai][0].clone());
                resident_handle_names.push(names.attn[ai][1].clone());
            }
            if verify_layout.qsa_long_ctx {
                resident_handle_names.push(names.idx_pooled[ai].clone());
                resident_handle_names.push(names.idx_tail[ai].clone());
            }
        }
        for (gi, g) in names.gdn.iter().enumerate() {
            resident_handle_names.push(g[0].clone());
            resident_handle_names.push(g[1].clone());
            if verify_layout.lazy_gdn_ring {
                resident_handle_names.push(names.gdn_ring[gi].clone());
            }
        }
        for p in &names.ple {
            resident_handle_names.push(p.clone());
        }

        let gdn_conv_write = cfg.ssm_conv_kernel - 1;
        let max_verify_chunk = burst_verify
            .as_ref()
            .map(|(_, _, c)| *c)
            .unwrap_or(block_size);
        Ok(Self {
            drafter,
            target: Qwen4DflashTarget {
                cfg,
                cap,
                block_size,
                tap_width,
                names,
                session,
                verify: verify_compiled,
                verify_layout,
                slim_verify,
                burst_verify,
                active_verify_bucket: VerifyBucket::Base,
                resident_handle_names,
                prefill,
                prefill_tail,
                ple,
                ple_modules,
                ple_hashes,
                embed_host,
                device: opts.device,
                consumed: 0,
                mrope_pos: 0,
                tokens: Vec::new(),
                handles_bound: false,
                kv_handles_bound: false,
                host_session_stale: false,
                prefill_handles_prepared: false,
                prefill_tail_handles_prepared: false,
                dflash_window,
                gdn_conv_write,
                gdn_state_base: 0,
                gdn_unflushed: 0,
                gdn_ring_ctrl: [0.0; 5],
                verify_toks: vec![0; max_verify_chunk],
                verify_ids: vec![0.0; max_verify_chunk],
                verify_pos: vec![[0; 4]; max_verify_chunk],
                last_step: None,
                last_argmax_token: None,
                prefill_ms: 0.0,
                verify_ms: 0.0,
                commit_ms: 0.0,
                bucket_switches: 0,
                bucket_switch_ms: 0.0,
                slim_rounds: 0,
                base_rounds: 0,
            },
            target_layers,
            tap_shift,
            capture_layers,
        })
    }

    /// Construct a [`Qwen4DflashRunner`] directly from in-memory weight sources
    /// (intended for deterministic synthetic tests and custom embedding harnesses).
    pub fn from_sources(
        cfg: Qwen4ExpConfig,
        target_src: &mut dyn rlx_flow::WeightSource,
        dflash_cfg: DflashConfig,
        dflash_weights: &mut dyn rlx_core::weight_loader::WeightLoader,
        ple: Option<Box<dyn PleRowSource + Send>>,
        opts: RunnerOptions,
        tap_shift: usize,
    ) -> Result<Self> {
        let target_layers = dflash_cfg.target_layers.clone();
        let capture_layers: Vec<usize> = target_layers.iter().map(|&l| l + tap_shift).collect();
        for &l in &capture_layers {
            if l > cfg.num_hidden_layers {
                bail!(
                    "qwen4exp(dflash): capture layer {l} (tap_shift={tap_shift}) > num_hidden_layers {}",
                    cfg.num_hidden_layers
                );
            }
        }
        let block_size = dflash_cfg.block_size;
        let raw_cap = if opts.cap == 0 {
            cfg.indexer_budget
        } else {
            opts.cap
        };
        let qsa_long_ctx = opts.qsa_long_ctx || raw_cap > cfg.indexer_budget;
        let max_chunk = opts.prefill_chunk.max(block_size);
        let cap = if qsa_long_ctx {
            raw_cap
        } else {
            raw_cap.min(cfg.indexer_budget.saturating_sub(max_chunk).max(block_size))
        };
        let dflash_window = dflash_cfg.sliding_window;
        let mut drafter_opts = DrafterOptions {
            device: opts.device,
            max_context: cap,
            min_bucket: dflash_window.filter(|&w| cap > w).unwrap_or(cap),
            host_embed: false,
            max_block_size: 0,
            ..Default::default()
        };
        drafter_opts.min_bucket = drafter_opts.min_bucket.max(1).min(cap);

        let verify_opts = DecodeStepOpts {
            host_embed: false,
            resident_kv: true,
            resident_conv: true,
            verify_resident: true,
            lazy_gdn_ring: false,
            argmax_logits: false,
            last_row_logits: false,
            tap_layers: capture_layers.clone(),
            qsa_long_ctx,
            kv_quant: opts.kv_quant,
        };
        let gpu_qsa_kv = crate::common::qwen4_gpu_qsa_kv_for(opts.device);
        let (verify_built, verify_layout) = build_qwen4exp_step_flow_with_gpu_ops(
            &cfg,
            target_src,
            cap,
            block_size,
            OutputKind::Logits,
            ScanState::Portable,
            verify_opts,
            false,
            false,
            gpu_qsa_kv,
        )?;
        let verify_compiled = compile_built(verify_built, opts.device)?;
        let drafter = DrafterImpl::Local(DflashDrafter::new(dflash_cfg, dflash_weights, drafter_opts)?);
        let ple_modules: Vec<usize> = (0..cfg.num_hidden_layers)
            .filter_map(|l| cfg.ple_layer_index(l))
            .collect();
        let ple_hashes: Vec<PleHash> = ple_modules
            .iter()
            .map(|&idx| PleHash::derive(&cfg, idx))
            .collect();
        let session = DecodeSession::with_chunk(&cfg, verify_layout.clone(), cap, block_size);
        let names = DecodeNames::new(&cfg);
        let tap_width = verify_layout.tap_width;
        let mut resident_handle_names = Vec::new();
        for ai in 0..names.attn.len() {
            resident_handle_names.push(names.attn[ai][0].clone());
            resident_handle_names.push(names.attn[ai][1].clone());
        }
        for g in &names.gdn {
            resident_handle_names.push(g[0].clone());
            resident_handle_names.push(g[1].clone());
        }
        for p in &names.ple {
            resident_handle_names.push(p.clone());
        }
        let gdn_conv_write = cfg.ssm_conv_kernel - 1;
        Ok(Self {
            drafter,
            target: Qwen4DflashTarget {
                cfg,
                cap,
                block_size,
                tap_width,
                names,
                session,
                verify: verify_compiled,
                verify_layout,
                slim_verify: None,
                burst_verify: None,
                active_verify_bucket: VerifyBucket::Base,
                resident_handle_names,
                prefill: None,
                prefill_tail: None,
                ple,
                ple_modules,
                ple_hashes,
                embed_host: None,
                device: opts.device,
                consumed: 0,
                mrope_pos: 0,
                tokens: Vec::new(),
                handles_bound: false,
                kv_handles_bound: false,
                host_session_stale: false,
                prefill_handles_prepared: false,
                prefill_tail_handles_prepared: false,
                dflash_window,
                gdn_conv_write,
                gdn_state_base: 0,
                gdn_unflushed: 0,
                gdn_ring_ctrl: [0.0; 5],
                verify_toks: vec![0; block_size],
                verify_ids: vec![0.0; block_size],
                verify_pos: vec![[0; 4]; block_size],
                last_step: None,
                last_argmax_token: None,
                prefill_ms: 0.0,
                verify_ms: 0.0,
                commit_ms: 0.0,
                bucket_switches: 0,
                bucket_switch_ms: 0.0,
                slim_rounds: 0,
                base_rounds: 0,
            },
            target_layers,
            tap_shift,
            capture_layers,
        })
    }

    pub fn config(&self) -> &Qwen4ExpConfig {
        &self.target.cfg
    }

    /// Greedy argmax token predicted at the end of the most recent prefill/verify
    /// step or restored from an imported `RLXQ4SN1` snapshot (`last_argmax_token`).
    pub fn pending_anchor(&self) -> Option<u32> {
        self.target.last_argmax_token
    }

    /// Number of context rows currently seeded in the DFlash2 drafter KV cache.
    pub fn drafter_n_past(&self) -> usize {
        self.drafter.n_past()
    }

    /// Unshifted DFlash2 target layer indices (`config.json::target_layers`).
    pub fn target_layers(&self) -> &[usize] {
        &self.target_layers
    }

    /// Shifted target capture layer indices (`target_layer + tap_shift`).
    pub fn capture_layers(&self) -> &[usize] {
        &self.capture_layers
    }

    pub fn position(&self) -> usize {
        self.target.consumed
    }

    /// Token ids accumulated in the live target session (`tokens.len() == position()`).
    pub fn tokens(&self) -> &[u32] {
        &self.target.tokens
    }

    pub fn mrope_position(&self) -> usize {
        self.target.mrope_pos
    }

    pub fn device(&self) -> rlx_runtime::Device {
        self.target.device
    }

    pub fn has_host_embed(&self) -> bool {
        self.target.embed_host.is_some()
    }

    /// Clear target and drafter caches so the next prefill starts a fresh sequence.
    pub fn reset(&mut self) -> Result<()> {
        self.drafter.reset()?;
        if let Some(rows) = self.target.ple.as_mut() {
            rows.reset_prefetch();
        }
        let session_layout = self
            .target
            .prefill
            .as_ref()
            .map(|(_, l, _)| l.clone())
            .unwrap_or_else(|| self.target.verify_layout.clone());
        let session_chunk = self
            .target
            .prefill
            .as_ref()
            .map(|(_, _, c)| *c)
            .unwrap_or(self.target.block_size);
        self.target.session = DecodeSession::with_chunk(
            &self.target.cfg,
            session_layout,
            self.target.cap,
            session_chunk,
        );
        self.target.consumed = 0;
        self.target.mrope_pos = 0;
        self.target.tokens.clear();
        self.target.handles_bound = false;
        self.target.kv_handles_bound = false;
        self.target.host_session_stale = false;
        self.target.prefill_handles_prepared = false;
        self.target.prefill_tail_handles_prepared = false;
        self.target.active_verify_bucket = VerifyBucket::Base;
        self.target.gdn_conv_write = self.target.cfg.ssm_conv_kernel - 1;
        self.target.gdn_state_base = 0;
        self.target.gdn_unflushed = 0;
        self.target.gdn_ring_ctrl = [0.0; 5];
        self.target.last_step = None;
        self.target.last_argmax_token = None;
        self.target.prefill_ms = 0.0;
        self.target.verify_ms = 0.0;
        self.target.commit_ms = 0.0;
        self.target.bucket_switches = 0;
        self.target.bucket_switch_ms = 0.0;
        self.target.slim_rounds = 0;
        self.target.base_rounds = 0;
        Ok(())
    }

    /// Snapshot both target state (KV slices, GDN conv+scan/lazy-ring, PLE conv+history)
    /// and DFlash2 drafter state (`n_past`, drafter KV, verbatim context ring, burst/RNG)
    /// into a [`SessionSnapshot`], reusing `recycle` buffers when provided.
    pub fn export_session_into(&self, recycle: &mut Vec<Vec<f32>>) -> Option<SessionSnapshot> {
        let prof = rlx_ir::env::flag("RLX_DFLASH_PROF");
        let t0 = Instant::now();
        let t = &self.target;
        if t.consumed == 0
            || t.tokens.len() != t.consumed
            || t.verify_layout.kv_quant != KvQuantMode::F32
            || t.verify_layout.qsa_long_ctx
        {
            return None;
        }
        let active_graph = match t.active_verify_bucket {
            VerifyBucket::Slim => &t.slim_verify.as_ref()?.0,
            VerifyBucket::Base => &t.verify,
            VerifyBucket::Burst => &t.burst_verify.as_ref()?.0,
        };
        let n = t.consumed;
        let kv_w = t.cfg.num_key_value_heads * t.cfg.head_dim;
        let span = n * kv_w;
        let n_attn = t.names.attn.len();
        let mut layers_k = Vec::with_capacity(n_attn);
        let mut layers_v = Vec::with_capacity(n_attn);
        let take_owned = |recycle: &mut Vec<Vec<f32>>, mut owned: Vec<f32>, len: usize| -> Vec<f32> {
            if recycle.is_empty() {
                owned.truncate(len);
                owned
            } else {
                crate::decode::take_f32_buf(recycle, &owned[..len])
            }
        };
        for ai in 0..n_attn {
            if t.handles_bound {
                let k = active_graph.read_gpu_handle(&t.names.attn[ai][0])?;
                let v = active_graph.read_gpu_handle(&t.names.attn[ai][1])?;
                if k.len() < span || v.len() < span {
                    return None;
                }
                layers_k.push(take_owned(recycle, k, span));
                layers_v.push(take_owned(recycle, v, span));
            } else {
                let (k, v) = t.session.attn_cache(ai);
                if k.len() < span || v.len() < span {
                    return None;
                }
                layers_k.push(crate::decode::take_f32_buf(recycle, &k[..span]));
                layers_v.push(crate::decode::take_f32_buf(recycle, &v[..span]));
            }
        }

        let mut tensors = Vec::new();
        for gi in 0..t.names.gdn.len() {
            if t.handles_bound {
                let c = active_graph.read_gpu_handle(&t.names.gdn[gi][0])?;
                let s = active_graph.read_gpu_handle(&t.names.gdn[gi][1])?;
                let c_len = c.len();
                let s_len = s.len();
                tensors.push((format!("gdn.{gi}.conv"), take_owned(recycle, c, c_len)));
                tensors.push((format!("gdn.{gi}.scan"), take_owned(recycle, s, s_len)));
                if t.verify_layout.lazy_gdn_ring && t.gdn_unflushed > 0 {
                    let r = active_graph.read_gpu_handle(&t.names.gdn_ring[gi])?;
                    let r_len = r.len();
                    tensors.push((format!("gdn.{gi}.ring"), take_owned(recycle, r, r_len)));
                }
            } else {
                tensors.push((
                    format!("gdn.{gi}.conv"),
                    crate::decode::take_f32_buf(recycle, t.session.gdn_conv(gi)),
                ));
                tensors.push((
                    format!("gdn.{gi}.scan"),
                    crate::decode::take_f32_buf(recycle, t.session.gdn_scan(gi)),
                ));
            }
        }
        for pi in 0..t.names.ple.len() {
            if t.handles_bound {
                let p = active_graph.read_gpu_handle(&t.names.ple[pi])?;
                let p_len = p.len();
                tensors.push((format!("ple.{pi}.conv"), take_owned(recycle, p, p_len)));
            } else {
                tensors.push((
                    format!("ple.{pi}.conv"),
                    crate::decode::take_f32_buf(recycle, t.session.ple_conv(pi)),
                ));
            }
        }

        let dflash = self.drafter.export_session_state()?;
        let dflash_kv_slots = dflash.cache.len() as u64;
        for (slot, kv) in dflash.cache.into_iter().enumerate() {
            let kv_len = kv.len();
            tensors.push((format!("dflash.kv.{slot}"), take_owned(recycle, kv, kv_len)));
        }

        let cal_u32: Vec<u32> = dflash
            .calibrator_words
            .iter()
            .flat_map(|v| {
                let b = v.to_bits();
                [b as u32, (b >> 32) as u32]
            })
            .collect();
        let mut scalars = vec![
            ("consumed".to_string(), n as u64),
            ("mrope_pos".to_string(), t.mrope_pos as u64),
            ("handles_bound".to_string(), u64::from(t.handles_bound)),
            ("gdn_conv_write".to_string(), t.gdn_conv_write as u64),
            ("gdn_state_base".to_string(), t.gdn_state_base as u64),
            ("gdn_unflushed".to_string(), t.gdn_unflushed as u64),
            ("dflash.n_past".to_string(), dflash.n_past as u64),
            ("dflash.kv_dim".to_string(), dflash.kv_dim as u64),
            ("dflash.kv_slots".to_string(), dflash_kv_slots),
            ("dflash.burst_in".to_string(), u64::from(dflash.burst_in)),
            (
                "dflash.burst_streak".to_string(),
                dflash.burst_streak as u64,
            ),
        ];
        if let Some(tok) = t.last_argmax_token {
            scalars.push(("last_argmax_token".to_string(), tok as u64));
        }
        let extra = SessionExtraState {
            tensors,
            u32_vecs: vec![
                (
                    "ple.history".to_string(),
                    t.session.ngram_history().to_vec(),
                ),
                ("dflash.verbatim".to_string(), dflash.verbatim_history),
                ("dflash.rng".to_string(), dflash.rng_words.to_vec()),
                ("dflash.calibrator".to_string(), cal_u32),
            ],
            scalars,
            last_logits: None,
        };
        let snap = SessionSnapshot::with_extra(
            rlx_runtime::kv_cache::LayerKvCache {
                past_len: n,
                layers_k,
                layers_v,
                layers_kv_base: vec![0; n_attn],
            },
            t.tokens.clone(),
            extra,
        );
        if prof {
            eprintln!(
                "[rlx-dflash-snap-prof] op=export total_ms={:.2} bind_ms=0.00",
                t0.elapsed().as_secs_f64() * 1e3
            );
        }
        Some(snap)
    }

    /// Snapshot both target and DFlash2 drafter state into a [`SessionSnapshot`].
    pub fn export_session(&self) -> Option<SessionSnapshot> {
        let mut empty = Vec::new();
        self.export_session_into(&mut empty)
    }

    /// Restore both target and DFlash2 drafter state from a [`SessionSnapshot`].
    pub fn restore_session(&mut self, snap: &SessionSnapshot) -> bool {
        self.restore_session_inner(snap, false)
    }

    fn restore_session_inner(&mut self, snap: &SessionSnapshot, skip_drafter: bool) -> bool {
        let prof = rlx_ir::env::flag("RLX_DFLASH_PROF");
        let t0 = Instant::now();
        let Some(ref extra) = snap.extra else {
            return false;
        };
        let n = snap.tokens.len();
        if n == 0 || n > self.target.cap || snap.kv.past_len != n {
            return false;
        }
        let scalar = |key: &str| -> Option<u64> {
            extra
                .scalars
                .iter()
                .find(|(k, _)| k == key)
                .map(|(_, v)| *v)
        };
        if scalar("consumed") != Some(n as u64) {
            return false;
        }
        let was_bound = scalar("handles_bound") == Some(1);
        let Some(history) = extra
            .u32_vecs
            .iter()
            .find(|(k, _)| k == "ple.history")
            .map(|(_, v)| v.as_slice())
        else {
            return false;
        };

        let mut tensor_map: HashMap<&str, &[f32]> = HashMap::with_capacity(extra.tensors.len());
        for (k, v) in &extra.tensors {
            tensor_map.insert(k.as_str(), v.as_slice());
        }

        let drafter_plan = if skip_drafter {
            DrafterRestoreWork::TargetCold
        } else if let Some(d_slots) = scalar("dflash.kv_slots").map(|v| v as usize) {
            let Some(verbatim) = extra
                .u32_vecs
                .iter()
                .find(|(k, _)| k == "dflash.verbatim")
                .map(|(_, v)| v.clone())
            else {
                return false;
            };
            let Some(rng_slice) = extra
                .u32_vecs
                .iter()
                .find(|(k, _)| k == "dflash.rng")
                .map(|(_, v)| v.as_slice())
            else {
                return false;
            };
            let Ok(rng_words): Result<[u32; 11], _> = rng_slice.try_into() else {
                return false;
            };
            let Some(d_n_past) = scalar("dflash.n_past").map(|v| v as usize) else {
                return false;
            };
            let Some(d_kv_dim) = scalar("dflash.kv_dim").map(|v| v as usize) else {
                return false;
            };
            let burst_in = scalar("dflash.burst_in") == Some(1);
            let burst_streak = scalar("dflash.burst_streak").unwrap_or(0) as usize;
            let mut d_cache = Vec::with_capacity(d_slots);
            for slot in 0..d_slots {
                let key = format!("dflash.kv.{slot}");
                let Some(&v) = tensor_map.get(key.as_str()) else {
                    return false;
                };
                d_cache.push(v.to_vec());
            }
            let calibrator_words = extra
                .u32_vecs
                .iter()
                .find(|(k, _)| k == "dflash.calibrator")
                .map(|(_, v)| {
                    v.as_chunks::<2>()
                        .0
                        .iter()
                        .map(|c| f64::from_bits((c[0] as u64) | ((c[1] as u64) << 32)))
                        .collect()
                })
                .unwrap_or_default();
            DrafterRestoreWork::Full(DflashDrafterState {
                n_past: d_n_past,
                kv_dim: d_kv_dim,
                cache: d_cache,
                verbatim_history: verbatim,
                burst_in,
                burst_streak,
                rng_words,
                calibrator_words,
            })
        } else if let Some(&taps) = tensor_map.get("dflash.taps")
            && !taps.is_empty()
            && self.target.tap_width > 0
            && taps.len().is_multiple_of(self.target.tap_width)
        {
            if let Some(w) = scalar("dflash.taps.width").map(|v| v as usize)
                && w != self.target.tap_width
            {
                return false;
            }
            DrafterRestoreWork::TargetTaps(taps)
        } else {
            DrafterRestoreWork::TargetCold
        };

        let gdn_unflushed = scalar("gdn_unflushed").unwrap_or(0) as usize;
        let conv_dim = self.target.cfg.gdn_conv_dim();
        let hist_slots = self.target.cfg.ssm_conv_kernel - 1;
        let linear_conv_len = hist_slots * conv_dim;
        let ring_conv_len = GDN_CONV_RING_SLOTS * conv_dim;
        let src_conv_write = scalar("gdn_conv_write")
            .map(|v| v as usize)
            .unwrap_or(hist_slots);
        let n_attn = self.target.names.attn.len();
        let n_gdn = self.target.names.gdn.len();
        let n_ple = self.target.names.ple.len();
        let kv_w = self.target.cfg.num_key_value_heads * self.target.cfg.head_dim;
        let need_kv = n * kv_w;
        if snap.kv.layers_k.len() != n_attn || snap.kv.layers_v.len() != n_attn {
            return false;
        }
        for ai in 0..n_attn {
            if snap.kv.layers_k[ai].len() != need_kv || snap.kv.layers_v[ai].len() != need_kv {
                return false;
            }
        }
        let mut gdn_conv_raw: Vec<&[f32]> = Vec::with_capacity(n_gdn);
        let mut gdn_scan: Vec<&[f32]> = Vec::with_capacity(n_gdn);
        let mut gdn_ring: Vec<Option<&[f32]>> = Vec::with_capacity(n_gdn);
        let mut src_is_ring: Option<bool> = None;
        for gi in 0..n_gdn {
            let ck = format!("gdn.{gi}.conv");
            let sk = format!("gdn.{gi}.scan");
            let Some(&c) = tensor_map.get(ck.as_str()) else {
                return false;
            };
            let Some(&s) = tensor_map.get(sk.as_str()) else {
                return false;
            };
            if s.len() != self.target.session.gdn_scan(gi).len() {
                return false;
            }
            let is_ring = if c.len() == ring_conv_len {
                true
            } else if c.len() == linear_conv_len {
                false
            } else {
                return false;
            };
            if let Some(prev) = src_is_ring
                && prev != is_ring
            {
                return false;
            }
            src_is_ring = Some(is_ring);
            gdn_conv_raw.push(c);
            gdn_scan.push(s);
            if self.target.verify_layout.lazy_gdn_ring {
                let rk = format!("gdn.{gi}.ring");
                if let Some(&r) = tensor_map.get(rk.as_str()) {
                    gdn_ring.push(Some(r));
                } else if gdn_unflushed == 0 {
                    gdn_ring.push(None);
                } else {
                    return false;
                }
            }
        }
        let src_is_ring = src_is_ring.unwrap_or(false);
        if src_is_ring && !self.target.verify_layout.lazy_gdn_ring && gdn_unflushed > 0 {
            return false;
        }
        let mut ple_conv: Vec<&[f32]> = Vec::with_capacity(n_ple);
        for pi in 0..n_ple {
            let pk = format!("ple.{pi}.conv");
            let Some(&p) = tensor_map.get(pk.as_str()) else {
                return false;
            };
            if p.len() != self.target.session.ple_conv(pi).len() {
                return false;
            }
            ple_conv.push(p);
        }
        if history.len() > self.target.session.ngram_context() {
            return false;
        }

        let mrope_pos = scalar("mrope_pos").unwrap_or(n as u64) as usize;
        let last_argmax_token = scalar("last_argmax_token").map(|v| v as u32);
        let gdn_state_base = scalar("gdn_state_base").unwrap_or(0) as usize;
        let _ = was_bound;

        // Fast GPU-resident batch path (Metal unified memory): skip copying into
        // dead host DecodeSession buffers, skip trailing zero-fills and empty
        // gdn_ring memsets, write only active prefixes across P-cores, and run
        // drafter seeding concurrently with target handle binding.
        if !self.target.verify_layout.gpu_lowered_qsa_kv
            && self.target.device != rlx_runtime::Device::Cpu
        {
            let mut linear_conv_owned: Vec<Vec<f32>> = Vec::new();
            if src_is_ring && !self.target.verify_layout.lazy_gdn_ring {
                linear_conv_owned.reserve(n_gdn);
                for &c in &gdn_conv_raw {
                    let Some(unwrapped) =
                        unwrap_gdn_conv_ring(c, conv_dim, hist_slots, src_conv_write)
                    else {
                        return false;
                    };
                    linear_conv_owned.push(unwrapped);
                }
            }
            let gpu_gdn_conv: &[&[f32]] = if src_is_ring && !self.target.verify_layout.lazy_gdn_ring
            {
                // Constructed below as a slice of references to `linear_conv_owned`.
                &[]
            } else {
                // Both same-layout and linear->lazy_gdn_ring: writing `hist_slots * conv_dim`
                // prefix directly initializes ring slots `0..hist_slots` with zero allocation.
                &gdn_conv_raw
            };
            let linear_conv_refs: Vec<&[f32]> =
                linear_conv_owned.iter().map(Vec::as_slice).collect();
            let gdn_conv_src = if src_is_ring && !self.target.verify_layout.lazy_gdn_ring {
                &linear_conv_refs
            } else {
                gpu_gdn_conv
            };

            let target = &mut self.target;
            let drafter = &mut self.drafter;
            let names = &target.names;
            let mut prefix_items: Vec<(&str, &[f32])> =
                Vec::with_capacity(n_attn * 2 + n_gdn * 3 + n_ple);
            let mut mark_resident_only: Vec<&str> = Vec::with_capacity(n_gdn);
            for ai in 0..n_attn {
                prefix_items.push((names.attn[ai][0].as_str(), &snap.kv.layers_k[ai]));
                prefix_items.push((names.attn[ai][1].as_str(), &snap.kv.layers_v[ai]));
            }
            for gi in 0..n_gdn {
                prefix_items.push((names.gdn[gi][0].as_str(), gdn_conv_src[gi]));
                prefix_items.push((names.gdn[gi][1].as_str(), gdn_scan[gi]));
                if target.verify_layout.lazy_gdn_ring {
                    match gdn_ring[gi] {
                        Some(ring) => prefix_items.push((names.gdn_ring[gi].as_str(), ring)),
                        None => mark_resident_only.push(names.gdn_ring[gi].as_str()),
                    }
                }
            }
            for pi in 0..n_ple {
                prefix_items.push((names.ple[pi].as_str(), ple_conv[pi]));
            }

            let target_verify = &mut target.verify;
            let target_session = &mut target.session;
            let verify_layout = &target.verify_layout;
            let block_size = target.block_size;
            let cap = target.cap;
            let dflash_window = target.dflash_window;
            let tap_width = target.tap_width;

            let (drafter_res, target_res) = std::thread::scope(|s| {
                let th = s.spawn(|| -> Option<f64> {
                    let tb = Instant::now();
                    if !target_verify
                        .bind_gpu_handles_prefix_batch(&prefix_items, &mark_resident_only)
                    {
                        return None;
                    }
                    if (!target_session.layout.verify_resident
                        || target_session.chunk() != block_size)
                        && target_session
                            .set_chunk(verify_layout.clone(), block_size)
                            .is_err()
                    {
                        return None;
                    }
                    if !target_session.restore_metadata_only(n, history) {
                        return None;
                    }
                    Some(tb.elapsed().as_secs_f64() * 1e3)
                });
                let dr = if skip_drafter {
                    Some(("target_taps_preseeded", 0.0))
                } else {
                    run_drafter_restore(
                        drafter,
                        drafter_plan,
                        &snap.tokens,
                        cap,
                        dflash_window,
                        tap_width,
                        prof,
                    )
                };
                let tr = th.join().unwrap_or(None);
                (dr, tr)
            });

            let Some((drafter_mode_label, drafter_seed_ms)) = drafter_res else {
                return false;
            };
            if let Some(bind_ms) = target_res {
                target.apply_restored_bookkeeping(
                    n,
                    mrope_pos,
                    last_argmax_token,
                    &snap.tokens,
                    src_is_ring,
                    hist_slots,
                    src_conv_write,
                    gdn_state_base,
                    gdn_unflushed,
                    true,
                );
                target.kv_handles_bound = true;
                target.handles_bound = true;
                if prof {
                    eprintln!(
                        "[rlx-dflash-snap-prof] op=restore mode={drafter_mode_label} src_ring={src_is_ring} dst_ring={} drafter_n_past={} total_ms={:.2} drafter_seed_ms={:.2} bind_ms={:.2}",
                        self.target.verify_layout.lazy_gdn_ring,
                        self.drafter.n_past(),
                        t0.elapsed().as_secs_f64() * 1e3,
                        drafter_seed_ms,
                        bind_ms
                    );
                }
                return true;
            }
            // Fallback for backends whose bind_gpu_handles_prefix_batch returns false;
            // drafter was already restored above, so proceed to host DecodeSession bind.
            let mut linear_conv_owned: Vec<Vec<f32>> = Vec::new();
            let mut ring_conv_owned: Vec<Vec<f32>> = Vec::new();
            if src_is_ring {
                linear_conv_owned.reserve(n_gdn);
                for &c in &gdn_conv_raw {
                    let Some(unwrapped) =
                        unwrap_gdn_conv_ring(c, conv_dim, hist_slots, src_conv_write)
                    else {
                        return false;
                    };
                    linear_conv_owned.push(unwrapped);
                }
            } else if self.target.verify_layout.lazy_gdn_ring {
                ring_conv_owned.reserve(n_gdn);
                for &c in &gdn_conv_raw {
                    let Some(packed) = pack_gdn_conv_to_ring(c, conv_dim, hist_slots) else {
                        return false;
                    };
                    ring_conv_owned.push(packed);
                }
            }
            let session_gdn_conv: Vec<&[f32]> = if src_is_ring {
                linear_conv_owned.iter().map(Vec::as_slice).collect()
            } else {
                gdn_conv_raw.clone()
            };
            let gpu_gdn_conv: Vec<&[f32]> = if self.target.verify_layout.lazy_gdn_ring {
                if src_is_ring {
                    gdn_conv_raw
                } else {
                    ring_conv_owned.iter().map(Vec::as_slice).collect()
                }
            } else {
                session_gdn_conv.clone()
            };
            if !self.target.session.restore_from_parts(
                n,
                kv_w,
                &snap.kv.layers_k,
                &snap.kv.layers_v,
                &session_gdn_conv,
                &gdn_scan,
                &ple_conv,
                history,
            ) {
                return false;
            }
            self.target.apply_restored_bookkeeping(
                n,
                mrope_pos,
                last_argmax_token,
                &snap.tokens,
                src_is_ring,
                hist_slots,
                src_conv_write,
                gdn_state_base,
                gdn_unflushed,
                false,
            );
            let tb = Instant::now();
            if self
                .target
                .session
                .set_chunk(self.target.verify_layout.clone(), self.target.block_size)
                .is_err()
            {
                return false;
            }
            if !bind_verify_handles_from_parts(
                &mut self.target,
                &gpu_gdn_conv,
                &gdn_scan,
                &gdn_ring,
                &ple_conv,
            ) {
                return false;
            }
            self.target.kv_handles_bound = true;
            self.target.handles_bound = true;
            let bind_ms = if prof { tb.elapsed().as_secs_f64() * 1e3 } else { 0.0 };
            if prof {
                eprintln!(
                    "[rlx-dflash-snap-prof] op=restore mode={drafter_mode_label} src_ring={src_is_ring} dst_ring={} drafter_n_past={} total_ms={:.2} drafter_seed_ms={:.2} bind_ms={:.2}",
                    self.target.verify_layout.lazy_gdn_ring,
                    self.drafter.n_past(),
                    t0.elapsed().as_secs_f64() * 1e3,
                    drafter_seed_ms,
                    bind_ms
                );
            }
            return true;
        }

        // Normalize GDN conv buffers for both DecodeSession (always linear) and the
        // receiver's verify graph (lazy ring vs linear).
        let mut linear_conv_owned: Vec<Vec<f32>> = Vec::new();
        let mut ring_conv_owned: Vec<Vec<f32>> = Vec::new();
        if src_is_ring {
            linear_conv_owned.reserve(n_gdn);
            for &c in &gdn_conv_raw {
                let Some(unwrapped) = unwrap_gdn_conv_ring(c, conv_dim, hist_slots, src_conv_write)
                else {
                    return false;
                };
                linear_conv_owned.push(unwrapped);
            }
        } else if self.target.verify_layout.lazy_gdn_ring {
            ring_conv_owned.reserve(n_gdn);
            for &c in &gdn_conv_raw {
                let Some(packed) = pack_gdn_conv_to_ring(c, conv_dim, hist_slots) else {
                    return false;
                };
                ring_conv_owned.push(packed);
            }
        }
        let session_gdn_conv: Vec<&[f32]> = if src_is_ring {
            linear_conv_owned.iter().map(Vec::as_slice).collect()
        } else {
            gdn_conv_raw.clone()
        };
        let gpu_gdn_conv: Vec<&[f32]> = if self.target.verify_layout.lazy_gdn_ring {
            if src_is_ring {
                gdn_conv_raw
            } else {
                ring_conv_owned.iter().map(Vec::as_slice).collect()
            }
        } else {
            session_gdn_conv.clone()
        };

        let Some((drafter_mode_label, drafter_seed_ms)) = (if skip_drafter {
            Some(("target_taps_preseeded", 0.0))
        } else {
            run_drafter_restore(
                &mut self.drafter,
                drafter_plan,
                &snap.tokens,
                self.target.cap,
                self.target.dflash_window,
                self.target.tap_width,
                prof,
            )
        }) else {
            return false;
        };

        if !self.target.session.restore_from_parts(
            n,
            kv_w,
            &snap.kv.layers_k,
            &snap.kv.layers_v,
            &session_gdn_conv,
            &gdn_scan,
            &ple_conv,
            history,
        ) {
            return false;
        }

        self.target.apply_restored_bookkeeping(
            n,
            mrope_pos,
            last_argmax_token,
            &snap.tokens,
            src_is_ring,
            hist_slots,
            src_conv_write,
            gdn_state_base,
            gdn_unflushed,
            false,
        );

        let mut bind_ms = 0.0f64;
        if !self.target.verify_layout.gpu_lowered_qsa_kv {
            let tb = Instant::now();
            if self
                .target
                .session
                .set_chunk(self.target.verify_layout.clone(), self.target.block_size)
                .is_err()
            {
                return false;
            }
            if !bind_verify_handles_from_parts(
                &mut self.target,
                &gpu_gdn_conv,
                &gdn_scan,
                &gdn_ring,
                &ple_conv,
            ) {
                return false;
            }
            self.target.kv_handles_bound = true;
            self.target.handles_bound = true;
            if prof {
                bind_ms = tb.elapsed().as_secs_f64() * 1e3;
            }
        } else {
            self.target.handles_bound = false;
        }
        if prof {
            eprintln!(
                "[rlx-dflash-snap-prof] op=restore mode={drafter_mode_label} src_ring={src_is_ring} dst_ring={} drafter_n_past={} total_ms={:.2} drafter_seed_ms={:.2} bind_ms={:.2}",
                self.target.verify_layout.lazy_gdn_ring,
                self.drafter.n_past(),
                t0.elapsed().as_secs_f64() * 1e3,
                drafter_seed_ms,
                bind_ms
            );
        }
        true
    }

    /// Decode and bind the target-side `RLXQ4SN1` tensors into Metal unified memory in
    /// parallel across P-cores. Returns `Ok(None)` when a host fallback is required.
    fn restore_target_wire_metal(
        target: &mut Qwen4DflashTarget,
        view: &SessionWireView<'_>,
    ) -> Result<Option<(f64, bool)>> {
        let n = view.tokens.len();
        let past_len = view.past_len;
        if n == 0 || n > target.cap || past_len != n {
            bail!("runner declined restored RLXQ4SN1 session snapshot");
        }
        let scalar = |key: &str| -> Option<u64> {
            view.scalars
                .iter()
                .find(|(k, _)| *k == key)
                .map(|(_, v)| *v)
        };
        if scalar("consumed") != Some(n as u64) {
            bail!("runner declined restored RLXQ4SN1 session snapshot");
        }
        let Some(history) = view
            .u32_vecs
            .iter()
            .find(|(k, _)| *k == "ple.history")
            .map(|(_, v)| v.as_slice())
        else {
            bail!("runner declined restored RLXQ4SN1 session snapshot");
        };
        if history.len() > target.session.ngram_context() {
            bail!("runner declined restored RLXQ4SN1 session snapshot");
        }

        let mut tensor_map: HashMap<&str, WireTensorSlice<'_>> =
            HashMap::with_capacity(view.extra_tensors.len());
        for &(k, w) in &view.extra_tensors {
            tensor_map.insert(k, w);
        }

        let gdn_unflushed = scalar("gdn_unflushed").unwrap_or(0) as usize;
        let conv_dim = target.cfg.gdn_conv_dim();
        let hist_slots = target.cfg.ssm_conv_kernel - 1;
        let linear_conv_len = hist_slots * conv_dim;
        let ring_conv_len = GDN_CONV_RING_SLOTS * conv_dim;
        let src_conv_write = scalar("gdn_conv_write")
            .map(|v| v as usize)
            .unwrap_or(hist_slots);
        let n_attn = target.names.attn.len();
        let n_gdn = target.names.gdn.len();
        let n_ple = target.names.ple.len();
        let kv_w = target.cfg.num_key_value_heads * target.cfg.head_dim;
        let need_kv = n * kv_w;

        if view.layers_k.len() != n_attn || view.layers_v.len() != n_attn {
            bail!("runner declined restored RLXQ4SN1 session snapshot");
        }
        for ai in 0..n_attn {
            if view.layers_k[ai].count != need_kv || view.layers_v[ai].count != need_kv {
                bail!("runner declined restored RLXQ4SN1 session snapshot");
            }
        }

        let mut gdn_conv_wire: Vec<WireTensorSlice<'_>> = Vec::with_capacity(n_gdn);
        let mut gdn_scan_wire: Vec<WireTensorSlice<'_>> = Vec::with_capacity(n_gdn);
        let mut gdn_ring_wire: Vec<Option<WireTensorSlice<'_>>> = Vec::with_capacity(n_gdn);
        let mut src_is_ring: Option<bool> = None;
        for gi in 0..n_gdn {
            let ck = format!("gdn.{gi}.conv");
            let sk = format!("gdn.{gi}.scan");
            let Some(&c) = tensor_map.get(ck.as_str()) else {
                bail!("runner declined restored RLXQ4SN1 session snapshot");
            };
            let Some(&s) = tensor_map.get(sk.as_str()) else {
                bail!("runner declined restored RLXQ4SN1 session snapshot");
            };
            if s.count != target.session.gdn_scan(gi).len() {
                bail!("runner declined restored RLXQ4SN1 session snapshot");
            }
            let is_ring = if c.count == ring_conv_len {
                true
            } else if c.count == linear_conv_len {
                false
            } else {
                bail!("runner declined restored RLXQ4SN1 session snapshot");
            };
            if let Some(prev) = src_is_ring
                && prev != is_ring
            {
                bail!("runner declined restored RLXQ4SN1 session snapshot");
            }
            src_is_ring = Some(is_ring);
            gdn_conv_wire.push(c);
            gdn_scan_wire.push(s);
            if target.verify_layout.lazy_gdn_ring {
                let rk = format!("gdn.{gi}.ring");
                if let Some(&r) = tensor_map.get(rk.as_str()) {
                    gdn_ring_wire.push(Some(r));
                } else if gdn_unflushed == 0 {
                    gdn_ring_wire.push(None);
                } else {
                    bail!("runner declined restored RLXQ4SN1 session snapshot");
                }
            }
        }
        let src_is_ring = src_is_ring.unwrap_or(false);
        if src_is_ring && !target.verify_layout.lazy_gdn_ring {
            if gdn_unflushed > 0 {
                bail!("runner declined restored RLXQ4SN1 session snapshot");
            }
            return Ok(None);
        }

        let mut ple_wire: Vec<WireTensorSlice<'_>> = Vec::with_capacity(n_ple);
        for pi in 0..n_ple {
            let pk = format!("ple.{pi}.conv");
            let Some(&p) = tensor_map.get(pk.as_str()) else {
                bail!("runner declined restored RLXQ4SN1 session snapshot");
            };
            if p.count != target.session.ple_conv(pi).len() {
                bail!("runner declined restored RLXQ4SN1 session snapshot");
            }
            ple_wire.push(p);
        }

        let kv_is_int8 = target.verify_layout.kv_quant == KvQuantMode::Int8;
        let qsa_long = target.verify_layout.qsa_long_ctx;
        let qsa_r = target.cfg.indexer_compress_ratio.max(1);
        let qsa_p_past = n / qsa_r;
        let qsa_hd_idx = target.cfg.indexer_head_dim;
        let qsa_pooled_elems = qsa_p_past * qsa_hd_idx;
        let qsa_tail_elems = qsa_r.saturating_sub(1) * qsa_hd_idx;
        let mut qsa_pooled_wire: Vec<Option<WireTensorSlice<'_>>> = Vec::with_capacity(n_attn);
        let mut qsa_tail_wire: Vec<Option<WireTensorSlice<'_>>> = Vec::with_capacity(n_attn);
        if qsa_long {
            for ai in 0..n_attn {
                if qsa_pooled_elems > 0 {
                    let key = format!("attn.{ai}.idx_pooled");
                    let Some(&w) = tensor_map.get(key.as_str()) else {
                        bail!("missing QSA pooled tensor {key} in RLXQ4SN1 snapshot");
                    };
                    if w.count != qsa_pooled_elems {
                        bail!(
                            "QSA pooled tensor {key} count mismatch: got {}, expected {qsa_pooled_elems}",
                            w.count
                        );
                    }
                    qsa_pooled_wire.push(Some(w));
                } else {
                    qsa_pooled_wire.push(None);
                }
                if qsa_tail_elems > 0 {
                    let key = format!("attn.{ai}.idx_tail");
                    let Some(&w) = tensor_map.get(key.as_str()) else {
                        bail!("missing QSA tail tensor {key} in RLXQ4SN1 snapshot");
                    };
                    if w.count != qsa_tail_elems {
                        bail!(
                            "QSA tail tensor {key} count mismatch: got {}, expected {qsa_tail_elems}",
                            w.count
                        );
                    }
                    qsa_tail_wire.push(Some(w));
                } else {
                    qsa_tail_wire.push(None);
                }
            }
        }

        let mrope_pos = scalar("mrope_pos").unwrap_or(n as u64) as usize;
        let last_argmax_token = scalar("last_argmax_token").map(|v| v as u32);
        let gdn_state_base = scalar("gdn_state_base").unwrap_or(0) as usize;

        if target.verify_layout.gpu_lowered_qsa_kv {
            // Ensure Base + Slim/Burst resident KV/QSA arena slots exist and are zeroed
            // (so trailing slots and `p_past == 0` / `r == 1` QSA handles are clean, and
            // subsequent `switch_verify_bucket` D2D copies never fail).
            for ai in 0..n_attn {
                let kv_names: Vec<&str> = if kv_is_int8 {
                    vec![
                        target.names.attn_q[ai][0].as_str(),
                        target.names.attn_q[ai][1].as_str(),
                        target.names.attn_scale[ai][0].as_str(),
                        target.names.attn_scale[ai][1].as_str(),
                    ]
                } else {
                    vec![
                        target.names.attn[ai][0].as_str(),
                        target.names.attn[ai][1].as_str(),
                    ]
                };
                for hn in kv_names {
                    if !target.verify.prepare_resident_gpu_handle(hn)
                        || target
                            .slim_verify
                            .as_mut()
                            .is_some_and(|(sv, _, _)| !sv.prepare_resident_gpu_handle(hn))
                        || target
                            .burst_verify
                            .as_mut()
                            .is_some_and(|(bv, _, _)| !bv.prepare_resident_gpu_handle(hn))
                    {
                        bail!("qwen4exp(dflash): resident KV handle prep failed for {hn}");
                    }
                }
                if qsa_long {
                    for hn in [
                        target.names.idx_pooled[ai].as_str(),
                        target.names.idx_tail[ai].as_str(),
                    ] {
                        if !target.verify.prepare_resident_gpu_handle(hn)
                            || target
                                .slim_verify
                                .as_mut()
                                .is_some_and(|(sv, _, _)| !sv.prepare_resident_gpu_handle(hn))
                            || target
                                .burst_verify
                                .as_mut()
                                .is_some_and(|(bv, _, _)| !bv.prepare_resident_gpu_handle(hn))
                        {
                            bail!("qwen4exp(dflash): resident QSA handle prep failed for {hn}");
                        }
                    }
                }
            }
        }

        let kv_group_size = target.verify_layout.kv_group_size.max(1);
        let kv_groups = target.cfg.head_dim / kv_group_size;
        let scale_row_bytes = target.cfg.num_key_value_heads * kv_groups * 2;
        let need_kv_scale_bytes = n * scale_row_bytes;

        enum RestoreDesc<'a> {
            F32 {
                src: WireTensorSlice<'a>,
                dst_idx: usize,
            },
            KvInt8 {
                src: WireTensorSlice<'a>,
                q_idx: usize,
                s_idx: usize,
                group_size: usize,
            },
        }
        let names = &target.names;
        let total_handles =
            n_attn * if kv_is_int8 { 4 } else { 2 } + n_attn * usize::from(qsa_long) * 2 + n_gdn * 3 + n_ple;
        let mut handle_specs: Vec<(&str, usize)> = Vec::with_capacity(total_handles);
        let mut descs: Vec<RestoreDesc<'_>> = Vec::with_capacity(total_handles);
        let mut mark_resident_only: Vec<&str> = Vec::with_capacity(n_gdn + n_attn * 2);

        for ai in 0..n_attn {
            for (which, w) in [(0usize, view.layers_k[ai]), (1usize, view.layers_v[ai])] {
                if kv_is_int8 {
                    let q_idx = handle_specs.len();
                    handle_specs.push((names.attn_q[ai][which].as_str(), w.count));
                    let s_idx = handle_specs.len();
                    handle_specs.push((names.attn_scale[ai][which].as_str(), need_kv_scale_bytes));
                    descs.push(RestoreDesc::KvInt8 {
                        src: w,
                        q_idx,
                        s_idx,
                        group_size: kv_group_size,
                    });
                } else {
                    let dst_idx = handle_specs.len();
                    handle_specs.push((names.attn[ai][which].as_str(), w.count * 4));
                    descs.push(RestoreDesc::F32 { src: w, dst_idx });
                }
            }
            if qsa_long {
                match qsa_pooled_wire[ai] {
                    Some(pw) => {
                        let dst_idx = handle_specs.len();
                        handle_specs.push((names.idx_pooled[ai].as_str(), pw.count * 4));
                        descs.push(RestoreDesc::F32 { src: pw, dst_idx });
                    }
                    None => mark_resident_only.push(names.idx_pooled[ai].as_str()),
                }
                match qsa_tail_wire[ai] {
                    Some(tw) => {
                        let dst_idx = handle_specs.len();
                        handle_specs.push((names.idx_tail[ai].as_str(), tw.count * 4));
                        descs.push(RestoreDesc::F32 { src: tw, dst_idx });
                    }
                    None => mark_resident_only.push(names.idx_tail[ai].as_str()),
                }
            }
        }
        for gi in 0..n_gdn {
            let cw = gdn_conv_wire[gi];
            let sw = gdn_scan_wire[gi];
            let c_idx = handle_specs.len();
            handle_specs.push((names.gdn[gi][0].as_str(), cw.count * 4));
            descs.push(RestoreDesc::F32 {
                src: cw,
                dst_idx: c_idx,
            });
            let s_idx = handle_specs.len();
            handle_specs.push((names.gdn[gi][1].as_str(), sw.count * 4));
            descs.push(RestoreDesc::F32 {
                src: sw,
                dst_idx: s_idx,
            });
            if target.verify_layout.lazy_gdn_ring {
                match gdn_ring_wire[gi] {
                    Some(rw) => {
                        let r_idx = handle_specs.len();
                        handle_specs.push((names.gdn_ring[gi].as_str(), rw.count * 4));
                        descs.push(RestoreDesc::F32 {
                            src: rw,
                            dst_idx: r_idx,
                        });
                    }
                    None => mark_resident_only.push(names.gdn_ring[gi].as_str()),
                }
            }
        }
        for pi in 0..n_ple {
            let pw = ple_wire[pi];
            let p_idx = handle_specs.len();
            handle_specs.push((names.ple[pi].as_str(), pw.count * 4));
            descs.push(RestoreDesc::F32 {
                src: pw,
                dst_idx: p_idx,
            });
        }

        let decode_f32_bytes = |w: WireTensorSlice<'_>, dst: &mut [u8]| {
            debug_assert_eq!(dst.len(), w.count * 4);
            if w.count == 0 {
                return;
            }
            if (dst.as_ptr() as usize).is_multiple_of(4) {
                // SAFETY: alignment verified above, `dst` is uniquely borrowed and holds `w.count * 4` bytes.
                let f32_dst = unsafe {
                    std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<f32>(), w.count)
                };
                decode_wire_floats_into_slice(w.src, f32_dst, w.fmt);
            } else {
                let mut tmp = vec![0.0f32; w.count];
                decode_wire_floats_into_slice(w.src, &mut tmp, w.fmt);
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        tmp.as_ptr().cast::<u8>(),
                        dst.as_mut_ptr(),
                        w.count * 4,
                    );
                }
            }
        };

        let quantize_group = |grp: &[f32], q_out: &mut [u8], s_out: &mut [u8]| {
            let amax = grp.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let scale_f16 = half::f16::from_f32(amax * (1.0 / 127.0));
            let safe_scale = scale_f16.to_f32().max(1.0e-30);
            let inv_scale = 1.0 / safe_scale;
            let sb = scale_f16.to_bits().to_le_bytes();
            s_out[0] = sb[0];
            s_out[1] = sb[1];
            for (qo, &v) in q_out.iter_mut().zip(grp.iter()) {
                // Match `Op::Activation(Activation::Round)` = round_ties_even on Metal/CPU/ROCm.
                let q = (v * inv_scale).round_ties_even().clamp(-127.0, 127.0) as i8;
                *qo = q as u8;
            }
        };

        let quantize_kv_int8_bytes =
            |w: WireTensorSlice<'_>, dst_q: &mut [u8], dst_scale: &mut [u8], group_size: usize| {
                debug_assert_eq!(dst_q.len(), w.count);
                debug_assert!(w.count.is_multiple_of(group_size));
                debug_assert_eq!(dst_scale.len(), (w.count / group_size) * 2);
                if w.count == 0 {
                    return;
                }
                if w.fmt == SnapshotWireFormat::Q8
                    && SESSION_SNAPSHOT_Q8_BLOCK.is_multiple_of(group_size)
                    && group_size <= SESSION_SNAPSHOT_Q8_BLOCK
                {
                    let n_blocks = w.count.div_ceil(SESSION_SNAPSHOT_Q8_BLOCK);
                    let scales_bytes_len = n_blocks * 4;
                    assert_eq!(w.src.len(), scales_bytes_len + w.count);
                    let (scales_raw, q_raw) = w.src.split_at(scales_bytes_len);
                    let mut buf = [0.0f32; SESSION_SNAPSHOT_Q8_BLOCK];
                    let mut group_cursor = 0usize;
                    for (bi, q_in_blk) in q_raw.chunks(SESSION_SNAPSHOT_Q8_BLOCK).enumerate() {
                        let s_off = bi * 4;
                        let wire_scale = f32::from_le_bytes([
                            scales_raw[s_off],
                            scales_raw[s_off + 1],
                            scales_raw[s_off + 2],
                            scales_raw[s_off + 3],
                        ]);
                        let len = q_in_blk.len();
                        for (d, &qb) in buf[..len].iter_mut().zip(q_in_blk.iter()) {
                            *d = f32::from(qb as i8) * wire_scale;
                        }
                        let mut off = 0usize;
                        while off < len {
                            let end = off + group_size;
                            let q_start = bi * SESSION_SNAPSHOT_Q8_BLOCK + off;
                            let s_start = group_cursor * 2;
                            quantize_group(
                                &buf[off..end],
                                &mut dst_q[q_start..q_start + group_size],
                                &mut dst_scale[s_start..s_start + 2],
                            );
                            off = end;
                            group_cursor += 1;
                        }
                    }
                    return;
                }
                let mut tmp = vec![0.0f32; w.count];
                decode_wire_floats_into_slice(w.src, &mut tmp, w.fmt);
                for (gi, grp) in tmp.chunks_exact(group_size).enumerate() {
                    let q_start = gi * group_size;
                    let s_start = gi * 2;
                    quantize_group(
                        grp,
                        &mut dst_q[q_start..q_start + group_size],
                        &mut dst_scale[s_start..s_start + 2],
                    );
                }
            };

        let tb = Instant::now();
        let bound = target.verify.write_gpu_handles_bytes_in_place(
            &handle_specs,
            &mark_resident_only,
            &mut |dst_slices| {
                enum RestoreJob<'a> {
                    F32(WireTensorSlice<'a>, &'a mut [u8]),
                    KvInt8(WireTensorSlice<'a>, &'a mut [u8], &'a mut [u8], usize),
                }
                impl RestoreJob<'_> {
                    fn weight(&self) -> usize {
                        match self {
                            RestoreJob::F32(w, _) => w.count,
                            // Int8 quantization does decode + absmax + round per group.
                            RestoreJob::KvInt8(w, _, _, _) => w.count.saturating_mul(2),
                        }
                    }
                }
                let mut ptr_slices: Vec<Option<(*mut u8, usize)>> = dst_slices
                    .iter_mut()
                    .map(|s| Some((s.as_mut_ptr(), s.len())))
                    .collect();
                let mut jobs: Vec<RestoreJob<'_>> = Vec::with_capacity(descs.len());
                for d in &descs {
                    match *d {
                        RestoreDesc::F32 { src, dst_idx } => {
                            if src.count == 0 {
                                continue;
                            }
                            let (p, l) = ptr_slices[dst_idx]
                                .take()
                                .expect("unique handle slice per descriptor");
                            // SAFETY: disjoint ranges guaranteed by `write_gpu_handles_bytes_in_place`.
                            let sl = unsafe { std::slice::from_raw_parts_mut(p, l) };
                            jobs.push(RestoreJob::F32(src, sl));
                        }
                        RestoreDesc::KvInt8 {
                            src,
                            q_idx,
                            s_idx,
                            group_size,
                        } => {
                            if src.count == 0 {
                                continue;
                            }
                            let (qp, ql) = ptr_slices[q_idx]
                                .take()
                                .expect("unique q handle slice");
                            let (sp, sl) = ptr_slices[s_idx]
                                .take()
                                .expect("unique scale handle slice");
                            // SAFETY: disjoint ranges guaranteed by `write_gpu_handles_bytes_in_place`.
                            let q_dst = unsafe { std::slice::from_raw_parts_mut(qp, ql) };
                            let s_dst = unsafe { std::slice::from_raw_parts_mut(sp, sl) };
                            jobs.push(RestoreJob::KvInt8(src, q_dst, s_dst, group_size));
                        }
                    }
                }
                let total_weight: usize = jobs.iter().map(RestoreJob::weight).sum();
                let n_workers = std::thread::available_parallelism()
                    .map_or(4, |nw| nw.get())
                    .min(8);
                if total_weight < 65_536 || jobs.len() <= 1 || n_workers <= 1 {
                    for job in jobs {
                        match job {
                            RestoreJob::F32(w, dst) => decode_f32_bytes(w, dst),
                            RestoreJob::KvInt8(w, q_dst, s_dst, gs) => {
                                quantize_kv_int8_bytes(w, q_dst, s_dst, gs);
                            }
                        }
                    }
                } else {
                    jobs.sort_unstable_by(|a, b| b.weight().cmp(&a.weight()));
                    let mut buckets: Vec<(usize, Vec<RestoreJob<'_>>)> =
                        (0..n_workers).map(|_| (0usize, Vec::new())).collect();
                    for job in jobs {
                        let best = buckets
                            .iter()
                            .enumerate()
                            .min_by_key(|(_, (w, _))| *w)
                            .map_or(0, |(i, _)| i);
                        buckets[best].0 += job.weight();
                        buckets[best].1.push(job);
                    }
                    std::thread::scope(|inner| {
                        for (_, wjobs) in buckets {
                            if wjobs.is_empty() {
                                continue;
                            }
                            inner.spawn(move || {
                                for job in wjobs {
                                    match job {
                                        RestoreJob::F32(w, dst) => decode_f32_bytes(w, dst),
                                        RestoreJob::KvInt8(w, q_dst, s_dst, gs) => {
                                            quantize_kv_int8_bytes(w, q_dst, s_dst, gs);
                                        }
                                    }
                                }
                            });
                        }
                    });
                }
            },
        );
        if !bound {
            return Ok(None);
        }
        if (!target.session.layout.verify_resident || target.session.chunk() != target.block_size)
            && target
                .session
                .set_chunk(target.verify_layout.clone(), target.block_size)
                .is_err()
        {
            return Ok(None);
        }
        if !target.session.restore_metadata_only(n, history) {
            return Ok(None);
        }
        let bind_ms = tb.elapsed().as_secs_f64() * 1e3;
        target.apply_restored_bookkeeping(
            n,
            mrope_pos,
            last_argmax_token,
            &view.tokens,
            src_is_ring,
            hist_slots,
            src_conv_write,
            gdn_state_base,
            gdn_unflushed,
            true,
        );
        target.active_verify_bucket = VerifyBucket::Base;
        target.kv_handles_bound = true;
        target.handles_bound = true;
        Ok(Some((bind_ms, src_is_ring)))
    }

    /// Directly decode and bind `RLXQ4SN1` wire bytes into Metal unified memory
    /// in parallel across P-cores while concurrently seeding the drafter on GPU.
    /// Falls back cleanly to [`SessionSnapshot::from_wire_bytes`] +
    /// [`Self::restore_session`] when targeting a non-unified-memory backend.
    pub fn restore_session_wire(&mut self, wire: &[u8]) -> Result<(usize, usize)> {
        let prof = rlx_ir::env::flag("RLX_DFLASH_PROF");
        let t0 = Instant::now();
        let view = SessionSnapshot::parse_wire_view(wire)?;
        let n = view.tokens.len();
        let past_len = view.past_len;

        if self.target.device == rlx_runtime::Device::Cpu || !view.has_extra {
            let snap = SessionSnapshot::from_wire_bytes(wire)?;
            if !self.restore_session(&snap) {
                bail!("runner declined restored RLXQ4SN1 session snapshot");
            }
            return Ok((snap.tokens.len(), snap.kv.past_len));
        }

        let scalar = |key: &str| -> Option<u64> {
            view.scalars
                .iter()
                .find(|(k, _)| *k == key)
                .map(|(_, v)| *v)
        };
        let mut tensor_map: HashMap<&str, WireTensorSlice<'_>> =
            HashMap::with_capacity(view.extra_tensors.len());
        for &(k, w) in &view.extra_tensors {
            tensor_map.insert(k, w);
        }

        let drafter_plan = if let Some(d_slots) = scalar("dflash.kv_slots").map(|v| v as usize) {
            let Some(verbatim) = view
                .u32_vecs
                .iter()
                .find(|(k, _)| *k == "dflash.verbatim")
                .map(|(_, v)| v.clone())
            else {
                bail!("runner declined restored RLXQ4SN1 session snapshot");
            };
            let Some(rng_slice) = view
                .u32_vecs
                .iter()
                .find(|(k, _)| *k == "dflash.rng")
                .map(|(_, v)| v.as_slice())
            else {
                bail!("runner declined restored RLXQ4SN1 session snapshot");
            };
            let Ok(rng_words): Result<[u32; 11], _> = rng_slice.try_into() else {
                bail!("runner declined restored RLXQ4SN1 session snapshot");
            };
            let Some(d_n_past) = scalar("dflash.n_past").map(|v| v as usize) else {
                bail!("runner declined restored RLXQ4SN1 session snapshot");
            };
            let Some(d_kv_dim) = scalar("dflash.kv_dim").map(|v| v as usize) else {
                bail!("runner declined restored RLXQ4SN1 session snapshot");
            };
            let burst_in = scalar("dflash.burst_in") == Some(1);
            let burst_streak = scalar("dflash.burst_streak").unwrap_or(0) as usize;
            let mut d_cache = Vec::with_capacity(d_slots);
            for slot in 0..d_slots {
                let key = format!("dflash.kv.{slot}");
                let Some(&w) = tensor_map.get(key.as_str()) else {
                    bail!("runner declined restored RLXQ4SN1 session snapshot");
                };
                let mut v = vec![0.0f32; w.count];
                decode_wire_floats_into_slice(w.src, &mut v, w.fmt);
                d_cache.push(v);
            }
            let calibrator_words = view
                .u32_vecs
                .iter()
                .find(|(k, _)| *k == "dflash.calibrator")
                .map(|(_, v)| {
                    v.as_chunks::<2>()
                        .0
                        .iter()
                        .map(|c| f64::from_bits((c[0] as u64) | ((c[1] as u64) << 32)))
                        .collect()
                })
                .unwrap_or_default();
            DrafterRestoreWork::Full(DflashDrafterState {
                n_past: d_n_past,
                kv_dim: d_kv_dim,
                cache: d_cache,
                verbatim_history: verbatim,
                burst_in,
                burst_streak,
                rng_words,
                calibrator_words,
            })
        } else if let Some(&taps_w) = tensor_map.get("dflash.taps")
            && taps_w.count > 0
            && self.target.tap_width > 0
            && taps_w.count.is_multiple_of(self.target.tap_width)
        {
            if let Some(w) = scalar("dflash.taps.width").map(|v| v as usize)
                && w != self.target.tap_width
            {
                bail!("runner declined restored RLXQ4SN1 session snapshot");
            }
            let mut taps = Vec::with_capacity(taps_w.count);
            // SAFETY: `f32` has no drop glue; `decode_wire_floats_into_slice` writes all elements.
            unsafe {
                taps.set_len(taps_w.count);
            }
            decode_wire_floats_into_slice(taps_w.src, &mut taps, taps_w.fmt);
            DrafterRestoreWork::TargetTapsOwned(taps)
        } else {
            DrafterRestoreWork::TargetCold
        };

        let target = &mut self.target;
        let drafter = &mut self.drafter;
        let cap = target.cap;
        let dflash_window = target.dflash_window;
        let tap_width = target.tap_width;

        let (drafter_res, target_res) = std::thread::scope(|s| {
            let th = s.spawn(|| Self::restore_target_wire_metal(target, &view));
            let dr = run_drafter_restore(
                drafter,
                drafter_plan,
                &view.tokens,
                cap,
                dflash_window,
                tap_width,
                prof,
            );
            let tr = th
                .join()
                .map_err(|_| anyhow::anyhow!("target wire restore panicked"))?;
            Ok::<_, anyhow::Error>((dr, tr))
        })?;

        let Some((drafter_mode_label, drafter_seed_ms)) = drafter_res else {
            bail!("runner declined restored RLXQ4SN1 session snapshot");
        };
        let Some((bind_ms, src_is_ring)) = target_res? else {
            // Host/ring-unwrap fallback after drafter has already been seeded above.
            let snap = SessionSnapshot::from_wire_bytes(wire)?;
            if !self.restore_session_inner(&snap, true) {
                bail!("runner declined restored RLXQ4SN1 session snapshot");
            }
            return Ok((snap.tokens.len(), snap.kv.past_len));
        };

        if prof {
            eprintln!(
                "[rlx-dflash-snap-prof] op=restore_wire mode={drafter_mode_label} metal_direct=true kv_q8={} qsa_long={} src_ring={src_is_ring} dst_ring={} drafter_n_past={} total_ms={:.2} drafter_seed_ms={drafter_seed_ms:.2} target_decode_bind_ms={bind_ms:.2}",
                self.target.verify_layout.kv_quant == KvQuantMode::Int8,
                self.target.verify_layout.qsa_long_ctx,
                self.target.verify_layout.lazy_gdn_ring,
                self.drafter.n_past(),
                t0.elapsed().as_secs_f64() * 1e3,
            );
        }
        Ok((n, past_len))
    }

    /// Pipelined two-stage session restore: seed the drafter on GPU from `taps_wire`
    /// concurrently while `recv_main` transfers the main target KV/GDN/PLE frame.
    /// Returns `(tokens_len, past_len, main_wire_bytes, import_after_xfer_ms)`.
    pub fn restore_session_wire_pipelined(
        &mut self,
        taps_wire: &[u8],
        recv_main: &mut dyn WirePayloadSource,
    ) -> Result<(usize, usize, usize, f64)> {
        let prof = rlx_ir::env::flag("RLX_DFLASH_PROF");
        let t0 = Instant::now();
        let taps_view = SessionSnapshot::parse_wire_view(taps_wire)?;
        let Some(&(_, taps_w)) = taps_view
            .extra_tensors
            .iter()
            .find(|(k, _)| *k == "dflash.taps")
        else {
            bail!("taps_preseed wire missing dflash.taps tensor");
        };
        if taps_w.count == 0
            || self.target.tap_width == 0
            || !taps_w.count.is_multiple_of(self.target.tap_width)
        {
            bail!("taps_preseed dflash.taps shape mismatch");
        }
        if let Some((_, w)) = taps_view
            .scalars
            .iter()
            .find(|(k, _)| *k == "dflash.taps.width")
            && (*w as usize) != self.target.tap_width
        {
            bail!("taps_preseed tap_width mismatch");
        }
        let mut taps = Vec::with_capacity(taps_w.count);
        // SAFETY: `f32` has no drop glue; `decode_wire_floats_into_slice` writes all elements.
        unsafe {
            taps.set_len(taps_w.count);
        }
        decode_wire_floats_into_slice(taps_w.src, &mut taps, taps_w.fmt);

        let cap = self.target.cap;
        let dflash_window = self.target.dflash_window;
        let tap_width = self.target.tap_width;

        let (main_wire, main_xfer_ms, t_after, drafter_res, metal_res) =
            std::thread::scope(|s| -> Result<_> {
                let drafter = &mut self.drafter;
                let target = &mut self.target;
                let taps_tokens = &taps_view.tokens;
                let dh = s.spawn(move || {
                    seed_drafter_taps(
                        drafter,
                        &taps,
                        taps_tokens,
                        cap,
                        dflash_window,
                        tap_width,
                        prof,
                    )
                });
                let (main_wire, main_xfer_ms) = recv_main
                    .recv_payload()
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                let t_after = Instant::now();
                let metal_res = if target.device != rlx_runtime::Device::Cpu {
                    let view = SessionSnapshot::parse_wire_view(main_wire)?;
                    if view.has_extra {
                        Self::restore_target_wire_metal(target, &view)?.map(
                            |(bind_ms, src_is_ring)| {
                                (view.tokens.len(), view.past_len, bind_ms, src_is_ring)
                            },
                        )
                    } else {
                        None
                    }
                } else {
                    None
                };
                let dr = dh
                    .join()
                    .map_err(|_| anyhow::anyhow!("drafter preseed thread panicked"))?;
                Ok((main_wire, main_xfer_ms, t_after, dr, metal_res))
            })?;

        let Some((drafter_mode_label, drafter_seed_ms)) = drafter_res else {
            bail!("drafter declined pre-seeded RLXQ4SN1 taps");
        };
        let main_bytes = main_wire.len();
        let metal_direct = metal_res.is_some();
        let (n, past_len, bind_ms, src_is_ring) = match metal_res {
            Some(v) => v,
            None => {
                if self.target.verify_layout.gpu_lowered_qsa_kv {
                    bail!("gpu-resident restore_target_wire_metal declined gpu_lowered_qsa_kv snapshot");
                }
                let snap = SessionSnapshot::from_wire_bytes(main_wire)?;
                let n = snap.tokens.len();
                let past_len = snap.kv.past_len;
                if !self.restore_session_inner(&snap, true) {
                    bail!("runner declined restored RLXQ4SN1 session snapshot");
                }
                (n, past_len, 0.0, false)
            }
        };
        let after_xfer_ms = t_after.elapsed().as_secs_f64() * 1e3;
        if prof {
            eprintln!(
                "[rlx-dflash-snap-prof] op=restore_wire_pipelined mode={drafter_mode_label} metal_direct={metal_direct} kv_q8={} qsa_long={} src_ring={src_is_ring} dst_ring={} drafter_n_past={} after_xfer_ms={after_xfer_ms:.2} total_ms={:.2} main_xfer_ms={main_xfer_ms:.2} drafter_seed_ms={drafter_seed_ms:.2} target_decode_bind_ms={bind_ms:.2}",
                self.target.verify_layout.kv_quant == KvQuantMode::Int8,
                self.target.verify_layout.qsa_long_ctx,
                self.target.verify_layout.lazy_gdn_ring,
                self.drafter.n_past(),
                t0.elapsed().as_secs_f64() * 1e3,
            );
        }
        Ok((n, past_len, main_bytes, after_xfer_ms))
    }

    pub fn generate_greedy(
        &mut self,
        prompt_ids: &[u32],
        n_new: usize,
        on_token: impl FnMut(u32) -> bool,
    ) -> Result<(Vec<u32>, Qwen4DflashStats)> {
        let (tokens, stats, _) =
            self.generate_greedy_with_taps(prompt_ids, n_new, false, on_token)?;
        Ok((tokens, stats))
    }

    /// Run greedy DFlash2 decoding and optionally capture prefill + accepted verify-step
    /// hidden-state taps for offline export.
    pub fn generate_greedy_with_taps(
        &mut self,
        prompt_ids: &[u32],
        n_new: usize,
        capture_taps: bool,
        on_token: impl FnMut(u32) -> bool,
    ) -> Result<(
        Vec<u32>,
        Qwen4DflashStats,
        Option<crate::tap_export::ExportedTaps>,
    )> {
        self.generate_greedy_with_taps_inner(
            prompt_ids,
            None,
            n_new,
            capture_taps,
            false,
            None,
            on_token,
        )
    }

    pub fn generate_greedy_with_taps_constrained(
        &mut self,
        prompt_ids: &[u32],
        n_new: usize,
        capture_taps: bool,
        schema: Option<&mut DflashSchemaConstraint<'_>>,
        on_token: impl FnMut(u32) -> bool,
    ) -> Result<(
        Vec<u32>,
        Qwen4DflashStats,
        Option<crate::tap_export::ExportedTaps>,
    )> {
        self.generate_greedy_with_taps_inner(
            prompt_ids,
            None,
            n_new,
            capture_taps,
            false,
            schema,
            on_token,
        )
    }

    /// Prefill `prefix_ids` with `images` into both target and drafter without
    /// emitting a first token, so `export_session()` captures the post-image
    /// state for prefix caching.
    #[cfg(feature = "vision")]
    pub fn prefill_multimodal_only(
        &mut self,
        prefix_ids: &[u32],
        images: &[crate::vision::ImageSpan<'_>],
    ) -> Result<()> {
        if images.is_empty() {
            bail!("qwen4exp(dflash): prefill_multimodal_only requires at least one image");
        }
        if self.position() > 0 {
            self.reset()?;
        }
        let embed_table = self.target.embed_host.as_deref().ok_or_else(|| {
            anyhow::anyhow!(
                "qwen4exp(dflash): multimodal prefill requires RunnerOptions::host_embed(true)"
            )
        })?;
        let (batch, next_mrope) = crate::vision::assemble_multimodal_at(
            &self.target.cfg,
            prefix_ids,
            embed_table.as_slice(),
            images,
            self.target.mrope_pos,
        )?;
        self.drafter.reset()?;
        let (pre, skipped_taps, _) = self.target.prefill_batch_impl(
            prefix_ids,
            Some(&batch.inputs_embeds),
            Some(&batch.ple_token_ids),
            Some(&batch.section_positions),
            Some(next_mrope),
            self.target.dflash_window,
        )?;
        if skipped_taps > 0 {
            self.drafter.skip_past(skipped_taps)?;
        }
        self.drafter.inject(&pre.taps, self.target.tap_width)?;
        let mut verbatim_ids = prefix_ids.to_vec();
        for span in images {
            let start = span.start.min(verbatim_ids.len());
            let end = start
                .saturating_add(span.n_tokens())
                .min(verbatim_ids.len());
            verbatim_ids[start..end].fill(u32::MAX);
        }
        self.drafter.record_history(&verbatim_ids);
        Ok(())
    }

    /// Prefill `suffix_ids` with `images` onto an already-live session
    /// (`self.position() > 0`) without resetting target or drafter state.
    #[cfg(feature = "vision")]
    pub fn prefill_multimodal_continue(
        &mut self,
        suffix_ids: &[u32],
        images: &[crate::vision::ImageSpan<'_>],
    ) -> Result<()> {
        if images.is_empty() {
            bail!("qwen4exp(dflash): prefill_multimodal_continue requires at least one image");
        }
        if self.position() == 0 {
            bail!(
                "qwen4exp(dflash): prefill_multimodal_continue requires an active session (position > 0)"
            );
        }
        let embed_table = self.target.embed_host.as_deref().ok_or_else(|| {
            anyhow::anyhow!(
                "qwen4exp(dflash): multimodal prefill requires RunnerOptions::host_embed(true)"
            )
        })?;
        let (batch, next_mrope) = crate::vision::assemble_multimodal_at(
            &self.target.cfg,
            suffix_ids,
            embed_table.as_slice(),
            images,
            self.target.mrope_pos,
        )?;
        let (pre, skipped_taps, _) = self.target.prefill_batch_impl(
            suffix_ids,
            Some(&batch.inputs_embeds),
            Some(&batch.ple_token_ids),
            Some(&batch.section_positions),
            Some(next_mrope),
            self.target.dflash_window,
        )?;
        if skipped_taps > 0 {
            self.drafter.skip_past(skipped_taps)?;
        }
        self.drafter.inject(&pre.taps, self.target.tap_width)?;
        let mut verbatim_ids = suffix_ids.to_vec();
        for span in images {
            let start = span.start.min(verbatim_ids.len());
            let end = start
                .saturating_add(span.n_tokens())
                .min(verbatim_ids.len());
            verbatim_ids[start..end].fill(u32::MAX);
        }
        self.drafter.record_history(&verbatim_ids);
        Ok(())
    }

    /// Continue greedy DFlash2 generation from an already-prefilled or
    /// restored session (`self.position() > 0`), prefilling `suffix_ids`
    /// without resetting the drafter.
    pub fn generate_greedy_continue(
        &mut self,
        suffix_ids: &[u32],
        n_new: usize,
        on_token: impl FnMut(u32) -> bool,
    ) -> Result<(Vec<u32>, Qwen4DflashStats)> {
        self.generate_greedy_continue_constrained(suffix_ids, n_new, None, on_token)
    }

    pub fn generate_greedy_continue_constrained(
        &mut self,
        suffix_ids: &[u32],
        n_new: usize,
        schema: Option<&mut DflashSchemaConstraint<'_>>,
        on_token: impl FnMut(u32) -> bool,
    ) -> Result<(Vec<u32>, Qwen4DflashStats)> {
        let (out, stats, _) = self.generate_greedy_with_taps_inner(
            suffix_ids, None, n_new, false, true, schema, on_token,
        )?;
        Ok((out, stats))
    }

    /// Zero-prefill single-turn disaggregated decode from an already-restored
    /// session (`self.position() > 0`) using the prefill node's exported greedy
    /// `anchor` token (`last_argmax_token`).
    ///
    /// When `leading_token` is `Some(t0)` (e.g. `SingleEngine` on the prefill
    /// node ran `max_tokens=1`, already committed `t0` at position `P`, and
    /// exported `anchor = t1`), emits `t0` first, then `anchor`, and then runs
    /// full DFlash2 speculative decoding from `anchor` with zero prefill calls.
    pub fn generate_greedy_from_anchor(
        &mut self,
        leading_token: Option<u32>,
        anchor: u32,
        n_new: usize,
        mut on_token: impl FnMut(u32) -> bool,
    ) -> Result<(Vec<u32>, Qwen4DflashStats)> {
        if n_new == 0 {
            return Ok((
                Vec::new(),
                Qwen4DflashStats {
                    rounds: 0,
                    drafted: 0,
                    accepted: 0,
                    emitted: 0,
                    al: 0.0,
                    acceptance_rate: 0.0,
                    prefill_ms: 0.0,
                    draft_ms: 0.0,
                    verify_ms: 0.0,
                    commit_ms: 0.0,
                    inject_ms: 0.0,
                    bucket_switches: 0,
                    bucket_switch_ms: 0.0,
                    slim_rounds: 0,
                    base_rounds: 0,
                    warm_tok_s: 0.0,
                    tap_shift: self.tap_shift,
                    capture_layers: self.capture_layers.clone(),
                },
            ));
        }
        if self.target.consumed == 0 {
            bail!("qwen4exp(dflash): generate_greedy_from_anchor requires an active restored session");
        }
        let verify_ms0 = self.target.verify_ms;
        let commit_ms0 = self.target.commit_ms;
        let bucket_switches0 = self.target.bucket_switches;
        let bucket_switch_ms0 = self.target.bucket_switch_ms;
        let slim_rounds0 = self.target.slim_rounds;
        let base_rounds0 = self.target.base_rounds;

        let mut out = Vec::with_capacity(n_new);
        if let Some(lead) = leading_token {
            out.push(lead);
            if !on_token(lead) || out.len() >= n_new {
                let emitted = out.len();
                return Ok((
                    out,
                    Qwen4DflashStats {
                        rounds: 0,
                        drafted: 0,
                        accepted: 0,
                        emitted,
                        al: 0.0,
                        acceptance_rate: 0.0,
                        prefill_ms: 0.0,
                        draft_ms: 0.0,
                        verify_ms: 0.0,
                        commit_ms: 0.0,
                        inject_ms: 0.0,
                        bucket_switches: 0,
                        bucket_switch_ms: 0.0,
                        slim_rounds: 0,
                        base_rounds: 0,
                        warm_tok_s: 0.0,
                        tap_shift: self.tap_shift,
                        capture_layers: self.capture_layers.clone(),
                    },
                ));
            }
        }

        let mut anchor = anchor;
        self.target.last_argmax_token = Some(anchor);
        self.drafter.record_history(&[anchor]);
        out.push(anchor);
        if !on_token(anchor) || out.len() >= n_new || self.target.consumed >= self.target.cap {
            let emitted = out.len();
            return Ok((
                out,
                Qwen4DflashStats {
                    rounds: 0,
                    drafted: 0,
                    accepted: 0,
                    emitted,
                    al: 0.0,
                    acceptance_rate: 0.0,
                    prefill_ms: 0.0,
                    draft_ms: 0.0,
                    verify_ms: 0.0,
                    commit_ms: 0.0,
                    inject_ms: 0.0,
                    bucket_switches: 0,
                    bucket_switch_ms: 0.0,
                    slim_rounds: 0,
                    base_rounds: 0,
                    warm_tok_s: 0.0,
                    tap_shift: self.tap_shift,
                    capture_layers: self.capture_layers.clone(),
                },
            ));
        }

        let tap_dim = self.target.tap_dim();
        let mut draft_ms = 0.0f64;
        let mut inject_ms = 0.0f64;
        let mut stats = SpecStats::default();
        let mut adaptive = AdaptiveVerifyController::new(
            self.target.slim_verify.is_some() && rlx_ir::env::flag("RLX_DFLASH_ADAPTIVE_M"),
        );
        let mut prefetched_draft: Option<Vec<u32>> = None;

        while out.len() < n_new && self.target.consumed < self.target.cap {
            let room = self.target.cap - self.target.consumed;
            let remaining = n_new - out.len();
            let max_block = self
                .target
                .burst_verify
                .as_ref()
                .map(|(_, _, c)| *c)
                .unwrap_or(self.target.block_size);
            let draft_cap = adaptive.draft_cap(max_block);
            let draft_limit = room
                .saturating_sub(1)
                .min(remaining.saturating_sub(1))
                .min(draft_cap);
            if draft_limit > 0 {
                self.target.prefetch_ple(&[anchor]);
            }
            let t_d = Instant::now();
            let mut draft = if draft_limit > 0 {
                match prefetched_draft.take() {
                    Some(d) => d,
                    None => self.drafter.propose(anchor)?,
                }
            } else {
                prefetched_draft = None;
                Vec::new()
            };
            draft_ms += t_d.elapsed().as_secs_f64() * 1e3;
            if draft.len() > draft_limit {
                draft.truncate(draft_limit);
            }
            if !draft.is_empty() {
                let mut vtoks = Vec::with_capacity(1 + draft.len());
                vtoks.push(anchor);
                vtoks.extend_from_slice(&draft);
                self.target.prefetch_ple(&vtoks);
            }

            let (step, _) = self.target.step_with_logits(anchor, &draft, false)?;
            let target_argmax: Vec<u32> = step
                .dists
                .iter()
                .map(|d| *d.ids.first().unwrap_or(&0))
                .collect();
            let accepted = accepted_prefix(&draft, &target_argmax);
            let bonus = target_argmax[accepted];
            self.target.rollback(accepted)?;

            let inject_rows = accepted + 1;
            let can_inject = self.drafter.n_past() + inject_rows <= self.target.cap;
            let mut committed = draft[..accepted].to_vec();
            committed.push(bonus);
            adaptive.record(draft.len(), accepted);
            stats.record(draft.len(), accepted, committed.len());
            anchor = bonus;
            self.target.last_argmax_token = Some(anchor);

            let mut stop = false;
            for &tok in &committed {
                out.push(tok);
                if !on_token(tok) || out.len() >= n_new {
                    stop = true;
                    break;
                }
            }
            let want_next_draft = !stop
                && self.target.consumed < self.target.cap
                && n_new.saturating_sub(out.len()) > 1
                && self.target.cap.saturating_sub(self.target.consumed) > 1;
            if self.drafter.is_remote()
                && can_inject
                && self.target.consumed < self.target.cap
                && want_next_draft
            {
                let t_i = Instant::now();
                let next_d = self.drafter.inject_and_propose(
                    &step.taps[..inject_rows * tap_dim],
                    tap_dim,
                    &committed,
                    draft.len(),
                    accepted,
                    anchor,
                )?;
                inject_ms += t_i.elapsed().as_secs_f64() * 1e3;
                prefetched_draft = Some(next_d);
            } else {
                if can_inject && self.target.consumed < self.target.cap {
                    let t_i = Instant::now();
                    self.drafter
                        .inject(&step.taps[..inject_rows * tap_dim], tap_dim)?;
                    inject_ms += t_i.elapsed().as_secs_f64() * 1e3;
                }
                self.drafter.record_history(&committed);
                self.drafter.notify_accepted(draft.len(), accepted);
            }
            if stop {
                break;
            }
        }

        let req_verify_ms = (self.target.verify_ms - verify_ms0).max(0.0);
        let req_commit_ms = (self.target.commit_ms - commit_ms0).max(0.0);
        self.drafter.log_request_summary();
        let decode_s = (draft_ms + req_verify_ms + req_commit_ms + inject_ms) / 1e3;
        let warm_tok_s = if decode_s > 0.0 {
            out.len().saturating_sub(1) as f64 / decode_s
        } else {
            0.0
        };
        let emitted = out.len();
        Ok((
            out,
            Qwen4DflashStats {
                rounds: stats.steps,
                drafted: stats.drafted,
                accepted: stats.accepted,
                emitted,
                al: stats.tokens_per_target_forward(),
                acceptance_rate: stats.acceptance_rate(),
                prefill_ms: 0.0,
                draft_ms,
                verify_ms: req_verify_ms,
                commit_ms: req_commit_ms,
                inject_ms,
                bucket_switches: self.target.bucket_switches.saturating_sub(bucket_switches0),
                bucket_switch_ms: (self.target.bucket_switch_ms - bucket_switch_ms0).max(0.0),
                slim_rounds: self.target.slim_rounds.saturating_sub(slim_rounds0),
                base_rounds: self.target.base_rounds.saturating_sub(base_rounds0),
                warm_tok_s,
                tap_shift: self.tap_shift,
                capture_layers: self.capture_layers.clone(),
            },
        ))
    }

    /// Generate up to `n_new` tokens greedily from a multimodal prompt using
    /// DFlash2 speculative decoding. Image spans must be sorted, disjoint, and
    /// built from `embed_host` (`RunnerOptions::host_embed(true)`).
    #[cfg(feature = "vision")]
    pub fn generate_greedy_multimodal(
        &mut self,
        prompt_ids: &[u32],
        images: &[crate::vision::ImageSpan<'_>],
        n_new: usize,
        on_token: impl FnMut(u32) -> bool,
    ) -> Result<(Vec<u32>, Qwen4DflashStats)> {
        self.generate_greedy_multimodal_constrained(prompt_ids, images, n_new, None, on_token)
    }

    #[cfg(feature = "vision")]
    pub fn generate_greedy_multimodal_constrained(
        &mut self,
        prompt_ids: &[u32],
        images: &[crate::vision::ImageSpan<'_>],
        n_new: usize,
        schema: Option<&mut DflashSchemaConstraint<'_>>,
        on_token: impl FnMut(u32) -> bool,
    ) -> Result<(Vec<u32>, Qwen4DflashStats)> {
        self.generate_greedy_multimodal_inner(prompt_ids, images, n_new, false, schema, on_token)
    }

    #[cfg(feature = "vision")]
    pub fn generate_greedy_multimodal_continue_constrained(
        &mut self,
        suffix_ids: &[u32],
        images: &[crate::vision::ImageSpan<'_>],
        n_new: usize,
        schema: Option<&mut DflashSchemaConstraint<'_>>,
        on_token: impl FnMut(u32) -> bool,
    ) -> Result<(Vec<u32>, Qwen4DflashStats)> {
        self.generate_greedy_multimodal_inner(suffix_ids, images, n_new, true, schema, on_token)
    }

    #[cfg(feature = "vision")]
    fn generate_greedy_multimodal_inner(
        &mut self,
        prompt_ids: &[u32],
        images: &[crate::vision::ImageSpan<'_>],
        n_new: usize,
        continue_from_live: bool,
        schema: Option<&mut DflashSchemaConstraint<'_>>,
        on_token: impl FnMut(u32) -> bool,
    ) -> Result<(Vec<u32>, Qwen4DflashStats)> {
        if images.is_empty() {
            let (out, stats, _) = self.generate_greedy_with_taps_inner(
                prompt_ids,
                None,
                n_new,
                false,
                continue_from_live,
                schema,
                on_token,
            )?;
            return Ok((out, stats));
        }
        if n_new == 0 {
            let (out, stats, _) = self.generate_greedy_with_taps_inner(
                prompt_ids,
                None,
                0,
                false,
                continue_from_live,
                schema,
                on_token,
            )?;
            return Ok((out, stats));
        }
        let embed_table = self.target.embed_host.as_deref().ok_or_else(|| {
            anyhow::anyhow!(
                "qwen4exp(dflash): multimodal prefill requires RunnerOptions::host_embed(true)"
            )
        })?;
        let (batch, next_mrope) = crate::vision::assemble_multimodal_at(
            &self.target.cfg,
            prompt_ids,
            embed_table.as_slice(),
            images,
            self.target.mrope_pos,
        )?;
        let image_spans = images.iter().map(|s| (s.start, s.n_tokens())).collect();
        let (out, stats, _) = self.generate_greedy_with_taps_inner(
            prompt_ids,
            Some(DflashMultimodalPrefill {
                inputs_embeds: &batch.inputs_embeds,
                ple_token_ids: &batch.ple_token_ids,
                section_positions: &batch.section_positions,
                next_mrope_pos: next_mrope,
                image_spans,
            }),
            n_new,
            false,
            continue_from_live,
            schema,
            on_token,
        )?;
        Ok((out, stats))
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_greedy_with_taps_inner(
        &mut self,
        prompt_ids: &[u32],
        multimodal: Option<DflashMultimodalPrefill<'_>>,
        n_new: usize,
        capture_taps: bool,
        continue_from_live: bool,
        mut schema: Option<&mut DflashSchemaConstraint<'_>>,
        mut on_token: impl FnMut(u32) -> bool,
    ) -> Result<(
        Vec<u32>,
        Qwen4DflashStats,
        Option<crate::tap_export::ExportedTaps>,
    )> {
        if n_new == 0 {
            return Ok((
                Vec::new(),
                Qwen4DflashStats {
                    rounds: 0,
                    drafted: 0,
                    accepted: 0,
                    emitted: 0,
                    al: 0.0,
                    acceptance_rate: 0.0,
                    prefill_ms: 0.0,
                    draft_ms: 0.0,
                    verify_ms: 0.0,
                    commit_ms: 0.0,
                    inject_ms: 0.0,
                    bucket_switches: 0,
                    bucket_switch_ms: 0.0,
                    slim_rounds: 0,
                    base_rounds: 0,
                    warm_tok_s: 0.0,
                    tap_shift: self.tap_shift,
                    capture_layers: self.capture_layers.clone(),
                },
                None,
            ));
        }

        if !continue_from_live {
            self.drafter.reset()?;
        }
        let verify_ms0 = self.target.verify_ms;
        let commit_ms0 = self.target.commit_ms;
        let bucket_switches0 = self.target.bucket_switches;
        let bucket_switch_ms0 = self.target.bucket_switch_ms;
        let slim_rounds0 = self.target.slim_rounds;
        let base_rounds0 = self.target.base_rounds;
        let keep_rows = if capture_taps {
            None
        } else {
            self.target.dflash_window
        };
        let (pre, skipped_taps, pre_logits) = match multimodal.as_ref() {
            Some(mm) => self.target.prefill_batch_impl(
                prompt_ids,
                Some(mm.inputs_embeds),
                Some(mm.ple_token_ids),
                Some(mm.section_positions),
                Some(mm.next_mrope_pos),
                keep_rows,
            )?,
            None => self.target.prefill_impl(prompt_ids, keep_rows)?,
        };
        let mut anchor = match schema.as_deref_mut() {
            Some(sc) => {
                let logits = pre_logits.as_deref().ok_or_else(|| {
                    anyhow::anyhow!("qwen4exp(dflash): json_schema requires full prefill logits")
                })?;
                sc.select_and_advance(logits)?
            }
            None => pre
                .dists
                .last()
                .and_then(|d| d.ids.first().copied())
                .context("qwen4exp(dflash): prefill returned no first token")?,
        };

        let tap_dim = self.target.tap_dim();
        let hidden = self.target.cfg.hidden_size;
        let vocab_size = self.target.cfg.vocab_size;
        let n_taps = self.target_layers.len();
        let mut cap_tokens: Vec<u32> = if capture_taps {
            prompt_ids.to_vec()
        } else {
            Vec::new()
        };
        let mut cap_layers: Vec<Vec<f32>> = if capture_taps {
            let mut per_layer: Vec<Vec<f32>> = (0..n_taps)
                .map(|_| Vec::with_capacity(prompt_ids.len() * hidden))
                .collect();
            for row in pre.taps.chunks_exact(tap_dim) {
                for ti in 0..n_taps {
                    per_layer[ti].extend_from_slice(&row[ti * hidden..(ti + 1) * hidden]);
                }
            }
            per_layer
        } else {
            Vec::new()
        };

        let t_inj0 = Instant::now();
        let (inject_slice, drafter_skip) = if capture_taps {
            let skip = self
                .target
                .dflash_window
                .map(|w| prompt_ids.len().saturating_sub(w))
                .unwrap_or(0);
            (&pre.taps[skip * tap_dim..], skip)
        } else {
            (pre.taps.as_slice(), skipped_taps)
        };
        if drafter_skip > 0 {
            self.drafter.skip_past(drafter_skip)?;
        }
        self.drafter.inject(inject_slice, tap_dim)?;
        if let Some(mm) = multimodal.as_ref().filter(|m| !m.image_spans.is_empty()) {
            let mut verbatim_ids = prompt_ids.to_vec();
            for &(start, len) in &mm.image_spans {
                let end = (start + len).min(verbatim_ids.len());
                verbatim_ids[start..end].fill(u32::MAX);
            }
            self.drafter.record_history(&verbatim_ids);
        } else {
            self.drafter.record_history(prompt_ids);
        }
        self.drafter.record_history(&[anchor]);
        let mut inject_ms = t_inj0.elapsed().as_secs_f64() * 1e3;
        let mut draft_ms = 0.0f64;

        let target_layers_ref = &self.target_layers;
        let capture_layers_ref = &self.capture_layers;
        let tap_shift = self.tap_shift;
        let build_exported = |tokens: Vec<u32>, next_tok: u32, layers: Vec<Vec<f32>>| {
            let mut target_tokens = Vec::with_capacity(tokens.len());
            for i in 0..tokens.len() {
                if i + 1 < tokens.len() {
                    target_tokens.push(tokens[i + 1] as i32);
                } else {
                    target_tokens.push(next_tok as i32);
                }
            }
            crate::tap_export::ExportedTaps {
                target_layers: target_layers_ref.clone(),
                capture_layers: capture_layers_ref.clone(),
                tap_shift,
                hidden_size: hidden,
                vocab_size,
                input_ids: tokens.into_iter().map(|t| t as i32).collect(),
                target_tokens,
                layers,
            }
        };

        let mut out = Vec::with_capacity(n_new);
        let mut stats = SpecStats::default();
        let mut adaptive = AdaptiveVerifyController::new(
            self.target.slim_verify.is_some() && rlx_ir::env::flag("RLX_DFLASH_ADAPTIVE_M"),
        );
        out.push(anchor);
        if !on_token(anchor) || out.len() >= n_new || self.target.consumed >= self.target.cap {
            let emitted = out.len();
            let exported = capture_taps.then(|| build_exported(cap_tokens, anchor, cap_layers));
            return Ok((
                out,
                Qwen4DflashStats {
                    rounds: 0,
                    drafted: 0,
                    accepted: 0,
                    emitted,
                    al: 0.0,
                    acceptance_rate: 0.0,
                    prefill_ms: self.target.prefill_ms,
                    draft_ms,
                    verify_ms: (self.target.verify_ms - verify_ms0).max(0.0),
                    commit_ms: (self.target.commit_ms - commit_ms0).max(0.0),
                    inject_ms,
                    bucket_switches: self.target.bucket_switches.saturating_sub(bucket_switches0),
                    bucket_switch_ms: (self.target.bucket_switch_ms - bucket_switch_ms0).max(0.0),
                    slim_rounds: self.target.slim_rounds.saturating_sub(slim_rounds0),
                    base_rounds: self.target.base_rounds.saturating_sub(base_rounds0),
                    warm_tok_s: 0.0,
                    tap_shift: self.tap_shift,
                    capture_layers: self.capture_layers.clone(),
                },
                exported,
            ));
        }

        let mut prefetched_full_draft: Option<Vec<u32>> = None;
        while out.len() < n_new && self.target.consumed < self.target.cap {
            let room = self.target.cap - self.target.consumed;
            let remaining = n_new - out.len();
            let max_block = self
                .target
                .burst_verify
                .as_ref()
                .map(|(_, _, c)| *c)
                .unwrap_or(self.target.block_size);
            let draft_cap = adaptive.draft_cap(max_block);
            let draft_limit = room
                .saturating_sub(1)
                .min(remaining.saturating_sub(1))
                .min(draft_cap);
            if draft_limit > 0 {
                self.target.prefetch_ple(&[anchor]);
            }
            let t_d = Instant::now();
            let mut draft = if draft_limit > 0 {
                match prefetched_full_draft.take() {
                    Some(d) => d,
                    None => self.drafter.propose(anchor)?,
                }
            } else {
                prefetched_full_draft = None;
                Vec::new()
            };
            draft_ms += t_d.elapsed().as_secs_f64() * 1e3;
            if draft.len() > draft_limit {
                draft.truncate(draft_limit);
            }
            if !draft.is_empty() {
                let mut vtoks = Vec::with_capacity(1 + draft.len());
                vtoks.push(anchor);
                vtoks.extend_from_slice(&draft);
                self.target.prefetch_ple(&vtoks);
            }

            let (step, verify_logits) =
                self.target
                    .step_with_logits(anchor, &draft, schema.is_some())?;
            let (accepted, bonus) = if let Some(sc) = schema.as_deref_mut() {
                let raw = verify_logits.as_deref().ok_or_else(|| {
                    anyhow::anyhow!(
                        "qwen4exp(dflash): json_schema verify requires full target logits"
                    )
                })?;
                let mut acc = 0usize;
                let mut bon = None;
                for (i, &dtok) in draft.iter().enumerate() {
                    let row_logits = &raw[i * vocab_size..(i + 1) * vocab_size];
                    let chosen = sc.select_and_advance(row_logits)?;
                    if chosen == dtok && !sc.is_stop(chosen) {
                        acc += 1;
                    } else {
                        bon = Some(chosen);
                        break;
                    }
                }
                let final_bonus = match bon {
                    Some(b) => b,
                    None => {
                        let bonus_row =
                            &raw[draft.len() * vocab_size..(draft.len() + 1) * vocab_size];
                        sc.select_and_advance(bonus_row)?
                    }
                };
                (acc, final_bonus)
            } else {
                let target_argmax: Vec<u32> = step
                    .dists
                    .iter()
                    .map(|d| *d.ids.first().unwrap_or(&0))
                    .collect();
                let acc = accepted_prefix(&draft, &target_argmax);
                (acc, target_argmax[acc])
            };
            self.target.rollback(accepted)?;

            let inject_rows = accepted + 1;
            if capture_taps {
                cap_tokens.push(anchor);
                cap_tokens.extend_from_slice(&draft[..accepted]);
                for row in step.taps[..inject_rows * tap_dim].chunks_exact(tap_dim) {
                    for ti in 0..n_taps {
                        cap_layers[ti].extend_from_slice(&row[ti * hidden..(ti + 1) * hidden]);
                    }
                }
            }
            let can_inject = self.drafter.n_past() + inject_rows <= self.target.cap;
            let mut committed = draft[..accepted].to_vec();
            committed.push(bonus);
            adaptive.record(draft.len(), accepted);
            stats.record(draft.len(), accepted, committed.len());
            anchor = bonus;
            self.target.last_argmax_token = Some(anchor);

            let mut stop = false;
            for &tok in &committed {
                out.push(tok);
                if !on_token(tok) || out.len() >= n_new {
                    stop = true;
                    break;
                }
            }
            let want_next_draft = !stop
                && self.target.consumed < self.target.cap
                && n_new.saturating_sub(out.len()) > 1
                && self.target.cap.saturating_sub(self.target.consumed) > 1;
            if self.drafter.is_remote()
                && can_inject
                && self.target.consumed < self.target.cap
                && want_next_draft
            {
                let t_i = Instant::now();
                let next_d = self.drafter.inject_and_propose(
                    &step.taps[..inject_rows * tap_dim],
                    tap_dim,
                    &committed,
                    draft.len(),
                    accepted,
                    anchor,
                )?;
                inject_ms += t_i.elapsed().as_secs_f64() * 1e3;
                prefetched_full_draft = Some(next_d);
            } else {
                if can_inject && self.target.consumed < self.target.cap {
                    let t_i = Instant::now();
                    self.drafter
                        .inject(&step.taps[..inject_rows * tap_dim], tap_dim)?;
                    inject_ms += t_i.elapsed().as_secs_f64() * 1e3;
                }
                self.drafter.record_history(&committed);
                self.drafter.notify_accepted(draft.len(), accepted);
            }
            if stop {
                break;
            }
        }

        let req_verify_ms = (self.target.verify_ms - verify_ms0).max(0.0);
        let req_commit_ms = (self.target.commit_ms - commit_ms0).max(0.0);
        let decode_s = (draft_ms + req_verify_ms + req_commit_ms + inject_ms) / 1e3;
        let warm_tok_s = if decode_s > 0.0 {
            out.len().saturating_sub(1) as f64 / decode_s
        } else {
            0.0
        };
        let emitted = out.len();
        self.drafter.log_request_summary();
        let exported = capture_taps.then(|| build_exported(cap_tokens, anchor, cap_layers));
        Ok((
            out,
            Qwen4DflashStats {
                rounds: stats.steps,
                drafted: stats.drafted,
                accepted: stats.accepted,
                emitted,
                al: stats.tokens_per_target_forward(),
                acceptance_rate: stats.acceptance_rate(),
                prefill_ms: self.target.prefill_ms,
                draft_ms,
                verify_ms: req_verify_ms,
                commit_ms: req_commit_ms,
                inject_ms,
                bucket_switches: self.target.bucket_switches.saturating_sub(bucket_switches0),
                bucket_switch_ms: (self.target.bucket_switch_ms - bucket_switch_ms0).max(0.0),
                slim_rounds: self.target.slim_rounds.saturating_sub(slim_rounds0),
                base_rounds: self.target.base_rounds.saturating_sub(base_rounds0),
                warm_tok_s,
                tap_shift: self.tap_shift,
                capture_layers: self.capture_layers.clone(),
            },
            exported,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::{
        AdaptiveVerifyController, DflashSchemaConstraint, pack_gdn_conv_to_ring,
        pack_taps_f32_to_f16_bytes, qwen4_dflash_burst_enabled, unpack_taps_f16_bytes_to_f32,
        unwrap_gdn_conv_ring,
    };
    use crate::decode::GDN_CONV_RING_SLOTS;
    use rlx_runtime::model::json_schema::JsonSchema;

    #[test]
    fn gdn_conv_ring_pack_and_unwrap_roundtrip_all_cursors() {
        let conv_dim = 12;
        let hist_slots = 3;
        let linear: Vec<f32> = (0..hist_slots * conv_dim).map(|i| (i as f32) * 0.25 + 1.0).collect();

        // Pack into ring at cursor = hist_slots, then unwrap back.
        let packed = pack_gdn_conv_to_ring(&linear, conv_dim, hist_slots).expect("pack");
        assert_eq!(packed.len(), GDN_CONV_RING_SLOTS * conv_dim);
        let unwrapped =
            unwrap_gdn_conv_ring(&packed, conv_dim, hist_slots, hist_slots).expect("unwrap");
        assert_eq!(unwrapped, linear);

        // Verify wrap-around unwrap across every possible ring write cursor 0..GDN_CONV_RING_SLOTS.
        for write_cursor in 0..GDN_CONV_RING_SLOTS {
            let mut ring = vec![-99.0f32; GDN_CONV_RING_SLOTS * conv_dim];
            for t in 0..hist_slots {
                let slot = (write_cursor + GDN_CONV_RING_SLOTS - hist_slots + t)
                    % GDN_CONV_RING_SLOTS;
                ring[slot * conv_dim..(slot + 1) * conv_dim]
                    .copy_from_slice(&linear[t * conv_dim..(t + 1) * conv_dim]);
            }
            let got = unwrap_gdn_conv_ring(&ring, conv_dim, hist_slots, write_cursor)
                .expect("unwrap wrap");
            assert_eq!(got, linear, "mismatch at write_cursor={write_cursor}");
        }
    }

    #[test]
    fn adaptive_verify_controller_switches_to_slim_and_recovers() {
        let mut ctrl = AdaptiveVerifyController::new(true);
        assert_eq!(ctrl.draft_cap(8), 7);
        for _ in 0..8 {
            ctrl.record(7, 1);
        }
        assert_eq!(ctrl.draft_cap(8), 3);
        // After two consecutive 3/3 accepts in slim mode, recovers back to full 7.
        ctrl.record(3, 3);
        ctrl.record(3, 3);
        assert_eq!(ctrl.draft_cap(8), 7);
        // Single accepted=3 out of 7 after recovery must not immediately drop back into slim.
        ctrl.record(7, 3);
        assert_eq!(ctrl.draft_cap(8), 7);
    }

    #[test]
    fn adaptive_verify_controller_respects_burst_block_size() {
        let disabled = AdaptiveVerifyController::new(false);
        assert_eq!(disabled.draft_cap(8), 7);
        assert_eq!(disabled.draft_cap(16), 15);

        let enabled = AdaptiveVerifyController::new(true);
        assert_eq!(enabled.draft_cap(8), 7);
        assert_eq!(enabled.draft_cap(16), 15);
    }

    #[test]
    fn qwen4_dflash_burst_defaults_off_and_respects_overrides() {
        assert!(!qwen4_dflash_burst_enabled(None, None));
        assert!(!qwen4_dflash_burst_enabled(Some("0"), None));
        assert!(qwen4_dflash_burst_enabled(Some("1"), None));
        assert!(qwen4_dflash_burst_enabled(Some("true"), None));
        assert!(!qwen4_dflash_burst_enabled(Some("1"), Some("1")));
        assert!(qwen4_dflash_burst_enabled(Some("1"), Some("0")));
    }

    #[test]
    fn dflash_schema_constraint_enforces_compact_json_and_stops() {
        let raw_schema = serde_json::json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "a": {"type": "string", "enum": ["click", "wait"]},
                "x": {"type": "integer", "minimum": 0, "maximum": 1000}
            },
            "required": ["a"]
        });
        let schema = JsonSchema::compile(&raw_schema).expect("compile compact action schema");
        let vocab = [
            "Sure!",      // 0 (invalid prose, highest raw logit)
            "{\"a\":\"",  // 1
            "click",      // 2
            "\",\"x\":",  // 3
            "123",        // 4
            "}",          // 5
            "\n  ",       // 6 (valid whitespace mid-object unless lower-scored than 1)
            "<|im_end|>", // 7 (stop id)
        ];
        let mut detok = |id: u32| Ok(vocab[id as usize].to_string());
        let mut sc = DflashSchemaConstraint::new(&schema, vec![7], &mut detok);

        // Step 0: argmax points to prose (0), schema must reject 0 and select 1 (`{"a":"`).
        let step0 = [100.0, 9.0, -5.0, -5.0, -5.0, -5.0, -5.0, 1.0];
        let t0 = sc.select_and_advance(&step0).expect("step0");
        assert_eq!(t0, 1);

        // Step 1..4: complete `{"a":"click","x":123}`.
        let step1 = [50.0, -5.0, 8.0, -5.0, -5.0, -5.0, -5.0, 1.0];
        assert_eq!(sc.select_and_advance(&step1).expect("step1"), 2);
        let step2 = [50.0, -5.0, -5.0, 7.0, -5.0, -5.0, -5.0, 1.0];
        assert_eq!(sc.select_and_advance(&step2).expect("step2"), 3);
        let step3 = [50.0, -5.0, -5.0, -5.0, 6.0, -5.0, -5.0, 1.0];
        assert_eq!(sc.select_and_advance(&step3).expect("step3"), 4);
        let step4 = [50.0, -5.0, -5.0, -5.0, -5.0, 5.0, -5.0, 1.0];
        assert_eq!(sc.select_and_advance(&step4).expect("step4"), 5);

        assert!(sc.prefix.complete(), "JSON should be complete after '}}'");
        // Step 5: once complete, non-stop argmax must be overridden by stop_id (7).
        let step5 = [99.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 1.0];
        let t5 = sc.select_and_advance(&step5).expect("step5");
        assert_eq!(t5, 7);
        assert!(sc.is_stop(t5));
    }

    #[test]
    fn f16_tap_pack_unpack_roundtrip_preserves_activation_precision() {
        let src: Vec<f32> = (-64..64).map(|i| i as f32 * 0.125).collect();
        let packed = pack_taps_f32_to_f16_bytes(&src);
        assert_eq!(packed.len(), src.len() * 2);
        let restored = unpack_taps_f16_bytes_to_f32(&packed).unwrap();
        for (&a, &b) in src.iter().zip(restored.iter()) {
            assert!((a - b).abs() <= 1e-3, "f16 mismatch: {a} vs {b}");
        }
        assert!(unpack_taps_f16_bytes_to_f32(&[1, 2, 3]).is_err());
    }
}
