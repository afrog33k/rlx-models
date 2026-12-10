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

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use rlx_core::flow_util::compile_built;
use rlx_dflash::config::DflashConfig;
use rlx_dflash::runner::{DflashDrafter, DflashTarget, DrafterOptions, HfDflashLoader, TargetStep};
use rlx_dflash::speculate::{SpecStats, accepted_prefix};
use rlx_runtime::spec_decode::SparseDist;
use rlx_runtime::{CompiledGraph, search::argmax_u32};

use crate::attention::KvQuantMode;
use crate::config::{PleHash, Qwen4ExpConfig};
use crate::decode::{
    DecodeLayout, DecodeNames, DecodeSession, DecodeStepOpts, GDN_CONV_RING_SLOTS,
    GDN_RING_CTRL_INPUT, GDN_SCAN_RING_SLOTS, LAST_ROW_INPUT, ScanState,
    build_qwen4exp_step_flow_with_rocm_fused, commit_qsa_kv_gpu_step,
};
use crate::flow::{EMBED_KEY, OutputKind, ROPE_COS_INPUT, ROPE_SIN_INPUT};
use crate::ple::{GgufPleRows, PleRowSource, RamPleRows, ngram_embeddings, ple_embed_input};
use crate::rope::{mrope_tables, text_section_pos};
use crate::runner::{
    RunnerOptions, discover_split_ple_shard, host_embeds_for, next_param_scope, path_str,
    with_weight_source,
};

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
    pub warm_tok_s: f64,
    pub tap_shift: usize,
    pub capture_layers: Vec<usize>,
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
    burst_verify: Option<(CompiledGraph, DecodeLayout, usize)>,
    active_verify_is_burst: bool,
    resident_handle_names: Vec<String>,
    prefill: Option<(CompiledGraph, DecodeLayout, usize)>,
    ple: Option<Box<dyn PleRowSource + Send>>,
    ple_modules: Vec<usize>,
    embed_host: Option<Arc<Vec<f32>>>,
    consumed: usize,
    handles_bound: bool,
    kv_handles_bound: bool,
    prefill_handles_prepared: bool,
    dflash_window: Option<usize>,
    gdn_conv_write: usize,
    gdn_state_base: usize,
    gdn_unflushed: usize,
    gdn_ring_ctrl: [f32; 5],
    verify_toks: Vec<u32>,
    verify_ids: Vec<f32>,
    verify_pos: Vec<[usize; 4]>,
    last_step: Option<(usize, Vec<u32>)>,
    prefill_ms: f64,
    verify_ms: f64,
    commit_ms: f64,
}

impl Qwen4DflashTarget {
    fn ple_inputs(&mut self, toks: &[u32]) -> Result<Vec<(String, Vec<f32>)>> {
        let mut ple_bufs = Vec::with_capacity(self.ple_modules.len());
        if !self.ple_modules.is_empty() {
            let rows = self.ple.as_mut().context(
                "qwen4exp: checkpoint has a PLE layer but no n-gram row source was opened",
            )?;
            let history = self.session.ngram_history().to_vec();
            for &idx in &self.ple_modules {
                let hash = PleHash::derive(&self.cfg, idx);
                let emb = ngram_embeddings(&hash, toks, &history, self.cfg.ple_head_dim, |r| {
                    rows.row(r)
                })?;
                ple_bufs.push((ple_embed_input(idx), emb));
            }
        }
        Ok(ple_bufs)
    }

    fn bind_resident_handles(&mut self) -> Result<()> {
        if self.handles_bound {
            return Ok(());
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
            for ai in 0..self.names.attn.len() {
                let (k_buf, v_buf) = self.session.attn_cache(ai);
                if !self.verify.bind_gpu_handle(&self.names.attn[ai][0], k_buf)
                    || !self.verify.bind_gpu_handle(&self.names.attn[ai][1], v_buf)
                {
                    bail!("qwen4exp(dflash): resident KV handle binding failed on layer {ai}");
                }
                if let Some((b_verify, _, _)) = self.burst_verify.as_mut()
                    && (!b_verify.bind_gpu_handle(&self.names.attn[ai][0], k_buf)
                        || !b_verify.bind_gpu_handle(&self.names.attn[ai][1], v_buf))
                {
                    bail!(
                        "qwen4exp(dflash): burst resident KV handle binding failed on layer {ai}"
                    );
                }
            }
            self.kv_handles_bound = true;
        }
        for gi in 0..self.names.gdn.len() {
            if self.verify_layout.lazy_gdn_ring {
                let gdn_conv_dim = self.cfg.gdn_conv_dim();
                let mut conv_ring = vec![0.0f32; GDN_CONV_RING_SLOTS * gdn_conv_dim];
                let hist = self.session.gdn_conv(gi);
                conv_ring[..hist.len()].copy_from_slice(hist);
                let gdn_ring_stride =
                    2 * self.cfg.n_v_heads() * self.cfg.ssm_state_size + self.cfg.n_v_heads();
                let gdn_ring = vec![0.0f32; GDN_SCAN_RING_SLOTS * gdn_ring_stride];
                if !self
                    .verify
                    .bind_gpu_handle(&self.names.gdn[gi][0], &conv_ring)
                    || !self
                        .verify
                        .bind_gpu_handle(&self.names.gdn[gi][1], self.session.gdn_scan(gi))
                    || !self
                        .verify
                        .bind_gpu_handle(&self.names.gdn_ring[gi], &gdn_ring)
                {
                    bail!(
                        "qwen4exp(dflash): resident lazy-ring GDN handle binding failed on linear layer {gi}"
                    );
                }
                if let Some((b_verify, _, _)) = self.burst_verify.as_mut()
                    && (!b_verify.bind_gpu_handle(&self.names.gdn[gi][0], &conv_ring)
                        || !b_verify
                            .bind_gpu_handle(&self.names.gdn[gi][1], self.session.gdn_scan(gi))
                        || !b_verify.bind_gpu_handle(&self.names.gdn_ring[gi], &gdn_ring))
                {
                    bail!(
                        "qwen4exp(dflash): burst lazy-ring GDN handle binding failed on linear layer {gi}"
                    );
                }
            } else {
                if !self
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
                if let Some((b_verify, _, _)) = self.burst_verify.as_mut()
                    && (!b_verify
                        .bind_gpu_handle(&self.names.gdn[gi][0], self.session.gdn_conv(gi))
                        || !b_verify
                            .bind_gpu_handle(&self.names.gdn[gi][1], self.session.gdn_scan(gi)))
                {
                    bail!(
                        "qwen4exp(dflash): burst resident GDN handle binding failed on linear layer {gi}"
                    );
                }
            }
        }
        for pi in 0..self.names.ple.len() {
            if !self
                .verify
                .bind_gpu_handle(&self.names.ple[pi], self.session.ple_conv(pi))
            {
                bail!("qwen4exp(dflash): resident PLE handle binding failed on PLE layer {pi}");
            }
            if let Some((b_verify, _, _)) = self.burst_verify.as_mut()
                && !b_verify.bind_gpu_handle(&self.names.ple[pi], self.session.ple_conv(pi))
            {
                bail!(
                    "qwen4exp(dflash): burst resident PLE handle binding failed on PLE layer {pi}"
                );
            }
        }
        self.handles_bound = true;
        Ok(())
    }

    fn switch_verify_mode(&mut self, use_burst: bool) -> Result<()> {
        if use_burst == self.active_verify_is_burst {
            return Ok(());
        }
        let Some((b_verify, b_layout, b_chunk)) = self.burst_verify.as_mut() else {
            return Ok(());
        };
        let names: Vec<&str> = self
            .resident_handle_names
            .iter()
            .map(String::as_str)
            .collect();
        let (ok, new_layout, new_chunk) = if use_burst {
            (
                b_verify.copy_gpu_handles_from(&self.verify, &names),
                b_layout.clone(),
                *b_chunk,
            )
        } else {
            (
                self.verify.copy_gpu_handles_from(b_verify, &names),
                self.verify_layout.clone(),
                self.block_size,
            )
        };
        if !ok {
            bail!(
                "qwen4exp(dflash): D2D resident handle sync failed on verify switch (use_burst={use_burst})"
            );
        }
        self.session.set_chunk(new_layout, new_chunk)?;
        self.active_verify_is_burst = use_burst;
        Ok(())
    }

    fn commit_resident(&mut self, start_pos: usize, committed: &[u32]) -> Result<()> {
        let commit = committed.len();
        let max_commit = if self.active_verify_is_burst {
            self.burst_verify
                .as_ref()
                .map(|(_, _, c)| *c)
                .unwrap_or(self.block_size)
        } else {
            self.block_size
        };
        if commit == 0 || commit > max_commit {
            bail!("qwen4exp(dflash): invalid commit length {commit} (max_commit={max_commit})");
        }
        let gdn_conv_dim = self.cfg.gdn_conv_dim();
        let ple_conv_dim = self.cfg.hc_dim();
        let kv_w = self.cfg.num_key_value_heads * self.cfg.head_dim;

        let (active_graph, active_layout) = if self.active_verify_is_burst {
            let (bg, bl, _) = self
                .burst_verify
                .as_mut()
                .context("qwen4exp(dflash): active burst verify missing")?;
            (bg, bl as &DecodeLayout)
        } else {
            (&mut self.verify, &self.verify_layout)
        };

        if active_layout.lazy_gdn_ring {
            self.gdn_unflushed += commit;
            self.gdn_conv_write = (self.gdn_conv_write + commit) % GDN_CONV_RING_SLOTS;
        } else {
            for gi in 0..self.names.gdn.len() {
                let conv_len = self.session.gdn_conv(gi).len();
                let conv_out = active_layout.gdn_conv_out_indices[gi];
                if !active_graph.copy_output_to_handle(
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
                if !active_graph.copy_output_to_handle(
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
            if !active_graph.copy_output_to_handle(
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
            let active_chunk = if self.active_verify_is_burst {
                max_commit
            } else {
                self.block_size
            };
            commit_qsa_kv_gpu_step(
                active_graph,
                active_layout,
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
                if !active_graph.copy_output_to_handle(
                    &self.names.attn[ai][0],
                    k_out,
                    0,
                    dst_off,
                    span,
                ) || !active_graph.copy_output_to_handle(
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
        self.consumed += commit;
        Ok(())
    }

    fn run_verify_chunk(&mut self, batch: &[u32]) -> Result<(Vec<f32>, Vec<f32>, bool)> {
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
        self.bind_resident_handles()?;
        let use_burst = self.burst_verify.is_some() && real > self.block_size;
        self.switch_verify_mode(use_burst)?;

        let active_chunk = if use_burst {
            max_chunk
        } else {
            self.block_size
        };
        self.verify_toks[..active_chunk].fill(self.cfg.ple_eos_token_id);
        self.verify_toks[..real].copy_from_slice(batch);
        for (dst, &src) in self.verify_ids[..active_chunk]
            .iter_mut()
            .zip(self.verify_toks[..active_chunk].iter())
        {
            *dst = src as f32;
        }
        for (i, pos_slot) in self.verify_pos[..active_chunk].iter_mut().enumerate() {
            *pos_slot = text_section_pos(start_pos + i);
        }
        let (cos, sin) = mrope_tables(
            &self.cfg,
            active_chunk,
            Some(&self.verify_pos[..active_chunk]),
        );
        let toks_copy = self.verify_toks[..active_chunk].to_vec();
        let ple_bufs = self.ple_inputs(&toks_copy)?;
        let host_embeds = host_embeds_for(
            self.embed_host.as_deref().map(Vec::as_slice),
            self.cfg.vocab_size,
            self.cfg.hidden_size,
            &toks_copy,
        );
        self.session.set_real_len(real)?;
        if self.session.layout.gpu_lowered_qsa_kv {
            self.session.prepare_qsa_gpu_ctrl(&self.cfg)?;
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

        let (active_graph, active_layout) = if use_burst {
            let (bg, bl, _) = self
                .burst_verify
                .as_mut()
                .context("qwen4exp(dflash): active burst verify missing")?;
            (bg, bl as &DecodeLayout)
        } else {
            (&mut self.verify, &self.verify_layout)
        };
        let argmax_logits = active_layout.argmax_logits;
        let taps_idx = active_layout
            .taps_out_index
            .context("qwen4exp(dflash): verify graph missing taps output")?;
        let mut outs = active_graph.run_read_outputs(&inputs, Some(&[0, taps_idx]));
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

impl Qwen4DflashTarget {
    fn prefill_impl(
        &mut self,
        prompt: &[u32],
        keep_tail_rows: Option<usize>,
    ) -> Result<(TargetStep, usize)> {
        if prompt.is_empty() {
            bail!("qwen4exp(dflash): prefill requires non-empty prompt");
        }
        if prompt.len() > self.cap {
            bail!(
                "qwen4exp(dflash): prompt length {} exceeds capacity {}",
                prompt.len(),
                self.cap
            );
        }
        let t0 = Instant::now();
        let keep_start = keep_tail_rows
            .map(|w| prompt.len().saturating_sub(w))
            .unwrap_or(0);
        let mut all_taps = Vec::with_capacity((prompt.len() - keep_start) * self.tap_width);
        let mut last_logits = Vec::new();

        let mut first_tok = 0u32;
        if let Some((mut prefill_graph, prefill_layout, chunk)) = self.prefill.take() {
            let taps_idx = prefill_layout
                .taps_out_index
                .context("qwen4exp(dflash): prefill graph missing taps output")?;
            let gpu_qsa_kv = prefill_layout.gpu_lowered_qsa_kv;
            if gpu_qsa_kv && !self.prefill_handles_prepared {
                for ai in 0..self.names.attn.len() {
                    let kv_names: Vec<&str> = if prefill_layout.kv_quant == KvQuantMode::Int8 {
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
                        if !prefill_graph.prepare_resident_gpu_handle(hn) {
                            bail!("qwen4exp(dflash): prefill handle prep failed for {hn}");
                        }
                    }
                    if prefill_layout.qsa_long_ctx {
                        for hn in [
                            self.names.idx_pooled[ai].as_str(),
                            self.names.idx_tail[ai].as_str(),
                        ] {
                            if !prefill_graph.prepare_resident_gpu_handle(hn) {
                                bail!("qwen4exp(dflash): prefill QSA handle prep failed for {hn}");
                            }
                        }
                    }
                }
                self.prefill_handles_prepared = true;
            }
            let res: Result<()> = (|| {
                let mut at = 0usize;
                while at < prompt.len() {
                    let real = (prompt.len() - at).min(chunk);
                    let mut toks = vec![self.cfg.ple_eos_token_id; chunk];
                    toks[..real].copy_from_slice(&prompt[at..at + real]);
                    let ids: Vec<f32> = toks.iter().map(|&t| t as f32).collect();
                    let pos = self.session.position();
                    let positions: Vec<[usize; 4]> =
                        (0..chunk).map(|i| text_section_pos(pos + i)).collect();
                    let (cos, sin) = mrope_tables(&self.cfg, chunk, Some(&positions));
                    let ple_bufs = self.ple_inputs(&toks)?;
                    let host_embeds = host_embeds_for(
                        self.embed_host.as_deref().map(Vec::as_slice),
                        self.cfg.vocab_size,
                        self.cfg.hidden_size,
                        &toks,
                    );
                    self.session.set_real_len(real)?;
                    if gpu_qsa_kv {
                        self.session.prepare_qsa_gpu_ctrl(&self.cfg)?;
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
                            &mut prefill_graph,
                            &prefill_layout,
                            &self.names,
                            &self.cfg,
                            pos,
                            real,
                            chunk,
                        )?;
                    }
                    for &t in &toks[..real] {
                        self.session.push_token(t);
                    }
                    let chunk_end = at + real;
                    if chunk_end > keep_start {
                        let s_tok = keep_start.saturating_sub(at);
                        all_taps.extend_from_slice(
                            &taps[s_tok * self.tap_width..real * self.tap_width],
                        );
                    }
                    self.consumed += real;
                    at += real;
                }
                Ok(())
            })();
            if res.is_ok() && gpu_qsa_kv {
                let mut hnames: Vec<&str> = Vec::new();
                for ai in 0..self.names.attn.len() {
                    if prefill_layout.kv_quant == KvQuantMode::Int8 {
                        hnames.push(self.names.attn_q[ai][0].as_str());
                        hnames.push(self.names.attn_q[ai][1].as_str());
                        hnames.push(self.names.attn_scale[ai][0].as_str());
                        hnames.push(self.names.attn_scale[ai][1].as_str());
                    } else {
                        hnames.push(self.names.attn[ai][0].as_str());
                        hnames.push(self.names.attn[ai][1].as_str());
                    }
                    if prefill_layout.qsa_long_ctx {
                        hnames.push(self.names.idx_pooled[ai].as_str());
                        hnames.push(self.names.idx_tail[ai].as_str());
                    }
                }
                if !hnames.is_empty() {
                    if !self.verify.copy_gpu_handles_from(&prefill_graph, &hnames) {
                        self.prefill = Some((prefill_graph, prefill_layout, chunk));
                        bail!("qwen4exp(dflash): D2D sync prefill -> verify QSA/KV handles failed");
                    }
                    if let Some((b_verify, _, _)) = self.burst_verify.as_mut()
                        && !b_verify.copy_gpu_handles_from(&prefill_graph, &hnames)
                    {
                        self.prefill = Some((prefill_graph, prefill_layout, chunk));
                        bail!(
                            "qwen4exp(dflash): D2D sync prefill -> burst verify QSA/KV handles failed"
                        );
                    }
                    self.kv_handles_bound = true;
                }
            }
            self.prefill = Some((prefill_graph, prefill_layout, chunk));
            res?;
            self.session
                .set_chunk(self.verify_layout.clone(), self.block_size)?;
            self.bind_resident_handles()?;
            first_tok = argmax_u32(&last_logits);
        } else {
            let mut at = 0usize;
            while at < prompt.len() {
                let real = (prompt.len() - at).min(self.block_size);
                let batch = &prompt[at..at + real];
                let start_pos = self.session.position();
                let (logits_or_toks, taps, argmax_logits) = self.run_verify_chunk(batch)?;
                if argmax_logits {
                    first_tok = logits_or_toks[real - 1] as u32;
                } else {
                    let row_off = (real - 1) * self.cfg.vocab_size;
                    last_logits = logits_or_toks[row_off..row_off + self.cfg.vocab_size].to_vec();
                    first_tok = argmax_u32(&last_logits);
                }
                self.commit_resident(start_pos, batch)?;
                let chunk_end = at + real;
                if chunk_end > keep_start {
                    let s_tok = keep_start.saturating_sub(at);
                    all_taps
                        .extend_from_slice(&taps[s_tok * self.tap_width..real * self.tap_width]);
                }
                at += real;
            }
        }
        self.prefill_ms += t0.elapsed().as_secs_f64() * 1e3;
        Ok((
            TargetStep {
                dists: vec![SparseDist {
                    ids: vec![first_tok],
                    probs: vec![1.0],
                }],
                taps: all_taps,
            },
            keep_start,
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
        self.verify_ms += t0.elapsed().as_secs_f64() * 1e3;
        self.last_step = Some((start_pos, batch));
        Ok(TargetStep {
            dists,
            taps: taps[..need_taps].to_vec(),
        })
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

/// Integrated Qwen4Exp + DFlash2 speculative decoding runner.
pub struct Qwen4DflashRunner {
    drafter: DflashDrafter,
    target: Qwen4DflashTarget,
    tap_shift: usize,
    capture_layers: Vec<usize>,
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

impl Qwen4DflashRunner {
    pub fn open(
        gguf_path: impl AsRef<Path>,
        dflash_path: impl AsRef<Path>,
        opts: RunnerOptions,
    ) -> Result<Self> {
        let gguf = gguf_path.as_ref();
        let dflash = dflash_path.as_ref();
        let (cfg_path, weights_path) = resolve_dflash_paths(dflash)?;
        let dflash_json: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(&cfg_path)
                .with_context(|| format!("qwen4exp(dflash): reading {cfg_path:?}"))?,
        )
        .with_context(|| format!("qwen4exp(dflash): parsing {cfg_path:?}"))?;
        let dflash_cfg = DflashConfig::from_hf_json(&dflash_json)?;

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
        } else {
            cap
        };
        let scope = next_param_scope(gguf);
        let fused = crate::common::qwen4_fused_ops_for(opts.device);
        let rocm_fused = crate::common::qwen4_rocm_fused_ops_for(opts.device);

        let mut target_loader = rlx_core::weight_loader::load_from_path(path_str(gguf)?)?;

        let embed_host = if opts.host_embed {
            let mut owned_emb_loader;
            let loader_ref = if opts.packed {
                target_loader.as_mut()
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

        let use_lazy_gdn = rocm_fused && !rlx_ir::env::flag("RLX_QWEN4_NO_LAZY_GDN");
        let use_gpu_argmax = rocm_fused && !rlx_ir::env::flag("RLX_QWEN4_NO_GPU_ARGMAX");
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
        let verify_loader_ref = if opts.packed {
            target_loader.as_mut()
        } else {
            owned_verify_loader = rlx_core::weight_loader::load_from_path(path_str(gguf)?)?;
            owned_verify_loader.as_mut()
        };
        let (verify_built, verify_layout) =
            with_weight_source(&cfg, verify_loader_ref, opts.packed, |src| {
                build_qwen4exp_step_flow_with_rocm_fused(
                    &cfg,
                    src,
                    cap,
                    block_size,
                    OutputKind::Logits,
                    ScanState::Portable,
                    verify_opts.clone(),
                    fused,
                    rocm_fused,
                )
            })?;
        let verify_compiled = rlx_runtime::with_param_sharing_scope(&scope, || {
            compile_built(verify_built, opts.device)
        })?;

        let prefill = if opts.prefill_chunk > 1 {
            let chunk = opts.prefill_chunk;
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
            let mut pre_loader = rlx_core::weight_loader::load_from_path(path_str(gguf)?)?;
            let (pre_built, pre_layout) =
                with_weight_source(&cfg, pre_loader.as_mut(), opts.packed, |src| {
                    build_qwen4exp_step_flow_with_rocm_fused(
                        &cfg,
                        src,
                        cap,
                        chunk,
                        OutputKind::Logits,
                        ScanState::Portable,
                        pre_opts,
                        fused,
                        rocm_fused,
                    )
                })?;
            let pre_compiled = rlx_runtime::with_param_sharing_scope(&scope, || {
                compile_built(pre_built, opts.device)
            })?;
            Some((pre_compiled, pre_layout, chunk))
        } else {
            None
        };

        let draft_loader = rlx_core::weight_loader::load_from_path(path_str(&weights_path)?)?;
        let burst_verify = if burst_block > block_size {
            let mut burst_loader = rlx_core::weight_loader::load_from_path(path_str(gguf)?)?;
            let (b_built, b_layout) =
                with_weight_source(&cfg, burst_loader.as_mut(), opts.packed, |src| {
                    build_qwen4exp_step_flow_with_rocm_fused(
                        &cfg,
                        src,
                        cap,
                        burst_block,
                        OutputKind::Logits,
                        ScanState::Portable,
                        verify_opts.clone(),
                        fused,
                        rocm_fused,
                    )
                })?;
            let b_compiled = rlx_runtime::with_param_sharing_scope(&scope, || {
                compile_built(b_built, opts.device)
            })?;
            Some((b_compiled, b_layout, burst_block))
        } else {
            None
        };
        let mut hf_loader = HfDflashLoader::new(draft_loader, Some(target_loader));
        let mut drafter = rlx_runtime::with_param_sharing_scope(&scope, || {
            DflashDrafter::new(dflash_cfg, &mut hf_loader, drafter_opts)
        })?;
        if let Some(emb) = embed_host.as_ref() {
            drafter.set_host_embed(Arc::clone(emb));
        }

        let ple_modules: Vec<usize> = (0..cfg.num_hidden_layers)
            .filter_map(|l| cfg.ple_layer_index(l))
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
                burst_verify,
                active_verify_is_burst: false,
                resident_handle_names,
                prefill,
                ple,
                ple_modules,
                embed_host,
                consumed: 0,
                handles_bound: false,
                kv_handles_bound: false,
                prefill_handles_prepared: false,
                dflash_window,
                gdn_conv_write,
                gdn_state_base: 0,
                gdn_unflushed: 0,
                gdn_ring_ctrl: [0.0; 5],
                verify_toks: vec![0; max_verify_chunk],
                verify_ids: vec![0.0; max_verify_chunk],
                verify_pos: vec![[0; 4]; max_verify_chunk],
                last_step: None,
                prefill_ms: 0.0,
                verify_ms: 0.0,
                commit_ms: 0.0,
            },
            tap_shift,
            capture_layers,
        })
    }

    pub fn config(&self) -> &Qwen4ExpConfig {
        &self.target.cfg
    }

    pub fn generate_greedy(
        &mut self,
        prompt_ids: &[u32],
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
                    warm_tok_s: 0.0,
                    tap_shift: self.tap_shift,
                    capture_layers: self.capture_layers.clone(),
                },
            ));
        }

        self.drafter.reset();
        let (pre, skipped_taps) = self
            .target
            .prefill_impl(prompt_ids, self.target.dflash_window)?;
        let mut anchor = pre
            .dists
            .last()
            .and_then(|d| d.ids.first().copied())
            .context("qwen4exp(dflash): prefill returned no first token")?;

        let t_inj0 = Instant::now();
        if skipped_taps > 0 {
            self.drafter.skip_past(skipped_taps);
        }
        self.drafter.inject(&pre.taps)?;
        self.drafter.record_history(prompt_ids);
        self.drafter.record_history(&[anchor]);
        let mut inject_ms = t_inj0.elapsed().as_secs_f64() * 1e3;
        let mut draft_ms = 0.0f64;

        let mut out = Vec::with_capacity(n_new);
        let mut stats = SpecStats::default();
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
                    prefill_ms: self.target.prefill_ms,
                    draft_ms,
                    verify_ms: self.target.verify_ms,
                    commit_ms: self.target.commit_ms,
                    inject_ms,
                    warm_tok_s: 0.0,
                    tap_shift: self.tap_shift,
                    capture_layers: self.capture_layers.clone(),
                },
            ));
        }

        while out.len() < n_new && self.target.consumed < self.target.cap {
            let room = self.target.cap - self.target.consumed;
            let remaining = n_new - out.len();
            let draft_limit = room.saturating_sub(1).min(remaining.saturating_sub(1));
            let t_d = Instant::now();
            let (mut draft, _) = if draft_limit > 0 {
                self.drafter.propose(anchor)?
            } else {
                (Vec::new(), Vec::new())
            };
            draft_ms += t_d.elapsed().as_secs_f64() * 1e3;
            if draft.len() > draft_limit {
                draft.truncate(draft_limit);
            }

            let step = self.target.step(anchor, &draft)?;
            let target_argmax: Vec<u32> = step
                .dists
                .iter()
                .map(|d| *d.ids.first().unwrap_or(&0))
                .collect();
            let accepted = accepted_prefix(&draft, &target_argmax);
            let bonus = target_argmax[accepted];
            self.target.rollback(accepted)?;

            let inject_rows = accepted + 1;
            let tap_dim = self.target.tap_dim();
            let can_inject = self.drafter.n_past() + inject_rows <= self.target.cap;
            if can_inject && self.target.consumed < self.target.cap {
                let t_i = Instant::now();
                self.drafter.inject(&step.taps[..inject_rows * tap_dim])?;
                inject_ms += t_i.elapsed().as_secs_f64() * 1e3;
            }

            let mut committed = draft[..accepted].to_vec();
            committed.push(bonus);
            self.drafter.record_history(&committed);
            self.drafter.notify_accepted(draft.len(), accepted);
            stats.record(draft.len(), accepted, committed.len());
            anchor = bonus;

            let mut stop = false;
            for tok in committed {
                out.push(tok);
                if !on_token(tok) || out.len() >= n_new {
                    stop = true;
                    break;
                }
            }
            if stop {
                break;
            }
        }

        let decode_s = (draft_ms + self.target.verify_ms + self.target.commit_ms + inject_ms) / 1e3;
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
                prefill_ms: self.target.prefill_ms,
                draft_ms,
                verify_ms: self.target.verify_ms,
                commit_ms: self.target.commit_ms,
                inject_ms,
                warm_tok_s,
                tap_shift: self.tap_shift,
                capture_layers: self.capture_layers.clone(),
            },
        ))
    }
}
