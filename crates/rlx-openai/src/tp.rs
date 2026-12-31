// RLX models — OpenAI-compatible multi-model server.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
//
// SPDX-License-Identifier: GPL-3.0-only

//! Multi-node asymmetric Tensor Parallelism (Expert-TP) coordinator, worker, and
//! collective microbenchmark for `rlx-openai`.

use anyhow::{Context, Result, bail, ensure};
use rlx_collectives::tp::TpGroup;
use rlx_driver::{ProcessGroup, ReduceKind, TcpTransport, Transport};
use serde_json::json;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Instant;

#[cfg(feature = "rdma")]
use rlx_driver::{RdmaConfig, RdmaQpType, RdmaTransport};

/// Point-to-point control tag for coordinator -> worker lockstep commands.
/// Well below `rlx_driver::TAG_RESERVED_BASE` (`0xFFF0_0000`) and distinct from
/// collective tags.
#[cfg(any(feature = "qwen4exp", test))]
const TAG_TP_CTRL: u32 = 0x5450_0001;

#[cfg(any(feature = "qwen4exp", test))]
const CMD_RESET: u8 = 1;
#[cfg(any(feature = "qwen4exp", test))]
const CMD_PREFILL: u8 = 2;
#[cfg(any(feature = "qwen4exp", test))]
const CMD_DECODE: u8 = 3;
#[cfg(any(feature = "qwen4exp", test))]
const CMD_SHUTDOWN: u8 = 255;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TpTransportKind {
    Tcp,
    #[default]
    Rdma,
}

impl TpTransportKind {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "tcp" => Ok(Self::Tcp),
            "rdma" => Ok(Self::Rdma),
            other => bail!("invalid --tp-transport {other:?} (expected tcp|rdma)"),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Tcp => "tcp",
            Self::Rdma => "rdma",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TpWireDtype {
    #[default]
    F32,
    F16,
}

impl TpWireDtype {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "f32" => Ok(Self::F32),
            "f16" => Ok(Self::F16),
            other => bail!("invalid --tp-wire-dtype {other:?} (expected f32|f16)"),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
        }
    }
}

#[derive(Debug, Clone)]
pub struct TpConfig {
    pub world: u32,
    pub rank: u32,
    pub peers: Vec<SocketAddr>,
    pub shares: Option<Vec<f64>>,
    pub transport: TpTransportKind,
    pub wire_dtype: TpWireDtype,
    pub rdma_device: Option<String>,
    pub rdma_gid_index: u32,
    pub rdma_qp_type: String,
    pub rdma_mtu: u32,
    pub rdma_slot_bytes: usize,
    pub rdma_num_slots: u32,
}

impl Default for TpConfig {
    fn default() -> Self {
        Self {
            world: 1,
            rank: 0,
            peers: Vec::new(),
            shares: None,
            transport: TpTransportKind::Rdma,
            wire_dtype: TpWireDtype::F32,
            rdma_device: None,
            rdma_gid_index: if cfg!(target_os = "macos") { 1 } else { 2 },
            rdma_qp_type: if cfg!(target_os = "macos") {
                "uc".to_string()
            } else {
                "rc".to_string()
            },
            rdma_mtu: 4096,
            rdma_slot_bytes: if cfg!(target_os = "macos") { 4096 } else { 65_536 },
            rdma_num_slots: if cfg!(target_os = "macos") { 256 } else { 32 },
        }
    }
}

impl TpConfig {
    pub fn validate_mesh(&self) -> Result<()> {
        ensure!(self.world >= 2, "--tp-world must be >= 2 (got {})", self.world);
        ensure!(
            self.rank < self.world,
            "--tp-rank {} must be < --tp-world {}",
            self.rank,
            self.world
        );
        ensure!(
            self.peers.len() == self.world as usize,
            "--tp-peers must list {} HOST:PORT entries (got {})",
            self.world,
            self.peers.len()
        );
        if let Some(ref s) = self.shares {
            ensure!(
                s.len() == self.world as usize,
                "--tp-shares must list {} numbers (got {})",
                self.world,
                s.len()
            );
            for &v in s {
                ensure!(v.is_finite() && v > 0.0, "--tp-shares entries must be > 0");
            }
        }
        Ok(())
    }
}

#[cfg(feature = "rdma")]
fn parse_rdma_qp_type(raw: &str) -> Result<RdmaQpType> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "auto" => Ok(if cfg!(target_os = "macos") {
            RdmaQpType::Uc
        } else {
            RdmaQpType::Rc
        }),
        "uc" => Ok(RdmaQpType::Uc),
        "rc" => Ok(RdmaQpType::Rc),
        other => bail!("invalid --rdma-qp-type {other:?} (expected auto|rc|uc)"),
    }
}

#[cfg(feature = "rdma")]
#[allow(clippy::needless_update)]
fn build_rdma_config(cfg: &TpConfig) -> Result<RdmaConfig> {
    let mut rcfg = RdmaConfig {
        device: cfg.rdma_device.clone(),
        gid_index: cfg.rdma_gid_index,
        qp_type: parse_rdma_qp_type(&cfg.rdma_qp_type)?,
        mtu: cfg.rdma_mtu,
        q_depth: 64,
        slot_bytes: cfg.rdma_slot_bytes,
        num_slots: cfg.rdma_num_slots,
        ..Default::default()
    };
    if let Ok(v) = std::env::var("RLX_RDMA_SLOT_BYTES")
        && !v.trim().is_empty()
    {
        rcfg.slot_bytes = v.trim().parse().context("RLX_RDMA_SLOT_BYTES")?;
    }
    if let Ok(v) = std::env::var("RLX_RDMA_NUM_SLOTS")
        && !v.trim().is_empty()
    {
        rcfg.num_slots = v.trim().parse().context("RLX_RDMA_NUM_SLOTS")?;
    }
    if let Ok(v) = std::env::var("RLX_RDMA_MTU")
        && !v.trim().is_empty()
    {
        rcfg.mtu = v.trim().parse().context("RLX_RDMA_MTU")?;
    }
    if let Ok(v) = std::env::var("RLX_RDMA_Q_DEPTH")
        && !v.trim().is_empty()
    {
        rcfg.q_depth = v.trim().parse().context("RLX_RDMA_Q_DEPTH")?;
    }
    rcfg.validate().map_err(|e| anyhow::anyhow!("{e}"))?;
    Ok(rcfg)
}

pub fn build_tp_transport(cfg: &TpConfig) -> Result<Arc<dyn Transport>> {
    cfg.validate_mesh()?;
    match cfg.transport {
        TpTransportKind::Tcp => {
            let t = TcpTransport::bind(cfg.rank, cfg.world, cfg.peers.clone(), 0)
                .with_context(|| format!("TcpTransport::bind rank={}", cfg.rank))?;
            Ok(Arc::new(t))
        }
        TpTransportKind::Rdma => {
            #[cfg(feature = "rdma")]
            {
                let rcfg = build_rdma_config(cfg)?;
                eprintln!(
                    "[rlx-tp] binding RdmaTransport rank={}/{} peer={} dev={:?} gid={} qp={:?} mtu={} slot_bytes={} num_slots={}",
                    cfg.rank,
                    cfg.world,
                    cfg.peers[cfg.rank as usize],
                    rcfg.device,
                    rcfg.gid_index,
                    rcfg.qp_type,
                    rcfg.mtu,
                    rcfg.slot_bytes,
                    rcfg.num_slots
                );
                let t = RdmaTransport::bind(cfg.rank, cfg.world, cfg.peers.clone(), 0, rcfg)
                    .with_context(|| format!("RdmaTransport::bind rank={}", cfg.rank))?;
                Ok(Arc::new(t))
            }
            #[cfg(not(feature = "rdma"))]
            {
                bail!("--tp-transport rdma requires --features rdma");
            }
        }
    }
}

pub fn build_tp_group(cfg: &TpConfig) -> Result<(TpGroup, Arc<dyn Transport>)> {
    let transport = build_tp_transport(cfg)?;
    let tp = TpGroup::with_transport(Arc::clone(&transport));
    if let Some(ref shares) = cfg.shares {
        tp.set_shares(shares)?;
    }
    if cfg.wire_dtype == TpWireDtype::F16 {
        tp.set_wire(rlx_runtime::DType::F16);
    }
    eprintln!(
        "[rlx-tp] rank={}/{} group_id={} transport={} wire={} shares={:?} dev={:?}",
        tp.rank(),
        tp.world(),
        tp.group_id(),
        cfg.transport.as_str(),
        cfg.wire_dtype.as_str(),
        cfg.shares,
        cfg.rdma_device
    );
    Ok((tp, transport))
}

pub fn run_tp_allreduce_bench(cfg: &TpConfig) -> Result<()> {
    const SIZES: [usize; 4] = [2048, 8192, 16384, 131072];
    const WARMUP: usize = 50;
    const ITERS: usize = 500;

    let (resolved_slot_bytes, resolved_num_slots) = match cfg.transport {
        TpTransportKind::Rdma => {
            #[cfg(feature = "rdma")]
            {
                let rcfg = build_rdma_config(cfg)?;
                (rcfg.slot_bytes, rcfg.num_slots)
            }
            #[cfg(not(feature = "rdma"))]
            {
                (cfg.rdma_slot_bytes, cfg.rdma_num_slots)
            }
        }
        TpTransportKind::Tcp => (cfg.rdma_slot_bytes, cfg.rdma_num_slots),
    };

    let transport = build_tp_transport(cfg)?;
    let pg = ProcessGroup::new(Arc::clone(&transport));
    pg.barrier().context("tp allreduce bench initial barrier")?;

    let world = cfg.world as usize;
    let rank = cfg.rank as usize;
    let rank_sum = ((cfg.world * (cfg.world - 1)) as f32) * 0.25;

    let mut rows = Vec::with_capacity(SIZES.len());
    for &n_elems in &SIZES {
        let mut init = Vec::with_capacity(n_elems);
        let mut expected = Vec::with_capacity(n_elems);
        for i in 0..n_elems {
            let base = ((i % 31) + 1) as f32;
            init.push(base + (rank as f32) * 0.5);
            expected.push((world as f32) * base + rank_sum);
        }

        let mut buf = vec![0.0f32; n_elems];
        for _ in 0..WARMUP {
            buf.copy_from_slice(&init);
            pg.all_reduce(&mut buf, ReduceKind::Sum)
                .context("allreduce warmup")?;
            ensure!(buf == expected, "allreduce warmup verification failed");
        }

        let mut samples_us = Vec::with_capacity(ITERS);
        for iter in 0..ITERS {
            buf.copy_from_slice(&init);
            let t0 = Instant::now();
            pg.all_reduce(&mut buf, ReduceKind::Sum)
                .with_context(|| format!("allreduce n_elems={n_elems} iter={iter}"))?;
            let elapsed_us = t0.elapsed().as_secs_f64() * 1e6;
            ensure!(
                buf == expected,
                "allreduce verification failed at n_elems={n_elems} iter={iter}"
            );
            samples_us.push(elapsed_us);
        }

        samples_us.sort_by(|a, b| a.total_cmp(b));
        let min_us = samples_us[0];
        let median_us = if ITERS % 2 == 1 {
            samples_us[ITERS / 2]
        } else {
            0.5 * (samples_us[ITERS / 2 - 1] + samples_us[ITERS / 2])
        };
        let p95_idx = ((ITERS as f64) * 0.95).ceil() as usize - 1;
        let p95_us = samples_us[p95_idx.min(ITERS - 1)];
        let max_us = samples_us[ITERS - 1];
        let bytes = n_elems * 4;
        let median_s = median_us * 1e-6;
        let effective_gbps = if median_s > 0.0 {
            (2.0 * (bytes as f64) * 8.0) / median_s / 1e9
        } else {
            0.0
        };

        rows.push(json!({
            "elements": n_elems,
            "bytes": bytes,
            "warmup_iters": WARMUP,
            "timed_iters": ITERS,
            "verified": true,
            "min_us": min_us,
            "median_us": median_us,
            "p95_us": p95_us,
            "max_us": max_us,
            "effective_gbps": effective_gbps,
        }));
    }
    pg.barrier().context("tp allreduce bench final barrier")?;

    if cfg.rank == 0 {
        let out = json!({
            "bench": "tp_allreduce",
            "transport": cfg.transport.as_str(),
            "world": cfg.world,
            "rank": cfg.rank,
            "device": cfg.rdma_device,
            "gid_index": cfg.rdma_gid_index,
            "qp_type": cfg.rdma_qp_type,
            "slot_bytes": resolved_slot_bytes,
            "num_slots": resolved_num_slots,
            "results": rows,
        });
        println!("{}", serde_json::to_string_pretty(&out)?);
    } else {
        eprintln!("[rlx-tp] rank={} allreduce bench complete", cfg.rank);
    }
    Ok(())
}

#[cfg(feature = "qwen4exp")]
pub mod qwen4exp_lockstep {
    use super::*;
    use rlx_qwen4exp::runner::Qwen4ExpRunner;
    use rlx_runtime::LmRunner;
    use rlx_runtime::lm::{SnapshotWireFormat, SessionSnapshot};

    fn encode_prefill(tokens: &[u32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(5 + tokens.len() * 4);
        out.push(CMD_PREFILL);
        out.extend_from_slice(&(tokens.len() as u32).to_le_bytes());
        for &t in tokens {
            out.extend_from_slice(&t.to_le_bytes());
        }
        out
    }

    fn encode_decode(tok: u32) -> [u8; 5] {
        let mut out = [0u8; 5];
        out[0] = CMD_DECODE;
        out[1..5].copy_from_slice(&tok.to_le_bytes());
        out
    }

    fn broadcast_cmd(transport: &dyn Transport, payload: &[u8]) -> Result<()> {
        for peer in 1..transport.world_size() {
            transport
                .send_bytes(peer, TAG_TP_CTRL, payload)
                .with_context(|| format!("sending TP ctrl cmd to rank {peer}"))?;
        }
        Ok(())
    }

    /// Coordinator-side [`LmRunner`] for rank 0 of a distributed Expert-TP `Qwen4Exp`
    /// deployment: broadcasts RESET / PREFILL / DECODE / SHUTDOWN in lockstep over
    /// `transport` so worker ranks enter the exact same layer collectives.
    pub struct TpQwen4ExpServeRunner {
        inner: Qwen4ExpRunner,
        transport: Arc<dyn Transport>,
        tp: TpGroup,
        used_once: bool,
    }

    impl TpQwen4ExpServeRunner {
        pub fn new(inner: Qwen4ExpRunner, transport: Arc<dyn Transport>, tp: TpGroup) -> Self {
            Self {
                inner,
                transport,
                tp,
                used_once: false,
            }
        }
    }

    impl Drop for TpQwen4ExpServeRunner {
        fn drop(&mut self) {
            for peer in 1..self.transport.world_size() {
                let _ = self.transport.send_bytes(peer, TAG_TP_CTRL, &[CMD_SHUTDOWN]);
            }
            self.tp.release();
        }
    }

    impl LmRunner for TpQwen4ExpServeRunner {
        fn family(&self) -> &'static str {
            self.inner.family()
        }

        fn vocab_size(&self) -> usize {
            self.inner.vocab_size()
        }

        fn predict_logits(&mut self, prompt_ids: &[u32]) -> Result<Vec<f32>> {
            self.prefill_logits(prompt_ids)
        }

        fn prefill_logits(&mut self, prompt_ids: &[u32]) -> Result<Vec<f32>> {
            ensure!(
                !prompt_ids.is_empty(),
                "tp prefill requires at least one prompt token"
            );
            ensure!(
                prompt_ids.len() <= self.inner.capacity(),
                "tp prefill length {} exceeds capacity {}",
                prompt_ids.len(),
                self.inner.capacity()
            );
            if self.used_once || self.inner.position() > 0 {
                broadcast_cmd(&*self.transport, &[CMD_RESET])?;
                self.inner.reset()?;
            }
            self.used_once = true;
            let cmd = encode_prefill(prompt_ids);
            broadcast_cmd(&*self.transport, &cmd)?;
            self.inner.prefill_logits(prompt_ids)
        }

        fn decode_logits(&mut self, token: u32) -> Result<Vec<f32>> {
            ensure!(
                self.inner.position() < self.inner.capacity(),
                "tp decode position {} reached capacity {}",
                self.inner.position(),
                self.inner.capacity()
            );
            let cmd = encode_decode(token);
            broadcast_cmd(&*self.transport, &cmd)?;
            self.inner.decode_logits(token)
        }

        fn supports_decode(&self) -> bool {
            self.inner.supports_decode()
        }

        fn generate(
            &mut self,
            prompt_ids: &[u32],
            n_new: usize,
            on_token: &mut dyn FnMut(u32) -> bool,
        ) -> Result<Vec<u32>> {
            if n_new == 0 {
                return Ok(Vec::new());
            }
            let pre = self.prefill_logits(prompt_ids)?;
            let mut next = rlx_runtime::search::argmax_u32(&pre);
            let mut generated = Vec::with_capacity(n_new);
            generated.push(next);
            if !on_token(next) {
                return Ok(generated);
            }
            for _ in 1..n_new {
                let logits = self.decode_logits(next)?;
                next = rlx_runtime::search::argmax_u32(&logits);
                generated.push(next);
                if !on_token(next) {
                    break;
                }
            }
            Ok(generated)
        }

        fn export_session(&self) -> Option<SessionSnapshot> {
            None
        }

        fn export_session_into(&self, _recycle: &mut Vec<Vec<f32>>) -> Option<SessionSnapshot> {
            None
        }

        fn export_session_wire_into(
            &self,
            _fmt: SnapshotWireFormat,
            _out: &mut Vec<u8>,
        ) -> Option<usize> {
            None
        }

        fn restore_session(&mut self, _snap: &SessionSnapshot) -> bool {
            false
        }
    }

    pub fn run_tp_qwen4exp_worker(
        mut runner: Qwen4ExpRunner,
        transport: Arc<dyn Transport>,
        tp: TpGroup,
    ) -> Result<()> {
        eprintln!(
            "[rlx-tp] worker rank={}/{} entering lockstep loop",
            tp.rank(),
            tp.world()
        );
        loop {
            let msg = match transport.recv_bytes(0, TAG_TP_CTRL) {
                Ok(m) => m,
                Err(e) => {
                    tp.release();
                    return Err(anyhow::anyhow!("worker recv_bytes failed: {e}"));
                }
            };
            if msg.is_empty() {
                continue;
            }
            match msg[0] {
                CMD_RESET => {
                    runner.reset().context("tp worker reset")?;
                }
                CMD_PREFILL => {
                    ensure!(msg.len() >= 5, "malformed CMD_PREFILL len={}", msg.len());
                    let count = u32::from_le_bytes(msg[1..5].try_into().unwrap()) as usize;
                    ensure!(
                        msg.len() == 5 + count * 4,
                        "CMD_PREFILL length mismatch: expected {}, got {}",
                        5 + count * 4,
                        msg.len()
                    );
                    let mut tokens = Vec::with_capacity(count);
                    for c in msg[5..].chunks_exact(4) {
                        tokens.push(u32::from_le_bytes(c.try_into().unwrap()));
                    }
                    let _ = runner.prefill_logits(&tokens).context("tp worker prefill")?;
                }
                CMD_DECODE => {
                    ensure!(msg.len() == 5, "malformed CMD_DECODE len={}", msg.len());
                    let tok = u32::from_le_bytes(msg[1..5].try_into().unwrap());
                    let _ = runner.decode_logits(tok).context("tp worker decode")?;
                }
                CMD_SHUTDOWN => {
                    eprintln!("[rlx-tp] worker rank={} received shutdown", tp.rank());
                    break;
                }
                other => {
                    tp.release();
                    bail!("unknown TP ctrl opcode {other}");
                }
            }
        }
        tp.release();
        Ok(())
    }
}

#[cfg(feature = "qwen4exp")]
pub use qwen4exp_lockstep::{TpQwen4ExpServeRunner, run_tp_qwen4exp_worker};

#[cfg(test)]
mod tests {
    use super::*;
    use rlx_driver::{InMemoryRdmaFabric, RdmaTransport};
    use std::thread;

    fn build_uc_mesh(world: u32, slot_bytes: usize) -> Vec<Arc<dyn Transport>> {
        let fabric = Arc::new(InMemoryRdmaFabric::create_mesh(
            world,
            64 * 1024,
            slot_bytes,
            false,
        ));
        (0..world)
            .map(|r| {
                let heap = fabric.rank_heap(r);
                let channels = fabric.channels_for(r);
                let t = RdmaTransport::from_channels(r, world, heap, channels)
                    .expect("RdmaTransport::from_channels");
                Arc::new(t) as Arc<dyn Transport>
            })
            .collect()
    }

    #[test]
    fn tp_allreduce_in_memory_rdma_uc_exact() {
        let transports = build_uc_mesh(2, 65_536);
        let handles: Vec<_> = transports
            .into_iter()
            .enumerate()
            .map(|(rank, t)| {
                thread::spawn(move || {
                    let pg = ProcessGroup::new(t);
                    for n_elems in [2048usize, 16384usize] {
                        let mut buf: Vec<f32> =
                            (0..n_elems).map(|i| (i % 17 + 1 + rank) as f32).collect();
                        let expected: Vec<f32> = (0..n_elems)
                            .map(|i| (2 * (i % 17 + 1) + 1) as f32)
                            .collect();
                        pg.all_reduce(&mut buf, ReduceKind::Sum).unwrap();
                        assert_eq!(buf, expected, "mismatch at rank={rank} n_elems={n_elems}");
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
    }

    #[cfg(feature = "qwen4exp")]
    #[test]
    fn tp_lockstep_qwen4exp_coordinator_worker_parity() {
        use rlx_core::flow_util::WeightMapSource;
        use rlx_core::weight_map::WeightMap;
        use rlx_qwen4exp::decode::ScanState;
        use rlx_qwen4exp::runner::{Qwen4ExpRunner, RunnerOptions};
        use rlx_qwen4exp::{DensePleTable, PleHash, Qwen4ExpConfig, TpScope, synth};
        use rlx_runtime::{Device, LmRunner};

        fn ple_table(cfg: &Qwen4ExpConfig) -> DensePleTable {
            let rows = PleHash::derive(cfg, 0).padded_rows as usize;
            let head_dim = cfg.ple_head_dim;
            DensePleTable {
                data: (0..rows * head_dim)
                    .map(|i| ((i % 97) as f32 - 48.0) * 0.004)
                    .collect(),
                rows,
                head_dim,
            }
        }

        fn weights(cfg: &Qwen4ExpConfig) -> WeightMap {
            let mut t = synth::synth_tensors(cfg, 2026);
            t.remove("per_layer_token_embd.weight");
            WeightMap::from_tensors(t)
        }

        let cfg = synth::tiny_config(128);
        let req1 = [3u32, 17, 9, 25, 11];
        let req2 = [8u32, 4, 21, 14];

        // Single-rank reference.
        let mut ref_wm_d = weights(&cfg);
        let mut ref_wm_p = weights(&cfg);
        let mut ref_opts = RunnerOptions::new(Device::Cpu).prefill_chunk(4);
        ref_opts.scan = Some(ScanState::Portable);
        ref_opts.cap = 64;
        let mut ref_runner = Qwen4ExpRunner::from_sources(
            cfg.clone(),
            &mut WeightMapSource(&mut ref_wm_d),
            &mut WeightMapSource(&mut ref_wm_p),
            ref_opts,
        )
        .unwrap()
        .with_ple_rows(Box::new(ple_table(&cfg)));

        let r1_pre_ref = ref_runner.prefill_logits(&req1).unwrap();
        let mut r1_toks_ref = vec![rlx_runtime::search::argmax_u32(&r1_pre_ref)];
        let mut r1_steps_ref = vec![r1_pre_ref];
        for _ in 0..3 {
            let l = ref_runner.decode_logits(*r1_toks_ref.last().unwrap()).unwrap();
            r1_toks_ref.push(rlx_runtime::search::argmax_u32(&l));
            r1_steps_ref.push(l);
        }
        ref_runner.reset().unwrap();
        let r2_pre_ref = ref_runner.prefill_logits(&req2).unwrap();
        let mut r2_toks_ref = vec![rlx_runtime::search::argmax_u32(&r2_pre_ref)];
        let mut r2_steps_ref = vec![r2_pre_ref];
        for _ in 0..2 {
            let l = ref_runner.decode_logits(*r2_toks_ref.last().unwrap()).unwrap();
            r2_toks_ref.push(rlx_runtime::search::argmax_u32(&l));
            r2_steps_ref.push(l);
        }

        // Distributed coordinator (rank 0) + worker (rank 1) over InMemoryRdmaFabric UC.
        let transports = build_uc_mesh(2, 65_536);
        let t0 = Arc::clone(&transports[0]);
        let t1 = Arc::clone(&transports[1]);

        let cfg1 = cfg.clone();
        let worker_h = thread::spawn(move || {
            let tp1 = TpGroup::with_transport(Arc::clone(&t1));
            tp1.set_shares(&[0.6, 0.4]).unwrap();
            let _scope = TpScope::enter(&tp1);
            let mut wm_d = weights(&cfg1);
            let mut wm_p = weights(&cfg1);
            let mut opts = RunnerOptions::new(Device::Cpu).prefill_chunk(4);
            opts.scan = Some(ScanState::Portable);
            opts.cap = 64;
            let runner = Qwen4ExpRunner::from_sources(
                cfg1.clone(),
                &mut WeightMapSource(&mut wm_d),
                &mut WeightMapSource(&mut wm_p),
                opts,
            )
            .unwrap()
            .with_ple_rows(Box::new(ple_table(&cfg1)));
            drop(_scope);
            run_tp_qwen4exp_worker(runner, t1, tp1).unwrap();
        });

        let tp0 = TpGroup::with_transport(Arc::clone(&t0));
        tp0.set_shares(&[0.6, 0.4]).unwrap();
        let scope0 = TpScope::enter(&tp0);
        let mut wm_d = weights(&cfg);
        let mut wm_p = weights(&cfg);
        let mut opts = RunnerOptions::new(Device::Cpu).prefill_chunk(4);
        opts.scan = Some(ScanState::Portable);
        opts.cap = 64;
        let runner0 = Qwen4ExpRunner::from_sources(
            cfg.clone(),
            &mut WeightMapSource(&mut wm_d),
            &mut WeightMapSource(&mut wm_p),
            opts,
        )
        .unwrap()
        .with_ple_rows(Box::new(ple_table(&cfg)));
        drop(scope0);
        let mut coord = TpQwen4ExpServeRunner::new(runner0, t0, tp0);

        let r1_pre = coord.prefill_logits(&req1).unwrap();
        let mut r1_toks = vec![rlx_runtime::search::argmax_u32(&r1_pre)];
        let mut r1_steps = vec![r1_pre];
        for _ in 0..3 {
            let l = coord.decode_logits(*r1_toks.last().unwrap()).unwrap();
            r1_toks.push(rlx_runtime::search::argmax_u32(&l));
            r1_steps.push(l);
        }

        // Validation errors on rank 0 must not abort worker rank 1 or break subsequent requests.
        assert!(coord.prefill_logits(&[]).is_err(), "empty prompt should err");
        let over_cap = vec![1u32; 65];
        assert!(
            coord.prefill_logits(&over_cap).is_err(),
            "over-capacity prompt should err"
        );

        // Back-to-back request 2 triggers CMD_RESET automatically.
        let r2_pre = coord.prefill_logits(&req2).unwrap();
        let mut r2_toks = vec![rlx_runtime::search::argmax_u32(&r2_pre)];
        let mut r2_steps = vec![r2_pre];
        for _ in 0..2 {
            let l = coord.decode_logits(*r2_toks.last().unwrap()).unwrap();
            r2_toks.push(rlx_runtime::search::argmax_u32(&l));
            r2_steps.push(l);
        }

        drop(coord);
        worker_h.join().unwrap();

        assert_eq!(r1_toks, r1_toks_ref, "req1 greedy tokens mismatch");
        assert_eq!(r2_toks, r2_toks_ref, "req2 greedy tokens mismatch");

        for (step, (got, exp)) in r1_steps.iter().chain(&r2_steps).zip(r1_steps_ref.iter().chain(&r2_steps_ref)).enumerate() {
            let diff = got
                .iter()
                .zip(exp)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(diff < 1e-4, "step {step} max_abs_diff={diff:.6e} >= 1e-4");
        }
    }

    #[test]
    fn tp_wire_dtype_parses_f32_and_f16() {
        assert_eq!(TpWireDtype::parse("f32").unwrap(), TpWireDtype::F32);
        assert_eq!(TpWireDtype::parse("F16").unwrap(), TpWireDtype::F16);
        assert!(TpWireDtype::parse("bf16").is_err());
    }
}
