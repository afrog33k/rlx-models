// RLX models — OpenAI-compatible multi-model server.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
//
// SPDX-License-Identifier: GPL-3.0-only

//! Canonical OpenAI HTTP server for RLX chat LMs (`RegistryBackend`).
//!
//! ```sh
//! cargo run -p rlx-openai --release --features inkling2,qwen4exp,rocm -- \
//!   --host 100.96.27.32 --port 8301 \
//!   --engine inkling2 --weights /path/Inkling-2-Mini.gguf --model-id inkling2 --device rocm \
//!   --engine qwen4exp --weights /path/Qwen4-35B-A3B-00001-of-00002.gguf \
//!     --model-id qwen4exp --device rocm --ple-ram --host-embed
//! ```

mod adapters;
mod aqc_softroce;
mod load;
mod push;
mod rdma;
mod tp;

use anyhow::{Context, Result, bail};
use load::{EngineSpec, enabled_engine_kinds};
use rlx_serve::{
    Engine, ModelBackend, RegistryBackend, ServeConfig, build_router_with_config, serve_http,
};
use std::collections::HashMap;
use std::sync::Arc;

fn print_help() {
    eprintln!(
        "rlx-openai — central OpenAI-compatible server for RLX chat LMs

Usage:
  rlx-openai [--host HOST] [--port N] [--max-tokens N] [--number-format FMT] \\
    --engine KIND --weights PATH [--tokenizer-dir DIR] [--model-id ID] \\
      [--device cpu|cuda|rocm|metal|mlx|…] [--eos IDS] \\
      [--continuous-batching] [--fused] [--max-batch N] [--batch-tokens N] [--kv-bits N] \\
      [--prompt-cache-mb N] [--prefill-chunk N] \\
      [--ple-table PATH] [--ple-ram] [--host-embed] [--single-sequence] [--prefill-only] \\
      [--mmproj PATH] [--dflash DIR] [--tap-export-dir DIR] [--cap N] [--qsa-long-ctx] \\
    [--engine KIND …]

Kinds enabled in this build: {}

--number-format FMT (f32, f16, bf16, f8, f6, f4, fNeXmY, …) applies to every
engine in the process.

Per-engine flags apply to the preceding `--engine` until the next `--engine`:
  --prefill-chunk N   Prefill positions per step (inkling2, qwen4exp).
  --ple-table PATH    Explicit n-gram table GGUF shard (qwen4exp).
  --ple-ram           Keep per_layer_token_embd.weight in host RAM (qwen4exp).
  --host-embed        Keep token_embd.weight in host RAM (qwen4exp).
  --single-sequence   Keep GatedDeltaNet scan state in-place on CPU/Metal/wgpu;
                      forbids reset() after the first request (qwen4exp).
  --prefill-only      Compile ONLY the prefill graph with in-place scan state
                      (skips decode graph & weight duplication; qwen4exp).
  --dflash DIR        Enable DFlash2 speculative decoding using drafter dir/GGUF (qwen4exp).
  --dflash-remote rlxrdma://HOST:PORT
                      Delegate DFlash2 drafting over persistent RLXDRAF1 RDMA (qwen4exp;
                      no local drafter weights loaded).
  --dflash-rdma-device CSV
                      RDMA device(s) for --dflash-remote (overrides --rdma-device).
  --dflash-tap-layers auto|L0,L1,...
                      Target-only prefill tap capture for remote DFlash2 decode (qwen4exp,
                      zero drafter loaded; `auto` = 19,23,27,31,35 shifted by tap_shift).
  --dflash-taps-from PATH
                      Read target_layers from a DFlash2 config.json without loading weights.
  --dflash-tap-window N
                      Trailing target tap rows exported in RLXQ4SN1 (default 64).
  --short-prefill-max N
                      Override short-suffix prefill downshift threshold (qwen4exp).
  --mmproj PATH       Vision projector GGUF path (qwen4exp multimodal; implies --host-embed).
  --tap-export-dir DIR
                      Opt-in: write prefill + accepted verify-step taps per request
                      to DIR/<req_id>.safetensors (requires --dflash).
  --cap N             KV/sequence capacity override for qwen4exp (e.g. 2040, 16384, 32768).
  --qsa-long-ctx      Force position-ordered long-context QSA cache for cap > 2048 (qwen4exp;
                      also enabled automatically when --cap exceeds the QSA budget).
  --internal-session-routes
                      Enable opt-in P/D session transfer routes
                      (/v1/internal/session/export, /v1/internal/session/import).
  --session-push-port PORT
                      Enable direct peer-to-peer session push (POST /v1/internal/session/push)
                      and persistent binary RLXRDMA1/RLXSNAP1/RLXSNAP2 receiver on PORT.
  --rdma-backend auto|verbs|aqc-softroce|tcp
                      RDMA transport backend (default auto: verbs).
  --rdma-device CSV   Comma-separated libibverbs/librdma device name(s) (or RLX_RDMA_DEVICE).
  --rdma-qp-type auto|rc|uc
                      RDMA Queue Pair mode (default auto: uc on TB4, rc on RoCEv2).
  --rdma-gid-index CSV
                      RDMA GID table index (default auto-discover on aqc-softroce, 1/2 on verbs).
  --rdma-mtu 1024|2048|4096
                      RoCEv2 payload MTU in bytes for aqc-softroce (default 1024).
  --require-rdma      Fail closed if RDMA push fails; forbid non-RDMA push targets.
  --rdma-bench-server HOST:PORT
                      Start standalone raw RDMA streaming benchmark server (no model needed).
  --rdma-bench-client HOST:PORT
                      Run standalone raw RDMA streaming benchmark client and print JSON.
  --rdma-bench-mb N   MiB transferred per RDMA benchmark iteration (default 256).
  --rdma-bench-kb N   KiB transferred per RDMA benchmark iteration (overrides --rdma-bench-mb).
  --dflash-worker HOST:PORT
                      Start standalone minimal-activation RLXDRAF1 DFlash2 worker server.
  --tp-world N        Tensor-parallel world size (default 1).
  --tp-rank R         Tensor-parallel rank (0 = HTTP coordinator, 1.. = worker).
  --tp-peers CSV      Comma-separated HOST:PORT OOB addresses, one per rank.
  --tp-shares CSV     Comma-separated work shares per rank (e.g. 0.62,0.38).
  --tp-transport KIND Collective transport: rdma (default) or tcp.
  --tp-wire-dtype DT  Collective wire dtype: f32 (default, lossless) or f16.
  --tp-allreduce-bench
                      Run standalone multi-node AllReduce latency bench and print JSON.

Shared flags may appear anywhere.

Prefer this binary over per-crate `--serve` / the Qwen3-only `rlx-serve` bin.
",
        enabled_engine_kinds().join(", ")
    );
}

struct ParsedCli {
    host: String,
    port: u16,
    max_tokens: usize,
    internal_session_routes: bool,
    session_push_port: Option<u16>,
    rdma: rdma::RdmaConfig,
    rdma_bench_server: Option<String>,
    rdma_bench_client: Option<String>,
    rdma_bench_mb: usize,
    rdma_bench_kb: Option<usize>,
    dflash_worker: Option<String>,
    tp: tp::TpConfig,
    tp_allreduce_bench: bool,
    engines: Vec<EngineSpec>,
}

fn parse_args(args: &[String]) -> Result<ParsedCli> {
    let mut host = "127.0.0.1".to_string();
    let mut port = 8080u16;
    let mut max_tokens = 256usize;
    let mut internal_session_routes = false;
    let mut session_push_port: Option<u16> = None;
    let mut rdma_cfg = rdma::RdmaConfig::default();
    let mut rdma_bench_server: Option<String> = None;
    let mut rdma_bench_client: Option<String> = None;
    let mut rdma_bench_mb: usize = 256;
    let mut rdma_bench_kb: Option<usize> = None;
    let mut dflash_worker: Option<String> = None;
    let mut tp_cfg = tp::TpConfig::default();
    let mut tp_allreduce_bench = false;
    let mut engines: Vec<EngineSpec> = Vec::new();
    let mut cur: Option<EngineSpec> = None;

    let flush = |engines: &mut Vec<EngineSpec>, cur: &mut Option<EngineSpec>| {
        if let Some(spec) = cur.take() {
            engines.push(spec);
        }
    };

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--help" | "-h" => {
                print_help();
                std::process::exit(0);
            }
            "--host" => {
                i += 1;
                host = args.get(i).cloned().context("--host requires a value")?;
            }
            "--port" => {
                i += 1;
                port = args
                    .get(i)
                    .ok_or_else(|| anyhow::anyhow!("--port requires a value"))?
                    .parse()
                    .context("--port")?;
            }
            "--number-format" => {
                i += 1;
                let spec = args.get(i).context("--number-format requires a value")?;
                let format = spec
                    .parse::<rlx_runtime::NumberFormat>()
                    .map_err(|e| anyhow::anyhow!("--number-format: {e}"))?;
                rlx_core::lm_registry::apply_number_format(Some(format))?;
            }
            "--max-tokens" => {
                i += 1;
                max_tokens = args
                    .get(i)
                    .ok_or_else(|| anyhow::anyhow!("--max-tokens requires a value"))?
                    .parse()
                    .context("--max-tokens")?;
            }
            "--engine" => {
                flush(&mut engines, &mut cur);
                i += 1;
                let kind = args.get(i).cloned().context("--engine requires KIND")?;
                cur = Some(EngineSpec::new(kind));
            }
            "--weights" | "--model" => {
                i += 1;
                let path = args.get(i).cloned().context("--weights requires PATH")?;
                let spec = cur
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("--weights must follow --engine KIND"))?;
                spec.weights = path.into();
            }
            "--tokenizer-dir" | "--tokenizer" => {
                i += 1;
                let path = args
                    .get(i)
                    .cloned()
                    .context("--tokenizer-dir requires DIR")?;
                let spec = cur
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("--tokenizer-dir must follow --engine KIND"))?;
                spec.tokenizer_dir = Some(path.into());
            }
            "--model-id" => {
                i += 1;
                let id = args
                    .get(i)
                    .cloned()
                    .context("--model-id requires a value")?;
                let spec = cur
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("--model-id must follow --engine KIND"))?;
                spec.model_id = id;
            }
            "--device" => {
                i += 1;
                let d = args.get(i).cloned().context("--device requires a value")?;
                let spec = cur
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("--device must follow --engine KIND"))?;
                spec.device = d;
            }
            "--eos" => {
                i += 1;
                let raw = args.get(i).context("--eos requires IDS")?;
                let spec = cur
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("--eos must follow --engine KIND"))?;
                spec.eos = raw
                    .split(',')
                    .filter_map(|s| s.trim().parse().ok())
                    .collect();
            }
            "--prompt-cache-mb" => {
                i += 1;
                let n: usize = args
                    .get(i)
                    .ok_or_else(|| anyhow::anyhow!("--prompt-cache-mb requires a value"))?
                    .parse()
                    .context("--prompt-cache-mb")?;
                let spec = cur.as_mut().ok_or_else(|| {
                    anyhow::anyhow!("--prompt-cache-mb must follow --engine KIND")
                })?;
                spec.prompt_cache_mb = n;
            }
            "--continuous-batching" => {
                let spec = cur.as_mut().ok_or_else(|| {
                    anyhow::anyhow!("--continuous-batching must follow --engine KIND")
                })?;
                spec.continuous = true;
            }
            "--fused" => {
                let spec = cur
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("--fused must follow --engine KIND"))?;
                spec.fused = true;
            }
            "--max-batch" => {
                i += 1;
                let n: usize = args
                    .get(i)
                    .ok_or_else(|| anyhow::anyhow!("--max-batch requires a value"))?
                    .parse()
                    .context("--max-batch")?;
                let spec = cur
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("--max-batch must follow --engine KIND"))?;
                spec.max_batch = n;
            }
            "--batch-tokens" => {
                i += 1;
                let n: usize = args
                    .get(i)
                    .ok_or_else(|| anyhow::anyhow!("--batch-tokens requires a value"))?
                    .parse()
                    .context("--batch-tokens")?;
                let spec = cur
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("--batch-tokens must follow --engine KIND"))?;
                spec.batch_tokens = n;
            }
            "--kv-bits" => {
                i += 1;
                let n: u32 = args
                    .get(i)
                    .ok_or_else(|| anyhow::anyhow!("--kv-bits requires a value"))?
                    .parse()
                    .context("--kv-bits")?;
                let spec = cur
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("--kv-bits must follow --engine KIND"))?;
                spec.kv_bits = n;
            }
            "--ple-table" => {
                i += 1;
                let path = args.get(i).cloned().context("--ple-table requires PATH")?;
                let spec = cur
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("--ple-table must follow --engine KIND"))?;
                spec.ple_table = Some(path.into());
            }
            "--ple-ram" => {
                let spec = cur
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("--ple-ram must follow --engine KIND"))?;
                spec.ple_ram = true;
            }
            "--host-embed" => {
                let spec = cur
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("--host-embed must follow --engine KIND"))?;
                spec.host_embed = true;
            }
            "--single-sequence" => {
                let spec = cur.as_mut().ok_or_else(|| {
                    anyhow::anyhow!("--single-sequence must follow --engine KIND")
                })?;
                spec.single_sequence = true;
            }
            "--prefill-only" => {
                let spec = cur.as_mut().ok_or_else(|| {
                    anyhow::anyhow!("--prefill-only must follow --engine KIND")
                })?;
                spec.prefill_only = true;
            }
            "--dflash" => {
                i += 1;
                let path = args.get(i).cloned().context("--dflash requires DIR")?;
                let spec = cur
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("--dflash must follow --engine KIND"))?;
                spec.dflash = Some(path.into());
            }
            "--dflash-remote" => {
                i += 1;
                let url = args
                    .get(i)
                    .cloned()
                    .context("--dflash-remote requires rlxrdma://HOST:PORT")?;
                let spec = cur
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("--dflash-remote must follow --engine KIND"))?;
                spec.dflash_remote = Some(url);
            }
            "--dflash-rdma-device" => {
                i += 1;
                let raw = args
                    .get(i)
                    .cloned()
                    .context("--dflash-rdma-device requires CSV")?;
                let devs: Vec<String> = raw
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
                    .collect();
                if devs.is_empty() {
                    bail!("--dflash-rdma-device cannot be empty");
                }
                let spec = cur.as_mut().ok_or_else(|| {
                    anyhow::anyhow!("--dflash-rdma-device must follow --engine KIND")
                })?;
                spec.dflash_rdma_devices = devs;
            }
            "--dflash-tap-layers" => {
                i += 1;
                let layers = args
                    .get(i)
                    .cloned()
                    .context("--dflash-tap-layers requires auto or L0,L1,...")?;
                let spec = cur.as_mut().ok_or_else(|| {
                    anyhow::anyhow!("--dflash-tap-layers must follow --engine KIND")
                })?;
                spec.dflash_tap_layers = Some(layers);
            }
            "--dflash-taps-from" => {
                i += 1;
                let path = args
                    .get(i)
                    .cloned()
                    .context("--dflash-taps-from requires PATH")?;
                let spec = cur.as_mut().ok_or_else(|| {
                    anyhow::anyhow!("--dflash-taps-from must follow --engine KIND")
                })?;
                spec.dflash_taps_from = Some(path.into());
            }
            "--dflash-tap-window" => {
                i += 1;
                let n: usize = args
                    .get(i)
                    .ok_or_else(|| anyhow::anyhow!("--dflash-tap-window requires a value"))?
                    .parse()
                    .context("--dflash-tap-window")?;
                if n == 0 {
                    bail!("--dflash-tap-window must be >= 1");
                }
                let spec = cur.as_mut().ok_or_else(|| {
                    anyhow::anyhow!("--dflash-tap-window must follow --engine KIND")
                })?;
                spec.dflash_tap_window = Some(n);
            }
            "--short-prefill-max" => {
                i += 1;
                let n: usize = args
                    .get(i)
                    .ok_or_else(|| anyhow::anyhow!("--short-prefill-max requires a value"))?
                    .parse()
                    .context("--short-prefill-max")?;
                let spec = cur.as_mut().ok_or_else(|| {
                    anyhow::anyhow!("--short-prefill-max must follow --engine KIND")
                })?;
                spec.short_prefill_max = Some(n);
            }
            "--mmproj" => {
                i += 1;
                let path = args.get(i).cloned().context("--mmproj requires PATH")?;
                let spec = cur
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("--mmproj must follow --engine KIND"))?;
                spec.mmproj = Some(path.into());
            }
            "--tap-export-dir" => {
                i += 1;
                let path = args
                    .get(i)
                    .cloned()
                    .context("--tap-export-dir requires DIR")?;
                let spec = cur
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("--tap-export-dir must follow --engine KIND"))?;
                spec.tap_export_dir = Some(path.into());
            }
            "--cap" => {
                i += 1;
                let n: usize = args
                    .get(i)
                    .ok_or_else(|| anyhow::anyhow!("--cap requires a value"))?
                    .parse()
                    .context("--cap")?;
                if n == 0 {
                    bail!("--cap must be >= 1");
                }
                let spec = cur
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("--cap must follow --engine KIND"))?;
                spec.cap = Some(n);
            }
            "--qsa-long-ctx" => {
                let spec = cur
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("--qsa-long-ctx must follow --engine KIND"))?;
                spec.qsa_long_ctx = true;
            }
            "--prefill-chunk" => {
                i += 1;
                let n: usize = args
                    .get(i)
                    .ok_or_else(|| anyhow::anyhow!("--prefill-chunk requires a value"))?
                    .parse()
                    .context("--prefill-chunk")?;
                if n == 0 {
                    bail!("--prefill-chunk must be >= 1");
                }
                let spec = cur
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("--prefill-chunk must follow --engine KIND"))?;
                spec.prefill_chunk = Some(n);
            }
            "--internal-session-routes" => {
                internal_session_routes = true;
            }
            "--session-push-port" => {
                i += 1;
                let p: u16 = args
                    .get(i)
                    .ok_or_else(|| anyhow::anyhow!("--session-push-port requires PORT"))?
                    .parse()
                    .context("--session-push-port")?;
                if p == 0 {
                    bail!("--session-push-port must be >= 1");
                }
                session_push_port = Some(p);
            }
            "--rdma-backend" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or_else(|| anyhow::anyhow!("--rdma-backend requires auto|verbs|aqc-softroce|tcp"))?;
                rdma_cfg.backend = aqc_softroce::RdmaBackend::parse(raw)
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
            }
            "--rdma-device" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or_else(|| anyhow::anyhow!("--rdma-device requires CSV"))?;
                rdma_cfg.devices = rdma::parse_device_csv(raw);
                tp_cfg.rdma_device = rdma_cfg.devices.first().cloned();
            }
            "--rdma-qp-type" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or_else(|| anyhow::anyhow!("--rdma-qp-type requires auto|rc|uc"))?;
                rdma_cfg.qp_mode = rdma::RdmaQpMode::parse(raw)?;
                tp_cfg.rdma_qp_type = raw.trim().to_ascii_lowercase();
            }
            "--rdma-gid-index" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or_else(|| anyhow::anyhow!("--rdma-gid-index requires N"))?;
                rdma_cfg.gid_indices = rdma::parse_gid_csv(raw)?;
                rdma_cfg.explicit_gid = true;
                if let Some(&gid) = rdma_cfg.gid_indices.first() {
                    tp_cfg.rdma_gid_index = gid as u32;
                }
            }
            "--rdma-mtu" => {
                i += 1;
                let mtu: u32 = args
                    .get(i)
                    .ok_or_else(|| anyhow::anyhow!("--rdma-mtu requires 1024|2048|4096"))?
                    .parse()
                    .context("--rdma-mtu")?;
                if !matches!(mtu, 1024 | 2048 | 4096) {
                    bail!("--rdma-mtu must be 1024, 2048, or 4096 (got {mtu})");
                }
                rdma_cfg.mtu = mtu;
            }
            "--require-rdma" => {
                rdma_cfg.require_rdma = true;
            }
            "--rdma-bench-server" => {
                i += 1;
                rdma_bench_server = Some(
                    args.get(i)
                        .cloned()
                        .context("--rdma-bench-server requires HOST:PORT")?,
                );
            }
            "--rdma-bench-client" => {
                i += 1;
                rdma_bench_client = Some(
                    args.get(i)
                        .cloned()
                        .context("--rdma-bench-client requires HOST:PORT")?,
                );
            }
            "--rdma-bench-mb" => {
                i += 1;
                let mb: usize = args
                    .get(i)
                    .ok_or_else(|| anyhow::anyhow!("--rdma-bench-mb requires N"))?
                    .parse()
                    .context("--rdma-bench-mb")?;
                if mb == 0 {
                    bail!("--rdma-bench-mb must be >= 1");
                }
                rdma_bench_mb = mb;
            }
            "--rdma-bench-kb" => {
                i += 1;
                let kb: usize = args
                    .get(i)
                    .ok_or_else(|| anyhow::anyhow!("--rdma-bench-kb requires N"))?
                    .parse()
                    .context("--rdma-bench-kb")?;
                if kb == 0 {
                    bail!("--rdma-bench-kb must be >= 1");
                }
                rdma_bench_kb = Some(kb);
            }
            "--dflash-worker" => {
                i += 1;
                dflash_worker = Some(
                    args.get(i)
                        .cloned()
                        .context("--dflash-worker requires HOST:PORT")?,
                );
            }
            "--tp-world" => {
                i += 1;
                tp_cfg.world = args
                    .get(i)
                    .ok_or_else(|| anyhow::anyhow!("--tp-world requires N"))?
                    .parse()
                    .context("--tp-world")?;
            }
            "--tp-rank" => {
                i += 1;
                tp_cfg.rank = args
                    .get(i)
                    .ok_or_else(|| anyhow::anyhow!("--tp-rank requires R"))?
                    .parse()
                    .context("--tp-rank")?;
            }
            "--tp-peers" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or_else(|| anyhow::anyhow!("--tp-peers requires CSV"))?;
                tp_cfg.peers = raw
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(|s| {
                        s.parse::<std::net::SocketAddr>()
                            .with_context(|| format!("invalid --tp-peers address {s:?}"))
                    })
                    .collect::<Result<Vec<_>>>()?;
            }
            "--tp-shares" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or_else(|| anyhow::anyhow!("--tp-shares requires CSV"))?;
                let parsed = raw
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(|s| {
                        s.parse::<f64>()
                            .with_context(|| format!("invalid --tp-shares float {s:?}"))
                    })
                    .collect::<Result<Vec<_>>>()?;
                tp_cfg.shares = Some(parsed);
            }
            "--tp-transport" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or_else(|| anyhow::anyhow!("--tp-transport requires tcp|rdma"))?;
                tp_cfg.transport = tp::TpTransportKind::parse(raw)?;
            }
            "--tp-wire-dtype" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or_else(|| anyhow::anyhow!("--tp-wire-dtype requires f32|f16"))?;
                tp_cfg.wire_dtype = tp::TpWireDtype::parse(raw)?;
            }
            "--tp-allreduce-bench" => {
                tp_allreduce_bench = true;
            }
            other => bail!("unknown arg {other} (see --help)"),
        }
        i += 1;
    }
    flush(&mut engines, &mut cur);

    if dflash_worker.is_some() && engines.len() != 1 {
        bail!("--dflash-worker requires exactly one --engine qwen4exp spec");
    }
    if engines.is_empty()
        && rdma_bench_server.is_none()
        && rdma_bench_client.is_none()
        && dflash_worker.is_none()
        && !tp_allreduce_bench
    {
        bail!("pass at least one `--engine KIND --weights PATH` (see --help)");
    }
    Ok(ParsedCli {
        host,
        port,
        max_tokens,
        internal_session_routes,
        session_push_port,
        rdma: rdma_cfg,
        rdma_bench_server,
        rdma_bench_client,
        rdma_bench_mb,
        rdma_bench_kb,
        dflash_worker,
        tp: tp_cfg,
        tp_allreduce_bench,
        engines,
    })
}

fn main() -> Result<()> {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .thread_stack_size(16 * 1024 * 1024)
        .build()
        .context("building Tokio runtime")?;
    rt.block_on(async_main())
}

async fn async_main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        print_help();
        std::process::exit(2);
    }
    let cli = parse_args(&args)?;

    if let Some(bind_addr) = cli.rdma_bench_server.as_deref() {
        return rdma::run_rdma_bench_server(bind_addr, &cli.rdma);
    }
    if let Some(peer_addr) = cli.rdma_bench_client.as_deref() {
        let bytes = cli
            .rdma_bench_kb
            .map(|kb| kb * 1024)
            .unwrap_or_else(|| cli.rdma_bench_mb * 1024 * 1024);
        let _ = rdma::run_rdma_bench_client_bytes(peer_addr, bytes, &cli.rdma)?;
        return Ok(());
    }
    if let Some(bind_addr) = cli.dflash_worker.as_deref() {
        #[cfg(not(feature = "qwen4exp"))]
        {
            let _ = bind_addr;
            bail!("--dflash-worker requires --features qwen4exp");
        }
        #[cfg(feature = "qwen4exp")]
        {
            let spec = cli
                .engines
                .first()
                .context("--dflash-worker missing --engine qwen4exp")?;
            let drafter = load::open_qwen4_standalone_drafter(spec)?;
            let mut worker_rdma = cli.rdma.clone();
            if !spec.dflash_rdma_devices.is_empty() {
                worker_rdma.devices = spec.dflash_rdma_devices.clone();
            }
            return rdma::run_dflash_worker_server(
                bind_addr,
                std::sync::Mutex::new(drafter),
                &worker_rdma,
            );
        }
    }

    if cli.tp_allreduce_bench {
        return tp::run_tp_allreduce_bench(&cli.tp);
    }

    let mut registry = RegistryBackend::new();
    let mut engine_map: HashMap<String, Arc<dyn Engine>> = HashMap::new();
    let mut default_model = String::new();
    if cli.tp.world > 1 {
        if cli.engines.len() != 1 || cli.engines[0].kind != "qwen4exp" {
            bail!("--tp-world > 1 requires exactly one --engine qwen4exp spec");
        }
        let (tp_group, tp_transport) = tp::build_tp_group(&cli.tp)?;
        if cli.tp.rank > 0 {
            #[cfg(not(feature = "qwen4exp"))]
            {
                let _ = (tp_group, tp_transport);
                bail!("--tp-world > 1 requires --features qwen4exp");
            }
            #[cfg(feature = "qwen4exp")]
            {
                let runner = load::open_qwen4exp_runner(&cli.engines[0], Some(&tp_group))?;
                return tp::run_tp_qwen4exp_worker(runner, tp_transport, tp_group);
            }
        }
        let spec = &cli.engines[0];
        let engine = load::load_qwen4exp_with_tp(spec, &cli.rdma, Some((tp_group, tp_transport)))?;
        default_model = spec.model_id.clone();
        engine_map.insert(spec.model_id.clone(), Arc::clone(&engine));
        registry = registry.register(engine);
    } else {
        for spec in &cli.engines {
            let engine = load::load_engine_with_rdma(spec, &cli.rdma)?;
            if default_model.is_empty() {
                default_model = spec.model_id.clone();
            }
            engine_map.insert(spec.model_id.clone(), Arc::clone(&engine));
            registry = registry.register(engine);
        }
    }
    let cards = registry.model_cards();
    eprintln!(
        "[rlx-openai] registered {} engine(s): {}",
        registry.len(),
        cards
            .iter()
            .map(|c| c.id.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    );

    if let Some(push_port) = cli.session_push_port {
        push::spawn_session_push_server_with_rdma(
            &cli.host,
            push_port,
            engine_map,
            default_model,
            cli.rdma.clone(),
        )?;
    }

    let app = build_router_with_config(
        Arc::new(registry),
        ServeConfig::new(cli.max_tokens)
            .with_internal_session_routes(cli.internal_session_routes),
    );
    serve_http(app, &cli.host, cli.port).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn parse_args_wires_dflash_and_cap_per_engine() {
        let args: Vec<String> = [
            "--engine",
            "qwen4exp",
            "--weights",
            "/tmp/qwen4.gguf",
            "--dflash",
            "/tmp/dflash2",
            "--mmproj",
            "/tmp/mmproj-F16.gguf",
            "--cap",
            "2040",
            "--prefill-chunk",
            "64",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        let cli = parse_args(&args).expect("parse_args should succeed");
        let specs = cli.engines;
        assert_eq!(specs.len(), 1);
        assert_eq!(specs[0].dflash.as_deref(), Some(Path::new("/tmp/dflash2")));
        assert_eq!(
            specs[0].mmproj.as_deref(),
            Some(Path::new("/tmp/mmproj-F16.gguf"))
        );
        assert_eq!(specs[0].cap, Some(2040));
        assert_eq!(specs[0].prefill_chunk, Some(64));
        assert!(!specs[0].qsa_long_ctx);
        assert_eq!(specs[0].kv_bits, 0);
    }

    #[test]
    fn parse_args_wires_qsa_long_ctx_and_kv_bits() {
        let args: Vec<String> = [
            "--engine",
            "qwen4exp",
            "--weights",
            "/tmp/qwen4.gguf",
            "--cap",
            "16384",
            "--kv-bits",
            "8",
            "--qsa-long-ctx",
            "--prefill-chunk",
            "64",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        let cli = parse_args(&args).expect("parse_args should succeed");
        let specs = cli.engines;
        assert_eq!(specs.len(), 1);
        assert_eq!(specs[0].cap, Some(16384));
        assert_eq!(specs[0].kv_bits, 8);
        assert!(specs[0].qsa_long_ctx);
        assert_eq!(specs[0].prefill_chunk, Some(64));
    }

    #[test]
    fn parse_args_wires_target_only_taps_and_session_push_port() {
        let args: Vec<String> = [
            "--session-push-port",
            "8330",
            "--internal-session-routes",
            "--engine",
            "qwen4exp",
            "--weights",
            "/tmp/qwen4.gguf",
            "--dflash-tap-layers",
            "auto",
            "--dflash-tap-window",
            "64",
            "--short-prefill-max",
            "32",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        let cli = parse_args(&args).expect("parse_args should succeed");
        assert_eq!(cli.session_push_port, Some(8330));
        assert!(cli.internal_session_routes);
        assert_eq!(cli.engines[0].dflash_tap_layers.as_deref(), Some("auto"));
        assert_eq!(cli.engines[0].dflash_tap_window, Some(64));
        assert_eq!(cli.engines[0].short_prefill_max, Some(32));
    }

    #[test]
    fn parse_args_wires_rdma_flags_and_bench_mode() {
        let args: Vec<String> = [
            "--rdma-device",
            "rdma_en2,rdma_en3",
            "--rdma-qp-type",
            "uc",
            "--rdma-gid-index",
            "1,1",
            "--require-rdma",
            "--rdma-bench-client",
            "127.0.0.1:29320",
            "--rdma-bench-mb",
            "128",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        let cli = parse_args(&args).expect("parse_args bench mode should succeed");
        assert_eq!(cli.rdma.devices, vec!["rdma_en2", "rdma_en3"]);
        assert_eq!(cli.rdma.qp_mode, rdma::RdmaQpMode::Uc);
        assert_eq!(cli.rdma.gid_indices, vec![1, 1]);
        assert!(cli.rdma.require_rdma);
        assert_eq!(cli.rdma_bench_client.as_deref(), Some("127.0.0.1:29320"));
        assert_eq!(cli.rdma_bench_mb, 128);
        assert!(cli.engines.is_empty());
    }

    #[test]
    fn parse_args_wires_dflash_remote_rdma_device_and_worker() {
        let remote_args: Vec<String> = [
            "--rdma-device",
            "rdma_en5",
            "--engine",
            "qwen4exp",
            "--weights",
            "/tmp/qwen4.gguf",
            "--dflash-taps-from",
            "/tmp/dflash/config.json",
            "--dflash-remote",
            "rlxrdma://127.0.0.1:18325",
            "--dflash-rdma-device",
            "rdma_en2",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        let cli = parse_args(&remote_args).expect("remote dflash parse should succeed");
        assert!(cli.dflash_worker.is_none());
        assert_eq!(cli.rdma.devices, vec!["rdma_en5"]);
        assert_eq!(
            cli.engines[0].dflash_remote.as_deref(),
            Some("rlxrdma://127.0.0.1:18325")
        );
        assert_eq!(cli.engines[0].dflash_rdma_devices, vec!["rdma_en2"]);

        let worker_args: Vec<String> = [
            "--dflash-worker",
            "127.0.0.1:8325",
            "--engine",
            "qwen4exp",
            "--weights",
            "/tmp/qwen4.gguf",
            "--dflash",
            "/tmp/dflash",
            "--device",
            "metal",
            "--cap",
            "1536",
            "--host-embed",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        let wcli = parse_args(&worker_args).expect("dflash worker parse should succeed");
        assert_eq!(wcli.dflash_worker.as_deref(), Some("127.0.0.1:8325"));
        assert_eq!(wcli.engines.len(), 1);
        assert_eq!(wcli.engines[0].cap, Some(1536));
        assert!(wcli.engines[0].host_embed);
    }

    #[test]
    fn parse_args_wires_prefill_only() {
        let args: Vec<String> = [
            "--engine",
            "qwen4exp",
            "--weights",
            "/tmp/qwen4.gguf",
            "--prefill-only",
            "--prefill-chunk",
            "512",
            "--host-embed",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        let cli = parse_args(&args).expect("parse_args --prefill-only should succeed");
        assert_eq!(cli.engines.len(), 1);
        assert!(cli.engines[0].prefill_only);
        assert!(cli.engines[0].host_embed);
        assert_eq!(cli.engines[0].prefill_chunk, Some(512));
    }
}
