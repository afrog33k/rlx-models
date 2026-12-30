// RLX — versatile ML compiler + runtime.
// SPDX-License-Identifier: GPL-3.0-only
//
//! Disaggregated P/D parity & post-import stall regression tests (T-3213):
//!
//! 1. Bug #1 (short-suffix bypass & tail split): continuing a short Turn-2 suffix
//!    after restoring an `RLXQ4SN1` snapshot bypasses the large padded prefill graph
//!    (`prefill_graph_calls == 0`) while staying bit-identical to unbroken AR.
//! 2. Bug #2 (decoupled target-only prefill -> DFlash2 decode): a target-only
//!    `Qwen4ExpRunner` with `tap_layers` (ZERO drafter loaded) prefills a prompt
//!    and exports `RLXQ4SN1` (`f32` and `q8`) carrying `dflash.taps` + `last_argmax_token`.
//!    A `Qwen4DflashRunner` imports the snapshot in all 3 modes (full, target+taps,
//!    target-only cold) and matches unbroken AR token-for-token in BOTH multi-turn
//!    continuation AND zero-prefill single-turn `generate_greedy_from_anchor`!

use std::collections::HashMap;

use anyhow::{Result, bail};
use rlx_core::flow_util::WeightMapSource;
use rlx_core::weight_loader::WeightLoader;
use rlx_core::weight_map::WeightMap;
use rlx_dflash::config::DflashConfig;
use rlx_qwen4exp::config::{PleHash, Qwen4ExpConfig};
use rlx_qwen4exp::decode::ScanState;
use rlx_qwen4exp::dflash::Qwen4DflashRunner;
use rlx_qwen4exp::ple::DensePleTable;
use rlx_qwen4exp::runner::{Qwen4ExpRunner, RunnerOptions};
use rlx_qwen4exp::synth;
use rlx_runtime::Device;
use rlx_runtime::lm::{SessionSnapshot, SnapshotWireFormat};

fn tiny_cfg() -> Qwen4ExpConfig {
    synth::tiny_config(128)
}

fn target_weights(cfg: &Qwen4ExpConfig) -> WeightMap {
    let mut t = synth::synth_tensors(cfg, 37);
    t.remove("per_layer_token_embd.weight");
    WeightMap::from_tensors(t)
}

fn ple_table(cfg: &Qwen4ExpConfig) -> DensePleTable {
    let rows = PleHash::derive(cfg, 0).padded_rows as usize;
    let hd = cfg.ple_head_dim;
    DensePleTable {
        data: (0..rows * hd)
            .map(|i| ((i % 73) as f32 - 36.0) * 0.003)
            .collect(),
        rows,
        head_dim: hd,
    }
}

fn build_ar_runner(cfg: &Qwen4ExpConfig, opts: RunnerOptions) -> Qwen4ExpRunner {
    let mut wm_dec = target_weights(cfg);
    if opts.prefill_chunk > 1 {
        let mut wm_pre = target_weights(cfg);
        Qwen4ExpRunner::from_sources(
            cfg.clone(),
            &mut WeightMapSource(&mut wm_dec),
            &mut WeightMapSource(&mut wm_pre),
            opts,
        )
        .expect("build chunked AR runner")
        .with_ple_rows(Box::new(ple_table(cfg)))
    } else {
        Qwen4ExpRunner::from_source(cfg.clone(), &mut WeightMapSource(&mut wm_dec), opts)
            .expect("build AR runner")
            .with_ple_rows(Box::new(ple_table(cfg)))
    }
}

struct SynthDflashLoader(HashMap<String, (Vec<f32>, Vec<usize>)>);

impl SynthDflashLoader {
    fn for_target(cfg: &Qwen4ExpConfig, dcfg: &DflashConfig) -> Self {
        let mut s = Self(HashMap::new());
        let h = dcfg.hidden_size;
        let v = dcfg.vocab_size;
        let nh = dcfg.num_attention_heads;
        let nkv = dcfg.num_key_value_heads;
        let dh = dcfg.head_dim;
        let ff = dcfg.intermediate_size;
        s.put("fc.weight", &[h, dcfg.fused_input_dim()]);
        s.put("enc.output_norm.weight", &[h]);
        s.put("output_norm.weight", &[h]);
        s.put("token_embd.weight", &[v, h]);
        s.put("output.weight", &[v, h]);
        for i in 0..dcfg.num_hidden_layers {
            let p = format!("blk.{i}");
            s.put(&format!("{p}.attn_norm.weight"), &[h]);
            s.put(&format!("{p}.ffn_norm.weight"), &[h]);
            s.put(&format!("{p}.attn_q.weight"), &[nh * dh, h]);
            s.put(&format!("{p}.attn_k.weight"), &[nkv * dh, h]);
            s.put(&format!("{p}.attn_v.weight"), &[nkv * dh, h]);
            s.put(&format!("{p}.attn_output.weight"), &[h, nh * dh]);
            s.put(&format!("{p}.attn_q_norm.weight"), &[dh]);
            s.put(&format!("{p}.attn_k_norm.weight"), &[dh]);
            s.put(&format!("{p}.ffn_gate.weight"), &[ff, h]);
            s.put(&format!("{p}.ffn_up.weight"), &[ff, h]);
            s.put(&format!("{p}.ffn_down.weight"), &[h, ff]);
        }
        let _ = cfg;
        s
    }

    fn put(&mut self, name: &str, shape: &[usize]) {
        let n: usize = shape.iter().product();
        let seed = name
            .bytes()
            .fold(17u64, |a, b| a.wrapping_mul(31).wrapping_add(b as u64));
        let vals = if name.ends_with("norm.weight") {
            vec![1.0f32; n]
        } else {
            (0..n)
                .map(|i| {
                    let x = seed.wrapping_add(i as u64 * 1315423911);
                    (((x % 199) as f32) - 99.0) * 0.002
                })
                .collect()
        };
        self.0.insert(name.to_string(), (vals, shape.to_vec()));
    }
}

impl WeightLoader for SynthDflashLoader {
    fn len(&self) -> usize {
        self.0.len()
    }
    fn remaining_keys(&self) -> Vec<String> {
        self.0.keys().cloned().collect()
    }
    fn take(&mut self, key: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        self.0
            .remove(key)
            .ok_or_else(|| anyhow::anyhow!("missing synth dflash weight {key}"))
    }
    fn take_transposed(&mut self, key: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        let (data, shape) = self.take(key)?;
        if shape.len() != 2 {
            bail!("expected 2D tensor for {key}, got {shape:?}");
        }
        let (r, c) = (shape[0], shape[1]);
        let mut out = vec![0.0f32; r * c];
        for i in 0..r {
            for j in 0..c {
                out[j * r + i] = data[i * c + j];
            }
        }
        Ok((out, vec![c, r]))
    }
}

fn tiny_dflash_cfg(cfg: &Qwen4ExpConfig, sliding_window: Option<usize>) -> DflashConfig {
    DflashConfig {
        vocab_size: cfg.vocab_size,
        hidden_size: cfg.hidden_size,
        intermediate_size: cfg.hidden_size * 2,
        num_hidden_layers: 1,
        num_attention_heads: 2,
        num_key_value_heads: 2,
        head_dim: cfg.hidden_size / 2,
        rms_norm_eps: 1e-5,
        rope_theta: 10_000.0,
        max_position_embeddings: 128,
        block_size: 4,
        target_layers: vec![0, 1],
        sliding_window,
        rope_style: rlx_ir::RopeStyle::GptJ,
        mask_token_id: Some(11),
        sample_from_anchor: false,
        dflash2: None,
        logit_scale: None,
        final_logit_softcapping: None,
        embedding_scale: None,
    }
}

fn build_dflash_runner_on(
    cfg: &Qwen4ExpConfig,
    sliding_window: Option<usize>,
    cap: usize,
    device: Device,
) -> Qwen4DflashRunner {
    let mut wm = target_weights(cfg);
    let dcfg = tiny_dflash_cfg(cfg, sliding_window);
    let mut dloader = SynthDflashLoader::for_target(cfg, &dcfg);
    let mut opts = RunnerOptions::new(device);
    opts.cap = cap;
    Qwen4DflashRunner::from_sources(
        cfg.clone(),
        &mut WeightMapSource(&mut wm),
        dcfg,
        &mut dloader,
        Some(Box::new(ple_table(cfg))),
        opts,
        1,
    )
    .expect("build synthetic Qwen4DflashRunner")
}

fn build_dflash_runner(
    cfg: &Qwen4ExpConfig,
    sliding_window: Option<usize>,
    cap: usize,
) -> Qwen4DflashRunner {
    build_dflash_runner_on(cfg, sliding_window, cap, Device::Cpu)
}

/// Bug #1 regression: a short Turn-2 suffix after session import bypasses the
/// padded prefill graph (`prefill_graph_calls == 0`) and matches unbroken AR.
#[test]
fn bug1_short_suffix_bypasses_padded_prefill_graph_with_exact_parity() {
    let cfg = tiny_cfg();
    let prompt_t1: Vec<u32> = vec![5, 19, 3, 42, 11, 27, 8, 64, 15, 2];
    let suffix_t2: Vec<u32> = vec![9, 31, 4];
    let mut full_prompt = prompt_t1.clone();
    full_prompt.extend_from_slice(&suffix_t2);

    // Oracle: unbroken chunk=1 AR runner on full_prompt.
    let mut oracle_opts = RunnerOptions::new(Device::Cpu);
    oracle_opts.scan = Some(ScanState::Portable);
    oracle_opts.cap = 64;
    let mut oracle = build_ar_runner(&cfg, oracle_opts);
    let expected = oracle
        .generate_greedy(&full_prompt, 8, |_| true)
        .expect("oracle greedy");

    // Prefill node: chunk=8, short_prefill_max=4.
    // Prompt len 10 = 8 (1 prefill call) + 2 (2 tail decode calls, NOT a 2nd padded chunk=8!).
    let mut pre_opts = RunnerOptions::new(Device::Cpu)
        .prefill_chunk(8)
        .short_prefill_max(4);
    pre_opts.scan = Some(ScanState::Portable);
    pre_opts.cap = 64;
    let mut prefill_node = build_ar_runner(&cfg, pre_opts.clone());
    prefill_node.reset_graph_call_counts();
    let _ = prefill_node
        .prefill_logits(&prompt_t1)
        .expect("prefill t1");
    assert_eq!(
        prefill_node.graph_call_counts(),
        (1, 2),
        "10-token prompt with chunk=8 and short_prefill_max=4 should use 1 prefill + 2 decode tail calls"
    );
    let wire = prefill_node
        .export_session()
        .expect("export t1")
        .to_wire_bytes_with_format(SnapshotWireFormat::F32);

    // Decode node: same chunk=8, short_prefill_max=4. Restores snapshot and runs 3-token suffix.
    let mut decode_node = build_ar_runner(&cfg, pre_opts);
    let snap = SessionSnapshot::from_wire_bytes(&wire).expect("decode wire");
    assert!(decode_node.restore_session(&snap), "restore t1");
    decode_node.reset_graph_call_counts();

    let logits = decode_node
        .prefill_logits(&suffix_t2)
        .expect("continue t2 suffix");
    assert_eq!(
        decode_node.graph_call_counts(),
        (0, suffix_t2.len() as u64),
        "short Turn-2 suffix must bypass chunk=8 prefill graph completely"
    );

    // Finish greedy decode and assert bit-exact token parity with unbroken oracle.
    let mut got = Vec::with_capacity(8);
    let mut tok = rlx_runtime::search::argmax_u32(&logits);
    got.push(tok);
    for _ in 1..8 {
        let l = decode_node.decode_logits(tok).expect("decode step");
        tok = rlx_runtime::search::argmax_u32(&l);
        got.push(tok);
    }
    assert_eq!(got, expected, "short-suffix disagg continuation diverged from oracle");
}

/// Bug #2 + Bug #1 zero-prefill regression:
/// Target-only `Qwen4ExpRunner` (NO drafter loaded) captures lightweight target taps
/// (`tap_layers = [1, 2]`), exports `RLXQ4SN1` (`F32` and `Q8`), and a `Qwen4DflashRunner`
/// imports it in all 3 restore modes (TargetTaps, TargetCold, and Full re-export) for BOTH:
/// - zero-prefill single-turn `generate_greedy_from_anchor` (0 prefill steps, both `n == P`
///   and `SingleEngine` `n == P + 1`!)
/// - multi-turn Turn-2 continuation (`generate_greedy_continue`).
/// Every path must match unbroken AR token-for-token!
#[test]
fn bug2_target_only_taps_to_dflash_decode_parity_single_and_multiturn() {
    let cfg = tiny_cfg();
    let prompt_t1: Vec<u32> = vec![5, 19, 3, 42, 11, 27, 8, 64, 15, 2, 13, 7];
    let suffix_t2: Vec<u32> = vec![9, 31, 4, 22];
    let mut full_t2 = prompt_t1.clone();
    full_t2.extend_from_slice(&suffix_t2);

    // Unbroken AR oracles for single-turn (from prompt_t1) and multi-turn (from full_t2).
    let mut o_opts = RunnerOptions::new(Device::Cpu);
    o_opts.scan = Some(ScanState::Portable);
    o_opts.cap = 64;
    let mut oracle_t1 = build_ar_runner(&cfg, o_opts.clone());
    let want_single = oracle_t1
        .generate_greedy(&prompt_t1, 10, |_| true)
        .expect("oracle single-turn");

    let mut oracle_t2 = build_ar_runner(&cfg, o_opts);
    let want_multi = oracle_t2
        .generate_greedy(&full_t2, 10, |_| true)
        .expect("oracle multi-turn");

    // 1. Target-only prefill node WITH tap capture (layers [0+1, 1+1] = [1, 2], window=8).
    let mut pre_opts = RunnerOptions::new(Device::Cpu)
        .prefill_chunk(4)
        .tap_layers(vec![1, 2])
        .tap_window(8);
    pre_opts.scan = Some(ScanState::Portable);
    pre_opts.cap = 64;
    let mut prefill_with_taps = build_ar_runner(&cfg, pre_opts);
    let _ = prefill_with_taps
        .prefill_logits(&prompt_t1)
        .expect("target-only prefill");
    let (_, tap_start, tap_w) = prefill_with_taps.captured_taps();
    assert_eq!(tap_w, 2 * cfg.hidden_size);
    assert_eq!(tap_start, prompt_t1.len() - 8);
    assert_eq!(prefill_with_taps.pending_anchor(), Some(want_single[0]));

    let snap_taps_p = prefill_with_taps.export_session().expect("export n=P");
    let wire_taps_f32 = snap_taps_p.to_wire_bytes_with_format(SnapshotWireFormat::F32);
    let wire_taps_q8 = snap_taps_p.to_wire_bytes_with_format(SnapshotWireFormat::Q8);
    assert!(
        wire_taps_q8.len() < wire_taps_f32.len(),
        "q8 snapshot ({}) should be smaller than f32 ({})",
        wire_taps_q8.len(),
        wire_taps_f32.len()
    );

    // Simulate SingleEngine `max_tokens=1` which calls `decode_logits(t0)` leaving `n = P + 1`.
    let _ = prefill_with_taps
        .decode_logits(want_single[0])
        .expect("single-engine trailing decode_logits(t0)");
    assert_eq!(prefill_with_taps.position(), prompt_t1.len() + 1);
    assert_eq!(prefill_with_taps.pending_anchor(), Some(want_single[1]));
    let wire_taps_p1 = prefill_with_taps
        .export_session()
        .expect("export n=P+1")
        .to_wire_bytes_with_format(SnapshotWireFormat::Q8);

    // 2. Plain target-only prefill node WITHOUT tap capture (Mode 3 cold fallback).
    let mut cold_opts = RunnerOptions::new(Device::Cpu).prefill_chunk(4);
    cold_opts.scan = Some(ScanState::Portable);
    cold_opts.cap = 64;
    let mut prefill_cold = build_ar_runner(&cfg, cold_opts);
    let _ = prefill_cold
        .prefill_logits(&prompt_t1)
        .expect("cold prefill");
    let wire_cold = prefill_cold
        .export_session()
        .expect("export cold")
        .to_wire_bytes_with_format(SnapshotWireFormat::Q8);

    // Test both non-rolling (`sliding_window: None`) and rolling (`sliding_window: Some(16)`)
    // DFlash2 drafters on the decode node!
    for sliding_window in [None, Some(16usize)] {
        let mut dflash = build_dflash_runner(&cfg, sliding_window, 64);

        // (a) TargetTaps restore (q8) + zero-prefill single-turn (n == P).
        let s_taps = SessionSnapshot::from_wire_bytes(&wire_taps_q8).expect("decode q8");
        assert!(dflash.restore_session(&s_taps), "restore target+taps q8");
        assert_eq!(
            dflash.drafter_n_past(),
            8,
            "drafter should be seeded with the 8 trailing tap rows"
        );
        let anchor = dflash.pending_anchor().expect("pending_anchor from taps snap");
        let (got_single, st_single) = dflash
            .generate_greedy_from_anchor(None, anchor, 10, |_| true)
            .expect("zero-prefill single-turn decode");
        assert_eq!(st_single.prefill_ms, 0.0);
        assert_eq!(
            got_single, want_single,
            "single-turn zero-prefill (n==P, win={sliding_window:?}) diverged"
        );

        // (b) TargetTaps restore (q8) + zero-prefill SingleEngine n == P + 1!
        let s_p1 = SessionSnapshot::from_wire_bytes(&wire_taps_p1).expect("decode p+1");
        assert!(dflash.restore_session(&s_p1), "restore target+taps n=P+1");
        let lead = dflash.tokens()[prompt_t1.len()];
        let anchor_p1 = dflash.pending_anchor().expect("pending_anchor for n=P+1");
        let (got_p1, st_p1) = dflash
            .generate_greedy_from_anchor(Some(lead), anchor_p1, 10, |_| true)
            .expect("zero-prefill n=P+1 decode");
        assert_eq!(st_p1.prefill_ms, 0.0);
        assert_eq!(
            got_p1, want_single,
            "single-turn zero-prefill (n==P+1, win={sliding_window:?}) diverged"
        );

        // (c) TargetTaps restore (f32) + multi-turn Turn-2 continuation.
        let s_f32 = SessionSnapshot::from_wire_bytes(&wire_taps_f32).expect("decode f32");
        assert!(dflash.restore_session(&s_f32), "restore target+taps f32");
        let (got_multi, _) = dflash
            .generate_greedy_continue(&suffix_t2, 10, |_| true)
            .expect("multi-turn continue after target+taps");
        assert_eq!(
            got_multi, want_multi,
            "multi-turn target+taps (win={sliding_window:?}) diverged"
        );

        // (d) Mode 3 TargetCold restore (no dflash.taps at all) + zero-prefill & multi-turn!
        let s_cold = SessionSnapshot::from_wire_bytes(&wire_cold).expect("decode cold");
        assert!(dflash.restore_session(&s_cold), "restore target cold");
        assert_eq!(dflash.drafter_n_past(), 0);
        let cold_anchor = dflash.pending_anchor().expect("pending_anchor cold");
        let (got_cold_single, _) = dflash
            .generate_greedy_from_anchor(None, cold_anchor, 10, |_| true)
            .expect("cold zero-prefill");
        assert_eq!(
            got_cold_single, want_single,
            "cold single-turn (win={sliding_window:?}) diverged"
        );

        assert!(dflash.restore_session(&s_cold), "restore target cold 2");
        let (got_cold_multi, _) = dflash
            .generate_greedy_continue(&suffix_t2, 10, |_| true)
            .expect("cold multi-turn");
        assert_eq!(
            got_cold_multi, want_multi,
            "cold multi-turn (win={sliding_window:?}) diverged"
        );

        // (e) Mode 1 Full DFlash2 export -> restore roundtrip preserves exact parity!
        assert!(dflash.restore_session(&s_taps), "restore taps before full export");
        let full_wire = dflash
            .export_session()
            .expect("full dflash export")
            .to_wire_bytes_with_format(SnapshotWireFormat::Q8);
        let s_full = SessionSnapshot::from_wire_bytes(&full_wire).expect("decode full");
        assert!(dflash.restore_session(&s_full), "restore full dflash");
        assert_eq!(dflash.drafter_n_past(), 8);
        let (got_full_multi, _) = dflash
            .generate_greedy_continue(&suffix_t2, 10, |_| true)
            .expect("full continue");
        assert_eq!(
            got_full_multi, want_multi,
            "full dflash roundtrip (win={sliding_window:?}) diverged"
        );
    }
}

#[test]
fn restore_session_wire_matches_ar_oracle_cpu_and_metal() {
    let cfg = tiny_cfg();
    let prompt_t1: Vec<u32> = vec![5, 19, 3, 42, 11, 27, 8, 64, 15, 2, 13, 7];
    let suffix_t2: Vec<u32> = vec![9, 31, 4, 22];
    let mut full_t2 = prompt_t1.clone();
    full_t2.extend_from_slice(&suffix_t2);

    let mut o_opts = RunnerOptions::new(Device::Cpu);
    o_opts.scan = Some(ScanState::Portable);
    o_opts.cap = 64;
    let want_single = build_ar_runner(&cfg, o_opts.clone())
        .generate_greedy(&prompt_t1, 8, |_| true)
        .expect("oracle single");
    let want_multi = build_ar_runner(&cfg, o_opts)
        .generate_greedy(&full_t2, 8, |_| true)
        .expect("oracle multi");

    let mut pre_opts = RunnerOptions::new(Device::Cpu)
        .prefill_chunk(4)
        .tap_layers(vec![1, 2])
        .tap_window(8);
    pre_opts.scan = Some(ScanState::Portable);
    pre_opts.cap = 64;
    let mut pre_taps = build_ar_runner(&cfg, pre_opts);
    let _ = pre_taps.prefill_logits(&prompt_t1).expect("pre_taps");
    let wire_taps_q8 = pre_taps
        .export_session()
        .expect("export taps")
        .to_wire_bytes_with_format(SnapshotWireFormat::Q8);
    let wire_taps_f32 = pre_taps
        .export_session()
        .expect("export taps f32")
        .to_wire_bytes_with_format(SnapshotWireFormat::F32);

    let mut cold_opts = RunnerOptions::new(Device::Cpu).prefill_chunk(4);
    cold_opts.scan = Some(ScanState::Portable);
    cold_opts.cap = 64;
    let mut pre_cold = build_ar_runner(&cfg, cold_opts);
    let _ = pre_cold.prefill_logits(&prompt_t1).expect("pre_cold");
    let wire_cold_q8 = pre_cold
        .export_session()
        .expect("export cold")
        .to_wire_bytes_with_format(SnapshotWireFormat::Q8);

    let mut devices = vec![Device::Cpu];
    if rlx_runtime::is_available(Device::Metal) {
        devices.push(Device::Metal);
    }
    if rlx_runtime::device_ext::is_available(Device::Gpu) {
        devices.push(Device::Gpu);
    }
    for dev in devices {
        let mut runner = build_dflash_runner_on(&cfg, Some(16), 64, dev);

        for (label, wire) in [
            ("taps_q8", &wire_taps_q8),
            ("taps_f32", &wire_taps_f32),
            ("cold_q8", &wire_cold_q8),
        ] {
            let (toks_len, past_len) = runner
                .restore_session_wire(wire)
                .unwrap_or_else(|e| panic!("restore_session_wire ({dev:?}, {label}): {e:#}"));
            assert_eq!(toks_len, prompt_t1.len());
            assert_eq!(past_len, prompt_t1.len());
            let anchor = runner.pending_anchor().expect("pending_anchor");
            let (got_single, _) = runner
                .generate_greedy_from_anchor(None, anchor, 8, |_| true)
                .expect("zero-prefill single");
            assert_eq!(got_single, want_single, "single mismatch ({dev:?}, {label})");

            // Re-restore then continue multi-turn (also verifies lazy sync when needed).
            runner
                .restore_session_wire(wire)
                .expect("re-restore before continue");
            let (got_multi, _) = runner
                .generate_greedy_continue(&suffix_t2, 8, |_| true)
                .expect("multi continue");
            assert_eq!(got_multi, want_multi, "multi mismatch ({dev:?}, {label})");
        }

        // Full DFlash roundtrip over restore_session_wire.
        runner
            .restore_session_wire(&wire_taps_q8)
            .expect("restore taps before full export");
        let full_wire = runner
            .export_session()
            .expect("export full")
            .to_wire_bytes_with_format(SnapshotWireFormat::Q8);
        runner
            .restore_session_wire(&full_wire)
            .expect("restore full wire");
        let (got_full, _) = runner
            .generate_greedy_continue(&suffix_t2, 8, |_| true)
            .expect("full continue");
        assert_eq!(got_full, want_multi, "full mismatch ({dev:?})");
    }
}

struct SlicePayloadSource<'a> {
    payload: &'a [u8],
}

impl rlx_runtime::lm::WirePayloadSource for SlicePayloadSource<'_> {
    fn recv_payload(&mut self) -> std::result::Result<(&[u8], f64), String> {
        Ok((self.payload, 0.42))
    }
}

#[test]
fn pipelined_taps_preseed_and_zero_copy_export_match_ar_oracle_cpu_and_metal() {
    let cfg = tiny_cfg();
    let prompt_t1: Vec<u32> = vec![5, 19, 3, 42, 11, 27, 8, 64, 15, 2, 13, 7];
    let suffix_t2: Vec<u32> = vec![9, 31, 4, 22];
    let mut full_t2 = prompt_t1.clone();
    full_t2.extend_from_slice(&suffix_t2);

    let mut o_opts = RunnerOptions::new(Device::Cpu);
    o_opts.scan = Some(ScanState::Portable);
    o_opts.cap = 64;
    let want_single = build_ar_runner(&cfg, o_opts.clone())
        .generate_greedy(&prompt_t1, 8, |_| true)
        .expect("oracle single");
    let want_multi = build_ar_runner(&cfg, o_opts)
        .generate_greedy(&full_t2, 8, |_| true)
        .expect("oracle multi");

    let mut pre_opts = RunnerOptions::new(Device::Cpu)
        .prefill_chunk(4)
        .tap_layers(vec![1, 2])
        .tap_window(8);
    pre_opts.scan = Some(ScanState::Portable);
    pre_opts.cap = 64;
    let mut pre_taps = build_ar_runner(&cfg, pre_opts);
    let _ = pre_taps.prefill_logits(&prompt_t1).expect("pre_taps");

    for fmt in [SnapshotWireFormat::Q8, SnapshotWireFormat::F32] {
        let legacy_full = pre_taps
            .export_session()
            .expect("export legacy")
            .to_wire_bytes_with_format(fmt);
        let mut zc_full = Vec::new();
        let zc_n = pre_taps
            .export_session_wire_into(fmt, &mut zc_full)
            .expect("zero-copy export");
        assert_eq!(
            &zc_full[..zc_n],
            legacy_full.as_slice(),
            "zero-copy wire export differed for {fmt:?}"
        );
    }

    let mut taps_wire = Vec::new();
    let taps_len = pre_taps
        .export_taps_preseed_wire_into(SnapshotWireFormat::Q8, &mut taps_wire)
        .expect("taps preseed export");
    let mut main_wire = Vec::new();
    let main_len = pre_taps
        .export_session_wire_without_taps_into(SnapshotWireFormat::Q8, &mut main_wire)
        .expect("main without taps export");
    assert!(
        taps_len < main_len,
        "expected taps preseed ({taps_len} B) smaller than main frame ({main_len} B)"
    );

    let mut devices = vec![Device::Cpu];
    if rlx_runtime::is_available(Device::Metal) {
        devices.push(Device::Metal);
    }
    if rlx_runtime::device_ext::is_available(Device::Gpu) {
        devices.push(Device::Gpu);
    }
    for dev in devices {
        let mut runner = build_dflash_runner_on(&cfg, Some(16), 64, dev);
        let mut src = SlicePayloadSource {
            payload: &main_wire[..main_len],
        };
        let (toks_len, past_len, got_main_len, _after_xfer_ms) = runner
            .restore_session_wire_pipelined(&taps_wire[..taps_len], &mut src)
            .unwrap_or_else(|e| panic!("restore_session_wire_pipelined ({dev:?}): {e:#}"));
        assert_eq!(toks_len, prompt_t1.len());
        assert_eq!(past_len, prompt_t1.len());
        assert_eq!(got_main_len, main_len);
        assert_eq!(runner.drafter_n_past(), 8);

        let anchor = runner.pending_anchor().expect("pending_anchor");
        let (got_single, _) = runner
            .generate_greedy_from_anchor(None, anchor, 8, |_| true)
            .expect("zero-prefill pipelined single");
        assert_eq!(got_single, want_single, "pipelined single ({dev:?})");

        let mut src2 = SlicePayloadSource {
            payload: &main_wire[..main_len],
        };
        runner
            .restore_session_wire_pipelined(&taps_wire[..taps_len], &mut src2)
            .expect("re-restore pipelined before continue");
        let (got_multi, _) = runner
            .generate_greedy_continue(&suffix_t2, 8, |_| true)
            .expect("pipelined multi continue");
        assert_eq!(got_multi, want_multi, "pipelined multi ({dev:?})");
    }
}

fn build_dflash_runner_opts(
    cfg: &Qwen4ExpConfig,
    sliding_window: Option<usize>,
    opts: RunnerOptions,
) -> Qwen4DflashRunner {
    let mut wm = target_weights(cfg);
    let dcfg = tiny_dflash_cfg(cfg, sliding_window);
    let mut dloader = SynthDflashLoader::for_target(cfg, &dcfg);
    Qwen4DflashRunner::from_sources(
        cfg.clone(),
        &mut WeightMapSource(&mut wm),
        dcfg,
        &mut dloader,
        Some(Box::new(ple_table(cfg))),
        opts,
        1,
    )
    .expect("build synthetic Qwen4DflashRunner with opts")
}

/// Wave 59A: GPU-resident direct wire restore into an `Int8` KV DFlash2 target
/// matches a monolithic `Int8` KV DFlash2 runner on Metal for both `F32` and `Q8` wire.
#[test]
fn disagg_pd_pipelined_kv8_target_parity() {
    if !rlx_runtime::is_available(Device::Metal) {
        eprintln!("skipping disagg_pd_pipelined_kv8_target_parity: Metal not available");
        return;
    }
    let cfg = tiny_cfg();
    let cap = 64usize;
    let prompt_t1: Vec<u32> = vec![5, 19, 3, 42, 11, 27, 8, 64, 15, 2, 13, 7];
    let suffix_t2: Vec<u32> = vec![9, 31, 4, 22];
    let mut full_t2 = prompt_t1.clone();
    full_t2.extend_from_slice(&suffix_t2);

    let mut mono_opts = RunnerOptions::new(Device::Metal)
        .kv_quant(rlx_qwen4exp::attention::KvQuantMode::Int8);
    mono_opts.cap = cap;
    let mut mono = build_dflash_runner_opts(&cfg, Some(16), mono_opts.clone());
    let (want_single, _) = mono
        .generate_greedy(&prompt_t1, 8, |_| true)
        .expect("monolithic kv8 single");
    mono.reset().expect("reset mono");
    let (want_multi, _) = mono
        .generate_greedy(&full_t2, 8, |_| true)
        .expect("monolithic kv8 multi");

    let mut pre_opts = RunnerOptions::new(Device::Cpu)
        .prefill_chunk(4)
        .tap_layers(vec![1, 2])
        .tap_window(8);
    pre_opts.scan = Some(ScanState::Portable);
    pre_opts.cap = cap;
    let mut pre_taps = build_ar_runner(&cfg, pre_opts);
    let _ = pre_taps.prefill_logits(&prompt_t1).expect("pre_taps");

    for fmt in [SnapshotWireFormat::F32, SnapshotWireFormat::Q8] {
        let mut taps_wire = Vec::new();
        let taps_len = pre_taps
            .export_taps_preseed_wire_into(fmt, &mut taps_wire)
            .expect("taps preseed export");
        let mut main_wire = Vec::new();
        let main_len = pre_taps
            .export_session_wire_without_taps_into(fmt, &mut main_wire)
            .expect("main without taps export");

        let mut runner = build_dflash_runner_opts(&cfg, Some(16), mono_opts.clone());
        let mut src = SlicePayloadSource {
            payload: &main_wire[..main_len],
        };
        let (toks_len, past_len, got_main_len, _) = runner
            .restore_session_wire_pipelined(&taps_wire[..taps_len], &mut src)
            .unwrap_or_else(|e| panic!("restore kv8 pipelined ({fmt:?}): {e:#}"));
        assert_eq!((toks_len, past_len, got_main_len), (prompt_t1.len(), prompt_t1.len(), main_len));
        let anchor = runner.pending_anchor().expect("pending_anchor");
        let (got_single, _) = runner
            .generate_greedy_from_anchor(None, anchor, 8, |_| true)
            .expect("kv8 zero-prefill single");
        assert_eq!(got_single, want_single, "kv8 pipelined single ({fmt:?})");

        let mut src2 = SlicePayloadSource {
            payload: &main_wire[..main_len],
        };
        runner
            .restore_session_wire_pipelined(&taps_wire[..taps_len], &mut src2)
            .expect("re-restore kv8 before continue");
        let (got_multi, _) = runner
            .generate_greedy_continue(&suffix_t2, 8, |_| true)
            .expect("kv8 pipelined multi continue");
        assert_eq!(got_multi, want_multi, "kv8 pipelined multi ({fmt:?})");
    }
}

/// Wave 59B: GPU-resident `qsa_long_ctx` (`cap > indexer_budget`) prefill-only
/// export + pipelined direct wire restore into DFlash2 (`F32` and `Int8` KV)
/// matches monolithic DFlash2 on Metal.
#[test]
fn disagg_pd_pipelined_qsa_long_ctx_parity() {
    if !rlx_runtime::is_available(Device::Metal) {
        eprintln!("skipping disagg_pd_pipelined_qsa_long_ctx_parity: Metal not available");
        return;
    }
    let cfg = synth::tiny_config(8);
    let cap = 48usize;
    let prompt_t1: Vec<u32> = (0..15).map(|i| ((i * 7 + 3) % 30) as u32).collect();
    let suffix_t2: Vec<u32> = vec![9, 31, 4, 22];
    let mut full_t2 = prompt_t1.clone();
    full_t2.extend_from_slice(&suffix_t2);

    // Target-only prefill_only graph with GPU-lowered QSA long-context KV.
    let mut wm_pre = target_weights(&cfg);
    let mut pre_opts = RunnerOptions::new(Device::Metal)
        .qsa_long_ctx(true)
        .prefill_chunk(4)
        .tap_layers(vec![1, 2])
        .tap_window(8);
    pre_opts.cap = cap;
    pre_opts.prefill_only = true;
    pre_opts.scan = Some(ScanState::Portable);
    let mut pre_taps = Qwen4ExpRunner::from_source(
        cfg.clone(),
        &mut WeightMapSource(&mut wm_pre),
        pre_opts,
    )
    .expect("build prefill_only qsa_long_ctx runner")
    .with_ple_rows(Box::new(ple_table(&cfg)));
    assert!(pre_taps.supports_session_snapshot());
    let _ = pre_taps.prefill_logits(&prompt_t1).expect("pre_taps qsa");

    for kv_quant in [
        rlx_qwen4exp::attention::KvQuantMode::F32,
        rlx_qwen4exp::attention::KvQuantMode::Int8,
    ] {
        let mut mono_opts = RunnerOptions::new(Device::Metal)
            .qsa_long_ctx(true)
            .kv_quant(kv_quant);
        mono_opts.cap = cap;
        let mut mono = build_dflash_runner_opts(&cfg, Some(16), mono_opts.clone());
        let (want_single, _) = mono
            .generate_greedy(&prompt_t1, 8, |_| true)
            .expect("mono qsa single");
        mono.reset().expect("reset mono qsa");
        let (want_multi, _) = mono
            .generate_greedy(&full_t2, 8, |_| true)
            .expect("mono qsa multi");

        for fmt in [SnapshotWireFormat::F32, SnapshotWireFormat::Q8] {
            let mut taps_wire = Vec::new();
            let taps_len = pre_taps
                .export_taps_preseed_wire_into(fmt, &mut taps_wire)
                .expect("qsa taps preseed export");
            let mut main_wire = Vec::new();
            let main_len = pre_taps
                .export_session_wire_without_taps_into(fmt, &mut main_wire)
                .expect("qsa main without taps export");

            let mut runner = build_dflash_runner_opts(&cfg, Some(16), mono_opts.clone());
            let mut src = SlicePayloadSource {
                payload: &main_wire[..main_len],
            };
            let (toks_len, past_len, got_main_len, _) = runner
                .restore_session_wire_pipelined(&taps_wire[..taps_len], &mut src)
                .unwrap_or_else(|e| panic!("restore qsa ({kv_quant:?}, {fmt:?}): {e:#}"));
            assert_eq!(
                (toks_len, past_len, got_main_len),
                (prompt_t1.len(), prompt_t1.len(), main_len)
            );
            let anchor = runner.pending_anchor().expect("pending_anchor qsa");
            let (got_single, _) = runner
                .generate_greedy_from_anchor(None, anchor, 8, |_| true)
                .expect("qsa zero-prefill single");
            assert_eq!(got_single, want_single, "qsa single ({kv_quant:?}, {fmt:?})");

            let mut src2 = SlicePayloadSource {
                payload: &main_wire[..main_len],
            };
            runner
                .restore_session_wire_pipelined(&taps_wire[..taps_len], &mut src2)
                .expect("re-restore qsa before continue");
            let (got_multi, _) = runner
                .generate_greedy_continue(&suffix_t2, 8, |_| true)
                .expect("qsa multi continue");
            assert_eq!(got_multi, want_multi, "qsa multi ({kv_quant:?}, {fmt:?})");
        }
    }
}
