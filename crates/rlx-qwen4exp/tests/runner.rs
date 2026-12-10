// RLX — versatile ML compiler + runtime.
// SPDX-License-Identifier: GPL-3.0-only
//
//! The high-level runner against the hand-driven loop it replaces.
//!
//! `tests/decode_equivalence.rs` already pins that stepping the decode flow
//! reproduces a single-shot prefill. This file pins the layer above it: that
//! [`Qwen4ExpRunner`] drives that same flow the same way. The oracle is the
//! explicit loop — M-RoPE tables, n-gram rows hashed against the history,
//! `set_real_len`, `commit`, `push_token` — so a runner that threads any one of
//! those wrongly disagrees here.

use rlx_core::flow_util::compile_built;
use rlx_core::weight_map::WeightMap;
use rlx_qwen4exp::config::{PleHash, Qwen4ExpConfig};
use rlx_qwen4exp::decode::{
    DecodeNames, DecodeSession, ScanState, build_qwen4exp_decode_flow_with,
};
use rlx_qwen4exp::flow::{OutputKind, ROPE_COS_INPUT, ROPE_SIN_INPUT};
use rlx_qwen4exp::ple::{DensePleTable, ple_embed_input};
use rlx_qwen4exp::rope::{mrope_tables, text_section_pos};
use rlx_qwen4exp::runner::{Qwen4ExpRunner, RunnerOptions, scan_state_for};
use rlx_qwen4exp::synth;
use rlx_runtime::Device;

const TOKENS: [u32; 5] = [11, 2048, 7, 909, 31];

fn dev() -> Device {
    rlx_ir::env::var_result("RLX_TEST_DEVICE")
        .ok()
        .filter(|s| !s.is_empty())
        .map(|s| rlx_cli::parse_device(&s).expect("bad RLX_TEST_DEVICE"))
        .unwrap_or(Device::Cpu)
}

fn cfg() -> Qwen4ExpConfig {
    synth::tiny_config(2048)
}

fn weights(cfg: &Qwen4ExpConfig) -> WeightMap {
    let mut t = synth::synth_tensors(cfg, 13);
    // Never a graph parameter: the rows are gathered host-side.
    t.remove("per_layer_token_embd.weight");
    WeightMap::from_tensors(t)
}

fn table(cfg: &Qwen4ExpConfig) -> DensePleTable {
    let rows = PleHash::derive(cfg, 0).padded_rows as usize;
    let hd = cfg.ple_head_dim;
    DensePleTable {
        data: (0..rows * hd)
            .map(|i| ((i % 89) as f32 - 44.0) * 0.003)
            .collect(),
        rows,
        head_dim: hd,
    }
}

fn runner(cfg: &Qwen4ExpConfig, opts: RunnerOptions) -> Qwen4ExpRunner {
    let mut w = weights(cfg);
    Qwen4ExpRunner::from_source(
        cfg.clone(),
        &mut rlx_core::flow_util::WeightMapSource(&mut w),
        opts,
    )
    .expect("build runner")
    .with_ple_rows(Box::new(table(cfg)))
}

/// Logits for every position, from the loop the runner is meant to replace.
fn hand_driven(cfg: &Qwen4ExpConfig, tokens: &[u32], cap: usize) -> Vec<Vec<f32>> {
    let mut tbl = table(cfg);
    let mut w = weights(cfg);
    let (built, layout) = build_qwen4exp_decode_flow_with(
        cfg,
        &mut rlx_core::flow_util::WeightMapSource(&mut w),
        cap,
        OutputKind::Logits,
        ScanState::Portable,
    )
    .expect("build decode");
    let names = DecodeNames::new(cfg);
    let mut session = DecodeSession::new(cfg, layout, cap);
    let mut compiled = compile_built(built, dev()).expect("compile decode");

    let mut out = Vec::new();
    for (t, &tok) in tokens.iter().enumerate() {
        let emb = session
            .ple_embeddings(cfg, 0, tok, &mut tbl)
            .expect("ple rows");
        let (cos, sin) = mrope_tables(cfg, 1, Some(&[text_section_pos(t)]));
        let ids = [tok as f32];
        let ple_name = ple_embed_input(0);
        let mut inputs: Vec<(&str, &[f32])> = vec![
            ("input_ids", &ids),
            (ROPE_COS_INPUT, cos.as_slice()),
            (ROPE_SIN_INPUT, sin.as_slice()),
            (ple_name.as_str(), emb.as_slice()),
        ];
        inputs.extend(session.inputs(cfg, &names));
        let packed = compiled.run(&inputs).pop().expect("packed");
        out.push(session.commit(&packed).expect("commit").to_vec());
        session.push_token(tok);
    }
    out
}

/// The runner's prefill + decode agree with the explicit loop, token for token.
#[test]
fn the_runner_reproduces_the_hand_driven_loop() {
    let cfg = cfg();
    let probe = runner(&cfg, RunnerOptions::new(dev()));
    let want = hand_driven(&cfg, &TOKENS, probe.capacity());
    drop(probe);
    assert_eq!(want.len(), TOKENS.len());
    assert_eq!(want[0].len(), cfg.vocab_size);

    let mut run = runner(&cfg, RunnerOptions::new(dev()));
    // Prefill the first two, then step the rest — the seam the runner has to
    // get right is that decode continues the prefill's state.
    let got0 = run.prefill_logits(&TOKENS[..2]).expect("prefill");
    let mut got = vec![got0];
    for &tok in &TOKENS[2..] {
        got.push(run.decode_logits(tok).expect("decode"));
    }

    // Prefill returns only its last position, so compare that against the
    // matching entry and every decode step after it.
    // Bit-identical, not merely close: the runner compiles the same graph and
    // feeds it the same values, so any difference is a threading mistake rather
    // than arithmetic. Asserting equality is what makes a one-position M-RoPE
    // slip visible — at a 2e-3 relative tolerance it would scrape through.
    let pairs = [(1usize, 0usize), (2, 1), (3, 2), (4, 3)];
    for (w, g) in pairs {
        let (a, b) = (&want[w], &got[g]);
        let max_abs = a
            .iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(
            a, b,
            "position {w}: runner and hand-driven loop differ by {max_abs}"
        );
    }
    assert_eq!(run.position(), TOKENS.len());
}

/// `generate_greedy` returns the argmax of the logits it decoded, in order.
#[test]
fn generate_greedy_is_the_argmax_chain() {
    let cfg = cfg();
    let mut run = runner(&cfg, RunnerOptions::new(dev()));
    let mut seen: Vec<u32> = Vec::new();
    let out = run
        .generate_greedy(&TOKENS[..2], 3, |t| {
            seen.push(t);
            true
        })
        .expect("generate");
    assert_eq!(out, seen, "the callback sees exactly what is returned");
    assert_eq!(out.len(), 3);

    // Same prompt through the explicit calls must give the same chain.
    let mut run2 = runner(&cfg, RunnerOptions::new(dev()));
    let mut logits = run2.prefill_logits(&TOKENS[..2]).expect("prefill");
    for (i, &tok) in out.iter().enumerate() {
        let want = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i as u32)
            .unwrap();
        assert_eq!(tok, want, "token {i}");
        if i + 1 < out.len() {
            logits = run2.decode_logits(tok).expect("decode");
        }
    }
}

/// Past the QSA budget the runner refuses, with the reason.
#[test]
fn the_runner_refuses_to_outrun_its_capacity() {
    let cfg = cfg();
    let mut opts = RunnerOptions::new(dev());
    opts.cap = 3;
    let mut run = runner(&cfg, opts);
    let err = run
        .prefill_logits(&TOKENS)
        .expect_err("5 tokens must not fit a capacity of 3");
    let msg = format!("{err:#}");
    assert!(
        msg.contains("capacity") && msg.contains("indexer"),
        "unhelpful refusal: {msg}"
    );
    assert_eq!(run.capacity(), 3);
}

/// A config with a PLE module cannot run without the row source, and says so.
#[test]
fn a_ple_model_without_its_table_is_refused() {
    let cfg = cfg();
    let mut w = weights(&cfg);
    let mut run = Qwen4ExpRunner::from_source(
        cfg.clone(),
        &mut rlx_core::flow_util::WeightMapSource(&mut w),
        RunnerOptions::new(dev()),
    )
    .expect("build runner");
    let err = run.prefill_logits(&TOKENS[..1]).expect_err("no row source");
    assert!(
        format!("{err:#}").contains("with_ple_rows"),
        "the refusal should name the fix: {err:#}"
    );
}

/// `reset` re-runs a sequence from scratch on both portable and in-place
/// runners (zeroing on-device GDN scan state via `set_param`).
#[test]
fn reset_restarts_a_portable_runner_and_an_in_place_one() {
    let cfg = cfg();
    let mut portable_opts = RunnerOptions::new(dev());
    portable_opts.scan = Some(ScanState::Portable);
    let mut run = runner(&cfg, portable_opts);
    let first = run.prefill_logits(&TOKENS[..2]).expect("prefill");
    let first_dec = run.decode_logits(TOKENS[2]).expect("decode");
    run.reset().expect("portable reset");
    assert_eq!(run.position(), 0);
    let again = run.prefill_logits(&TOKENS[..2]).expect("re-prefill");
    let again_dec = run.decode_logits(TOKENS[2]).expect("re-decode");
    assert_eq!(
        first, again,
        "a reset portable runner must replay identically"
    );
    assert_eq!(first_dec, again_dec);

    let mut single = runner(&cfg, RunnerOptions::new(dev()).single_sequence());
    let s_first = single
        .prefill_logits(&TOKENS[..2])
        .expect("in-place prefill");
    let s_first_dec = single.decode_logits(TOKENS[2]).expect("in-place decode");
    single.reset().expect("in-place reset");
    assert_eq!(single.position(), 0);
    let s_again = single
        .prefill_logits(&TOKENS[..2])
        .expect("in-place re-prefill");
    let s_again_dec = single.decode_logits(TOKENS[2]).expect("in-place re-decode");
    assert_eq!(
        s_first, s_again,
        "a reset in-place runner must replay prefill identically"
    );
    assert_eq!(
        s_first_dec, s_again_dec,
        "a reset in-place runner must replay decode identically"
    );
}

/// The scan-state policy is the one the backends actually support.
#[test]
fn the_scan_state_policy_matches_the_backends() {
    for d in [
        Device::Cpu,
        Device::Metal,
        Device::Gpu,
        Device::Cuda,
        Device::Rocm,
    ] {
        assert_eq!(scan_state_for(d), ScanState::InPlace, "{d:?}");
    }
    // MLX, CoreML, and Vulkan keep portable I/O scan state.
    for d in [Device::Mlx, Device::Ane, Device::Vulkan] {
        assert_eq!(scan_state_for(d), ScanState::Portable, "{d:?}");
    }
}

/// Chunked prefill (Portable) hands off its GDN scan state cleanly into an
/// `InPlace` decode runner via `set_param`.
#[test]
fn a_chunked_prefill_with_in_place_decode_continues_into_decode() {
    let cfg = cfg();
    let chunk = 4;
    let cap = 16;

    let mut opts_c = RunnerOptions::new(dev())
        .prefill_chunk(chunk)
        .single_sequence();
    opts_c.cap = cap;
    let mut wd = weights(&cfg);
    let mut wp = weights(&cfg);
    let mut chunked = Qwen4ExpRunner::from_sources(
        cfg.clone(),
        &mut rlx_core::flow_util::WeightMapSource(&mut wd),
        &mut rlx_core::flow_util::WeightMapSource(&mut wp),
        opts_c,
    )
    .expect("build chunked in-place runner")
    .with_ple_rows(Box::new(table(&cfg)));

    let mut opts_1 = RunnerOptions::new(dev()).single_sequence();
    opts_1.cap = cap;
    let mut single = runner(&cfg, opts_1);

    let a = chunked.prefill_logits(&TOKENS).expect("chunked prefill");
    let b = single.prefill_logits(&TOKENS).expect("single prefill");
    close(&a, &b, "in-place chunked prefill");
    assert_eq!(chunked.position(), TOKENS.len());

    for (i, tok) in [4u32, 77u32].into_iter().enumerate() {
        let a = chunked.decode_logits(tok).expect("chunked decode");
        let b = single.decode_logits(tok).expect("single decode");
        close(&a, &b, &format!("in-place decode step {i}"));
    }
}

/// A chunked prefill then a one-token decode, against the same runner driven
/// one token throughout.
///
/// This is the seam `DecodeSession::set_chunk` exists for: the two graphs pack
/// their output differently, but the recurrent state they thread does not, so
/// the decode after a chunked prefill has to continue it exactly. Getting the
/// switch wrong shows up here and nowhere else — the within-prefill logits
/// would still agree.
#[test]
fn a_chunked_prefill_continues_into_decode() {
    let cfg = cfg();
    let chunk = 3;
    let cap = 16;

    let mut opts_c = RunnerOptions::new(dev()).prefill_chunk(chunk);
    opts_c.cap = cap;
    let mut wd = weights(&cfg);
    let mut wp = weights(&cfg);
    let mut chunked = Qwen4ExpRunner::from_sources(
        cfg.clone(),
        &mut rlx_core::flow_util::WeightMapSource(&mut wd),
        &mut rlx_core::flow_util::WeightMapSource(&mut wp),
        opts_c,
    )
    .expect("build chunked runner")
    .with_ple_rows(Box::new(table(&cfg)));

    let mut opts_1 = RunnerOptions::new(dev());
    opts_1.cap = cap;
    let mut single = runner(&cfg, opts_1);

    // Five tokens: one full chunk of three, then a short chunk of two.
    let a = chunked.prefill_logits(&TOKENS).expect("chunked prefill");
    let b = single.prefill_logits(&TOKENS).expect("single prefill");
    close(&a, &b, "prefill");
    assert_eq!(chunked.position(), TOKENS.len());

    // And the state carried: two decode steps on each.
    for (i, tok) in [4u32, 77u32].into_iter().enumerate() {
        let a = chunked.decode_logits(tok).expect("chunked decode");
        let b = single.decode_logits(tok).expect("single decode");
        close(&a, &b, &format!("decode step {i}"));
    }
}

/// `from_sources` is for the chunked case only, and says so.
#[test]
fn from_sources_rejects_an_unchunked_request() {
    let cfg = cfg();
    let mut w1 = weights(&cfg);
    let mut w2 = weights(&cfg);
    let err = Qwen4ExpRunner::from_sources(
        cfg.clone(),
        &mut rlx_core::flow_util::WeightMapSource(&mut w1),
        &mut rlx_core::flow_util::WeightMapSource(&mut w2),
        RunnerOptions::new(dev()),
    )
    .err()
    .expect("prefill_chunk of 1 must be rejected");
    assert!(format!("{err:#}").contains("from_source"), "{err:#}");
}

/// A capacity that cannot hold one prefill chunk is refused at build time.
#[test]
fn a_capacity_that_cannot_hold_a_chunk_is_refused() {
    let cfg = cfg();
    let mut opts = RunnerOptions::new(dev()).prefill_chunk(8);
    opts.cap = cfg.indexer_budget;
    let mut w1 = weights(&cfg);
    let mut w2 = weights(&cfg);
    let err = Qwen4ExpRunner::from_sources(
        cfg.clone(),
        &mut rlx_core::flow_util::WeightMapSource(&mut w1),
        &mut rlx_core::flow_util::WeightMapSource(&mut w2),
        opts,
    )
    .err()
    .expect("cap + chunk past the budget must be rejected");
    let msg = format!("{err:#}");
    assert!(
        msg.contains("indexer_budget") && msg.contains("step chunk"),
        "{msg}"
    );
}

/// Two logit rows agree, at a tolerance picked from both sides of the gap.
///
/// A chunk-3 and a chunk-1 graph differ only in reduction order, which measures
/// 4.9e-8 relative here. Losing the session's live-position row across the
/// chunk switch — the mistake this test exists to catch — measures 5.2e-4. The
/// 2e-3 the sibling prefill test uses would let that through, so this sits at
/// 1e-5: 200x the legitimate noise, 50x under the defect.
fn close(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: width");
    let max_abs = a
        .iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    let scale = a.iter().map(|v| v.abs()).fold(1e-3f32, f32::max);
    assert!(
        max_abs / scale < 1e-5,
        "{what}: chunked and single-token runners differ by {max_abs} \
         ({:.3e} relative to a {scale} scale)",
        max_abs / scale
    );
}

#[test]
fn runner_tracks_ple_bytes_transferred() {
    let cfg = cfg();
    let mut opts = RunnerOptions::new(dev());
    opts.cap = 16;
    let mut run = runner(&cfg, opts);
    assert_eq!(run.ple_bytes_transferred(), 0);
    let _ = run.prefill_logits(&TOKENS[..2]).expect("prefill");
    let _ = run.decode_logits(7).expect("decode");
    let expected = (3 * cfg.ple_embed_dim() * std::mem::size_of::<f32>()) as u64;
    assert_eq!(run.ple_bytes_transferred(), expected);
    assert_eq!(run.ple_telemetry().bytes_transferred, expected);
}

#[test]
fn export_restore_session_is_bit_exact_across_turn_switch() {
    let cfg = cfg();
    let mut opts = RunnerOptions::new(dev());
    opts.cap = 32;
    opts.scan = Some(ScanState::Portable);

    let conv_a_turn1 = [11u32, 2048, 7];
    let conv_a_gen1 = [909u32, 31];
    let conv_a_turn2_suffix = [5u32, 42, 17];
    let conv_a_gen2 = [88u32, 19];

    // ── Unbroken single-session oracle ──
    let mut oracle = runner(&cfg, opts.clone());
    let _ = oracle
        .prefill_logits(&conv_a_turn1)
        .expect("oracle prefill");
    for &t in &conv_a_gen1 {
        let _ = oracle.decode_logits(t).expect("oracle gen1");
    }
    let oracle_t2_logits = oracle
        .prefill_logits(&conv_a_turn2_suffix)
        .expect("oracle turn2 suffix");
    let mut oracle_gen2_logits = Vec::new();
    for &t in &conv_a_gen2 {
        oracle_gen2_logits.push(oracle.decode_logits(t).expect("oracle gen2"));
    }

    // ── Export Conv A -> switch to Conv B -> restore Conv A -> continue ──
    let mut run = runner(&cfg, opts);
    assert!(
        run.export_session().is_none(),
        "empty runner has nothing to export"
    );
    let _ = run.prefill_logits(&conv_a_turn1).expect("turn1 prefill");
    for &t in &conv_a_gen1 {
        let _ = run.decode_logits(t).expect("turn1 gen");
    }
    let snap_a = run.export_session().expect("portable export");
    assert_eq!(snap_a.tokens, vec![11, 2048, 7, 909, 31]);
    assert_eq!(snap_a.kv.past_len, 5);

    // Displace with a completely different conversation Conv B.
    run.reset().expect("reset for conv B");
    let _ = run.prefill_logits(&[100, 200, 300, 400]).expect("conv B");
    let _ = run.decode_logits(500).expect("conv B decode");

    // Restore Conv A and prefill Turn 2 suffix via prefill_logits_reusing.
    let mut full_turn2 = conv_a_turn1.to_vec();
    full_turn2.extend_from_slice(&conv_a_gen1);
    full_turn2.extend_from_slice(&conv_a_turn2_suffix);
    let got_t2_logits = run
        .prefill_logits_reusing(&full_turn2, &snap_a, snap_a.tokens.len())
        .expect("reuse conv A");
    assert_eq!(
        got_t2_logits, oracle_t2_logits,
        "Turn 2 suffix logits after restore must match unbroken session bit-for-bit"
    );
    for (i, &t) in conv_a_gen2.iter().enumerate() {
        let got = run.decode_logits(t).expect("turn2 decode");
        assert_eq!(
            got, oracle_gen2_logits[i],
            "Turn 2 decode step {i} after restore must match unbroken session bit-for-bit"
        );
    }
    assert_eq!(run.position(), full_turn2.len() + conv_a_gen2.len());

    // Live continuation without export/restore must also be bit-exact.
    let mut full_turn3 = full_turn2.clone();
    full_turn3.extend_from_slice(&conv_a_gen2);
    full_turn3.extend_from_slice(&[73, 74]);
    let live_logits = run
        .continue_from_live(&full_turn3, full_turn2.len() + conv_a_gen2.len())
        .expect("continue_from_live")
        .expect("live prefix matches");
    let oracle_t3_logits = oracle.prefill_logits(&[73, 74]).expect("oracle t3");
    assert_eq!(
        live_logits, oracle_t3_logits,
        "live continuation must match unbroken session bit-for-bit"
    );
}

#[test]
fn export_restore_works_with_chunked_prefill_runner() {
    let cfg = cfg();
    let mut opts = RunnerOptions::new(dev()).prefill_chunk(3);
    opts.cap = 32;
    opts.scan = Some(ScanState::Portable);

    let mut wd = weights(&cfg);
    let mut wp = weights(&cfg);
    let mut run = Qwen4ExpRunner::from_sources(
        cfg.clone(),
        &mut rlx_core::flow_util::WeightMapSource(&mut wd),
        &mut rlx_core::flow_util::WeightMapSource(&mut wp),
        opts.clone(),
    )
    .expect("chunked portable runner")
    .with_ple_rows(Box::new(table(&cfg)));

    let mut oracle_opts = opts;
    oracle_opts.prefill_chunk = 1;
    let mut oracle = runner(&cfg, oracle_opts);
    let prefix = [11u32, 2048, 7, 909];
    let suffix = [31u32, 5, 42, 17];
    let mut full = prefix.to_vec();
    full.extend_from_slice(&suffix);

    let oracle_logits = oracle.prefill_logits(&full).expect("oracle chunked");
    let _ = run.prefill_logits(&prefix).expect("prefix chunked");
    let snap = run.export_session().expect("export chunked");
    run.reset().expect("reset");
    let _ = run.prefill_logits(&[9, 8, 7]).expect("noise");
    let got_logits = run
        .prefill_logits_reusing(&full, &snap, prefix.len())
        .expect("reuse chunked");
    close(&got_logits, &oracle_logits, "chunked prefill reuse");
}
