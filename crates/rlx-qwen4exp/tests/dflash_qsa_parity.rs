// RLX — versatile ML compiler + runtime.
// SPDX-License-Identifier: GPL-3.0-only
//
//! Deterministic CPU parity tests for Option 3:
//! 1. `Qwen4ExpRunner` long-context QSA (`cap > indexer_budget`) + `KvQuantMode::Int8`
//!    with chunked prefill and multi-request `reset()`.
//! 2. Chunked prefill (`prompt < chunk` and `prompt > chunk`) + multi-token
//!    speculative verify (`real_len <= chunk`, `snapshot`/`rollback` partial
//!    acceptance) + `reset()` token-for-token parity against `m = 1` AR.

use rlx_core::flow_util::{WeightMapSource, compile_built};
use rlx_core::weight_map::WeightMap;
use rlx_qwen4exp::attention::KvQuantMode;
use rlx_qwen4exp::decode::{
    DecodeNames, DecodeSession, DecodeStepOpts, ScanState, build_qwen4exp_step_flow_opts,
};
use rlx_qwen4exp::rope::{mrope_tables, text_section_pos};
use rlx_qwen4exp::runner::{Qwen4ExpRunner, RunnerOptions};
use rlx_qwen4exp::{
    DensePleTable, OutputKind, PleHash, PleRowSource, Qwen4ExpConfig, ROPE_COS_INPUT,
    ROPE_SIN_INPUT, ngram_embeddings, ple_embed_input, synth,
};
use rlx_runtime::{Device, search::argmax_u32};

fn table(cfg: &Qwen4ExpConfig) -> DensePleTable {
    let rows = PleHash::derive(cfg, 0).padded_rows as usize;
    let hd = cfg.ple_head_dim;
    DensePleTable {
        data: (0..rows * hd)
            .map(|i| ((i % 97) as f32 - 48.0) * 0.004)
            .collect(),
        rows,
        head_dim: hd,
    }
}

fn weights(cfg: &Qwen4ExpConfig) -> WeightMap {
    let mut t = synth::synth_tensors(cfg, 19);
    t.remove("per_layer_token_embd.weight");
    WeightMap::from_tensors(t)
}

fn run_ar_sequence(
    cfg: &Qwen4ExpConfig,
    prompt: &[u32],
    n_new: usize,
    qsa_long_ctx: bool,
    kv_quant: KvQuantMode,
    cap: usize,
) -> Vec<u32> {
    let mut opts = RunnerOptions::new(Device::Cpu)
        .qsa_long_ctx(qsa_long_ctx)
        .kv_quant(kv_quant);
    opts.cap = cap;
    opts.scan = Some(ScanState::Portable);
    let mut wm = weights(cfg);
    let mut runner = Qwen4ExpRunner::from_source(cfg.clone(), &mut WeightMapSource(&mut wm), opts)
        .expect("build AR runner")
        .with_ple_rows(Box::new(table(cfg)));
    runner
        .generate_greedy(prompt, n_new, |_| true)
        .expect("AR generate_greedy")
}

#[test]
fn qwen4exp_ar_longctx_int8_multiturn_reset_matches_fresh_runner() {
    let cfg = synth::tiny_config(8);
    let cap = 48usize;
    let prompt_1: Vec<u32> = (0..15).map(|i| ((i * 7 + 3) % 30) as u32).collect();
    let prompt_2: Vec<u32> = (0..19).map(|i| ((i * 5 + 11) % 30) as u32).collect();
    let n_new = 12usize;

    let mut opts = RunnerOptions::new(Device::Cpu)
        .prefill_chunk(7)
        .qsa_long_ctx(true)
        .kv_quant(KvQuantMode::Int8);
    opts.cap = cap;
    opts.scan = Some(ScanState::Portable);

    let mut wd = weights(&cfg);
    let mut wp = weights(&cfg);
    let mut runner = Qwen4ExpRunner::from_sources(
        cfg.clone(),
        &mut WeightMapSource(&mut wd),
        &mut WeightMapSource(&mut wp),
        opts,
    )
    .expect("build longctx int8 runner")
    .with_ple_rows(Box::new(table(&cfg)));

    let gen_1 = runner
        .generate_greedy(&prompt_1, n_new, |_| true)
        .expect("turn 1 generation past indexer_budget");
    assert_eq!(gen_1.len(), n_new);
    assert_eq!(runner.position(), prompt_1.len() + n_new);
    assert!(runner.position() > cfg.indexer_budget);

    runner.reset().expect("reset longctx int8 runner");
    assert_eq!(runner.position(), 0);

    let gen_2_after_reset = runner
        .generate_greedy(&prompt_2, n_new, |_| true)
        .expect("turn 2 after reset past indexer_budget");
    let gen_2_fresh = run_ar_sequence(&cfg, &prompt_2, n_new, true, KvQuantMode::Int8, cap);
    assert_eq!(
        gen_2_after_reset, gen_2_fresh,
        "Request 2 after reset must match fresh AR token-for-token past indexer_budget"
    );
}

fn drive_chunk_verify_session(
    cfg: &Qwen4ExpConfig,
    cap: usize,
    qsa_long_ctx: bool,
    kv_quant: KvQuantMode,
    prompts: &[Vec<u32>],
    n_new: usize,
) -> Vec<Vec<u32>> {
    let names = DecodeNames::new(cfg);
    let hash = PleHash::derive(cfg, 0);
    let mut tbl = table(cfg);
    let vocab = cfg.vocab_size;

    let pre_opts = DecodeStepOpts {
        last_row_logits: true,
        qsa_long_ctx,
        kv_quant,
        ..Default::default()
    };
    let ver_opts = DecodeStepOpts {
        qsa_long_ctx,
        kv_quant,
        ..Default::default()
    };

    let mut w_pre = weights(cfg);
    let (pre_built, pre_layout) = build_qwen4exp_step_flow_opts(
        cfg,
        &mut WeightMapSource(&mut w_pre),
        cap,
        7,
        OutputKind::Logits,
        ScanState::Portable,
        pre_opts,
    )
    .expect("build prefill chunk=7");
    let mut pre_compiled = compile_built(pre_built, Device::Cpu).expect("compile prefill");

    let mut w_ver = weights(cfg);
    let (ver_built, ver_layout) = build_qwen4exp_step_flow_opts(
        cfg,
        &mut WeightMapSource(&mut w_ver),
        cap,
        4,
        OutputKind::Logits,
        ScanState::Portable,
        ver_opts,
    )
    .expect("build verify chunk=4");
    let mut ver_compiled = compile_built(ver_built, Device::Cpu).expect("compile verify");

    let mut outputs = Vec::with_capacity(prompts.len());
    for (req_idx, prompt) in prompts.iter().enumerate() {
        let mut session = DecodeSession::with_chunk(cfg, pre_layout.clone(), cap, 7);
        let mut last_logits = Vec::new();
        let mut at = 0usize;
        while at < prompt.len() {
            let real = (prompt.len() - at).min(7);
            let mut toks = vec![cfg.ple_eos_token_id; 7];
            toks[..real].copy_from_slice(&prompt[at..at + real]);
            let ids: Vec<f32> = toks.iter().map(|&t| t as f32).collect();
            let pos = session.position();
            let positions: Vec<[usize; 4]> = (0..7).map(|i| text_section_pos(pos + i)).collect();
            let (cos, sin) = mrope_tables(cfg, 7, Some(&positions));
            let history = session.ngram_history().to_vec();
            let emb = ngram_embeddings(&hash, &toks, &history, cfg.ple_head_dim, |r| tbl.row(r))
                .expect("ple");
            let ple_name = ple_embed_input(0);
            session.set_real_len(real).expect("set_real_len prefill");
            let last_row = [(real - 1) as f32];
            last_logits = session
                .run_step(
                    cfg,
                    &names,
                    &mut pre_compiled,
                    &[
                        ("input_ids", ids.as_slice()),
                        (ROPE_COS_INPUT, cos.as_slice()),
                        (ROPE_SIN_INPUT, sin.as_slice()),
                        (rlx_qwen4exp::decode::LAST_ROW_INPUT, last_row.as_slice()),
                        (ple_name.as_str(), emb.as_slice()),
                    ],
                )
                .expect("run prefill step");
            for &t in &toks[..real] {
                session.push_token(t);
            }
            at += real;
        }

        let mut generated = Vec::with_capacity(n_new);
        let mut anchor = argmax_u32(&last_logits);
        generated.push(anchor);

        session
            .set_chunk(ver_layout.clone(), 4)
            .expect("switch to verify");
        let mut round = 0usize;
        while generated.len() < n_new {
            let rem = n_new - generated.len();
            // Exercise variable draft lengths (0, 1, 2, 3) plus wrong tail drafts
            // that force rollback to partial acceptance prefixes.
            let draft_len = (round + req_idx) % 4;
            let draft_len = draft_len.min(rem.saturating_sub(1));
            let mut batch = Vec::with_capacity(1 + draft_len);
            batch.push(anchor);
            for j in 0..draft_len {
                batch.push(((anchor as usize + j + 1) % vocab) as u32);
            }
            let real = batch.len();
            let snap = session.snapshot().expect("snapshot before verify");
            let mut run_verify = |sess: &mut DecodeSession, toks_in: &[u32]| -> Vec<f32> {
                let r = toks_in.len();
                let mut toks = vec![cfg.ple_eos_token_id; 4];
                toks[..r].copy_from_slice(toks_in);
                let ids: Vec<f32> = toks.iter().map(|&t| t as f32).collect();
                let pos = sess.position();
                let positions: Vec<[usize; 4]> =
                    (0..4).map(|i| text_section_pos(pos + i)).collect();
                let (cos, sin) = mrope_tables(cfg, 4, Some(&positions));
                let history = sess.ngram_history().to_vec();
                let emb =
                    ngram_embeddings(&hash, &toks, &history, cfg.ple_head_dim, |k| tbl.row(k))
                        .expect("ple verify");
                let ple_name = ple_embed_input(0);
                sess.set_real_len(r).expect("set_real_len verify");
                let out = sess
                    .run_step(
                        cfg,
                        &names,
                        &mut ver_compiled,
                        &[
                            ("input_ids", ids.as_slice()),
                            (ROPE_COS_INPUT, cos.as_slice()),
                            (ROPE_SIN_INPUT, sin.as_slice()),
                            (ple_name.as_str(), emb.as_slice()),
                        ],
                    )
                    .expect("run verify step");
                for &t in toks_in {
                    sess.push_token(t);
                }
                out
            };

            let ver_logits = run_verify(&mut session, &batch);
            let mut accepted = 0usize;
            for (slot, &d_tok) in batch[1..].iter().enumerate() {
                let t_tok = argmax_u32(&ver_logits[slot * vocab..(slot + 1) * vocab]);
                if t_tok == d_tok {
                    accepted += 1;
                } else {
                    break;
                }
            }
            let bonus = argmax_u32(&ver_logits[accepted * vocab..(accepted + 1) * vocab]);
            let mut committed = batch[1..1 + accepted].to_vec();
            committed.push(bonus);

            // Roll back speculative verify pass and replay only accepted tokens + anchor
            // if any draft was rejected, mirroring verify+commit rollback semantics.
            if accepted < real - 1 {
                session.rollback(&snap);
                let accept_batch = &batch[..1 + accepted];
                let _ = run_verify(&mut session, accept_batch);
            }

            anchor = bonus;
            for tok in committed {
                generated.push(tok);
                if generated.len() >= n_new {
                    break;
                }
            }
            round += 1;
        }
        outputs.push(generated);
    }
    outputs
}

#[test]
fn chunked_prefill_verify_rollback_and_reset_match_ar_greedy_dense_and_longctx() {
    let prompts = vec![
        vec![3u32, 11, 7, 19, 2], // shorter than prefill_chunk=7
        (0..15).map(|i| ((i * 7 + 3) % 30) as u32).collect(), // longer than prefill_chunk=7
    ];
    let n_new = 10usize;

    // Case 1: dense budget (`rlx-qwen4-47` shape: cap <= indexer_budget, F32 KV)
    let dense_cfg = synth::tiny_config(2048);
    let dense_got =
        drive_chunk_verify_session(&dense_cfg, 48, false, KvQuantMode::F32, &prompts, n_new);
    for (idx, prompt) in prompts.iter().enumerate() {
        let want = run_ar_sequence(&dense_cfg, prompt, n_new, false, KvQuantMode::F32, 48);
        assert_eq!(
            dense_got[idx], want,
            "dense chunked prefill + verify + rollback diverged from AR on request {idx}"
        );
    }

    // Case 2: sparse long-context QSA + Int8 KV (RBench >=16k-32k shape)
    let long_cfg = synth::tiny_config(8);
    let long_got =
        drive_chunk_verify_session(&long_cfg, 48, true, KvQuantMode::Int8, &prompts, n_new);
    for (idx, prompt) in prompts.iter().enumerate() {
        let want = run_ar_sequence(&long_cfg, prompt, n_new, true, KvQuantMode::Int8, 48);
        assert_eq!(
            long_got[idx], want,
            "longctx+int8 chunked prefill + verify + rollback diverged from AR on request {idx}"
        );
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn qwen4exp_metal_ar_longctx_f32_and_int8_match_cpu() {
    if !rlx_runtime::is_available(Device::Metal) {
        eprintln!("skip: Metal unavailable");
        return;
    }
    let cfg = synth::tiny_config(8);
    let cap = 48usize;
    let prompt_1: Vec<u32> = (0..15).map(|i| ((i * 7 + 3) % 30) as u32).collect();
    let prompt_2: Vec<u32> = (0..19).map(|i| ((i * 5 + 11) % 30) as u32).collect();
    let n_new = 12usize;

    for kv_quant in [KvQuantMode::F32, KvQuantMode::Int8] {
        let mut opts = RunnerOptions::new(Device::Metal)
            .prefill_chunk(7)
            .qsa_long_ctx(true)
            .kv_quant(kv_quant);
        opts.cap = cap;
        opts.scan = Some(ScanState::Portable);

        let mut wd = weights(&cfg);
        let mut wp = weights(&cfg);
        let mut runner = Qwen4ExpRunner::from_sources(
            cfg.clone(),
            &mut WeightMapSource(&mut wd),
            &mut WeightMapSource(&mut wp),
            opts,
        )
        .expect("build Metal longctx runner")
        .with_ple_rows(Box::new(table(&cfg)));

        let gen_1 = runner
            .generate_greedy(&prompt_1, n_new, |_| true)
            .expect("Metal turn 1 generation");
        let cpu_1 = run_ar_sequence(&cfg, &prompt_1, n_new, true, kv_quant, cap);
        assert_eq!(
            gen_1, cpu_1,
            "Metal AR turn 1 diverged from CPU ({kv_quant:?})"
        );

        runner.reset().expect("reset Metal runner");
        let gen_2 = runner
            .generate_greedy(&prompt_2, n_new, |_| true)
            .expect("Metal turn 2 after reset");
        let cpu_2 = run_ar_sequence(&cfg, &prompt_2, n_new, true, kv_quant, cap);
        assert_eq!(
            gen_2, cpu_2,
            "Metal AR turn 2 after reset diverged from CPU ({kv_quant:?})"
        );
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn qwen4exp_metal_verify_resident_longctx_f32_and_int8_match_cpu() {
    use rlx_qwen4exp::decode::{
        GDN_CONV_RING_SLOTS, GDN_RING_CTRL_INPUT, GDN_SCAN_RING_SLOTS,
        build_qwen4exp_step_flow_with_gpu_ops, commit_qsa_kv_gpu_step,
    };

    if !rlx_runtime::is_available(Device::Metal) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let cfg = synth::tiny_config(8);
    let cap = 48usize;
    let prompts = vec![
        vec![3u32, 11, 7, 19, 2],
        (0..15).map(|i| ((i * 7 + 3) % 30) as u32).collect(),
    ];
    let n_new = 10usize;
    let names = DecodeNames::new(&cfg);
    let hash = PleHash::derive(&cfg, 0);
    let mut tbl = table(&cfg);
    let vocab = cfg.vocab_size;

    for kv_quant in [KvQuantMode::F32, KvQuantMode::Int8] {
        let pre_opts = DecodeStepOpts {
            last_row_logits: true,
            qsa_long_ctx: true,
            kv_quant,
            ..Default::default()
        };
        let ver_opts = DecodeStepOpts {
            resident_kv: true,
            resident_conv: true,
            verify_resident: true,
            lazy_gdn_ring: true,
            qsa_long_ctx: true,
            kv_quant,
            ..Default::default()
        };

        let mut w_pre = weights(&cfg);
        let (pre_built, pre_layout) = build_qwen4exp_step_flow_with_gpu_ops(
            &cfg,
            &mut WeightMapSource(&mut w_pre),
            cap,
            7,
            OutputKind::Logits,
            ScanState::Portable,
            pre_opts,
            false,
            false,
            true,
        )
        .expect("build prefill chunk=7");
        assert!(pre_layout.gpu_lowered_qsa_kv);
        let mut pre_compiled = compile_built(pre_built, Device::Metal).expect("compile prefill");

        let mut w_ver = weights(&cfg);
        let (ver_built, ver_layout) = build_qwen4exp_step_flow_with_gpu_ops(
            &cfg,
            &mut WeightMapSource(&mut w_ver),
            cap,
            4,
            OutputKind::Logits,
            ScanState::Portable,
            ver_opts,
            false,
            false,
            true,
        )
        .expect("build verify chunk=4");
        assert!(ver_layout.gpu_lowered_qsa_kv);
        assert!(ver_layout.verify_resident);
        let mut ver_compiled = compile_built(ver_built, Device::Metal).expect("compile verify");

        let gdn_conv_dim = cfg.gdn_conv_dim();
        let ple_conv_dim = cfg.hc_dim();
        let gdn_ring_stride = 2 * cfg.n_v_heads() * cfg.ssm_state_size + cfg.n_v_heads();

        for (req_idx, prompt) in prompts.iter().enumerate() {
            let mut session = DecodeSession::with_chunk(&cfg, pre_layout.clone(), cap, 7);
            for hn in (0..names.attn.len()).flat_map(|ai| {
                let mut v = if kv_quant == KvQuantMode::Int8 {
                    vec![
                        names.attn_q[ai][0].as_str(),
                        names.attn_q[ai][1].as_str(),
                        names.attn_scale[ai][0].as_str(),
                        names.attn_scale[ai][1].as_str(),
                    ]
                } else {
                    vec![names.attn[ai][0].as_str(), names.attn[ai][1].as_str()]
                };
                v.push(names.idx_pooled[ai].as_str());
                v.push(names.idx_tail[ai].as_str());
                v
            }) {
                assert!(pre_compiled.prepare_resident_gpu_handle(hn), "prep pre {hn}");
                assert!(ver_compiled.prepare_resident_gpu_handle(hn), "prep ver {hn}");
            }

            let mut last_logits = Vec::new();
            let mut at = 0usize;
            while at < prompt.len() {
                let real = (prompt.len() - at).min(7);
                let mut toks = vec![cfg.ple_eos_token_id; 7];
                toks[..real].copy_from_slice(&prompt[at..at + real]);
                let ids: Vec<f32> = toks.iter().map(|&t| t as f32).collect();
                let pos = session.position();
                let positions: Vec<[usize; 4]> =
                    (0..7).map(|i| text_section_pos(pos + i)).collect();
                let (cos, sin) = mrope_tables(&cfg, 7, Some(&positions));
                let history = session.ngram_history().to_vec();
                let emb = ngram_embeddings(&hash, &toks, &history, cfg.ple_head_dim, |r| {
                    tbl.row(r)
                })
                .expect("ple");
                let ple_name = ple_embed_input(0);
                session.set_real_len(real).expect("set_real_len prefill");
                session.prepare_qsa_gpu_ctrl(&cfg).expect("qsa ctrl prefill");
                let last_row = [(real - 1) as f32];
                let mut inputs: Vec<(&str, &[f32])> = vec![
                    ("input_ids", ids.as_slice()),
                    (ROPE_COS_INPUT, cos.as_slice()),
                    (ROPE_SIN_INPUT, sin.as_slice()),
                    (rlx_qwen4exp::decode::LAST_ROW_INPUT, last_row.as_slice()),
                    (ple_name.as_str(), emb.as_slice()),
                ];
                inputs.extend(session.inputs_for_resident(&cfg, &names, false, true));
                let outs = pre_compiled.run_read_outputs(&inputs, Some(&[0]));
                last_logits = session.commit(&outs[0]).expect("commit prefill").to_vec();
                commit_qsa_kv_gpu_step(
                    &mut pre_compiled,
                    &pre_layout,
                    &names,
                    &cfg,
                    pos,
                    real,
                    7,
                )
                .expect("gpu qsa kv prefill commit");
                for &t in &toks[..real] {
                    session.push_token(t);
                }
                at += real;
            }

            // Copy KV + QSA handles prefill -> verify_resident (same path as dflash.rs)
            let mut copy_names: Vec<&str> = Vec::new();
            for ai in 0..names.attn.len() {
                if kv_quant == KvQuantMode::Int8 {
                    copy_names.extend_from_slice(&[
                        names.attn_q[ai][0].as_str(),
                        names.attn_q[ai][1].as_str(),
                        names.attn_scale[ai][0].as_str(),
                        names.attn_scale[ai][1].as_str(),
                    ]);
                } else {
                    copy_names.extend_from_slice(&[
                        names.attn[ai][0].as_str(),
                        names.attn[ai][1].as_str(),
                    ]);
                }
                copy_names.push(names.idx_pooled[ai].as_str());
                copy_names.push(names.idx_tail[ai].as_str());
            }
            assert!(ver_compiled.copy_gpu_handles_from(&pre_compiled, &copy_names));
            for gi in 0..names.gdn.len() {
                let mut conv_ring = vec![0.0f32; GDN_CONV_RING_SLOTS * gdn_conv_dim];
                let hist = session.gdn_conv(gi);
                conv_ring[..hist.len()].copy_from_slice(hist);
                let gdn_ring = vec![0.0f32; GDN_SCAN_RING_SLOTS * gdn_ring_stride];
                assert!(ver_compiled.bind_gpu_handle(&names.gdn[gi][0], &conv_ring));
                assert!(ver_compiled.bind_gpu_handle(&names.gdn[gi][1], session.gdn_scan(gi)));
                assert!(ver_compiled.bind_gpu_handle(&names.gdn_ring[gi], &gdn_ring));
            }
            for pi in 0..names.ple.len() {
                assert!(ver_compiled.bind_gpu_handle(&names.ple[pi], session.ple_conv(pi)));
            }

            let gdn_base = 0usize;
            let mut gdn_unflushed = 0usize;
            let mut gdn_conv_write = 0usize;
            session.set_chunk(ver_layout.clone(), 4).expect("switch to verify");
            let mut generated = Vec::with_capacity(n_new);
            let mut anchor = argmax_u32(&last_logits);
            generated.push(anchor);
            let mut round = 0usize;
            while generated.len() < n_new {
                let rem = n_new - generated.len();
                let draft_len = ((round + req_idx) % 4).min(rem.saturating_sub(1));
                let mut batch = Vec::with_capacity(1 + draft_len);
                batch.push(anchor);
                for j in 0..draft_len {
                    batch.push(((anchor as usize + j + 1) % vocab) as u32);
                }
                let r = batch.len();
                let mut toks = vec![cfg.ple_eos_token_id; 4];
                toks[..r].copy_from_slice(&batch);
                let ids: Vec<f32> = toks.iter().map(|&t| t as f32).collect();
                let pos = session.position();
                let positions: Vec<[usize; 4]> =
                    (0..4).map(|i| text_section_pos(pos + i)).collect();
                let (cos, sin) = mrope_tables(&cfg, 4, Some(&positions));
                let history = session.ngram_history().to_vec();
                let emb = ngram_embeddings(&hash, &toks, &history, cfg.ple_head_dim, |k| {
                    tbl.row(k)
                })
                .expect("ple verify");
                let ple_name = ple_embed_input(0);
                session.set_real_len(r).expect("set_real_len verify");
                session.prepare_qsa_gpu_ctrl(&cfg).expect("qsa ctrl verify");
                let write_start = (gdn_base + gdn_unflushed) % GDN_SCAN_RING_SLOTS;
                let ctrl = [
                    gdn_base as f32,
                    gdn_unflushed as f32,
                    write_start as f32,
                    0.0,
                    gdn_conv_write as f32,
                ];
                let mut inputs: Vec<(&str, &[f32])> = vec![
                    ("input_ids", ids.as_slice()),
                    (ROPE_COS_INPUT, cos.as_slice()),
                    (ROPE_SIN_INPUT, sin.as_slice()),
                    (ple_name.as_str(), emb.as_slice()),
                    (GDN_RING_CTRL_INPUT, ctrl.as_slice()),
                ];
                inputs.extend(session.inputs_for_resident(&cfg, &names, false, false));
                let outs = ver_compiled.run_read_outputs(&inputs, Some(&[0]));
                let ver_logits = &outs[0];
                let mut accepted = 0usize;
                for (slot, &d_tok) in batch[1..].iter().enumerate() {
                    let t_tok = argmax_u32(&ver_logits[slot * vocab..(slot + 1) * vocab]);
                    if t_tok == d_tok {
                        accepted += 1;
                    } else {
                        break;
                    }
                }
                let bonus = argmax_u32(&ver_logits[accepted * vocab..(accepted + 1) * vocab]);
                let commit = 1 + accepted;
                for pi in 0..names.ple.len() {
                    assert!(ver_compiled.copy_output_to_handle(
                        &names.ple[pi],
                        ver_layout.ple_conv_out_indices[pi],
                        commit * ple_conv_dim,
                        0,
                        session.ple_conv(pi).len(),
                    ));
                }
                let _ = gdn_conv_dim;
                gdn_unflushed += commit;
                gdn_conv_write = (gdn_conv_write + commit) % GDN_CONV_RING_SLOTS;
                commit_qsa_kv_gpu_step(
                    &mut ver_compiled,
                    &ver_layout,
                    &names,
                    &cfg,
                    pos,
                    commit,
                    4,
                )
                .expect("gpu qsa kv verify commit");
                session
                    .advance_resident(&batch[..commit])
                    .expect("advance_resident");

                let mut committed = batch[1..1 + accepted].to_vec();
                committed.push(bonus);
                anchor = bonus;
                for tok in committed {
                    generated.push(tok);
                    if generated.len() >= n_new {
                        break;
                    }
                }
                round += 1;
                let _ = &gdn_base;
            }
            let want = run_ar_sequence(&cfg, prompt, n_new, true, kv_quant, cap);
            assert_eq!(
                generated, want,
                "Metal verify_resident QSA+{kv_quant:?} diverged on request {req_idx}"
            );
        }
    }
}

