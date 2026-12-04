// RLX — versatile ML compiler + runtime.
// SPDX-License-Identifier: GPL-3.0-only
//
//! The MTP draft block, and the residual seam it hangs off.
//!
//! Two claims get checked, because each is silent when wrong:
//!
//! 1. **`HcResidual` + the head flow == `Logits`.** A speculative loop wants
//!    the trunk's residual (for the draft block) *and* the trunk's logits. If
//!    splitting the trunk at that seam changed the logits, every acceptance
//!    decision would be made against a model the trunk is not.
//! 2. **The MTP block's tensor contract is the published `mtp-*.gguf`'s.** The
//!    draft block is a separate artifact with its own `block_count = 49`, so
//!    `block_tensor_names` has to predict exactly its 32 tensors — no more, no
//!    fewer.

use rlx_core::flow_util::{WeightMapSource, compile_built};
use rlx_core::weight_map::WeightMap;
use rlx_qwen4exp::mtp::{
    HC_RESIDUAL_INPUT, build_qwen4exp_head_flow_with, build_qwen4exp_mtp_flow_with,
};
use rlx_qwen4exp::rope::{mrope_tables, table_width};
use rlx_qwen4exp::{
    FlowOptions, OutputKind, Qwen4ExpConfig, build_qwen4exp_text_flow_with_options,
    ngram_embeddings, ple_embed_input, synth,
};
use rlx_runtime::Device;
use std::collections::BTreeSet;

const TOKENS: [f32; 4] = [3.0, 11.0, 7.0, 2.0];

/// The `blk.48` tensor list of `unsloth/Qwen3.8-Flash-Next-GGUF/MTP`, read out
/// of that file's header.
const PUBLISHED_MTP_BLOCK: &[&str] = &[
    "attn_k.weight",
    "attn_k_norm.weight",
    "attn_output.weight",
    "attn_q.weight",
    "attn_q_norm.weight",
    "attn_v.weight",
    "ffn_down_exps.weight",
    "ffn_down_shexp.weight",
    "ffn_gate_exps.weight",
    "ffn_gate_inp.weight",
    "ffn_gate_inp_shexp.weight",
    "ffn_gate_shexp.weight",
    "ffn_up_exps.weight",
    "ffn_up_shexp.weight",
    "hc_attn_down.weight",
    "hc_attn_inject.weight",
    "hc_attn_norm.weight",
    "hc_attn_up.weight",
    "hc_ffn_down.weight",
    "hc_ffn_inject.weight",
    "hc_ffn_norm.weight",
    "hc_ffn_up.weight",
    "indexer.k_norm.weight",
    "indexer.k_proj.weight",
    "indexer.q_norm.weight",
    "indexer.q_proj.weight",
    "nextn.eh_proj.weight",
    "nextn.enorm.weight",
    "nextn.hc_head_down.weight",
    "nextn.hc_head_norm.weight",
    "nextn.hc_head_up.weight",
    "nextn.hnorm.weight",
];

fn dev() -> Device {
    rlx_ir::env::var_result("RLX_TEST_DEVICE")
        .ok()
        .filter(|s| !s.is_empty())
        .map(|s| rlx_cli::parse_device(&s).expect("bad RLX_TEST_DEVICE"))
        .unwrap_or(Device::Cpu)
}

/// The tiny config with an MTP block declared, and a 5th layer to carry it.
fn cfg_with_mtp() -> Qwen4ExpConfig {
    let mut c = synth::tiny_config(2048);
    c.num_nextn_predict_layers = 1;
    c
}

/// Tensors for the trunk plus `blk.{num_hidden_layers}`, the MTP block.
fn weights(cfg: &Qwen4ExpConfig) -> WeightMap {
    let mut with_mtp = cfg.clone();
    with_mtp.with_mtp = true;
    let mut t = synth::synth_tensors(&with_mtp, 5);
    t.remove("per_layer_token_embd.weight");
    WeightMap::from_tensors(t)
}

#[test]
fn the_mtp_block_contract_is_the_published_one() {
    let cfg = Qwen4ExpConfig::qwen38_flash_next();
    let got: BTreeSet<String> = cfg
        .block_tensor_names(cfg.num_hidden_layers)
        .into_iter()
        .collect();
    let want: BTreeSet<String> = PUBLISHED_MTP_BLOCK.iter().map(|s| s.to_string()).collect();
    let missing: Vec<_> = want.difference(&got).collect();
    let extra: Vec<_> = got.difference(&want).collect();
    assert!(
        missing.is_empty() && extra.is_empty(),
        "blk.{}: predicted-but-absent {missing:?}, present-but-unpredicted {extra:?}",
        cfg.num_hidden_layers
    );
    assert_eq!(got.len(), 32);

    // The MTP block is a QSA attention layer whatever the trunk's schedule
    // says at that index — layer 48 would be `linear` by the interval rule.
    assert!(got.contains("indexer.q_proj.weight"));
    assert!(!got.contains("ssm_a"));
    // And it carries no `output_hc_*`: the draft head has its own mixer.
    assert!(got.iter().all(|n| !n.starts_with("output_hc")));
}

#[test]
fn an_mtp_block_needs_a_config_that_declares_one() {
    let cfg = synth::tiny_config(2048);
    assert_eq!(cfg.num_nextn_predict_layers, 0);
    let mut w = weights(&cfg);
    let err =
        build_qwen4exp_mtp_flow_with(&cfg, &mut WeightMapSource(&mut w), 2, OutputKind::Logits)
            .unwrap_err()
            .to_string();
    assert!(err.contains("nextn_predict_layers"), "{err}");
}

/// Splitting the trunk at the residual must not change its logits.
#[test]
fn the_residual_seam_reproduces_the_trunk_logits() {
    let cfg = cfg_with_mtp();
    let seq = TOKENS.len();
    let vocab = cfg.vocab_size;
    let hash = rlx_qwen4exp::PleHash::derive(&cfg, 0);
    let ids: Vec<u32> = TOKENS.iter().map(|t| *t as u32).collect();
    let emb = ngram_embeddings(&hash, &ids, &[], cfg.ple_head_dim, |r| {
        Ok((0..cfg.ple_head_dim)
            .map(|j| (((r as usize + j) % 83) as f32 - 41.0) * 0.003)
            .collect())
    })
    .expect("ple rows");

    let run_trunk = |output: OutputKind| -> Vec<f32> {
        let mut w = weights(&cfg);
        let mut opts = FlowOptions::prefill(seq);
        opts.output = output;
        let built = build_qwen4exp_text_flow_with_options(&cfg, &mut WeightMapSource(&mut w), opts)
            .expect("build trunk");
        compile_built(built, dev())
            .expect("compile trunk")
            .run(&[
                ("input_ids", TOKENS.as_slice()),
                (&ple_embed_input(0), emb.as_slice()),
            ])
            .pop()
            .expect("trunk output")
    };

    let direct = run_trunk(OutputKind::Logits);
    let residual = run_trunk(OutputKind::HcResidual);
    assert_eq!(direct.len(), seq * vocab);
    assert_eq!(residual.len(), seq * cfg.hc_dim());

    let mut w = weights(&cfg);
    let head =
        build_qwen4exp_head_flow_with(&cfg, &mut WeightMapSource(&mut w), seq).expect("build head");
    let via_seam = compile_built(head, dev())
        .expect("compile head")
        .run(&[(HC_RESIDUAL_INPUT, residual.as_slice())])
        .pop()
        .expect("head output");

    assert_eq!(via_seam.len(), direct.len());
    let max_abs = direct
        .iter()
        .zip(&via_seam)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let scale = direct.iter().map(|v| v.abs()).fold(1e-3f32, f32::max);
    assert!(
        max_abs / scale < 1e-5,
        "the residual seam changed the trunk's logits by {max_abs} ({:.2e} relative)",
        max_abs / scale
    );
}

/// The draft block runs, produces finite logits, and hands back a residual a
/// second draft step could consume.
#[test]
fn the_draft_block_runs_and_chains() {
    let cfg = cfg_with_mtp();
    let seq = TOKENS.len();
    let hc_dim = cfg.hc_dim();
    // The MTP flow bakes its own M-RoPE tables; this is the shape contract they
    // must satisfy.
    let (cos, _sin) = mrope_tables(&cfg, seq, None);
    assert_eq!(cos.len(), seq * table_width(&cfg));
    let residual: Vec<f32> = (0..seq * hc_dim)
        .map(|i| ((i as f32) * 0.021).sin() * 0.2)
        .collect();

    let run = |output: OutputKind| -> Vec<f32> {
        let mut w = weights(&cfg);
        let built = build_qwen4exp_mtp_flow_with(&cfg, &mut WeightMapSource(&mut w), seq, output)
            .expect("build mtp");
        compile_built(built, dev())
            .expect("compile mtp")
            .run(&[
                ("input_ids", TOKENS.as_slice()),
                (HC_RESIDUAL_INPUT, residual.as_slice()),
            ])
            .pop()
            .expect("mtp output")
    };

    let logits = run(OutputKind::Logits);
    assert_eq!(logits.len(), seq * cfg.vocab_size);
    assert!(logits.iter().all(|v| v.is_finite()));

    let next_h = run(OutputKind::HcResidual);
    assert_eq!(next_h.len(), seq * hc_dim);
    assert!(next_h.iter().all(|v| v.is_finite()));
    // The draft residual must actually differ from its input — an eh_proj or a
    // hyper-connection wired to a no-op would return the input unchanged.
    let delta = next_h
        .iter()
        .zip(&residual)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(delta > 1e-4, "the draft block did not change the residual");

    // Chaining: the second step reads the first's residual and stays finite.
    let mut w = weights(&cfg);
    let built =
        build_qwen4exp_mtp_flow_with(&cfg, &mut WeightMapSource(&mut w), seq, OutputKind::Logits)
            .expect("build mtp");
    let step2 = compile_built(built, dev())
        .expect("compile mtp")
        .run(&[
            ("input_ids", TOKENS.as_slice()),
            (HC_RESIDUAL_INPUT, next_h.as_slice()),
        ])
        .pop()
        .expect("mtp step 2");
    assert!(step2.iter().all(|v| v.is_finite()));
}

/// Forced draft rejections across a GDN + PLE + QSA + MTP trunk must roll back
/// `DecodeSession` cleanly so every emitted token and logit matches sequential
/// `T=1` decode within f32 noise (`< 1e-4`).
#[test]
fn speculative_forced_rejection_rollback_matches_t1_decode() {
    use rlx_qwen4exp::decode::{
        DecodeNames, DecodeSession, ScanState, build_qwen4exp_step_flow_with,
    };
    use rlx_qwen4exp::mtp::verify_greedy_draft;
    use rlx_qwen4exp::rope::{mrope_tables, text_section_pos};
    use rlx_qwen4exp::{ROPE_COS_INPUT, ROPE_SIN_INPUT};

    let cfg = cfg_with_mtp();
    let mut cfg_trunk = cfg.clone();
    cfg_trunk.with_mtp = false;
    let cap = 32usize;
    let hc_dim = cfg.hc_dim();
    let vocab = cfg.vocab_size;
    let hash = rlx_qwen4exp::PleHash::derive(&cfg, 0);
    let names = DecodeNames::new(&cfg_trunk);

    let compile_step = |chunk: usize| {
        let mut w = weights(&cfg);
        let (built, layout) = build_qwen4exp_step_flow_with(
            &cfg_trunk,
            &mut WeightMapSource(&mut w),
            cap,
            chunk,
            OutputKind::HcResidual,
            ScanState::Portable,
            false,
        )
        .expect("build step");
        (compile_built(built, dev()).expect("compile step"), layout)
    };
    let (mut trunk_1, layout_1) = compile_step(1);
    let (mut trunk_2, layout_2) = compile_step(2);
    let mut head_1 = {
        let mut w = weights(&cfg);
        let built =
            build_qwen4exp_head_flow_with(&cfg_trunk, &mut WeightMapSource(&mut w), 1).expect("h1");
        compile_built(built, dev()).expect("compile h1")
    };
    let mut head_2 = {
        let mut w = weights(&cfg);
        let built =
            build_qwen4exp_head_flow_with(&cfg_trunk, &mut WeightMapSource(&mut w), 2).expect("h2");
        compile_built(built, dev()).expect("compile h2")
    };
    let mut mtp_1 = {
        let mut w = weights(&cfg);
        let built = build_qwen4exp_mtp_flow_with(
            &cfg,
            &mut WeightMapSource(&mut w),
            1,
            OutputKind::Logits,
        )
        .expect("mtp1");
        compile_built(built, dev()).expect("compile mtp1")
    };

    let run_step = |graph: &mut rlx_runtime::CompiledGraph,
                    session: &mut DecodeSession,
                    toks: &[u32]|
     -> Vec<f32> {
        let chunk = session.chunk();
        let real = toks.len();
        let mut padded = Vec::with_capacity(chunk);
        let mut ids = Vec::with_capacity(chunk);
        for i in 0..chunk {
            let t = if i < real {
                toks[i]
            } else {
                cfg_trunk.ple_eos_token_id
            };
            padded.push(t);
            ids.push(t as f32);
        }
        let positions: Vec<[usize; 4]> = (0..chunk)
            .map(|i| text_section_pos(session.position() + i))
            .collect();
        let (cos, sin) = mrope_tables(&cfg_trunk, chunk, Some(&positions));
        let ple_emb = ngram_embeddings(
            &hash,
            &padded,
            session.ngram_history(),
            cfg_trunk.ple_head_dim,
            |r| {
                Ok((0..cfg_trunk.ple_head_dim)
                    .map(|j| (((r as usize + j) % 83) as f32 - 41.0) * 0.003)
                    .collect())
            },
        )
        .expect("ple");
        let ple_name = ple_embed_input(0);
        session.set_real_len(real).expect("real_len");
        let mut inputs: Vec<(&str, &[f32])> = vec![
            ("input_ids", &ids),
            (ROPE_COS_INPUT, &cos),
            (ROPE_SIN_INPUT, &sin),
            (&ple_name, &ple_emb),
        ];
        inputs.extend(session.inputs(&cfg_trunk, &names));
        let packed = graph.run(&inputs).pop().expect("output");
        session.commit(&packed).expect("commit").to_vec()
    };

    let prompt = [3u32, 11];
    let n_decode = 14usize;

    // 1. Sequential T=1 reference.
    let mut ref_sess = DecodeSession::new(&cfg_trunk, layout_1.clone(), cap);
    let mut ref_hc = Vec::new();
    for &t in &prompt {
        ref_hc = run_step(&mut trunk_1, &mut ref_sess, &[t]);
        ref_sess.push_token(t);
    }
    let mut ref_logits = head_1
        .run(&[(HC_RESIDUAL_INPUT, ref_hc.as_slice())])
        .pop()
        .expect("head");
    let mut ref_tokens = Vec::with_capacity(n_decode);
    let mut ref_all_logits = Vec::with_capacity(n_decode);
    for _ in 0..n_decode {
        let next = rlx_runtime::search::argmax_u32(&ref_logits);
        ref_tokens.push(next);
        ref_all_logits.push(ref_logits);
        let hc = run_step(&mut trunk_1, &mut ref_sess, &[next]);
        ref_sess.push_token(next);
        ref_logits = head_1
            .run(&[(HC_RESIDUAL_INPUT, hc.as_slice())])
            .pop()
            .expect("head");
    }

    // 2. Speculative K=1 loop with >= 2 forced draft rejections.
    let mut spec_sess = DecodeSession::new(&cfg_trunk, layout_1.clone(), cap);
    let mut hc_cur = Vec::new();
    for &t in &prompt {
        hc_cur = run_step(&mut trunk_1, &mut spec_sess, &[t]);
        spec_sess.push_token(t);
    }
    let init_logits = head_1
        .run(&[(HC_RESIDUAL_INPUT, hc_cur.as_slice())])
        .pop()
        .expect("head");
    let mut y0 = rlx_runtime::search::argmax_u32(&init_logits);

    let mut spec_tokens = Vec::with_capacity(n_decode);
    let mut spec_logits = Vec::with_capacity(n_decode);
    spec_tokens.push(y0);
    spec_logits.push(init_logits);

    let mut rejections = 0usize;
    let mut round = 0usize;
    while spec_tokens.len() < n_decode {
        let y0_f = [y0 as f32];
        let mtp_logits = mtp_1
            .run(&[
                ("input_ids", &y0_f),
                (HC_RESIDUAL_INPUT, hc_cur.as_slice()),
            ])
            .pop()
            .expect("mtp");
        let mut d1 = rlx_runtime::search::argmax_u32(&mtp_logits);
        // Force guaranteed rejections on two rounds to exercise rollback + replay.
        if round == 1 || round == 3 {
            d1 = (d1 + 1) % (vocab as u32);
        }
        round += 1;

        let snap = spec_sess.snapshot().expect("snapshot");
        spec_sess.set_chunk(layout_2.clone(), 2).expect("chunk 2");
        let hc_2 = run_step(&mut trunk_2, &mut spec_sess, &[y0, d1]);
        let logits_2 = head_2
            .run(&[(HC_RESIDUAL_INPUT, hc_2.as_slice())])
            .pop()
            .expect("head 2");
        let outcome = verify_greedy_draft(&[d1], &logits_2, vocab).expect("verify");

        if outcome.accepted == 1 {
            spec_sess.push_token(y0);
            spec_sess.push_token(d1);
            spec_sess.set_chunk(layout_1.clone(), 1).expect("chunk 1");
            hc_cur = hc_2[hc_dim..2 * hc_dim].to_vec();
            spec_logits.push(logits_2[..vocab].to_vec());
            spec_tokens.push(d1);
            if spec_tokens.len() < n_decode {
                spec_logits.push(logits_2[vocab..2 * vocab].to_vec());
                spec_tokens.push(outcome.bonus);
            }
            y0 = outcome.bonus;
        } else {
            rejections += 1;
            spec_sess.set_chunk(layout_1.clone(), 1).expect("chunk 1");
            spec_sess.rollback(&snap);
            hc_cur = run_step(&mut trunk_1, &mut spec_sess, &[y0]);
            spec_sess.push_token(y0);
            spec_logits.push(logits_2[..vocab].to_vec());
            spec_tokens.push(outcome.bonus);
            y0 = outcome.bonus;
        }
    }

    assert!(
        rejections >= 2,
        "expected >= 2 forced rejections, got {rejections}"
    );
    assert_eq!(spec_tokens[..n_decode], ref_tokens[..n_decode]);
    for step in 0..n_decode {
        let max_abs = spec_logits[step]
            .iter()
            .zip(&ref_all_logits[step])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_abs < 1e-4,
            "post-rollback logits diverged at step {step}: max_abs={max_abs}"
        );
    }
}
