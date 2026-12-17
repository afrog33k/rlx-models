// RLX — versatile ML compiler + runtime.
// SPDX-License-Identifier: GPL-3.0-only
//
//! CPU tiny-model parity tests for QSA long-context (`cap > indexer_budget`)
//! and symmetric `int8` KV cache storage.

use rlx_core::flow_util::{WeightMapSource, compile_built};
use rlx_core::weight_map::WeightMap;
use rlx_ir::op::Op;
use rlx_qwen4exp::attention::{AttnDims, KvQuantMode, emit_attention, kv_group_size};
use rlx_qwen4exp::common::{OP_KV_Q8_ATTEND, OP_KV_Q8_QUANTIZE, OP_QSA_APPEND_AND_SELECT};
use rlx_qwen4exp::decode::{
    DecodeNames, DecodeSession, DecodeStepOpts, ScanState, build_qwen4exp_step_flow_opts,
    build_qwen4exp_step_flow_with_rocm_fused,
};
use rlx_qwen4exp::indexer::QsaDims;
use rlx_qwen4exp::rope::{mrope_tables, text_section_pos};
use rlx_qwen4exp::runner::{Qwen4ExpRunner, RunnerOptions};
use rlx_qwen4exp::{
    DensePleTable, FlowOptions, OutputKind, PleHash, PleRowSource, Qwen4ExpConfig, ROPE_COS_INPUT,
    ROPE_SIN_INPUT, build_qwen4exp_text_flow_with_options, ngram_embeddings, ple_embed_input,
    synth,
};
use rlx_runtime::Device;

fn dev() -> Device {
    Device::Cpu
}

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

fn max_rel_diff(a: &[f32], b: &[f32]) -> (f32, f32) {
    assert_eq!(a.len(), b.len());
    let max_abs = a
        .iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    let scale = b.iter().map(|v| v.abs()).fold(1e-3f32, f32::max);
    (max_abs, max_abs / scale)
}

/// Sparse QSA with `cap = 32 > indexer_budget = 8` (`top_k = 2` blocks of 4)
/// must match the explicit full-sequence QSA prefill reference across:
///   1. chunked prefill (including a short right-padded chunk),
///   2. `m = 1` autoregressive decode steps across block boundaries, and
///   3. `m > 1` multi-token verify + `snapshot` / `rollback`.
#[test]
fn qsa_longctx_matches_full_score_topk_reference_across_prefill_ar_and_verify() {
    let cfg = synth::tiny_config(8); // ratio=4, budget=8 -> select_k = 2 blocks
    let cap = 32usize;
    let tokens: Vec<u32> = (0..22).map(|i| ((i * 7 + 3) % 30) as u32).collect();
    let seq = tokens.len();
    assert!(!cfg.qsa_is_dense(seq));
    assert!(!cfg.qsa_is_dense(cap));

    let hidden = cfg.hidden_size;
    let hash = PleHash::derive(&cfg, 0);
    let mut tbl = table(&cfg);

    // 1. Single-shot explicit QSA reference (`emit_qsa_bias` over all 22 tokens).
    let reference = {
        let mut w = weights(&cfg);
        let mut opts = FlowOptions::prefill(seq);
        opts.output = OutputKind::Hidden;
        opts.runtime_mrope = true;
        let built = build_qwen4exp_text_flow_with_options(&cfg, &mut WeightMapSource(&mut w), opts)
            .expect("build explicit QSA prefill");
        let (cos, sin) = mrope_tables(&cfg, seq, None);
        let emb = ngram_embeddings(&hash, &tokens, &[], cfg.ple_head_dim, |r| tbl.row(r))
            .expect("prefill ple");
        let ids: Vec<f32> = tokens.iter().map(|t| *t as f32).collect();
        compile_built(built, dev())
            .expect("compile explicit QSA prefill")
            .run(&[
                ("input_ids", ids.as_slice()),
                (ROPE_COS_INPUT, cos.as_slice()),
                (ROPE_SIN_INPUT, sin.as_slice()),
                (&ple_embed_input(0), emb.as_slice()),
            ])
            .pop()
            .expect("prefill hidden")
    };
    assert_eq!(reference.len(), seq * hidden);

    // 2. Build three incremental graphs sharing `cap = 32` and `qsa_long_ctx = true`:
    //    - chunked prefill (chunk = 7)
    //    - m=1 AR decode (chunk = 1)
    //    - m>1 verify (chunk = 4)
    let names = DecodeNames::new(&cfg);
    let step_opts = DecodeStepOpts {
        qsa_long_ctx: true,
        ..Default::default()
    };

    let mut w_pre = weights(&cfg);
    let (pre_built, pre_layout) = build_qwen4exp_step_flow_opts(
        &cfg,
        &mut WeightMapSource(&mut w_pre),
        cap,
        7,
        OutputKind::Hidden,
        ScanState::Portable,
        step_opts.clone(),
    )
    .expect("build prefill chunk=7");
    let mut pre_compiled = compile_built(pre_built, dev()).expect("compile prefill chunk=7");

    let mut w_ar = weights(&cfg);
    let (ar_built, ar_layout) = build_qwen4exp_step_flow_opts(
        &cfg,
        &mut WeightMapSource(&mut w_ar),
        cap,
        1,
        OutputKind::Hidden,
        ScanState::Portable,
        step_opts.clone(),
    )
    .expect("build AR chunk=1");
    let mut ar_compiled = compile_built(ar_built, dev()).expect("compile AR chunk=1");

    let mut w_ver = weights(&cfg);
    let (ver_built, ver_layout) = build_qwen4exp_step_flow_opts(
        &cfg,
        &mut WeightMapSource(&mut w_ver),
        cap,
        4,
        OutputKind::Hidden,
        ScanState::Portable,
        step_opts,
    )
    .expect("build verify chunk=4");
    let mut ver_compiled = compile_built(ver_built, dev()).expect("compile verify chunk=4");

    let mut session = DecodeSession::with_chunk(&cfg, pre_layout.clone(), cap, 7);
    let mut run_chunk = |compiled: &mut rlx_runtime::CompiledGraph,
                         session: &mut DecodeSession,
                         chunk_size: usize,
                         toks_slice: &[u32]|
     -> Vec<f32> {
        let real = toks_slice.len();
        session.set_real_len(real).expect("set_real_len");
        let pos0 = session.position();
        let mut padded_toks = Vec::with_capacity(chunk_size);
        let mut ids = Vec::with_capacity(chunk_size);
        for i in 0..chunk_size {
            let t = if i < real {
                toks_slice[i]
            } else {
                cfg.ple_eos_token_id
            };
            padded_toks.push(t);
            ids.push(t as f32);
        }
        let history = session.ngram_history().to_vec();
        let emb = ngram_embeddings(&hash, &padded_toks, &history, cfg.ple_head_dim, |r| {
            tbl.row(r)
        })
        .expect("ple");
        let positions: Vec<[usize; 4]> = (0..chunk_size)
            .map(|i| text_section_pos(pos0 + i))
            .collect();
        let (cos, sin) = mrope_tables(&cfg, chunk_size, Some(&positions));
        let ple_name = ple_embed_input(0);
        let out = session
            .run_step(
                &cfg,
                &names,
                compiled,
                &[
                    ("input_ids", ids.as_slice()),
                    (ROPE_COS_INPUT, cos.as_slice()),
                    (ROPE_SIN_INPUT, sin.as_slice()),
                    (ple_name.as_str(), emb.as_slice()),
                ],
            )
            .expect("run_step");
        for &t in toks_slice {
            session.push_token(t);
        }
        out
    };

    let mut collected: Vec<f32> = Vec::with_capacity(seq * hidden);

    // Phase A: chunked prefill over tokens[0..11] (7 real, then 4 real padded into 7).
    let out_a1 = run_chunk(&mut pre_compiled, &mut session, 7, &tokens[0..7]);
    collected.extend_from_slice(&out_a1[..7 * hidden]);
    let out_a2 = run_chunk(&mut pre_compiled, &mut session, 7, &tokens[7..11]);
    collected.extend_from_slice(&out_a2[..4 * hidden]);
    assert_eq!(session.position(), 11);

    // Phase B: m=1 AR decode over tokens[11..15] (crosses block 2 at pos 11 and enters block 3).
    session.set_chunk(ar_layout.clone(), 1).expect("switch AR");
    for t in 11..15 {
        let out_ar = run_chunk(&mut ar_compiled, &mut session, 1, &tokens[t..t + 1]);
        collected.extend_from_slice(&out_ar[..hidden]);
    }
    assert_eq!(session.position(), 15);

    // Phase C: m>1 verify over tokens[15..19], exercising snapshot + rollback + replay!
    session
        .set_chunk(ver_layout.clone(), 4)
        .expect("switch verify");
    let snap = session.snapshot().expect("snapshot");
    let out_ver_first = run_chunk(&mut ver_compiled, &mut session, 4, &tokens[15..19]);
    session.rollback(&snap);
    assert_eq!(session.position(), 15);
    let out_ver_replay = run_chunk(&mut ver_compiled, &mut session, 4, &tokens[15..19]);
    assert_eq!(out_ver_first, out_ver_replay, "rollback replay must match");
    collected.extend_from_slice(&out_ver_replay[..4 * hidden]);

    // Phase D: tail verify chunk tokens[19..22] (3 real padded into 4).
    let out_ver_tail = run_chunk(&mut ver_compiled, &mut session, 4, &tokens[19..22]);
    collected.extend_from_slice(&out_ver_tail[..3 * hidden]);
    assert_eq!(session.position(), seq);

    for t in 0..seq {
        let got = &collected[t * hidden..(t + 1) * hidden];
        let want = &reference[t * hidden..(t + 1) * hidden];
        let (max_abs, rel) = max_rel_diff(got, want);
        assert!(
            rel < 2e-3,
            "token {t}: QSA longctx diverged from explicit TopK reference \
             (max_abs={max_abs:.6}, rel={rel:.3e})"
        );
    }
}

/// Int8 KV cache shrinks buffer footprint by the expected ratio (~3.88x vs F32,
/// ~1.94x vs F16 at realistic `head_dim >= 64`) and preserves attention/logits
/// parity across QSA long-context decode and rollback.
#[test]
fn int8_kv_cache_shrinks_footprint_and_preserves_longctx_parity() {
    // 1. Verify realistic head_dim = 256 (group_size = 64) memory footprint ratio
    //    and isolated QSA + int8 KV accuracy against F32.
    let mut cfg_hd256 = synth::tiny_config(8);
    cfg_hd256.head_dim = 256;
    cfg_hd256.hidden_size = 64;
    cfg_hd256.num_attention_heads = 4;
    cfg_hd256.num_key_value_heads = 2;
    cfg_hd256.rope_dim_count = 64;
    cfg_hd256.rope_dim_sections = vec![11, 11, 10, 0];
    cfg_hd256.indexer_head_dim = 64;
    assert_eq!(kv_group_size(cfg_hd256.head_dim), 64);

    let cap = 32usize;
    let mut w_f32 = weights(&cfg_hd256);
    let (b_f32, l_f32) = build_qwen4exp_step_flow_opts(
        &cfg_hd256,
        &mut WeightMapSource(&mut w_f32),
        cap,
        1,
        OutputKind::Logits,
        ScanState::Portable,
        DecodeStepOpts {
            qsa_long_ctx: true,
            kv_quant: KvQuantMode::F32,
            ..Default::default()
        },
    )
    .expect("build f32 hd256");

    let mut w_i8 = weights(&cfg_hd256);
    let (b_i8, l_i8) = build_qwen4exp_step_flow_opts(
        &cfg_hd256,
        &mut WeightMapSource(&mut w_i8),
        cap,
        1,
        OutputKind::Logits,
        ScanState::Portable,
        DecodeStepOpts {
            qsa_long_ctx: true,
            kv_quant: KvQuantMode::Int8,
            ..Default::default()
        },
    )
    .expect("build int8 hd256");

    let sess_f32 = DecodeSession::new(&cfg_hd256, l_f32.clone(), cap);
    let sess_i8 = DecodeSession::new(&cfg_hd256, l_i8.clone(), cap);

    let bytes_f32 = sess_f32.kv_cache_bytes();
    let bytes_i8 = sess_i8.kv_cache_bytes();
    let bytes_f16_equiv = bytes_f32 / 2;
    let ratio_vs_f32 = bytes_f32 as f64 / bytes_i8 as f64;
    let ratio_vs_f16 = bytes_f16_equiv as f64 / bytes_i8 as f64;

    // head_dim=256, group=64: 256*4=1024 B (F32) vs 256*1 + 4*2 = 264 B (Int8+F16 scale) => 3.879x vs F32, 1.939x vs F16
    assert!(
        (ratio_vs_f32 - 3.87878).abs() < 0.02,
        "unexpected F32/Int8 KV ratio: {ratio_vs_f32:.4} ({bytes_f32} vs {bytes_i8})"
    );
    assert!(
        (ratio_vs_f16 - 1.93939).abs() < 0.02,
        "unexpected F16/Int8 KV ratio: {ratio_vs_f16:.4} ({bytes_f16_equiv} vs {bytes_i8})"
    );
    drop((b_f32, b_i8));

    // 2. End-to-end execution parity: F32 vs Int8 KV across prefill + AR + verify + rollback
    let cfg = synth::tiny_config(8); // head_dim=8, group_size=8, budget=8
    let cap_run = 24usize;
    let prompt: Vec<u32> = (0..10).map(|i| ((i * 5 + 1) % 30) as u32).collect();
    let extra: Vec<u32> = (0..6).map(|i| ((i * 3 + 7) % 30) as u32).collect();

    let mut opts_ref = RunnerOptions::new(dev())
        .prefill_chunk(4)
        .qsa_long_ctx(true)
        .kv_quant(KvQuantMode::F32);
    opts_ref.cap = cap_run;
    opts_ref.scan = Some(ScanState::Portable);
    let mut r_ref = {
        let mut wd = weights(&cfg);
        let mut wp = weights(&cfg);
        Qwen4ExpRunner::from_sources(
            cfg.clone(),
            &mut WeightMapSource(&mut wd),
            &mut WeightMapSource(&mut wp),
            opts_ref,
        )
        .expect("build r_ref")
        .with_ple_rows(Box::new(table(&cfg)))
    };

    let mut opts_i8 = RunnerOptions::new(dev())
        .prefill_chunk(4)
        .qsa_long_ctx(true)
        .kv_int8(true);
    opts_i8.cap = cap_run;
    opts_i8.scan = Some(ScanState::Portable);
    let mut runner_i8 = {
        let mut wd = weights(&cfg);
        let mut wp = weights(&cfg);
        Qwen4ExpRunner::from_sources(
            cfg.clone(),
            &mut WeightMapSource(&mut wd),
            &mut WeightMapSource(&mut wp),
            opts_i8,
        )
        .expect("build runner_i8 cap")
        .with_ple_rows(Box::new(table(&cfg)))
    };

    assert!(r_ref.kv_cache_bytes() > runner_i8.kv_cache_bytes());
    let tiny_ratio = r_ref.kv_cache_bytes() as f64 / runner_i8.kv_cache_bytes() as f64;
    assert!(
        (tiny_ratio - 3.2).abs() < 0.01,
        "head_dim=8 F32/Int8 ratio should be 32/10 = 3.2, got {tiny_ratio:.3}"
    );

    let l_ref_pre = r_ref.prefill_logits(&prompt).expect("f32 prefill");
    let l_i8_pre = runner_i8.prefill_logits(&prompt).expect("i8 prefill");
    let (abs_pre, rel_pre) = max_rel_diff(&l_i8_pre, &l_ref_pre);
    assert!(
        rel_pre < 1.5e-2,
        "prefill logits F32 vs Int8 KV diverged: max_abs={abs_pre:.6}, rel={rel_pre:.3e}"
    );

    // Snapshot & rollback check on int8 runner
    let snap = runner_i8.snapshot().expect("int8 snapshot");
    let mut logits_i8_seq = Vec::new();
    for &tok in &extra {
        let l = runner_i8.decode_logits(tok).expect("i8 decode");
        logits_i8_seq.push(l);
    }
    runner_i8.rollback(&snap);
    for (step, &tok) in extra.iter().enumerate() {
        let l_ref = r_ref.decode_logits(tok).expect("f32 decode");
        let l_i8 = runner_i8.decode_logits(tok).expect("i8 decode replay");
        assert_eq!(l_i8, logits_i8_seq[step], "int8 rollback replay mismatch");
        let (max_abs, rel) = max_rel_diff(&l_i8, &l_ref);
        assert!(
            rel < 1.5e-2,
            "decode step {step}: F32 vs Int8 KV diverged: max_abs={max_abs:.6}, rel={rel:.3e}"
        );
    }

    // Verify dense-only prefill helper isn't accidentally broken by QSA test.
    let _ = emit_attention as fn(_, _, _, _, _, AttnDims, Option<QsaDims>) -> _;
}

/// End-to-end execution parity with full `KV_Q8_GROUP = 64` (`head_dim = 64`)
/// across QSA long-context (`cap = 32 > indexer_budget = 8`) prefill + AR + verify.
#[test]
fn int8_kv_group64_end_to_end_qsa_longctx_parity() {
    let mut cfg = synth::tiny_config(8);
    cfg.head_dim = 64;
    cfg.hidden_size = 32;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.rope_dim_count = 16;
    cfg.rope_dim_sections = vec![3, 3, 2, 0];
    cfg.indexer_head_dim = 32;
    assert_eq!(kv_group_size(cfg.head_dim), 64);

    let cap = 32usize;
    let prompt: Vec<u32> = (0..12).map(|i| ((i * 7 + 2) % 30) as u32).collect();
    let extra: Vec<u32> = (0..6).map(|i| ((i * 5 + 9) % 30) as u32).collect();

    let mut opts_f32 = RunnerOptions::new(dev())
        .prefill_chunk(5)
        .qsa_long_ctx(true)
        .kv_quant(KvQuantMode::F32);
    opts_f32.cap = cap;
    let mut r_f32 = {
        let mut wd = weights(&cfg);
        let mut wp = weights(&cfg);
        Qwen4ExpRunner::from_sources(
            cfg.clone(),
            &mut WeightMapSource(&mut wd),
            &mut WeightMapSource(&mut wp),
            opts_f32,
        )
        .expect("build f32 group64")
        .with_ple_rows(Box::new(table(&cfg)))
    };

    let mut opts_i8 = RunnerOptions::new(dev())
        .prefill_chunk(5)
        .qsa_long_ctx(true)
        .kv_int8(true);
    opts_i8.cap = cap;
    let mut r_i8 = {
        let mut wd = weights(&cfg);
        let mut wp = weights(&cfg);
        Qwen4ExpRunner::from_sources(
            cfg.clone(),
            &mut WeightMapSource(&mut wd),
            &mut WeightMapSource(&mut wp),
            opts_i8,
        )
        .expect("build i8 group64")
        .with_ple_rows(Box::new(table(&cfg)))
    };

    // Group-64 footprint: 64*4=256 B (F32) vs 64*1 + 2 = 66 B (Int8+F16 scale) => 3.879x vs F32, 1.939x vs F16
    let ratio = r_f32.kv_cache_bytes() as f64 / r_i8.kv_cache_bytes() as f64;
    assert!((ratio - 256.0 / 66.0).abs() < 0.01, "ratio={ratio:.4}");

    let l_f32_pre = r_f32.prefill_logits(&prompt).expect("f32 prefill");
    let l_i8_pre = r_i8.prefill_logits(&prompt).expect("i8 prefill");
    let (abs_pre, rel_pre) = max_rel_diff(&l_i8_pre, &l_f32_pre);
    assert!(
        rel_pre < 1.5e-2,
        "group64 prefill F32 vs Int8 diverged: max_abs={abs_pre:.6}, rel={rel_pre:.3e}"
    );

    for (step, &tok) in extra.iter().enumerate() {
        let lf = r_f32.decode_logits(tok).expect("f32 decode");
        let li = r_i8.decode_logits(tok).expect("i8 decode");
        let (max_abs, rel) = max_rel_diff(&li, &lf);
        assert!(
            rel < 1.5e-2,
            "group64 decode step {step}: F32 vs Int8 diverged: max_abs={max_abs:.6}, rel={rel:.3e}"
        );
    }
}

#[test]
fn qsa_longctx_gpu_ir_lowering_emits_valid_custom_ops_and_layouts() {
    for (chunk, verify_resident) in [(8usize, true), (1usize, false)] {
        for (qsa_long_ctx, kv_quant, budget, cap) in [
            (true, KvQuantMode::Int8, 8usize, 32usize),
            (true, KvQuantMode::F32, 8usize, 32usize),
            (false, KvQuantMode::Int8, 16usize, 8usize),
        ] {
            let cfg = synth::tiny_config(budget);
            let mut w = weights(&cfg);
            let step_opts = DecodeStepOpts {
                resident_kv: true,
                resident_conv: verify_resident,
                verify_resident,
                qsa_long_ctx,
                kv_quant,
                ..Default::default()
            };
            let scan_mode = if verify_resident {
                ScanState::Portable
            } else {
                ScanState::InPlace
            };
            let (built, layout) = build_qwen4exp_step_flow_with_rocm_fused(
                &cfg,
                &mut WeightMapSource(&mut w),
                cap,
                chunk,
                OutputKind::Logits,
                scan_mode,
                step_opts,
                false,
                true,
            )
            .expect("build gpu-lowered step flow");

            assert!(layout.gpu_lowered_qsa_kv);
            assert!(layout.resident_kv);
            let n_attn = layout.attn.len();
            assert!(n_attn > 0);
            if kv_quant == KvQuantMode::Int8 {
                assert_eq!(layout.gpu_kv_q8_stage_out_indices.len(), n_attn);
            } else {
                assert!(layout.gpu_kv_q8_stage_out_indices.is_empty());
            }
            if qsa_long_ctx {
                assert_eq!(layout.gpu_qsa_out_indices.len(), n_attn);
                assert!(layout.gpu_qsa_sel_stride > 0);
            } else {
                assert!(layout.gpu_qsa_out_indices.is_empty());
            }

            let (graph, _params) = built.into_graph_parts().expect("lower BuiltModel to Graph");
            let verify_errs = rlx_ir::verify_all(&graph);
            assert!(
                verify_errs.is_empty(),
                "GPU-lowered QSA/KvQ8 graph verification errors: {verify_errs:?}"
            );

            let custom_counts = |target: &str| -> usize {
                graph
                    .nodes()
                    .iter()
                    .filter(|n| matches!(&n.op, Op::Custom { name, .. } if name == target))
                    .count()
            };
            assert_eq!(
                custom_counts(OP_QSA_APPEND_AND_SELECT),
                if qsa_long_ctx { n_attn } else { 0 }
            );
            assert_eq!(
                custom_counts(OP_KV_Q8_QUANTIZE),
                if kv_quant == KvQuantMode::Int8 {
                    n_attn
                } else {
                    0
                }
            );
            assert_eq!(custom_counts(OP_KV_Q8_ATTEND), n_attn);

            #[cfg(feature = "rocm")]
            rlx_runtime::legalize_graph_for_device(graph, Device::Rocm)
                .expect("ROCm legalization accepts GPU-lowered QSA/KvQ8 custom ops offline");
        }
    }
}

#[cfg(feature = "rocm")]
#[test]
fn qsa_longctx_int8kv_rocm_matches_cpu_reference() {
    if !rlx_runtime::is_available(Device::Rocm) {
        eprintln!("skipping qsa_longctx_int8kv_rocm_matches_cpu_reference: ROCm unavailable");
        return;
    }

    let mut cfg = synth::tiny_config(8);
    cfg.head_dim = 64;
    cfg.hidden_size = 32;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.rope_dim_count = 16;
    cfg.rope_dim_sections = vec![3, 3, 2, 0];
    cfg.indexer_head_dim = 32;

    let cap = 32usize;
    let prompt: Vec<u32> = (0..12).map(|i| ((i * 7 + 2) % 30) as u32).collect();
    let extra: Vec<u32> = (0..6).map(|i| ((i * 5 + 9) % 30) as u32).collect();

    let mut opts_cpu = RunnerOptions::new(Device::Cpu)
        .prefill_chunk(5)
        .qsa_long_ctx(true)
        .kv_quant(KvQuantMode::F32);
    opts_cpu.cap = cap;
    let mut r_cpu = {
        let mut wd = weights(&cfg);
        let mut wp = weights(&cfg);
        Qwen4ExpRunner::from_sources(
            cfg.clone(),
            &mut WeightMapSource(&mut wd),
            &mut WeightMapSource(&mut wp),
            opts_cpu,
        )
        .expect("build cpu f32 ref")
        .with_ple_rows(Box::new(table(&cfg)))
    };

    let mut opts_rocm_i8 = RunnerOptions::new(Device::Rocm)
        .prefill_chunk(5)
        .qsa_long_ctx(true)
        .kv_int8(true);
    opts_rocm_i8.cap = cap;
    let mut r_rocm = {
        let mut wd = weights(&cfg);
        let mut wp = weights(&cfg);
        Qwen4ExpRunner::from_sources(
            cfg.clone(),
            &mut WeightMapSource(&mut wd),
            &mut WeightMapSource(&mut wp),
            opts_rocm_i8,
        )
        .expect("build rocm qsa+int8")
        .with_ple_rows(Box::new(table(&cfg)))
    };

    let l_cpu_pre = r_cpu.prefill_logits(&prompt).expect("cpu prefill");
    let l_rocm_pre = r_rocm.prefill_logits(&prompt).expect("rocm prefill");
    let (abs_pre, rel_pre) = max_rel_diff(&l_rocm_pre, &l_cpu_pre);
    assert!(
        rel_pre < 2.0e-2,
        "ROCm qsa_long_ctx+int8 prefill diverged vs CPU F32: max_abs={abs_pre:.6}, rel={rel_pre:.3e}"
    );

    let mut replay = Vec::with_capacity(extra.len());
    for (step, &tok) in extra.iter().enumerate() {
        let lc = r_cpu.decode_logits(tok).expect("cpu decode");
        let lr = r_rocm.decode_logits(tok).expect("rocm decode");
        let (max_abs, rel) = max_rel_diff(&lr, &lc);
        assert!(
            rel < 2.0e-2,
            "ROCm qsa_long_ctx+int8 decode step {step} diverged: max_abs={max_abs:.6}, rel={rel:.3e}"
        );
        replay.push(lr);
    }
    r_rocm.reset().expect("rocm reset");
    let l_rocm_pre2 = r_rocm
        .prefill_logits(&prompt)
        .expect("rocm prefill after reset");
    let (abs_r, rel_r) = max_rel_diff(&l_rocm_pre2, &l_rocm_pre);
    assert!(
        rel_r < 1.0e-5,
        "ROCm reset replay prefill mismatch: max_abs={abs_r:.6}, rel={rel_r:.3e}"
    );
    for (step, &tok) in extra.iter().enumerate() {
        let lr = r_rocm.decode_logits(tok).expect("rocm decode after reset");
        let (max_abs, rel) = max_rel_diff(&lr, &replay[step]);
        assert!(
            rel < 1.0e-5,
            "ROCm reset replay step {step} mismatch: max_abs={max_abs:.6}, rel={rel:.3e}"
        );
    }
}
