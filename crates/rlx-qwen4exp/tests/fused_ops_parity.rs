// RLX — versatile ML compiler + runtime.
// SPDX-License-Identifier: GPL-3.0-only
//
//! Parity and fallback verification for Phase-1 native CUDA fused ops
//! (`hc.rs` + `moe.rs` + `common.rs`).
//!
//! Runs on CPU everywhere (verifying graph lowering, op-count reduction, and
//! `RLX_QWEN4_FUSED_OPS=0` / non-CUDA portable fallback), and executes full
//! CUDA-vs-portable numerical parity whenever a CUDA device is available.

use rlx_core::flow_util::{WeightMapSource, compile_built};
use rlx_core::weight_map::WeightMap;
use rlx_flow::{MapWeights, ModelFlow};
use rlx_ir::{DType, Op, Shape};
use rlx_qwen4exp::common::{
    OP_HC_COMBINE, OP_HC_GROUPED_RMS_NORM, OP_HC_LO_SILU, OP_HC_MIX_COLLAPSE, OP_MOE_COMBINE,
    OP_SWIGLU2, parse_fused_ops_env, qwen4_fused_ops_env_enabled, qwen4_fused_ops_for,
};
use rlx_qwen4exp::decode::{
    DecodeNames, DecodeSession, DecodeStepOpts, ScanState, build_qwen4exp_step_flow_with_fused,
    build_qwen4exp_step_flow_with_rocm_fused,
};
use rlx_qwen4exp::flow::build_qwen4exp_text_flow_with_fused;
use rlx_qwen4exp::hc::{HcDims, emit_hc_combine_with, emit_hc_mix_with};
use rlx_qwen4exp::moe::{MoeDims, emit_moe_with};
use rlx_qwen4exp::ple::{PleRowSource, ngram_embeddings};
use rlx_qwen4exp::rope::{mrope_tables, text_section_pos};
use rlx_qwen4exp::{
    DensePleTable, FlowOptions, OutputKind, PleHash, Qwen4ExpConfig, ROPE_COS_INPUT,
    ROPE_SIN_INPUT, ple_embed_input, synth,
};
use rlx_runtime::Device;

fn weights(cfg: &Qwen4ExpConfig) -> WeightMap {
    let mut t = synth::synth_tensors(cfg, 17);
    t.remove("per_layer_token_embd.weight");
    WeightMap::from_tensors(t)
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

fn assert_rel_close(got: &[f32], want: &[f32], tol: f32, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    let max_abs = got
        .iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let scale = want.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
    assert!(
        max_abs / scale <= tol,
        "{label}: max_abs={max_abs:.6e}, scale={scale:.6e}, rel={:.6e} > tol={tol:.1e}",
        max_abs / scale
    );
}

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((s >> 33) as f32) / (u32::MAX as f32) - 0.5) * 2.0 * scale
        })
        .collect()
}

#[test]
fn non_cuda_rocm_devices_and_env_disable_keep_portable_fallback() {
    for d in [
        Device::Cpu,
        Device::Metal,
        Device::Gpu,
        Device::Mlx,
        Device::Vulkan,
        Device::Ane,
    ] {
        assert!(!qwen4_fused_ops_for(d), "{d:?} must keep portable ops");
    }
    if qwen4_fused_ops_env_enabled() {
        assert!(qwen4_fused_ops_for(Device::Cuda));
        assert!(qwen4_fused_ops_for(Device::Rocm));
        assert!(rlx_qwen4exp::common::qwen4_rocm_fused_ops_for(Device::Cuda));
    }
    assert!(parse_fused_ops_env(None));
    assert!(parse_fused_ops_env(Some("1")));
    assert!(!parse_fused_ops_env(Some("0")));
    assert!(!parse_fused_ops_env(Some("false")));
    assert!(!parse_fused_ops_env(Some("OFF")));
}

#[test]
fn fused_text_flow_reduces_hc_and_moe_tiny_ops_and_preserves_portable_default() {
    let cfg = synth::tiny_config(2048);
    let seq = 2;

    let mut w_port = weights(&cfg);
    let built_port = build_qwen4exp_text_flow_with_fused(
        &cfg,
        &mut WeightMapSource(&mut w_port),
        FlowOptions::prefill(seq),
        false,
    )
    .expect("build portable flow");
    let g_port = built_port.into_graph().expect("portable graph");
    assert!(
        !g_port
            .nodes()
            .iter()
            .any(|n| matches!(&n.op, Op::Custom { name, .. } if name.starts_with("rlx.qwen4_"))),
        "portable flow must emit zero rlx.qwen4_* custom ops"
    );

    let mut w_fused = weights(&cfg);
    let built_fused = build_qwen4exp_text_flow_with_fused(
        &cfg,
        &mut WeightMapSource(&mut w_fused),
        FlowOptions::prefill(seq),
        true,
    )
    .expect("build fused flow");
    let g_fused = built_fused.into_graph().expect("fused graph");

    let count_op = |op_name: &str| {
        g_fused
            .nodes()
            .iter()
            .filter(|n| matches!(&n.op, Op::Custom { name, .. } if name == op_name))
            .count()
    };

    let n_layers = cfg.num_hidden_layers;
    let hc_sites = 2 * n_layers + 1;
    let hc_combines = 2 * n_layers;
    assert_eq!(count_op(OP_HC_GROUPED_RMS_NORM), hc_sites);
    assert_eq!(count_op(OP_HC_LO_SILU), hc_sites);
    assert_eq!(count_op(OP_HC_MIX_COLLAPSE), hc_sites);
    assert_eq!(count_op(OP_HC_COMBINE), hc_combines);
    assert_eq!(count_op(OP_SWIGLU2), 2 * n_layers);
    assert_eq!(count_op(OP_MOE_COMBINE), n_layers);
    assert!(
        g_fused.nodes().len() < g_port.nodes().len(),
        "fused graph ({} nodes) should be smaller than portable ({} nodes)",
        g_fused.nodes().len(),
        g_port.nodes().len()
    );
}

#[test]
fn hc_site_cuda_fused_matches_portable_hir() {
    if !rlx_runtime::is_available(Device::Cuda) {
        eprintln!("skipping hc_site_cuda_fused_matches_portable_hir: CUDA unavailable");
        return;
    }

    for (seq, norm_offset, with_inject) in [(1, false, true), (4, true, true), (3, false, false)] {
        let (hidden, streams, lowrank) = (64usize, 4usize, 16usize);
        let width = hidden * streams;
        let dims = HcDims {
            hidden,
            streams,
            lowrank,
            norm_eps: 1e-5,
            norm_offset,
            seq,
        };
        let build_hc = |fused: bool| {
            let mut w = MapWeights::default();
            w.insert("site_norm.weight", det_vec(width, 1, 1.0), vec![width]);
            w.insert(
                "site_down.weight",
                det_vec(lowrank * width, 2, 0.1),
                vec![lowrank, width],
            );
            w.insert(
                "site_up.weight",
                det_vec(width * lowrank, 3, 0.1),
                vec![width, lowrank],
            );
            if with_inject {
                w.insert(
                    "site_inject.weight",
                    det_vec(streams * width, 4, 0.1),
                    vec![streams, width],
                );
            }
            let in_shape = Shape::new(&[1, seq, streams, hidden], DType::F32);
            let out_shape = if with_inject {
                in_shape.clone()
            } else {
                Shape::new(&[1, seq, hidden], DType::F32)
            };
            ModelFlow::new("qwen4exp_hc_parity")
                .input("x", in_shape)
                .plugin_named("hc", move |emit, _| {
                    let x = emit.flow_input("x")?.hir_id();
                    let gates = emit_hc_mix_with(emit, "site", x, dims, with_inject, fused)?;
                    let y = if with_inject {
                        emit_hc_combine_with(emit, gates.mixed, x, gates, dims, fused)
                    } else {
                        gates.mixed
                    };
                    Ok(Some(emit.wrap(y, out_shape.clone())))
                })
                .output("y")
                .build_with(&mut w, None)
                .unwrap()
        };

        let input = det_vec(seq * width, 5, 1.5);
        let ref_out = compile_built(build_hc(false), Device::Cpu)
            .unwrap()
            .run(&[("x", input.as_slice())])
            .pop()
            .unwrap();
        let cuda_out = compile_built(build_hc(true), Device::Cuda)
            .unwrap()
            .run(&[("x", input.as_slice())])
            .pop()
            .unwrap();
        assert_rel_close(
            &cuda_out,
            &ref_out,
            2e-4,
            &format!("hc seq={seq} offset={norm_offset} inject={with_inject}"),
        );
    }
}

#[test]
fn moe_block_cuda_fused_matches_portable_hir() {
    if !rlx_runtime::is_available(Device::Cuda) {
        eprintln!("skipping moe_block_cuda_fused_matches_portable_hir: CUDA unavailable");
        return;
    }

    for seq in [1usize, 4usize] {
        let dims = MoeDims {
            hidden: 32,
            expert_ffn: 24,
            shared_ffn: 16,
            num_experts: 8,
            top_k: 4,
            seq,
            paged: false,
        };
        let build_moe = |fused: bool| {
            let mut w = MapWeights::default();
            w.insert(
                "blk.0.ffn_gate_inp.weight",
                det_vec(dims.num_experts * dims.hidden, 10, 0.2),
                vec![dims.num_experts, dims.hidden],
            );
            w.insert(
                "blk.0.ffn_gate_inp_shexp.weight",
                det_vec(dims.hidden, 11, 0.2),
                vec![dims.hidden],
            );
            w.insert(
                "blk.0.ffn_gate_exps.weight",
                det_vec(dims.num_experts * dims.expert_ffn * dims.hidden, 12, 0.15),
                vec![dims.num_experts, dims.expert_ffn, dims.hidden],
            );
            w.insert(
                "blk.0.ffn_up_exps.weight",
                det_vec(dims.num_experts * dims.expert_ffn * dims.hidden, 13, 0.15),
                vec![dims.num_experts, dims.expert_ffn, dims.hidden],
            );
            w.insert(
                "blk.0.ffn_down_exps.weight",
                det_vec(dims.num_experts * dims.hidden * dims.expert_ffn, 14, 0.15),
                vec![dims.num_experts, dims.hidden, dims.expert_ffn],
            );
            w.insert(
                "blk.0.ffn_gate_shexp.weight",
                det_vec(dims.shared_ffn * dims.hidden, 15, 0.15),
                vec![dims.shared_ffn, dims.hidden],
            );
            w.insert(
                "blk.0.ffn_up_shexp.weight",
                det_vec(dims.shared_ffn * dims.hidden, 16, 0.15),
                vec![dims.shared_ffn, dims.hidden],
            );
            w.insert(
                "blk.0.ffn_down_shexp.weight",
                det_vec(dims.hidden * dims.shared_ffn, 17, 0.15),
                vec![dims.hidden, dims.shared_ffn],
            );
            let io_shape = Shape::new(&[1, seq, dims.hidden], DType::F32);
            ModelFlow::new("qwen4exp_moe_parity")
                .input("x", io_shape.clone())
                .plugin_named("moe", move |emit, _| {
                    let x = emit.flow_input("x")?.hir_id();
                    let y = emit_moe_with(emit, "blk.0", x, dims, fused)?;
                    Ok(Some(emit.wrap(y, io_shape.clone())))
                })
                .output("y")
                .build_with(&mut w, None)
                .unwrap()
        };

        let input = det_vec(seq * dims.hidden, 18, 0.8);
        let ref_out = compile_built(build_moe(false), Device::Cpu)
            .unwrap()
            .run(&[("x", input.as_slice())])
            .pop()
            .unwrap();
        let cuda_out = compile_built(build_moe(true), Device::Cuda)
            .unwrap()
            .run(&[("x", input.as_slice())])
            .pop()
            .unwrap();
        assert_rel_close(&cuda_out, &ref_out, 2e-4, &format!("moe seq={seq}"));
    }
}

#[test]
fn full_tiny_model_text_and_decode_cuda_fused_match_portable() {
    if !rlx_runtime::is_available(Device::Cuda) {
        eprintln!(
            "skipping full_tiny_model_text_and_decode_cuda_fused_match_portable: CUDA unavailable"
        );
        return;
    }

    let cfg = synth::tiny_config(2048);
    let seq = 4usize;
    let ids: Vec<f32> = (0..seq).map(|i| (i + 2) as f32).collect();
    let ple: Vec<f32> = det_vec(seq * cfg.ple_embed_dim(), 20, 0.2);

    let run_text = |fused: bool| {
        let mut w = weights(&cfg);
        let built = build_qwen4exp_text_flow_with_fused(
            &cfg,
            &mut WeightMapSource(&mut w),
            FlowOptions::prefill(seq),
            fused,
        )
        .unwrap();
        compile_built(built, Device::Cuda)
            .unwrap()
            .run(&[
                ("input_ids", ids.as_slice()),
                (&ple_embed_input(0), ple.as_slice()),
            ])
            .pop()
            .unwrap()
    };

    let ref_logits = run_text(false);
    let fused_logits = run_text(true);
    assert_rel_close(&fused_logits, &ref_logits, 2e-4, "text_flow seq=4");

    // 1-token decode step parity
    let cap = 4usize;
    let tokens = [3u32, 11, 7];
    let mut tbl = table(&cfg);

    let mut run_decode = |fused: bool| {
        let mut w = weights(&cfg);
        let (built, layout) = build_qwen4exp_step_flow_with_fused(
            &cfg,
            &mut WeightMapSource(&mut w),
            cap,
            1,
            OutputKind::Logits,
            ScanState::Portable,
            DecodeStepOpts::default(),
            fused,
        )
        .unwrap();
        let names = DecodeNames::new(&cfg);
        let mut session = DecodeSession::new(&cfg, layout, cap);
        let mut compiled = compile_built(built, Device::Cuda).unwrap();
        let mut last = Vec::new();
        for (t, &tok) in tokens.iter().enumerate() {
            let emb = session.ple_embeddings(&cfg, 0, tok, &mut tbl).unwrap();
            let (cos, sin) = mrope_tables(&cfg, 1, Some(&[text_section_pos(t)]));
            let id = [tok as f32];
            let ple_name = ple_embed_input(0);
            let mut inputs: Vec<(&str, &[f32])> = vec![
                ("input_ids", &id),
                (ROPE_COS_INPUT, cos.as_slice()),
                (ROPE_SIN_INPUT, sin.as_slice()),
                (ple_name.as_str(), emb.as_slice()),
            ];
            inputs.extend(session.inputs(&cfg, &names));
            let packed = compiled.run(&inputs).pop().unwrap();
            last = session.commit(&packed).unwrap().to_vec();
            session.push_token(tok);
        }
        last
    };

    let ref_dec = run_decode(false);
    let fused_dec = run_decode(true);
    assert_rel_close(&fused_dec, &ref_dec, 2e-4, "decode step");
}

#[test]
fn full_tiny_model_decode_rocm_wave2b_matches_portable() {
    if !rlx_runtime::is_available(Device::Rocm) {
        eprintln!("skipping full_tiny_model_decode_rocm_wave2b_matches_portable: ROCm unavailable");
        return;
    }

    let cfg = synth::tiny_config(2048);
    let cap = 8usize;
    let tokens = [3u32, 11, 7, 5];
    let mut tbl = table(&cfg);

    let mut run_decode = |rocm_fused: bool| {
        let mut w = weights(&cfg);
        let (built, layout) = build_qwen4exp_step_flow_with_rocm_fused(
            &cfg,
            &mut WeightMapSource(&mut w),
            cap,
            1,
            OutputKind::Logits,
            ScanState::Portable,
            DecodeStepOpts::default(),
            true,
            rocm_fused,
        )
        .unwrap();
        let names = DecodeNames::new(&cfg);
        let mut session = DecodeSession::new(&cfg, layout, cap);
        let mut compiled = compile_built(built, Device::Rocm).unwrap();
        let mut last = Vec::new();
        for (t, &tok) in tokens.iter().enumerate() {
            let emb = session.ple_embeddings(&cfg, 0, tok, &mut tbl).unwrap();
            let (cos, sin) = mrope_tables(&cfg, 1, Some(&[text_section_pos(t)]));
            let id = [tok as f32];
            let ple_name = ple_embed_input(0);
            let mut inputs: Vec<(&str, &[f32])> = vec![
                ("input_ids", &id),
                (ROPE_COS_INPUT, cos.as_slice()),
                (ROPE_SIN_INPUT, sin.as_slice()),
                (ple_name.as_str(), emb.as_slice()),
            ];
            inputs.extend(session.inputs(&cfg, &names));
            let packed = compiled.run(&inputs).pop().unwrap();
            last = session.commit(&packed).unwrap().to_vec();
            session.push_token(tok);
        }
        last
    };

    let ref_dec = run_decode(false);
    let rocm_dec = run_decode(true);
    assert_rel_close(&rocm_dec, &ref_dec, 1e-4, "rocm wave2b decode step");

    // Multi-token chunk=4 with padding mask + conv_shift, then verify_resident=true.
    let mut run_chunk = |rocm_fused: bool, verify_resident: bool| {
        let chunk = 4usize;
        let real = 3usize;
        let mut w = weights(&cfg);
        let (built, layout) = build_qwen4exp_step_flow_with_rocm_fused(
            &cfg,
            &mut WeightMapSource(&mut w),
            cap,
            chunk,
            OutputKind::Logits,
            ScanState::Portable,
            DecodeStepOpts {
                verify_resident,
                last_row_logits: !verify_resident,
                ..DecodeStepOpts::default()
            },
            true,
            rocm_fused,
        )
        .unwrap();
        let names = DecodeNames::new(&cfg);
        let mut session = DecodeSession::with_chunk(&cfg, layout, cap, chunk);
        let mut compiled = compile_built(built, Device::Rocm).unwrap();
        let batch = [3u32, 11, 7, 0];
        let hash = PleHash::derive(&cfg, 0);
        let emb = ngram_embeddings(
            &hash,
            &batch,
            session.ngram_history(),
            cfg.ple_head_dim,
            |r| tbl.row(r),
        )
        .unwrap();
        let pos: Vec<[usize; 4]> = (0..chunk).map(text_section_pos).collect();
        let (cos, sin) = mrope_tables(&cfg, chunk, Some(&pos));
        let ids: Vec<f32> = batch.iter().map(|&t| t as f32).collect();
        session.set_real_len(real).unwrap();
        let last_row = [(real - 1) as f32];
        let ple_name = ple_embed_input(0);
        let mut inputs: Vec<(&str, &[f32])> = vec![
            ("input_ids", ids.as_slice()),
            (ROPE_COS_INPUT, cos.as_slice()),
            (ROPE_SIN_INPUT, sin.as_slice()),
            (ple_name.as_str(), emb.as_slice()),
        ];
        if !verify_resident {
            inputs.push((rlx_qwen4exp::decode::LAST_ROW_INPUT, &last_row));
        }
        inputs.extend(session.inputs(&cfg, &names));
        compiled.run(&inputs)
    };

    let ref_pre = run_chunk(false, false);
    let rocm_pre = run_chunk(true, false);
    assert_rel_close(
        &rocm_pre[0],
        &ref_pre[0],
        1e-4,
        "rocm wave2b padded chunk=4",
    );

    let ref_ver = run_chunk(false, true);
    let rocm_ver = run_chunk(true, true);
    assert_eq!(rocm_ver.len(), ref_ver.len(), "verify output count");
    for (idx, (a, b)) in rocm_ver.iter().zip(&ref_ver).enumerate() {
        assert_rel_close(
            a,
            b,
            1e-4,
            &format!("rocm wave2b verify_resident out[{idx}]"),
        );
    }
}

#[test]
fn full_tiny_model_decode_cuda_wave2b_matches_portable() {
    if !rlx_runtime::is_available(Device::Cuda) {
        eprintln!("skipping full_tiny_model_decode_cuda_wave2b_matches_portable: CUDA unavailable");
        return;
    }

    let cfg = synth::tiny_config(2048);
    let cap = 8usize;
    let tokens = [3u32, 11, 7, 5];
    let mut tbl = table(&cfg);

    let mut run_decode = |cuda_fused: bool| {
        let mut w = weights(&cfg);
        let (built, layout) = build_qwen4exp_step_flow_with_rocm_fused(
            &cfg,
            &mut WeightMapSource(&mut w),
            cap,
            1,
            OutputKind::Logits,
            ScanState::Portable,
            DecodeStepOpts::default(),
            true,
            cuda_fused,
        )
        .unwrap();
        let names = DecodeNames::new(&cfg);
        let mut session = DecodeSession::new(&cfg, layout, cap);
        let mut compiled = compile_built(built, Device::Cuda).unwrap();
        let mut last = Vec::new();
        for (t, &tok) in tokens.iter().enumerate() {
            let emb = session.ple_embeddings(&cfg, 0, tok, &mut tbl).unwrap();
            let (cos, sin) = mrope_tables(&cfg, 1, Some(&[text_section_pos(t)]));
            let id = [tok as f32];
            let ple_name = ple_embed_input(0);
            let mut inputs: Vec<(&str, &[f32])> = vec![
                ("input_ids", &id),
                (ROPE_COS_INPUT, cos.as_slice()),
                (ROPE_SIN_INPUT, sin.as_slice()),
                (ple_name.as_str(), emb.as_slice()),
            ];
            inputs.extend(session.inputs(&cfg, &names));
            let packed = compiled.run(&inputs).pop().unwrap();
            last = session.commit(&packed).unwrap().to_vec();
            session.push_token(tok);
        }
        last
    };

    let ref_dec = run_decode(false);
    let cuda_dec = run_decode(true);
    assert_rel_close(&cuda_dec, &ref_dec, 2e-4, "cuda wave2b decode step");

    // Multi-token chunk=4 with padding mask + conv_shift, then verify_resident=true.
    let mut run_chunk = |cuda_fused: bool, verify_resident: bool| {
        let chunk = 4usize;
        let real = 3usize;
        let mut w = weights(&cfg);
        let (built, layout) = build_qwen4exp_step_flow_with_rocm_fused(
            &cfg,
            &mut WeightMapSource(&mut w),
            cap,
            chunk,
            OutputKind::Logits,
            ScanState::Portable,
            DecodeStepOpts {
                verify_resident,
                last_row_logits: !verify_resident,
                ..DecodeStepOpts::default()
            },
            true,
            cuda_fused,
        )
        .unwrap();
        let names = DecodeNames::new(&cfg);
        let mut session = DecodeSession::with_chunk(&cfg, layout, cap, chunk);
        let mut compiled = compile_built(built, Device::Cuda).unwrap();
        let batch = [3u32, 11, 7, 0];
        let hash = PleHash::derive(&cfg, 0);
        let emb = ngram_embeddings(
            &hash,
            &batch,
            session.ngram_history(),
            cfg.ple_head_dim,
            |r| tbl.row(r),
        )
        .unwrap();
        let pos: Vec<[usize; 4]> = (0..chunk).map(text_section_pos).collect();
        let (cos, sin) = mrope_tables(&cfg, chunk, Some(&pos));
        let ids: Vec<f32> = batch.iter().map(|&t| t as f32).collect();
        session.set_real_len(real).unwrap();
        let last_row = [(real - 1) as f32];
        let ple_name = ple_embed_input(0);
        let mut inputs: Vec<(&str, &[f32])> = vec![
            ("input_ids", ids.as_slice()),
            (ROPE_COS_INPUT, cos.as_slice()),
            (ROPE_SIN_INPUT, sin.as_slice()),
            (ple_name.as_str(), emb.as_slice()),
        ];
        if !verify_resident {
            inputs.push((rlx_qwen4exp::decode::LAST_ROW_INPUT, &last_row));
        }
        inputs.extend(session.inputs(&cfg, &names));
        compiled.run(&inputs)
    };

    let ref_pre = run_chunk(false, false);
    let cuda_pre = run_chunk(true, false);
    assert_rel_close(
        &cuda_pre[0],
        &ref_pre[0],
        2e-4,
        "cuda wave2b padded chunk=4",
    );

    let ref_ver = run_chunk(false, true);
    let cuda_ver = run_chunk(true, true);
    assert_eq!(cuda_ver.len(), ref_ver.len(), "verify output count");
    for (idx, (a, b)) in cuda_ver.iter().zip(&ref_ver).enumerate() {
        assert_rel_close(
            a,
            b,
            2e-4,
            &format!("cuda wave2b verify_resident out[{idx}]"),
        );
    }
}
