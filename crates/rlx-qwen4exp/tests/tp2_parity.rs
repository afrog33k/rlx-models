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

//! Parity and sharding tests for asymmetric Expert Tensor Parallelism (`tp2`)
//! in `rlx-qwen4exp`.

use anyhow::Result;
use rlx_core::flow_util::{WeightMapSource, compile_built};
use rlx_core::weight_map::WeightMap;
use rlx_flow::{CompileProfile, GgufPackedBank, ModelFlow, WeightSource};
use rlx_ir::quant::QuantScheme;
use rlx_ir::{DType, Shape};
use rlx_qwen4exp::decode::ScanState;
use rlx_qwen4exp::moe::{MoeDims, emit_moe_with};
use rlx_qwen4exp::runner::{Qwen4ExpRunner, RunnerOptions};
use rlx_qwen4exp::tp::{
    ShardedExpertWeightSource, TpGroup, TpScope, expert_range, run_local_ranks,
};
use rlx_qwen4exp::{DensePleTable, PleHash, Qwen4ExpConfig, synth};
use rlx_runtime::Device;
use rlx_runtime::search::argmax_u32;
use std::collections::HashMap;

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "slice length mismatch");
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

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

fn target_weights(cfg: &Qwen4ExpConfig) -> WeightMap {
    let mut t = synth::synth_tensors(cfg, 2026);
    t.remove("per_layer_token_embd.weight");
    WeightMap::from_tensors(t)
}

struct MockExpertSource {
    dense: HashMap<String, (Vec<f32>, Vec<usize>)>,
    packed_banks: HashMap<String, GgufPackedBank>,
}

impl WeightSource for MockExpertSource {
    fn take(&mut self, key: &str, transpose: bool) -> Result<(Vec<f32>, Vec<usize>)> {
        anyhow::ensure!(!transpose, "unexpected transpose in mock source for {key}");
        self.dense
            .get(key)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("missing dense key {key}"))
    }

    fn take_packed_bank(&mut self, key: &str) -> Result<Option<GgufPackedBank>> {
        Ok(self.packed_banks.get(key).cloned())
    }
}

#[test]
fn sharded_expert_weight_source_slices_dense_and_packed_asymmetrically() {
    let num_experts = 6usize;
    let out_dim = 4usize;
    let in_dim = 8usize;
    let slab_len = out_dim * in_dim;
    let mut full_dense = Vec::with_capacity(num_experts * slab_len);
    for e in 0..num_experts {
        for j in 0..slab_len {
            full_dense.push((e * 100 + j) as f32);
        }
    }

    let packed_in_dim = 256usize;
    let packed_out_dim = 4usize;
    // IQ4_XS super-block: 136 bytes per 256 elements -> 4 * 136 = 544 bytes/expert.
    let bytes_per_expert = packed_out_dim * 136;
    let mut full_packed = Vec::with_capacity(num_experts * bytes_per_expert);
    for e in 0..num_experts {
        full_packed.extend(std::iter::repeat_n((0x10 + e) as u8, bytes_per_expert));
    }

    let shexp = vec![3.5f32; 12];

    let dense_ref = full_dense.clone();
    let packed_ref = full_packed.clone();
    let shexp_ref = shexp.clone();

    let outs = run_local_ranks(2, move |tp| -> Result<_> {
        tp.set_shares(&[0.6, 0.4])?;
        let (lo, hi) = expert_range(num_experts, &tp)?;
        if tp.rank() == 0 {
            assert_eq!((lo, hi), (0, 4));
        } else {
            assert_eq!((lo, hi), (4, 6));
        }

        let mut inner = MockExpertSource {
            dense: HashMap::from([
                (
                    "blk.0.ffn_gate_exps.weight".to_string(),
                    (full_dense.clone(), vec![num_experts, out_dim, in_dim]),
                ),
                (
                    "blk.0.ffn_gate_shexp.weight".to_string(),
                    (shexp.clone(), vec![3, 4]),
                ),
            ]),
            packed_banks: HashMap::from([(
                "blk.0.ffn_up_exps.weight".to_string(),
                GgufPackedBank {
                    w_q: full_packed.clone(),
                    scheme: QuantScheme::GgufIQ4XS,
                    num_experts,
                    in_dim: packed_in_dim,
                    out_dim: packed_out_dim,
                },
            )]),
        };
        let mut sharded = ShardedExpertWeightSource::new(&mut inner, tp);

        let (d_vals, d_shape) = sharded.take("blk.0.ffn_gate_exps.weight", false)?;
        let (sh_vals, sh_shape) = sharded.take("blk.0.ffn_gate_shexp.weight", false)?;
        let p_bank = sharded
            .take_packed_bank("blk.0.ffn_up_exps.weight")?
            .expect("packed bank present");

        Ok((lo, hi, d_vals, d_shape, sh_vals, sh_shape, p_bank))
    });

    for (rank, res) in outs.into_iter().enumerate() {
        let (lo, hi, d_vals, d_shape, sh_vals, sh_shape, p_bank) = res.expect("rank ok");
        let local_e = hi - lo;
        assert_eq!(d_shape, vec![local_e, out_dim, in_dim], "rank {rank}");
        assert_eq!(
            d_vals,
            dense_ref[lo * slab_len..hi * slab_len],
            "rank {rank} dense slice"
        );
        assert_eq!(sh_shape, vec![3, 4]);
        assert_eq!(sh_vals, shexp_ref);
        assert_eq!(p_bank.num_experts, local_e);
        assert_eq!(p_bank.scheme, QuantScheme::GgufIQ4XS);
        assert_eq!(
            p_bank.w_q,
            packed_ref[lo * bytes_per_expert..hi * bytes_per_expert],
            "rank {rank} packed slice"
        );
    }
}

fn run_single_trace(
    cfg: &Qwen4ExpConfig,
    device: Device,
    prompt: &[u32],
    decode_steps: usize,
) -> (Vec<Vec<f32>>, Vec<u32>) {
    let mut wm_dec = target_weights(cfg);
    let mut wm_pre = target_weights(cfg);
    let mut opts = RunnerOptions::new(device).prefill_chunk(4);
    opts.scan = Some(ScanState::Portable);
    opts.cap = 64;
    let mut runner = Qwen4ExpRunner::from_sources(
        cfg.clone(),
        &mut WeightMapSource(&mut wm_dec),
        &mut WeightMapSource(&mut wm_pre),
        opts,
    )
    .expect("build single-rank runner")
    .with_ple_rows(Box::new(ple_table(cfg)));

    let mut all_logits = Vec::with_capacity(1 + decode_steps);
    let mut tokens = Vec::with_capacity(1 + decode_steps);

    let pre = runner.prefill_logits(prompt).expect("single prefill");
    let mut tok = argmax_u32(&pre);
    all_logits.push(pre);
    tokens.push(tok);

    for _ in 0..decode_steps {
        let l = runner.decode_logits(tok).expect("single decode");
        tok = argmax_u32(&l);
        all_logits.push(l);
        tokens.push(tok);
    }
    (all_logits, tokens)
}

fn run_tp2_asymmetric_trace(
    cfg: &Qwen4ExpConfig,
    device: Device,
    shares: [f64; 2],
    prompt: &[u32],
    decode_steps: usize,
) -> Vec<(Vec<Vec<f32>>, Vec<u32>)> {
    let cfg = cfg.clone();
    let prompt = prompt.to_vec();
    let outs = run_local_ranks(2, move |tp| -> Result<_> {
        tp.set_shares(&shares)?;
        let _scope = TpScope::enter(&tp);
        let mut wm_dec = target_weights(&cfg);
        let mut wm_pre = target_weights(&cfg);
        let mut opts = RunnerOptions::new(device).prefill_chunk(4);
        opts.scan = Some(ScanState::Portable);
        opts.cap = 64;
        let mut runner = Qwen4ExpRunner::from_sources(
            cfg.clone(),
            &mut WeightMapSource(&mut wm_dec),
            &mut WeightMapSource(&mut wm_pre),
            opts,
        )?
        .with_ple_rows(Box::new(ple_table(&cfg)));

        let mut all_logits = Vec::with_capacity(1 + decode_steps);
        let mut tokens = Vec::with_capacity(1 + decode_steps);

        let pre = runner.prefill_logits(&prompt)?;
        let mut tok = argmax_u32(&pre);
        all_logits.push(pre);
        tokens.push(tok);

        for _ in 0..decode_steps {
            let l = runner.decode_logits(tok)?;
            tok = argmax_u32(&l);
            all_logits.push(l);
            tokens.push(tok);
        }
        Ok((all_logits, tokens))
    });
    outs.into_iter()
        .map(|r| r.expect("tp rank failed"))
        .collect()
}

#[test]
fn tp2_asymmetric_shares_parity_cpu() {
    let cfg = synth::tiny_config(128);
    assert_eq!(TpGroup::single().world(), 1);
    let prompt = [3u32, 17, 9, 25, 11];
    let decode_steps = 3;

    let (ref_logits, ref_tokens) = run_single_trace(&cfg, Device::Cpu, &prompt, decode_steps);
    let tp_outs = run_tp2_asymmetric_trace(&cfg, Device::Cpu, [0.6, 0.4], &prompt, decode_steps);
    assert_eq!(tp_outs.len(), 2);

    // Ranks hold identical post-allreduce routed states + replicated backbone.
    assert_eq!(tp_outs[0].0, tp_outs[1].0, "CPU rank0 != rank1 logits");
    assert_eq!(tp_outs[0].1, ref_tokens, "CPU greedy tokens mismatch");

    for (step, (got, exp)) in tp_outs[0].0.iter().zip(&ref_logits).enumerate() {
        let diff = max_abs_diff(got, exp);
        assert!(
            diff < 1e-4,
            "CPU TP2 step {step} max_abs_diff={diff:.6e} >= 1e-4"
        );
    }
}

fn synth_moe_weights(
    hidden: usize,
    expert_ffn: usize,
    shared_ffn: usize,
    num_experts: usize,
    seed: u64,
) -> WeightMap {
    let specs: [(&str, Vec<usize>); 8] = [
        ("blk.0.ffn_gate_inp.weight", vec![num_experts, hidden]),
        (
            "blk.0.ffn_gate_exps.weight",
            vec![num_experts, expert_ffn, hidden],
        ),
        (
            "blk.0.ffn_up_exps.weight",
            vec![num_experts, expert_ffn, hidden],
        ),
        (
            "blk.0.ffn_down_exps.weight",
            vec![num_experts, hidden, expert_ffn],
        ),
        ("blk.0.ffn_gate_inp_shexp.weight", vec![hidden]),
        ("blk.0.ffn_gate_shexp.weight", vec![shared_ffn, hidden]),
        ("blk.0.ffn_up_shexp.weight", vec![shared_ffn, hidden]),
        ("blk.0.ffn_down_shexp.weight", vec![hidden, shared_ffn]),
    ];
    let mut map = HashMap::new();
    let mut s = seed;
    for (name, shape) in specs {
        let n: usize = shape.iter().product();
        s = s.wrapping_add(7);
        let data: Vec<f32> = (0..n)
            .map(|i| {
                let x = s.wrapping_add((i as u64).wrapping_mul(1315423911));
                (((x % 199) as f32) - 99.0) * 0.005
            })
            .collect();
        map.insert(name.to_string(), (data, shape));
    }
    WeightMap::from_tensors(map)
}

fn eval_moe_block_once(rows: usize, tp: &TpGroup) -> Result<Vec<f32>> {
    let hidden = 16usize;
    let expert_ffn = 12usize;
    let shared_ffn = 12usize;
    let num_experts = 6usize;
    let top_k = 2usize;

    let _scope = TpScope::enter(tp);
    let mut wm = synth_moe_weights(hidden, expert_ffn, shared_ffn, num_experts, 99);
    let mut inner = WeightMapSource(&mut wm);
    let mut sharded = ShardedExpertWeightSource::new(&mut inner, tp.clone());
    let shape = Shape::new(&[1, rows, hidden], DType::F32);
    let dims = MoeDims {
        hidden,
        expert_ffn,
        shared_ffn,
        num_experts,
        top_k,
        seq: rows,
        paged: false,
    };
    let s = shape.clone();
    let built = ModelFlow::new("moe_diag")
        .with_profile(CompileProfile::llama32_prefill())
        .input("x", shape)
        .plugin_named("moe", move |emit, _prev| {
            let x = emit.flow_input("x")?.hir_id();
            let out = emit_moe_with(emit, "blk.0", x, dims, false)?;
            Ok(Some(emit.wrap(out, s.clone())))
        })
        .output("y")
        .build_with(&mut sharded, None)?;
    let mut compiled = compile_built(built, Device::Cpu)?;
    let inp: Vec<f32> = (0..rows * hidden)
        .map(|i| ((i as f32) * 0.13).sin() * 0.5)
        .collect();
    let mut outs = compiled.run(&[("x", inp.as_slice())]);
    Ok(outs.pop().expect("moe output"))
}

#[test]
fn moe_block_tp2_parity_cpu() {
    for rows in [1usize, 4usize] {
        let single = eval_moe_block_once(rows, &TpGroup::single()).expect("single moe");
        let outs = run_local_ranks(2, move |tp| -> Result<_> {
            tp.set_shares(&[0.6, 0.4])?;
            eval_moe_block_once(rows, &tp)
        });
        let r0 = outs[0].as_ref().expect("r0 moe");
        let r1 = outs[1].as_ref().expect("r1 moe");
        assert_eq!(r0, r1, "MoE block CPU rank0 != rank1 for rows={rows}");
        let d_single = max_abs_diff(r0, &single);
        assert!(
            d_single < 1e-5,
            "MoE block CPU rows={rows} max_abs_diff={d_single:.6e} >= 1e-5"
        );
    }
}

#[test]
fn tp2_asymmetric_shares_parity_cpu_chunk1() {
    let cfg = synth::tiny_config(128);
    let prompt = [3u32, 17, 9, 25, 11];
    let decode_steps = 3;

    let mut wm_single = target_weights(&cfg);
    let mut opts_s = RunnerOptions::new(Device::Cpu).prefill_chunk(1);
    opts_s.scan = Some(ScanState::Portable);
    opts_s.cap = 64;
    let mut r_single =
        Qwen4ExpRunner::from_source(cfg.clone(), &mut WeightMapSource(&mut wm_single), opts_s)
            .expect("single chunk1")
            .with_ple_rows(Box::new(ple_table(&cfg)));
    let mut ref_logits = Vec::with_capacity(1 + decode_steps);
    let pre = r_single.prefill_logits(&prompt).expect("pre");
    let mut tok = argmax_u32(&pre);
    ref_logits.push(pre);
    for _ in 0..decode_steps {
        let l = r_single.decode_logits(tok).expect("dec");
        tok = argmax_u32(&l);
        ref_logits.push(l);
    }

    let prompt_v = prompt.to_vec();
    let cfg_c = cfg.clone();
    let outs = run_local_ranks(2, move |tp| -> Result<_> {
        tp.set_shares(&[0.6, 0.4])?;
        let _scope = TpScope::enter(&tp);
        let mut wm = target_weights(&cfg_c);
        let mut opts = RunnerOptions::new(Device::Cpu).prefill_chunk(1);
        opts.scan = Some(ScanState::Portable);
        opts.cap = 64;
        let mut runner =
            Qwen4ExpRunner::from_source(cfg_c.clone(), &mut WeightMapSource(&mut wm), opts)?
                .with_ple_rows(Box::new(ple_table(&cfg_c)));
        let mut logs = Vec::with_capacity(1 + decode_steps);
        let pre = runner.prefill_logits(&prompt_v)?;
        let mut tok = argmax_u32(&pre);
        logs.push(pre);
        for _ in 0..decode_steps {
            let l = runner.decode_logits(tok)?;
            tok = argmax_u32(&l);
            logs.push(l);
        }
        Ok(logs)
    });
    let r0 = outs[0].as_ref().expect("r0 chunk1");
    let r1 = outs[1].as_ref().expect("r1 chunk1");
    for step in 0..ref_logits.len() {
        assert_eq!(r0[step], r1[step], "CPU chunk1 step {step} r0 != r1");
        let d_single = max_abs_diff(&r0[step], &ref_logits[step]);
        assert!(
            d_single < 1e-4,
            "CPU chunk1 TP2 step {step} max_abs_diff={d_single:.6e} >= 1e-4"
        );
    }
}

#[cfg(feature = "metal")]
#[test]
fn tp2_asymmetric_shares_parity_metal() {
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let cfg = synth::tiny_config(128);
    let prompt = [3u32, 17, 9, 25, 11];
    let decode_steps = 3;

    let (cpu_logits, cpu_tokens) = run_single_trace(&cfg, Device::Cpu, &prompt, decode_steps);
    let tp_outs = run_tp2_asymmetric_trace(&cfg, Device::Metal, [0.6, 0.4], &prompt, decode_steps);
    assert_eq!(tp_outs.len(), 2);

    assert_eq!(tp_outs[0].0, tp_outs[1].0, "Metal rank0 != rank1 logits");
    assert_eq!(tp_outs[0].1, cpu_tokens, "Metal TP2 greedy tokens mismatch CPU");

    for (step, (got, exp)) in tp_outs[0].0.iter().zip(&cpu_logits).enumerate() {
        let diff = max_abs_diff(got, exp);
        assert!(
            diff < 1e-3,
            "Metal TP2 step {step} max_abs_diff={diff:.6e} >= 1e-3"
        );
    }
}

#[test]
fn tp2_worker_skip_lm_head_matches_rank0_logits() {
    let cfg = synth::tiny_config(128);
    let prompt = [3u32, 17, 9, 25, 11];
    let decode_steps = 3;

    let mut wm_single = target_weights(&cfg);
    let mut opts_s = RunnerOptions::new(Device::Cpu).prefill_chunk(1);
    opts_s.scan = Some(ScanState::Portable);
    opts_s.cap = 64;
    let mut r_single =
        Qwen4ExpRunner::from_source(cfg.clone(), &mut WeightMapSource(&mut wm_single), opts_s)
            .expect("single chunk1")
            .with_ple_rows(Box::new(ple_table(&cfg)));
    let mut ref_logits = Vec::with_capacity(1 + decode_steps);
    let mut ref_tokens = Vec::with_capacity(1 + decode_steps);
    let pre = r_single.prefill_logits(&prompt).expect("pre");
    let mut tok = argmax_u32(&pre);
    ref_logits.push(pre);
    ref_tokens.push(tok);
    for _ in 0..decode_steps {
        let l = r_single.decode_logits(tok).expect("dec");
        tok = argmax_u32(&l);
        ref_logits.push(l);
        ref_tokens.push(tok);
    }

    let (tx, rx) = std::sync::mpsc::sync_channel::<u32>(8);
    let rx = std::sync::Arc::new(std::sync::Mutex::new(rx));
    let prompt_v = prompt.to_vec();
    let cfg_c = cfg.clone();
    let expected_hc_dim = cfg.hc_dim();
    let outs = run_local_ranks(2, move |tp| -> Result<(Vec<Vec<f32>>, Vec<u32>)> {
        tp.set_shares(&[0.55, 0.45])?;
        let _scope = TpScope::enter(&tp);
        let mut wm = target_weights(&cfg_c);
        let mut opts = RunnerOptions::new(Device::Cpu)
            .prefill_chunk(1)
            .skip_lm_head(tp.rank() > 0);
        opts.scan = Some(ScanState::Portable);
        opts.cap = 64;
        let mut runner =
            Qwen4ExpRunner::from_source(cfg_c.clone(), &mut WeightMapSource(&mut wm), opts)?
                .with_ple_rows(Box::new(ple_table(&cfg_c)));
        let mut logs = Vec::with_capacity(1 + decode_steps);
        let mut toks = Vec::with_capacity(1 + decode_steps);
        let pre = runner.prefill_logits(&prompt_v)?;
        let mut step_tok = if tp.rank() == 0 {
            let t = argmax_u32(&pre);
            tx.send(t).expect("send prefill tok");
            t
        } else {
            assert_eq!(pre.len(), expected_hc_dim, "rank 1 prefill skips lm_head");
            rx.lock().unwrap().recv().expect("recv prefill tok")
        };
        logs.push(pre);
        toks.push(step_tok);
        for _ in 0..decode_steps {
            let out = runner.decode_logits(step_tok)?;
            step_tok = if tp.rank() == 0 {
                let t = argmax_u32(&out);
                tx.send(t).expect("send decode tok");
                t
            } else {
                assert_eq!(out.len(), expected_hc_dim, "rank 1 decode skips lm_head");
                rx.lock().unwrap().recv().expect("recv decode tok")
            };
            logs.push(out);
            toks.push(step_tok);
        }
        Ok((logs, toks))
    });

    let (r0_logs, r0_toks) = outs[0].as_ref().expect("rank 0");
    let (r1_logs, r1_toks) = outs[1].as_ref().expect("rank 1");
    assert_eq!(r0_toks, &ref_tokens, "TP2 rank 0 tokens mismatch single");
    assert_eq!(r1_toks, &ref_tokens, "TP2 rank 1 tokens mismatch single");
    for (step, (got, exp)) in r0_logs.iter().zip(&ref_logits).enumerate() {
        assert_eq!(r1_logs[step].len(), expected_hc_dim);
        let d = max_abs_diff(got, exp);
        assert!(d < 1e-4, "step {step} max_abs_diff={d:.6e} >= 1e-4");
    }
}
