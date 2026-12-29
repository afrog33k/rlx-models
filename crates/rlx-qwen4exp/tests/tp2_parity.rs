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
use rlx_core::flow_util::WeightMapSource;
use rlx_core::weight_map::WeightMap;
use rlx_flow::{GgufPackedBank, WeightSource};
use rlx_ir::quant::QuantScheme;
use rlx_qwen4exp::decode::ScanState;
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
