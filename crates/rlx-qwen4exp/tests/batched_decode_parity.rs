// RLX — versatile ML compiler + runtime.
// SPDX-License-Identifier: GPL-3.0-only
//
//! Parity test for `Qwen4BatchedRunner`: staggered prompt lengths, idle slots
//! (`pad_mask == 0`, `attn_mask[b, cap] == 1`), and slot release + reuse must
//! match independent single-sequence `Qwen4ExpRunner` logits on both CPU and Metal.

use std::collections::HashMap;

use rlx_core::flow_util::WeightMapSource;
use rlx_core::weight_map::WeightMap;
use rlx_qwen4exp::batched::Qwen4BatchedRunner;
use rlx_qwen4exp::config::{PleHash, Qwen4ExpConfig};
use rlx_qwen4exp::ple::DensePleTable;
use rlx_qwen4exp::runner::{Qwen4ExpRunner, RunnerOptions};
use rlx_qwen4exp::synth;
use rlx_runtime::Device;

fn cfg() -> Qwen4ExpConfig {
    synth::tiny_config(2048)
}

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
            .map(|i| ((i % 89) as f32 - 44.0) * 0.003)
            .collect(),
        rows,
        head_dim: hd,
    }
}

fn argmax(v: &[f32]) -> u32 {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .map(|(i, _)| i as u32)
        .unwrap()
}

fn assert_logits_close(label: &str, got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len(), "{label}: len mismatch");
    let mut max_diff = 0.0f32;
    let mut max_idx = 0usize;
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(g.is_finite(), "{label}[{i}]: got non-finite {g}");
        let d = (g - w).abs();
        if d > max_diff {
            max_diff = d;
            max_idx = i;
        }
    }
    assert!(
        max_diff <= tol,
        "{label}: max_diff={max_diff:.6e} at idx={max_idx} (got={}, want={}) > tol={tol:.1e}",
        got[max_idx],
        want[max_idx]
    );
    assert_eq!(
        argmax(got),
        argmax(want),
        "{label}: argmax mismatch got={} want={} (max_diff={max_diff:.6e})",
        argmax(got),
        argmax(want)
    );
}

fn run_parity(device: Device, host_embed: bool, tol: f32) {
    let c = cfg();
    let cap = 32;
    let max_batch = 6; // 4 active sequences -> 2 slots stay idle

    let mut w_pre = weights(&c);
    let mut w_dec = weights(&c);
    let mut opts = RunnerOptions::new(device).host_embed(host_embed);
    opts.cap = cap;
    let mut batched = Qwen4BatchedRunner::from_sources(
        c.clone(),
        &mut WeightMapSource(&mut w_pre),
        &mut WeightMapSource(&mut w_dec),
        opts,
        max_batch,
    )
    .expect("build Qwen4BatchedRunner")
    .with_ple_rows(Box::new(table(&c)));

    let make_ref = || {
        let mut wr = weights(&c);
        let mut ropts = RunnerOptions::new(device);
        ropts.cap = cap;
        Qwen4ExpRunner::from_source(c.clone(), &mut WeightMapSource(&mut wr), ropts)
            .expect("build reference Qwen4ExpRunner")
            .with_ple_rows(Box::new(table(&c)))
    };

    let prompts: Vec<(u64, Vec<u32>)> = vec![
        (1, vec![1, 2, 3]),
        (2, vec![4, 5, 6, 7, 8]),
        (3, vec![9, 10]),
        (4, vec![11, 12, 13, 14, 15, 16, 17]),
    ];

    let mut refs: HashMap<u64, Qwen4ExpRunner> = HashMap::new();
    let mut next_tok: HashMap<u64, u32> = HashMap::new();
    for (id, p) in &prompts {
        let mut r = make_ref();
        let ref_logits = r.prefill_logits(p).expect("ref prefill");
        let bat_logits = batched.prefill_slot(*id, p).expect("batched prefill");
        assert_logits_close(&format!("{device:?} prefill seq={id}"), &bat_logits, &ref_logits, tol);
        next_tok.insert(*id, argmax(&ref_logits));
        refs.insert(*id, r);
    }

    // 6 decode steps; at step 3 release seq 2 and admit seq 5 into the freed slot.
    let mut active_ids = vec![1u64, 2, 3, 4];
    for step in 0..6usize {
        if step == 3 {
            batched.release_slot(2);
            refs.remove(&2);
            next_tok.remove(&2);
            active_ids.retain(|&id| id != 2);

            let p5 = vec![20u32, 21, 22, 23];
            let mut r5 = make_ref();
            let ref5 = r5.prefill_logits(&p5).expect("ref5 prefill");
            let bat5 = batched.prefill_slot(5, &p5).expect("bat5 prefill");
            assert_logits_close(&format!("{device:?} prefill seq=5"), &bat5, &ref5, tol);
            next_tok.insert(5, argmax(&ref5));
            refs.insert(5, r5);
            active_ids.push(5);
        }

        let items: Vec<(u64, u32)> = active_ids.iter().map(|&id| (id, next_tok[&id])).collect();
        let got_rows: HashMap<u64, Vec<f32>> = batched
            .decode_step_slots(&items)
            .expect("batched decode step")
            .into_iter()
            .collect();
        assert_eq!(got_rows.len(), items.len());

        for &(id, tok) in &items {
            let ref_logits = refs
                .get_mut(&id)
                .expect("ref exists")
                .decode_logits(tok)
                .expect("ref decode");
            assert_logits_close(
                &format!("{device:?} step={step} seq={id}"),
                &got_rows[&id],
                &ref_logits,
                tol,
            );
            next_tok.insert(id, argmax(&ref_logits));
        }
    }
}

#[test]
fn test_batched_decode_parity_cpu() {
    run_parity(Device::Cpu, false, 1e-4);
}

#[test]
fn test_batched_decode_parity_cpu_host_embed() {
    run_parity(Device::Cpu, true, 1e-4);
}

#[cfg(all(target_os = "macos", feature = "metal"))]
#[test]
fn test_batched_decode_parity_metal() {
    run_parity(Device::Metal, false, 1e-4);
}

#[cfg(all(target_os = "macos", feature = "metal"))]
#[test]
fn test_batched_decode_parity_metal_host_embed() {
    run_parity(Device::Metal, true, 1e-4);
}

#[cfg(all(target_os = "macos", feature = "metal"))]
#[test]
fn test_batched_decode_hd256_icb_parity_metal() {
    let mut c = cfg();
    c.head_dim = 256;
    c.rope_dim_count = 64;
    c.rope_dim_sections = vec![16, 16, 0, 0];
    c.indexer_head_dim = 256;
    c.indexer_budget = 2048;
    let cap = 96; // kv_seq = 97 > 64 -> engages sdpa_decode_m1_partial_hd_256 inside ICB
    let max_batch = 8;

    let mut w_pre = weights(&c);
    let mut w_dec = weights(&c);
    let mut opts = RunnerOptions::new(Device::Metal);
    opts.cap = cap;
    let mut batched = Qwen4BatchedRunner::from_sources(
        c.clone(),
        &mut WeightMapSource(&mut w_pre),
        &mut WeightMapSource(&mut w_dec),
        opts,
        max_batch,
    )
    .expect("build hd256 Qwen4BatchedRunner")
    .with_ple_rows(Box::new(table(&c)));

    let make_ref = || {
        let mut wr = weights(&c);
        let mut ropts = RunnerOptions::new(Device::Cpu);
        ropts.cap = cap;
        ropts.scan = Some(rlx_qwen4exp::decode::ScanState::Portable);
        Qwen4ExpRunner::from_source(c.clone(), &mut WeightMapSource(&mut wr), ropts)
            .expect("build hd256 CPU reference")
            .with_ple_rows(Box::new(table(&c)))
    };

    let prompts: Vec<(u64, Vec<u32>)> = (0..8u64)
        .map(|i| {
            let len = 65 + (i as usize % 6);
            let toks: Vec<u32> = (0..len).map(|j| ((i as usize * 7 + j * 3) % 30) as u32).collect();
            (i + 1, toks)
        })
        .collect();

    let mut refs: HashMap<u64, Qwen4ExpRunner> = HashMap::new();
    let mut next_tok: HashMap<u64, u32> = HashMap::new();
    for (id, p) in &prompts {
        let mut r = make_ref();
        let ref_logits = r.prefill_logits(p).expect("ref prefill");
        let bat_logits = batched.prefill_slot(*id, p).expect("batched prefill");
        assert_logits_close(&format!("hd256 prefill seq={id}"), &bat_logits, &ref_logits, 1e-3);
        next_tok.insert(*id, argmax(&ref_logits));
        refs.insert(*id, r);
    }

    for step in 0..3usize {
        let items: Vec<(u64, u32)> = prompts.iter().map(|(id, _)| (*id, next_tok[id])).collect();
        let got_rows: HashMap<u64, Vec<f32>> = batched
            .decode_step_slots(&items)
            .expect("hd256 batched decode")
            .into_iter()
            .collect();
        for &(id, tok) in &items {
            let ref_logits = refs.get_mut(&id).unwrap().decode_logits(tok).unwrap();
            assert_logits_close(
                &format!("hd256 step={step} seq={id}"),
                &got_rows[&id],
                &ref_logits,
                1e-3,
            );
            next_tok.insert(id, argmax(&ref_logits));
        }
    }
}

#[cfg(all(target_os = "macos", feature = "metal"))]
#[test]
fn test_batched_decode_gdn128_icb_parity_metal() {
    let mut c = cfg();
    c.ssm_state_size = 128;
    c.ssm_inner_size = 128 * c.ssm_time_step_rank;
    c.head_dim = 256;
    c.rope_dim_count = 64;
    c.rope_dim_sections = vec![16, 16, 0, 0];
    c.indexer_head_dim = 256;
    c.indexer_budget = 2048;
    let cap = 96;
    let max_batch = 8; // 6 active sequences -> 2 slots stay idle

    let mut w_pre = weights(&c);
    let mut w_dec = weights(&c);
    let mut opts = RunnerOptions::new(Device::Metal);
    opts.cap = cap;
    let mut batched = Qwen4BatchedRunner::from_sources(
        c.clone(),
        &mut WeightMapSource(&mut w_pre),
        &mut WeightMapSource(&mut w_dec),
        opts,
        max_batch,
    )
    .expect("build gdn128 Qwen4BatchedRunner")
    .with_ple_rows(Box::new(table(&c)));

    let make_ref = || {
        let mut wr = weights(&c);
        let mut ropts = RunnerOptions::new(Device::Cpu);
        ropts.cap = cap;
        ropts.scan = Some(rlx_qwen4exp::decode::ScanState::Portable);
        Qwen4ExpRunner::from_source(c.clone(), &mut WeightMapSource(&mut wr), ropts)
            .expect("build gdn128 CPU reference")
            .with_ple_rows(Box::new(table(&c)))
    };

    let prompts: Vec<(u64, Vec<u32>)> = (0..6u64)
        .map(|i| {
            let len = 65 + (i as usize % 6);
            let toks: Vec<u32> = (0..len)
                .map(|j| ((i as usize * 7 + j * 3) % 30) as u32)
                .collect();
            (i + 1, toks)
        })
        .collect();

    let mut refs: HashMap<u64, Qwen4ExpRunner> = HashMap::new();
    let mut next_tok: HashMap<u64, u32> = HashMap::new();
    for (id, p) in &prompts {
        let mut r = make_ref();
        let ref_logits = r.prefill_logits(p).expect("ref prefill");
        let bat_logits = batched.prefill_slot(*id, p).expect("batched prefill");
        assert_logits_close(
            &format!("gdn128 prefill seq={id}"),
            &bat_logits,
            &ref_logits,
            1e-3,
        );
        next_tok.insert(*id, argmax(&ref_logits));
        refs.insert(*id, r);
    }

    let mut active_ids: Vec<u64> = prompts.iter().map(|(id, _)| *id).collect();
    for step in 0..4usize {
        if step == 2 {
            batched.release_slot(3);
            refs.remove(&3);
            next_tok.remove(&3);
            active_ids.retain(|&id| id != 3);

            let p7: Vec<u32> = (0..68).map(|j| ((7 * 7 + j * 5) % 30) as u32).collect();
            let mut r7 = make_ref();
            let ref7 = r7.prefill_logits(&p7).expect("ref7 prefill");
            let bat7 = batched.prefill_slot(7, &p7).expect("bat7 prefill");
            assert_logits_close("gdn128 prefill seq=7", &bat7, &ref7, 1e-3);
            next_tok.insert(7, argmax(&ref7));
            refs.insert(7, r7);
            active_ids.push(7);
        }

        let items: Vec<(u64, u32)> = active_ids.iter().map(|&id| (id, next_tok[&id])).collect();
        let got_rows: HashMap<u64, Vec<f32>> = batched
            .decode_step_slots(&items)
            .expect("gdn128 batched decode")
            .into_iter()
            .collect();
        for &(id, tok) in &items {
            let ref_logits = refs.get_mut(&id).unwrap().decode_logits(tok).unwrap();
            assert_logits_close(
                &format!("gdn128 step={step} seq={id}"),
                &got_rows[&id],
                &ref_logits,
                1e-3,
            );
            next_tok.insert(id, argmax(&ref_logits));
        }
    }
}

fn run_batched_prefill_parity(
    c: Qwen4ExpConfig,
    device: Device,
    host_embed: bool,
    cap: usize,
    tol: f32,
) {
    let max_batch = 8;
    let bp_batch = 4;
    let bp_chunk = 32;

    let mut w_pre = weights(&c);
    let mut w_bp = weights(&c);
    let mut w_dec = weights(&c);
    let mut opts = RunnerOptions::new(device).host_embed(host_embed);
    opts.cap = cap;
    let mut batched = Qwen4BatchedRunner::from_sources_with_batched_prefill(
        c.clone(),
        &mut WeightMapSource(&mut w_pre),
        &mut WeightMapSource(&mut w_bp),
        &mut WeightMapSource(&mut w_dec),
        opts,
        max_batch,
        bp_batch,
        bp_chunk,
    )
    .expect("build Qwen4BatchedRunner with batched prefill")
    .with_ple_rows(Box::new(table(&c)));

    let make_ref = || {
        let mut wr = weights(&c);
        let mut ropts = RunnerOptions::new(Device::Cpu);
        ropts.cap = cap;
        ropts.scan = Some(rlx_qwen4exp::decode::ScanState::Portable);
        Qwen4ExpRunner::from_source(c.clone(), &mut WeightMapSource(&mut wr), ropts)
            .expect("build CPU reference")
            .with_ple_rows(Box::new(table(&c)))
    };

    // 6 staggered prompts -> exercises full batch of 4 AND partial batch of 2 (2 idle slots).
    let lens = [7usize, 15, 3, 28, 12, 21];
    let prompts: Vec<(u64, Vec<u32>)> = lens
        .iter()
        .enumerate()
        .map(|(i, &len)| {
            let toks: Vec<u32> = (0..len).map(|j| ((i * 7 + j * 3 + 1) % 30) as u32).collect();
            (i as u64 + 1, toks)
        })
        .collect();
    let reqs: Vec<(u64, &[u32])> = prompts
        .iter()
        .map(|(id, toks)| (*id, toks.as_slice()))
        .collect();

    let got_prefill: HashMap<u64, Vec<f32>> = batched
        .prefill_slots_batched(&reqs)
        .expect("batched prefill")
        .into_iter()
        .collect();
    assert_eq!(got_prefill.len(), prompts.len());

    let mut refs: HashMap<u64, Qwen4ExpRunner> = HashMap::new();
    let mut next_tok: HashMap<u64, u32> = HashMap::new();
    for (id, p) in &prompts {
        let mut r = make_ref();
        let ref_logits = r.prefill_logits(p).expect("ref prefill");
        assert_logits_close(
            &format!("batched_prefill {device:?} host_embed={host_embed} seq={id}"),
            &got_prefill[id],
            &ref_logits,
            tol,
        );
        next_tok.insert(*id, argmax(&ref_logits));
        refs.insert(*id, r);
    }

    for step in 0..4usize {
        let items: Vec<(u64, u32)> = prompts.iter().map(|(id, _)| (*id, next_tok[id])).collect();
        let got_rows: HashMap<u64, Vec<f32>> = batched
            .decode_step_slots(&items)
            .expect("decode after batched prefill")
            .into_iter()
            .collect();
        for &(id, tok) in &items {
            let ref_logits = refs.get_mut(&id).unwrap().decode_logits(tok).unwrap();
            assert_logits_close(
                &format!("batched_prefill_dec {device:?} host_embed={host_embed} step={step} seq={id}"),
                &got_rows[&id],
                &ref_logits,
                tol,
            );
            next_tok.insert(id, argmax(&ref_logits));
        }
    }
}

#[test]
fn test_batched_prefill_parity_cpu() {
    run_batched_prefill_parity(cfg(), Device::Cpu, false, 64, 1e-4);
    run_batched_prefill_parity(cfg(), Device::Cpu, true, 64, 1e-4);
}

#[cfg(all(target_os = "macos", feature = "metal"))]
#[test]
fn test_batched_prefill_gdn128_hd256_parity_metal() {
    let mut c = cfg();
    c.ssm_state_size = 128;
    c.ssm_inner_size = 128 * c.ssm_time_step_rank;
    c.head_dim = 256;
    c.rope_dim_count = 64;
    c.rope_dim_sections = vec![16, 16, 0, 0];
    c.indexer_head_dim = 256;
    c.indexer_budget = 2048;
    run_batched_prefill_parity(c, Device::Metal, false, 96, 1e-3);
}

#[cfg(all(target_os = "macos", feature = "metal"))]
#[test]
fn test_batched_verify_gdn128_hd256_parity_metal() {
    use rlx_qwen4exp::batched::Qwen4BatchedVerifyRunner;

    let mut c = cfg();
    c.ssm_state_size = 128;
    c.ssm_inner_size = 128 * c.ssm_time_step_rank;
    c.head_dim = 256;
    c.rope_dim_count = 64;
    c.rope_dim_sections = vec![16, 16, 0, 0];
    c.indexer_head_dim = 256;
    c.indexer_budget = 2048;

    let max_batch = 4usize;
    let block_k = 4usize;
    let cap = 64usize;
    let tap_layers = [1usize, c.num_hidden_layers];
    let vocab = c.vocab_size;
    let tol = 1e-3f32;

    let mut w_ver = weights(&c);
    let mut verifier = Qwen4BatchedVerifyRunner::from_sources(
        c.clone(),
        &mut WeightMapSource(&mut w_ver),
        max_batch,
        block_k,
        cap,
        &tap_layers,
        false,
        false,
        Device::Metal,
    )
    .expect("build Qwen4BatchedVerifyRunner")
    .with_ple_rows(Box::new(table(&c)));

    // Single-sequence Metal verifier as tap + logit oracle.
    let make_ref_ver = || {
        let mut wr = weights(&c);
        Qwen4BatchedVerifyRunner::from_sources(
            c.clone(),
            &mut WeightMapSource(&mut wr),
            1,
            block_k,
            cap,
            &tap_layers,
            false,
            false,
            Device::Metal,
        )
        .expect("build single-seq verify oracle")
        .with_ple_rows(Box::new(table(&c)))
    };

    // 3 active sequences (leaving slot 3 completely idle) with staggered prompt lengths.
    let prompts: Vec<(u64, Vec<u32>)> = vec![
        (10, vec![1, 4, 7, 2, 9]),
        (20, vec![3, 8, 5]),
        (30, vec![6, 2, 11, 14, 1, 17, 4]),
    ];

    let mut ref_cpu: HashMap<u64, Qwen4ExpRunner> = HashMap::new();
    let mut ref_ver: HashMap<u64, Qwen4BatchedVerifyRunner> = HashMap::new();
    for (id, p) in &prompts {
        let mut w_cpu = weights(&c);
        let mut ropts = RunnerOptions::new(Device::Cpu);
        ropts.cap = cap;
        ropts.scan = Some(rlx_qwen4exp::decode::ScanState::Portable);
        let mut r = Qwen4ExpRunner::from_source(c.clone(), &mut WeightMapSource(&mut w_cpu), ropts)
            .expect("build CPU ref")
            .with_ple_rows(Box::new(table(&c)));
        let _ = r.prefill_logits(p).expect("cpu ref prefill");
        let snap = r.export_session().expect("export session");
        verifier
            .seed_slot_from_snapshot(*id, &snap)
            .expect("seed batched verify slot");
        let mut rv = make_ref_ver();
        rv.seed_slot_from_snapshot(*id, &snap)
            .expect("seed oracle verify slot");
        ref_cpu.insert(*id, r);
        ref_ver.insert(*id, rv);
    }

    // 3 speculative verify rounds with differing per-slot accepted lengths (`keep`):
    // round 0: [0, 2, 3], round 1: [2, 0, 1], round 2: [3, 1, 2]
    let rounds: Vec<Vec<(u64, Vec<u32>, usize)>> = vec![
        vec![
            (10, vec![5, 12, 13, 14], 0),
            (20, vec![9, 10, 11, 12], 2),
            (30, vec![3, 4, 5, 6], 3),
        ],
        vec![
            (10, vec![15, 16, 17, 18], 2),
            (20, vec![13, 14, 15], 0),
            (30, vec![7, 8, 9, 10], 1),
        ],
        vec![
            (10, vec![19, 20, 21, 22], 3),
            (20, vec![16, 17, 18, 19], 1),
            (30, vec![11, 12, 13], 2),
        ],
    ];

    for (ri, r) in rounds.iter().enumerate() {
        let items: Vec<(u64, &[u32])> = r
            .iter()
            .map(|(id, toks, _)| (*id, toks.as_slice()))
            .collect();
        let commits: Vec<(u64, usize)> = r.iter().map(|(id, _, keep)| (*id, *keep)).collect();
        let got: HashMap<u64, _> = verifier
            .verify_step_slots(&items)
            .expect("batched verify step")
            .into_iter()
            .collect();

        for (id, toks, keep) in r {
            let rv = ref_ver.get_mut(id).unwrap();
            let want_v = rv
                .verify_step_slots(&[(*id, toks.as_slice())])
                .expect("oracle verify step")
                .pop()
                .unwrap()
                .1;
            let gv = &got[id];
            assert_eq!(gv.real, toks.len());
            assert_logits_close(
                &format!("verify_vs_oracle round={ri} seq={id}"),
                &gv.logits_or_toks,
                &want_v.logits_or_toks,
                tol,
            );
            let tap_err = gv
                .taps
                .iter()
                .zip(&want_v.taps)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                tap_err <= tol,
                "verify taps mismatch round={ri} seq={id}: max_abs={tap_err:.3e}"
            );
            rv.commit_verify_slots(&[(*id, *keep)])
                .expect("oracle commit");

            // Check committed prefix logits against sequential CPU decode_logits.
            let cpu_r = ref_cpu.get_mut(id).unwrap();
            for t in 0..(*keep + 1) {
                let cpu_logits = cpu_r.decode_logits(toks[t]).expect("cpu decode");
                let row = &gv.logits_or_toks[t * vocab..(t + 1) * vocab];
                assert_logits_close(
                    &format!("verify_vs_cpu round={ri} seq={id} t={t}"),
                    row,
                    &cpu_logits,
                    tol,
                );
            }
        }
        verifier
            .commit_verify_slots(&commits)
            .expect("batched verify commit");
    }
}
