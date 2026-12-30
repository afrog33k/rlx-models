use std::collections::HashMap;

use rlx_core::flow_util::WeightMapSource;
use rlx_core::weight_map::WeightMap;
use rlx_qwen4exp::config::{PleHash, Qwen4ExpConfig};
use rlx_qwen4exp::decode::ScanState;
use rlx_qwen4exp::ple::DensePleTable;
use rlx_qwen4exp::runner::{Qwen4ExpRunner, RunnerOptions};
use rlx_qwen4exp::synth;
use rlx_runtime::Device;
use rlx_runtime::lm::SnapshotWireFormat;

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

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "length mismatch: {} vs {}", a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn assert_vec_close(label: &str, a: &[f32], b: &[f32], tol: f32) {
    let diff = max_abs_diff(a, b);
    assert!(
        diff <= tol,
        "{label}: max_abs_diff={diff} exceeds tol={tol} (len={})",
        a.len()
    );
}

#[test]
fn prefill_only_inplace_matches_portable_across_exact_partial_and_reset() {
    let cfg = synth::tiny_config(128);

    let mut base_dec = target_weights(&cfg);
    let mut base_pre = target_weights(&cfg);
    let mut base_opts = RunnerOptions::new(Device::Cpu)
        .prefill_chunk(4)
        .short_prefill_max(1)
        .tap_layers(vec![1])
        .tap_window(16);
    base_opts.cap = 64;
    base_opts.scan = Some(ScanState::Portable);
    let mut baseline = Qwen4ExpRunner::from_sources(
        cfg.clone(),
        &mut WeightMapSource(&mut base_dec),
        &mut WeightMapSource(&mut base_pre),
        base_opts,
    )
    .expect("build portable baseline runner")
    .with_ple_rows(Box::new(ple_table(&cfg)));

    let mut cand_pre = target_weights(&cfg);
    let mut cand_opts = RunnerOptions::new(Device::Cpu)
        .prefill_chunk(4)
        .prefill_only(true)
        .tap_layers(vec![1])
        .tap_window(16);
    cand_opts.cap = 64;
    cand_opts.scan = Some(ScanState::InPlace);
    let mut candidate =
        Qwen4ExpRunner::from_source(cfg.clone(), &mut WeightMapSource(&mut cand_pre), cand_opts)
            .expect("build prefill-only inplace candidate runner")
            .with_ple_rows(Box::new(ple_table(&cfg)));

    assert!(candidate.supports_session_snapshot());
    let err = candidate
        .decode_logits(1)
        .expect_err("decode must fail on prefill-only runner");
    assert!(
        err.to_string().contains("prefill-only"),
        "unexpected decode error: {err}"
    );

    let prompts: [&[u32]; 2] = [
        // Exact multiple of chunk=4 (8 tokens = 2 chunks)
        &[5, 19, 3, 42, 11, 27, 8, 31],
        // Partial chunk with 2 padded slots (6 tokens = 2 chunks)
        &[7, 13, 29, 2, 17, 23],
    ];

    for (idx, prompt) in prompts.iter().enumerate() {
        baseline.reset().expect("reset baseline");
        candidate.reset().expect("reset candidate");

        let base_logits = baseline.prefill_logits(prompt).expect("baseline prefill");
        let cand_logits = candidate.prefill_logits(prompt).expect("candidate prefill");
        assert_vec_close(&format!("prompt[{idx}] logits"), &cand_logits, &base_logits, 1e-5);

        let base_snap = baseline.export_session().expect("baseline snapshot");
        let cand_snap = candidate.export_session().expect("candidate snapshot");

        assert_eq!(cand_snap.tokens, base_snap.tokens);
        assert_eq!(cand_snap.kv.past_len, base_snap.kv.past_len);
        assert_eq!(cand_snap.kv.layers_k.len(), base_snap.kv.layers_k.len());
        for (li, (ck, bk)) in cand_snap
            .kv
            .layers_k
            .iter()
            .zip(base_snap.kv.layers_k.iter())
            .enumerate()
        {
            assert_vec_close(&format!("prompt[{idx}] kv.k[{li}]"), ck, bk, 1e-5);
        }
        for (li, (cv, bv)) in cand_snap
            .kv
            .layers_v
            .iter()
            .zip(base_snap.kv.layers_v.iter())
            .enumerate()
        {
            assert_vec_close(&format!("prompt[{idx}] kv.v[{li}]"), cv, bv, 1e-5);
        }

        let base_extra = base_snap.extra.as_ref().expect("baseline extra");
        let cand_extra = cand_snap.extra.as_ref().expect("candidate extra");
        assert_eq!(cand_extra.scalars, base_extra.scalars);
        assert_eq!(cand_extra.u32_vecs, base_extra.u32_vecs);

        let base_map: HashMap<&str, &[f32]> = base_extra
            .tensors
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_slice()))
            .collect();
        let cand_map: HashMap<&str, &[f32]> = cand_extra
            .tensors
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_slice()))
            .collect();
        assert_eq!(cand_map.len(), base_map.len());
        for (name, bval) in &base_map {
            let cval = cand_map
                .get(name)
                .unwrap_or_else(|| panic!("missing extra tensor {name}"));
            assert_vec_close(&format!("prompt[{idx}] extra[{name}]"), cval, bval, 1e-5);
        }

        let mut wire_base = Vec::new();
        let mut wire_cand = Vec::new();
        let n_base = baseline
            .export_session_wire_into(SnapshotWireFormat::F32, &mut wire_base)
            .expect("baseline wire export");
        let n_cand = candidate
            .export_session_wire_into(SnapshotWireFormat::F32, &mut wire_cand)
            .expect("candidate wire export");
        assert_eq!(n_base, wire_base.len());
        assert_eq!(n_cand, wire_cand.len());
        assert_eq!(n_cand, n_base);
    }
}
