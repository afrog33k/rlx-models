use half::bf16;
use rlx_relay::{
    BankRegistry, DocAcl, ReLayConfig, ReLayHarness, RetrievalBank, ShardedBank,
    TrainedBankEncoder, benchmark_bank_scaling, build_relay_layer_graph, build_relay_model_graph,
    compute_rope_tables, load_safetensors_f32, reference_relay_layer_f32, retrieval_cross_attn_f32,
    retrieval_cross_attn_into, synthetic_relay_layer_params, synthetic_relay_model_params,
    validate_gqa_geometry,
};
use rlx_runtime::{Device, Session};
use safetensors::tensor::TensorView;
use safetensors::{Dtype as StDtype, serialize};
use std::collections::HashMap;
use std::sync::{Arc, RwLock};

fn deterministic_vec(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let x = ((i + seed).wrapping_mul(1103515245).wrapping_add(12345)) >> 16;
            ((x & 0x7FFF) as f32 / 32767.0) - 0.5
        })
        .collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn relay_layer_cpu_metal_parity_empty_bank_and_multilayer_safetensors() {
    let mut cfg = ReLayConfig::tiny_test(32, 64, 4, 2, 8, 4);
    cfg.retrieval_layers = vec![0];
    let seq = 4;

    // 1. Validate checked GQA geometry errors (no panics / no div-by-zero).
    assert!(validate_gqa_geometry(6, 4, 8, 48).is_err());
    assert!(validate_gqa_geometry(4, 0, 8, 32).is_err());
    let zero_bank = RetrievalBank::new(0, 8);
    let mut dummy_out = vec![0.0f32; 32];
    assert!(retrieval_cross_attn_into(&zero_bank, &dummy_out.clone(), 1, 4, 2, 1.0, &mut dummy_out).is_err());

    let empty_bank = RetrievalBank::new(cfg.retrieval_num_kv_heads, cfg.retrieval_head_dim);
    assert!(empty_bank.try_query_head_topk(99, &[0.0; 8], 4, None).is_err());

    // 2. Single-layer parity: Empty bank vs populated bank, scalar oracle vs CPU vs Metal.
    let bank = Arc::new(RwLock::new(empty_bank));
    let bank_id = BankRegistry::register(bank.clone());
    let (graph, param_names) = build_relay_layer_graph(&cfg, 0, seq, bank_id);
    let params = synthetic_relay_layer_params(&cfg, 0);
    let hidden = deterministic_vec(seq * cfg.hidden_size, 42);
    let (rope_cos, rope_sin) = compute_rope_tables(seq, cfg.head_dim, cfg.rope_theta);

    let mut cpu_sess = Session::new(Device::Cpu).compile(graph.clone());
    for name in &param_names {
        cpu_sess.set_param(name, &params[name]);
    }
    let cpu_empty = cpu_sess.run(&[
        ("hidden_states", &hidden),
        ("rope_cos", &rope_cos),
        ("rope_sin", &rope_sin),
    ]);
    let oracle_empty = reference_relay_layer_f32(
        &cfg,
        0,
        &params,
        &hidden,
        &rope_cos,
        &rope_sin,
        seq,
        Some(&bank.read().unwrap()),
    )
    .unwrap();
    let empty_err = max_abs_diff(&cpu_empty[0], &oracle_empty);
    assert!(empty_err < 1e-4, "CPU vs oracle (empty bank) err={empty_err}");

    let stride = cfg.retrieval_kv_dim();
    bank.write()
        .unwrap()
        .append_doc(
            "doc_alpha",
            256,
            &deterministic_vec(6 * stride, 100),
            &deterministic_vec(6 * stride, 200),
            DocAcl::public(),
        )
        .unwrap();

    let cpu_pop = cpu_sess.run(&[
        ("hidden_states", &hidden),
        ("rope_cos", &rope_cos),
        ("rope_sin", &rope_sin),
    ]);
    let oracle_pop = reference_relay_layer_f32(
        &cfg,
        0,
        &params,
        &hidden,
        &rope_cos,
        &rope_sin,
        seq,
        Some(&bank.read().unwrap()),
    )
    .unwrap();
    let pop_err = max_abs_diff(&cpu_pop[0], &oracle_pop);
    assert!(pop_err < 1e-4, "CPU vs oracle (populated bank) err={pop_err}");
    assert!(max_abs_diff(&cpu_empty[0], &cpu_pop[0]) > 1e-5);

    if rlx_runtime::is_available(Device::Metal) {
        let mut metal_sess = Session::new(Device::Metal).compile(graph);
        for name in &param_names {
            metal_sess.set_param(name, &params[name]);
        }
        let metal_pop = metal_sess.run(&[
            ("hidden_states", &hidden),
            ("rope_cos", &rope_cos),
            ("rope_sin", &rope_sin),
        ]);
        let metal_err = max_abs_diff(&cpu_pop[0], &metal_pop[0]);
        assert!(metal_err < 1e-4, "CPU vs Metal ReLay layer max_abs_err={metal_err}");
    } else {
        eprintln!("skip Metal parity check: Metal backend not compiled/available");
    }

    // 3. Multi-layer Qwen3 + ReLay-LM trunk + BF16 safetensors roundtrip (offline).
    let mut model_cfg = ReLayConfig::tiny_test(32, 64, 4, 2, 8, 4);
    model_cfg.num_hidden_layers = 2;
    model_cfg.retrieval_layers = vec![1];
    let mut bank_map = HashMap::new();
    bank_map.insert(1usize, bank_id);
    let (m_graph, m_param_names) = build_relay_model_graph(&model_cfg, seq, &bank_map);
    let m_params = synthetic_relay_model_params(&model_cfg);

    let bf16_storage: Vec<(String, Vec<u8>, Vec<usize>)> = m_param_names
        .iter()
        .map(|n| {
            let v = &m_params[n];
            let bytes: Vec<u8> = v.iter().flat_map(|&x| bf16::from_f32(x).to_le_bytes()).collect();
            (n.clone(), bytes, vec![v.len()])
        })
        .collect();
    let views: Vec<(&str, TensorView<'_>)> = bf16_storage
        .iter()
        .map(|(n, b, s)| (n.as_str(), TensorView::new(StDtype::BF16, s.clone(), b).unwrap()))
        .collect();
    let st_bytes = serialize(views, None).unwrap();
    let loaded = load_safetensors_f32(&st_bytes, Some(&m_param_names)).unwrap();
    for name in &m_param_names {
        let orig = &m_params[name];
        let rt = &loaded[name];
        assert_eq!(rt.len(), orig.len());
        assert!(max_abs_diff(orig, rt) < 2e-3, "bf16 roundtrip drift for {name}");
    }

    let device = if rlx_runtime::is_available(Device::Metal) {
        Device::Metal
    } else {
        Device::Cpu
    };
    let mut m_sess = Session::new(device).compile(m_graph);
    for name in &m_param_names {
        m_sess.set_param(name, &loaded[name]);
    }
    let ids = [1.0f32, 3.0, 5.0, 7.0];
    let logits = m_sess.run(&[
        ("input_ids", &ids),
        ("rope_cos", &rope_cos),
        ("rope_sin", &rope_sin),
    ]);
    assert_eq!(logits[0].len(), seq * model_cfg.vocab_size);
    assert!(logits[0].iter().all(|x| x.is_finite()));

    BankRegistry::unregister(bank_id);
}

#[test]
fn dynamic_append_evict_acl_and_provenance_without_recompile() {
    let mut cfg = ReLayConfig::tiny_test(32, 64, 4, 2, 8, 4);
    cfg.retrieval_chunk_tokens = 4;

    let device = if rlx_runtime::is_available(Device::Metal) {
        Device::Metal
    } else {
        Device::Cpu
    };
    let mut harness = ReLayHarness::compile_synthetic(cfg.clone(), device, 0, 2).unwrap();
    assert!(harness.forward(&[0.0f32; 3]).is_err());
    let probe_hidden = deterministic_vec(2 * cfg.hidden_size, 9);

    let out_empty = harness.forward(&probe_hidden).unwrap();

    harness
        .ingest_document(
            "public_doc",
            &deterministic_vec(8 * cfg.hidden_size, 11),
            DocAcl::public(),
        )
        .unwrap();
    harness
        .ingest_document(
            "secret_doc",
            &deterministic_vec(8 * cfg.hidden_size, 99),
            DocAcl::for_principals(["alice"]),
        )
        .unwrap();

    harness.set_active_principal(Some("bob".to_string()));
    let out_bob = harness.forward(&probe_hidden).unwrap();
    assert!(max_abs_diff(&out_empty, &out_bob) > 1e-5);

    harness.set_active_principal(Some("alice".to_string()));
    let out_alice = harness.forward(&probe_hidden).unwrap();
    assert!(max_abs_diff(&out_bob, &out_alice) > 1e-5);

    let q_probe = deterministic_vec(cfg.retrieval_head_dim, 5);
    let hits_bob = harness.query_provenance(0, &q_probe, 4, Some("bob"));
    assert!(hits_bob.iter().all(|h| h.doc_id == "public_doc"));
    let hits_alice = harness.query_provenance(0, &q_probe, 4, Some("alice"));
    assert!(hits_alice.iter().any(|h| h.doc_id == "secret_doc"));

    assert_eq!(harness.evict_document("secret_doc"), 2);
    assert_eq!(harness.evict_document("public_doc"), 2);
    let out_after_evict = harness.forward(&probe_hidden).unwrap();
    assert!(max_abs_diff(&out_empty, &out_after_evict) < 1e-6);
}

#[test]
fn int8_rowwise_bank_accuracy_and_storage_reduction() {
    let num_kv_heads = 4;
    let head_dim = 16;
    let n_chunks = 64;
    let stride = num_kv_heads * head_dim;
    let keys = deterministic_vec(n_chunks * stride, 555);
    let vals = deterministic_vec(n_chunks * stride, 777);

    let mut bank_f32 = RetrievalBank::new(num_kv_heads, head_dim);
    bank_f32
        .append_doc("corpus", 256, &keys, &vals, DocAcl::public())
        .unwrap();

    let mut bank_i8 = RetrievalBank::new(num_kv_heads, head_dim).with_int8(true);
    bank_i8
        .append_doc("corpus", 256, &keys, &vals, DocAcl::public())
        .unwrap();

    assert!(bank_i8.storage_bytes() * 3 < bank_f32.storage_bytes());

    let seq = 3;
    let num_q_heads = 8;
    let q = deterministic_vec(seq * num_q_heads * head_dim, 313);
    let scale = 1.0 / (head_dim as f32).sqrt();
    let out_f32 = retrieval_cross_attn_f32(&q, seq, num_q_heads, &bank_f32, 16, scale).unwrap();
    let out_i8 = retrieval_cross_attn_f32(&q, seq, num_q_heads, &bank_i8, 16, scale).unwrap();
    let err = max_abs_diff(&out_f32, &out_i8);
    assert!(err < 1.5e-2, "INT8 vs FP32 retrieval max_abs_err={err}");
}

#[test]
fn ivf_flat_ann_recall_and_scaling_benchmark() {
    let samples = benchmark_bank_scaling(&[512, 2048, 8192], 2, 16, 16, 32, 12);
    for s in &samples {
        eprintln!(
            "relay bank_scale entries={:<5} flat={:.1}us ivf={:.1}us recall@16={:.3}",
            s.num_entries, s.flat_us_per_query, s.ivf_us_per_query, s.recall_at_k
        );
        assert!(s.recall_at_k >= 0.70);
    }
}

#[test]
fn sharded_tp_bank_global_topk_exact_parity() {
    let num_kv_heads = 4;
    let head_dim = 16;
    let num_q_heads = 8;
    let stride = num_kv_heads * head_dim;
    let mut bank = RetrievalBank::new(num_kv_heads, head_dim);
    bank.append_doc(
        "corpus",
        256,
        &deterministic_vec(80 * stride, 101),
        &deterministic_vec(80 * stride, 202),
        DocAcl::public(),
    )
    .unwrap();

    let sharded = ShardedBank::from_bank_round_robin(&bank, 4).unwrap();
    let q = deterministic_vec(num_q_heads * head_dim, 888);
    let top_k = 12;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let expected = retrieval_cross_attn_f32(&q, 1, num_q_heads, &bank, top_k, scale).unwrap();

    let gqa_group = num_q_heads / num_kv_heads;
    let mut distributed = vec![0.0f32; num_q_heads * head_dim];
    for qh in 0..num_q_heads {
        let kvh = qh / gqa_group;
        let off = qh * head_dim;
        sharded
            .attend_head_distributed_into(
                kvh,
                &q[off..off + head_dim],
                top_k,
                scale,
                None,
                &mut distributed[off..off + head_dim],
            )
            .unwrap();
    }
    let err = max_abs_diff(&expected, &distributed);
    assert!(err < 1e-5, "ShardedBank TP=4 global top-k parity err={err}");
}

#[test]
fn bidirectional_256_token_encoder_and_self_generation_folding() {
    let mut cfg = ReLayConfig::tiny_test(32, 64, 4, 2, 8, 4);
    cfg.retrieval_chunk_tokens = 256;

    // 1. Verify bidirectional symmetry (row-permutation invariance across non-EOS prefix)
    // and exact trailing chunk span `[256, 260)`.
    let mut enc = TrainedBankEncoder::synthetic(&cfg, 0, 123);
    assert_eq!(
        enc.tensor_names(),
        [
            "model.layers.0.retrieval_k_proj.weight",
            "model.layers.0.retrieval_k_norm.weight",
            "model.layers.0.retrieval_v_proj.weight",
        ]
    );
    let prefix = deterministic_vec(6 * cfg.hidden_size, 333);
    let mut permuted = vec![0.0f32; prefix.len()];
    let h = cfg.hidden_size;
    // Reverse prefix rows: a position-free bidirectional encoder sees the exact same multiset.
    for r in 0..6 {
        permuted[r * h..(r + 1) * h].copy_from_slice(&prefix[(5 - r) * h..(6 - r) * h]);
    }
    let (_, k_orig, v_orig) = enc.encode_chunks(Device::Cpu, &prefix).unwrap();
    let (_, k_perm, v_perm) = enc.encode_chunks(Device::Cpu, &permuted).unwrap();
    assert!(max_abs_diff(&k_orig, &k_perm) < 1e-5, "bidirectional prefix symmetry broke");
    assert!(max_abs_diff(&v_orig, &v_perm) < 1e-5, "bidirectional value symmetry broke");

    let mut b1 = RetrievalBank::new(cfg.retrieval_num_kv_heads, cfg.retrieval_head_dim);
    let doc = deterministic_vec(260 * cfg.hidden_size, 333);
    let chunks = enc
        .encode_and_append(Device::Cpu, &mut b1, "long_doc", &doc, DocAcl::public())
        .unwrap();
    assert_eq!(chunks, 2);
    assert_eq!((b1.entries[0].token_start, b1.entries[0].token_end), (0, 256));
    assert_eq!((b1.entries[1].token_start, b1.entries[1].token_end), (256, 260));

    // 2. Verify continuous ReLayHarness self-generation folding, flush remainder, and live retrieval.
    let mut harness_cfg = ReLayConfig::tiny_test(32, 64, 4, 2, 8, 4);
    harness_cfg.retrieval_chunk_tokens = 4;
    let mut harness = ReLayHarness::compile_synthetic(harness_cfg.clone(), Device::Cpu, 0, 2).unwrap();
    let step_in = deterministic_vec(2 * harness_cfg.hidden_size, 71);
    let (base_out, folded1) = harness
        .step_with_self_folding(&step_in, "session_stream", DocAcl::public())
        .unwrap();
    assert!(!folded1);
    let (_, folded2) = harness
        .step_with_self_folding(&step_in, "session_stream", DocAcl::public())
        .unwrap();
    assert!(folded2);
    let (_, folded3) = harness
        .step_with_self_folding(&step_in, "session_stream", DocAcl::public())
        .unwrap();
    assert!(!folded3);
    assert_eq!(harness.flush_self_generation("session_stream", DocAcl::public()).unwrap(), 1);

    let bank_guard = harness.bank.read().unwrap();
    assert_eq!(bank_guard.active_len(), 2);
    assert_eq!((bank_guard.entries[0].token_start, bank_guard.entries[0].token_end), (0, 4));
    assert_eq!((bank_guard.entries[1].token_start, bank_guard.entries[1].token_end), (4, 6));
    drop(bank_guard);

    let post_fold_out = harness.forward(&step_in).unwrap();
    assert!(max_abs_diff(&base_out, &post_fold_out) > 1e-5);
}
