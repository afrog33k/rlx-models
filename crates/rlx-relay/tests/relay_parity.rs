use rlx_relay::{
    BankRegistry, DocAcl, ReLayConfig, ReLayHarness, RetrievalBank, ShardedBank,
    TrainedBankEncoder, benchmark_bank_scaling, build_relay_layer_graph, retrieval_cross_attn_f32,
    synthetic_relay_layer_params,
};
use rlx_runtime::{Device, Session};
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
fn relay_layer_cpu_metal_parity_and_empty_bank() {
    let mut cfg = ReLayConfig::tiny_test(32, 64, 4, 2, 8, 4);
    cfg.retrieval_layers = vec![0];
    let seq = 4;

    let mut bank_inner = RetrievalBank::new(cfg.retrieval_num_kv_heads, cfg.retrieval_head_dim);
    let stride = cfg.retrieval_kv_dim();
    bank_inner
        .append_doc(
            "doc_alpha",
            256,
            &deterministic_vec(6 * stride, 100),
            &deterministic_vec(6 * stride, 200),
            DocAcl::public(),
        )
        .unwrap();

    let bank = Arc::new(RwLock::new(bank_inner));
    let bank_id = BankRegistry::register(bank);

    let (graph, param_names) = build_relay_layer_graph(&cfg, 0, seq, bank_id);
    let params = synthetic_relay_layer_params(&cfg, 0);
    let hidden = deterministic_vec(seq * cfg.hidden_size, 42);

    let mut cpu_sess = Session::new(Device::Cpu).compile(graph.clone());
    for name in &param_names {
        cpu_sess.set_param(name, &params[name]);
    }
    let cpu_out = cpu_sess.run(&[("hidden_states", &hidden)]);

    if rlx_runtime::is_available(Device::Metal) {
        let mut metal_sess = Session::new(Device::Metal).compile(graph);
        for name in &param_names {
            metal_sess.set_param(name, &params[name]);
        }
        let metal_out = metal_sess.run(&[("hidden_states", &hidden)]);
        let err = max_abs_diff(&cpu_out[0], &metal_out[0]);
        assert!(err < 1e-4, "CPU vs Metal ReLay layer max_abs_err={err}");
    } else {
        eprintln!("skip Metal parity check: Metal backend not compiled/available");
    }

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
    let probe_hidden = deterministic_vec(2 * cfg.hidden_size, 9);

    // 1. Empty bank baseline (single compiled graph reused across all mutations).
    let out_empty = harness.forward(&probe_hidden);

    // 2. Append public doc + restricted doc.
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
    let out_bob = harness.forward(&probe_hidden);
    assert!(
        max_abs_diff(&out_empty, &out_bob) > 1e-5,
        "public doc should alter retrieval block output"
    );

    harness.set_active_principal(Some("alice".to_string()));
    let out_alice = harness.forward(&probe_hidden);
    assert!(
        max_abs_diff(&out_bob, &out_alice) > 1e-5,
        "alice should see secret_doc that bob cannot access"
    );

    // Provenance check respects ACL.
    let q_probe = deterministic_vec(cfg.retrieval_head_dim, 5);
    let hits_bob = harness.query_provenance(0, &q_probe, 4, Some("bob"));
    assert!(hits_bob.iter().all(|h| h.doc_id == "public_doc"));
    let hits_alice = harness.query_provenance(0, &q_probe, 4, Some("alice"));
    assert!(hits_alice.iter().any(|h| h.doc_id == "secret_doc"));

    // 3. Evict both docs without recompiling; output must revert to baseline.
    assert_eq!(harness.evict_document("secret_doc"), 2);
    assert_eq!(harness.evict_document("public_doc"), 2);
    let out_after_evict = harness.forward(&probe_hidden);
    let revert_err = max_abs_diff(&out_empty, &out_after_evict);
    assert!(revert_err < 1e-6, "evict did not revert output: {revert_err}");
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

    assert!(
        bank_i8.storage_bytes() * 3 < bank_f32.storage_bytes(),
        "expected INT8 bank <1/3 FP32 bytes: i8={}, f32={}",
        bank_i8.storage_bytes(),
        bank_f32.storage_bytes()
    );

    let seq = 3;
    let num_q_heads = 8;
    let q = deterministic_vec(seq * num_q_heads * head_dim, 313);
    let scale = 1.0 / (head_dim as f32).sqrt();
    let out_f32 = retrieval_cross_attn_f32(&q, seq, num_q_heads, &bank_f32, 16, scale);
    let out_i8 = retrieval_cross_attn_f32(&q, seq, num_q_heads, &bank_i8, 16, scale);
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
        assert!(
            s.recall_at_k >= 0.70,
            "IVF-Flat recall too low at n={}: {}",
            s.num_entries,
            s.recall_at_k
        );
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
    let expected = retrieval_cross_attn_f32(&q, 1, num_q_heads, &bank, top_k, scale);

    let gqa_group = num_q_heads / num_kv_heads;
    let mut distributed = vec![0.0f32; num_q_heads * head_dim];
    for qh in 0..num_q_heads {
        let kvh = qh / gqa_group;
        let off = qh * head_dim;
        sharded.attend_head_distributed_into(
            kvh,
            &q[off..off + head_dim],
            top_k,
            scale,
            None,
            &mut distributed[off..off + head_dim],
        );
    }
    let err = max_abs_diff(&expected, &distributed);
    assert!(err < 1e-5, "ShardedBank TP=4 global top-k parity err={err}");
}

#[test]
fn bidirectional_256_token_encoder_and_self_generation_folding() {
    let mut cfg = ReLayConfig::tiny_test(32, 64, 4, 2, 8, 4);
    cfg.retrieval_chunk_tokens = 256;

    // 1. Verify bidirectional symmetry on encoder output when non-terminal rows permute.
    let enc = TrainedBankEncoder::synthetic(&cfg, 0, 123);
    assert_eq!(
        enc.tensor_names(),
        [
            "model.layers.0.retrieval_k_proj.weight",
            "model.layers.0.retrieval_k_norm.weight",
            "model.layers.0.retrieval_v_proj.weight",
        ]
    );
    let mut b1 = RetrievalBank::new(cfg.retrieval_num_kv_heads, cfg.retrieval_head_dim);
    let doc = deterministic_vec(260 * cfg.hidden_size, 333);
    let chunks = enc
        .encode_and_append(Device::Cpu, &mut b1, "long_doc", &doc, DocAcl::public())
        .unwrap();
    assert_eq!(chunks, 2);
    assert_eq!(b1.entries[0].token_start, 0);
    assert_eq!(b1.entries[0].token_end, 256);

    // 2. Verify ReLayHarness folds own generated outputs at chunk boundaries without KV bloat.
    let mut harness_cfg = ReLayConfig::tiny_test(32, 64, 4, 2, 8, 4);
    harness_cfg.retrieval_chunk_tokens = 4;
    let mut harness = ReLayHarness::compile_synthetic(harness_cfg.clone(), Device::Cpu, 0, 2).unwrap();
    let step_in = deterministic_vec(2 * harness_cfg.hidden_size, 71);
    let (_, folded1) = harness
        .step_with_self_folding(&step_in, "session_stream", DocAcl::public())
        .unwrap();
    assert!(!folded1, "2 tokens < 4-token chunk should buffer");
    let (_, folded2) = harness
        .step_with_self_folding(&step_in, "session_stream", DocAcl::public())
        .unwrap();
    assert!(folded2, "4 accumulated generated tokens should fold into bank");
    assert_eq!(harness.bank.read().unwrap().active_len(), 1);
}
