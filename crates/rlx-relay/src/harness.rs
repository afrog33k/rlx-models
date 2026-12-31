// RLX — ReLay-LM runtime harness: zero-recompile doc ingest/evict, ACL switching,
// self-generation chunk folding into the RetrievalBank, and ANN scaling helper.

use std::sync::{Arc, RwLock};
use std::time::Instant;

use anyhow::{Result, bail};
use rlx_runtime::{CompiledGraph, Device, Session};

use crate::bank::{BankRegistry, DocAcl, ProvenanceHit, RetrievalBank};
use crate::config::ReLayConfig;
use crate::encoder::TrainedBankEncoder;
use crate::model::{
    build_relay_layer_graph, compute_rope_tables, synthetic_relay_layer_params,
};

struct BankRegGuard {
    id: u64,
    armed: bool,
}

impl BankRegGuard {
    fn new(id: u64) -> Self {
        Self { id, armed: true }
    }

    fn disarm(mut self) -> u64 {
        self.armed = false;
        self.id
    }
}

impl Drop for BankRegGuard {
    fn drop(&mut self) {
        if self.armed {
            BankRegistry::unregister(self.id);
        }
    }
}

pub struct ReLayHarness {
    pub cfg: ReLayConfig,
    pub device: Device,
    pub layer_idx: usize,
    pub seq_len: usize,
    pub bank_id: u64,
    pub bank: Arc<RwLock<RetrievalBank>>,
    pub encoder: TrainedBankEncoder,
    compiled: CompiledGraph,
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
    gen_buffer: Vec<f32>,
}

impl Drop for ReLayHarness {
    fn drop(&mut self) {
        BankRegistry::unregister(self.bank_id);
    }
}

impl ReLayHarness {
    /// Compile one ReLay layer graph against a persistent mutable `RetrievalBank`.
    pub fn compile_synthetic(
        cfg: ReLayConfig,
        device: Device,
        layer_idx: usize,
        seq_len: usize,
    ) -> Result<Self> {
        let mut bank_inner = RetrievalBank::new(cfg.retrieval_num_kv_heads, cfg.retrieval_head_dim)
            .with_int8(cfg.use_int8_bank);
        if cfg.ivf_nlist > 1 {
            bank_inner = bank_inner.with_ivf(cfg.ivf_nlist, cfg.ivf_nprobe);
        }
        let bank = Arc::new(RwLock::new(bank_inner));
        let guard = BankRegGuard::new(BankRegistry::register(bank.clone()));
        let (graph, param_names) = build_relay_layer_graph(&cfg, layer_idx, seq_len, guard.id);
        let mut compiled = Session::new(device).compile(graph);
        let params = synthetic_relay_layer_params(&cfg, layer_idx);
        for name in &param_names {
            if let Some(data) = params.get(name) {
                compiled.set_param(name, data);
            }
        }
        let bank_id = guard.disarm();
        let (rope_cos, rope_sin) = compute_rope_tables(seq_len, cfg.head_dim, cfg.rope_theta);
        let encoder = TrainedBankEncoder::synthetic(&cfg, layer_idx, 777);
        Ok(Self {
            cfg,
            device,
            layer_idx,
            seq_len,
            bank_id,
            bank,
            encoder,
            compiled,
            rope_cos,
            rope_sin,
            gen_buffer: Vec::new(),
        })
    }

    pub fn ingest_document(
        &mut self,
        doc_id: &str,
        token_hidden: &[f32],
        acl: DocAcl,
    ) -> Result<usize> {
        // Encode outside the write lock to avoid blocking concurrent readers during compile/run.
        let (total_tokens, keys, vals) = self.encoder.encode_chunks(self.device, token_hidden)?;
        let mut bank = self.bank.write().unwrap_or_else(|e| e.into_inner());
        let added = bank.append_doc_with_total_tokens(
            doc_id,
            self.cfg.retrieval_chunk_tokens,
            total_tokens,
            &keys,
            &vals,
            acl,
        )?;
        if self.cfg.ivf_nlist > 1 && bank.ivf.is_none() && bank.active_len() >= self.cfg.ivf_nlist {
            bank.rebuild_ivf_index();
        }
        Ok(added)
    }

    pub fn evict_document(&self, doc_id: &str) -> usize {
        self.bank
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .evict_doc(doc_id)
    }

    pub fn set_active_principal(&self, principal: Option<String>) {
        self.bank
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .set_active_principal(principal);
    }

    pub fn forward(&mut self, hidden_states: &[f32]) -> Result<Vec<f32>> {
        let expected = self.seq_len * self.cfg.hidden_size;
        if hidden_states.len() != expected {
            bail!(
                "hidden_states len {} != expected {} (seq_len={} * hidden_size={})",
                hidden_states.len(),
                expected,
                self.seq_len,
                self.cfg.hidden_size
            );
        }
        let outs = self.compiled.run(&[
            ("hidden_states", hidden_states),
            ("rope_cos", &self.rope_cos),
            ("rope_sin", &self.rope_sin),
        ]);
        Ok(outs.into_iter().next().unwrap_or_default())
    }

    /// Execute one layer pass while folding generated hidden tokens into a continuous
    /// `{doc_prefix}#self_gen` stream in `RetrievalBank` every `retrieval_chunk_tokens` tokens.
    pub fn step_with_self_folding(
        &mut self,
        step_hidden: &[f32],
        doc_prefix: &str,
        acl: DocAcl,
    ) -> Result<(Vec<f32>, bool)> {
        let out = self.forward(step_hidden)?;
        self.gen_buffer.extend_from_slice(&out);
        let chunk_elems = self.cfg.retrieval_chunk_tokens * self.cfg.hidden_size;
        let stream_doc = format!("{doc_prefix}#self_gen");
        let mut folded = false;
        while self.gen_buffer.len() >= chunk_elems {
            let chunk: Vec<f32> = self.gen_buffer.drain(..chunk_elems).collect();
            self.ingest_document(&stream_doc, &chunk, acl.clone())?;
            folded = true;
        }
        Ok((out, folded))
    }

    pub fn flush_self_generation(&mut self, doc_prefix: &str, acl: DocAcl) -> Result<usize> {
        if self.gen_buffer.is_empty() {
            return Ok(0);
        }
        let remainder: Vec<f32> = self.gen_buffer.drain(..).collect();
        let stream_doc = format!("{doc_prefix}#self_gen");
        self.ingest_document(&stream_doc, &remainder, acl)
    }

    pub fn query_provenance(
        &self,
        kv_head: usize,
        q_vec: &[f32],
        top_k: usize,
        principal: Option<&str>,
    ) -> Vec<ProvenanceHit> {
        self.bank
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .query_provenance(kv_head, q_vec, top_k, principal)
    }
}

#[derive(Debug, Clone)]
pub struct BankScaleSample {
    pub num_entries: usize,
    pub flat_us_per_query: f64,
    pub ivf_us_per_query: f64,
    pub recall_at_k: f32,
}

/// Measure flat vs IVF-Flat scaling across increasing bank sizes.
pub fn benchmark_bank_scaling(
    sizes: &[usize],
    num_kv_heads: usize,
    head_dim: usize,
    top_k: usize,
    ivf_nlist: usize,
    ivf_nprobe: usize,
) -> Vec<BankScaleSample> {
    let mut results = Vec::with_capacity(sizes.len());
    let stride = num_kv_heads * head_dim;
    let q: Vec<f32> = (0..head_dim)
        .map(|d| (((d * 13 + 5) % 97) as f32 / 97.0) - 0.5)
        .collect();

    for &n in sizes {
        let mut flat = RetrievalBank::new(num_kv_heads, head_dim);
        let keys: Vec<f32> = (0..n * stride)
            .map(|i| (((i * 31 + 7) % 251) as f32 / 251.0) - 0.5)
            .collect();
        let vals: Vec<f32> = (0..n * stride)
            .map(|i| (((i * 17 + 3) % 199) as f32 / 199.0) - 0.5)
            .collect();
        flat.append_doc("bench", 256, &keys, &vals, DocAcl::public())
            .unwrap();

        let mut ivf = flat.clone().with_ivf(ivf_nlist, ivf_nprobe);
        ivf.rebuild_ivf_index();

        let repeats = 25usize;
        let t0 = Instant::now();
        let mut exact_hits = Vec::new();
        for _ in 0..repeats {
            exact_hits = flat.query_head_topk(0, &q, top_k, None);
        }
        let flat_us = (t0.elapsed().as_secs_f64() * 1e6) / (repeats as f64);

        let t1 = Instant::now();
        let mut ivf_hits = Vec::new();
        for _ in 0..repeats {
            ivf_hits = ivf.query_head_topk(0, &q, top_k, None);
        }
        let ivf_us = (t1.elapsed().as_secs_f64() * 1e6) / (repeats as f64);

        let exact_set: std::collections::HashSet<usize> =
            exact_hits.iter().map(|&(idx, _)| idx).collect();
        let overlap = ivf_hits
            .iter()
            .filter(|&&(idx, _)| exact_set.contains(&idx))
            .count();
        let recall = overlap as f32 / (exact_hits.len().max(1) as f32);

        results.push(BankScaleSample {
            num_entries: n,
            flat_us_per_query: flat_us,
            ivf_us_per_query: ivf_us,
            recall_at_k: recall,
        });
    }
    results
}
