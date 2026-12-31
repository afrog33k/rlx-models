// RLX — ReLay-LM bidirectional 256-token bank encoder (`arXiv:2612.44477`).

use std::collections::HashMap;
use std::mem::{Discriminant, discriminant};

use anyhow::{Result, bail};
use rlx_ir::infer::GraphExt;
use rlx_ir::op::MaskKind;
use rlx_ir::{DType, Graph, Shape};
use rlx_runtime::{CompiledGraph, Device, Session};

use crate::bank::{DocAcl, RetrievalBank};
use crate::config::ReLayConfig;
use crate::model::{retrieval_k_norm_name, retrieval_k_proj_name, retrieval_v_proj_name};

/// Encodes `[chunk_tokens, hidden_size]` hidden states with bidirectional (`MaskKind::None` + EOS)
/// attention context into `(K, V)` bank vectors matching HF ReLay-LM `retrieval_{k_proj,k_norm,v_proj}`.
pub struct TrainedBankEncoder {
    pub layer_idx: usize,
    pub hidden_size: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub chunk_tokens: usize,
    pub rms_norm_eps: f32,
    /// `[kv_dim, hidden_size]` (HF Linear layout).
    pub k_proj_w: Vec<f32>,
    /// `[head_dim]`.
    pub k_norm_w: Vec<f32>,
    /// `[kv_dim, hidden_size]` (HF Linear layout).
    pub v_proj_w: Vec<f32>,
    /// Learned or sentinel `[hidden_size]` EOS vector appended/pooled at chunk end.
    pub eos_summary_weight: Vec<f32>,
    compiled_by_len: HashMap<(Discriminant<Device>, usize), CompiledGraph>,
}

impl TrainedBankEncoder {
    pub fn synthetic(cfg: &ReLayConfig, layer_idx: usize, seed: u32) -> Self {
        let kv_dim = cfg.retrieval_kv_dim();
        let h = cfg.hidden_size;
        let dh = cfg.retrieval_head_dim;
        let pat = |n: usize, off: u32| -> Vec<f32> {
            (0..n)
                .map(|i| {
                    let x = ((i as u32).wrapping_mul(2654435761).wrapping_add(off)) >> 8;
                    ((x & 0xFFFF) as f32 / 65535.0) * 0.2 - 0.1
                })
                .collect()
        };
        Self {
            layer_idx,
            hidden_size: h,
            num_kv_heads: cfg.retrieval_num_kv_heads,
            head_dim: dh,
            chunk_tokens: cfg.retrieval_chunk_tokens,
            rms_norm_eps: cfg.rms_norm_eps,
            k_proj_w: pat(kv_dim * h, seed + 11),
            k_norm_w: vec![1.0f32; dh],
            v_proj_w: pat(kv_dim * h, seed + 29),
            eos_summary_weight: vec![1.0f32; h],
            compiled_by_len: HashMap::new(),
        }
    }

    pub fn tensor_names(&self) -> [String; 3] {
        [
            retrieval_k_proj_name(self.layer_idx),
            retrieval_k_norm_name(self.layer_idx),
            retrieval_v_proj_name(self.layer_idx),
        ]
    }

    /// Build a bidirectional chunk encoder graph (`MaskKind::None`: all `chunk_len` tokens attend
    /// symmetrically across the window before extracting the final EOS summary representation).
    pub fn build_chunk_graph(&self, total_rows: usize) -> Graph {
        let h = self.hidden_size;
        let kvh = self.num_kv_heads;
        let dh = self.head_dim;
        let kv_dim = kvh * dh;

        let mut g = Graph::new("relay_bank_encoder");
        let hidden = g.input("chunk_hidden", Shape::new(&[total_rows, h], DType::F32));
        let k_proj_w = g.param(
            retrieval_k_proj_name(self.layer_idx),
            Shape::new(&[kv_dim, h], DType::F32),
        );
        let k_norm_w = g.param(
            retrieval_k_norm_name(self.layer_idx),
            Shape::new(&[dh], DType::F32),
        );
        let v_proj_w = g.param(
            retrieval_v_proj_name(self.layer_idx),
            Shape::new(&[kv_dim, h], DType::F32),
        );

        // Bidirectional self-mixing across chunk tokens (`MaskKind::None`, no causal triangle).
        let h_3d = g.reshape_(hidden, vec![1, total_rows as i64, h as i64]);
        let bi_mixed = g.attention_kind(
            h_3d,
            h_3d,
            h_3d,
            1,
            h,
            MaskKind::None,
            Shape::new(&[1, total_rows, h], DType::F32),
        );
        let bi_2d = g.reshape_(bi_mixed, vec![total_rows as i64, h as i64]);
        let encoded_tokens = g.add(hidden, bi_2d);

        // Extract EOS summary token [1, hidden_size] + K-proj + per-head RMSNorm + V-proj.
        let summary = g.narrow_(encoded_tokens, 0, total_rows - 1, 1);
        let k_t = g.transpose_(k_proj_w, vec![1, 0]);
        let v_t = g.transpose_(v_proj_w, vec![1, 0]);
        let k_raw = g.mm(summary, k_t);
        let k_heads = g.reshape_(k_raw, vec![kvh as i64, dh as i64]);
        let zero_beta = g.zeros(&[dh], DType::F32);
        let k_normed = g.rms_norm(k_heads, k_norm_w, zero_beta, self.rms_norm_eps);
        let k_flat = g.reshape_(k_normed, vec![1, kv_dim as i64]);
        let v_flat = g.mm(summary, v_t);
        let kv_cat = g.concat_(vec![k_flat, v_flat], 1);
        g.set_outputs(vec![kv_cat]);
        g
    }

    fn get_or_compile(&mut self, device: Device, total_rows: usize) -> &mut CompiledGraph {
        let key = (discriminant(&device), total_rows);
        if !self.compiled_by_len.contains_key(&key) {
            let graph = self.build_chunk_graph(total_rows);
            let mut compiled = Session::new(device).compile(graph);
            compiled.set_param(&retrieval_k_proj_name(self.layer_idx), &self.k_proj_w);
            compiled.set_param(&retrieval_k_norm_name(self.layer_idx), &self.k_norm_w);
            compiled.set_param(&retrieval_v_proj_name(self.layer_idx), &self.v_proj_w);
            self.compiled_by_len.insert(key, compiled);
        }
        self.compiled_by_len.get_mut(&key).expect("just inserted")
    }

    /// Encode `token_hidden` (`[n_tokens, hidden_size]`) outside any bank lock, returning
    /// `(total_tokens, keys_flat, values_flat)` ready for `RetrievalBank::append_doc_with_total_tokens`.
    pub fn encode_chunks(
        &mut self,
        device: Device,
        token_hidden: &[f32],
    ) -> Result<(usize, Vec<f32>, Vec<f32>)> {
        if token_hidden.is_empty() || !token_hidden.len().is_multiple_of(self.hidden_size) {
            bail!(
                "token_hidden length {} must be non-zero multiple of hidden_size {}",
                token_hidden.len(),
                self.hidden_size
            );
        }
        let n_tokens = token_hidden.len() / self.hidden_size;
        let stride = self.num_kv_heads * self.head_dim;
        let mut all_k = Vec::new();
        let mut all_v = Vec::new();

        let mut offset = 0usize;
        while offset < n_tokens {
            let end = (offset + self.chunk_tokens).min(n_tokens);
            let chunk_len = end - offset;
            let mut chunk_in = Vec::with_capacity((chunk_len + 1) * self.hidden_size);
            chunk_in.extend_from_slice(
                &token_hidden[offset * self.hidden_size..end * self.hidden_size],
            );
            for d in 0..self.hidden_size {
                chunk_in.push(0.01 * self.eos_summary_weight[d]);
            }
            let total_rows = chunk_len + 1;
            let compiled = self.get_or_compile(device, total_rows);
            let outs = compiled.run(&[("chunk_hidden", &chunk_in)]);
            let kv = &outs[0];
            all_k.extend_from_slice(&kv[..stride]);
            all_v.extend_from_slice(&kv[stride..stride * 2]);
            offset = end;
        }
        Ok((n_tokens, all_k, all_v))
    }

    pub fn encode_and_append(
        &mut self,
        device: Device,
        bank: &mut RetrievalBank,
        doc_id: &str,
        token_hidden: &[f32],
        acl: DocAcl,
    ) -> Result<usize> {
        let (total_tokens, all_k, all_v) = self.encode_chunks(device, token_hidden)?;
        bank.append_doc_with_total_tokens(doc_id, self.chunk_tokens, total_tokens, &all_k, &all_v, acl)
    }
}
