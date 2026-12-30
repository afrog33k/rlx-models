// RLX — Retrieval Layers (ReLay-LM, arXiv:2612.44477) configuration.

use serde::{Deserialize, Serialize};

pub use rlx_qwen3::Qwen3Config;

/// Placement of the sparse-attention `RetrievalBlock` relative to self-attention.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RetrievalPosition {
    /// Standard ReLay-LM placement: between `self_attn` and `post_attention_layernorm` + `mlp`.
    #[default]
    AfterAttention,
}

/// Configuration for a Qwen3 + ReLay-LM layer/model (`rohunagrawal/retrieval-layers`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReLayConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub vocab_size: usize,
    /// Indices of transformer layers carrying an active `RetrievalBlock`.
    pub retrieval_layers: Vec<usize>,
    pub retrieval_position: RetrievalPosition,
    /// Number of top-scoring bank entries fetched per query token per KV head.
    pub retrieval_top_k: usize,
    /// Document & self-generation chunk length in tokens (256 in ReLay-LM).
    pub retrieval_chunk_tokens: usize,
    pub retrieval_num_heads: usize,
    pub retrieval_num_kv_heads: usize,
    pub retrieval_head_dim: usize,
    /// Optional explicit attention scale; `None` uses `1.0 / sqrt(retrieval_head_dim)`.
    pub retrieval_scale: Option<f32>,
    /// Store bank keys/values in INT8 rowwise symmetric form for reduced host RAM.
    pub use_int8_bank: bool,
    /// Number of coarse IVF-Flat Voronoi lists per KV head (<=1 forces exact flat scan).
    pub ivf_nlist: usize,
    /// Number of nearest Voronoi lists probed during IVF search.
    pub ivf_nprobe: usize,
}

impl ReLayConfig {
    /// Default Qwen3-4B-compatible ReLay-LM preset matching `arXiv:2612.44477` defaults.
    pub fn qwen3_4b_preset() -> Self {
        Self {
            hidden_size: 2560,
            intermediate_size: 9728,
            num_hidden_layers: 36,
            num_attention_heads: 32,
            num_key_value_heads: 8,
            head_dim: 128,
            rms_norm_eps: 1e-6,
            vocab_size: 151_936,
            retrieval_layers: vec![18],
            retrieval_position: RetrievalPosition::AfterAttention,
            retrieval_top_k: 32,
            retrieval_chunk_tokens: 256,
            retrieval_num_heads: 32,
            retrieval_num_kv_heads: 8,
            retrieval_head_dim: 128,
            retrieval_scale: None,
            use_int8_bank: false,
            ivf_nlist: 64,
            ivf_nprobe: 8,
        }
    }

    /// Compact deterministic configuration for parity and runtime tests.
    pub fn tiny_test(
        hidden_size: usize,
        intermediate_size: usize,
        num_attention_heads: usize,
        num_key_value_heads: usize,
        head_dim: usize,
        top_k: usize,
    ) -> Self {
        Self {
            hidden_size,
            intermediate_size,
            num_hidden_layers: 2,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            rms_norm_eps: 1e-6,
            vocab_size: 64,
            retrieval_layers: vec![0],
            retrieval_position: RetrievalPosition::AfterAttention,
            retrieval_top_k: top_k,
            retrieval_chunk_tokens: 256,
            retrieval_num_heads: num_attention_heads,
            retrieval_num_kv_heads: num_key_value_heads,
            retrieval_head_dim: head_dim,
            retrieval_scale: None,
            use_int8_bank: false,
            ivf_nlist: 1,
            ivf_nprobe: 1,
        }
    }

    pub fn effective_scale(&self) -> f32 {
        self.retrieval_scale
            .unwrap_or_else(|| 1.0 / (self.retrieval_head_dim as f32).sqrt())
    }

    pub fn has_retrieval_layer(&self, layer_idx: usize) -> bool {
        self.retrieval_layers.contains(&layer_idx)
    }

    pub fn q_proj_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    pub fn kv_proj_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    pub fn retrieval_q_dim(&self) -> usize {
        self.retrieval_num_heads * self.retrieval_head_dim
    }

    pub fn retrieval_kv_dim(&self) -> usize {
        self.retrieval_num_kv_heads * self.retrieval_head_dim
    }
}
