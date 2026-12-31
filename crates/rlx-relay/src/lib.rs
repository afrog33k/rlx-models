// RLX — Retrieval Layers (ReLay-LM, arXiv:2612.44477, rohunagrawal/retrieval-layers).
//
// Native end-to-end sparse retrieval block embedded inside LLM transformer layers:
// - `OP_RETRIEVAL_BANK_READ` ("rlx.retrieval_bank_read") registered as `OpExtension` + `CpuKernel`
//   (automatic Metal fallback via `rlx-metal` `OnnxHostDelegate`)
// - `RetrievalBank` supporting dynamic `append_doc`, `evict_doc`, ACL filtering, provenance,
//   INT8 symmetric rowwise compression, IVF-Flat ANN + exact rerank, and `ShardedBank` TP merge
// - `TrainedBankEncoder` with bidirectional 256-token EOS chunk encoding
// - Multi-layer Qwen3 + RoPE + RetrievalBlock graphs (`build_relay_model_graph`) & offline safetensors loader
// - `ReLayHarness` for zero-recompile graph execution and self-generation chunk folding

pub mod bank;
pub mod config;
pub mod encoder;
pub mod harness;
pub mod model;
pub mod op;

pub use bank::{
    BankEntry, BankRegistry, DocAcl, IvfIndex, ProvenanceHit, QuantizedVec, RetrievalBank,
    ShardedBank,
};
pub use config::{Qwen3Config, ReLayConfig, RetrievalPosition};
pub use encoder::TrainedBankEncoder;
pub use harness::{BankScaleSample, ReLayHarness, benchmark_bank_scaling};
pub use model::{
    build_relay_layer_graph, build_relay_model_graph, compute_rope_tables, load_safetensors_f32,
    reference_relay_layer_f32, retrieval_k_norm_name, retrieval_k_proj_name,
    retrieval_layernorm_name, retrieval_o_proj_name, retrieval_q_norm_name, retrieval_q_proj_name,
    retrieval_v_proj_name, synthetic_relay_layer_params, synthetic_relay_model_params,
};
pub use op::{
    OP_RETRIEVAL_BANK_READ, RetrievalBankReadAttrs, ensure_retrieval_bank_op_registered,
    retrieval_cross_attn_f32, retrieval_cross_attn_into, validate_gqa_geometry,
};
