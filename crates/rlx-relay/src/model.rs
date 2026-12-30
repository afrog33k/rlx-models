// RLX — ReLay-LM transformer layer with `RetrievalBlock` placed after self-attention
// (`model.layers.{L}.retrieval_{layernorm,q_proj,q_norm,o_proj}.weight`).

use std::collections::HashMap;

use rlx_ir::infer::GraphExt;
use rlx_ir::{DType, Graph, NodeId, Shape};

use crate::config::ReLayConfig;
use crate::op::{OP_RETRIEVAL_BANK_READ, RetrievalBankReadAttrs, ensure_retrieval_bank_op_registered};

pub fn retrieval_layernorm_name(layer: usize) -> String {
    format!("model.layers.{layer}.retrieval_layernorm.weight")
}

pub fn retrieval_q_proj_name(layer: usize) -> String {
    format!("model.layers.{layer}.retrieval_q_proj.weight")
}

pub fn retrieval_q_norm_name(layer: usize) -> String {
    format!("model.layers.{layer}.retrieval_q_norm.weight")
}

pub fn retrieval_o_proj_name(layer: usize) -> String {
    format!("model.layers.{layer}.retrieval_o_proj.weight")
}

pub fn retrieval_k_proj_name(layer: usize) -> String {
    format!("model.layers.{layer}.retrieval_k_proj.weight")
}

pub fn retrieval_k_norm_name(layer: usize) -> String {
    format!("model.layers.{layer}.retrieval_k_norm.weight")
}

pub fn retrieval_v_proj_name(layer: usize) -> String {
    format!("model.layers.{layer}.retrieval_v_proj.weight")
}

fn synthetic_pat(n: usize, seed: u32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = ((i as u32).wrapping_mul(2654435761).wrapping_add(seed)) >> 8;
            ((x & 0xFFFF) as f32 / 65535.0) - 0.5
        })
        .collect()
}

/// Deterministic parameter map matching Qwen3 + ReLay-LM HF tensor names.
pub fn synthetic_relay_layer_params(cfg: &ReLayConfig, layer: usize) -> HashMap<String, Vec<f32>> {
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let q_dim = cfg.q_proj_dim();
    let kv_dim = cfg.kv_proj_dim();
    let rq_dim = cfg.retrieval_q_dim();
    let s = 10 + (layer as u32) * 97;

    let mut params = HashMap::new();
    let specs = [
        (format!("model.layers.{layer}.input_layernorm.weight"), h, s + 1),
        (format!("model.layers.{layer}.self_attn.q_proj.weight"), q_dim * h, s + 2),
        (format!("model.layers.{layer}.self_attn.k_proj.weight"), kv_dim * h, s + 3),
        (format!("model.layers.{layer}.self_attn.v_proj.weight"), kv_dim * h, s + 4),
        (format!("model.layers.{layer}.self_attn.o_proj.weight"), h * q_dim, s + 5),
        (format!("model.layers.{layer}.self_attn.q_norm.weight"), cfg.head_dim, s + 6),
        (format!("model.layers.{layer}.self_attn.k_norm.weight"), cfg.head_dim, s + 7),
        (retrieval_layernorm_name(layer), h, s + 8),
        (retrieval_q_proj_name(layer), rq_dim * h, s + 9),
        (retrieval_q_norm_name(layer), cfg.retrieval_head_dim, s + 10),
        (retrieval_o_proj_name(layer), h * rq_dim, s + 11),
        (format!("model.layers.{layer}.post_attention_layernorm.weight"), h, s + 12),
        (format!("model.layers.{layer}.mlp.gate_proj.weight"), inter * h, s + 13),
        (format!("model.layers.{layer}.mlp.up_proj.weight"), inter * h, s + 14),
        (format!("model.layers.{layer}.mlp.down_proj.weight"), h * inter, s + 15),
    ];
    for (name, len, seed) in specs {
        let mut v = synthetic_pat(len, seed);
        for x in &mut v {
            *x *= 0.1;
        }
        params.insert(name, v);
    }
    params
}

fn per_head_rms_norm(
    g: &mut Graph,
    x_2d: NodeId,
    weight_1d: NodeId,
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    eps: f32,
) -> NodeId {
    let flat_heads = g.reshape_(x_2d, vec![(seq_len * num_heads) as i64, head_dim as i64]);
    let zero_beta = g.zeros(&[head_dim], DType::F32);
    let normed = g.rms_norm(flat_heads, weight_1d, zero_beta, eps);
    g.reshape_(normed, vec![seq_len as i64, (num_heads * head_dim) as i64])
}

/// Repeat GQA KV tensor `[seq, num_kv_heads * head_dim]` to `[seq, num_q_heads * head_dim]`.
fn repeat_kv_heads(
    g: &mut Graph,
    kv_2d: NodeId,
    seq_len: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
) -> NodeId {
    if num_q_heads == num_kv_heads {
        return kv_2d;
    }
    let group = num_q_heads / num_kv_heads;
    let reshaped = g.reshape_(kv_2d, vec![seq_len as i64, num_kv_heads as i64, 1, head_dim as i64]);
    let tiled = g.tile_(reshaped, vec![1, 1, group, 1]);
    g.reshape_(tiled, vec![seq_len as i64, (num_q_heads * head_dim) as i64])
}

/// Build one ReLay-LM transformer layer (`self_attn -> RetrievalBlock -> MLP`).
/// Returns `(graph, param_names_in_graph)`.
pub fn build_relay_layer_graph(
    cfg: &ReLayConfig,
    layer: usize,
    seq_len: usize,
    bank_id: u64,
) -> (Graph, Vec<String>) {
    ensure_retrieval_bank_op_registered();

    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let q_dim = cfg.q_proj_dim();
    let kv_dim = cfg.kv_proj_dim();
    let rq_dim = cfg.retrieval_q_dim();
    let dh = cfg.head_dim;
    let rdh = cfg.retrieval_head_dim;
    let eps = cfg.rms_norm_eps;

    let mut g = Graph::new(format!("relay_layer_{layer}"));
    let hidden = g.input("hidden_states", Shape::new(&[seq_len, h], DType::F32));

    let mut param_names = Vec::new();
    let mut add_param = |g: &mut Graph, name: String, dims: &[usize]| -> NodeId {
        param_names.push(name.clone());
        g.param(name, Shape::new(dims, DType::F32))
    };

    // 1. Causal Qwen3-style self-attention block.
    let in_ln_w = add_param(&mut g, format!("model.layers.{layer}.input_layernorm.weight"), &[h]);
    let q_w = add_param(&mut g, format!("model.layers.{layer}.self_attn.q_proj.weight"), &[q_dim, h]);
    let k_w = add_param(&mut g, format!("model.layers.{layer}.self_attn.k_proj.weight"), &[kv_dim, h]);
    let v_w = add_param(&mut g, format!("model.layers.{layer}.self_attn.v_proj.weight"), &[kv_dim, h]);
    let o_w = add_param(&mut g, format!("model.layers.{layer}.self_attn.o_proj.weight"), &[h, q_dim]);
    let qn_w = add_param(&mut g, format!("model.layers.{layer}.self_attn.q_norm.weight"), &[dh]);
    let kn_w = add_param(&mut g, format!("model.layers.{layer}.self_attn.k_norm.weight"), &[dh]);

    let zero_h = g.zeros(&[h], DType::F32);
    let normed = g.rms_norm(hidden, in_ln_w, zero_h, eps);

    let q_t = g.transpose_(q_w, vec![1, 0]);
    let k_t = g.transpose_(k_w, vec![1, 0]);
    let v_t = g.transpose_(v_w, vec![1, 0]);
    let o_t = g.transpose_(o_w, vec![1, 0]);

    let q_raw = g.mm(normed, q_t);
    let k_raw = g.mm(normed, k_t);
    let v_raw = g.mm(normed, v_t);

    let q_norm = per_head_rms_norm(&mut g, q_raw, qn_w, seq_len, cfg.num_attention_heads, dh, eps);
    let k_norm = per_head_rms_norm(&mut g, k_raw, kn_w, seq_len, cfg.num_key_value_heads, dh, eps);
    let k_rep = repeat_kv_heads(&mut g, k_norm, seq_len, cfg.num_attention_heads, cfg.num_key_value_heads, dh);
    let v_rep = repeat_kv_heads(&mut g, v_raw, seq_len, cfg.num_attention_heads, cfg.num_key_value_heads, dh);

    let causal_ones = g.full(&[seq_len, seq_len], 1.0, DType::F32);
    let causal_mask = g.trilu_(causal_ones, false, 0);
    let q_3d = g.reshape_(q_norm, vec![1, seq_len as i64, q_dim as i64]);
    let k_3d = g.reshape_(k_rep, vec![1, seq_len as i64, q_dim as i64]);
    let v_3d = g.reshape_(v_rep, vec![1, seq_len as i64, q_dim as i64]);
    let attn_out_3d = g.attention_(q_3d, k_3d, v_3d, causal_mask, cfg.num_attention_heads, dh);
    let attn_out_2d = g.reshape_(attn_out_3d, vec![seq_len as i64, q_dim as i64]);
    let attn_proj = g.mm(attn_out_2d, o_t);
    let post_attn = g.add(hidden, attn_proj);

    // 2. RetrievalBlock (`after_attention` placement).
    let after_retrieval = if cfg.has_retrieval_layer(layer) {
        let ret_ln_w = add_param(&mut g, retrieval_layernorm_name(layer), &[h]);
        let ret_q_w = add_param(&mut g, retrieval_q_proj_name(layer), &[rq_dim, h]);
        let ret_qn_w = add_param(&mut g, retrieval_q_norm_name(layer), &[rdh]);
        let ret_o_w = add_param(&mut g, retrieval_o_proj_name(layer), &[h, rq_dim]);

        let zero_rh = g.zeros(&[h], DType::F32);
        let ret_norm = g.rms_norm(post_attn, ret_ln_w, zero_rh, eps);
        let ret_q_t = g.transpose_(ret_q_w, vec![1, 0]);
        let ret_q_raw = g.mm(ret_norm, ret_q_t);
        let ret_q_norm = per_head_rms_norm(
            &mut g,
            ret_q_raw,
            ret_qn_w,
            seq_len,
            cfg.retrieval_num_heads,
            rdh,
            eps,
        );
        let attrs = RetrievalBankReadAttrs {
            bank_id,
            layer_idx: layer as u32,
            num_q_heads: cfg.retrieval_num_heads as u32,
            num_kv_heads: cfg.retrieval_num_kv_heads as u32,
            head_dim: rdh as u32,
            top_k: cfg.retrieval_top_k as u32,
            scale: cfg.effective_scale(),
        };
        let ret_ctx = g.custom_op_packed(
            OP_RETRIEVAL_BANK_READ,
            attrs.to_bytes(),
            vec![ret_q_norm],
            Shape::new(&[seq_len, rq_dim], DType::F32),
        );
        let ret_o_t = g.transpose_(ret_o_w, vec![1, 0]);
        let ret_out = g.mm(ret_ctx, ret_o_t);
        g.add(post_attn, ret_out)
    } else {
        post_attn
    };

    // 3. SwiGLU MLP block.
    let post_ln_w = add_param(
        &mut g,
        format!("model.layers.{layer}.post_attention_layernorm.weight"),
        &[h],
    );
    let gate_w = add_param(&mut g, format!("model.layers.{layer}.mlp.gate_proj.weight"), &[inter, h]);
    let up_w = add_param(&mut g, format!("model.layers.{layer}.mlp.up_proj.weight"), &[inter, h]);
    let down_w = add_param(&mut g, format!("model.layers.{layer}.mlp.down_proj.weight"), &[h, inter]);

    let zero_mh = g.zeros(&[h], DType::F32);
    let mlp_in = g.rms_norm(after_retrieval, post_ln_w, zero_mh, eps);
    let gate_t = g.transpose_(gate_w, vec![1, 0]);
    let up_t = g.transpose_(up_w, vec![1, 0]);
    let down_t = g.transpose_(down_w, vec![1, 0]);

    let gate_mm = g.mm(mlp_in, gate_t);
    let gate = g.silu(gate_mm);
    let up = g.mm(mlp_in, up_t);
    let mlp_hidden = g.mul(gate, up);
    let mlp_out = g.mm(mlp_hidden, down_t);
    let layer_out = g.add(after_retrieval, mlp_out);

    g.set_outputs(vec![layer_out]);
    (g, param_names)
}
