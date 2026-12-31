// RLX — ReLay-LM Qwen3 + RoPE transformer layer & full multi-layer trunk
// (`model.layers.{L}.retrieval_{layernorm,q_proj,q_norm,o_proj}.weight`),
// plus offline safetensors weight loader (`safetensors` + `half`) and FP32 scalar oracle.

use std::collections::HashMap;

use anyhow::{Context, Result, bail};
use half::{bf16, f16};
use rlx_ir::infer::GraphExt;
use rlx_ir::op::MaskKind;
use rlx_ir::{DType, Graph, NodeId, Shape};
use safetensors::{Dtype as StDtype, SafeTensors};

use crate::bank::RetrievalBank;
use crate::config::ReLayConfig;
use crate::op::{
    OP_RETRIEVAL_BANK_READ, RetrievalBankReadAttrs, ensure_retrieval_bank_op_registered,
    retrieval_cross_attn_into,
};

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

/// Deterministic RoPE cos/sin tables `[seq_len, head_dim / 2]` matching HF/Qwen3 `rope_theta`.
pub fn compute_rope_tables(seq_len: usize, head_dim: usize, rope_theta: f32) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let mut cos = Vec::with_capacity(seq_len * half);
    let mut sin = Vec::with_capacity(seq_len * half);
    for pos in 0..seq_len {
        for i in 0..half {
            let inv_freq = 1.0f32 / rope_theta.powf((2 * i) as f32 / (head_dim as f32));
            let angle = (pos as f32) * inv_freq;
            cos.push(angle.cos());
            sin.push(angle.sin());
        }
    }
    (cos, sin)
}

/// Load offline `.safetensors` bytes into FP32 tensors (`F32`, `BF16`, `F16`).
pub fn load_safetensors_f32(
    bytes: &[u8],
    wanted_names: Option<&[String]>,
) -> Result<HashMap<String, Vec<f32>>> {
    let st = SafeTensors::deserialize(bytes).context("deserialize safetensors")?;
    let mut out = HashMap::new();
    let names: Vec<String> = match wanted_names {
        Some(list) => list.to_vec(),
        None => st.names().into_iter().map(ToString::to_string).collect(),
    };
    for name in names {
        let view = st
            .tensor(&name)
            .with_context(|| format!("missing tensor '{name}' in safetensors"))?;
        let raw = view.data();
        let floats: Vec<f32> = match view.dtype() {
            StDtype::F32 => raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            StDtype::BF16 => raw
                .chunks_exact(2)
                .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect(),
            StDtype::F16 => raw
                .chunks_exact(2)
                .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect(),
            other => bail!("unsupported safetensors dtype {other:?} for tensor '{name}'"),
        };
        out.insert(name, floats);
    }
    Ok(out)
}

/// Deterministic parameter map matching Qwen3 + ReLay-LM HF tensor names for one layer.
pub fn synthetic_relay_layer_params(cfg: &ReLayConfig, layer: usize) -> HashMap<String, Vec<f32>> {
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let q_dim = cfg.q_proj_dim();
    let kv_dim = cfg.kv_proj_dim();
    let rq_dim = cfg.retrieval_q_dim();
    let s = 10 + (layer as u32) * 97;

    let mut params = HashMap::new();
    let mut specs = vec![
        (format!("model.layers.{layer}.input_layernorm.weight"), h, s + 1),
        (format!("model.layers.{layer}.self_attn.q_proj.weight"), q_dim * h, s + 2),
        (format!("model.layers.{layer}.self_attn.k_proj.weight"), kv_dim * h, s + 3),
        (format!("model.layers.{layer}.self_attn.v_proj.weight"), kv_dim * h, s + 4),
        (format!("model.layers.{layer}.self_attn.o_proj.weight"), h * q_dim, s + 5),
        (format!("model.layers.{layer}.self_attn.q_norm.weight"), cfg.head_dim, s + 6),
        (format!("model.layers.{layer}.self_attn.k_norm.weight"), cfg.head_dim, s + 7),
        (format!("model.layers.{layer}.post_attention_layernorm.weight"), h, s + 12),
        (format!("model.layers.{layer}.mlp.gate_proj.weight"), inter * h, s + 13),
        (format!("model.layers.{layer}.mlp.up_proj.weight"), inter * h, s + 14),
        (format!("model.layers.{layer}.mlp.down_proj.weight"), h * inter, s + 15),
    ];
    if cfg.has_retrieval_layer(layer) {
        specs.extend([
            (retrieval_layernorm_name(layer), h, s + 8),
            (retrieval_q_proj_name(layer), rq_dim * h, s + 9),
            (retrieval_q_norm_name(layer), cfg.retrieval_head_dim, s + 10),
            (retrieval_o_proj_name(layer), h * rq_dim, s + 11),
        ]);
    }
    for (name, len, seed) in specs {
        let mut v = synthetic_pat(len, seed);
        for x in &mut v {
            *x *= 0.1;
        }
        params.insert(name, v);
    }
    params
}

/// Deterministic parameter map for the complete multi-layer Qwen3 + ReLay-LM trunk.
pub fn synthetic_relay_model_params(cfg: &ReLayConfig) -> HashMap<String, Vec<f32>> {
    let h = cfg.hidden_size;
    let mut all = HashMap::new();
    let pat_scaled = |len: usize, seed: u32| -> Vec<f32> {
        synthetic_pat(len, seed).into_iter().map(|x| x * 0.1).collect()
    };
    all.insert("model.embed_tokens.weight".into(), pat_scaled(cfg.vocab_size * h, 1));
    for l in 0..cfg.num_hidden_layers {
        all.extend(synthetic_relay_layer_params(cfg, l));
    }
    all.insert("model.norm.weight".into(), pat_scaled(h, 7));
    if !cfg.tie_word_embeddings {
        all.insert("lm_head.weight".into(), pat_scaled(cfg.vocab_size * h, 3));
    }
    all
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

fn emit_relay_layer(
    g: &mut Graph,
    cfg: &ReLayConfig,
    layer: usize,
    seq_len: usize,
    hidden: NodeId,
    rope_cos: NodeId,
    rope_sin: NodeId,
    bank_id: Option<u64>,
    param_names: &mut Vec<String>,
) -> NodeId {
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let q_dim = cfg.q_proj_dim();
    let kv_dim = cfg.kv_proj_dim();
    let rq_dim = cfg.retrieval_q_dim();
    let dh = cfg.head_dim;
    let rdh = cfg.retrieval_head_dim;
    let eps = cfg.rms_norm_eps;

    let mut add_param = |g: &mut Graph, name: String, dims: &[usize]| -> NodeId {
        param_names.push(name.clone());
        g.param(name, Shape::new(dims, DType::F32))
    };

    // 1. Causal Qwen3 self-attention + QK-norm + RoPE.
    let in_ln_w = add_param(g, format!("model.layers.{layer}.input_layernorm.weight"), &[h]);
    let q_w = add_param(g, format!("model.layers.{layer}.self_attn.q_proj.weight"), &[q_dim, h]);
    let k_w = add_param(g, format!("model.layers.{layer}.self_attn.k_proj.weight"), &[kv_dim, h]);
    let v_w = add_param(g, format!("model.layers.{layer}.self_attn.v_proj.weight"), &[kv_dim, h]);
    let o_w = add_param(g, format!("model.layers.{layer}.self_attn.o_proj.weight"), &[h, q_dim]);
    let qn_w = add_param(g, format!("model.layers.{layer}.self_attn.q_norm.weight"), &[dh]);
    let kn_w = add_param(g, format!("model.layers.{layer}.self_attn.k_norm.weight"), &[dh]);

    let zero_h = g.zeros(&[h], DType::F32);
    let normed = g.rms_norm(hidden, in_ln_w, zero_h, eps);

    let q_t = g.transpose_(q_w, vec![1, 0]);
    let k_t = g.transpose_(k_w, vec![1, 0]);
    let v_t = g.transpose_(v_w, vec![1, 0]);
    let o_t = g.transpose_(o_w, vec![1, 0]);

    let q_raw = g.mm(normed, q_t);
    let k_raw = g.mm(normed, k_t);
    let v_raw = g.mm(normed, v_t);

    let q_norm = per_head_rms_norm(g, q_raw, qn_w, seq_len, cfg.num_attention_heads, dh, eps);
    let k_norm = per_head_rms_norm(g, k_raw, kn_w, seq_len, cfg.num_key_value_heads, dh, eps);
    // `Op::Rope` requires rank >= 3 (`[1, seq, H * head_dim]`) so `heads_per_seq` is decoded cleanly.
    let q_3d_pre = g.reshape_(q_norm, vec![1, seq_len as i64, q_dim as i64]);
    let k_3d_pre = g.reshape_(k_norm, vec![1, seq_len as i64, kv_dim as i64]);
    let q_3d = g.rope(q_3d_pre, rope_cos, rope_sin, dh);
    let k_3d_rot = g.rope(k_3d_pre, rope_cos, rope_sin, dh);
    let k_2d_rot = g.reshape_(k_3d_rot, vec![seq_len as i64, kv_dim as i64]);
    let k_rep = repeat_kv_heads(g, k_2d_rot, seq_len, cfg.num_attention_heads, cfg.num_key_value_heads, dh);
    let v_rep = repeat_kv_heads(g, v_raw, seq_len, cfg.num_attention_heads, cfg.num_key_value_heads, dh);

    let k_3d = g.reshape_(k_rep, vec![1, seq_len as i64, q_dim as i64]);
    let v_3d = g.reshape_(v_rep, vec![1, seq_len as i64, q_dim as i64]);
    let attn_out_3d = g.attention_kind(
        q_3d,
        k_3d,
        v_3d,
        cfg.num_attention_heads,
        dh,
        MaskKind::Causal,
        Shape::new(&[1, seq_len, q_dim], DType::F32),
    );
    let attn_out_2d = g.reshape_(attn_out_3d, vec![seq_len as i64, q_dim as i64]);
    let attn_proj = g.mm(attn_out_2d, o_t);
    let post_attn = g.add(hidden, attn_proj);

    // 2. RetrievalBlock (`after_attention` placement).
    let after_retrieval = if let Some(bid) = bank_id
        && cfg.has_retrieval_layer(layer)
    {
        let ret_ln_w = add_param(g, retrieval_layernorm_name(layer), &[h]);
        let ret_q_w = add_param(g, retrieval_q_proj_name(layer), &[rq_dim, h]);
        let ret_qn_w = add_param(g, retrieval_q_norm_name(layer), &[rdh]);
        let ret_o_w = add_param(g, retrieval_o_proj_name(layer), &[h, rq_dim]);

        let zero_rh = g.zeros(&[h], DType::F32);
        let ret_norm = g.rms_norm(post_attn, ret_ln_w, zero_rh, eps);
        let ret_q_t = g.transpose_(ret_q_w, vec![1, 0]);
        let ret_q_raw = g.mm(ret_norm, ret_q_t);
        let ret_q_norm = per_head_rms_norm(
            g,
            ret_q_raw,
            ret_qn_w,
            seq_len,
            cfg.retrieval_num_heads,
            rdh,
            eps,
        );
        let attrs = RetrievalBankReadAttrs {
            bank_id: bid,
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
        g,
        format!("model.layers.{layer}.post_attention_layernorm.weight"),
        &[h],
    );
    let gate_w = add_param(g, format!("model.layers.{layer}.mlp.gate_proj.weight"), &[inter, h]);
    let up_w = add_param(g, format!("model.layers.{layer}.mlp.up_proj.weight"), &[inter, h]);
    let down_w = add_param(g, format!("model.layers.{layer}.mlp.down_proj.weight"), &[h, inter]);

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
    g.add(after_retrieval, mlp_out)
}

/// Build one ReLay-LM transformer layer (`self_attn + RoPE -> RetrievalBlock -> MLP`).
pub fn build_relay_layer_graph(
    cfg: &ReLayConfig,
    layer: usize,
    seq_len: usize,
    bank_id: u64,
) -> (Graph, Vec<String>) {
    ensure_retrieval_bank_op_registered();

    let h = cfg.hidden_size;
    let half = cfg.head_dim / 2;
    let mut g = Graph::new(format!("relay_layer_{layer}"));
    let hidden = g.input("hidden_states", Shape::new(&[seq_len, h], DType::F32));
    let rope_cos = g.input("rope_cos", Shape::new(&[seq_len, half], DType::F32));
    let rope_sin = g.input("rope_sin", Shape::new(&[seq_len, half], DType::F32));

    let mut param_names = Vec::new();
    let out = emit_relay_layer(
        &mut g,
        cfg,
        layer,
        seq_len,
        hidden,
        rope_cos,
        rope_sin,
        Some(bank_id),
        &mut param_names,
    );
    g.set_outputs(vec![out]);
    (g, param_names)
}

/// Build a full multi-layer Qwen3 + ReLay-LM trunk (`embed_tokens -> layers -> norm -> lm_head`).
/// Inputs: `"input_ids"` `[seq_len]`, `"rope_cos"` `[seq_len, head_dim/2]`, `"rope_sin"` `[seq_len, head_dim/2]`.
/// Output: logits `[seq_len, vocab_size]`.
pub fn build_relay_model_graph(
    cfg: &ReLayConfig,
    seq_len: usize,
    bank_ids: &HashMap<usize, u64>,
) -> (Graph, Vec<String>) {
    ensure_retrieval_bank_op_registered();

    let h = cfg.hidden_size;
    let half = cfg.head_dim / 2;
    let mut g = Graph::new("relay_qwen3_model");
    let input_ids = g.input("input_ids", Shape::new(&[seq_len], DType::F32));
    let rope_cos = g.input("rope_cos", Shape::new(&[seq_len, half], DType::F32));
    let rope_sin = g.input("rope_sin", Shape::new(&[seq_len, half], DType::F32));

    let mut param_names = Vec::new();
    let embed_name = "model.embed_tokens.weight".to_string();
    param_names.push(embed_name.clone());
    let embed_w = g.param(embed_name, Shape::new(&[cfg.vocab_size, h], DType::F32));
    let ids_i32 = g.cast(input_ids, DType::I32);
    let mut hidden = g.gather_(embed_w, ids_i32, 0);

    for layer in 0..cfg.num_hidden_layers {
        let bank_id = bank_ids.get(&layer).copied();
        hidden = emit_relay_layer(
            &mut g,
            cfg,
            layer,
            seq_len,
            hidden,
            rope_cos,
            rope_sin,
            bank_id,
            &mut param_names,
        );
    }

    let norm_name = "model.norm.weight".to_string();
    param_names.push(norm_name.clone());
    let norm_w = g.param(norm_name, Shape::new(&[h], DType::F32));
    let zero_h = g.zeros(&[h], DType::F32);
    let final_h = g.rms_norm(hidden, norm_w, zero_h, cfg.rms_norm_eps);

    let head_w = if cfg.tie_word_embeddings {
        embed_w
    } else {
        let lm_name = "lm_head.weight".to_string();
        param_names.push(lm_name.clone());
        g.param(lm_name, Shape::new(&[cfg.vocab_size, h], DType::F32))
    };
    let head_t = g.transpose_(head_w, vec![1, 0]);
    let logits = g.mm(final_h, head_t);
    g.set_outputs(vec![logits]);
    (g, param_names)
}

fn scalar_rms_norm_rows(x: &[f32], w: &[f32], rows: usize, dim: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * dim];
    for r in 0..rows {
        let row = &x[r * dim..(r + 1) * dim];
        let sq_mean: f32 = row.iter().map(|&v| v * v).sum::<f32>() / (dim as f32);
        let inv = 1.0 / (sq_mean + eps).sqrt();
        for d in 0..dim {
            out[r * dim + d] = row[d] * inv * w[d];
        }
    }
    out
}

fn scalar_linear(x: &[f32], w_out_in: &[f32], m: usize, in_d: usize, out_d: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; m * out_d];
    for r in 0..m {
        for c in 0..out_d {
            let mut acc = 0.0f32;
            for k in 0..in_d {
                acc += x[r * in_d + k] * w_out_in[c * in_d + k];
            }
            y[r * out_d + c] = acc;
        }
    }
    y
}

fn scalar_neox_rope(x: &mut [f32], cos: &[f32], sin: &[f32], seq: usize, heads: usize, dh: usize) {
    let half = dh / 2;
    for t in 0..seq {
        let c_row = &cos[t * half..(t + 1) * half];
        let s_row = &sin[t * half..(t + 1) * half];
        for h in 0..heads {
            let base = (t * heads + h) * dh;
            for i in 0..half {
                let x0 = x[base + i];
                let x1 = x[base + half + i];
                x[base + i] = x0 * c_row[i] - x1 * s_row[i];
                x[base + half + i] = x0 * s_row[i] + x1 * c_row[i];
            }
        }
    }
}

/// Independent pure-Rust scalar oracle for one ReLay layer (`self_attn+RoPE -> RetrievalBlock -> MLP`).
pub fn reference_relay_layer_f32(
    cfg: &ReLayConfig,
    layer: usize,
    params: &HashMap<String, Vec<f32>>,
    hidden: &[f32],
    rope_cos: &[f32],
    rope_sin: &[f32],
    seq_len: usize,
    bank: Option<&RetrievalBank>,
) -> Result<Vec<f32>> {
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let q_dim = cfg.q_proj_dim();
    let kv_dim = cfg.kv_proj_dim();
    let rq_dim = cfg.retrieval_q_dim();
    let dh = cfg.head_dim;
    let rdh = cfg.retrieval_head_dim;
    let eps = cfg.rms_norm_eps;

    let get = |k: &str| -> &[f32] { &params[k] };

    let normed = scalar_rms_norm_rows(
        hidden,
        get(&format!("model.layers.{layer}.input_layernorm.weight")),
        seq_len,
        h,
        eps,
    );
    let q_raw = scalar_linear(&normed, get(&format!("model.layers.{layer}.self_attn.q_proj.weight")), seq_len, h, q_dim);
    let k_raw = scalar_linear(&normed, get(&format!("model.layers.{layer}.self_attn.k_proj.weight")), seq_len, h, kv_dim);
    let v_raw = scalar_linear(&normed, get(&format!("model.layers.{layer}.self_attn.v_proj.weight")), seq_len, h, kv_dim);

    let mut q = scalar_rms_norm_rows(&q_raw, get(&format!("model.layers.{layer}.self_attn.q_norm.weight")), seq_len * cfg.num_attention_heads, dh, eps);
    let mut k = scalar_rms_norm_rows(&k_raw, get(&format!("model.layers.{layer}.self_attn.k_norm.weight")), seq_len * cfg.num_key_value_heads, dh, eps);
    scalar_neox_rope(&mut q, rope_cos, rope_sin, seq_len, cfg.num_attention_heads, dh);
    scalar_neox_rope(&mut k, rope_cos, rope_sin, seq_len, cfg.num_key_value_heads, dh);

    let gqa_group = cfg.num_attention_heads / cfg.num_key_value_heads;
    let attn_scale = 1.0 / (dh as f32).sqrt();
    let mut attn_ctx = vec![0.0f32; seq_len * q_dim];
    for t in 0..seq_len {
        for qh in 0..cfg.num_attention_heads {
            let kvh = qh / gqa_group;
            let qv = &q[t * q_dim + qh * dh..t * q_dim + (qh + 1) * dh];
            let mut logits = Vec::with_capacity(t + 1);
            let mut max_l = f32::NEG_INFINITY;
            for s in 0..=t {
                let kv = &k[s * kv_dim + kvh * dh..s * kv_dim + (kvh + 1) * dh];
                let dot: f32 = qv.iter().zip(kv.iter()).map(|(a, b)| a * b).sum::<f32>() * attn_scale;
                if dot > max_l {
                    max_l = dot;
                }
                logits.push(dot);
            }
            let exps: Vec<f32> = logits.into_iter().map(|l| (l - max_l).exp()).collect();
            let sum_exp: f32 = exps.iter().sum();
            let out_sl = &mut attn_ctx[t * q_dim + qh * dh..t * q_dim + (qh + 1) * dh];
            for (s, w) in exps.into_iter().enumerate() {
                let p = w / sum_exp;
                let vv = &v_raw[s * kv_dim + kvh * dh..s * kv_dim + (kvh + 1) * dh];
                for d in 0..dh {
                    out_sl[d] += p * vv[d];
                }
            }
        }
    }
    let attn_proj = scalar_linear(&attn_ctx, get(&format!("model.layers.{layer}.self_attn.o_proj.weight")), seq_len, q_dim, h);
    let post_attn: Vec<f32> = hidden.iter().zip(attn_proj.iter()).map(|(a, b)| a + b).collect();

    let after_ret = if let Some(b) = bank
        && cfg.has_retrieval_layer(layer)
    {
        let rn = scalar_rms_norm_rows(&post_attn, get(&retrieval_layernorm_name(layer)), seq_len, h, eps);
        let rq_raw = scalar_linear(&rn, get(&retrieval_q_proj_name(layer)), seq_len, h, rq_dim);
        let rq = scalar_rms_norm_rows(&rq_raw, get(&retrieval_q_norm_name(layer)), seq_len * cfg.retrieval_num_heads, rdh, eps);
        let mut rctx = vec![0.0f32; seq_len * rq_dim];
        retrieval_cross_attn_into(b, &rq, seq_len, cfg.retrieval_num_heads, cfg.retrieval_top_k, cfg.effective_scale(), &mut rctx)
            .map_err(anyhow::Error::msg)?;
        let rout = scalar_linear(&rctx, get(&retrieval_o_proj_name(layer)), seq_len, rq_dim, h);
        post_attn.iter().zip(rout.iter()).map(|(a, c)| a + c).collect()
    } else {
        post_attn
    };

    let mlp_in = scalar_rms_norm_rows(&after_ret, get(&format!("model.layers.{layer}.post_attention_layernorm.weight")), seq_len, h, eps);
    let gate = scalar_linear(&mlp_in, get(&format!("model.layers.{layer}.mlp.gate_proj.weight")), seq_len, h, inter);
    let up = scalar_linear(&mlp_in, get(&format!("model.layers.{layer}.mlp.up_proj.weight")), seq_len, h, inter);
    let swiglu: Vec<f32> = gate.iter().zip(up.iter()).map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u).collect();
    let mlp_out = scalar_linear(&swiglu, get(&format!("model.layers.{layer}.mlp.down_proj.weight")), seq_len, inter, h);
    Ok(after_ret.iter().zip(mlp_out.iter()).map(|(a, m)| a + m).collect())
}
