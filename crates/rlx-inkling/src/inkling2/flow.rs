// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, version 3.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program. If not, see <https://www.gnu.org/licenses/>.

//! One graph for Inkling 2: `t` new tokens on top of cached state, written
//! with the `rlx!` expression DSL ([`rlx_tensor::rlx_expr`]).
//!
//! Prefill and decode are the same graph at different `t`. Every layer
//! application (48 for Mini: 6 prelude + 3 × 12 core + 6 coda) owns a cache
//! slot — K / V rows and the last `K − 1` inputs of its four short
//! convolutions — passed in as inputs; the graph returns the slot's new rows
//! and convolution tails beside the logits, and the host keeps them
//! ([`crate::inkling2::session`]).
//!
//! Per application (layer `l`, names as in llama.cpp `inkling2.cpp`):
//!
//! ```text
//! inputs  = mix(blocks, x; attn_res_query)       1 query (SWA) or 3 (Q, K, V)
//!           [control(input_j, message_j)]       looped passes ≥ 1
//!           rms · attn_norm  |  rms · attn_{q,k,v}_inp_norm
//! q = clip(scale·W_q x_q)·τ       k = clip(conv(W_k x_k))    v = rms(conv(W_v x_v))
//! r = clip(scale·W_r x_q)·τ       bias[q,k] = (r_q · P)[dist]  (0 past the extent)
//! attn = softmax([qkᵀ/√d + bias + mask, sink(x_q)])[:-1] · v · σ(W_g x_q)
//! o = conv(W_o attn)                  layer starts a block: blocks += x; x = o
//!                                     otherwise:            x = x + o
//! h = rms · ffn_norm(mix(blocks, x; ffn_res_query) [→ control])
//! x = x + conv(moe(h))
//! ```
//!
//! `τ = 1 + α·ln(max(1, (pos+1)/floor))` on full-attention layers only; convs
//! are causal depthwise with a residual, scaled `1/√(K+1)` (`1/√(2K+1)` for
//! the full layers' K/V convs, which add per-token taps projected from the
//! input). The MoE is a sigmoid router (bias for selection only, weights
//! renormalized × `route_scale`) over `softcap(g)·σ(g)·softcap(u)` experts.

use crate::inkling2::config::{Application, Inkling2Config};
use crate::inkling2::source::{CTRL, Inkling2Source, PackedBytes};
use anyhow::{Result, anyhow, bail};
use rlx_ir::quant::QuantScheme;
use rlx_ir::{Node, NodeId, OpExtension, VjpContext, register_op};
use rlx_tensor::{DType, Graph, GraphScope, Shape, Tensor, cat, rlx_expr};
use std::collections::HashMap;
use std::sync::OnceLock;

const OP_CAUSAL_CONV_RESIDUAL: &str = "rlx.causal_conv_residual";
const OP_L2_ROW_CLIP: &str = "rlx.l2_row_clip";
const OP_SOFTCAP_SWIGLU: &str = "rlx.softcap_swiglu";
const OP_TANH_GATE_BLEND: &str = "rlx.tanh_gate_blend";
const OP_KV_APPEND_RING: &str = "inkling2.kv_append_ring";

const KREG_GQA_FLAG_FUSED_REL_BIAS: u32 = 1 << 0;
const KREG_GQA_FLAG_HAS_GATE: u32 = 1 << 1;
const KREG_GQA_FLAG_ONTHEFLY_REL_PROJ: u32 = 1 << 6;

struct InklingCustomOpIr {
    name: &'static str,
    n_inputs: usize,
}

impl OpExtension for InklingCustomOpIr {
    fn name(&self) -> &str {
        self.name
    }
    fn num_inputs(&self) -> usize {
        self.n_inputs
    }
    fn infer_shape(&self, inputs: &[&Shape], _attrs: &[u8]) -> Shape {
        inputs[0].clone()
    }
    fn vjp(&self, _node: &Node, _ctx: &mut VjpContext) -> Vec<(usize, NodeId)> {
        vec![]
    }
}

const INK2_FUSED_CUSTOM_OPS: &[(&str, usize)] = &[
    ("ink2.rms_norm", 1),
    ("ink2.l2_clip", 1),
    ("ink2.ar_mix", 2),
    ("ink2.ar_mix_4q", 6),
    ("ink2.sconv4_y", 3),
    ("ink2.sconv4_shift", 2),
    ("ink2.sconv4_tail3", 3),
    ("ink2.gqa_decode_attn", 7),
    ("ink2.gqa_verify_attn", 8),
    ("ink2.gqa_prompt_attn", 8),
    ("ink2.qkv_segmented", 4),
    ("ink2.qkv_segmented5", 6),
    ("ink2.moe_ffn_prefill", 5),
    ("ink2.softcap_swiglu", 1),
    ("ink2.moe_combine", 2),
    ("ink2.moe_router", 3),
    ("ink2.argmax", 1),
    ("ink2.gate_pre", 2),
    ("ink2.f32_gemv_kn", 2),
    ("ink2.f32_gemv_kn_p1", 2),
    ("ink2.gate_up_post", 5),
];

fn ensure_inkling_fused_ops_registered() {
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| {
        for &(name, n_inputs) in &[
            (OP_CAUSAL_CONV_RESIDUAL, 3),
            (OP_L2_ROW_CLIP, 2),
            (OP_SOFTCAP_SWIGLU, 1),
            (OP_TANH_GATE_BLEND, 4),
        ] {
            register_op(std::sync::Arc::new(InklingCustomOpIr { name, n_inputs }));
        }
        for &(name, n_inputs) in INK2_FUSED_CUSTOM_OPS {
            register_op(std::sync::Arc::new(InklingCustomOpIr { name, n_inputs }));
        }
        register_op(std::sync::Arc::new(InklingCustomOpIr {
            name: OP_KV_APPEND_RING,
            n_inputs: 2,
        }));
    });
}

pub const X_INPUT: &str = "x";
/// `[t, 1]`: 1 where a row of `x` is an image feature (taken as is, no
/// embedding norm), 0 for token embeddings.
pub const RAW_INPUT: &str = "raw";
pub const TAU_INPUT: &str = "tau";
pub const TAIL_INPUT: &str = "conv_tail_idx";
pub const LAST_INPUT: &str = "last_idx";
/// 1-element scalar (`[1]` F32 whose 4 bytes carry `i32` `kv_len = pos + 1`)
/// for `ink2.gqa_decode_attn` (`d_kv_len`).
pub const KV_LEN_INPUT: &str = "kv_len";
/// Additive mask, relative-bias distance index and in-extent flag, per kind.
pub const TABLES: [&str; 3] = ["mask", "rel", "keep"];

/// Which attention a cache slot runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Kind {
    Swa,
    Full,
}

impl Kind {
    pub fn of(cfg: &Inkling2Config, layer: usize) -> Self {
        if cfg.swa[layer] {
            Kind::Swa
        } else {
            Kind::Full
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Kind::Swa => "swa",
            Kind::Full => "full",
        }
    }
}

pub fn table_input(kind: Kind, table: &str) -> String {
    format!("{}.{table}", kind.name())
}

pub fn slot_input(slot: usize, what: &str) -> String {
    format!("s{slot}.{what}")
}

/// Every slot's cached K rows, stacked head-major: `[ChunkLayout::cache_rows,
/// kv_row]`, slot `s` at rows `SlotOut::row ..` as `[kv_heads, cap, head_dim]`
/// (row `row + h·cap + p` = head `h` at cache position `p`, a ring for
/// sliding-window slots). Attention then reads it with no transpose: V as is,
/// K through `Sᵀ = K·qᵀ`. Bound once as a resident handle where the backend
/// keeps one.
pub const K_STATE: &str = "k_all";
/// The V rows, laid out as [`K_STATE`].
pub const V_STATE: &str = "v_all";
/// Packed convolution history for every slot, laid out in slot order (`0..ChunkLayout::conv_total`).
pub const CONV_STATE: &str = "conv_state";

/// Static sizes of one compiled chunk graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ChunkShape {
    /// New tokens per run.
    pub t: usize,
    /// Cached rows of the sliding-window slots.
    pub cap_swa: usize,
    /// Cached rows of the full-attention slots.
    pub cap_full: usize,
    /// Logits for every row (tests) instead of the row at `last_idx`.
    pub all_logits: bool,
}

impl ChunkShape {
    pub fn cap(&self, kind: Kind) -> usize {
        match kind {
            Kind::Swa => self.cap_swa,
            Kind::Full => self.cap_full,
        }
    }
}

/// Where one slot's state sits.
///
/// Outputs: 0 = `[logits; conv tails]` packed in one row, 1 / 2 = the new K /
/// V rows of every slot, one per (token, head): slot rows from
/// [`SlotOut::new_row`], `new_row + j·kv_heads + h`, clipped / normalized,
/// zero past `head_dim`.
#[derive(Debug, Clone)]
pub struct SlotOut {
    pub slot: usize,
    pub kind: Kind,
    pub kv_width: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub channels: usize,
    /// First row of the slot's cache in [`K_STATE`] / [`V_STATE`].
    pub row: usize,
    /// First row of the slot's new rows in outputs 1 / 2.
    pub new_row: usize,
    /// `[K-1, channels]` new convolution tails, in [`CONV_STATE`] / [`OUT_CONV`].
    pub conv: usize,
}

pub const OUT_LOGITS: usize = 0;
pub const OUT_PACKED: usize = 0;
pub const OUT_K: usize = 1;
pub const OUT_V: usize = 2;
pub const OUT_CONV: usize = 3;
pub const OUT_ARGMAX: usize = 4;

#[derive(Debug, Clone)]
pub struct ChunkLayout {
    pub shape: ChunkShape,
    pub logit_rows: usize,
    pub vocab: usize,
    pub slots: Vec<SlotOut>,
    /// Length of output 0 (`logits`).
    pub total: usize,
    /// Total elements in [`CONV_STATE`] / [`OUT_CONV`].
    pub conv_total: usize,
    /// True when [`OUT_ARGMAX`] is emitted as output 4.
    pub has_argmax: bool,
    /// Row width of the K / V state: the widest head.
    pub kv_row: usize,
    /// Rows of the K / V state: every slot's cache, stacked.
    pub cache_rows: usize,
    /// When true, `K_STATE` / `V_STATE` slots are stored token-major (`[cap, kv, hd]`)
    /// instead of head-major (`[kv, cap, hd]`).
    pub token_major_kv: bool,
    /// When true, sliding-window slots store rows linearly at `pos` (capacity
    /// `opts.context`) rather than modulo `window`, as `ink2.gqa_decode_attn` requires.
    pub linear_swa_kv: bool,
    /// When true (`t == 1` with `ink2.gqa_decode_attn`), the graph reads [`KV_LEN_INPUT`]
    /// and skips the `[t, cap + t]` `mask` / `rel` / `keep` table inputs.
    pub uses_kv_len: bool,
}

impl ChunkLayout {
    pub fn new(cfg: &Inkling2Config, shape: ChunkShape) -> Self {
        let logit_rows = if shape.all_logits { shape.t } else { 1 };
        let mut conv_off = 0;
        let (mut row, mut new_row) = (0, 0);
        let mut slots = Vec::new();
        let mut apps = cfg.applications();
        apps.sort_by_key(|a| a.slot);
        for a in apps {
            let kind = Kind::of(cfg, a.layer);
            let ch = cfg.conv_channels(a.layer);
            let (kv, hd) = (cfg.kv_heads[a.layer], cfg.head_dim[a.layer]);
            let s = SlotOut {
                slot: a.slot,
                kind,
                kv_width: kv * hd,
                kv_heads: kv,
                head_dim: hd,
                channels: ch,
                row,
                new_row,
                conv: conv_off,
            };
            conv_off += (cfg.conv_k - 1) * ch;
            row += kv * shape.cap(kind);
            new_row += shape.t * kv;
            slots.push(s);
        }
        Self {
            shape,
            logit_rows,
            vocab: cfg.unpadded_vocab,
            kv_row: slots.iter().map(|s| s.head_dim).max().unwrap_or(0),
            cache_rows: row,
            slots,
            total: logit_rows * cfg.unpadded_vocab,
            conv_total: conv_off,
            has_argmax: false,
            token_major_kv: false,
            linear_swa_kv: false,
            uses_kv_len: false,
        }
    }
}

/// A built chunk graph with the weights it binds.
pub struct ChunkGraph {
    pub graph: Graph,
    /// f32 params by name.
    pub params: HashMap<String, Vec<f32>>,
    /// Packed quant blobs (`U8`) by name, read at upload.
    pub packed: Vec<(String, PackedBytes)>,
    pub layout: ChunkLayout,
}

fn f32s(dims: &[usize]) -> Shape {
    Shape::new(dims, DType::F32)
}

fn dims(t: &Tensor) -> Vec<usize> {
    t.shape().dims().iter().map(|d| d.unwrap_static()).collect()
}

#[derive(Clone)]
enum Bank {
    /// `[E, in, out]` f32.
    Dense(Tensor),
    Packed(Tensor, QuantScheme, usize),
    /// MLX-format codes with decoded group scales and zero biases.
    Mlx {
        codes: Tensor,
        scales: Tensor,
        biases: Tensor,
        scheme: QuantScheme,
        out: usize,
    },
}

impl Bank {
    fn issue(&self, x: &Tensor, eidx: &Tensor) -> Tensor {
        match self {
            Bank::Dense(w) => x.grouped_matmul(w, eidx),
            Bank::Packed(wq, scheme, out) => x.dequant_grouped_matmul(wq, eidx, *scheme, *out),
            Bank::Mlx {
                codes,
                scales,
                biases,
                scheme,
                out,
            } => x.dequant_grouped_matmul_mlx(codes, scales, biases, eidx, *scheme, *out),
        }
    }

    fn issue_used(&self, x: &Tensor, eidx: &Tensor, n_used: usize) -> Tensor {
        match self {
            Bank::Packed(wq, scheme, out) => {
                x.dequant_grouped_matmul_used(wq, eidx, *scheme, *out, n_used)
            }
            _ => unreachable!("issue_used is only valid on Bank::Packed"),
        }
    }
}

/// Graph-building state for one chunk.
struct Builder<'a> {
    s: GraphScope,
    src: &'a Inkling2Source,
    cfg: &'a Inkling2Config,
    shape: ChunkShape,
    params: HashMap<String, Vec<f32>>,
    packed: Vec<(String, PackedBytes)>,
    loaded: HashMap<String, Tensor>,
    scalars: HashMap<u32, Tensor>,
    banks: HashMap<String, Bank>,
    /// Fused sibling projections (`lin_many`): weight and column widths.
    fused: HashMap<String, (Tensor, Vec<usize>)>,
    /// Per-`Kind` relative-index tensor clamped for `ink2.gqa_*_attn` (`[t, n]`).
    attn_idx: HashMap<Kind, Tensor>,
    /// Slot → first row in the K / V state.
    cache_row: HashMap<usize, usize>,
    /// Slot → `(offset, len)` inside [`CONV_STATE`].
    conv_slice: HashMap<usize, (usize, usize)>,
    kv_row: usize,
    fused_gpu_ops: bool,
    gqa_decode_attn: bool,
}

fn env_nonempty_enabled(key: &str) -> bool {
    std::env::var(key)
        .map(|v| !v.is_empty() && v != "0")
        .unwrap_or(false)
}

fn rocm_ink2_fused_enabled() -> bool {
    env_nonempty_enabled("RLX_ROCM_INK2_FUSED_LIB")
}

fn rocm_gqa_attn_enabled() -> bool {
    env_nonempty_enabled("RLX_ROCM_GQA_ATTN_LIB")
}

/// True when `RLX_{CUDA,ROCM}_INK2_FUSED_LIB`, `RLX_{CUDA,ROCM}_GQA_ATTN_LIB`,
/// and `fused_gpu_ops` are active and every layer's attention geometry matches
/// `libkreg_gqa_attn_*` (`hd == 128`, `kv in {2, 4, 8}`, `h == 3 * kv`).
pub fn gqa_decode_attn_supported(cfg: &Inkling2Config, fused_gpu_ops: bool) -> bool {
    let cuda_ok = env_nonempty_enabled("RLX_CUDA_INK2_FUSED_LIB")
        && env_nonempty_enabled("RLX_CUDA_GQA_ATTN_LIB");
    let rocm_ok = rocm_ink2_fused_enabled() && rocm_gqa_attn_enabled();
    if !fused_gpu_ops || (!cuda_ok && !rocm_ok) {
        return false;
    }
    let max_hd = cfg.head_dim.iter().copied().max().unwrap_or(0);
    max_hd == 128
        && (0..cfg.layers).all(|l| {
            let (h, kv, hd) = (cfg.heads[l], cfg.kv_heads[l], cfg.head_dim[l]);
            hd == 128 && matches!(kv, 2 | 4 | 8) && h == kv * 3
        })
}

impl Builder<'_> {
    fn slot_conv(&mut self, slot: usize) -> Result<Tensor> {
        let (off, len) = self.conv_slice[&slot];
        let all = self.input(CONV_STATE)?;
        Ok(all.narrow(0, off, len))
    }

    /// Slot `slot`'s cache, `[cap, kv, hd]` when fused ops are active or
    /// `[kv, cap, hd]` on portable paths, out of the stacked `state`.
    fn cache(
        &mut self,
        state: &str,
        slot: usize,
        cap: usize,
        kv: usize,
        hd: usize,
    ) -> Result<Tensor> {
        let all = self.input(state)?;
        let rows = all.narrow(0, self.cache_row[&slot], kv * cap);
        let rows = if hd == self.kv_row {
            rows
        } else {
            rows.narrow(1, 0, hd)
        };
        if self.ink2_fused_enabled() {
            Ok(rows.reshape([cap as i64, kv as i64, hd as i64]))
        } else {
            Ok(rows.reshape([kv as i64, cap as i64, hd as i64]))
        }
    }

    /// `x` (`[rows, w]`) zero-padded to the state row width.
    fn pad_row(&mut self, x: &Tensor, rows: usize, w: usize) -> Tensor {
        if w == self.kv_row {
            return x.clone();
        }
        let pad = self.kv_row - w;
        let z = self.synth(
            &format!("\0zero.{rows}x{pad}"),
            vec![0.0; rows * pad],
            &[rows, pad],
        );
        cat(&[x, &z], 1)
    }

    fn t(&self) -> usize {
        self.shape.t
    }

    fn ink2_fused_enabled(&self) -> bool {
        self.fused_gpu_ops
            && (env_nonempty_enabled("RLX_CUDA_INK2_FUSED_LIB") || rocm_ink2_fused_enabled())
    }

    fn cuda_fused_only(&self) -> bool {
        self.fused_gpu_ops && env_nonempty_enabled("RLX_CUDA_INK2_FUSED_LIB")
    }

    fn gqa_decode_attn_enabled(&self) -> bool {
        self.gqa_decode_attn && self.ink2_fused_enabled()
    }

    fn rocm_gqa_prompt_enabled(&self) -> bool {
        self.gqa_decode_attn
            && self.fused_gpu_ops
            && !self.cuda_fused_only()
            && rocm_ink2_fused_enabled()
            && rocm_gqa_attn_enabled()
    }

    /// Emit a placeholder node later lowered to `Op::KvAppend { axis: 0, pos }`
    /// so the new decode K/V row lands at `ring_last_slot` in-place inside the
    /// resident ring without copying `[cap, kv, hd]`.
    fn kv_append_ring(&mut self, cache: &Tensor, row: &Tensor, pos: usize) -> Tensor {
        let sh = dims(cache);
        self.s.custom_op_packed(
            OP_KV_APPEND_RING,
            (pos as u32).to_le_bytes().to_vec(),
            &[cache, row],
            f32s(&sh),
        )
    }

    /// Cached packed `U8` weight param for a packed linear projection, if packed.
    fn packed_linear_param(&mut self, key: &str) -> Result<Option<(Tensor, QuantScheme, usize)>> {
        let blob = format!("{key}\0q");
        if let Some(Bank::Packed(wq, scheme, out)) = self.banks.get(&blob) {
            return Ok(Some((wq.clone(), *scheme, *out)));
        }
        if let Some((bytes, scheme, out_dim)) = self.src.packed_linear_ref(key)? {
            let wq = self.s.param(&blob, Shape::new(&[bytes.len()], DType::U8));
            self.packed.push((blob.clone(), bytes));
            self.banks
                .insert(blob, Bank::Packed(wq.clone(), scheme, out_dim));
            return Ok(Some((wq, scheme, out_dim)));
        }
        Ok(None)
    }

    /// Rank-0 constant (broadcasts in elementwise ops).
    fn c(&mut self, v: f32) -> Tensor {
        if let Some(t) = self.scalars.get(&v.to_bits()) {
            return t.clone();
        }
        let t = self.s.scalar(v as f64);
        self.scalars.insert(v.to_bits(), t.clone());
        t
    }

    /// An f32 param of `data`, registered once under `name`.
    fn synth(&mut self, name: &str, data: Vec<f32>, shape: &[usize]) -> Tensor {
        if let Some(t) = self.loaded.get(name) {
            return t.clone();
        }
        let t = self.s.param(name, f32s(shape));
        self.params.insert(name.to_string(), data);
        self.loaded.insert(name.to_string(), t.clone());
        t
    }

    /// Canonical weight `key` (transposed when 2-D and asked).
    fn w(&mut self, key: &str, transpose: bool) -> Result<Tensor> {
        let name = if transpose {
            format!("{key}\0t")
        } else {
            key.to_string()
        };
        if let Some(t) = self.loaded.get(&name) {
            return Ok(t.clone());
        }
        let (mut data, mut shape) = self.src.tensor(key)?;
        if transpose && shape.len() == 2 {
            let (r, c) = (shape[0], shape[1]);
            let mut o = vec![0f32; r * c];
            for i in 0..r {
                for j in 0..c {
                    o[j * r + i] = data[i * c + j];
                }
            }
            data = o;
            shape = vec![c, r];
        }
        Ok(self.synth(&name, data, &shape))
    }

    /// Transposed conv taps reversed along K (`[w[K-1], ..., w[0]]`) for
    /// dynamic `ink2.sconv4_y`, which multiplies `(t0+d0)*cur + ... + (t3+d3)*h0`.
    fn w_conv_rev(&mut self, key: &str) -> Result<Tensor> {
        let name = format!("{key}\0t_rev");
        if let Some(t) = self.loaded.get(&name) {
            return Ok(t.clone());
        }
        let (data, shape) = self.src.tensor(key)?;
        if shape.len() != 2 {
            bail!("inkling2: expected 2D conv weight `{key}`, got {shape:?}");
        }
        let (r, c) = (shape[0], shape[1]);
        let mut o = vec![0f32; r * c];
        for i in 0..r {
            for j in 0..c {
                o[(c - 1 - j) * r + i] = data[i * c + j];
            }
        }
        Ok(self.synth(&name, o, &[c, r]))
    }

    /// Transposed relative-bias projection `[d_rel, ext + 1]` with zero tail
    /// column `ext` so `r_flat @ proj_pad` produces `tab` directly without a `cat`.
    fn w_rel_bias_pad(&mut self, key: &str) -> Result<Tensor> {
        let name = format!("{key}\0t_pad");
        if let Some(t) = self.loaded.get(&name) {
            return Ok(t.clone());
        }
        let (data, shape) = self.src.tensor(key)?;
        if shape.len() != 2 {
            bail!("inkling2: expected 2D rel bias `{key}`, got {shape:?}");
        }
        let (ext, d_rel) = (shape[0], shape[1]);
        let mut o = vec![0f32; d_rel * (ext + 1)];
        for i in 0..ext {
            for j in 0..d_rel {
                o[j * (ext + 1) + i] = data[i * d_rel + j];
            }
        }
        Ok(self.synth(&name, o, &[d_rel, ext + 1]))
    }

    /// `x · Wᵀ` for the `[out, in]` weight `key`, packed when stored packed.
    fn lin(&mut self, key: &str, x: &Tensor) -> Result<Tensor> {
        if let Some((wq, scheme, out_dim)) = self.packed_linear_param(key)? {
            return Ok(x.dequant_matmul(&wq, scheme, out_dim));
        }
        let w = self.w(key, true)?;
        Ok(rlx_expr!(x @ w))
    }

    /// `x · Wᵀ` for each `(key, x)`. Dense weights reading the same input
    /// are concatenated here into one `[in, Σ out]` weight; when `ink2` fused
    /// ops are active for prefill (`t > 16`), packed `Q8_0` groups sharing an
    /// input emit `ink2.qkv_segmented5` / `ink2.qkv_segmented`.
    fn lin_many(&mut self, req: &[(String, &Tensor)]) -> Result<Vec<Tensor>> {
        let mut out: Vec<Option<Tensor>> = vec![None; req.len()];
        let mut groups: Vec<(rlx_ir::NodeId, Vec<usize>)> = Vec::new();
        let mut q8_groups: Vec<(rlx_ir::NodeId, Vec<usize>)> = Vec::new();
        let use_qkv_seg = self.cuda_fused_only() && self.t() > 16 && self.t() <= 2048;
        for (i, (key, x)) in req.iter().enumerate() {
            if self.src.is_packed_linear(key) {
                let mut batched = false;
                if use_qkv_seg
                    && let Some((_, QuantScheme::GgufQ8_0, _)) = self.packed_linear_param(key)?
                {
                    let k = dims(x)[1];
                    if k <= 3072 && k.is_multiple_of(128) {
                        match q8_groups.iter_mut().find(|(id, _)| *id == x.id()) {
                            Some((_, g)) => g.push(i),
                            None => q8_groups.push((x.id(), vec![i])),
                        }
                        batched = true;
                    }
                }
                if !batched {
                    out[i] = Some(self.lin(key, x)?);
                }
                continue;
            }
            match groups.iter_mut().find(|(id, _)| *id == x.id()) {
                Some((_, g)) => g.push(i),
                None => groups.push((x.id(), vec![i])),
            }
        }
        for (_, g) in q8_groups {
            let mut pos = 0usize;
            while pos < g.len() {
                let rem = g.len() - pos;
                let take = if rem >= 5 {
                    5
                } else if rem >= 3 {
                    3
                } else {
                    0
                };
                if take == 0 {
                    let idx = g[pos];
                    out[idx] = Some(self.lin(&req[idx].0, req[idx].1)?);
                    pos += 1;
                    continue;
                }
                let slice = &g[pos..pos + take];
                let x = req[slice[0]].1;
                let (rows, k) = (self.t(), dims(x)[1]);
                let mut ws = Vec::with_capacity(take);
                let mut ns = Vec::with_capacity(take);
                for &idx in slice {
                    let (wq, _, n) = self.packed_linear_param(&req[idx].0)?.unwrap();
                    ws.push(wq);
                    ns.push(n);
                }
                let total_n: usize = ns.iter().sum();
                let (op_name, attrs) = if take == 5 {
                    let mut a = Vec::with_capacity(32);
                    for &n in &ns {
                        a.extend_from_slice(&(n as i32).to_le_bytes());
                    }
                    a.extend_from_slice(&(k as i32).to_le_bytes());
                    a.extend_from_slice(&(rows as i32).to_le_bytes());
                    a.extend_from_slice(&0i32.to_le_bytes());
                    ("ink2.qkv_segmented5", a)
                } else {
                    let mut a = Vec::with_capacity(20);
                    for &n in &ns {
                        a.extend_from_slice(&(n as i32).to_le_bytes());
                    }
                    a.extend_from_slice(&(k as i32).to_le_bytes());
                    a.extend_from_slice(&(rows as i32).to_le_bytes());
                    ("ink2.qkv_segmented", a)
                };
                let mut ins = Vec::with_capacity(1 + take);
                ins.push(x);
                for w in &ws {
                    ins.push(w);
                }
                let joined = self
                    .s
                    .custom_op_packed(op_name, attrs, &ins, f32s(&[rows, total_n]));
                let mut col = 0usize;
                for (&idx, &n) in slice.iter().zip(&ns) {
                    out[idx] = Some(joined.narrow(1, col, n));
                    col += n;
                }
                pos += take;
            }
        }
        for (_, g) in groups {
            if g.len() == 1 {
                out[g[0]] = Some(self.lin(&req[g[0]].0, req[g[0]].1)?);
                continue;
            }
            let name = format!(
                "{}\0cat",
                g.iter()
                    .map(|&i| req[i].0.as_str())
                    .collect::<Vec<_>>()
                    .join("+")
            );
            let (w, widths) = match self.fused.get(&name) {
                Some(f) => f.clone(),
                None => {
                    let mut widths = Vec::with_capacity(g.len());
                    let parts: Vec<(Vec<f32>, Vec<usize>)> = g
                        .iter()
                        .map(|&i| self.src.tensor(&req[i].0))
                        .collect::<Result<_>>()?;
                    let k = parts[0].1[1];
                    if parts.iter().any(|(_, sh)| sh.len() != 2 || sh[1] != k) {
                        bail!("inkling2: projections fused on one input disagree on its width");
                    }
                    let total: usize = parts.iter().map(|(_, sh)| sh[0]).sum();
                    // [out_j, in] row-major each → [in, Σ out] row-major.
                    let mut cat_w = vec![0f32; k * total];
                    let mut col = 0;
                    for (data, sh) in &parts {
                        let o = sh[0];
                        for r in 0..o {
                            for c in 0..k {
                                cat_w[c * total + col + r] = data[r * k + c];
                            }
                        }
                        col += o;
                        widths.push(o);
                    }
                    let t = self.synth(&name, cat_w, &[k, total]);
                    self.fused.insert(name, (t.clone(), widths.clone()));
                    (t, widths)
                }
            };
            let x = req[g[0]].1;
            let y = rlx_expr!(x @ w);
            let mut col = 0;
            for (&i, &o) in g.iter().zip(&widths) {
                out[i] = Some(y.narrow(1, col, o));
                col += o;
            }
        }
        Ok(out.into_iter().map(Option::unwrap).collect())
    }

    /// An expert bank and, for packed ones, its per-expert factor.
    fn bank(&mut self, key: &str) -> Result<(Bank, Option<Tensor>)> {
        if let Some(b) = self.banks.get(key).cloned() {
            let scale = self.loaded.get(&format!("{key}\0s")).cloned();
            return Ok((b, scale));
        }
        let (bank, scale) = match self.src.packed_bank_ref(key)? {
            Some((p, bytes)) => {
                let name = format!("{key}\0q");
                let wq = self.s.param(&name, Shape::new(&[bytes.len()], DType::U8));
                let b = p.bank;
                self.packed.push((name, bytes));
                let scale = p.scale.map(|s| {
                    let n = s.len();
                    self.synth(&format!("{key}\0s"), s, &[n])
                });
                let bank = match p.mlx_scales {
                    Some(gs) => {
                        let shape = [
                            b.num_experts,
                            b.out_dim,
                            gs.len() / (b.num_experts * b.out_dim),
                        ];
                        let zeros = vec![0f32; gs.len()];
                        Bank::Mlx {
                            codes: wq,
                            scales: self.synth(&format!("{key}\0gs"), gs, &shape),
                            biases: self.synth(&format!("{key}\0gb"), zeros, &shape),
                            scheme: b.scheme,
                            out: b.out_dim,
                        }
                    }
                    None => Bank::Packed(wq, b.scheme, b.out_dim),
                };
                (bank, scale)
            }
            None => {
                // Dense banks carry their per-expert factor already.
                let (data, shape) = self.src.tensor(key)?;
                let (e, out, inp) = (shape[0], shape[1], shape[2]);
                let mut t = vec![0f32; data.len()];
                for x in 0..e {
                    for o in 0..out {
                        for i in 0..inp {
                            t[(x * inp + i) * out + o] = data[(x * out + o) * inp + i];
                        }
                    }
                }
                (Bank::Dense(self.synth(key, t, &[e, inp, out])), None)
            }
        };
        self.banks.insert(key.to_string(), bank.clone());
        Ok((bank, scale))
    }

    fn input(&mut self, name: &str) -> Result<Tensor> {
        self.loaded
            .get(&format!("\0in.{name}"))
            .cloned()
            .ok_or_else(|| anyhow!("inkling2: input `{name}` not declared"))
    }

    fn declare(&mut self, name: &str, shape: &[usize]) {
        let t = self.s.input(name, f32s(shape));
        self.loaded.insert(format!("\0in.{name}"), t);
    }

    /// RMS norm over the last axis via `ink2.rms_norm` when enabled, or primitive ops.
    fn ink2_rms(&mut self, x: &Tensor, w: Option<&Tensor>, eps: f32) -> Option<Tensor> {
        if !self.ink2_fused_enabled() {
            return None;
        }
        let x_dims = dims(x);
        let d = *x_dims.last()?;
        if d == 0 || d > 4096 || !d.is_multiple_of(4) {
            return None;
        }
        let total: usize = x_dims.iter().product();
        let rows = total / d;
        let mut attrs = Vec::with_capacity(16);
        attrs.extend_from_slice(&(rows as i32).to_le_bytes());
        attrs.extend_from_slice(&(d as i32).to_le_bytes());
        attrs.extend_from_slice(&eps.to_le_bytes());
        attrs.extend_from_slice(&0i32.to_le_bytes());
        let ins: Vec<&Tensor> = match w {
            Some(wt) => vec![x, wt],
            None => vec![x],
        };
        Some(self.s.custom_op_packed("ink2.rms_norm", attrs, &ins, f32s(&x_dims)))
    }

    /// Unweighted RMS norm over the last axis.
    fn rms(&mut self, x: &Tensor, eps: f32) -> Tensor {
        if let Some(y) = self.ink2_rms(x, None, eps) {
            return y;
        }
        let w = *dims(x).last().unwrap();
        let one = self.synth(&format!("inkling2.ones.{w}"), vec![1.0; w], &[w]);
        let zero = self.synth(&format!("inkling2.zeros.{w}"), vec![0.0; w], &[w]);
        rlx_expr!(x.rms_norm(one, zero, ~eps))
    }

    fn rms_w(&mut self, key: &str, x: &Tensor) -> Result<Tensor> {
        let g = self.w(key, false)?;
        let eps = self.cfg.eps;
        if let Some(y) = self.ink2_rms(x, Some(&g), eps) {
            return Ok(y);
        }
        let w = self.cfg.hidden;
        let zero = self.synth(&format!("inkling2.zeros.{w}"), vec![0.0; w], &[w]);
        Ok(rlx_expr!(x.rms_norm(g, zero, ~eps)))
    }

    fn softcap(&mut self, x: &Tensor, cap: f32) -> Tensor {
        let (c, inv) = (self.c(cap), self.c(1.0 / cap));
        rlx_expr!(tanh(x * inv) * c)
    }

    /// Scale each row of the last axis down to an L2 norm of at most `thr`,
    /// after the optional per-head scale and optional per-token `tau` multiplier.
    fn clip_tau(
        &mut self,
        x: &Tensor,
        scale: Option<&str>,
        thr: f32,
        tau: Option<&Tensor>,
    ) -> Result<Tensor> {
        let x_dims = dims(x);
        if self.ink2_fused_enabled() {
            let d = *x_dims.last().unwrap();
            let total: usize = x_dims.iter().product();
            let rows = total / d.max(1);
            let heads = if x_dims.len() >= 2 {
                x_dims[x_dims.len() - 2]
            } else {
                1
            };
            let scale_rows = if scale.is_some() || tau.is_some() {
                heads as i32
            } else {
                0
            };
            let flags = u32::from(scale.is_some()) | (u32::from(tau.is_some()) << 1);
            let mut attrs = Vec::with_capacity(28);
            attrs.extend_from_slice(&(rows as i32).to_le_bytes());
            attrs.extend_from_slice(&(d as i32).to_le_bytes());
            attrs.extend_from_slice(&thr.to_le_bytes());
            attrs.extend_from_slice(&1e-6f32.to_le_bytes());
            attrs.extend_from_slice(&0i32.to_le_bytes());
            attrs.extend_from_slice(&flags.to_le_bytes());
            attrs.extend_from_slice(&scale_rows.to_le_bytes());
            let scale_t = match scale {
                Some(k) => Some(self.w(k, false)?),
                None => None,
            };
            let mut ins: Vec<&Tensor> = vec![x];
            if let Some(s) = &scale_t {
                ins.push(s);
            }
            if let Some(tv) = tau {
                ins.push(tv);
            }
            return Ok(self
                .s
                .custom_op_packed("ink2.l2_clip", attrs, &ins, f32s(&x_dims)));
        }
        let mut out = if self.fused_gpu_ops {
            let d = *x_dims.last().unwrap();
            let total: usize = x_dims.iter().product();
            let rows = total / d.max(1);
            let heads = if x_dims.len() >= 2 {
                x_dims[x_dims.len() - 2]
            } else {
                1
            };
            let (scale_t, has_scale) = match scale {
                Some(k) => (self.w(k, false)?, 1u32),
                None => (x.clone(), 0u32),
            };
            let mut attrs = Vec::with_capacity(24);
            attrs.extend_from_slice(&(rows as u32).to_le_bytes());
            attrs.extend_from_slice(&(d as u32).to_le_bytes());
            attrs.extend_from_slice(&(heads as u32).to_le_bytes());
            attrs.extend_from_slice(&has_scale.to_le_bytes());
            attrs.extend_from_slice(&thr.to_le_bytes());
            attrs.extend_from_slice(&1e-6f32.to_le_bytes());
            self.s
                .custom_op_packed(OP_L2_ROW_CLIP, attrs, &[x, &scale_t], f32s(&x_dims))
        } else {
            let x = match scale {
                Some(k) => {
                    let s = self.w(k, false)?;
                    rlx_expr!(x * s)
                }
                None => x.clone(),
            };
            let (thr, tiny, one) = (self.c(thr), self.c(1e-6), self.c(1.0));
            let last = [dims(&x).len() - 1];
            rlx_expr!(x * minimum(thr / (sqrt((x * x).sum(~last, true)) + tiny), one))
        };
        if let Some(tv) = tau {
            out = rlx_expr!(out * tv);
        }
        Ok(out)
    }

    /// Cached per-`Kind` relative-index tensor clamped for `ink2.gqa_*_attn`.
    fn attn_rel_idx(&mut self, kind: Kind, ext: i64, rel_idx: &Tensor, keep: &Tensor) -> Tensor {
        if let Some(t) = self.attn_idx.get(&kind) {
            return t.clone();
        }
        let (ext_f, one) = (self.c(ext as f32), self.c(1.0));
        let idx = rlx_expr!(rel_idx * keep + ext_f * (one - keep));
        self.attn_idx.insert(kind, idx.clone());
        idx
    }

    /// Depth attention over `[blocks…, cur]` (each `[t, D]`) returning `nq`
    /// `[t, D]` tensors directly, optionally fusing trailing RMS norm `norm_w`.
    fn mix_vec(
        &mut self,
        blocks: &[Tensor],
        cur: &Tensor,
        q: &Tensor,
        norm_w: Option<&Tensor>,
    ) -> Vec<Tensor> {
        let (t, d) = (self.t(), self.cfg.hidden);
        let n_src = blocks.len() + 1;
        let nq = dims(q).iter().product::<usize>() / d;
        if self.ink2_fused_enabled() && n_src <= 16 && d.is_multiple_of(4) {
            let res_scale = 1.0f32 / (d as f32).sqrt();
            let q2 = q.reshape([nq as i64, d as i64]);
            let mut attrs = Vec::with_capacity(28);
            attrs.extend_from_slice(&(n_src as i32).to_le_bytes());
            attrs.extend_from_slice(&(d as i32).to_le_bytes());
            attrs.extend_from_slice(&1e-6f32.to_le_bytes());
            attrs.extend_from_slice(&res_scale.to_le_bytes());
            attrs.extend_from_slice(&0i32.to_le_bytes());
            attrs.extend_from_slice(&u32::from(norm_w.is_some()).to_le_bytes());
            attrs.extend_from_slice(&(t as i32).to_le_bytes());
            let mut mixed = Vec::with_capacity(nq);
            for j in 0..nq {
                let qj = if nq == 1 {
                    q2.clone()
                } else {
                    q2.narrow(0, j, 1)
                };
                let mut ins: Vec<&Tensor> = Vec::with_capacity(2 + n_src);
                ins.push(&qj);
                if let Some(nw) = norm_w {
                    ins.push(nw);
                }
                for b in blocks {
                    ins.push(b);
                }
                ins.push(cur);
                mixed.push(self.s.custom_op_packed(
                    "ink2.ar_mix",
                    attrs.clone(),
                    &ins,
                    f32s(&[t, d]),
                ));
            }
            return mixed;
        }
        let m = self.mix(blocks, cur, q);
        (0..nq).map(|j| self.pick(&m, j)).collect()
    }

    fn mix_key_vec(
        &mut self,
        blocks: &[Tensor],
        cur: &Tensor,
        key: &str,
        norm_key: Option<&str>,
    ) -> Result<Vec<Tensor>> {
        let q = self.w(key, false)?;
        let norm_w = match norm_key {
            Some(nk) if self.ink2_fused_enabled() && (self.cfg.eps - 1e-6).abs() < 1e-12 => {
                Some(self.w(nk, false)?)
            }
            _ => None,
        };
        let outs = self.mix_vec(blocks, cur, &q, norm_w.as_ref());
        if norm_w.is_none() && let Some(nk) = norm_key {
            return outs.into_iter().map(|x| self.rms_w(nk, &x)).collect();
        }
        Ok(outs)
    }

    /// Depth attention over `[blocks…, cur]` (each `[t, D]`) with queries
    /// `q` (`[n_q, D]` or `[D]`): `[t, n_q, D]` mixes of the normalized states.
    fn mix(&mut self, blocks: &[Tensor], cur: &Tensor, q: &Tensor) -> Tensor {
        let (t, d) = (self.t() as i64, self.cfg.hidden as i64);
        let n = blocks.len() as i64 + 1;
        let nq = dims(q).iter().product::<usize>() as i64 / d;
        let parts: Vec<Tensor> = blocks
            .iter()
            .chain(std::iter::once(cur))
            .map(|b| b.reshape(vec![t, 1, d]))
            .collect();
        let st = cat(&parts.iter().collect::<Vec<_>>(), 1);
        let st = self.rms(&st, 1e-6);
        let (qt, flat) = (
            q.reshape([nq, d]).transpose([1, 0]),
            st.reshape([t * n, d]),
        );
        let inv = self.c(1.0 / (d as f32).sqrt());
        let (sh, pt) = ([t, n, nq], [0usize, 2, 1]);
        rlx_expr!((((flat @ qt) * inv).reshape(~sh).softmax(1)).transpose(~pt) @ st)
    }

    /// Row `j` of a `[t, n, D]` mix as `[t, D]`.
    fn pick(&self, m: &Tensor, j: usize) -> Tensor {
        let sh = [self.t() as i64, self.cfg.hidden as i64];
        rlx_expr!(m.narrow(1, ~j, 1).reshape(~sh))
    }

    /// Causal depthwise conv with residual over `x` `[t, C]`, history `state`
    /// `[K-1, C]`, taps `[K, C]` at `wkey`, optional per-head dynamic taps
    /// `[t, heads·K]`, and optional fused trailing `residual` (`out + res`).
    fn conv(
        &mut self,
        x: &Tensor,
        state: &Tensor,
        wkey: &str,
        dynamic: Option<(&Tensor, usize)>,
        res: Option<&Tensor>,
    ) -> Result<(Tensor, ConvTail)> {
        let (k, t) = (self.cfg.conv_k, self.t());
        let c = dims(x)[1];
        if self.ink2_fused_enabled() && k == 4 {
            let w = if dynamic.is_some() {
                self.w_conv_rev(wkey)?
            } else {
                self.w(wkey, true)?
            };
            let heads = dynamic.map(|(_, h)| h as i32).unwrap_or(1);
            let flags = u32::from(dynamic.is_some()) | (u32::from(res.is_some()) << 1);
            let mut attrs = Vec::with_capacity(20);
            attrs.extend_from_slice(&(c as i32).to_le_bytes());
            attrs.extend_from_slice(&heads.to_le_bytes());
            attrs.extend_from_slice(&0i32.to_le_bytes());
            attrs.extend_from_slice(&flags.to_le_bytes());
            attrs.extend_from_slice(&(t as i32).to_le_bytes());
            let mut ins: Vec<&Tensor> = vec![state, x, &w];
            if let Some((dynw, _)) = dynamic {
                ins.push(dynw);
            }
            if let Some(r) = res {
                ins.push(r);
            }
            let out = self
                .s
                .custom_op_packed("ink2.sconv4_y", attrs, &ins, f32s(&[t, c]));
            let tail = if t == 1 {
                ConvTail::Ready(self.s.custom_op_packed(
                    "ink2.sconv4_shift",
                    (c as i32).to_le_bytes().to_vec(),
                    &[state, x],
                    f32s(&[3, c]),
                ))
            } else if self.cuda_fused_only() {
                let tail_in = self.input(TAIL_INPUT)?;
                let mut t_attrs = Vec::with_capacity(8);
                t_attrs.extend_from_slice(&(c as i32).to_le_bytes());
                t_attrs.extend_from_slice(&(t as i32).to_le_bytes());
                ConvTail::Ready(self.s.custom_op_packed(
                    "ink2.sconv4_tail3",
                    t_attrs,
                    &[state, x, &tail_in],
                    f32s(&[3, c]),
                ))
            } else {
                ConvTail::HistoryPlusX(cat(&[state, x], 0))
            };
            return Ok((out, tail));
        }
        let w = self.w(wkey, true)?; // [K, C]
        let xx = cat(&[state, x], 0);
        if self.fused_gpu_ops {
            let taps = if dynamic.is_some() { 2 * k + 1 } else { k + 1 };
            let scale = 1.0 / (taps as f32).sqrt();
            let (dyn_t, heads, has_dyn) = match dynamic {
                Some((dynw, h)) => (dynw.clone(), h as u32, 1u32),
                None => (w.clone(), 1u32, 0u32),
            };
            let mut attrs = Vec::with_capacity(24);
            attrs.extend_from_slice(&(t as u32).to_le_bytes());
            attrs.extend_from_slice(&(c as u32).to_le_bytes());
            attrs.extend_from_slice(&(k as u32).to_le_bytes());
            attrs.extend_from_slice(&heads.to_le_bytes());
            attrs.extend_from_slice(&has_dyn.to_le_bytes());
            attrs.extend_from_slice(&scale.to_le_bytes());
            let mut out = self.s.custom_op_packed(
                OP_CAUSAL_CONV_RESIDUAL,
                attrs,
                &[&xx, &w, &dyn_t],
                f32s(&[t, c]),
            );
            if let Some(r) = res {
                out = rlx_expr!(r + out);
            }
            return Ok((out, ConvTail::HistoryPlusX(xx)));
        }
        let mut out = x.clone();
        for j in 0..k {
            out = rlx_expr!(out + xx.narrow(0, ~j, ~t) * w.narrow(0, ~j, 1));
        }
        if let Some((dynw, heads)) = dynamic {
            let hd = c / heads;
            let (taps, win, flat) = (
                [t as i64, heads as i64, k as i64],
                [t as i64, heads as i64, hd as i64],
                [t as i64, c as i64],
            );
            for lag in 0..k {
                let back = k - 1 - lag;
                out = rlx_expr!(
                    out + (xx.narrow(0, ~back, ~t).reshape(~win)
                        * dynw.reshape(~taps).narrow(2, ~lag, 1))
                    .reshape(~flat)
                );
            }
        }
        let taps = if dynamic.is_some() { 2 * k + 1 } else { k + 1 };
        let s = self.c(1.0 / (taps as f32).sqrt());
        let mut out = rlx_expr!(out * s);
        if let Some(r) = res {
            out = rlx_expr!(r + out);
        }
        Ok((out, ConvTail::HistoryPlusX(xx)))
    }

    /// `(1 − tanh(F h))·cur + tanh(G h)·msg`, `h = D [rms(cur); rms(msg)]`.
    /// When `msg` is a packed `[4, t, D]` buffer from `ink2.ar_mix_4q`, `m_off`
    /// selects role `j` at element offset `j * t * D`.
    fn control(
        &mut self,
        layer: usize,
        ctrl: &str,
        cur: &Tensor,
        msg: &Tensor,
        m_off: usize,
    ) -> Result<Tensor> {
        let p = |s: &str| format!("blk.{layer}.loop_{ctrl}_ctrl_{s}.weight");
        let (k_down, k_forget, k_gain) = (p("down"), p("forget"), p("gain"));
        let t = self.t();
        let d = self.cfg.hidden;
        if self.ink2_fused_enabled()
            && d.is_multiple_of(4)
            && !self.src.is_packed_linear(&k_down)
            && !self.src.is_packed_linear(&k_forget)
            && !self.src.is_packed_linear(&k_gain)
        {
            let w_down = self.w(&k_down, true)?;
            let r = dims(&w_down)[1];
            if r <= 64 || (t == 1 && r <= 128) || t > 16 {
                let w_forget = self.w(&k_forget, true)?;
                let w_gain = self.w(&k_gain, true)?;
                let mut pa = Vec::with_capacity(20);
                pa.extend_from_slice(&(d as i32).to_le_bytes());
                pa.extend_from_slice(&1e-6f32.to_le_bytes());
                pa.extend_from_slice(&0i32.to_le_bytes());
                pa.extend_from_slice(&(m_off as i32).to_le_bytes());
                pa.extend_from_slice(&(t as i32).to_le_bytes());
                let joined = self.s.custom_op_packed(
                    "ink2.gate_pre",
                    pa,
                    &[cur, msg],
                    f32s(&[t, 2 * d]),
                );
                let mut po = Vec::with_capacity(24);
                po.extend_from_slice(&(d as i32).to_le_bytes());
                po.extend_from_slice(&(r as i32).to_le_bytes());
                po.extend_from_slice(&(m_off as i32).to_le_bytes());
                let (from_scratch, zeta) = if t > 16 {
                    (0i32, rlx_expr!(joined @ w_down))
                } else if r <= 64 && self.cuda_fused_only() {
                    let mut ga = Vec::with_capacity(12);
                    ga.extend_from_slice(&((2 * d) as i32).to_le_bytes());
                    ga.extend_from_slice(&(r as i32).to_le_bytes());
                    ga.extend_from_slice(&(t as i32).to_le_bytes());
                    (
                        1i32,
                        self.s.custom_op_packed(
                            "ink2.f32_gemv_kn_p1",
                            ga,
                            &[&joined, &w_down],
                            f32s(&[1]),
                        ),
                    )
                } else {
                    let mut ga = Vec::with_capacity(12);
                    ga.extend_from_slice(&((2 * d) as i32).to_le_bytes());
                    ga.extend_from_slice(&(r as i32).to_le_bytes());
                    ga.extend_from_slice(&0i32.to_le_bytes());
                    (
                        0i32,
                        self.s.custom_op_packed(
                            "ink2.f32_gemv_kn",
                            ga,
                            &[&joined, &w_down],
                            f32s(&[1, r]),
                        ),
                    )
                };
                po.extend_from_slice(&from_scratch.to_le_bytes());
                po.extend_from_slice(&0i32.to_le_bytes());
                po.extend_from_slice(&(t as i32).to_le_bytes());
                return Ok(self.s.custom_op_packed(
                    "ink2.gate_up_post",
                    po,
                    &[cur, msg, &zeta, &w_forget, &w_gain],
                    f32s(&[t, d]),
                ));
            }
        }
        let msg_view;
        let msg = if m_off != 0 || dims(msg).len() == 3 {
            let role = m_off / (t * d);
            msg_view = msg.narrow(0, role, 1).reshape([t as i64, d as i64]);
            &msg_view
        } else {
            msg
        };
        let (a, b) = (self.rms(cur, 1e-6), self.rms(msg, 1e-6));
        let h = self.lin(&k_down, &cat(&[&a, &b], 1))?;
        let gain = self.lin(&k_gain, &h)?;
        let forget = self.lin(&k_forget, &h)?;
        if self.fused_gpu_ops {
            let cur_dims = dims(cur);
            let n: usize = cur_dims.iter().product();
            return Ok(self.s.custom_op_packed(
                OP_TANH_GATE_BLEND,
                (n as u32).to_le_bytes().to_vec(),
                &[cur, msg, &forget, &gain],
                f32s(&cur_dims),
            ));
        }
        Ok(rlx_expr!(cur - tanh(forget) * cur + tanh(gain) * msg))
    }
}

enum LoopMsgs {
    Separate(Vec<Tensor>),
    Packed(Tensor),
}

impl LoopMsgs {
    fn role(&self, j: usize, t: usize, d: usize) -> (&Tensor, usize) {
        match self {
            Self::Separate(v) => (&v[j], 0),
            Self::Packed(buf) => (buf, j * t * d),
        }
    }
}

enum ConvTail {
    Ready(Tensor),
    HistoryPlusX(Tensor),
}

/// Graph outputs of one application, besides the new residual stream.
struct SlotRows {
    k: Tensor,
    v: Tensor,
    /// Convolution tails (`[K-1, C]` directly or `[history; inputs]` to gather).
    conv: Vec<ConvTail>,
}

fn attention(
    b: &mut Builder<'_>,
    app: Application,
    ins: &[Tensor; 3],
    res: Option<&Tensor>,
) -> Result<(Tensor, SlotRows)> {
    let cfg = b.cfg;
    let (l, t) = (app.layer, b.t());
    let (h, kv, hd, dr) = (cfg.heads[l], cfg.kv_heads[l], cfg.head_dim[l], cfg.d_rel);
    let kvw = kv * hd;
    let kind = Kind::of(cfg, l);
    let full = kind == Kind::Full;
    let n = b.shape.cap(kind) + t;
    let w = |s: &str| format!("blk.{l}.{s}");
    let cap = b.shape.cap(kind);
    let cache_k = b.cache(K_STATE, app.slot, cap, kv, hd)?; // [cap, kv, hd] or [kv, cap, hd]
    let cache_v = b.cache(V_STATE, app.slot, cap, kv, hd)?;
    let state = b.slot_conv(app.slot)?;
    let km = cfg.conv_k - 1;
    let (st_k, st_v, st_o) = (
        state.narrow(0, 0, km * kvw).reshape([km as i64, kvw as i64]),
        state
            .narrow(0, km * kvw, km * kvw)
            .reshape([km as i64, kvw as i64]),
        state
            .narrow(0, 2 * km * kvw, km * cfg.hidden)
            .reshape([km as i64, cfg.hidden as i64]),
    );

    let [xq, xk, xv] = ins;
    // Every projection of the three inputs at once (one fused weight per
    // distinct input, see `lin_many`): q, k, v, rel, sink, gate (+ the full
    // layers' K/V conv-tap projections).
    let mut req = vec![
        (w("attn_q.weight"), xq),
        (w("attn_k.weight"), xk),
        (w("attn_v.weight"), xv),
        (w("attn_rel.weight"), xq),
        (w("attn_sink_proj.weight"), xq),
        (w("attn_gate.weight"), xq),
    ];
    if full {
        req.push((w("attn_k_conv_proj.weight"), xk));
        req.push((w("attn_v_conv_proj.weight"), xv));
    }
    let mut proj_out = b.lin_many(&req)?.into_iter();
    let mut next = || proj_out.next().unwrap();
    let (q, k, v, r, sinks, gate) = (next(), next(), next(), next(), next(), next());
    let (dk, dv) = if full {
        (Some(next()), Some(next()))
    } else {
        (None, None)
    };
    let (k, tail_k) = b.conv(
        &k,
        &st_k,
        &w("attn_k_conv.weight"),
        dk.as_ref().map(|d| (d, kv)),
        None,
    )?;
    let (v, tail_v) = b.conv(
        &v,
        &st_v,
        &w("attn_v_conv.weight"),
        dv.as_ref().map(|d| (d, kv)),
        None,
    )?;

    let (ti, hi, kvi, hdi, dri) = (t as i64, h as i64, kv as i64, hd as i64, dr as i64);
    let tau = if full {
        Some(b.input(TAU_INPUT)?.reshape(vec![ti, 1, 1]))
    } else {
        None
    };
    let q3 = b.clip_tau(
        &q.reshape(vec![ti, hi, hdi]),
        Some(&w("attn_q_clip.weight")),
        cfg.qk_clip,
        tau.as_ref(),
    )?;
    let k3 = b.clip_tau(&k.reshape(vec![ti, kvi, hdi]), None, cfg.qk_clip, None)?;
    let v3 = b.rms(&v.reshape(vec![ti, kvi, hdi]), cfg.eps);
    let r3 = b.clip_tau(
        &r.reshape(vec![ti, hi, dri]),
        Some(&w("attn_rel_clip.weight")),
        cfg.rel_clip,
        tau.as_ref(),
    )?;

    let flat = [ti, kvw as i64];
    let (k_new, v_new) = (k3.reshape(flat), v3.reshape(flat));
    let groups = h / kv.max(1);
    let use_gqa_decode = b.gqa_decode_attn_enabled()
        && t == 1
        && hd == 128
        && hd == b.kv_row
        && matches!(kv, 2 | 4 | 8)
        && h == kv * 3;
    let use_rocm_gqa_prompt = !use_gqa_decode
        && b.rocm_gqa_prompt_enabled()
        && t > 1
        && hd == 128
        && hd == b.kv_row
        && matches!(kv, 2 | 4 | 8)
        && h == kv * 3;
    let use_fused_attn = !use_gqa_decode
        && !use_rocm_gqa_prompt
        && b.cuda_fused_only()
        && h.is_multiple_of(kv)
        && hd <= 128
        && (hd & 3) == 0
        && if t > 16 {
            hd == 128 && groups <= 3 && n <= 32768
        } else {
            t * groups <= 64 && n <= 12288
        };
    let o = if use_gqa_decode {
        let ring_last_slot = cap - 1;
        let k_ring = b.kv_append_ring(&cache_k, &k3, ring_last_slot);
        let v_ring = b.kv_append_ring(&cache_v, &v3, ring_last_slot);
        let proj_pad = b.w_rel_bias_pad(&w("attn_rel_bias.weight"))?;
        let ext = dims(&proj_pad)[1] as i64 - 1;
        let r_flat = r3.reshape([h as i64, dri]);
        let tab = rlx_expr!(r_flat @ proj_pad).reshape([hi, ext + 1]);
        let kv_len = b.input(KV_LEN_INPUT)?;
        let win = if kind == Kind::Swa {
            cfg.window as i32
        } else {
            0
        };
        let qk_scale = 1.0f32 / (hd as f32).sqrt();
        let flags = KREG_GQA_FLAG_FUSED_REL_BIAS | KREG_GQA_FLAG_HAS_GATE;
        let mut attrs = Vec::with_capacity(36);
        attrs.extend_from_slice(&(h as u32).to_le_bytes());
        attrs.extend_from_slice(&(kv as u32).to_le_bytes());
        attrs.extend_from_slice(&(hd as u32).to_le_bytes());
        attrs.extend_from_slice(&(ring_last_slot as i32).to_le_bytes());
        attrs.extend_from_slice(&(cap as i32).to_le_bytes());
        attrs.extend_from_slice(&(ext as i32).to_le_bytes());
        attrs.extend_from_slice(&win.to_le_bytes());
        attrs.extend_from_slice(&qk_scale.to_le_bytes());
        attrs.extend_from_slice(&flags.to_le_bytes());
        b.s.custom_op_packed(
            "ink2.gqa_decode_attn",
            attrs,
            &[&q3, &k_ring, &v_ring, &tab, &sinks, &gate, &kv_len],
            f32s(&[1, h * hd]),
        )
    } else if use_rocm_gqa_prompt {
        let proj_pad = b.w_rel_bias_pad(&w("attn_rel_bias.weight"))?;
        let ext = dims(&proj_pad)[1] as i64 - 1;
        let kv_len = b.input(KV_LEN_INPUT)?;
        let win = if kind == Kind::Swa {
            cfg.window as i32
        } else {
            0
        };
        let qk_scale = 1.0f32 / (hd as f32).sqrt();
        let onthefly_rel = t >= 64
            && dr == 16
            && env_nonempty_enabled("RLX_ROCM_KERNEL_ALLOW_INEXACT")
            && !matches!(
                std::env::var("RLX_INK2_FUSED_ATTN_ONTHEFLY_REL").as_deref(),
                Ok("0") | Ok("false") | Ok("off")
            );
        let mut flags = KREG_GQA_FLAG_FUSED_REL_BIAS | KREG_GQA_FLAG_HAS_GATE;
        if onthefly_rel {
            flags |= KREG_GQA_FLAG_ONTHEFLY_REL_PROJ;
        }
        let tab_or_r3 = if onthefly_rel {
            r3
        } else {
            let th_i = (t * h) as i64;
            let r_flat = r3.reshape([th_i, dri]);
            rlx_expr!(r_flat @ proj_pad).reshape([ti, hi, ext + 1])
        };
        let mut attrs = Vec::with_capacity(40);
        attrs.extend_from_slice(&(h as u32).to_le_bytes());
        attrs.extend_from_slice(&(kv as u32).to_le_bytes());
        attrs.extend_from_slice(&(hd as u32).to_le_bytes());
        attrs.extend_from_slice(&(cap as i32).to_le_bytes());
        attrs.extend_from_slice(&(cap as i32).to_le_bytes());
        attrs.extend_from_slice(&(ext as i32).to_le_bytes());
        attrs.extend_from_slice(&win.to_le_bytes());
        attrs.extend_from_slice(&qk_scale.to_le_bytes());
        attrs.extend_from_slice(&flags.to_le_bytes());
        attrs.extend_from_slice(&0i32.to_le_bytes());
        let op_name = if t > 16 {
            "ink2.gqa_prompt_attn"
        } else {
            "ink2.gqa_verify_attn"
        };
        let mut ins: Vec<&Tensor> = vec![
            &q3,
            &cache_k,
            &cache_v,
            &tab_or_r3,
            &sinks,
            &gate,
            &kv_len,
            &k3,
            &v3,
        ];
        if onthefly_rel {
            ins.push(&proj_pad);
        }
        b.s.custom_op_packed(op_name, attrs, &ins, f32s(&[t, h * hd]))
    } else if use_fused_attn {
        let mask = b.input(&table_input(kind, "mask"))?;
        let rel_idx = b.input(&table_input(kind, "rel"))?;
        let keep = b.input(&table_input(kind, "keep"))?;
        let kf = cat(&[&cache_k, &k3], 0);
        let vf = cat(&[&cache_v, &v3], 0);
        let th_i = (t * h) as i64;
        let proj_pad = b.w_rel_bias_pad(&w("attn_rel_bias.weight"))?;
        let ext = dims(&proj_pad)[1] as i64 - 1;
        let r_flat = r3.reshape([th_i, dri]);
        let tab = rlx_expr!(r_flat @ proj_pad).reshape([ti, hi, ext + 1]);
        let idx = b.attn_rel_idx(kind, ext, &rel_idx, &keep);
        let mut attrs = Vec::with_capacity(32);
        attrs.extend_from_slice(&(t as i32).to_le_bytes());
        attrs.extend_from_slice(&(h as i32).to_le_bytes());
        attrs.extend_from_slice(&(kv as i32).to_le_bytes());
        attrs.extend_from_slice(&(hd as i32).to_le_bytes());
        attrs.extend_from_slice(&(n as i32).to_le_bytes());
        attrs.extend_from_slice(&((ext + 1) as i32).to_le_bytes());
        attrs.extend_from_slice(&(1.0f32 / (hd as f32).sqrt()).to_le_bytes());
        attrs.extend_from_slice(&0u32.to_le_bytes());
        let op_name = if t > 16 {
            "ink2.gqa_prompt_attn"
        } else {
            "ink2.gqa_verify_attn"
        };
        b.s.custom_op_packed(
            op_name,
            attrs,
            &[&q3, &kf, &vf, &tab, &idx, &mask, &sinks, &gate],
            f32s(&[t, h * hd]),
        )
    } else {
        let mask = b.input(&table_input(kind, "mask"))?;
        let rel_idx = b.input(&table_input(kind, "rel"))?;
        let keep = b.input(&table_input(kind, "keep"))?;
        let (cache_k, cache_v) = if b.ink2_fused_enabled() {
            (cache_k.transpose([1, 0, 2]), cache_v.transpose([1, 0, 2]))
        } else {
            (cache_k, cache_v)
        };
        let proj = b.w(&w("attn_rel_bias.weight"), true)?; // [d_rel, extent]
        let ext = dims(&proj)[1] as i64;
        let inv = b.c(1.0 / (hd as f32).sqrt());
        let (ni, capi) = (n as i64, cap as i64);
        let gi = groups as i64;
        // Grouped attention without repeating K/V per query head: queries grouped
        // by their KV head (head = kv·g + j), `[t, h, hd]` → `[kv, g·t, hd]`; the
        // cache and the new rows are scored apart so neither is copied whole.
        let (q4, p_q, qg_s) = ([ti, kvi, gi, hdi], [1usize, 2, 0, 3], [kvi, gi * ti, hdi]);
        let qg = rlx_expr!(q3.reshape(~q4).transpose(~p_q).reshape(~qg_s));
        let (n3, p_kt, p_v, p_21) = (
            [ti, kvi, hdi],
            [1usize, 2, 0],
            [1usize, 0, 2],
            [0usize, 2, 1],
        );
        let (sc, sn) = ([hi, ti, capi], [hi, ti, ti]);
        // Sᵀ = K·qᵀ: the cache is read as stored; only the small `[kv, cap, g·t]`
        // product is transposed.
        let s_cache = rlx_expr!((cache_k @ qg.transpose(~p_21)).transpose(~p_21).reshape(~sc));
        let s_new = rlx_expr!((qg @ k_new.reshape(~n3).transpose(~p_kt)).reshape(~sn));
        let raw = cat(&[&s_cache, &s_new], 2); // [h, t, n]
        let p_hnd = [1usize, 0, 2];
        // Relative bias: project r on the profile table, then gather by distance.
        let (pr, pb) = ([1, dri, ext], [hi, dri, ext]);
        let (ir, ib) = ([1, ti, ni], [hi, ti, ni]);
        let table = rlx_expr!(r3.transpose(~p_hnd) @ proj.reshape(~pr).broadcast_to(~pb));
        let idx = rlx_expr!(rel_idx.reshape(~ir).broadcast_to(~ib));
        let bias = rlx_expr!(table.gather_elements(idx, 2) * keep);
        let scores = rlx_expr!(raw * inv + bias + mask);
        // The sink is one more logit per query with a zero value.
        let (sink_col, p_10) = ([hi, ti, 1], [1usize, 0]);
        let sinks = rlx_expr!(sinks.transpose(~p_10).reshape(~sink_col));
        let probs = cat(&[&scores, &sinks], 2).softmax(-1).narrow(2, 0, n);
        let pg_s = [kvi, gi * ti, ni];
        let pg = probs.reshape(pg_s);
        let (p_c, p_n) = (pg.narrow(2, 0, cap), pg.narrow(2, cap, t));
        let og = rlx_expr!(
            p_c @ cache_v + p_n @ v_new.reshape(~n3).transpose(~p_v)
        ); // [kv, g·t, hd]
        let (o4, p_o) = ([kvi, gi, ti, hdi], [2usize, 0, 1, 3]);
        let out_flat = [ti, (h * hd) as i64];
        let o = rlx_expr!(og.reshape(~o4).transpose(~p_o).reshape(~out_flat));
        rlx_expr!(o * sigmoid(gate))
    };
    let o = b.lin(&w("attn_output.weight"), &o)?;
    let (o, tail_o) = b.conv(&o, &st_o, &w("attn_post_conv.weight"), None, res)?;
    Ok((
        o,
        SlotRows {
            k: k_new,
            v: v_new,
            conv: vec![tail_k, tail_v, tail_o],
        },
    ))
}

fn moe(b: &mut Builder<'_>, l: usize, x: &Tensor) -> Result<Tensor> {
    let cfg = b.cfg;
    let (k, inter) = (cfg.top_k, cfg.moe_inter);
    let w = |s: &str| format!("blk.{l}.{s}");
    let (tu, d_u) = (b.t(), cfg.hidden);
    let (t, d) = (tu as i64, d_u as i64);
    let tk = t * k as i64;
    let ink2_fused = b.ink2_fused_enabled();
    let (idx, wts) = if ink2_fused
        && tu <= 16
        && cfg.experts <= 128
        && k <= 16
        && !b.src.is_packed_linear(&w("ffn_gate_inp.weight"))
    {
        let rw = b.w(&w("ffn_gate_inp.weight"), true)?;
        let bias = b.w(&w("exp_probs_b.bias"), false)?;
        let mut attrs = Vec::with_capacity(20);
        attrs.extend_from_slice(&(d_u as i32).to_le_bytes());
        attrs.extend_from_slice(&(cfg.experts as i32).to_le_bytes());
        attrs.extend_from_slice(&(k as i32).to_le_bytes());
        attrs.extend_from_slice(&cfg.route_scale.to_le_bytes());
        attrs.extend_from_slice(&(tu as i32).to_le_bytes());
        let rout = b.s.custom_op_packed(
            "ink2.moe_router",
            attrs,
            &[x, &rw, &bias],
            f32s(&[2 * tk as usize]),
        );
        let idx = rout.narrow(0, 0, tk as usize).reshape([t, k as i64]);
        let wts = rout
            .narrow(0, tk as usize, tk as usize)
            .reshape([t, k as i64]);
        (idx, wts)
    } else {
        let logits = b.lin(&w("ffn_gate_inp.weight"), x)?; // [t, E]
        let bias = b.w(&w("exp_probs_b.bias"), false)?;
        let (tiny, route) = (b.c(1e-20), b.c(cfg.route_scale));
        let scores = rlx_expr!(sigmoid(logits));
        let idx = rlx_expr!((scores + bias).top_k(~k));
        let picked = rlx_expr!(scores.gather_elements(idx, 1));
        let ax1 = [1usize];
        let wts = rlx_expr!(picked / (picked.sum(~ax1, true) + tiny) * route);
        (idx, wts)
    };
    let (gu, s_gu) = b.bank(&w("ffn_gate_up_exps.weight"))?;
    let (dn, s_dn) = b.bank(&w("ffn_down_exps.weight"))?;
    if b.cuda_fused_only()
        && tu > 4
        && tu <= 1024
        && d_u <= 2304
        && d_u.is_multiple_of(128)
        && inter <= 1152
        && inter.is_multiple_of(64)
        && cfg.experts <= 128
        && tk as usize <= 8192
        && let (Bank::Packed(w13, s13, _), Bank::Packed(w2, s2, _)) = (&gu, &dn)
        && s13 == s2
        && matches!(s13, QuantScheme::GgufNVFP4 | QuantScheme::GgufQ8_0)
    {
        let is_q8 = i32::from(*s13 == QuantScheme::GgufQ8_0);
        let scale_mask = u32::from(s_gu.is_some()) | (u32::from(s_dn.is_some()) << 1);
        let mut attrs = Vec::with_capacity(44);
        attrs.extend_from_slice(&(tu as i32).to_le_bytes());
        attrs.extend_from_slice(&(d_u as i32).to_le_bytes());
        attrs.extend_from_slice(&(inter as i32).to_le_bytes());
        attrs.extend_from_slice(&(cfg.experts as i32).to_le_bytes());
        attrs.extend_from_slice(&(k as i32).to_le_bytes());
        attrs.extend_from_slice(&0i32.to_le_bytes());
        attrs.extend_from_slice(&is_q8.to_le_bytes());
        attrs.extend_from_slice(&0i32.to_le_bytes());
        attrs.extend_from_slice(&scale_mask.to_le_bytes());
        attrs.extend_from_slice(&cfg.gate_softcap.to_le_bytes());
        attrs.extend_from_slice(&cfg.up_softcap.to_le_bytes());
        let mut ins: Vec<&Tensor> = vec![x, w13, w2, &idx, &wts];
        if let Some(s) = &s_gu {
            ins.push(s);
        }
        if let Some(s) = &s_dn {
            ins.push(s);
        }
        return Ok(b
            .s
            .custom_op_packed("ink2.moe_ffn_prefill", attrs, &ins, f32s(&[tu, d_u])));
    }
    // All k routed slots at once: row r = token r / k, slot r % k — one
    // gate/up and one down expert matmul per layer instead of k of each.
    let (rows, col, xb, xs) = ([tk], [tk, 1], [t, 1, d], [t, k as i64, d]);
    let flat_x = [tk, d];
    let eidx = rlx_expr!(idx.reshape(~rows));
    let direct_used = ink2_fused
        && tu == 1
        && k > 1
        && std::env::var("INK2_MOE_DIRECT_USED").map(|v| v != "0").unwrap_or(true)
        && matches!(&gu, Bank::Packed(_, QuantScheme::GgufNVFP4, _));
    let mut y = if direct_used {
        gu.issue_used(x, &eidx, k)
    } else {
        let xk = rlx_expr!(x.reshape(~xb).broadcast_to(~xs).reshape(~flat_x));
        gu.issue(&xk, &eidx)
    };
    let hidden = if ink2_fused {
        let mut attrs = Vec::with_capacity(20);
        attrs.extend_from_slice(&(tk as i32).to_le_bytes());
        attrs.extend_from_slice(&(inter as i32).to_le_bytes());
        attrs.extend_from_slice(&cfg.gate_softcap.to_le_bytes());
        attrs.extend_from_slice(&cfg.up_softcap.to_le_bytes());
        attrs.extend_from_slice(&0i32.to_le_bytes());
        let mut ins: Vec<&Tensor> = vec![&y];
        if let Some(s) = &s_gu {
            ins.push(s);
            ins.push(&eidx);
        }
        b.s.custom_op_packed(
            "ink2.softcap_swiglu",
            attrs,
            &ins,
            f32s(&[tk as usize, inter]),
        )
    } else {
        if let Some(s) = &s_gu {
            y = rlx_expr!(y * s.gather(eidx, 0).reshape(~col));
        }
        if b.fused_gpu_ops {
            let mut attrs = Vec::with_capacity(16);
            attrs.extend_from_slice(&(tk as u32).to_le_bytes());
            attrs.extend_from_slice(&(inter as u32).to_le_bytes());
            attrs.extend_from_slice(&cfg.gate_softcap.to_le_bytes());
            attrs.extend_from_slice(&cfg.up_softcap.to_le_bytes());
            b.s.custom_op_packed(
                OP_SOFTCAP_SWIGLU,
                attrs,
                &[&y],
                f32s(&[tk as usize, inter]),
            )
        } else {
            let (gate, up) = (y.narrow(1, 0, inter), y.narrow(1, inter, inter));
            let a = b.softcap(&gate, cfg.gate_softcap);
            let u = b.softcap(&up, cfg.up_softcap);
            rlx_expr!(a * sigmoid(gate) * u)
        }
    };
    let mut y = dn.issue(&hidden, &eidx);
    if ink2_fused {
        let mut attrs = Vec::with_capacity(16);
        attrs.extend_from_slice(&(k as i32).to_le_bytes());
        attrs.extend_from_slice(&(d_u as i32).to_le_bytes());
        attrs.extend_from_slice(&0i32.to_le_bytes());
        attrs.extend_from_slice(&(tu as i32).to_le_bytes());
        let mut ins: Vec<&Tensor> = vec![&y, &wts];
        if let Some(s) = &s_dn {
            ins.push(s);
            ins.push(&eidx);
        }
        return Ok(b
            .s
            .custom_op_packed("ink2.moe_combine", attrs, &ins, f32s(&[tu, d_u])));
    }
    if let Some(s) = &s_dn {
        y = rlx_expr!(y * s.gather(eidx, 0).reshape(~col));
    }
    let y = rlx_expr!(y * wts.reshape(~col));
    let ax1 = [1usize];
    Ok(rlx_expr!(y.reshape(~xs).sum(~ax1, false)))
}

/// One layer application. `msgs` holds cross-pass messages on looped passes ≥ 1.
fn layer(
    b: &mut Builder<'_>,
    app: Application,
    cur: Tensor,
    blocks: &mut Vec<Tensor>,
    msgs: Option<&LoopMsgs>,
    rows: &mut HashMap<usize, SlotRows>,
) -> Result<Tensor> {
    let cfg = b.cfg;
    let l = app.layer;
    let swa = cfg.swa[l];
    let w = |s: &str| format!("blk.{l}.{s}");
    let inp = cur.clone();
    let mut ins = [cur.clone(), cur.clone(), cur.clone()];
    let mut pre_normed = false;
    if l > 0 {
        let norm_key = (swa && msgs.is_none()).then(|| w("attn_norm.weight"));
        let m = b.mix_key_vec(
            blocks,
            &cur,
            &w("attn_res_query.weight"),
            norm_key.as_deref(),
        )?;
        pre_normed = norm_key.is_some();
        for (j, x) in ins.iter_mut().enumerate() {
            *x = m[if swa { 0 } else { j }].clone();
        }
    }
    if let Some(m) = msgs {
        let (t, d) = (b.t(), cfg.hidden);
        for (j, x) in ins.iter_mut().enumerate() {
            let (mt, off) = m.role(j, t, d);
            *x = b.control(l, CTRL[j], x, mt, off)?;
        }
    }
    if swa {
        if !pre_normed {
            let key = w("attn_norm.weight");
            if msgs.is_none() {
                let n = b.rms_w(&key, &ins[0])?;
                ins = [n.clone(), n.clone(), n];
            } else {
                for x in ins.iter_mut() {
                    *x = b.rms_w(&key, x)?;
                }
            }
        }
    } else {
        for (x, n) in ins.iter_mut().zip(["q", "k", "v"]) {
            *x = b.rms_w(&w(&format!("attn_{n}_inp_norm.weight")), x)?;
        }
    }
    let attn_res = (!l.is_multiple_of(cfg.block)).then_some(&inp);
    let (cur, mut slot) = attention(b, app, &ins, attn_res)?;
    if l.is_multiple_of(cfg.block) {
        blocks.push(inp);
    }
    let ffn_norm_key = w("ffn_norm.weight");
    let mut h = if let Some(m) = msgs {
        let mixed = b
            .mix_key_vec(blocks, &cur, &w("ffn_res_query.weight"), None)?
            .pop()
            .unwrap();
        let (mt, off) = m.role(3, b.t(), cfg.hidden);
        let h_ctrl = b.control(l, CTRL[3], &mixed, mt, off)?;
        b.rms_w(&ffn_norm_key, &h_ctrl)?
    } else {
        b.mix_key_vec(blocks, &cur, &w("ffn_res_query.weight"), Some(&ffn_norm_key))?
            .pop()
            .unwrap()
    };
    h = moe(b, l, &h)?;
    let kvw = cfg.kv_width(l);
    let km = cfg.conv_k - 1;
    let st_f = b
        .slot_conv(app.slot)?
        .narrow(0, km * (2 * kvw + cfg.hidden), km * cfg.hidden)
        .reshape([km as i64, cfg.hidden as i64]);
    let (out, tail_f) = b.conv(&h, &st_f, &w("ffn_post_conv.weight"), None, Some(&cur))?;
    slot.conv.push(tail_f);
    rows.insert(app.slot, slot);
    Ok(out)
}

/// Build the chunk graph and gather the weights it binds.
pub fn build_chunk_graph(
    cfg: &Inkling2Config,
    src: &Inkling2Source,
    shape: ChunkShape,
) -> Result<ChunkGraph> {
    build_chunk_graph_opts(cfg, src, shape, false)
}

/// Build the chunk graph with optional GPU-fused `Op::Custom` kernels.
pub fn build_chunk_graph_opts(
    cfg: &Inkling2Config,
    src: &Inkling2Source,
    shape: ChunkShape,
    fused_gpu_ops: bool,
) -> Result<ChunkGraph> {
    let gqa_decode_attn = gqa_decode_attn_supported(cfg, fused_gpu_ops);
    build_chunk_graph_with_gqa(cfg, src, shape, fused_gpu_ops, gqa_decode_attn)
}

/// Build the chunk graph with explicit control over both `fused_gpu_ops` and
/// `ink2.gqa_decode_attn` (which is CUDA-only).
pub fn build_chunk_graph_with_gqa(
    cfg: &Inkling2Config,
    src: &Inkling2Source,
    shape: ChunkShape,
    fused_gpu_ops: bool,
    gqa_decode_attn: bool,
) -> Result<ChunkGraph> {
    cfg.validate()?;
    if shape.t == 0 || shape.cap_swa == 0 || shape.cap_full == 0 {
        bail!("inkling2: chunk sizes must be positive, got {shape:?}");
    }
    if fused_gpu_ops {
        ensure_inkling_fused_ops_registered();
    }
    let (t, d) = (shape.t, cfg.hidden);
    let mut layout = ChunkLayout::new(cfg, shape);
    let gqa_decode_attn = gqa_decode_attn && gqa_decode_attn_supported(cfg, fused_gpu_ops);
    let conv_len = (cfg.conv_k - 1).max(1);
    let conv_slice = layout
        .slots
        .iter()
        .map(|s| (s.slot, (s.conv, conv_len * s.channels)))
        .collect();
    let mut b = Builder {
        s: GraphScope::new("inkling2_chunk"),
        src,
        cfg,
        shape,
        params: HashMap::new(),
        packed: Vec::new(),
        loaded: HashMap::new(),
        scalars: HashMap::new(),
        banks: HashMap::new(),
        fused: HashMap::new(),
        attn_idx: HashMap::new(),
        cache_row: layout.slots.iter().map(|s| (s.slot, s.row)).collect(),
        conv_slice,
        kv_row: layout.kv_row,
        fused_gpu_ops,
        gqa_decode_attn,
    };
    let use_gqa_decode = b.gqa_decode_attn_enabled() && t == 1;
    let use_rocm_gqa_prompt = b.rocm_gqa_prompt_enabled() && t > 1;
    let uses_kv_len = use_gqa_decode || use_rocm_gqa_prompt;
    layout.token_major_kv = b.ink2_fused_enabled();
    layout.linear_swa_kv = b.gqa_decode_attn_enabled();
    layout.uses_kv_len = uses_kv_len;
    b.declare(X_INPUT, &[t, d]);
    b.declare(RAW_INPUT, &[t, 1]);
    b.declare(TAU_INPUT, &[t, 1]);
    b.declare(TAIL_INPUT, &[cfg.conv_k - 1]);
    if !shape.all_logits {
        b.declare(LAST_INPUT, &[1]);
    }
    if uses_kv_len {
        b.declare(KV_LEN_INPUT, &[1]);
    } else {
        for kind in [Kind::Swa, Kind::Full] {
            if (0..cfg.layers).any(|l| Kind::of(cfg, l) == kind) {
                for tb in TABLES {
                    b.declare(&table_input(kind, tb), &[t, shape.cap(kind) + t]);
                }
            }
        }
    }
    b.declare(K_STATE, &[layout.cache_rows, layout.kv_row]);
    b.declare(V_STATE, &[layout.cache_rows, layout.kv_row]);
    b.declare(CONV_STATE, &[layout.conv_total]);

    let x = b.input(X_INPUT)?;
    let raw = b.input(RAW_INPUT)?;
    let normed = b.rms_w("token_embd_norm.weight", &x)?;
    let mut cur = rlx_expr!(normed + raw * (x - normed));
    let mut blocks: Vec<Tensor> = Vec::new();
    let mut rows: HashMap<usize, SlotRows> = HashMap::new();
    let apps = cfg.applications();
    // Prelude, then the looped core (extra passes restart from the prelude
    // output and read the previous pass through messages), then the coda.
    let mut prelude: Option<(Tensor, Vec<Tensor>)> = None;
    let mut i = 0;
    while i < apps.len() {
        let a = apps[i];
        let Some(lp) = cfg
            .looped
            .filter(|lp| (lp.start..lp.end).contains(&a.layer))
        else {
            cur = layer(&mut b, a, cur, &mut blocks, None, &mut rows)?;
            i += 1;
            continue;
        };
        if a.pass == 0 {
            prelude = Some((cur.clone(), blocks.clone()));
        }
        let bank = if a.pass > 0 {
            let (p, pb) = prelude
                .clone()
                .ok_or_else(|| anyhow!("loop without prelude"))?;
            let bank = (blocks[pb.len() + 1..].to_vec(), cur.clone());
            cur = p;
            blocks = pb;
            Some(bank)
        } else {
            None
        };
        for a in &apps[i..i + lp.core()] {
            let msgs = match &bank {
                Some((bb, out)) => {
                    let key = format!("blk.{}.loop_msg_query.weight", a.layer);
                    if b.ink2_fused_enabled() && bb.len() == 1 && d <= 3072 && d.is_multiple_of(4) {
                        let q = b.w(&key, false)?;
                        let (q0, q1, q2, q3) = (
                            q.narrow(0, 0, 1),
                            q.narrow(0, 1, 1),
                            q.narrow(0, 2, 1),
                            q.narrow(0, 3, 1),
                        );
                        let res_scale = 1.0f32 / (d as f32).sqrt();
                        let mut attrs = Vec::with_capacity(16);
                        attrs.extend_from_slice(&(d as i32).to_le_bytes());
                        attrs.extend_from_slice(&1e-6f32.to_le_bytes());
                        attrs.extend_from_slice(&res_scale.to_le_bytes());
                        attrs.extend_from_slice(&(t as i32).to_le_bytes());
                        let buf = b.s.custom_op_packed(
                            "ink2.ar_mix_4q",
                            attrs,
                            &[&bb[0], out, &q0, &q1, &q2, &q3],
                            f32s(&[4, t, d]),
                        );
                        Some(LoopMsgs::Packed(buf))
                    } else {
                        Some(LoopMsgs::Separate(b.mix_key_vec(bb, out, &key, None)?))
                    }
                }
                None => None,
            };
            cur = layer(&mut b, *a, cur, &mut blocks, msgs.as_ref(), &mut rows)?;
        }
        i += lp.core();
    }

    let q = b.w("output_res_query.weight", false)?;
    let mut hfin = b.mix_vec(&blocks, &cur, &q, None).pop().unwrap();
    if !shape.all_logits {
        let last = b.input(LAST_INPUT)?;
        hfin = rlx_expr!(hfin.gather(last, 0));
    }
    let hfin = b.rms_w("output_norm.weight", &hfin)?;
    let mut logits = b.lin("output.weight", &hfin)?;
    if cfg.logit_softcap > 0.0 {
        logits = b.softcap(&logits, cfg.logit_softcap);
    }
    let logits = logits.narrow(1, 0, cfg.unpadded_vocab);
    let tail = b.input(TAIL_INPUT)?;
    let flat = |x: &Tensor| x.reshape([dims(x).iter().product::<usize>() as i64]);
    let out = flat(&logits);
    let argmax_out = if b.ink2_fused_enabled()
        && !shape.all_logits
        && std::env::var("INK2_DEV_ARGMAX").map(|v| v != "0").unwrap_or(true)
    {
        let mut attrs = Vec::with_capacity(8);
        attrs.extend_from_slice(&(cfg.unpadded_vocab as i32).to_le_bytes());
        attrs.extend_from_slice(&(layout.logit_rows as i32).to_le_bytes());
        layout.has_argmax = true;
        Some(b.s.custom_op_packed(
            "ink2.argmax",
            attrs,
            &[&logits],
            f32s(&[layout.logit_rows]),
        ))
    } else {
        None
    };
    let mut conv_parts = Vec::with_capacity(layout.slots.len() * 4);
    let (mut new_k, mut new_v) = (Vec::new(), Vec::new());
    for s in &layout.slots {
        let r = rows
            .get(&s.slot)
            .ok_or_else(|| anyhow!("inkling2: slot {} never ran", s.slot))?;
        // `[t, kv·hd]` → one row per (token, head): `[t·kv, hd]`.
        let (nr, hd) = (shape.t * s.kv_heads, s.head_dim);
        let hm = [nr as i64, hd as i64];
        let (kh, vh) = (r.k.reshape(hm), r.v.reshape(hm));
        new_k.push(b.pad_row(&kh, nr, hd));
        new_v.push(b.pad_row(&vh, nr, hd));
        for c in &r.conv {
            let tail_t = match c {
                ConvTail::Ready(t) => t.clone(),
                ConvTail::HistoryPlusX(xx) => rlx_expr!(xx.gather(tail, 0)),
            };
            conv_parts.push(flat(&tail_t));
        }
    }
    let out_conv = cat(&conv_parts.iter().collect::<Vec<_>>(), 0);
    let out_k = cat(&new_k.iter().collect::<Vec<_>>(), 0);
    let out_v = cat(&new_v.iter().collect::<Vec<_>>(), 0);
    let Builder {
        mut s,
        params,
        packed,
        ..
    } = b;
    let mut outs = vec![out.id(), out_k.id(), out_v.id(), out_conv.id()];
    if let Some(am) = argmax_out {
        outs.push(am.id());
    }
    s.set_outputs(outs);
    let mut graph = s.finish();
    if use_gqa_decode {
        for node in graph.nodes_mut() {
            if let rlx_ir::Op::Custom { name, attrs, .. } = &node.op
                && name == OP_KV_APPEND_RING
            {
                let pos = u32::from_le_bytes(attrs[0..4].try_into().unwrap()) as usize;
                node.op = rlx_ir::Op::KvAppend { axis: 0, pos };
            }
        }
    }
    Ok(ChunkGraph {
        graph,
        params,
        packed,
        layout,
    })
}
