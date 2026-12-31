// RLX — Custom IR OpExtension + CpuKernel (`rlx.retrieval_bank_read`).
// Metal execution delegates seamlessly through `rlx-metal`'s existing `OnnxHostDelegate`.

use std::sync::{Arc, Once};

use rlx_cpu::op_registry::{CpuKernel, CpuTensorMut, CpuTensorRef, register_cpu_kernel};
use rlx_ir::op_registry::{OpExtension, register_op};
use rlx_ir::{DType, Shape};

use crate::bank::{BankRegistry, RetrievalBank};

pub const OP_RETRIEVAL_BANK_READ: &str = "rlx.retrieval_bank_read";

/// Binary attributes packed into `Op::Custom { name: OP_RETRIEVAL_BANK_READ, attrs }`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RetrievalBankReadAttrs {
    pub bank_id: u64,
    pub layer_idx: u32,
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub top_k: u32,
    pub scale: f32,
}

impl RetrievalBankReadAttrs {
    const BYTE_LEN: usize = 32;

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(Self::BYTE_LEN);
        out.extend_from_slice(&self.bank_id.to_le_bytes());
        out.extend_from_slice(&self.layer_idx.to_le_bytes());
        out.extend_from_slice(&self.num_q_heads.to_le_bytes());
        out.extend_from_slice(&self.num_kv_heads.to_le_bytes());
        out.extend_from_slice(&self.head_dim.to_le_bytes());
        out.extend_from_slice(&self.top_k.to_le_bytes());
        out.extend_from_slice(&self.scale.to_le_bytes());
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() != Self::BYTE_LEN {
            return Err(format!(
                "{OP_RETRIEVAL_BANK_READ}: expected {} attr bytes, got {}",
                Self::BYTE_LEN,
                bytes.len()
            ));
        }
        Ok(Self {
            bank_id: u64::from_le_bytes(bytes[0..8].try_into().map_err(|_| "bad bank_id")?),
            layer_idx: u32::from_le_bytes(bytes[8..12].try_into().map_err(|_| "bad layer_idx")?),
            num_q_heads: u32::from_le_bytes(bytes[12..16].try_into().map_err(|_| "bad num_q_heads")?),
            num_kv_heads: u32::from_le_bytes(bytes[16..20].try_into().map_err(|_| "bad num_kv_heads")?),
            head_dim: u32::from_le_bytes(bytes[20..24].try_into().map_err(|_| "bad head_dim")?),
            top_k: u32::from_le_bytes(bytes[24..28].try_into().map_err(|_| "bad top_k")?),
            scale: f32::from_le_bytes(bytes[28..32].try_into().map_err(|_| "bad scale")?),
        })
    }
}

struct RetrievalBankReadIr;
struct RetrievalBankReadCpu;

impl OpExtension for RetrievalBankReadIr {
    fn name(&self) -> &str {
        OP_RETRIEVAL_BANK_READ
    }

    fn num_inputs(&self) -> usize {
        1
    }

    fn infer_shape(&self, inputs: &[&Shape], _attrs: &[u8]) -> Shape {
        let dims: Vec<usize> = inputs[0]
            .dims()
            .iter()
            .map(|d| d.unwrap_static())
            .collect();
        Shape::new(&dims, DType::F32)
    }
}

impl CpuKernel for RetrievalBankReadCpu {
    fn name(&self) -> &str {
        OP_RETRIEVAL_BANK_READ
    }

    fn execute(
        &self,
        inputs: &[CpuTensorRef<'_>],
        output: CpuTensorMut<'_>,
        attrs: &[u8],
    ) -> Result<(), String> {
        let cfg = RetrievalBankReadAttrs::from_bytes(attrs)?;
        let q = inputs[0].expect_f32("retrieval_q")?;
        let q_shape = inputs[0].shape();
        if q_shape.rank() != 2 {
            return Err(format!(
                "{OP_RETRIEVAL_BANK_READ}: expected rank-2 query tensor [seq, q_dim], got rank {}",
                q_shape.rank()
            ));
        }
        let seq = q_shape.dims()[0].unwrap_static();
        let q_dim = q_shape.dims()[1].unwrap_static();
        let num_q_heads = cfg.num_q_heads as usize;
        let num_kv_heads = cfg.num_kv_heads as usize;
        let head_dim = cfg.head_dim as usize;
        validate_gqa_geometry(num_q_heads, num_kv_heads, head_dim, q_dim)?;

        let out = output.expect_f32_mut("retrieval_out")?;
        if out.len() != q.len() || q.len() != seq * q_dim {
            return Err(format!(
                "{OP_RETRIEVAL_BANK_READ}: tensor size mismatch q={}, out={}, seq*q_dim={}",
                q.len(),
                out.len(),
                seq * q_dim
            ));
        }

        let Some(bank_lock) = BankRegistry::get(cfg.bank_id) else {
            return Err(format!(
                "{OP_RETRIEVAL_BANK_READ}: unknown bank_id {}",
                cfg.bank_id
            ));
        };
        let bank = bank_lock
            .read()
            .map_err(|_| format!("{OP_RETRIEVAL_BANK_READ}: bank RwLock poisoned"))?;
        if bank.num_kv_heads != num_kv_heads || bank.head_dim != head_dim {
            return Err(format!(
                "{OP_RETRIEVAL_BANK_READ}: bank geometry ({}, {}) != op ({}, {})",
                bank.num_kv_heads, bank.head_dim, num_kv_heads, head_dim
            ));
        }

        retrieval_cross_attn_into(
            &bank,
            q,
            seq,
            num_q_heads,
            cfg.top_k as usize,
            cfg.scale,
            out,
        )
    }
}

pub fn validate_gqa_geometry(
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    q_dim: usize,
) -> Result<(), String> {
    if num_q_heads == 0 || num_kv_heads == 0 || head_dim == 0 {
        return Err(format!(
            "{OP_RETRIEVAL_BANK_READ}: invalid zero head/dim ({num_q_heads}, {num_kv_heads}, {head_dim})"
        ));
    }
    if num_q_heads < num_kv_heads || !num_q_heads.is_multiple_of(num_kv_heads) {
        return Err(format!(
            "{OP_RETRIEVAL_BANK_READ}: num_q_heads ({num_q_heads}) must be a positive multiple of num_kv_heads ({num_kv_heads})"
        ));
    }
    if num_q_heads * head_dim != q_dim {
        return Err(format!(
            "{OP_RETRIEVAL_BANK_READ}: q_dim {q_dim} != num_q_heads ({num_q_heads}) * head_dim ({head_dim})"
        ));
    }
    Ok(())
}

static REGISTER_ONCE: Once = Once::new();

/// Register `rlx.retrieval_bank_read` once in both `rlx_ir` and `rlx_cpu`.
pub fn ensure_retrieval_bank_op_registered() {
    REGISTER_ONCE.call_once(|| {
        register_op(Arc::new(RetrievalBankReadIr));
        register_cpu_kernel(Arc::new(RetrievalBankReadCpu));
    });
}

/// Shared multi-head GQA retrieval cross-attention kernel over `bank`.
pub fn retrieval_cross_attn_into(
    bank: &RetrievalBank,
    q_flat: &[f32],
    seq: usize,
    num_q_heads: usize,
    top_k: usize,
    scale: f32,
    out_flat: &mut [f32],
) -> Result<(), String> {
    let num_kv_heads = bank.num_kv_heads;
    let head_dim = bank.head_dim;
    let row_stride = num_q_heads * head_dim;
    validate_gqa_geometry(num_q_heads, num_kv_heads, head_dim, row_stride)?;
    if q_flat.len() != seq * row_stride || out_flat.len() != q_flat.len() {
        return Err(format!(
            "{OP_RETRIEVAL_BANK_READ}: buffer len mismatch q={}, out={}, expected {}",
            q_flat.len(),
            out_flat.len(),
            seq * row_stride
        ));
    }

    let gqa_group = num_q_heads / num_kv_heads;
    let principal = bank.active_principal.as_deref();

    for t in 0..seq {
        let q_row = &q_flat[t * row_stride..(t + 1) * row_stride];
        let o_row = &mut out_flat[t * row_stride..(t + 1) * row_stride];
        for qh in 0..num_q_heads {
            let kvh = qh / gqa_group;
            let off = qh * head_dim;
            bank.attend_head_into(
                kvh,
                &q_row[off..off + head_dim],
                top_k,
                scale,
                principal,
                &mut o_row[off..off + head_dim],
            )?;
        }
    }
    Ok(())
}

/// Standalone FP32 reference helper matching `OP_RETRIEVAL_BANK_READ`.
pub fn retrieval_cross_attn_f32(
    q_flat: &[f32],
    seq: usize,
    num_q_heads: usize,
    bank: &RetrievalBank,
    top_k: usize,
    scale: f32,
) -> Result<Vec<f32>, String> {
    let mut out = vec![0.0f32; seq * num_q_heads * bank.head_dim];
    retrieval_cross_attn_into(bank, q_flat, seq, num_q_heads, top_k, scale, &mut out)?;
    Ok(out)
}
