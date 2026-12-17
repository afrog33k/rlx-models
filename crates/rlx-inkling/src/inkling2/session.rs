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

//! Host side of Inkling 2 generation: cached state, tables, chunking.
//!
//! Every cache slot keeps K / V rows and convolution tails. Sliding-window
//! slots keep a ring of `window` rows (row = `pos % window`); full-attention
//! slots keep `context` rows (row = `pos`). All slots' K rows are one tensor
//! ([`K_STATE`]), the V rows another; where the backend keeps persistent
//! handles (`rlx_core::gpu_kv::device_supports_resident_kv_row_feed`) the two
//! live in the executable and each run copies only its new rows there
//! (`feed_kv_row`, one head row per slot and token), so a decode step moves
//! `slots × kv_heads × 2` small rows instead of the whole cache. Otherwise they stay on the host and go in with every run.
//! The prefill and decode executables each hold their own handles; switching
//! between them moves the cache once. Convolution tails (`K-1` rows per slot)
//! stay on the host. Each run gets, per
//! attention kind, an additive mask, a relative-distance index and an
//! in-extent flag over `[cached rows | new tokens]`, so the graph never needs
//! to know where a row came from.
//!
//! A prompt is fed in chunks of [`Inkling2Options::prefill_chunk`] tokens
//! (the last one padded at the end) and generation one token at a time. Pad
//! tokens are harmless: queries never see later keys, their K / V rows are not
//! stored, and the convolution tails and logits are gathered at the last real
//! row.

use crate::inkling2::config::Inkling2Config;
use crate::inkling2::flow::{
    CONV_STATE, ChunkGraph, ChunkLayout, ChunkShape, K_STATE, KV_LEN_INPUT, Kind, LAST_INPUT,
    OUT_ARGMAX, OUT_CONV, OUT_K, OUT_LOGITS, OUT_V, RAW_INPUT, TABLES, TAIL_INPUT, TAU_INPUT,
    V_STATE, X_INPUT, build_chunk_graph_with_gqa, gqa_decode_attn_supported, table_input,
};
use crate::inkling2::source::Inkling2Source;
use anyhow::{Result, bail};
use rlx_runtime::{CompiledGraph, Device};
use std::collections::HashMap;
use std::path::Path;

const MASKED: f32 = -1e30;

#[derive(Debug, Clone)]
pub struct Inkling2Options {
    pub device: Device,
    /// Tokens of context the full-attention slots can hold.
    pub context: usize,
    /// Tokens per prefill run.
    pub prefill_chunk: usize,
    /// Passes of the looped core, for checkpoints trained with a variable
    /// count (`is_varloop`); `None` = the stored count. Refused for fixed loops.
    pub passes: Option<usize>,
    /// Keep the K / V cache in the executable where the backend can
    /// (`RLX_DISABLE_GPU_KV=1` also turns it off).
    pub resident_kv: bool,
}

impl Default for Inkling2Options {
    fn default() -> Self {
        Self {
            device: Device::Cpu,
            context: 4096,
            prefill_chunk: 32,
            passes: None,
            resident_kv: true,
        }
    }
}

/// Compile a chunk graph with the tier-1 prefill profile, then upload the
/// packed blobs a weight-sharing scope does not already hold — GGUF ones
/// straight from the mmap, so no host copy of the checkpoint is made.
pub fn compile_chunk(
    chunk: ChunkGraph,
    device: Device,
    src: &Inkling2Source,
) -> Result<(CompiledGraph, ChunkLayout)> {
    let ChunkGraph {
        graph,
        params,
        packed,
        layout,
    } = chunk;
    let mut compiled =
        rlx_core::flow_util::compile_graph_llama32_prefill_with_params(device, graph, params)?;
    for (name, bytes) in packed {
        if !compiled.param_already_set(&name) {
            compiled.set_param_typed(&name, &src.packed_bytes_cow(&bytes)?, rlx_ir::DType::U8);
        }
    }
    Ok((compiled, layout))
}

/// Where the K / V state is current.
enum KvState {
    /// Host buffers, `[cache_rows, kv_row]` each.
    Host { k: Vec<f32>, v: Vec<f32> },
    /// The handles of the graph compiled for this shape.
    Resident(ChunkShape),
}

enum ChunkOut {
    Logits(Vec<f32>),
    Argmax(u32),
}

/// One Inkling 2 model with one conversation's state.
pub struct Inkling2Model {
    pub cfg: Inkling2Config,
    source: Inkling2Source,
    opts: Inkling2Options,
    /// Relative-bias extent per kind, read from `attn_rel_bias`.
    extent: HashMap<Kind, usize>,
    graphs: HashMap<ChunkShape, (CompiledGraph, ChunkLayout)>,
    slot_descs: HashMap<ChunkShape, Vec<[u32; 5]>>,
    scope: String,
    conv_buf: Vec<f32>,
    conv_resident: Option<ChunkShape>,
    conv_registered: std::collections::HashSet<ChunkShape>,
    kv: KvState,
    /// Rows and row width of the K / V state.
    cache_rows: usize,
    kv_row: usize,
    /// Graphs whose state handles are registered (bound at least once).
    registered: std::collections::HashSet<ChunkShape>,
    resident_ok: bool,
    linear_swa_kv: bool,
    /// Position held by each row, per kind (`None` = empty).
    rows: HashMap<Kind, Vec<Option<usize>>>,
    table_names: HashMap<Kind, [String; 3]>,
    /// Reusable per-`Kind` `(mask, rel, keep)` buffers for `run_chunk`.
    table_bufs: HashMap<Kind, [Vec<f32>; 3]>,
    /// Cached `pos == 0` table key `(t, cap)` per kind when already filled.
    zero_pos_table_key: HashMap<Kind, (usize, usize)>,
    pos: usize,
}

impl Inkling2Model {
    pub fn open(path: impl AsRef<Path>, opts: Inkling2Options) -> Result<Self> {
        // BF16 expert banks stay packed where grouped GGUF-BF16 is read, BF16
        // linears where the single-matrix op has a GEMV.
        let bf16 = matches!(opts.device, Device::Cpu | Device::Metal);
        let source = Inkling2Source::open(path)?
            .with_bf16_banks(bf16)
            .with_bf16_linears(opts.device == Device::Metal);
        Self::from_source(source, opts)
    }

    pub fn from_source(source: Inkling2Source, opts: Inkling2Options) -> Result<Self> {
        let mut cfg = source.config().clone();
        if let Some(p) = opts.passes {
            match &mut cfg.looped {
                Some(l) if l.varying => l.passes = p,
                Some(l) if p == l.passes => {}
                Some(l) => bail!(
                    "inkling2: this checkpoint's loop is fixed at {} passes (not is_varloop)",
                    l.passes
                ),
                None => bail!("inkling2: --passes for a checkpoint without a looped core"),
            }
            cfg.validate()?;
        }
        let mut extent = HashMap::new();
        for l in 0..cfg.layers {
            let (_, shape) = source.tensor(&format!("blk.{l}.attn_rel_bias.weight"))?;
            let kind = Kind::of(&cfg, l);
            let e = *extent.entry(kind).or_insert(shape[0]);
            if e != shape[0] || shape.get(1) != Some(&cfg.d_rel) {
                bail!(
                    "inkling2: layer {l} relative bias is {shape:?}; {} layers use extent {e} \
                     with d_rel {}",
                    kind.name(),
                    cfg.d_rel
                );
            }
        }
        let scope = format!("inkling2:{}", source.path().display());
        let fused_disabled = matches!(
            std::env::var("RLX_INKLING_FUSED_OPS").as_deref(),
            Ok("0") | Ok("false") | Ok("off")
        );
        let linear_swa_kv = matches!(opts.device, Device::Cuda | Device::Rocm)
            && gqa_decode_attn_supported(&cfg, !fused_disabled);
        let cap_swa = if linear_swa_kv {
            opts.context
        } else {
            cfg.window.min(opts.context)
        };
        let probe = ChunkLayout::new(
            &cfg,
            ChunkShape {
                t: 1,
                cap_swa,
                cap_full: opts.context,
                all_logits: false,
            },
        );
        let resident_ok =
            opts.resident_kv && rlx_core::gpu_kv::device_supports_resident_kv_row_feed(opts.device);
        let kinds = [Kind::Swa, Kind::Full]
            .into_iter()
            .filter(|&kind| (0..cfg.layers).any(|l| Kind::of(&cfg, l) == kind))
            .collect::<Vec<_>>();
        let table_names = kinds
            .iter()
            .map(|&kind| {
                let names = TABLES.map(|name| table_input(kind, name));
                (kind, names)
            })
            .collect();
        let table_bufs = kinds
            .iter()
            .map(|&kind| (kind, [Vec::new(), Vec::new(), Vec::new()]))
            .collect();
        let mut m = Self {
            cfg,
            source,
            opts,
            extent,
            graphs: HashMap::new(),
            slot_descs: HashMap::new(),
            scope,
            conv_buf: vec![0.0; probe.conv_total],
            conv_resident: None,
            conv_registered: Default::default(),
            kv: KvState::Host {
                k: Vec::new(),
                v: Vec::new(),
            },
            cache_rows: probe.cache_rows,
            kv_row: probe.kv_row,
            registered: Default::default(),
            resident_ok,
            linear_swa_kv,
            rows: HashMap::new(),
            table_names,
            table_bufs,
            zero_pos_table_key: HashMap::new(),
            pos: 0,
        };
        m.reset();
        Ok(m)
    }

    pub fn source(&self) -> &Inkling2Source {
        &self.source
    }

    /// Canonical keys of the packed weights (`"{key}\0q"` blobs) the compiled
    /// graphs bind.
    pub fn packed_weights(&self) -> Vec<String> {
        let mut keys: Vec<String> = self
            .graphs
            .values()
            .flat_map(|(g, _)| g.params())
            .filter_map(|p| p.name.strip_suffix("\0q").map(str::to_string))
            .collect();
        keys.sort();
        keys.dedup();
        keys
    }

    /// Replace the packed bytes of canonical weight `key` (a carried linear or
    /// expert bank, see [`Inkling2Source::with_carrier`]) in every compiled
    /// graph; returns how many graphs held it. The bytes must keep the
    /// blob's scheme and length.
    pub fn set_packed_weight(&mut self, key: &str, bytes: &[u8]) -> Result<usize> {
        let name = format!("{key}\0q");
        let mut n = 0;
        for (g, _) in self.graphs.values_mut() {
            let Some(p) = g.params().into_iter().find(|p| p.name == name) else {
                continue;
            };
            if p.shape.as_deref() != Some(&[bytes.len()][..]) {
                bail!(
                    "inkling2: `{key}` blob is {:?} bytes, got {}",
                    p.shape,
                    bytes.len()
                );
            }
            g.set_param_typed(&name, bytes, rlx_ir::DType::U8);
            n += 1;
        }
        Ok(n)
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    /// Whether the K / V cache lives in an executable right now (false
    /// before the first run, on backends without handles, and with
    /// [`Inkling2Options::resident_kv`] off).
    pub fn kv_resident(&self) -> bool {
        matches!(self.kv, KvState::Resident(_))
    }

    fn cap(&self, kind: Kind) -> usize {
        match kind {
            Kind::Swa if self.linear_swa_kv => self.opts.context,
            Kind::Swa => self.cfg.window.min(self.opts.context),
            Kind::Full => self.opts.context,
        }
    }

    /// Forget the conversation.
    pub fn reset(&mut self) {
        self.conv_buf.fill(0.0);
        self.conv_resident = None;
        // Old rows are masked off (`rows` below), so resident handles keep
        // their contents; the host state is cleared to stay finite.
        if let KvState::Host { k, v } = &mut self.kv {
            let n = self.cache_rows * self.kv_row;
            k.clear();
            k.resize(n, 0.0);
            v.clear();
            v.resize(n, 0.0);
        }
        self.rows = [Kind::Swa, Kind::Full]
            .into_iter()
            .map(|k| (k, vec![None; self.cap(k)]))
            .collect();
        self.pos = 0;
    }

    fn shape(&self, t: usize, all_logits: bool) -> ChunkShape {
        ChunkShape {
            t,
            cap_swa: self.cap(Kind::Swa),
            cap_full: self.cap(Kind::Full),
            all_logits,
        }
    }

    fn ensure_graph(&mut self, shape: ChunkShape) -> Result<()> {
        if self.graphs.contains_key(&shape) {
            return Ok(());
        }
        let fused_disabled = matches!(
            std::env::var("RLX_INKLING_FUSED_OPS").as_deref(),
            Ok("0") | Ok("false") | Ok("off")
        );
        let fused_gpu_ops =
            matches!(self.opts.device, Device::Cuda | Device::Rocm) && !fused_disabled;
        let chunk = build_chunk_graph_with_gqa(
            &self.cfg,
            &self.source,
            shape,
            fused_gpu_ops,
            self.linear_swa_kv,
        )?;
        let device = self.opts.device;
        let built = rlx_runtime::with_param_sharing_scope(&self.scope, || {
            compile_chunk(chunk, device, &self.source)
        })?;
        let slots5 = built
            .1
            .slots
            .iter()
            .map(|so| {
                let is_swa_ring = so.kind == Kind::Swa && !built.1.linear_swa_kv;
                [
                    so.new_row as u32,
                    so.row as u32,
                    shape.cap(so.kind) as u32,
                    so.kv_heads as u32,
                    u32::from(is_swa_ring) | (u32::from(built.1.token_major_kv) << 1),
                ]
            })
            .collect();
        self.slot_descs.insert(shape, slots5);
        self.graphs.insert(shape, built);
        Ok(())
    }

    /// Put K / V (and `CONV_STATE`) into `shape`'s executable, if the backend
    /// keeps handles; returns `(kv_resident, conv_resident)`.
    fn make_resident(&mut self, shape: ChunkShape) -> Result<(bool, bool)> {
        if !self.resident_ok {
            return Ok((false, false));
        }
        let kv_ok = match &self.kv {
            KvState::Resident(s) if *s == shape => true,
            KvState::Resident(s) => {
                let s = *s;
                let mut dst_entry = self.graphs.remove(&shape).unwrap();
                let d2d_ok = {
                    let src_g = &self.graphs[&s].0;
                    let dst_g = &mut dst_entry.0;
                    let reg_ok = self.registered.contains(&shape)
                        || (dst_g.register_kv_row_feed(K_STATE, OUT_K)
                            && dst_g.register_kv_row_feed(V_STATE, OUT_V));
                    reg_ok && dst_g.copy_gpu_handles_from(src_g, &[K_STATE, V_STATE])
                };
                self.graphs.insert(shape, dst_entry);
                if d2d_ok {
                    self.registered.insert(shape);
                    self.kv = KvState::Resident(shape);
                    true
                } else {
                    let g = &self.graphs[&s].0;
                    let (k, v) = match (g.read_gpu_handle(K_STATE), g.read_gpu_handle(V_STATE)) {
                        (Some(k), Some(v)) => (k, v),
                        _ => bail!("inkling2: could not read the K/V handles back"),
                    };
                    let g = &mut self.graphs.get_mut(&shape).unwrap().0;
                    let bound = g.bind_gpu_handle(K_STATE, &k) && g.bind_gpu_handle(V_STATE, &v);
                    let fed = bound
                        && (self.registered.contains(&shape)
                            || (g.register_kv_row_feed(K_STATE, OUT_K)
                                && g.register_kv_row_feed(V_STATE, OUT_V)));
                    if !fed {
                        self.resident_ok = false;
                        self.conv_resident = None;
                        self.kv = KvState::Host { k, v };
                        return Ok((false, false));
                    }
                    self.registered.insert(shape);
                    self.kv = KvState::Resident(shape);
                    true
                }
            }
            KvState::Host { k, v } => {
                let k = k.clone();
                let v = v.clone();
                let g = &mut self.graphs.get_mut(&shape).unwrap().0;
                let bound = g.bind_gpu_handle(K_STATE, &k) && g.bind_gpu_handle(V_STATE, &v);
                let fed = bound
                    && (self.registered.contains(&shape)
                        || (g.register_kv_row_feed(K_STATE, OUT_K)
                            && g.register_kv_row_feed(V_STATE, OUT_V)));
                if !fed {
                    self.resident_ok = false;
                    self.conv_resident = None;
                    self.kv = KvState::Host { k, v };
                    return Ok((false, false));
                }
                self.registered.insert(shape);
                self.kv = KvState::Resident(shape);
                true
            }
        };
        let conv_ok = match self.conv_resident {
            Some(s) if s == shape => true,
            Some(s) => {
                let mut dst_entry = self.graphs.remove(&shape).unwrap();
                let d2d_ok = {
                    let src_g = &self.graphs[&s].0;
                    let dst_g = &mut dst_entry.0;
                    let reg_ok = if self.conv_registered.contains(&shape) {
                        true
                    } else {
                        dst_g.set_gpu_handle_feed(CONV_STATE, OUT_CONV)
                    };
                    reg_ok && dst_g.copy_gpu_handles_from(src_g, &[CONV_STATE])
                };
                self.graphs.insert(shape, dst_entry);
                if d2d_ok {
                    self.conv_registered.insert(shape);
                    self.conv_resident = Some(shape);
                    true
                } else {
                    if let Some(c) = self.graphs[&s].0.read_gpu_handle(CONV_STATE) {
                        self.conv_buf = c;
                    }
                    let g = &mut self.graphs.get_mut(&shape).unwrap().0;
                    let ok = g.bind_gpu_handle(CONV_STATE, &self.conv_buf)
                        && (self.conv_registered.contains(&shape)
                            || g.set_gpu_handle_feed(CONV_STATE, OUT_CONV));
                    if ok {
                        self.conv_registered.insert(shape);
                        self.conv_resident = Some(shape);
                    }
                    ok
                }
            }
            None => {
                let g = &mut self.graphs.get_mut(&shape).unwrap().0;
                let ok = g.bind_gpu_handle(CONV_STATE, &self.conv_buf)
                    && (self.conv_registered.contains(&shape)
                        || g.set_gpu_handle_feed(CONV_STATE, OUT_CONV));
                if ok {
                    self.conv_registered.insert(shape);
                    self.conv_resident = Some(shape);
                }
                ok
            }
        };
        Ok((kv_ok, conv_ok))
    }

    /// Run `ids` (≤ `shape.t`, padded) at the current position; stores the
    /// state of the real tokens and returns logits or on-device argmax.
    fn run_chunk(
        &mut self,
        ids: &[u32],
        images: &mut ImageRows<'_>,
        shape: ChunkShape,
        want_argmax: bool,
    ) -> Result<ChunkOut> {
        let (t, n) = (shape.t, ids.len());
        if n == 0 || n > t {
            bail!("inkling2: {n} tokens for a chunk of {t}");
        }
        if self.pos + n > self.opts.context {
            bail!(
                "inkling2: {} tokens exceed the context of {}",
                self.pos + n,
                self.opts.context
            );
        }
        self.ensure_graph(shape)?;
        let profile_host = matches!(
            std::env::var("RLX_INKLING_PROFILE_HOST").as_deref(),
            Ok("1") | Ok("true") | Ok("on")
        );
        let t_embed0 = profile_host.then(std::time::Instant::now);
        let cfg = &self.cfg;
        let mut padded = ids.to_vec();
        padded.resize(t, 0);
        let d = cfg.hidden;
        let mut raw = vec![0f32; t];
        for (i, &id) in ids.iter().enumerate() {
            if id == cfg.image_token && images.left() > 0 {
                padded[i] = 0;
                raw[i] = 1.0;
            }
        }
        let mut x = self.source.embed_rows(&padded)?;
        for (i, r) in raw.iter().enumerate() {
            if *r != 0.0 {
                x[i * d..(i + 1) * d].copy_from_slice(images.next(d)?);
            }
        }
        let tau: Vec<f32> = (0..t).map(|i| cfg.tau(self.pos + i)).collect();
        let tail: Vec<f32> = (0..cfg.conv_k - 1).map(|i| (n + i) as f32).collect();
        let last = [(n - 1) as f32];
        let window = cfg.window;

        let t_res0 = profile_host.then(std::time::Instant::now);
        let (resident, conv_resident) = self.make_resident(shape)?;
        let t_tbl0 = profile_host.then(std::time::Instant::now);
        let uses_kv_len = self.graphs[&shape].1.uses_kv_len;
        let active_kinds: Vec<Kind> = [Kind::Swa, Kind::Full]
            .into_iter()
            .filter(|k| self.table_bufs.contains_key(k))
            .collect();
        if !uses_kv_len {
            for &kind in &active_kinds {
                let rows = &self.rows[&kind];
                let cap = rows.len();
                let valid_cols = self.pos.min(cap);
                let ext = self.extent[&kind];
                let cols = cap + t;
                let need = t * cols;
                if self.pos == 0 && self.zero_pos_table_key.get(&kind) == Some(&(t, cap)) {
                    continue;
                }
                let [mask, rel, keep] = self.table_bufs.get_mut(&kind).unwrap();
                mask.resize(need, MASKED);
                mask[..need].fill(MASKED);
                rel.resize(need, 0.0);
                rel[..need].fill(0.0);
                keep.resize(need, 0.0);
                keep[..need].fill(0.0);

                for i in 0..t {
                    let pq = self.pos + i;
                    let row_off = i * cols;
                    for (c, pk_opt) in rows[..valid_cols].iter().enumerate() {
                        let Some(pk) = *pk_opt else { continue };
                        if pk > pq || (kind == Kind::Swa && pq - pk >= window) {
                            continue;
                        }
                        let dist = pq - pk;
                        let o = row_off + c;
                        mask[o] = 0.0;
                        rel[o] = dist.min(ext - 1) as f32;
                        keep[o] = if dist < ext { 1.0 } else { 0.0 };
                    }
                    let start = if kind == Kind::Swa {
                        (i + 1).saturating_sub(window)
                    } else {
                        0
                    };
                    for j in start..=i {
                        let dist = i - j;
                        let o = row_off + cap + j;
                        mask[o] = 0.0;
                        rel[o] = dist.min(ext - 1) as f32;
                        keep[o] = if dist < ext { 1.0 } else { 0.0 };
                    }
                }
                if self.pos == 0 {
                    self.zero_pos_table_key.insert(kind, (t, cap));
                } else {
                    self.zero_pos_table_key.remove(&kind);
                }
            }
        }

        let kv_len_bits = [f32::from_bits((self.pos + t) as u32)];
        let mut inputs: Vec<(&str, &[f32])> = vec![
            (X_INPUT, &x),
            (RAW_INPUT, &raw),
            (TAU_INPUT, &tau),
            (TAIL_INPUT, &tail),
        ];
        if !shape.all_logits {
            inputs.push((LAST_INPUT, &last));
        }
        if uses_kv_len {
            inputs.push((KV_LEN_INPUT, &kv_len_bits));
        } else {
            for &kind in &active_kinds {
                let names = &self.table_names[&kind];
                let bufs = &self.table_bufs[&kind];
                for (name, data) in names.iter().zip(bufs.iter()) {
                    inputs.push((name.as_str(), data.as_slice()));
                }
            }
        }
        if !conv_resident {
            inputs.push((CONV_STATE, &self.conv_buf));
        }
        if let KvState::Host { k, v } = &self.kv {
            inputs.push((K_STATE, k));
            inputs.push((V_STATE, v));
        }
        let t_run0 = profile_host.then(std::time::Instant::now);
        let (graph, layout) = self.graphs.get_mut(&shape).unwrap();
        let use_argmax = resident && conv_resident && want_argmax && layout.has_argmax;
        let (primary, new_conv, new_rows) = if resident {
            if use_argmax {
                let am = graph
                    .run_read_outputs(&inputs, Some(&[OUT_ARGMAX]))
                    .remove(0);
                (ChunkOut::Argmax(am[0] as u32), None, None)
            } else if conv_resident {
                let out = graph
                    .run_read_outputs(&inputs, Some(&[OUT_LOGITS]))
                    .remove(0);
                (ChunkOut::Logits(out), None, None)
            } else {
                let mut outs = graph.run_read_outputs(&inputs, Some(&[OUT_LOGITS, OUT_CONV]));
                let c = std::mem::take(&mut outs[1]);
                (
                    ChunkOut::Logits(std::mem::take(&mut outs[0])),
                    Some(c),
                    None,
                )
            }
        } else {
            let mut outs = graph.run(&inputs);
            let v = std::mem::take(&mut outs[OUT_V]);
            let k = std::mem::take(&mut outs[OUT_K]);
            let c = if conv_resident {
                None
            } else {
                Some(std::mem::take(&mut outs[OUT_CONV]))
            };
            (
                ChunkOut::Logits(std::mem::take(&mut outs[OUT_LOGITS])),
                c,
                Some((k, v)),
            )
        };
        if let ChunkOut::Logits(ref out) = primary
            && out.len() != layout.total
        {
            bail!(
                "inkling2: graph returned {} logits values, expected {}",
                out.len(),
                layout.total
            );
        }
        let t_kv0 = profile_host.then(std::time::Instant::now);
        let layout = layout.clone();
        let graph = &mut self.graphs.get_mut(&shape).unwrap().0;

        // Commit the real tokens: head `h` of token `j` (new row
        // `new_row + j·kv + h`) goes to row `h·cap + p` of the slot's cache,
        // `p` the cache position of `pos + j`.
        let w = layout.kv_row;
        let resident_ok = match (&mut self.kv, &new_rows) {
            (KvState::Resident(_), None) => {
                let slots5 = &self.slot_descs[&shape];
                if graph.feed_kv_slots(slots5, self.pos, n, w) {
                    true
                } else {
                    let mut ok = true;
                    'slots: for so in &layout.slots {
                        let cap = shape.cap(so.kind);
                        for j in 0..n {
                            let p = match so.kind {
                                Kind::Swa if !layout.linear_swa_kv => (self.pos + j) % cap,
                                Kind::Swa | Kind::Full => self.pos + j,
                            };
                            for h in 0..so.kv_heads {
                                let row = if layout.token_major_kv {
                                    so.row + p * so.kv_heads + h
                                } else {
                                    so.row + h * cap + p
                                };
                                let src = so.new_row + j * so.kv_heads + h;
                                if !graph.feed_kv_row(src, row, w) {
                                    ok = false;
                                    break 'slots;
                                }
                            }
                        }
                    }
                    ok
                }
            }
            _ => false,
        };
        if new_rows.is_none() && !resident_ok {
            bail!("inkling2: the backend took the K/V handles but cannot update them");
        }
        if let (KvState::Host { k, v }, Some((nk, nv))) = (&mut self.kv, &new_rows) {
            for so in &layout.slots {
                let cap = shape.cap(so.kind);
                for j in 0..n {
                    let p = match so.kind {
                        Kind::Swa if !layout.linear_swa_kv => (self.pos + j) % cap,
                        Kind::Swa | Kind::Full => self.pos + j,
                    };
                    for h in 0..so.kv_heads {
                        let row = if layout.token_major_kv {
                            so.row + p * so.kv_heads + h
                        } else {
                            so.row + h * cap + p
                        };
                        let src = so.new_row + j * so.kv_heads + h;
                        k[row * w..(row + 1) * w].copy_from_slice(&nk[src * w..][..w]);
                        v[row * w..(row + 1) * w].copy_from_slice(&nv[src * w..][..w]);
                    }
                }
            }
        }
        let t_tail0 = profile_host.then(std::time::Instant::now);
        if let Some(c) = new_conv {
            self.conv_buf.copy_from_slice(&c);
        }
        for kind in [Kind::Swa, Kind::Full] {
            let rows = self.rows.get_mut(&kind).unwrap();
            let cap = rows.len();
            for i in 0..n {
                let p = self.pos + i;
                let row = match kind {
                    Kind::Swa if !self.linear_swa_kv => p % cap,
                    Kind::Swa | Kind::Full => p,
                };
                rows[row] = Some(p);
            }
        }
        if profile_host {
            let t_end = std::time::Instant::now();
            let ms = |a: std::time::Instant, b: std::time::Instant| {
                b.saturating_duration_since(a).as_secs_f64() * 1000.0
            };
            let (e0, r0, b0, g0, k0, l0) = (
                t_embed0.unwrap(),
                t_res0.unwrap(),
                t_tbl0.unwrap(),
                t_run0.unwrap(),
                t_kv0.unwrap(),
                t_tail0.unwrap(),
            );
            eprintln!(
                "[ink2-host] pos={} n={n} t={t} resident={resident} embed_ms={:.2} res_ms={:.2} tbl_ms={:.2} run_ms={:.2} kv_ms={:.2} tail_ms={:.2}",
                self.pos,
                ms(e0, r0),
                ms(r0, b0),
                ms(b0, g0),
                ms(g0, k0),
                ms(k0, l0),
                ms(l0, t_end),
            );
        }
        self.pos += n;
        Ok(primary)
    }

    /// Feed `ids` after the current state; logits after the last one.
    pub fn feed(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        self.feed_with_images(ids, &[])
    }

    /// Feed `ids` after the current state and return the greedy next token id.
    /// When the backend keeps `K_STATE`/`V_STATE`/`CONV_STATE` resident and
    /// `ink2.argmax` is active, decode steps read back only 4 bytes from device.
    pub fn feed_argmax(&mut self, ids: &[u32]) -> Result<u32> {
        let mut images = ImageRows::new(&[], self.cfg.hidden)?;
        let mut last = ChunkOut::Argmax(0);
        let chunk = self.opts.prefill_chunk.max(1);
        let mut rest = ids;
        while !rest.is_empty() {
            let take = if rest.len() == 1 {
                1
            } else {
                rest.len().min(chunk)
            };
            let t = if take == 1 { 1 } else { chunk };
            let shape = self.shape(t, false);
            last = self.run_chunk(&rest[..take], &mut images, shape, rest.len() == take)?;
            rest = &rest[take..];
        }
        images.finish()?;
        Ok(match last {
            ChunkOut::Argmax(id) => id,
            ChunkOut::Logits(v) => v
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map_or(0, |(i, _)| i as u32),
        })
    }

    /// [`feed`](Self::feed) with image features: each image token of `ids`
    /// (`cfg.image_token`) takes the next `hidden` values of `image_rows`, in
    /// order (`VisionTower::encode` output, images concatenated).
    pub fn feed_with_images(&mut self, ids: &[u32], image_rows: &[f32]) -> Result<Vec<f32>> {
        let mut images = ImageRows::new(image_rows, self.cfg.hidden)?;
        let mut last = Vec::new();
        let chunk = self.opts.prefill_chunk.max(1);
        let mut rest = ids;
        while !rest.is_empty() {
            let take = if rest.len() == 1 {
                1
            } else {
                rest.len().min(chunk)
            };
            let t = if take == 1 { 1 } else { chunk };
            let shape = self.shape(t, false);
            last = match self.run_chunk(&rest[..take], &mut images, shape, false)? {
                ChunkOut::Logits(v) => v,
                ChunkOut::Argmax(_) => unreachable!("want_argmax=false cannot return Argmax"),
            };
            rest = &rest[take..];
        }
        images.finish()?;
        Ok(last)
    }

    /// Logits after every token of `ids`, from a fresh state, in one run.
    pub fn forward_all(&mut self, ids: &[u32]) -> Result<Vec<Vec<f32>>> {
        self.forward_all_with_images(ids, &[])
    }

    /// [`forward_all`](Self::forward_all) with image features, as in
    /// [`feed_with_images`](Self::feed_with_images).
    pub fn forward_all_with_images(
        &mut self,
        ids: &[u32],
        image_rows: &[f32],
    ) -> Result<Vec<Vec<f32>>> {
        self.reset();
        let mut images = ImageRows::new(image_rows, self.cfg.hidden)?;
        let shape = self.shape(ids.len(), true);
        let out = match self.run_chunk(ids, &mut images, shape, false)? {
            ChunkOut::Logits(v) => v,
            ChunkOut::Argmax(_) => unreachable!("want_argmax=false cannot return Argmax"),
        };
        images.finish()?;
        let v = self.cfg.unpadded_vocab;
        Ok(out.chunks(v).map(<[f32]>::to_vec).collect())
    }
}

/// Image features handed out one row per image token.
struct ImageRows<'a> {
    rows: &'a [f32],
    used: usize,
    d: usize,
}

impl<'a> ImageRows<'a> {
    fn new(rows: &'a [f32], d: usize) -> Result<Self> {
        if !rows.len().is_multiple_of(d) {
            bail!(
                "inkling2: image features of {} values are not rows of {d}",
                rows.len()
            );
        }
        Ok(Self { rows, used: 0, d })
    }

    fn left(&self) -> usize {
        self.rows.len() / self.d - self.used
    }

    fn next(&mut self, d: usize) -> Result<&'a [f32]> {
        let r = self
            .rows
            .get(self.used * d..(self.used + 1) * d)
            .ok_or_else(|| anyhow::anyhow!("inkling2: more image tokens than image features"))?;
        self.used += 1;
        Ok(r)
    }

    fn finish(&self) -> Result<()> {
        if self.left() != 0 {
            bail!(
                "inkling2: {} image feature rows left over (fewer image tokens than features)",
                self.left()
            );
        }
        Ok(())
    }
}
