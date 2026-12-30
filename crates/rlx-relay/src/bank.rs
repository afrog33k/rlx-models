// RLX — Offline soft key/value bank with dynamic append/evict, ACLs, provenance,
// INT8 symmetric rowwise quantization, IVF-Flat ANN + exact rerank, and TP sharding.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, OnceLock, RwLock};

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

/// Per-document access control list. Empty `allowed_principals` allows public reads.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DocAcl {
    pub allowed_principals: Vec<String>,
}

impl DocAcl {
    pub fn public() -> Self {
        Self {
            allowed_principals: Vec::new(),
        }
    }

    pub fn for_principals<I, S>(principals: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            allowed_principals: principals.into_iter().map(Into::into).collect(),
        }
    }

    pub fn permits(&self, principal: Option<&str>) -> bool {
        if self.allowed_principals.is_empty() {
            return true;
        }
        match principal {
            Some(p) => self.allowed_principals.iter().any(|allowed| allowed == p),
            None => false,
        }
    }
}

/// Document + token-span provenance returned alongside retrieved scores.
#[derive(Debug, Clone, PartialEq)]
pub struct ProvenanceHit {
    pub doc_id: String,
    pub chunk_idx: usize,
    pub token_start: usize,
    pub token_end: usize,
    pub score: f32,
}

/// Rowwise symmetric INT8 representation: `x ≈ q * scale`.
#[derive(Debug, Clone)]
pub struct QuantizedVec {
    pub q: Vec<i8>,
    pub scale: f32,
}

impl QuantizedVec {
    pub fn quantize_row(src: &[f32]) -> Self {
        let mut max_abs = 0.0f32;
        for &v in src {
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        if max_abs == 0.0 {
            return Self {
                q: vec![0i8; src.len()],
                scale: 1.0,
            };
        }
        let scale = max_abs / 127.0;
        let inv = 127.0 / max_abs;
        let q = src
            .iter()
            .map(|&v| (v * inv).round().clamp(-127.0, 127.0) as i8)
            .collect();
        Self { q, scale }
    }

    pub fn dequantize_into(&self, dst: &mut [f32]) {
        for (out, &qv) in dst.iter_mut().zip(self.q.iter()) {
            *out = (qv as f32) * self.scale;
        }
    }

    #[inline]
    pub fn dot_f32(&self, query: &[f32]) -> f32 {
        let mut acc = 0.0f32;
        for (&qv, &qf) in self.q.iter().zip(query.iter()) {
            acc += (qv as f32) * qf;
        }
        acc * self.scale
    }
}

#[derive(Debug, Clone)]
pub struct BankEntry {
    pub doc_id: String,
    pub chunk_idx: usize,
    pub token_start: usize,
    pub token_end: usize,
    pub acl: DocAcl,
    /// Flat per-KV-head keys: `[num_kv_heads * head_dim]`. Empty when `use_int8`.
    pub keys_f32: Vec<f32>,
    /// Flat per-KV-head values: `[num_kv_heads * head_dim]`. Empty when `use_int8`.
    pub values_f32: Vec<f32>,
    pub keys_i8: Vec<QuantizedVec>,
    pub values_i8: Vec<QuantizedVec>,
    pub active: bool,
}

impl BankEntry {
    fn key_dot(&self, head: usize, head_dim: usize, query: &[f32], use_int8: bool) -> f32 {
        if use_int8 {
            return self.keys_i8[head].dot_f32(query);
        }
        let off = head * head_dim;
        dot_slice(&self.keys_f32[off..off + head_dim], query)
    }

    fn accum_weighted_value(
        &self,
        head: usize,
        head_dim: usize,
        weight: f32,
        out: &mut [f32],
        use_int8: bool,
    ) {
        if use_int8 {
            let v = &self.values_i8[head];
            let ws = weight * v.scale;
            for (dst, &qv) in out.iter_mut().zip(v.q.iter()) {
                *dst += ws * (qv as f32);
            }
            return;
        }
        let off = head * head_dim;
        for (dst, &vf) in out.iter_mut().zip(self.values_f32[off..off + head_dim].iter()) {
            *dst += weight * vf;
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct ScoredIdx {
    score: f32,
    idx: usize,
}

impl PartialEq for ScoredIdx {
    fn eq(&self, other: &Self) -> bool {
        self.score == other.score && self.idx == other.idx
    }
}

impl Eq for ScoredIdx {}

impl PartialOrd for ScoredIdx {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for ScoredIdx {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| other.idx.cmp(&self.idx))
    }
}

#[derive(Debug, Clone)]
pub struct IvfHeadIndex {
    pub centroids: Vec<Vec<f32>>,
    pub lists: Vec<Vec<usize>>,
}

#[derive(Debug, Clone)]
pub struct IvfIndex {
    pub nlist: usize,
    pub nprobe: usize,
    pub heads: Vec<IvfHeadIndex>,
}

/// Thread-safe dynamic offline KV bank. Supports O(chunks) `append_doc`, O(chunks) `evict_doc`,
/// ACL filtering, optional INT8 compression, and optional IVF-Flat ANN + exact rerank.
#[derive(Debug, Clone)]
pub struct RetrievalBank {
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub use_int8: bool,
    pub ivf_nlist: usize,
    pub ivf_nprobe: usize,
    pub active_principal: Option<String>,
    pub entries: Vec<BankEntry>,
    pub doc_entries: HashMap<String, Vec<usize>>,
    pub doc_token_cursors: HashMap<String, usize>,
    pub ivf: Option<IvfIndex>,
    pub active_count: usize,
    pub version: u64,
}

impl RetrievalBank {
    pub fn new(num_kv_heads: usize, head_dim: usize) -> Self {
        Self {
            num_kv_heads,
            head_dim,
            use_int8: false,
            ivf_nlist: 1,
            ivf_nprobe: 1,
            active_principal: None,
            entries: Vec::new(),
            doc_entries: HashMap::new(),
            doc_token_cursors: HashMap::new(),
            ivf: None,
            active_count: 0,
            version: 0,
        }
    }

    pub fn with_int8(mut self, enabled: bool) -> Self {
        self.use_int8 = enabled;
        self
    }

    pub fn with_ivf(mut self, nlist: usize, nprobe: usize) -> Self {
        self.ivf_nlist = nlist.max(1);
        self.ivf_nprobe = nprobe.clamp(1, self.ivf_nlist);
        self
    }

    pub fn set_active_principal(&mut self, principal: Option<String>) {
        self.active_principal = principal;
        self.version = self.version.wrapping_add(1);
    }

    pub fn active_len(&self) -> usize {
        self.active_count
    }

    /// Estimate bytes retained in keys+values for active entries.
    pub fn storage_bytes(&self) -> usize {
        let mut total = 0usize;
        for e in &self.entries {
            if !e.active {
                continue;
            }
            if self.use_int8 {
                let kv_bytes: usize = e
                    .keys_i8
                    .iter()
                    .chain(e.values_i8.iter())
                    .map(|q| q.q.len() + std::mem::size_of::<f32>())
                    .sum();
                total += kv_bytes;
            } else {
                total += (e.keys_f32.len() + e.values_f32.len()) * std::mem::size_of::<f32>();
            }
        }
        total
    }

    /// Append one document split across `n_chunks` soft KV entries (`[n_chunks, num_kv_heads * head_dim]`),
    /// assuming each full chunk spans `chunk_tokens` tokens (`total_tokens = n_chunks * chunk_tokens`).
    pub fn append_doc(
        &mut self,
        doc_id: impl Into<String>,
        chunk_tokens: usize,
        keys: &[f32],
        values: &[f32],
        acl: DocAcl,
    ) -> Result<usize> {
        let stride = self.num_kv_heads * self.head_dim;
        if stride == 0 {
            bail!("RetrievalBank stride must be non-zero");
        }
        let n_chunks = keys.len() / stride;
        self.append_doc_with_total_tokens(
            doc_id,
            chunk_tokens,
            n_chunks * chunk_tokens,
            keys,
            values,
            acl,
        )
    }

    /// Append `n_chunks` soft KV entries spanning `total_tokens` source tokens, so short
    /// trailing chunks and incremental self-generation chunks record exact `[token_start, token_end)`.
    pub fn append_doc_with_total_tokens(
        &mut self,
        doc_id: impl Into<String>,
        chunk_tokens: usize,
        total_tokens: usize,
        keys: &[f32],
        values: &[f32],
        acl: DocAcl,
    ) -> Result<usize> {
        let doc_id = doc_id.into();
        let stride = self.num_kv_heads * self.head_dim;
        if stride == 0 {
            bail!("RetrievalBank stride must be non-zero");
        }
        if keys.len() != values.len() || !keys.len().is_multiple_of(stride) {
            bail!(
                "keys/values length mismatch: keys={}, values={}, expected multiple of stride={}",
                keys.len(),
                values.len(),
                stride
            );
        }
        let n_chunks = keys.len() / stride;
        let base_cursor = *self.doc_token_cursors.get(&doc_id).unwrap_or(&0);
        let existing_chunks = self.doc_entries.get(&doc_id).map_or(0, Vec::len);
        let mut appended = Vec::with_capacity(n_chunks);
        let mut consumed = 0usize;

        for c in 0..n_chunks {
            let k_slice = &keys[c * stride..(c + 1) * stride];
            let v_slice = &values[c * stride..(c + 1) * stride];
            let (keys_f32, values_f32, keys_i8, values_i8) = if self.use_int8 {
                let mut ki = Vec::with_capacity(self.num_kv_heads);
                let mut vi = Vec::with_capacity(self.num_kv_heads);
                for h in 0..self.num_kv_heads {
                    ki.push(QuantizedVec::quantize_row(
                        &k_slice[h * self.head_dim..(h + 1) * self.head_dim],
                    ));
                    vi.push(QuantizedVec::quantize_row(
                        &v_slice[h * self.head_dim..(h + 1) * self.head_dim],
                    ));
                }
                (Vec::new(), Vec::new(), ki, vi)
            } else {
                (k_slice.to_vec(), v_slice.to_vec(), Vec::new(), Vec::new())
            };

            let span = total_tokens
                .saturating_sub(consumed)
                .min(chunk_tokens.max(1));
            let token_start = base_cursor + consumed;
            let token_end = token_start + span;
            consumed += span;

            let idx = self.entries.len();
            let entry = BankEntry {
                doc_id: doc_id.clone(),
                chunk_idx: existing_chunks + c,
                token_start,
                token_end,
                acl: acl.clone(),
                keys_f32,
                values_f32,
                keys_i8,
                values_i8,
                active: true,
            };
            self.entries.push(entry);
            self.active_count += 1;
            appended.push(idx);
            if let Some(ref mut ivf) = self.ivf {
                let entry_ref = &self.entries[idx];
                for (h, head_idx) in ivf.heads.iter_mut().enumerate() {
                    let cid = nearest_centroid_for_entry(
                        entry_ref,
                        h,
                        self.head_dim,
                        self.use_int8,
                        &head_idx.centroids,
                    );
                    head_idx.lists[cid].push(idx);
                }
            }
        }
        self.doc_entries.entry(doc_id.clone()).or_default().extend(appended);
        self.doc_token_cursors.insert(doc_id, base_cursor + consumed);
        self.version = self.version.wrapping_add(1);
        Ok(n_chunks)
    }

    /// Evict all chunks belonging to `doc_id` without disturbing remaining docs.
    pub fn evict_doc(&mut self, doc_id: &str) -> usize {
        self.doc_token_cursors.remove(doc_id);
        let Some(indices) = self.doc_entries.remove(doc_id) else {
            return 0;
        };
        let mut removed = 0usize;
        for idx in indices {
            if let Some(entry) = self.entries.get_mut(idx)
                && entry.active
            {
                entry.active = false;
                entry.keys_f32.clear();
                entry.values_f32.clear();
                entry.keys_i8.clear();
                entry.values_i8.clear();
                self.active_count = self.active_count.saturating_sub(1);
                removed += 1;
            }
        }
        if self.active_count < self.ivf_nlist {
            self.ivf = None;
        }
        self.version = self.version.wrapping_add(1);
        removed
    }

    /// Purge tombstones from `entries` and rebuild IVF-Flat when `ivf_nlist > 1`.
    pub fn compact(&mut self) {
        if self.active_count == self.entries.len() {
            return;
        }
        let old = std::mem::take(&mut self.entries);
        self.doc_entries.clear();
        self.active_count = 0;
        for entry in old {
            if !entry.active {
                continue;
            }
            let new_idx = self.entries.len();
            self.doc_entries
                .entry(entry.doc_id.clone())
                .or_default()
                .push(new_idx);
            self.entries.push(entry);
            self.active_count += 1;
        }
        if self.ivf_nlist > 1 {
            self.rebuild_ivf_index();
        } else {
            self.ivf = None;
        }
    }

    /// Rebuild the IVF-Flat coarse centroids + posting lists using 4 rounds of
    /// spherical k-means (L2-normalized centroids for unbiased MIPS probing).
    pub fn rebuild_ivf_index(&mut self) {
        if self.ivf_nlist <= 1 {
            self.ivf = None;
            return;
        }
        let active_indices: Vec<usize> = self
            .entries
            .iter()
            .enumerate()
            .filter_map(|(idx, e)| e.active.then_some(idx))
            .collect();
        if active_indices.len() < self.ivf_nlist {
            self.ivf = None;
            return;
        }

        let mut heads = Vec::with_capacity(self.num_kv_heads);
        let mut scratch_k = vec![0.0f32; self.head_dim];
        for h in 0..self.num_kv_heads {
            let mut centroids = Vec::with_capacity(self.ivf_nlist);
            let step = (active_indices.len() / self.ivf_nlist).max(1);
            for ci in 0..self.ivf_nlist {
                let idx = active_indices[(ci * step) % active_indices.len()];
                extract_entry_key(
                    &self.entries[idx],
                    h,
                    self.head_dim,
                    self.use_int8,
                    &mut scratch_k,
                );
                l2_normalize_in_place(&mut scratch_k);
                centroids.push(scratch_k.clone());
            }

            let mut assignments = vec![0usize; active_indices.len()];
            for _iter in 0..4 {
                let mut sums = vec![vec![0.0f32; self.head_dim]; self.ivf_nlist];
                let mut counts = vec![0usize; self.ivf_nlist];
                for (pos, &idx) in active_indices.iter().enumerate() {
                    let entry = &self.entries[idx];
                    let cid = nearest_centroid_for_entry(
                        entry,
                        h,
                        self.head_dim,
                        self.use_int8,
                        &centroids,
                    );
                    assignments[pos] = cid;
                    extract_entry_key(entry, h, self.head_dim, self.use_int8, &mut scratch_k);
                    for (acc, &kv) in sums[cid].iter_mut().zip(scratch_k.iter()) {
                        *acc += kv;
                    }
                    counts[cid] += 1;
                }
                for (cid, mut sum) in sums.into_iter().enumerate() {
                    if counts[cid] > 0 {
                        l2_normalize_in_place(&mut sum);
                        centroids[cid] = sum;
                    }
                }
            }

            let mut lists = vec![Vec::new(); self.ivf_nlist];
            for (pos, &idx) in active_indices.iter().enumerate() {
                lists[assignments[pos]].push(idx);
            }
            heads.push(IvfHeadIndex { centroids, lists });
        }

        self.ivf = Some(IvfIndex {
            nlist: self.ivf_nlist,
            nprobe: self.ivf_nprobe,
            heads,
        });
    }

    /// Checked Top-K retrieval for `kv_head`, validating head and query vector geometry.
    pub fn try_query_head_topk(
        &self,
        kv_head: usize,
        q_vec: &[f32],
        top_k: usize,
        principal: Option<&str>,
    ) -> Result<Vec<(usize, f32)>, String> {
        if kv_head >= self.num_kv_heads {
            return Err(format!(
                "kv_head {kv_head} out of range for num_kv_heads {}",
                self.num_kv_heads
            ));
        }
        if q_vec.len() != self.head_dim {
            return Err(format!(
                "q_vec len {} != head_dim {}",
                q_vec.len(),
                self.head_dim
            ));
        }
        if top_k == 0 || self.active_count == 0 {
            return Ok(Vec::new());
        }
        let mut heap: BinaryHeap<ScoredIdx> = BinaryHeap::with_capacity(top_k + 1);
        if let Some(ref ivf) = self.ivf
            && self.active_count >= ivf.nlist
        {
            let head_idx = &ivf.heads[kv_head];
            let mut cluster_heap: BinaryHeap<ScoredIdx> = BinaryHeap::with_capacity(ivf.nprobe + 1);
            for (cid, centroid) in head_idx.centroids.iter().enumerate() {
                let score = dot_slice(centroid, q_vec);
                push_bounded(&mut cluster_heap, ScoredIdx { score, idx: cid }, ivf.nprobe);
            }
            for item in cluster_heap {
                for &idx in &head_idx.lists[item.idx] {
                    let entry = &self.entries[idx];
                    if !entry.active || !entry.acl.permits(principal) {
                        continue;
                    }
                    let score = entry.key_dot(kv_head, self.head_dim, q_vec, self.use_int8);
                    push_bounded(&mut heap, ScoredIdx { score, idx }, top_k);
                }
            }
        } else {
            for (idx, entry) in self.entries.iter().enumerate() {
                if !entry.active || !entry.acl.permits(principal) {
                    continue;
                }
                let score = entry.key_dot(kv_head, self.head_dim, q_vec, self.use_int8);
                push_bounded(&mut heap, ScoredIdx { score, idx }, top_k);
            }
        }
        let mut sorted: Vec<(usize, f32)> = heap.into_iter().map(|s| (s.idx, s.score)).collect();
        sorted.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        Ok(sorted)
    }

    pub fn query_head_topk(
        &self,
        kv_head: usize,
        q_vec: &[f32],
        top_k: usize,
        principal: Option<&str>,
    ) -> Vec<(usize, f32)> {
        self.try_query_head_topk(kv_head, q_vec, top_k, principal)
            .unwrap_or_default()
    }

    pub fn query_provenance(
        &self,
        kv_head: usize,
        q_vec: &[f32],
        top_k: usize,
        principal: Option<&str>,
    ) -> Vec<ProvenanceHit> {
        self.query_head_topk(kv_head, q_vec, top_k, principal)
            .into_iter()
            .map(|(idx, score)| {
                let e = &self.entries[idx];
                ProvenanceHit {
                    doc_id: e.doc_id.clone(),
                    chunk_idx: e.chunk_idx,
                    token_start: e.token_start,
                    token_end: e.token_end,
                    score,
                }
            })
            .collect()
    }

    pub fn attend_head_into(
        &self,
        kv_head: usize,
        q_vec: &[f32],
        top_k: usize,
        scale: f32,
        principal: Option<&str>,
        out: &mut [f32],
    ) -> Result<(), String> {
        if out.len() != self.head_dim {
            return Err(format!(
                "output head slice len {} != head_dim {}",
                out.len(),
                self.head_dim
            ));
        }
        out.fill(0.0);
        let hits = self.try_query_head_topk(kv_head, q_vec, top_k, principal)?;
        if hits.is_empty() {
            return Ok(());
        }
        let max_logit = hits[0].1 * scale;
        let mut weights = Vec::with_capacity(hits.len());
        let mut denom = 0.0f32;
        for &(idx, raw_score) in &hits {
            let w = (raw_score * scale - max_logit).exp();
            denom += w;
            weights.push((idx, w));
        }
        if denom <= 0.0 {
            return Ok(());
        }
        let inv_denom = 1.0 / denom;
        for (idx, w) in weights {
            self.entries[idx].accum_weighted_value(
                kv_head,
                self.head_dim,
                w * inv_denom,
                out,
                self.use_int8,
            );
        }
        Ok(())
    }
}

/// Tensor-parallel sharded view of a `RetrievalBank` that performs per-shard local top-k
/// followed by an exact global top-k merge and softmax weighting.
#[derive(Debug, Clone)]
pub struct ShardedBank {
    pub shards: Vec<RetrievalBank>,
}

impl ShardedBank {
    pub fn from_bank_round_robin(bank: &RetrievalBank, num_shards: usize) -> Result<Self> {
        if num_shards == 0 {
            bail!("num_shards must be >= 1");
        }
        let mut shards: Vec<RetrievalBank> = (0..num_shards)
            .map(|_| {
                let mut b = RetrievalBank::new(bank.num_kv_heads, bank.head_dim)
                    .with_int8(bank.use_int8);
                b.set_active_principal(bank.active_principal.clone());
                b
            })
            .collect();
        let mut active_pos = 0usize;
        for entry in &bank.entries {
            if !entry.active {
                continue;
            }
            let target = &mut shards[active_pos % num_shards];
            let new_idx = target.entries.len();
            target.entries.push(entry.clone());
            target.active_count += 1;
            target
                .doc_entries
                .entry(entry.doc_id.clone())
                .or_default()
                .push(new_idx);
            active_pos += 1;
        }
        Ok(Self { shards })
    }

    pub fn attend_head_distributed_into(
        &self,
        kv_head: usize,
        q_vec: &[f32],
        top_k: usize,
        scale: f32,
        principal: Option<&str>,
        out: &mut [f32],
    ) -> Result<(), String> {
        if let Some(first) = self.shards.first()
            && out.len() != first.head_dim
        {
            return Err(format!(
                "output head slice len {} != head_dim {}",
                out.len(),
                first.head_dim
            ));
        }
        out.fill(0.0);
        if top_k == 0 || self.shards.is_empty() {
            return Ok(());
        }
        let mut candidates: Vec<(usize, usize, f32)> = Vec::new();
        for (sid, shard) in self.shards.iter().enumerate() {
            for (local_idx, score) in shard.try_query_head_topk(kv_head, q_vec, top_k, principal)? {
                candidates.push((sid, local_idx, score));
            }
        }
        if candidates.is_empty() {
            return Ok(());
        }
        candidates.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
        candidates.truncate(top_k);
        let max_logit = candidates[0].2 * scale;
        let mut weights = Vec::with_capacity(candidates.len());
        let mut denom = 0.0f32;
        for &(sid, local_idx, raw_score) in &candidates {
            let w = (raw_score * scale - max_logit).exp();
            denom += w;
            weights.push((sid, local_idx, w));
        }
        if denom <= 0.0 {
            return Ok(());
        }
        let inv_denom = 1.0 / denom;
        for (sid, local_idx, w) in weights {
            let shard = &self.shards[sid];
            shard.entries[local_idx].accum_weighted_value(
                kv_head,
                shard.head_dim,
                w * inv_denom,
                out,
                shard.use_int8,
            );
        }
        Ok(())
    }
}

/// Process-wide handle registry so compiled `rlx_ir` graphs look up live mutable banks by ID
/// without recompiling when documents are added, evicted, or ACLs change.
pub struct BankRegistry;

static NEXT_BANK_ID: AtomicU64 = AtomicU64::new(1);
static REGISTRY: OnceLock<RwLock<HashMap<u64, Arc<RwLock<RetrievalBank>>>>> = OnceLock::new();

fn registry_map() -> &'static RwLock<HashMap<u64, Arc<RwLock<RetrievalBank>>>> {
    REGISTRY.get_or_init(|| RwLock::new(HashMap::new()))
}

impl BankRegistry {
    pub fn register(bank: Arc<RwLock<RetrievalBank>>) -> u64 {
        let id = NEXT_BANK_ID.fetch_add(1, AtomicOrdering::Relaxed);
        let mut map = registry_map().write().unwrap_or_else(|e| e.into_inner());
        map.insert(id, bank);
        id
    }

    pub fn get(id: u64) -> Option<Arc<RwLock<RetrievalBank>>> {
        let map = registry_map().read().unwrap_or_else(|e| e.into_inner());
        map.get(&id).cloned()
    }

    pub fn unregister(id: u64) -> bool {
        let mut map = registry_map().write().unwrap_or_else(|e| e.into_inner());
        map.remove(&id).is_some()
    }
}

#[inline]
pub(crate) fn dot_slice(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += x * y;
    }
    acc
}

fn l2_normalize_in_place(v: &mut [f32]) {
    let norm_sq = dot_slice(v, v);
    if norm_sq > 0.0 {
        let inv = 1.0 / norm_sq.sqrt();
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

fn push_bounded(heap: &mut BinaryHeap<ScoredIdx>, item: ScoredIdx, k: usize) {
    if heap.len() < k {
        heap.push(item);
    } else if let Some(&worst) = heap.peek()
        && item.score > worst.score
    {
        heap.pop();
        heap.push(item);
    }
}

fn extract_entry_key(
    entry: &BankEntry,
    head: usize,
    head_dim: usize,
    use_int8: bool,
    dst: &mut [f32],
) {
    if use_int8 {
        entry.keys_i8[head].dequantize_into(dst);
    } else {
        let off = head * head_dim;
        dst.copy_from_slice(&entry.keys_f32[off..off + head_dim]);
    }
}

fn nearest_centroid_for_entry(
    entry: &BankEntry,
    head: usize,
    head_dim: usize,
    use_int8: bool,
    centroids: &[Vec<f32>],
) -> usize {
    let mut best_cid = 0usize;
    let mut best_score = f32::NEG_INFINITY;
    for (cid, centroid) in centroids.iter().enumerate() {
        let score = entry.key_dot(head, head_dim, centroid, use_int8);
        if score > best_score {
            best_score = score;
            best_cid = cid;
        }
    }
    best_cid
}
