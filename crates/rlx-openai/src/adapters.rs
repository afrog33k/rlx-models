// RLX models — OpenAI-compatible multi-model server.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
//
// SPDX-License-Identifier: GPL-3.0-only

//! Adapter helpers for serving GGUF-backed and stateful RLX runners
//! (`inkling2`, `qwen4exp`) through [`rlx_serve`].

use anyhow::{Context, Result};
use rlx_text::{ChatTemplate, TokenizerHandle, auto_chat_template, load_tokenizer};
use std::path::Path;

/// Load a [`TokenizerHandle`] from an explicit path / `tokenizer.json` /
/// `tiktoken.model`, or fall back to the byte-level BPE embedded in a GGUF file.
pub fn load_tokenizer_or_gguf(
    weights: &Path,
    explicit_tok_dir: Option<&Path>,
    tok_path: &Path,
) -> Result<TokenizerHandle> {
    if let Some(resolved) = rlx_core::tokenizer::resolve_tokenizer_path(weights, explicit_tok_dir) {
        return load_tokenizer(&resolved)
            .with_context(|| format!("loading tokenizer {}", resolved.display()));
    }
    if tok_path.exists() {
        return load_tokenizer(tok_path)
            .with_context(|| format!("loading tokenizer {}", tok_path.display()));
    }
    let is_gguf = weights
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|s| s.eq_ignore_ascii_case("gguf"));
    if is_gguf {
        let raw = rlx_core::tokenizer::build_gguf_tokenizer(weights)
            .with_context(|| format!("building GGUF tokenizer from {}", weights.display()))?;
        return Ok(TokenizerHandle::from_raw(raw));
    }
    load_tokenizer(tok_path).with_context(|| format!("loading tokenizer {}", tok_path.display()))
}

/// Resolve a chat template from GGUF metadata, HF `tokenizer_config.json` /
/// `chat_template.jinja`, or built-in checkpoint templates.
pub fn resolve_chat_template(
    weights: &Path,
    template_dir: &Path,
    hf_fallback: impl Fn(&Path) -> Option<ChatTemplate>,
) -> Option<ChatTemplate> {
    auto_chat_template(weights)
        .ok()
        .or_else(|| auto_chat_template(template_dir).ok())
        .or_else(|| hf_fallback(template_dir))
        .or_else(|| rlx_text::builtin_chat_template_for_dir(template_dir))
}

#[cfg(feature = "inkling2")]
pub mod inkling2 {
    use rlx_text::ChatTemplate;

    const INKLING2_FALLBACK_TEMPLATE: &str = concat!(
        "{%- for m in messages %}",
        "{%- if m.role == 'system' %}",
        "<|message_system|><|content_text|>{{ m.content }}<|end_message|>",
        "{%- endif %}",
        "{%- endfor %}",
        "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>",
        "{%- for m in messages %}",
        "{%- if m.role == 'assistant' %}",
        "<|message_model|><|content_text|>{{ m.content }}<|end_message|>",
        "{%- elif m.role != 'system' %}",
        "<|message_user|><|content_text|>{{ m.content }}<|end_message|>",
        "{%- endif %}",
        "{%- endfor %}",
        "{%- if add_generation_prompt %}<|message_model|>{%- endif %}",
    );

    pub fn fallback_chat_template() -> Option<ChatTemplate> {
        ChatTemplate::from_source(INKLING2_FALLBACK_TEMPLATE).ok()
    }
}

#[cfg(feature = "qwen4exp")]
pub mod qwen4exp {
    use anyhow::{Context, Result, bail};
    use rlx_qwen4exp::config::Qwen4ExpConfig;
    use rlx_qwen4exp::dflash::{DflashSchemaConstraint, Qwen4DflashRunner, Qwen4DflashStats};
    use rlx_qwen4exp::runner::Qwen4ExpRunner;
    use rlx_qwen4exp::vision::{ImageSpan, VisionEncodeOutput, VisionEncoder, ple_vision_token};
    use rlx_qwen4exp::{QWEN4_BOS_TOKEN_ID, QWEN4_IM_END_TOKEN_ID};
    use rlx_runtime::LmRunner;
    use rlx_runtime::lm::{SessionSnapshot, SnapshotWireFormat, WirePayloadSource};
    use rlx_serve::engine::{
        ChatTemplateOptions, ChatTurn, Engine, FinishReason, GenRequest, ModelCard,
        SessionImportInfo, Sha256LruCache, SpecDecodeStats, SpecMetricsSnapshot, StreamItem,
        VisionImage, decode_loop_with_piece, render_chat_template, run_generation_with_piece,
    };
    use rlx_serve::stop;
    use rlx_text::{ChatTemplate, StreamingDetokenizer, TokenizerHandle};
    use std::path::PathBuf;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{Instant, SystemTime, UNIX_EPOCH};

    pub const VISION_EMBED_CACHE_CAP: usize = 16;
    pub const VISION_KV_CACHE_CAP: usize = 8;

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct PlannedImageMeta {
        pub at: usize,
        pub tokens: usize,
        pub grid_w: usize,
        pub grid_h: usize,
        pub sha256: [u8; 32],
    }

    pub fn needs_encode(im: &PlannedImageMeta, from: usize) -> bool {
        im.at + im.tokens > from
    }

    fn resolve_image_pad_token(tokenizer: &TokenizerHandle, cfg: &Qwen4ExpConfig) -> u32 {
        const IMAGE_PAD: &str = "<|image_pad|>";
        tokenizer
            .raw()
            .token_to_id(IMAGE_PAD)
            .or_else(|| {
                tokenizer
                    .encode(IMAGE_PAD, false)
                    .ok()
                    .filter(|v| v.len() == 1)
                    .map(|v| v[0])
            })
            .unwrap_or_else(|| ple_vision_token(cfg))
    }

    pub fn plan_multimodal_prompt(
        tokenizer: &TokenizerHandle,
        cfg: &Qwen4ExpConfig,
        vision_cfg: &rlx_qwen4exp::vit::VisionConfig,
        rendered_prompt: &str,
        images: &[VisionImage],
    ) -> Result<(Vec<u32>, Vec<PlannedImageMeta>)> {
        const IMAGE_PAD: &str = "<|image_pad|>";
        for img in images {
            if !img.is_consistent() {
                bail!(
                    "inconsistent vision image buffer: {} bytes for {}x{}x3",
                    img.rgb.len(),
                    img.width,
                    img.height
                );
            }
        }
        let parts: Vec<&str> = rendered_prompt.split(IMAGE_PAD).collect();
        if parts.len() != images.len() + 1 {
            bail!(
                "prompt contains {} `{IMAGE_PAD}` placeholder(s) for {} image(s)",
                parts.len().saturating_sub(1),
                images.len()
            );
        }
        let img_tok = resolve_image_pad_token(tokenizer, cfg);
        let mut prompt_ids = Vec::new();
        let mut planned = Vec::with_capacity(images.len());
        for (idx, part) in parts.iter().enumerate() {
            if !part.is_empty() {
                let tids = tokenizer
                    .encode(part, idx == 0)
                    .with_context(|| format!("tokenizing prompt segment {idx}"))?;
                prompt_ids.extend_from_slice(&tids);
            }
            if let Some(img) = images.get(idx) {
                let (tw, th) = rlx_qwen4exp::vit::smart_resize(vision_cfg, img.width, img.height);
                let (grid_w, grid_h) = vision_cfg.grid(tw, th);
                let tokens = vision_cfg.n_out_tokens(tw, th);
                let at = prompt_ids.len();
                prompt_ids.extend(std::iter::repeat_n(img_tok, tokens));
                planned.push(PlannedImageMeta {
                    at,
                    tokens,
                    grid_w,
                    grid_h,
                    sha256: img.sha256,
                });
            }
        }
        if prompt_ids.is_empty() {
            bail!("empty multimodal prompt after tokenization");
        }
        Ok((prompt_ids, planned))
    }

    /// Token boundary right after `<|vision_end|>` (or last image extending past `from`),
    /// when at least one trailing suffix token remains to produce logits.
    pub fn vision_prefix_split_from(
        tokenizer: &TokenizerHandle,
        prompt_ids: &[u32],
        images: &[PlannedImageMeta],
        from: usize,
    ) -> Option<usize> {
        let last_end = images
            .iter()
            .filter(|im| needs_encode(im, from))
            .map(|im| im.at + im.tokens)
            .max()?;
        let vision_end_id = tokenizer.raw().token_to_id("<|vision_end|>");
        let split = if vision_end_id.is_some_and(|id| prompt_ids.get(last_end) == Some(&id)) {
            last_end + 1
        } else {
            last_end
        };
        (split > from && split < prompt_ids.len()).then_some(split)
    }

    struct VisionPrefixEntry {
        prefix_tokens: Vec<u32>,
        images: Vec<PlannedImageMeta>,
        snapshot: SessionSnapshot,
    }

    pub struct VisionPrefixCache {
        cap: usize,
        entries: Vec<VisionPrefixEntry>,
        hits: u64,
        misses: u64,
    }

    impl VisionPrefixCache {
        pub fn new(cap: usize) -> Self {
            Self {
                cap: cap.max(1),
                entries: Vec::new(),
                hits: 0,
                misses: 0,
            }
        }

        pub fn find_longest(
            &mut self,
            prompt_ids: &[u32],
            images: &[PlannedImageMeta],
        ) -> Option<(usize, SessionSnapshot)> {
            let mut best: Option<(usize, usize)> = None;
            for (idx, entry) in self.entries.iter().enumerate() {
                let from = entry.prefix_tokens.len();
                if from == 0 || from >= prompt_ids.len() {
                    continue;
                }
                if &prompt_ids[..from] != entry.prefix_tokens.as_slice() {
                    continue;
                }
                if images.iter().any(|im| im.at < from && im.at + im.tokens > from) {
                    continue;
                }
                let prefix_imgs_len = images.iter().take_while(|im| im.at < from).count();
                if prefix_imgs_len != entry.images.len()
                    || &images[..prefix_imgs_len] != entry.images.as_slice()
                {
                    continue;
                }
                if best.is_none_or(|(_, best_len)| from > best_len) {
                    best = Some((idx, from));
                }
            }
            if let Some((best_idx, from)) = best {
                let entry = self.entries.remove(best_idx);
                let snap = entry.snapshot.clone();
                self.entries.push(entry);
                self.hits += 1;
                Some((from, snap))
            } else {
                self.misses += 1;
                None
            }
        }

        pub fn insert(
            &mut self,
            prefix_tokens: Vec<u32>,
            images: Vec<PlannedImageMeta>,
            snapshot: SessionSnapshot,
        ) {
            if let Some(pos) = self
                .entries
                .iter()
                .position(|e| e.prefix_tokens == prefix_tokens && e.images == images)
            {
                self.entries.remove(pos);
            } else if self.entries.len() >= self.cap {
                self.entries.remove(0);
            }
            self.entries.push(VisionPrefixEntry {
                prefix_tokens,
                images,
                snapshot,
            });
        }

        #[cfg(test)]
        pub fn stats(&self) -> (u64, u64, usize) {
            (self.hits, self.misses, self.entries.len())
        }
    }

    const QWEN4_FALLBACK_TEMPLATE: &str = concat!(
        "{%- set enable_thinking = enable_thinking | default(none) -%}",
        "{%- set reasoning_effort = reasoning_effort | default(none) -%}",
        "{%- if enable_thinking is none -%}",
        "{%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}",
        "{%- elif enable_thinking -%}",
        "{%- if reasoning_effort == 'off' -%}{{ raise_exception('Conflicting thinking settings: enable_thinking=true with reasoning_effort=off.') }}{%- endif -%}",
        "{%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}",
        "{%- else -%}",
        "{%- if reasoning_effort is not none and reasoning_effort != 'off' -%}{{ raise_exception('Conflicting thinking settings: enable_thinking=false with reasoning_effort=' ~ reasoning_effort ~ '.') }}{%- endif -%}",
        "{%- set effort = 'off' -%}",
        "{%- endif -%}",
        "<|im_start|>system\nReasoning effort is set to {{ effort }}.",
        "{%- if tools %}\n\n# Tools\n\n<tools>\n{% for t in tools %}{{ t | tojson }}\n{% endfor %}</tools>{%- endif -%}",
        "<|im_end|>\n",
        "{%- for m in messages %}",
        "<|im_start|>{{ 'system' if m.role == 'developer' else m.role }}\n{{ m.content }}<|im_end|>\n",
        "{%- endfor %}",
        "{%- if add_generation_prompt %}<|im_start|>assistant\n<think>{%- if effort == 'off' -%}</think>{%- endif -%}{%- endif %}",
    );

    pub struct Qwen4VisionPipeline {
        encoder: VisionEncoder,
        cache: Sha256LruCache<VisionEncodeOutput>,
    }

    impl Qwen4VisionPipeline {
        pub fn new(encoder: VisionEncoder) -> Self {
            Self {
                encoder,
                cache: Sha256LruCache::new(VISION_EMBED_CACHE_CAP),
            }
        }

        pub fn config(&self) -> &rlx_qwen4exp::vit::VisionConfig {
            self.encoder.config()
        }

        pub fn encode_cached(&mut self, img: &VisionImage) -> Result<VisionEncodeOutput> {
            if !img.is_consistent() {
                bail!(
                    "inconsistent vision image buffer: {} bytes for {}x{}x3",
                    img.rgb.len(),
                    img.width,
                    img.height
                );
            }
            if let Some(hit) = self.cache.get(&img.sha256) {
                return Ok(hit);
            }
            let out = self.encoder.encode_rgb(&img.rgb, img.width, img.height)?;
            self.cache.insert(img.sha256, out.clone());
            Ok(out)
        }

        #[cfg_attr(not(test), allow(dead_code))]
        pub fn cache_stats(&self) -> (u64, u64, usize) {
            (self.cache.hits(), self.cache.misses(), self.cache.len())
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn prepare_multimodal_inputs(
        tokenizer: &TokenizerHandle,
        cfg: &Qwen4ExpConfig,
        rendered_prompt: &str,
        images: &[VisionImage],
        vision: &mut Qwen4VisionPipeline,
    ) -> Result<(Vec<u32>, Vec<VisionEncodeOutput>, Vec<usize>)> {
        const IMAGE_PAD: &str = "<|image_pad|>";
        let parts: Vec<&str> = rendered_prompt.split(IMAGE_PAD).collect();
        if parts.len() != images.len() + 1 {
            bail!(
                "prompt contains {} `{IMAGE_PAD}` placeholder(s) for {} image(s)",
                parts.len().saturating_sub(1),
                images.len()
            );
        }
        let mut encoded = Vec::with_capacity(images.len());
        for img in images {
            encoded.push(vision.encode_cached(img)?);
        }
        let img_tok = tokenizer
            .raw()
            .token_to_id(IMAGE_PAD)
            .or_else(|| {
                tokenizer
                    .encode(IMAGE_PAD, false)
                    .ok()
                    .filter(|v| v.len() == 1)
                    .map(|v| v[0])
            })
            .unwrap_or_else(|| ple_vision_token(cfg));

        let mut prompt_ids = Vec::new();
        let mut span_starts = Vec::with_capacity(encoded.len());
        for (idx, part) in parts.iter().enumerate() {
            if !part.is_empty() {
                let tids = tokenizer
                    .encode(part, idx == 0)
                    .with_context(|| format!("tokenizing prompt segment {idx}"))?;
                prompt_ids.extend_from_slice(&tids);
            }
            if let Some(enc) = encoded.get(idx) {
                span_starts.push(prompt_ids.len());
                prompt_ids.extend(std::iter::repeat_n(img_tok, enc.n_tokens));
            }
        }
        if prompt_ids.is_empty() {
            bail!("empty multimodal prompt after tokenization");
        }
        Ok((prompt_ids, encoded, span_starts))
    }

    pub fn build_shifted_image_spans<'a>(
        encoded: &'a [(usize, VisionEncodeOutput)],
    ) -> Result<Vec<ImageSpan<'a>>> {
        encoded
            .iter()
            .map(|(start, enc)| ImageSpan::from_encode(*start, enc))
            .collect()
    }

    fn encode_uncached_images(
        vision: &mut Qwen4VisionPipeline,
        images: &[VisionImage],
        planned: &[PlannedImageMeta],
        from: usize,
    ) -> Result<(Vec<(usize, VisionEncodeOutput)>, bool)> {
        let mut vit_hits = 0usize;
        let mut encoded = Vec::new();
        for (idx, meta) in planned.iter().enumerate() {
            if !needs_encode(meta, from) {
                continue;
            }
            let h0 = vision.cache_stats().0;
            let enc = vision.encode_cached(&images[idx])?;
            if vision.cache_stats().0 > h0 {
                vit_hits += 1;
            }
            debug_assert_eq!(enc.n_tokens, meta.tokens);
            encoded.push((meta.at - from, enc));
        }
        let all_hit = !encoded.is_empty() && vit_hits == encoded.len();
        Ok((encoded, all_hit))
    }

    /// Fast path for disaggregated P/D: after `/v1/internal/session/import`,
    /// check whether `prompt` expands cleanly using the already-imported `<|image_pad|>`
    /// span in `runner_tokens`, skipping local ViT encode when the prefix matches.
    fn try_imported_vision_suffix(
        tokenizer: &TokenizerHandle,
        cfg: &Qwen4ExpConfig,
        prompt: &str,
        images: &[VisionImage],
        runner_tokens: &[u32],
    ) -> Option<(Vec<u32>, usize)> {
        if runner_tokens.is_empty() || images.len() != 1 {
            return None;
        }
        const IMAGE_PAD: &str = "<|image_pad|>";
        let parts: Vec<&str> = prompt.split(IMAGE_PAD).collect();
        if parts.len() != 2 {
            return None;
        }
        let img_tok = tokenizer
            .encode(IMAGE_PAD, false)
            .ok()
            .filter(|v| v.len() == 1)
            .map(|v| v[0])
            .unwrap_or_else(|| ple_vision_token(cfg));
        let mut best_run = 0usize;
        let mut cur_run = 0usize;
        for &t in runner_tokens {
            if t == img_tok {
                cur_run += 1;
                best_run = best_run.max(cur_run);
            } else {
                cur_run = 0;
            }
        }
        if best_run == 0 {
            return None;
        }
        let mut prompt_ids = Vec::with_capacity(runner_tokens.len() + 64);
        if !parts[0].is_empty() {
            prompt_ids.extend_from_slice(&tokenizer.encode(parts[0], true).ok()?);
        }
        prompt_ids.extend(std::iter::repeat_n(img_tok, best_run));
        if !parts[1].is_empty() {
            prompt_ids.extend_from_slice(&tokenizer.encode(parts[1], false).ok()?);
        }
        if prompt_ids.len() > runner_tokens.len()
            && prompt_ids[..runner_tokens.len()] == *runner_tokens
        {
            Some((prompt_ids, best_run))
        } else {
            None
        }
    }

    pub fn fallback_chat_template() -> Option<ChatTemplate> {
        ChatTemplate::from_source(QWEN4_FALLBACK_TEMPLATE).ok()
    }

    pub fn default_eos_ids_for_cfg(cfg: &Qwen4ExpConfig) -> Vec<u32> {
        let mut ids = vec![QWEN4_IM_END_TOKEN_ID, QWEN4_BOS_TOKEN_ID];
        let ple_eos = cfg.ple_eos_token_id;
        if ple_eos != 0 && !ids.contains(&ple_eos) {
            ids.push(ple_eos);
        }
        ids
    }

    #[allow(dead_code)]
    pub fn default_eos_ids(runner: &Qwen4ExpRunner) -> Vec<u32> {
        default_eos_ids_for_cfg(runner.config())
    }

    /// Wraps [`Qwen4ExpRunner`] so multi-turn [`rlx_serve::SingleEngine`]
    /// requests reuse parked/cached prefixes via `export_session` /
    /// `restore_session` / `continue_from_live`, falling back to `reset()` only
    /// when a cold prefill starts from position 0 (or under `--single-sequence`).
    pub struct Qwen4ExpServeRunner {
        inner: Qwen4ExpRunner,
        used_once: bool,
    }

    impl Qwen4ExpServeRunner {
        pub fn new(inner: Qwen4ExpRunner) -> Self {
            Self {
                inner,
                used_once: false,
            }
        }

        #[cfg(test)]
        pub fn inner(&self) -> &Qwen4ExpRunner {
            &self.inner
        }
    }

    impl LmRunner for Qwen4ExpServeRunner {
        fn family(&self) -> &'static str {
            self.inner.family()
        }

        fn vocab_size(&self) -> usize {
            self.inner.vocab_size()
        }

        fn predict_logits(&mut self, prompt_ids: &[u32]) -> Result<Vec<f32>> {
            self.prefill_logits(prompt_ids)
        }

        fn prefill_logits(&mut self, prompt_ids: &[u32]) -> Result<Vec<f32>> {
            if self.used_once || self.inner.position() > 0 {
                self.inner.reset()?;
            }
            self.used_once = true;
            self.inner.prefill_logits(prompt_ids)
        }

        fn prefill_logits_reusing(
            &mut self,
            prompt: &[u32],
            snap: &SessionSnapshot,
            reuse_len: usize,
        ) -> Result<Vec<f32>> {
            self.used_once = true;
            self.inner.prefill_logits_reusing(prompt, snap, reuse_len)
        }

        fn export_session(&self) -> Option<SessionSnapshot> {
            self.inner.export_session()
        }

        fn export_session_into(&self, recycle: &mut Vec<Vec<f32>>) -> Option<SessionSnapshot> {
            self.inner.export_session_into(recycle)
        }

        fn export_session_wire_into(
            &self,
            fmt: SnapshotWireFormat,
            out: &mut Vec<u8>,
        ) -> Option<usize> {
            self.inner.export_session_wire_into(fmt, out)
        }

        fn export_taps_preseed_wire_into(
            &self,
            fmt: SnapshotWireFormat,
            out: &mut Vec<u8>,
        ) -> Option<usize> {
            self.inner.export_taps_preseed_wire_into(fmt, out)
        }

        fn export_session_wire_without_taps_into(
            &self,
            fmt: SnapshotWireFormat,
            out: &mut Vec<u8>,
        ) -> Option<usize> {
            self.inner.export_session_wire_without_taps_into(fmt, out)
        }

        fn restore_session(&mut self, snap: &SessionSnapshot) -> bool {
            let ok = self.inner.restore_session(snap);
            if ok {
                self.used_once = true;
            }
            ok
        }

        fn continue_from_live(
            &mut self,
            prompt: &[u32],
            live_len: usize,
        ) -> Result<Option<Vec<f32>>> {
            let out = self.inner.continue_from_live(prompt, live_len)?;
            if out.is_some() {
                self.used_once = true;
            }
            Ok(out)
        }

        fn decode_logits(&mut self, token: u32) -> Result<Vec<f32>> {
            self.inner.decode_logits(token)
        }

        fn supports_decode(&self) -> bool {
            self.inner.supports_decode()
        }

        fn generate(
            &mut self,
            prompt_ids: &[u32],
            n_new: usize,
            on_token: &mut dyn FnMut(u32) -> bool,
        ) -> Result<Vec<u32>> {
            if self.used_once || self.inner.position() > 0 {
                self.inner.reset()?;
            }
            self.used_once = true;
            self.inner.generate_greedy(prompt_ids, n_new, on_token)
        }
    }

    /// Wraps [`rlx_qwen4exp::batched::Qwen4BatchedRunner`] behind
    /// [`rlx_serve::BatchRunner`] so concurrent requests share one fused
    /// `m = max_batch` decode graph step.
    pub struct Qwen4FusedBatchRunner {
        inner: rlx_qwen4exp::batched::Qwen4BatchedRunner,
    }

    impl Qwen4FusedBatchRunner {
        pub fn new(inner: rlx_qwen4exp::batched::Qwen4BatchedRunner) -> Self {
            Self { inner }
        }
    }

    impl rlx_serve::BatchRunner for Qwen4FusedBatchRunner {
        fn forward_batch(
            &mut self,
            batch: &[rlx_runtime::paged_kv::BatchEntry],
        ) -> Result<Vec<(rlx_serve::batch::SeqId, Vec<f32>)>> {
            use rlx_runtime::paged_kv::BatchKind;

            let mut out = Vec::with_capacity(batch.len());
            let mut prefills: Vec<(u64, &[u32])> = Vec::new();
            for e in batch.iter().filter(|e| e.kind == BatchKind::Prefill) {
                if e.cached_len != 0 {
                    anyhow::bail!(
                        "Qwen4FusedBatchRunner: chunked prefill unsupported (seq {}); raise --batch-tokens",
                        e.seq_id
                    );
                }
                prefills.push((e.seq_id, &e.input_tokens));
            }
            if !prefills.is_empty() {
                out.extend(self.inner.prefill_slots_batched(&prefills)?);
            }
            let items: Vec<(u64, u32)> = batch
                .iter()
                .filter(|e| e.kind == BatchKind::Decode)
                .map(|e| (e.seq_id, e.input_tokens[0]))
                .collect();
            if !items.is_empty() {
                out.extend(self.inner.decode_step_slots(&items)?);
            }
            Ok(out)
        }

        fn release(&mut self, seq: rlx_serve::batch::SeqId) {
            self.inner.release_slot(seq);
        }

        fn vocab_size(&self) -> usize {
            self.inner.vocab_size()
        }
    }

    struct BdSlotWork {
        req: GenRequest,
        prompt_len: usize,
        anchor: u32,
        history: Vec<u32>,
        emitted: usize,
        gen_text: String,
        completion: usize,
        rounds: usize,
        drafted: usize,
        accepted: usize,
        tx: std::sync::mpsc::Sender<StreamItem>,
    }

    fn emit_bd_token(
        tokenizer: &TokenizerHandle,
        eos_ids: &[u32],
        slot: &mut BdSlotWork,
        tok: u32,
    ) -> Option<FinishReason> {
        if slot.req.stop_ids.contains(&tok) || eos_ids.contains(&tok) {
            return Some(FinishReason::Stop);
        }
        slot.history.push(tok);
        slot.completion += 1;
        let (delta, new_emitted) =
            rlx_text::incremental_emit(tokenizer, &slot.history, slot.emitted, true)
                .unwrap_or((String::new(), slot.emitted));
        slot.emitted = new_emitted;
        let candidate = format!("{}{delta}", slot.gen_text);
        if let Some(cut) = rlx_serve::stop::first_stop(&candidate, &slot.req.stop_strings) {
            let visible = candidate[slot.gen_text.len().min(cut)..cut].to_string();
            if !visible.is_empty() {
                let _ = slot.tx.send(StreamItem::Token {
                    id: tok,
                    text: visible,
                    logprob: None,
                });
            }
            return Some(FinishReason::Stop);
        }
        slot.gen_text = candidate;
        let _ = slot.tx.send(StreamItem::Token {
            id: tok,
            text: delta,
            logprob: None,
        });
        if slot.completion >= slot.req.max_tokens {
            return Some(FinishReason::Length);
        }
        None
    }

    fn finish_bd_slot(
        runner: &mut rlx_qwen4exp::batched::Qwen4BatchedDflashRunner,
        sid: u64,
        slot: BdSlotWork,
        reason: FinishReason,
    ) {
        let al = if slot.rounds > 0 {
            slot.completion as f64 / slot.rounds as f64
        } else {
            0.0
        };
        let ar = if slot.drafted > 0 {
            slot.accepted as f64 / slot.drafted as f64
        } else {
            0.0
        };
        let _ = slot.tx.send(StreamItem::Done {
            finish_reason: reason,
            prompt_tokens: slot.prompt_len,
            completion_tokens: slot.completion,
            spec_stats: Some(rlx_serve::engine::SpecDecodeStats {
                accepted_tokens: slot.accepted,
                verify_steps: slot.rounds,
                acceptance_length: al,
                drafted_tokens: slot.drafted,
                acceptance_rate: ar,
            }),
        });
        runner.release_slot(sid);
    }

    fn batched_dflash_loop(
        mut runner: rlx_qwen4exp::batched::Qwen4BatchedDflashRunner,
        tokenizer: std::sync::Arc<TokenizerHandle>,
        eos_ids: Vec<u32>,
        req_rx: std::sync::mpsc::Receiver<(GenRequest, std::sync::mpsc::Sender<StreamItem>)>,
    ) {
        let max_batch = runner.max_batch();
        let mut pending: std::collections::VecDeque<(
            GenRequest,
            std::sync::mpsc::Sender<StreamItem>,
        )> = std::collections::VecDeque::new();
        let mut active: std::collections::BTreeMap<u64, BdSlotWork> =
            std::collections::BTreeMap::new();
        let mut next_id = 0u64;

        loop {
            if active.is_empty() && pending.is_empty() {
                match req_rx.recv() {
                    Ok(item) => pending.push_back(item),
                    Err(_) => break,
                }
                let coalesce_ms = std::env::var("RLX_BATCHED_PREFILL_COALESCE_MS")
                    .ok()
                    .and_then(|v| v.trim().parse::<u64>().ok())
                    .unwrap_or(10);
                if coalesce_ms > 0 && pending.len() < max_batch {
                    let deadline = std::time::Instant::now()
                        + std::time::Duration::from_millis(coalesce_ms);
                    while pending.len() < max_batch {
                        let Some(rem) = deadline.checked_duration_since(std::time::Instant::now())
                        else {
                            break;
                        };
                        match req_rx.recv_timeout(rem) {
                            Ok(item) => pending.push_back(item),
                            Err(_) => break,
                        }
                    }
                }
            }
            while let Ok(item) = req_rx.try_recv() {
                pending.push_back(item);
            }

            // Admit newly queued requests up to max_batch and prefill them together.
            let avail = max_batch.saturating_sub(active.len());
            if avail > 0 && !pending.is_empty() {
                let mut admit = Vec::new();
                for _ in 0..avail {
                    let Some((req, tx)) = pending.pop_front() else {
                        break;
                    };
                    if req.prompt_ids.is_empty() {
                        let _ = tx.send(StreamItem::Error("empty prompt".into()));
                        continue;
                    }
                    if req.max_tokens == 0 {
                        let prompt_tokens = req.prompt_ids.len();
                        let _ = tx.send(StreamItem::Done {
                            finish_reason: FinishReason::Length,
                            prompt_tokens,
                            completion_tokens: 0,
                            spec_stats: None,
                        });
                        continue;
                    }
                    let sid = next_id;
                    next_id += 1;
                    admit.push((sid, req, tx));
                }
                if !admit.is_empty() {
                    let pre_reqs: Vec<(u64, &[u32])> = admit
                        .iter()
                        .map(|(sid, req, _)| (*sid, req.prompt_ids.as_slice()))
                        .collect();
                    match runner.prefill_slots(&pre_reqs) {
                        Ok(first_toks) => {
                            let first_map: std::collections::HashMap<u64, u32> =
                                first_toks.into_iter().collect();
                            for (sid, req, tx) in admit {
                                let Some(&first_tok) = first_map.get(&sid) else {
                                    let _ = tx.send(StreamItem::Error(
                                        "batched dflash prefill dropped slot".into(),
                                    ));
                                    runner.release_slot(sid);
                                    continue;
                                };
                                let emitted = tokenizer
                                    .decode(&req.prompt_ids, true)
                                    .map(|s| s.len())
                                    .unwrap_or(0);
                                let prompt_len = req.prompt_ids.len();
                                let history = req.prompt_ids.clone();
                                let mut slot = BdSlotWork {
                                    req,
                                    prompt_len,
                                    anchor: first_tok,
                                    history,
                                    emitted,
                                    gen_text: String::new(),
                                    completion: 0,
                                    rounds: 0,
                                    drafted: 0,
                                    accepted: 0,
                                    tx,
                                };
                                if let Some(reason) =
                                    emit_bd_token(&tokenizer, &eos_ids, &mut slot, first_tok)
                                {
                                    finish_bd_slot(&mut runner, sid, slot, reason);
                                } else {
                                    active.insert(sid, slot);
                                }
                            }
                        }
                        Err(e) => {
                            let msg = e.to_string();
                            for (sid, _, tx) in admit {
                                let _ = tx.send(StreamItem::Error(msg.clone()));
                                runner.release_slot(sid);
                            }
                        }
                    }
                }
            }

            if active.is_empty() {
                continue;
            }
            let step_items: Vec<(u64, u32)> =
                active.iter().map(|(&sid, s)| (sid, s.anchor)).collect();
            match runner.spec_step_slots(&step_items) {
                Ok(rows) => {
                    let mut done = Vec::new();
                    for (sid, toks, drafted, accepted) in rows {
                        let Some(slot) = active.get_mut(&sid) else {
                            continue;
                        };
                        slot.rounds += 1;
                        slot.drafted += drafted;
                        slot.accepted += accepted;
                        let mut finished = None;
                        let mut last_tok = slot.anchor;
                        for tok in toks {
                            last_tok = tok;
                            if let Some(reason) = emit_bd_token(&tokenizer, &eos_ids, slot, tok) {
                                finished = Some(reason);
                                break;
                            }
                        }
                        slot.anchor = last_tok;
                        if let Some(reason) = finished {
                            done.push((sid, reason));
                        }
                    }
                    for (sid, reason) in done {
                        if let Some(slot) = active.remove(&sid) {
                            finish_bd_slot(&mut runner, sid, slot, reason);
                        }
                    }
                }
                Err(e) => {
                    let msg = e.to_string();
                    let all_sids: Vec<u64> = active.keys().copied().collect();
                    for sid in all_sids {
                        if let Some(slot) = active.remove(&sid) {
                            let _ = slot.tx.send(StreamItem::Error(msg.clone()));
                            runner.release_slot(sid);
                        }
                    }
                }
            }
        }
    }

    /// Continuous-batching + DFlash2 speculative decoding [`Engine`] over
    /// [`rlx_qwen4exp::batched::Qwen4BatchedDflashRunner`].
    pub struct Qwen4BatchedDflashEngine {
        req_tx: std::sync::mpsc::Sender<(GenRequest, std::sync::mpsc::Sender<StreamItem>)>,
        tokenizer: std::sync::Arc<TokenizerHandle>,
        chat_template: Option<ChatTemplate>,
        eos_ids: Vec<u32>,
        model_id: String,
    }

    impl Qwen4BatchedDflashEngine {
        pub fn new(
            runner: rlx_qwen4exp::batched::Qwen4BatchedDflashRunner,
            tokenizer: TokenizerHandle,
            chat_template: Option<ChatTemplate>,
            eos_ids: Vec<u32>,
            model_id: String,
        ) -> Self {
            let tokenizer = std::sync::Arc::new(tokenizer);
            let (req_tx, req_rx) = std::sync::mpsc::channel();
            let tok = std::sync::Arc::clone(&tokenizer);
            let eos = eos_ids.clone();
            std::thread::spawn(move || batched_dflash_loop(runner, tok, eos, req_rx));
            Self {
                req_tx,
                tokenizer,
                chat_template,
                eos_ids,
                model_id,
            }
        }
    }

    impl Engine for Qwen4BatchedDflashEngine {
        fn model_cards(&self) -> Vec<ModelCard> {
            vec![ModelCard {
                id: self.model_id.clone(),
            }]
        }

        fn encode_chat(&self, turns: &[ChatTurn]) -> Result<Vec<u32>> {
            self.encode_chat_with_options(turns, &[], &ChatTemplateOptions::default())
        }

        fn encode_chat_with_tools(
            &self,
            turns: &[ChatTurn],
            tools: &[serde_json::Value],
        ) -> Result<Vec<u32>> {
            self.encode_chat_with_options(turns, tools, &ChatTemplateOptions::default())
        }

        fn encode_chat_full(
            &self,
            turns: &[ChatTurn],
            tools: &[serde_json::Value],
            think: Option<bool>,
        ) -> Result<Vec<u32>> {
            self.encode_chat_with_options(
                turns,
                tools,
                &ChatTemplateOptions {
                    enable_thinking: think,
                    ..Default::default()
                },
            )
        }

        fn encode_chat_with_options(
            &self,
            turns: &[ChatTurn],
            tools: &[serde_json::Value],
            opts: &ChatTemplateOptions,
        ) -> Result<Vec<u32>> {
            let text = self.render_chat_with_options(turns, tools, opts)?;
            self.encode_text(&text)
        }

        fn supports_tools(&self) -> bool {
            self.chat_template.is_some()
        }

        fn supports_thinking(&self) -> bool {
            self.chat_template.is_some()
        }

        fn render_chat(
            &self,
            turns: &[ChatTurn],
            tools: &[serde_json::Value],
            think: Option<bool>,
        ) -> Result<String> {
            self.render_chat_with_options(
                turns,
                tools,
                &ChatTemplateOptions {
                    enable_thinking: think,
                    ..Default::default()
                },
            )
        }

        fn render_chat_with_options(
            &self,
            turns: &[ChatTurn],
            tools: &[serde_json::Value],
            opts: &ChatTemplateOptions,
        ) -> Result<String> {
            render_chat_template(self.chat_template.as_ref(), turns, tools, opts, true)
        }

        fn encode_text(&self, text: &str) -> Result<Vec<u32>> {
            self.tokenizer.encode(text, true)
        }

        fn eos_ids(&self) -> Vec<u32> {
            self.eos_ids.clone()
        }

        fn decode_token(&self, id: u32) -> String {
            self.tokenizer.decode(&[id], true).unwrap_or_default()
        }

        fn run(&self, req: &GenRequest, emit: &mut dyn FnMut(StreamItem) -> bool) {
            let (tx, rx) = std::sync::mpsc::channel();
            if self.req_tx.send((req.clone(), tx)).is_err() {
                let _ = emit(StreamItem::Error("batched dflash engine stopped".into()));
                return;
            }
            while let Ok(item) = rx.recv() {
                let stop = matches!(item, StreamItem::Done { .. } | StreamItem::Error(_));
                let keep_going = emit(item);
                if stop || !keep_going {
                    break;
                }
            }
        }
    }

    fn merge_recycle_pool(dst: &mut Vec<Vec<f32>>, src: Vec<Vec<f32>>) {
        const MAX_RECYCLE_BUFS: usize = 128;
        for v in src {
            if dst.len() >= MAX_RECYCLE_BUFS {
                break;
            }
            if v.capacity() > 0 {
                dst.push(v);
            }
        }
    }

    fn return_snapshot_buffers(snap: SessionSnapshot, pool: &mut Vec<Vec<f32>>) {
        const MAX_RECYCLE_BUFS: usize = 128;
        let mut keep = |v: Vec<f32>| {
            if pool.len() < MAX_RECYCLE_BUFS && v.capacity() > 0 {
                pool.push(v);
            }
        };
        for v in snap.kv.layers_k {
            keep(v);
        }
        for v in snap.kv.layers_v {
            keep(v);
        }
        if let Some(extra) = snap.extra {
            for (_, v) in extra.tensors {
                keep(v);
            }
            if let Some(logits) = extra.last_logits {
                keep(logits);
            }
        }
    }

    /// Serves [`Qwen4DflashRunner`] over [`rlx_serve::Engine`] with streaming
    /// DFlash2 speculative decoding and `RLXQ4SN1` session export/import.
    pub struct Qwen4DflashEngine {
        runner: Mutex<Qwen4DflashRunner>,
        vision: Option<Mutex<Qwen4VisionPipeline>>,
        prefix_kv: Mutex<VisionPrefixCache>,
        text_prefix_kv: Mutex<VisionPrefixCache>,
        export_recycle: Mutex<Vec<Vec<f32>>>,
        import_recycle: Mutex<Vec<Vec<f32>>>,
        model_id: String,
        eos_ids: Vec<u32>,
        tokenizer: TokenizerHandle,
        chat_template: Option<ChatTemplate>,
        metrics: Mutex<SpecMetricsSnapshot>,
        tap_export_dir: Option<PathBuf>,
        tap_seq: AtomicU64,
        imported_session: std::sync::atomic::AtomicBool,
    }

    impl Qwen4DflashEngine {
        pub fn new(
            runner: Qwen4DflashRunner,
            model_id: String,
            eos_ids: Vec<u32>,
            tokenizer: TokenizerHandle,
            chat_template: Option<ChatTemplate>,
        ) -> Self {
            let metrics = SpecMetricsSnapshot {
                model: model_id.clone(),
                ..Default::default()
            };
            Self {
                runner: Mutex::new(runner),
                vision: None,
                prefix_kv: Mutex::new(VisionPrefixCache::new(VISION_KV_CACHE_CAP)),
                text_prefix_kv: Mutex::new(VisionPrefixCache::new(VISION_KV_CACHE_CAP)),
                export_recycle: Mutex::new(Vec::new()),
                import_recycle: Mutex::new(Vec::new()),
                model_id,
                eos_ids,
                tokenizer,
                chat_template,
                metrics: Mutex::new(metrics),
                tap_export_dir: None,
                tap_seq: AtomicU64::new(0),
                imported_session: std::sync::atomic::AtomicBool::new(false),
            }
        }

        pub fn with_tap_export_dir(mut self, dir: Option<PathBuf>) -> Self {
            self.tap_export_dir = dir;
            self
        }

        pub fn with_vision(mut self, encoder: VisionEncoder) -> Self {
            self.vision = Some(Mutex::new(Qwen4VisionPipeline::new(encoder)));
            self
        }

        #[allow(dead_code)]
        pub fn export_session_wire_into(
            &self,
            fmt: SnapshotWireFormat,
            out: &mut Vec<u8>,
        ) -> Result<usize> {
            let runner = self.runner.lock().expect("dflash runner mutex poisoned");
            let mut pool = self
                .export_recycle
                .lock()
                .expect("dflash export_recycle mutex poisoned");
            if let Some(snap) = runner.export_session_into(&mut pool) {
                let n = snap.to_wire_bytes_with_format_into(fmt, out);
                return_snapshot_buffers(snap, &mut pool);
                return Ok(n);
            }
            anyhow::bail!(
                "session export: no active or parked session snapshot available to export"
            )
        }

        fn drive_dflash_stream(
            &self,
            req: &GenRequest,
            prompt_tokens: usize,
            emit: &mut dyn FnMut(StreamItem) -> bool,
            run_fn: impl FnOnce(
                &mut dyn FnMut(u32) -> bool,
                Option<&mut DflashSchemaConstraint<'_>>,
            ) -> Result<(
                Vec<u32>,
                Qwen4DflashStats,
                Option<rlx_qwen4exp::tap_export::ExportedTaps>,
            )>,
        ) {
            let mut detok = StreamingDetokenizer::new(&self.tokenizer, true);
            let mut detok_schema =
                |id: u32| Ok(self.tokenizer.decode(&[id], false).unwrap_or_default());
            let schema_stop_ids = if req.stop_ids.is_empty() {
                self.eos_ids.clone()
            } else {
                req.stop_ids.clone()
            };
            let mut schema = req
                .json_schema
                .as_ref()
                .map(|s| DflashSchemaConstraint::new(s, schema_stop_ids, &mut detok_schema));
            let mut emitted = String::new();
            let mut completion = 0usize;
            let mut finish = FinishReason::Length;
            let mut client_disconnected = false;
            let mut err_msg: Option<String> = None;

            let res = run_fn(
                &mut |tok| {
                    if req.stop_ids.contains(&tok) {
                        finish = FinishReason::Stop;
                        return false;
                    }
                    let delta = match detok.push(tok) {
                        Ok(d) => d,
                        Err(e) => {
                            err_msg = Some(e.to_string());
                            return false;
                        }
                    };
                    completion += 1;
                    let candidate = format!("{emitted}{delta}");
                    if let Some(cut) = stop::first_stop(&candidate, &req.stop_strings) {
                        let start = emitted.len().min(cut);
                        let visible = &candidate[start..cut];
                        if !visible.is_empty()
                            && !emit(StreamItem::Token {
                                id: tok,
                                text: visible.to_string(),
                                logprob: None,
                            })
                        {
                            client_disconnected = true;
                            return false;
                        }
                        finish = FinishReason::Stop;
                        return false;
                    }
                    if !emit(StreamItem::Token {
                        id: tok,
                        text: delta,
                        logprob: None,
                    }) {
                        client_disconnected = true;
                        return false;
                    }
                    emitted = candidate;
                    true
                },
                schema.as_mut(),
            );

            if let Some(e) = err_msg {
                emit(StreamItem::Error(e));
                return;
            }
            let (_tokens, dflash_stats, exported_taps) = match res {
                Ok(v) => v,
                Err(e) => {
                    emit(StreamItem::Error(e.to_string()));
                    return;
                }
            };
            {
                let mut m = self.metrics.lock().expect("dflash metrics mutex poisoned");
                m.requests_total += 1;
                m.accepted_tokens_total += dflash_stats.accepted as u64;
                m.verify_steps_total += dflash_stats.rounds as u64;
                m.drafted_tokens_total += dflash_stats.drafted as u64;
                m.last_accepted_tokens = dflash_stats.accepted as u64;
                m.last_verify_steps = dflash_stats.rounds as u64;
                m.last_acceptance_length = dflash_stats.al;
                m.draft_ms_total += dflash_stats.draft_ms;
                m.verify_ms_total += dflash_stats.verify_ms;
                m.commit_ms_total += dflash_stats.commit_ms;
                m.inject_ms_total += dflash_stats.inject_ms;
                m.bucket_switches_total += dflash_stats.bucket_switches as u64;
                m.bucket_switch_ms_total += dflash_stats.bucket_switch_ms;
                m.slim_rounds_total += dflash_stats.slim_rounds as u64;
                m.base_rounds_total += dflash_stats.base_rounds as u64;
            }
            if let (Some(dir), Some(taps)) = (&self.tap_export_dir, exported_taps) {
                let seq = self.tap_seq.fetch_add(1, Ordering::Relaxed);
                let ms = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.as_millis())
                    .unwrap_or(0);
                let out_path = dir.join(format!("req-{ms}-{seq:06}.safetensors"));
                if let Err(e) = taps.write_safetensors(
                    &out_path,
                    rlx_qwen4exp::tap_export::TapDtype::Bf16,
                    &self.model_id,
                ) {
                    emit(StreamItem::Error(format!(
                        "tap export {}: {e}",
                        out_path.display()
                    )));
                    return;
                }
            }
            if !client_disconnected {
                emit(StreamItem::Done {
                    finish_reason: finish,
                    prompt_tokens,
                    completion_tokens: completion,
                    spec_stats: Some(SpecDecodeStats {
                        accepted_tokens: dflash_stats.accepted,
                        verify_steps: dflash_stats.rounds,
                        acceptance_length: dflash_stats.al,
                        drafted_tokens: dflash_stats.drafted,
                        acceptance_rate: dflash_stats.acceptance_rate,
                    }),
                });
            }
        }
    }

    impl Engine for Qwen4DflashEngine {
        fn model_cards(&self) -> Vec<ModelCard> {
            vec![ModelCard {
                id: self.model_id.clone(),
            }]
        }

        fn encode_chat(&self, turns: &[ChatTurn]) -> Result<Vec<u32>> {
            self.encode_chat_with_options(turns, &[], &ChatTemplateOptions::default())
        }

        fn encode_chat_with_tools(
            &self,
            turns: &[ChatTurn],
            tools: &[serde_json::Value],
        ) -> Result<Vec<u32>> {
            self.encode_chat_with_options(turns, tools, &ChatTemplateOptions::default())
        }

        fn encode_chat_full(
            &self,
            turns: &[ChatTurn],
            tools: &[serde_json::Value],
            think: Option<bool>,
        ) -> Result<Vec<u32>> {
            self.encode_chat_with_options(
                turns,
                tools,
                &ChatTemplateOptions {
                    enable_thinking: think,
                    ..Default::default()
                },
            )
        }

        fn encode_chat_with_options(
            &self,
            turns: &[ChatTurn],
            tools: &[serde_json::Value],
            opts: &ChatTemplateOptions,
        ) -> Result<Vec<u32>> {
            let text = self.render_chat_with_options(turns, tools, opts)?;
            self.encode_text(&text)
        }

        fn supports_tools(&self) -> bool {
            self.chat_template.is_some()
        }

        fn supports_thinking(&self) -> bool {
            self.chat_template.is_some()
        }

        fn supports_vision(&self) -> bool {
            self.vision.is_some()
        }

        fn render_chat(
            &self,
            turns: &[ChatTurn],
            tools: &[serde_json::Value],
            think: Option<bool>,
        ) -> Result<String> {
            self.render_chat_with_options(
                turns,
                tools,
                &ChatTemplateOptions {
                    enable_thinking: think,
                    ..Default::default()
                },
            )
        }

        fn render_chat_with_options(
            &self,
            turns: &[ChatTurn],
            tools: &[serde_json::Value],
            opts: &ChatTemplateOptions,
        ) -> Result<String> {
            render_chat_template(self.chat_template.as_ref(), turns, tools, opts, true)
        }

        fn run_vision(
            &self,
            req: &GenRequest,
            prompt: &str,
            images: &[VisionImage],
            emit: &mut dyn FnMut(StreamItem) -> bool,
        ) -> Result<()> {
            let Some(ref vision_mtx) = self.vision else {
                bail!("qwen4exp+dflash has no vision tower loaded (pass --mmproj PATH)");
            };
            let t_total = Instant::now();
            let cfg = {
                let runner = self.runner.lock().expect("dflash runner mutex poisoned");
                runner.config().clone()
            };
            if self
                .imported_session
                .load(std::sync::atomic::Ordering::Acquire)
            {
                let mut runner = self.runner.lock().expect("dflash runner mutex poisoned");
                let rpos = runner.position();
                if rpos > 0
                    && let Some((prompt_ids, img_tokens)) = try_imported_vision_suffix(
                        &self.tokenizer,
                        &cfg,
                        prompt,
                        images,
                        runner.tokens(),
                    )
                {
                    let suffix = &prompt_ids[rpos..];
                    let n_prompt = prompt_ids.len();
                    let mut out_stats: Option<Qwen4DflashStats> = None;
                    self.imported_session
                        .store(false, std::sync::atomic::Ordering::Release);
                    self.drive_dflash_stream(req, n_prompt, emit, |cb, schema| {
                        let (toks, stats) = runner.generate_greedy_continue_constrained(
                            suffix,
                            req.max_tokens,
                            schema,
                            cb,
                        )?;
                        out_stats = Some(stats.clone());
                        Ok((toks, stats, None))
                    });
                    if let Some(st) = out_stats {
                        eprintln!(
                            "[rlx-qwen4-vision] engine=dflash prompt_tok={} prefix_tok={} img_tok={} vit_ms=0.00 vit_hit=true kv_hit=true prefill_ms={:.2} draft_ms={:.2} verify_ms={:.2} al={:.2} total_ms={:.2}",
                            n_prompt,
                            rpos,
                            img_tokens,
                            st.prefill_ms,
                            st.draft_ms,
                            st.verify_ms,
                            st.al,
                            t_total.elapsed().as_secs_f64() * 1e3,
                        );
                    }
                    return Ok(());
                }
            }
            self.imported_session
                .store(false, std::sync::atomic::Ordering::Release);
            let vision_cfg = {
                let vision = vision_mtx.lock().expect("vision pipeline mutex poisoned");
                vision.config().clone()
            };
            let (prompt_ids, planned) =
                plan_multimodal_prompt(&self.tokenizer, &cfg, &vision_cfg, prompt, images)?;
            let mut runner = self.runner.lock().expect("dflash runner mutex poisoned");
            let n_prompt = prompt_ids.len();
            let hit = self
                .prefix_kv
                .lock()
                .expect("dflash prefix_kv mutex poisoned")
                .find_longest(&prompt_ids, &planned);
            let (from, kv_hit) = if let Some((hit_from, snap)) = hit
                && runner.restore_session(&snap)
            {
                (hit_from, true)
            } else {
                if runner.position() > 0 {
                    runner.reset()?;
                }
                (0, false)
            };
            let t_vit = Instant::now();
            let (new_encoded, vit_hit) = {
                let mut vision = vision_mtx.lock().expect("vision pipeline mutex poisoned");
                encode_uncached_images(&mut vision, images, &planned, from)?
            };
            let vit_ms = t_vit.elapsed().as_secs_f64() * 1e3;
            let encoded_count = new_encoded.len();
            let skipped_cached = images.len().saturating_sub(encoded_count);
            let img_tokens: usize = planned.iter().map(|m| m.tokens).sum();
            let spans = build_shifted_image_spans(&new_encoded)?;
            let split = if encoded_count > 0 {
                vision_prefix_split_from(&self.tokenizer, &prompt_ids, &planned, from)
            } else {
                None
            };
            let mut out_stats: Option<Qwen4DflashStats> = None;
            self.drive_dflash_stream(req, n_prompt, emit, |cb, schema| {
                let (toks, stats) = if encoded_count == 0 {
                    runner.generate_greedy_continue_constrained(
                        &prompt_ids[from..],
                        req.max_tokens,
                        schema,
                        cb,
                    )?
                } else if let Some(split) = split {
                    if from == 0 {
                        runner.prefill_multimodal_only(&prompt_ids[..split], &spans)?;
                    } else {
                        runner.prefill_multimodal_continue(&prompt_ids[from..split], &spans)?;
                    }
                    if let Some(snap) = runner.export_session() {
                        let prefix_imgs = planned
                            .iter()
                            .filter(|im| im.at + im.tokens <= split)
                            .cloned()
                            .collect();
                        self.prefix_kv
                            .lock()
                            .expect("dflash prefix_kv mutex poisoned")
                            .insert(prompt_ids[..split].to_vec(), prefix_imgs, snap);
                    }
                    runner.generate_greedy_continue_constrained(
                        &prompt_ids[split..],
                        req.max_tokens,
                        schema,
                        cb,
                    )?
                } else if from == 0 {
                    runner.generate_greedy_multimodal_constrained(
                        &prompt_ids,
                        &spans,
                        req.max_tokens,
                        schema,
                        cb,
                    )?
                } else {
                    runner.generate_greedy_multimodal_continue_constrained(
                        &prompt_ids[from..],
                        &spans,
                        req.max_tokens,
                        schema,
                        cb,
                    )?
                };
                out_stats = Some(stats.clone());
                Ok((toks, stats, None))
            });
            if let Some(st) = out_stats {
                eprintln!(
                    "[rlx-qwen4-vision] engine=dflash prompt_tok={} prefix_tok={} img_tok={} vit_ms={:.2} vit_hit={} kv_hit={} prefill_ms={:.2} draft_ms={:.2} verify_ms={:.2} al={:.2} total_ms={:.2} encoded={}/{} skipped_cached={} from={}",
                    n_prompt,
                    split.unwrap_or(from),
                    img_tokens,
                    vit_ms,
                    vit_hit,
                    kv_hit,
                    st.prefill_ms,
                    st.draft_ms,
                    st.verify_ms,
                    st.al,
                    t_total.elapsed().as_secs_f64() * 1e3,
                    encoded_count,
                    images.len(),
                    skipped_cached,
                    from,
                );
            }
            Ok(())
        }

        fn encode_text(&self, text: &str) -> Result<Vec<u32>> {
            self.tokenizer.encode(text, true)
        }

        fn eos_ids(&self) -> Vec<u32> {
            self.eos_ids.clone()
        }

        fn decode_token(&self, id: u32) -> String {
            self.tokenizer.decode(&[id], false).unwrap_or_default()
        }

        fn run(&self, req: &GenRequest, emit: &mut dyn FnMut(StreamItem) -> bool) {
            let mut runner = self.runner.lock().expect("dflash runner mutex poisoned");
            let n = runner.position();
            let prompt_tokens = req.prompt_ids.len();
            let exact_prompt =
                n > 0 && prompt_tokens == n && runner.tokens() == req.prompt_ids.as_slice();
            let single_engine_plus_one = n > 1
                && prompt_tokens + 1 == n
                && &runner.tokens()[..n - 1] == req.prompt_ids.as_slice();
            let can_continue =
                n > 0 && prompt_tokens > n && runner.tokens() == &req.prompt_ids[..n];
            self.imported_session
                .store(false, std::sync::atomic::Ordering::Release);

            // Zero-prefill single-turn disaggregated P/D handoff:
            // - exact prompt match (n == P) with exported `last_argmax_token`
            // - AR SingleEngine `max_tokens=1` match (n == P + 1, leading t0 already
            //   committed and `last_argmax_token == t1`).
            if req.json_schema.is_none()
                && let Some(anchor) = runner.pending_anchor()
            {
                if exact_prompt {
                    self.drive_dflash_stream(req, prompt_tokens, emit, |cb, _schema| {
                        runner
                            .generate_greedy_from_anchor(None, anchor, req.max_tokens, cb)
                            .map(|(t, s)| (t, s, None))
                    });
                    return;
                }
                if single_engine_plus_one {
                    let lead = runner.tokens()[n - 1];
                    self.drive_dflash_stream(req, prompt_tokens, emit, |cb, _schema| {
                        runner
                            .generate_greedy_from_anchor(Some(lead), anchor, req.max_tokens, cb)
                            .map(|(t, s)| (t, s, None))
                    });
                    return;
                }
            }
            if can_continue {
                let suffix = &req.prompt_ids[n..];
                self.drive_dflash_stream(req, prompt_tokens, emit, |cb, schema| {
                    runner
                        .generate_greedy_continue_constrained(suffix, req.max_tokens, schema, cb)
                        .map(|(t, s)| (t, s, None))
                });
                return;
            }
            let cached = self
                .text_prefix_kv
                .lock()
                .expect("dflash text_prefix_kv mutex poisoned")
                .find_longest(&req.prompt_ids, &[]);
            if let Some((from, snap)) = cached
                && runner.restore_session(&snap)
            {
                let suffix = &req.prompt_ids[from..];
                self.drive_dflash_stream(req, prompt_tokens, emit, |cb, schema| {
                    runner
                        .generate_greedy_continue_constrained(suffix, req.max_tokens, schema, cb)
                        .map(|(t, s)| (t, s, None))
                });
                return;
            }
            if n > 0
                && let Err(e) = runner.reset()
            {
                emit(StreamItem::Error(e.to_string()));
                return;
            }
            let capture_taps = self.tap_export_dir.is_some();
            self.drive_dflash_stream(req, prompt_tokens, emit, |cb, schema| {
                runner.generate_greedy_with_taps_constrained(
                    &req.prompt_ids,
                    req.max_tokens,
                    capture_taps,
                    schema,
                    cb,
                )
            });
        }

        fn export_session_wire_with_format(&self, fmt: SnapshotWireFormat) -> Result<Vec<u8>> {
            let runner = self.runner.lock().expect("dflash runner mutex poisoned");
            let mut pool = self
                .export_recycle
                .lock()
                .expect("dflash export_recycle mutex poisoned");
            if let Some(snap) = runner.export_session_into(&mut pool) {
                let wire = snap.to_wire_bytes_with_format(fmt);
                return_snapshot_buffers(snap, &mut pool);
                return Ok(wire);
            }
            anyhow::bail!(
                "session export: no active or parked session snapshot available to export"
            )
        }

        fn export_session_wire_into(
            &self,
            fmt: SnapshotWireFormat,
            out: &mut Vec<u8>,
        ) -> Result<usize> {
            Self::export_session_wire_into(self, fmt, out)
        }

        fn import_session_wire(&self, wire: &[u8]) -> Result<SessionImportInfo> {
            let cache_imports = std::env::var("RLX_DFLASH_CACHE_IMPORTS")
                .is_ok_and(|v| matches!(v.trim(), "1" | "true" | "on"));
            if !cache_imports {
                let mut runner = self.runner.lock().expect("dflash runner mutex poisoned");
                let (tokens_len, past_len) = runner.restore_session_wire(wire)?;
                drop(runner);
                self.imported_session
                    .store(true, std::sync::atomic::Ordering::Release);
                return Ok(SessionImportInfo {
                    model: self.model_id.clone(),
                    tokens: tokens_len,
                    past_len,
                    wire_bytes: wire.len(),
                });
            }

            let mut pool = std::mem::take(
                &mut *self
                    .import_recycle
                    .lock()
                    .expect("dflash import_recycle mutex poisoned"),
            );
            let snap_res = SessionSnapshot::from_wire_bytes_into(wire, &mut pool);
            if !pool.is_empty() {
                let mut guard = self
                    .import_recycle
                    .lock()
                    .expect("dflash import_recycle mutex poisoned");
                merge_recycle_pool(&mut guard, pool);
            }
            let snap = snap_res?;
            let tokens_len = snap.tokens.len();
            let past_len = snap.kv.past_len;
            let mut runner = self.runner.lock().expect("dflash runner mutex poisoned");
            if !runner.restore_session(&snap) {
                drop(runner);
                let mut guard = self
                    .import_recycle
                    .lock()
                    .expect("dflash import_recycle mutex poisoned");
                return_snapshot_buffers(snap, &mut guard);
                anyhow::bail!("runner declined restored RLXQ4SN1 session snapshot");
            }
            drop(runner);
            self.imported_session
                .store(true, std::sync::atomic::Ordering::Release);
            self.text_prefix_kv
                .lock()
                .expect("dflash text_prefix_kv mutex poisoned")
                .insert(snap.tokens.clone(), Vec::new(), snap);
            Ok(SessionImportInfo {
                model: self.model_id.clone(),
                tokens: tokens_len,
                past_len,
                wire_bytes: wire.len(),
            })
        }

        fn import_session_wire_pipelined(
            &self,
            taps_wire: &[u8],
            recv_main: &mut dyn WirePayloadSource,
        ) -> Result<(SessionImportInfo, f64)> {
            let cache_imports = std::env::var("RLX_DFLASH_CACHE_IMPORTS")
                .is_ok_and(|v| matches!(v.trim(), "1" | "true" | "on"));
            if !cache_imports || !taps_wire.is_empty() {
                let mut runner = self.runner.lock().expect("dflash runner mutex poisoned");
                let (tokens_len, past_len, main_bytes, after_xfer_ms) =
                    runner.restore_session_wire_pipelined(taps_wire, recv_main)?;
                drop(runner);
                self.imported_session
                    .store(true, std::sync::atomic::Ordering::Release);
                return Ok((
                    SessionImportInfo {
                        model: self.model_id.clone(),
                        tokens: tokens_len,
                        past_len,
                        wire_bytes: main_bytes,
                    },
                    after_xfer_ms,
                ));
            }
            let (main_wire, _xfer_ms) = recv_main
                .recv_payload()
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            let t_imp = std::time::Instant::now();
            let info = Self::import_session_wire(self, main_wire)?;
            Ok((info, t_imp.elapsed().as_secs_f64() * 1e3))
        }

        fn spec_metrics(&self) -> Option<SpecMetricsSnapshot> {
            Some(
                self.metrics
                    .lock()
                    .expect("dflash metrics mutex poisoned")
                    .clone(),
            )
        }
    }

    /// Multimodal serving engine wrapping [`Qwen4ExpRunner`] + [`VisionEncoder`]
    /// with a SHA-256 image-bytes LRU cache (for non-dflash `--mmproj` runs).
    pub struct Qwen4ExpVisionEngine {
        runner: Mutex<Qwen4ExpRunner>,
        vision: Mutex<Qwen4VisionPipeline>,
        prefix_kv: Mutex<VisionPrefixCache>,
        export_recycle: Mutex<Vec<Vec<f32>>>,
        import_recycle: Mutex<Vec<Vec<f32>>>,
        model_id: String,
        eos_ids: Vec<u32>,
        tokenizer: TokenizerHandle,
        chat_template: Option<ChatTemplate>,
        imported_session: std::sync::atomic::AtomicBool,
    }

    impl Qwen4ExpVisionEngine {
        pub fn new(
            runner: Qwen4ExpRunner,
            vision: VisionEncoder,
            model_id: String,
            eos_ids: Vec<u32>,
            tokenizer: TokenizerHandle,
            chat_template: Option<ChatTemplate>,
        ) -> Self {
            Self {
                runner: Mutex::new(runner),
                vision: Mutex::new(Qwen4VisionPipeline::new(vision)),
                prefix_kv: Mutex::new(VisionPrefixCache::new(VISION_KV_CACHE_CAP)),
                export_recycle: Mutex::new(Vec::new()),
                import_recycle: Mutex::new(Vec::new()),
                model_id,
                eos_ids,
                tokenizer,
                chat_template,
                imported_session: std::sync::atomic::AtomicBool::new(false),
            }
        }

        #[allow(dead_code)]
        pub fn export_session_wire_into(
            &self,
            fmt: SnapshotWireFormat,
            out: &mut Vec<u8>,
        ) -> Result<usize> {
            let runner = self.runner.lock().expect("qwen4exp runner mutex poisoned");
            if let Some(n) = runner.export_session_wire_into(fmt, out) {
                return Ok(n);
            }
            let mut pool = self
                .export_recycle
                .lock()
                .expect("qwen4exp export_recycle mutex poisoned");
            if let Some(snap) = runner.export_session_into(&mut pool) {
                let n = snap.to_wire_bytes_with_format_into(fmt, out);
                return_snapshot_buffers(snap, &mut pool);
                return Ok(n);
            }
            anyhow::bail!("session export returned None")
        }

        pub fn export_taps_preseed_wire_into(
            &self,
            fmt: SnapshotWireFormat,
            out: &mut Vec<u8>,
        ) -> Result<Option<usize>> {
            let runner = self.runner.lock().expect("qwen4exp runner mutex poisoned");
            Ok(runner.export_taps_preseed_wire_into(fmt, out))
        }

        pub fn export_session_wire_without_taps_into(
            &self,
            fmt: SnapshotWireFormat,
            out: &mut Vec<u8>,
        ) -> Result<usize> {
            let runner = self.runner.lock().expect("qwen4exp runner mutex poisoned");
            if let Some(n) = runner.export_session_wire_without_taps_into(fmt, out) {
                return Ok(n);
            }
            drop(runner);
            Self::export_session_wire_into(self, fmt, out)
        }

        #[cfg(test)]
        pub fn prefix_kv_stats(&self) -> (u64, u64, usize) {
            self.prefix_kv.lock().expect("prefix_kv mutex poisoned").stats()
        }

        #[cfg(test)]
        pub fn vision_cache_stats(&self) -> (u64, u64, usize) {
            self.vision.lock().expect("vision pipeline mutex poisoned").cache_stats()
        }
    }

    impl Engine for Qwen4ExpVisionEngine {
        fn model_cards(&self) -> Vec<ModelCard> {
            vec![ModelCard {
                id: self.model_id.clone(),
            }]
        }

        fn encode_chat(&self, turns: &[ChatTurn]) -> Result<Vec<u32>> {
            self.encode_chat_with_options(turns, &[], &ChatTemplateOptions::default())
        }

        fn encode_chat_with_tools(
            &self,
            turns: &[ChatTurn],
            tools: &[serde_json::Value],
        ) -> Result<Vec<u32>> {
            self.encode_chat_with_options(turns, tools, &ChatTemplateOptions::default())
        }

        fn encode_chat_full(
            &self,
            turns: &[ChatTurn],
            tools: &[serde_json::Value],
            think: Option<bool>,
        ) -> Result<Vec<u32>> {
            self.encode_chat_with_options(
                turns,
                tools,
                &ChatTemplateOptions {
                    enable_thinking: think,
                    ..Default::default()
                },
            )
        }

        fn encode_chat_with_options(
            &self,
            turns: &[ChatTurn],
            tools: &[serde_json::Value],
            opts: &ChatTemplateOptions,
        ) -> Result<Vec<u32>> {
            let text = self.render_chat_with_options(turns, tools, opts)?;
            self.encode_text(&text)
        }

        fn supports_tools(&self) -> bool {
            self.chat_template.is_some()
        }

        fn supports_thinking(&self) -> bool {
            self.chat_template.is_some()
        }

        fn supports_vision(&self) -> bool {
            true
        }

        fn render_chat(
            &self,
            turns: &[ChatTurn],
            tools: &[serde_json::Value],
            think: Option<bool>,
        ) -> Result<String> {
            self.render_chat_with_options(
                turns,
                tools,
                &ChatTemplateOptions {
                    enable_thinking: think,
                    ..Default::default()
                },
            )
        }

        fn render_chat_with_options(
            &self,
            turns: &[ChatTurn],
            tools: &[serde_json::Value],
            opts: &ChatTemplateOptions,
        ) -> Result<String> {
            render_chat_template(self.chat_template.as_ref(), turns, tools, opts, true)
        }

        fn encode_text(&self, text: &str) -> Result<Vec<u32>> {
            self.tokenizer.encode(text, true)
        }

        fn eos_ids(&self) -> Vec<u32> {
            self.eos_ids.clone()
        }

        fn decode_token(&self, id: u32) -> String {
            self.tokenizer.decode(&[id], false).unwrap_or_default()
        }

        fn run(&self, req: &GenRequest, emit: &mut dyn FnMut(StreamItem) -> bool) {
            let mut runner = self.runner.lock().expect("qwen4exp runner mutex poisoned");
            let n = runner.position();
            let prompt_tokens = req.prompt_ids.len();
            let exact_prompt =
                n > 0 && prompt_tokens == n && runner.tokens() == req.prompt_ids.as_slice();
            let single_engine_plus_one = n > 1
                && prompt_tokens + 1 == n
                && &runner.tokens()[..n - 1] == req.prompt_ids.as_slice();
            let can_continue =
                n > 0 && prompt_tokens > n && runner.tokens() == &req.prompt_ids[..n];
            self.imported_session
                .store(false, std::sync::atomic::Ordering::Release);
            let mut detok = StreamingDetokenizer::new(&self.tokenizer, true);
            let mut detok_fn = |id: u32| detok.push(id);
            let mut piece_fn = |id: u32| self.tokenizer.decode(&[id], true);

            // Zero-prefill exact-match / SingleEngine n == P + 1 greedy continuation.
            let is_plain_greedy = req.opts.temperature <= 0.0
                && req.bias.is_empty()
                && req.json_schema.is_none()
                && req.want_logprobs.is_none();
            if is_plain_greedy && (exact_prompt || single_engine_plus_one) {
                if let Some(anchor) = runner.pending_anchor() {
                    let lead = single_engine_plus_one.then(|| runner.tokens()[n - 1]);
                    let mut emitted = String::new();
                    let mut completion = 0usize;
                    let mut finish = FinishReason::Length;
                    let mut emit_tok = |tok: u32| -> Result<bool> {
                        if req.stop_ids.contains(&tok) {
                            finish = FinishReason::Stop;
                            return Ok(false);
                        }
                        let delta = detok_fn(tok)?;
                        completion += 1;
                        let candidate = format!("{emitted}{delta}");
                        if let Some(cut) = stop::first_stop(&candidate, &req.stop_strings) {
                            let start = emitted.len().min(cut);
                            let visible = &candidate[start..cut];
                            if !visible.is_empty()
                                && !emit(StreamItem::Token {
                                    id: tok,
                                    text: visible.to_string(),
                                    logprob: None,
                                })
                            {
                                return Ok(false);
                            }
                            finish = FinishReason::Stop;
                            return Ok(false);
                        }
                        if !emit(StreamItem::Token {
                            id: tok,
                            text: delta,
                            logprob: None,
                        }) {
                            return Ok(false);
                        }
                        emitted = candidate;
                        Ok(completion < req.max_tokens)
                    };
                    if let Some(t0) = lead {
                        match emit_tok(t0) {
                            Ok(true) => {}
                            Ok(false) => {
                                emit(StreamItem::Done {
                                    finish_reason: finish,
                                    prompt_tokens,
                                    completion_tokens: completion,
                                    spec_stats: None,
                                });
                                return;
                            }
                            Err(e) => {
                                emit(StreamItem::Error(e.to_string()));
                                return;
                            }
                        }
                    }
                    let mut cur = anchor;
                    loop {
                        match emit_tok(cur) {
                            Ok(true) => {}
                            Ok(false) => break,
                            Err(e) => {
                                emit(StreamItem::Error(e.to_string()));
                                return;
                            }
                        }
                        match runner.decode_argmax(cur) {
                            Ok(next) => cur = next,
                            Err(e) => {
                                emit(StreamItem::Error(e.to_string()));
                                return;
                            }
                        }
                    }
                    emit(StreamItem::Done {
                        finish_reason: finish,
                        prompt_tokens,
                        completion_tokens: completion,
                        spec_stats: None,
                    });
                    return;
                }
            }

            if can_continue {
                match runner.prefill_logits(&req.prompt_ids[n..]) {
                    Ok(logits) => {
                        if let Err(e) = decode_loop_with_piece(
                            &mut *runner,
                            req,
                            logits,
                            &mut detok_fn,
                            &mut piece_fn,
                            emit,
                        ) {
                            emit(StreamItem::Error(e.to_string()));
                        }
                    }
                    Err(e) => {
                        emit(StreamItem::Error(e.to_string()));
                    }
                }
                return;
            }
            if n > 0
                && let Err(e) = runner.reset()
            {
                emit(StreamItem::Error(e.to_string()));
                return;
            }
            if let Err(e) =
                run_generation_with_piece(&mut *runner, req, &mut detok_fn, &mut piece_fn, emit)
            {
                emit(StreamItem::Error(e.to_string()));
            }
        }

        fn run_vision(
            &self,
            req: &GenRequest,
            prompt: &str,
            images: &[VisionImage],
            emit: &mut dyn FnMut(StreamItem) -> bool,
        ) -> Result<()> {
            let t_total = Instant::now();
            let cfg = {
                let runner = self.runner.lock().expect("qwen4exp runner mutex poisoned");
                runner.config().clone()
            };
            if self
                .imported_session
                .load(std::sync::atomic::Ordering::Acquire)
            {
                let mut runner = self.runner.lock().expect("qwen4exp runner mutex poisoned");
                let rpos = runner.position();
                if rpos > 0
                    && let Some((prompt_ids, img_tokens)) = try_imported_vision_suffix(
                        &self.tokenizer,
                        &cfg,
                        prompt,
                        images,
                        runner.tokens(),
                    )
                {
                    self.imported_session
                        .store(false, std::sync::atomic::Ordering::Release);
                    let mut vision_req = req.clone();
                    let suffix = &prompt_ids[rpos..];
                    let n_prompt = prompt_ids.len();
                    let t_pre = Instant::now();
                    let logits = runner.prefill_logits(suffix)?;
                    let prefill_ms = t_pre.elapsed().as_secs_f64() * 1e3;
                    vision_req.prompt_ids = prompt_ids;
                    let t_dec = Instant::now();
                    let mut detok = StreamingDetokenizer::new(&self.tokenizer, true);
                    let mut detok_fn = |id: u32| detok.push(id);
                    let mut piece_fn = |id: u32| self.tokenizer.decode(&[id], true);
                    let res = decode_loop_with_piece(
                        &mut *runner,
                        &vision_req,
                        logits,
                        &mut detok_fn,
                        &mut piece_fn,
                        emit,
                    );
                    let decode_ms = t_dec.elapsed().as_secs_f64() * 1e3;
                    eprintln!(
                        "[rlx-qwen4-vision] engine=ar prompt_tok={} prefix_tok={} img_tok={} vit_ms=0.00 vit_hit=true kv_hit=true prefill_ms={:.2} decode_ms={:.2} total_ms={:.2}",
                        n_prompt,
                        rpos,
                        img_tokens,
                        prefill_ms,
                        decode_ms,
                        t_total.elapsed().as_secs_f64() * 1e3,
                    );
                    return res;
                }
            }
            self.imported_session
                .store(false, std::sync::atomic::Ordering::Release);
            let vision_cfg = {
                let vision = self.vision.lock().expect("vision pipeline mutex poisoned");
                vision.config().clone()
            };
            let (prompt_ids, planned) =
                plan_multimodal_prompt(&self.tokenizer, &cfg, &vision_cfg, prompt, images)?;
            let mut runner = self.runner.lock().expect("qwen4exp runner mutex poisoned");
            let can_cache = runner.supports_session_snapshot();
            let (from, kv_hit) = if can_cache {
                let hit = self
                    .prefix_kv
                    .lock()
                    .expect("prefix_kv mutex poisoned")
                    .find_longest(&prompt_ids, &planned);
                if let Some((hit_from, snap)) = hit
                    && runner.restore_session(&snap)
                {
                    (hit_from, true)
                } else {
                    if runner.position() > 0 {
                        runner.reset()?;
                    }
                    (0, false)
                }
            } else {
                if runner.position() > 0 {
                    runner.reset()?;
                }
                (0, false)
            };
            let t_vit = Instant::now();
            let (new_encoded, vit_hit) = {
                let mut vision = self.vision.lock().expect("vision pipeline mutex poisoned");
                encode_uncached_images(&mut vision, images, &planned, from)?
            };
            let vit_ms = t_vit.elapsed().as_secs_f64() * 1e3;
            let encoded_count = new_encoded.len();
            let skipped_cached = images.len().saturating_sub(encoded_count);
            let img_tokens: usize = planned.iter().map(|m| m.tokens).sum();
            let spans = build_shifted_image_spans(&new_encoded)?;
            let split = if can_cache && encoded_count > 0 {
                vision_prefix_split_from(&self.tokenizer, &prompt_ids, &planned, from)
            } else {
                None
            };
            let t_pre = Instant::now();
            let logits = if encoded_count == 0 {
                runner.prefill_logits(&prompt_ids[from..])?
            } else if let Some(split) = split {
                let _ = runner.prefill_multimodal_logits(&prompt_ids[from..split], &spans)?;
                if let Some(snap) = runner.export_session() {
                    let prefix_imgs = planned
                        .iter()
                        .filter(|im| im.at + im.tokens <= split)
                        .cloned()
                        .collect();
                    self.prefix_kv
                        .lock()
                        .expect("prefix_kv mutex poisoned")
                        .insert(prompt_ids[..split].to_vec(), prefix_imgs, snap);
                }
                runner.prefill_logits(&prompt_ids[split..])?
            } else {
                runner.prefill_multimodal_logits(&prompt_ids[from..], &spans)?
            };
            let prefill_ms = t_pre.elapsed().as_secs_f64() * 1e3;
            let t_dec = Instant::now();
            let n_prompt = prompt_ids.len();
            let mut vision_req = req.clone();
            vision_req.prompt_ids = prompt_ids;
            let mut detok = StreamingDetokenizer::new(&self.tokenizer, true);
            let mut detok_fn = |id: u32| detok.push(id);
            let mut piece_fn = |id: u32| self.tokenizer.decode(&[id], true);
            let res = decode_loop_with_piece(
                &mut *runner,
                &vision_req,
                logits,
                &mut detok_fn,
                &mut piece_fn,
                emit,
            );
            let decode_ms = t_dec.elapsed().as_secs_f64() * 1e3;
            eprintln!(
                "[rlx-qwen4-vision] engine=ar prompt_tok={} prefix_tok={} img_tok={} vit_ms={:.2} vit_hit={} kv_hit={} prefill_ms={:.2} decode_ms={:.2} total_ms={:.2} encoded={}/{} skipped_cached={} from={}",
                n_prompt,
                split.unwrap_or(from),
                img_tokens,
                vit_ms,
                vit_hit,
                kv_hit,
                prefill_ms,
                decode_ms,
                t_total.elapsed().as_secs_f64() * 1e3,
                encoded_count,
                images.len(),
                skipped_cached,
                from,
            );
            res
        }

        fn export_session_wire_with_format(&self, fmt: SnapshotWireFormat) -> Result<Vec<u8>> {
            let runner = self.runner.lock().expect("qwen4exp runner mutex poisoned");
            let mut pool = self
                .export_recycle
                .lock()
                .expect("qwen4exp export_recycle mutex poisoned");
            if let Some(snap) = runner.export_session_into(&mut pool) {
                let wire = snap.to_wire_bytes_with_format(fmt);
                return_snapshot_buffers(snap, &mut pool);
                return Ok(wire);
            }
            anyhow::bail!("session export returned None")
        }

        fn export_session_wire_into(
            &self,
            fmt: SnapshotWireFormat,
            out: &mut Vec<u8>,
        ) -> Result<usize> {
            Self::export_session_wire_into(self, fmt, out)
        }

        fn export_taps_preseed_wire_into(
            &self,
            fmt: SnapshotWireFormat,
            out: &mut Vec<u8>,
        ) -> Result<Option<usize>> {
            Self::export_taps_preseed_wire_into(self, fmt, out)
        }

        fn export_session_wire_without_taps_into(
            &self,
            fmt: SnapshotWireFormat,
            out: &mut Vec<u8>,
        ) -> Result<usize> {
            Self::export_session_wire_without_taps_into(self, fmt, out)
        }

        fn import_session_wire(&self, wire: &[u8]) -> Result<SessionImportInfo> {
            let mut pool = std::mem::take(
                &mut *self
                    .import_recycle
                    .lock()
                    .expect("qwen4exp import_recycle mutex poisoned"),
            );
            let snap_res = SessionSnapshot::from_wire_bytes_into(wire, &mut pool);
            if !pool.is_empty() {
                let mut guard = self
                    .import_recycle
                    .lock()
                    .expect("qwen4exp import_recycle mutex poisoned");
                merge_recycle_pool(&mut guard, pool);
            }
            let snap = snap_res?;
            let tokens_len = snap.tokens.len();
            let past_len = snap.kv.past_len;
            let mut runner = self.runner.lock().expect("qwen4exp runner mutex poisoned");
            if !runner.restore_session(&snap) {
                drop(runner);
                let mut guard = self
                    .import_recycle
                    .lock()
                    .expect("qwen4exp import_recycle mutex poisoned");
                return_snapshot_buffers(snap, &mut guard);
                anyhow::bail!("runner declined restored RLXQ4SN1 session snapshot");
            }
            drop(runner);
            self.imported_session
                .store(true, std::sync::atomic::Ordering::Release);
            {
                let mut guard = self
                    .import_recycle
                    .lock()
                    .expect("qwen4exp import_recycle mutex poisoned");
                return_snapshot_buffers(snap, &mut guard);
            }
            Ok(SessionImportInfo {
                model: self.model_id.clone(),
                tokens: tokens_len,
                past_len,
                wire_bytes: wire.len(),
            })
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use rlx_core::flow_util::WeightMapSource;
        use rlx_core::weight_map::WeightMap;
        use rlx_qwen3::SampleOpts;
        use rlx_qwen4exp::config::{PleHash, Qwen4ExpConfig};
        use rlx_qwen4exp::decode::ScanState;
        use rlx_qwen4exp::ple::DensePleTable;
        use rlx_qwen4exp::runner::RunnerOptions;
        use rlx_qwen4exp::synth;
        use rlx_runtime::Device;
        use rlx_serve::engine::{Engine, GenRequest, SingleEngine, StreamItem};
        use rlx_text::TokenizerHandle;

        fn tiny_runner(cfg: &Qwen4ExpConfig) -> Qwen4ExpRunner {
            let mut tensors = synth::synth_tensors(cfg, 19);
            tensors.remove("per_layer_token_embd.weight");
            let mut wm = WeightMap::from_tensors(tensors);
            let rows = PleHash::derive(cfg, 0).padded_rows as usize;
            let hd = cfg.ple_head_dim;
            let ple = DensePleTable {
                data: (0..rows * hd)
                    .map(|i| ((i % 83) as f32 - 41.0) * 0.003)
                    .collect(),
                rows,
                head_dim: hd,
            };
            let mut opts = RunnerOptions::new(Device::Cpu);
            opts.cap = 32;
            opts.scan = Some(ScanState::Portable);
            Qwen4ExpRunner::from_source(cfg.clone(), &mut WeightMapSource(&mut wm), opts)
                .expect("build tiny qwen4exp runner")
                .with_ple_rows(Box::new(ple))
        }

        fn dummy_tokenizer() -> TokenizerHandle {
            let raw = rlx_text::tokenizer::RawTokenizer::from_bytes(
                br#"{"version":"1.0","model":{"type":"WordLevel","vocab":{"<unk>":0},"unk_token":"<unk>"}}"#,
            )
            .expect("dummy tokenizer");
            TokenizerHandle::from_raw(raw)
        }

        fn run_req(engine: &SingleEngine, prompt_ids: Vec<u32>, max_tokens: usize) -> Vec<u32> {
            let req = GenRequest {
                prompt_ids,
                opts: SampleOpts::greedy(),
                bias: vec![],
                max_tokens,
                stop_ids: vec![],
                stop_strings: vec![],
                want_logprobs: None,
                json_schema: None,
            };
            let mut out = Vec::new();
            engine.run(&req, &mut |item| {
                if let StreamItem::Token { id, .. } = item {
                    out.push(id);
                } else if let StreamItem::Error(e) = item {
                    panic!("SingleEngine error: {e}");
                }
                true
            });
            out
        }

        #[test]
        fn qwen4exp_serve_single_engine_multiturn_park_restore_is_bit_exact() {
            let cfg = synth::tiny_config(2048);
            let serve_runner = Qwen4ExpServeRunner::new(tiny_runner(&cfg));
            assert_eq!(serve_runner.inner().position(), 0);
            let engine = SingleEngine::new(
                Box::new(serve_runner),
                dummy_tokenizer(),
                None,
                vec![],
                "qwen4exp-tiny".to_string(),
            );

            // Turn 1 of Conv A.
            let a_p1 = vec![11, 2048, 7];
            let a_g1 = run_req(&engine, a_p1.clone(), 2);
            assert_eq!(a_g1.len(), 2);

            // Displace Conv A with Conv B (parks Conv A in untiered RAM park).
            let _b_g1 = run_req(&engine, vec![50, 51, 52, 53], 2);
            assert!(engine.has_parked_conversation());
            assert_eq!(engine.park_stats().parks_saved, 1);

            // Return to Conv A Turn 2 (restores Conv A from RAM park + parks Conv B).
            let mut a_p2 = a_p1.clone();
            a_p2.extend_from_slice(&a_g1);
            a_p2.extend_from_slice(&[909, 31]);
            let a_g2 = run_req(&engine, a_p2.clone(), 2);
            assert_eq!(engine.park_stats().park_restores, 1);
            assert_eq!(engine.park_stats().parks_saved, 2);

            // Turn 3 of Conv A (same-prefix live continuation: skips park & restore!).
            let mut a_p3 = a_p2.clone();
            a_p3.extend_from_slice(&a_g2);
            a_p3.extend_from_slice(&[5, 42]);
            let a_g3 = run_req(&engine, a_p3.clone(), 2);
            assert_eq!(engine.park_stats().live_continuations, 1);
            assert_eq!(engine.park_stats().parks_saved, 2);

            // Verify every single emitted token matches an unbroken Qwen4ExpRunner.
            let mut oracle = tiny_runner(&cfg);
            let mut want = Vec::new();
            want.extend(oracle.generate_greedy(&a_p1, 2, |_| true).unwrap());
            let mut logits = oracle.prefill_logits(&[909, 31]).unwrap();
            let mut got2 = Vec::new();
            for _ in 0..2 {
                let tok = rlx_runtime::search::argmax_u32(&logits);
                got2.push(tok);
                logits = oracle.decode_logits(tok).unwrap();
            }
            want.extend_from_slice(&got2);
            let mut logits = oracle.prefill_logits(&[5, 42]).unwrap();
            let mut got3 = Vec::new();
            for _ in 0..2 {
                let tok = rlx_runtime::search::argmax_u32(&logits);
                got3.push(tok);
                logits = oracle.decode_logits(tok).unwrap();
            }
            want.extend_from_slice(&got3);

            let mut got_all = Vec::new();
            got_all.extend_from_slice(&a_g1);
            got_all.extend_from_slice(&a_g2);
            got_all.extend_from_slice(&a_g3);
            assert_eq!(got_all, want);
            engine.wait_prefault();
            let st = engine.park_stats();
            assert!(st.recycled_buf_returns > 0);
            assert!(st.recycled_buf_hits > 0);
        }

        #[test]
        fn qwen4_template_honors_thinking_off_and_reasoning_effort_off() {
            let tpl = fallback_chat_template().expect("fallback chat template");
            let turns = vec![rlx_serve::engine::ChatTurn::new("user", "hello")];

            let mut kw_off = serde_json::Map::new();
            kw_off.insert("enable_thinking".into(), serde_json::json!(false));
            let rendered_kw_off = render_chat_template(
                Some(&tpl),
                &turns,
                &[],
                &ChatTemplateOptions {
                    enable_thinking: Some(false),
                    reasoning_effort: None,
                    extra: kw_off,
                },
                true,
            )
            .unwrap();
            assert!(
                rendered_kw_off.contains("Reasoning effort is set to off."),
                "got:\n{rendered_kw_off}"
            );
            assert!(
                rendered_kw_off.ends_with("<|im_start|>assistant\n<think></think>"),
                "got:\n{rendered_kw_off}"
            );

            let rendered_effort_off = render_chat_template(
                Some(&tpl),
                &turns,
                &[],
                &ChatTemplateOptions {
                    enable_thinking: None,
                    reasoning_effort: Some("off".into()),
                    extra: serde_json::Map::new(),
                },
                true,
            )
            .unwrap();
            assert!(rendered_effort_off.contains("Reasoning effort is set to off."));
            assert!(rendered_effort_off.ends_with("<think></think>"));

            let rendered_effort_low = render_chat_template(
                Some(&tpl),
                &turns,
                &[],
                &ChatTemplateOptions {
                    enable_thinking: None,
                    reasoning_effort: Some("low".into()),
                    extra: serde_json::Map::new(),
                },
                true,
            )
            .unwrap();
            assert!(rendered_effort_low.contains("Reasoning effort is set to low."));
            assert!(rendered_effort_low.ends_with("<|im_start|>assistant\n<think>"));

            let rendered_default = render_chat_template(
                Some(&tpl),
                &turns,
                &[],
                &ChatTemplateOptions::default(),
                true,
            )
            .unwrap();
            assert!(rendered_default.contains("Reasoning effort is set to high."));
            assert!(rendered_default.ends_with("<|im_start|>assistant\n<think>"));
        }

        #[test]
        fn sha256_lru_cache_hits_and_evicts_at_cap_16() {
            let mut cache: Sha256LruCache<usize> = Sha256LruCache::new(VISION_EMBED_CACHE_CAP);
            for i in 0..16u8 {
                cache.insert([i; 32], i as usize);
            }
            assert_eq!(cache.len(), 16);
            // Touch key 0 so key 1 becomes the LRU victim.
            assert_eq!(cache.get(&[0u8; 32]), Some(0));
            cache.insert([99u8; 32], 99);
            assert_eq!(cache.len(), 16);
            assert_eq!(cache.get(&[1u8; 32]), None);
            assert_eq!(cache.get(&[0u8; 32]), Some(0));
            assert_eq!(cache.get(&[99u8; 32]), Some(99));
        }

        #[test]
        fn qwen4_vision_pipeline_reuses_sha256_embedding_and_expands_pads() {
            use rlx_qwen4exp::vit::{VisionConfig, vision_tensor_shapes};
            let vcfg = VisionConfig {
                patch_size: 4,
                n_embd: 8,
                n_head: 2,
                n_layer: 1,
                image_size: 8,
                n_ff: 16,
                n_merge: 2,
                eps: 1e-6,
                projector_type: "qwen3vl_merger".into(),
                image_mean: [0.5, 0.5, 0.5],
                image_std: [0.5, 0.5, 0.5],
                llm_hidden_size: 16,
                image_min_pixels: 8 * 8,
                image_max_pixels: 8 * 8,
                rope_theta: 10_000.0,
                deepstack_layers: Vec::new(),
            };
            let mut vweights = std::collections::HashMap::new();
            for (i, (name, shape)) in vision_tensor_shapes(&vcfg, 4).into_iter().enumerate() {
                let n: usize = shape.iter().product();
                vweights.insert(name, (synth::fill(n, 700 + i as u64), shape));
            }
            let encoder = VisionEncoder::from_tensors(vcfg, vweights, Device::Cpu);
            let mut pipeline = Qwen4VisionPipeline::new(encoder);

            let cfg = synth::tiny_config(256);
            let raw_tok = rlx_text::tokenizer::RawTokenizer::from_bytes(
                br#"{
                  "version": "1.0",
                  "added_tokens": [
                    {"id": 3, "content": "<|vision_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                    {"id": 4, "content": "<|image_pad|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                    {"id": 5, "content": "<|vision_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
                  ],
                  "model": {
                    "type": "WordLevel",
                    "vocab": {"<unk>": 0, "hello": 1, "world": 2, "<|vision_start|>": 3, "<|image_pad|>": 4, "<|vision_end|>": 5},
                    "unk_token": "<unk>"
                  }
                }"#,
            )
            .unwrap();
            let tok = TokenizerHandle::from_raw(raw_tok);
            let img = VisionImage::from_rgb(vec![42u8; 8 * 8 * 3], 8, 8).unwrap();
            let prompt = "hello<|vision_start|><|image_pad|><|vision_end|>world";

            let (ids1, enc1, starts1) = prepare_multimodal_inputs(
                &tok,
                &cfg,
                prompt,
                std::slice::from_ref(&img),
                &mut pipeline,
            )
            .unwrap();
            assert_eq!(pipeline.cache_stats(), (0, 1, 1));
            assert_eq!(enc1[0].n_tokens, 1);
            assert!(starts1.len() == 1);
            assert_eq!(ids1[starts1[0]], 4);

            let (ids2, enc2, starts2) =
                prepare_multimodal_inputs(&tok, &cfg, prompt, &[img], &mut pipeline).unwrap();
            assert_eq!(pipeline.cache_stats(), (1, 1, 1));
            assert_eq!(ids1, ids2);
            assert_eq!(starts1, starts2);
            assert_eq!(enc1[0].embeddings, enc2[0].embeddings);
        }

        #[test]
        fn qwen4_vision_engine_post_image_prefix_kv_cache_hits_and_matches_uncached() {
            use rlx_qwen4exp::vit::{VisionConfig, vision_tensor_shapes};

            let cfg = synth::tiny_config(256);
            let make_vision = |vcfg: &VisionConfig| {
                let mut vweights = std::collections::HashMap::new();
                for (i, (name, shape)) in vision_tensor_shapes(vcfg, 4).into_iter().enumerate() {
                    let n: usize = shape.iter().product();
                    vweights.insert(name, (synth::fill(n, 700 + i as u64), shape));
                }
                VisionEncoder::from_tensors(vcfg.clone(), vweights, Device::Cpu)
            };
            let vcfg = VisionConfig {
                patch_size: 4,
                n_embd: 8,
                n_head: 2,
                n_layer: 1,
                image_size: 8,
                n_ff: 16,
                n_merge: 2,
                eps: 1e-6,
                projector_type: "qwen3vl_merger".into(),
                image_mean: [0.5, 0.5, 0.5],
                image_std: [0.5, 0.5, 0.5],
                llm_hidden_size: cfg.hidden_size,
                image_min_pixels: 8 * 8,
                image_max_pixels: 8 * 8,
                rope_theta: 10_000.0,
                deepstack_layers: Vec::new(),
            };
            let make_host_runner = || {
                let mut tensors = synth::synth_tensors(&cfg, 19);
                tensors.remove("per_layer_token_embd.weight");
                let mut wm = WeightMap::from_tensors(tensors.clone());
                let mut wm_pre = WeightMap::from_tensors(tensors);
                let rows = PleHash::derive(&cfg, 0).padded_rows as usize;
                let hd = cfg.ple_head_dim;
                let ple = DensePleTable {
                    data: (0..rows * hd)
                        .map(|i| ((i % 83) as f32 - 41.0) * 0.003)
                        .collect(),
                    rows,
                    head_dim: hd,
                };
                let mut opts = RunnerOptions::new(Device::Cpu);
                opts.cap = 64;
                opts.prefill_chunk = 4;
                opts.host_embed = true;
                opts.scan = Some(ScanState::Portable);
                Qwen4ExpRunner::from_sources(
                    cfg.clone(),
                    &mut WeightMapSource(&mut wm),
                    &mut WeightMapSource(&mut wm_pre),
                    opts,
                )
                .expect("build tiny host-embed qwen4exp runner")
                .with_ple_rows(Box::new(ple))
            };
            let make_tok = || {
                let raw_tok = rlx_text::tokenizer::RawTokenizer::from_bytes(
                    br#"{
                  "version": "1.0",
                  "added_tokens": [
                    {"id": 3, "content": "<|vision_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                    {"id": 4, "content": "<|image_pad|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                    {"id": 5, "content": "<|vision_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
                  ],
                  "model": {
                    "type": "WordLevel",
                    "vocab": {"<unk>": 0, "hello": 1, "world": 2, "<|vision_start|>": 3, "<|image_pad|>": 4, "<|vision_end|>": 5, "there": 6},
                    "unk_token": "<unk>"
                  }
                }"#,
                )
                .unwrap();
                TokenizerHandle::from_raw(raw_tok)
            };
            let eng = Qwen4ExpVisionEngine::new(
                make_host_runner(),
                make_vision(&vcfg),
                "qwen4-test".into(),
                vec![],
                make_tok(),
                None,
            );
            let oracle = Qwen4ExpVisionEngine::new(
                make_host_runner(),
                make_vision(&vcfg),
                "qwen4-oracle".into(),
                vec![],
                make_tok(),
                None,
            );
            let img = VisionImage::from_rgb(vec![42u8; 8 * 8 * 3], 8, 8).unwrap();
            let run_vis = |engine: &Qwen4ExpVisionEngine, prompt: &str| -> Vec<u32> {
                let req = GenRequest {
                    prompt_ids: vec![],
                    opts: SampleOpts::greedy(),
                    bias: vec![],
                    max_tokens: 4,
                    stop_ids: vec![],
                    stop_strings: vec![],
                    want_logprobs: None,
                    json_schema: None,
                };
                let mut ids = Vec::new();
                engine
                    .run_vision(&req, prompt, std::slice::from_ref(&img), &mut |item| {
                        match item {
                            StreamItem::Token { id, .. } => ids.push(id),
                            StreamItem::Error(e) => panic!("vision error: {e}"),
                            _ => {}
                        }
                        true
                    })
                    .unwrap();
                ids
            };

            let p1 = "hello<|vision_start|><|image_pad|><|vision_end|>world";
            let p2 = "hello<|vision_start|><|image_pad|><|vision_end|>there";
            let _ = run_vis(&eng, p1);
            assert_eq!(eng.prefix_kv_stats(), (0, 1, 1));

            let got_cached = run_vis(&eng, p2);
            assert_eq!(eng.prefix_kv_stats(), (1, 1, 1));
            let want_uncached = run_vis(&oracle, p2);
            assert_eq!(got_cached, want_uncached);
        }

        #[test]
        fn vision_cache_v2_needs_encode_boundaries_and_mid_image_cuts() {
            let im0 = PlannedImageMeta {
                at: 2,
                tokens: 3,
                grid_w: 6,
                grid_h: 2,
                sha256: [1u8; 32],
            };
            let im1 = PlannedImageMeta {
                at: 7,
                tokens: 2,
                grid_w: 4,
                grid_h: 2,
                sha256: [2u8; 32],
            };
            assert!(needs_encode(&im0, 0));
            assert!(needs_encode(&im1, 0));
            // Mid-image cut (at + tokens = 5 > from = 4): still needs encode.
            assert!(needs_encode(&im0, 4));
            assert!(needs_encode(&im1, 4));
            // Exact boundary right after image 0: skips image 0, encodes image 1.
            assert!(!needs_encode(&im0, 5));
            assert!(needs_encode(&im1, 5));
            // Mid-image 1 cut (from = 8): skips image 0, encodes image 1.
            assert!(!needs_encode(&im0, 8));
            assert!(needs_encode(&im1, 8));
            // Past all images: skips everything.
            assert!(!needs_encode(&im0, 9));
            assert!(!needs_encode(&im1, 9));
        }

        #[test]
        fn vision_cache_v2_rejects_mismatched_image_hash_at_same_tokens() {
            let mut cache = VisionPrefixCache::new(VISION_KV_CACHE_CAP);
            let dummy_snap = SessionSnapshot::new(
                rlx_runtime::kv_cache::LayerKvCache {
                    past_len: 6,
                    layers_k: Vec::new(),
                    layers_v: Vec::new(),
                    layers_kv_base: Vec::new(),
                },
                vec![1, 3, 4, 4, 4, 5],
            );
            let im_a = PlannedImageMeta {
                at: 2,
                tokens: 3,
                grid_w: 2,
                grid_h: 2,
                sha256: [0xAA; 32],
            };
            cache.insert(vec![1, 3, 4, 4, 4, 5], vec![im_a.clone()], dummy_snap);
            let prompt = vec![1, 3, 4, 4, 4, 5, 2];

            // Matching metadata hits cleanly at boundary 6.
            assert_eq!(cache.find_longest(&prompt, &[im_a]).map(|h| h.0), Some(6));
            // Identical tokens, different image sha256 -> cache miss.
            let im_b = PlannedImageMeta {
                at: 2,
                tokens: 3,
                grid_w: 2,
                grid_h: 2,
                sha256: [0xBB; 32],
            };
            assert!(cache.find_longest(&prompt, &[im_b]).is_none());
            // Mid-image cut (prefix overlaps image tokens) -> rejected.
            let im_long = PlannedImageMeta {
                at: 2,
                tokens: 4,
                grid_w: 2,
                grid_h: 2,
                sha256: [0xAA; 32],
            };
            assert!(cache.find_longest(&prompt, &[im_long]).is_none());
        }

        #[test]
        fn vision_cache_v2_multi_image_append_skips_cached_vit_and_matches_uncached() {
            use rlx_qwen4exp::vit::{VisionConfig, vision_tensor_shapes};

            let cfg = synth::tiny_config(256);
            let make_vision = |vcfg: &VisionConfig| {
                let mut vweights = std::collections::HashMap::new();
                for (i, (name, shape)) in vision_tensor_shapes(vcfg, 4).into_iter().enumerate() {
                    let n: usize = shape.iter().product();
                    vweights.insert(name, (synth::fill(n, 700 + i as u64), shape));
                }
                VisionEncoder::from_tensors(vcfg.clone(), vweights, Device::Cpu)
            };
            let vcfg = VisionConfig {
                patch_size: 4,
                n_embd: 8,
                n_head: 2,
                n_layer: 1,
                image_size: 8,
                n_ff: 16,
                n_merge: 2,
                eps: 1e-6,
                projector_type: "qwen3vl_merger".into(),
                image_mean: [0.5, 0.5, 0.5],
                image_std: [0.5, 0.5, 0.5],
                llm_hidden_size: cfg.hidden_size,
                image_min_pixels: 8 * 8,
                image_max_pixels: 8 * 8,
                rope_theta: 10_000.0,
                deepstack_layers: Vec::new(),
            };
            let make_host_runner = || {
                let mut tensors = synth::synth_tensors(&cfg, 23);
                tensors.remove("per_layer_token_embd.weight");
                let mut wm = WeightMap::from_tensors(tensors.clone());
                let mut wm_pre = WeightMap::from_tensors(tensors);
                let rows = PleHash::derive(&cfg, 0).padded_rows as usize;
                let hd = cfg.ple_head_dim;
                let ple = DensePleTable {
                    data: (0..rows * hd)
                        .map(|i| ((i % 83) as f32 - 41.0) * 0.003)
                        .collect(),
                    rows,
                    head_dim: hd,
                };
                let mut opts = RunnerOptions::new(Device::Cpu);
                opts.cap = 64;
                opts.prefill_chunk = 4;
                opts.host_embed = true;
                opts.scan = Some(ScanState::Portable);
                Qwen4ExpRunner::from_sources(
                    cfg.clone(),
                    &mut WeightMapSource(&mut wm),
                    &mut WeightMapSource(&mut wm_pre),
                    opts,
                )
                .expect("build tiny host-embed qwen4exp runner")
                .with_ple_rows(Box::new(ple))
            };
            let make_tok = || {
                let raw_tok = rlx_text::tokenizer::RawTokenizer::from_bytes(
                    br#"{
                  "version": "1.0",
                  "added_tokens": [
                    {"id": 3, "content": "<|vision_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                    {"id": 4, "content": "<|image_pad|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                    {"id": 5, "content": "<|vision_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
                  ],
                  "model": {
                    "type": "WordLevel",
                    "vocab": {"<unk>": 0, "hello": 1, "world": 2, "<|vision_start|>": 3, "<|image_pad|>": 4, "<|vision_end|>": 5, "there": 6, "bye": 7},
                    "unk_token": "<unk>"
                  }
                }"#,
                )
                .unwrap();
                TokenizerHandle::from_raw(raw_tok)
            };

            let eng = Qwen4ExpVisionEngine::new(
                make_host_runner(),
                make_vision(&vcfg),
                "qwen4-test".into(),
                vec![],
                make_tok(),
                None,
            );
            let oracle = Qwen4ExpVisionEngine::new(
                make_host_runner(),
                make_vision(&vcfg),
                "qwen4-oracle".into(),
                vec![],
                make_tok(),
                None,
            );
            let img1 = VisionImage::from_rgb(vec![42u8; 8 * 8 * 3], 8, 8).unwrap();
            let img2 = VisionImage::from_rgb(vec![117u8; 8 * 8 * 3], 8, 8).unwrap();
            let run_vis = |engine: &Qwen4ExpVisionEngine, prompt: &str, imgs: &[VisionImage]| -> Vec<u32> {
                let req = GenRequest {
                    prompt_ids: vec![],
                    opts: SampleOpts::greedy(),
                    bias: vec![],
                    max_tokens: 4,
                    stop_ids: vec![],
                    stop_strings: vec![],
                    want_logprobs: None,
                    json_schema: None,
                };
                let mut ids = Vec::new();
                engine
                    .run_vision(&req, prompt, imgs, &mut |item| {
                        match item {
                            StreamItem::Token { id, .. } => ids.push(id),
                            StreamItem::Error(e) => panic!("vision error: {e}"),
                            _ => {}
                        }
                        true
                    })
                    .unwrap();
                ids
            };

            let p1 = "hello<|vision_start|><|image_pad|><|vision_end|>world";
            let p2 = "hello<|vision_start|><|image_pad|><|vision_end|>world<|vision_start|><|image_pad|><|vision_end|>there";
            let p3 = "hello<|vision_start|><|image_pad|><|vision_end|>world<|vision_start|><|image_pad|><|vision_end|>bye";

            let _ = run_vis(&eng, p1, std::slice::from_ref(&img1));
            assert_eq!(eng.vision_cache_stats(), (0, 1, 1));
            assert_eq!(eng.prefix_kv_stats(), (0, 1, 1));

            // Turn 2 appends img2 after cached img1 prefix: hits prefix KV (split1)
            // and skips encoding img1 completely, encoding only img2.
            let got2 = run_vis(&eng, p2, &[img1.clone(), img2.clone()]);
            assert_eq!(eng.vision_cache_stats(), (0, 2, 2));
            assert_eq!(eng.prefix_kv_stats(), (1, 1, 2));
            let want2 = run_vis(&oracle, p2, &[img1.clone(), img2.clone()]);
            assert_eq!(got2, want2);

            // Turn 3 reuses longer cached prefix (split2) covering both img1 and img2:
            // skips ALL ViT work cleanly and matches uncached oracle.
            let got3 = run_vis(&eng, p3, &[img1.clone(), img2.clone()]);
            assert_eq!(eng.vision_cache_stats(), (0, 2, 2));
            assert_eq!(eng.prefix_kv_stats(), (2, 1, 2));
            let want3 = run_vis(&oracle, p3, &[img1, img2]);
            assert_eq!(got3, want3);
        }

        #[test]
        fn dflash_text_prefix_kv_matches_longest_and_rejects_short_or_mismatched() {
            let mut cache = VisionPrefixCache::new(VISION_KV_CACHE_CAP);
            let make_snap = |tokens: Vec<u32>| {
                SessionSnapshot::new(
                    rlx_runtime::kv_cache::LayerKvCache {
                        past_len: tokens.len(),
                        layers_k: Vec::new(),
                        layers_v: Vec::new(),
                        layers_kv_base: Vec::new(),
                    },
                    tokens,
                )
            };
            let p_short = vec![10, 20, 30];
            let p_long = vec![10, 20, 30, 40, 50];
            cache.insert(p_short.clone(), Vec::new(), make_snap(p_short.clone()));
            cache.insert(p_long.clone(), Vec::new(), make_snap(p_long.clone()));

            // Exact equality (no suffix tokens remaining) must miss.
            assert!(cache.find_longest(&p_long, &[]).is_some()); // matches p_short (len 3 < 5)
            assert_eq!(cache.find_longest(&p_short, &[]).map(|h| h.0), None);

            // Diverging suffix on longer prefix hits p_long at 5.
            let steady = vec![10, 20, 30, 40, 50, 99, 100];
            let (from, snap) = cache.find_longest(&steady, &[]).expect("hit p_long");
            assert_eq!(from, 5);
            assert_eq!(snap.tokens, p_long);

            // Prefix mismatch must miss cleanly.
            let mismatch = vec![10, 20, 99, 40, 50, 60];
            assert!(cache.find_longest(&mismatch, &[]).is_none());
        }
    }
}
