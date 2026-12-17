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
    use rlx_runtime::lm::SessionSnapshot;
    use rlx_serve::engine::{
        ChatTemplateOptions, ChatTurn, Engine, FinishReason, GenRequest, ModelCard,
        SessionImportInfo, Sha256LruCache, SpecDecodeStats, SpecMetricsSnapshot, StreamItem,
        VisionImage, decode_loop_with_piece, render_chat_template, run_generation_with_piece,
        sha256_vision_prefix,
    };
    use rlx_serve::stop;
    use rlx_text::{ChatTemplate, StreamingDetokenizer, TokenizerHandle};
    use std::path::PathBuf;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{Instant, SystemTime, UNIX_EPOCH};

    pub const VISION_EMBED_CACHE_CAP: usize = 16;
    pub const VISION_KV_CACHE_CAP: usize = 4;

    /// Token boundary right after `<|vision_end|>` (or last image span), when
    /// at least one trailing suffix token remains to produce logits.
    pub fn vision_prefix_split(
        tokenizer: &TokenizerHandle,
        prompt_ids: &[u32],
        spans: &[ImageSpan<'_>],
    ) -> Option<usize> {
        let last_end = spans.iter().map(|s| s.start + s.n_tokens()).max()?;
        let vision_end_id = tokenizer.raw().token_to_id("<|vision_end|>");
        let split = if vision_end_id.is_some_and(|id| prompt_ids.get(last_end) == Some(&id)) {
            last_end + 1
        } else {
            last_end
        };
        (split > 0 && split < prompt_ids.len()).then_some(split)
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

    pub fn build_image_spans<'a>(
        encoded: &'a [VisionEncodeOutput],
        span_starts: &[usize],
    ) -> Result<Vec<ImageSpan<'a>>> {
        span_starts
            .iter()
            .zip(encoded.iter())
            .map(|(&start, enc)| ImageSpan::from_encode(start, enc))
            .collect()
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

    /// Serves [`Qwen4DflashRunner`] over [`rlx_serve::Engine`] with streaming
    /// DFlash2 speculative decoding and `RLXQ4SN1` session export/import.
    pub struct Qwen4DflashEngine {
        runner: Mutex<Qwen4DflashRunner>,
        vision: Option<Mutex<Qwen4VisionPipeline>>,
        prefix_kv: Mutex<Sha256LruCache<SessionSnapshot>>,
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
                prefix_kv: Mutex::new(Sha256LruCache::new(VISION_KV_CACHE_CAP)),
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
            let t_vit = Instant::now();
            let (vit_hits_before, (prompt_ids, encoded, span_starts), vit_hits_after) = {
                let mut vision = vision_mtx.lock().expect("vision pipeline mutex poisoned");
                let h0 = vision.cache_stats().0;
                let res =
                    prepare_multimodal_inputs(&self.tokenizer, &cfg, prompt, images, &mut vision)?;
                let h1 = vision.cache_stats().0;
                (h0, res, h1)
            };
            let vit_ms = t_vit.elapsed().as_secs_f64() * 1e3;
            let vit_hit = vit_hits_after > vit_hits_before;
            let img_tokens: usize = encoded.iter().map(|e| e.n_tokens).sum();
            let spans = build_image_spans(&encoded, &span_starts)?;
            let split = vision_prefix_split(&self.tokenizer, &prompt_ids, &spans);
            let mut runner = self.runner.lock().expect("dflash runner mutex poisoned");
            let n_prompt = prompt_ids.len();
            let mut kv_hit = false;
            let mut out_stats: Option<Qwen4DflashStats> = None;
            self.drive_dflash_stream(req, n_prompt, emit, |cb, schema| {
                let (toks, stats) = if let Some(split) = split {
                    let prefix = &prompt_ids[..split];
                    let suffix = &prompt_ids[split..];
                    let key = sha256_vision_prefix(prefix, images);
                    let cached = self
                        .prefix_kv
                        .lock()
                        .expect("dflash prefix_kv mutex poisoned")
                        .get(&key)
                        .filter(|s| s.tokens.as_slice() == prefix);
                    if let Some(snap) = cached
                        && runner.restore_session(&snap)
                    {
                        kv_hit = true;
                        runner.generate_greedy_continue_constrained(
                            suffix,
                            req.max_tokens,
                            schema,
                            cb,
                        )?
                    } else {
                        if runner.position() > 0 {
                            runner.reset()?;
                        }
                        runner.prefill_multimodal_only(prefix, &spans)?;
                        if let Some(snap) = runner.export_session() {
                            self.prefix_kv
                                .lock()
                                .expect("dflash prefix_kv mutex poisoned")
                                .insert(key, snap);
                        }
                        runner.generate_greedy_continue_constrained(
                            suffix,
                            req.max_tokens,
                            schema,
                            cb,
                        )?
                    }
                } else {
                    if runner.position() > 0 {
                        runner.reset()?;
                    }
                    runner.generate_greedy_multimodal_constrained(
                        &prompt_ids,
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
                    "[rlx-qwen4-vision] engine=dflash prompt_tok={} prefix_tok={} img_tok={} vit_ms={:.2} vit_hit={} kv_hit={} prefill_ms={:.2} draft_ms={:.2} verify_ms={:.2} al={:.2} total_ms={:.2}",
                    n_prompt,
                    split.unwrap_or(0),
                    img_tokens,
                    vit_ms,
                    vit_hit,
                    kv_hit,
                    st.prefill_ms,
                    st.draft_ms,
                    st.verify_ms,
                    st.al,
                    t_total.elapsed().as_secs_f64() * 1e3,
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
            let can_continue = n > 0
                && self
                    .imported_session
                    .load(std::sync::atomic::Ordering::Acquire)
                && req.prompt_ids.len() > n
                && runner.tokens() == &req.prompt_ids[..n];
            self.imported_session
                .store(false, std::sync::atomic::Ordering::Release);
            let prompt_tokens = req.prompt_ids.len();
            if can_continue {
                let suffix = &req.prompt_ids[n..];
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

        fn export_session_wire(&self) -> Result<Vec<u8>> {
            let runner = self.runner.lock().expect("dflash runner mutex poisoned");
            if let Some(snap) = runner.export_session() {
                return Ok(snap.to_wire_bytes());
            }
            anyhow::bail!(
                "session export: no active or parked session snapshot available to export"
            )
        }

        fn import_session_wire(&self, wire: &[u8]) -> Result<SessionImportInfo> {
            let snap = SessionSnapshot::from_wire_bytes(wire)?;
            let tokens_len = snap.tokens.len();
            let past_len = snap.kv.past_len;
            let mut runner = self.runner.lock().expect("dflash runner mutex poisoned");
            if !runner.restore_session(&snap) {
                anyhow::bail!("runner declined restored RLXQ4SN1 session snapshot");
            }
            self.imported_session
                .store(true, std::sync::atomic::Ordering::Release);
            Ok(SessionImportInfo {
                model: self.model_id.clone(),
                tokens: tokens_len,
                past_len,
                wire_bytes: wire.len(),
            })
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
        prefix_kv: Mutex<Sha256LruCache<SessionSnapshot>>,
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
                prefix_kv: Mutex::new(Sha256LruCache::new(VISION_KV_CACHE_CAP)),
                model_id,
                eos_ids,
                tokenizer,
                chat_template,
                imported_session: std::sync::atomic::AtomicBool::new(false),
            }
        }

        #[cfg(test)]
        pub fn prefix_kv_stats(&self) -> (u64, u64, usize) {
            let g = self.prefix_kv.lock().expect("prefix_kv mutex poisoned");
            (g.hits(), g.misses(), g.len())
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
            let can_continue = n > 0
                && self
                    .imported_session
                    .load(std::sync::atomic::Ordering::Acquire)
                && req.prompt_ids.len() > n
                && runner.tokens() == &req.prompt_ids[..n];
            self.imported_session
                .store(false, std::sync::atomic::Ordering::Release);
            let mut detok = StreamingDetokenizer::new(&self.tokenizer, true);
            let mut detok_fn = |id: u32| detok.push(id);
            let mut piece_fn = |id: u32| self.tokenizer.decode(&[id], true);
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
            let t_vit = Instant::now();
            let (vit_hits_before, (prompt_ids, encoded, span_starts), vit_hits_after) = {
                let mut vision = self.vision.lock().expect("vision pipeline mutex poisoned");
                let h0 = vision.cache_stats().0;
                let res =
                    prepare_multimodal_inputs(&self.tokenizer, &cfg, prompt, images, &mut vision)?;
                let h1 = vision.cache_stats().0;
                (h0, res, h1)
            };
            let vit_ms = t_vit.elapsed().as_secs_f64() * 1e3;
            let vit_hit = vit_hits_after > vit_hits_before;
            let img_tokens: usize = encoded.iter().map(|e| e.n_tokens).sum();
            let spans = build_image_spans(&encoded, &span_starts)?;
            let split = vision_prefix_split(&self.tokenizer, &prompt_ids, &spans);
            let mut runner = self.runner.lock().expect("qwen4exp runner mutex poisoned");
            let t_pre = Instant::now();
            let mut kv_hit = false;
            let logits = if let Some(split) = split && runner.supports_session_snapshot() {
                let prefix = &prompt_ids[..split];
                let suffix = &prompt_ids[split..];
                let key = sha256_vision_prefix(prefix, images);
                let cached = self
                    .prefix_kv
                    .lock()
                    .expect("prefix_kv mutex poisoned")
                    .get(&key)
                    .filter(|s| s.tokens.as_slice() == prefix);
                if let Some(snap) = cached
                    && runner.restore_session(&snap)
                {
                    kv_hit = true;
                    runner.prefill_logits(suffix)?
                } else {
                    if runner.position() > 0 {
                        runner.reset()?;
                    }
                    let _ = runner.prefill_multimodal_logits(prefix, &spans)?;
                    if let Some(snap) = runner.export_session() {
                        self.prefix_kv
                            .lock()
                            .expect("prefix_kv mutex poisoned")
                            .insert(key, snap);
                    }
                    runner.prefill_logits(suffix)?
                }
            } else {
                if runner.position() > 0 {
                    runner.reset()?;
                }
                runner.prefill_multimodal_logits(&prompt_ids, &spans)?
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
                "[rlx-qwen4-vision] engine=ar prompt_tok={} prefix_tok={} img_tok={} vit_ms={:.2} vit_hit={} kv_hit={} prefill_ms={:.2} decode_ms={:.2} total_ms={:.2}",
                n_prompt,
                split.unwrap_or(0),
                img_tokens,
                vit_ms,
                vit_hit,
                kv_hit,
                prefill_ms,
                decode_ms,
                t_total.elapsed().as_secs_f64() * 1e3,
            );
            res
        }

        fn export_session_wire(&self) -> Result<Vec<u8>> {
            let runner = self.runner.lock().expect("qwen4exp runner mutex poisoned");
            if let Some(snap) = runner.export_session() {
                return Ok(snap.to_wire_bytes());
            }
            anyhow::bail!("session export returned None")
        }

        fn import_session_wire(&self, wire: &[u8]) -> Result<SessionImportInfo> {
            let snap = SessionSnapshot::from_wire_bytes(wire)?;
            let tokens_len = snap.tokens.len();
            let past_len = snap.kv.past_len;
            let mut runner = self.runner.lock().expect("qwen4exp runner mutex poisoned");
            if !runner.restore_session(&snap) {
                anyhow::bail!("runner declined restored RLXQ4SN1 session snapshot");
            }
            self.imported_session
                .store(true, std::sync::atomic::Ordering::Release);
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
    }
}
