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
    use anyhow::Result;
    use rlx_qwen4exp::runner::Qwen4ExpRunner;
    use rlx_qwen4exp::{QWEN4_BOS_TOKEN_ID, QWEN4_IM_END_TOKEN_ID};
    use rlx_runtime::LmRunner;
    use rlx_text::ChatTemplate;

    const QWEN4_FALLBACK_TEMPLATE: &str = concat!(
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n",
        "{%- for m in messages %}",
        "<|im_start|>{{ 'system' if m.role == 'developer' else m.role }}\n{{ m.content }}<|im_end|>\n",
        "{%- endfor %}",
        "{%- if add_generation_prompt %}<|im_start|>assistant\n<think>{%- endif %}",
    );

    pub fn fallback_chat_template() -> Option<ChatTemplate> {
        ChatTemplate::from_source(QWEN4_FALLBACK_TEMPLATE).ok()
    }

    pub fn default_eos_ids(runner: &Qwen4ExpRunner) -> Vec<u32> {
        let mut ids = vec![QWEN4_IM_END_TOKEN_ID, QWEN4_BOS_TOKEN_ID];
        let ple_eos = runner.config().ple_eos_token_id;
        if ple_eos != 0 && !ids.contains(&ple_eos) {
            ids.push(ple_eos);
        }
        ids
    }

    /// Wraps [`Qwen4ExpRunner`] so each new request resets the session state
    /// before prefill (unless `--single-sequence` was selected, in which case
    /// `reset()` fails explicitly on the second request rather than corrupting
    /// `consumed` positions).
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
}
