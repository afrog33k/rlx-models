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
    use rlx_qwen4exp::config::Qwen4ExpConfig;
    use rlx_qwen4exp::dflash::Qwen4DflashRunner;
    use rlx_qwen4exp::runner::Qwen4ExpRunner;
    use rlx_qwen4exp::{QWEN4_BOS_TOKEN_ID, QWEN4_IM_END_TOKEN_ID};
    use rlx_runtime::LmRunner;
    use rlx_runtime::lm::SessionSnapshot;
    use rlx_serve::engine::{
        ChatTurn, Engine, FinishReason, GenRequest, ModelCard, SessionImportInfo, SpecDecodeStats,
        SpecMetricsSnapshot, StreamItem,
    };
    use rlx_serve::stop;
    use rlx_text::{ChatTemplate, StreamingDetokenizer, TokenizerHandle};
    use std::path::PathBuf;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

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
        model_id: String,
        eos_ids: Vec<u32>,
        tokenizer: TokenizerHandle,
        chat_template: Option<ChatTemplate>,
        metrics: Mutex<SpecMetricsSnapshot>,
        tap_export_dir: Option<PathBuf>,
        tap_seq: AtomicU64,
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
                model_id,
                eos_ids,
                tokenizer,
                chat_template,
                metrics: Mutex::new(metrics),
                tap_export_dir: None,
                tap_seq: AtomicU64::new(0),
            }
        }

        pub fn with_tap_export_dir(mut self, dir: Option<PathBuf>) -> Self {
            self.tap_export_dir = dir;
            self
        }
    }

    impl Engine for Qwen4DflashEngine {
        fn model_cards(&self) -> Vec<ModelCard> {
            vec![ModelCard {
                id: self.model_id.clone(),
            }]
        }

        fn encode_chat(&self, turns: &[ChatTurn]) -> Result<Vec<u32>> {
            let text = match &self.chat_template {
                Some(t) => {
                    let msgs: Vec<rlx_text::ChatMessage> = turns
                        .iter()
                        .map(|m| rlx_text::ChatMessage {
                            role: m.role.clone(),
                            content: m.content.clone(),
                        })
                        .collect();
                    t.render(&msgs, true)?
                }
                None => turns
                    .iter()
                    .map(|m| format!("{}: {}\n", m.role, m.content))
                    .collect::<String>(),
            };
            self.encode_text(&text)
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
            if runner.position() > 0
                && let Err(e) = runner.reset()
            {
                emit(StreamItem::Error(e.to_string()));
                return;
            }
            let prompt_tokens = req.prompt_ids.len();
            let mut detok = StreamingDetokenizer::new(&self.tokenizer, true);
            let mut emitted = String::new();
            let mut completion = 0usize;
            let mut finish = FinishReason::Length;
            let mut client_disconnected = false;
            let mut err_msg: Option<String> = None;

            let capture_taps = self.tap_export_dir.is_some();
            let res = runner.generate_greedy_with_taps(
                &req.prompt_ids,
                req.max_tokens,
                capture_taps,
                |tok| {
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
    }
}
