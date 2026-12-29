// RLX models — OpenAI-compatible server.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
//
// SPDX-License-Identifier: GPL-3.0-only

//! The generation engine: the host-driven decode loop and the seam the HTTP
//! routes talk to.
//!
//! Everything here is **host-side** — it consumes the raw `Vec<f32>` logits
//! that `LmRunner::{prefill_logits,decode_logits}` return, so it runs
//! identically on any `Device` (CPU / Metal / MLX). Sampling, `logit_bias`,
//! log-probs, EOS, and multi-token stop strings are all decided here.

use crate::stop;
use anyhow::Result;
use rlx_core::lm_host_driven::HostDriven;
use rlx_core::prompt_cache::{PromptCache, lower_current_thread_priority};
use rlx_qwen3::SampleOpts;
use rlx_qwen3::sampling::{apply_logit_bias, sample_token_with_history, softmax_logits};
use rlx_runtime::lm::{
    LmRunner, SessionExtraState, SessionSnapshot, SnapshotWireFormat, WirePayloadSource,
};
use rlx_text::{ChatTemplate, StreamingDetokenizer, TokenizerHandle};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, mpsc};

/// A single generation request, already tokenized and mapped to rlx types.
#[derive(Debug, Clone)]
pub struct GenRequest {
    pub prompt_ids: Vec<u32>,
    pub opts: SampleOpts,
    pub bias: Vec<(u32, f32)>,
    pub max_tokens: usize,
    pub stop_ids: Vec<u32>,
    pub stop_strings: Vec<String>,
    /// `Some(k)` ⇒ include the chosen token's log-prob and the top-`k`
    /// alternatives.
    pub want_logprobs: Option<usize>,
    /// Optional JSON / JSON-Schema decoding constraint (`response_format`).
    pub json_schema: Option<rlx_runtime::model::json_schema::JsonSchema>,
}

/// Template kwargs forwarded to Jinja chat templates (`enable_thinking`,
/// `reasoning_effort`, and arbitrary `chat_template_kwargs` entries).
#[derive(Debug, Clone, Default)]
pub struct ChatTemplateOptions {
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<String>,
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// Fixed-capacity LRU cache keyed by SHA-256 digests (`[u8; 32]`), used to
/// skip redundant ViT encodes when the same screenshot is sent across turns.
#[derive(Debug)]
pub struct Sha256LruCache<V> {
    cap: usize,
    order: VecDeque<[u8; 32]>,
    map: HashMap<[u8; 32], V>,
    hits: u64,
    misses: u64,
}

impl<V: Clone> Sha256LruCache<V> {
    pub fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(1),
            order: VecDeque::new(),
            map: HashMap::new(),
            hits: 0,
            misses: 0,
        }
    }

    pub fn get(&mut self, key: &[u8; 32]) -> Option<V> {
        if let Some(val) = self.map.get(key).cloned() {
            self.hits += 1;
            if let Some(pos) = self.order.iter().position(|k| k == key) {
                self.order.remove(pos);
                self.order.push_back(*key);
            }
            Some(val)
        } else {
            self.misses += 1;
            None
        }
    }

    pub fn insert(&mut self, key: [u8; 32], value: V) {
        if self.map.contains_key(&key) {
            if let Some(pos) = self.order.iter().position(|k| k == &key) {
                self.order.remove(pos);
            }
            self.order.push_back(key);
            self.map.insert(key, value);
            return;
        }
        if self.map.len() >= self.cap
            && let Some(evict) = self.order.pop_front()
        {
            self.map.remove(&evict);
        }
        self.order.push_back(key);
        self.map.insert(key, value);
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    pub fn hits(&self) -> u64 {
        self.hits
    }

    pub fn misses(&self) -> u64 {
        self.misses
    }
}

/// Compute a collision-free SHA-256 cache key over a tokenized prompt prefix and
/// the SHA-256 digests of its attached images.
pub fn sha256_vision_prefix(prefix_ids: &[u32], images: &[VisionImage]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update((prefix_ids.len() as u64).to_le_bytes());
    for &id in prefix_ids {
        h.update(id.to_le_bytes());
    }
    h.update((images.len() as u64).to_le_bytes());
    for img in images {
        h.update(img.sha256);
    }
    h.finalize().into()
}

/// Render chat turns through an optional Jinja [`ChatTemplate`] with tool
/// definitions, `enable_thinking`, `reasoning_effort`, and extra kwargs.
pub fn render_chat_template(
    template: Option<&ChatTemplate>,
    turns: &[ChatTurn],
    tools: &[serde_json::Value],
    opts: &ChatTemplateOptions,
    default_thinking_none: bool,
) -> Result<String> {
    let Some(t) = template else {
        return Ok(turns
            .iter()
            .map(|m| format!("{}: {}\n", m.role, m.content))
            .collect());
    };
    let msgs: Vec<serde_json::Value> = turns
        .iter()
        .map(|m| {
            let mut obj = serde_json::Map::new();
            obj.insert("role".to_string(), serde_json::json!(m.role));
            obj.insert("content".to_string(), serde_json::json!(m.content));
            if let Some(name) = &m.tool_name {
                obj.insert("name".to_string(), serde_json::json!(name));
            }
            if !m.tool_calls.is_empty() {
                let calls: Vec<serde_json::Value> = m
                    .tool_calls
                    .iter()
                    .map(|tc| {
                        serde_json::json!({
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": tc.arguments,
                            }
                        })
                    })
                    .collect();
                obj.insert("tool_calls".to_string(), serde_json::Value::Array(calls));
            }
            serde_json::Value::Object(obj)
        })
        .collect();
    let mut extra = opts.extra.clone();
    if let Some(ref eff) = opts.reasoning_effort
        && !extra.contains_key("reasoning_effort")
    {
        extra.insert(
            "reasoning_effort".to_string(),
            serde_json::Value::String(eff.clone()),
        );
    }
    if let Some(think) = opts.enable_thinking {
        extra.insert("enable_thinking".to_string(), serde_json::Value::Bool(think));
    } else if !extra.contains_key("enable_thinking")
        && (default_thinking_none || extra.contains_key("reasoning_effort"))
    {
        // Leaving `enable_thinking` as `none` avoids Jinja conflicts with
        // explicit `reasoning_effort` values (`low`/`high`/`xhigh`/`off`).
        extra.insert("enable_thinking".to_string(), serde_json::Value::Null);
    }
    let fallback_enable_thinking = opts
        .enable_thinking
        .or_else(|| {
            extra
                .get("enable_thinking")
                .and_then(serde_json::Value::as_bool)
        })
        .unwrap_or_else(|| match opts.reasoning_effort.as_deref() {
            Some("off") => false,
            Some(_) => true,
            None => default_thinking_none,
        });
    let render_opts = rlx_text::ChatRenderOptions {
        add_generation_prompt: true,
        tools: tools.to_vec(),
        enable_thinking: fallback_enable_thinking,
        extra: extra.into_iter().collect(),
    };
    t.render_json_with_options(&msgs, render_opts)
}

/// Why generation ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
}

impl FinishReason {
    pub fn as_str(self) -> &'static str {
        match self {
            FinishReason::Stop => "stop",
            FinishReason::Length => "length",
        }
    }
}

/// Log-prob detail for one generated token.
#[derive(Debug, Clone)]
pub struct TokenLogprob {
    pub token: u32,
    pub logprob: f32,
    /// `(token_id, logprob)` for the top-k alternatives.
    pub top: Vec<(u32, f32)>,
}

/// Speculative decoding acceptance statistics for a single request.
#[derive(Debug, Clone, Default, Serialize)]
pub struct SpecDecodeStats {
    pub accepted_tokens: usize,
    pub verify_steps: usize,
    pub acceptance_length: f64,
    pub drafted_tokens: usize,
    pub acceptance_rate: f64,
}

/// Cumulative and last-request speculative decoding metrics for `/metrics`.
#[derive(Debug, Clone, Default)]
pub struct SpecMetricsSnapshot {
    pub model: String,
    pub requests_total: u64,
    pub accepted_tokens_total: u64,
    pub verify_steps_total: u64,
    pub drafted_tokens_total: u64,
    pub last_accepted_tokens: u64,
    pub last_verify_steps: u64,
    pub last_acceptance_length: f64,
    pub draft_ms_total: f64,
    pub verify_ms_total: f64,
    pub commit_ms_total: f64,
    pub inject_ms_total: f64,
    pub bucket_switches_total: u64,
    pub bucket_switch_ms_total: f64,
    pub slim_rounds_total: u64,
    pub base_rounds_total: u64,
}

/// One item in the generation stream.
#[derive(Debug, Clone)]
pub enum StreamItem {
    Token {
        id: u32,
        text: String,
        logprob: Option<TokenLogprob>,
    },
    Done {
        finish_reason: FinishReason,
        prompt_tokens: usize,
        completion_tokens: usize,
        spec_stats: Option<SpecDecodeStats>,
    },
    Error(String),
}

/// A chat message (role + content) before templating.
#[derive(Debug, Clone)]
pub struct ChatTurn {
    pub role: String,
    pub content: String,
    /// Tool calls this turn made, when `role` is `assistant`.
    ///
    /// A tool-use conversation is multi-turn: the model calls, the caller runs the
    /// tool, and the result comes back as a `tool` turn. For that to read as a
    /// continuation the model's own call has to still be in the transcript —
    /// without it the model is handed a result for a call it has no record of
    /// making, and typically calls the same tool again. Tool-capable chat
    /// templates render these into the assistant turn.
    ///
    /// `arguments` stays a JSON value: templates `tojson` it themselves, so
    /// pre-stringifying would double-encode.
    pub tool_calls: Vec<ChatToolCall>,
    /// Which tool produced this turn's content, when `role` is `tool`.
    pub tool_name: Option<String>,
}

/// A tool call attached to an assistant turn.
#[derive(Debug, Clone)]
pub struct ChatToolCall {
    pub name: String,
    pub arguments: serde_json::Value,
}

impl ChatTurn {
    /// A turn with no tool structure.
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            tool_calls: Vec::new(),
            tool_name: None,
        }
    }
}

/// `/v1/models` entry.
#[derive(Debug, Clone)]
pub struct ModelCard {
    pub id: String,
}

/// Chosen-token log-prob + top-k alternatives from a logits row.
pub fn top_logprobs(logits: &[f32], chosen: u32, k: usize) -> TokenLogprob {
    let probs = softmax_logits(logits);
    let lp = |p: f32| if p > 0.0 { p.ln() } else { f32::NEG_INFINITY };
    let chosen_lp = lp(probs.get(chosen as usize).copied().unwrap_or(0.0));
    let mut idx: Vec<usize> = (0..probs.len()).collect();
    idx.sort_unstable_by(|&a, &b| {
        probs[b]
            .partial_cmp(&probs[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let top = idx
        .iter()
        .take(k)
        .map(|&i| (i as u32, lp(probs[i])))
        .collect();
    TokenLogprob {
        token: chosen,
        logprob: chosen_lp,
        top,
    }
}

/// The host-driven decode loop. Prefills, then samples one token at a time —
/// applying `logit_bias`, computing log-probs, detokenizing, and checking
/// EOS / stop strings — pushing [`StreamItem`]s to `emit`. `emit` returns
/// `false` to abort early (e.g. the client disconnected).
/// Make `runner` drivable by [`run_generation`] whatever its family has
/// implemented.
///
/// [`run_generation`] needs the host-driven pair — `prefill_logits` then
/// `decode_logits` — because sampling, logit bias, log-probs and stop handling
/// all live above the model. The trait's default for that pair is *unsupported*
/// and most families in this workspace have not overridden it, so serving them
/// fails on the first request rather than running slowly.
///
/// This wraps such a runner in [`HostDriven`], which answers each step by
/// re-running `predict_logits` over the whole context. The result is correct
/// and **quadratic**: prefer a family that implements the pair natively, which
/// this detects and passes through untouched on the first prefill.
pub fn host_drivable(runner: Box<dyn LmRunner>) -> Box<dyn LmRunner> {
    Box::new(HostDriven::new(runner))
}

pub fn run_generation(
    runner: &mut dyn LmRunner,
    req: &GenRequest,
    detok: &mut dyn FnMut(u32) -> Result<String>,
    emit: &mut dyn FnMut(StreamItem) -> bool,
) -> Result<()> {
    let logits = runner.prefill_logits(&req.prompt_ids)?;
    decode_loop(runner, req, logits, detok, emit)
}

/// Variant of [`run_generation`] taking a stateless single-token `piece`
/// decoder for `json_schema` candidate probing so schema filtering never
/// mutates a stateful [`StreamingDetokenizer`].
pub fn run_generation_with_piece(
    runner: &mut dyn LmRunner,
    req: &GenRequest,
    detok: &mut dyn FnMut(u32) -> Result<String>,
    piece: &mut dyn FnMut(u32) -> Result<String>,
    emit: &mut dyn FnMut(StreamItem) -> bool,
) -> Result<()> {
    let logits = runner.prefill_logits(&req.prompt_ids)?;
    decode_loop_with_piece(runner, req, logits, detok, piece, emit)
}

/// The decode half of [`run_generation`]: sample from a pre-computed prefill
/// `logits`, then loop. Split out so the engine can prefill with prompt-cache
/// reuse and snapshot the prompt KV before decoding.
pub fn decode_loop(
    runner: &mut dyn LmRunner,
    req: &GenRequest,
    logits: Vec<f32>,
    detok: &mut dyn FnMut(u32) -> Result<String>,
    emit: &mut dyn FnMut(StreamItem) -> bool,
) -> Result<()> {
    decode_loop_tracking(runner, req, logits, detok, None, emit, None)
}

/// Variant of [`decode_loop`] taking a stateless single-token `piece`
/// decoder for `json_schema` candidate probing so schema filtering never
/// mutates a stateful [`StreamingDetokenizer`].
pub fn decode_loop_with_piece(
    runner: &mut dyn LmRunner,
    req: &GenRequest,
    logits: Vec<f32>,
    detok: &mut dyn FnMut(u32) -> Result<String>,
    piece: &mut dyn FnMut(u32) -> Result<String>,
    emit: &mut dyn FnMut(StreamItem) -> bool,
) -> Result<()> {
    decode_loop_tracking(runner, req, logits, detok, Some(piece), emit, None)
}

fn constrain_logits_to_schema(
    logits: &mut [f32],
    prefix: &rlx_runtime::model::json_schema::SchemaPrefix,
    stop_ids: &[u32],
    detok: &mut dyn FnMut(u32) -> Result<String>,
) -> Result<()> {
    let complete = prefix.complete();
    let mut order: Vec<usize> = (0..logits.len())
        .filter(|&i| logits[i].is_finite())
        .collect();
    order.sort_unstable_by(|&a, &b| {
        logits[b]
            .partial_cmp(&logits[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut allowed = vec![false; logits.len()];
    let mut any_allowed = false;
    // Check top-128 first; fall back to the full vocabulary only if none fit.
    for (rank, &idx) in order.iter().enumerate() {
        if rank == 128 && any_allowed {
            break;
        }
        let id = idx as u32;
        if stop_ids.contains(&id) {
            if complete {
                allowed[idx] = true;
                any_allowed = true;
            }
            continue;
        }
        if let Ok(piece) = detok(id)
            && !piece.is_empty()
        {
            let mut probe = prefix.clone();
            if probe.feed_str(&piece) {
                allowed[idx] = true;
                any_allowed = true;
            }
        }
    }
    if any_allowed {
        for (i, val) in logits.iter_mut().enumerate() {
            if !allowed[i] {
                *val = f32::NEG_INFINITY;
            }
        }
    }
    Ok(())
}

fn decode_loop_tracking(
    runner: &mut dyn LmRunner,
    req: &GenRequest,
    mut logits: Vec<f32>,
    detok: &mut dyn FnMut(u32) -> Result<String>,
    mut piece: Option<&mut dyn FnMut(u32) -> Result<String>>,
    emit: &mut dyn FnMut(StreamItem) -> bool,
    mut live_tokens: Option<&mut Vec<u32>>,
) -> Result<()> {
    let prompt_tokens = req.prompt_ids.len();
    let mut history = req.prompt_ids.clone();
    let mut emitted = String::new();
    let mut completion = 0usize;
    let mut finish = FinishReason::Length;
    let mut json_prefix = req.json_schema.as_ref().map(|s| s.prefix());

    for step in 0..req.max_tokens {
        apply_logit_bias(&mut logits, &req.bias);
        if let Some(ref prefix) = json_prefix {
            let probe_detok: &mut dyn FnMut(u32) -> Result<String> = match piece.as_deref_mut() {
                Some(p) => p,
                None => detok,
            };
            constrain_logits_to_schema(&mut logits, prefix, &req.stop_ids, probe_detok)?;
        }
        let tok = sample_token_with_history(&logits, &req.opts, &history, step as u64);

        // EOS id ends generation without emitting any text for the token.
        if req.stop_ids.contains(&tok) {
            finish = FinishReason::Stop;
            break;
        }

        let logprob = req.want_logprobs.map(|k| top_logprobs(&logits, tok, k));
        let delta = detok(tok)?;
        if let Some(ref mut prefix) = json_prefix {
            let _ = prefix.feed_str(&delta);
        }
        completion += 1;

        // Stop strings are matched on decoded text and may span tokens.
        let candidate = format!("{emitted}{delta}");
        if let Some(cut) = stop::first_stop(&candidate, &req.stop_strings) {
            let start = emitted.len().min(cut);
            let visible = &candidate[start..cut];
            if !visible.is_empty()
                && !emit(StreamItem::Token {
                    id: tok,
                    text: visible.to_string(),
                    logprob,
                })
            {
                return Ok(());
            }
            finish = FinishReason::Stop;
            break;
        }

        if !emit(StreamItem::Token {
            id: tok,
            text: delta,
            logprob,
        }) {
            return Ok(()); // client disconnected
        }
        emitted = candidate;
        if runner.supports_decode() || step + 1 < req.max_tokens {
            history.push(tok);
            logits = runner.decode_logits(tok)?;
            if let Some(live) = live_tokens.as_deref_mut() {
                live.push(tok);
            }
        }
    }

    emit(StreamItem::Done {
        finish_reason: finish,
        prompt_tokens,
        completion_tokens: completion,
        spec_stats: None,
    });
    Ok(())
}

/// One image, decoded and ready for a vision tower.
///
/// 8-bit RGB, row-major, three bytes per pixel — the shape every vision
/// preprocessor in this workspace takes. Decoding happens at the edge, so the
/// engine never has to know PNG from JPEG.
#[derive(Debug, Clone)]
pub struct VisionImage {
    pub rgb: Vec<u8>,
    pub width: usize,
    pub height: usize,
    pub sha256: [u8; 32],
}

impl VisionImage {
    /// Decode PNG/JPEG/etc. encoded image bytes, computing SHA-256 over the
    /// raw compressed bytes for zero-decode cache hits.
    pub fn from_encoded_bytes(bytes: &[u8]) -> Result<Self> {
        let sha256: [u8; 32] = Sha256::digest(bytes).into();
        let img = image::load_from_memory(bytes)
            .map_err(|e| anyhow::anyhow!("decoding image: {e}"))?;
        let rgb = img.to_rgb8();
        Ok(Self {
            width: rgb.width() as usize,
            height: rgb.height() as usize,
            rgb: rgb.into_raw(),
            sha256,
        })
    }

    /// Construct from raw RGB8 pixels, computing SHA-256 over dimensions + pixels.
    pub fn from_rgb(rgb: Vec<u8>, width: usize, height: usize) -> Result<Self> {
        let mut h = Sha256::new();
        h.update((width as u64).to_le_bytes());
        h.update((height as u64).to_le_bytes());
        h.update(&rgb);
        let img = Self {
            rgb,
            width,
            height,
            sha256: h.finalize().into(),
        };
        if !img.is_consistent() {
            anyhow::bail!(
                "inconsistent vision image buffer: {} bytes for {}x{}x3",
                img.rgb.len(),
                img.width,
                img.height
            );
        }
        Ok(img)
    }

    /// Whether the buffer is the size the dimensions claim.
    ///
    /// Checked rather than trusted: a short buffer reaching a vision tower is
    /// an out-of-bounds read deep inside a kernel, where the error says
    /// nothing about the image that caused it.
    pub fn is_consistent(&self) -> bool {
        self.width > 0 && self.height > 0 && self.rgb.len() == self.width * self.height * 3
    }
}

/// The server-facing seam. Hides how many runners / sessions back the model.
pub trait Engine: Send + Sync {
    fn model_cards(&self) -> Vec<ModelCard>;
    /// Encode chat messages (via the model's chat template) to token ids.
    fn encode_chat(&self, turns: &[ChatTurn]) -> Result<Vec<u32>>;
    /// As [`Self::encode_chat`], but also describing callable tools to the model.
    ///
    /// `tools` are OpenAI-style function specs. Tool-capable chat templates have
    /// a `tools` branch that renders them into a system block; without it the
    /// model is never told the tools exist, answers in prose, and the caller
    /// cannot tell "unsupported" from "the model chose not to call anything".
    ///
    /// Defaults to ignoring them, which is correct for an engine whose template
    /// has no tools branch — pair the override with [`Self::supports_tools`] so a
    /// caller can be told rather than guess.
    fn encode_chat_with_tools(
        &self,
        turns: &[ChatTurn],
        tools: &[serde_json::Value],
    ) -> Result<Vec<u32>> {
        let _ = tools;
        self.encode_chat(turns)
    }
    /// As [`Self::encode_chat_with_tools`], but also saying whether the model
    /// should reason before answering.
    ///
    /// A reasoning model's template gates its thought channel on
    /// `enable_thinking`. Left alone it renders whatever the template defaults
    /// to, which is what every caller got before this existed.
    fn encode_chat_full(
        &self,
        turns: &[ChatTurn],
        tools: &[serde_json::Value],
        think: Option<bool>,
    ) -> Result<Vec<u32>> {
        let _ = think;
        self.encode_chat_with_tools(turns, tools)
    }

    /// Full template rendering & tokenization accepting `chat_template_kwargs`
    /// and `reasoning_effort`.
    fn encode_chat_with_options(
        &self,
        turns: &[ChatTurn],
        tools: &[serde_json::Value],
        opts: &ChatTemplateOptions,
    ) -> Result<Vec<u32>> {
        self.encode_chat_full(turns, tools, opts.enable_thinking)
    }

    /// Full template text rendering accepting `chat_template_kwargs` and
    /// `reasoning_effort` (for multimodal placeholder expansion before tokenizing).
    fn render_chat_with_options(
        &self,
        turns: &[ChatTurn],
        tools: &[serde_json::Value],
        opts: &ChatTemplateOptions,
    ) -> Result<String> {
        self.render_chat(turns, tools, opts.enable_thinking)
    }

    /// Whether this engine's chat template can be told about tools.
    fn supports_tools(&self) -> bool {
        false
    }

    /// Whether this engine's chat template has a thought channel to gate.
    fn supports_thinking(&self) -> bool {
        false
    }

    /// Whether this engine has a vision tower and can be given images.
    fn supports_vision(&self) -> bool {
        false
    }

    /// Render chat turns to the prompt *text* a multimodal entry point takes.
    ///
    /// The text path exists because a vision model does not take token ids: the
    /// image's embeddings are spliced into the sequence where its placeholder
    /// sits, so the splice has to happen before tokenizing is finished. An
    /// engine with no vision tower never needs this.
    fn render_chat(
        &self,
        turns: &[ChatTurn],
        tools: &[serde_json::Value],
        think: Option<bool>,
    ) -> Result<String> {
        let _ = (turns, tools, think);
        anyhow::bail!("this engine renders prompts to token ids, not to text")
    }

    /// Run a request whose prompt carries images.
    ///
    /// Refusing by default is deliberate. The alternative — dropping the images
    /// and running the text — answers as though the picture had been looked at,
    /// which is the worst way to be wrong about an image.
    fn run_vision(
        &self,
        req: &GenRequest,
        prompt: &str,
        images: &[VisionImage],
        emit: &mut dyn FnMut(StreamItem) -> bool,
    ) -> Result<()> {
        let _ = (req, prompt, images, emit);
        anyhow::bail!("this model has no vision tower, so it cannot be shown an image")
    }
    /// Encode a raw completion prompt to token ids.
    fn encode_text(&self, text: &str) -> Result<Vec<u32>>;

    /// Encode text that *continues* an already-templated prompt.
    ///
    /// Distinct from `encode_text` because that one starts a sequence and adds
    /// whatever special tokens the tokenizer prepends; appending those again in
    /// the middle of a rendered chat prompt would put a second start marker
    /// inside the assistant's turn. The default is `encode_text`, which is
    /// right for the many tokenizers that add nothing.
    fn encode_continuation(&self, text: &str) -> Result<Vec<u32>> {
        self.encode_text(text)
    }
    /// EOS token ids that terminate generation.
    fn eos_ids(&self) -> Vec<u32>;
    /// Decode a single token id to its text (for logprob alternatives).
    fn decode_token(&self, id: u32) -> String;
    /// Run one request to completion, pushing items to `emit`. Blocking.
    fn run(&self, req: &GenRequest, emit: &mut dyn FnMut(StreamItem) -> bool);
    /// Export the active or parked session snapshot in raw `RLXQ4SN1` binary format (`F32`).
    fn export_session_wire(&self) -> Result<Vec<u8>> {
        self.export_session_wire_with_format(SnapshotWireFormat::F32)
    }
    /// Export the active or parked session snapshot in `RLXQ4SN1` binary format using `fmt`.
    fn export_session_wire_with_format(&self, fmt: SnapshotWireFormat) -> Result<Vec<u8>> {
        if fmt == SnapshotWireFormat::F32 {
            anyhow::bail!("session export is unsupported by this engine")
        }
        anyhow::bail!("compressed session export ({fmt:?}) is unsupported by this engine")
    }
    /// Export the active or parked session snapshot into a caller-owned reusable buffer `out`,
    /// returning the serialized byte length in `&out[..n]`.
    fn export_session_wire_into(&self, fmt: SnapshotWireFormat, out: &mut Vec<u8>) -> Result<usize> {
        let wire = self.export_session_wire_with_format(fmt)?;
        let n = wire.len();
        if out.len() < n {
            out.resize(n, 0);
        }
        out[..n].copy_from_slice(&wire);
        Ok(n)
    }
    /// Zero-copy serialize ONLY captured `dflash.taps` pre-seed metadata into `out`
    /// for two-stage pipelined RDMA overlap. Returns `Ok(None)` when unsupported.
    fn export_taps_preseed_wire_into(
        &self,
        _fmt: SnapshotWireFormat,
        _out: &mut Vec<u8>,
    ) -> Result<Option<usize>> {
        Ok(None)
    }
    /// Zero-copy serialize the session wire payload without duplicating `dflash.taps`.
    fn export_session_wire_without_taps_into(
        &self,
        fmt: SnapshotWireFormat,
        out: &mut Vec<u8>,
    ) -> Result<usize> {
        self.export_session_wire_into(fmt, out)
    }
    /// Import a raw `RLXQ4SN1` binary session snapshot into this engine's runner.
    fn import_session_wire(&self, _wire: &[u8]) -> Result<SessionImportInfo> {
        anyhow::bail!("session import is unsupported by this engine")
    }
    /// Import a pipelined two-stage session (`taps_wire` followed by `recv_main`),
    /// overlapping drafter tap seeding with the main RDMA transfer.
    /// Returns `(info, import_after_xfer_ms)`.
    fn import_session_wire_pipelined(
        &self,
        taps_wire: &[u8],
        recv_main: &mut dyn WirePayloadSource,
    ) -> Result<(SessionImportInfo, f64)> {
        let _ = taps_wire;
        let (main_wire, _xfer_ms) = recv_main
            .recv_payload()
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let t_imp = std::time::Instant::now();
        let info = self.import_session_wire(main_wire)?;
        Ok((info, t_imp.elapsed().as_secs_f64() * 1e3))
    }
    /// Speculative decoding telemetry snapshot for `/metrics`, if supported.
    fn spec_metrics(&self) -> Option<SpecMetricsSnapshot> {
        None
    }
}

/// Summary returned by [`Engine::import_session_wire`] and `/v1/internal/session/import`.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
pub struct SessionImportInfo {
    pub model: String,
    pub tokens: usize,
    pub past_len: usize,
    pub wire_bytes: usize,
}

/// Telemetry for [`SingleEngine`] session parking, redundant-capture skip,
/// and recycled/pre-faulted park buffers (Basalt `#1730`, `#1750`, `#1751`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ParkStats {
    /// Same-prefix continuations served directly on the live runner without
    /// parking or restoring (`#1730`).
    pub live_continuations: u64,
    /// Displaced conversations parked into RAM (untiered park or prompt cache).
    pub parks_saved: u64,
    /// Prefix/parked restores applied before suffix prefill.
    pub park_restores: u64,
    /// Host snapshot captures skipped because RAM already held an exact
    /// matching checkpoint for that prefix (`#1750`).
    pub redundant_captures_skipped: u64,
    /// Recycled `Vec<f32>` buffers popped from the park pool on export (`#1751`).
    pub recycled_buf_hits: u64,
    /// Buffers returned into the park pool on eviction/replacement (`#1751`).
    pub recycled_buf_returns: u64,
    /// Buffers allocated and page-touched on the low-priority pre-fault worker (`#1751`).
    pub prefault_buffers: u64,
    /// 4 KiB pages touched by the background pre-fault worker (`#1751`).
    pub prefault_pages: u64,
}

const DEFAULT_PARK_POOL_BYTES: usize = 256 << 20;
const OS_PAGE_BYTES: usize = 4096;

enum PrefaultMsg {
    Allocate(Vec<usize>),
    Sync(mpsc::SyncSender<()>),
}

struct PoolInner {
    free_bufs: Vec<Vec<f32>>,
    pooled_cap_bytes: usize,
    max_pool_bytes: usize,
    recycled_hits: u64,
    recycled_returns: u64,
    prefault_buffers: u64,
    prefault_pages: u64,
    spare_scheduled: bool,
}

impl PoolInner {
    fn push_returned(&mut self, mut bufs: Vec<Vec<f32>>, count_return: bool) {
        for mut b in bufs.drain(..) {
            let cap_bytes = b.capacity() * std::mem::size_of::<f32>();
            if cap_bytes == 0 {
                continue;
            }
            if self.pooled_cap_bytes + cap_bytes > self.max_pool_bytes {
                continue;
            }
            b.clear();
            self.pooled_cap_bytes += cap_bytes;
            self.free_bufs.push(b);
            if count_return {
                self.recycled_returns += 1;
            }
        }
    }
}

/// Recycled host park-buffer pool with a low-priority background pre-fault
/// worker (`#1751`).
struct ParkBufferPool {
    inner: Arc<Mutex<PoolInner>>,
    worker_tx: Mutex<Option<mpsc::Sender<PrefaultMsg>>>,
    worker_handle: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl ParkBufferPool {
    fn new(max_pool_bytes: usize) -> Self {
        Self {
            inner: Arc::new(Mutex::new(PoolInner {
                free_bufs: Vec::new(),
                pooled_cap_bytes: 0,
                max_pool_bytes,
                recycled_hits: 0,
                recycled_returns: 0,
                prefault_buffers: 0,
                prefault_pages: 0,
                spare_scheduled: false,
            })),
            worker_tx: Mutex::new(None),
            worker_handle: Mutex::new(None),
        }
    }

    fn ensure_worker(&self) -> Option<mpsc::Sender<PrefaultMsg>> {
        let mut tx_guard = self.worker_tx.lock().expect("prefault tx poisoned");
        if let Some(ref tx) = *tx_guard {
            return Some(tx.clone());
        }
        let (tx, rx) = mpsc::channel::<PrefaultMsg>();
        let inner = Arc::clone(&self.inner);
        let handle = std::thread::Builder::new()
            .name("rlx-park-prefault".to_string())
            .spawn(move || {
                lower_current_thread_priority();
                while let Ok(msg) = rx.recv() {
                    match msg {
                        PrefaultMsg::Allocate(sizes) => {
                            let mut built = Vec::with_capacity(sizes.len());
                            let mut pages_touched = 0u64;
                            for elems in sizes {
                                if elems == 0 {
                                    continue;
                                }
                                let mut buf = Vec::with_capacity(elems);
                                // Touch every OS page cleanly in safe Rust so
                                // subsequent export writes incur zero page faults.
                                buf.resize(elems, 0.0f32);
                                pages_touched += (elems * std::mem::size_of::<f32>())
                                    .div_ceil(OS_PAGE_BYTES)
                                    as u64;
                                buf.clear();
                                built.push(buf);
                            }
                            let n_bufs = built.len() as u64;
                            let mut g = inner.lock().expect("pool inner poisoned");
                            g.push_returned(built, false);
                            g.prefault_buffers += n_bufs;
                            g.prefault_pages += pages_touched;
                        }
                        PrefaultMsg::Sync(done) => {
                            let _ = done.send(());
                        }
                    }
                }
            })
            .ok()?;
        *tx_guard = Some(tx.clone());
        *self.worker_handle.lock().expect("worker handle poisoned") = Some(handle);
        Some(tx)
    }

    fn schedule_prefault(&self, elem_counts: Vec<usize>) {
        if elem_counts.is_empty() {
            return;
        }
        if let Some(tx) = self.ensure_worker() {
            let _ = tx.send(PrefaultMsg::Allocate(elem_counts));
        }
    }

    fn wait_prefault(&self) {
        let tx = {
            let guard = self.worker_tx.lock().expect("prefault tx poisoned");
            guard.clone()
        };
        if let Some(tx) = tx {
            let (done_tx, done_rx) = mpsc::sync_channel(0);
            if tx.send(PrefaultMsg::Sync(done_tx)).is_ok() {
                let _ = done_rx.recv();
            }
        }
    }

    fn take_all(&self) -> (Vec<Vec<f32>>, usize) {
        let mut g = self.inner.lock().expect("pool inner poisoned");
        let drained = std::mem::take(&mut g.free_bufs);
        g.pooled_cap_bytes = 0;
        let n = drained.len();
        (drained, n)
    }

    fn return_after_export(&self, bufs: Vec<Vec<f32>>, initial_len: usize) {
        let mut g = self.inner.lock().expect("pool inner poisoned");
        let consumed = initial_len.saturating_sub(bufs.len());
        g.recycled_hits += consumed as u64;
        g.push_returned(bufs, false);
    }

    fn recycle_snapshot(&self, snap: SessionSnapshot) {
        let mut returned = Vec::new();
        snap.recycle_buffers_into(&mut returned);
        if !returned.is_empty() {
            let mut g = self.inner.lock().expect("pool inner poisoned");
            g.push_returned(returned, true);
        }
    }

    fn maybe_schedule_spare(&self, snap: &SessionSnapshot) {
        let mut sizes = Vec::new();
        let mut should_schedule = false;
        {
            let mut g = self.inner.lock().expect("pool inner poisoned");
            if !g.spare_scheduled && g.free_bufs.is_empty() {
                let need_bytes = snap.byte_len();
                if need_bytes > 0 && need_bytes <= g.max_pool_bytes / 2 {
                    g.spare_scheduled = true;
                    should_schedule = true;
                }
            }
        }
        if !should_schedule {
            return;
        }
        for k in &snap.kv.layers_k {
            if !k.is_empty() {
                sizes.push(k.len());
            }
        }
        for v in &snap.kv.layers_v {
            if !v.is_empty() {
                sizes.push(v.len());
            }
        }
        if let Some(ref ex) = snap.extra {
            for (_, t) in &ex.tensors {
                if !t.is_empty() {
                    sizes.push(t.len());
                }
            }
        }
        self.schedule_prefault(sizes);
    }

    fn len(&self) -> usize {
        self.inner
            .lock()
            .expect("pool inner poisoned")
            .free_bufs
            .len()
    }
}

impl Drop for ParkBufferPool {
    fn drop(&mut self) {
        if let Ok(mut tx) = self.worker_tx.lock() {
            *tx = None;
        }
        if let Ok(mut h) = self.worker_handle.lock()
            && let Some(handle) = h.take()
        {
            let _ = handle.join();
        }
    }
}

#[derive(Default)]
struct SessionParkState {
    live_tokens: Vec<u32>,
    /// Untiered single-conversation RAM park (`#1730`): holds at least one
    /// displaced conversation image even when `PromptCache` is not sized.
    untiered_park: Option<SessionSnapshot>,
    stats: ParkStats,
}

/// Phase-0 engine: a single runner behind a `Mutex` (requests serialize).
/// Weight-sharing pools / continuous batching slot in behind this same trait
/// without changing the routes.
pub struct SingleEngine {
    runner: Mutex<Box<dyn LmRunner>>,
    tokenizer: TokenizerHandle,
    chat_template: Option<ChatTemplate>,
    eos_ids: Vec<u32>,
    model_id: String,
    /// Optional prompt-prefix KV cache (longest-prefix reuse). `None` ⇒ untiered
    /// single-conversation RAM park (`#1730`) is still active.
    cache: Option<Mutex<PromptCache>>,
    park: Mutex<SessionParkState>,
    pool: ParkBufferPool,
    default_thinking_none: bool,
}

impl SingleEngine {
    pub fn new(
        runner: Box<dyn LmRunner>,
        tokenizer: TokenizerHandle,
        chat_template: Option<ChatTemplate>,
        eos_ids: Vec<u32>,
        model_id: String,
    ) -> Self {
        Self {
            runner: Mutex::new(runner),
            tokenizer,
            chat_template,
            eos_ids,
            model_id,
            cache: None,
            park: Mutex::new(SessionParkState::default()),
            pool: ParkBufferPool::new(DEFAULT_PARK_POOL_BYTES),
            default_thinking_none: false,
        }
    }

    /// When true, omits `enable_thinking=false` default so templates like Qwen4
    /// retain their native default unless overridden via `chat_template_kwargs`
    /// or `reasoning_effort`.
    pub fn with_default_thinking_none(mut self, yes: bool) -> Self {
        self.default_thinking_none = yes;
        self
    }

    /// Enable the prompt-prefix KV cache, bounded to `cap_bytes` of KV data.
    pub fn with_prompt_cache(mut self, cap_bytes: usize) -> Self {
        if cap_bytes > 0 {
            self.cache = Some(Mutex::new(PromptCache::new(cap_bytes)));
            let pool_cap = cap_bytes.max(DEFAULT_PARK_POOL_BYTES);
            self.pool = ParkBufferPool::new(pool_cap);
        }
        self
    }

    /// Snapshot of Basalt `#1730` / `#1750` / `#1751` parking and buffer-pool counters.
    pub fn park_stats(&self) -> ParkStats {
        let mut s = self.park.lock().expect("park mutex poisoned").stats;
        let p = self.pool.inner.lock().expect("pool inner poisoned");
        s.recycled_buf_hits = p.recycled_hits;
        s.recycled_buf_returns = p.recycled_returns;
        s.prefault_buffers = p.prefault_buffers;
        s.prefault_pages = p.prefault_pages;
        s
    }

    /// Returns `true` when at least one displaced conversation image is parked in RAM.
    pub fn has_parked_conversation(&self) -> bool {
        if self
            .park
            .lock()
            .expect("park mutex poisoned")
            .untiered_park
            .is_some()
        {
            return true;
        }
        self.cache
            .as_ref()
            .is_some_and(|c| !c.lock().expect("cache mutex poisoned").is_empty())
    }

    /// Number of recycled/pre-faulted `Vec<f32>` buffers currently staged in the pool.
    pub fn park_buffer_pool_len(&self) -> usize {
        self.pool.len()
    }

    /// Asynchronously pre-fault park buffers of the requested element lengths on
    /// the low-priority background thread (`#1751`).
    pub fn prefault_park_buffers(&self, elem_counts: &[usize]) {
        self.pool.schedule_prefault(elem_counts.to_vec());
    }

    /// Block until queued background pre-fault tasks have completed.
    pub fn wait_prefault(&self) {
        self.pool.wait_prefault();
    }

    fn export_using_pool(&self, runner: &dyn LmRunner) -> Option<SessionSnapshot> {
        let (mut bufs, avail) = self.pool.take_all();
        let snap = runner.export_session_into(&mut bufs);
        self.pool.return_after_export(bufs, avail);
        if let Some(ref s) = snap {
            self.pool.maybe_schedule_spare(s);
        }
        snap
    }
}

fn best_untiered_match<'a>(
    untiered: Option<&'a SessionSnapshot>,
    query: &[u32],
) -> Option<(usize, &'a SessionSnapshot)> {
    let snap = untiered?;
    let n = snap.tokens.len();
    if n == 0 || n > query.len() {
        return None;
    }
    if n == query.len()
        && !snap
            .extra
            .as_ref()
            .is_some_and(|ex| ex.last_logits.is_some())
    {
        return None;
    }
    if query[..n] == snap.tokens[..] {
        Some((n, snap))
    } else {
        None
    }
}

impl Engine for SingleEngine {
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
        let opts = ChatTemplateOptions {
            enable_thinking: think,
            ..Default::default()
        };
        self.encode_chat_with_options(turns, tools, &opts)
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
        let opts = ChatTemplateOptions {
            enable_thinking: think,
            ..Default::default()
        };
        self.render_chat_with_options(turns, tools, &opts)
    }

    fn render_chat_with_options(
        &self,
        turns: &[ChatTurn],
        tools: &[serde_json::Value],
        opts: &ChatTemplateOptions,
    ) -> Result<String> {
        render_chat_template(
            self.chat_template.as_ref(),
            turns,
            tools,
            opts,
            self.default_thinking_none,
        )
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
        let mut runner = self.runner.lock().expect("runner mutex poisoned");
        let live_tokens = self
            .park
            .lock()
            .expect("park mutex poisoned")
            .live_tokens
            .clone();

        // #1730: same-prefix continuation on the already-live runner skips
        // both parking and restore.
        let mut continued_live: Option<Vec<f32>> = None;
        if !live_tokens.is_empty()
            && req.prompt_ids.len() > live_tokens.len()
            && req.prompt_ids.starts_with(&live_tokens)
            && let Ok(Some(l)) = runner.continue_from_live(&req.prompt_ids, live_tokens.len())
        {
            self.park
                .lock()
                .expect("park mutex poisoned")
                .stats
                .live_continuations += 1;
            continued_live = Some(l);
        }

        let logits = if let Some(l) = continued_live {
            l
        } else {
            // Find the longest reusable prefix across the prompt cache and the
            // untiered park slot BEFORE displacing/evicting either.
            let cache_hit = self.cache.as_ref().and_then(|c| {
                c.lock()
                    .expect("cache mutex poisoned")
                    .longest_prefix_usable(&req.prompt_ids)
            });
            let untiered_hit = {
                let p = self.park.lock().expect("park mutex poisoned");
                best_untiered_match(p.untiered_park.as_ref(), &req.prompt_ids)
                    .map(|(len, snap)| (len, snap.clone()))
            };
            let reuse: Option<(usize, SessionSnapshot)> = match (cache_hit, untiered_hit) {
                (Some((cl, ce)), Some((ul, us))) => {
                    if ul > cl {
                        Some((ul, us))
                    } else {
                        Some((cl, ce.into_snapshot()))
                    }
                }
                (Some((cl, ce)), None) => Some((cl, ce.into_snapshot())),
                (None, Some((ul, us))) => Some((ul, us)),
                (None, None) => None,
            };

            // Displacing a non-empty live conversation: park it in RAM unless
            // #1750 finds an exact matching checkpoint already held in RAM.
            if !live_tokens.is_empty() {
                let already_cached = self.cache.as_ref().is_some_and(|c| {
                    c.lock()
                        .expect("cache mutex poisoned")
                        .touch_exact(&live_tokens)
                });
                let already_parked = self
                    .park
                    .lock()
                    .expect("park mutex poisoned")
                    .untiered_park
                    .as_ref()
                    .is_some_and(|p| p.tokens == live_tokens);

                if already_cached || already_parked {
                    self.park
                        .lock()
                        .expect("park mutex poisoned")
                        .stats
                        .redundant_captures_skipped += 1;
                } else {
                    if self.cache.is_none() {
                        let displaced = self
                            .park
                            .lock()
                            .expect("park mutex poisoned")
                            .untiered_park
                            .take();
                        if let Some(old_snap) = displaced {
                            self.pool.recycle_snapshot(old_snap);
                        }
                    }
                    if let Some(snap) = self.export_using_pool(runner.as_ref()) {
                        if let Some(c) = &self.cache {
                            let mut recycled = Vec::new();
                            c.lock()
                                .expect("cache mutex poisoned")
                                .insert_snapshot_recycling(snap, Some(&mut recycled));
                            if !recycled.is_empty() {
                                self.pool
                                    .inner
                                    .lock()
                                    .expect("pool inner poisoned")
                                    .push_returned(recycled, true);
                            }
                        } else {
                            let displaced = {
                                let mut p = self.park.lock().expect("park mutex poisoned");
                                p.untiered_park.replace(snap)
                            };
                            if let Some(old_snap) = displaced {
                                self.pool.recycle_snapshot(old_snap);
                            }
                        }
                        self.park
                            .lock()
                            .expect("park mutex poisoned")
                            .stats
                            .parks_saved += 1;
                    }
                }
            }

            let prefill = match reuse {
                Some((p, snap))
                    if p == req.prompt_ids.len()
                        && snap
                            .extra
                            .as_ref()
                            .is_some_and(|ex| ex.last_logits.is_some()) =>
                {
                    if runner.restore_session(&snap) {
                        self.park
                            .lock()
                            .expect("park mutex poisoned")
                            .stats
                            .park_restores += 1;
                        Ok(snap.extra.and_then(|ex| ex.last_logits).unwrap_or_default())
                    } else {
                        runner.prefill_logits(&req.prompt_ids)
                    }
                }
                Some((p, snap)) if p > 0 => {
                    self.park
                        .lock()
                        .expect("park mutex poisoned")
                        .stats
                        .park_restores += 1;
                    runner.prefill_logits_reusing(&req.prompt_ids, &snap, p)
                }
                _ => runner.prefill_logits(&req.prompt_ids),
            };
            match prefill {
                Ok(l) => l,
                Err(e) => {
                    self.park
                        .lock()
                        .expect("park mutex poisoned")
                        .live_tokens
                        .clear();
                    emit(StreamItem::Error(e.to_string()));
                    return;
                }
            }
        };

        // Snapshot the prompt-only state (with #1750 redundant-capture skip) so
        // future branches or repeats sharing this prefix can skip prefill.
        if let Some(c) = &self.cache {
            let exact_present = c
                .lock()
                .expect("cache mutex poisoned")
                .touch_exact(&req.prompt_ids);
            if exact_present {
                self.park
                    .lock()
                    .expect("park mutex poisoned")
                    .stats
                    .redundant_captures_skipped += 1;
            } else if let Some(mut snap) = self.export_using_pool(runner.as_ref()) {
                let extra = snap.extra.get_or_insert_with(SessionExtraState::default);
                extra.last_logits = Some(logits.clone());
                let mut recycled = Vec::new();
                c.lock()
                    .expect("cache mutex poisoned")
                    .insert_snapshot_recycling(snap, Some(&mut recycled));
                if !recycled.is_empty() {
                    self.pool
                        .inner
                        .lock()
                        .expect("pool inner poisoned")
                        .push_returned(recycled, true);
                }
            }
        }

        let mut detok = StreamingDetokenizer::new(&self.tokenizer, true);
        let mut detok_fn = |tok: u32| detok.push(tok);
        let mut piece_fn = |tok: u32| self.tokenizer.decode(&[tok], true);
        let mut current_tokens = req.prompt_ids.clone();
        match decode_loop_tracking(
            runner.as_mut(),
            req,
            logits,
            &mut detok_fn,
            Some(&mut piece_fn),
            emit,
            Some(&mut current_tokens),
        ) {
            Ok(()) => {
                self.park.lock().expect("park mutex poisoned").live_tokens = current_tokens;
            }
            Err(e) => {
                self.park
                    .lock()
                    .expect("park mutex poisoned")
                    .live_tokens
                    .clear();
                emit(StreamItem::Error(e.to_string()));
            }
        }
    }

    fn export_session_wire_with_format(&self, fmt: SnapshotWireFormat) -> Result<Vec<u8>> {
        let runner = self.runner.lock().expect("runner mutex poisoned");
        if let Some(snap) = self.export_using_pool(runner.as_ref()) {
            let wire = snap.to_wire_bytes_with_format(fmt);
            self.pool.recycle_snapshot(snap);
            return Ok(wire);
        }
        drop(runner);
        let park = self.park.lock().expect("park mutex poisoned");
        if let Some(ref snap) = park.untiered_park {
            return Ok(snap.to_wire_bytes_with_format(fmt));
        }
        anyhow::bail!("no active or parked session snapshot available to export")
    }

    fn export_session_wire_into(&self, fmt: SnapshotWireFormat, out: &mut Vec<u8>) -> Result<usize> {
        let runner = self.runner.lock().expect("runner mutex poisoned");
        if let Some(n) = runner.export_session_wire_into(fmt, out) {
            return Ok(n);
        }
        if let Some(snap) = self.export_using_pool(runner.as_ref()) {
            let n = snap.to_wire_bytes_with_format_into(fmt, out);
            self.pool.recycle_snapshot(snap);
            return Ok(n);
        }
        drop(runner);
        let park = self.park.lock().expect("park mutex poisoned");
        if let Some(ref snap) = park.untiered_park {
            return Ok(snap.to_wire_bytes_with_format_into(fmt, out));
        }
        anyhow::bail!("no active or parked session snapshot available to export")
    }

    fn export_taps_preseed_wire_into(
        &self,
        fmt: SnapshotWireFormat,
        out: &mut Vec<u8>,
    ) -> Result<Option<usize>> {
        let runner = self.runner.lock().expect("runner mutex poisoned");
        Ok(runner.export_taps_preseed_wire_into(fmt, out))
    }

    fn export_session_wire_without_taps_into(
        &self,
        fmt: SnapshotWireFormat,
        out: &mut Vec<u8>,
    ) -> Result<usize> {
        let runner = self.runner.lock().expect("runner mutex poisoned");
        if let Some(n) = runner.export_session_wire_without_taps_into(fmt, out) {
            return Ok(n);
        }
        drop(runner);
        self.export_session_wire_into(fmt, out)
    }

    fn import_session_wire(&self, wire: &[u8]) -> Result<SessionImportInfo> {
        let (mut bufs, initial_len) = self.pool.take_all();
        let snap_res = SessionSnapshot::from_wire_bytes_into(wire, &mut bufs);
        self.pool.return_after_export(bufs, initial_len);
        let snap = snap_res?;
        let tokens_len = snap.tokens.len();
        let past_len = snap.kv.past_len;
        let mut runner = self.runner.lock().expect("runner mutex poisoned");
        if !runner.restore_session(&snap) {
            drop(runner);
            self.pool.recycle_snapshot(snap);
            anyhow::bail!("runner declined restored RLXQ4SN1 session snapshot");
        }
        drop(runner);
        let prev = {
            let mut park = self.park.lock().expect("park mutex poisoned");
            park.live_tokens = snap.tokens.clone();
            park.untiered_park.replace(snap)
        };
        if let Some(old) = prev {
            self.pool.recycle_snapshot(old);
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

    /// A runner that emits a fixed token sequence via one-hot logits, so the
    /// host-side loop can be tested with no model or tokenizer.
    struct MockRunner {
        vocab: usize,
        seq: Vec<u32>,
        pos: usize,
    }
    impl MockRunner {
        fn onehot(&self, tok: u32) -> Vec<f32> {
            let mut v = vec![0.0f32; self.vocab];
            v[tok as usize] = 10.0;
            v
        }
    }
    impl LmRunner for MockRunner {
        fn family(&self) -> &'static str {
            "mock"
        }
        fn vocab_size(&self) -> usize {
            self.vocab
        }
        fn predict_logits(&mut self, _p: &[u32]) -> Result<Vec<f32>> {
            Ok(vec![0.0; self.vocab])
        }
        fn prefill_logits(&mut self, _p: &[u32]) -> Result<Vec<f32>> {
            self.pos = 0;
            Ok(self.onehot(self.seq[0]))
        }
        fn decode_logits(&mut self, _t: u32) -> Result<Vec<f32>> {
            self.pos += 1;
            Ok(self.onehot(self.seq[self.pos.min(self.seq.len() - 1)]))
        }
    }

    fn collect(req: GenRequest, mut runner: MockRunner) -> (Vec<u32>, String, FinishReason) {
        let mut ids = Vec::new();
        let mut text = String::new();
        let mut reason = FinishReason::Length;
        let mut detok = |tok: u32| Ok(format!("[{tok}]"));
        let mut emit = |item: StreamItem| {
            match item {
                StreamItem::Token { id, text: t, .. } => {
                    ids.push(id);
                    text.push_str(&t);
                }
                StreamItem::Done { finish_reason, .. } => reason = finish_reason,
                StreamItem::Error(e) => panic!("{e}"),
            }
            true
        };
        run_generation(&mut runner, &req, &mut detok, &mut emit).unwrap();
        (ids, text, reason)
    }

    fn req(max: usize) -> GenRequest {
        GenRequest {
            prompt_ids: vec![1, 2, 3],
            opts: SampleOpts::greedy(),
            bias: vec![],
            max_tokens: max,
            stop_ids: vec![],
            stop_strings: vec![],
            want_logprobs: None,
            json_schema: None,
        }
    }

    /// A family with only `predict_logits` cannot be served, and `host_drivable`
    /// is what makes it servable.
    ///
    /// This is the gap itself: `run_generation` needs `prefill_logits`, the
    /// trait's default for it is an error, and eight of the ten model families
    /// in this workspace have not overridden it — so the first request fails
    /// rather than running slowly.
    #[test]
    fn host_drivable_makes_a_predict_only_runner_servable() {
        struct PredictOnly {
            next: std::cell::Cell<u32>,
        }
        impl LmRunner for PredictOnly {
            fn family(&self) -> &'static str {
                "predict-only"
            }
            fn vocab_size(&self) -> usize {
                16
            }
            fn predict_logits(&mut self, prompt_ids: &[u32]) -> Result<Vec<f32>> {
                // Argmax walks forward with the context length, so losing
                // context shows up as a repeated token.
                let mut v = vec![0.0f32; 16];
                let pick = (prompt_ids.len() % 16) as u32;
                self.next.set(pick);
                v[pick as usize] = 1.0;
                Ok(v)
            }
        }

        // Unwrapped: the first call fails, and says why.
        let mut bare: Box<dyn LmRunner> = Box::new(PredictOnly {
            next: std::cell::Cell::new(0),
        });
        let err = run_generation(
            bare.as_mut(),
            &req(3),
            &mut |_| Ok(String::new()),
            &mut |_| true,
        )
        .expect_err("a predict-only family cannot be served");
        assert!(
            format!("{err:#}").contains("unsupported"),
            "expected the trait's unsupported error, got: {err:#}"
        );

        // Wrapped: the same request runs, and the ids follow the context length.
        let mut wrapped = host_drivable(Box::new(PredictOnly {
            next: std::cell::Cell::new(0),
        }));
        let mut ids = Vec::new();
        run_generation(
            wrapped.as_mut(),
            &req(3),
            &mut |_| Ok(String::new()),
            &mut |item| {
                if let StreamItem::Token { id, .. } = item {
                    ids.push(id);
                }
                true
            },
        )
        .expect("the wrapped runner serves");
        assert_eq!(
            ids,
            vec![3, 4, 5],
            "prompt is 3 long, so context grows 3,4,5"
        );
    }

    #[test]
    fn generates_until_length() {
        let runner = MockRunner {
            vocab: 16,
            seq: vec![5, 6, 7, 8],
            pos: 0,
        };
        let (ids, text, reason) = collect(req(3), runner);
        assert_eq!(ids, vec![5, 6, 7]);
        assert_eq!(text, "[5][6][7]");
        assert_eq!(reason, FinishReason::Length);
    }

    #[test]
    fn stops_on_eos_id() {
        let runner = MockRunner {
            vocab: 16,
            seq: vec![5, 6, 9, 8],
            pos: 0,
        };
        let mut r = req(10);
        r.stop_ids = vec![9];
        let (ids, _t, reason) = collect(r, runner);
        assert_eq!(ids, vec![5, 6]); // 9 is EOS, not emitted
        assert_eq!(reason, FinishReason::Stop);
    }

    #[test]
    fn stops_on_stop_string() {
        // Tokens decode to "[5][6]..." — stop at the literal "[6]".
        let runner = MockRunner {
            vocab: 16,
            seq: vec![5, 6, 7],
            pos: 0,
        };
        let mut r = req(10);
        r.stop_strings = vec!["[6]".to_string()];
        let (_ids, text, reason) = collect(r, runner);
        assert_eq!(text, "[5]"); // truncated before the stop string
        assert_eq!(reason, FinishReason::Stop);
    }

    #[test]
    fn logprobs_are_returned() {
        let runner = MockRunner {
            vocab: 16,
            seq: vec![5],
            pos: 0,
        };
        let mut r = req(1);
        r.want_logprobs = Some(3);
        let mut got = None;
        let mut detok = |tok: u32| Ok(format!("[{tok}]"));
        let mut emit = |item: StreamItem| {
            if let StreamItem::Token { logprob, .. } = item {
                got = logprob;
            }
            true
        };
        run_generation(&mut { runner }, &r, &mut detok, &mut emit).unwrap();
        let lp = got.expect("logprob present");
        assert_eq!(lp.token, 5);
        assert!(lp.logprob <= 0.0);
        assert_eq!(lp.top.len(), 3);
        assert_eq!(lp.top[0].0, 5); // argmax is the one-hot token
    }

    #[test]
    fn decode_loop_with_piece_schema_probing_does_not_mutate_streaming_detok() {
        // Vocab: 0 = "bad", 1 = "{", 2 = "}", 3 = EOS.
        // Without filtering, runner prefers token 0 ("bad") first, then 1, 2, 3.
        struct SchemaMockRunner;
        impl LmRunner for SchemaMockRunner {
            fn family(&self) -> &'static str {
                "schema-mock"
            }
            fn vocab_size(&self) -> usize {
                4
            }
            fn predict_logits(&mut self, _p: &[u32]) -> Result<Vec<f32>> {
                Ok(vec![0.0; 4])
            }
            fn prefill_logits(&mut self, _p: &[u32]) -> Result<Vec<f32>> {
                Ok(vec![10.0, 5.0, 1.0, -5.0])
            }
            fn decode_logits(&mut self, tok: u32) -> Result<Vec<f32>> {
                Ok(match tok {
                    1 => vec![10.0, 1.0, 5.0, 2.0],
                    _ => vec![10.0, 1.0, 1.0, 5.0],
                })
            }
        }
        let mut r = req(8);
        r.stop_ids = vec![3];
        r.json_schema = Some(rlx_runtime::model::json_schema::JsonSchema::any());
        let vocab = ["bad", "{", "}", "<eos>"];
        let mut detok_calls: Vec<u32> = Vec::new();
        let mut detok_state = String::new();
        let mut detok = |tok: u32| {
            detok_calls.push(tok);
            let s = vocab[tok as usize];
            detok_state.push_str(s);
            Ok(s.to_string())
        };
        let mut piece_calls = 0usize;
        let mut piece = |tok: u32| {
            piece_calls += 1;
            Ok(vocab[tok as usize].to_string())
        };
        let mut emitted_text = String::new();
        let mut runner = SchemaMockRunner;
        run_generation_with_piece(&mut runner, &r, &mut detok, &mut piece, &mut |item| {
            if let StreamItem::Token { text, .. } = item {
                emitted_text.push_str(&text);
            }
            true
        })
        .unwrap();
        assert_eq!(emitted_text, "{}");
        assert_eq!(detok_calls, vec![1, 2]);
        assert_eq!(detok_state, "{}");
        assert!(piece_calls > 2);
    }

    /// Stateful mock runner whose next-token logits depend deterministically on
    /// its full sequence of processed tokens (`tokens`), so any lost/corrupted
    /// session restore or prefix mismatch changes the emitted tokens immediately.
    struct StatefulMockRunner {
        vocab: usize,
        tokens: Vec<u32>,
        state_payload: Vec<f32>,
        exports: Arc<std::sync::atomic::AtomicUsize>,
        prefill_tokens: Arc<std::sync::atomic::AtomicUsize>,
        restores: Arc<std::sync::atomic::AtomicUsize>,
        live_continues: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl StatefulMockRunner {
        fn new(vocab: usize, state_elems: usize) -> Self {
            Self {
                vocab,
                tokens: Vec::new(),
                state_payload: vec![0.0; state_elems],
                exports: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                prefill_tokens: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                restores: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                live_continues: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            }
        }

        fn step_token(&mut self, tok: u32) {
            self.tokens.push(tok);
            let pos = self.tokens.len();
            if !self.state_payload.is_empty() {
                let idx = pos % self.state_payload.len();
                self.state_payload[idx] = (tok as f32) + (pos as f32) * 0.1;
            }
        }

        fn logits_now(&self) -> Vec<f32> {
            let mut h: u64 = 0x517c_c1b7_2722_0a95;
            for &t in &self.tokens {
                h = h
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(t as u64 + 1);
            }
            for &v in &self.state_payload {
                h ^= v.to_bits() as u64;
                h = h.rotate_left(7);
            }
            let pick = (h as usize) % (self.vocab - 1) + 1; // 1..vocab
            let mut logits = vec![0.0f32; self.vocab];
            logits[pick] = 10.0;
            logits
        }
    }

    impl LmRunner for StatefulMockRunner {
        fn family(&self) -> &'static str {
            "stateful-mock"
        }
        fn vocab_size(&self) -> usize {
            self.vocab
        }
        fn predict_logits(&mut self, prompt_ids: &[u32]) -> Result<Vec<f32>> {
            self.prefill_logits(prompt_ids)
        }
        fn prefill_logits(&mut self, prompt_ids: &[u32]) -> Result<Vec<f32>> {
            self.tokens.clear();
            self.state_payload.fill(0.0);
            for &t in prompt_ids {
                self.step_token(t);
            }
            self.prefill_tokens
                .fetch_add(prompt_ids.len(), std::sync::atomic::Ordering::Relaxed);
            Ok(self.logits_now())
        }
        fn prefill_logits_reusing(
            &mut self,
            prompt: &[u32],
            snap: &SessionSnapshot,
            reuse_len: usize,
        ) -> Result<Vec<f32>> {
            if reuse_len > 0
                && reuse_len < prompt.len()
                && reuse_len == snap.tokens.len()
                && prompt[..reuse_len] == snap.tokens[..]
                && self.restore_session(snap)
            {
                let suffix = &prompt[reuse_len..];
                for &t in suffix {
                    self.step_token(t);
                }
                self.prefill_tokens
                    .fetch_add(suffix.len(), std::sync::atomic::Ordering::Relaxed);
                return Ok(self.logits_now());
            }
            self.prefill_logits(prompt)
        }
        fn decode_logits(&mut self, token: u32) -> Result<Vec<f32>> {
            self.step_token(token);
            Ok(self.logits_now())
        }
        fn export_session(&self) -> Option<SessionSnapshot> {
            let mut empty = Vec::new();
            self.export_session_into(&mut empty)
        }
        fn export_session_into(&self, recycle: &mut Vec<Vec<f32>>) -> Option<SessionSnapshot> {
            if self.tokens.is_empty() {
                return None;
            }
            self.exports
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let take_vec = |pool: &mut Vec<Vec<f32>>, src: &[f32]| -> Vec<f32> {
                let mut v = pool
                    .iter()
                    .position(|b| b.capacity() >= src.len())
                    .map(|i| pool.swap_remove(i))
                    .unwrap_or_else(|| Vec::with_capacity(src.len()));
                v.clear();
                v.extend_from_slice(src);
                v
            };
            let k = take_vec(recycle, &self.state_payload);
            let v = take_vec(recycle, &self.state_payload);
            let extra = SessionExtraState {
                tensors: vec![("state".to_string(), take_vec(recycle, &self.state_payload))],
                u32_vecs: Vec::new(),
                scalars: vec![("len".to_string(), self.tokens.len() as u64)],
                last_logits: None,
            };
            Some(SessionSnapshot::with_extra(
                rlx_runtime::kv_cache::LayerKvCache {
                    past_len: self.tokens.len(),
                    layers_k: vec![k],
                    layers_v: vec![v],
                    layers_kv_base: vec![0],
                },
                self.tokens.clone(),
                extra,
            ))
        }
        fn restore_session(&mut self, snap: &SessionSnapshot) -> bool {
            let Some(ref ex) = snap.extra else {
                return false;
            };
            let Some((_, state)) = ex.tensors.iter().find(|(k, _)| k == "state") else {
                return false;
            };
            if state.len() != self.state_payload.len() {
                return false;
            }
            self.restores
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.tokens = snap.tokens.clone();
            self.state_payload.copy_from_slice(state);
            true
        }
        fn continue_from_live(
            &mut self,
            prompt: &[u32],
            live_len: usize,
        ) -> Result<Option<Vec<f32>>> {
            if live_len == 0
                || live_len >= prompt.len()
                || self.tokens.len() != live_len
                || prompt[..live_len] != self.tokens[..]
            {
                return Ok(None);
            }
            self.live_continues
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let suffix = &prompt[live_len..];
            for &t in suffix {
                self.step_token(t);
            }
            self.prefill_tokens
                .fetch_add(suffix.len(), std::sync::atomic::Ordering::Relaxed);
            Ok(Some(self.logits_now()))
        }
    }

    fn test_tokenizer() -> TokenizerHandle {
        let raw = rlx_text::tokenizer::RawTokenizer::from_bytes(
            br#"{"version":"1.0","model":{"type":"WordLevel","vocab":{"<unk>":0},"unk_token":"<unk>"}}"#,
        )
        .expect("dummy tokenizer");
        TokenizerHandle::from_raw(raw)
    }

    fn run_engine_req(engine: &SingleEngine, prompt_ids: Vec<u32>, max_tokens: usize) -> Vec<u32> {
        let r = GenRequest {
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
        engine.run(&r, &mut |item| {
            if let StreamItem::Token { id, .. } = item {
                out.push(id);
            } else if let StreamItem::Error(e) = item {
                panic!("engine error: {e}");
            }
            true
        });
        out
    }

    #[test]
    fn untiered_ram_park_retains_one_displaced_conv_and_skips_same_prefix_park() {
        let runner = StatefulMockRunner::new(64, 1024);
        let exports = Arc::clone(&runner.exports);
        let prefill_toks = Arc::clone(&runner.prefill_tokens);
        let restores = Arc::clone(&runner.restores);
        let live_cont = Arc::clone(&runner.live_continues);

        // No `with_prompt_cache(...)`: untiered single-conversation RAM park (#1730).
        let engine = SingleEngine::new(
            Box::new(runner),
            test_tokenizer(),
            None,
            vec![],
            "mock".to_string(),
        );

        // Turn 1 of Conv A.
        let mut conv_a_prompt1 = vec![1, 2, 3, 4];
        let a_gen1 = run_engine_req(&engine, conv_a_prompt1.clone(), 2);
        assert_eq!(a_gen1.len(), 2);
        assert!(!engine.has_parked_conversation());
        assert_eq!(exports.load(std::sync::atomic::Ordering::Relaxed), 0);

        // Turn 2 of Conv A (same-prefix continuation): skips parking & restore!
        conv_a_prompt1.extend_from_slice(&a_gen1);
        conv_a_prompt1.extend_from_slice(&[10, 11]);
        let a_gen2 = run_engine_req(&engine, conv_a_prompt1.clone(), 2);
        assert_eq!(
            exports.load(std::sync::atomic::Ordering::Relaxed),
            0,
            "same-prefix continuation must skip parking"
        );
        assert_eq!(live_cont.load(std::sync::atomic::Ordering::Relaxed), 1);
        assert_eq!(engine.park_stats().live_continuations, 1);
        assert_eq!(engine.park_stats().parks_saved, 0);

        // Displace Conv A with Conv B -> Conv A must be parked in RAM.
        let conv_b_prompt = vec![50, 51, 52];
        let _b_gen1 = run_engine_req(&engine, conv_b_prompt, 2);
        assert!(engine.has_parked_conversation());
        assert_eq!(exports.load(std::sync::atomic::Ordering::Relaxed), 1);
        assert_eq!(engine.park_stats().parks_saved, 1);

        // Return to Conv A Turn 3 -> restored from untiered park, prefilling only suffix!
        let mut conv_a_prompt3 = conv_a_prompt1.clone();
        conv_a_prompt3.extend_from_slice(&a_gen2);
        conv_a_prompt3.extend_from_slice(&[12, 13]);
        let before_toks = prefill_toks.load(std::sync::atomic::Ordering::Relaxed);
        let a_gen3 = run_engine_req(&engine, conv_a_prompt3.clone(), 2);
        let processed = prefill_toks.load(std::sync::atomic::Ordering::Relaxed) - before_toks;
        assert_eq!(
            processed, 2,
            "only the 2 new suffix tokens should be prefilled"
        );
        assert_eq!(restores.load(std::sync::atomic::Ordering::Relaxed), 1);
        assert_eq!(engine.park_stats().park_restores, 1);

        // Compare Turn 1+2+3 tokens against an unbroken fresh single-session oracle.
        let mut oracle = StatefulMockRunner::new(64, 1024);
        let mut expected_all = Vec::new();
        let mut l = oracle.prefill_logits(&[1, 2, 3, 4]).unwrap();
        for _ in 0..2 {
            let t = sample_token_with_history(&l, &SampleOpts::greedy(), &[], 0);
            expected_all.push(t);
            l = oracle.decode_logits(t).unwrap();
        }
        let mut l = oracle
            .prefill_logits_reusing(&conv_a_prompt1, &oracle.export_session().unwrap(), 6)
            .unwrap();
        for _ in 0..2 {
            let t = sample_token_with_history(&l, &SampleOpts::greedy(), &[], 0);
            expected_all.push(t);
            l = oracle.decode_logits(t).unwrap();
        }
        let mut l = oracle
            .prefill_logits_reusing(
                &conv_a_prompt3,
                &oracle.export_session().unwrap(),
                conv_a_prompt3.len() - 2,
            )
            .unwrap();
        for _ in 0..2 {
            let t = sample_token_with_history(&l, &SampleOpts::greedy(), &[], 0);
            expected_all.push(t);
            l = oracle.decode_logits(t).unwrap();
        }
        let mut got_all = Vec::new();
        got_all.extend_from_slice(&a_gen1);
        got_all.extend_from_slice(&a_gen2);
        got_all.extend_from_slice(&a_gen3);
        assert_eq!(got_all, expected_all);
    }

    #[test]
    fn redundant_capture_skip_avoids_reexport_on_exact_match() {
        let runner = StatefulMockRunner::new(64, 512);
        let exports = Arc::clone(&runner.exports);
        let prefill_toks = Arc::clone(&runner.prefill_tokens);

        let engine = SingleEngine::new(
            Box::new(runner),
            test_tokenizer(),
            None,
            vec![],
            "mock".to_string(),
        )
        .with_prompt_cache(1 << 20);

        // Request 1: stop immediately on EOS (max_tokens = 0) so live_tokens == prompt.
        let p1 = vec![7, 8, 9, 10];
        let _ = run_engine_req(&engine, p1.clone(), 0);
        assert_eq!(exports.load(std::sync::atomic::Ordering::Relaxed), 1);

        // Request 2: different prompt displaces p1. Because p1 is already in
        // PromptCache, #1750 skips re-exporting p1 when parking it!
        let p2 = vec![30, 31, 32];
        let _ = run_engine_req(&engine, p2, 0);
        assert_eq!(
            exports.load(std::sync::atomic::Ordering::Relaxed),
            2,
            "only p2 post-prefill should export; p1 displacement capture must be skipped"
        );
        assert!(engine.park_stats().redundant_captures_skipped >= 1);

        // Request 3: exact repeat of p1 hits cached last_logits (0 prefill tokens)
        // and skips post-prefill re-export (#1750).
        let toks_before = prefill_toks.load(std::sync::atomic::Ordering::Relaxed);
        let exp_before = exports.load(std::sync::atomic::Ordering::Relaxed);
        let skip_before = engine.park_stats().redundant_captures_skipped;
        let _ = run_engine_req(&engine, p1, 0);
        assert_eq!(
            prefill_toks.load(std::sync::atomic::Ordering::Relaxed),
            toks_before,
            "exact cached prompt should restore with 0 prefill tokens"
        );
        assert_eq!(
            exports.load(std::sync::atomic::Ordering::Relaxed),
            exp_before,
            "exact cached prompt must skip redundant host export"
        );
        assert!(engine.park_stats().redundant_captures_skipped > skip_before);
    }

    #[test]
    fn park_buffer_recycling_and_low_prio_prefault() {
        let runner = StatefulMockRunner::new(64, 2048);
        let engine = SingleEngine::new(
            Box::new(runner),
            test_tokenizer(),
            None,
            vec![],
            "mock".to_string(),
        );

        // Pre-fault buffers asynchronously on the low-priority worker (#1751).
        engine.prefault_park_buffers(&[2048, 2048, 2048]);
        engine.wait_prefault();
        assert_eq!(engine.park_buffer_pool_len(), 3);
        let st0 = engine.park_stats();
        assert_eq!(st0.prefault_buffers, 3);
        assert!(st0.prefault_pages >= 6);

        // Conv A -> Conv B -> Conv C -> Conv D: parks, recycles, and restores
        // cleanly without leaks or stale buffer corruption.
        let a1 = run_engine_req(&engine, vec![1, 2, 3], 2);
        let b1 = run_engine_req(&engine, vec![10, 11, 12], 2);
        let st1 = engine.park_stats();
        assert!(
            st1.recycled_buf_hits >= 3,
            "first park must consume pre-faulted pool buffers"
        );

        // Displacing Conv B evicts Conv A from untiered park -> returns Conv A's
        // buffers to the pool and immediately recycles them for Conv B.
        let _c1 = run_engine_req(&engine, vec![20, 21, 22], 2);
        let st2 = engine.park_stats();
        assert!(st2.recycled_buf_returns >= 3);
        assert!(st2.recycled_buf_hits >= 6);

        // Now Conv C is parked; returning to Conv C (displacing Conv D) restores
        // exact Conv C prefix without corruption.
        let mut c_next = vec![20, 21, 22];
        c_next.extend_from_slice(&_c1);
        c_next.push(23);
        let _d1 = run_engine_req(&engine, vec![30, 31, 32], 2);
        let c2 = run_engine_req(&engine, c_next.clone(), 2);
        assert_eq!(engine.park_stats().park_restores, 1);

        // Verify Conv C continuation matches an unbroken oracle.
        let mut oracle = StatefulMockRunner::new(64, 2048);
        let mut l = oracle.prefill_logits(&[20, 21, 22]).unwrap();
        let mut oc1 = Vec::new();
        for _ in 0..2 {
            let t = sample_token_with_history(&l, &SampleOpts::greedy(), &[], 0);
            oc1.push(t);
            l = oracle.decode_logits(t).unwrap();
        }
        assert_eq!(_c1, oc1);
        let mut l = oracle
            .prefill_logits_reusing(&c_next, &oracle.export_session().unwrap(), 5)
            .unwrap();
        let mut oc2 = Vec::new();
        for _ in 0..2 {
            let t = sample_token_with_history(&l, &SampleOpts::greedy(), &[], 0);
            oc2.push(t);
            l = oracle.decode_logits(t).unwrap();
        }
        assert_eq!(c2, oc2);
        assert!(!a1.is_empty() && !b1.is_empty());
        // Pool remains bounded (no unbounded buffer growth).
        assert!(engine.park_buffer_pool_len() <= 6);
    }

    #[test]
    fn single_engine_wire_export_import_roundtrip() {
        let src = SingleEngine::new(
            Box::new(StatefulMockRunner::new(64, 2048)),
            test_tokenizer(),
            None,
            vec![],
            "qwen4".into(),
        );
        let dst = SingleEngine::new(
            Box::new(StatefulMockRunner::new(64, 2048)),
            test_tokenizer(),
            None,
            vec![],
            "qwen4".into(),
        );

        let prefix = vec![10, 20, 30];
        let out_src = run_engine_req(&src, prefix.clone(), 2);
        let wire = src.export_session_wire().expect("export wire");
        assert_eq!(&wire[..8], b"RLXQ4SN1");

        let info = dst.import_session_wire(&wire).expect("import wire");
        assert_eq!(info.model, "qwen4");
        assert_eq!(info.tokens, 5);
        assert_eq!(info.past_len, 5);
        assert_eq!(info.wire_bytes, wire.len());

        let mut cont = prefix;
        cont.extend_from_slice(&out_src);
        cont.push(40);
        let cont_src = run_engine_req(&src, cont.clone(), 2);
        let cont_dst = run_engine_req(&dst, cont, 2);
        assert_eq!(cont_dst, cont_src);
    }

    #[test]
    fn prefill_only_runner_skips_trailing_decode_on_max_tokens_one() {
        struct PrefillOnlyMockRunner {
            inner: StatefulMockRunner,
            decode_calls: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        }
        impl LmRunner for PrefillOnlyMockRunner {
            fn family(&self) -> &'static str {
                "prefill-only-mock"
            }
            fn vocab_size(&self) -> usize {
                self.inner.vocab_size()
            }
            fn predict_logits(&mut self, prompt_ids: &[u32]) -> Result<Vec<f32>> {
                self.prefill_logits(prompt_ids)
            }
            fn prefill_logits(&mut self, prompt_ids: &[u32]) -> Result<Vec<f32>> {
                self.inner.prefill_logits(prompt_ids)
            }
            fn decode_logits(&mut self, _token: u32) -> Result<Vec<f32>> {
                self.decode_calls
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                anyhow::bail!("decode is disabled on a --prefill-only runner")
            }
            fn supports_decode(&self) -> bool {
                false
            }
            fn export_session(&self) -> Option<SessionSnapshot> {
                self.inner.export_session()
            }
        }

        let decode_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let engine = SingleEngine::new(
            Box::new(PrefillOnlyMockRunner {
                inner: StatefulMockRunner::new(64, 256),
                decode_calls: Arc::clone(&decode_calls),
            }),
            test_tokenizer(),
            None,
            vec![],
            "qwen4".into(),
        );
        let dst = SingleEngine::new(
            Box::new(StatefulMockRunner::new(64, 256)),
            test_tokenizer(),
            None,
            vec![],
            "qwen4".into(),
        );

        let out = run_engine_req(&engine, vec![10, 20, 30], 1);
        assert_eq!(out.len(), 1);
        assert_eq!(decode_calls.load(std::sync::atomic::Ordering::Relaxed), 0);

        let wire = engine.export_session_wire().expect("prompt wire snapshot");
        let info = dst.import_session_wire(&wire).expect("import prompt wire");
        assert_eq!(info.tokens, 3);
        assert_eq!(info.past_len, 3);

        // Requesting >1 tokens still invokes decode_logits and propagates the error.
        let mut got_err = false;
        let req2 = GenRequest {
            prompt_ids: vec![10, 20, 30],
            opts: SampleOpts::greedy(),
            bias: vec![],
            max_tokens: 2,
            stop_ids: vec![],
            stop_strings: vec![],
            want_logprobs: None,
            json_schema: None,
        };
        engine.run(&req2, &mut |item| {
            if matches!(item, StreamItem::Error(_)) {
                got_err = true;
            }
            true
        });
        assert!(got_err, "max_tokens=2 must still fail on prefill-only runner");
        assert_eq!(decode_calls.load(std::sync::atomic::Ordering::Relaxed), 1);
    }
}
