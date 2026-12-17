// RLX models — OpenAI-compatible server.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
//
// SPDX-License-Identifier: GPL-3.0-only

//! OpenAI-compatible request/response wire types for `/v1/chat/completions`,
//! `/v1/completions`, and `/v1/models`.

use crate::engine::{
    ChatTemplateOptions, ChatTurn, SpecDecodeStats, TokenLogprob, VisionImage,
};
use crate::sampling_map::SamplingParams;
use base64::Engine as _;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// `stop` may be a single string or a list.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum StopField {
    One(String),
    Many(Vec<String>),
}

impl StopField {
    pub fn into_vec(self) -> Vec<String> {
        match self {
            StopField::One(s) => vec![s],
            StopField::Many(v) => v,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum ImageUrlValue {
    Url(String),
    Obj {
        url: String,
        #[serde(default)]
        detail: Option<String>,
    },
}

impl ImageUrlValue {
    pub fn as_url(&self) -> &str {
        match self {
            ImageUrlValue::Url(s) => s,
            ImageUrlValue::Obj { url, .. } => url,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ChatContentPart {
    Text {
        #[serde(default)]
        text: String,
    },
    ImageUrl {
        image_url: ImageUrlValue,
    },
    Image {
        #[serde(default)]
        image_url: Option<ImageUrlValue>,
        #[serde(default)]
        url: Option<String>,
        #[serde(default)]
        image: Option<String>,
    },
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum ChatMessageContent {
    Text(String),
    Parts(Vec<ChatContentPart>),
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChatMessageIn {
    pub role: String,
    #[serde(default)]
    pub content: Option<ChatMessageContent>,
    #[serde(default)]
    pub name: Option<String>,
}

impl ChatMessageIn {
    pub fn rendered_text(&self) -> String {
        match &self.content {
            None => String::new(),
            Some(ChatMessageContent::Text(s)) => s.clone(),
            Some(ChatMessageContent::Parts(parts)) => {
                let mut out = String::new();
                for part in parts {
                    match part {
                        ChatContentPart::Text { text } => out.push_str(text),
                        ChatContentPart::ImageUrl { .. } | ChatContentPart::Image { .. } => {
                            out.push_str("<|vision_start|><|image_pad|><|vision_end|>");
                        }
                    }
                }
                out
            }
        }
    }

    pub fn has_images(&self) -> bool {
        match &self.content {
            Some(ChatMessageContent::Parts(parts)) => parts.iter().any(|p| {
                matches!(
                    p,
                    ChatContentPart::ImageUrl { .. } | ChatContentPart::Image { .. }
                )
            }),
            _ => false,
        }
    }

    pub fn extract_images(&self, out: &mut Vec<VisionImage>) -> Result<(), String> {
        let Some(ChatMessageContent::Parts(parts)) = &self.content else {
            return Ok(());
        };
        for part in parts {
            let url = match part {
                ChatContentPart::Text { .. } => continue,
                ChatContentPart::ImageUrl { image_url } => image_url.as_url(),
                ChatContentPart::Image {
                    image_url,
                    url,
                    image,
                } => {
                    if let Some(iu) = image_url {
                        iu.as_url()
                    } else if let Some(u) = url {
                        u.as_str()
                    } else if let Some(img) = image {
                        img.as_str()
                    } else {
                        return Err("image content part has no url or image field".to_string());
                    }
                }
            };
            out.push(decode_data_url_image(url)?);
        }
        Ok(())
    }
}

fn decode_data_url_image(url: &str) -> Result<VisionImage, String> {
    let trimmed = url.trim();
    let lower_prefix = trimmed.get(..11).unwrap_or("");
    if !lower_prefix.eq_ignore_ascii_case("data:image/") {
        return Err(
            "image_url only supports inline `data:image/<fmt>;base64,...` data URLs".to_string(),
        );
    }
    let rest = &trimmed[11..];
    let (meta, payload) = rest
        .split_once(',')
        .ok_or_else(|| "invalid image data URL: missing ',' separator".to_string())?;
    let is_base64 = meta
        .split(';')
        .any(|param| param.trim().eq_ignore_ascii_case("base64"));
    if !is_base64 {
        return Err("image data URL must specify `;base64,` encoding".to_string());
    }
    let clean: String = payload.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    let raw = base64::engine::general_purpose::STANDARD
        .decode(clean.as_bytes())
        .map_err(|e| format!("invalid base64 image payload: {e}"))?;
    VisionImage::from_encoded_bytes(&raw).map_err(|e| format!("decode image failed: {e:#}"))
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<ChatMessageIn>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub stop: Option<StopField>,
    #[serde(default)]
    pub logit_bias: Option<HashMap<String, f32>>,
    #[serde(default)]
    pub logprobs: bool,
    #[serde(default)]
    pub top_logprobs: Option<usize>,
    /// OpenAI-style tool/function definitions. Validated by rlx-guardrails
    /// (reserved-name collisions rejected). Accepted for API compatibility;
    /// the model only *uses* them once the chat template gains tool support.
    #[serde(default)]
    pub tools: Option<Vec<rlx_guardrails::ToolDef>>,
    /// OpenAI `tool_choice` (`"auto"` / `"none"` / a named tool). Passed
    /// through; kept as raw JSON since it's advisory to the model.
    #[serde(default)]
    pub tool_choice: Option<serde_json::Value>,
    /// Optional context budget (tokens). When set, older non-system messages
    /// are dropped (via rlx-guardrails compaction) to fit before templating.
    #[serde(default)]
    pub max_context_tokens: Option<usize>,
    /// vLLM / HuggingFace template kwargs (e.g. `{"enable_thinking": false}`).
    #[serde(default)]
    pub chat_template_kwargs: Option<serde_json::Map<String, serde_json::Value>>,
    /// OpenAI / Qwen4 reasoning effort (`"off"`, `"low"`, `"high"`, `"xhigh"`).
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    /// Direct top-level `enable_thinking` flag if supplied outside `chat_template_kwargs`.
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    /// OpenAI structured output / JSON constraint (`"json_object"`, `"json_schema"`).
    #[serde(default)]
    pub response_format: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CompletionRequest {
    pub model: String,
    pub prompt: String,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub stop: Option<StopField>,
    #[serde(default)]
    pub logit_bias: Option<HashMap<String, f32>>,
    #[serde(default)]
    pub logprobs: Option<usize>,
}

impl ChatCompletionRequest {
    pub fn sampling(&self) -> SamplingParams {
        SamplingParams {
            temperature: self.temperature,
            top_p: self.top_p,
            top_k: self.top_k,
            min_p: self.min_p,
            frequency_penalty: self.frequency_penalty,
            presence_penalty: self.presence_penalty,
            repetition_penalty: self.repetition_penalty,
            seed: self.seed,
        }
    }
    pub fn turns(&self) -> Vec<ChatTurn> {
        self.messages
            .iter()
            .map(|m| {
                let mut turn = ChatTurn::new(m.role.clone(), m.rendered_text());
                turn.tool_name = m.name.clone();
                turn
            })
            .collect()
    }

    /// Reject tool definitions that collide with rlx's reserved (`_rlx_*`)
    /// tool names. Returns a client-facing message on violation.
    pub fn validate_tools(&self) -> Result<(), String> {
        if let Some(tools) = &self.tools
            && rlx_guardrails::tools_collide_with_reserved(tools)
        {
            return Err("tool definitions collide with reserved rlx_* tool names".to_string());
        }
        Ok(())
    }

    pub fn tools_values(&self) -> Vec<serde_json::Value> {
        self.tools
            .as_ref()
            .map(|ts| {
                ts.iter()
                    .filter_map(|t| serde_json::to_value(t).ok())
                    .collect()
            })
            .unwrap_or_default()
    }

    pub fn has_images(&self) -> bool {
        self.messages.iter().any(ChatMessageIn::has_images)
    }

    pub fn extract_vision_images(&self) -> Result<Vec<VisionImage>, String> {
        let mut out = Vec::new();
        for msg in &self.messages {
            msg.extract_images(&mut out)?;
        }
        Ok(out)
    }

    pub fn template_options(&self) -> ChatTemplateOptions {
        let mut extra = self.chat_template_kwargs.clone().unwrap_or_default();
        let kw_think = extra
            .get("enable_thinking")
            .and_then(serde_json::Value::as_bool);
        let eff = self
            .reasoning_effort
            .as_deref()
            .or_else(|| {
                extra
                    .get("reasoning_effort")
                    .and_then(serde_json::Value::as_str)
            })
            .map(|s| s.trim().to_ascii_lowercase());
        if let Some(ref e) = eff {
            extra.insert(
                "reasoning_effort".to_string(),
                serde_json::Value::String(e.clone()),
            );
        }
        let mut enable_thinking = self.enable_thinking.or(kw_think);
        if enable_thinking.is_none() && eff.as_deref() == Some("off") {
            enable_thinking = Some(false);
        }
        ChatTemplateOptions {
            enable_thinking,
            reasoning_effort: eff,
            extra,
        }
    }

    pub fn validate_response_format(
        &self,
    ) -> Result<Option<rlx_runtime::model::json_schema::JsonSchema>, String> {
        let Some(ref rf) = self.response_format else {
            return Ok(None);
        };
        let kind = match rf {
            serde_json::Value::String(s) => s.as_str(),
            serde_json::Value::Object(o) => o
                .get("type")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("text"),
            _ => return Err("response_format must be a string or object".to_string()),
        };
        match kind {
            "text" => Ok(None),
            "json" | "json_object" => Ok(Some(rlx_runtime::model::json_schema::JsonSchema::any())),
            "json_schema" => {
                let schema = rf
                    .as_object()
                    .and_then(|o| {
                        o.get("json_schema")
                            .and_then(|j| j.get("schema"))
                            .or_else(|| o.get("schema"))
                    })
                    .ok_or_else(|| {
                        "response_format type `json_schema` missing `schema`".to_string()
                    })?;
                let compiled = rlx_runtime::model::json_schema::JsonSchema::compile(schema)
                    .map_err(|e| format!("invalid response_format schema: {e}"))?;
                Ok(Some(compiled))
            }
            other => Err(format!("unsupported response_format type `{other}`")),
        }
    }

    /// Messages as [`ChatTurn`]s, compacted to `max_context_tokens` when set:
    /// oldest non-system turns are dropped (tool results first) to fit the
    /// budget. Without a budget this is exactly [`turns`](Self::turns).
    pub fn compacted_turns(&self) -> Vec<ChatTurn> {
        if self.has_images() {
            return self.turns();
        }
        match self.max_context_tokens {
            Some(budget) => {
                let msgs: Vec<rlx_guardrails::Message> = self
                    .messages
                    .iter()
                    .map(|m| rlx_guardrails::Message::new(m.role.clone(), m.rendered_text()))
                    .collect();
                rlx_guardrails::compact_messages(msgs, budget)
                    .into_iter()
                    .map(|m| ChatTurn::new(m.role, m.content))
                    .collect()
            }
            None => self.turns(),
        }
    }
    pub fn want_logprobs(&self) -> Option<usize> {
        if self.logprobs {
            Some(self.top_logprobs.unwrap_or(0).max(1))
        } else {
            None
        }
    }
}

impl CompletionRequest {
    pub fn sampling(&self) -> SamplingParams {
        SamplingParams {
            temperature: self.temperature,
            top_p: self.top_p,
            top_k: self.top_k,
            min_p: self.min_p,
            frequency_penalty: self.frequency_penalty,
            presence_penalty: self.presence_penalty,
            repetition_penalty: self.repetition_penalty,
            seed: self.seed,
        }
    }
}

// ─── responses ───────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub accepted_tokens: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verify_steps: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub acceptance_length: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub drafted_tokens: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub acceptance_rate: Option<f64>,
}

impl Usage {
    pub fn basic(prompt_tokens: usize, completion_tokens: usize) -> Self {
        Self::with_spec(prompt_tokens, completion_tokens, None)
    }

    pub fn with_spec(
        prompt_tokens: usize,
        completion_tokens: usize,
        spec_stats: Option<SpecDecodeStats>,
    ) -> Self {
        let (accepted_tokens, verify_steps, acceptance_length, drafted_tokens, acceptance_rate) =
            match spec_stats {
                Some(s) => (
                    Some(s.accepted_tokens),
                    Some(s.verify_steps),
                    Some(s.acceptance_length),
                    Some(s.drafted_tokens),
                    Some(s.acceptance_rate),
                ),
                None => (None, None, None, None, None),
            };
        Self {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
            accepted_tokens,
            verify_steps,
            acceptance_length,
            drafted_tokens,
            acceptance_rate,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct TopLogprobEntry {
    pub token: String,
    pub logprob: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct LogprobEntry {
    pub token: String,
    pub logprob: f32,
    pub top_logprobs: Vec<TopLogprobEntry>,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct LogprobsBlock {
    pub content: Vec<LogprobEntry>,
}

/// Render an engine [`TokenLogprob`] into the OpenAI wire shape. `chosen_text`
/// is the chosen token's decoded text; `decode` maps alternative ids to text.
pub fn logprob_entry(
    lp: &TokenLogprob,
    chosen_text: &str,
    decode: &dyn Fn(u32) -> String,
) -> LogprobEntry {
    LogprobEntry {
        token: chosen_text.to_string(),
        logprob: lp.logprob,
        top_logprobs: lp
            .top
            .iter()
            .map(|&(id, lp)| TopLogprobEntry {
                token: decode(id),
                logprob: lp,
            })
            .collect(),
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct FunctionOut {
    pub name: String,
    /// JSON-encoded arguments string (OpenAI convention).
    pub arguments: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ToolCallOut {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub function: FunctionOut,
}

#[derive(Debug, Clone, Serialize)]
pub struct RespMessage {
    pub role: &'static str,
    pub content: String,
    /// The model's thinking channel, split out of `content` for models that
    /// mark it (Kimi-K3's `<|open|>think<|sep|>…`), as vLLM reports it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCallOut>>,
}

/// Convert parsed [`rlx_text::ToolCall`]s into OpenAI `tool_calls`.
pub fn tool_calls_out(calls: &[rlx_text::ToolCall], id_prefix: &str) -> Vec<ToolCallOut> {
    calls
        .iter()
        .enumerate()
        .map(|(i, c)| ToolCallOut {
            id: format!("{id_prefix}-{i}"),
            kind: "function",
            function: FunctionOut {
                name: c.name.clone(),
                arguments: c.arguments.to_string(),
            },
        })
        .collect()
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatChoice {
    pub index: u32,
    pub message: RespMessage,
    pub finish_reason: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<LogprobsBlock>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChoice>,
    pub usage: Usage,
}

// streaming chunk
#[derive(Debug, Clone, Serialize, Default)]
pub struct Delta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    /// Thinking-channel text (Kimi-K3), streamed apart from `content`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCallDelta>>,
}

/// One tool call in a streamed `delta.tool_calls` (OpenAI: `index` plus the
/// call; this server sends each call whole, in the final chunk).
#[derive(Debug, Clone, Serialize)]
pub struct ToolCallDelta {
    pub index: u32,
    #[serde(flatten)]
    pub call: ToolCallOut,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatChunkChoice {
    pub index: u32,
    pub delta: Delta,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatCompletionChunk {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChunkChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
}

// completions (legacy)
#[derive(Debug, Clone, Serialize)]
pub struct CompletionChoice {
    pub index: u32,
    pub text: String,
    pub finish_reason: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct CompletionResponse {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<CompletionChoice>,
    pub usage: Usage,
}

// models
#[derive(Debug, Clone, Serialize)]
pub struct ModelEntry {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub owned_by: &'static str,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelList {
    pub object: &'static str,
    pub data: Vec<ModelEntry>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_chat_request_with_defaults() {
        let json = r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#;
        let req: ChatCompletionRequest = serde_json::from_str(json).unwrap();
        assert_eq!(req.model, "m");
        assert_eq!(req.messages.len(), 1);
        assert!(!req.stream);
        assert!(req.want_logprobs().is_none());
    }

    #[test]
    fn stop_field_accepts_string_or_array() {
        let one: StopField = serde_json::from_str(r#""END""#).unwrap();
        assert_eq!(one.into_vec(), vec!["END"]);
        let many: StopField = serde_json::from_str(r#"["a","b"]"#).unwrap();
        assert_eq!(many.into_vec(), vec!["a", "b"]);
    }

    #[test]
    fn logprobs_request_maps_top_k() {
        let json = r#"{"model":"m","messages":[],"logprobs":true,"top_logprobs":5}"#;
        let req: ChatCompletionRequest = serde_json::from_str(json).unwrap();
        assert_eq!(req.want_logprobs(), Some(5));
    }

    fn chat(v: serde_json::Value) -> ChatCompletionRequest {
        serde_json::from_value(v).unwrap()
    }

    #[test]
    fn reserved_tool_name_is_rejected() {
        let req = chat(serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "_rlx_respond"}}],
        }));
        assert!(req.validate_tools().is_err());
    }

    #[test]
    fn ordinary_tools_validate_ok() {
        let req = chat(serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{
                "type": "function",
                "function": {"name": "get_weather", "parameters": {"type": "object"}}
            }],
            "tool_choice": "auto",
        }));
        assert!(req.validate_tools().is_ok());
        assert!(req.tools.is_some());
        assert!(req.tool_choice.is_some());
    }

    #[test]
    fn compaction_keeps_system_and_newest_within_budget() {
        let req = chat(serde_json::json!({
            "model": "m",
            "max_context_tokens": 20,
            "messages": [
                {"role": "system", "content": "you are a helpful assistant"},
                {"role": "user", "content": "aaaa aaaa aaaa aaaa aaaa aaaa aaaa aaaa"},
                {"role": "assistant", "content": "bbbb bbbb bbbb bbbb bbbb bbbb bbbb"},
                {"role": "user", "content": "hi"}
            ],
        }));
        let turns = req.compacted_turns();
        assert!(turns.iter().any(|t| t.role == "system"), "system survives");
        assert!(turns.len() < 4, "some older turn was dropped to fit budget");
        assert_eq!(turns.last().unwrap().content, "hi", "newest turn kept");
    }

    #[test]
    fn no_budget_is_passthrough() {
        let req = chat(serde_json::json!({
            "model": "m",
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "yo"}
            ],
        }));
        assert_eq!(req.compacted_turns().len(), 2);
    }

    #[test]
    fn parses_multimodal_image_url_and_extracts_rgb() {
        let mut png_bytes = Vec::new();
        let rgba = image::RgbaImage::from_pixel(4, 4, image::Rgba([200, 100, 50, 255]));
        image::DynamicImage::ImageRgba8(rgba)
            .write_to(&mut std::io::Cursor::new(&mut png_bytes), image::ImageFormat::Png)
            .unwrap();
        let b64 = base64::engine::general_purpose::STANDARD.encode(&png_bytes);
        let data_url = format!("data:image/png;base64,{b64}");

        let req = chat(serde_json::json!({
            "model": "qwen4",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": "What color is this?"}
                ]
            }]
        }));
        assert!(req.has_images());
        let turns = req.compacted_turns();
        assert_eq!(
            turns[0].content,
            "<|vision_start|><|image_pad|><|vision_end|>What color is this?"
        );
        let imgs1 = req.extract_vision_images().unwrap();
        let imgs2 = req.extract_vision_images().unwrap();
        assert_eq!(imgs1.len(), 1);
        assert_eq!((imgs1[0].width, imgs1[0].height), (4, 4));
        assert_eq!(imgs1[0].rgb.len(), 4 * 4 * 3);
        assert_eq!(&imgs1[0].rgb[..3], &[200, 100, 50]);
        assert_eq!(imgs1[0].sha256, imgs2[0].sha256);
    }

    #[test]
    fn rejects_non_data_image_url() {
        let req = chat(serde_json::json!({
            "model": "qwen4",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
                ]
            }]
        }));
        let err = req.extract_vision_images().unwrap_err();
        assert!(err.contains("data:image/"), "got: {err}");
    }

    #[test]
    fn parses_chat_template_kwargs_reasoning_effort_and_response_format() {
        let req = chat(serde_json::json!({
            "model": "qwen4",
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": {"enable_thinking": false},
            "reasoning_effort": "off",
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "schema": {
                        "type": "object",
                        "properties": {"answer": {"type": "string"}},
                        "required": ["answer"]
                    }
                }
            }
        }));
        let opts = req.template_options();
        assert_eq!(opts.enable_thinking, Some(false));
        assert_eq!(opts.reasoning_effort.as_deref(), Some("off"));
        assert!(req.validate_response_format().unwrap().is_some());

        let bad_rf = chat(serde_json::json!({
            "model": "qwen4",
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": {"type": "json_schema", "json_schema": {"schema": {"type": "string", "pattern": "^x"}}}
        }));
        assert!(bad_rf.validate_response_format().is_err());
    }
}
