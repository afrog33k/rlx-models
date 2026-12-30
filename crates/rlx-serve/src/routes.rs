// RLX models — OpenAI-compatible server.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
//
// SPDX-License-Identifier: GPL-3.0-only

//! Axum handlers for the OpenAI-compatible endpoints.

use crate::engine::{GenRequest, StreamItem};
use crate::openai::*;
use crate::sampling_map::to_sample_opts;
use crate::{ApiError, AppState, gen_id, now_unix};
use axum::Json;
use axum::body::Bytes;
use axum::extract::{Query, State};
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use rlx_runtime::lm::SnapshotWireFormat;
use std::convert::Infallible;
use tokio_stream::wrappers::ReceiverStream;

#[derive(Debug, Default, serde::Deserialize)]
pub struct SessionModelQuery {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub format: Option<String>,
}

pub async fn health() -> &'static str {
    "ok"
}

pub async fn models(State(st): State<AppState>) -> Json<ModelList> {
    let created = now_unix();
    let data = st
        .backend
        .model_cards()
        .into_iter()
        .map(|c| ModelEntry {
            id: c.id,
            object: "model",
            created,
            owned_by: "rlx",
        })
        .collect();
    Json(ModelList {
        object: "list",
        data,
    })
}

fn escape_prom_label(v: &str) -> String {
    let mut out = String::with_capacity(v.len());
    for ch in v.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            _ => out.push(ch),
        }
    }
    out
}

pub async fn metrics(State(st): State<AppState>) -> Response {
    use std::fmt::Write as _;

    let snaps = st.backend.spec_metrics();
    let mut body = String::new();
    let _ = writeln!(
        body,
        "# HELP rlx_dflash_requests_total Total DFlash2 speculative decode requests.\n\
         # TYPE rlx_dflash_requests_total counter"
    );
    for s in &snaps {
        let m = escape_prom_label(&s.model);
        let _ = writeln!(
            body,
            "rlx_dflash_requests_total{{model=\"{m}\"}} {}",
            s.requests_total
        );
    }
    let _ = writeln!(
        body,
        "# HELP rlx_dflash_accepted_tokens_total Total accepted draft tokens.\n\
         # TYPE rlx_dflash_accepted_tokens_total counter"
    );
    for s in &snaps {
        let m = escape_prom_label(&s.model);
        let _ = writeln!(
            body,
            "rlx_dflash_accepted_tokens_total{{model=\"{m}\"}} {}",
            s.accepted_tokens_total
        );
    }
    let _ = writeln!(
        body,
        "# HELP rlx_dflash_verify_steps_total Total target verify steps.\n\
         # TYPE rlx_dflash_verify_steps_total counter"
    );
    for s in &snaps {
        let m = escape_prom_label(&s.model);
        let _ = writeln!(
            body,
            "rlx_dflash_verify_steps_total{{model=\"{m}\"}} {}",
            s.verify_steps_total
        );
    }
    let _ = writeln!(
        body,
        "# HELP rlx_dflash_drafted_tokens_total Total drafted tokens proposed.\n\
         # TYPE rlx_dflash_drafted_tokens_total counter"
    );
    for s in &snaps {
        let m = escape_prom_label(&s.model);
        let _ = writeln!(
            body,
            "rlx_dflash_drafted_tokens_total{{model=\"{m}\"}} {}",
            s.drafted_tokens_total
        );
    }
    let _ = writeln!(
        body,
        "# HELP rlx_dflash_acceptance_length Cumulative mean tokens per target forward.\n\
         # TYPE rlx_dflash_acceptance_length gauge"
    );
    for s in &snaps {
        let m = escape_prom_label(&s.model);
        let al = if s.verify_steps_total > 0 {
            (s.accepted_tokens_total + s.verify_steps_total) as f64 / s.verify_steps_total as f64
        } else {
            0.0
        };
        let _ = writeln!(
            body,
            "rlx_dflash_acceptance_length{{model=\"{m}\"}} {al:.6}"
        );
    }
    let _ = writeln!(
        body,
        "# HELP rlx_dflash_last_accepted_tokens Accepted draft tokens in last request.\n\
         # TYPE rlx_dflash_last_accepted_tokens gauge"
    );
    for s in &snaps {
        let m = escape_prom_label(&s.model);
        let _ = writeln!(
            body,
            "rlx_dflash_last_accepted_tokens{{model=\"{m}\"}} {}",
            s.last_accepted_tokens
        );
    }
    let _ = writeln!(
        body,
        "# HELP rlx_dflash_last_verify_steps Target verify steps in last request.\n\
         # TYPE rlx_dflash_last_verify_steps gauge"
    );
    for s in &snaps {
        let m = escape_prom_label(&s.model);
        let _ = writeln!(
            body,
            "rlx_dflash_last_verify_steps{{model=\"{m}\"}} {}",
            s.last_verify_steps
        );
    }
    let _ = writeln!(
        body,
        "# HELP rlx_dflash_last_acceptance_length Mean tokens per target forward in last request.\n\
         # TYPE rlx_dflash_last_acceptance_length gauge"
    );
    for s in &snaps {
        let m = escape_prom_label(&s.model);
        let _ = writeln!(
            body,
            "rlx_dflash_last_acceptance_length{{model=\"{m}\"}} {:.6}",
            s.last_acceptance_length
        );
    }
    for (metric, help, mtype) in [
        ("rlx_dflash_draft_ms_total", "Total DFlash draft phase time in ms.", "counter"),
        ("rlx_dflash_verify_ms_total", "Total DFlash target verify phase time in ms.", "counter"),
        ("rlx_dflash_commit_ms_total", "Total DFlash KV/state commit phase time in ms.", "counter"),
        ("rlx_dflash_inject_ms_total", "Total DFlash drafter tap-inject phase time in ms.", "counter"),
        ("rlx_dflash_bucket_switch_ms_total", "Total DFlash verify bucket switch blit time in ms.", "counter"),
    ] {
        let _ = writeln!(body, "# HELP {metric} {help}\n# TYPE {metric} {mtype}");
        for s in &snaps {
            let m = escape_prom_label(&s.model);
            let val = match metric {
                "rlx_dflash_draft_ms_total" => s.draft_ms_total,
                "rlx_dflash_verify_ms_total" => s.verify_ms_total,
                "rlx_dflash_commit_ms_total" => s.commit_ms_total,
                "rlx_dflash_inject_ms_total" => s.inject_ms_total,
                _ => s.bucket_switch_ms_total,
            };
            let _ = writeln!(body, "{metric}{{model=\"{m}\"}} {val:.6}");
        }
    }
    for (metric, help, mtype) in [
        ("rlx_dflash_bucket_switches_total", "Total DFlash verify bucket transitions.", "counter"),
        ("rlx_dflash_slim_rounds_total", "Total DFlash rounds run on slim bucket.", "counter"),
        ("rlx_dflash_base_rounds_total", "Total DFlash rounds run on base bucket.", "counter"),
    ] {
        let _ = writeln!(body, "# HELP {metric} {help}\n# TYPE {metric} {mtype}");
        for s in &snaps {
            let m = escape_prom_label(&s.model);
            let val = match metric {
                "rlx_dflash_bucket_switches_total" => s.bucket_switches_total,
                "rlx_dflash_slim_rounds_total" => s.slim_rounds_total,
                _ => s.base_rounds_total,
            };
            let _ = writeln!(body, "{metric}{{model=\"{m}\"}} {val}");
        }
    }

    let mut resp = (StatusCode::OK, body).into_response();
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/plain; version=0.0.4; charset=utf-8"),
    );
    resp
}

/// Build the SSE chunk event for one delta.
fn chunk_event(id: &str, created: u64, model: &str, delta: Delta, finish: Option<String>) -> Event {
    chunk_event_with_usage(id, created, model, delta, finish, None)
}

/// Build the SSE chunk event for one delta with optional terminal `usage`.
fn chunk_event_with_usage(
    id: &str,
    created: u64,
    model: &str,
    delta: Delta,
    finish: Option<String>,
    usage: Option<Usage>,
) -> Event {
    let chunk = ChatCompletionChunk {
        id: id.to_string(),
        object: "chat.completion.chunk",
        created,
        model: model.to_string(),
        choices: vec![ChatChunkChoice {
            index: 0,
            delta,
            finish_reason: finish,
        }],
        usage,
    };
    Event::default().data(serde_json::to_string(&chunk).unwrap_or_default())
}

pub async fn chat_completions(
    State(st): State<AppState>,
    Json(req): Json<ChatCompletionRequest>,
) -> Result<Response, ApiError> {
    let engine = st
        .backend
        .resolve(&req.model)
        .ok_or_else(|| ApiError::bad_request(format!("unknown model: {}", req.model)))?;
    req.validate_tools().map_err(ApiError::bad_request)?;
    let json_schema = req
        .validate_response_format()
        .map_err(ApiError::bad_request)?;
    let images = req
        .extract_vision_images()
        .map_err(ApiError::bad_request)?;
    let turns = req.compacted_turns();
    let tools = req.tools_values();
    let tpl_opts = req.template_options();
    let (prompt_ids, vision_prompt) = if images.is_empty() {
        let ids = engine
            .encode_chat_with_options(&turns, &tools, &tpl_opts)
            .map_err(|e| ApiError::bad_request(format!("encode chat: {e}")))?;
        (ids, None)
    } else {
        if !engine.supports_vision() {
            return Err(ApiError::bad_request(
                "this model has no vision tower loaded (start with --mmproj)",
            ));
        }
        let rendered = engine
            .render_chat_with_options(&turns, &tools, &tpl_opts)
            .map_err(|e| ApiError::bad_request(format!("render chat: {e}")))?;
        (Vec::new(), Some(rendered))
    };
    let (opts, bias) = to_sample_opts(&req.sampling(), req.logit_bias.as_ref());
    let want_lp = req.want_logprobs();
    let genreq = GenRequest {
        prompt_ids,
        opts,
        bias,
        max_tokens: req.max_tokens.unwrap_or(st.default_max_tokens),
        stop_ids: engine.eos_ids(),
        stop_strings: req
            .stop
            .clone()
            .map(StopField::into_vec)
            .unwrap_or_default(),
        want_logprobs: want_lp,
        json_schema,
    };
    let model = req.model.clone();

    // Kimi-K3 prompts end in its channel markers; then whether the reply
    // starts inside the think channel.
    let tail: String = genreq.prompt_ids[genreq.prompt_ids.len().saturating_sub(4)..]
        .iter()
        .map(|&t| engine.decode_token(t))
        .collect();
    let kimi = tail
        .contains("<|sep|>")
        .then(|| rlx_text::kimi_k3::KimiStream::prompt_opens_think(&tail));

    if req.stream {
        let (tx, rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(64);
        let eng = engine.clone();
        tokio::task::spawn_blocking(move || {
            let id = gen_id("chatcmpl");
            let created = now_unix();
            let _ = tx.blocking_send(Ok(chunk_event(
                &id,
                created,
                &model,
                Delta {
                    role: Some("assistant"),
                    ..Delta::default()
                },
                None,
            )));
            // Kimi-K3 replies are split into channels as they arrive.
            let mut kimi = kimi.map(rlx_text::kimi_k3::KimiStream::new);
            let send_delta = |d: rlx_text::kimi_k3::StreamDelta| -> bool {
                let some = |s: String| (!s.is_empty()).then_some(s);
                if d.reasoning.is_empty() && d.content.is_empty() {
                    return true;
                }
                tx.blocking_send(Ok(chunk_event(
                    &id,
                    created,
                    &model,
                    Delta {
                        content: some(d.content),
                        reasoning_content: some(d.reasoning),
                        ..Delta::default()
                    },
                    None,
                )))
                .is_ok()
            };
            let mut emit = |item: StreamItem| -> bool {
                match item {
                    StreamItem::Token { text, .. } => match kimi.as_mut() {
                        Some(k) => send_delta(k.push(&text)),
                        None => tx
                            .blocking_send(Ok(chunk_event(
                                &id,
                                created,
                                &model,
                                Delta {
                                    content: Some(text),
                                    ..Delta::default()
                                },
                                None,
                            )))
                            .is_ok(),
                    },
                    StreamItem::Done {
                        finish_reason,
                        prompt_tokens,
                        completion_tokens,
                        spec_stats,
                    } => {
                        let mut finish = finish_reason.as_str().to_string();
                        if let Some(k) = kimi.take() {
                            let (d, calls) = k.finish();
                            send_delta(d);
                            if !calls.is_empty() {
                                let out = tool_calls_out(&calls, "call");
                                let _ = tx.blocking_send(Ok(chunk_event(
                                    &id,
                                    created,
                                    &model,
                                    Delta {
                                        tool_calls: Some(
                                            out.into_iter()
                                                .enumerate()
                                                .map(|(i, call)| ToolCallDelta {
                                                    index: i as u32,
                                                    call,
                                                })
                                                .collect(),
                                        ),
                                        ..Delta::default()
                                    },
                                    None,
                                )));
                                finish = "tool_calls".into();
                            }
                        }
                        let usage = Some(Usage::with_spec(
                            prompt_tokens,
                            completion_tokens,
                            spec_stats,
                        ));
                        let _ = tx.blocking_send(Ok(chunk_event_with_usage(
                            &id,
                            created,
                            &model,
                            Delta::default(),
                            Some(finish),
                            usage,
                        )));
                        let _ = tx.blocking_send(Ok(Event::default().data("[DONE]")));
                        true
                    }
                    StreamItem::Error(e) => {
                        let _ = tx
                            .blocking_send(Ok(Event::default()
                                .data(format!("{{\"error\":{{\"message\":{e:?}}}}}"))));
                        false
                    }
                }
            };
            if let Some(ref vp) = vision_prompt {
                if let Err(e) = eng.run_vision(&genreq, vp, &images, &mut emit) {
                    emit(StreamItem::Error(e.to_string()));
                }
            } else {
                eng.run(&genreq, &mut emit);
            }
        });
        return Ok(Sse::new(ReceiverStream::new(rx)).into_response());
    }

    // Non-streaming: collect on a blocking worker, then assemble.
    let eng = engine.clone();
    let items = tokio::task::spawn_blocking(move || {
        let mut v = Vec::new();
        let mut emit = |it| {
            v.push(it);
            true
        };
        if let Some(ref vp) = vision_prompt {
            if let Err(e) = eng.run_vision(&genreq, vp, &images, &mut emit) {
                emit(StreamItem::Error(e.to_string()));
            }
        } else {
            eng.run(&genreq, &mut emit);
        }
        v
    })
    .await
    .map_err(|e| ApiError::internal(format!("join: {e}")))?;

    let mut content = String::new();
    let mut lp_content = Vec::new();
    let mut finish = "stop".to_string();
    let mut usage = Usage::basic(0, 0);
    for it in items {
        match it {
            StreamItem::Token { text, logprob, .. } => {
                if let Some(lp) = &logprob {
                    lp_content.push(logprob_entry(lp, &text, &|id| engine.decode_token(id)));
                }
                content.push_str(&text);
            }
            StreamItem::Done {
                finish_reason,
                prompt_tokens,
                completion_tokens,
                spec_stats,
            } => {
                finish = finish_reason.as_str().to_string();
                usage = Usage::with_spec(prompt_tokens, completion_tokens, spec_stats);
            }
            StreamItem::Error(e) => return Err(ApiError::internal(e)),
        }
    }
    let logprobs = want_lp.map(|_| LogprobsBlock {
        content: lp_content,
    });

    // Kimi-K3 replies carry their channels as markers: report the response
    // channel as content and the think channel as `reasoning_content`.
    let (content, reasoning_content, parsed) =
        if kimi.is_some() || rlx_text::kimi_k3::is_kimi_output(&content) {
            let mut k = rlx_text::kimi_k3::KimiStream::new(kimi == Some(true));
            let first = k.push(&content);
            let (rest, calls) = k.finish();
            let reasoning = first.reasoning + &rest.reasoning;
            (
                first.content + &rest.content,
                (!reasoning.is_empty()).then_some(reasoning),
                calls,
            )
        } else {
            // Detect tool calls in the completed text and surface them OpenAI-style.
            let parsed = rlx_text::tool_parse::detect_and_parse(&content);
            (content, None, parsed)
        };
    let (tool_calls, finish) = if parsed.is_empty() {
        (None, finish)
    } else {
        (
            Some(tool_calls_out(&parsed, "call")),
            "tool_calls".to_string(),
        )
    };

    Ok(Json(ChatCompletionResponse {
        id: gen_id("chatcmpl"),
        object: "chat.completion",
        created: now_unix(),
        model,
        choices: vec![ChatChoice {
            index: 0,
            message: RespMessage {
                role: "assistant",
                content,
                reasoning_content,
                tool_calls,
            },
            finish_reason: finish,
            logprobs,
        }],
        usage,
    })
    .into_response())
}

pub async fn completions(
    State(st): State<AppState>,
    Json(req): Json<CompletionRequest>,
) -> Result<Json<CompletionResponse>, ApiError> {
    let engine = st
        .backend
        .resolve(&req.model)
        .ok_or_else(|| ApiError::bad_request(format!("unknown model: {}", req.model)))?;
    let prompt_ids = engine
        .encode_text(&req.prompt)
        .map_err(|e| ApiError::bad_request(format!("encode prompt: {e}")))?;
    let (opts, bias) = to_sample_opts(&req.sampling(), req.logit_bias.as_ref());
    let genreq = GenRequest {
        prompt_ids,
        opts,
        bias,
        max_tokens: req.max_tokens.unwrap_or(st.default_max_tokens),
        stop_ids: engine.eos_ids(),
        stop_strings: req
            .stop
            .clone()
            .map(StopField::into_vec)
            .unwrap_or_default(),
        want_logprobs: None,
        json_schema: None,
    };
    let model = req.model.clone();

    let eng = engine.clone();
    let items = tokio::task::spawn_blocking(move || {
        let mut v = Vec::new();
        eng.run(&genreq, &mut |it| {
            v.push(it);
            true
        });
        v
    })
    .await
    .map_err(|e| ApiError::internal(format!("join: {e}")))?;

    let mut text = String::new();
    let mut finish = "stop".to_string();
    let mut usage = Usage::basic(0, 0);
    for it in items {
        match it {
            StreamItem::Token { text: t, .. } => text.push_str(&t),
            StreamItem::Done {
                finish_reason,
                prompt_tokens,
                completion_tokens,
                spec_stats,
            } => {
                finish = finish_reason.as_str().to_string();
                usage = Usage::with_spec(prompt_tokens, completion_tokens, spec_stats);
            }
            StreamItem::Error(e) => return Err(ApiError::internal(e)),
        }
    }

    Ok(Json(CompletionResponse {
        id: gen_id("cmpl"),
        object: "text_completion",
        created: now_unix(),
        model,
        choices: vec![CompletionChoice {
            index: 0,
            text,
            finish_reason: finish,
        }],
        usage,
    }))
}

pub async fn session_export(
    State(st): State<AppState>,
    Query(q): Query<SessionModelQuery>,
) -> Result<Response, ApiError> {
    let model = q.model.unwrap_or_default();
    let fmt = SnapshotWireFormat::parse_str(q.format.as_deref().unwrap_or(""))
        .map_err(|e| ApiError::bad_request(e.to_string()))?;
    let engine = st
        .backend
        .resolve(&model)
        .ok_or_else(|| ApiError::bad_request(format!("unknown model: {model}")))?;
    let wire = tokio::task::spawn_blocking(move || engine.export_session_wire_with_format(fmt))
        .await
        .map_err(|e| ApiError::internal(format!("join: {e}")))?
        .map_err(|e| ApiError::bad_request(format!("session export: {e}")))?;

    let mut resp = (StatusCode::OK, wire).into_response();
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/octet-stream"),
    );
    Ok(resp)
}

pub async fn session_import(
    State(st): State<AppState>,
    Query(q): Query<SessionModelQuery>,
    body: Bytes,
) -> Result<Json<crate::engine::SessionImportInfo>, ApiError> {
    let model = q.model.unwrap_or_default();
    let engine = st
        .backend
        .resolve(&model)
        .ok_or_else(|| ApiError::bad_request(format!("unknown model: {model}")))?;
    let info = tokio::task::spawn_blocking(move || engine.import_session_wire(&body))
        .await
        .map_err(|e| ApiError::internal(format!("join: {e}")))?
        .map_err(|e| ApiError::bad_request(format!("session import: {e}")))?;
    Ok(Json(info))
}
