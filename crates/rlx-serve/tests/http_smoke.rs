// RLX models — OpenAI-compatible server.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
//
// SPDX-License-Identifier: GPL-3.0-only

//! HTTP-level smoke test of the OpenAI endpoints, driven by a mock engine
//! so it needs no model or tokenizer.

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use rlx_runtime::kv_cache::LayerKvCache;
use rlx_runtime::lm::{SessionExtraState, SessionSnapshot, SnapshotWireFormat};
use rlx_serve::engine::{
    ChatTurn, Engine, FinishReason, GenRequest, ModelCard, SessionImportInfo, SpecDecodeStats,
    SpecMetricsSnapshot, StreamItem,
};
use rlx_serve::{ServeConfig, SingleBackend, build_router, build_router_with_config};
use std::io::{Read, Write};
use std::sync::{Arc, Mutex};
use tower::ServiceExt;

struct MockEngine;

impl Engine for MockEngine {
    fn model_cards(&self) -> Vec<ModelCard> {
        vec![ModelCard { id: "mock".into() }]
    }
    fn encode_chat(&self, _t: &[ChatTurn]) -> anyhow::Result<Vec<u32>> {
        Ok(vec![1, 2, 3])
    }
    fn encode_text(&self, _t: &str) -> anyhow::Result<Vec<u32>> {
        Ok(vec![1, 2, 3])
    }
    fn eos_ids(&self) -> Vec<u32> {
        vec![]
    }
    fn decode_token(&self, id: u32) -> String {
        format!("<{id}>")
    }
    fn run(&self, req: &GenRequest, emit: &mut dyn FnMut(StreamItem) -> bool) {
        let n = req.max_tokens.min(2);
        for i in 0..n {
            if !emit(StreamItem::Token {
                id: 100 + i as u32,
                text: "hi ".into(),
                logprob: None,
            }) {
                return;
            }
        }
        emit(StreamItem::Done {
            finish_reason: FinishReason::Length,
            prompt_tokens: 3,
            completion_tokens: n,
            spec_stats: None,
        });
    }
}

fn app() -> axum::Router {
    build_router(Arc::new(MockEngine), 8)
}

async fn body_json(resp: axum::response::Response) -> serde_json::Value {
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    serde_json::from_slice(&bytes).unwrap()
}

#[tokio::test]
async fn health_ok() {
    let resp = app()
        .oneshot(Request::get("/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
}

#[tokio::test]
async fn models_lists_mock() {
    let resp = app()
        .oneshot(Request::get("/v1/models").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v = body_json(resp).await;
    assert_eq!(v["object"], "list");
    assert_eq!(v["data"][0]["id"], "mock");
}

#[tokio::test]
async fn chat_non_streaming_assembles_content() {
    let payload = r#"{"model":"mock","messages":[{"role":"user","content":"hi"}],"max_tokens":2}"#;
    let resp = app()
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(payload))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v = body_json(resp).await;
    assert_eq!(v["object"], "chat.completion");
    assert_eq!(v["choices"][0]["message"]["content"], "hi hi ");
    assert_eq!(v["choices"][0]["finish_reason"], "length");
    assert_eq!(v["usage"]["completion_tokens"], 2);
}

#[tokio::test]
async fn chat_streaming_emits_sse_chunks() {
    let payload = r#"{"model":"mock","messages":[{"role":"user","content":"hi"}],"max_tokens":2,"stream":true}"#;
    let resp = app()
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(payload))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let text = String::from_utf8(bytes.to_vec()).unwrap();
    // SSE frames for the role delta, content deltas, and a terminal [DONE].
    assert!(text.contains("chat.completion.chunk"));
    assert!(text.contains("\"content\":\"hi \""));
    assert!(text.contains("[DONE]"));
}

/// Emits a Hermes-style tool call as the assistant's content.
struct ToolMockEngine;
impl Engine for ToolMockEngine {
    fn model_cards(&self) -> Vec<ModelCard> {
        vec![ModelCard { id: "tool".into() }]
    }
    fn encode_chat(&self, _t: &[ChatTurn]) -> anyhow::Result<Vec<u32>> {
        Ok(vec![1])
    }
    fn encode_text(&self, _t: &str) -> anyhow::Result<Vec<u32>> {
        Ok(vec![1])
    }
    fn eos_ids(&self) -> Vec<u32> {
        vec![]
    }
    fn decode_token(&self, id: u32) -> String {
        format!("<{id}>")
    }
    fn run(&self, _req: &GenRequest, emit: &mut dyn FnMut(StreamItem) -> bool) {
        emit(StreamItem::Token {
            id: 1,
            text: r#"<tool_call>{"name":"get_weather","arguments":{"city":"Paris"}}</tool_call>"#
                .into(),
            logprob: None,
        });
        emit(StreamItem::Done {
            finish_reason: FinishReason::Stop,
            prompt_tokens: 1,
            completion_tokens: 1,
            spec_stats: None,
        });
    }
}

#[tokio::test]
async fn chat_surfaces_tool_calls() {
    let app = build_router(Arc::new(ToolMockEngine), 8);
    let payload = r#"{"model":"tool","messages":[{"role":"user","content":"weather?"}]}"#;
    let resp = app
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(payload))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v = body_json(resp).await;
    assert_eq!(v["choices"][0]["finish_reason"], "tool_calls");
    let tc = &v["choices"][0]["message"]["tool_calls"][0];
    assert_eq!(tc["type"], "function");
    assert_eq!(tc["function"]["name"], "get_weather");
    // arguments is a JSON-encoded string.
    let args: serde_json::Value =
        serde_json::from_str(tc["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args["city"], "Paris");
}

#[tokio::test]
async fn completions_endpoint_returns_text() {
    let payload = r#"{"model":"mock","prompt":"once upon","max_tokens":2}"#;
    let resp = app()
        .oneshot(
            Request::post("/v1/completions")
                .header("content-type", "application/json")
                .body(Body::from(payload))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v = body_json(resp).await;
    assert_eq!(v["object"], "text_completion");
    assert_eq!(v["choices"][0]["text"], "hi hi ");
}

struct SessionMockEngine {
    snap: Mutex<Option<SessionSnapshot>>,
}

impl SessionMockEngine {
    fn seeded() -> Self {
        let kv = LayerKvCache {
            past_len: 2,
            layers_k: vec![vec![1.0, -2.0, 3.5, 4.25], vec![0.5, 0.25]],
            layers_v: vec![vec![-1.0, 2.0, -3.5, -4.25], vec![-0.5, -0.25]],
            layers_kv_base: vec![0, 0],
        };
        let extra = SessionExtraState {
            tensors: vec![("gdn.scan".into(), vec![7.5, -1.25])],
            u32_vecs: vec![("ple.hist".into(), vec![10, 20, 30])],
            scalars: vec![("pos".into(), 2)],
            last_logits: Some(vec![0.25, 0.75, 1.5]),
        };
        Self {
            snap: Mutex::new(Some(SessionSnapshot::with_extra(kv, vec![11, 22], extra))),
        }
    }

    fn empty() -> Self {
        Self {
            snap: Mutex::new(None),
        }
    }
}

impl Engine for SessionMockEngine {
    fn model_cards(&self) -> Vec<ModelCard> {
        vec![ModelCard {
            id: "qwen4exp".into(),
        }]
    }
    fn encode_chat(&self, _t: &[ChatTurn]) -> anyhow::Result<Vec<u32>> {
        Ok(vec![11, 22])
    }
    fn encode_text(&self, _t: &str) -> anyhow::Result<Vec<u32>> {
        Ok(vec![11, 22])
    }
    fn eos_ids(&self) -> Vec<u32> {
        vec![]
    }
    fn decode_token(&self, id: u32) -> String {
        format!("<{id}>")
    }
    fn run(&self, _req: &GenRequest, emit: &mut dyn FnMut(StreamItem) -> bool) {
        emit(StreamItem::Done {
            finish_reason: FinishReason::Stop,
            prompt_tokens: 2,
            completion_tokens: 0,
            spec_stats: None,
        });
    }
    fn export_session_wire_with_format(&self, fmt: SnapshotWireFormat) -> anyhow::Result<Vec<u8>> {
        let guard = self.snap.lock().unwrap();
        let snap = guard
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("no session"))?;
        Ok(snap.to_wire_bytes_with_format(fmt))
    }
    fn import_session_wire(&self, wire: &[u8]) -> anyhow::Result<SessionImportInfo> {
        let snap = SessionSnapshot::from_wire_bytes(wire)?;
        let info = SessionImportInfo {
            model: "qwen4exp".into(),
            tokens: snap.tokens.len(),
            past_len: snap.kv.past_len,
            wire_bytes: wire.len(),
        };
        *self.snap.lock().unwrap() = Some(snap);
        Ok(info)
    }
}

async fn http_roundtrip_raw(addr: std::net::SocketAddr, req_bytes: Vec<u8>) -> (u16, Vec<u8>) {
    tokio::task::spawn_blocking(move || {
        let mut stream = std::net::TcpStream::connect(addr).unwrap();
        stream.write_all(&req_bytes).unwrap();
        stream.flush().unwrap();
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).unwrap();
        let split = raw
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("http headers");
        let header_str = std::str::from_utf8(&raw[..split]).unwrap();
        let status: u16 = header_str
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        (status, raw[split + 4..].to_vec())
    })
    .await
    .unwrap()
}

#[tokio::test]
async fn internal_session_routes_disabled_by_default() {
    let resp_exp = app()
        .oneshot(
            Request::post("/v1/internal/session/export")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp_exp.status(), StatusCode::NOT_FOUND);

    let resp_imp = app()
        .oneshot(
            Request::post("/v1/internal/session/import")
                .body(Body::from(b"RLXQ4SN1".to_vec()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp_imp.status(), StatusCode::NOT_FOUND);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn internal_session_export_import_http_loopback_bit_exact() {
    let src_engine = Arc::new(SessionMockEngine::seeded());
    let dst_engine = Arc::new(SessionMockEngine::empty());

    let src_app = build_router_with_config(
        Arc::new(SingleBackend::new(src_engine.clone())),
        ServeConfig::new(8).with_internal_session_routes(true),
    );
    let dst_app = build_router_with_config(
        Arc::new(SingleBackend::new(dst_engine.clone())),
        ServeConfig::new(8).with_internal_session_routes(true),
    );

    let src_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let src_addr = src_listener.local_addr().unwrap();
    let src_task = tokio::spawn(async move {
        axum::serve(src_listener, src_app).await.unwrap();
    });

    let dst_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let dst_addr = dst_listener.local_addr().unwrap();
    let dst_task = tokio::spawn(async move {
        axum::serve(dst_listener, dst_app).await.unwrap();
    });

    // 1. Export raw RLXQ4SN1 bytes over real HTTP/1.1 loopback from src.
    let exp_req = format!(
        "POST /v1/internal/session/export?model=qwen4exp HTTP/1.1\r\nHost: {src_addr}\r\nConnection: close\r\nContent-Length: 0\r\n\r\n"
    );
    let (exp_status, wire) = http_roundtrip_raw(src_addr, exp_req.into_bytes()).await;
    assert_eq!(exp_status, 200);
    assert_eq!(&wire[..8], b"RLXQ4SN1");

    // 2. Import raw bytes over real HTTP/1.1 loopback into dst.
    let imp_hdr = format!(
        "POST /v1/internal/session/import?model=qwen4exp HTTP/1.1\r\nHost: {dst_addr}\r\nContent-Type: application/octet-stream\r\nConnection: close\r\nContent-Length: {}\r\n\r\n",
        wire.len()
    );
    let mut imp_req = imp_hdr.into_bytes();
    imp_req.extend_from_slice(&wire);
    let (imp_status, imp_body) = http_roundtrip_raw(dst_addr, imp_req).await;
    assert_eq!(imp_status, 200);
    let info: SessionImportInfo = serde_json::from_slice(&imp_body).unwrap();
    assert_eq!(info.model, "qwen4exp");
    assert_eq!(info.tokens, 2);
    assert_eq!(info.past_len, 2);
    assert_eq!(info.wire_bytes, wire.len());

    // 3. Re-export from dst and verify bit-exact binary identity with src.
    let re_wire = dst_engine.export_session_wire().unwrap();
    assert_eq!(re_wire, wire);

    // 4. Corrupt payload returns HTTP 400.
    let bad = b"BADMAGIC";
    let bad_hdr = format!(
        "POST /v1/internal/session/import HTTP/1.1\r\nHost: {dst_addr}\r\nConnection: close\r\nContent-Length: {}\r\n\r\n",
        bad.len()
    );
    let mut bad_req = bad_hdr.into_bytes();
    bad_req.extend_from_slice(bad);
    let (bad_status, _) = http_roundtrip_raw(dst_addr, bad_req).await;
    assert_eq!(bad_status, 400);

    // 5. Compressed wire formats (?format=bf16 / q8 / hybrid) shrink payload and roundtrip via import.
    for fmt_name in ["bf16", "q8", "hybrid"] {
        let c_req = format!(
            "POST /v1/internal/session/export?model=qwen4exp&format={fmt_name} HTTP/1.1\r\nHost: {src_addr}\r\nConnection: close\r\nContent-Length: 0\r\n\r\n"
        );
        let (st_c, wire_c) = http_roundtrip_raw(src_addr, c_req.into_bytes()).await;
        assert_eq!(st_c, 200);
        assert!(wire_c.len() < wire.len(), "{fmt_name} should shrink wire payload");
        let imp_c_hdr = format!(
            "POST /v1/internal/session/import?model=qwen4exp HTTP/1.1\r\nHost: {dst_addr}\r\nContent-Type: application/octet-stream\r\nConnection: close\r\nContent-Length: {}\r\n\r\n",
            wire_c.len()
        );
        let mut imp_c_req = imp_c_hdr.into_bytes();
        imp_c_req.extend_from_slice(&wire_c);
        let (st_imp_c, body_imp_c) = http_roundtrip_raw(dst_addr, imp_c_req).await;
        assert_eq!(st_imp_c, 200);
        let info_c: SessionImportInfo = serde_json::from_slice(&body_imp_c).unwrap();
        assert_eq!(info_c.wire_bytes, wire_c.len());
        assert_eq!(info_c.past_len, 2);
    }

    // 6. Invalid format query parameter returns HTTP 400.
    let bad_fmt_req = format!(
        "POST /v1/internal/session/export?model=qwen4exp&format=invalid HTTP/1.1\r\nHost: {src_addr}\r\nConnection: close\r\nContent-Length: 0\r\n\r\n"
    );
    let (bad_fmt_status, _) = http_roundtrip_raw(src_addr, bad_fmt_req.into_bytes()).await;
    assert_eq!(bad_fmt_status, 400);

    src_task.abort();
    dst_task.abort();
}

struct DflashMockEngine;

impl Engine for DflashMockEngine {
    fn model_cards(&self) -> Vec<ModelCard> {
        vec![ModelCard {
            id: "qwen4-dflash".into(),
        }]
    }
    fn encode_chat(&self, _t: &[ChatTurn]) -> anyhow::Result<Vec<u32>> {
        Ok(vec![1, 2, 3, 4])
    }
    fn encode_text(&self, _t: &str) -> anyhow::Result<Vec<u32>> {
        Ok(vec![1, 2, 3, 4])
    }
    fn eos_ids(&self) -> Vec<u32> {
        vec![]
    }
    fn decode_token(&self, id: u32) -> String {
        format!("<{id}>")
    }
    fn run(&self, _req: &GenRequest, emit: &mut dyn FnMut(StreamItem) -> bool) {
        emit(StreamItem::Token {
            id: 10,
            text: "ok".into(),
            logprob: None,
        });
        emit(StreamItem::Done {
            finish_reason: FinishReason::Stop,
            prompt_tokens: 4,
            completion_tokens: 5,
            spec_stats: Some(SpecDecodeStats {
                accepted_tokens: 3,
                verify_steps: 2,
                acceptance_length: 2.5,
                drafted_tokens: 4,
                acceptance_rate: 0.75,
            }),
        });
    }
    fn spec_metrics(&self) -> Option<SpecMetricsSnapshot> {
        Some(SpecMetricsSnapshot {
            model: "qwen4-dflash".into(),
            requests_total: 2,
            accepted_tokens_total: 6,
            verify_steps_total: 4,
            drafted_tokens_total: 8,
            last_accepted_tokens: 3,
            last_verify_steps: 2,
            last_acceptance_length: 2.5,
            draft_ms_total: 12.5,
            verify_ms_total: 60.0,
            commit_ms_total: 1.5,
            inject_ms_total: 2.0,
            bucket_switches_total: 1,
            bucket_switch_ms_total: 3.5,
            slim_rounds_total: 1,
            base_rounds_total: 3,
        })
    }
}

#[tokio::test]
async fn dflash_spec_stats_in_usage_sse_and_metrics() {
    let app = build_router(Arc::new(DflashMockEngine), 8);

    // Non-stream usage carries spec_stats.
    let resp = app
        .clone()
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"model":"qwen4-dflash","messages":[{"role":"user","content":"hi"}]}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v = body_json(resp).await;
    assert_eq!(v["usage"]["accepted_tokens"], 3);
    assert_eq!(v["usage"]["verify_steps"], 2);
    assert_eq!(v["usage"]["acceptance_length"], 2.5);
    assert_eq!(v["usage"]["drafted_tokens"], 4);
    assert_eq!(v["usage"]["acceptance_rate"], 0.75);

    // SSE final chunk carries usage before [DONE].
    let sse_resp = app
        .clone()
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"model":"qwen4-dflash","messages":[{"role":"user","content":"hi"}],"stream":true}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(sse_resp.status(), StatusCode::OK);
    let sse_bytes = sse_resp.into_body().collect().await.unwrap().to_bytes();
    let sse_text = String::from_utf8(sse_bytes.to_vec()).unwrap();
    let data_lines: Vec<&str> = sse_text
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .collect();
    assert_eq!(data_lines.last().copied(), Some("[DONE]"));
    let final_chunk: serde_json::Value =
        serde_json::from_str(data_lines[data_lines.len() - 2]).unwrap();
    assert_eq!(final_chunk["usage"]["accepted_tokens"], 3);
    assert_eq!(final_chunk["usage"]["verify_steps"], 2);
    assert_eq!(final_chunk["usage"]["acceptance_length"], 2.5);

    // Non-spec MockEngine omits spec fields cleanly.
    let plain_resp = self::app()
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"model":"mock","messages":[{"role":"user","content":"hi"}]}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    let plain_v = body_json(plain_resp).await;
    assert!(plain_v["usage"].get("accepted_tokens").is_none());

    // /metrics exposes Prometheus text with all 8 metrics.
    let m_resp = app
        .oneshot(Request::get("/metrics").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(m_resp.status(), StatusCode::OK);
    assert_eq!(
        m_resp
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok()),
        Some("text/plain; version=0.0.4; charset=utf-8")
    );
    let m_bytes = m_resp.into_body().collect().await.unwrap().to_bytes();
    let m_text = String::from_utf8(m_bytes.to_vec()).unwrap();
    for metric in [
        "rlx_dflash_requests_total",
        "rlx_dflash_accepted_tokens_total",
        "rlx_dflash_verify_steps_total",
        "rlx_dflash_drafted_tokens_total",
        "rlx_dflash_acceptance_length",
        "rlx_dflash_last_accepted_tokens",
        "rlx_dflash_last_verify_steps",
        "rlx_dflash_last_acceptance_length",
        "rlx_dflash_draft_ms_total",
        "rlx_dflash_verify_ms_total",
        "rlx_dflash_commit_ms_total",
        "rlx_dflash_inject_ms_total",
        "rlx_dflash_bucket_switches_total",
        "rlx_dflash_bucket_switch_ms_total",
        "rlx_dflash_slim_rounds_total",
        "rlx_dflash_base_rounds_total",
    ] {
        assert!(
            m_text.contains(&format!("{metric}{{model=\"qwen4-dflash\"}}")),
            "missing metric {metric} in:\n{m_text}"
        );
    }
}

struct VisionThinkingMock {
    captured_prompt: std::sync::Mutex<String>,
    captured_dims: std::sync::Mutex<Vec<(usize, usize, [u8; 32])>>,
}

impl Engine for VisionThinkingMock {
    fn model_cards(&self) -> Vec<ModelCard> {
        vec![ModelCard {
            id: "qwen4-vl".into(),
        }]
    }
    fn encode_chat(&self, turns: &[ChatTurn]) -> anyhow::Result<Vec<u32>> {
        self.encode_chat_with_options(
            turns,
            &[],
            &rlx_serve::ChatTemplateOptions::default(),
        )
    }
    fn encode_chat_with_options(
        &self,
        turns: &[ChatTurn],
        _tools: &[serde_json::Value],
        opts: &rlx_serve::ChatTemplateOptions,
    ) -> anyhow::Result<Vec<u32>> {
        let prompt = self.render_chat_with_options(turns, &[], opts)?;
        *self.captured_prompt.lock().unwrap() = prompt;
        Ok(vec![1, 2, 3])
    }
    fn supports_thinking(&self) -> bool {
        true
    }
    fn supports_vision(&self) -> bool {
        true
    }
    fn render_chat_with_options(
        &self,
        turns: &[ChatTurn],
        _tools: &[serde_json::Value],
        opts: &rlx_serve::ChatTemplateOptions,
    ) -> anyhow::Result<String> {
        let off = opts.enable_thinking == Some(false)
            || opts.reasoning_effort.as_deref() == Some("off");
        let think_tag = if off { "<think></think>" } else { "<think>" };
        let body: String = turns.iter().map(|t| t.content.clone()).collect();
        Ok(format!("{body}{think_tag}"))
    }
    fn run_vision(
        &self,
        _req: &GenRequest,
        prompt: &str,
        images: &[rlx_serve::VisionImage],
        emit: &mut dyn FnMut(StreamItem) -> bool,
    ) -> anyhow::Result<()> {
        *self.captured_prompt.lock().unwrap() = prompt.to_string();
        let mut dims = self.captured_dims.lock().unwrap();
        for img in images {
            dims.push((img.width, img.height, img.sha256));
        }
        emit(StreamItem::Token {
            id: 7,
            text: "saw-image".into(),
            logprob: None,
        });
        emit(StreamItem::Done {
            finish_reason: FinishReason::Stop,
            prompt_tokens: 12,
            completion_tokens: 1,
            spec_stats: None,
        });
        Ok(())
    }
    fn encode_text(&self, _t: &str) -> anyhow::Result<Vec<u32>> {
        Ok(vec![1])
    }
    fn eos_ids(&self) -> Vec<u32> {
        vec![]
    }
    fn decode_token(&self, id: u32) -> String {
        format!("<{id}>")
    }
    fn run(&self, _req: &GenRequest, emit: &mut dyn FnMut(StreamItem) -> bool) {
        emit(StreamItem::Token {
            id: 8,
            text: "text-ok".into(),
            logprob: None,
        });
        emit(StreamItem::Done {
            finish_reason: FinishReason::Stop,
            prompt_tokens: 3,
            completion_tokens: 1,
            spec_stats: None,
        });
    }
}

#[tokio::test]
async fn chat_vision_and_thinking_off_over_http() {
    use base64::Engine as _;
    let eng = Arc::new(VisionThinkingMock {
        captured_prompt: std::sync::Mutex::new(String::new()),
        captured_dims: std::sync::Mutex::new(Vec::new()),
    });
    let app = build_router(eng.clone(), 8);

    // Encode a minimal 2x2 PNG via stdlib+image crate or raw PNG bytes:
    let mut png_bytes = Vec::new();
    let img = image::RgbImage::from_pixel(2, 2, image::Rgb([10, 20, 30]));
    image::DynamicImage::ImageRgb8(img)
        .write_to(
            &mut std::io::Cursor::new(&mut png_bytes),
            image::ImageFormat::Png,
        )
        .unwrap();
    let b64 = base64::engine::general_purpose::STANDARD.encode(&png_bytes);
    let body = serde_json::json!({
        "model": "qwen4-vl",
        "chat_template_kwargs": {"enable_thinking": false},
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{b64}")}},
                {"type": "text", "text": "describe"}
            ]
        }]
    });
    let resp = app
        .clone()
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v = body_json(resp).await;
    assert_eq!(v["choices"][0]["message"]["content"], "saw-image");
    assert_eq!(v["usage"]["prompt_tokens"], 12);
    assert_eq!(
        *eng.captured_prompt.lock().unwrap(),
        "<|vision_start|><|image_pad|><|vision_end|>describe<think></think>"
    );
    let dims = eng.captured_dims.lock().unwrap();
    assert_eq!(dims.len(), 1);
    assert_eq!((dims[0].0, dims[0].1), (2, 2));

    // Also verify reasoning_effort="off" without images emits <think></think>.
    let resp2 = app
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"model":"qwen4-vl","reasoning_effort":"off","messages":[{"role":"user","content":"hi"}]}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp2.status(), StatusCode::OK);
    assert_eq!(*eng.captured_prompt.lock().unwrap(), "hi<think></think>");
}
