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
use rlx_runtime::lm::{SessionExtraState, SessionSnapshot};
use rlx_serve::engine::{
    ChatTurn, Engine, FinishReason, GenRequest, ModelCard, SessionImportInfo, StreamItem,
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
        });
    }
    fn export_session_wire(&self) -> anyhow::Result<Vec<u8>> {
        let guard = self.snap.lock().unwrap();
        let snap = guard
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("no session"))?;
        Ok(snap.to_wire_bytes())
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

    src_task.abort();
    dst_task.abort();
}
