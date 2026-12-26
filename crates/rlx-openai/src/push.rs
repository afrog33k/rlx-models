// RLX models — Direct peer-to-peer disaggregated P/D session push/receive server.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
//
// SPDX-License-Identifier: GPL-3.0-only

//! Zero-extra-dependency direct peer session push & binary `RLXSNAP1` receiver.
//!
//! Started alongside the OpenAI HTTP server when `--session-push-port PORT` is
//! passed. On a single listener port, each accepted connection auto-detects:
//!
//! 1. **Binary `RLXSNAP1` keep-alive stream** (first 8 bytes == `b"RLXSNAP1"`):
//!    receives framed `RLXQ4SN1` session snapshots directly over `TCP_NODELAY`
//!    with 64-bit FNV-1a checksum verification, invokes
//!    [`Engine::import_session_wire`] in-process, and replies with `RLXACK01`.
//!    The TCP connection stays open for 0-RTT reuse across requests.
//! 2. **HTTP/1.1 control endpoint** (`GET /health`, `POST /v1/internal/session/push`,
//!    `POST /internal/sessions/push`): exports the local session snapshot
//!    in-process and pushes it directly from Rust to either
//!    `rlxsnap://host:port/model` (persistent pooled `TCP_NODELAY` connection) or
//!    `http://host:port/v1/internal/session/import?model=...`, eliminating the
//!    orchestrator Python double-hop (`export -> Python RAM -> import`).

use anyhow::{Context, Result, bail};
use rlx_runtime::lm::SnapshotWireFormat;
use rlx_serve::Engine;
use std::collections::HashMap;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

pub const RLXSNAP_MAGIC: &[u8; 8] = b"RLXSNAP1";
pub const RLXACK_MAGIC: &[u8; 8] = b"RLXACK01";
const MAX_MODEL_ID_BYTES: usize = 256;
const MAX_SNAPSHOT_BYTES: usize = 2 * 1024 * 1024 * 1024;
const MAX_HTTP_HEADER_BYTES: usize = 64 * 1024;
const MAX_HTTP_BODY_BYTES: usize = 1024 * 1024;

#[inline]
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Decoded `RLXSNAP1` direct snapshot frame (matches `rlx_distributed::session_fabric`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DirectSnapFrame {
    pub model_id: String,
    pub checksum: u64,
    pub payload: Vec<u8>,
}

/// Decoded `RLXACK01` acknowledgement frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DirectSnapAck {
    pub status: u8,
    pub body: String,
}

/// Parsed push destination URL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PushTarget {
    RlxSnap {
        host_port: String,
        model: String,
    },
    Http {
        host_port: String,
        path_and_query: String,
    },
}

pub fn parse_push_target(raw: &str, default_model: &str) -> Result<PushTarget> {
    let s = raw.trim();
    if let Some(rest) = s.strip_prefix("rlxsnap://") {
        let (host_port, path) = match rest.split_once('/') {
            Some((hp, p)) => (hp.trim(), p.trim().trim_start_matches('/')),
            None => (rest.trim(), ""),
        };
        if host_port.is_empty() || !host_port.contains(':') {
            bail!("invalid rlxsnap target {raw:?}: expected rlxsnap://host:port[/model]");
        }
        let model = if path.is_empty() {
            default_model.to_string()
        } else {
            path.to_string()
        };
        return Ok(PushTarget::RlxSnap {
            host_port: host_port.to_string(),
            model,
        });
    }
    if let Some(rest) = s.strip_prefix("http://") {
        let (host_port, path) = match rest.split_once('/') {
            Some((hp, p)) => (hp.trim(), format!("/{p}")),
            None => (
                rest.trim(),
                format!("/v1/internal/session/import?model={default_model}"),
            ),
        };
        if host_port.is_empty() {
            bail!("invalid http target {raw:?}: missing host:port");
        }
        return Ok(PushTarget::Http {
            host_port: host_port.to_string(),
            path_and_query: path,
        });
    }
    bail!("unsupported push target scheme {raw:?}; expected rlxsnap:// or http://")
}

pub fn parse_wire_format(raw: Option<&str>) -> Result<SnapshotWireFormat> {
    match raw.map(str::trim).unwrap_or("q8").to_ascii_lowercase().as_str() {
        "" | "q8" | "int8" => Ok(SnapshotWireFormat::Q8),
        "f32" | "fp32" => Ok(SnapshotWireFormat::F32),
        "bf16" => Ok(SnapshotWireFormat::Bf16),
        "hybrid" => Ok(SnapshotWireFormat::Hybrid),
        other => bail!(
            "unsupported session wire format {other:?}; expected q8, f32, bf16, or hybrid"
        ),
    }
}

pub fn write_snap_frame<W: Write>(w: &mut W, model_id: &str, payload: &[u8]) -> io::Result<u64> {
    let mbytes = model_id.as_bytes();
    if mbytes.is_empty() || mbytes.len() > MAX_MODEL_ID_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("invalid model_id length {}", mbytes.len()),
        ));
    }
    if payload.len() > MAX_SNAPSHOT_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("snapshot payload {} exceeds cap", payload.len()),
        ));
    }
    let csum = fnv1a_64(payload);
    let mut hdr = Vec::with_capacity(8 + 4 + mbytes.len() + 8 + 8);
    hdr.extend_from_slice(RLXSNAP_MAGIC);
    hdr.extend_from_slice(&(mbytes.len() as u32).to_le_bytes());
    hdr.extend_from_slice(mbytes);
    hdr.extend_from_slice(&csum.to_le_bytes());
    hdr.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    w.write_all(&hdr)?;
    w.write_all(payload)?;
    w.flush()?;
    Ok(csum)
}

pub fn read_snap_frame_after_magic<R: Read>(r: &mut R) -> io::Result<DirectSnapFrame> {
    let mut u32_buf = [0u8; 4];
    r.read_exact(&mut u32_buf)?;
    let mlen = u32::from_le_bytes(u32_buf) as usize;
    if mlen == 0 || mlen > MAX_MODEL_ID_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid model_id length {mlen}"),
        ));
    }
    let mut mbuf = vec![0u8; mlen];
    r.read_exact(&mut mbuf)?;
    let model_id = String::from_utf8(mbuf)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("model_id utf8: {e}")))?;

    let mut u64_buf = [0u8; 8];
    r.read_exact(&mut u64_buf)?;
    let want_csum = u64::from_le_bytes(u64_buf);
    r.read_exact(&mut u64_buf)?;
    let plen = u64::from_le_bytes(u64_buf) as usize;
    if plen > MAX_SNAPSHOT_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("snapshot payload length {plen} exceeds limit"),
        ));
    }
    let mut payload = vec![0u8; plen];
    r.read_exact(&mut payload)?;
    let got_csum = fnv1a_64(&payload);
    if got_csum != want_csum {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("RLXSNAP1 checksum mismatch: want 0x{want_csum:016x}, got 0x{got_csum:016x}"),
        ));
    }
    Ok(DirectSnapFrame {
        model_id,
        checksum: got_csum,
        payload,
    })
}

pub fn write_snap_ack<W: Write>(w: &mut W, ack: &DirectSnapAck) -> io::Result<()> {
    let body = ack.body.as_bytes();
    let mut hdr = Vec::with_capacity(8 + 1 + 4 + body.len());
    hdr.extend_from_slice(RLXACK_MAGIC);
    hdr.push(ack.status);
    hdr.extend_from_slice(&(body.len() as u32).to_le_bytes());
    hdr.extend_from_slice(body);
    w.write_all(&hdr)?;
    w.flush()
}

pub fn read_snap_ack<R: Read>(r: &mut R) -> io::Result<DirectSnapAck> {
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != RLXACK_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("bad RLXACK01 magic: {magic:?}"),
        ));
    }
    let mut st = [0u8; 1];
    r.read_exact(&mut st)?;
    let mut u32_buf = [0u8; 4];
    r.read_exact(&mut u32_buf)?;
    let blen = u32::from_le_bytes(u32_buf) as usize;
    if blen > MAX_HTTP_BODY_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("RLXACK01 body length {blen} exceeds cap"),
        ));
    }
    let mut bbuf = vec![0u8; blen];
    r.read_exact(&mut bbuf)?;
    let body = String::from_utf8(bbuf)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("ack utf8: {e}")))?;
    Ok(DirectSnapAck {
        status: st[0],
        body,
    })
}

/// Shared registry + persistent keep-alive peer connection pool.
pub struct PushServerState {
    engines: HashMap<String, Arc<dyn Engine>>,
    default_model: String,
    peer_pool: Mutex<HashMap<String, TcpStream>>,
}

impl PushServerState {
    pub fn new(engines: HashMap<String, Arc<dyn Engine>>, default_model: String) -> Self {
        Self {
            engines,
            default_model,
            peer_pool: Mutex::new(HashMap::new()),
        }
    }

    fn resolve_engine(&self, model: Option<&str>) -> Result<(String, Arc<dyn Engine>)> {
        let name = model
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(self.default_model.as_str());
        let eng = self
            .engines
            .get(name)
            .cloned()
            .with_context(|| format!("unknown model {name:?}"))?;
        Ok((name.to_string(), eng))
    }

    fn push_rlxsnap_once(
        &self,
        host_port: &str,
        remote_model: &str,
        wire: &[u8],
    ) -> Result<(DirectSnapAck, u64)> {
        let cached = self.peer_pool.lock().unwrap().remove(host_port);
        if let Some(mut stream) = cached {
            if let Ok(csum) = write_snap_frame(&mut stream, remote_model, wire)
                && let Ok(ack) = read_snap_ack(&mut stream)
            {
                self.peer_pool
                    .lock()
                    .unwrap()
                    .insert(host_port.to_string(), stream);
                return Ok((ack, csum));
            }
        }
        let mut stream = TcpStream::connect(host_port)
            .with_context(|| format!("connecting rlxsnap://{host_port}"))?;
        let _ = stream.set_nodelay(true);
        let _ = stream.set_read_timeout(Some(Duration::from_secs(120)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(120)));
        let csum = write_snap_frame(&mut stream, remote_model, wire)
            .with_context(|| format!("sending RLXSNAP1 frame to {host_port}"))?;
        let ack = read_snap_ack(&mut stream)
            .with_context(|| format!("reading RLXACK01 from {host_port}"))?;
        self.peer_pool
            .lock()
            .unwrap()
            .insert(host_port.to_string(), stream);
        Ok((ack, csum))
    }
}

fn push_http_once(host_port: &str, path_and_query: &str, wire: &[u8]) -> Result<(u16, String)> {
    let mut stream =
        TcpStream::connect(host_port).with_context(|| format!("connecting http://{host_port}"))?;
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(120)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(120)));
    let req_hdr = format!(
        "POST {path_and_query} HTTP/1.1\r\nHost: {host_port}\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        wire.len()
    );
    stream.write_all(req_hdr.as_bytes())?;
    stream.write_all(wire)?;
    stream.flush()?;

    let mut raw = Vec::new();
    stream.read_to_end(&mut raw)?;
    parse_http_response(&raw)
}

pub fn parse_http_response(raw: &[u8]) -> Result<(u16, String)> {
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .context("malformed HTTP response from remote peer (no header terminator)")?;
    let hdr_str = std::str::from_utf8(&raw[..split]).context("non-UTF-8 HTTP response header")?;
    let status_line = hdr_str.lines().next().context("empty HTTP response")?;
    let code: u16 = status_line
        .split_whitespace()
        .nth(1)
        .context("missing HTTP status code")?
        .parse()
        .context("parsing HTTP status code")?;
    let body = String::from_utf8_lossy(&raw[split + 4..]).to_string();
    Ok((code, body))
}

fn decode_query_params(path: &str) -> (&str, HashMap<String, String>) {
    let Some((route, qs)) = path.split_once('?') else {
        return (path, HashMap::new());
    };
    let mut map = HashMap::new();
    for pair in qs.split('&') {
        if pair.is_empty() {
            continue;
        }
        if let Some((k, v)) = pair.split_once('=') {
            map.insert(percent_decode(k), percent_decode(v));
        }
    }
    (route, map)
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3])
                && let Ok(v) = u8::from_str_radix(hex, 16)
            {
                out.push(v);
                i += 3;
                continue;
            }
        } else if bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn write_http_json(stream: &mut impl Write, status: u16, reason: &str, body: &str) {
    let resp = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

/// Process a binary `RLXSNAP1` keep-alive session on any read+write stream
/// (first 8 magic bytes already consumed).
pub fn serve_rlxsnap_stream<S: Read + Write>(
    state: &PushServerState,
    stream: &mut S,
    first_magic_already_read: bool,
) -> io::Result<()> {
    let mut need_magic = !first_magic_already_read;
    loop {
        if need_magic {
            let mut magic = [0u8; 8];
            match stream.read_exact(&mut magic) {
                Ok(()) => {}
                Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(()),
                Err(e) => return Err(e),
            }
            if &magic != RLXSNAP_MAGIC {
                let _ = write_snap_ack(
                    stream,
                    &DirectSnapAck {
                        status: 1,
                        body: serde_json::json!({"error": format!("bad RLXSNAP1 magic: {magic:?}")})
                            .to_string(),
                    },
                );
                return Ok(());
            }
        }
        need_magic = true;
        let frame = match read_snap_frame_after_magic(stream) {
            Ok(f) => f,
            Err(e) => {
                let _ = write_snap_ack(
                    stream,
                    &DirectSnapAck {
                        status: 1,
                        body: serde_json::json!({"error": e.to_string()}).to_string(),
                    },
                );
                return Err(e);
            }
        };
        let t_imp = Instant::now();
        let ack = match state.resolve_engine(Some(&frame.model_id)) {
            Ok((_, eng)) => match eng.import_session_wire(&frame.payload) {
                Ok(info) => {
                    let import_ms = t_imp.elapsed().as_secs_f64() * 1e3;
                    DirectSnapAck {
                        status: 0,
                        body: serde_json::json!({
                            "model": info.model,
                            "tokens": info.tokens,
                            "past_len": info.past_len,
                            "wire_bytes": info.wire_bytes,
                            "checksum_fnv1a": format!("{:016x}", frame.checksum),
                            "import_ms": (import_ms * 100.0).round() / 100.0,
                        })
                        .to_string(),
                    }
                }
                Err(e) => DirectSnapAck {
                    status: 1,
                    body: serde_json::json!({"error": e.to_string()}).to_string(),
                },
            },
            Err(e) => DirectSnapAck {
                status: 1,
                body: serde_json::json!({"error": e.to_string()}).to_string(),
            },
        };
        write_snap_ack(stream, &ack)?;
    }
}

fn handle_http_connection(state: &PushServerState, first8: [u8; 8], stream: TcpStream) {
    let mut reader = BufReader::new(io::Cursor::new(first8).chain(stream.try_clone().unwrap()));
    let mut writer = stream;

    let mut req_line = String::new();
    if reader.read_line(&mut req_line).is_err() || req_line.is_empty() {
        return;
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        write_http_json(&mut writer, 400, "Bad Request", r#"{"error":"bad request line"}"#);
        return;
    }
    let method = parts[0];
    let raw_target = parts[1];

    let mut content_length = 0usize;
    let mut total_hdr = req_line.len();
    loop {
        let mut line = String::new();
        match reader.read_line(&mut line) {
            Ok(0) => break,
            Ok(n) => {
                total_hdr += n;
                if total_hdr > MAX_HTTP_HEADER_BYTES {
                    write_http_json(
                        &mut writer,
                        431,
                        "Request Header Fields Too Large",
                        r#"{"error":"header too large"}"#,
                    );
                    return;
                }
                if line == "\r\n" || line == "\n" {
                    break;
                }
                if let Some((k, v)) = line.split_once(':')
                    && k.trim().eq_ignore_ascii_case("content-length")
                {
                    content_length = v.trim().parse().unwrap_or(0);
                }
            }
            Err(_) => return,
        }
    }

    let (route, query) = decode_query_params(raw_target);
    if method == "GET" && route == "/health" {
        write_http_json(
            &mut writer,
            200,
            "OK",
            r#"{"ok":true,"transport":"rlxsnap1+http"}"#,
        );
        return;
    }
    if method != "POST"
        || !matches!(
            route,
            "/v1/internal/session/push" | "/internal/sessions/push"
        )
    {
        write_http_json(
            &mut writer,
            404,
            "Not Found",
            r#"{"error":"expected GET /health or POST /v1/internal/session/push"}"#,
        );
        return;
    }
    if content_length > MAX_HTTP_BODY_BYTES {
        write_http_json(
            &mut writer,
            413,
            "Payload Too Large",
            r#"{"error":"push control body exceeds 1 MiB"}"#,
        );
        return;
    }
    let mut body = vec![0u8; content_length];
    if content_length > 0 && reader.read_exact(&mut body).is_err() {
        write_http_json(
            &mut writer,
            400,
            "Bad Request",
            r#"{"error":"truncated request body"}"#,
        );
        return;
    }
    let json_body: serde_json::Value = if body.is_empty() {
        serde_json::json!({})
    } else {
        match serde_json::from_slice(&body) {
            Ok(v) => v,
            Err(e) => {
                write_http_json(
                    &mut writer,
                    400,
                    "Bad Request",
                    &serde_json::json!({"error": format!("invalid JSON body: {e}")}).to_string(),
                );
                return;
            }
        }
    };

    let model_opt = query
        .get("model")
        .map(String::as_str)
        .or_else(|| json_body["model"].as_str());
    let fmt_opt = query
        .get("format")
        .map(String::as_str)
        .or_else(|| json_body["format"].as_str());
    let Some(target_raw) = query
        .get("target")
        .map(String::as_str)
        .or_else(|| json_body["target"].as_str())
    else {
        write_http_json(
            &mut writer,
            400,
            "Bad Request",
            r#"{"error":"missing required 'target' (rlxsnap://host:port/model or http://host:port/...)"}"#,
        );
        return;
    };

    let fmt = match parse_wire_format(fmt_opt) {
        Ok(f) => f,
        Err(e) => {
            write_http_json(
                &mut writer,
                400,
                "Bad Request",
                &serde_json::json!({"error": e.to_string()}).to_string(),
            );
            return;
        }
    };
    let (model_id, eng) = match state.resolve_engine(model_opt) {
        Ok(v) => v,
        Err(e) => {
            write_http_json(
                &mut writer,
                404,
                "Not Found",
                &serde_json::json!({"error": e.to_string()}).to_string(),
            );
            return;
        }
    };
    let target = match parse_push_target(target_raw, &model_id) {
        Ok(t) => t,
        Err(e) => {
            write_http_json(
                &mut writer,
                400,
                "Bad Request",
                &serde_json::json!({"error": e.to_string()}).to_string(),
            );
            return;
        }
    };

    let t_total = Instant::now();
    let t_exp = Instant::now();
    let wire = match eng.export_session_wire_with_format(fmt) {
        Ok(w) => w,
        Err(e) => {
            write_http_json(
                &mut writer,
                409,
                "Conflict",
                &serde_json::json!({"error": format!("export_session_wire: {e}")}).to_string(),
            );
            return;
        }
    };
    let export_ms = t_exp.elapsed().as_secs_f64() * 1e3;
    let wire_bytes = wire.len();

    let t_push = Instant::now();
    let (transport_name, csum, import_json) = match target {
        PushTarget::RlxSnap { host_port, model } => {
            match state.push_rlxsnap_once(&host_port, &model, &wire) {
                Ok((ack, csum)) => {
                    if ack.status != 0 {
                        write_http_json(
                            &mut writer,
                            502,
                            "Bad Gateway",
                            &serde_json::json!({
                                "error": "remote rlxsnap import failed",
                                "remote": ack.body,
                            })
                            .to_string(),
                        );
                        return;
                    }
                    let parsed: serde_json::Value =
                        serde_json::from_str(&ack.body).unwrap_or(serde_json::json!({"raw": ack.body}));
                    ("rlxsnap1", csum, parsed)
                }
                Err(e) => {
                    write_http_json(
                        &mut writer,
                        502,
                        "Bad Gateway",
                        &serde_json::json!({"error": format!("rlxsnap push failed: {e:#}")})
                            .to_string(),
                    );
                    return;
                }
            }
        }
        PushTarget::Http {
            host_port,
            path_and_query,
        } => {
            let csum = fnv1a_64(&wire);
            match push_http_once(&host_port, &path_and_query, &wire) {
                Ok((code, body)) if (200..300).contains(&code) => {
                    let parsed: serde_json::Value =
                        serde_json::from_str(&body).unwrap_or(serde_json::json!({"raw": body}));
                    ("http", csum, parsed)
                }
                Ok((code, body)) => {
                    write_http_json(
                        &mut writer,
                        502,
                        "Bad Gateway",
                        &serde_json::json!({
                            "error": format!("remote http import status {code}"),
                            "remote": body,
                        })
                        .to_string(),
                    );
                    return;
                }
                Err(e) => {
                    write_http_json(
                        &mut writer,
                        502,
                        "Bad Gateway",
                        &serde_json::json!({"error": format!("http push failed: {e:#}")})
                            .to_string(),
                    );
                    return;
                }
            }
        }
    };
    let push_ms = t_push.elapsed().as_secs_f64() * 1e3;
    let total_ms = t_total.elapsed().as_secs_f64() * 1e3;
    let wire_gbps = if push_ms > 0.0 {
        (wire_bytes as f64 * 8.0) / (push_ms * 1e6)
    } else {
        0.0
    };
    let fmt_str = match fmt {
        SnapshotWireFormat::Q8 => "q8",
        SnapshotWireFormat::F32 => "f32",
        SnapshotWireFormat::Bf16 => "bf16",
        SnapshotWireFormat::Hybrid => "hybrid",
    };
    let resp = serde_json::json!({
        "ok": true,
        "model": model_id,
        "format": fmt_str,
        "transport": transport_name,
        "wire_bytes": wire_bytes,
        "checksum_fnv1a": format!("{csum:016x}"),
        "export_ms": (export_ms * 100.0).round() / 100.0,
        "push_ms": (push_ms * 100.0).round() / 100.0,
        "total_ms": (total_ms * 100.0).round() / 100.0,
        "wire_gbps": (wire_gbps * 1000.0).round() / 1000.0,
        "import": import_json,
    });
    write_http_json(&mut writer, 200, "OK", &resp.to_string());
}

/// Bind `host:port` and serve direct `RLXSNAP1` binary streams + HTTP push control
/// requests on background threads.
pub fn spawn_session_push_server(
    host: &str,
    port: u16,
    engines: HashMap<String, Arc<dyn Engine>>,
    default_model: String,
) -> Result<()> {
    let bind_addr = format!("{host}:{port}");
    let listener = TcpListener::bind(&bind_addr)
        .with_context(|| format!("binding --session-push-port on {bind_addr}"))?;
    let state = Arc::new(PushServerState::new(engines, default_model));
    eprintln!(
        "[rlx-openai] session push + RLXSNAP1 direct server listening on {bind_addr}"
    );
    thread::Builder::new()
        .name("rlx-session-push".to_string())
        .spawn(move || {
            for incoming in listener.incoming() {
                let Ok(mut stream) = incoming else {
                    continue;
                };
                let _ = stream.set_nodelay(true);
                let st = Arc::clone(&state);
                thread::spawn(move || {
                    let mut first8 = [0u8; 8];
                    if stream.read_exact(&mut first8).is_err() {
                        return;
                    }
                    if &first8 == RLXSNAP_MAGIC {
                        let _ = serve_rlxsnap_stream(&st, &mut stream, true);
                    } else {
                        handle_http_connection(&st, first8, stream);
                    }
                });
            }
        })
        .context("spawning rlx-session-push accept thread")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rlx_serve::engine::{ChatTurn, GenRequest, ModelCard, SessionImportInfo, StreamItem};
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct DummyEngine {
        id: String,
        imports: AtomicUsize,
        last_len: AtomicUsize,
    }

    impl Engine for DummyEngine {
        fn model_cards(&self) -> Vec<ModelCard> {
            vec![ModelCard {
                id: self.id.clone(),
            }]
        }
        fn encode_chat(&self, _turns: &[ChatTurn]) -> Result<Vec<u32>> {
            Ok(vec![1])
        }
        fn encode_text(&self, _text: &str) -> Result<Vec<u32>> {
            Ok(vec![1])
        }
        fn eos_ids(&self) -> Vec<u32> {
            vec![]
        }
        fn decode_token(&self, _id: u32) -> String {
            String::new()
        }
        fn run(&self, _req: &GenRequest, _emit: &mut dyn FnMut(StreamItem) -> bool) {}
        fn export_session_wire_with_format(&self, _fmt: SnapshotWireFormat) -> Result<Vec<u8>> {
            Ok(vec![0x42u8; 4096])
        }
        fn import_session_wire(&self, wire: &[u8]) -> Result<SessionImportInfo> {
            self.imports.fetch_add(1, Ordering::Relaxed);
            self.last_len.store(wire.len(), Ordering::Relaxed);
            Ok(SessionImportInfo {
                model: self.id.clone(),
                tokens: 1364,
                past_len: 1364,
                wire_bytes: wire.len(),
            })
        }
    }

    struct DuplexBuf {
        rx: io::Cursor<Vec<u8>>,
        tx: Vec<u8>,
    }

    impl Read for DuplexBuf {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            self.rx.read(buf)
        }
    }

    impl Write for DuplexBuf {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.tx.extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn parse_push_target_handles_rlxsnap_and_http() {
        assert_eq!(
            parse_push_target("rlxsnap://10.77.1.1:8320/qwen4", "fallback").unwrap(),
            PushTarget::RlxSnap {
                host_port: "10.77.1.1:8320".into(),
                model: "qwen4".into(),
            }
        );
        assert_eq!(
            parse_push_target("rlxsnap://10.77.1.1:8320", "qwen4").unwrap(),
            PushTarget::RlxSnap {
                host_port: "10.77.1.1:8320".into(),
                model: "qwen4".into(),
            }
        );
        assert_eq!(
            parse_push_target(
                "http://10.77.1.1:8319/v1/internal/session/import?model=qwen4",
                "qwen4"
            )
            .unwrap(),
            PushTarget::Http {
                host_port: "10.77.1.1:8319".into(),
                path_and_query: "/v1/internal/session/import?model=qwen4".into(),
            }
        );
        assert!(parse_push_target("ftp://10.0.0.1:21/x", "qwen4").is_err());
    }

    #[test]
    fn rlxsnap_keepalive_stream_imports_multiple_frames_and_rejects_corruption() {
        let eng = Arc::new(DummyEngine {
            id: "qwen4".into(),
            imports: AtomicUsize::new(0),
            last_len: AtomicUsize::new(0),
        });
        let mut map: HashMap<String, Arc<dyn Engine>> = HashMap::new();
        map.insert("qwen4".into(), eng.clone());
        let state = PushServerState::new(map, "qwen4".into());

        // Pack 2 back-to-back RLXSNAP1 frames into one stream (keep-alive test).
        let p1: Vec<u8> = (0usize..8192).map(|i| (i & 0xFF) as u8).collect();
        let p2: Vec<u8> = (0usize..4096).map(|i| ((i * 7 + 3) & 0xFF) as u8).collect();
        let mut wire = Vec::new();
        let c1 = write_snap_frame(&mut wire, "qwen4", &p1).unwrap();
        let c2 = write_snap_frame(&mut wire, "qwen4", &p2).unwrap();

        let mut duplex = DuplexBuf {
            rx: io::Cursor::new(wire),
            tx: Vec::new(),
        };
        serve_rlxsnap_stream(&state, &mut duplex, false).unwrap();
        assert_eq!(eng.imports.load(Ordering::Relaxed), 2);
        assert_eq!(eng.last_len.load(Ordering::Relaxed), 4096);

        let mut ack_cur = io::Cursor::new(&duplex.tx);
        let a1 = read_snap_ack(&mut ack_cur).unwrap();
        let a2 = read_snap_ack(&mut ack_cur).unwrap();
        assert_eq!(a1.status, 0);
        assert_eq!(a2.status, 0);
        assert!(a1.body.contains(&format!("{c1:016x}")));
        assert!(a2.body.contains(&format!("{c2:016x}")));

        // Corrupt frame must produce non-zero error ack and not import.
        let mut bad = Vec::new();
        write_snap_frame(&mut bad, "qwen4", &p1).unwrap();
        let last = bad.len() - 1;
        bad[last] ^= 0xFF;
        let mut bad_duplex = DuplexBuf {
            rx: io::Cursor::new(bad),
            tx: Vec::new(),
        };
        assert!(serve_rlxsnap_stream(&state, &mut bad_duplex, false).is_err());
        let bad_ack = read_snap_ack(&mut io::Cursor::new(&bad_duplex.tx)).unwrap();
        assert_ne!(bad_ack.status, 0);
        assert!(bad_ack.body.contains("checksum mismatch"));
        assert_eq!(eng.imports.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn parse_http_response_and_query_params() {
        let raw = b"HTTP/1.1 200 OK\r\nContent-Length: 11\r\n\r\n{\"ok\":true}";
        let (code, body) = parse_http_response(raw).unwrap();
        assert_eq!(code, 200);
        assert_eq!(body, r#"{"ok":true}"#);

        let (route, params) = decode_query_params(
            "/v1/internal/session/push?model=qwen4&format=q8&target=rlxsnap%3A%2F%2F10.77.1.1%3A8320%2Fqwen4",
        );
        assert_eq!(route, "/v1/internal/session/push");
        assert_eq!(params.get("model").map(String::as_str), Some("qwen4"));
        assert_eq!(params.get("format").map(String::as_str), Some("q8"));
        assert_eq!(
            params.get("target").map(String::as_str),
            Some("rlxsnap://10.77.1.1:8320/qwen4")
        );
    }
}
