// RLX models — Direct peer-to-peer disaggregated P/D session push/receive server.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
//
// SPDX-License-Identifier: GPL-3.0-only

//! Zero-extra-dependency direct peer session push & binary `RLXSNAP1` / `RLXSNAP2`
//! receiver.
//!
//! Started alongside the OpenAI HTTP server when `--session-push-port PORT` is
//! passed. On a single listener port, each accepted connection auto-detects:
//!
//! 1. **Binary `RLXSNAP1` / `RLXSNAP2` keep-alive stream** (first 8 bytes ==
//!    `b"RLXSNAP1"` or `b"RLXSNAP2"`): receives either single-frame `RLXSNAP1`
//!    or streaming chunked `RLXSNAP2` (`CHUNK` frames + `END_OF_SESSION` commit)
//!    session snapshots directly over `TCP_NODELAY` + 4 MiB `SO_SNDBUF`/`SO_RCVBUF`
//!    with 64-bit FNV-1a checksum verification, invokes
//!    [`Engine::import_session_wire`] in-process, and replies with `RLXACK01`.
//!    The TCP connection stays open for 0-RTT reuse across requests (mixing
//!    `RLXSNAP1` and `RLXSNAP2` freely on the same socket).
//! 2. **HTTP/1.1 control endpoints** (`GET /health`,
//!    `POST /v1/internal/session/push`, `POST /internal/sessions/push`,
//!    `POST /v1/internal/session/push-stream`, `POST /internal/sessions/push-stream`):
//!    exports the local session snapshot in-process and pushes it directly from
//!    Rust to `rlxsnap://host:port/model` (`RLXSNAP1`),
//!    `rlxsnap2://host:port/model` (`RLXSNAP2` chunked streaming), or
//!    `http://host:port/v1/internal/session/import?model=...`, eliminating the
//!    orchestrator Python double-hop (`export -> Python RAM -> import`).

use anyhow::{Context, Result, bail};
use rlx_runtime::lm::{SnapshotWireFormat, WirePayloadSource};
use rlx_serve::Engine;
use std::collections::HashMap;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

pub const RLXSNAP_MAGIC: &[u8; 8] = b"RLXSNAP1";
pub const RLXSNAP2_MAGIC: &[u8; 8] = b"RLXSNAP2";
pub const RLXACK_MAGIC: &[u8; 8] = b"RLXACK01";

pub const RLXSNAP2_KIND_CHUNK: u8 = 0x01;
pub const RLXSNAP2_KIND_END_OF_SESSION: u8 = 0x02;
/// `RLXSNAP2` header flag: sender skipped FNV-1a checksum (TCP/TB4 hardware CRC protects wire).
pub const RLXSNAP2_FLAG_NO_CSUM: u8 = 1 << 0;
/// `RLXSNAP2` header flag: this frame set carries `dflash.taps` pre-seed and is
/// immediately followed on the same connection by the main session frame set.
pub const RLXSNAP2_FLAG_TAPS_PRESEED: u8 = 1 << 1;
const RLXSNAP2_KNOWN_FLAGS: u8 = RLXSNAP2_FLAG_NO_CSUM | RLXSNAP2_FLAG_TAPS_PRESEED;
pub const DEFAULT_TCP_SOCKBUF_BYTES: usize = 4 * 1024 * 1024;
pub const DEFAULT_STREAM_CHUNK_BYTES: usize = 2 * 1024 * 1024;

/// Returns `true` when `RLXSNAP2` should omit software FNV-1a checksums by default.
/// Set `RLX_SNAP_CSUM=1|true|on` to force full FNV-1a checksumming.
#[inline]
pub fn snap_skip_csum_default() -> bool {
    !std::env::var("RLX_SNAP_CSUM")
        .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on"))
}

const MAX_MODEL_ID_BYTES: usize = 256;
const MAX_SNAPSHOT_BYTES: usize = 2 * 1024 * 1024 * 1024;
const MAX_STREAM_CHUNKS: u32 = 65_536;
const MAX_CHUNK_PAYLOAD_BYTES: usize = 256 * 1024 * 1024;
const MAX_HTTP_HEADER_BYTES: usize = 64 * 1024;
const MAX_HTTP_BODY_BYTES: usize = 1024 * 1024;
const RLXSNAP2_FIXED_HDR_AFTER_MAGIC: usize = 36;
const COALESCE_WRITE_MAX: usize = 64 * 1024;
const MAX_IDLE_PEERS_PER_HOST: usize = 4;
const FNV1A_64_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_64_PRIME: u64 = 0x0100_0000_01b3;

#[inline]
pub fn fnv1a_64_update(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(FNV1A_64_PRIME);
    }
    h
}

#[inline]
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    fnv1a_64_update(FNV1A_64_OFFSET_BASIS, bytes)
}

/// Tune a [`TcpStream`] with `TCP_NODELAY` and 4 MiB `SO_SNDBUF`/`SO_RCVBUF`
/// (stepping down gracefully if the host kernel caps socket buffers lower).
pub fn tune_tcp_stream(stream: &TcpStream, sockbuf_bytes: usize) {
    let _ = stream.set_nodelay(true);
    tune_unix_sockbufs(stream, sockbuf_bytes);
}

#[cfg(any(
    target_os = "macos",
    target_os = "ios",
    target_os = "freebsd",
    target_os = "netbsd",
    target_os = "openbsd",
    target_os = "dragonfly",
    all(
        target_os = "linux",
        any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "riscv64",
            target_arch = "arm",
        )
    )
))]
fn tune_unix_sockbufs(stream: &TcpStream, sockbuf_bytes: usize) {
    use std::ffi::{c_int, c_void};
    use std::os::unix::io::AsRawFd;

    #[cfg(target_os = "linux")]
    const SOL_SOCKET_VAL: c_int = 1;
    #[cfg(target_os = "linux")]
    const SO_SNDBUF_VAL: c_int = 7;
    #[cfg(target_os = "linux")]
    const SO_RCVBUF_VAL: c_int = 8;

    #[cfg(not(target_os = "linux"))]
    const SOL_SOCKET_VAL: c_int = 0xffff;
    #[cfg(not(target_os = "linux"))]
    const SO_SNDBUF_VAL: c_int = 0x1001;
    #[cfg(not(target_os = "linux"))]
    const SO_RCVBUF_VAL: c_int = 0x1002;

    unsafe extern "C" {
        fn setsockopt(
            socket: c_int,
            level: c_int,
            option_name: c_int,
            option_value: *const c_void,
            option_len: u32,
        ) -> c_int;
    }

    let fd = stream.as_raw_fd();
    let target = sockbuf_bytes.clamp(64 * 1024, i32::MAX as usize);
    let candidates = [
        target,
        target.min(2 * 1024 * 1024),
        target.min(1024 * 1024),
        target.min(512 * 1024),
    ];
    for opt in [SO_SNDBUF_VAL, SO_RCVBUF_VAL] {
        for &sz in &candidates {
            let val = sz as c_int;
            let rc = unsafe {
                setsockopt(
                    fd,
                    SOL_SOCKET_VAL,
                    opt,
                    (&val as *const c_int).cast::<c_void>(),
                    std::mem::size_of::<c_int>() as u32,
                )
            };
            if rc == 0 {
                break;
            }
        }
    }
    #[cfg(target_os = "linux")]
    {
        const IPPROTO_TCP_VAL: c_int = 6;
        const TCP_QUICKACK_VAL: c_int = 12;
        const SO_BUSY_POLL_VAL: c_int = 46;
        let one: c_int = 1;
        let _ = unsafe {
            setsockopt(
                fd,
                IPPROTO_TCP_VAL,
                TCP_QUICKACK_VAL,
                (&one as *const c_int).cast::<c_void>(),
                std::mem::size_of::<c_int>() as u32,
            )
        };
        if let Some(us) = std::env::var("RLX_TCP_BUSY_POLL_US")
            .ok()
            .and_then(|v| v.trim().parse::<c_int>().ok())
            .filter(|&us| us > 0)
        {
            let _ = unsafe {
                setsockopt(
                    fd,
                    SOL_SOCKET_VAL,
                    SO_BUSY_POLL_VAL,
                    (&us as *const c_int).cast::<c_void>(),
                    std::mem::size_of::<c_int>() as u32,
                )
            };
        }
    }
}

#[cfg(not(any(
    target_os = "macos",
    target_os = "ios",
    target_os = "freebsd",
    target_os = "netbsd",
    target_os = "openbsd",
    target_os = "dragonfly",
    all(
        target_os = "linux",
        any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "riscv64",
            target_arch = "arm",
        )
    )
)))]
fn tune_unix_sockbufs(_stream: &TcpStream, _sockbuf_bytes: usize) {}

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

/// Frame kind inside the `RLXSNAP2` streaming session protocol.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DirectChunkKind {
    Chunk,
    EndOfSession,
}

/// Decoded `RLXSNAP2` streaming frame header (wire-identical to `rlx_distributed::session_fabric`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DirectChunkHeader {
    pub kind: DirectChunkKind,
    pub flags: u8,
    pub model_id: String,
    pub session_id: u64,
    pub chunk_idx: u32,
    pub total_chunks: u32,
    pub payload_len: u64,
    pub checksum: u64,
}

/// One decoded `RLXSNAP2` frame (`Chunk` with payload or `EndOfSession`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DirectChunkFrame {
    pub header: DirectChunkHeader,
    pub payload: Vec<u8>,
}

/// Complete integrity-verified session reassembled from `RLXSNAP2` chunks + `END_OF_SESSION`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DirectStreamSession {
    pub model_id: String,
    pub session_id: u64,
    pub total_chunks: u32,
    pub checksum: u64,
    pub payload: Vec<u8>,
}

/// Parsed push destination URL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PushTarget {
    RlxSnap {
        host_port: String,
        model: String,
    },
    RlxSnap2 {
        host_port: String,
        model: String,
    },
    RlxRdma {
        host_port: String,
        model: String,
    },
    Http {
        host_port: String,
        path_and_query: String,
    },
}

fn parse_rlxsnap_host_and_model(
    raw: &str,
    rest: &str,
    scheme: &str,
    default_model: &str,
) -> Result<(String, String)> {
    let (host_port, path) = match rest.split_once('/') {
        Some((hp, p)) => (hp.trim(), p.trim().trim_start_matches('/')),
        None => (rest.trim(), ""),
    };
    if host_port.is_empty() || !host_port.contains(':') {
        bail!("invalid {scheme} target {raw:?}: expected {scheme}://host:port[/model]");
    }
    let model = if path.is_empty() {
        default_model.to_string()
    } else {
        path.to_string()
    };
    Ok((host_port.to_string(), model))
}

pub fn parse_push_target(raw: &str, default_model: &str) -> Result<PushTarget> {
    let s = raw.trim();
    if let Some(rest) = s.strip_prefix("rlxrdma://") {
        let (host_port, model) =
            parse_rlxsnap_host_and_model(raw, rest, "rlxrdma", default_model)?;
        return Ok(PushTarget::RlxRdma { host_port, model });
    }
    if let Some(rest) = s.strip_prefix("rlxsnap2://") {
        let (host_port, model) =
            parse_rlxsnap_host_and_model(raw, rest, "rlxsnap2", default_model)?;
        return Ok(PushTarget::RlxSnap2 { host_port, model });
    }
    if let Some(rest) = s.strip_prefix("rlxsnap://") {
        let (host_port, model) =
            parse_rlxsnap_host_and_model(raw, rest, "rlxsnap", default_model)?;
        return Ok(PushTarget::RlxSnap { host_port, model });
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
    bail!(
        "unsupported push target scheme {raw:?}; expected rlxrdma://, rlxsnap://, rlxsnap2://, or http://"
    )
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

// ── RLXSNAP2: Streaming Chunked / Pipelined Layer-Overlap Framing ───────────

fn encode_rlxsnap2_header(
    kind: u8,
    flags: u8,
    mbytes: &[u8],
    session_id: u64,
    chunk_idx: u32,
    total_chunks: u32,
    payload_len: u64,
    checksum: u64,
) -> Vec<u8> {
    let mut hdr = Vec::with_capacity(8 + RLXSNAP2_FIXED_HDR_AFTER_MAGIC + mbytes.len());
    hdr.extend_from_slice(RLXSNAP2_MAGIC);
    hdr.push(kind);
    hdr.push(flags);
    hdr.extend_from_slice(&(mbytes.len() as u16).to_le_bytes());
    hdr.extend_from_slice(&session_id.to_le_bytes());
    hdr.extend_from_slice(&chunk_idx.to_le_bytes());
    hdr.extend_from_slice(&total_chunks.to_le_bytes());
    hdr.extend_from_slice(&payload_len.to_le_bytes());
    hdr.extend_from_slice(&checksum.to_le_bytes());
    hdr.extend_from_slice(mbytes);
    hdr
}

fn write_chunk_frame_raw_flags<W: Write>(
    w: &mut W,
    model_id: &str,
    session_id: u64,
    chunk_idx: u32,
    total_chunks: u32,
    payload: &[u8],
    flags: u8,
) -> io::Result<u64> {
    let mbytes = model_id.as_bytes();
    if mbytes.is_empty() || mbytes.len() > MAX_MODEL_ID_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("invalid model_id length {}", mbytes.len()),
        ));
    }
    if total_chunks > MAX_STREAM_CHUNKS {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("RLXSNAP2 total_chunks {total_chunks} exceeds cap {MAX_STREAM_CHUNKS}"),
        ));
    }
    if payload.len() > MAX_CHUNK_PAYLOAD_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "RLXSNAP2 chunk payload {} exceeds cap {MAX_CHUNK_PAYLOAD_BYTES}",
                payload.len()
            ),
        ));
    }
    let no_csum = (flags & RLXSNAP2_FLAG_NO_CSUM) != 0;
    let csum = if no_csum { 0 } else { fnv1a_64(payload) };
    let hdr = encode_rlxsnap2_header(
        RLXSNAP2_KIND_CHUNK,
        flags,
        mbytes,
        session_id,
        chunk_idx,
        total_chunks,
        payload.len() as u64,
        csum,
    );
    if payload.len() <= COALESCE_WRITE_MAX {
        let mut combined = Vec::with_capacity(hdr.len() + payload.len());
        combined.extend_from_slice(&hdr);
        combined.extend_from_slice(payload);
        w.write_all(&combined)?;
    } else {
        let mut h_off = 0usize;
        let mut p_off = 0usize;
        while h_off < hdr.len() || p_off < payload.len() {
            let n = if h_off < hdr.len() {
                let bufs = [
                    io::IoSlice::new(&hdr[h_off..]),
                    io::IoSlice::new(&payload[p_off..]),
                ];
                w.write_vectored(&bufs)?
            } else {
                w.write(&payload[p_off..])?
            };
            if n == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "write zero sending RLXSNAP2 chunk",
                ));
            }
            let h_rem = hdr.len() - h_off;
            if n < h_rem {
                h_off += n;
            } else {
                h_off = hdr.len();
                p_off += n - h_rem;
            }
        }
    }
    w.flush()?;
    Ok(csum)
}

pub fn write_chunk_frame_with_flags<W: Write>(
    w: &mut W,
    model_id: &str,
    session_id: u64,
    chunk_idx: u32,
    total_chunks: u32,
    payload: &[u8],
    no_csum: bool,
) -> io::Result<u64> {
    let flags = if no_csum { RLXSNAP2_FLAG_NO_CSUM } else { 0 };
    write_chunk_frame_raw_flags(
        w,
        model_id,
        session_id,
        chunk_idx,
        total_chunks,
        payload,
        flags,
    )
}

pub fn write_chunk_frame<W: Write>(
    w: &mut W,
    model_id: &str,
    session_id: u64,
    chunk_idx: u32,
    total_chunks: u32,
    payload: &[u8],
) -> io::Result<u64> {
    write_chunk_frame_with_flags(
        w,
        model_id,
        session_id,
        chunk_idx,
        total_chunks,
        payload,
        false,
    )
}

fn write_end_of_session_frame_raw_flags<W: Write>(
    w: &mut W,
    model_id: &str,
    session_id: u64,
    total_chunks: u32,
    total_bytes: u64,
    session_checksum: u64,
    flags: u8,
) -> io::Result<()> {
    let mbytes = model_id.as_bytes();
    if mbytes.is_empty() || mbytes.len() > MAX_MODEL_ID_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("invalid model_id length {}", mbytes.len()),
        ));
    }
    if total_chunks > MAX_STREAM_CHUNKS {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("RLXSNAP2 total_chunks {total_chunks} exceeds cap {MAX_STREAM_CHUNKS}"),
        ));
    }
    if total_bytes > MAX_SNAPSHOT_BYTES as u64 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("RLXSNAP2 total_bytes {total_bytes} exceeds cap {MAX_SNAPSHOT_BYTES}"),
        ));
    }
    let hdr = encode_rlxsnap2_header(
        RLXSNAP2_KIND_END_OF_SESSION,
        flags,
        mbytes,
        session_id,
        total_chunks,
        total_chunks,
        total_bytes,
        session_checksum,
    );
    w.write_all(&hdr)?;
    w.flush()
}

pub fn write_end_of_session_frame_with_flags<W: Write>(
    w: &mut W,
    model_id: &str,
    session_id: u64,
    total_chunks: u32,
    total_bytes: u64,
    session_checksum: u64,
    no_csum: bool,
) -> io::Result<()> {
    let flags = if no_csum { RLXSNAP2_FLAG_NO_CSUM } else { 0 };
    write_end_of_session_frame_raw_flags(
        w,
        model_id,
        session_id,
        total_chunks,
        total_bytes,
        session_checksum,
        flags,
    )
}

pub fn write_end_of_session_frame<W: Write>(
    w: &mut W,
    model_id: &str,
    session_id: u64,
    total_chunks: u32,
    total_bytes: u64,
    session_checksum: u64,
) -> io::Result<()> {
    write_end_of_session_frame_with_flags(
        w,
        model_id,
        session_id,
        total_chunks,
        total_bytes,
        session_checksum,
        false,
    )
}

pub fn read_chunk_frame_after_magic<R: Read>(r: &mut R) -> io::Result<DirectChunkFrame> {
    let mut fixed = [0u8; RLXSNAP2_FIXED_HDR_AFTER_MAGIC];
    r.read_exact(&mut fixed)?;
    let kind = match fixed[0] {
        RLXSNAP2_KIND_CHUNK => DirectChunkKind::Chunk,
        RLXSNAP2_KIND_END_OF_SESSION => DirectChunkKind::EndOfSession,
        other => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unknown RLXSNAP2 frame kind 0x{other:02x}"),
            ));
        }
    };
    let flags = fixed[1];
    if flags & !RLXSNAP2_KNOWN_FLAGS != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unsupported RLXSNAP2 header flags 0x{flags:02x}"),
        ));
    }
    let no_csum = (flags & RLXSNAP2_FLAG_NO_CSUM) != 0;
    let mlen = u16::from_le_bytes([fixed[2], fixed[3]]) as usize;
    if mlen == 0 || mlen > MAX_MODEL_ID_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid RLXSNAP2 model_id length {mlen}"),
        ));
    }
    let session_id = u64::from_le_bytes(fixed[4..12].try_into().unwrap());
    let chunk_idx = u32::from_le_bytes(fixed[12..16].try_into().unwrap());
    let total_chunks = u32::from_le_bytes(fixed[16..20].try_into().unwrap());
    let payload_len = u64::from_le_bytes(fixed[20..28].try_into().unwrap());
    let checksum = u64::from_le_bytes(fixed[28..36].try_into().unwrap());

    if total_chunks > MAX_STREAM_CHUNKS {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("RLXSNAP2 total_chunks {total_chunks} exceeds limit {MAX_STREAM_CHUNKS}"),
        ));
    }

    let mut mbuf = vec![0u8; mlen];
    r.read_exact(&mut mbuf)?;
    let model_id = String::from_utf8(mbuf)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("model_id utf8: {e}")))?;

    let payload = match kind {
        DirectChunkKind::Chunk => {
            let plen = usize::try_from(payload_len).map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("RLXSNAP2 chunk payload length {payload_len} overflows usize"),
                )
            })?;
            if plen > MAX_CHUNK_PAYLOAD_BYTES {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "RLXSNAP2 chunk payload length {plen} exceeds limit {MAX_CHUNK_PAYLOAD_BYTES}"
                    ),
                ));
            }
            let mut buf = vec![0u8; plen];
            r.read_exact(&mut buf)?;
            if !no_csum {
                let got = fnv1a_64(&buf);
                if got != checksum {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "RLXSNAP2 chunk {chunk_idx} checksum mismatch: want 0x{checksum:016x}, got 0x{got:016x}"
                        ),
                    ));
                }
            }
            buf
        }
        DirectChunkKind::EndOfSession => {
            if payload_len > MAX_SNAPSHOT_BYTES as u64 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "RLXSNAP2 END_OF_SESSION payload_len {payload_len} exceeds limit {MAX_SNAPSHOT_BYTES}"
                    ),
                ));
            }
            Vec::new()
        }
    };

    Ok(DirectChunkFrame {
        header: DirectChunkHeader {
            kind,
            flags,
            model_id,
            session_id,
            chunk_idx,
            total_chunks,
            payload_len,
            checksum,
        },
        payload,
    })
}

pub fn read_chunk_frame<R: Read>(r: &mut R) -> io::Result<DirectChunkFrame> {
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != RLXSNAP2_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("bad RLXSNAP2 magic: {magic:?}"),
        ));
    }
    read_chunk_frame_after_magic(r)
}

/// Pipelined streaming `RLXSNAP2` sender (layer-overlap ready).
pub struct ChunkedSnapshotSender<W: Write> {
    writer: W,
    model_id: String,
    session_id: u64,
    total_chunks_hint: u32,
    next_chunk_idx: u32,
    total_bytes: u64,
    running_checksum: u64,
    no_csum: bool,
    taps_preseed: bool,
}

impl<W: Write> ChunkedSnapshotSender<W> {
    pub fn new(
        writer: W,
        model_id: impl Into<String>,
        session_id: u64,
        total_chunks_hint: u32,
    ) -> io::Result<Self> {
        let model_id = model_id.into();
        if model_id.is_empty() || model_id.len() > MAX_MODEL_ID_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("invalid model_id length {}", model_id.len()),
            ));
        }
        if total_chunks_hint > MAX_STREAM_CHUNKS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "RLXSNAP2 total_chunks_hint {total_chunks_hint} exceeds cap {MAX_STREAM_CHUNKS}"
                ),
            ));
        }
        Ok(Self {
            writer,
            model_id,
            session_id,
            total_chunks_hint,
            next_chunk_idx: 0,
            total_bytes: 0,
            running_checksum: FNV1A_64_OFFSET_BASIS,
            no_csum: false,
            taps_preseed: false,
        })
    }

    pub fn with_no_csum(mut self, no_csum: bool) -> Self {
        self.no_csum = no_csum;
        if no_csum {
            self.running_checksum = 0;
        }
        self
    }

    pub fn with_taps_preseed(mut self, taps_preseed: bool) -> Self {
        self.taps_preseed = taps_preseed;
        self
    }

    fn flags(&self) -> u8 {
        let mut f = 0u8;
        if self.no_csum {
            f |= RLXSNAP2_FLAG_NO_CSUM;
        }
        if self.taps_preseed {
            f |= RLXSNAP2_FLAG_TAPS_PRESEED;
        }
        f
    }

    pub fn send_chunk(&mut self, payload: &[u8]) -> io::Result<u64> {
        if self.next_chunk_idx >= MAX_STREAM_CHUNKS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("RLXSNAP2 chunk count exceeds cap {MAX_STREAM_CHUNKS}"),
            ));
        }
        if self.total_chunks_hint > 0 && self.next_chunk_idx >= self.total_chunks_hint {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "RLXSNAP2 chunk_idx {} exceeds total_chunks_hint {}",
                    self.next_chunk_idx, self.total_chunks_hint
                ),
            ));
        }
        let next_total = self
            .total_bytes
            .checked_add(payload.len() as u64)
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "RLXSNAP2 total_bytes overflow")
            })?;
        if next_total > MAX_SNAPSHOT_BYTES as u64 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("RLXSNAP2 total session size {next_total} exceeds cap {MAX_SNAPSHOT_BYTES}"),
            ));
        }
        let flags = self.flags();
        let csum = write_chunk_frame_raw_flags(
            &mut self.writer,
            &self.model_id,
            self.session_id,
            self.next_chunk_idx,
            self.total_chunks_hint,
            payload,
            flags,
        )?;
        if !self.no_csum {
            self.running_checksum = fnv1a_64_update(self.running_checksum, payload);
        }
        self.total_bytes = next_total;
        self.next_chunk_idx += 1;
        Ok(csum)
    }

    pub fn send_sliced(&mut self, full_payload: &[u8], chunk_size: usize) -> io::Result<u32> {
        if chunk_size == 0 || chunk_size > MAX_CHUNK_PAYLOAD_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("invalid RLXSNAP2 chunk_size {chunk_size}"),
            ));
        }
        for slice in full_payload.chunks(chunk_size) {
            self.send_chunk(slice)?;
        }
        Ok(self.next_chunk_idx)
    }

    pub fn finish(mut self) -> io::Result<(W, u32, u64)> {
        if self.total_chunks_hint > 0 && self.next_chunk_idx != self.total_chunks_hint {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "RLXSNAP2 sent {} chunks, expected total_chunks_hint {}",
                    self.next_chunk_idx, self.total_chunks_hint
                ),
            ));
        }
        let flags = self.flags();
        write_end_of_session_frame_raw_flags(
            &mut self.writer,
            &self.model_id,
            self.session_id,
            self.next_chunk_idx,
            self.total_bytes,
            self.running_checksum,
            flags,
        )?;
        Ok((self.writer, self.next_chunk_idx, self.running_checksum))
    }
}

/// Stateful streaming `RLXSNAP2` receiver and integrity verifier.
#[derive(Debug)]
pub struct ChunkedSnapshotReceiver {
    started: bool,
    model_id: String,
    session_id: u64,
    expected_total_chunks: Option<u32>,
    next_chunk_idx: u32,
    running_checksum: u64,
    assembled: Vec<u8>,
}

impl Default for ChunkedSnapshotReceiver {
    fn default() -> Self {
        Self::new()
    }
}

impl ChunkedSnapshotReceiver {
    pub fn new() -> Self {
        Self {
            started: false,
            model_id: String::new(),
            session_id: 0,
            expected_total_chunks: None,
            next_chunk_idx: 0,
            running_checksum: FNV1A_64_OFFSET_BASIS,
            assembled: Vec::new(),
        }
    }

    fn reset(&mut self) {
        self.started = false;
        self.model_id.clear();
        self.session_id = 0;
        self.expected_total_chunks = None;
        self.next_chunk_idx = 0;
        self.running_checksum = FNV1A_64_OFFSET_BASIS;
        self.assembled.clear();
    }

    pub fn feed_frame(
        &mut self,
        frame: DirectChunkFrame,
    ) -> io::Result<Option<DirectStreamSession>> {
        let hdr = frame.header;
        if hdr.flags & !RLXSNAP2_KNOWN_FLAGS != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported RLXSNAP2 header flags 0x{:02x}", hdr.flags),
            ));
        }
        let no_csum = (hdr.flags & RLXSNAP2_FLAG_NO_CSUM) != 0;
        match hdr.kind {
            DirectChunkKind::Chunk => {
                if !self.started {
                    self.started = true;
                    self.model_id = hdr.model_id;
                    self.session_id = hdr.session_id;
                    if hdr.total_chunks > 0 {
                        self.expected_total_chunks = Some(hdr.total_chunks);
                    }
                } else {
                    if hdr.session_id != self.session_id {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "RLXSNAP2 session_id mismatch: active {}, got {}",
                                self.session_id, hdr.session_id
                            ),
                        ));
                    }
                    if hdr.model_id != self.model_id {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "RLXSNAP2 model_id mismatch: active {:?}, got {:?}",
                                self.model_id, hdr.model_id
                            ),
                        ));
                    }
                    if hdr.total_chunks > 0 {
                        if let Some(exp) = self.expected_total_chunks
                            && exp != hdr.total_chunks
                        {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                format!(
                                    "RLXSNAP2 total_chunks mismatch: active {exp}, got {}",
                                    hdr.total_chunks
                                ),
                            ));
                        }
                        self.expected_total_chunks = Some(hdr.total_chunks);
                    }
                }
                if hdr.chunk_idx != self.next_chunk_idx {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "RLXSNAP2 out-of-order chunk_idx: expected {}, got {}",
                            self.next_chunk_idx, hdr.chunk_idx
                        ),
                    ));
                }
                if let Some(exp) = self.expected_total_chunks
                    && hdr.chunk_idx >= exp
                {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("RLXSNAP2 chunk_idx {} >= total_chunks {exp}", hdr.chunk_idx),
                    ));
                }
                if self.next_chunk_idx >= MAX_STREAM_CHUNKS {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("RLXSNAP2 chunk count exceeds limit {MAX_STREAM_CHUNKS}"),
                    ));
                }
                if frame.payload.len() as u64 != hdr.payload_len {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "RLXSNAP2 chunk {} length mismatch: header {}, actual {}",
                            hdr.chunk_idx,
                            hdr.payload_len,
                            frame.payload.len()
                        ),
                    ));
                }
                if !no_csum {
                    let got_csum = fnv1a_64(&frame.payload);
                    if got_csum != hdr.checksum {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "RLXSNAP2 chunk {} checksum mismatch: want 0x{:016x}, got 0x{got_csum:016x}",
                                hdr.chunk_idx, hdr.checksum
                            ),
                        ));
                    }
                }
                let next_len = self
                    .assembled
                    .len()
                    .checked_add(frame.payload.len())
                    .ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::InvalidData,
                            "RLXSNAP2 assembled size overflow",
                        )
                    })?;
                if next_len > MAX_SNAPSHOT_BYTES {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "RLXSNAP2 assembled session size {next_len} exceeds limit {MAX_SNAPSHOT_BYTES}"
                        ),
                    ));
                }
                if !no_csum {
                    self.running_checksum = fnv1a_64_update(self.running_checksum, &frame.payload);
                } else {
                    self.running_checksum = 0;
                }
                self.assembled.extend_from_slice(&frame.payload);
                self.next_chunk_idx += 1;
                Ok(None)
            }
            DirectChunkKind::EndOfSession => {
                if !self.started {
                    if hdr.total_chunks != 0 || hdr.payload_len != 0 {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "RLXSNAP2 END_OF_SESSION arrived before chunks (declared total_chunks={}, payload_len={})",
                                hdr.total_chunks, hdr.payload_len
                            ),
                        ));
                    }
                    self.model_id = hdr.model_id;
                    self.session_id = hdr.session_id;
                } else {
                    if hdr.session_id != self.session_id {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "RLXSNAP2 END_OF_SESSION session_id mismatch: active {}, got {}",
                                self.session_id, hdr.session_id
                            ),
                        ));
                    }
                    if hdr.model_id != self.model_id {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "RLXSNAP2 END_OF_SESSION model_id mismatch: active {:?}, got {:?}",
                                self.model_id, hdr.model_id
                            ),
                        ));
                    }
                    if let Some(exp) = self.expected_total_chunks
                        && exp != hdr.total_chunks
                    {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "RLXSNAP2 END_OF_SESSION total_chunks mismatch: declared {exp}, commit {}",
                                hdr.total_chunks
                            ),
                        ));
                    }
                }
                if hdr.total_chunks != self.next_chunk_idx {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "RLXSNAP2 END_OF_SESSION chunk count mismatch: received {}, commit {}",
                            self.next_chunk_idx, hdr.total_chunks
                        ),
                    ));
                }
                if hdr.payload_len != self.assembled.len() as u64 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "RLXSNAP2 END_OF_SESSION byte length mismatch: received {}, commit {}",
                            self.assembled.len(),
                            hdr.payload_len
                        ),
                    ));
                }
                if !no_csum && hdr.checksum != self.running_checksum {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "RLXSNAP2 END_OF_SESSION session checksum mismatch: want 0x{:016x}, got 0x{:016x}",
                            hdr.checksum, self.running_checksum
                        ),
                    ));
                }
                let session = DirectStreamSession {
                    model_id: std::mem::take(&mut self.model_id),
                    session_id: self.session_id,
                    total_chunks: self.next_chunk_idx,
                    checksum: self.running_checksum,
                    payload: std::mem::take(&mut self.assembled),
                };
                self.reset();
                Ok(Some(session))
            }
        }
    }

    /// Zero-copy streaming receive directly into a caller-owned reusable `out` buffer
    /// (avoids per-chunk `Vec<u8>` allocs and `extend_from_slice` copies).
    /// Returns `(model_id, session_id, total_chunks, checksum, total_bytes, flags)`.
    pub fn receive_from_into_with_flags<R: Read>(
        r: &mut R,
        first_magic_consumed: bool,
        out: &mut Vec<u8>,
    ) -> io::Result<(String, u64, u32, u64, usize, u8)> {
        let mut first = first_magic_consumed;
        let mut started = false;
        let mut model_id = String::new();
        let mut session_id = 0u64;
        let mut expected_total_chunks: Option<u32> = None;
        let mut next_chunk_idx = 0u32;
        let mut running_checksum = FNV1A_64_OFFSET_BASIS;
        let mut pos = 0usize;
        let mut session_flags = 0u8;
        let mut mbuf = Vec::with_capacity(64);
        loop {
            if first {
                first = false;
            } else {
                let mut magic = [0u8; 8];
                r.read_exact(&mut magic)?;
                if &magic != RLXSNAP2_MAGIC {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("bad RLXSNAP2 magic: {magic:?}"),
                    ));
                }
            }
            let mut fixed = [0u8; RLXSNAP2_FIXED_HDR_AFTER_MAGIC];
            r.read_exact(&mut fixed)?;
            let kind = match fixed[0] {
                RLXSNAP2_KIND_CHUNK => DirectChunkKind::Chunk,
                RLXSNAP2_KIND_END_OF_SESSION => DirectChunkKind::EndOfSession,
                other => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("unknown RLXSNAP2 frame kind 0x{other:02x}"),
                    ));
                }
            };
            let flags = fixed[1];
            if flags & !RLXSNAP2_KNOWN_FLAGS != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("unsupported RLXSNAP2 header flags 0x{flags:02x}"),
                ));
            }
            let no_csum = (flags & RLXSNAP2_FLAG_NO_CSUM) != 0;
            session_flags |= flags;
            let mlen = u16::from_le_bytes([fixed[2], fixed[3]]) as usize;
            if mlen == 0 || mlen > MAX_MODEL_ID_BYTES {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("invalid RLXSNAP2 model_id length {mlen}"),
                ));
            }
            let sid = u64::from_le_bytes(fixed[4..12].try_into().unwrap());
            let chunk_idx = u32::from_le_bytes(fixed[12..16].try_into().unwrap());
            let total_chunks = u32::from_le_bytes(fixed[16..20].try_into().unwrap());
            let payload_len = u64::from_le_bytes(fixed[20..28].try_into().unwrap());
            let checksum = u64::from_le_bytes(fixed[28..36].try_into().unwrap());
            if total_chunks > MAX_STREAM_CHUNKS {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("RLXSNAP2 total_chunks {total_chunks} exceeds limit {MAX_STREAM_CHUNKS}"),
                ));
            }
            mbuf.resize(mlen, 0);
            r.read_exact(&mut mbuf)?;
            let frame_model = std::str::from_utf8(&mbuf).map_err(|e| {
                io::Error::new(io::ErrorKind::InvalidData, format!("model_id utf8: {e}"))
            })?;
            match kind {
                DirectChunkKind::Chunk => {
                    let plen = usize::try_from(payload_len).map_err(|_| {
                        io::Error::new(io::ErrorKind::InvalidData, "RLXSNAP2 chunk len overflow")
                    })?;
                    if plen > MAX_CHUNK_PAYLOAD_BYTES {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("RLXSNAP2 chunk len {plen} exceeds cap"),
                        ));
                    }
                    if !started {
                        started = true;
                        model_id.clear();
                        model_id.push_str(frame_model);
                        session_id = sid;
                        if total_chunks > 0 {
                            expected_total_chunks = Some(total_chunks);
                        }
                        if no_csum {
                            running_checksum = 0;
                        }
                    } else if sid != session_id || frame_model != model_id {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "RLXSNAP2 session/model mismatch mid-stream",
                        ));
                    }
                    if chunk_idx != next_chunk_idx {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("RLXSNAP2 out-of-order chunk {chunk_idx} != {next_chunk_idx}"),
                        ));
                    }
                    let next_pos = pos.checked_add(plen).ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidData, "RLXSNAP2 size overflow")
                    })?;
                    if next_pos > MAX_SNAPSHOT_BYTES {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "RLXSNAP2 assembled session exceeds limit",
                        ));
                    }
                    if out.len() < next_pos {
                        out.resize(next_pos, 0);
                    }
                    r.read_exact(&mut out[pos..next_pos])?;
                    if !no_csum {
                        let got = fnv1a_64(&out[pos..next_pos]);
                        if got != checksum {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                format!("RLXSNAP2 chunk {chunk_idx} checksum mismatch"),
                            ));
                        }
                        running_checksum = fnv1a_64_update(running_checksum, &out[pos..next_pos]);
                    }
                    pos = next_pos;
                    next_chunk_idx += 1;
                }
                DirectChunkKind::EndOfSession => {
                    if !started {
                        if total_chunks != 0 || payload_len != 0 {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                "RLXSNAP2 END_OF_SESSION before chunks",
                            ));
                        }
                        model_id.push_str(frame_model);
                        session_id = sid;
                    } else if sid != session_id || frame_model != model_id {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "RLXSNAP2 END_OF_SESSION session/model mismatch",
                        ));
                    }
                    if let Some(exp) = expected_total_chunks
                        && exp != total_chunks
                    {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "RLXSNAP2 END_OF_SESSION total_chunks mismatch",
                        ));
                    }
                    if total_chunks != next_chunk_idx || payload_len != pos as u64 {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "RLXSNAP2 END_OF_SESSION count/bytes mismatch",
                        ));
                    }
                    if !no_csum && checksum != running_checksum {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "RLXSNAP2 END_OF_SESSION checksum mismatch",
                        ));
                    }
                    let csum_out = if no_csum { 0 } else { running_checksum };
                    return Ok((
                        model_id,
                        session_id,
                        next_chunk_idx,
                        csum_out,
                        pos,
                        session_flags,
                    ));
                }
            }
        }
    }

    /// Zero-copy streaming receive directly into a caller-owned reusable `out` buffer
    /// (avoids per-chunk `Vec<u8>` allocs and `extend_from_slice` copies).
    /// Returns `(model_id, session_id, total_chunks, checksum, total_bytes)`.
    pub fn receive_from_into<R: Read>(
        r: &mut R,
        first_magic_consumed: bool,
        out: &mut Vec<u8>,
    ) -> io::Result<(String, u64, u32, u64, usize)> {
        let (mid, sid, chunks, csum, n, _flags) =
            Self::receive_from_into_with_flags(r, first_magic_consumed, out)?;
        Ok((mid, sid, chunks, csum, n))
    }

    pub fn receive_from_after_first_magic<R: Read>(r: &mut R) -> io::Result<DirectStreamSession> {
        let mut rx = Self::new();
        let mut first = true;
        loop {
            let frame = if first {
                first = false;
                read_chunk_frame_after_magic(r)?
            } else {
                read_chunk_frame(r)?
            };
            if let Some(session) = rx.feed_frame(frame)? {
                return Ok(session);
            }
        }
    }
}

/// Shared registry + persistent keep-alive peer connection pool (`TCP_NODELAY` +
/// 4 MiB `SO_SNDBUF`/`SO_RCVBUF`).
pub struct PushServerState {
    engines: HashMap<String, Arc<dyn Engine>>,
    default_model: String,
    peer_pool: Mutex<HashMap<String, Vec<TcpStream>>>,
    rdma_pool: Mutex<HashMap<String, crate::rdma::PersistentRdmaClient>>,
    export_wire_buf: Mutex<Vec<u8>>,
    taps_wire_buf: Mutex<Vec<u8>>,
    next_session_id: AtomicU64,
    rdma_cfg: crate::rdma::RdmaConfig,
}

impl PushServerState {
    pub fn new(engines: HashMap<String, Arc<dyn Engine>>, default_model: String) -> Self {
        Self::new_with_rdma(engines, default_model, crate::rdma::RdmaConfig::default())
    }

    pub fn new_with_rdma(
        engines: HashMap<String, Arc<dyn Engine>>,
        default_model: String,
        rdma_cfg: crate::rdma::RdmaConfig,
    ) -> Self {
        Self {
            engines,
            default_model,
            peer_pool: Mutex::new(HashMap::new()),
            rdma_pool: Mutex::new(HashMap::new()),
            export_wire_buf: Mutex::new(Vec::new()),
            taps_wire_buf: Mutex::new(Vec::new()),
            next_session_id: AtomicU64::new(1),
            rdma_cfg,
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

    fn pop_pooled_stream(&self, host_port: &str) -> Option<TcpStream> {
        self.peer_pool
            .lock()
            .unwrap()
            .get_mut(host_port)
            .and_then(Vec::pop)
    }

    fn checkin_pooled_stream(&self, host_port: &str, stream: TcpStream) {
        let mut pool = self.peer_pool.lock().unwrap();
        let bucket = pool.entry(host_port.to_string()).or_default();
        if bucket.len() < MAX_IDLE_PEERS_PER_HOST {
            bucket.push(stream);
        }
    }

    fn connect_tuned_stream(host_port: &str, scheme: &str) -> Result<TcpStream> {
        let stream = TcpStream::connect(host_port)
            .with_context(|| format!("connecting {scheme}://{host_port}"))?;
        tune_tcp_stream(&stream, DEFAULT_TCP_SOCKBUF_BYTES);
        let _ = stream.set_read_timeout(Some(Duration::from_secs(120)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(120)));
        Ok(stream)
    }

    fn push_rlxrdma2_persistent(
        &self,
        host_port: &str,
        model: &str,
        wire: &[u8],
    ) -> Result<crate::rdma::RdmaPushReceipt> {
        let mut pooled = {
            let mut map = self.rdma_pool.lock().unwrap();
            map.remove(host_port)
        };
        if let Some(mut client) = pooled.take() {
            match client.send_push(model, "{}", wire) {
                Ok(rcp) => {
                    self.rdma_pool
                        .lock()
                        .unwrap()
                        .insert(host_port.to_owned(), client);
                    return Ok(rcp);
                }
                Err(_) => {
                    // Drop stale persistent QP and establish a fresh RDMA connection once.
                }
            }
        }
        let mut client = crate::rdma::PersistentRdmaClient::connect_with_magic(
            host_port,
            crate::rdma::RLXRDMA2_MAGIC,
            "persistent_push",
            model,
            &self.rdma_cfg,
        )?;
        let rcp = client.send_push(model, "{}", wire)?;
        self.rdma_pool
            .lock()
            .unwrap()
            .insert(host_port.to_owned(), client);
        Ok(rcp)
    }

    fn push_rlxrdma2_persistent_pipelined(
        &self,
        host_port: &str,
        model: &str,
        taps_wire: &[u8],
        eng: &Arc<dyn Engine>,
        fmt: SnapshotWireFormat,
        main_buf: &mut Vec<u8>,
    ) -> Result<(crate::rdma::RdmaPushReceipt, usize, f64, u64)> {
        let mut pooled = {
            let mut map = self.rdma_pool.lock().unwrap();
            map.remove(host_port)
        };
        let mut active_client = None;
        let mut stage1_info = None;
        if let Some(mut client) = pooled.take() {
            match client.send_push_only(model, r#"{"stage":"taps_preseed"}"#, taps_wire) {
                Ok(info) => {
                    stage1_info = Some(info);
                    active_client = Some(client);
                }
                Err(_) => {
                    // Drop stale persistent QP and establish a fresh RDMA connection once.
                }
            }
        }
        let mut client = match active_client {
            Some(c) => c,
            None => crate::rdma::PersistentRdmaClient::connect_with_magic(
                host_port,
                crate::rdma::RLXRDMA2_MAGIC,
                "persistent_push",
                model,
                &self.rdma_cfg,
            )?,
        };
        let (stage1_reused, t1_ms) = match stage1_info {
            Some(info) => info,
            None => client.send_push_only(model, r#"{"stage":"taps_preseed"}"#, taps_wire)?,
        };
        let t_exp2 = Instant::now();
        let main_len = eng.export_session_wire_without_taps_into(fmt, main_buf)?;
        let exp2_ms = t_exp2.elapsed().as_secs_f64() * 1e3;
        let main_wire = &main_buf[..main_len];
        let csum = if rdma_wire_csum_enabled() {
            fnv1a_64(main_wire)
        } else {
            0u64
        };
        let (_, t2_ms) =
            client.send_push_only(model, r#"{"stage":"main_after_taps"}"#, main_wire)?;
        let rcp = client.recv_push_receipt(stage1_reused, t1_ms + t2_ms)?;
        if rcp.ok {
            self.rdma_pool
                .lock()
                .unwrap()
                .insert(host_port.to_owned(), client);
        }
        Ok((rcp, main_len, exp2_ms, csum))
    }

    fn push_rlxsnap_once(
        &self,
        host_port: &str,
        remote_model: &str,
        wire: &[u8],
    ) -> Result<(DirectSnapAck, u64)> {
        if let Some(mut stream) = self.pop_pooled_stream(host_port)
            && let Ok(csum) = write_snap_frame(&mut stream, remote_model, wire)
            && let Ok(ack) = read_snap_ack(&mut stream)
        {
            self.checkin_pooled_stream(host_port, stream);
            return Ok((ack, csum));
        }
        let mut stream = Self::connect_tuned_stream(host_port, "rlxsnap")?;
        let csum = write_snap_frame(&mut stream, remote_model, wire)
            .with_context(|| format!("sending RLXSNAP1 frame to {host_port}"))?;
        let ack = read_snap_ack(&mut stream)
            .with_context(|| format!("reading RLXACK01 from {host_port}"))?;
        self.checkin_pooled_stream(host_port, stream);
        Ok((ack, csum))
    }

    fn push_rlxsnap2_once(
        &self,
        host_port: &str,
        remote_model: &str,
        wire: &[u8],
        session_id_opt: Option<u64>,
        chunk_bytes: usize,
    ) -> Result<(DirectSnapAck, u64, u32, u64)> {
        if chunk_bytes == 0 || chunk_bytes > MAX_CHUNK_PAYLOAD_BYTES {
            bail!("invalid chunk_bytes {chunk_bytes}; expected 1..={MAX_CHUNK_PAYLOAD_BYTES}");
        }
        let session_id = match session_id_opt {
            Some(sid) if sid > 0 => sid,
            _ => self.next_session_id.fetch_add(1, Ordering::Relaxed),
        };
        let total_chunks = if wire.is_empty() {
            0u32
        } else {
            u32::try_from(wire.len().div_ceil(chunk_bytes))
                .context("RLXSNAP2 chunk count overflows u32")?
        };
        if remote_model.is_empty() || remote_model.len() > MAX_MODEL_ID_BYTES {
            bail!("invalid remote model_id length {}", remote_model.len());
        }
        if total_chunks > MAX_STREAM_CHUNKS {
            bail!("RLXSNAP2 total_chunks {total_chunks} exceeds cap {MAX_STREAM_CHUNKS}");
        }
        let no_csum = snap_skip_csum_default();
        if let Some(cached) = self.pop_pooled_stream(host_port)
            && let Ok(mut sender) =
                ChunkedSnapshotSender::new(cached, remote_model, session_id, total_chunks)
                    .map(|s| s.with_no_csum(no_csum))
            && sender.send_sliced(wire, chunk_bytes).is_ok()
            && let Ok((mut stream, sent_chunks, csum)) = sender.finish()
            && let Ok(ack) = read_snap_ack(&mut stream)
        {
            self.checkin_pooled_stream(host_port, stream);
            return Ok((ack, session_id, sent_chunks, csum));
        }

        let stream = Self::connect_tuned_stream(host_port, "rlxsnap2")?;
        let mut sender = ChunkedSnapshotSender::new(stream, remote_model, session_id, total_chunks)
            .with_context(|| format!("init RLXSNAP2 sender to {host_port}"))?
            .with_no_csum(no_csum);
        sender
            .send_sliced(wire, chunk_bytes)
            .with_context(|| format!("streaming RLXSNAP2 chunks to {host_port}"))?;
        let (mut stream, sent_chunks, csum) = sender
            .finish()
            .with_context(|| format!("sending RLXSNAP2 END_OF_SESSION to {host_port}"))?;
        let ack = read_snap_ack(&mut stream)
            .with_context(|| format!("reading RLXACK01 from {host_port}"))?;
        self.checkin_pooled_stream(host_port, stream);
        Ok((ack, session_id, sent_chunks, csum))
    }

    fn send_taps_preseed_chunks<S: Read + Write>(
        stream: S,
        remote_model: &str,
        session_id: u64,
        taps_wire: &[u8],
        taps_chunks: u32,
        chunk_bytes: usize,
        no_csum: bool,
    ) -> Result<S> {
        let mut ts = ChunkedSnapshotSender::new(stream, remote_model, session_id, taps_chunks)?
            .with_no_csum(no_csum)
            .with_taps_preseed(true);
        ts.send_sliced(taps_wire, chunk_bytes)?;
        let (s, _, _) = ts.finish()?;
        Ok(s)
    }

    fn send_main_chunks_and_ack<S: Read + Write>(
        stream: S,
        remote_model: &str,
        session_id: u64,
        main_wire: &[u8],
        main_chunks: u32,
        chunk_bytes: usize,
        no_csum: bool,
    ) -> Result<(S, u32, u64, DirectSnapAck)> {
        let mut ms = ChunkedSnapshotSender::new(stream, remote_model, session_id, main_chunks)?
            .with_no_csum(no_csum);
        ms.send_sliced(main_wire, chunk_bytes)?;
        let (mut s, sent_main_chunks, csum) = ms.finish()?;
        let ack = read_snap_ack(&mut s)?;
        Ok((s, sent_main_chunks, csum, ack))
    }

    /// Pipelined `RLXSNAP2` push over persistent TCP: sends `taps_wire` first with
    /// `RLXSNAP2_FLAG_TAPS_PRESEED`, immediately flushes so the receiver starts
    /// `seed_drafter_taps` on GPU, then exports and sends the main session payload
    /// on the same keep-alive socket.
    #[allow(clippy::too_many_arguments)]
    fn push_rlxsnap2_pipelined(
        &self,
        host_port: &str,
        remote_model: &str,
        taps_wire: &[u8],
        eng: &Arc<dyn Engine>,
        fmt: SnapshotWireFormat,
        main_buf: &mut Vec<u8>,
        session_id_opt: Option<u64>,
        chunk_bytes: usize,
    ) -> Result<(DirectSnapAck, u64, u32, usize, f64, u64)> {
        if chunk_bytes == 0 || chunk_bytes > MAX_CHUNK_PAYLOAD_BYTES {
            bail!("invalid chunk_bytes {chunk_bytes}; expected 1..={MAX_CHUNK_PAYLOAD_BYTES}");
        }
        if remote_model.is_empty() || remote_model.len() > MAX_MODEL_ID_BYTES {
            bail!("invalid remote model_id length {}", remote_model.len());
        }
        let session_id = match session_id_opt {
            Some(sid) if sid > 0 => sid,
            _ => self.next_session_id.fetch_add(1, Ordering::Relaxed),
        };
        let taps_chunks = if taps_wire.is_empty() {
            0u32
        } else {
            u32::try_from(taps_wire.len().div_ceil(chunk_bytes))
                .context("RLXSNAP2 taps chunk count overflows u32")?
        };
        if taps_chunks > MAX_STREAM_CHUNKS {
            bail!("RLXSNAP2 taps_chunks {taps_chunks} exceeds cap {MAX_STREAM_CHUNKS}");
        }
        let no_csum = snap_skip_csum_default();
        let (mut stream, used_pooled) = if let Some(cached) = self.pop_pooled_stream(host_port)
            && let Ok(s) = Self::send_taps_preseed_chunks(
                cached,
                remote_model,
                session_id,
                taps_wire,
                taps_chunks,
                chunk_bytes,
                no_csum,
            ) {
            (s, true)
        } else {
            let fresh = Self::connect_tuned_stream(host_port, "rlxsnap2")?;
            let s = Self::send_taps_preseed_chunks(
                fresh,
                remote_model,
                session_id,
                taps_wire,
                taps_chunks,
                chunk_bytes,
                no_csum,
            )
            .with_context(|| format!("streaming RLXSNAP2 taps preseed to {host_port}"))?;
            (s, false)
        };

        let t_exp2 = Instant::now();
        let main_len = match eng.export_session_wire_without_taps_into(fmt, main_buf) {
            Ok(n) => n,
            Err(e) => {
                // Keep socket framed if export fails after taps frame was already flushed.
                if let Ok(ms) = ChunkedSnapshotSender::new(&mut stream, remote_model, session_id, 0)
                    .map(|s| s.with_no_csum(no_csum))
                {
                    let _ = ms.finish();
                    let _ = read_snap_ack(&mut stream);
                }
                bail!("export_session_wire_without_taps_into failed: {e:#}");
            }
        };
        let exp2_ms = t_exp2.elapsed().as_secs_f64() * 1e3;
        let main_wire = &main_buf[..main_len];
        let main_chunks = if main_wire.is_empty() {
            0u32
        } else {
            u32::try_from(main_wire.len().div_ceil(chunk_bytes))
                .context("RLXSNAP2 main chunk count overflows u32")?
        };
        if main_chunks > MAX_STREAM_CHUNKS {
            bail!("RLXSNAP2 main_chunks {main_chunks} exceeds cap {MAX_STREAM_CHUNKS}");
        }
        let (stream, sent_main_chunks, csum, ack) = match Self::send_main_chunks_and_ack(
            stream,
            remote_model,
            session_id,
            main_wire,
            main_chunks,
            chunk_bytes,
            no_csum,
        ) {
            Ok(res) => res,
            Err(err) if used_pooled => {
                let fresh = Self::connect_tuned_stream(host_port, "rlxsnap2")?;
                let s = Self::send_taps_preseed_chunks(
                    fresh,
                    remote_model,
                    session_id,
                    taps_wire,
                    taps_chunks,
                    chunk_bytes,
                    no_csum,
                )
                .with_context(|| {
                    format!("retrying RLXSNAP2 taps preseed to {host_port} after {err:#}")
                })?;
                Self::send_main_chunks_and_ack(
                    s,
                    remote_model,
                    session_id,
                    main_wire,
                    main_chunks,
                    chunk_bytes,
                    no_csum,
                )
                .with_context(|| format!("retrying RLXSNAP2 main payload/ack to {host_port}"))?
            }
            Err(err) => {
                return Err(err)
                    .with_context(|| format!("sending RLXSNAP2 main payload/ack to {host_port}"));
            }
        };
        self.checkin_pooled_stream(host_port, stream);
        Ok((
            ack,
            session_id,
            taps_chunks + sent_main_chunks,
            main_len,
            exp2_ms,
            csum,
        ))
    }
}

fn push_http_once(host_port: &str, path_and_query: &str, wire: &[u8]) -> Result<(u16, String)> {
    let mut stream =
        TcpStream::connect(host_port).with_context(|| format!("connecting http://{host_port}"))?;
    tune_tcp_stream(&stream, DEFAULT_TCP_SOCKBUF_BYTES);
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
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3])
            && let Ok(v) = u8::from_str_radix(hex, 16)
        {
            out.push(v);
            i += 3;
            continue;
        }
        if bytes[i] == b'+' {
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

fn import_and_build_ack(
    state: &PushServerState,
    model_id: &str,
    payload: &[u8],
    checksum: u64,
    recv_wire_ms: f64,
    extra: Option<(u64, u32)>,
) -> DirectSnapAck {
    let t_imp = Instant::now();
    match state.resolve_engine(Some(model_id)) {
        Ok((_, eng)) => match eng.import_session_wire(payload) {
            Ok(info) => {
                let import_ms = t_imp.elapsed().as_secs_f64() * 1e3;
                let mut body = serde_json::json!({
                    "model": info.model,
                    "tokens": info.tokens,
                    "past_len": info.past_len,
                    "wire_bytes": info.wire_bytes,
                    "checksum_fnv1a": format!("{checksum:016x}"),
                    "recv_wire_ms": (recv_wire_ms * 100.0).round() / 100.0,
                    "import_ms": (import_ms * 100.0).round() / 100.0,
                });
                if let Some((session_id, total_chunks)) = extra
                    && let Some(obj) = body.as_object_mut()
                {
                    obj.insert("protocol".to_string(), serde_json::json!("rlxsnap2"));
                    obj.insert("session_id".to_string(), serde_json::json!(session_id));
                    obj.insert("total_chunks".to_string(), serde_json::json!(total_chunks));
                }
                DirectSnapAck {
                    status: 0,
                    body: body.to_string(),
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
    }
}

/// Process a binary `RLXSNAP1` / `RLXSNAP2` keep-alive session on any read+write
/// stream. When `initial_magic` is `Some(m)`, that 8-byte magic has already been
/// consumed from `stream`.
struct TcpSnap2MainReceiver<'a, S: Read + Send> {
    stream: &'a mut S,
    main_buf: &'a mut Vec<u8>,
    main_xfer_ms: &'a mut f64,
    expected_model_id: &'a str,
    expected_session_id: u64,
    main_chunks: u32,
    drained: bool,
    recv_err: Option<io::Error>,
}

impl<S: Read + Send> WirePayloadSource for TcpSnap2MainReceiver<'_, S> {
    fn recv_payload(&mut self) -> std::result::Result<(&[u8], f64), String> {
        if self.drained {
            let err = io::Error::new(
                io::ErrorKind::InvalidInput,
                "RLXSNAP2 main payload already consumed",
            );
            let msg = err.to_string();
            if self.recv_err.is_none() {
                self.recv_err = Some(err);
            }
            return Err(msg);
        }
        self.drained = true;
        let t_rx = Instant::now();
        match ChunkedSnapshotReceiver::receive_from_into_with_flags(
            self.stream,
            false,
            self.main_buf,
        ) {
            Ok((mid, sid, chunks, _csum, n, mflags)) => {
                if (mflags & RLXSNAP2_FLAG_TAPS_PRESEED) != 0 {
                    let err = io::Error::new(
                        io::ErrorKind::InvalidData,
                        "unexpected RLXSNAP2_FLAG_TAPS_PRESEED on main frame",
                    );
                    let msg = err.to_string();
                    self.recv_err = Some(err);
                    return Err(msg);
                }
                if mid != self.expected_model_id || sid != self.expected_session_id {
                    let err = io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "RLXSNAP2 main frame mismatch: expected model={} session={}, got model={} session={}",
                            self.expected_model_id, self.expected_session_id, mid, sid
                        ),
                    );
                    let msg = err.to_string();
                    self.recv_err = Some(err);
                    return Err(msg);
                }
                let xfer_ms = t_rx.elapsed().as_secs_f64() * 1e3;
                *self.main_xfer_ms = xfer_ms;
                self.main_chunks = chunks;
                Ok((&self.main_buf[..n], xfer_ms))
            }
            Err(e) => {
                let msg = e.to_string();
                self.recv_err = Some(e);
                Err(msg)
            }
        }
    }
}

pub fn serve_rlxsnap_connection<S: Read + Write + Send>(
    state: &PushServerState,
    stream: &mut S,
    mut initial_magic: Option<[u8; 8]>,
) -> io::Result<()> {
    let mut snap2_recv_buf: Vec<u8> = Vec::new();
    let mut snap2_taps_buf: Vec<u8> = Vec::new();
    loop {
        let magic = if let Some(m) = initial_magic.take() {
            m
        } else {
            let mut m = [0u8; 8];
            match stream.read_exact(&mut m) {
                Ok(()) => m,
                Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(()),
                Err(e) => return Err(e),
            }
        };
        if &magic == RLXSNAP_MAGIC {
            let t_rx = Instant::now();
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
            let recv_wire_ms = t_rx.elapsed().as_secs_f64() * 1e3;
            let ack = import_and_build_ack(
                state,
                &frame.model_id,
                &frame.payload,
                frame.checksum,
                recv_wire_ms,
                None,
            );
            write_snap_ack(stream, &ack)?;
        } else if &magic == RLXSNAP2_MAGIC {
            let t_rx = Instant::now();
            let (model_id, session_id, total_chunks, checksum, total_bytes, flags) =
                match ChunkedSnapshotReceiver::receive_from_into_with_flags(
                    stream,
                    true,
                    &mut snap2_recv_buf,
                ) {
                    Ok(s) => s,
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
            let recv_wire_ms = t_rx.elapsed().as_secs_f64() * 1e3;
            let mut fatal_io_err: Option<io::Error> = None;
            let ack = if (flags & RLXSNAP2_FLAG_TAPS_PRESEED) != 0 {
                let taps_len = total_bytes;
                if taps_len > snap2_taps_buf.len() {
                    snap2_taps_buf.resize(taps_len, 0);
                }
                snap2_taps_buf[..taps_len].copy_from_slice(&snap2_recv_buf[..taps_len]);
                let mut main_xfer_ms = 0.0f64;
                match state.resolve_engine(Some(&model_id)) {
                    Ok((resolved_model, eng)) => {
                        let mut rx = TcpSnap2MainReceiver {
                            stream,
                            main_buf: &mut snap2_recv_buf,
                            main_xfer_ms: &mut main_xfer_ms,
                            expected_model_id: &model_id,
                            expected_session_id: session_id,
                            main_chunks: 0,
                            drained: false,
                            recv_err: None,
                        };
                        match eng.import_session_wire_pipelined(&snap2_taps_buf[..taps_len], &mut rx)
                        {
                            Ok((info, after_xfer_ms)) => {
                                if !rx.drained {
                                    let _ = rx.recv_payload();
                                }
                                let main_chunks = rx.main_chunks;
                                let recv_err = rx.recv_err.take();
                                drop(rx);
                                if let Some(io_err) = recv_err {
                                    fatal_io_err = Some(io_err);
                                    DirectSnapAck {
                                        status: 1,
                                        body: serde_json::json!({
                                            "error": "RLXSNAP2 main frame framing failure after engine ok"
                                        })
                                        .to_string(),
                                    }
                                } else {
                                    DirectSnapAck {
                                        status: 0,
                                        body: serde_json::json!({
                                            "ok": true,
                                            "model": resolved_model,
                                            "tokens": info.tokens,
                                            "past_len": info.past_len,
                                            "wire_bytes": taps_len + info.wire_bytes,
                                            "recv_wire_ms": ((recv_wire_ms + main_xfer_ms) * 100.0).round() / 100.0,
                                            "import_ms": (after_xfer_ms * 100.0).round() / 100.0,
                                            "pipelined": true,
                                            "protocol": "rlxsnap2",
                                            "session_id": session_id,
                                            "total_chunks": total_chunks + main_chunks,
                                        })
                                        .to_string(),
                                    }
                                }
                            }
                            Err(e) => {
                                if !rx.drained {
                                    let _ = rx.recv_payload();
                                }
                                fatal_io_err = rx.recv_err.take();
                                DirectSnapAck {
                                    status: 1,
                                    body: serde_json::json!({
                                        "error": format!("import_session_wire_pipelined failed: {e}")
                                    })
                                    .to_string(),
                                }
                            }
                        }
                    }
                    Err(e) => {
                        let mut rx = TcpSnap2MainReceiver {
                            stream,
                            main_buf: &mut snap2_recv_buf,
                            main_xfer_ms: &mut main_xfer_ms,
                            expected_model_id: &model_id,
                            expected_session_id: session_id,
                            main_chunks: 0,
                            drained: false,
                            recv_err: None,
                        };
                        let _ = rx.recv_payload();
                        fatal_io_err = rx.recv_err.take();
                        DirectSnapAck {
                            status: 1,
                            body: serde_json::json!({"error": format!("{e}")}).to_string(),
                        }
                    }
                }
            } else {
                import_and_build_ack(
                    state,
                    &model_id,
                    &snap2_recv_buf[..total_bytes],
                    checksum,
                    recv_wire_ms,
                    Some((session_id, total_chunks)),
                )
            };
            if let Some(io_err) = fatal_io_err {
                let _ = write_snap_ack(stream, &ack);
                return Err(io_err);
            }
            write_snap_ack(stream, &ack)?;
        } else {
            let _ = write_snap_ack(
                stream,
                &DirectSnapAck {
                    status: 1,
                    body: serde_json::json!({
                        "error": format!("bad RLXSNAP1/RLXSNAP2 magic: {magic:?}")
                    })
                    .to_string(),
                },
            );
            return Ok(());
        }
    }
}

/// Process a binary `RLXSNAP1` (or mixed `RLXSNAP1`/`RLXSNAP2`) keep-alive
/// session on any read+write stream.
pub fn serve_rlxsnap_stream<S: Read + Write + Send>(
    state: &PushServerState,
    stream: &mut S,
    first_magic_already_read: bool,
) -> io::Result<()> {
    let initial = if first_magic_already_read {
        Some(*RLXSNAP_MAGIC)
    } else {
        None
    };
    serve_rlxsnap_connection(state, stream, initial)
}

/// Receive a `RLXRDMA1` snapshot payload over native RDMA, import it into the target engine,
/// and return the JSON status receipt. Fail-closed: zero TCP payload fallback.
pub fn serve_rlxrdma_stream(
    state: &PushServerState,
    stream: &mut TcpStream,
) -> Result<()> {
    let srv = crate::rdma::receive_rdma_request(
        stream,
        Some(*crate::rdma::RLXRDMA1_MAGIC),
        &state.rdma_cfg,
    )?;
    let sid = state.next_session_id.fetch_add(1, Ordering::Relaxed);
    let t_imp = Instant::now();
    let receipt = match state.resolve_engine(Some(&srv.req.model)) {
        Ok((_, eng)) => match eng.import_session_wire(&srv.payload) {
            Ok(_info) => crate::rdma::RdmaPushReceipt {
                ok: true,
                session_id: format!("rdma-{sid}"),
                error: String::new(),
                transport: "rdma".to_owned(),
                fallback_count: 0,
                rails: srv.rails,
                bytes: srv.payload.len(),
                transfer_ms: (srv.transfer_ms * 100.0).round() / 100.0,
                import_ms: (t_imp.elapsed().as_secs_f64() * 1e3 * 100.0).round() / 100.0,
                persistent_qp: false,
                qp_reused: false,
            },
            Err(e) => crate::rdma::RdmaPushReceipt {
                ok: false,
                session_id: String::new(),
                error: format!("import_session_wire failed: {e}"),
                transport: "rdma".to_owned(),
                fallback_count: 0,
                rails: srv.rails,
                bytes: srv.payload.len(),
                transfer_ms: srv.transfer_ms,
                import_ms: (t_imp.elapsed().as_secs_f64() * 1e3 * 100.0).round() / 100.0,
                persistent_qp: false,
                qp_reused: false,
            },
        },
        Err(e) => crate::rdma::RdmaPushReceipt {
            ok: false,
            session_id: String::new(),
            error: format!("{e}"),
            transport: "rdma".to_owned(),
            fallback_count: 0,
            rails: srv.rails,
            bytes: srv.payload.len(),
            transfer_ms: srv.transfer_ms,
            import_ms: 0.0,
            persistent_qp: false,
            qp_reused: false,
        },
    };
    crate::rdma::write_push_receipt(stream, &receipt)
}

fn parse_rdma_wire_csum_env(val: Option<&str>) -> bool {
    val.is_some_and(|v| matches!(v.trim(), "1" | "true" | "on"))
}

fn rdma_wire_csum_enabled() -> bool {
    parse_rdma_wire_csum_env(std::env::var("RLX_RDMA_WIRE_CSUM").ok().as_deref())
}

fn pipeline_taps_enabled() -> bool {
    std::env::var("RLX_RDMA_PIPELINE_TAPS")
        .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off"))
        .unwrap_or(true)
}

struct PersistentRdmaMainReceiver<'a> {
    sess: &'a mut crate::rdma::PersistentRdmaServerSession,
    stream: &'a mut TcpStream,
    main_xfer_ms: &'a mut f64,
    drained: bool,
}

impl WirePayloadSource for PersistentRdmaMainReceiver<'_> {
    fn recv_payload(&mut self) -> std::result::Result<(&[u8], f64), String> {
        self.drained = true;
        let (_m2, _meta2, main_bytes) = self
            .sess
            .recv_push_header(self.stream)
            .map_err(|e| format!("{e:#}"))?
            .ok_or_else(|| "missing main_after_taps RDMA push header".to_owned())?;
        let (main_payload, xfer_ms) = self
            .sess
            .recv_rdma_payload(main_bytes)
            .map_err(|e| format!("{e:#}"))?;
        *self.main_xfer_ms = xfer_ms;
        Ok((main_payload, xfer_ms))
    }
}

/// Receive a stream of `RLXRDMA2` persistent-QP session snapshots on an open Verbs connection.
pub fn serve_rlxrdma2_stream(
    state: &PushServerState,
    stream: &mut TcpStream,
) -> Result<()> {
    let mut sess = crate::rdma::PersistentRdmaServerSession::accept(
        stream,
        crate::rdma::RLXRDMA2_MAGIC,
        Some(*crate::rdma::RLXRDMA2_MAGIC),
        &state.rdma_cfg,
    )?;
    let rails = sess.rails();
    let mut req_idx = 0u64;
    let mut taps_stage_buf: Vec<u8> = Vec::new();
    while let Some((model, meta_json, total_bytes)) = sess.recv_push_header(stream)? {
        let reused = req_idx > 0;
        req_idx += 1;
        let is_taps_preseed = meta_json.contains("\"taps_preseed\"");
        let (payload, transfer_ms) = sess.recv_rdma_payload(total_bytes)?;
        let sid = state.next_session_id.fetch_add(1, Ordering::Relaxed);
        if is_taps_preseed {
            let taps_len = payload.len();
            let taps_xfer_ms = transfer_ms;
            if taps_len > taps_stage_buf.len() {
                taps_stage_buf.resize(taps_len, 0);
            }
            taps_stage_buf[..taps_len].copy_from_slice(payload);
            let mut main_xfer_ms = 0.0f64;
            let receipt = match state.resolve_engine(Some(&model)) {
                Ok((_, eng)) => {
                    let mut rx = PersistentRdmaMainReceiver {
                        sess: &mut sess,
                        stream,
                        main_xfer_ms: &mut main_xfer_ms,
                        drained: false,
                    };
                    match eng.import_session_wire_pipelined(&taps_stage_buf[..taps_len], &mut rx) {
                        Ok((info, after_xfer_ms)) => crate::rdma::RdmaPushReceipt {
                            ok: true,
                            session_id: format!("rdma2-{sid}"),
                            error: String::new(),
                            transport: "rdma".to_owned(),
                            fallback_count: 0,
                            rails,
                            bytes: taps_len + info.wire_bytes,
                            transfer_ms: ((taps_xfer_ms + main_xfer_ms) * 100.0).round() / 100.0,
                            import_ms: (after_xfer_ms * 100.0).round() / 100.0,
                            persistent_qp: true,
                            qp_reused: reused,
                        },
                        Err(e) => {
                            if !rx.drained {
                                let _ = rx.recv_payload();
                            }
                            crate::rdma::RdmaPushReceipt {
                                ok: false,
                                session_id: String::new(),
                                error: format!("import_session_wire_pipelined failed: {e}"),
                                transport: "rdma".to_owned(),
                                fallback_count: 0,
                                rails,
                                bytes: taps_len,
                                transfer_ms: ((taps_xfer_ms + main_xfer_ms) * 100.0).round() / 100.0,
                                import_ms: 0.0,
                                persistent_qp: true,
                                qp_reused: reused,
                            }
                        }
                    }
                }
                Err(e) => {
                    let mut rx = PersistentRdmaMainReceiver {
                        sess: &mut sess,
                        stream,
                        main_xfer_ms: &mut main_xfer_ms,
                        drained: false,
                    };
                    let _ = rx.recv_payload();
                    crate::rdma::RdmaPushReceipt {
                        ok: false,
                        session_id: String::new(),
                        error: format!("{e}"),
                        transport: "rdma".to_owned(),
                        fallback_count: 0,
                        rails,
                        bytes: taps_len,
                        transfer_ms: ((taps_xfer_ms + main_xfer_ms) * 100.0).round() / 100.0,
                        import_ms: 0.0,
                        persistent_qp: true,
                        qp_reused: reused,
                    }
                }
            };
            sess.send_push_receipt(stream, &receipt)?;
            continue;
        }
        let payload_len = payload.len();
        let t_imp = Instant::now();
        let receipt = match state.resolve_engine(Some(&model)) {
            Ok((_, eng)) => match eng.import_session_wire(payload) {
                Ok(_info) => crate::rdma::RdmaPushReceipt {
                    ok: true,
                    session_id: format!("rdma2-{sid}"),
                    error: String::new(),
                    transport: "rdma".to_owned(),
                    fallback_count: 0,
                    rails,
                    bytes: payload_len,
                    transfer_ms: (transfer_ms * 100.0).round() / 100.0,
                    import_ms: (t_imp.elapsed().as_secs_f64() * 1e3 * 100.0).round() / 100.0,
                    persistent_qp: true,
                    qp_reused: reused,
                },
                Err(e) => crate::rdma::RdmaPushReceipt {
                    ok: false,
                    session_id: String::new(),
                    error: format!("import_session_wire failed: {e}"),
                    transport: "rdma".to_owned(),
                    fallback_count: 0,
                    rails,
                    bytes: payload_len,
                    transfer_ms: (transfer_ms * 100.0).round() / 100.0,
                    import_ms: (t_imp.elapsed().as_secs_f64() * 1e3 * 100.0).round() / 100.0,
                    persistent_qp: true,
                    qp_reused: reused,
                },
            },
            Err(e) => crate::rdma::RdmaPushReceipt {
                ok: false,
                session_id: String::new(),
                error: format!("{e}"),
                transport: "rdma".to_owned(),
                fallback_count: 0,
                rails,
                bytes: payload_len,
                transfer_ms: (transfer_ms * 100.0).round() / 100.0,
                import_ms: 0.0,
                persistent_qp: true,
                qp_reused: reused,
            },
        };
        sess.send_push_receipt(stream, &receipt)?;
    }
    Ok(())
}

/// Process a binary `RLXSNAP2` (or mixed `RLXSNAP2`/`RLXSNAP1`) keep-alive
/// session on any read+write stream.
pub fn serve_rlxsnap2_stream<S: Read + Write + Send>(
    state: &PushServerState,
    stream: &mut S,
    first_magic_already_read: bool,
) -> io::Result<()> {
    let initial = if first_magic_already_read {
        Some(*RLXSNAP2_MAGIC)
    } else {
        None
    };
    serve_rlxsnap_connection(state, stream, initial)
}

fn handle_http_connection(state: &PushServerState, first8: [u8; 8], stream: TcpStream) {
    let Ok(cloned) = stream.try_clone() else {
        return;
    };
    let mut reader = BufReader::new(io::Cursor::new(first8).chain(cloned));
    let mut writer = stream;

    let mut req_line = String::new();
    if reader.read_line(&mut req_line).is_err() || req_line.is_empty() {
        return;
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        write_http_json(
            &mut writer,
            400,
            "Bad Request",
            r#"{"error":"bad request line"}"#,
        );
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
            r#"{"ok":true,"transport":"rlxsnap1+rlxsnap2+http"}"#,
        );
        return;
    }
    let is_stream_route = matches!(
        route,
        "/v1/internal/session/push-stream" | "/internal/sessions/push-stream"
    );
    let is_push_route = matches!(
        route,
        "/v1/internal/session/push" | "/internal/sessions/push"
    );
    if method != "POST" || (!is_push_route && !is_stream_route) {
        write_http_json(
            &mut writer,
            404,
            "Not Found",
            r#"{"error":"expected GET /health, POST /v1/internal/session/push, or POST /v1/internal/session/push-stream"}"#,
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
            r#"{"error":"missing required 'target' (rlxsnap://host:port/model, rlxsnap2://host:port/model, or http://host:port/...)"}"#,
        );
        return;
    };

    let chunk_bytes: usize = query
        .get("chunk_bytes")
        .and_then(|v| v.parse().ok())
        .or_else(|| json_body["chunk_bytes"].as_u64().map(|v| v as usize))
        .unwrap_or(DEFAULT_STREAM_CHUNK_BYTES);
    if chunk_bytes == 0 || chunk_bytes > MAX_CHUNK_PAYLOAD_BYTES {
        write_http_json(
            &mut writer,
            400,
            "Bad Request",
            &serde_json::json!({
                "error": format!("invalid chunk_bytes {chunk_bytes}; expected 1..={MAX_CHUNK_PAYLOAD_BYTES}")
            })
            .to_string(),
        );
        return;
    }
    let session_id_opt: Option<u64> = query
        .get("session_id")
        .and_then(|v| v.parse().ok())
        .or_else(|| json_body["session_id"].as_u64());
    let force_stream = is_stream_route || json_body["stream"].as_bool().unwrap_or(false);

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
    let parsed_target = match parse_push_target(target_raw, &model_id) {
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
    let target = match parsed_target {
        PushTarget::RlxSnap { host_port, model } if force_stream => {
            PushTarget::RlxSnap2 { host_port, model }
        }
        PushTarget::Http { .. } if is_stream_route => {
            write_http_json(
                &mut writer,
                400,
                "Bad Request",
                r#"{"error":"push-stream requires rlxsnap2:// or rlxsnap:// target"}"#,
            );
            return;
        }
        other => other,
    };

    if state.rdma_cfg.require_rdma && !matches!(target, PushTarget::RlxRdma { .. }) {
        write_http_json(
            &mut writer,
            400,
            "Bad Request",
            r#"{"error":"--require-rdma forbids non-RDMA push target scheme; use rlxrdma://"}"#,
        );
        return;
    }

    let t_total = Instant::now();
    let t_exp = Instant::now();
    let mut piped_result: Option<(
        usize,
        f64,
        &'static str,
        u64,
        serde_json::Value,
        Option<(u64, u32, usize)>,
    )> = None;
    if matches!(
        target,
        PushTarget::RlxRdma { .. } | PushTarget::RlxSnap2 { .. }
    ) && pipeline_taps_enabled()
    {
        let mut taps_guard = state
            .taps_wire_buf
            .lock()
            .expect("taps_wire_buf mutex poisoned");
        match eng.export_taps_preseed_wire_into(fmt, &mut taps_guard) {
            Ok(Some(taps_len)) => {
                let exp1_ms = t_exp.elapsed().as_secs_f64() * 1e3;
                let mut wire_guard = state
                    .export_wire_buf
                    .lock()
                    .expect("export_wire_buf mutex poisoned");
                match target {
                    PushTarget::RlxRdma {
                        ref host_port,
                        ref model,
                    } => match state.push_rlxrdma2_persistent_pipelined(
                        host_port,
                        model,
                        &taps_guard[..taps_len],
                        &eng,
                        fmt,
                        &mut wire_guard,
                    ) {
                        Ok((receipt, main_len, exp2_ms, csum)) => {
                            if !receipt.ok {
                                write_http_json(
                                    &mut writer,
                                    502,
                                    "Bad Gateway",
                                    &serde_json::json!({
                                        "error": "remote rlxrdma import failed",
                                        "remote": receipt.to_json(),
                                    })
                                    .to_string(),
                                );
                                return;
                            }
                            piped_result = Some((
                                taps_len + main_len,
                                exp1_ms + exp2_ms,
                                "rdma",
                                csum,
                                receipt.to_json(),
                                None,
                            ));
                        }
                        Err(e) => {
                            write_http_json(
                                &mut writer,
                                502,
                                "Bad Gateway",
                                &serde_json::json!({
                                    "error": format!("rlxrdma push failed (fail-closed, no TCP fallback): {e:#}")
                                })
                                .to_string(),
                            );
                            return;
                        }
                    },
                    PushTarget::RlxSnap2 {
                        ref host_port,
                        ref model,
                    } => match state.push_rlxsnap2_pipelined(
                        host_port,
                        model,
                        &taps_guard[..taps_len],
                        &eng,
                        fmt,
                        &mut wire_guard,
                        session_id_opt,
                        chunk_bytes,
                    ) {
                        Ok((ack, sid, total_chunks, main_len, exp2_ms, csum)) => {
                            if ack.status != 0 {
                                write_http_json(
                                    &mut writer,
                                    502,
                                    "Bad Gateway",
                                    &serde_json::json!({
                                        "error": "remote rlxsnap2 pipelined import failed",
                                        "remote": ack.body,
                                    })
                                    .to_string(),
                                );
                                return;
                            }
                            let parsed: serde_json::Value = serde_json::from_str(&ack.body)
                                .unwrap_or(serde_json::json!({"raw": ack.body}));
                            piped_result = Some((
                                taps_len + main_len,
                                exp1_ms + exp2_ms,
                                "rlxsnap2",
                                csum,
                                parsed,
                                Some((sid, total_chunks, chunk_bytes)),
                            ));
                        }
                        Err(e) => {
                            write_http_json(
                                &mut writer,
                                502,
                                "Bad Gateway",
                                &serde_json::json!({
                                    "error": format!("rlxsnap2 pipelined push failed: {e:#}")
                                })
                                .to_string(),
                            );
                            return;
                        }
                    },
                    _ => unreachable!(),
                }
            }
            Ok(None) => {}
            Err(e) => {
                write_http_json(
                    &mut writer,
                    409,
                    "Conflict",
                    &serde_json::json!({"error": format!("export_session_wire: {e}")})
                        .to_string(),
                );
                return;
            }
        }
    }

    let (wire_bytes, export_ms, transport_name, csum, import_json, stream_meta, push_ms, total_ms) =
        if let Some((wb, exp_ms, tname, csum, imp_json, smeta)) = piped_result {
            let tot_ms = t_total.elapsed().as_secs_f64() * 1e3;
            let p_ms = (tot_ms - exp_ms).max(0.01);
            (wb, exp_ms, tname, csum, imp_json, smeta, p_ms, tot_ms)
        } else {
            let t_exp_single = Instant::now();
            let mut wire_guard = state
                .export_wire_buf
                .lock()
                .expect("export_wire_buf mutex poisoned");
            let wire_bytes = match eng.export_session_wire_into(fmt, &mut wire_guard) {
                Ok(n) => n,
                Err(e) => {
                    drop(wire_guard);
                    write_http_json(
                        &mut writer,
                        409,
                        "Conflict",
                        &serde_json::json!({"error": format!("export_session_wire: {e}")})
                            .to_string(),
                    );
                    return;
                }
            };
            let wire = &wire_guard[..wire_bytes];
            let export_ms = t_exp_single.elapsed().as_secs_f64() * 1e3;

            let t_push = Instant::now();
            let (transport_name, csum, import_json, stream_meta) = match target {
                PushTarget::RlxSnap { host_port, model } => {
                    match state.push_rlxsnap_once(&host_port, &model, wire) {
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
                            let parsed: serde_json::Value = serde_json::from_str(&ack.body)
                                .unwrap_or(serde_json::json!({"raw": ack.body}));
                            ("rlxsnap1", csum, parsed, None)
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
                PushTarget::RlxRdma { host_port, model } => {
                    let csum = if rdma_wire_csum_enabled() {
                        fnv1a_64(wire)
                    } else {
                        0u64
                    };
                    match state.push_rlxrdma2_persistent(&host_port, &model, wire) {
                        Ok(receipt) => {
                            if !receipt.ok {
                                write_http_json(
                                    &mut writer,
                                    502,
                                    "Bad Gateway",
                                    &serde_json::json!({
                                        "error": "remote rlxrdma import failed",
                                        "remote": receipt.to_json(),
                                    })
                                    .to_string(),
                                );
                                return;
                            }
                            ("rdma", csum, receipt.to_json(), None)
                        }
                        Err(e) => {
                            write_http_json(
                                &mut writer,
                                502,
                                "Bad Gateway",
                                &serde_json::json!({
                                    "error": format!("rlxrdma push failed (fail-closed, no TCP fallback): {e:#}")
                                })
                                .to_string(),
                            );
                            return;
                        }
                    }
                }
                PushTarget::RlxSnap2 { host_port, model } => {
                    match state.push_rlxsnap2_once(&host_port, &model, wire, session_id_opt, chunk_bytes) {
                        Ok((ack, sid, total_chunks, csum)) => {
                            if ack.status != 0 {
                                write_http_json(
                                    &mut writer,
                                    502,
                                    "Bad Gateway",
                                    &serde_json::json!({
                                        "error": "remote rlxsnap2 stream import failed",
                                        "remote": ack.body,
                                    })
                                    .to_string(),
                                );
                                return;
                            }
                            let parsed: serde_json::Value = serde_json::from_str(&ack.body)
                                .unwrap_or(serde_json::json!({"raw": ack.body}));
                            ("rlxsnap2", csum, parsed, Some((sid, total_chunks, chunk_bytes)))
                        }
                        Err(e) => {
                            write_http_json(
                                &mut writer,
                                502,
                                "Bad Gateway",
                                &serde_json::json!({"error": format!("rlxsnap2 stream push failed: {e:#}")})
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
                    let csum = fnv1a_64(wire);
                    match push_http_once(&host_port, &path_and_query, wire) {
                        Ok((code, body)) if (200..300).contains(&code) => {
                            let parsed: serde_json::Value = serde_json::from_str(&body)
                                .unwrap_or(serde_json::json!({"raw": body}));
                            ("http", csum, parsed, None)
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
            drop(wire_guard);
            let push_ms = t_push.elapsed().as_secs_f64() * 1e3;
            let total_ms = t_total.elapsed().as_secs_f64() * 1e3;
            (
                wire_bytes,
                export_ms,
                transport_name,
                csum,
                import_json,
                stream_meta,
                push_ms,
                total_ms,
            )
        };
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
    let mut resp = serde_json::json!({
        "ok": true,
        "model": model_id,
        "format": fmt_str,
        "transport": transport_name,
        "fallback_count": 0,
        "wire_bytes": wire_bytes,
        "checksum_fnv1a": format!("{csum:016x}"),
        "export_ms": (export_ms * 100.0).round() / 100.0,
        "push_ms": (push_ms * 100.0).round() / 100.0,
        "total_ms": (total_ms * 100.0).round() / 100.0,
        "wire_gbps": (wire_gbps * 1000.0).round() / 1000.0,
        "import": import_json,
    });
    if let Some((sid, total_chunks, chunk_sz)) = stream_meta
        && let Some(obj) = resp.as_object_mut()
    {
        obj.insert("session_id".to_string(), serde_json::json!(sid));
        obj.insert("total_chunks".to_string(), serde_json::json!(total_chunks));
        obj.insert("chunk_bytes".to_string(), serde_json::json!(chunk_sz));
    }
    if transport_name == "rdma" {
        let extra: Vec<(&str, serde_json::Value)> = ["persistent_qp", "qp_reused", "import_ms"]
            .into_iter()
            .filter_map(|key| {
                resp.get("import")
                    .and_then(|imp| imp.get(key))
                    .cloned()
                    .map(|val| (key, val))
            })
            .collect();
        if let Some(obj) = resp.as_object_mut() {
            for (key, val) in extra {
                obj.insert(key.to_string(), val);
            }
        }
    }
    write_http_json(&mut writer, 200, "OK", &resp.to_string());
}

/// Bind `host:port` and serve direct `RLXSNAP1` + `RLXSNAP2` + `RLXRDMA1` binary streams
/// and HTTP push control requests on background threads.
pub fn spawn_session_push_server(
    host: &str,
    port: u16,
    engines: HashMap<String, Arc<dyn Engine>>,
    default_model: String,
) -> Result<()> {
    spawn_session_push_server_with_rdma(
        host,
        port,
        engines,
        default_model,
        crate::rdma::RdmaConfig::default(),
    )
}

pub fn spawn_session_push_server_with_rdma(
    host: &str,
    port: u16,
    engines: HashMap<String, Arc<dyn Engine>>,
    default_model: String,
    rdma_cfg: crate::rdma::RdmaConfig,
) -> Result<()> {
    let bind_addr = format!("{host}:{port}");
    let listener = TcpListener::bind(&bind_addr)
        .with_context(|| format!("binding --session-push-port on {bind_addr}"))?;
    let state = Arc::new(PushServerState::new_with_rdma(
        engines,
        default_model,
        rdma_cfg,
    ));
    eprintln!(
        "[rlx-openai] session push + RLXRDMA1/RLXSNAP1/RLXSNAP2 direct server listening on {bind_addr}"
    );
    thread::Builder::new()
        .name("rlx-session-push".to_string())
        .spawn(move || {
            for incoming in listener.incoming() {
                let Ok(mut stream) = incoming else {
                    continue;
                };
                tune_tcp_stream(&stream, DEFAULT_TCP_SOCKBUF_BYTES);
                let st = Arc::clone(&state);
                thread::spawn(move || {
                    let mut first8 = [0u8; 8];
                    if stream.read_exact(&mut first8).is_err() {
                        return;
                    }
                    if &first8 == crate::rdma::RLXRDMA2_MAGIC {
                        let _ = serve_rlxrdma2_stream(&st, &mut stream);
                    } else if &first8 == crate::rdma::RLXRDMA1_MAGIC {
                        let _ = serve_rlxrdma_stream(&st, &mut stream);
                    } else if &first8 == RLXSNAP_MAGIC {
                        let _ = serve_rlxsnap_stream(&st, &mut stream, true);
                    } else if &first8 == RLXSNAP2_MAGIC {
                        let _ = serve_rlxsnap2_stream(&st, &mut stream, true);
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
    use std::sync::atomic::AtomicUsize;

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
            Ok((0usize..16_389).map(|i| ((i * 17 + 3) & 0xFF) as u8).collect())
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
    fn parse_push_target_handles_rlxsnap_rlxsnap2_and_http() {
        assert_eq!(
            parse_push_target("rlxrdma://10.0.0.150:8330/qwen4", "fallback").unwrap(),
            PushTarget::RlxRdma {
                host_port: "10.0.0.150:8330".into(),
                model: "qwen4".into(),
            }
        );
        assert_eq!(
            parse_push_target("rlxrdma://10.0.0.150:8330", "qwen4").unwrap(),
            PushTarget::RlxRdma {
                host_port: "10.0.0.150:8330".into(),
                model: "qwen4".into(),
            }
        );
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
            parse_push_target("rlxsnap2://10.0.0.150:8320/qwen4", "fallback").unwrap(),
            PushTarget::RlxSnap2 {
                host_port: "10.0.0.150:8320".into(),
                model: "qwen4".into(),
            }
        );
        assert_eq!(
            parse_push_target("rlxsnap2://10.0.0.150:8320", "qwen4").unwrap(),
            PushTarget::RlxSnap2 {
                host_port: "10.0.0.150:8320".into(),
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
    fn rlxsnap2_mixed_keepalive_stream_and_corruption_rejection() {
        let eng = Arc::new(DummyEngine {
            id: "qwen4".into(),
            imports: AtomicUsize::new(0),
            last_len: AtomicUsize::new(0),
        });
        let mut map: HashMap<String, Arc<dyn Engine>> = HashMap::new();
        map.insert("qwen4".into(), eng.clone());
        let state = PushServerState::new(map, "qwen4".into());

        // Mix an RLXSNAP2 chunked session followed by an RLXSNAP1 frame on one stream.
        let p_stream: Vec<u8> = (0usize..20_005).map(|i| ((i * 19 + 5) & 0xFF) as u8).collect();
        let p_v1: Vec<u8> = (0usize..2048).map(|i| ((i * 5 + 1) & 0xFF) as u8).collect();
        let mut wire = Vec::new();
        let mut tx = ChunkedSnapshotSender::new(&mut wire, "qwen4", 77, 0).unwrap();
        tx.send_sliced(&p_stream, 4096).unwrap();
        let (_, chunks, csum2) = tx.finish().unwrap();
        assert_eq!(chunks, 5);
        let csum1 = write_snap_frame(&mut wire, "qwen4", &p_v1).unwrap();

        let mut duplex = DuplexBuf {
            rx: io::Cursor::new(wire),
            tx: Vec::new(),
        };
        serve_rlxsnap2_stream(&state, &mut duplex, false).unwrap();
        assert_eq!(eng.imports.load(Ordering::Relaxed), 2);
        assert_eq!(eng.last_len.load(Ordering::Relaxed), 2048);

        let mut ack_cur = io::Cursor::new(&duplex.tx);
        let a_v2 = read_snap_ack(&mut ack_cur).unwrap();
        let a_v1 = read_snap_ack(&mut ack_cur).unwrap();
        assert_eq!(a_v2.status, 0);
        assert!(a_v2.body.contains("\"protocol\":\"rlxsnap2\""), "{}", a_v2.body);
        assert!(a_v2.body.contains("\"session_id\":77"), "{}", a_v2.body);
        assert!(a_v2.body.contains("\"total_chunks\":5"), "{}", a_v2.body);
        assert!(a_v2.body.contains(&format!("{csum2:016x}")), "{}", a_v2.body);
        assert_eq!(a_v1.status, 0);
        assert!(a_v1.body.contains(&format!("{csum1:016x}")), "{}", a_v1.body);

        // Corrupt RLXSNAP2 chunk must produce error ack and must NOT import.
        let mut bad = Vec::new();
        let mut tx_bad = ChunkedSnapshotSender::new(&mut bad, "qwen4", 88, 2).unwrap();
        tx_bad.send_chunk(&[1u8; 1024]).unwrap();
        tx_bad.send_chunk(&[2u8; 1024]).unwrap();
        tx_bad.finish().unwrap();
        bad[80] ^= 0x80;
        let mut bad_duplex = DuplexBuf {
            rx: io::Cursor::new(bad),
            tx: Vec::new(),
        };
        assert!(serve_rlxsnap2_stream(&state, &mut bad_duplex, false).is_err());
        let bad_ack = read_snap_ack(&mut io::Cursor::new(&bad_duplex.tx)).unwrap();
        assert_ne!(bad_ack.status, 0);
        assert!(bad_ack.body.contains("checksum mismatch"), "{}", bad_ack.body);
        assert_eq!(eng.imports.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn http_push_stream_route_roundtrips_over_loopback_pooled_tcp() {
        // Bind ephemeral port for destination peer (zeus) and sender control port (odin).
        let dst_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let dst_port = dst_listener.local_addr().unwrap().port();
        drop(dst_listener);

        let src_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let src_port = src_listener.local_addr().unwrap().port();
        drop(src_listener);

        let dst_eng = Arc::new(DummyEngine {
            id: "qwen4".into(),
            imports: AtomicUsize::new(0),
            last_len: AtomicUsize::new(0),
        });
        let mut dst_map: HashMap<String, Arc<dyn Engine>> = HashMap::new();
        dst_map.insert("qwen4".into(), dst_eng.clone());
        spawn_session_push_server("127.0.0.1", dst_port, dst_map, "qwen4".into()).unwrap();

        let src_eng = Arc::new(DummyEngine {
            id: "qwen4".into(),
            imports: AtomicUsize::new(0),
            last_len: AtomicUsize::new(0),
        });
        let mut src_map: HashMap<String, Arc<dyn Engine>> = HashMap::new();
        src_map.insert("qwen4".into(), src_eng);
        spawn_session_push_server("127.0.0.1", src_port, src_map, "qwen4".into()).unwrap();

        let body = serde_json::json!({
            "model": "qwen4",
            "format": "q8",
            "target": format!("rlxsnap2://127.0.0.1:{dst_port}/qwen4"),
            "chunk_bytes": 4096,
            "session_id": 909,
        })
        .to_string();
        let req = format!(
            "POST /v1/internal/session/push-stream HTTP/1.1\r\nHost: 127.0.0.1:{src_port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let mut client = TcpStream::connect(format!("127.0.0.1:{src_port}")).unwrap();
        client.write_all(req.as_bytes()).unwrap();
        client.flush().unwrap();
        let mut raw = Vec::new();
        client.read_to_end(&mut raw).unwrap();
        let (code, resp_body) = parse_http_response(&raw).unwrap();
        assert_eq!(code, 200, "{resp_body}");
        let doc: serde_json::Value = serde_json::from_str(&resp_body).unwrap();
        assert_eq!(doc["ok"], true);
        assert_eq!(doc["transport"], "rlxsnap2");
        assert_eq!(doc["session_id"], 909);
        assert_eq!(doc["total_chunks"], 5);
        assert_eq!(doc["wire_bytes"], 16_389);
        assert_eq!(doc["import"]["protocol"], "rlxsnap2");
        assert_eq!(doc["import"]["past_len"], 1364);
        assert_eq!(dst_eng.imports.load(Ordering::Relaxed), 1);
        assert_eq!(dst_eng.last_len.load(Ordering::Relaxed), 16_389);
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

    #[test]
    fn rdma_wire_csum_toggle_defaults_off() {
        assert!(!parse_rdma_wire_csum_env(None));
        assert!(!parse_rdma_wire_csum_env(Some("")));
        assert!(!parse_rdma_wire_csum_env(Some("0")));
        assert!(!parse_rdma_wire_csum_env(Some("false")));
        assert!(!parse_rdma_wire_csum_env(Some("no")));
        assert!(parse_rdma_wire_csum_env(Some("1")));
        assert!(parse_rdma_wire_csum_env(Some("true")));
        assert!(parse_rdma_wire_csum_env(Some("on")));
        assert!(parse_rdma_wire_csum_env(Some(" true ")));
    }

    #[test]
    fn rlxsnap2_no_csum_and_reusable_recv_buf_roundtrip() {
        let big: Vec<u8> = (0..320_007).map(|i| ((i * 29 + 7) & 0xFF) as u8).collect();
        let small: Vec<u8> = (0..98_309).map(|i| ((i * 13 + 3) & 0xFF) as u8).collect();
        let mut wire = Vec::new();

        let mut s = ChunkedSnapshotSender::new(&mut wire, "qwen4", 77, 2)
            .unwrap()
            .with_no_csum(true);
        s.send_sliced(&big, 262_144).unwrap();
        let (_, chunks, csum) = s.finish().unwrap();
        assert_eq!(chunks, 2);
        assert_eq!(csum, 0);

        let mut recv_buf = Vec::new();
        let (mid, sid, rchunks, rcsum, n) =
            ChunkedSnapshotReceiver::receive_from_into(&mut wire.as_slice(), false, &mut recv_buf)
                .unwrap();
        assert_eq!(mid, "qwen4");
        assert_eq!(sid, 77);
        assert_eq!(rchunks, 2);
        assert_eq!(rcsum, 0);
        assert_eq!(n, big.len());
        assert_eq!(&recv_buf[..n], big.as_slice());
        let cap_after_big = recv_buf.capacity();

        wire.clear();
        let mut s2 = ChunkedSnapshotSender::new(&mut wire, "qwen4", 78, 1)
            .unwrap()
            .with_no_csum(false);
        s2.send_chunk(&small).unwrap();
        let (_, _, csum2) = s2.finish().unwrap();
        let (_, sid2, rchunks2, rcsum2, n2) =
            ChunkedSnapshotReceiver::receive_from_into(&mut wire.as_slice(), false, &mut recv_buf)
                .unwrap();
        assert_eq!(sid2, 78);
        assert_eq!(rchunks2, 1);
        assert_eq!(rcsum2, fnv1a_64(&small));
        assert_eq!(rcsum2, csum2);
        assert_eq!(n2, small.len());
        assert_eq!(&recv_buf[..n2], small.as_slice());
        assert_eq!(recv_buf.capacity(), cap_after_big);

        wire[100] ^= 0xFF;
        assert!(
            ChunkedSnapshotReceiver::receive_from_into(&mut wire.as_slice(), false, &mut recv_buf)
                .is_err()
        );
    }

    #[test]
    fn rlxsnap2_pipelined_taps_preseed_keepalive_and_error_drain() {
        struct PipelinedDummyEngine {
            id: String,
            piped_calls: AtomicUsize,
            fail_next: AtomicUsize,
            taps_len: AtomicUsize,
            main_len: AtomicUsize,
        }
        impl Engine for PipelinedDummyEngine {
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
            fn export_taps_preseed_wire_into(
                &self,
                _fmt: SnapshotWireFormat,
                out: &mut Vec<u8>,
            ) -> Result<Option<usize>> {
                let data: Vec<u8> = (0..1024).map(|i| (i & 0xFF) as u8).collect();
                out.clear();
                out.extend_from_slice(&data);
                Ok(Some(data.len()))
            }
            fn export_session_wire_without_taps_into(
                &self,
                _fmt: SnapshotWireFormat,
                out: &mut Vec<u8>,
            ) -> Result<usize> {
                let data: Vec<u8> = (0..8192).map(|i| ((i * 7 + 3) & 0xFF) as u8).collect();
                out.clear();
                out.extend_from_slice(&data);
                Ok(data.len())
            }
            fn import_session_wire_pipelined(
                &self,
                taps_wire: &[u8],
                recv_main: &mut dyn WirePayloadSource,
            ) -> Result<(SessionImportInfo, f64)> {
                self.piped_calls.fetch_add(1, Ordering::Relaxed);
                self.taps_len.store(taps_wire.len(), Ordering::Relaxed);
                if self.fail_next.swap(0, Ordering::Relaxed) != 0 {
                    bail!("injected preseed failure before recv_main");
                }
                let (main, _ms) = recv_main
                    .recv_payload()
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                self.main_len.store(main.len(), Ordering::Relaxed);
                Ok((
                    SessionImportInfo {
                        model: self.id.clone(),
                        tokens: 512,
                        past_len: 512,
                        wire_bytes: main.len(),
                    },
                    1.25,
                ))
            }
        }

        let dst_eng = Arc::new(PipelinedDummyEngine {
            id: "qwen4".to_owned(),
            piped_calls: AtomicUsize::new(0),
            fail_next: AtomicUsize::new(0),
            taps_len: AtomicUsize::new(0),
            main_len: AtomicUsize::new(0),
        });
        let mut map = HashMap::new();
        map.insert("qwen4".to_owned(), dst_eng.clone() as Arc<dyn Engine>);
        let dst_state = Arc::new(PushServerState::new(map, "qwen4".to_owned()));
        let srv_state = dst_state.clone();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = std::thread::spawn(move || {
            let (mut conn, _) = listener.accept().unwrap();
            let _ = serve_rlxsnap_connection(&srv_state, &mut conn, None);
        });

        let src_state = PushServerState::new(HashMap::new(), "qwen4".to_owned());
        let src_eng: Arc<dyn Engine> = dst_eng.clone();
        let mut main_buf = Vec::new();
        let mut taps_buf = Vec::new();
        let tlen = src_eng
            .export_taps_preseed_wire_into(SnapshotWireFormat::Q8, &mut taps_buf)
            .unwrap()
            .unwrap();

        // Request 1: happy path
        let (ack1, _, chunks1, main_len1, _, _) = src_state
            .push_rlxsnap2_pipelined(
                &addr.to_string(),
                "qwen4",
                &taps_buf[..tlen],
                &src_eng,
                SnapshotWireFormat::Q8,
                &mut main_buf,
                Some(101),
                4096,
            )
            .unwrap();
        assert_eq!(ack1.status, 0);
        let d1: serde_json::Value = serde_json::from_str(&ack1.body).unwrap();
        assert_eq!(d1["pipelined"], true);
        assert_eq!(d1["wire_bytes"], 1024 + 8192);
        assert_eq!(chunks1, 3);
        assert_eq!(main_len1, 8192);

        // Request 2: injected error before draining main — keep-alive socket must drain cleanly.
        dst_eng.fail_next.store(1, Ordering::Relaxed);
        let (ack2, _, _, _, _, _) = src_state
            .push_rlxsnap2_pipelined(
                &addr.to_string(),
                "qwen4",
                &taps_buf[..tlen],
                &src_eng,
                SnapshotWireFormat::Q8,
                &mut main_buf,
                Some(102),
                4096,
            )
            .unwrap();
        assert_eq!(ack2.status, 1);

        // Request 3: same pooled keep-alive socket still framed and healthy!
        let (ack3, _, _, _, _, _) = src_state
            .push_rlxsnap2_pipelined(
                &addr.to_string(),
                "qwen4",
                &taps_buf[..tlen],
                &src_eng,
                SnapshotWireFormat::Q8,
                &mut main_buf,
                Some(103),
                4096,
            )
            .unwrap();
        assert_eq!(ack3.status, 0);
        assert_eq!(dst_eng.piped_calls.load(Ordering::Relaxed), 3);
        assert_eq!(dst_eng.taps_len.load(Ordering::Relaxed), 1024);
        assert_eq!(dst_eng.main_len.load(Ordering::Relaxed), 8192);

        drop(src_state);
        handle.join().unwrap();
    }

    #[test]
    fn rlxsnap2_pipelined_stream_error_terminates_keepalive_and_sends_err_ack() {
        struct SimpleEngine(String);
        impl Engine for SimpleEngine {
            fn model_cards(&self) -> Vec<ModelCard> {
                vec![ModelCard {
                    id: self.0.clone(),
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
            fn import_session_wire_pipelined(
                &self,
                _taps_wire: &[u8],
                recv_main: &mut dyn WirePayloadSource,
            ) -> Result<(SessionImportInfo, f64)> {
                let (main, _ms) = recv_main
                    .recv_payload()
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                Ok((
                    SessionImportInfo {
                        model: self.0.clone(),
                        tokens: 1,
                        past_len: 1,
                        wire_bytes: main.len(),
                    },
                    0.5,
                ))
            }
        }

        let mut map = HashMap::new();
        map.insert("qwen4".to_owned(), Arc::new(SimpleEngine("qwen4".to_owned())) as Arc<dyn Engine>);
        let srv_state = Arc::new(PushServerState::new(map, "qwen4".to_owned()));
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = std::thread::spawn(move || {
            let (mut conn, _) = listener.accept().unwrap();
            serve_rlxsnap_connection(&srv_state, &mut conn, None)
        });

        let stream = std::net::TcpStream::connect(addr).unwrap();
        let taps_wire = vec![0xAAu8; 64];
        let stream = PushServerState::send_taps_preseed_chunks(
            stream,
            "qwen4",
            42,
            &taps_wire,
            1,
            4096,
            true,
        )
        .unwrap();
        // Send mismatched session_id = 43 for the main frame.
        let main_wire = vec![0x55u8; 128];
        let (mut stream, _, _, ack) = PushServerState::send_main_chunks_and_ack(
            stream,
            "qwen4",
            43,
            &main_wire,
            1,
            4096,
            true,
        )
        .unwrap();
        assert_eq!(ack.status, 1);
        assert!(ack.body.contains("mismatch"), "unexpected ack: {}", ack.body);

        // Connection must be closed rather than staying in the keep-alive loop.
        let mut eof_buf = [0u8; 8];
        assert_eq!(stream.read(&mut eof_buf).unwrap(), 0);
        let srv_res = handle.join().unwrap();
        assert!(srv_res.is_err());
    }

    #[test]
    fn rlxsnap2_pipelined_retries_stale_pooled_socket_after_taps_flush() {
        struct RetryEngine;
        impl Engine for RetryEngine {
            fn model_cards(&self) -> Vec<ModelCard> {
                vec![ModelCard {
                    id: "qwen4".to_owned(),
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
            fn export_session_wire_without_taps_into(
                &self,
                _fmt: SnapshotWireFormat,
                out: &mut Vec<u8>,
            ) -> Result<usize> {
                out.clear();
                out.extend_from_slice(&vec![0x7Eu8; 5120]);
                Ok(5120)
            }
            fn import_session_wire_pipelined(
                &self,
                taps_wire: &[u8],
                recv_main: &mut dyn WirePayloadSource,
            ) -> Result<(SessionImportInfo, f64)> {
                assert_eq!(taps_wire.len(), 256);
                let (main, _ms) = recv_main
                    .recv_payload()
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                Ok((
                    SessionImportInfo {
                        model: "qwen4".to_owned(),
                        tokens: 16,
                        past_len: 16,
                        wire_bytes: main.len(),
                    },
                    0.5,
                ))
            }
        }

        let eng: Arc<dyn Engine> = Arc::new(RetryEngine);
        let mut map = HashMap::new();
        map.insert("qwen4".to_owned(), eng.clone());
        let srv_state = Arc::new(PushServerState::new(map, "qwen4".to_owned()));
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let srv_handle = std::thread::spawn(move || {
            // Conn 1: complete one RLXSNAP2 frame to enter client pool, then read next taps
            // preseed frame and immediately drop the socket before main/ack.
            let (mut stale_conn, _) = listener.accept().unwrap();
            let mut tmp = Vec::new();
            let _ = ChunkedSnapshotReceiver::receive_from_into_with_flags(&mut stale_conn, false, &mut tmp)
                .unwrap();
            write_snap_ack(
                &mut stale_conn,
                &DirectSnapAck {
                    status: 0,
                    body: "{\"ok\":true}".to_owned(),
                },
            )
            .unwrap();
            let _ = ChunkedSnapshotReceiver::receive_from_into_with_flags(&mut stale_conn, false, &mut tmp);
            drop(stale_conn);

            // Conn 2: healthy keep-alive connection for retry.
            let (mut good_conn, _) = listener.accept().unwrap();
            serve_rlxsnap_connection(&srv_state, &mut good_conn, None).unwrap();
        });

        let client = PushServerState::new(HashMap::new(), "qwen4".to_owned());
        let warm_stream = PushServerState::connect_tuned_stream(&addr.to_string(), "warm").unwrap();
        let (warm_stream, _, _, warm_ack) = PushServerState::send_main_chunks_and_ack(
            warm_stream,
            "qwen4",
            1,
            b"warm",
            1,
            4096,
            true,
        )
        .unwrap();
        assert_eq!(warm_ack.status, 0);
        client.checkin_pooled_stream(&addr.to_string(), warm_stream);

        let taps_wire = vec![0x11u8; 256];
        let mut main_buf = Vec::new();
        let (ack, _sid, chunks, main_len, _, _) = client
            .push_rlxsnap2_pipelined(
                &addr.to_string(),
                "qwen4",
                &taps_wire,
                &eng,
                SnapshotWireFormat::Q8,
                &mut main_buf,
                Some(99),
                4096,
            )
            .unwrap();
        assert_eq!(ack.status, 0);
        let parsed: serde_json::Value = serde_json::from_str(&ack.body).unwrap();
        assert_eq!(parsed["pipelined"], true);
        assert_eq!(chunks, 3);
        assert_eq!(main_len, 5120);

        drop(client);
        srv_handle.join().unwrap();
    }
}
