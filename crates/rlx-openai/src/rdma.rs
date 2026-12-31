//! Native `libibverbs` (`RC` RoCEv2 + `UC` 4 KiB-slot Apple TB4 RDMA + multi-rail striping)
//! transport loaded dynamically via `dlopen` with zero Cargo dependency additions.
//!
//! Supports both:
//! - Standard `rdma-core` 64-bit ABI (`/usr/lib/librdma.dylib` on macOS, `libibverbs.so.1` on Linux)
//! - MelonDMA DriverKit compat ABI (`libibverbs.dylib` with `ibv_mlx5_configure_roce`)

use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;
use std::time::Instant;

use crate::aqc_softroce::{
    discover_linux_netdev_and_mac, discover_linux_rocev2_dev, discover_macos_coords,
    gid_hex_to_ipv6, prime_linux_ipv6_ndp, AqcOpenParams, AqcRoceClient, AqcRoceLink, IbvRocePeer,
    RdmaBackend, DEFAULT_KEEP_L0_NS, DEFAULT_SIDECAR_Q,
};

pub const RLXRDMA1_MAGIC: &[u8; 8] = b"RLXRDMA1";
pub const RLXRDMA2_MAGIC: &[u8; 8] = b"RLXRDMA2";
pub const RLXDRAF1_MAGIC: &[u8; 8] = b"RLXDRAF1";

pub const TB_PACKET: usize = 4096;
pub const TB_RECV_RING_Q1: usize = 2048;
pub const MR_DATA_BYTES_Q1: usize = 8 * 1024 * 1024;
pub const MR_DATA_BYTES_Q2: usize = 4 * 1024 * 1024;
pub const ACK_RECV_COUNT: usize = 32;
pub const ACK_SLOT_BYTES: usize = TB_PACKET;
pub const UC_INFLIGHT_WINDOWS: usize = 2;
pub const WRITE_SLOTS: usize = 3;
pub const WRITE_SLOT_BYTES: usize = 2 * 1024 * 1024;
pub const WRITE_RECV_RING: usize = 32;
pub const LATENCY_WARMUP_ROUNDS: usize = 100;
pub const LATENCY_TIMED_ROUNDS: usize = 1000;

const IBV_QPT_RC: u32 = 2;
const IBV_QPT_UC: u32 = 3;

const IBV_MTU_1024: u32 = 3;
const IBV_MTU_4096: u32 = 5;

const IBV_QPS_INIT: u32 = 1;
const IBV_QPS_RTR: u32 = 2;
const IBV_QPS_RTS: u32 = 3;

const IBV_ACCESS_LOCAL_WRITE: i32 = 1;
const IBV_ACCESS_REMOTE_WRITE: i32 = 1 << 1;

const IBV_WR_RDMA_WRITE_WITH_IMM: u32 = 1;
const IBV_WR_SEND: u32 = 2;

const IBV_SEND_SIGNALED: u32 = 1 << 1;

const IBV_WC_SUCCESS: u32 = 0;
const IBV_WC_LOC_LEN_ERR: u32 = 1;
const IBV_WC_RECV_RDMA_WITH_IMM: u32 = 129;

const IBV_QP_STATE: i32 = 1 << 0;
const IBV_QP_ACCESS_FLAGS: i32 = 1 << 3;
const IBV_QP_PKEY_INDEX: i32 = 1 << 4;
const IBV_QP_PORT: i32 = 1 << 5;
const IBV_QP_AV: i32 = 1 << 7;
const IBV_QP_PATH_MTU: i32 = 1 << 8;
const IBV_QP_TIMEOUT: i32 = 1 << 9;
const IBV_QP_RETRY_CNT: i32 = 1 << 10;
const IBV_QP_RNR_RETRY: i32 = 1 << 11;
const IBV_QP_RQ_PSN: i32 = 1 << 12;
const IBV_QP_MAX_QP_RD_ATOMIC: i32 = 1 << 13;
const IBV_QP_MIN_RNR_TIMER: i32 = 1 << 15;
const IBV_QP_SQ_PSN: i32 = 1 << 16;
const IBV_QP_MAX_DEST_RD_ATOMIC: i32 = 1 << 17;
const IBV_QP_DEST_QPN: i32 = 1 << 20;

const IBV_LINK_LAYER_THUNDERBOLT: u8 = 100;

#[cfg(target_os = "macos")]
const DLOPEN_FLAGS: c_int = 0x2 | 0x4; // RTLD_NOW | RTLD_LOCAL
#[cfg(target_os = "linux")]
const DLOPEN_FLAGS: c_int = 0x2; // RTLD_NOW
#[cfg(not(any(target_os = "macos", target_os = "linux")))]
const DLOPEN_FLAGS: c_int = 0x2;

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
    fn dlerror() -> *const c_char;
    fn posix_memalign(memptr: *mut *mut c_void, alignment: usize, size: usize) -> c_int;
    fn free(ptr: *mut c_void);
    #[cfg(target_os = "macos")]
    fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: c_int) -> c_int;
}

#[inline]
fn boost_worker_thread_qos() {
    #[cfg(target_os = "macos")]
    unsafe {
        // QOS_CLASS_USER_INTERACTIVE = 0x21
        let _ = pthread_set_qos_class_self_np(0x21, 0);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RdmaQpMode {
    Auto,
    Rc,
    Uc,
}

impl RdmaQpMode {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "rc" => Ok(Self::Rc),
            "uc" => Ok(Self::Uc),
            other => bail!("unsupported --rdma-qp-type {other:?}; expected auto, rc, or uc"),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Rc => "rc",
            Self::Uc => "uc",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RdmaConfig {
    pub backend: RdmaBackend,
    pub devices: Vec<String>,
    pub qp_mode: RdmaQpMode,
    pub gid_indices: Vec<u8>,
    pub explicit_gid: bool,
    pub mtu: u32,
    pub require_rdma: bool,
    pub chunk_kb: usize,
}

impl Default for RdmaConfig {
    fn default() -> Self {
        let backend = std::env::var("RLX_RDMA_BACKEND")
            .ok()
            .and_then(|v| RdmaBackend::parse(&v).ok())
            .unwrap_or_default();
        let env_devs = std::env::var("RLX_RDMA_DEVICE").unwrap_or_default();
        let devices = parse_device_csv(&env_devs);
        let default_gid = if cfg!(target_os = "macos") { 1 } else { 2 };
        let gid_env = std::env::var("RLX_RDMA_GID_INDEX").ok();
        let explicit_gid = gid_env.as_deref().is_some_and(|s| !s.trim().is_empty());
        let gid_indices = gid_env
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .and_then(|s| parse_gid_csv(s).ok())
            .unwrap_or_else(|| vec![default_gid]);
        let mtu = std::env::var("RLX_RDMA_MTU")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .filter(|m| matches!(m, 1024 | 2048 | 4096))
            .unwrap_or(1024);
        let chunk_kb = std::env::var("RLX_RDMA_CHUNK_KB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(64);
        Self {
            backend,
            devices,
            qp_mode: RdmaQpMode::Auto,
            gid_indices,
            explicit_gid,
            mtu,
            require_rdma: false,
            chunk_kb,
        }
    }
}

impl RdmaConfig {
    pub fn gid_for_rail(&self, idx: usize) -> u8 {
        if self.gid_indices.is_empty() {
            if cfg!(target_os = "macos") {
                1
            } else {
                2
            }
        } else if idx < self.gid_indices.len() {
            self.gid_indices[idx]
        } else {
            self.gid_indices[self.gid_indices.len() - 1]
        }
    }
}

pub fn parse_device_csv(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .collect()
}

pub fn parse_gid_csv(raw: &str) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    for part in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let val: u8 = part
            .parse()
            .with_context(|| format!("invalid --rdma-gid-index entry {part:?}"))?;
        out.push(val);
    }
    if out.is_empty() {
        bail!("--rdma-gid-index requires at least one integer");
    }
    Ok(out)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RailStripe {
    pub rail_index: usize,
    pub offset: usize,
    pub len: usize,
}

/// Partition `total_bytes` across `rails` contiguous ranges aligned down/up to `align_bytes`
/// (except the final rail which absorbs any unaligned tail).
pub fn plan_rail_stripes(total_bytes: usize, rails: usize, align_bytes: usize) -> Vec<RailStripe> {
    let rails = rails.max(1);
    let align = align_bytes.max(1);
    if total_bytes == 0 {
        return (0..rails)
            .map(|r| RailStripe {
                rail_index: r,
                offset: 0,
                len: 0,
            })
            .collect();
    }
    let total_blocks = total_bytes / align;
    let mut out = Vec::with_capacity(rails);
    let mut cursor = 0usize;
    let base_blocks = total_blocks / rails;
    let extra_blocks = total_blocks % rails;
    for r in 0..rails {
        if r + 1 == rails {
            let len = total_bytes.saturating_sub(cursor);
            out.push(RailStripe {
                rail_index: r,
                offset: cursor,
                len,
            });
            cursor += len;
        } else {
            let blocks = base_blocks + usize::from(r < extra_blocks);
            let len = (blocks * align).min(total_bytes.saturating_sub(cursor));
            out.push(RailStripe {
                rail_index: r,
                offset: cursor,
                len,
            });
            cursor += len;
        }
    }
    out
}

pub fn select_qp_mode(requested: RdmaQpMode, device_name: &str, link_layer: u8) -> RdmaQpMode {
    match requested {
        RdmaQpMode::Rc => RdmaQpMode::Rc,
        RdmaQpMode::Uc => RdmaQpMode::Uc,
        RdmaQpMode::Auto => {
            if link_layer == IBV_LINK_LAYER_THUNDERBOLT
                || device_name.starts_with("rdma_en")
                || device_name.starts_with("usb4_rdma")
            {
                RdmaQpMode::Uc
            } else {
                RdmaQpMode::Rc
            }
        }
    }
}

pub fn fnv1a_64(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in data {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

pub fn format_gid_hex(gid: &[u8; 16]) -> String {
    let mut out = String::with_capacity(32);
    for b in gid {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

pub fn parse_gid_hex(hex: &str) -> Result<[u8; 16]> {
    let s = hex.trim();
    if s.len() != 32 {
        bail!("expected 32-char hex GID, got {} chars", s.len());
    }
    let mut out = [0u8; 16];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = u8::from_str_radix(&s[i * 2..i * 2 + 2], 16)
            .with_context(|| format!("invalid GID hex byte at {i}"))?;
    }
    Ok(out)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UcTransportMode {
    Auto,
    Send,
    Write,
}

impl UcTransportMode {
    pub fn from_env() -> Self {
        match std::env::var("RLX_RDMA_UC_MODE")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "write" | "rdma_write" | "imm" => Self::Write,
            "send" | "send_recv" => Self::Send,
            _ => Self::Auto,
        }
    }

    pub fn resolve_uc_write(self) -> bool {
        matches!(self, Self::Write)
    }
}

pub fn env_uc_slot_kb() -> usize {
    std::env::var("RLX_RDMA_SLOT_KB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .map(|kb| kb.clamp(4, 4096))
        .unwrap_or(4)
}

pub fn resolve_qps_per_dev(_cfg: &RdmaConfig) -> usize {
    if let Ok(raw) = std::env::var("RLX_RDMA_QPS_PER_DEV") {
        if let Ok(val) = raw.trim().parse::<usize>() {
            if val >= 1 {
                return val.clamp(1, 2);
            }
        }
    }
    // Single QP/context per physical rdma_en* port: opening >1 concurrent context
    // on M2 Ultra macOS 27.2 triggers AppleThunderboltRDMA (dart-acio3) IODART panics,
    // and Q=1 already saturates dual-40 Gbps TB4 (~74.9 Gbps / 9.36 GB/s).
    1
}

pub fn mr_data_bytes_for_qps(qps_per_dev: usize) -> usize {
    if qps_per_dev >= 2 {
        MR_DATA_BYTES_Q2
    } else {
        MR_DATA_BYTES_Q1
    }
}

pub fn expand_rail_specs(cfg: &RdmaConfig, qps_per_dev: usize, total_rails: usize) -> Vec<(Option<String>, u8)> {
    let q = qps_per_dev.max(1);
    let phys = if cfg.devices.is_empty() {
        (total_rails / q).max(1)
    } else {
        cfg.devices.len()
    };
    let mut out = Vec::with_capacity(phys * q);
    for _qp_idx in 0..q {
        for dev_idx in 0..phys {
            let dev = cfg.devices.get(dev_idx).cloned();
            let gid = cfg.gid_for_rail(dev_idx);
            out.push((dev, gid));
        }
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UcWindowPlan {
    pub slot_bytes: usize,
    pub max_recv_wr: usize,
    pub credit_slots: usize,
    pub credit_bytes: usize,
}

/// Compute pipelined in-band-credit window parameters for `UC SEND/RECV` so
/// 2 windows fit cleanly in the receiver ring and 3 windows fit within `mr_data_bytes`.
pub fn plan_uc_window(max_recv_wr: usize, slot_bytes: usize, mr_data_bytes: usize) -> UcWindowPlan {
    let slot = slot_bytes.max(TB_PACKET);
    let max_wr = max_recv_wr.max(3);
    let max_credit_bytes = mr_data_bytes / 3;
    let max_slots_by_bytes = (max_credit_bytes / slot).max(1);
    let mut credit_slots = (max_wr / 3).max(1).min(max_slots_by_bytes);
    if credit_slots >= 256 {
        credit_slots = (credit_slots / 256) * 256;
    }
    let credit_bytes = (credit_slots * slot).min(max_credit_bytes).max(slot);
    UcWindowPlan {
        slot_bytes: slot,
        max_recv_wr: max_wr,
        credit_slots,
        credit_bytes,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HandshakeRail {
    pub qpn: u32,
    pub lid: u16,
    pub gid_hex: String,
    pub gid_index: u8,
    pub qp_mode: RdmaQpMode,
    pub remote_addr: u64,
    pub rkey: u32,
    pub max_msg_sz: u32,
    pub max_recv_wr: u32,
}

impl HandshakeRail {
    fn to_json(&self) -> Value {
        json!({
            "qpn": self.qpn,
            "lid": self.lid,
            "gid_hex": self.gid_hex,
            "gid_index": self.gid_index,
            "qp_mode": self.qp_mode.as_str(),
            "remote_addr": self.remote_addr,
            "rkey": self.rkey,
            "max_msg_sz": self.max_msg_sz,
            "max_recv_wr": self.max_recv_wr,
        })
    }

    fn from_json(v: &Value) -> Result<Self> {
        Ok(Self {
            qpn: v.get("qpn").and_then(Value::as_u64).context("rail.qpn")? as u32,
            lid: v.get("lid").and_then(Value::as_u64).unwrap_or(0) as u16,
            gid_hex: v
                .get("gid_hex")
                .and_then(Value::as_str)
                .context("rail.gid_hex")?
                .to_owned(),
            gid_index: v.get("gid_index").and_then(Value::as_u64).unwrap_or(0) as u8,
            qp_mode: RdmaQpMode::parse(
                v.get("qp_mode").and_then(Value::as_str).unwrap_or("uc"),
            )?,
            remote_addr: v.get("remote_addr").and_then(Value::as_u64).unwrap_or(0),
            rkey: v.get("rkey").and_then(Value::as_u64).unwrap_or(0) as u32,
            max_msg_sz: v.get("max_msg_sz").and_then(Value::as_u64).unwrap_or(0) as u32,
            max_recv_wr: v.get("max_recv_wr").and_then(Value::as_u64).unwrap_or(1024) as u32,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AqcHandshakeCoords {
    pub platform: String,
    pub mac: String,
    pub ip6: String,
    pub gid_hex: String,
    pub qpn: u32,
    pub psn: u32,
    pub rkey: u32,
    pub vaddr: u64,
    pub mtu: u32,
    pub device: String,
}

impl AqcHandshakeCoords {
    fn to_json(&self) -> Value {
        json!({
            "platform": self.platform,
            "mac": self.mac,
            "ip6": self.ip6,
            "gid_hex": self.gid_hex,
            "qpn": self.qpn,
            "psn": self.psn,
            "rkey": self.rkey,
            "vaddr": self.vaddr,
            "mtu": self.mtu,
            "device": self.device,
        })
    }

    fn from_json(v: &Value) -> Result<Self> {
        Ok(Self {
            platform: v
                .get("platform")
                .and_then(Value::as_str)
                .context("aqc.platform")?
                .to_owned(),
            mac: v.get("mac").and_then(Value::as_str).context("aqc.mac")?.to_owned(),
            ip6: v.get("ip6").and_then(Value::as_str).context("aqc.ip6")?.to_owned(),
            gid_hex: v
                .get("gid_hex")
                .and_then(Value::as_str)
                .context("aqc.gid_hex")?
                .to_owned(),
            qpn: v.get("qpn").and_then(Value::as_u64).context("aqc.qpn")? as u32,
            psn: v.get("psn").and_then(Value::as_u64).context("aqc.psn")? as u32,
            rkey: v.get("rkey").and_then(Value::as_u64).unwrap_or(0) as u32,
            vaddr: v.get("vaddr").and_then(Value::as_u64).unwrap_or(0),
            mtu: v.get("mtu").and_then(Value::as_u64).unwrap_or(1024) as u32,
            device: v.get("device").and_then(Value::as_str).unwrap_or("").to_owned(),
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HandshakeReq {
    pub op: String,
    pub model: String,
    pub meta_json: String,
    pub total_bytes: usize,
    pub iters: usize,
    pub qps_per_dev: usize,
    pub uc_write: bool,
    pub slot_kb: usize,
    pub rails: Vec<HandshakeRail>,
    pub backend: String,
    pub aqc: Option<AqcHandshakeCoords>,
}

impl HandshakeReq {
    fn to_json(&self) -> Value {
        let mut obj = json!({
            "op": self.op,
            "model": self.model,
            "meta_json": self.meta_json,
            "total_bytes": self.total_bytes,
            "iters": self.iters,
            "qps_per_dev": self.qps_per_dev,
            "uc_write": self.uc_write,
            "slot_kb": self.slot_kb,
            "rails": self.rails.iter().map(HandshakeRail::to_json).collect::<Vec<_>>(),
            "backend": self.backend,
        });
        if let Some(ref aqc) = self.aqc
            && let Some(map) = obj.as_object_mut()
        {
            map.insert("aqc".to_owned(), aqc.to_json());
        }
        obj
    }

    fn from_json(v: &Value) -> Result<Self> {
        let arr = v
            .get("rails")
            .and_then(Value::as_array)
            .context("handshake.rails")?;
        let mut rails = Vec::with_capacity(arr.len());
        for item in arr {
            rails.push(HandshakeRail::from_json(item)?);
        }
        let backend = v
            .get("backend")
            .and_then(Value::as_str)
            .unwrap_or("auto")
            .to_owned();
        let aqc = match v.get("aqc") {
            Some(a) if !a.is_null() => Some(AqcHandshakeCoords::from_json(a)?),
            _ => None,
        };
        Ok(Self {
            op: v.get("op").and_then(Value::as_str).context("handshake.op")?.to_owned(),
            model: v.get("model").and_then(Value::as_str).unwrap_or("").to_owned(),
            meta_json: v.get("meta_json").and_then(Value::as_str).unwrap_or("{}").to_owned(),
            total_bytes: v.get("total_bytes").and_then(Value::as_u64).context("handshake.total_bytes")?
                as usize,
            iters: v.get("iters").and_then(Value::as_u64).unwrap_or(1).max(1) as usize,
            qps_per_dev: v.get("qps_per_dev").and_then(Value::as_u64).unwrap_or(1).clamp(1, 4) as usize,
            uc_write: v.get("uc_write").and_then(Value::as_bool).unwrap_or(false),
            slot_kb: v.get("slot_kb").and_then(Value::as_u64).unwrap_or(4).clamp(4, 4096) as usize,
            rails,
            backend,
            aqc,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HandshakeResp {
    pub ok: bool,
    pub error: String,
    pub rails: Vec<HandshakeRail>,
    pub backend: String,
    pub aqc: Option<AqcHandshakeCoords>,
}

impl HandshakeResp {
    fn to_json(&self) -> Value {
        let mut obj = json!({
            "ok": self.ok,
            "error": self.error,
            "rails": self.rails.iter().map(HandshakeRail::to_json).collect::<Vec<_>>(),
            "backend": self.backend,
        });
        if let Some(ref aqc) = self.aqc
            && let Some(map) = obj.as_object_mut()
        {
            map.insert("aqc".to_owned(), aqc.to_json());
        }
        obj
    }

    fn from_json(v: &Value) -> Result<Self> {
        let arr = v
            .get("rails")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let mut rails = Vec::with_capacity(arr.len());
        for item in arr {
            rails.push(HandshakeRail::from_json(item)?);
        }
        let backend = v
            .get("backend")
            .and_then(Value::as_str)
            .unwrap_or("auto")
            .to_owned();
        let aqc = match v.get("aqc") {
            Some(a) if !a.is_null() => Some(AqcHandshakeCoords::from_json(a)?),
            _ => None,
        };
        Ok(Self {
            ok: v.get("ok").and_then(Value::as_bool).unwrap_or(false),
            error: v.get("error").and_then(Value::as_str).unwrap_or("").to_owned(),
            rails,
            backend,
            aqc,
        })
    }
}

pub fn write_tagged_json<W: Write>(w: &mut W, magic: &[u8; 8], val: &Value) -> Result<()> {
    let body = serde_json::to_vec(val)?;
    let len_u32 = u32::try_from(body.len()).context("handshake JSON exceeds 4 GiB")?;
    w.write_all(magic)?;
    w.write_all(&len_u32.to_le_bytes())?;
    w.write_all(&body)?;
    w.flush()?;
    Ok(())
}

pub fn read_tagged_json<R: Read>(
    r: &mut R,
    expected_magic: &[u8; 8],
    prefetched_magic: Option<[u8; 8]>,
) -> Result<Value> {
    let magic = match prefetched_magic {
        Some(m) => m,
        None => {
            let mut m = [0u8; 8];
            r.read_exact(&mut m).context("reading tagged RDMA magic")?;
            m
        }
    };
    if &magic != expected_magic {
        bail!("invalid RDMA magic: expected {expected_magic:?}, got {magic:?}");
    }
    let mut len_buf = [0u8; 4];
    r.read_exact(&mut len_buf).context("reading tagged RDMA frame length")?;
    let len = u32::from_le_bytes(len_buf) as usize;
    if len == 0 || len > 16 * 1024 * 1024 {
        bail!("invalid tagged RDMA frame length: {len}");
    }
    let mut body = vec![0u8; len];
    r.read_exact(&mut body).context("reading tagged RDMA frame body")?;
    serde_json::from_slice(&body).context("decoding tagged RDMA JSON")
}

pub fn write_magic_value<W: Write>(w: &mut W, val: &Value) -> Result<()> {
    write_tagged_json(w, RLXRDMA1_MAGIC, val)
}

pub fn read_magic_value<R: Read>(r: &mut R, prefetched_magic: Option<[u8; 8]>) -> Result<Value> {
    read_tagged_json(r, RLXRDMA1_MAGIC, prefetched_magic)
}

// ============================================================================
// C ABI structures verified byte-for-byte against:
// - macOS SDK /usr/include/infiniband/verbs.h
// - Fedora rdma-core /usr/include/infiniband/verbs.h
// - MelonDMA libibverbs_compat/include/infiniband/verbs.h
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VerbsAbi {
    RdmaCore,
    MelonDma,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IbvSge {
    addr: u64,
    length: u32,
    lkey: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct IbvRecvWr {
    wr_id: u64,
    next: *mut IbvRecvWr,
    sg_list: *mut IbvSge,
    num_sge: c_int,
    _pad: c_int,
}

impl Default for IbvRecvWr {
    fn default() -> Self {
        Self {
            wr_id: 0,
            next: ptr::null_mut(),
            sg_list: ptr::null_mut(),
            num_sge: 0,
            _pad: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct IbvSendWr {
    wr_id: u64,
    next: *mut IbvSendWr,
    sg_list: *mut IbvSge,
    num_sge: c_int,
    opcode: u32,
    send_flags: u32,
    imm_data: u32,
    remote_addr: u64,
    rkey: u32,
    _tail: [u8; 76],
}

impl Default for IbvSendWr {
    fn default() -> Self {
        Self {
            wr_id: 0,
            next: ptr::null_mut(),
            sg_list: ptr::null_mut(),
            num_sge: 0,
            opcode: 0,
            send_flags: 0,
            imm_data: 0,
            remote_addr: 0,
            rkey: 0,
            _tail: [0u8; 76],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IbvWc {
    wr_id: u64,
    status: u32,
    opcode: u32,
    vendor_err: u32,
    byte_len: u32,
    imm_data: u32,
    qp_num: u32,
    src_qp: u32,
    wc_flags: u32,
    _tail: [u8; 8],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IbvQpCap {
    max_send_wr: u32,
    max_recv_wr: u32,
    max_send_sge: u32,
    max_recv_sge: u32,
    max_inline_data: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct IbvQpInitAttr {
    qp_context: *mut c_void,
    send_cq: *mut c_void,
    recv_cq: *mut c_void,
    srq: *mut c_void,
    cap: IbvQpCap,
    qp_type: u32,
    sq_sig_all: c_int,
    _pad: u32,
}

impl Default for IbvQpInitAttr {
    fn default() -> Self {
        Self {
            qp_context: ptr::null_mut(),
            send_cq: ptr::null_mut(),
            recv_cq: ptr::null_mut(),
            srq: ptr::null_mut(),
            cap: IbvQpCap::default(),
            qp_type: 0,
            sq_sig_all: 0,
            _pad: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IbvAhAttr {
    dgid: [u8; 16],
    flow_label: u32,
    sgid_index: u8,
    hop_limit: u8,
    traffic_class: u8,
    _pad0: u8,
    dlid: u16,
    sl: u8,
    src_path_bits: u8,
    static_rate: u8,
    is_global: u8,
    port_num: u8,
    _pad1: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RdmaCoreQpAttr {
    qp_state: u32,
    cur_qp_state: u32,
    path_mtu: u32,
    path_mig_state: u32,
    qkey: u32,
    rq_psn: u32,
    sq_psn: u32,
    dest_qp_num: u32,
    qp_access_flags: u32,
    cap: IbvQpCap,
    ah_attr: IbvAhAttr,
    alt_ah_attr: IbvAhAttr,
    pkey_index: u16,
    alt_pkey_index: u16,
    en_sqd_async_notify: u8,
    sq_draining: u8,
    max_rd_atomic: u8,
    max_dest_rd_atomic: u8,
    min_rnr_timer: u8,
    port_num: u8,
    timeout: u8,
    retry_cnt: u8,
    rnr_retry: u8,
    alt_port_num: u8,
    alt_timeout: u8,
    _pad: u8,
    rate_limit: u32,
    _pad2: u32,
}

impl Default for RdmaCoreQpAttr {
    fn default() -> Self {
        // SAFETY: plain integer/byte C struct.
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MelonQpAttr {
    qp_state: u32,
    cur_qp_state: u32,
    path_mtu: u32,
    rq_psn: u32,
    sq_psn: u32,
    dest_qp_num: u32,
    qp_access_flags: i32,
    ah_attr: IbvAhAttr,
    pkey_index: u16,
    port_num: u8,
    timeout: u8,
    retry_cnt: u8,
    rnr_retry: u8,
    _pad: u16,
    max_rd_atomic: u32,
    max_dest_rd_atomic: u32,
    min_rnr_timer: u32,
    qkey: u32,
    _pad2: [u8; 12],
}

impl Default for MelonQpAttr {
    fn default() -> Self {
        // SAFETY: plain integer/byte C struct.
        unsafe { std::mem::zeroed() }
    }
}

type FnGetDeviceList = unsafe extern "C" fn(*mut c_int) -> *mut *mut c_void;
type FnFreeDeviceList = unsafe extern "C" fn(*mut *mut c_void);
type FnGetDeviceName = unsafe extern "C" fn(*mut c_void) -> *const c_char;
type FnOpenDevice = unsafe extern "C" fn(*mut c_void) -> *mut c_void;
type FnCloseDevice = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnQueryPort = unsafe extern "C" fn(*mut c_void, u8, *mut u8) -> c_int;
type FnQueryGid = unsafe extern "C" fn(*mut c_void, u8, c_int, *mut [u8; 16]) -> c_int;
type FnAllocPd = unsafe extern "C" fn(*mut c_void) -> *mut c_void;
type FnDeallocPd = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnRegMr = unsafe extern "C" fn(*mut c_void, *mut c_void, usize, c_int) -> *mut c_void;
type FnDeregMr = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnCreateCq =
    unsafe extern "C" fn(*mut c_void, c_int, *mut c_void, *mut c_void, c_int) -> *mut c_void;
type FnDestroyCq = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnCreateQp = unsafe extern "C" fn(*mut c_void, *mut IbvQpInitAttr) -> *mut c_void;
type FnModifyQp = unsafe extern "C" fn(*mut c_void, *mut c_void, c_int) -> c_int;
type FnQueryQp =
    unsafe extern "C" fn(*mut c_void, *mut c_void, c_int, *mut IbvQpInitAttr) -> c_int;
type FnDestroyQp = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnPostSend =
    unsafe extern "C" fn(*mut c_void, *mut IbvSendWr, *mut *mut IbvSendWr) -> c_int;
type FnPostRecv =
    unsafe extern "C" fn(*mut c_void, *mut IbvRecvWr, *mut *mut IbvRecvWr) -> c_int;
type FnPollCq = unsafe extern "C" fn(*mut c_void, c_int, *mut IbvWc) -> c_int;

struct VerbsLib {
    handle: *mut c_void,
    abi: VerbsAbi,
    path: String,
    get_device_list: FnGetDeviceList,
    free_device_list: FnFreeDeviceList,
    get_device_name: FnGetDeviceName,
    open_device: FnOpenDevice,
    close_device: FnCloseDevice,
    query_port: FnQueryPort,
    query_gid: FnQueryGid,
    alloc_pd: FnAllocPd,
    dealloc_pd: FnDeallocPd,
    reg_mr: FnRegMr,
    dereg_mr: FnDeregMr,
    create_cq: FnCreateCq,
    destroy_cq: FnDestroyCq,
    create_qp: FnCreateQp,
    modify_qp: FnModifyQp,
    #[allow(dead_code)]
    query_qp: FnQueryQp,
    destroy_qp: FnDestroyQp,
    melon_post_send: Option<FnPostSend>,
    melon_post_recv: Option<FnPostRecv>,
    melon_poll_cq: Option<FnPollCq>,
}

// SAFETY: `VerbsLib` holds process-wide `dlopen` handle and immutable function pointers.
unsafe impl Send for VerbsLib {}
unsafe impl Sync for VerbsLib {}

impl Drop for VerbsLib {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                dlclose(self.handle);
            }
        }
    }
}

unsafe fn load_sym<T>(handle: *mut c_void, name: &str) -> Result<T> {
    let cname = CString::new(name)?;
    let sym = unsafe { dlsym(handle, cname.as_ptr()) };
    if sym.is_null() {
        bail!("dlsym({name:?}) failed: symbol not found");
    }
    Ok(unsafe { std::mem::transmute_copy(&sym) })
}

unsafe fn load_opt_sym<T>(handle: *mut c_void, name: &str) -> Option<T> {
    let cname = CString::new(name).ok()?;
    let sym = unsafe { dlsym(handle, cname.as_ptr()) };
    if sym.is_null() {
        None
    } else {
        Some(unsafe { std::mem::transmute_copy(&sym) })
    }
}

fn candidate_library_paths(devices: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    if let Ok(env_path) = std::env::var("RLX_RDMA_LIB") {
        if !env_path.trim().is_empty() {
            out.push(env_path.trim().to_owned());
        }
    }
    #[cfg(target_os = "macos")]
    {
        let wants_melon = devices.iter().any(|d| {
            d.starts_with("mlx5_") || d.starts_with("roce") || d.starts_with("melondma")
        });
        let melon_paths = [
            "/Users/reckon/melondma/src/dext/build/libibverbs.dylib",
            "/Users/reckon/projects/ron/melondma/src/dext/build/libibverbs.dylib",
        ];
        if wants_melon {
            for p in melon_paths {
                out.push(p.to_owned());
            }
            out.push("/usr/lib/librdma.dylib".to_owned());
        } else {
            out.push("/usr/lib/librdma.dylib".to_owned());
            for p in melon_paths {
                out.push(p.to_owned());
            }
        }
    }
    #[cfg(target_os = "linux")]
    {
        let _ = devices;
        out.push("libibverbs.so.1".to_owned());
        out.push("libibverbs.so".to_owned());
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        let _ = devices;
    }
    out
}

impl VerbsLib {
    fn open(devices: &[String]) -> Result<Arc<Self>> {
        let candidates = candidate_library_paths(devices);
        let mut errs = Vec::new();
        for path in candidates {
            let cpath = match CString::new(path.as_str()) {
                Ok(c) => c,
                Err(_) => continue,
            };
            let handle = unsafe { dlopen(cpath.as_ptr(), DLOPEN_FLAGS) };
            if handle.is_null() {
                let err = unsafe {
                    let p = dlerror();
                    if p.is_null() {
                        "dlopen failed".to_owned()
                    } else {
                        CStr::from_ptr(p).to_string_lossy().into_owned()
                    }
                };
                errs.push(format!("{path}: {err}"));
                continue;
            }
            unsafe {
                let has_melon_cfg: Option<*mut c_void> =
                    load_opt_sym(handle, "ibv_mlx5_configure_roce");
                let melon_post_send: Option<FnPostSend> = load_opt_sym(handle, "ibv_post_send");
                let melon_post_recv: Option<FnPostRecv> = load_opt_sym(handle, "ibv_post_recv");
                let melon_poll_cq: Option<FnPollCq> = load_opt_sym(handle, "ibv_poll_cq");
                let abi = if has_melon_cfg.is_some()
                    && melon_post_send.is_some()
                    && melon_post_recv.is_some()
                    && melon_poll_cq.is_some()
                {
                    VerbsAbi::MelonDma
                } else {
                    VerbsAbi::RdmaCore
                };
                let lib = Arc::new(Self {
                    handle,
                    abi,
                    path: path.clone(),
                    get_device_list: load_sym(handle, "ibv_get_device_list")?,
                    free_device_list: load_sym(handle, "ibv_free_device_list")?,
                    get_device_name: load_sym(handle, "ibv_get_device_name")?,
                    open_device: load_sym(handle, "ibv_open_device")?,
                    close_device: load_sym(handle, "ibv_close_device")?,
                    query_port: load_sym(handle, "ibv_query_port")?,
                    query_gid: load_sym(handle, "ibv_query_gid")?,
                    alloc_pd: load_sym(handle, "ibv_alloc_pd")?,
                    dealloc_pd: load_sym(handle, "ibv_dealloc_pd")?,
                    reg_mr: load_sym(handle, "ibv_reg_mr")?,
                    dereg_mr: load_sym(handle, "ibv_dereg_mr")?,
                    create_cq: load_sym(handle, "ibv_create_cq")?,
                    destroy_cq: load_sym(handle, "ibv_destroy_cq")?,
                    create_qp: load_sym(handle, "ibv_create_qp")?,
                    modify_qp: load_sym(handle, "ibv_modify_qp")?,
                    query_qp: load_sym(handle, "ibv_query_qp")?,
                    destroy_qp: load_sym(handle, "ibv_destroy_qp")?,
                    melon_post_send,
                    melon_post_recv,
                    melon_poll_cq,
                });
                return Ok(lib);
            }
        }
        bail!("failed to load any libibverbs/librdma library: {}", errs.join("; "))
    }

    #[inline]
    unsafe fn qp_ctx(&self, qp: *mut c_void) -> *mut c_void {
        // `ibv_qp.context` is at offset 0 on both RdmaCore and MelonDma.
        unsafe { *(qp as *const *mut c_void) }
    }

    #[inline]
    unsafe fn cq_ctx(&self, cq: *mut c_void) -> *mut c_void {
        // `ibv_cq.context` is at offset 0 on both RdmaCore and MelonDma.
        unsafe { *(cq as *const *mut c_void) }
    }

    #[inline]
    unsafe fn qp_num(&self, qp: *mut c_void) -> u32 {
        let off = match self.abi {
            VerbsAbi::RdmaCore => 52usize,
            VerbsAbi::MelonDma => 40usize,
        };
        unsafe { *((qp as *const u8).add(off) as *const u32) }
    }

    #[inline]
    unsafe fn mr_lkey_rkey(&self, mr: *mut c_void) -> (u32, u32) {
        let base = mr as *const u8;
        unsafe {
            let lkey = *(base.add(36) as *const u32);
            let rkey = *(base.add(40) as *const u32);
            (lkey, rkey)
        }
    }

    #[inline]
    unsafe fn post_send(
        &self,
        qp: *mut c_void,
        wr: *mut IbvSendWr,
        bad: *mut *mut IbvSendWr,
    ) -> c_int {
        unsafe {
            match self.abi {
                VerbsAbi::MelonDma => (self.melon_post_send.unwrap_unchecked())(qp, wr, bad),
                VerbsAbi::RdmaCore => {
                    let ctx = self.qp_ctx(qp) as *const u8;
                    let f: FnPostSend =
                        std::mem::transmute_copy(&*(ctx.add(208) as *const *mut c_void));
                    f(qp, wr, bad)
                }
            }
        }
    }

    #[inline]
    unsafe fn post_recv(
        &self,
        qp: *mut c_void,
        wr: *mut IbvRecvWr,
        bad: *mut *mut IbvRecvWr,
    ) -> c_int {
        unsafe {
            match self.abi {
                VerbsAbi::MelonDma => (self.melon_post_recv.unwrap_unchecked())(qp, wr, bad),
                VerbsAbi::RdmaCore => {
                    let ctx = self.qp_ctx(qp) as *const u8;
                    let f: FnPostRecv =
                        std::mem::transmute_copy(&*(ctx.add(216) as *const *mut c_void));
                    f(qp, wr, bad)
                }
            }
        }
    }

    #[inline]
    unsafe fn poll_cq(&self, cq: *mut c_void, num_entries: c_int, wc: *mut IbvWc) -> c_int {
        unsafe {
            match self.abi {
                VerbsAbi::MelonDma => (self.melon_poll_cq.unwrap_unchecked())(cq, num_entries, wc),
                VerbsAbi::RdmaCore => {
                    let ctx = self.cq_ctx(cq) as *const u8;
                    let f: FnPollCq =
                        std::mem::transmute_copy(&*(ctx.add(96) as *const *mut c_void));
                    f(cq, num_entries, wc)
                }
            }
        }
    }
}

struct AlignedBuf {
    ptr: *mut u8,
    len: usize,
}

unsafe impl Send for AlignedBuf {}
unsafe impl Sync for AlignedBuf {}

impl AlignedBuf {
    fn new_page_aligned(len: usize) -> Result<Self> {
        let alloc_len = len.max(16384);
        let mut raw: *mut c_void = ptr::null_mut();
        let rc = unsafe { posix_memalign(&mut raw, 16384, alloc_len) };
        if rc != 0 || raw.is_null() {
            bail!("posix_memalign(16384, {alloc_len}) failed rc={rc}");
        }
        unsafe {
            ptr::write_bytes(raw as *mut u8, 0, alloc_len);
        }
        Ok(Self {
            ptr: raw as *mut u8,
            len: alloc_len,
        })
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    fn as_ptr_u64(&self) -> u64 {
        self.ptr as usize as u64
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                free(self.ptr as *mut c_void);
            }
        }
    }
}

struct RegisteredMr {
    lib: Arc<VerbsLib>,
    mr: *mut c_void,
    lkey: u32,
    rkey: u32,
    buf: AlignedBuf,
}

unsafe impl Send for RegisteredMr {}
unsafe impl Sync for RegisteredMr {}

impl RegisteredMr {
    fn alloc_and_reg(
        lib: Arc<VerbsLib>,
        pd: *mut c_void,
        size: usize,
        access: i32,
    ) -> Result<Self> {
        let buf = AlignedBuf::new_page_aligned(size)?;
        let mr = unsafe { (lib.reg_mr)(pd, buf.ptr as *mut c_void, buf.len, access) };
        if mr.is_null() {
            let err = std::io::Error::last_os_error();
            bail!("ibv_reg_mr(len={}, access={access}) failed: {err}", buf.len);
        }
        let (lkey, rkey) = unsafe { lib.mr_lkey_rkey(mr) };
        Ok(Self {
            lib,
            mr,
            lkey,
            rkey,
            buf,
        })
    }
}

impl Drop for RegisteredMr {
    fn drop(&mut self) {
        if !self.mr.is_null() {
            unsafe {
                let _ = (self.lib.dereg_mr)(self.mr);
            }
        }
    }
}

#[derive(Debug, Clone)]
struct PortInfo {
    state: u32,
    active_mtu: u32,
    max_msg_sz: u32,
    lid: u16,
    link_layer: u8,
}

struct RdmaEndpoint {
    lib: Arc<VerbsLib>,
    #[allow(dead_code)]
    device_name: String,
    gid_index: u8,
    gid: [u8; 16],
    port: PortInfo,
    qp_mode: RdmaQpMode,
    supports_remote_write: bool,
    mr_data_bytes: usize,
    ack_region_offset: usize,
    ctx: *mut c_void,
    pd: *mut c_void,
    send_cq: *mut c_void,
    recv_cq: *mut c_void,
    qp: *mut c_void,
    qpn: u32,
    max_send_wr: usize,
    max_recv_wr: usize,
    mr: Option<RegisteredMr>,
}

unsafe impl Send for RdmaEndpoint {}
unsafe impl Sync for RdmaEndpoint {}

impl Drop for RdmaEndpoint {
    fn drop(&mut self) {
        self.mr = None;
        unsafe {
            if !self.qp.is_null() {
                let _ = (self.lib.destroy_qp)(self.qp);
            }
            if !self.send_cq.is_null() {
                let _ = (self.lib.destroy_cq)(self.send_cq);
            }
            if !self.recv_cq.is_null() {
                let _ = (self.lib.destroy_cq)(self.recv_cq);
            }
            if !self.pd.is_null() {
                let _ = (self.lib.dealloc_pd)(self.pd);
            }
            if !self.ctx.is_null() {
                let _ = (self.lib.close_device)(self.ctx);
            }
        }
    }
}

fn query_port_info(lib: &VerbsLib, ctx: *mut c_void, port_num: u8) -> Result<PortInfo> {
    let mut buf = [0u8; 64];
    let rc = unsafe { (lib.query_port)(ctx, port_num, buf.as_mut_ptr()) };
    if rc != 0 {
        bail!("ibv_query_port(port={port_num}) failed rc={rc}");
    }
    let state = u32::from_ne_bytes(buf[0..4].try_into().unwrap());
    let active_mtu = u32::from_ne_bytes(buf[8..12].try_into().unwrap());
    let (max_msg_sz, lid, link_layer) = match lib.abi {
        VerbsAbi::RdmaCore => (
            u32::from_ne_bytes(buf[20..24].try_into().unwrap()),
            u16::from_ne_bytes(buf[34..36].try_into().unwrap()),
            buf[46],
        ),
        VerbsAbi::MelonDma => (
            u32::from_ne_bytes(buf[20..24].try_into().unwrap()),
            0u16,
            buf[39],
        ),
    };
    Ok(PortInfo {
        state,
        active_mtu,
        max_msg_sz,
        lid,
        link_layer,
    })
}

fn modify_qp_init(lib: &VerbsLib, qp: *mut c_void, access_flags: i32) -> Result<()> {
    let mask = IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS;
    let rc = match lib.abi {
        VerbsAbi::RdmaCore => {
            let mut attr = RdmaCoreQpAttr::default();
            attr.qp_state = IBV_QPS_INIT;
            attr.pkey_index = 0;
            attr.port_num = 1;
            attr.qp_access_flags = access_flags as u32;
            unsafe { (lib.modify_qp)(qp, &mut attr as *mut _ as *mut c_void, mask) }
        }
        VerbsAbi::MelonDma => {
            let mut attr = MelonQpAttr::default();
            attr.qp_state = IBV_QPS_INIT;
            attr.pkey_index = 0;
            attr.port_num = 1;
            attr.qp_access_flags = access_flags;
            unsafe { (lib.modify_qp)(qp, &mut attr as *mut _ as *mut c_void, mask) }
        }
    };
    if rc != 0 {
        let err = std::io::Error::last_os_error();
        bail!("ibv_modify_qp(INIT) failed rc={rc} os={err}");
    }
    Ok(())
}

fn modify_qp_rtr(
    lib: &VerbsLib,
    qp: *mut c_void,
    mode: RdmaQpMode,
    mtu: u32,
    local_gid_idx: u8,
    peer_qpn: u32,
    peer_lid: u16,
    peer_gid: [u8; 16],
) -> Result<()> {
    let min_mask = IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN;
    let full_mask = if mode == RdmaQpMode::Rc {
        min_mask | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER
    } else {
        min_mask
    };
    let mtus: &[u32] = if mtu >= IBV_MTU_4096 {
        &[IBV_MTU_4096, IBV_MTU_1024]
    } else {
        &[mtu.max(IBV_MTU_1024), IBV_MTU_1024]
    };
    let masks: &[i32] = if full_mask != min_mask {
        &[full_mask, min_mask]
    } else {
        &[min_mask]
    };

    let mut last_err = String::new();
    for &try_mtu in mtus {
        for &mask in masks {
            let rc = match lib.abi {
                VerbsAbi::RdmaCore => {
                    let mut attr = RdmaCoreQpAttr::default();
                    attr.qp_state = IBV_QPS_RTR;
                    attr.path_mtu = try_mtu;
                    attr.dest_qp_num = peer_qpn;
                    attr.rq_psn = 7;
                    attr.max_dest_rd_atomic = if mode == RdmaQpMode::Rc { 1 } else { 0 };
                    attr.min_rnr_timer = if mode == RdmaQpMode::Rc { 12 } else { 0 };
                    attr.ah_attr.is_global = 1;
                    attr.ah_attr.dlid = peer_lid;
                    attr.ah_attr.port_num = 1;
                    attr.ah_attr.hop_limit = 1;
                    attr.ah_attr.sgid_index = local_gid_idx;
                    attr.ah_attr.dgid = peer_gid;
                    unsafe { (lib.modify_qp)(qp, &mut attr as *mut _ as *mut c_void, mask) }
                }
                VerbsAbi::MelonDma => {
                    let mut attr = MelonQpAttr::default();
                    attr.qp_state = IBV_QPS_RTR;
                    attr.path_mtu = try_mtu;
                    attr.dest_qp_num = peer_qpn;
                    attr.rq_psn = 7;
                    attr.max_dest_rd_atomic = if mode == RdmaQpMode::Rc { 1 } else { 0 };
                    attr.min_rnr_timer = if mode == RdmaQpMode::Rc { 12 } else { 0 };
                    attr.ah_attr.is_global = 1;
                    attr.ah_attr.dlid = peer_lid;
                    attr.ah_attr.port_num = 1;
                    attr.ah_attr.hop_limit = 1;
                    attr.ah_attr.sgid_index = local_gid_idx;
                    attr.ah_attr.dgid = peer_gid;
                    unsafe { (lib.modify_qp)(qp, &mut attr as *mut _ as *mut c_void, mask) }
                }
            };
            if rc == 0 {
                return Ok(());
            }
            let os = std::io::Error::last_os_error();
            last_err = format!("rc={rc} mtu={try_mtu} mask=0x{mask:x} os={os}");
        }
    }
    bail!("ibv_modify_qp(RTR) failed: {last_err}")
}

fn modify_qp_rts(lib: &VerbsLib, qp: *mut c_void, mode: RdmaQpMode) -> Result<()> {
    let min_mask = IBV_QP_STATE | IBV_QP_SQ_PSN;
    let full_mask = if mode == RdmaQpMode::Rc {
        min_mask
            | IBV_QP_TIMEOUT
            | IBV_QP_RETRY_CNT
            | IBV_QP_RNR_RETRY
            | IBV_QP_MAX_QP_RD_ATOMIC
    } else {
        min_mask | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY
    };
    let mut last_err = String::new();
    for &mask in &[full_mask, min_mask] {
        let rc = match lib.abi {
            VerbsAbi::RdmaCore => {
                let mut attr = RdmaCoreQpAttr::default();
                attr.qp_state = IBV_QPS_RTS;
                attr.sq_psn = 7;
                attr.timeout = 14;
                attr.retry_cnt = 7;
                attr.rnr_retry = 7;
                attr.max_rd_atomic = if mode == RdmaQpMode::Rc { 1 } else { 0 };
                unsafe { (lib.modify_qp)(qp, &mut attr as *mut _ as *mut c_void, mask) }
            }
            VerbsAbi::MelonDma => {
                let mut attr = MelonQpAttr::default();
                attr.qp_state = IBV_QPS_RTS;
                attr.sq_psn = 7;
                attr.timeout = 14;
                attr.retry_cnt = 7;
                attr.rnr_retry = 7;
                attr.max_rd_atomic = if mode == RdmaQpMode::Rc { 1 } else { 0 };
                unsafe { (lib.modify_qp)(qp, &mut attr as *mut _ as *mut c_void, mask) }
            }
        };
        if rc == 0 {
            return Ok(());
        }
        let os = std::io::Error::last_os_error();
        last_err = format!("rc={rc} mask=0x{mask:x} os={os}");
    }
    bail!("ibv_modify_qp(RTS) failed: {last_err}")
}

impl RdmaEndpoint {
    fn open(
        lib: Arc<VerbsLib>,
        want_device: Option<&str>,
        requested_mode: RdmaQpMode,
        gid_index: u8,
        target_send_wr: usize,
        target_recv_wr: usize,
        mr_data_bytes: usize,
    ) -> Result<Self> {
        let mr_bytes = mr_data_bytes + ACK_RECV_COUNT * ACK_SLOT_BYTES;
        let mut num_devs: c_int = 0;
        let list = unsafe { (lib.get_device_list)(&mut num_devs) };
        if list.is_null() {
            bail!("ibv_get_device_list returned NULL ({})", lib.path);
        }
        let mut avail = Vec::new();
        let mut chosen_dev: *mut c_void = ptr::null_mut();
        let mut chosen_name = String::new();
        unsafe {
            let mut i = 0isize;
            loop {
                let dev = *list.offset(i);
                if dev.is_null() {
                    break;
                }
                let cname = (lib.get_device_name)(dev);
                let name = if cname.is_null() {
                    String::new()
                } else {
                    CStr::from_ptr(cname).to_string_lossy().into_owned()
                };
                if let Some(w) = want_device {
                    if name == w && chosen_dev.is_null() {
                        chosen_dev = dev;
                        chosen_name = name.clone();
                    }
                } else if chosen_dev.is_null() {
                    chosen_dev = dev;
                    chosen_name = name.clone();
                }
                avail.push(name);
                i += 1;
            }
        }
        if chosen_dev.is_null() {
            unsafe {
                (lib.free_device_list)(list);
            }
            bail!(
                "RDMA device {:?} not found (available: {:?}, lib: {})",
                want_device.unwrap_or("<any>"),
                avail,
                lib.path
            );
        }
        let ctx = unsafe { (lib.open_device)(chosen_dev) };
        unsafe {
            (lib.free_device_list)(list);
        }
        if ctx.is_null() {
            bail!("ibv_open_device({chosen_name:?}) failed");
        }

        let port = match query_port_info(&lib, ctx, 1) {
            Ok(p) => p,
            Err(e) => {
                unsafe {
                    (lib.close_device)(ctx);
                }
                return Err(e);
            }
        };
        if port.state != 4 {
            unsafe {
                (lib.close_device)(ctx);
            }
            bail!(
                "RDMA device {chosen_name:?} port 1 is not PORT_ACTIVE (state={})",
                port.state
            );
        }
        let mut gid = [0u8; 16];
        let gid_rc = unsafe { (lib.query_gid)(ctx, 1, c_int::from(gid_index), &mut gid) };
        if gid_rc != 0 {
            unsafe {
                (lib.close_device)(ctx);
            }
            bail!("ibv_query_gid({chosen_name:?}, port=1, index={gid_index}) failed rc={gid_rc}");
        }

        let qp_mode = select_qp_mode(requested_mode, &chosen_name, port.link_layer);
        let pd = unsafe { (lib.alloc_pd)(ctx) };
        let mut send_cq: *mut c_void = ptr::null_mut();
        let mut recv_cq: *mut c_void = ptr::null_mut();
        for &cqe in &[4096i32, 2048, 1024] {
            let scq = unsafe { (lib.create_cq)(ctx, cqe, ptr::null_mut(), ptr::null_mut(), 0) };
            let rcq = unsafe { (lib.create_cq)(ctx, cqe, ptr::null_mut(), ptr::null_mut(), 0) };
            if !scq.is_null() && !rcq.is_null() {
                send_cq = scq;
                recv_cq = rcq;
                break;
            }
            unsafe {
                if !scq.is_null() {
                    let _ = (lib.destroy_cq)(scq);
                }
                if !rcq.is_null() {
                    let _ = (lib.destroy_cq)(rcq);
                }
            }
        }
        if pd.is_null() || send_cq.is_null() || recv_cq.is_null() {
            unsafe {
                if !send_cq.is_null() {
                    let _ = (lib.destroy_cq)(send_cq);
                }
                if !recv_cq.is_null() {
                    let _ = (lib.destroy_cq)(recv_cq);
                }
                if !pd.is_null() {
                    let _ = (lib.dealloc_pd)(pd);
                }
                (lib.close_device)(ctx);
            }
            bail!("failed to allocate PD/CQ on {chosen_name:?}");
        }

        let req_send_wr = target_send_wr.clamp(64, 2048);
        let req_recv_wr = target_recv_wr.clamp(16, TB_RECV_RING_Q1);
        let send_candidates = [req_send_wr, 2048, 1024, 512, 256, 128, 64];
        let recv_candidates = [req_recv_wr, 2048, 1024, 512, 256, 64, 32, 16];
        let mut max_send_wr = req_send_wr;
        let mut max_recv_wr = req_recv_wr;
        let mut qp: *mut c_void = ptr::null_mut();
        'outer: for &try_send_wr in &send_candidates {
            if try_send_wr > req_send_wr {
                continue;
            }
            for &try_recv_wr in &recv_candidates {
                if try_recv_wr > req_recv_wr && try_recv_wr > 64 {
                    continue;
                }
                let mut ia = IbvQpInitAttr::default();
                ia.send_cq = send_cq;
                ia.recv_cq = recv_cq;
                ia.qp_type = if qp_mode == RdmaQpMode::Uc {
                    IBV_QPT_UC
                } else {
                    IBV_QPT_RC
                };
                ia.cap = IbvQpCap {
                    max_send_wr: try_send_wr as u32,
                    max_recv_wr: try_recv_wr as u32,
                    max_send_sge: 1,
                    max_recv_sge: 1,
                    max_inline_data: 0,
                };
                qp = unsafe { (lib.create_qp)(pd, &mut ia) };
                if !qp.is_null() {
                    max_send_wr = try_send_wr;
                    max_recv_wr = try_recv_wr;
                    break 'outer;
                }
            }
        }
        if qp.is_null() {
            unsafe {
                let _ = (lib.destroy_cq)(send_cq);
                let _ = (lib.destroy_cq)(recv_cq);
                let _ = (lib.dealloc_pd)(pd);
                (lib.close_device)(ctx);
            }
            bail!("ibv_create_qp({chosen_name:?}, mode={}) failed", qp_mode.as_str());
        }

        let qpn = unsafe { lib.qp_num(qp) };
        let mut ep = Self {
            lib,
            device_name: chosen_name,
            gid_index,
            gid,
            port,
            qp_mode,
            supports_remote_write: qp_mode == RdmaQpMode::Rc,
            mr_data_bytes,
            ack_region_offset: mr_data_bytes,
            ctx,
            pd,
            send_cq,
            recv_cq,
            qp,
            qpn,
            max_send_wr,
            max_recv_wr,
            mr: None,
        };

        let access = if qp_mode == RdmaQpMode::Rc {
            IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE
        } else {
            IBV_ACCESS_LOCAL_WRITE
        };
        modify_qp_init(&ep.lib, ep.qp, access)?;
        if mr_bytes > 0 {
            ep.mr = Some(RegisteredMr::alloc_and_reg(
                Arc::clone(&ep.lib),
                ep.pd,
                mr_bytes,
                access,
            )?);
        }
        Ok(ep)
    }

    fn handshake_info(&self) -> HandshakeRail {
        let (remote_addr, rkey) = match &self.mr {
            Some(mr) => (mr.buf.as_ptr_u64(), mr.rkey),
            None => (0, 0),
        };
        HandshakeRail {
            qpn: self.qpn,
            lid: self.port.lid,
            gid_hex: format_gid_hex(&self.gid),
            gid_index: self.gid_index,
            qp_mode: self.qp_mode,
            remote_addr,
            rkey,
            max_msg_sz: self.port.max_msg_sz,
            max_recv_wr: self.max_recv_wr as u32,
        }
    }

    fn connect(&self, peer: &HandshakeRail) -> Result<()> {
        let peer_gid = parse_gid_hex(&peer.gid_hex)?;
        modify_qp_rtr(
            &self.lib,
            self.qp,
            self.qp_mode,
            self.port.active_mtu,
            self.gid_index,
            peer.qpn,
            peer.lid,
            peer_gid,
        )?;
        modify_qp_rts(&self.lib, self.qp, self.qp_mode)?;
        Ok(())
    }

    fn post_uc_recv_slots_reusable(
        &self,
        slots: &[usize],
        slot_bytes: usize,
        sges: &mut Vec<IbvSge>,
        wrs: &mut Vec<IbvRecvWr>,
    ) -> Result<()> {
        if slots.is_empty() {
            return Ok(());
        }
        let mr = self.mr.as_ref().context("missing UC recv MR")?;
        let base_addr = mr.buf.as_ptr_u64();
        let lkey = mr.lkey;
        sges.clear();
        wrs.clear();
        for &slot in slots {
            sges.push(IbvSge {
                addr: base_addr + (slot * slot_bytes) as u64,
                length: slot_bytes as u32,
                lkey,
            });
        }
        let sge_ptr = sges.as_mut_ptr();
        for (idx, &slot) in slots.iter().enumerate() {
            wrs.push(IbvRecvWr {
                wr_id: slot as u64,
                next: ptr::null_mut(),
                sg_list: unsafe { sge_ptr.add(idx) },
                num_sge: 1,
                _pad: 0,
            });
        }
        let wr_ptr = wrs.as_mut_ptr();
        for i in 0..wrs.len().saturating_sub(1) {
            wrs[i].next = unsafe { wr_ptr.add(i + 1) };
        }
        let mut bad: *mut IbvRecvWr = ptr::null_mut();
        let rc = unsafe { self.lib.post_recv(self.qp, wr_ptr, &mut bad) };
        if rc != 0 {
            let os = std::io::Error::last_os_error();
            bail!("ibv_post_recv(batch={}) failed rc={rc} os={os}", slots.len());
        }
        Ok(())
    }

    fn post_ack_recv_slots(&self, slots: &[usize]) -> Result<()> {
        if slots.is_empty() {
            return Ok(());
        }
        let mr = self.mr.as_ref().context("missing ack recv MR")?;
        let base_addr = mr.buf.as_ptr_u64() + self.ack_region_offset as u64;
        let lkey = mr.lkey;
        let mut sges = Vec::with_capacity(slots.len());
        let mut wrs = Vec::with_capacity(slots.len());
        for &slot in slots {
            sges.push(IbvSge {
                addr: base_addr + (slot * ACK_SLOT_BYTES) as u64,
                length: ACK_SLOT_BYTES as u32,
                lkey,
            });
        }
        let sge_ptr = sges.as_mut_ptr();
        for (idx, &slot) in slots.iter().enumerate() {
            wrs.push(IbvRecvWr {
                wr_id: slot as u64,
                next: ptr::null_mut(),
                sg_list: unsafe { sge_ptr.add(idx) },
                num_sge: 1,
                _pad: 0,
            });
        }
        let wr_ptr = wrs.as_mut_ptr();
        for i in 0..wrs.len().saturating_sub(1) {
            wrs[i].next = unsafe { wr_ptr.add(i + 1) };
        }
        let mut bad: *mut IbvRecvWr = ptr::null_mut();
        let rc = unsafe { self.lib.post_recv(self.qp, wr_ptr, &mut bad) };
        if rc != 0 {
            let os = std::io::Error::last_os_error();
            bail!("ibv_post_recv(ack batch={}) failed rc={rc} os={os}", slots.len());
        }
        Ok(())
    }

    fn post_write_imm_recv_slots(&self, slots: &[usize]) -> Result<()> {
        if slots.is_empty() {
            return Ok(());
        }
        let mr = self.mr.as_ref().context("missing WRITE recv MR")?;
        let addr = mr.buf.as_ptr_u64() + (self.ack_region_offset + ACK_SLOT_BYTES) as u64;
        let lkey = mr.lkey;
        let mut sges = Vec::with_capacity(slots.len());
        let mut wrs = Vec::with_capacity(slots.len());
        for _ in slots {
            sges.push(IbvSge {
                addr,
                length: 4,
                lkey,
            });
        }
        let sge_ptr = sges.as_mut_ptr();
        for (idx, &slot) in slots.iter().enumerate() {
            wrs.push(IbvRecvWr {
                wr_id: slot as u64,
                next: ptr::null_mut(),
                sg_list: unsafe { sge_ptr.add(idx) },
                num_sge: 1,
                _pad: 0,
            });
        }
        let wr_ptr = wrs.as_mut_ptr();
        for i in 0..wrs.len().saturating_sub(1) {
            wrs[i].next = unsafe { wr_ptr.add(i + 1) };
        }
        let mut bad: *mut IbvRecvWr = ptr::null_mut();
        let rc = unsafe { self.lib.post_recv(self.qp, wr_ptr, &mut bad) };
        if rc != 0 {
            let os = std::io::Error::last_os_error();
            bail!("ibv_post_recv(write-imm batch={}) failed rc={rc} os={os}", slots.len());
        }
        Ok(())
    }
}

/// Coalesce consecutive CQE `(slot, byte_len)` entries into a single contiguous memcpy run.
pub fn coalesce_contiguous_slots(
    items: &[(usize, usize)],
    start_idx: usize,
    slot_bytes: usize,
    max_bytes: usize,
) -> (usize, usize) {
    let (s0, l0) = items[start_idx];
    let take0 = l0.min(max_bytes);
    if l0 != slot_bytes || take0 < slot_bytes {
        return (1, take0);
    }
    let mut count = 1usize;
    let mut total = slot_bytes;
    while start_idx + count < items.len() {
        let (ns, nl) = items[start_idx + count];
        if ns == s0 + count && nl == slot_bytes && total + slot_bytes <= max_bytes {
            count += 1;
            total += slot_bytes;
        } else {
            break;
        }
    }
    (count, total)
}

#[allow(dead_code)]
#[inline]
pub fn ack_count_for_windows(total_windows: usize, inflight_windows: usize) -> usize {
    total_windows.saturating_sub(inflight_windows)
}

const LAST_TX_WR_FLAG: u64 = 1u64 << 63;

fn process_tx_cqes(
    items: &[IbvWc],
    tx_wr_inflight: &mut usize,
    pending_tx_cqes: &mut usize,
    last_completed_win: &mut Option<usize>,
) -> Result<()> {
    for item in items {
        if item.status != IBV_WC_SUCCESS {
            bail!(
                "RDMA TX CQE error status={} wr_id=0x{:x} vendor_err={}",
                item.status,
                item.wr_id,
                item.vendor_err
            );
        }
        let batch_wrs = (item.wr_id & 0xffff) as usize;
        *tx_wr_inflight = tx_wr_inflight.saturating_sub(batch_wrs);
        *pending_tx_cqes = pending_tx_cqes.saturating_sub(1);
        if (item.wr_id & LAST_TX_WR_FLAG) != 0 {
            let win = ((item.wr_id & !LAST_TX_WR_FLAG) >> 16) as usize;
            *last_completed_win = Some(last_completed_win.map_or(win, |prev| prev.max(win)));
        }
    }
    Ok(())
}

fn drain_send_cq_all(ep: &RdmaEndpoint, pending_cqes: &mut usize) -> Result<()> {
    if *pending_cqes == 0 {
        return Ok(());
    }
    let mut wc = [IbvWc::default(); 32];
    while *pending_cqes > 0 {
        let n = unsafe { ep.lib.poll_cq(ep.send_cq, 32, wc.as_mut_ptr()) };
        if n < 0 {
            bail!("ibv_poll_cq(TX drain) failed rc={n}");
        }
        if n > 0 {
            for item in &wc[..n as usize] {
                if item.status != IBV_WC_SUCCESS {
                    bail!(
                        "RDMA TX drain CQE error status={} wr_id={} vendor_err={}",
                        item.status,
                        item.wr_id,
                        item.vendor_err
                    );
                }
                *pending_cqes = pending_cqes.saturating_sub(1);
            }
        } else {
            std::hint::spin_loop();
        }
    }
    Ok(())
}

fn post_credit_ack(ep: &RdmaEndpoint, ack_tx_inflight: &mut usize) -> Result<()> {
    let mut wc = [IbvWc::default(); 32];
    while *ack_tx_inflight >= 16 {
        let n = unsafe { ep.lib.poll_cq(ep.send_cq, 32, wc.as_mut_ptr()) };
        if n < 0 {
            bail!("ibv_poll_cq(ack TX) failed rc={n}");
        }
        if n > 0 {
            for item in &wc[..n as usize] {
                if item.status != IBV_WC_SUCCESS {
                    bail!(
                        "RDMA ack TX CQE error status={} vendor_err={}",
                        item.status,
                        item.vendor_err
                    );
                }
                *ack_tx_inflight = ack_tx_inflight.saturating_sub(1);
            }
        } else {
            std::hint::spin_loop();
        }
    }
    let mr = ep.mr.as_ref().context("missing ack TX MR")?;
    let mut sge = IbvSge {
        addr: mr.buf.as_ptr_u64() + ep.ack_region_offset as u64,
        length: 64,
        lkey: mr.lkey,
    };
    let mut wr = IbvSendWr {
        wr_id: 0,
        next: ptr::null_mut(),
        sg_list: &mut sge as *mut IbvSge,
        num_sge: 1,
        opcode: IBV_WR_SEND,
        send_flags: IBV_SEND_SIGNALED,
        ..IbvSendWr::default()
    };
    let mut bad: *mut IbvSendWr = ptr::null_mut();
    let rc = unsafe { ep.lib.post_send(ep.qp, &mut wr, &mut bad) };
    if rc != 0 {
        let os = std::io::Error::last_os_error();
        bail!("ibv_post_send(credit ack) failed rc={rc} os={os}");
    }
    *ack_tx_inflight += 1;
    Ok(())
}

fn poll_credit_acks(ep: &RdmaEndpoint, ack_slots: &mut Vec<usize>) -> Result<usize> {
    let mut wc = [IbvWc::default(); 16];
    loop {
        let n = unsafe { ep.lib.poll_cq(ep.recv_cq, 16, wc.as_mut_ptr()) };
        if n < 0 {
            bail!("ibv_poll_cq(ack RX) failed rc={n}");
        }
        if n > 0 {
            ack_slots.clear();
            for item in &wc[..n as usize] {
                if item.status != IBV_WC_SUCCESS {
                    bail!(
                        "RDMA ack RX CQE error status={} wr_id={} vendor_err={}",
                        item.status,
                        item.wr_id,
                        item.vendor_err
                    );
                }
                let slot = item.wr_id as usize;
                if slot >= ACK_RECV_COUNT {
                    bail!("invalid RDMA ack RX slot={slot}");
                }
                ack_slots.push(slot);
            }
            ep.post_ack_recv_slots(ack_slots)?;
            return Ok(ack_slots.len());
        }
        std::hint::spin_loop();
    }
}

fn uc_send_stream(
    ep: &mut RdmaEndpoint,
    peer: &HandshakeRail,
    src: &[u8],
    chunk_bytes: usize,
    slot_bytes: usize,
) -> Result<()> {
    if src.is_empty() {
        return Ok(());
    }
    let peer_max_wr = (peer.max_recv_wr as usize)
        .max(64)
        .min(ep.mr_data_bytes / slot_bytes.max(TB_PACKET));
    let plan = plan_uc_window(peer_max_wr, slot_bytes, ep.mr_data_bytes);
    let credit_bytes = plan.credit_bytes;
    let mut max_chunk = chunk_bytes.clamp(TB_PACKET, credit_bytes);
    if peer.max_msg_sz > 0 {
        max_chunk = max_chunk.min(peer.max_msg_sz as usize).max(TB_PACKET);
    }
    let total_windows = (src.len() + credit_bytes - 1) / credit_bytes;
    let expected_acks = ack_count_for_windows(total_windows, UC_INFLIGHT_WINDOWS) + 1;

    // AppleThunderboltRDMA accounts 4 KiB MTU packets against `max_send_wr`.
    let tx_pkt_limit = (ep.max_send_wr * 3 / 4).max(16);
    let mut credits = UC_INFLIGHT_WINDOWS;
    let mut acks_received = 0usize;
    let mut tx_pkts_inflight = 0usize;
    let mut pending_tx_cqes = 0usize;
    let mut last_completed_win: Option<usize> = None;
    let mut ack_slots = Vec::with_capacity(16);
    let mut wc = [IbvWc::default(); 32];

    let (mr_base, mr_ptr, lkey) = {
        let mr = ep.mr.as_ref().context("missing UC send MR")?;
        (mr.buf.as_ptr_u64(), mr.buf.ptr, mr.lkey)
    };

    for w in 0..total_windows {
        while credits == 0 {
            let got = poll_credit_acks(ep, &mut ack_slots)?;
            credits += got;
            acks_received += got;
        }
        while w >= 3 && last_completed_win.map_or(true, |cw| cw < w - 3) {
            let n = unsafe { ep.lib.poll_cq(ep.send_cq, 32, wc.as_mut_ptr()) };
            if n < 0 {
                bail!("ibv_poll_cq(UC TX buf) failed rc={n}");
            }
            if n > 0 {
                process_tx_cqes(
                    &wc[..n as usize],
                    &mut tx_pkts_inflight,
                    &mut pending_tx_cqes,
                    &mut last_completed_win,
                )?;
            } else {
                std::hint::spin_loop();
            }
        }

        let start = w * credit_bytes;
        let end = (start + credit_bytes).min(src.len());
        let win_len = end - start;
        let slot = w % 3;
        let mr_off = slot * credit_bytes;
        if mr_off + win_len > ep.mr_data_bytes {
            bail!(
                "UC window {} exceeds data MR {}",
                mr_off + win_len,
                ep.mr_data_bytes
            );
        }

        let mut off = 0usize;
        let mut group_pkts = 0usize;
        let mut group_wrs = 0usize;
        while off < win_len {
            let len = (win_len - off).min(max_chunk);
            let wr_pkts = (len + TB_PACKET - 1) / TB_PACKET;
            while tx_pkts_inflight + wr_pkts > tx_pkt_limit {
                let n = unsafe { ep.lib.poll_cq(ep.send_cq, 32, wc.as_mut_ptr()) };
                if n < 0 {
                    bail!("ibv_poll_cq(UC TX sq) failed rc={n}");
                }
                if n > 0 {
                    process_tx_cqes(
                        &wc[..n as usize],
                        &mut tx_pkts_inflight,
                        &mut pending_tx_cqes,
                        &mut last_completed_win,
                    )?;
                } else {
                    std::hint::spin_loop();
                }
            }
            // Interleaved per-chunk copy right before doorbell so NIC starts DMA immediately.
            unsafe {
                ptr::copy_nonoverlapping(
                    src.as_ptr().add(start + off),
                    mr_ptr.add(mr_off + off),
                    len,
                );
            }
            let is_last = off + len >= win_len;
            group_pkts += wr_pkts;
            group_wrs += 1;
            let signaled = is_last || group_wrs >= 4 || group_pkts >= 64;
            let wr_id = if signaled {
                ((w as u64) << 16)
                    | ((group_pkts as u64) & 0xffff)
                    | if is_last { LAST_TX_WR_FLAG } else { 0 }
            } else {
                0
            };
            let mut sge = IbvSge {
                addr: mr_base + (mr_off + off) as u64,
                length: len as u32,
                lkey,
            };
            let mut wr = IbvSendWr {
                wr_id,
                next: ptr::null_mut(),
                sg_list: &mut sge as *mut IbvSge,
                num_sge: 1,
                opcode: IBV_WR_SEND,
                send_flags: if signaled { IBV_SEND_SIGNALED } else { 0 },
                ..IbvSendWr::default()
            };
            let mut bad: *mut IbvSendWr = ptr::null_mut();
            let rc = unsafe { ep.lib.post_send(ep.qp, &mut wr, &mut bad) };
            if rc != 0 {
                let os = std::io::Error::last_os_error();
                bail!(
                    "ibv_post_send(UC w={w}, off={off}, len={len}, pkts_inflight={tx_pkts_inflight}) failed rc={rc} os={os}"
                );
            }
            tx_pkts_inflight += wr_pkts;
            if signaled {
                pending_tx_cqes += 1;
                group_pkts = 0;
                group_wrs = 0;
            }
            off += len;
        }
        credits -= 1;
        let n = unsafe { ep.lib.poll_cq(ep.send_cq, 32, wc.as_mut_ptr()) };
        if n > 0 {
            process_tx_cqes(
                &wc[..n as usize],
                &mut tx_pkts_inflight,
                &mut pending_tx_cqes,
                &mut last_completed_win,
            )?;
        } else if n < 0 {
            bail!("ibv_poll_cq(UC TX reap) failed rc={n}");
        }
    }

    while pending_tx_cqes > 0 {
        let n = unsafe { ep.lib.poll_cq(ep.send_cq, 32, wc.as_mut_ptr()) };
        if n < 0 {
            bail!("ibv_poll_cq(UC TX drain) failed rc={n}");
        }
        if n > 0 {
            process_tx_cqes(
                &wc[..n as usize],
                &mut tx_pkts_inflight,
                &mut pending_tx_cqes,
                &mut last_completed_win,
            )?;
        } else {
            std::hint::spin_loop();
        }
    }
    while acks_received < expected_acks {
        acks_received += poll_credit_acks(ep, &mut ack_slots)?;
    }
    Ok(())
}

fn uc_recv_stream(ep: &mut RdmaEndpoint, dst: &mut [u8], slot_bytes: usize) -> Result<()> {
    if dst.is_empty() {
        return Ok(());
    }
    let usable_recv_wr = ep.max_recv_wr.min(ep.mr_data_bytes / slot_bytes.max(TB_PACKET));
    let plan = plan_uc_window(usable_recv_wr, slot_bytes, ep.mr_data_bytes);
    let credit_bytes = plan.credit_bytes;
    let total_windows = (dst.len() + credit_bytes - 1) / credit_bytes;
    let refill_thresh = (plan.credit_slots / 8).clamp(8, 128);

    let mut dst_offset = 0usize;
    let mut cur_win = 0usize;
    let mut cur_win_end = credit_bytes.min(dst.len());
    let mut ack_tx_inflight = 0usize;
    let mut wc = [IbvWc::default(); 64];
    let mut items = Vec::with_capacity(64);
    let mut refill_slots = Vec::with_capacity(256);
    let mut refill_sges = Vec::with_capacity(256);
    let mut refill_wrs = Vec::with_capacity(256);

    while dst_offset < dst.len() {
        let n = unsafe { ep.lib.poll_cq(ep.recv_cq, 64, wc.as_mut_ptr()) };
        if n < 0 {
            bail!("ibv_poll_cq(UC RX) failed rc={n}");
        }
        if n == 0 {
            std::hint::spin_loop();
            continue;
        }
        items.clear();
        for item in &wc[..n as usize] {
            let blen = item.byte_len as usize;
            let valid = item.status == IBV_WC_SUCCESS
                || (item.status == IBV_WC_LOC_LEN_ERR && (blen == slot_bytes || blen == TB_PACKET));
            if !valid {
                bail!(
                    "UC RX CQE error status={} byte_len={} wr_id={} vendor_err={}",
                    item.status,
                    item.byte_len,
                    item.wr_id,
                    item.vendor_err
                );
            }
            let slot = item.wr_id as usize;
            if slot >= usable_recv_wr || blen == 0 || blen > slot_bytes {
                bail!(
                    "invalid UC RX slot={slot} byte_len={blen} (max_wr={usable_recv_wr}, slot_bytes={slot_bytes})"
                );
            }
            items.push((slot, blen));
        }

        {
            let mr = ep.mr.as_ref().context("missing UC recv MR")?;
            let ring_slice = unsafe { std::slice::from_raw_parts(mr.buf.ptr, mr.buf.len) };
            let mut idx = 0usize;
            while idx < items.len() && dst_offset < dst.len() {
                let rem = dst.len() - dst_offset;
                let (cnt, copy_len) = coalesce_contiguous_slots(&items, idx, slot_bytes, rem);
                let src_start = items[idx].0 * slot_bytes;
                dst[dst_offset..dst_offset + copy_len]
                    .copy_from_slice(&ring_slice[src_start..src_start + copy_len]);
                dst_offset += copy_len;
                for k in 0..cnt {
                    refill_slots.push(items[idx + k].0);
                }
                idx += cnt;
            }
            for &(extra_slot, _) in &items[idx..] {
                refill_slots.push(extra_slot);
            }
        }

        if refill_slots.len() >= refill_thresh || dst_offset >= cur_win_end || dst_offset >= dst.len()
        {
            if !refill_slots.is_empty() {
                ep.post_uc_recv_slots_reusable(
                    &refill_slots,
                    slot_bytes,
                    &mut refill_sges,
                    &mut refill_wrs,
                )?;
                refill_slots.clear();
            }
        }
        while cur_win < total_windows && dst_offset >= cur_win_end {
            if cur_win + UC_INFLIGHT_WINDOWS < total_windows {
                post_credit_ack(ep, &mut ack_tx_inflight)?;
            }
            cur_win += 1;
            cur_win_end = ((cur_win + 1) * credit_bytes).min(dst.len());
        }
    }

    if !refill_slots.is_empty() {
        ep.post_uc_recv_slots_reusable(&refill_slots, slot_bytes, &mut refill_sges, &mut refill_wrs)?;
    }
    // Final in-band RDMA DONE ack after all bytes are placed and RX slots are re-armed.
    post_credit_ack(ep, &mut ack_tx_inflight)?;
    drain_send_cq_all(ep, &mut ack_tx_inflight)?;
    Ok(())
}

fn write_imm_send_stream(ep: &mut RdmaEndpoint, peer: &HandshakeRail, src: &[u8]) -> Result<()> {
    if src.is_empty() {
        return Ok(());
    }
    let total_windows = (src.len() + WRITE_SLOT_BYTES - 1) / WRITE_SLOT_BYTES;
    let expected_acks = ack_count_for_windows(total_windows, WRITE_SLOTS) + 1;
    let mut credits = WRITE_SLOTS;
    let mut acks_received = 0usize;
    let mut tx_inflight = 0usize;
    let mut ack_slots = Vec::with_capacity(16);
    let mut wc = [IbvWc::default(); 16];

    for w in 0..total_windows {
        while credits == 0 {
            let got = poll_credit_acks(ep, &mut ack_slots)?;
            credits += got;
            acks_received += got;
        }
        while tx_inflight >= WRITE_SLOTS {
            let n = unsafe { ep.lib.poll_cq(ep.send_cq, 16, wc.as_mut_ptr()) };
            if n < 0 {
                bail!("ibv_poll_cq(WRITE TX) failed rc={n}");
            }
            if n > 0 {
                for item in &wc[..n as usize] {
                    if item.status != IBV_WC_SUCCESS {
                        bail!(
                            "WRITE TX CQE error status={} wr_id={} vendor_err={}",
                            item.status,
                            item.wr_id,
                            item.vendor_err
                        );
                    }
                    tx_inflight = tx_inflight.saturating_sub(1);
                }
            } else {
                std::hint::spin_loop();
            }
        }

        let start = w * WRITE_SLOT_BYTES;
        let end = (start + WRITE_SLOT_BYTES).min(src.len());
        let len = end - start;
        let slot = w % WRITE_SLOTS;
        let mr_off = slot * WRITE_SLOT_BYTES;
        let (mr_base, lkey) = {
            let mr = ep.mr.as_mut().context("missing WRITE send MR")?;
            mr.buf.as_mut_slice()[mr_off..mr_off + len].copy_from_slice(&src[start..end]);
            (mr.buf.as_ptr_u64(), mr.lkey)
        };

        let mut sge = IbvSge {
            addr: mr_base + mr_off as u64,
            length: len as u32,
            lkey,
        };
        let mut wr = IbvSendWr {
            wr_id: w as u64,
            next: ptr::null_mut(),
            sg_list: &mut sge as *mut IbvSge,
            num_sge: 1,
            opcode: IBV_WR_RDMA_WRITE_WITH_IMM,
            send_flags: IBV_SEND_SIGNALED,
            imm_data: (w as u32).to_be(),
            remote_addr: peer.remote_addr + mr_off as u64,
            rkey: peer.rkey,
            _tail: [0u8; 76],
        };
        let mut bad: *mut IbvSendWr = ptr::null_mut();
        let rc = unsafe { ep.lib.post_send(ep.qp, &mut wr, &mut bad) };
        if rc != 0 {
            let os = std::io::Error::last_os_error();
            bail!("ibv_post_send(WRITE_WITH_IMM w={w}) failed rc={rc} os={os}");
        }
        credits -= 1;
        tx_inflight += 1;

        let n = unsafe { ep.lib.poll_cq(ep.send_cq, 16, wc.as_mut_ptr()) };
        if n > 0 {
            for item in &wc[..n as usize] {
                if item.status != IBV_WC_SUCCESS {
                    bail!(
                        "WRITE TX CQE error status={} wr_id={} vendor_err={}",
                        item.status,
                        item.wr_id,
                        item.vendor_err
                    );
                }
                tx_inflight = tx_inflight.saturating_sub(1);
            }
        } else if n < 0 {
            bail!("ibv_poll_cq(WRITE TX reap) failed rc={n}");
        }
    }

    drain_send_cq_all(ep, &mut tx_inflight)?;
    while acks_received < expected_acks {
        acks_received += poll_credit_acks(ep, &mut ack_slots)?;
    }
    Ok(())
}

fn write_imm_recv_stream(ep: &mut RdmaEndpoint, dst: &mut [u8]) -> Result<()> {
    if dst.is_empty() {
        return Ok(());
    }
    let total_windows = (dst.len() + WRITE_SLOT_BYTES - 1) / WRITE_SLOT_BYTES;
    let mut w = 0usize;
    let mut ack_tx_inflight = 0usize;
    let mut repost = Vec::with_capacity(16);
    let mut wc = [IbvWc::default(); 16];

    while w < total_windows {
        let n = unsafe { ep.lib.poll_cq(ep.recv_cq, 16, wc.as_mut_ptr()) };
        if n < 0 {
            bail!("ibv_poll_cq(WRITE RX) failed rc={n}");
        }
        if n == 0 {
            std::hint::spin_loop();
            continue;
        }
        {
            let mr = ep.mr.as_ref().context("missing WRITE recv MR")?;
            let ring_slice = unsafe { std::slice::from_raw_parts(mr.buf.ptr, mr.buf.len) };
            for item in &wc[..n as usize] {
                if item.status != IBV_WC_SUCCESS {
                    bail!(
                        "WRITE RX CQE error status={} vendor_err={}",
                        item.status,
                        item.vendor_err
                    );
                }
                if item.opcode != IBV_WC_RECV_RDMA_WITH_IMM {
                    bail!("WRITE RX unexpected CQE opcode={}", item.opcode);
                }
                let got_seq = u32::from_be(item.imm_data);
                if got_seq != w as u32 {
                    bail!("WRITE RX seq mismatch: expected {w}, got {got_seq}");
                }
                let slot = w % WRITE_SLOTS;
                let start = w * WRITE_SLOT_BYTES;
                let end = (start + WRITE_SLOT_BYTES).min(dst.len());
                let len = end - start;
                let mr_off = slot * WRITE_SLOT_BYTES;
                dst[start..end].copy_from_slice(&ring_slice[mr_off..mr_off + len]);
                repost.push(item.wr_id as usize);
                w += 1;
            }
        }
        if !repost.is_empty() {
            let sent_count = repost.len();
            ep.post_write_imm_recv_slots(&repost)?;
            repost.clear();
            let prev_w = w - sent_count;
            for idx in prev_w..w {
                if idx + WRITE_SLOTS < total_windows {
                    post_credit_ack(ep, &mut ack_tx_inflight)?;
                }
            }
        }
    }

    post_credit_ack(ep, &mut ack_tx_inflight)?;
    drain_send_cq_all(ep, &mut ack_tx_inflight)?;
    Ok(())
}

fn open_rail_endpoints(
    cfg: &RdmaConfig,
    qps_per_dev: usize,
    total_rails: Option<usize>,
    target_send_wr: usize,
    target_recv_wr: usize,
    mr_data_bytes: usize,
) -> Result<(Arc<VerbsLib>, Vec<RdmaEndpoint>)> {
    let lib = VerbsLib::open(&cfg.devices)?;
    let q = qps_per_dev.max(1);
    let phys_count = if cfg.devices.is_empty() {
        total_rails.map(|t| (t / q).max(1)).unwrap_or(1)
    } else {
        cfg.devices.len()
    };
    let expected_total = phys_count * q;
    if let Some(t) = total_rails {
        if expected_total != t {
            bail!(
                "RDMA rail count mismatch: local configured {} device(s) * qps={} ({expected_total}), peer expects {t}",
                cfg.devices.len(),
                q
            );
        }
    }
    let specs = expand_rail_specs(cfg, q, expected_total);
    let mut eps = Vec::with_capacity(specs.len());
    for (want, gid) in specs {
        let ep = RdmaEndpoint::open(
            Arc::clone(&lib),
            want.as_deref(),
            cfg.qp_mode,
            gid,
            target_send_wr,
            target_recv_wr,
            mr_data_bytes,
        )?;
        eps.push(ep);
    }
    Ok((lib, eps))
}

fn arm_client_ack_recvs(endpoints: &[RdmaEndpoint]) -> Result<()> {
    let slots: Vec<usize> = (0..ACK_RECV_COUNT).collect();
    for ep in endpoints {
        ep.post_ack_recv_slots(&slots)?;
    }
    Ok(())
}

fn arm_server_data_recvs(endpoints: &[RdmaEndpoint], uc_write: bool, slot_bytes: usize) -> Result<()> {
    for ep in endpoints {
        let use_write = ep.qp_mode == RdmaQpMode::Rc || (ep.qp_mode == RdmaQpMode::Uc && uc_write);
        if use_write {
            let slots: Vec<usize> = (0..WRITE_RECV_RING).collect();
            ep.post_write_imm_recv_slots(&slots)?;
        } else {
            let usable = ep.max_recv_wr.min(ep.mr_data_bytes / slot_bytes.max(TB_PACKET));
            let all_slots: Vec<usize> = (0..usable).collect();
            let mut sges = Vec::with_capacity(usable);
            let mut wrs = Vec::with_capacity(usable);
            ep.post_uc_recv_slots_reusable(&all_slots, slot_bytes, &mut sges, &mut wrs)?;
        }
    }
    Ok(())
}

fn sync_tcp_ready_client(stream: &mut TcpStream) -> Result<()> {
    stream.write_all(b"C")?;
    stream.flush()?;
    let mut ready = [0u8; 1];
    stream
        .read_exact(&mut ready)
        .context("waiting for RDMA server READY 'R'")?;
    if ready[0] != b'R' {
        bail!("expected RDMA READY 'R', got {:?}", ready[0]);
    }
    Ok(())
}

fn sync_tcp_ready_server(stream: &mut TcpStream) -> Result<()> {
    let mut client_ready = [0u8; 1];
    stream
        .read_exact(&mut client_ready)
        .context("waiting for RDMA client READY 'C'")?;
    if client_ready[0] != b'C' {
        bail!("expected RDMA client READY 'C', got {:?}", client_ready[0]);
    }
    stream.write_all(b"R")?;
    stream.flush()?;
    Ok(())
}

fn transfer_client_stripes(
    endpoints: &mut [RdmaEndpoint],
    peer_rails: &[HandshakeRail],
    payload: &[u8],
    chunk_kb: usize,
    uc_write: bool,
    slot_bytes: usize,
) -> Result<()> {
    if payload.is_empty() {
        return Ok(());
    }
    let n = endpoints.len();
    let stripes = plan_rail_stripes(payload.len(), n, TB_PACKET);
    let chunk_bytes = chunk_kb * 1024;

    std::thread::scope(|s| -> Result<()> {
        let mut handles = Vec::with_capacity(n);
        for (r, (ep, stripe)) in endpoints.iter_mut().zip(stripes.iter()).enumerate() {
            let stripe_slice = &payload[stripe.offset..stripe.offset + stripe.len];
            let peer = &peer_rails[r];
            handles.push(s.spawn(move || -> Result<()> {
                boost_worker_thread_qos();
                if stripe_slice.is_empty() {
                    return Ok(());
                }
                let use_write = ep.qp_mode == RdmaQpMode::Rc
                    || (ep.qp_mode == RdmaQpMode::Uc && uc_write);
                if use_write {
                    write_imm_send_stream(ep, peer, stripe_slice)
                } else {
                    uc_send_stream(ep, peer, stripe_slice, chunk_bytes, slot_bytes)
                }
            }));
        }
        for h in handles {
            h.join().map_err(|_| anyhow::anyhow!("RDMA client worker thread panicked"))??;
        }
        Ok(())
    })?;
    Ok(())
}

fn transfer_server_stripes_into(
    endpoints: &mut [RdmaEndpoint],
    dst: &mut [u8],
    uc_write: bool,
    slot_bytes: usize,
) -> Result<()> {
    if dst.is_empty() {
        return Ok(());
    }
    let n = endpoints.len();
    let stripes = plan_rail_stripes(dst.len(), n, TB_PACKET);
    let out_ptr = dst.as_mut_ptr() as usize;

    std::thread::scope(|s| -> Result<()> {
        let mut handles = Vec::with_capacity(n);
        for (ep, stripe) in endpoints.iter_mut().zip(stripes.iter()) {
            let dst_slice = unsafe {
                std::slice::from_raw_parts_mut((out_ptr + stripe.offset) as *mut u8, stripe.len)
            };
            handles.push(s.spawn(move || -> Result<()> {
                boost_worker_thread_qos();
                if dst_slice.is_empty() {
                    return Ok(());
                }
                let use_write = ep.qp_mode == RdmaQpMode::Rc
                    || (ep.qp_mode == RdmaQpMode::Uc && uc_write);
                if use_write {
                    write_imm_recv_stream(ep, dst_slice)
                } else {
                    uc_recv_stream(ep, dst_slice, slot_bytes)
                }
            }));
        }
        for h in handles {
            h.join().map_err(|_| anyhow::anyhow!("RDMA server worker thread panicked"))??;
        }
        Ok(())
    })?;
    Ok(())
}

fn measure_64b_pingpong_server(ep: &RdmaEndpoint, slot_bytes: usize, rounds: usize) -> Result<()> {
    boost_worker_thread_qos();
    let mr = ep.mr.as_ref().context("missing latency MR")?;
    let reply_addr = mr.buf.as_ptr_u64() + ep.ack_region_offset as u64;
    let lkey = mr.lkey;
    let mut wc_rx = [IbvWc::default(); 4];
    let mut wc_tx = [IbvWc::default(); 4];
    let mut sges = Vec::with_capacity(1);
    let mut wrs = Vec::with_capacity(1);

    for _ in 0..rounds {
        let slot: usize;
        loop {
            let n = unsafe { ep.lib.poll_cq(ep.recv_cq, 1, wc_rx.as_mut_ptr()) };
            if n < 0 {
                bail!("ibv_poll_cq(pingpong srv RX) failed rc={n}");
            }
            if n > 0 {
                if wc_rx[0].status != IBV_WC_SUCCESS {
                    bail!("pingpong srv RX error status={}", wc_rx[0].status);
                }
                slot = wc_rx[0].wr_id as usize;
                break;
            }
            std::hint::spin_loop();
        }
        let mut sge = IbvSge {
            addr: reply_addr,
            length: 64,
            lkey,
        };
        let mut wr = IbvSendWr {
            wr_id: 0,
            next: ptr::null_mut(),
            sg_list: &mut sge as *mut IbvSge,
            num_sge: 1,
            opcode: IBV_WR_SEND,
            send_flags: IBV_SEND_SIGNALED,
            ..IbvSendWr::default()
        };
        let mut bad: *mut IbvSendWr = ptr::null_mut();
        let rc = unsafe { ep.lib.post_send(ep.qp, &mut wr, &mut bad) };
        if rc != 0 {
            bail!("pingpong srv post_send failed rc={rc}");
        }
        ep.post_uc_recv_slots_reusable(&[slot], slot_bytes, &mut sges, &mut wrs)?;
        loop {
            let n = unsafe { ep.lib.poll_cq(ep.send_cq, 4, wc_tx.as_mut_ptr()) };
            if n < 0 {
                bail!("ibv_poll_cq(pingpong srv TX) failed rc={n}");
            }
            if n > 0 {
                if wc_tx[0].status != IBV_WC_SUCCESS {
                    bail!("pingpong srv TX error status={}", wc_tx[0].status);
                }
                break;
            }
            std::hint::spin_loop();
        }
    }
    Ok(())
}

fn measure_64b_pingpong_client(ep: &RdmaEndpoint, warmup: usize, timed: usize) -> Result<(f64, f64)> {
    boost_worker_thread_qos();
    let mr = ep.mr.as_ref().context("missing latency MR")?;
    let send_addr = mr.buf.as_ptr_u64() + ep.ack_region_offset as u64;
    let lkey = mr.lkey;
    let mut wc_rx = [IbvWc::default(); 4];
    let mut wc_tx = [IbvWc::default(); 4];
    let mut rtts = Vec::with_capacity(timed);

    for r in 0..(warmup + timed) {
        let mut sge = IbvSge {
            addr: send_addr,
            length: 64,
            lkey,
        };
        let mut wr = IbvSendWr {
            wr_id: 0,
            next: ptr::null_mut(),
            sg_list: &mut sge as *mut IbvSge,
            num_sge: 1,
            opcode: IBV_WR_SEND,
            send_flags: IBV_SEND_SIGNALED,
            ..IbvSendWr::default()
        };
        let mut bad: *mut IbvSendWr = ptr::null_mut();
        let t0 = Instant::now();
        let rc = unsafe { ep.lib.post_send(ep.qp, &mut wr, &mut bad) };
        if rc != 0 {
            bail!("pingpong cli post_send failed rc={rc}");
        }
        let ack_slot: usize;
        loop {
            let n = unsafe { ep.lib.poll_cq(ep.recv_cq, 1, wc_rx.as_mut_ptr()) };
            if n < 0 {
                bail!("ibv_poll_cq(pingpong cli RX) failed rc={n}");
            }
            if n > 0 {
                if wc_rx[0].status != IBV_WC_SUCCESS {
                    bail!("pingpong cli RX error status={}", wc_rx[0].status);
                }
                ack_slot = wc_rx[0].wr_id as usize;
                break;
            }
            std::hint::spin_loop();
        }
        let rtt_us = t0.elapsed().as_secs_f64() * 1e6;
        ep.post_ack_recv_slots(&[ack_slot])?;
        loop {
            let n = unsafe { ep.lib.poll_cq(ep.send_cq, 4, wc_tx.as_mut_ptr()) };
            if n < 0 {
                bail!("ibv_poll_cq(pingpong cli TX) failed rc={n}");
            }
            if n > 0 {
                if wc_tx[0].status != IBV_WC_SUCCESS {
                    bail!("pingpong cli TX error status={}", wc_tx[0].status);
                }
                break;
            }
            std::hint::spin_loop();
        }
        if r >= warmup {
            rtts.push(rtt_us);
        }
    }
    rtts.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let p50 = (rtts[rtts.len() / 2] * 1000.0).round() / 1000.0;
    let p99 = (rtts[(rtts.len() * 99) / 100] * 1000.0).round() / 1000.0;
    Ok((p50, p99))
}

#[derive(Debug, Clone)]
pub struct RdmaPushReceipt {
    pub ok: bool,
    pub session_id: String,
    pub error: String,
    pub transport: String,
    pub fallback_count: u32,
    pub rails: usize,
    pub bytes: usize,
    pub transfer_ms: f64,
    pub import_ms: f64,
    pub persistent_qp: bool,
    pub qp_reused: bool,
}

impl RdmaPushReceipt {
    pub fn to_json(&self) -> Value {
        json!({
            "ok": self.ok,
            "session_id": self.session_id,
            "error": self.error,
            "transport": self.transport,
            "fallback_count": self.fallback_count,
            "rails": self.rails,
            "bytes": self.bytes,
            "transfer_ms": self.transfer_ms,
            "import_ms": self.import_ms,
            "persistent_qp": self.persistent_qp,
            "qp_reused": self.qp_reused,
        })
    }

    pub fn from_json(v: &Value) -> Self {
        Self {
            ok: v.get("ok").and_then(Value::as_bool).unwrap_or(false),
            session_id: v.get("session_id").and_then(Value::as_str).unwrap_or("").to_owned(),
            error: v.get("error").and_then(Value::as_str).unwrap_or("").to_owned(),
            transport: v.get("transport").and_then(Value::as_str).unwrap_or("rdma").to_owned(),
            fallback_count: v.get("fallback_count").and_then(Value::as_u64).unwrap_or(0) as u32,
            rails: v.get("rails").and_then(Value::as_u64).unwrap_or(0) as usize,
            bytes: v.get("bytes").and_then(Value::as_u64).unwrap_or(0) as usize,
            transfer_ms: v.get("transfer_ms").and_then(Value::as_f64).unwrap_or(0.0),
            import_ms: v.get("import_ms").and_then(Value::as_f64).unwrap_or(0.0),
            persistent_qp: v.get("persistent_qp").and_then(Value::as_bool).unwrap_or(false),
            qp_reused: v.get("qp_reused").and_then(Value::as_bool).unwrap_or(false),
        }
    }
}

pub fn write_len_json<W: Write>(w: &mut W, val: &Value) -> Result<()> {
    let body = serde_json::to_vec(val)?;
    let len = u32::try_from(body.len()).context("frame exceeds 4 GiB")?;
    w.write_all(&len.to_le_bytes())?;
    w.write_all(&body)?;
    w.flush()?;
    Ok(())
}

pub fn read_len_json_opt<R: Read>(r: &mut R) -> Result<Option<Value>> {
    let mut len_buf = [0u8; 4];
    match r.read_exact(&mut len_buf) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e).context("reading length-prefixed JSON header"),
    }
    let len = u32::from_le_bytes(len_buf) as usize;
    if len == 0 || len > 16 * 1024 * 1024 {
        bail!("invalid length-prefixed JSON frame length: {len}");
    }
    let mut body = vec![0u8; len];
    r.read_exact(&mut body).context("reading length-prefixed JSON body")?;
    Ok(Some(serde_json::from_slice(&body)?))
}

pub const DRAF_OP_RESET: u8 = 1;
pub const DRAF_OP_SKIP_PAST: u8 = 2;
pub const DRAF_OP_INJECT_F16: u8 = 3;
pub const DRAF_OP_PROPOSE: u8 = 4;
pub const DRAF_OP_RECORD_HISTORY: u8 = 5;
pub const DRAF_OP_NOTIFY_ACCEPTED: u8 = 6;
pub const DRAF_OP_INJECT_AND_PROPOSE: u8 = 7;
pub const DRAF_OP_CLOSE: u8 = 255;
pub const DRAF_FLAG_HAS_NOTIFY: u8 = 1;
pub const DRAF_FLAG_CTRL_IN_PAYLOAD: u8 = 2;

pub fn should_inline_draf_ctrl(ctrl_len: usize, slot_bytes: usize) -> bool {
    32 + ctrl_len <= slot_bytes
}

pub fn encode_len_json_frame(val: &Value) -> Result<Vec<u8>> {
    let body = serde_json::to_vec(val)?;
    let len = u32::try_from(body.len()).context("len-json frame exceeds u32")?;
    let mut out = Vec::with_capacity(4 + body.len());
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(&body);
    Ok(out)
}

pub fn decode_len_json_frame(raw: &[u8]) -> Result<Value> {
    if raw.len() < 4 {
        bail!("truncated len-json frame: {} bytes", raw.len());
    }
    let len = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
    if 4 + len > raw.len() {
        bail!("len-json frame truncated: need {} got {}", 4 + len, raw.len());
    }
    serde_json::from_slice(&raw[4..4 + len]).context("parsing len-json RDMA frame")
}

pub fn encode_push_receipt_ack_frame(receipt: &RdmaPushReceipt, max_bytes: usize) -> Result<Vec<u8>> {
    let frame = encode_len_json_frame(&receipt.to_json())?;
    if frame.len() <= max_bytes {
        return Ok(frame);
    }
    let mut truncated = receipt.clone();
    let keep = max_bytes.saturating_sub(256).min(truncated.error.len());
    truncated.error.truncate(keep);
    let trimmed = encode_len_json_frame(&truncated.to_json())?;
    if trimmed.len() > max_bytes {
        bail!(
            "RDMA push receipt {} bytes exceeds ack limit {max_bytes}",
            trimmed.len()
        );
    }
    Ok(trimmed)
}

fn rdma_post_ctrl_send_buf0(ep: &mut RdmaEndpoint, bytes: &[u8], wr_id: u64) -> Result<()> {
    let mr = ep.mr.as_mut().context("missing client control MR")?;
    if bytes.len() > ep.mr_data_bytes {
        bail!(
            "RDMA control send {} bytes > mr_data_bytes {}",
            bytes.len(),
            ep.mr_data_bytes
        );
    }
    mr.buf.as_mut_slice()[..bytes.len()].copy_from_slice(bytes);
    let mut sge = IbvSge {
        addr: mr.buf.as_ptr_u64(),
        length: bytes.len() as u32,
        lkey: mr.lkey,
    };
    let mut wr = IbvSendWr {
        wr_id,
        next: ptr::null_mut(),
        sg_list: &mut sge as *mut IbvSge,
        num_sge: 1,
        opcode: IBV_WR_SEND,
        send_flags: IBV_SEND_SIGNALED,
        ..IbvSendWr::default()
    };
    let mut bad: *mut IbvSendWr = ptr::null_mut();
    let rc = unsafe { ep.lib.post_send(ep.qp, &mut wr, &mut bad) };
    if rc != 0 {
        let os = std::io::Error::last_os_error();
        bail!("RDMA client ibv_post_send(ctrl) failed rc={rc} os={os}");
    }
    let mut pending = 1usize;
    drain_send_cq_all(ep, &mut pending)
}

fn rdma_post_reply_ack_send(ep: &RdmaEndpoint, bytes: &[u8]) -> Result<()> {
    if bytes.len() > ACK_SLOT_BYTES {
        bail!(
            "RDMA server reply {} bytes > ACK_SLOT_BYTES {ACK_SLOT_BYTES}",
            bytes.len()
        );
    }
    let mr = ep.mr.as_ref().context("missing server ack TX MR")?;
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), mr.buf.ptr.add(ep.ack_region_offset), bytes.len());
    }
    let mut sge = IbvSge {
        addr: mr.buf.as_ptr_u64() + ep.ack_region_offset as u64,
        length: bytes.len() as u32,
        lkey: mr.lkey,
    };
    let mut wr = IbvSendWr {
        wr_id: 0,
        next: ptr::null_mut(),
        sg_list: &mut sge as *mut IbvSge,
        num_sge: 1,
        opcode: IBV_WR_SEND,
        send_flags: IBV_SEND_SIGNALED,
        ..IbvSendWr::default()
    };
    let mut bad: *mut IbvSendWr = ptr::null_mut();
    let rc = unsafe { ep.lib.post_send(ep.qp, &mut wr, &mut bad) };
    if rc != 0 {
        let os = std::io::Error::last_os_error();
        bail!("RDMA server ibv_post_send(reply) failed rc={rc} os={os}");
    }
    let mut pending = 1usize;
    drain_send_cq_all(ep, &mut pending)
}

fn rdma_poll_ack_slot_reply(ep: &mut RdmaEndpoint, min_len: usize, op_name: &str) -> Result<Vec<u8>> {
    let mut wc_rx = [IbvWc::default(); 4];
    let (slot, blen) = loop {
        let n = unsafe { ep.lib.poll_cq(ep.recv_cq, 1, wc_rx.as_mut_ptr()) };
        if n < 0 {
            bail!("{op_name} client ibv_poll_cq(reply) failed rc={n}");
        }
        if n > 0 {
            let item = wc_rx[0];
            let blen = item.byte_len as usize;
            let ok_status = item.status == IBV_WC_SUCCESS
                || (item.status == IBV_WC_LOC_LEN_ERR && blen == ACK_SLOT_BYTES);
            if !ok_status {
                bail!(
                    "{op_name} client reply CQE error status={} byte_len={} vendor_err={}",
                    item.status,
                    item.byte_len,
                    item.vendor_err
                );
            }
            let slot = item.wr_id as usize;
            if slot >= ACK_RECV_COUNT || blen < min_len || blen > ACK_SLOT_BYTES {
                bail!("invalid {op_name} reply slot={slot} byte_len={blen}");
            }
            break (slot, blen);
        }
        std::hint::spin_loop();
    };
    let out = {
        let mr = ep.mr.as_ref().context("missing client ack RX MR")?;
        let off = ep.ack_region_offset + slot * ACK_SLOT_BYTES;
        unsafe { std::slice::from_raw_parts(mr.buf.ptr.add(off), blen) }.to_vec()
    };
    ep.post_ack_recv_slots(&[slot])?;
    Ok(out)
}

fn rdma_poll_uc_recv_ctrl(
    ep: &mut RdmaEndpoint,
    slot_bytes: usize,
    usable_recv_wr: usize,
    mut stream: Option<&mut TcpStream>,
    min_len: usize,
    op_name: &str,
) -> Result<Option<Vec<u8>>> {
    let mut wc_rx = [IbvWc::default(); 4];
    let mut refill_sges = Vec::with_capacity(1);
    let mut refill_wrs = Vec::with_capacity(1);
    let mut eof_probe = [0u8; 1];
    let mut spins = 0u32;
    let (slot, blen) = loop {
        let n = unsafe { ep.lib.poll_cq(ep.recv_cq, 1, wc_rx.as_mut_ptr()) };
        if n < 0 {
            bail!("{op_name} server ibv_poll_cq(ctrl) failed rc={n}");
        }
        if n > 0 {
            let item = wc_rx[0];
            let blen = item.byte_len as usize;
            let valid = item.status == IBV_WC_SUCCESS
                || (item.status == IBV_WC_LOC_LEN_ERR
                    && (blen == slot_bytes || blen == TB_PACKET));
            if !valid {
                bail!(
                    "{op_name} server ctrl CQE error status={} byte_len={} vendor_err={}",
                    item.status,
                    item.byte_len,
                    item.vendor_err
                );
            }
            let slot = item.wr_id as usize;
            if slot >= usable_recv_wr || blen < min_len || blen > slot_bytes {
                bail!(
                    "invalid {op_name} server ctrl slot={slot} byte_len={blen} (usable={usable_recv_wr}, slot_bytes={slot_bytes})"
                );
            }
            break (slot, blen);
        }
        spins = spins.wrapping_add(1);
        if (spins & 0xFFFF) == 0
            && let Some(s) = stream.as_deref_mut()
        {
            match s.read(&mut eof_probe) {
                Ok(0) => return Ok(None),
                Ok(_) => {}
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {}
                Err(_) => return Ok(None),
            }
        }
        std::hint::spin_loop();
    };
    let raw = {
        let mr = ep.mr.as_ref().context("missing server RX MR")?;
        let off = slot * slot_bytes;
        unsafe { std::slice::from_raw_parts(mr.buf.ptr.add(off), blen) }.to_vec()
    };
    ep.post_uc_recv_slots_reusable(&[slot], slot_bytes, &mut refill_sges, &mut refill_wrs)?;
    Ok(Some(raw))
}

pub fn encode_draf_propose_ctrl_and_flags(
    pending_history: &[u32],
    pending_notify: Option<(u32, u32)>,
) -> (u8, u32, u32, Vec<u8>) {
    let mut ctrl = Vec::with_capacity(pending_history.len() * 4);
    for &tok in pending_history {
        ctrl.extend_from_slice(&tok.to_le_bytes());
    }
    match pending_notify {
        Some((drafted, accepted)) => (DRAF_FLAG_HAS_NOTIFY, drafted, accepted, ctrl),
        None => (0, 0, 0, ctrl),
    }
}

pub fn decode_u32_le_slice(bytes: &[u8]) -> Result<Vec<u32>> {
    if !bytes.len().is_multiple_of(4) {
        bail!("RLXDRAF1 u32 LE payload length {} not divisible by 4", bytes.len());
    }
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for ch in bytes.chunks_exact(4) {
        out.push(u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
    }
    Ok(out)
}

pub fn parse_rlxrdma_host_port(url: &str) -> Result<String> {
    let trimmed = url.trim();
    let rest = trimmed.strip_prefix("rlxrdma://").unwrap_or(trimmed);
    let host_port = rest.split('/').next().unwrap_or("").trim();
    if host_port.is_empty() || !host_port.contains(':') {
        bail!("invalid rlxrdma target {url:?} (expected rlxrdma://HOST:PORT)");
    }
    Ok(host_port.to_owned())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DrafRpcHeader {
    pub op: u8,
    pub flags: u8,
    pub arg1: u32,
    pub arg2: u32,
    pub ctrl_len: u32,
    pub arg0: u64,
    pub rdma_bytes: u64,
}

impl DrafRpcHeader {
    pub fn encode(&self) -> [u8; 32] {
        let mut b = [0u8; 32];
        b[0] = self.op;
        b[1] = self.flags;
        b[4..8].copy_from_slice(&self.arg1.to_le_bytes());
        b[8..12].copy_from_slice(&self.arg2.to_le_bytes());
        b[12..16].copy_from_slice(&self.ctrl_len.to_le_bytes());
        b[16..24].copy_from_slice(&self.arg0.to_le_bytes());
        b[24..32].copy_from_slice(&self.rdma_bytes.to_le_bytes());
        b
    }

    pub fn decode(b: &[u8; 32]) -> Self {
        Self {
            op: b[0],
            flags: b[1],
            arg1: u32::from_le_bytes([b[4], b[5], b[6], b[7]]),
            arg2: u32::from_le_bytes([b[8], b[9], b[10], b[11]]),
            ctrl_len: u32::from_le_bytes([b[12], b[13], b[14], b[15]]),
            arg0: u64::from_le_bytes([b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23]]),
            rdma_bytes: u64::from_le_bytes([b[24], b[25], b[26], b[27], b[28], b[29], b[30], b[31]]),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DrafRpcReply {
    pub status: u8,
    pub count: u32,
    pub n_past: u64,
    pub worker_inject_us: u32,
    pub worker_draft_us: u32,
}

impl DrafRpcReply {
    pub fn default_ok() -> Self {
        Self {
            status: 0,
            count: 0,
            n_past: 0,
            worker_inject_us: 0,
            worker_draft_us: 0,
        }
    }

    pub fn encode(&self) -> [u8; 24] {
        let mut b = [0u8; 24];
        b[0] = self.status;
        b[4..8].copy_from_slice(&self.count.to_le_bytes());
        b[8..16].copy_from_slice(&self.n_past.to_le_bytes());
        b[16..20].copy_from_slice(&self.worker_inject_us.to_le_bytes());
        b[20..24].copy_from_slice(&self.worker_draft_us.to_le_bytes());
        b
    }

    pub fn decode(b: &[u8; 24]) -> Self {
        Self {
            status: b[0],
            count: u32::from_le_bytes([b[4], b[5], b[6], b[7]]),
            n_past: u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]),
            worker_inject_us: u32::from_le_bytes([b[16], b[17], b[18], b[19]]),
            worker_draft_us: u32::from_le_bytes([b[20], b[21], b[22], b[23]]),
        }
    }
}

const AQC_BENCH_PING_WARMUP: usize = 100;
const AQC_BENCH_PING_TIMED: usize = 500;
const AQC_MAX_RPC_FRAME_BYTES: usize = 256 * 1024 * 1024;
static NEXT_AQC_QP_SEQ: AtomicU32 = AtomicU32::new(0);

fn next_aqc_qpn_psn() -> (u32, u32) {
    let idx = NEXT_AQC_QP_SEQ.fetch_add(1, Ordering::Relaxed) & 0x0fff;
    (0x16601 + idx, 0x4000 + idx)
}

fn tcp_write_frame(stream: &mut TcpStream, tag: u32, payload: &[u8]) -> Result<()> {
    let mut hdr = [0u8; 12];
    hdr[0..4].copy_from_slice(&tag.to_le_bytes());
    hdr[4..12].copy_from_slice(&(payload.len() as u64).to_le_bytes());
    stream.write_all(&hdr)?;
    if !payload.is_empty() {
        stream.write_all(payload)?;
    }
    stream.flush()?;
    Ok(())
}

fn tcp_read_frame(stream: &mut TcpStream, dst: &mut Vec<u8>, max_len: usize) -> Result<Option<u32>> {
    dst.clear();
    let mut hdr = [0u8; 12];
    match stream.read_exact(&mut hdr) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e.into()),
    }
    let tag = u32::from_le_bytes(hdr[0..4].try_into().unwrap());
    let len = u64::from_le_bytes(hdr[4..12].try_into().unwrap()) as usize;
    anyhow::ensure!(
        len <= max_len,
        "TCP frame len {len} exceeds cap {max_len}"
    );
    dst.resize(len, 0);
    if len > 0 {
        stream.read_exact(dst)?;
    }
    Ok(Some(tag))
}

fn pack_draf_req_bytes(
    op: u8,
    flags: u8,
    arg0: u64,
    arg1: u32,
    arg2: u32,
    small_ctrl: &[u8],
    rdma_payload: &[u8],
) -> Result<Vec<u8>> {
    let hdr = DrafRpcHeader {
        op,
        flags,
        arg1,
        arg2,
        ctrl_len: u32::try_from(small_ctrl.len()).context("ctrl_len exceeds u32")?,
        arg0,
        rdma_bytes: rdma_payload.len() as u64,
    };
    let mut out = Vec::with_capacity(32 + small_ctrl.len() + rdma_payload.len());
    out.extend_from_slice(&hdr.encode());
    out.extend_from_slice(small_ctrl);
    out.extend_from_slice(rdma_payload);
    Ok(out)
}

fn unpack_draf_req_bytes(buf: &[u8]) -> Result<(DrafRpcHeader, &[u8], &[u8])> {
    anyhow::ensure!(
        buf.len() >= 32,
        "RLXDRAF1 packed request truncated: {} bytes",
        buf.len()
    );
    let mut hdr_arr = [0u8; 32];
    hdr_arr.copy_from_slice(&buf[..32]);
    let hdr = DrafRpcHeader::decode(&hdr_arr);
    let ctrl_len = hdr.ctrl_len as usize;
    let rdma_len = hdr.rdma_bytes as usize;
    let need = 32usize
        .checked_add(ctrl_len)
        .and_then(|v| v.checked_add(rdma_len))
        .context("RLXDRAF1 request length overflow")?;
    anyhow::ensure!(
        buf.len() == need,
        "RLXDRAF1 packed request size mismatch: expected {need}, got {}",
        buf.len()
    );
    let ctrl = &buf[32..32 + ctrl_len];
    let rdma_payload = &buf[32 + ctrl_len..];
    Ok((hdr, ctrl, rdma_payload))
}

fn pack_draf_reply_bytes(rep: &DrafRpcReply, body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(24 + body.len());
    out.extend_from_slice(&rep.encode());
    out.extend_from_slice(body);
    out
}

fn unpack_draf_reply_bytes(buf: &[u8], op: u8) -> Result<(DrafRpcReply, Vec<u32>)> {
    anyhow::ensure!(
        buf.len() >= 24,
        "RLXDRAF1 reply truncated: {} bytes",
        buf.len()
    );
    let mut rep_arr = [0u8; 24];
    rep_arr.copy_from_slice(&buf[..24]);
    let rep = DrafRpcReply::decode(&rep_arr);
    if rep.status != 0 {
        let err_len = (rep.count as usize).min(buf.len() - 24);
        let msg = String::from_utf8_lossy(&buf[24..24 + err_len]);
        bail!("RLXDRAF1 remote op={op} failed (status={}): {msg}", rep.status);
    }
    let tok_count = rep.count as usize;
    let tok_bytes_len = tok_count.saturating_mul(4);
    anyhow::ensure!(
        buf.len() >= 24 + tok_bytes_len,
        "RLXDRAF1 truncated token reply: need {}, got {}",
        24 + tok_bytes_len,
        buf.len()
    );
    let mut tokens = Vec::with_capacity(tok_count);
    for ch in buf[24..24 + tok_bytes_len].chunks_exact(4) {
        tokens.push(u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
    }
    Ok((rep, tokens))
}

fn aqc_sidecar_q_from_env() -> u32 {
    std::env::var("RLX_AQC_ROCE_SIDECAR_Q")
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
        .unwrap_or(DEFAULT_SIDECAR_Q)
}

fn aqc_keep_l0_ns_from_env() -> u64 {
    std::env::var("RLX_AQC_ROCE_KEEP_L0_NS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_KEEP_L0_NS)
}

fn resolve_linux_aqc_dev(cfg: &RdmaConfig) -> Result<String> {
    if let Some(d) = cfg.devices.first().filter(|s| !s.trim().is_empty()) {
        Ok(d.trim().to_owned())
    } else {
        discover_linux_rocev2_dev().map_err(|e| anyhow::anyhow!("{e}"))
    }
}

fn build_local_linux_aqc(cfg: &RdmaConfig) -> Result<(IbvRocePeer, String, AqcHandshakeCoords)> {
    let dev_name = resolve_linux_aqc_dev(cfg)?;
    let (netdev, mac) =
        discover_linux_netdev_and_mac(&dev_name).map_err(|e| anyhow::anyhow!("{e}"))?;
    let gid_idx = if cfg.explicit_gid && !cfg.gid_indices.is_empty() {
        cfg.gid_indices[0] as i32
    } else {
        -1
    };
    let peer = IbvRocePeer::open(&dev_name, gid_idx, cfg.mtu as i32)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let info = peer.info().clone();
    let ip6 = gid_hex_to_ipv6(&info.gid_hex).map_err(|e| anyhow::anyhow!("{e}"))?;
    let coords = AqcHandshakeCoords {
        platform: "linux".to_owned(),
        mac,
        ip6,
        gid_hex: info.gid_hex,
        qpn: info.qpn,
        psn: info.psn,
        rkey: info.rkey,
        vaddr: info.vaddr,
        mtu: cfg.mtu,
        device: dev_name,
    };
    Ok((peer, netdev, coords))
}

fn build_local_mac_aqc(cfg: &RdmaConfig) -> Result<AqcHandshakeCoords> {
    let local = discover_macos_coords(None).map_err(|e| anyhow::anyhow!("{e}"))?;
    let (qpn, psn) = next_aqc_qpn_psn();
    Ok(AqcHandshakeCoords {
        platform: "macos".to_owned(),
        mac: local.mac,
        ip6: local.ip6_ll,
        gid_hex: local.gid_hex,
        qpn,
        psn,
        rkey: 0,
        vaddr: 0,
        mtu: cfg.mtu,
        device: local.iface,
    })
}

fn open_mac_aqc_link(local: &AqcHandshakeCoords, remote: &AqcHandshakeCoords) -> Result<AqcRoceLink> {
    let client = AqcRoceClient::open(&AqcOpenParams {
        sidecar_q: aqc_sidecar_q_from_env(),
        src_mac: local.mac.clone(),
        dst_mac: remote.mac.clone(),
        local_ip6: local.ip6.clone(),
        peer_ip6: remote.ip6.clone(),
        local_qpn: local.qpn,
        local_psn: local.psn,
        remote_qpn: remote.qpn,
        remote_psn: remote.psn,
        remote_rkey: remote.rkey,
        remote_vaddr: remote.vaddr,
        keep_l0_ns: aqc_keep_l0_ns_from_env(),
        mtu: local.mtu,
    })
    .map_err(|e| anyhow::anyhow!("{e}"))?;
    Ok(AqcRoceLink::from_mac(client))
}

struct AqcConnInfo {
    link: AqcRoceLink,
    local_dev: String,
    remote_dev: String,
}

fn connect_aqc_client(
    stream: &mut TcpStream,
    magic: &[u8; 8],
    op: &str,
    model: &str,
    total_bytes: usize,
    iters: usize,
    cfg: &RdmaConfig,
) -> Result<AqcConnInfo> {
    if cfg!(target_os = "macos") {
        let local = build_local_mac_aqc(cfg)?;
        let req = HandshakeReq {
            op: op.to_owned(),
            model: model.to_owned(),
            meta_json: "{}".to_owned(),
            total_bytes,
            iters,
            qps_per_dev: 1,
            uc_write: false,
            slot_kb: 4,
            rails: Vec::new(),
            backend: "aqc-softroce".to_owned(),
            aqc: Some(local.clone()),
        };
        write_tagged_json(stream, magic, &req.to_json())?;
        let resp_val = read_tagged_json(stream, magic, None)?;
        let resp = HandshakeResp::from_json(&resp_val)?;
        if !resp.ok {
            bail!("aqc-softroce handshake rejected: {}", resp.error);
        }
        let remote = resp
            .aqc
            .context("aqc-softroce server response missing aqc coordinates")?;
        anyhow::ensure!(
            remote.platform == "linux",
            "aqc-softroce requires macOS <-> Linux peer (server reported {:?})",
            remote.platform
        );
        // Barrier 1: server finishes Linux ibv_peer_connect(RTS) before Mac opens Ring-1.
        sync_tcp_ready_client(stream)?;
        let link = open_mac_aqc_link(&local, &remote)?;
        // Barrier 2: both endpoints armed.
        sync_tcp_ready_client(stream)?;
        Ok(AqcConnInfo {
            link,
            local_dev: local.device,
            remote_dev: remote.device,
        })
    } else if cfg!(target_os = "linux") {
        let (peer, netdev, local) = build_local_linux_aqc(cfg)?;
        let req = HandshakeReq {
            op: op.to_owned(),
            model: model.to_owned(),
            meta_json: "{}".to_owned(),
            total_bytes,
            iters,
            qps_per_dev: 1,
            uc_write: false,
            slot_kb: 4,
            rails: Vec::new(),
            backend: "aqc-softroce".to_owned(),
            aqc: Some(local.clone()),
        };
        write_tagged_json(stream, magic, &req.to_json())?;
        let resp_val = read_tagged_json(stream, magic, None)?;
        let resp = HandshakeResp::from_json(&resp_val)?;
        if !resp.ok {
            bail!("aqc-softroce handshake rejected: {}", resp.error);
        }
        let remote = resp
            .aqc
            .context("aqc-softroce server response missing aqc coordinates")?;
        anyhow::ensure!(
            remote.platform == "macos",
            "aqc-softroce requires macOS <-> Linux peer (server reported {:?})",
            remote.platform
        );
        prime_linux_ipv6_ndp(&netdev, &remote.ip6).map_err(|e| anyhow::anyhow!("{e}"))?;
        peer.connect(remote.qpn, remote.psn, &remote.gid_hex)
            .map_err(|e| anyhow::anyhow!("ibv_peer_connect: {e}"))?;
        // Barrier 1: signal Linux RTS ready so macOS server opens Ring-1.
        sync_tcp_ready_client(stream)?;
        // Barrier 2: wait for macOS Ring-1 open ready.
        sync_tcp_ready_client(stream)?;
        Ok(AqcConnInfo {
            link: AqcRoceLink::from_linux(peer),
            local_dev: local.device,
            remote_dev: remote.device,
        })
    } else {
        bail!("aqc-softroce backend is only supported on macOS and Linux");
    }
}

fn send_handshake_err(stream: &mut TcpStream, magic: &[u8; 8], msg: &str) {
    let err_resp = HandshakeResp {
        ok: false,
        error: msg.to_owned(),
        rails: Vec::new(),
        backend: "aqc-softroce".to_owned(),
        aqc: None,
    };
    let _ = write_tagged_json(stream, magic, &err_resp.to_json());
}

fn accept_aqc_server(
    stream: &mut TcpStream,
    req: &HandshakeReq,
    magic: &[u8; 8],
    cfg: &RdmaConfig,
) -> Result<AqcConnInfo> {
    let Some(remote) = req.aqc.as_ref() else {
        let msg = "client did not provide aqc coordinates";
        send_handshake_err(stream, magic, msg);
        bail!("{msg}");
    };
    if cfg!(target_os = "macos") {
        if remote.platform != "linux" {
            let msg = format!(
                "aqc-softroce macOS server requires Linux peer (got {:?})",
                remote.platform
            );
            send_handshake_err(stream, magic, &msg);
            bail!("{msg}");
        }
        let local = match build_local_mac_aqc(cfg) {
            Ok(c) => c,
            Err(e) => {
                let msg = format!("{e:#}");
                send_handshake_err(stream, magic, &msg);
                return Err(e);
            }
        };
        let resp = HandshakeResp {
            ok: true,
            error: String::new(),
            rails: Vec::new(),
            backend: "aqc-softroce".to_owned(),
            aqc: Some(local.clone()),
        };
        write_tagged_json(stream, magic, &resp.to_json())?;
        // Barrier 1: wait for client Linux QP to reach RTS.
        sync_tcp_ready_server(stream)?;
        let link = open_mac_aqc_link(&local, remote)?;
        // Barrier 2: macOS Ring-1 open ready.
        sync_tcp_ready_server(stream)?;
        Ok(AqcConnInfo {
            link,
            local_dev: local.device,
            remote_dev: remote.device.clone(),
        })
    } else if cfg!(target_os = "linux") {
        if remote.platform != "macos" {
            let msg = format!(
                "aqc-softroce Linux server requires macOS peer (got {:?})",
                remote.platform
            );
            send_handshake_err(stream, magic, &msg);
            bail!("{msg}");
        }
        let (peer, netdev, local) = match build_local_linux_aqc(cfg) {
            Ok(t) => t,
            Err(e) => {
                let msg = format!("{e:#}");
                send_handshake_err(stream, magic, &msg);
                return Err(e);
            }
        };
        if let Err(e) = prime_linux_ipv6_ndp(&netdev, &remote.ip6) {
            send_handshake_err(stream, magic, &e);
            bail!("{e}");
        }
        if let Err(e) = peer.connect(remote.qpn, remote.psn, &remote.gid_hex) {
            let msg = format!("ibv_peer_connect: {e}");
            send_handshake_err(stream, magic, &msg);
            bail!("{msg}");
        }
        let resp = HandshakeResp {
            ok: true,
            error: String::new(),
            rails: Vec::new(),
            backend: "aqc-softroce".to_owned(),
            aqc: Some(local.clone()),
        };
        write_tagged_json(stream, magic, &resp.to_json())?;
        // Barrier 1: Linux RTS ready before macOS client opens Ring-1.
        sync_tcp_ready_server(stream)?;
        // Barrier 2: wait for macOS Ring-1 open ready.
        sync_tcp_ready_server(stream)?;
        Ok(AqcConnInfo {
            link: AqcRoceLink::from_linux(peer),
            local_dev: local.device,
            remote_dev: remote.device.clone(),
        })
    } else {
        bail!("aqc-softroce backend is only supported on macOS and Linux");
    }
}

enum PersistentClientTransport {
    Verbs {
        _lib: Arc<VerbsLib>,
        eps: Vec<RdmaEndpoint>,
        peer_rails: Vec<HandshakeRail>,
        stream: TcpStream,
        uc_write: bool,
        slot_bytes: usize,
        chunk_kb: usize,
    },
    Aqc {
        link: AqcRoceLink,
        _ctrl_stream: TcpStream,
        rx_buf: Vec<u8>,
    },
    Tcp {
        stream: TcpStream,
        rx_buf: Vec<u8>,
    },
}

pub struct PersistentRdmaClient {
    transport: PersistentClientTransport,
    op_count: u64,
}

impl PersistentRdmaClient {
    pub fn connect_with_magic(
        host_port: &str,
        magic: &[u8; 8],
        op: &str,
        model: &str,
        cfg: &RdmaConfig,
    ) -> Result<Self> {
        let mut stream = TcpStream::connect(host_port)
            .with_context(|| format!("connecting persistent RDMA stream to {host_port}"))?;
        stream.set_nodelay(true)?;

        match cfg.backend {
            RdmaBackend::Tcp => {
                let req = HandshakeReq {
                    op: op.to_owned(),
                    model: model.to_owned(),
                    meta_json: "{}".to_owned(),
                    total_bytes: 0,
                    iters: 1,
                    qps_per_dev: 1,
                    uc_write: false,
                    slot_kb: 4,
                    rails: Vec::new(),
                    backend: "tcp".to_owned(),
                    aqc: None,
                };
                write_tagged_json(&mut stream, magic, &req.to_json())?;
                let resp_val = read_tagged_json(&mut stream, magic, None)?;
                let resp = HandshakeResp::from_json(&resp_val)?;
                if !resp.ok {
                    bail!("TCP persistent handshake rejected: {}", resp.error);
                }
                sync_tcp_ready_client(&mut stream)?;
                return Ok(Self {
                    transport: PersistentClientTransport::Tcp {
                        stream,
                        rx_buf: Vec::new(),
                    },
                    op_count: 0,
                });
            }
            RdmaBackend::AqcSoftRoce => {
                let conn = connect_aqc_client(&mut stream, magic, op, model, 0, 1, cfg)?;
                return Ok(Self {
                    transport: PersistentClientTransport::Aqc {
                        link: conn.link,
                        _ctrl_stream: stream,
                        rx_buf: Vec::new(),
                    },
                    op_count: 0,
                });
            }
            RdmaBackend::Auto | RdmaBackend::Verbs => {}
        }

        let uc_write = cfg.qp_mode == RdmaQpMode::Rc || UcTransportMode::from_env().resolve_uc_write();
        let slot_kb = env_uc_slot_kb();
        let slot_bytes = slot_kb * 1024;
        let qps_per_dev = resolve_qps_per_dev(cfg);
        let mr_data_bytes = mr_data_bytes_for_qps(qps_per_dev);
        let (lib, eps) = open_rail_endpoints(
            cfg,
            qps_per_dev,
            None,
            2048,
            ACK_RECV_COUNT.max(64),
            mr_data_bytes,
        )?;
        let req = HandshakeReq {
            op: op.to_owned(),
            model: model.to_owned(),
            meta_json: "{}".to_owned(),
            total_bytes: 0,
            iters: 1,
            qps_per_dev,
            uc_write,
            slot_kb,
            rails: eps.iter().map(RdmaEndpoint::handshake_info).collect(),
            backend: cfg.backend.as_str().to_owned(),
            aqc: None,
        };
        write_tagged_json(&mut stream, magic, &req.to_json())?;

        let resp_val = read_tagged_json(&mut stream, magic, None)?;
        let resp = HandshakeResp::from_json(&resp_val)?;
        if !resp.ok {
            bail!("RDMA persistent handshake rejected: {}", resp.error);
        }
        if resp.rails.len() != eps.len() {
            bail!(
                "RDMA server returned {} rails, client configured {}",
                resp.rails.len(),
                eps.len()
            );
        }
        for (ep, peer) in eps.iter().zip(resp.rails.iter()) {
            ep.connect(peer)?;
        }
        arm_client_ack_recvs(&eps)?;
        sync_tcp_ready_client(&mut stream)?;

        Ok(Self {
            transport: PersistentClientTransport::Verbs {
                _lib: lib,
                eps,
                peer_rails: resp.rails,
                stream,
                uc_write,
                slot_bytes,
                chunk_kb: cfg.chunk_kb,
            },
            op_count: 0,
        })
    }

    pub fn rails(&self) -> usize {
        match &self.transport {
            PersistentClientTransport::Verbs { eps, .. } => eps.len(),
            PersistentClientTransport::Aqc { .. } | PersistentClientTransport::Tcp { .. } => 1,
        }
    }

    pub fn send_push_only(
        &mut self,
        model: &str,
        meta_json: &str,
        payload: &[u8],
    ) -> Result<(bool, f64)> {
        let reused = self.op_count > 0;
        self.op_count += 1;

        let hdr = json!({
            "op": "push",
            "model": model,
            "meta_json": meta_json,
            "total_bytes": payload.len(),
        });
        match &mut self.transport {
            PersistentClientTransport::Aqc { link, .. } => {
                let hdr_bytes = serde_json::to_vec(&hdr)?;
                link.send_frame(1, &hdr_bytes)
                    .map_err(|e| anyhow::anyhow!("aqc send push hdr: {e}"))?;
                let t0 = Instant::now();
                if link.is_mac() {
                    link.send_frame(2, payload)
                        .map_err(|e| anyhow::anyhow!("aqc send push payload: {e}"))?;
                } else {
                    link.send_bulk_stream(2, payload)
                        .map_err(|e| anyhow::anyhow!("aqc send_bulk_stream push payload: {e}"))?;
                }
                Ok((reused, t0.elapsed().as_secs_f64() * 1e3))
            }
            PersistentClientTransport::Tcp { stream, .. } => {
                write_len_json(stream, &hdr)?;
                let t0 = Instant::now();
                stream.write_all(payload)?;
                stream.flush()?;
                Ok((reused, t0.elapsed().as_secs_f64() * 1e3))
            }
            PersistentClientTransport::Verbs {
                eps,
                peer_rails,
                stream,
                uc_write,
                slot_bytes,
                chunk_kb,
                ..
            } => {
                if !*uc_write {
                    let hdr_frame = encode_len_json_frame(&hdr)?;
                    if hdr_frame.len() > *slot_bytes {
                        bail!(
                            "RLXRDMA2 push header {} bytes exceeds slot_bytes {}",
                            hdr_frame.len(),
                            *slot_bytes
                        );
                    }
                    rdma_post_ctrl_send_buf0(&mut eps[0], &hdr_frame, self.op_count)?;
                } else {
                    write_len_json(stream, &hdr)?;
                }

                let t0 = Instant::now();
                transfer_client_stripes(
                    eps,
                    peer_rails,
                    payload,
                    *chunk_kb,
                    *uc_write,
                    *slot_bytes,
                )?;
                let transfer_ms = t0.elapsed().as_secs_f64() * 1e3;
                Ok((reused, transfer_ms))
            }
        }
    }

    pub fn recv_push_receipt(
        &mut self,
        reused: bool,
        transfer_ms: f64,
    ) -> Result<RdmaPushReceipt> {
        let rval = match &mut self.transport {
            PersistentClientTransport::Aqc { link, rx_buf, .. } => {
                link.recv_frame(rx_buf, 1024 * 1024, 30_000)
                    .map_err(|e| anyhow::anyhow!("aqc recv push receipt: {e}"))?;
                serde_json::from_slice(rx_buf)?
            }
            PersistentClientTransport::Tcp { stream, .. } => {
                read_len_json_opt(stream)?
                    .context("EOF waiting for TCP push receipt")?
            }
            PersistentClientTransport::Verbs {
                eps,
                stream,
                uc_write,
                ..
            } => {
                if !*uc_write {
                    let raw = rdma_poll_ack_slot_reply(&mut eps[0], 4, "RLXRDMA2")?;
                    decode_len_json_frame(&raw)?
                } else {
                    read_len_json_opt(stream)?
                        .context("EOF waiting for persistent RDMA push receipt")?
                }
            }
        };
        let mut receipt = RdmaPushReceipt::from_json(&rval);
        if receipt.transfer_ms <= 0.0 {
            receipt.transfer_ms = (transfer_ms * 100.0).round() / 100.0;
        }
        receipt.persistent_qp = true;
        receipt.qp_reused = reused;
        Ok(receipt)
    }

    pub fn send_push(
        &mut self,
        model: &str,
        meta_json: &str,
        payload: &[u8],
    ) -> Result<RdmaPushReceipt> {
        let (reused, transfer_ms) = self.send_push_only(model, meta_json, payload)?;
        self.recv_push_receipt(reused, transfer_ms)
    }

    pub fn send_draf_rpc(
        &mut self,
        op: u8,
        flags: u8,
        arg0: u64,
        arg1: u32,
        arg2: u32,
        small_ctrl: &[u8],
        rdma_payload: &[u8],
    ) -> Result<(DrafRpcReply, Vec<u32>, f64)> {
        self.op_count += 1;
        match &mut self.transport {
            PersistentClientTransport::Aqc { link, rx_buf, .. } => {
                let packed = pack_draf_req_bytes(op, flags, arg0, arg1, arg2, small_ctrl, rdma_payload)?;
                let t0 = Instant::now();
                link.send_frame(1, &packed)
                    .map_err(|e| anyhow::anyhow!("aqc RLXDRAF1 send op={op}: {e}"))?;
                let rdma_us = if rdma_payload.is_empty() {
                    0.0
                } else {
                    t0.elapsed().as_secs_f64() * 1e6
                };
                if op == DRAF_OP_CLOSE {
                    return Ok((DrafRpcReply::default_ok(), Vec::new(), 0.0));
                }
                link.recv_frame(rx_buf, 16 * 1024 * 1024, 30_000)
                    .map_err(|e| anyhow::anyhow!("aqc RLXDRAF1 recv reply op={op}: {e}"))?;
                let (rep, tokens) = unpack_draf_reply_bytes(rx_buf, op)?;
                return Ok((rep, tokens, rdma_us));
            }
            PersistentClientTransport::Tcp { stream, rx_buf } => {
                let packed = pack_draf_req_bytes(op, flags, arg0, arg1, arg2, small_ctrl, rdma_payload)?;
                let t0 = Instant::now();
                tcp_write_frame(stream, 1, &packed)?;
                let rdma_us = if rdma_payload.is_empty() {
                    0.0
                } else {
                    t0.elapsed().as_secs_f64() * 1e6
                };
                if op == DRAF_OP_CLOSE {
                    return Ok((DrafRpcReply::default_ok(), Vec::new(), 0.0));
                }
                tcp_read_frame(stream, rx_buf, 16 * 1024 * 1024)?
                    .context("EOF waiting for TCP RLXDRAF1 reply")?;
                let (rep, tokens) = unpack_draf_reply_bytes(rx_buf, op)?;
                return Ok((rep, tokens, rdma_us));
            }
            PersistentClientTransport::Verbs { .. } => {}
        }

        let op_count = self.op_count;
        let PersistentClientTransport::Verbs {
            eps,
            peer_rails,
            stream,
            uc_write,
            slot_bytes,
            chunk_kb,
            ..
        } = &mut self.transport
        else {
            unreachable!();
        };
        if !*uc_write {
            return send_draf_rpc_uc_inband_verbs(
                eps,
                peer_rails,
                *chunk_kb,
                *slot_bytes,
                op_count,
                op,
                flags,
                arg0,
                arg1,
                arg2,
                small_ctrl,
                rdma_payload,
            );
        }
        let hdr = DrafRpcHeader {
            op,
            flags,
            arg1,
            arg2,
            ctrl_len: u32::try_from(small_ctrl.len()).context("ctrl_len exceeds u32")?,
            arg0,
            rdma_bytes: rdma_payload.len() as u64,
        };
        stream.write_all(&hdr.encode())?;
        if !small_ctrl.is_empty() {
            stream.write_all(small_ctrl)?;
        }
        stream.flush()?;

        let mut rdma_us = 0.0f64;
        if !rdma_payload.is_empty() {
            let t0 = Instant::now();
            transfer_client_stripes(
                eps,
                peer_rails,
                rdma_payload,
                *chunk_kb,
                *uc_write,
                *slot_bytes,
            )?;
            rdma_us = t0.elapsed().as_secs_f64() * 1e6;
        }

        let mut rep_buf = [0u8; 24];
        stream
            .read_exact(&mut rep_buf)
            .context("reading RLXDRAF1 reply header")?;
        let rep = DrafRpcReply::decode(&rep_buf);
        if rep.status != 0 {
            let err_len = (rep.count as usize).min(64 * 1024);
            let mut err_bytes = vec![0u8; err_len];
            if err_len > 0 {
                let _ = stream.read_exact(&mut err_bytes);
            }
            let msg = String::from_utf8_lossy(&err_bytes);
            bail!("RLXDRAF1 remote op={op} failed (status={}): {msg}", rep.status);
        }
        let tok_count = rep.count as usize;
        let mut tokens = Vec::with_capacity(tok_count);
        if tok_count > 0 {
            let mut raw = vec![0u8; tok_count * 4];
            stream
                .read_exact(&mut raw)
                .context("reading RLXDRAF1 token payload")?;
            for ch in raw.chunks_exact(4) {
                tokens.push(u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
            }
        }
        Ok((rep, tokens, rdma_us))
    }
}

#[allow(clippy::too_many_arguments)]
fn send_draf_rpc_uc_inband_verbs(
    eps: &mut [RdmaEndpoint],
    peer_rails: &[HandshakeRail],
    chunk_kb: usize,
    slot_bytes: usize,
    op_count: u64,
    op: u8,
    flags: u8,
    arg0: u64,
    arg1: u32,
    arg2: u32,
    small_ctrl: &[u8],
    rdma_payload: &[u8],
) -> Result<(DrafRpcReply, Vec<u32>, f64)> {
        let inline_ctrl = should_inline_draf_ctrl(small_ctrl.len(), slot_bytes);
        let hdr_flags = if inline_ctrl {
            flags & !DRAF_FLAG_CTRL_IN_PAYLOAD
        } else {
            flags | DRAF_FLAG_CTRL_IN_PAYLOAD
        };
        let total_stream_bytes = if inline_ctrl {
            rdma_payload.len() as u64
        } else {
            (small_ctrl.len() + rdma_payload.len()) as u64
        };
        let hdr = DrafRpcHeader {
            op,
            flags: hdr_flags,
            arg1,
            arg2,
            ctrl_len: u32::try_from(small_ctrl.len()).context("ctrl_len exceeds u32")?,
            arg0,
            rdma_bytes: total_stream_bytes,
        };
        let ctrl_pkt_len = if inline_ctrl { 32 + small_ctrl.len() } else { 32 };
        let mut ctrl_pkt = vec![0u8; ctrl_pkt_len];
        ctrl_pkt[..32].copy_from_slice(&hdr.encode());
        if inline_ctrl && !small_ctrl.is_empty() {
            ctrl_pkt[32..].copy_from_slice(small_ctrl);
        }
        rdma_post_ctrl_send_buf0(&mut eps[0], &ctrl_pkt, op_count)?;

        if op == DRAF_OP_CLOSE {
            return Ok((DrafRpcReply::default_ok(), Vec::new(), 0.0));
        }

        let mut rdma_us = 0.0f64;
        if total_stream_bytes > 0 {
            let t0 = Instant::now();
            if inline_ctrl {
                transfer_client_stripes(
                    eps,
                    peer_rails,
                    rdma_payload,
                    chunk_kb,
                    false,
                    slot_bytes,
                )?;
            } else {
                let mut combined = Vec::with_capacity(small_ctrl.len() + rdma_payload.len());
                combined.extend_from_slice(small_ctrl);
                combined.extend_from_slice(rdma_payload);
                transfer_client_stripes(
                    eps,
                    peer_rails,
                    &combined,
                    chunk_kb,
                    false,
                    slot_bytes,
                )?;
            }
            rdma_us = t0.elapsed().as_secs_f64() * 1e6;
        }

        let raw = rdma_poll_ack_slot_reply(&mut eps[0], 24, "RLXDRAF1")?;
        let mut rep_hdr = [0u8; 24];
        rep_hdr.copy_from_slice(&raw[..24]);
        let rep = DrafRpcReply::decode(&rep_hdr);
        if rep.status != 0 {
            let err_len = (rep.count as usize).min(raw.len() - 24);
            let msg = String::from_utf8_lossy(&raw[24..24 + err_len]);
            bail!("RLXDRAF1 remote op={op} failed (status={}): {msg}", rep.status);
        }
        let tok_bytes_len = (rep.count as usize).saturating_mul(4);
        if 24 + tok_bytes_len > raw.len() {
            bail!(
                "RLXDRAF1 truncated token reply: need {} got {}",
                24 + tok_bytes_len,
                raw.len()
            );
        }
        let mut tokens = Vec::with_capacity(rep.count as usize);
        for ch in raw[24..24 + tok_bytes_len].chunks_exact(4) {
            tokens.push(u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
        }
        Ok((rep, tokens, rdma_us))
}

pub fn send_snapshot_rdma(
    host_port: &str,
    model: &str,
    meta_json: &str,
    payload: &[u8],
    cfg: &RdmaConfig,
) -> Result<RdmaPushReceipt> {
    let mut stream = TcpStream::connect(host_port)
        .with_context(|| format!("connecting RDMA control stream to {host_port}"))?;
    stream.set_nodelay(true)?;

    let uc_write = cfg.qp_mode == RdmaQpMode::Rc || UcTransportMode::from_env().resolve_uc_write();
    let slot_kb = env_uc_slot_kb();
    let slot_bytes = slot_kb * 1024;
    let qps_per_dev = resolve_qps_per_dev(cfg);
    let mr_data_bytes = mr_data_bytes_for_qps(qps_per_dev);
    let (_lib, mut eps) = open_rail_endpoints(
        cfg,
        qps_per_dev,
        None,
        2048,
        ACK_RECV_COUNT.max(64),
        mr_data_bytes,
    )?;
    let req = HandshakeReq {
        op: "push".to_owned(),
        model: model.to_owned(),
        meta_json: meta_json.to_owned(),
        total_bytes: payload.len(),
        iters: 1,
        qps_per_dev,
        uc_write,
        slot_kb,
        rails: eps.iter().map(RdmaEndpoint::handshake_info).collect(),
        backend: cfg.backend.as_str().to_owned(),
        aqc: None,
    };
    write_magic_value(&mut stream, &req.to_json())?;

    let resp_val = read_magic_value(&mut stream, None)?;
    let resp = HandshakeResp::from_json(&resp_val)?;
    if !resp.ok {
        bail!("RDMA server rejected handshake: {}", resp.error);
    }
    if resp.rails.len() != eps.len() {
        bail!(
            "RDMA server returned {} rails, client configured {}",
            resp.rails.len(),
            eps.len()
        );
    }
    for (ep, peer) in eps.iter().zip(resp.rails.iter()) {
        ep.connect(peer)?;
    }
    arm_client_ack_recvs(&eps)?;
    sync_tcp_ready_client(&mut stream)?;

    let t0 = Instant::now();
    transfer_client_stripes(
        &mut eps,
        &resp.rails,
        payload,
        cfg.chunk_kb,
        uc_write,
        slot_bytes,
    )?;
    let transfer_ms = t0.elapsed().as_secs_f64() * 1e3;

    let mut len_buf = [0u8; 4];
    stream
        .read_exact(&mut len_buf)
        .context("reading RDMA push receipt length")?;
    let rlen = u32::from_le_bytes(len_buf) as usize;
    let mut rbody = vec![0u8; rlen];
    stream
        .read_exact(&mut rbody)
        .context("reading RDMA push receipt JSON")?;
    let rval: Value = serde_json::from_slice(&rbody)?;
    let mut receipt = RdmaPushReceipt::from_json(&rval);
    if receipt.transfer_ms <= 0.0 {
        receipt.transfer_ms = transfer_ms;
    }
    Ok(receipt)
}

pub struct ServerRdmaPayload {
    pub req: HandshakeReq,
    pub payload: Vec<u8>,
    pub rails: usize,
    pub transfer_ms: f64,
}

fn setup_server_endpoints(
    stream: &mut TcpStream,
    req: &HandshakeReq,
    cfg: &RdmaConfig,
) -> Result<(Arc<VerbsLib>, Vec<RdmaEndpoint>, usize)> {
    setup_server_endpoints_with_magic(stream, req, cfg, RLXRDMA1_MAGIC)
}

fn setup_server_endpoints_with_magic(
    stream: &mut TcpStream,
    req: &HandshakeReq,
    cfg: &RdmaConfig,
    magic: &[u8; 8],
) -> Result<(Arc<VerbsLib>, Vec<RdmaEndpoint>, usize)> {
    let slot_bytes = req.slot_kb * 1024;
    let mr_data_bytes = mr_data_bytes_for_qps(req.qps_per_dev);
    let target_recv_wr = if req.uc_write {
        WRITE_RECV_RING.max(64)
    } else {
        (mr_data_bytes / slot_bytes.max(TB_PACKET)).clamp(16, TB_RECV_RING_Q1)
    };
    let open_res = open_rail_endpoints(
        cfg,
        req.qps_per_dev,
        Some(req.rails.len()),
        128,
        target_recv_wr,
        mr_data_bytes,
    );
    let (lib, eps) = match open_res {
        Ok(pair) => pair,
        Err(e) => {
            let err_resp = HandshakeResp {
                ok: false,
                error: format!("{e:#}"),
                rails: Vec::new(),
                backend: "verbs".to_owned(),
                aqc: None,
            };
            let _ = write_tagged_json(stream, magic, &err_resp.to_json());
            return Err(e);
        }
    };
    if req.uc_write && eps.iter().any(|e| !e.supports_remote_write) {
        let msg = "RDMA server endpoint does not support REMOTE_WRITE on UC".to_owned();
        let err_resp = HandshakeResp {
            ok: false,
            error: msg.clone(),
            rails: Vec::new(),
            backend: "verbs".to_owned(),
            aqc: None,
        };
        let _ = write_tagged_json(stream, magic, &err_resp.to_json());
        bail!("{msg}");
    }
    for (ep, peer) in eps.iter().zip(req.rails.iter()) {
        if let Err(e) = ep.connect(peer) {
            let err_resp = HandshakeResp {
                ok: false,
                error: format!("{e:#}"),
                rails: Vec::new(),
                backend: "verbs".to_owned(),
                aqc: None,
            };
            let _ = write_tagged_json(stream, magic, &err_resp.to_json());
            return Err(e);
        }
    }
    if let Err(e) = arm_server_data_recvs(&eps, req.uc_write, slot_bytes) {
        let err_resp = HandshakeResp {
            ok: false,
            error: format!("{e:#}"),
            rails: Vec::new(),
            backend: "verbs".to_owned(),
            aqc: None,
        };
        let _ = write_tagged_json(stream, magic, &err_resp.to_json());
        return Err(e);
    }
    let resp = HandshakeResp {
        ok: true,
        error: String::new(),
        rails: eps.iter().map(RdmaEndpoint::handshake_info).collect(),
        backend: "verbs".to_owned(),
        aqc: None,
    };
    write_tagged_json(stream, magic, &resp.to_json())?;
    Ok((lib, eps, slot_bytes))
}

enum PersistentServerTransport {
    Verbs {
        _lib: Arc<VerbsLib>,
        eps: Vec<RdmaEndpoint>,
        slot_bytes: usize,
    },
    Aqc {
        link: AqcRoceLink,
        _local_dev: String,
    },
    Tcp {
        stream: TcpStream,
    },
}

fn tcp_peer_disconnected(stream: &TcpStream) -> bool {
    let mut peek_buf = [0u8; 1];
    match stream.peek(&mut peek_buf) {
        Ok(0) => true,
        Err(e) => matches!(
            e.kind(),
            std::io::ErrorKind::ConnectionReset
                | std::io::ErrorKind::BrokenPipe
                | std::io::ErrorKind::UnexpectedEof
        ),
        Ok(_) => false,
    }
}

pub struct PersistentRdmaServerSession {
    pub req: HandshakeReq,
    transport: PersistentServerTransport,
    recv_buf: Vec<u8>,
}

impl PersistentRdmaServerSession {
    pub fn rails(&self) -> usize {
        match &self.transport {
            PersistentServerTransport::Verbs { eps, .. } => eps.len(),
            PersistentServerTransport::Aqc { .. } | PersistentServerTransport::Tcp { .. } => 1,
        }
    }

    pub fn accept(
        stream: &mut TcpStream,
        magic: &[u8; 8],
        prefetched_magic: Option<[u8; 8]>,
        cfg: &RdmaConfig,
    ) -> Result<Self> {
        let _ = stream.set_nodelay(true);
        let req_val = read_tagged_json(stream, magic, prefetched_magic)?;
        let req = HandshakeReq::from_json(&req_val)?;
        let transport = match req.backend.as_str() {
            "tcp" => {
                let resp = HandshakeResp {
                    ok: true,
                    error: String::new(),
                    rails: Vec::new(),
                    backend: "tcp".to_owned(),
                    aqc: None,
                };
                write_tagged_json(stream, magic, &resp.to_json())?;
                sync_tcp_ready_server(stream)?;
                PersistentServerTransport::Tcp {
                    stream: stream
                        .try_clone()
                        .context("cloning TCP persistent server control stream")?,
                }
            }
            "aqc-softroce" => {
                let conn = accept_aqc_server(stream, &req, magic, cfg)?;
                PersistentServerTransport::Aqc {
                    link: conn.link,
                    _local_dev: conn.local_dev,
                }
            }
            _ => {
                let (lib, eps, slot_bytes) =
                    setup_server_endpoints_with_magic(stream, &req, cfg, magic)?;
                sync_tcp_ready_server(stream)?;
                PersistentServerTransport::Verbs {
                    _lib: lib,
                    eps,
                    slot_bytes,
                }
            }
        };
        Ok(Self {
            req,
            transport,
            recv_buf: Vec::new(),
        })
    }

    pub fn recv_push_header(&mut self, stream: &mut TcpStream) -> Result<Option<(String, String, usize)>> {
        const MAX_PERSISTENT_RDMA_BYTES: usize = 2 * 1024 * 1024 * 1024;
        let hdr = match &mut self.transport {
            PersistentServerTransport::Aqc { link, .. } => {
                let _ = stream.set_nonblocking(true);
                loop {
                    match link
                        .try_recv_frame(&mut self.recv_buf, 1024 * 1024, 250)
                        .map_err(|e| anyhow::anyhow!("aqc recv_push_header: {e}"))?
                    {
                        Some(_) => break serde_json::from_slice(&self.recv_buf)?,
                        None => {
                            if tcp_peer_disconnected(stream) {
                                return Ok(None);
                            }
                        }
                    }
                }
            }
            PersistentServerTransport::Tcp { .. } => {
                let Some(h) = read_len_json_opt(stream)? else {
                    return Ok(None);
                };
                h
            }
            PersistentServerTransport::Verbs {
                eps, slot_bytes, ..
            } => {
                if !self.req.uc_write {
                    let _ = stream.set_nonblocking(true);
                    let usable_recv_wr = eps[0]
                        .max_recv_wr
                        .min(eps[0].mr_data_bytes / (*slot_bytes).max(TB_PACKET));
                    let Some(raw) = rdma_poll_uc_recv_ctrl(
                        &mut eps[0],
                        *slot_bytes,
                        usable_recv_wr,
                        Some(stream),
                        4,
                        "RLXRDMA2",
                    )?
                    else {
                        return Ok(None);
                    };
                    decode_len_json_frame(&raw)?
                } else {
                    let Some(h) = read_len_json_opt(stream)? else {
                        return Ok(None);
                    };
                    h
                }
            }
        };
        let op = hdr.get("op").and_then(Value::as_str).unwrap_or("push");
        if op == "close" {
            return Ok(None);
        }
        let model = hdr.get("model").and_then(Value::as_str).unwrap_or("").to_owned();
        let meta_json = hdr.get("meta_json").and_then(Value::as_str).unwrap_or("{}").to_owned();

        let total_bytes_u64 = hdr
            .get("total_bytes")
            .and_then(Value::as_u64)
            .context("persistent push header missing total_bytes")?;
        anyhow::ensure!(
            total_bytes_u64 <= MAX_PERSISTENT_RDMA_BYTES as u64,
            "persistent push total_bytes {total_bytes_u64} exceeds 2 GiB cap ({MAX_PERSISTENT_RDMA_BYTES})"
        );
        let total_bytes = total_bytes_u64 as usize;
        Ok(Some((model, meta_json, total_bytes)))
    }

    pub fn send_push_receipt(&mut self, stream: &mut TcpStream, receipt: &RdmaPushReceipt) -> Result<()> {
        match &mut self.transport {
            PersistentServerTransport::Aqc { link, .. } => {
                let body = serde_json::to_vec(&receipt.to_json())?;
                link.send_frame(1, &body)
                    .map_err(|e| anyhow::anyhow!("aqc send_push_receipt: {e}"))
            }
            PersistentServerTransport::Tcp { .. } => write_push_receipt(stream, receipt),
            PersistentServerTransport::Verbs { eps, .. } => {
                if !self.req.uc_write {
                    let frame = encode_push_receipt_ack_frame(receipt, ACK_SLOT_BYTES)?;
                    rdma_post_reply_ack_send(&eps[0], &frame)
                } else {
                    write_push_receipt(stream, receipt)
                }
            }
        }
    }

    pub fn recv_rdma_payload(&mut self, total_bytes: usize) -> Result<(&[u8], f64)> {
        const MAX_PERSISTENT_RDMA_BYTES: usize = 2 * 1024 * 1024 * 1024;
        anyhow::ensure!(
            total_bytes <= MAX_PERSISTENT_RDMA_BYTES,
            "persistent RDMA payload {total_bytes} exceeds 2 GiB cap ({MAX_PERSISTENT_RDMA_BYTES})"
        );
        if total_bytes > self.recv_buf.len() {
            self.recv_buf.resize(total_bytes, 0);
        }
        let t0 = Instant::now();
        match &mut self.transport {
            PersistentServerTransport::Verbs {
                eps, slot_bytes, ..
            } => {
                transfer_server_stripes_into(
                    eps,
                    &mut self.recv_buf[..total_bytes],
                    self.req.uc_write,
                    *slot_bytes,
                )?;
            }
            PersistentServerTransport::Aqc { link, .. } => {
                if total_bytes > 0 {
                    if link.is_mac() {
                        let (got, _) = link
                            .recv_bulk_stream_into(&mut self.recv_buf[..total_bytes], 30_000)
                            .map_err(|e| {
                                anyhow::anyhow!("aqc recv_bulk_stream_into({total_bytes}): {e}")
                            })?;
                        anyhow::ensure!(
                            got == total_bytes,
                            "aqc recv_bulk_stream_into short read: expected {total_bytes}, got {got}"
                        );
                    } else {
                        link.recv_frame(&mut self.recv_buf, total_bytes.max(1024), 30_000)
                            .map_err(|e| anyhow::anyhow!("aqc recv_frame({total_bytes}): {e}"))?;
                        anyhow::ensure!(
                            self.recv_buf.len() == total_bytes,
                            "aqc recv_frame length mismatch: expected {total_bytes}, got {}",
                            self.recv_buf.len()
                        );
                    }
                }
            }
            PersistentServerTransport::Tcp { stream } => {
                if total_bytes > 0 {
                    stream
                        .read_exact(&mut self.recv_buf[..total_bytes])
                        .context("reading TCP push payload")?;
                }
            }
        }
        let transfer_ms = t0.elapsed().as_secs_f64() * 1e3;
        Ok((&self.recv_buf[..total_bytes], transfer_ms))
    }

    fn verbs_ring_caps(&self) -> Result<(usize, usize)> {
        let PersistentServerTransport::Verbs {
            eps, slot_bytes, ..
        } = &self.transport
        else {
            bail!("verbs_ring_caps called on non-Verbs session");
        };
        let usable_recv_wr = eps[0]
            .max_recv_wr
            .min(eps[0].mr_data_bytes / (*slot_bytes).max(TB_PACKET));
        Ok((*slot_bytes, usable_recv_wr))
    }

    fn poll_verbs_ctrl(
        &mut self,
        stream: &mut TcpStream,
        slot_bytes: usize,
        usable_recv_wr: usize,
        min_bytes: usize,
        tag: &str,
    ) -> Result<Option<Vec<u8>>> {
        let PersistentServerTransport::Verbs { eps, .. } = &mut self.transport else {
            bail!("poll_verbs_ctrl called on non-Verbs session");
        };
        rdma_poll_uc_recv_ctrl(&mut eps[0], slot_bytes, usable_recv_wr, Some(stream), min_bytes, tag)
    }

    fn post_verbs_reply(&self, reply_bytes: &[u8]) -> Result<()> {
        let PersistentServerTransport::Verbs { eps, .. } = &self.transport else {
            bail!("post_verbs_reply called on non-Verbs session");
        };
        rdma_post_reply_ack_send(&eps[0], reply_bytes)
    }
}

fn encode_draf_rpc_outcome(
    outcome: Result<(u64, Vec<u32>, u32, u32)>,
) -> Vec<u8> {
    match outcome {
        Ok((n_past, tokens, inj_us, draft_us)) => {
            let rep = DrafRpcReply {
                status: 0,
                count: tokens.len() as u32,
                n_past,
                worker_inject_us: inj_us,
                worker_draft_us: draft_us,
            };
            let mut body = Vec::with_capacity(tokens.len() * 4);
            for tok in tokens {
                body.extend_from_slice(&tok.to_le_bytes());
            }
            pack_draf_reply_bytes(&rep, &body)
        }
        Err(e) => {
            let msg = format!("{e:#}");
            let msg_bytes = &msg.as_bytes()[..msg.len().min(4096)];
            let rep = DrafRpcReply {
                status: 1,
                count: msg_bytes.len() as u32,
                n_past: 0,
                worker_inject_us: 0,
                worker_draft_us: 0,
            };
            pack_draf_reply_bytes(&rep, msg_bytes)
        }
    }
}

pub fn serve_draf_worker_session<F>(
    stream: &mut TcpStream,
    prefetched_magic: Option<[u8; 8]>,
    cfg: &RdmaConfig,
    mut on_rpc: F,
) -> Result<()>
where
    F: FnMut(u8, u8, u64, u32, u32, &[u8], &[u8]) -> Result<(u64, Vec<u32>, u32, u32)>,
{
    let mut sess = PersistentRdmaServerSession::accept(stream, RLXDRAF1_MAGIC, prefetched_magic, cfg)?;
    match &mut sess.transport {
        PersistentServerTransport::Aqc { link, .. } => {
            let _ = stream.set_nonblocking(true);
            let mut req_buf = Vec::new();
            loop {
                let got = link
                    .try_recv_frame(&mut req_buf, AQC_MAX_RPC_FRAME_BYTES, 250)
                    .map_err(|e| anyhow::anyhow!("aqc RLXDRAF1 recv_frame: {e}"))?;
                if got.is_none() {
                    if tcp_peer_disconnected(stream) {
                        return Ok(());
                    }
                    continue;
                }
                let (hdr, ctrl, rdma_payload) = unpack_draf_req_bytes(&req_buf)?;
                if hdr.op == DRAF_OP_CLOSE {
                    return Ok(());
                }
                let reply_bytes = encode_draf_rpc_outcome(on_rpc(
                    hdr.op,
                    hdr.flags & !DRAF_FLAG_CTRL_IN_PAYLOAD,
                    hdr.arg0,
                    hdr.arg1,
                    hdr.arg2,
                    ctrl,
                    rdma_payload,
                ));
                link.send_frame(1, &reply_bytes)
                    .map_err(|e| anyhow::anyhow!("aqc RLXDRAF1 send_frame reply: {e}"))?;
            }
        }
        PersistentServerTransport::Tcp { .. } => {
            let mut req_buf = Vec::new();
            loop {
                let Some(_) = tcp_read_frame(stream, &mut req_buf, AQC_MAX_RPC_FRAME_BYTES)? else {
                    return Ok(());
                };
                let (hdr, ctrl, rdma_payload) = unpack_draf_req_bytes(&req_buf)?;
                if hdr.op == DRAF_OP_CLOSE {
                    return Ok(());
                }
                let reply_bytes = encode_draf_rpc_outcome(on_rpc(
                    hdr.op,
                    hdr.flags & !DRAF_FLAG_CTRL_IN_PAYLOAD,
                    hdr.arg0,
                    hdr.arg1,
                    hdr.arg2,
                    ctrl,
                    rdma_payload,
                ));
                tcp_write_frame(stream, 1, &reply_bytes)?;
            }
        }
        PersistentServerTransport::Verbs { .. } => {}
    }
    if !sess.req.uc_write {
        return serve_draf_worker_session_uc_inband(stream, &mut sess, on_rpc);
    }
    let mut hdr_buf = [0u8; 32];
    loop {
        match stream.read_exact(&mut hdr_buf) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(()),
            Err(e) => return Err(e).context("reading RLXDRAF1 RPC header"),
        }
        let hdr = DrafRpcHeader::decode(&hdr_buf);
        if hdr.op == DRAF_OP_CLOSE {
            return Ok(());
        }
        let ctrl_len = hdr.ctrl_len as usize;
        if ctrl_len > 16 * 1024 * 1024 {
            bail!("RLXDRAF1 ctrl_len too large: {ctrl_len}");
        }
        let mut ctrl = vec![0u8; ctrl_len];
        if ctrl_len > 0 {
            stream.read_exact(&mut ctrl).context("reading RLXDRAF1 ctrl payload")?;
        }
        let rdma_payload: &[u8] = if hdr.rdma_bytes > 0 {
            let (buf, _) = sess.recv_rdma_payload(hdr.rdma_bytes as usize)?;
            buf
        } else {
            &[]
        };
        match on_rpc(
            hdr.op,
            hdr.flags,
            hdr.arg0,
            hdr.arg1,
            hdr.arg2,
            &ctrl,
            rdma_payload,
        ) {
            Ok((n_past, tokens, inj_us, draft_us)) => {
                let rep = DrafRpcReply {
                    status: 0,
                    count: tokens.len() as u32,
                    n_past,
                    worker_inject_us: inj_us,
                    worker_draft_us: draft_us,
                };
                stream.write_all(&rep.encode())?;
                if !tokens.is_empty() {
                    let mut out = Vec::with_capacity(tokens.len() * 4);
                    for tok in tokens {
                        out.extend_from_slice(&tok.to_le_bytes());
                    }
                    stream.write_all(&out)?;
                }
                stream.flush()?;
            }
            Err(e) => {
                let msg = format!("{e:#}");
                let msg_bytes = &msg.as_bytes()[..msg.len().min(4096)];
                let rep = DrafRpcReply {
                    status: 1,
                    count: msg_bytes.len() as u32,
                    n_past: 0,
                    worker_inject_us: 0,
                    worker_draft_us: 0,
                };
                stream.write_all(&rep.encode())?;
                stream.write_all(msg_bytes)?;
                stream.flush()?;
            }
        }
    }
}

fn serve_draf_worker_session_uc_inband<F>(
    stream: &mut TcpStream,
    sess: &mut PersistentRdmaServerSession,
    mut on_rpc: F,
) -> Result<()>
where
    F: FnMut(u8, u8, u64, u32, u32, &[u8], &[u8]) -> Result<(u64, Vec<u32>, u32, u32)>,
{
    let _ = stream.set_nonblocking(true);
    let (slot_bytes, usable_recv_wr) = sess.verbs_ring_caps()?;

    loop {
        let Some(raw) = sess.poll_verbs_ctrl(stream, slot_bytes, usable_recv_wr, 32, "RLXDRAF1")? else {
            return Ok(());
        };

        let mut hdr_buf = [0u8; 32];
        hdr_buf.copy_from_slice(&raw[..32]);
        let hdr = DrafRpcHeader::decode(&hdr_buf);
        let ctrl_len = hdr.ctrl_len as usize;
        if ctrl_len > 16 * 1024 * 1024 {
            bail!("RLXDRAF1 ctrl_len too large: {ctrl_len}");
        }
        let inline_ctrl = if (hdr.flags & DRAF_FLAG_CTRL_IN_PAYLOAD) == 0 && ctrl_len > 0 {
            if 32 + ctrl_len > raw.len() {
                bail!(
                    "RLXDRAF1 truncated inline ctrl: need {} got {}",
                    32 + ctrl_len,
                    raw.len()
                );
            }
            raw[32..32 + ctrl_len].to_vec()
        } else {
            Vec::new()
        };

        if hdr.op == DRAF_OP_CLOSE {
            return Ok(());
        }

        let ctrl_in_payload = (hdr.flags & DRAF_FLAG_CTRL_IN_PAYLOAD) != 0;
        let ctrl_len = hdr.ctrl_len as usize;
        let (ctrl, rdma_payload): (Vec<u8>, &[u8]) = if hdr.rdma_bytes > 0 {
            let (buf, _) = sess.recv_rdma_payload(hdr.rdma_bytes as usize)?;
            if ctrl_in_payload {
                if ctrl_len > buf.len() {
                    bail!(
                        "RLXDRAF1 payload smaller than ctrl_len: {} < {ctrl_len}",
                        buf.len()
                    );
                }
                (buf[..ctrl_len].to_vec(), &buf[ctrl_len..])
            } else {
                (inline_ctrl, buf)
            }
        } else {
            (inline_ctrl, &[])
        };

        let mut reply_bytes = match on_rpc(
            hdr.op,
            hdr.flags & !DRAF_FLAG_CTRL_IN_PAYLOAD,
            hdr.arg0,
            hdr.arg1,
            hdr.arg2,
            &ctrl,
            rdma_payload,
        ) {
            Ok((n_past, tokens, inj_us, draft_us)) => {
                let rep = DrafRpcReply {
                    status: 0,
                    count: tokens.len() as u32,
                    n_past,
                    worker_inject_us: inj_us,
                    worker_draft_us: draft_us,
                };
                let mut out = Vec::with_capacity(24 + tokens.len() * 4);
                out.extend_from_slice(&rep.encode());
                for tok in tokens {
                    out.extend_from_slice(&tok.to_le_bytes());
                }
                out
            }
            Err(e) => {
                let msg = format!("{e:#}");
                let max_err = ACK_SLOT_BYTES.saturating_sub(24);
                let msg_bytes = &msg.as_bytes()[..msg.len().min(max_err)];
                let rep = DrafRpcReply {
                    status: 1,
                    count: msg_bytes.len() as u32,
                    n_past: 0,
                    worker_inject_us: 0,
                    worker_draft_us: 0,
                };
                let mut out = Vec::with_capacity(24 + msg_bytes.len());
                out.extend_from_slice(&rep.encode());
                out.extend_from_slice(msg_bytes);
                out
            }
        };
        if reply_bytes.len() > ACK_SLOT_BYTES {
            reply_bytes.truncate(ACK_SLOT_BYTES);
        }
        sess.post_verbs_reply(&reply_bytes)?;
    }
}

pub fn receive_rdma_request(
    stream: &mut TcpStream,
    prefetched_magic: Option<[u8; 8]>,
    cfg: &RdmaConfig,
) -> Result<ServerRdmaPayload> {
    let _ = stream.set_nodelay(true);
    let req_val = read_magic_value(stream, prefetched_magic)?;
    let req = HandshakeReq::from_json(&req_val)?;
    let (_lib, mut eps, slot_bytes) = setup_server_endpoints(stream, &req, cfg)?;

    let mut payload = vec![0u8; req.total_bytes];
    sync_tcp_ready_server(stream)?;
    let t0 = Instant::now();
    transfer_server_stripes_into(&mut eps, &mut payload, req.uc_write, slot_bytes)?;
    let transfer_ms = t0.elapsed().as_secs_f64() * 1e3;
    let rails = eps.len();
    Ok(ServerRdmaPayload {
        req,
        payload,
        rails,
        transfer_ms,
    })
}

pub fn write_push_receipt<W: Write>(w: &mut W, receipt: &RdmaPushReceipt) -> Result<()> {
    write_len_json(w, &receipt.to_json())
}

// ============================================================================
// Built-in raw RDMA streaming benchmark (--rdma-bench-server / --rdma-bench-client)
// ============================================================================

#[derive(Debug, Clone)]
pub struct RdmaBenchReceipt {
    pub transport: &'static str,
    pub fallback_count: u32,
    pub devices_client: Vec<String>,
    pub devices_server: Vec<String>,
    pub qp_mode: String,
    pub uc_mode: String,
    pub qps_per_dev: usize,
    pub slot_kb: usize,
    pub chunk_kb: usize,
    pub credit_kb: usize,
    pub persistent_qp: bool,
    pub qp_setup_ms: f64,
    pub rtt_64b_p50_us: f64,
    pub rtt_64b_p99_us: f64,
    pub one_way_64b_est_p50_us: f64,
    pub rails: usize,
    pub bytes: usize,
    pub warmup_iters: usize,
    pub timed_iters: usize,
    pub checksum_ok: bool,
    pub iterations_gbps: Vec<f64>,
    pub median_gbps: f64,
    pub max_gbps: f64,
    pub median_gb_s: f64,
    pub max_gb_s: f64,
    pub median_ms: f64,
    pub server_median_gbps: f64,
}

impl RdmaBenchReceipt {
    pub fn to_json(&self) -> Value {
        json!({
            "transport": self.transport,
            "fallback_count": self.fallback_count,
            "devices_client": self.devices_client,
            "devices_server": self.devices_server,
            "qp_mode": self.qp_mode,
            "uc_mode": self.uc_mode,
            "qps_per_dev": self.qps_per_dev,
            "slot_kb": self.slot_kb,
            "chunk_kb": self.chunk_kb,
            "credit_kb": self.credit_kb,
            "persistent_qp": self.persistent_qp,
            "qp_setup_ms": self.qp_setup_ms,
            "rtt_64b_p50_us": self.rtt_64b_p50_us,
            "rtt_64b_p99_us": self.rtt_64b_p99_us,
            "one_way_64b_est_p50_us": self.one_way_64b_est_p50_us,
            "rails": self.rails,
            "bytes": self.bytes,
            "warmup_iters": self.warmup_iters,
            "timed_iters": self.timed_iters,
            "checksum_ok": self.checksum_ok,
            "iterations_gbps": self.iterations_gbps,
            "median_gbps": self.median_gbps,
            "max_gbps": self.max_gbps,
            "median_gb_s": self.median_gb_s,
            "max_gb_s": self.max_gb_s,
            "median_ms": self.median_ms,
            "server_median_gbps": self.server_median_gbps,
        })
    }
}

fn measure_64b_pingpong_aqc_server(link: &mut AqcRoceLink, total_rounds: usize) -> Result<()> {
    let mut buf = Vec::with_capacity(128);
    for _ in 0..total_rounds {
        link.recv_frame(&mut buf, 256, 30_000)
            .map_err(|e| anyhow::anyhow!("aqc 64B ping-pong server recv: {e}"))?;
        link.send_frame(99, &buf)
            .map_err(|e| anyhow::anyhow!("aqc 64B ping-pong server send: {e}"))?;
    }
    Ok(())
}

fn measure_64b_pingpong_aqc_client(
    link: &mut AqcRoceLink,
    warmup_rounds: usize,
    timed_rounds: usize,
) -> Result<(f64, f64)> {
    let ping = [0xA5u8; 64];
    let mut pong = Vec::with_capacity(128);
    let mut rtts_us = Vec::with_capacity(timed_rounds);
    for round in 0..(warmup_rounds + timed_rounds) {
        let t0 = Instant::now();
        link.send_frame(99, &ping)
            .map_err(|e| anyhow::anyhow!("aqc 64B ping-pong client send: {e}"))?;
        link.recv_frame(&mut pong, 256, 30_000)
            .map_err(|e| anyhow::anyhow!("aqc 64B ping-pong client recv: {e}"))?;
        let rtt_us = t0.elapsed().as_secs_f64() * 1e6;
        if round >= warmup_rounds {
            rtts_us.push(rtt_us);
        }
    }
    rtts_us.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = rtts_us.len().max(1);
    let p50 = (rtts_us[n / 2] * 1000.0).round() / 1000.0;
    let p99 = (rtts_us[((n * 99) / 100).min(n - 1)] * 1000.0).round() / 1000.0;
    Ok((p50, p99))
}

fn measure_64b_pingpong_tcp_server(stream: &mut TcpStream, total_rounds: usize) -> Result<()> {
    let mut buf = Vec::with_capacity(128);
    for _ in 0..total_rounds {
        tcp_read_frame(stream, &mut buf, 256)?.context("EOF during TCP 64B ping-pong")?;
        tcp_write_frame(stream, 99, &buf)?;
    }
    Ok(())
}

fn measure_64b_pingpong_tcp_client(
    stream: &mut TcpStream,
    warmup_rounds: usize,
    timed_rounds: usize,
) -> Result<(f64, f64)> {
    let ping = [0xA5u8; 64];
    let mut pong = Vec::with_capacity(128);
    let mut rtts_us = Vec::with_capacity(timed_rounds);
    for round in 0..(warmup_rounds + timed_rounds) {
        let t0 = Instant::now();
        tcp_write_frame(stream, 99, &ping)?;
        tcp_read_frame(stream, &mut pong, 256)?.context("EOF waiting for TCP 64B pong")?;
        let rtt_us = t0.elapsed().as_secs_f64() * 1e6;
        if round >= warmup_rounds {
            rtts_us.push(rtt_us);
        }
    }
    rtts_us.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = rtts_us.len().max(1);
    let p50 = (rtts_us[n / 2] * 1000.0).round() / 1000.0;
    let p99 = (rtts_us[((n * 99) / 100).min(n - 1)] * 1000.0).round() / 1000.0;
    Ok((p50, p99))
}

fn write_bench_ack(
    stream: &mut TcpStream,
    dst: &[u8],
    elapsed_s: f64,
    devices: &[String],
    qp_mode: &str,
    rails: usize,
) -> Result<()> {
    let digest = fnv1a_64(dst);
    let gbps = if elapsed_s > 0.0 {
        (dst.len() as f64 * 8.0) / elapsed_s / 1e9
    } else {
        0.0
    };
    let ack = json!({
        "ok": true,
        "fnv1a": digest,
        "bytes": dst.len(),
        "transfer_ms": (elapsed_s * 1e3 * 1000.0).round() / 1000.0,
        "gbps": (gbps * 1000.0).round() / 1000.0,
        "devices": devices,
        "qp_mode": qp_mode,
        "rails": rails,
    });
    let body = serde_json::to_vec(&ack)?;
    stream.write_all(&(body.len() as u32).to_le_bytes())?;
    stream.write_all(&body)?;
    stream.flush()?;
    Ok(())
}

fn handle_bench_conn(
    mut stream: TcpStream,
    cfg: &RdmaConfig,
    devices: &[String],
) -> Result<()> {
    let _ = stream.set_nodelay(true);
    let req_val = read_magic_value(&mut stream, None)?;
    let req = HandshakeReq::from_json(&req_val)?;

    match req.backend.as_str() {
        "aqc-softroce" => {
            let mut conn = accept_aqc_server(&mut stream, &req, RLXRDMA1_MAGIC, cfg)?;
            measure_64b_pingpong_aqc_server(
                &mut conn.link,
                AQC_BENCH_PING_WARMUP + AQC_BENCH_PING_TIMED,
            )?;
            let mut dst = vec![0u8; req.total_bytes];
            let qp_mode = if conn.link.is_mac() {
                "aqc_mac_rx".to_owned()
            } else {
                "aqc_linux_rx".to_owned()
            };
            let local_devs = vec![conn.local_dev.clone()];
            for _iter in 0..req.iters {
                let t0 = Instant::now();
                if req.total_bytes > 0 {
                    if conn.link.is_mac() {
                        let (got, _) = conn
                            .link
                            .recv_bulk_stream_into(&mut dst, 30_000)
                            .map_err(|e| anyhow::anyhow!("aqc bench recv_bulk_stream_into: {e}"))?;
                        anyhow::ensure!(
                            got == req.total_bytes,
                            "aqc bench short stream: expected {}, got {got}",
                            req.total_bytes
                        );
                    } else {
                        conn.link
                            .recv_frame(&mut dst, req.total_bytes.max(1024), 30_000)
                            .map_err(|e| anyhow::anyhow!("aqc bench recv_frame: {e}"))?;
                        anyhow::ensure!(
                            dst.len() == req.total_bytes,
                            "aqc bench frame length mismatch: expected {}, got {}",
                            req.total_bytes,
                            dst.len()
                        );
                    }
                }
                let elapsed_s = t0.elapsed().as_secs_f64();
                write_bench_ack(&mut stream, &dst, elapsed_s, &local_devs, &qp_mode, 1)?;
            }
            return Ok(());
        }
        "tcp" => {
            let resp = HandshakeResp {
                ok: true,
                error: String::new(),
                rails: Vec::new(),
                backend: "tcp".to_owned(),
                aqc: None,
            };
            write_magic_value(&mut stream, &resp.to_json())?;
            sync_tcp_ready_server(&mut stream)?;
            measure_64b_pingpong_tcp_server(
                &mut stream,
                AQC_BENCH_PING_WARMUP + AQC_BENCH_PING_TIMED,
            )?;
            let mut dst = vec![0u8; req.total_bytes];
            for _iter in 0..req.iters {
                let t0 = Instant::now();
                if req.total_bytes > 0 {
                    stream.read_exact(&mut dst)?;
                }
                let elapsed_s = t0.elapsed().as_secs_f64();
                write_bench_ack(&mut stream, &dst, elapsed_s, devices, "tcp", 1)?;
            }
            return Ok(());
        }
        _ => {}
    }

    let (_lib, mut eps, slot_bytes) = setup_server_endpoints(&mut stream, &req, cfg)?;
    let mut dst = vec![0u8; req.total_bytes];
    let rails = eps.len();
    let qp_mode = eps
        .first()
        .map(|e| e.qp_mode.as_str().to_owned())
        .unwrap_or_else(|| cfg.qp_mode.as_str().to_owned());

    sync_tcp_ready_server(&mut stream)?;
    if !req.uc_write && eps.first().is_some_and(|e| e.qp_mode == RdmaQpMode::Uc) {
        measure_64b_pingpong_server(&eps[0], slot_bytes, LATENCY_WARMUP_ROUNDS + LATENCY_TIMED_ROUNDS)?;
    }

    for _iter in 0..req.iters {
        let t0 = Instant::now();
        transfer_server_stripes_into(&mut eps, &mut dst, req.uc_write, slot_bytes)?;
        let elapsed_s = t0.elapsed().as_secs_f64();
        write_bench_ack(&mut stream, &dst, elapsed_s, devices, &qp_mode, rails)?;
    }
    Ok(())
}

pub fn run_rdma_bench_server(bind_addr: &str, cfg: &RdmaConfig) -> Result<()> {
    let listener = TcpListener::bind(bind_addr)
        .with_context(|| format!("binding RDMA bench server on {bind_addr}"))?;
    let max_sessions = std::env::var("RLX_RDMA_BENCH_SESSIONS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n > 0);
    eprintln!(
        "rlx-openai rdma bench server listening on {bind_addr} (max_sessions={:?})",
        max_sessions
    );
    let devices: Vec<String> = if cfg.devices.is_empty() {
        vec!["auto".to_owned()]
    } else {
        cfg.devices.clone()
    };

    let mut handled = 0usize;
    for conn in listener.incoming() {
        let stream = conn?;
        if let Err(e) = handle_bench_conn(stream, cfg, &devices) {
            eprintln!("rdma bench server session error: {e:#}");
        }
        handled += 1;
        if max_sessions.is_some_and(|m| handled >= m) {
            break;
        }
    }
    Ok(())
}

pub fn run_rdma_bench_client(
    peer_addr: &str,
    bench_mb: usize,
    cfg: &RdmaConfig,
) -> Result<RdmaBenchReceipt> {
    run_rdma_bench_client_bytes(peer_addr, bench_mb.max(1) * 1024 * 1024, cfg)
}

fn read_bench_ack(
    stream: &mut TcpStream,
    iter: usize,
    expected_bytes: usize,
    expected_digest: u64,
) -> Result<(Vec<String>, f64)> {
    let mut len_buf = [0u8; 4];
    stream.read_exact(&mut len_buf)?;
    let ack_len = u32::from_le_bytes(len_buf) as usize;
    let mut ack_buf = vec![0u8; ack_len];
    stream.read_exact(&mut ack_buf)?;
    let ack: Value = serde_json::from_slice(&ack_buf)?;
    let ack_ok = ack.get("ok").and_then(Value::as_bool).unwrap_or(false);
    let ack_fnv = ack.get("fnv1a").and_then(Value::as_u64).unwrap_or(0);
    let ack_bytes = ack.get("bytes").and_then(Value::as_u64).unwrap_or(0) as usize;
    if !ack_ok || ack_fnv != expected_digest || ack_bytes != expected_bytes {
        bail!(
            "RDMA bench checksum/size mismatch on iter {iter}: expected ({expected_bytes}, 0x{expected_digest:016x}), got ({ack_bytes}, 0x{ack_fnv:016x})"
        );
    }
    let server_devs = ack
        .get("devices")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(ToOwned::to_owned)
                .collect()
        })
        .unwrap_or_default();
    let srv_gbps = ack.get("gbps").and_then(Value::as_f64).unwrap_or(0.0);
    Ok((server_devs, srv_gbps))
}

#[allow(clippy::too_many_arguments)]
fn build_bench_receipt(
    transport: &'static str,
    devices_client: Vec<String>,
    devices_server: Vec<String>,
    qp_mode: String,
    uc_mode: String,
    qps_per_dev: usize,
    slot_kb: usize,
    chunk_kb: usize,
    credit_kb: usize,
    qp_setup_ms: f64,
    rtt_64b_p50_us: f64,
    rtt_64b_p99_us: f64,
    rails: usize,
    bytes: usize,
    warmup_iters: usize,
    timed_iters: usize,
    mut iters_gbps: Vec<f64>,
    mut iters_ms: Vec<f64>,
    mut srv_gbps_list: Vec<f64>,
) -> RdmaBenchReceipt {
    let iters_out = iters_gbps.clone();
    iters_gbps.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    iters_ms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    srv_gbps_list.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median_gbps = iters_gbps[iters_gbps.len() / 2];
    let max_gbps = *iters_gbps.last().unwrap_or(&0.0);
    let one_way_est_us = ((rtt_64b_p50_us / 2.0) * 1000.0).round() / 1000.0;
    RdmaBenchReceipt {
        transport,
        fallback_count: 0,
        devices_client,
        devices_server,
        qp_mode,
        uc_mode,
        qps_per_dev,
        slot_kb,
        chunk_kb,
        credit_kb,
        persistent_qp: true,
        qp_setup_ms,
        rtt_64b_p50_us,
        rtt_64b_p99_us,
        one_way_64b_est_p50_us: one_way_est_us,
        rails,
        bytes,
        warmup_iters,
        timed_iters,
        checksum_ok: true,
        iterations_gbps: iters_out,
        median_gbps,
        max_gbps,
        median_gb_s: ((median_gbps / 8.0) * 1000.0).round() / 1000.0,
        max_gb_s: ((max_gbps / 8.0) * 1000.0).round() / 1000.0,
        median_ms: iters_ms[iters_ms.len() / 2],
        server_median_gbps: srv_gbps_list[srv_gbps_list.len() / 2],
    }
}

pub fn run_rdma_bench_client_bytes(
    peer_addr: &str,
    bench_bytes: usize,
    cfg: &RdmaConfig,
) -> Result<RdmaBenchReceipt> {
    let bytes = bench_bytes.max(64);
    let mut payload = vec![0u8; bytes];
    for (i, b) in payload.iter_mut().enumerate() {
        *b = ((i.wrapping_mul(131)) ^ (i >> 8) ^ 0x5a) as u8;
    }
    let expected_digest = fnv1a_64(&payload);

    let warmup_iters = 1usize;
    let timed_iters = 5usize;
    let total_iters = warmup_iters + timed_iters;

    match cfg.backend {
        RdmaBackend::AqcSoftRoce => {
            let t_setup = Instant::now();
            let mut stream = TcpStream::connect(peer_addr)
                .with_context(|| format!("connecting aqc bench client to {peer_addr}"))?;
            stream.set_nodelay(true)?;
            let mut conn = connect_aqc_client(
                &mut stream,
                RLXRDMA1_MAGIC,
                "bench",
                "bench",
                bytes,
                total_iters,
                cfg,
            )?;
            let qp_setup_ms = (t_setup.elapsed().as_secs_f64() * 1e3 * 1000.0).round() / 1000.0;
            let (rtt_p50_us, rtt_p99_us) = measure_64b_pingpong_aqc_client(
                &mut conn.link,
                AQC_BENCH_PING_WARMUP,
                AQC_BENCH_PING_TIMED,
            )?;
            let is_mac_tx = conn.link.is_mac();
            let mut iters_gbps = Vec::with_capacity(timed_iters);
            let mut iters_ms = Vec::with_capacity(timed_iters);
            let mut srv_gbps_list = Vec::with_capacity(timed_iters);
            let mut server_devs = vec![conn.remote_dev.clone()];
            for iter in 0..total_iters {
                let t0 = Instant::now();
                if is_mac_tx {
                    conn.link
                        .send_frame(2, &payload)
                        .map_err(|e| anyhow::anyhow!("aqc bench send_frame: {e}"))?;
                } else {
                    conn.link
                        .send_bulk_stream(2, &payload)
                        .map_err(|e| anyhow::anyhow!("aqc bench send_bulk_stream: {e}"))?;
                }
                let elapsed_s = t0.elapsed().as_secs_f64();
                let (devs, srv_gbps) =
                    read_bench_ack(&mut stream, iter, bytes, expected_digest)?;
                if !devs.is_empty() {
                    server_devs = devs;
                }
                if iter >= warmup_iters {
                    let gbps = (bytes as f64 * 8.0) / elapsed_s / 1e9;
                    iters_gbps.push((gbps * 1000.0).round() / 1000.0);
                    iters_ms.push((elapsed_s * 1000.0 * 1000.0).round() / 1000.0);
                    srv_gbps_list.push(srv_gbps);
                }
            }
            let receipt = build_bench_receipt(
                "aqc-softroce",
                vec![conn.local_dev],
                server_devs,
                "aqc-softroce".to_owned(),
                if is_mac_tx {
                    "aqc_mac_frame".to_owned()
                } else {
                    "aqc_linux_stream".to_owned()
                },
                1,
                cfg.mtu as usize / 1024,
                cfg.mtu as usize / 1024,
                0,
                qp_setup_ms,
                rtt_p50_us,
                rtt_p99_us,
                1,
                bytes,
                warmup_iters,
                timed_iters,
                iters_gbps,
                iters_ms,
                srv_gbps_list,
            );
            println!("{}", serde_json::to_string_pretty(&receipt.to_json())?);
            return Ok(receipt);
        }
        RdmaBackend::Tcp => {
            let t_setup = Instant::now();
            let mut stream = TcpStream::connect(peer_addr)
                .with_context(|| format!("connecting TCP bench client to {peer_addr}"))?;
            stream.set_nodelay(true)?;
            let req = HandshakeReq {
                op: "bench".to_owned(),
                model: "bench".to_owned(),
                meta_json: "{}".to_owned(),
                total_bytes: bytes,
                iters: total_iters,
                qps_per_dev: 1,
                uc_write: false,
                slot_kb: 4,
                rails: Vec::new(),
                backend: "tcp".to_owned(),
                aqc: None,
            };
            write_magic_value(&mut stream, &req.to_json())?;
            let resp_val = read_magic_value(&mut stream, None)?;
            let resp = HandshakeResp::from_json(&resp_val)?;
            if !resp.ok {
                bail!("TCP bench server rejected handshake: {}", resp.error);
            }
            sync_tcp_ready_client(&mut stream)?;
            let qp_setup_ms = (t_setup.elapsed().as_secs_f64() * 1e3 * 1000.0).round() / 1000.0;
            let (rtt_p50_us, rtt_p99_us) = measure_64b_pingpong_tcp_client(
                &mut stream,
                AQC_BENCH_PING_WARMUP,
                AQC_BENCH_PING_TIMED,
            )?;
            let mut iters_gbps = Vec::with_capacity(timed_iters);
            let mut iters_ms = Vec::with_capacity(timed_iters);
            let mut srv_gbps_list = Vec::with_capacity(timed_iters);
            let mut server_devs = Vec::new();
            for iter in 0..total_iters {
                let t0 = Instant::now();
                stream.write_all(&payload)?;
                stream.flush()?;
                let elapsed_s = t0.elapsed().as_secs_f64();
                let (devs, srv_gbps) =
                    read_bench_ack(&mut stream, iter, bytes, expected_digest)?;
                server_devs = devs;
                if iter >= warmup_iters {
                    let gbps = (bytes as f64 * 8.0) / elapsed_s / 1e9;
                    iters_gbps.push((gbps * 1000.0).round() / 1000.0);
                    iters_ms.push((elapsed_s * 1000.0 * 1000.0).round() / 1000.0);
                    srv_gbps_list.push(srv_gbps);
                }
            }
            let receipt = build_bench_receipt(
                "tcp",
                if cfg.devices.is_empty() {
                    vec!["tcp".to_owned()]
                } else {
                    cfg.devices.clone()
                },
                server_devs,
                "tcp".to_owned(),
                "tcp".to_owned(),
                1,
                0,
                cfg.chunk_kb,
                0,
                qp_setup_ms,
                rtt_p50_us,
                rtt_p99_us,
                1,
                bytes,
                warmup_iters,
                timed_iters,
                iters_gbps,
                iters_ms,
                srv_gbps_list,
            );
            println!("{}", serde_json::to_string_pretty(&receipt.to_json())?);
            return Ok(receipt);
        }
        RdmaBackend::Auto | RdmaBackend::Verbs => {}
    }

    let uc_mode_env = UcTransportMode::from_env();
    let uc_write = cfg.qp_mode == RdmaQpMode::Rc || uc_mode_env.resolve_uc_write();
    let slot_kb = env_uc_slot_kb();
    let slot_bytes = slot_kb * 1024;
    let qps_per_dev = resolve_qps_per_dev(cfg);
    let mr_data_bytes = mr_data_bytes_for_qps(qps_per_dev);

    let t_setup = Instant::now();
    let mut stream = TcpStream::connect(peer_addr)
        .with_context(|| format!("connecting RDMA bench client to {peer_addr}"))?;
    stream.set_nodelay(true)?;
    let (_lib, mut eps) = open_rail_endpoints(
        cfg,
        qps_per_dev,
        None,
        2048,
        ACK_RECV_COUNT.max(64),
        mr_data_bytes,
    )?;
    if uc_write && eps.iter().any(|e| !e.supports_remote_write) {
        bail!("local RDMA device does not support REMOTE_WRITE on UC");
    }
    let req = HandshakeReq {
        op: "bench".to_owned(),
        model: "bench".to_owned(),
        meta_json: "{}".to_owned(),
        total_bytes: payload.len(),
        iters: total_iters,
        qps_per_dev,
        uc_write,
        slot_kb,
        rails: eps.iter().map(RdmaEndpoint::handshake_info).collect(),
        backend: cfg.backend.as_str().to_owned(),
        aqc: None,
    };
    write_magic_value(&mut stream, &req.to_json())?;
    let resp_val = read_magic_value(&mut stream, None)?;
    let resp = HandshakeResp::from_json(&resp_val)?;
    if !resp.ok {
        bail!("RDMA bench server rejected handshake: {}", resp.error);
    }
    for (ep, peer) in eps.iter().zip(resp.rails.iter()) {
        ep.connect(peer)?;
    }
    arm_client_ack_recvs(&eps)?;
    sync_tcp_ready_client(&mut stream)?;
    let qp_setup_ms = (t_setup.elapsed().as_secs_f64() * 1e3 * 1000.0).round() / 1000.0;

    let (rtt_p50_us, rtt_p99_us) = if !uc_write && eps.first().is_some_and(|e| e.qp_mode == RdmaQpMode::Uc) {
        measure_64b_pingpong_client(&eps[0], LATENCY_WARMUP_ROUNDS, LATENCY_TIMED_ROUNDS)?
    } else {
        (0.0, 0.0)
    };

    let resolved_mode = eps
        .first()
        .map(|e| e.qp_mode.as_str().to_owned())
        .unwrap_or_else(|| "uc".to_owned());
    let resolved_rails = eps.len();
    let effective_write = eps
        .first()
        .map(|e| e.qp_mode == RdmaQpMode::Rc || uc_write)
        .unwrap_or(uc_write);
    let uc_mode_str = if resolved_mode == "rc" {
        "rc_write_imm"
    } else if effective_write {
        "uc_write_imm"
    } else {
        "uc_send"
    };
    let credit_kb = if effective_write {
        WRITE_SLOT_BYTES / 1024
    } else {
        let peer_wr = resp
            .rails
            .first()
            .map(|r| r.max_recv_wr as usize)
            .unwrap_or(TB_RECV_RING_Q1);
        plan_uc_window(peer_wr, slot_bytes, mr_data_bytes).credit_bytes / 1024
    };

    let mut iters_gbps = Vec::with_capacity(timed_iters);
    let mut iters_ms = Vec::with_capacity(timed_iters);
    let mut srv_gbps_list = Vec::with_capacity(timed_iters);
    let mut server_devs = Vec::new();

    for iter in 0..total_iters {
        let t0 = Instant::now();
        transfer_client_stripes(
            &mut eps,
            &resp.rails,
            &payload,
            cfg.chunk_kb,
            uc_write,
            slot_bytes,
        )?;
        let elapsed_s = t0.elapsed().as_secs_f64();
        let (devs, srv_gbps) = read_bench_ack(&mut stream, iter, bytes, expected_digest)?;
        server_devs = devs;
        if iter >= warmup_iters {
            let gbps = (bytes as f64 * 8.0) / elapsed_s / 1e9;
            iters_gbps.push((gbps * 1000.0).round() / 1000.0);
            iters_ms.push((elapsed_s * 1000.0 * 1000.0).round() / 1000.0);
            srv_gbps_list.push(srv_gbps);
        }
    }

    let receipt = build_bench_receipt(
        "rdma",
        if cfg.devices.is_empty() {
            vec!["auto".to_owned()]
        } else {
            cfg.devices.clone()
        },
        server_devs,
        resolved_mode,
        uc_mode_str.to_owned(),
        qps_per_dev,
        slot_kb,
        cfg.chunk_kb,
        credit_kb,
        qp_setup_ms,
        rtt_p50_us,
        rtt_p99_us,
        resolved_rails,
        bytes,
        warmup_iters,
        timed_iters,
        iters_gbps,
        iters_ms,
        srv_gbps_list,
    );
    println!("{}", serde_json::to_string_pretty(&receipt.to_json())?);
    Ok(receipt)
}

#[allow(dead_code)]
pub fn probe_rdma_devices(cfg: &RdmaConfig) -> Result<BTreeMap<String, String>> {
    let lib = VerbsLib::open(&cfg.devices)?;
    let mut out = BTreeMap::new();
    out.insert("library".to_owned(), lib.path.clone());
    out.insert(
        "abi".to_owned(),
        match lib.abi {
            VerbsAbi::RdmaCore => "rdma-core",
            VerbsAbi::MelonDma => "melondma",
        }
        .to_owned(),
    );
    Ok(out)
}

#[cfg(feature = "qwen4exp")]
pub struct RdmaRemoteDflashClient {
    peer_addr: String,
    client: PersistentRdmaClient,
    n_past: usize,
    pending_history: Vec<u32>,
    pending_notify: Option<(u32, u32)>,
    req_inject_calls: usize,
    req_propose_calls: usize,
    req_wire_bytes: u64,
    req_rdma_us: f64,
    req_rpc_us: f64,
    req_worker_inject_us: u64,
    req_worker_draft_us: u64,
}

#[cfg(feature = "qwen4exp")]
impl RdmaRemoteDflashClient {
    pub fn connect(url: &str, cfg: &RdmaConfig) -> Result<Self> {
        let peer_addr = parse_rlxrdma_host_port(url)?;
        let client = PersistentRdmaClient::connect_with_magic(
            &peer_addr,
            RLXDRAF1_MAGIC,
            "dflash_rpc",
            "qwen4exp",
            cfg,
        )?;
        eprintln!(
            "[rlx-dflash-remote] connected persistent RLXDRAF1 session to {peer_addr} (rails={})",
            client.rails()
        );
        Ok(Self {
            peer_addr,
            client,
            n_past: 0,
            pending_history: Vec::new(),
            pending_notify: None,
            req_inject_calls: 0,
            req_propose_calls: 0,
            req_wire_bytes: 0,
            req_rdma_us: 0.0,
            req_rpc_us: 0.0,
            req_worker_inject_us: 0,
            req_worker_draft_us: 0,
        })
    }

    fn clear_req_counters(&mut self) {
        self.req_inject_calls = 0;
        self.req_propose_calls = 0;
        self.req_wire_bytes = 0;
        self.req_rdma_us = 0.0;
        self.req_rpc_us = 0.0;
        self.req_worker_inject_us = 0;
        self.req_worker_draft_us = 0;
    }

    fn flush_pending_control(&mut self) -> Result<()> {
        if let Some((drafted, accepted)) = self.pending_notify.take() {
            let t0 = Instant::now();
            let (rep, _, _) =
                self.client
                    .send_draf_rpc(DRAF_OP_NOTIFY_ACCEPTED, 0, 0, drafted, accepted, &[], &[])?;
            self.n_past = rep.n_past as usize;
            self.req_rpc_us += t0.elapsed().as_secs_f64() * 1e6;
        }
        if !self.pending_history.is_empty() {
            let toks = std::mem::take(&mut self.pending_history);
            let (_, _, _, ctrl) = encode_draf_propose_ctrl_and_flags(&toks, None);
            let t0 = Instant::now();
            let (rep, _, _) =
                self.client
                    .send_draf_rpc(DRAF_OP_RECORD_HISTORY, 0, 0, 0, 0, &ctrl, &[])?;
            self.n_past = rep.n_past as usize;
            self.req_rpc_us += t0.elapsed().as_secs_f64() * 1e6;
        }
        Ok(())
    }
}

#[cfg(feature = "qwen4exp")]
impl Drop for RdmaRemoteDflashClient {
    fn drop(&mut self) {
        let _ = self
            .client
            .send_draf_rpc(DRAF_OP_CLOSE, 0, 0, 0, 0, &[], &[]);
    }
}

#[cfg(feature = "qwen4exp")]
impl rlx_qwen4exp::dflash::RemoteDflashBackend for RdmaRemoteDflashClient {
    fn n_past(&self) -> usize {
        self.n_past
    }

    fn reset(&mut self) -> Result<()> {
        self.pending_history.clear();
        self.pending_notify = None;
        self.clear_req_counters();
        let (rep, _, _) = self
            .client
            .send_draf_rpc(DRAF_OP_RESET, 0, 0, 0, 0, &[], &[])?;
        self.n_past = rep.n_past as usize;
        Ok(())
    }

    fn skip_past(&mut self, n: usize) -> Result<()> {
        self.flush_pending_control()?;
        let t0 = Instant::now();
        let (rep, _, _) =
            self.client
                .send_draf_rpc(DRAF_OP_SKIP_PAST, 0, n as u64, 0, 0, &[], &[])?;
        self.n_past = rep.n_past as usize;
        self.req_rpc_us += t0.elapsed().as_secs_f64() * 1e6;
        Ok(())
    }

    fn inject_f16(&mut self, rows: usize, tap_dim: usize, f16_bytes: &[u8]) -> Result<()> {
        if rows == 0 || f16_bytes.is_empty() {
            return Ok(());
        }
        self.flush_pending_control()?;
        let t0 = Instant::now();
        let (rep, _, rdma_us) = self.client.send_draf_rpc(
            DRAF_OP_INJECT_F16,
            0,
            0,
            rows as u32,
            tap_dim as u32,
            &[],
            f16_bytes,
        )?;
        self.n_past = rep.n_past as usize;
        self.req_inject_calls += 1;
        self.req_wire_bytes += f16_bytes.len() as u64;
        self.req_rdma_us += rdma_us;
        self.req_rpc_us += t0.elapsed().as_secs_f64() * 1e6;
        self.req_worker_inject_us += rep.worker_inject_us as u64;
        Ok(())
    }

    fn propose(&mut self, anchor: u32) -> Result<Vec<u32>> {
        let hist = std::mem::take(&mut self.pending_history);
        let notify = self.pending_notify.take();
        let (flags, arg1, arg2, ctrl) = encode_draf_propose_ctrl_and_flags(&hist, notify);
        let t0 = Instant::now();
        let (rep, tokens, _) = self.client.send_draf_rpc(
            DRAF_OP_PROPOSE,
            flags,
            anchor as u64,
            arg1,
            arg2,
            &ctrl,
            &[],
        )?;
        self.n_past = rep.n_past as usize;
        self.req_propose_calls += 1;
        self.req_rpc_us += t0.elapsed().as_secs_f64() * 1e6;
        self.req_worker_draft_us += rep.worker_draft_us as u64;
        Ok(tokens)
    }

    fn record_history(&mut self, tokens: &[u32]) {
        self.pending_history.extend_from_slice(tokens);
    }

    fn notify_accepted(&mut self, drafted: usize, accepted: usize) {
        self.pending_notify = Some((drafted as u32, accepted as u32));
    }

    fn inject_and_propose_f16(
        &mut self,
        rows: usize,
        tap_dim: usize,
        f16_bytes: &[u8],
        committed: &[u32],
        drafted: usize,
        accepted: usize,
        next_anchor: u32,
    ) -> Result<Vec<u32>> {
        self.pending_history.extend_from_slice(committed);
        self.pending_notify = None;
        let hist = std::mem::take(&mut self.pending_history);
        let (_, _, _, ctrl) = encode_draf_propose_ctrl_and_flags(&hist, None);
        let t0 = Instant::now();
        let (rep, tokens, rdma_us) = self.client.send_draf_rpc(
            DRAF_OP_INJECT_AND_PROPOSE,
            DRAF_FLAG_HAS_NOTIFY,
            next_anchor as u64,
            drafted as u32,
            accepted as u32,
            &ctrl,
            f16_bytes,
        )?;
        self.n_past = rep.n_past as usize;
        if rows > 0 && !f16_bytes.is_empty() {
            self.req_inject_calls += 1;
            self.req_wire_bytes += f16_bytes.len() as u64;
            let _ = tap_dim;
        }
        self.req_propose_calls += 1;
        self.req_rdma_us += rdma_us;
        self.req_rpc_us += t0.elapsed().as_secs_f64() * 1e6;
        self.req_worker_inject_us += rep.worker_inject_us as u64;
        self.req_worker_draft_us += rep.worker_draft_us as u64;
        Ok(tokens)
    }

    fn log_request_summary(&self) {
        if self.req_inject_calls == 0 && self.req_propose_calls == 0 {
            return;
        }
        eprintln!(
            "[rlx-dflash-remote-prof] peer={} rails={} inject_calls={} propose_calls={} wire_bytes={} rdma_ms={:.3} rpc_ms={:.3} worker_inject_ms={:.3} worker_draft_ms={:.3}",
            self.peer_addr,
            self.client.rails(),
            self.req_inject_calls,
            self.req_propose_calls,
            self.req_wire_bytes,
            self.req_rdma_us / 1e3,
            self.req_rpc_us / 1e3,
            self.req_worker_inject_us as f64 / 1e3,
            self.req_worker_draft_us as f64 / 1e3,
        );
    }
}

#[cfg(feature = "qwen4exp")]
pub fn run_dflash_worker_server(
    bind_addr: &str,
    drafter: std::sync::Mutex<rlx_qwen4exp::dflash::DflashDrafter>,
    cfg: &RdmaConfig,
) -> Result<()> {
    let listener = TcpListener::bind(bind_addr)
        .with_context(|| format!("binding RLXDRAF1 worker on {bind_addr}"))?;
    let max_sessions = std::env::var("RLX_DFLASH_WORKER_SESSIONS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n > 0);
    eprintln!(
        "[rlx-dflash-worker] listening on {bind_addr} (devices={:?}, max_sessions={max_sessions:?})",
        cfg.devices
    );
    let mut handled = 0usize;
    for conn in listener.incoming() {
        let mut stream = conn?;
        let peer = stream.peer_addr().ok();
        let mut guard = drafter
            .lock()
            .map_err(|_| anyhow::anyhow!("RLXDRAF1 drafter mutex poisoned"))?;
        let res = serve_draf_worker_session(
            &mut stream,
            None,
            cfg,
            |op, flags, arg0, arg1, arg2, ctrl, rdma_payload| {
                match op {
                    DRAF_OP_RESET => {
                        guard.reset();
                        Ok((guard.n_past() as u64, Vec::new(), 0, 0))
                    }
                    DRAF_OP_SKIP_PAST => {
                        guard.skip_past(arg0 as usize);
                        Ok((guard.n_past() as u64, Vec::new(), 0, 0))
                    }
                    DRAF_OP_NOTIFY_ACCEPTED => {
                        guard.notify_accepted(arg1 as usize, arg2 as usize);
                        Ok((guard.n_past() as u64, Vec::new(), 0, 0))
                    }
                    DRAF_OP_RECORD_HISTORY => {
                        let toks = decode_u32_le_slice(ctrl)?;
                        if !toks.is_empty() {
                            guard.record_history(&toks);
                        }
                        Ok((guard.n_past() as u64, Vec::new(), 0, 0))
                    }
                    DRAF_OP_INJECT_F16 => {
                        let t0 = Instant::now();
                        let taps = rlx_qwen4exp::dflash::unpack_taps_f16_bytes_to_f32(rdma_payload)?;
                        guard.inject(&taps)?;
                        let inj_us = t0.elapsed().as_micros().min(u32::MAX as u128) as u32;
                        Ok((guard.n_past() as u64, Vec::new(), inj_us, 0))
                    }
                    DRAF_OP_PROPOSE => {
                        let t0 = Instant::now();
                        if !ctrl.is_empty() {
                            let toks = decode_u32_le_slice(ctrl)?;
                            if !toks.is_empty() {
                                guard.record_history(&toks);
                            }
                        }
                        if (flags & DRAF_FLAG_HAS_NOTIFY) != 0 {
                            guard.notify_accepted(arg1 as usize, arg2 as usize);
                        }
                        let (draft, _) = guard.propose(arg0 as u32)?;
                        let draft_us = t0.elapsed().as_micros().min(u32::MAX as u128) as u32;
                        Ok((guard.n_past() as u64, draft, 0, draft_us))
                    }
                    DRAF_OP_INJECT_AND_PROPOSE => {
                        let t_inj = Instant::now();
                        if !rdma_payload.is_empty() {
                            let taps =
                                rlx_qwen4exp::dflash::unpack_taps_f16_bytes_to_f32(rdma_payload)?;
                            guard.inject(&taps)?;
                        }
                        let inj_us = t_inj.elapsed().as_micros().min(u32::MAX as u128) as u32;
                        let t_dr = Instant::now();
                        if !ctrl.is_empty() {
                            let toks = decode_u32_le_slice(ctrl)?;
                            if !toks.is_empty() {
                                guard.record_history(&toks);
                            }
                        }
                        if (flags & DRAF_FLAG_HAS_NOTIFY) != 0 {
                            guard.notify_accepted(arg1 as usize, arg2 as usize);
                        }
                        let (draft, _) = guard.propose(arg0 as u32)?;
                        let draft_us = t_dr.elapsed().as_micros().min(u32::MAX as u128) as u32;
                        Ok((guard.n_past() as u64, draft, inj_us, draft_us))
                    }
                    other => bail!("unsupported RLXDRAF1 op={other}"),
                }
            },
        );
        if let Err(e) = res {
            eprintln!("[rlx-dflash-worker] session from {peer:?} ended with error: {e:#}");
        }
        handled += 1;
        if max_sessions.is_some_and(|m| handled >= m) {
            break;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    #[test]
    fn c_abi_struct_layouts_match_headers() {
        assert_eq!(size_of::<IbvSge>(), 16);
        assert_eq!(size_of::<IbvRecvWr>(), 32);
        assert_eq!(size_of::<IbvSendWr>(), 128);
        assert_eq!(size_of::<IbvWc>(), 48);
        assert_eq!(size_of::<IbvQpInitAttr>(), 64);
        assert_eq!(size_of::<IbvAhAttr>(), 32);
        assert_eq!(size_of::<RdmaCoreQpAttr>(), 144);
        assert_eq!(size_of::<MelonQpAttr>(), 96);

        assert_eq!(offset_of!(IbvWc, wr_id), 0);
        assert_eq!(offset_of!(IbvWc, status), 8);
        assert_eq!(offset_of!(IbvWc, opcode), 12);
        assert_eq!(offset_of!(IbvWc, byte_len), 20);
        assert_eq!(offset_of!(IbvWc, imm_data), 24);

        assert_eq!(offset_of!(IbvSendWr, wr_id), 0);
        assert_eq!(offset_of!(IbvSendWr, next), 8);
        assert_eq!(offset_of!(IbvSendWr, sg_list), 16);
        assert_eq!(offset_of!(IbvSendWr, num_sge), 24);
        assert_eq!(offset_of!(IbvSendWr, opcode), 28);
        assert_eq!(offset_of!(IbvSendWr, send_flags), 32);
        assert_eq!(offset_of!(IbvSendWr, imm_data), 36);
        assert_eq!(offset_of!(IbvSendWr, remote_addr), 40);
        assert_eq!(offset_of!(IbvSendWr, rkey), 48);

        assert_eq!(offset_of!(RdmaCoreQpAttr, path_mtu), 8);
        assert_eq!(offset_of!(RdmaCoreQpAttr, rq_psn), 20);
        assert_eq!(offset_of!(RdmaCoreQpAttr, sq_psn), 24);
        assert_eq!(offset_of!(RdmaCoreQpAttr, dest_qp_num), 28);
        assert_eq!(offset_of!(RdmaCoreQpAttr, qp_access_flags), 32);
        assert_eq!(offset_of!(RdmaCoreQpAttr, ah_attr), 56);
        assert_eq!(offset_of!(RdmaCoreQpAttr, pkey_index), 120);
        assert_eq!(offset_of!(RdmaCoreQpAttr, max_rd_atomic), 126);
        assert_eq!(offset_of!(RdmaCoreQpAttr, max_dest_rd_atomic), 127);
        assert_eq!(offset_of!(RdmaCoreQpAttr, min_rnr_timer), 128);
        assert_eq!(offset_of!(RdmaCoreQpAttr, port_num), 129);
        assert_eq!(offset_of!(RdmaCoreQpAttr, timeout), 130);
        assert_eq!(offset_of!(RdmaCoreQpAttr, retry_cnt), 131);
        assert_eq!(offset_of!(RdmaCoreQpAttr, rnr_retry), 132);

        assert_eq!(offset_of!(MelonQpAttr, rq_psn), 12);
        assert_eq!(offset_of!(MelonQpAttr, sq_psn), 16);
        assert_eq!(offset_of!(MelonQpAttr, dest_qp_num), 20);
        assert_eq!(offset_of!(MelonQpAttr, qp_access_flags), 24);
        assert_eq!(offset_of!(MelonQpAttr, ah_attr), 28);
        assert_eq!(offset_of!(MelonQpAttr, pkey_index), 60);
        assert_eq!(offset_of!(MelonQpAttr, port_num), 62);
    }

    #[test]
    fn plan_rail_stripes_covers_all_bytes_and_aligns() {
        for total in [0usize, 1, 4095, 4096, 8192, 8193, 128 * 1024 + 777] {
            for rails in [1usize, 2, 4] {
                let stripes = plan_rail_stripes(total, rails, TB_PACKET);
                assert_eq!(stripes.len(), rails);
                let mut cursor = 0usize;
                for (i, st) in stripes.iter().enumerate() {
                    assert_eq!(st.rail_index, i);
                    assert_eq!(st.offset, cursor);
                    if i + 1 < rails {
                        assert_eq!(st.len % TB_PACKET, 0);
                    }
                    cursor += st.len;
                }
                assert_eq!(cursor, total);
            }
        }
    }

    #[test]
    fn uc_window_plan_respects_ring_and_mr_budgets() {
        for mr_data in [MR_DATA_BYTES_Q1, MR_DATA_BYTES_Q2] {
            for max_wr in [2048usize, 1024, 512, 256, 64] {
                for slot_kb in [4usize, 64, 256, 1024] {
                    let slot = slot_kb * 1024;
                    let usable_wr = max_wr.min(mr_data / slot);
                    if usable_wr < 3 {
                        continue;
                    }
                    let plan = plan_uc_window(usable_wr, slot, mr_data);
                    assert!(plan.credit_slots >= 1);
                    assert!(2 * plan.credit_slots < usable_wr || usable_wr == 3);
                    assert!(3 * plan.credit_bytes <= mr_data);
                    assert!(plan.credit_bytes >= slot);
                }
            }
        }
        let q1 = plan_uc_window(2048, 4096, MR_DATA_BYTES_Q1);
        assert_eq!(q1.credit_slots, 512);
        assert_eq!(q1.credit_bytes, 2 * 1024 * 1024);

        let q2 = plan_uc_window(1024, 4096, MR_DATA_BYTES_Q2);
        assert_eq!(q2.credit_slots, 256);
        assert_eq!(q2.credit_bytes, 1 * 1024 * 1024);
    }

    #[test]
    fn expand_rail_specs_uses_qp_major_order() {
        let cfg = RdmaConfig {
            devices: vec!["rdma_en2".to_owned(), "rdma_en3".to_owned()],
            qp_mode: RdmaQpMode::Uc,
            gid_indices: vec![1, 2],
            require_rdma: true,
            chunk_kb: 64,
            ..Default::default()
        };
        let specs = expand_rail_specs(&cfg, 2, 4);
        assert_eq!(
            specs,
            vec![
                (Some("rdma_en2".to_owned()), 1),
                (Some("rdma_en3".to_owned()), 2),
                (Some("rdma_en2".to_owned()), 1),
                (Some("rdma_en3".to_owned()), 2),
            ]
        );
    }

    #[test]
    fn coalesce_contiguous_slots_merges_only_contiguous_full_slots() {
        let items = [
            (10usize, 4096usize),
            (11, 4096),
            (12, 4096),
            (14, 4096), // non-contiguous gap
            (15, 2048), // short final packet
            (16, 4096),
        ];
        assert_eq!(coalesce_contiguous_slots(&items, 0, 4096, 65536), (3, 12288));
        assert_eq!(coalesce_contiguous_slots(&items, 0, 4096, 8192), (2, 8192));
        assert_eq!(coalesce_contiguous_slots(&items, 3, 4096, 65536), (1, 4096));
        assert_eq!(coalesce_contiguous_slots(&items, 4, 4096, 65536), (1, 2048));
        assert_eq!(coalesce_contiguous_slots(&items, 4, 4096, 1024), (1, 1024));
    }

    #[test]
    fn credit_ack_drain_count_matches_exact_windows() {
        assert_eq!(ack_count_for_windows(0, 2), 0);
        assert_eq!(ack_count_for_windows(1, 2), 0);
        assert_eq!(ack_count_for_windows(2, 2), 0);
        assert_eq!(ack_count_for_windows(3, 2), 1);
        assert_eq!(ack_count_for_windows(4, 2), 2);
        assert_eq!(ack_count_for_windows(64, 2), 62);
    }

    #[test]
    fn qp_mode_selection_and_parsing() {
        assert_eq!(RdmaQpMode::parse("auto").unwrap(), RdmaQpMode::Auto);
        assert_eq!(RdmaQpMode::parse("RC").unwrap(), RdmaQpMode::Rc);
        assert_eq!(RdmaQpMode::parse("Uc").unwrap(), RdmaQpMode::Uc);
        assert!(RdmaQpMode::parse("ud").is_err());

        assert_eq!(
            select_qp_mode(RdmaQpMode::Auto, "rdma_en2", IBV_LINK_LAYER_THUNDERBOLT),
            RdmaQpMode::Uc
        );
        assert_eq!(
            select_qp_mode(RdmaQpMode::Auto, "usb4_rdma9", 2),
            RdmaQpMode::Uc
        );
        assert_eq!(
            select_qp_mode(RdmaQpMode::Auto, "rocep4s0f0", 2),
            RdmaQpMode::Rc
        );
        assert_eq!(
            select_qp_mode(RdmaQpMode::Rc, "rdma_en2", IBV_LINK_LAYER_THUNDERBOLT),
            RdmaQpMode::Rc
        );
    }

    #[test]
    fn handshake_frame_roundtrip_and_bad_magic_rejected() {
        let req = HandshakeReq {
            op: "push".to_owned(),
            model: "qwen4".to_owned(),
            meta_json: "{\"id\":1}".to_owned(),
            total_bytes: 65536,
            iters: 6,
            qps_per_dev: 2,
            uc_write: false,
            slot_kb: 4,
            backend: "auto".to_owned(),
            aqc: None,
            rails: vec![HandshakeRail {
                qpn: 2320,
                lid: 4,
                gid_hex: "fe800000000000003496eefffeb226cc".to_owned(),
                gid_index: 1,
                qp_mode: RdmaQpMode::Uc,
                remote_addr: 0x1000,
                rkey: 0x42,
                max_msg_sz: 0x100_0000,
                max_recv_wr: 1024,
            }],
        };
        let mut buf = Vec::new();
        write_magic_value(&mut buf, &req.to_json()).unwrap();
        let decoded_val = read_magic_value(&mut buf.as_slice(), None).unwrap();
        let decoded = HandshakeReq::from_json(&decoded_val).unwrap();
        assert_eq!(decoded, req);

        let mut bad = buf.clone();
        bad[0] = b'X';
        assert!(read_magic_value(&mut bad.as_slice(), None).is_err());
    }

    #[test]
    fn nonexistent_device_fails_closed() {
        let cfg = RdmaConfig {
            devices: vec!["nonexistent_rdma_dev_999".to_owned()],
            qp_mode: RdmaQpMode::Uc,
            gid_indices: vec![1],
            require_rdma: true,
            chunk_kb: 64,
            ..Default::default()
        };
        let err = send_snapshot_rdma("127.0.0.1:1", "m", "{}", b"abc", &cfg);
        assert!(err.is_err());
        let p_err = PersistentRdmaClient::connect_with_magic(
            "127.0.0.1:1",
            RLXRDMA2_MAGIC,
            "persistent_push",
            "m",
            &cfg,
        );
        assert!(p_err.is_err());
    }

    #[test]
    fn rlxrdma2_and_rlxdraf1_framing_roundtrips() {
        let val = json!({"op": "persistent_push", "model": "qwen4"});
        let mut buf = Vec::new();
        write_tagged_json(&mut buf, RLXRDMA2_MAGIC, &val).unwrap();
        let dec = read_tagged_json(&mut buf.as_slice(), RLXRDMA2_MAGIC, None).unwrap();
        assert_eq!(dec, val);
        assert!(read_tagged_json(&mut buf.as_slice(), RLXRDMA1_MAGIC, None).is_err());

        let hdr = DrafRpcHeader {
            op: DRAF_OP_INJECT_F16,
            flags: 1,
            arg1: 8,
            arg2: 10240,
            ctrl_len: 16,
            arg0: 42,
            rdma_bytes: 163_840,
        };
        assert_eq!(DrafRpcHeader::decode(&hdr.encode()), hdr);

        let rep = DrafRpcReply {
            status: 0,
            count: 7,
            n_past: 1050,
            worker_inject_us: 410,
            worker_draft_us: 1850,
        };
        assert_eq!(DrafRpcReply::decode(&rep.encode()), rep);

        let rcp = RdmaPushReceipt {
            ok: true,
            session_id: "rdma2-1".to_owned(),
            error: String::new(),
            transport: "rdma".to_owned(),
            fallback_count: 0,
            rails: 2,
            bytes: 23_332_645,
            transfer_ms: 8.54,
            import_ms: 3.12,
            persistent_qp: true,
            qp_reused: true,
        };
        let parsed = RdmaPushReceipt::from_json(&rcp.to_json());
        assert!(parsed.persistent_qp);
        assert!(parsed.qp_reused);
        assert_eq!(parsed.fallback_count, 0);
        assert_eq!(parsed.rails, 2);

        let (flags, d, a, ctrl) = encode_draf_propose_ctrl_and_flags(&[11, 22, 33], Some((7, 5)));
        assert_eq!(flags, DRAF_FLAG_HAS_NOTIFY);
        assert_eq!((d, a), (7, 5));
        assert_eq!(decode_u32_le_slice(&ctrl).unwrap(), vec![11, 22, 33]);
        assert!(decode_u32_le_slice(&[1, 2, 3]).is_err());
        assert_eq!(
            parse_rlxrdma_host_port("rlxrdma://127.0.0.1:18325/qwen4exp").unwrap(),
            "127.0.0.1:18325"
        );
        assert!(parse_rlxrdma_host_port("rlxrdma://missingport").is_err());
        assert!(should_inline_draf_ctrl(4064, 4096));
        assert!(!should_inline_draf_ctrl(5492, 4096));

        let hdr_frame = encode_len_json_frame(&val).unwrap();
        assert_eq!(decode_len_json_frame(&hdr_frame).unwrap(), val);
        let big_err = RdmaPushReceipt {
            error: "E".repeat(8192),
            ..rcp
        };
        let bounded = encode_push_receipt_ack_frame(&big_err, ACK_SLOT_BYTES).unwrap();
        assert!(bounded.len() <= ACK_SLOT_BYTES);
        let parsed_big = RdmaPushReceipt::from_json(&decode_len_json_frame(&bounded).unwrap());
        assert!(parsed_big.persistent_qp);
        assert!(parsed_big.qp_reused);
        assert!(!parsed_big.error.is_empty());
    }

    #[test]
    fn aqc_and_draf_packed_roundtrips() {
        assert_eq!(RdmaBackend::parse("aqc-softroce").unwrap(), RdmaBackend::AqcSoftRoce);
        assert_eq!(RdmaBackend::parse("tcp").unwrap(), RdmaBackend::Tcp);

        let coords = AqcHandshakeCoords {
            platform: "macos".to_owned(),
            device: "en0".to_owned(),
            qpn: 0x16601,
            psn: 0x4001,
            rkey: 0xdeadbeef,
            vaddr: 0x1000_0000,
            mac: "a4:fc:14:0c:6e:55".to_owned(),
            ip6: "fe80::8c:ee81:ea81:c64b".to_owned(),
            gid_hex: "fe80000000000000008cee81ea81c64b".to_owned(),
            mtu: 1024,
        };
        let req = HandshakeReq {
            op: "bench".to_owned(),
            model: "bench".to_owned(),
            meta_json: "{}".to_owned(),
            total_bytes: 65536,
            iters: 6,
            qps_per_dev: 1,
            uc_write: false,
            slot_kb: 4,
            rails: Vec::new(),
            backend: "aqc-softroce".to_owned(),
            aqc: Some(coords.clone()),
        };
        let decoded_req = HandshakeReq::from_json(&req.to_json()).unwrap();
        assert_eq!(decoded_req, req);

        let resp = HandshakeResp {
            ok: true,
            error: String::new(),
            rails: Vec::new(),
            backend: "aqc-softroce".to_owned(),
            aqc: Some(coords),
        };
        let decoded_resp = HandshakeResp::from_json(&resp.to_json()).unwrap();
        assert_eq!(decoded_resp, resp);

        let packed_req =
            pack_draf_req_bytes(DRAF_OP_PROPOSE, DRAF_FLAG_HAS_NOTIFY, 42, 7, 5, b"ctrl", b"pay")
                .unwrap();
        let (hdr, ctrl, pay) = unpack_draf_req_bytes(&packed_req).unwrap();
        assert_eq!(hdr.op, DRAF_OP_PROPOSE);
        assert_eq!(hdr.arg0, 42);
        assert_eq!((hdr.arg1, hdr.arg2), (7, 5));
        assert_eq!(ctrl, b"ctrl");
        assert_eq!(pay, b"pay");

        let rep = DrafRpcReply {
            status: 0,
            count: 2,
            n_past: 99,
            worker_inject_us: 120,
            worker_draft_us: 340,
        };
        let mut tok_bytes = Vec::new();
        tok_bytes.extend_from_slice(&123u32.to_le_bytes());
        tok_bytes.extend_from_slice(&456u32.to_le_bytes());
        let packed_rep = pack_draf_reply_bytes(&rep, &tok_bytes);
        let (dec_rep, dec_toks) = unpack_draf_reply_bytes(&packed_rep, DRAF_OP_PROPOSE).unwrap();
        assert_eq!(dec_rep, rep);
        assert_eq!(dec_toks, vec![123, 456]);
    }
}
