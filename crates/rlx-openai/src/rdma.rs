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
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier};
use std::time::Instant;

pub const RLXRDMA1_MAGIC: &[u8; 8] = b"RLXRDMA1";

pub const TB_PACKET: usize = 4096;
pub const TB_RECV_RING: usize = 1024;
pub const TB_SEND_MR_BYTES: usize = 4 * 1024 * 1024;
pub const TB_WINDOW_BYTES: usize = 2 * 1024 * 1024; // 512 x 4 KiB slots = half the 1024-slot ring
pub const RC_MR_BYTES: usize = 16 * 1024 * 1024;
pub const RC_SEG_BYTES: usize = 4 * 1024 * 1024;

const IBV_QPT_RC: u32 = 2;
const IBV_QPT_UC: u32 = 3;

const IBV_MTU_1024: u32 = 3;
const IBV_MTU_4096: u32 = 5;

const IBV_QPS_INIT: u32 = 1;
const IBV_QPS_RTR: u32 = 2;
const IBV_QPS_RTS: u32 = 3;

const IBV_ACCESS_LOCAL_WRITE: i32 = 1;
const IBV_ACCESS_REMOTE_WRITE: i32 = 1 << 1;

const IBV_WR_RDMA_WRITE: u32 = 0;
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
    pub devices: Vec<String>,
    pub qp_mode: RdmaQpMode,
    pub gid_indices: Vec<u8>,
    pub require_rdma: bool,
    pub chunk_kb: usize,
}

impl Default for RdmaConfig {
    fn default() -> Self {
        let env_devs = std::env::var("RLX_RDMA_DEVICE").unwrap_or_default();
        let devices = parse_device_csv(&env_devs);
        let default_gid = if cfg!(target_os = "macos") { 1 } else { 2 };
        let chunk_kb = std::env::var("RLX_RDMA_CHUNK_KB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(64);
        Self {
            devices,
            qp_mode: RdmaQpMode::Auto,
            gid_indices: vec![default_gid],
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
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HandshakeReq {
    pub op: String,
    pub model: String,
    pub meta_json: String,
    pub total_bytes: usize,
    pub rails: Vec<HandshakeRail>,
}

impl HandshakeReq {
    fn to_json(&self) -> Value {
        json!({
            "op": self.op,
            "model": self.model,
            "meta_json": self.meta_json,
            "total_bytes": self.total_bytes,
            "rails": self.rails.iter().map(HandshakeRail::to_json).collect::<Vec<_>>(),
        })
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
        Ok(Self {
            op: v.get("op").and_then(Value::as_str).context("handshake.op")?.to_owned(),
            model: v.get("model").and_then(Value::as_str).unwrap_or("").to_owned(),
            meta_json: v.get("meta_json").and_then(Value::as_str).unwrap_or("{}").to_owned(),
            total_bytes: v.get("total_bytes").and_then(Value::as_u64).context("handshake.total_bytes")?
                as usize,
            rails,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HandshakeResp {
    pub ok: bool,
    pub error: String,
    pub rails: Vec<HandshakeRail>,
}

impl HandshakeResp {
    fn to_json(&self) -> Value {
        json!({
            "ok": self.ok,
            "error": self.error,
            "rails": self.rails.iter().map(HandshakeRail::to_json).collect::<Vec<_>>(),
        })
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
        Ok(Self {
            ok: v.get("ok").and_then(Value::as_bool).unwrap_or(false),
            error: v.get("error").and_then(Value::as_str).unwrap_or("").to_owned(),
            rails,
        })
    }
}

pub fn write_magic_value<W: Write>(w: &mut W, val: &Value) -> Result<()> {
    let body = serde_json::to_vec(val)?;
    let len_u32 = u32::try_from(body.len()).context("handshake JSON exceeds 4 GiB")?;
    w.write_all(RLXRDMA1_MAGIC)?;
    w.write_all(&len_u32.to_le_bytes())?;
    w.write_all(&body)?;
    w.flush()?;
    Ok(())
}

pub fn read_magic_value<R: Read>(r: &mut R, prefetched_magic: Option<[u8; 8]>) -> Result<Value> {
    let magic = match prefetched_magic {
        Some(m) => m,
        None => {
            let mut m = [0u8; 8];
            r.read_exact(&mut m).context("reading RLXRDMA1 magic")?;
            m
        }
    };
    if &magic != RLXRDMA1_MAGIC {
        bail!("invalid RLXRDMA1 magic: {magic:?}");
    }
    let mut len_buf = [0u8; 4];
    r.read_exact(&mut len_buf).context("reading RLXRDMA1 frame length")?;
    let len = u32::from_le_bytes(len_buf) as usize;
    if len == 0 || len > 16 * 1024 * 1024 {
        bail!("invalid RLXRDMA1 frame length: {len}");
    }
    let mut body = vec![0u8; len];
    r.read_exact(&mut body).context("reading RLXRDMA1 frame body")?;
    serde_json::from_slice(&body).context("decoding RLXRDMA1 JSON")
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
    ctx: *mut c_void,
    pd: *mut c_void,
    cq: *mut c_void,
    qp: *mut c_void,
    qpn: u32,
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
            if !self.cq.is_null() {
                let _ = (self.lib.destroy_cq)(self.cq);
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
        mr_bytes: usize,
    ) -> Result<Self> {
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
        let cq = unsafe { (lib.create_cq)(ctx, 2048, ptr::null_mut(), ptr::null_mut(), 0) };
        if pd.is_null() || cq.is_null() {
            unsafe {
                if !cq.is_null() {
                    let _ = (lib.destroy_cq)(cq);
                }
                if !pd.is_null() {
                    let _ = (lib.dealloc_pd)(pd);
                }
                (lib.close_device)(ctx);
            }
            bail!("failed to allocate PD/CQ on {chosen_name:?}");
        }

        let mut max_recv_wr = if qp_mode == RdmaQpMode::Uc {
            TB_RECV_RING
        } else {
            64
        };
        let mut qp: *mut c_void = ptr::null_mut();
        for &try_recv_wr in &[max_recv_wr, 512, 256, 64] {
            let mut ia = IbvQpInitAttr::default();
            ia.send_cq = cq;
            ia.recv_cq = cq;
            ia.qp_type = if qp_mode == RdmaQpMode::Uc {
                IBV_QPT_UC
            } else {
                IBV_QPT_RC
            };
            ia.cap = IbvQpCap {
                max_send_wr: 256,
                max_recv_wr: try_recv_wr as u32,
                max_send_sge: 1,
                max_recv_sge: 1,
                max_inline_data: 0,
            };
            qp = unsafe { (lib.create_qp)(pd, &mut ia) };
            if !qp.is_null() {
                max_recv_wr = try_recv_wr;
                break;
            }
        }
        if qp.is_null() {
            unsafe {
                let _ = (lib.destroy_cq)(cq);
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
            ctx,
            pd,
            cq,
            qp,
            qpn,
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

    fn post_uc_recv_slots(&self, slots: &[usize]) -> Result<()> {
        if slots.is_empty() {
            return Ok(());
        }
        let mr = self.mr.as_ref().context("missing UC recv MR")?;
        let base_addr = mr.buf.as_ptr_u64();
        let lkey = mr.lkey;
        let mut sges = Vec::with_capacity(slots.len());
        let mut wrs = Vec::with_capacity(slots.len());
        for &slot in slots {
            sges.push(IbvSge {
                addr: base_addr + (slot * TB_PACKET) as u64,
                length: TB_PACKET as u32,
                lkey,
            });
        }
        for (idx, &slot) in slots.iter().enumerate() {
            wrs.push(IbvRecvWr {
                wr_id: slot as u64,
                next: ptr::null_mut(),
                sg_list: &mut sges[idx] as *mut IbvSge,
                num_sge: 1,
                _pad: 0,
            });
        }
        for i in 0..wrs.len().saturating_sub(1) {
            wrs[i].next = &mut wrs[i + 1] as *mut IbvRecvWr;
        }
        let mut bad: *mut IbvRecvWr = ptr::null_mut();
        let rc = unsafe { self.lib.post_recv(self.qp, wrs.as_mut_ptr(), &mut bad) };
        if rc != 0 {
            let os = std::io::Error::last_os_error();
            bail!("ibv_post_recv(batch={}) failed rc={rc} os={os}", slots.len());
        }
        Ok(())
    }

}

fn uc_send_slice(
    ep: &mut RdmaEndpoint,
    src: &[u8],
    chunk_bytes: usize,
) -> Result<()> {
    if src.is_empty() {
        return Ok(());
    }
    let mr = ep.mr.as_mut().context("missing UC send MR")?;
    if src.len() > mr.buf.len {
        bail!("UC window {} exceeds send MR {}", src.len(), mr.buf.len);
    }
    mr.buf.as_mut_slice()[..src.len()].copy_from_slice(src);
    let base_addr = mr.buf.as_ptr_u64();
    let lkey = mr.lkey;
    let max_chunk = chunk_bytes.clamp(TB_PACKET, 65536);

    let mut offsets = Vec::new();
    let mut off = 0usize;
    while off < src.len() {
        let len = (src.len() - off).min(max_chunk);
        offsets.push((off, len));
        off += len;
    }

    let mut inflight_wrs = 0usize;
    let mut pending_signaled = 0usize;
    let mut wc = [IbvWc::default(); 32];
    let total_wrs = offsets.len();

    for (idx, &(w_off, w_len)) in offsets.iter().enumerate() {
        let signaled = (idx % 4 == 3) || (idx + 1 == total_wrs);
        let mut sge = IbvSge {
            addr: base_addr + w_off as u64,
            length: w_len as u32,
            lkey,
        };
        let mut wr = IbvSendWr {
            wr_id: idx as u64,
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
            bail!("ibv_post_send(UC wr={idx}, len={w_len}) failed rc={rc} os={os}");
        }
        inflight_wrs += 1;
        if signaled {
            pending_signaled += 1;
        }
        while inflight_wrs >= 16 || (idx + 1 == total_wrs && pending_signaled > 0) {
            let n = unsafe { ep.lib.poll_cq(ep.cq, 32, wc.as_mut_ptr()) };
            if n < 0 {
                bail!("ibv_poll_cq(UC TX) failed rc={n}");
            }
            if n > 0 {
                for item in &wc[..n as usize] {
                    if item.status != IBV_WC_SUCCESS {
                        bail!(
                            "UC TX CQE error status={} wr_id={} vendor_err={}",
                            item.status,
                            item.wr_id,
                            item.vendor_err
                        );
                    }
                    pending_signaled = pending_signaled.saturating_sub(1);
                    inflight_wrs = inflight_wrs.saturating_sub(4);
                }
            } else {
                std::hint::spin_loop();
            }
        }
    }
    Ok(())
}

fn uc_recv_slice(ep: &mut RdmaEndpoint, dst: &mut [u8]) -> Result<()> {
    if dst.is_empty() {
        return Ok(());
    }
    let mut received = 0usize;
    let mut wc = [IbvWc::default(); 32];
    let mut refill = Vec::with_capacity(64);

    while received < dst.len() {
        let n = unsafe { ep.lib.poll_cq(ep.cq, 32, wc.as_mut_ptr()) };
        if n < 0 {
            bail!("ibv_poll_cq(UC RX) failed rc={n}");
        }
        if n == 0 {
            std::hint::spin_loop();
            continue;
        }
        {
            let mr = ep.mr.as_ref().context("missing UC recv MR")?;
            let ring_slice = unsafe { std::slice::from_raw_parts(mr.buf.ptr, mr.buf.len) };
            for item in &wc[..n as usize] {
                let valid = item.status == IBV_WC_SUCCESS
                    || (item.status == IBV_WC_LOC_LEN_ERR && item.byte_len == TB_PACKET as u32);
                if !valid {
                    bail!(
                        "UC RX CQE error status={} byte_len={} wr_id={} vendor_err={}",
                        item.status,
                        item.byte_len,
                        item.wr_id,
                        item.vendor_err
                    );
                }
                let blen = item.byte_len as usize;
                let slot = item.wr_id as usize;
                if slot >= ep.max_recv_wr || blen == 0 || blen > TB_PACKET {
                    bail!("invalid UC RX slot={slot} byte_len={blen}");
                }
                let rem = dst.len() - received;
                let take = blen.min(rem);
                let src_start = slot * TB_PACKET;
                dst[received..received + take]
                    .copy_from_slice(&ring_slice[src_start..src_start + take]);
                received += take;
                refill.push(slot);
            }
        }
        if refill.len() >= 32 || received >= dst.len() {
            ep.post_uc_recv_slots(&refill)?;
            refill.clear();
        }
    }
    if !refill.is_empty() {
        ep.post_uc_recv_slots(&refill)?;
    }
    Ok(())
}

fn rc_post_recv_token(ep: &RdmaEndpoint, wr_id: u64) -> Result<()> {
    let mr = ep.mr.as_ref().context("missing RC MR")?;
    let mut sge = IbvSge {
        addr: mr.buf.as_ptr_u64(),
        length: 4,
        lkey: mr.lkey,
    };
    let mut wr = IbvRecvWr {
        wr_id,
        next: ptr::null_mut(),
        sg_list: &mut sge as *mut IbvSge,
        num_sge: 1,
        _pad: 0,
    };
    let mut bad: *mut IbvRecvWr = ptr::null_mut();
    let rc = unsafe { ep.lib.post_recv(ep.qp, &mut wr, &mut bad) };
    if rc != 0 {
        bail!("ibv_post_recv(RC) failed rc={rc}");
    }
    Ok(())
}

fn rc_send_slice(
    ep: &mut RdmaEndpoint,
    src: &[u8],
    remote_addr: u64,
    rkey: u32,
    seq: u32,
) -> Result<()> {
    if src.is_empty() {
        return Ok(());
    }
    let mr = ep.mr.as_mut().context("missing RC send MR")?;
    if src.len() > mr.buf.len {
        bail!("RC window {} exceeds MR {}", src.len(), mr.buf.len);
    }
    mr.buf.as_mut_slice()[..src.len()].copy_from_slice(src);
    let base_local = mr.buf.as_ptr_u64();
    let lkey = mr.lkey;

    let mut segs = Vec::new();
    let mut off = 0usize;
    while off < src.len() {
        let len = (src.len() - off).min(RC_SEG_BYTES);
        segs.push((off, len));
        off += len;
    }

    let mut sges = Vec::with_capacity(segs.len());
    let mut wrs = Vec::with_capacity(segs.len());
    for (idx, &(s_off, s_len)) in segs.iter().enumerate() {
        let is_last = idx + 1 == segs.len();
        sges.push(IbvSge {
            addr: base_local + s_off as u64,
            length: s_len as u32,
            lkey,
        });
        let mut wr = IbvSendWr {
            wr_id: (u64::from(seq) << 16) | idx as u64,
            next: ptr::null_mut(),
            sg_list: ptr::null_mut(),
            num_sge: 1,
            opcode: if is_last {
                IBV_WR_RDMA_WRITE_WITH_IMM
            } else {
                IBV_WR_RDMA_WRITE
            },
            send_flags: if is_last { IBV_SEND_SIGNALED } else { 0 },
            imm_data: if is_last { seq.to_be() } else { 0 },
            remote_addr: remote_addr + s_off as u64,
            rkey,
            _tail: [0u8; 76],
        };
        if is_last && s_len == 0 {
            wr.num_sge = 0;
        }
        wrs.push(wr);
    }
    for i in 0..wrs.len() {
        wrs[i].sg_list = &mut sges[i] as *mut IbvSge;
        if i + 1 < wrs.len() {
            wrs[i].next = &mut wrs[i + 1] as *mut IbvSendWr;
        }
    }

    let mut bad: *mut IbvSendWr = ptr::null_mut();
    let rc = unsafe { ep.lib.post_send(ep.qp, wrs.as_mut_ptr(), &mut bad) };
    if rc != 0 {
        bail!("ibv_post_send(RC WRITE_WITH_IMM) failed rc={rc}");
    }
    let mut wc = IbvWc::default();
    loop {
        let n = unsafe { ep.lib.poll_cq(ep.cq, 1, &mut wc) };
        if n < 0 {
            bail!("ibv_poll_cq(RC TX) failed rc={n}");
        }
        if n > 0 {
            if wc.status != IBV_WC_SUCCESS {
                bail!("RC TX CQE error status={} vendor_err={}", wc.status, wc.vendor_err);
            }
            break;
        }
        std::hint::spin_loop();
    }
    Ok(())
}

fn rc_recv_slice(ep: &mut RdmaEndpoint, dst: &mut [u8], expected_seq: u32) -> Result<()> {
    if dst.is_empty() {
        return Ok(());
    }
    let mut wc = IbvWc::default();
    loop {
        let n = unsafe { ep.lib.poll_cq(ep.cq, 1, &mut wc) };
        if n < 0 {
            bail!("ibv_poll_cq(RC RX) failed rc={n}");
        }
        if n > 0 {
            if wc.status != IBV_WC_SUCCESS {
                bail!("RC RX CQE error status={} vendor_err={}", wc.status, wc.vendor_err);
            }
            if wc.opcode != IBV_WC_RECV_RDMA_WITH_IMM {
                bail!("RC RX unexpected CQE opcode={}", wc.opcode);
            }
            let got_seq = u32::from_be(wc.imm_data);
            if got_seq != expected_seq {
                bail!("RC RX seq mismatch: expected {expected_seq}, got {got_seq}");
            }
            let mr = ep.mr.as_ref().context("missing RC recv MR")?;
            let src_slice = unsafe { std::slice::from_raw_parts(mr.buf.ptr, dst.len()) };
            dst.copy_from_slice(src_slice);
            rc_post_recv_token(ep, u64::from(expected_seq) + 1)?;
            return Ok(());
        }
        std::hint::spin_loop();
    }
}

fn open_rail_endpoints(cfg: &RdmaConfig, rail_count: Option<usize>) -> Result<(Arc<VerbsLib>, Vec<RdmaEndpoint>)> {
    let lib = VerbsLib::open(&cfg.devices)?;
    let count = rail_count.unwrap_or_else(|| cfg.devices.len().max(1));
    if !cfg.devices.is_empty() && cfg.devices.len() != count {
        bail!(
            "RDMA rail count mismatch: local configured {} device(s) {:?}, peer expects {count}",
            cfg.devices.len(),
            cfg.devices
        );
    }
    let mut eps = Vec::with_capacity(count);
    for i in 0..count {
        let want = cfg.devices.get(i).map(String::as_str);
        let probe_mode = cfg.qp_mode;
        // Pick MR size from selected mode after checking link_layer/device name.
        let preliminary_uc = match probe_mode {
            RdmaQpMode::Uc => true,
            RdmaQpMode::Rc => false,
            RdmaQpMode::Auto => want
                .map(|d| d.starts_with("rdma_en") || d.starts_with("usb4_rdma"))
                .unwrap_or(cfg!(target_os = "macos")),
        };
        let mr_bytes = if preliminary_uc {
            TB_SEND_MR_BYTES.max(TB_RECV_RING * TB_PACKET)
        } else {
            RC_MR_BYTES
        };
        let ep = RdmaEndpoint::open(
            Arc::clone(&lib),
            want,
            probe_mode,
            cfg.gid_for_rail(i),
            mr_bytes,
        )?;
        eps.push(ep);
    }
    Ok((lib, eps))
}

fn window_size_for_ep(ep: &RdmaEndpoint) -> usize {
    if ep.qp_mode == RdmaQpMode::Uc {
        TB_WINDOW_BYTES.min((ep.max_recv_wr / 2).max(16) * TB_PACKET)
    } else {
        RC_MR_BYTES
    }
}

fn transfer_client_stripes(
    stream: &mut TcpStream,
    endpoints: &mut [RdmaEndpoint],
    peer_rails: &[HandshakeRail],
    payload: &[u8],
    chunk_kb: usize,
) -> Result<()> {
    if payload.is_empty() {
        let mut ready = [0u8; 1];
        stream.read_exact(&mut ready)?;
        if ready[0] != b'R' {
            bail!("expected RDMA READY 'R', got {:?}", ready[0]);
        }
        return Ok(());
    }
    let n = endpoints.len();
    let stripes = plan_rail_stripes(payload.len(), n, TB_PACKET);
    let win = endpoints
        .iter()
        .map(window_size_for_ep)
        .min()
        .unwrap_or(TB_WINDOW_BYTES);
    let max_rounds = stripes
        .iter()
        .map(|s| if s.len == 0 { 0 } else { (s.len + win - 1) / win })
        .max()
        .unwrap_or(0);

    let mut ready = [0u8; 1];
    stream.read_exact(&mut ready).context("waiting for RDMA server READY")?;
    if ready[0] != b'R' {
        bail!("expected RDMA READY 'R', got {:?}", ready[0]);
    }

    let chunk_bytes = chunk_kb * 1024;
    let barrier = Barrier::new(n);
    let aborted = AtomicBool::new(false);
    let stream_mu = std::sync::Mutex::new(stream);

    std::thread::scope(|s| -> Result<()> {
        let mut handles = Vec::with_capacity(n);
        for (r, (ep, stripe)) in endpoints.iter_mut().zip(stripes.iter()).enumerate() {
            let stripe_slice = &payload[stripe.offset..stripe.offset + stripe.len];
            let peer = &peer_rails[r];
            let barrier_ref = &barrier;
            let aborted_ref = &aborted;
            let stream_ref = &stream_mu;
            handles.push(s.spawn(move || -> Result<()> {
                for round in 0..max_rounds {
                    let start = round * win;
                    if start < stripe_slice.len() && !aborted_ref.load(Ordering::Relaxed) {
                        let end = (start + win).min(stripe_slice.len());
                        let sub = &stripe_slice[start..end];
                        let res = if ep.qp_mode == RdmaQpMode::Uc {
                            let cap = if peer.max_msg_sz > 0 {
                                chunk_bytes.min(peer.max_msg_sz as usize)
                            } else {
                                chunk_bytes
                            };
                            uc_send_slice(ep, sub, cap)
                        } else {
                            rc_send_slice(ep, sub, peer.remote_addr, peer.rkey, round as u32)
                        };
                        if let Err(e) = res {
                            aborted_ref.store(true, Ordering::Relaxed);
                            barrier_ref.wait();
                            return Err(e);
                        }
                    }
                    barrier_ref.wait();
                    if r == 0 {
                        if aborted_ref.load(Ordering::Relaxed) {
                            return Ok(());
                        }
                        let mut ack = [0u8; 1];
                        let mut guard = stream_ref.lock().unwrap();
                        guard
                            .read_exact(&mut ack)
                            .with_context(|| format!("waiting for RDMA round {round} credit ack"))?;
                        if ack[0] != b'A' {
                            aborted_ref.store(true, Ordering::Relaxed);
                            barrier_ref.wait();
                            bail!("expected RDMA credit ack 'A', got {:?}", ack[0]);
                        }
                    }
                    barrier_ref.wait();
                    if aborted_ref.load(Ordering::Relaxed) {
                        return Ok(());
                    }
                }
                Ok(())
            }));
        }
        for h in handles {
            h.join().map_err(|_| anyhow::anyhow!("RDMA client worker thread panicked"))??;
        }
        Ok(())
    })?;

    Ok(())
}

fn transfer_server_stripes(
    stream: &mut TcpStream,
    endpoints: &mut [RdmaEndpoint],
    total_bytes: usize,
) -> Result<Vec<u8>> {
    if total_bytes == 0 {
        stream.write_all(b"R")?;
        stream.flush()?;
        return Ok(Vec::new());
    }
    let n = endpoints.len();
    let stripes = plan_rail_stripes(total_bytes, n, TB_PACKET);
    let win = endpoints
        .iter()
        .map(window_size_for_ep)
        .min()
        .unwrap_or(TB_WINDOW_BYTES);
    let max_rounds = stripes
        .iter()
        .map(|s| if s.len == 0 { 0 } else { (s.len + win - 1) / win })
        .max()
        .unwrap_or(0);

    // Post initial receive WRs AFTER QPs are in RTS, before signaling READY.
    for (r, ep) in endpoints.iter().enumerate() {
        if stripes[r].len == 0 {
            continue;
        }
        if ep.qp_mode == RdmaQpMode::Uc {
            let all_slots: Vec<usize> = (0..ep.max_recv_wr).collect();
            ep.post_uc_recv_slots(&all_slots)?;
        } else {
            rc_post_recv_token(ep, 1)?;
        }
    }
    stream.write_all(b"R")?;
    stream.flush()?;

    let mut out = vec![0u8; total_bytes];
    let out_ptr = out.as_mut_ptr() as usize;
    let barrier = Barrier::new(n);
    let aborted = AtomicBool::new(false);
    let stream_mu = std::sync::Mutex::new(stream);

    std::thread::scope(|s| -> Result<()> {
        let mut handles = Vec::with_capacity(n);
        for (r, (ep, stripe)) in endpoints.iter_mut().zip(stripes.iter()).enumerate() {
            let dst_slice = unsafe {
                std::slice::from_raw_parts_mut((out_ptr + stripe.offset) as *mut u8, stripe.len)
            };
            let barrier_ref = &barrier;
            let aborted_ref = &aborted;
            let stream_ref = &stream_mu;
            handles.push(s.spawn(move || -> Result<()> {
                for round in 0..max_rounds {
                    let start = round * win;
                    if start < dst_slice.len() && !aborted_ref.load(Ordering::Relaxed) {
                        let end = (start + win).min(dst_slice.len());
                        let sub = &mut dst_slice[start..end];
                        let res = if ep.qp_mode == RdmaQpMode::Uc {
                            uc_recv_slice(ep, sub)
                        } else {
                            rc_recv_slice(ep, sub, round as u32)
                        };
                        if let Err(e) = res {
                            aborted_ref.store(true, Ordering::Relaxed);
                            barrier_ref.wait();
                            return Err(e);
                        }
                    }
                    barrier_ref.wait();
                    if r == 0 {
                        if aborted_ref.load(Ordering::Relaxed) {
                            return Ok(());
                        }
                        let mut guard = stream_ref.lock().unwrap();
                        guard.write_all(b"A")?;
                        guard.flush()?;
                    }
                    barrier_ref.wait();
                    if aborted_ref.load(Ordering::Relaxed) {
                        return Ok(());
                    }
                }
                Ok(())
            }));
        }
        for h in handles {
            h.join().map_err(|_| anyhow::anyhow!("RDMA server worker thread panicked"))??;
        }
        Ok(())
    })?;

    Ok(out)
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
        }
    }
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

    let (_lib, mut eps) = open_rail_endpoints(cfg, None)?;
    let req = HandshakeReq {
        op: "push".to_owned(),
        model: model.to_owned(),
        meta_json: meta_json.to_owned(),
        total_bytes: payload.len(),
        rails: eps.iter().map(RdmaEndpoint::handshake_info).collect(),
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

    let t0 = Instant::now();
    transfer_client_stripes(&mut stream, &mut eps, &resp.rails, payload, cfg.chunk_kb)?;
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

pub fn receive_rdma_request(
    stream: &mut TcpStream,
    prefetched_magic: Option<[u8; 8]>,
    cfg: &RdmaConfig,
) -> Result<ServerRdmaPayload> {
    let _ = stream.set_nodelay(true);
    let req_val = read_magic_value(stream, prefetched_magic)?;
    let req = HandshakeReq::from_json(&req_val)?;
    let open_res = open_rail_endpoints(cfg, Some(req.rails.len()));
    let (_lib, mut eps) = match open_res {
        Ok(pair) => pair,
        Err(e) => {
            let err_resp = HandshakeResp {
                ok: false,
                error: format!("{e:#}"),
                rails: Vec::new(),
            };
            let _ = write_magic_value(stream, &err_resp.to_json());
            return Err(e);
        }
    };
    for (ep, peer) in eps.iter().zip(req.rails.iter()) {
        if let Err(e) = ep.connect(peer) {
            let err_resp = HandshakeResp {
                ok: false,
                error: format!("{e:#}"),
                rails: Vec::new(),
            };
            let _ = write_magic_value(stream, &err_resp.to_json());
            return Err(e);
        }
    }
    let resp = HandshakeResp {
        ok: true,
        error: String::new(),
        rails: eps.iter().map(RdmaEndpoint::handshake_info).collect(),
    };
    write_magic_value(stream, &resp.to_json())?;

    let t0 = Instant::now();
    let payload = transfer_server_stripes(stream, &mut eps, req.total_bytes)?;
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
    let body = serde_json::to_vec(&receipt.to_json())?;
    let len = u32::try_from(body.len())?;
    w.write_all(&len.to_le_bytes())?;
    w.write_all(&body)?;
    w.flush()?;
    Ok(())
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
    pub rails: usize,
    pub bytes: usize,
    pub warmup_iters: usize,
    pub timed_iters: usize,
    pub checksum_ok: bool,
    pub iterations_gbps: Vec<f64>,
    pub median_gbps: f64,
    pub max_gbps: f64,
    pub median_ms: f64,
}

impl RdmaBenchReceipt {
    pub fn to_json(&self) -> Value {
        json!({
            "transport": self.transport,
            "fallback_count": self.fallback_count,
            "devices_client": self.devices_client,
            "devices_server": self.devices_server,
            "qp_mode": self.qp_mode,
            "rails": self.rails,
            "bytes": self.bytes,
            "warmup_iters": self.warmup_iters,
            "timed_iters": self.timed_iters,
            "checksum_ok": self.checksum_ok,
            "iterations_gbps": self.iterations_gbps,
            "median_gbps": self.median_gbps,
            "max_gbps": self.max_gbps,
            "median_ms": self.median_ms,
        })
    }
}

pub fn run_rdma_bench_server(bind_addr: &str, cfg: &RdmaConfig) -> Result<()> {
    let listener = TcpListener::bind(bind_addr)
        .with_context(|| format!("binding RDMA bench server on {bind_addr}"))?;
    eprintln!("rlx-openai rdma bench server listening on {bind_addr}");
    for conn in listener.incoming() {
        let mut stream = conn?;
        let srv = receive_rdma_request(&mut stream, None, cfg)?;
        let digest = fnv1a_64(&srv.payload);
        let devices: Vec<String> = if cfg.devices.is_empty() {
            vec!["auto".to_owned()]
        } else {
            cfg.devices.clone()
        };
        let ack = json!({
            "ok": true,
            "fnv1a": digest,
            "bytes": srv.payload.len(),
            "transfer_ms": srv.transfer_ms,
            "devices": devices,
            "qp_mode": srv
                .req
                .rails
                .first()
                .map(|r| r.qp_mode.as_str().to_owned())
                .unwrap_or_else(|| cfg.qp_mode.as_str().to_owned()),
            "rails": srv.rails,
        });
        let body = serde_json::to_vec(&ack)?;
        stream.write_all(&(body.len() as u32).to_le_bytes())?;
        stream.write_all(&body)?;
        stream.flush()?;
    }
    Ok(())
}

pub fn run_rdma_bench_client(
    peer_addr: &str,
    bench_mb: usize,
    cfg: &RdmaConfig,
) -> Result<RdmaBenchReceipt> {
    let bytes = bench_mb.max(1) * 1024 * 1024;
    let mut payload = vec![0u8; bytes];
    for (i, b) in payload.iter_mut().enumerate() {
        *b = ((i.wrapping_mul(131)) ^ (i >> 8) ^ 0x5a) as u8;
    }
    let expected_digest = fnv1a_64(&payload);

    let warmup_iters = 1usize;
    let timed_iters = 5usize;
    let mut iters_gbps = Vec::with_capacity(timed_iters);
    let mut iters_ms = Vec::with_capacity(timed_iters);
    let mut server_devs = Vec::new();
    let mut resolved_mode = cfg.qp_mode.as_str().to_owned();
    let mut resolved_rails = cfg.devices.len().max(1);
    let checksum_ok = true;

    for iter in 0..(warmup_iters + timed_iters) {
        let mut stream = TcpStream::connect(peer_addr)
            .with_context(|| format!("connecting RDMA bench client to {peer_addr}"))?;
        stream.set_nodelay(true)?;
        let (_lib, mut eps) = open_rail_endpoints(cfg, None)?;
        let req = HandshakeReq {
            op: "bench".to_owned(),
            model: "bench".to_owned(),
            meta_json: "{}".to_owned(),
            total_bytes: payload.len(),
            rails: eps.iter().map(RdmaEndpoint::handshake_info).collect(),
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
        resolved_mode = eps
            .first()
            .map(|e| e.qp_mode.as_str().to_owned())
            .unwrap_or_else(|| "uc".to_owned());
        resolved_rails = eps.len();

        let t0 = Instant::now();
        transfer_client_stripes(&mut stream, &mut eps, &resp.rails, &payload, cfg.chunk_kb)?;
        let elapsed_s = t0.elapsed().as_secs_f64();

        let mut len_buf = [0u8; 4];
        stream.read_exact(&mut len_buf)?;
        let ack_len = u32::from_le_bytes(len_buf) as usize;
        let mut ack_buf = vec![0u8; ack_len];
        stream.read_exact(&mut ack_buf)?;
        let ack: Value = serde_json::from_slice(&ack_buf)?;
        let ack_ok = ack.get("ok").and_then(Value::as_bool).unwrap_or(false);
        let ack_fnv = ack.get("fnv1a").and_then(Value::as_u64).unwrap_or(0);
        let ack_bytes = ack.get("bytes").and_then(Value::as_u64).unwrap_or(0) as usize;
        if !ack_ok || ack_fnv != expected_digest || ack_bytes != bytes {
            bail!(
                "RDMA bench checksum/size mismatch on iter {iter}: expected ({bytes}, 0x{expected_digest:016x}), got ({ack_bytes}, 0x{ack_fnv:016x})"
            );
        }
        server_devs = ack
            .get("devices")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(ToOwned::to_owned)
                    .collect()
            })
            .unwrap_or_default();
        if iter >= warmup_iters {
            let gbps = (bytes as f64 * 8.0) / elapsed_s / 1e9;
            iters_gbps.push((gbps * 1000.0).round() / 1000.0);
            iters_ms.push((elapsed_s * 1000.0 * 1000.0).round() / 1000.0);
        }
    }

    let mut sorted_gbps = iters_gbps.clone();
    sorted_gbps.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mut sorted_ms = iters_ms.clone();
    sorted_ms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    let receipt = RdmaBenchReceipt {
        transport: "rdma",
        fallback_count: 0,
        devices_client: if cfg.devices.is_empty() {
            vec!["auto".to_owned()]
        } else {
            cfg.devices.clone()
        },
        devices_server: server_devs,
        qp_mode: resolved_mode,
        rails: resolved_rails,
        bytes,
        warmup_iters,
        timed_iters,
        checksum_ok,
        iterations_gbps: iters_gbps,
        median_gbps: sorted_gbps[sorted_gbps.len() / 2],
        max_gbps: *sorted_gbps.last().unwrap_or(&0.0),
        median_ms: sorted_ms[sorted_ms.len() / 2],
    };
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
            rails: vec![HandshakeRail {
                qpn: 2320,
                lid: 4,
                gid_hex: "fe800000000000003496eefffeb226cc".to_owned(),
                gid_index: 1,
                qp_mode: RdmaQpMode::Uc,
                remote_addr: 0x1000,
                rkey: 0x42,
                max_msg_sz: 0x100_0000,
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
        };
        let err = send_snapshot_rdma("127.0.0.1:1", "m", "{}", b"abc", &cfg);
        assert!(err.is_err());
    }
}
