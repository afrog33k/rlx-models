//! Dynamic `dlopen` bindings and bidirectional link wrapper for Apple Silicon
//! AQC113 Ring-1 poll-mode RoCEv2 (`libaqc_roce.dylib`) and Linux `libibverbs`
//! peer (`libibv_roce_peer.so`), ABI version 2.
//!
//! Kept self-contained inside `rlx-openai` (mirroring `rlx_driver::aqc_softroce`
//! and `VerbsLib` in `rdma.rs`) so `rlx-models` builds cleanly standalone against
//! `crates.io` `rlx-driver = "^0.2.20"` as well as patched `../rlx`.

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::fmt;
use std::net::Ipv6Addr;
use std::path::Path;
use std::process::Command;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

pub const AQC_ROCE_ABI_VERSION: u32 = 2;

pub const AQC_ERR_IO: i32 = -5;
pub const AQC_ERR_AGAIN: i32 = -11;
pub const AQC_ERR_PARAM: i32 = -22;
pub const AQC_ERR_PROTO: i32 = -71;
pub const AQC_ERR_OVERFLOW: i32 = -75;
pub const AQC_ERR_TIMEOUT: i32 = -110;

pub const AQC_MSG_MAX_PAYLOAD: usize = 7 * 1024 * 1024;
pub const AQC_SAFE_CHUNK_BYTES: usize = 6 * 1024 * 1024;

pub const DEFAULT_SIDECAR_Q: u32 = 1;
pub const DEFAULT_KEEP_L0_NS: u64 = 9000;
pub const DEFAULT_ROCE_MTU: u32 = 1024;

const TAG_FRAME_SINGLE: u32 = 1;
const TAG_CHUNK_FIRST: u32 = 2;
const TAG_CHUNK_CONT: u32 = 3;
const TAG_CHUNK_LAST: u32 = 4;
const TAG_CHUNK_ACK: u32 = 5;
const TAG_STREAM_FOLLOWS: u32 = 6;

#[cfg(target_os = "macos")]
const DLOPEN_FLAGS: c_int = 0x2 | 0x4; // RTLD_NOW | RTLD_LOCAL
#[cfg(not(target_os = "macos"))]
const DLOPEN_FLAGS: c_int = 0x2; // RTLD_NOW

const SIGINT: c_int = 2;
const SIGTERM: c_int = 15;

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
    fn dlerror() -> *const c_char;
    fn signal(sig: c_int, handler: usize) -> usize;
    fn raise(sig: c_int) -> c_int;
}

static EMERGENCY_CLOSE_FN: AtomicUsize = AtomicUsize::new(0);
static SIGNAL_HOOK_INSTALLED: AtomicBool = AtomicBool::new(false);

extern "C" fn emergency_signal_handler(sig: c_int) {
    let fn_addr = EMERGENCY_CLOSE_FN.load(Ordering::Acquire);
    if fn_addr != 0 {
        let f = unsafe { std::mem::transmute::<usize, unsafe extern "C" fn()>(fn_addr) };
        unsafe { f() };
    }
    unsafe {
        let _ = signal(sig, 0); // SIG_DFL
        let _ = raise(sig);
    }
}

fn register_emergency_close_hook(fn_ptr: unsafe extern "C" fn()) {
    EMERGENCY_CLOSE_FN.store(fn_ptr as usize, Ordering::Release);
    if !SIGNAL_HOOK_INSTALLED.swap(true, Ordering::AcqRel) {
        let addr = emergency_signal_handler as *const () as usize;
        unsafe {
            let _ = signal(SIGINT, addr);
            let _ = signal(SIGTERM, addr);
        }
    }
}

/// Selected RDMA backend implementation (`--rdma-backend` / `RLX_RDMA_BACKEND`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RdmaBackend {
    #[default]
    Auto,
    Verbs,
    AqcSoftRoce,
    Tcp,
}

impl RdmaBackend {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "verbs" | "ibverbs" | "rdma" => Ok(Self::Verbs),
            "aqc-softroce" | "aqc_softroce" | "aqc" | "softroce" => Ok(Self::AqcSoftRoce),
            "tcp" => Ok(Self::Tcp),
            other => Err(format!(
                "unsupported --rdma-backend {other:?}; expected auto, verbs, aqc-softroce, or tcp"
            )),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Verbs => "verbs",
            Self::AqcSoftRoce => "aqc-softroce",
            Self::Tcp => "tcp",
        }
    }
}

/// Negative status codes returned by ABI v2 `aqc-softroce` calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AqcError {
    Io,
    Again,
    Param,
    Proto,
    Overflow,
    Timeout,
    Unknown(i32),
}

impl AqcError {
    pub fn from_code(code: i32) -> Self {
        match code {
            AQC_ERR_IO => Self::Io,
            AQC_ERR_AGAIN => Self::Again,
            AQC_ERR_PARAM => Self::Param,
            AQC_ERR_PROTO => Self::Proto,
            AQC_ERR_OVERFLOW => Self::Overflow,
            AQC_ERR_TIMEOUT => Self::Timeout,
            other => Self::Unknown(other),
        }
    }
}

impl fmt::Display for AqcError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io => write!(f, "AQC_ERR_IO ({AQC_ERR_IO})"),
            Self::Again => write!(f, "AQC_ERR_AGAIN ({AQC_ERR_AGAIN})"),
            Self::Param => write!(f, "AQC_ERR_PARAM ({AQC_ERR_PARAM})"),
            Self::Proto => write!(f, "AQC_ERR_PROTO ({AQC_ERR_PROTO})"),
            Self::Overflow => write!(f, "AQC_ERR_OVERFLOW ({AQC_ERR_OVERFLOW})"),
            Self::Timeout => write!(f, "AQC_ERR_TIMEOUT ({AQC_ERR_TIMEOUT})"),
            Self::Unknown(c) => write!(f, "AQC_ERR_UNKNOWN ({c})"),
        }
    }
}

impl std::error::Error for AqcError {}

unsafe fn load_sym<T: Copy>(handle: *mut c_void, name: &str) -> Result<T, String> {
    let cname = CString::new(name).map_err(|e| format!("CString({name}): {e}"))?;
    let sym = unsafe { dlsym(handle, cname.as_ptr()) };
    if sym.is_null() {
        return Err(format!("dlsym({name:?}) failed: symbol not found"));
    }
    Ok(unsafe { std::mem::transmute_copy(&sym) })
}

fn open_first_library(candidates: &[String], label: &str) -> Result<(*mut c_void, String), String> {
    let mut errors = Vec::new();
    for path in candidates {
        let Ok(cpath) = CString::new(path.as_str()) else {
            continue;
        };
        let h = unsafe { dlopen(cpath.as_ptr(), DLOPEN_FLAGS) };
        if !h.is_null() {
            return Ok((h, path.clone()));
        }
        let err = unsafe {
            let p = dlerror();
            if p.is_null() {
                "dlopen failed".to_string()
            } else {
                CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        };
        errors.push(format!("{path}: {err}"));
    }
    Err(format!(
        "failed to load {label} from any candidate path: {}",
        errors.join("; ")
    ))
}

type FnAqcAbiVersion = unsafe extern "C" fn() -> u32;
type FnAqcEmergencyCloseAll = unsafe extern "C" fn();
type FnAqcOpen = unsafe extern "C" fn(
    u32,
    *const c_char,
    *const c_char,
    *const c_char,
    *const c_char,
    u32,
    u32,
    u32,
    u32,
    u32,
    u64,
    u64,
) -> *mut c_void;
type FnAqcSetMtu = unsafe extern "C" fn(*mut c_void, u32) -> c_int;
type FnAqcSendMsg = unsafe extern "C" fn(*mut c_void, u64, u32, *const c_void, u32) -> c_int;
type FnAqcRecvMsg =
    unsafe extern "C" fn(*mut c_void, u64, *mut u32, *mut c_void, u32, u32) -> c_int;
type FnAqcRecvStream =
    unsafe extern "C" fn(*mut c_void, u64, *mut u32, *mut c_void, u64, u32) -> i64;
type FnAqcClose = unsafe extern "C" fn(*mut c_void);

struct AqcRoceLib {
    handle: *mut c_void,
    path: String,
    #[allow(dead_code)]
    emergency_close_all: FnAqcEmergencyCloseAll,
    open: FnAqcOpen,
    set_mtu: FnAqcSetMtu,
    send_msg: FnAqcSendMsg,
    recv_msg: FnAqcRecvMsg,
    recv_stream: FnAqcRecvStream,
    close: FnAqcClose,
}

unsafe impl Send for AqcRoceLib {}
unsafe impl Sync for AqcRoceLib {}

impl Drop for AqcRoceLib {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                let _ = dlclose(self.handle);
            }
            self.handle = ptr::null_mut();
        }
    }
}

impl AqcRoceLib {
    fn load() -> Result<Arc<Self>, String> {
        let mut cands = Vec::new();
        if let Ok(p) = std::env::var("RLX_AQC_ROCE_LIB")
            && !p.trim().is_empty()
        {
            cands.push(p.trim().to_owned());
        }
        cands.extend([
            "/Users/reckon/projects/ron/aqc-softroce/rocev2/libaqc_roce.dylib".to_owned(),
            "./libaqc_roce.dylib".to_owned(),
            "libaqc_roce.dylib".to_owned(),
        ]);
        let (handle, path) = open_first_library(&cands, "libaqc_roce.dylib")?;
        let res = (|| unsafe {
            let abi_fn: FnAqcAbiVersion = load_sym(handle, "aqc_roce_abi_version")?;
            let ver = abi_fn();
            if ver != AQC_ROCE_ABI_VERSION {
                return Err(format!(
                    "libaqc_roce ABI mismatch at {path}: expected {AQC_ROCE_ABI_VERSION}, got {ver}"
                ));
            }
            let emergency_close_all: FnAqcEmergencyCloseAll =
                load_sym(handle, "aqc_roce_emergency_close_all")?;
            let open: FnAqcOpen = load_sym(handle, "aqc_roce_open")?;
            let set_mtu: FnAqcSetMtu = load_sym(handle, "aqc_roce_set_mtu")?;
            let send_msg: FnAqcSendMsg = load_sym(handle, "aqc_roce_send_msg")?;
            let recv_msg: FnAqcRecvMsg = load_sym(handle, "aqc_roce_recv_msg")?;
            let recv_stream: FnAqcRecvStream = load_sym(handle, "aqc_roce_recv_stream")?;
            let close: FnAqcClose = load_sym(handle, "aqc_roce_close")?;
            register_emergency_close_hook(emergency_close_all);
            Ok(Arc::new(Self {
                handle,
                path,
                emergency_close_all,
                open,
                set_mtu,
                send_msg,
                recv_msg,
                recv_stream,
                close,
            }))
        })();
        if res.is_err() {
            unsafe {
                let _ = dlclose(handle);
            }
        }
        res
    }
}

#[derive(Debug, Clone)]
pub struct AqcOpenParams {
    pub sidecar_q: u32,
    pub src_mac: String,
    pub dst_mac: String,
    pub local_ip6: String,
    pub peer_ip6: String,
    pub local_qpn: u32,
    pub local_psn: u32,
    pub remote_qpn: u32,
    pub remote_psn: u32,
    pub remote_rkey: u32,
    pub remote_vaddr: u64,
    pub keep_l0_ns: u64,
    pub mtu: u32,
}

struct AqcRoceInner {
    lib: Arc<AqcRoceLib>,
    ctx: *mut c_void,
}

unsafe impl Send for AqcRoceInner {}

impl Drop for AqcRoceInner {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            unsafe { (self.lib.close)(self.ctx) };
            self.ctx = ptr::null_mut();
        }
    }
}

pub struct AqcRoceClient {
    inner: Mutex<AqcRoceInner>,
    lib_path: String,
}

impl AqcRoceClient {
    pub fn open(params: &AqcOpenParams) -> Result<Self, String> {
        let lib = AqcRoceLib::load()?;
        let src_mac = CString::new(params.src_mac.as_str()).map_err(|e| format!("{e}"))?;
        let dst_mac = CString::new(params.dst_mac.as_str()).map_err(|e| format!("{e}"))?;
        let local_ip6 = CString::new(params.local_ip6.as_str()).map_err(|e| format!("{e}"))?;
        let peer_ip6 = CString::new(params.peer_ip6.as_str()).map_err(|e| format!("{e}"))?;

        let ctx = unsafe {
            (lib.open)(
                params.sidecar_q,
                src_mac.as_ptr(),
                dst_mac.as_ptr(),
                local_ip6.as_ptr(),
                peer_ip6.as_ptr(),
                params.local_qpn,
                params.local_psn,
                params.remote_qpn,
                params.remote_psn,
                params.remote_rkey,
                params.remote_vaddr,
                params.keep_l0_ns,
            )
        };
        if ctx.is_null() {
            return Err(format!(
                "aqc_roce_open failed via {} (check root/sudo and AqcDirectRing.kext)",
                lib.path
            ));
        }
        let lib_path = lib.path.clone();
        let inner = AqcRoceInner { lib, ctx };
        if params.mtu != DEFAULT_ROCE_MTU {
            let rc = unsafe { (inner.lib.set_mtu)(inner.ctx, params.mtu) };
            if rc != 0 {
                return Err(format!(
                    "aqc_roce_set_mtu({}) failed: {}",
                    params.mtu,
                    AqcError::from_code(rc)
                ));
            }
        }
        Ok(Self {
            inner: Mutex::new(inner),
            lib_path,
        })
    }

    pub fn lib_path(&self) -> &str {
        &self.lib_path
    }

    pub fn send_msg(&self, seq: u64, tag: u32, buf: &[u8]) -> Result<(), AqcError> {
        let len_u32 = u32::try_from(buf.len()).map_err(|_| AqcError::Param)?;
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let ptr = if buf.is_empty() {
            ptr::null()
        } else {
            buf.as_ptr().cast::<c_void>()
        };
        let rc = unsafe { (g.lib.send_msg)(g.ctx, seq, tag, ptr, len_u32) };
        if rc == 0 {
            Ok(())
        } else {
            Err(AqcError::from_code(rc))
        }
    }

    pub fn recv_msg(
        &self,
        expected_seq: u64,
        dst: &mut [u8],
        timeout_ms: u32,
    ) -> Result<(usize, u32), AqcError> {
        let cap_u32 = u32::try_from(dst.len()).map_err(|_| AqcError::Param)?;
        let mut out_tag: u32 = 0;
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let ptr = if dst.is_empty() {
            ptr::null_mut()
        } else {
            dst.as_mut_ptr().cast::<c_void>()
        };
        let rc = unsafe {
            (g.lib.recv_msg)(
                g.ctx,
                expected_seq,
                &mut out_tag,
                ptr,
                cap_u32,
                timeout_ms,
            )
        };
        if rc >= 0 {
            Ok((rc as usize, out_tag))
        } else {
            Err(AqcError::from_code(rc))
        }
    }

    pub fn recv_stream_into(
        &self,
        expected_seq: u64,
        dst: &mut [u8],
        timeout_ms: u32,
    ) -> Result<(usize, u32), AqcError> {
        let mut out_tag: u32 = 0;
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let ptr = if dst.is_empty() {
            ptr::null_mut()
        } else {
            dst.as_mut_ptr().cast::<c_void>()
        };
        let rc = unsafe {
            (g.lib.recv_stream)(
                g.ctx,
                expected_seq,
                &mut out_tag,
                ptr,
                dst.len() as u64,
                timeout_ms,
            )
        };
        if rc >= 0 {
            Ok((rc as usize, out_tag))
        } else {
            Err(AqcError::from_code(rc as i32))
        }
    }
}

type FnPeerAbiVersion = unsafe extern "C" fn() -> u32;
type FnPeerFindGid = unsafe extern "C" fn(*const c_char) -> c_int;
type FnPeerOpen = unsafe extern "C" fn(*const c_char, c_int, c_int) -> *mut c_void;
type FnPeerU32 = unsafe extern "C" fn(*const c_void) -> u32;
type FnPeerU64 = unsafe extern "C" fn(*const c_void) -> u64;
type FnPeerGid = unsafe extern "C" fn(*const c_void) -> *const c_char;
type FnPeerGidIdx = unsafe extern "C" fn(*const c_void) -> c_int;
type FnPeerConnect = unsafe extern "C" fn(*mut c_void, u32, u32, *const c_char) -> c_int;
type FnPeerRecvMsg =
    unsafe extern "C" fn(*mut c_void, u64, *mut u32, *mut c_void, u32, u32) -> c_int;
type FnPeerSendMsg = unsafe extern "C" fn(*mut c_void, u64, u32, *const c_void, u32) -> c_int;
type FnPeerSendStream = unsafe extern "C" fn(*mut c_void, u64, u32, *const c_void, u64) -> c_int;
type FnPeerClose = unsafe extern "C" fn(*mut c_void);

struct IbvPeerLib {
    handle: *mut c_void,
    path: String,
    find_gid: FnPeerFindGid,
    open: FnPeerOpen,
    qpn: FnPeerU32,
    psn: FnPeerU32,
    rkey: FnPeerU32,
    vaddr: FnPeerU64,
    gid: FnPeerGid,
    gid_index: FnPeerGidIdx,
    connect: FnPeerConnect,
    recv_msg: FnPeerRecvMsg,
    send_msg: FnPeerSendMsg,
    send_stream: FnPeerSendStream,
    close: FnPeerClose,
}

unsafe impl Send for IbvPeerLib {}
unsafe impl Sync for IbvPeerLib {}

impl Drop for IbvPeerLib {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                let _ = dlclose(self.handle);
            }
            self.handle = ptr::null_mut();
        }
    }
}

impl IbvPeerLib {
    fn load() -> Result<Arc<Self>, String> {
        let mut cands = Vec::new();
        if let Ok(p) = std::env::var("RLX_AQC_ROCE_LIB")
            && !p.trim().is_empty()
        {
            cands.push(p.trim().to_owned());
        }
        cands.extend([
            "/mnt/nvme/build/aqc-softroce/libibv_roce_peer.so".to_owned(),
            "/srv/horde-ssd/aqc-softroce/libibv_roce_peer.so".to_owned(),
            "./libibv_roce_peer.so".to_owned(),
            "libibv_roce_peer.so".to_owned(),
        ]);
        let (handle, path) = open_first_library(&cands, "libibv_roce_peer.so")?;
        let res = (|| unsafe {
            let abi_fn: FnPeerAbiVersion = load_sym(handle, "ibv_peer_abi_version")?;
            let ver = abi_fn();
            if ver != AQC_ROCE_ABI_VERSION {
                return Err(format!(
                    "libibv_roce_peer ABI mismatch at {path}: expected {AQC_ROCE_ABI_VERSION}, got {ver}"
                ));
            }
            Ok(Arc::new(Self {
                handle,
                path,
                find_gid: load_sym(handle, "ibv_peer_find_rocev2_ll_gid")?,
                open: load_sym(handle, "ibv_peer_open")?,
                qpn: load_sym(handle, "ibv_peer_qpn")?,
                psn: load_sym(handle, "ibv_peer_psn")?,
                rkey: load_sym(handle, "ibv_peer_rkey")?,
                vaddr: load_sym(handle, "ibv_peer_vaddr")?,
                gid: load_sym(handle, "ibv_peer_gid")?,
                gid_index: load_sym(handle, "ibv_peer_gid_index")?,
                connect: load_sym(handle, "ibv_peer_connect")?,
                recv_msg: load_sym(handle, "ibv_peer_recv_msg")?,
                send_msg: load_sym(handle, "ibv_peer_send_msg")?,
                send_stream: load_sym(handle, "ibv_peer_send_stream")?,
                close: load_sym(handle, "ibv_peer_close")?,
            }))
        })();
        if res.is_err() {
            unsafe {
                let _ = dlclose(handle);
            }
        }
        res
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IbvPeerInfo {
    pub qpn: u32,
    pub psn: u32,
    pub rkey: u32,
    pub vaddr: u64,
    pub gid_hex: String,
    pub gid_index: i32,
}

struct IbvPeerInner {
    lib: Arc<IbvPeerLib>,
    peer: *mut c_void,
}

unsafe impl Send for IbvPeerInner {}

impl Drop for IbvPeerInner {
    fn drop(&mut self) {
        if !self.peer.is_null() {
            unsafe { (self.lib.close)(self.peer) };
            self.peer = ptr::null_mut();
        }
    }
}

pub struct IbvRocePeer {
    inner: Mutex<IbvPeerInner>,
    info: IbvPeerInfo,
    lib_path: String,
}

impl IbvRocePeer {
    pub fn find_rocev2_ll_gid(dev_name: &str) -> Result<i32, String> {
        let lib = IbvPeerLib::load()?;
        let cdev = CString::new(dev_name).map_err(|e| format!("{e}"))?;
        let rc = unsafe { (lib.find_gid)(cdev.as_ptr()) };
        if rc >= 0 {
            Ok(rc)
        } else {
            Err(format!(
                "ibv_peer_find_rocev2_ll_gid({dev_name}) failed: {}",
                AqcError::from_code(rc)
            ))
        }
    }

    pub fn open(dev_name: &str, gid_idx: i32, mtu: i32) -> Result<Self, String> {
        let lib = IbvPeerLib::load()?;
        let cdev = CString::new(dev_name).map_err(|e| format!("{e}"))?;
        let peer = unsafe { (lib.open)(cdev.as_ptr(), gid_idx, mtu) };
        if peer.is_null() {
            return Err(format!(
                "ibv_peer_open({dev_name}, gid_idx={gid_idx}, mtu={mtu}) failed via {}",
                lib.path
            ));
        }
        let info = unsafe {
            let gid_ptr = (lib.gid)(peer);
            let gid_hex = if gid_ptr.is_null() {
                String::new()
            } else {
                CStr::from_ptr(gid_ptr).to_string_lossy().into_owned()
            };
            IbvPeerInfo {
                qpn: (lib.qpn)(peer),
                psn: (lib.psn)(peer),
                rkey: (lib.rkey)(peer),
                vaddr: (lib.vaddr)(peer),
                gid_hex,
                gid_index: (lib.gid_index)(peer),
            }
        };
        let lib_path = lib.path.clone();
        Ok(Self {
            inner: Mutex::new(IbvPeerInner { lib, peer }),
            info,
            lib_path,
        })
    }

    pub fn info(&self) -> &IbvPeerInfo {
        &self.info
    }

    pub fn lib_path(&self) -> &str {
        &self.lib_path
    }

    pub fn connect(&self, rem_qpn: u32, rem_psn: u32, rem_gid_hex: &str) -> Result<(), AqcError> {
        let cgid = CString::new(rem_gid_hex).map_err(|_| AqcError::Param)?;
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let rc = unsafe { (g.lib.connect)(g.peer, rem_qpn, rem_psn, cgid.as_ptr()) };
        if rc == 0 {
            Ok(())
        } else {
            Err(AqcError::from_code(rc))
        }
    }

    pub fn recv_msg(
        &self,
        expected_seq: u64,
        dst: &mut [u8],
        timeout_ms: u32,
    ) -> Result<(usize, u32), AqcError> {
        let cap_u32 = u32::try_from(dst.len()).map_err(|_| AqcError::Param)?;
        let mut out_tag: u32 = 0;
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let ptr = if dst.is_empty() {
            ptr::null_mut()
        } else {
            dst.as_mut_ptr().cast::<c_void>()
        };
        let rc = unsafe {
            (g.lib.recv_msg)(
                g.peer,
                expected_seq,
                &mut out_tag,
                ptr,
                cap_u32,
                timeout_ms,
            )
        };
        if rc >= 0 {
            Ok((rc as usize, out_tag))
        } else {
            Err(AqcError::from_code(rc))
        }
    }

    pub fn send_msg(&self, seq: u64, tag: u32, src: &[u8]) -> Result<(), AqcError> {
        let len_u32 = u32::try_from(src.len()).map_err(|_| AqcError::Param)?;
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let ptr = if src.is_empty() {
            ptr::null()
        } else {
            src.as_ptr().cast::<c_void>()
        };
        let rc = unsafe { (g.lib.send_msg)(g.peer, seq, tag, ptr, len_u32) };
        if rc == 0 {
            Ok(())
        } else {
            Err(AqcError::from_code(rc))
        }
    }

    pub fn send_stream(&self, seq: u64, tag: u32, src: &[u8]) -> Result<(), AqcError> {
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let ptr = if src.is_empty() {
            ptr::null()
        } else {
            src.as_ptr().cast::<c_void>()
        };
        let rc = unsafe { (g.lib.send_stream)(g.peer, seq, tag, ptr, src.len() as u64) };
        if rc == 0 {
            Ok(())
        } else {
            Err(AqcError::from_code(rc))
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalAqcCoords {
    pub iface: String,
    pub mac: String,
    pub ip6_ll: String,
    pub gid_hex: String,
}

pub fn ipv6_to_gid_hex(ip6: &str) -> Result<String, String> {
    let bare = ip6.split('%').next().unwrap_or("").trim();
    let addr: Ipv6Addr = bare
        .parse()
        .map_err(|e| format!("invalid IPv6 address {ip6:?}: {e}"))?;
    let mut out = String::with_capacity(32);
    for b in addr.octets() {
        use std::fmt::Write as _;
        let _ = write!(out, "{b:02x}");
    }
    Ok(out)
}

pub fn gid_hex_to_ipv6(gid_hex: &str) -> Result<String, String> {
    let clean = gid_hex.trim();
    if clean.len() != 32 {
        return Err(format!(
            "gid_hex must be 32 hex chars (got len {})",
            clean.len()
        ));
    }
    let mut octets = [0u8; 16];
    for (i, slot) in octets.iter_mut().enumerate() {
        *slot = u8::from_str_radix(&clean[i * 2..i * 2 + 2], 16)
            .map_err(|e| format!("invalid gid_hex at byte {i}: {e}"))?;
    }
    Ok(Ipv6Addr::from(octets).to_string())
}

pub fn parse_ifconfig_coords(iface: &str, text: &str) -> Result<LocalAqcCoords, String> {
    let mut mac: Option<String> = None;
    let mut ip6_ll: Option<String> = None;
    for raw in text.lines() {
        let line = raw.trim();
        if let Some(rest) = line.strip_prefix("ether ") {
            let token = rest.split_whitespace().next().unwrap_or("").trim();
            if !token.is_empty() {
                mac = Some(token.to_ascii_lowercase());
            }
        } else if let Some(rest) = line.strip_prefix("inet6 ") {
            let token = rest.split_whitespace().next().unwrap_or("").trim();
            let bare = token.split('%').next().unwrap_or("");
            if bare.starts_with("fe80:") && ip6_ll.is_none() {
                ip6_ll = Some(bare.to_owned());
            }
        }
    }
    let mac = mac.ok_or_else(|| format!("ifconfig {iface}: missing `ether` MAC address"))?;
    let ip6_ll = ip6_ll
        .ok_or_else(|| format!("ifconfig {iface}: missing link-local `inet6 fe80::` address"))?;
    let gid_hex = ipv6_to_gid_hex(&ip6_ll)?;
    Ok(LocalAqcCoords {
        iface: iface.to_owned(),
        mac,
        ip6_ll,
        gid_hex,
    })
}

pub fn discover_macos_coords(iface: Option<&str>) -> Result<LocalAqcCoords, String> {
    let iface_owned = match iface {
        Some(s) if !s.trim().is_empty() => s.trim().to_owned(),
        _ => std::env::var("RLX_AQC_ROCE_IFACE")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "en0".to_owned()),
    };
    let out = Command::new("ifconfig")
        .arg(&iface_owned)
        .output()
        .map_err(|e| format!("running ifconfig {iface_owned}: {e}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!(
            "ifconfig {iface_owned} failed ({}): {stderr}",
            out.status
        ));
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    parse_ifconfig_coords(&iface_owned, &stdout)
}

pub fn discover_linux_netdev_and_mac(dev_name: &str) -> Result<(String, String), String> {
    let netdev = if let Ok(over) = std::env::var("RLX_AQC_ROCE_IFACE")
        && !over.trim().is_empty()
    {
        over.trim().to_owned()
    } else {
        let net_dir = Path::new("/sys/class/infiniband")
            .join(dev_name)
            .join("device/net");
        let entries = std::fs::read_dir(&net_dir)
            .map_err(|e| format!("reading {}: {e}", net_dir.display()))?;
        let mut found = None;
        for entry in entries.flatten() {
            if let Some(name) = entry.file_name().to_str() {
                found = Some(name.to_owned());
                break;
            }
        }
        found.ok_or_else(|| {
            format!(
                "no network interface found under {} for RDMA device {dev_name}",
                net_dir.display()
            )
        })?
    };
    let addr_path = Path::new("/sys/class/net").join(&netdev).join("address");
    let mac = std::fs::read_to_string(&addr_path)
        .map_err(|e| format!("reading {}: {e}", addr_path.display()))?
        .trim()
        .to_ascii_lowercase();
    Ok((netdev, mac))
}

pub fn discover_linux_rocev2_dev() -> Result<String, String> {
    let ib_dir = Path::new("/sys/class/infiniband");
    let mut names: Vec<String> = std::fs::read_dir(ib_dir)
        .map_err(|e| format!("reading /sys/class/infiniband: {e}"))?
        .flatten()
        .filter_map(|e| e.file_name().into_string().ok())
        .collect();
    names.sort();
    for name in &names {
        if IbvRocePeer::find_rocev2_ll_gid(name).is_ok() {
            return Ok(name.clone());
        }
    }
    Err(format!(
        "no Linux RoCEv2 device with active fe80:: link-local GID found (checked: {names:?})"
    ))
}

pub fn prime_linux_ipv6_ndp(netdev: &str, peer_ip6: &str) -> Result<(), String> {
    let bare = peer_ip6.split('%').next().unwrap_or("").trim();
    if !bare.starts_with("fe80:") {
        return Err(format!("expected link-local IPv6 for NDP prime, got {peer_ip6:?}"));
    }
    let out = Command::new("ping")
        .args(["-6", "-c", "2", "-W", "1", "-I", netdev, bare])
        .output()
        .map_err(|e| format!("running ping -6 -I {netdev} {bare}: {e}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!(
            "IPv6 NDP prime failed on {netdev} -> {bare} ({}): {stderr}",
            out.status
        ));
    }
    Ok(())
}

pub enum AqcEndpoint {
    Mac(AqcRoceClient),
    Linux(IbvRocePeer),
}

pub fn plan_mac_to_linux_chunks(len: usize) -> Vec<(u32, usize, usize)> {
    if len <= AQC_SAFE_CHUNK_BYTES {
        return vec![(TAG_FRAME_SINGLE, 0, len)];
    }
    let mut out = Vec::new();
    let mut off = 0usize;
    let mut idx = 0usize;
    while off < len {
        let end = (off + AQC_SAFE_CHUNK_BYTES).min(len);
        let tag = if idx == 0 {
            TAG_CHUNK_FIRST
        } else if end == len {
            TAG_CHUNK_LAST
        } else {
            TAG_CHUNK_CONT
        };
        out.push((tag, off, end));
        off = end;
        idx += 1;
    }
    out
}

pub struct AqcRoceLink {
    endpoint: AqcEndpoint,
    tx_seq: u64,
    rx_seq: u64,
    recv_scratch: Vec<u8>,
}

impl AqcRoceLink {
    pub fn from_mac(client: AqcRoceClient) -> Self {
        Self {
            endpoint: AqcEndpoint::Mac(client),
            tx_seq: 1,
            rx_seq: 1,
            recv_scratch: vec![0u8; AQC_MSG_MAX_PAYLOAD],
        }
    }

    pub fn from_linux(peer: IbvRocePeer) -> Self {
        Self {
            endpoint: AqcEndpoint::Linux(peer),
            tx_seq: 1,
            rx_seq: 1,
            recv_scratch: vec![0u8; AQC_MSG_MAX_PAYLOAD],
        }
    }

    pub fn is_mac(&self) -> bool {
        matches!(self.endpoint, AqcEndpoint::Mac(_))
    }

    pub fn lib_path(&self) -> &str {
        match &self.endpoint {
            AqcEndpoint::Mac(c) => c.lib_path(),
            AqcEndpoint::Linux(p) => p.lib_path(),
        }
    }

    fn send_raw_msg(&mut self, tag: u32, data: &[u8]) -> Result<(), String> {
        let seq = self.tx_seq;
        self.tx_seq = self.tx_seq.wrapping_add(1).max(1);
        match &self.endpoint {
            AqcEndpoint::Mac(c) => c
                .send_msg(seq, tag, data)
                .map_err(|e| format!("aqc_roce_send_msg(seq={seq}, len={}): {e}", data.len())),
            AqcEndpoint::Linux(p) => p
                .send_msg(seq, tag, data)
                .map_err(|e| format!("ibv_peer_send_msg(seq={seq}, len={}): {e}", data.len())),
        }
    }

    fn recv_raw_msg_inner(
        &mut self,
        max_len: usize,
        timeout_ms: u32,
    ) -> std::result::Result<(usize, u32), (u64, &'static str, AqcError)> {
        let seq = self.rx_seq;
        if self.recv_scratch.len() < max_len {
            self.recv_scratch.resize(max_len, 0);
        }
        let buf = &mut self.recv_scratch[..max_len];
        let (fn_name, res) = match &self.endpoint {
            AqcEndpoint::Mac(c) => ("aqc_roce_recv_msg", c.recv_msg(seq, buf, timeout_ms)),
            AqcEndpoint::Linux(p) => ("ibv_peer_recv_msg", p.recv_msg(seq, buf, timeout_ms)),
        };
        match res {
            Ok((n, tag)) => {
                self.rx_seq = seq.wrapping_add(1).max(1);
                Ok((n, tag))
            }
            Err(e) => Err((seq, fn_name, e)),
        }
    }

    fn recv_raw_msg(&mut self, max_len: usize, timeout_ms: u32) -> Result<(usize, u32), String> {
        self.recv_raw_msg_inner(max_len, timeout_ms)
            .map_err(|(seq, fn_name, e)| format!("{fn_name}(seq={seq}): {e}"))
    }

    fn try_recv_raw_msg(
        &mut self,
        max_len: usize,
        timeout_ms: u32,
    ) -> Result<Option<(usize, u32)>, String> {
        match self.recv_raw_msg_inner(max_len, timeout_ms) {
            Ok(pair) => Ok(Some(pair)),
            Err((_, _, AqcError::Timeout | AqcError::Again)) => Ok(None),
            Err((seq, fn_name, e)) => Err(format!("{fn_name}(seq={seq}): {e}")),
        }
    }

    pub fn send_frame(&mut self, user_tag: u32, data: &[u8]) -> Result<(), String> {
        match &self.endpoint {
            AqcEndpoint::Linux(_) => {
                if data.len() <= AQC_SAFE_CHUNK_BYTES {
                    let mut framed = Vec::with_capacity(4 + data.len());
                    framed.extend_from_slice(&user_tag.to_le_bytes());
                    framed.extend_from_slice(data);
                    self.send_raw_msg(TAG_FRAME_SINGLE, &framed)
                } else {
                    let mut hdr = [0u8; 12];
                    hdr[0..8].copy_from_slice(&(data.len() as u64).to_le_bytes());
                    hdr[8..12].copy_from_slice(&user_tag.to_le_bytes());
                    self.send_raw_msg(TAG_STREAM_FOLLOWS, &hdr)?;
                    self.send_bulk_stream(user_tag, data)
                }
            }
            AqcEndpoint::Mac(_) => {
                let mut framed = Vec::with_capacity(4 + data.len());
                framed.extend_from_slice(&user_tag.to_le_bytes());
                framed.extend_from_slice(data);
                let plan = plan_mac_to_linux_chunks(framed.len());
                let is_chunked = plan.len() > 1;
                for (wire_tag, start, end) in plan {
                    self.send_raw_msg(wire_tag, &framed[start..end])?;
                    if is_chunked {
                        let (n, ack_tag) = self.recv_raw_msg(16, 15_000)?;
                        if ack_tag != TAG_CHUNK_ACK || n < 4 {
                            return Err(format!(
                                "expected TAG_CHUNK_ACK ({TAG_CHUNK_ACK}), got tag={ack_tag} n={n}"
                            ));
                        }
                    }
                }
                Ok(())
            }
        }
    }

    fn finish_recv_frame(
        &mut self,
        first_n: usize,
        first_tag: u32,
        dst: &mut Vec<u8>,
        max_len: usize,
        timeout_ms: u32,
    ) -> Result<u32, String> {
        if let AqcEndpoint::Mac(_) = &self.endpoint {
            if first_tag == TAG_STREAM_FOLLOWS {
                if first_n < 12 {
                    return Err(format!("truncated TAG_STREAM_FOLLOWS on Mac: n={first_n}"));
                }
                let total_len =
                    u64::from_le_bytes(self.recv_scratch[0..8].try_into().unwrap()) as usize;
                let user_tag = u32::from_le_bytes(self.recv_scratch[8..12].try_into().unwrap());
                if total_len > max_len {
                    return Err(format!(
                        "incoming stream {total_len} B exceeds max_len {max_len} B"
                    ));
                }
                dst.resize(total_len, 0);
                let (got, _) = self.recv_bulk_stream_into(dst, timeout_ms)?;
                if got != total_len {
                    return Err(format!(
                        "short bulk stream on Mac: expected {total_len}, got {got}"
                    ));
                }
                return Ok(user_tag);
            }
            if first_tag != TAG_FRAME_SINGLE {
                return Err(format!("unexpected wire_tag={first_tag} on Mac recv_frame"));
            }
            if first_n < 4 {
                return Err(format!("truncated frame on Mac recv_frame: n={first_n}"));
            }
            let user_tag = u32::from_le_bytes(self.recv_scratch[..4].try_into().unwrap());
            let payload_len = first_n - 4;
            if payload_len > max_len {
                return Err(format!(
                    "received payload {payload_len} exceeds max_len {max_len}"
                ));
            }
            dst.extend_from_slice(&self.recv_scratch[4..first_n]);
            return Ok(user_tag);
        }

        let mut n = first_n;
        let mut wire_tag = first_tag;
        loop {
            match wire_tag {
                TAG_FRAME_SINGLE => {
                    if n < 4 {
                        return Err(format!("truncated TAG_FRAME_SINGLE on Linux: n={n}"));
                    }
                    let user_tag = u32::from_le_bytes(self.recv_scratch[..4].try_into().unwrap());
                    let payload_len = n - 4;
                    if payload_len > max_len {
                        return Err(format!(
                            "received payload {payload_len} exceeds max_len {max_len}"
                        ));
                    }
                    dst.extend_from_slice(&self.recv_scratch[4..n]);
                    return Ok(user_tag);
                }
                TAG_CHUNK_FIRST => {
                    dst.extend_from_slice(&self.recv_scratch[..n]);
                    self.send_raw_msg(TAG_CHUNK_ACK, &(n as u32).to_le_bytes())?;
                }
                TAG_CHUNK_CONT => {
                    if dst.len() + n > max_len + 4 {
                        return Err("chunked frame exceeds max_len".to_string());
                    }
                    dst.extend_from_slice(&self.recv_scratch[..n]);
                    self.send_raw_msg(TAG_CHUNK_ACK, &(n as u32).to_le_bytes())?;
                }
                TAG_CHUNK_LAST => {
                    if dst.len() + n > max_len + 4 {
                        return Err("chunked frame exceeds max_len".to_string());
                    }
                    dst.extend_from_slice(&self.recv_scratch[..n]);
                    self.send_raw_msg(TAG_CHUNK_ACK, &(n as u32).to_le_bytes())?;
                    if dst.len() < 4 {
                        return Err("truncated chunked frame (<4B tag header)".to_string());
                    }
                    let user_tag = u32::from_le_bytes(dst[..4].try_into().unwrap());
                    dst.drain(..4);
                    return Ok(user_tag);
                }
                other => {
                    return Err(format!("unexpected wire_tag={other} on Linux recv_frame"));
                }
            }
            let next = self.recv_raw_msg(AQC_MSG_MAX_PAYLOAD, timeout_ms)?;
            n = next.0;
            wire_tag = next.1;
        }
    }

    pub fn try_recv_frame(
        &mut self,
        dst: &mut Vec<u8>,
        max_len: usize,
        timeout_ms: u32,
    ) -> Result<Option<u32>, String> {
        dst.clear();
        let Some((n, wire_tag)) = self.try_recv_raw_msg(AQC_MSG_MAX_PAYLOAD, timeout_ms)? else {
            return Ok(None);
        };
        self.finish_recv_frame(n, wire_tag, dst, max_len, timeout_ms)
            .map(Some)
    }

    pub fn recv_frame(
        &mut self,
        dst: &mut Vec<u8>,
        max_len: usize,
        timeout_ms: u32,
    ) -> Result<u32, String> {
        dst.clear();
        let (n, wire_tag) = self.recv_raw_msg(AQC_MSG_MAX_PAYLOAD, timeout_ms)?;
        self.finish_recv_frame(n, wire_tag, dst, max_len, timeout_ms)
    }

    pub fn send_bulk_stream(&mut self, tag: u32, data: &[u8]) -> Result<(), String> {
        let seq = self.tx_seq;
        self.tx_seq = self.tx_seq.wrapping_add(1).max(1);
        match &self.endpoint {
            AqcEndpoint::Linux(p) => p
                .send_stream(seq, tag, data)
                .map_err(|e| format!("ibv_peer_send_stream(seq={seq}, len={}): {e}", data.len())),
            AqcEndpoint::Mac(_) => Err(
                "send_bulk_stream is Linux -> macOS only; use send_frame for macOS -> Linux"
                    .to_string(),
            ),
        }
    }

    pub fn recv_bulk_stream_into(
        &mut self,
        dst: &mut [u8],
        timeout_ms: u32,
    ) -> Result<(usize, u32), String> {
        let seq = self.rx_seq;
        let res = match &self.endpoint {
            AqcEndpoint::Mac(c) => c
                .recv_stream_into(seq, dst, timeout_ms)
                .map_err(|e| format!("aqc_roce_recv_stream(seq={seq}, cap={}): {e}", dst.len())),
            AqcEndpoint::Linux(_) => Err(
                "recv_bulk_stream_into is macOS RX only; Linux receives via recv_frame".to_string(),
            ),
        };
        if res.is_ok() {
            self.rx_seq = seq.wrapping_add(1).max(1);
        }
        res
    }
}
