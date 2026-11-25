//! XNU `AGXAccelerator` `0x4147` tunnel transport + macOS IOKit FFI + testable Mock transport.

use std::collections::BTreeMap;
use std::mem::size_of;

use native_metal_schema::{
    ADRENO740_CHIP_ID, ADRENO740_GMEM_BASE, ADRENO740_GMEM_BYTES, ADRENO740_HIGHEST_BANK_BIT,
    ADRENO740_MACROTILE_MODE, ADRENO740_UBWC_SWIZZLE, ADRENO740_UBWC_VERSION,
    ADRENO740_UCHE_TRAP_BASE, ADRENO740_VA_SIZE, ADRENO740_VA_START, GOP_SCANOUT_HEIGHT,
    GOP_SCANOUT_STRIDE_BYTES, GOP_SCANOUT_TOTAL_BYTES, GOP_SCANOUT_WIDTH,
};

use crate::abi::{
    as_bytes, device_flags, method, params_flags, NativeAdrenoAbiBoAlloc,
    NativeAdrenoAbiBoAllocReply, NativeAdrenoAbiBoCpuMap, NativeAdrenoAbiBoCpuMapReply,
    NativeAdrenoAbiBoCpuUnmap, NativeAdrenoAbiBoFree, NativeAdrenoAbiBoImport,
    NativeAdrenoAbiBoMap, NativeAdrenoAbiBoMapReply, NativeAdrenoAbiDeviceInfo,
    NativeAdrenoAbiParams, NativeAdrenoAbiQueueReply, NativeAdrenoAbiStatus,
    NativeAdrenoAbiSubmit, NativeAdrenoAbiSubmitReply, NativeAdrenoAbiTimestamp,
    NativeAdrenoAbiWaitFence, NgpMode, NATIVE_ADRENO_ABI_VERSION, NATIVE_ADRENO_HANDOFF_BASE,
    NGP_BGRX8888, NGP_METHOD_MODE, NGP_VERSION,
};
use crate::XnuAdrenoError;

pub trait XnuAdrenoTransport: Send {
    /// Executes a tunneled `NativeAdrenoABI` v2 method (`magic = 'NTNL', method, input`)
    /// through selector 0 of the admitted `AGXAccelerator` `0x4147` user client.
    fn call_tunnel(
        &mut self,
        abi_method: u32,
        input: &[u8],
        output: &mut [u8],
    ) -> Result<usize, XnuAdrenoError>;

    /// Maps a BO's CPU view (`IOConnectMapMemory64` using token returned by `BoCpuMap`).
    fn map_cpu_view(&mut self, token: u32) -> Result<(*mut u8, usize), XnuAdrenoError>;

    /// Unmaps a previously mapped BO CPU view (`IOConnectUnmapMemory64`).
    fn unmap_cpu_view(&mut self, token: u32, addr: *mut u8) -> Result<(), XnuAdrenoError>;
}

// ============================================================================
// Real macOS / XNU IOKit Transport (`AGXAccelerator` open type 0x4147)
// ============================================================================
#[cfg(target_os = "macos")]
pub mod iokit {
    use super::*;
    use crate::abi::{NATIVE_ADRENO_PLUGIN_OPEN_TYPE, NATIVE_ADRENO_TUNNEL_MAGIC};

    pub type KernReturn = i32;
    pub type IoReturn = i32;
    pub type MachPort = u32;
    pub type IoService = MachPort;
    pub type IoConnect = MachPort;
    pub type MachVmAddress = u64;
    pub type MachVmSize = u64;

    const KERN_SUCCESS: KernReturn = 0;
    const K_IO_MAP_ANYWHERE: u32 = 1;

    #[link(name = "IOKit", kind = "framework")]
    unsafe extern "C" {
        fn mach_task_self() -> MachPort;
        fn IOServiceOpen(
            service: IoService,
            owning_task: MachPort,
            open_type: u32,
            connect: *mut IoConnect,
        ) -> KernReturn;
        fn IOServiceClose(connect: IoConnect) -> KernReturn;
        fn IOConnectCallStructMethod(
            connection: IoConnect,
            selector: u32,
            input_struct: *const u8,
            input_struct_cnt: usize,
            output_struct: *mut u8,
            output_struct_cnt: *mut usize,
        ) -> KernReturn;
        fn IOConnectMapMemory64(
            connect: IoConnect,
            memory_type: u32,
            into_task: MachPort,
            at_address: *mut MachVmAddress,
            of_size: *mut MachVmSize,
            options: u32,
        ) -> KernReturn;
        fn IOConnectUnmapMemory64(
            connect: IoConnect,
            memory_type: u32,
            from_task: MachPort,
            at_address: MachVmAddress,
        ) -> KernReturn;
    }

    pub struct IoKitAdrenoTransport {
        connect: IoConnect,
        tunnel_selector: u32,
    }

    impl IoKitAdrenoTransport {
        /// Opens an `AGXAccelerator` user client with open type `0x4147` (`'AG'`) and
        /// probes selector 0 with the `0x4e544e4c` (`'NTNL'`) tunnel magic.
        pub fn open(accelerator_service: IoService) -> Result<Self, XnuAdrenoError> {
            if accelerator_service == 0 {
                return Err(XnuAdrenoError::InvalidArgument("null accelerator io_service_t"));
            }
            let mut connect: IoConnect = 0;
            let kr = unsafe {
                IOServiceOpen(
                    accelerator_service,
                    mach_task_self(),
                    NATIVE_ADRENO_PLUGIN_OPEN_TYPE,
                    &mut connect,
                )
            };
            if kr != KERN_SUCCESS || connect == 0 {
                return Err(XnuAdrenoError::IoKitError { method: 0, status: kr });
            }
            let mut transport = Self {
                connect,
                tunnel_selector: 0,
            };
            // Probe selector 0 (method 0xFFFFFFFF proves tunnel admission).
            let _ = transport.call_tunnel(0xFFFF_FFFF, &[], &mut []);
            Ok(transport)
        }

        pub const fn raw_connect(&self) -> IoConnect {
            self.connect
        }
    }

    impl Drop for IoKitAdrenoTransport {
        fn drop(&mut self) {
            if self.connect != 0 {
                unsafe {
                    let _ = IOServiceClose(self.connect);
                }
                self.connect = 0;
            }
        }
    }

    impl XnuAdrenoTransport for IoKitAdrenoTransport {
        fn call_tunnel(
            &mut self,
            abi_method: u32,
            input: &[u8],
            output: &mut [u8],
        ) -> Result<usize, XnuAdrenoError> {
            let mut buf = Vec::with_capacity(8 + input.len());
            buf.extend_from_slice(&NATIVE_ADRENO_TUNNEL_MAGIC.to_le_bytes());
            buf.extend_from_slice(&abi_method.to_le_bytes());
            buf.extend_from_slice(input);

            let mut out_len = output.len();
            let out_ptr = if out_len == 0 {
                core::ptr::null_mut()
            } else {
                output.as_mut_ptr()
            };
            let kr: IoReturn = unsafe {
                IOConnectCallStructMethod(
                    self.connect,
                    self.tunnel_selector,
                    buf.as_ptr(),
                    buf.len(),
                    out_ptr,
                    &mut out_len,
                )
            };
            if kr != KERN_SUCCESS {
                return Err(XnuAdrenoError::IoKitError {
                    method: abi_method,
                    status: kr,
                });
            }
            Ok(out_len)
        }

        fn map_cpu_view(&mut self, token: u32) -> Result<(*mut u8, usize), XnuAdrenoError> {
            let mut addr: MachVmAddress = 0;
            let mut size: MachVmSize = 0;
            let kr = unsafe {
                IOConnectMapMemory64(
                    self.connect,
                    token,
                    mach_task_self(),
                    &mut addr,
                    &mut size,
                    K_IO_MAP_ANYWHERE,
                )
            };
            if kr != KERN_SUCCESS || addr == 0 || size == 0 {
                return Err(XnuAdrenoError::IoKitError {
                    method: method::BO_CPU_MAP,
                    status: kr,
                });
            }
            Ok((addr as *mut u8, size as usize))
        }

        fn unmap_cpu_view(&mut self, token: u32, addr: *mut u8) -> Result<(), XnuAdrenoError> {
            let kr = unsafe {
                IOConnectUnmapMemory64(self.connect, token, mach_task_self(), addr as MachVmAddress)
            };
            if kr != KERN_SUCCESS {
                return Err(XnuAdrenoError::IoKitError {
                    method: method::BO_CPU_UNMAP,
                    status: kr,
                });
            }
            Ok(())
        }
    }
}

// ============================================================================
// Deterministic In-Memory Mock Transport for Offline Host/CI Verification
// ============================================================================
#[derive(Debug)]
struct MockKernelBo {
    bytes: usize,
    iova: Option<u64>,
    imported_ptr: Option<*mut u8>,
    backing: Vec<u8>,
    cpu_token: Option<u32>,
}

// SAFETY: Used strictly under `&mut self` in single-owner tests.
unsafe impl Send for MockKernelBo {}

pub struct MockXnuTransport {
    pub params_flags: u32,
    pub faults: u64,
    pub suspends: u64,
    next_handle: u64,
    next_token: u32,
    next_queue: u64,
    next_fence: u64,
    timestamp_ticks: u64,
    bos: BTreeMap<u64, MockKernelBo>,
    tokens: BTreeMap<u32, u64>,
    pub submitted_ib_count: usize,
    pub submitted_words_total: usize,
    pub last_priority: Option<(u32, u32)>,
}

impl Default for MockXnuTransport {
    fn default() -> Self {
        Self {
            params_flags: params_flags::HOST_IMPORT | params_flags::OWNED_COHERENT,
            faults: 0,
            suspends: 0,
            next_handle: 1,
            next_token: 100,
            next_queue: 1,
            next_fence: 1,
            timestamp_ticks: 19_200_000,
            bos: BTreeMap::new(),
            tokens: BTreeMap::new(),
            submitted_ib_count: 0,
            submitted_words_total: 0,
            last_priority: None,
        }
    }
}

impl MockXnuTransport {
    pub fn live_bo_count(&self) -> usize {
        self.bos.len()
    }
}

impl XnuAdrenoTransport for MockXnuTransport {
    fn call_tunnel(
        &mut self,
        abi_method: u32,
        input: &[u8],
        output: &mut [u8],
    ) -> Result<usize, XnuAdrenoError> {
        match abi_method {
            method::QUERY => {
                let p = NativeAdrenoAbiParams {
                    abi_version: NATIVE_ADRENO_ABI_VERSION,
                    input_bits: 48,
                    output_bits: 40,
                    flags: self.params_flags,
                    max_bo_bytes: 512 * 1024 * 1024,
                };
                let b = as_bytes(&p);
                output[..b.len()].copy_from_slice(b);
                Ok(b.len())
            }
            method::GET_DEVICE_INFO => {
                let info = NativeAdrenoAbiDeviceInfo {
                    chip_id: ADRENO740_CHIP_ID,
                    gmem_bytes: ADRENO740_GMEM_BYTES,
                    gmem_base: ADRENO740_GMEM_BASE,
                    uche_trap_base: ADRENO740_UCHE_TRAP_BASE,
                    va_start: ADRENO740_VA_START,
                    va_size: ADRENO740_VA_SIZE,
                    highest_bank_bit: ADRENO740_HIGHEST_BANK_BIT,
                    ubwc_swizzle: ADRENO740_UBWC_SWIZZLE,
                    macrotile_mode: ADRENO740_MACROTILE_MODE,
                    ubwc_version: ADRENO740_UBWC_VERSION,
                    flags: device_flags::CLIENT_IOVA | device_flags::CACHED_COHERENT,
                    reserved: 0,
                };
                let b = as_bytes(&info);
                output[..b.len()].copy_from_slice(b);
                Ok(b.len())
            }
            method::BO_ALLOC => {
                if input.len() != size_of::<NativeAdrenoAbiBoAlloc>() {
                    return Err(XnuAdrenoError::AbiMismatch("bad BO_ALLOC size"));
                }
                let mut req = NativeAdrenoAbiBoAlloc::default();
                crate::abi::as_bytes_mut(&mut req).copy_from_slice(input);
                if req.bytes == 0 || req.bytes % 4096 != 0 {
                    return Err(XnuAdrenoError::InvalidArgument("BO_ALLOC bytes not 4KiB multiple"));
                }
                let h = self.next_handle;
                self.next_handle += 1;
                self.bos.insert(
                    h,
                    MockKernelBo {
                        bytes: req.bytes as usize,
                        iova: None,
                        imported_ptr: None,
                        backing: vec![0u8; req.bytes as usize],
                        cpu_token: None,
                    },
                );
                let rep = NativeAdrenoAbiBoAllocReply { handle: h };
                let b = as_bytes(&rep);
                output[..b.len()].copy_from_slice(b);
                Ok(b.len())
            }
            method::BO_IMPORT => {
                if input.len() != size_of::<NativeAdrenoAbiBoImport>() {
                    return Err(XnuAdrenoError::AbiMismatch("bad BO_IMPORT size"));
                }
                let mut req = NativeAdrenoAbiBoImport::default();
                crate::abi::as_bytes_mut(&mut req).copy_from_slice(input);
                if req.address == 0 || req.address % 4096 != 0 || req.bytes == 0 || req.bytes % 4096 != 0 {
                    return Err(XnuAdrenoError::InvalidArgument("BO_IMPORT unaligned"));
                }
                let h = self.next_handle;
                self.next_handle += 1;
                self.bos.insert(
                    h,
                    MockKernelBo {
                        bytes: req.bytes as usize,
                        iova: None,
                        imported_ptr: Some(req.address as *mut u8),
                        backing: Vec::new(),
                        cpu_token: None,
                    },
                );
                let rep = NativeAdrenoAbiBoAllocReply { handle: h };
                let b = as_bytes(&rep);
                output[..b.len()].copy_from_slice(b);
                Ok(b.len())
            }
            method::BO_MAP => {
                let mut req = NativeAdrenoAbiBoMap::default();
                crate::abi::as_bytes_mut(&mut req).copy_from_slice(input);
                let bo = self.bos.get_mut(&req.handle).ok_or(XnuAdrenoError::InvalidBoHandle)?;
                bo.iova = Some(req.iova);
                let rep = NativeAdrenoAbiBoMapReply { iova: req.iova };
                let b = as_bytes(&rep);
                output[..b.len()].copy_from_slice(b);
                Ok(b.len())
            }
            method::BO_CPU_MAP => {
                let mut req = NativeAdrenoAbiBoCpuMap::default();
                crate::abi::as_bytes_mut(&mut req).copy_from_slice(input);
                let bo = self.bos.get_mut(&req.handle).ok_or(XnuAdrenoError::InvalidBoHandle)?;
                if bo.imported_ptr.is_some() {
                    return Err(XnuAdrenoError::InvalidArgument("imported BO has no CPU map token"));
                }
                let tok = self.next_token;
                self.next_token += 1;
                bo.cpu_token = Some(tok);
                self.tokens.insert(tok, req.handle);
                let rep = NativeAdrenoAbiBoCpuMapReply {
                    token: tok,
                    reserved: 0,
                    bytes: bo.bytes as u64,
                };
                let b = as_bytes(&rep);
                output[..b.len()].copy_from_slice(b);
                Ok(b.len())
            }
            method::BO_CPU_UNMAP => {
                let mut req = NativeAdrenoAbiBoCpuUnmap::default();
                crate::abi::as_bytes_mut(&mut req).copy_from_slice(input);
                self.tokens.remove(&req.token);
                if let Some(bo) = self.bos.get_mut(&req.handle) {
                    bo.cpu_token = None;
                }
                Ok(0)
            }
            method::BO_FREE => {
                let mut req = NativeAdrenoAbiBoFree::default();
                crate::abi::as_bytes_mut(&mut req).copy_from_slice(input);
                if let Some(bo) = self.bos.remove(&req.handle) {
                    if let Some(tok) = bo.cpu_token {
                        self.tokens.remove(&tok);
                    }
                    Ok(0)
                } else {
                    Err(XnuAdrenoError::InvalidBoHandle)
                }
            }
            method::CREATE_QUEUE => {
                let q = self.next_queue;
                self.next_queue += 1;
                let rep = NativeAdrenoAbiQueueReply { queue: q };
                let b = as_bytes(&rep);
                output[..b.len()].copy_from_slice(b);
                Ok(b.len())
            }
            method::CLOSE_QUEUE => Ok(0),
            method::SUBMIT => {
                if input.len() != size_of::<NativeAdrenoAbiSubmit>() {
                    return Err(XnuAdrenoError::AbiMismatch("bad SUBMIT size"));
                }
                let mut req = NativeAdrenoAbiSubmit::default();
                crate::abi::as_bytes_mut(&mut req).copy_from_slice(input);
                if req.buffer_count == 0 || req.buffer_count as usize > crate::abi::NATIVE_ADRENO_ABI_MAX_BUFFERS {
                    return Err(XnuAdrenoError::InvalidArgument("SUBMIT buffer_count out of range"));
                }
                for i in 0..req.buffer_count as usize {
                    let sb = req.buffers[i];
                    if !self.bos.contains_key(&sb.handle) {
                        return Err(XnuAdrenoError::InvalidBoHandle);
                    }
                    self.submitted_words_total += (sb.bytes / 4) as usize;
                }
                self.submitted_ib_count += req.buffer_count as usize;
                let f = self.next_fence;
                self.next_fence += 1;
                self.timestamp_ticks += 1000;
                let rep = NativeAdrenoAbiSubmitReply { fence: f };
                let b = as_bytes(&rep);
                output[..b.len()].copy_from_slice(b);
                Ok(b.len())
            }
            method::WAIT_FENCE => {
                let mut req = NativeAdrenoAbiWaitFence::default();
                crate::abi::as_bytes_mut(&mut req).copy_from_slice(input);
                if req.fence >= self.next_fence {
                    return Err(XnuAdrenoError::InvalidArgument("unknown future fence"));
                }
                Ok(0)
            }
            method::GET_TIMESTAMP => {
                self.timestamp_ticks += 100;
                let rep = NativeAdrenoAbiTimestamp {
                    ticks: self.timestamp_ticks,
                };
                let b = as_bytes(&rep);
                output[..b.len()].copy_from_slice(b);
                Ok(b.len())
            }
            method::GET_STATUS => {
                let rep = NativeAdrenoAbiStatus {
                    faults: self.faults,
                    suspends: self.suspends,
                };
                let b = as_bytes(&rep);
                output[..b.len()].copy_from_slice(b);
                Ok(b.len())
            }
            method::SET_PRIORITY => {
                let fg = u32::from_le_bytes(input[0..4].try_into().unwrap());
                let bg = u32::from_le_bytes(input[4..8].try_into().unwrap());
                if fg == 3 || fg > 5 || bg > 5 {
                    return Err(XnuAdrenoError::InvalidArgument("invalid GPU priority"));
                }
                self.last_priority = Some((fg, bg));
                Ok(0)
            }
            x if x == NATIVE_ADRENO_HANDOFF_BASE + NGP_METHOD_MODE => {
                let mode = NgpMode {
                    version: NGP_VERSION,
                    format: NGP_BGRX8888,
                    width: u64::from(GOP_SCANOUT_WIDTH),
                    height: u64::from(GOP_SCANOUT_HEIGHT),
                    stride: u64::from(GOP_SCANOUT_STRIDE_BYTES),
                    bytes: u64::from(GOP_SCANOUT_TOTAL_BYTES),
                };
                let b = as_bytes(&mode);
                output[..b.len()].copy_from_slice(b);
                Ok(b.len())
            }
            _ => Err(XnuAdrenoError::UnsupportedMethod(abi_method)),
        }
    }

    fn map_cpu_view(&mut self, token: u32) -> Result<(*mut u8, usize), XnuAdrenoError> {
        let &handle = self.tokens.get(&token).ok_or(XnuAdrenoError::InvalidBoHandle)?;
        let bo = self.bos.get_mut(&handle).ok_or(XnuAdrenoError::InvalidBoHandle)?;
        Ok((bo.backing.as_mut_ptr(), bo.bytes))
    }

    fn unmap_cpu_view(&mut self, _token: u32, _addr: *mut u8) -> Result<(), XnuAdrenoError> {
        Ok(())
    }
}
