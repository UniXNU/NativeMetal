// SPDX-License-Identifier: BSD-2-Clause-Patent
//! XNU `AGXAccelerator` `0x4147` tunnel transport + macOS IOKit FFI + testable Mock transport.

use std::collections::BTreeMap;
use std::mem::size_of;

use native_metal_schema::{
    gpu_profile_for_chip_or_default, ADRENO740_CHIP_ID, ADRENO740_VA_SIZE, ADRENO740_VA_START,
    ADRENO830_CHIP_ID, GOP_SCANOUT_HEIGHT, GOP_SCANOUT_STRIDE_BYTES, GOP_SCANOUT_TOTAL_BYTES,
    GOP_SCANOUT_WIDTH,
};

use crate::abi::{
    access_flags, as_bytes, device_flags, display_hold_op, fence_page, manifest_flags, method,
    params_flags, status_page, NativeAdrenoAbiBoAlloc, NativeAdrenoAbiBoAllocReply,
    NativeAdrenoAbiBoCpuMap, NativeAdrenoAbiBoCpuMapReply, NativeAdrenoAbiBoCpuUnmap,
    NativeAdrenoAbiBoFree, NativeAdrenoAbiBoImport, NativeAdrenoAbiBoMap,
    NativeAdrenoAbiBoMapReply, NativeAdrenoAbiDeviceInfo, NativeAdrenoAbiDisplayHold,
    NativeAdrenoAbiDisplayHoldReply, NativeAdrenoAbiFencePage, NativeAdrenoAbiParams,
    NativeAdrenoAbiQueueReply, NativeAdrenoAbiStatus, NativeAdrenoAbiSubmit,
    NativeAdrenoAbiSubmitAccessLegacy, NativeAdrenoAbiSubmitManifest,
    NativeAdrenoAbiSubmitManifestFlexHdr, NativeAdrenoAbiSubmitReply,
    NativeAdrenoAbiSurfaceGenQuery, NativeAdrenoAbiSurfaceGenReply, NativeAdrenoAbiTimestamp,
    NativeAdrenoAbiWaitFence, NativeAdrenoSharedStatus, NgpMode,
    NATIVE_ADRENO_ABI_MAX_MANIFEST_ACCESSES, NATIVE_ADRENO_ABI_MAX_MANIFEST_FLEX_ACCESSES,
    NATIVE_ADRENO_ABI_MAX_MANIFEST_FLEX_BUFFERS, NATIVE_ADRENO_ABI_MAX_MANIFEST_FLEX_ENTRIES,
    NATIVE_ADRENO_ABI_MAX_MANIFEST_FLEX_WIRE_BYTES,
    NATIVE_ADRENO_ABI_MAX_MANIFEST_LEGACY_ACCESSES, NATIVE_ADRENO_ABI_VERSION,
    NATIVE_ADRENO_HANDOFF_BASE, NGP_BGRX8888, NGP_METHOD_MODE, NGP_VERSION,
};
use crate::XnuAdrenoError;

pub const NATIVE_ADRENO_PROBE_METHOD: u32 = 0xFFFF_FFFF;
pub const NATIVE_ADRENO_MAX_PROBE_SELECTOR: u32 = 256;
pub const NATIVE_ADRENO_MAILBOX_MEMORY_TYPE: u32 = 0xC0DE;
pub const NATIVE_ADRENO_MAILBOX_MAGIC: u32 = 0x4D41_494C; // "MAIL"
pub const NATIVE_ADRENO_MAILBOX_MAX_BYTES: usize = 0x700;

/// Probes selectors `0..256` to find the first selector admitted by the macOS sandbox
/// profile for `AGXAccelerator` (`NativeAdrenoPublish.cpp:1145-1159`, #179.3).
pub fn discover_tunnel_selector<F>(mut probe_fn: F) -> Option<u32>
where
    F: FnMut(u32) -> i32,
{
    for selector in 0..NATIVE_ADRENO_MAX_PROBE_SELECTOR {
        if probe_fn(selector) == 0 {
            return Some(selector);
        }
    }
    None
}

pub trait XnuAdrenoTransport: Send {
    /// Executes a tunneled `NativeAdrenoABI` v2 method (`magic = 'NTNL', method, input`)
    /// through an admitted `AGXAccelerator` `0x4147` selector (or `0xC0DE` mailbox fallback).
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

    /// Returns whether this transport supports full-size `NativeAdrenoAbiSubmit` (3104 B).
    /// The single-page `0xC0DE` mailbox is capped at `0x700` (1792 B) and cannot submit IBs (`C2-P0.1`).
    fn supports_submit(&self) -> bool {
        true
    }

    /// Returns whether this transport speaks the direct IOKit selector ABI (`Sm8750Gpu`:
    /// selectors 1..17 without `'NTNL'` tunnel wrapper).
    fn is_direct_abi(&self) -> bool {
        false
    }

    /// Maps the read-only shared fence/status page (`NativeAdrenoStatusPageType = 'STAT'`) when
    /// advertised via `params_flags::STATUS_PAGE` (`M4.9 R2-1`).
    fn map_status_page(&mut self) -> Option<*const NativeAdrenoSharedStatus> {
        None
    }

    /// Unmaps a previously mapped shared status page.
    fn unmap_status_page(&mut self, _ptr: *const NativeAdrenoSharedStatus) {}

    /// Maps the read-only `Sm8750Gpu` retired-fence page (`NativeAdrenoFencePageType = 0x464E`, v2).
    fn map_fence_page(&mut self) -> Option<*const NativeAdrenoAbiFencePage> {
        None
    }

    /// Unmaps a previously mapped `Sm8750Gpu` retired-fence page.
    fn unmap_fence_page(&mut self, _ptr: *const NativeAdrenoAbiFencePage) {}
}

// ============================================================================
// Real macOS / XNU IOKit Transport (`AGXAccelerator` open type 0x4147)
// ============================================================================
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub mod iokit {
    use core::ptr::{read_volatile, write_volatile};
    use core::sync::atomic::{fence, Ordering};
    use std::time::Duration;

    use super::*;
    use crate::abi::{
        as_bytes, NativeAdrenoAbiWaitFence, NATIVE_ADRENO_PLUGIN_OPEN_TYPE,
        NATIVE_ADRENO_TUNNEL_MAGIC,
    };

    pub type KernReturn = i32;
    pub type IoReturn = i32;
    pub type MachPort = u32;
    pub type IoService = MachPort;
    pub type IoConnect = MachPort;
    pub type MachVmAddress = u64;
    pub type MachVmSize = u64;

    const KERN_SUCCESS: KernReturn = 0;
    const K_IO_MAP_ANYWHERE: u32 = 1;
    const K_IO_MAP_READ_ONLY: u32 = 0x0000_1000;

    /// Sentinel selector returned by `wait_fence_handle()` when speaking `Sm8750Gpu` Direct ABI
    /// (selectors `1..=17` dispatched directly without the 8-byte `'NTNL'` tunnel wrapper).
    pub const DIRECT_ABI_SELECTOR: u32 = u32::MAX;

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

    enum TransportChannel {
        Tunnel { selector: u32 },
        Direct,
        Mailbox { base: *mut u32, seq: u32, poisoned: bool },
    }

    pub struct IoKitAdrenoTransport {
        connect: IoConnect,
        channel: TransportChannel,
    }

    // SAFETY: Exclusively owned behind `&mut self` (and `Mutex` in `NmV2Device`).
    unsafe impl Send for IoKitAdrenoTransport {}

    /// Executes an arbitrary `Tunnel`-mode ABI call directly on an IOKit `io_connect_t` without
    /// requiring `&mut IoKitAdrenoTransport` (used to run blocking `SUBMIT` / `SUBMIT_MANIFEST`
    /// ioctls outside `DeviceInner`'s mutex while serialized by a dedicated submit-ioctl mutex).
    pub fn call_tunnel_raw(
        connect: IoConnect,
        selector: u32,
        abi_method: u32,
        input: &[u8],
        output: &mut [u8],
    ) -> Result<usize, XnuAdrenoError> {
        let mut out_len = output.len();
        let (out_ptr, out_len_ptr) = if out_len == 0 {
            (core::ptr::null_mut(), core::ptr::null_mut())
        } else {
            (output.as_mut_ptr(), &mut out_len as *mut usize)
        };
        if selector == DIRECT_ABI_SELECTOR {
            let in_ptr = if input.is_empty() {
                core::ptr::null()
            } else {
                input.as_ptr()
            };
            let kr: IoReturn = unsafe {
                IOConnectCallStructMethod(
                    connect,
                    abi_method,
                    in_ptr,
                    input.len(),
                    out_ptr,
                    out_len_ptr,
                )
            };
            if kr != KERN_SUCCESS {
                return Err(XnuAdrenoError::IoKitError {
                    method: abi_method,
                    status: kr,
                });
            }
            return Ok(out_len);
        }
        let total_len = 8 + input.len();
        let mut stack_buf = [0u8; 4096];
        let mut heap_buf: Vec<u8>;
        let send_slice: &[u8] = if total_len <= stack_buf.len() {
            stack_buf[0..4].copy_from_slice(&NATIVE_ADRENO_TUNNEL_MAGIC.to_le_bytes());
            stack_buf[4..8].copy_from_slice(&abi_method.to_le_bytes());
            if !input.is_empty() {
                stack_buf[8..total_len].copy_from_slice(input);
            }
            &stack_buf[..total_len]
        } else {
            heap_buf = Vec::with_capacity(total_len);
            heap_buf.extend_from_slice(&NATIVE_ADRENO_TUNNEL_MAGIC.to_le_bytes());
            heap_buf.extend_from_slice(&abi_method.to_le_bytes());
            heap_buf.extend_from_slice(input);
            &heap_buf
        };
        let kr: IoReturn = unsafe {
            IOConnectCallStructMethod(
                connect,
                selector,
                send_slice.as_ptr(),
                send_slice.len(),
                out_ptr,
                out_len_ptr,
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

    /// Unmaps a previously mapped BO CPU view directly on a `Tunnel`-mode IOKit connection
    /// without holding `DeviceInner`'s mutex (paired with unlocked `BO_CPU_UNMAP` / `BO_FREE`).
    /// Maps a BO CPU view (`IOConnectMapMemory64`) directly on a `Tunnel`-mode IOKit connection
    /// without requiring mutable access to the owning transport or holding `DeviceInner`.
    pub fn map_cpu_view_raw(
        connect: IoConnect,
        token: u32,
    ) -> Result<(*mut u8, usize), XnuAdrenoError> {
        let mut addr: MachVmAddress = 0;
        let mut size: MachVmSize = 0;
        let kr = unsafe {
            IOConnectMapMemory64(
                connect,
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

    pub fn unmap_cpu_view_raw(
        connect: IoConnect,
        token: u32,
        addr: *mut u8,
    ) -> Result<(), XnuAdrenoError> {
        let kr = unsafe {
            IOConnectUnmapMemory64(connect, token, mach_task_self(), addr as MachVmAddress)
        };
        if kr != KERN_SUCCESS {
            return Err(XnuAdrenoError::IoKitError {
                method: method::BO_CPU_UNMAP,
                status: kr,
            });
        }
        Ok(())
    }

    /// Executes `NativeAdrenoMethodWaitFence` directly on a `Tunnel`-mode IOKit connection
    /// without requiring mutable access to the owning transport, matching `NativeAdrenoPublish.cpp:847`
    /// where `WAIT_FENCE` sleeps outside the kernel lock so other threads are never starved.
    pub fn wait_fence_tunnel_raw(
        connect: IoConnect,
        selector: u32,
        fence_value: u64,
        timeout_ns: u64,
    ) -> Result<(), XnuAdrenoError> {
        let req = NativeAdrenoAbiWaitFence {
            fence: fence_value,
            timeout_ns,
        };
        let req_bytes = as_bytes(&req);
        if selector == DIRECT_ABI_SELECTOR {
            let kr: IoReturn = unsafe {
                IOConnectCallStructMethod(
                    connect,
                    method::WAIT_FENCE,
                    req_bytes.as_ptr(),
                    req_bytes.len(),
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                )
            };
            if kr != KERN_SUCCESS {
                return Err(XnuAdrenoError::IoKitError {
                    method: method::WAIT_FENCE,
                    status: kr,
                });
            }
            return Ok(());
        }
        let mut buf = [0u8; 8 + core::mem::size_of::<NativeAdrenoAbiWaitFence>()];
        buf[0..4].copy_from_slice(&NATIVE_ADRENO_TUNNEL_MAGIC.to_le_bytes());
        buf[4..8].copy_from_slice(&method::WAIT_FENCE.to_le_bytes());
        buf[8..8 + req_bytes.len()].copy_from_slice(req_bytes);
        let kr: IoReturn = unsafe {
            IOConnectCallStructMethod(
                connect,
                selector,
                buf.as_ptr(),
                buf.len(),
                core::ptr::null_mut(),
                core::ptr::null_mut(),
            )
        };
        if kr != KERN_SUCCESS {
            return Err(XnuAdrenoError::IoKitError {
                method: method::WAIT_FENCE,
                status: kr,
            });
        }
        Ok(())
    }

    pub fn poll_status_tunnel_raw(
        connect: IoConnect,
        selector: u32,
    ) -> Result<crate::abi::NativeAdrenoAbiStatus, XnuAdrenoError> {
        let mut st = crate::abi::NativeAdrenoAbiStatus::default();
        let out_bytes = unsafe {
            core::slice::from_raw_parts_mut(
                (&mut st as *mut crate::abi::NativeAdrenoAbiStatus).cast::<u8>(),
                core::mem::size_of::<crate::abi::NativeAdrenoAbiStatus>(),
            )
        };
        call_tunnel_raw(connect, selector, method::GET_STATUS, &[], out_bytes)?;
        Ok(st)
    }

    /// Executes `Sm8750Gpu` selector 17 `DisplayHold` directly without holding any device mutex,
    /// eliminating lock inversion between WindowServer's frame-commit thread (`TAKE`) and the
    /// async RT submit thread (`END`). Strictly rejects non-Direct ABI transports so A740/A750
    /// selector 17 (`SET_PRIORITY`) can never be invoked through this path.
    pub fn display_hold_tunnel_raw(
        connect: IoConnect,
        selector: u32,
        op: u32,
        ticket: u64,
    ) -> Result<u64, XnuAdrenoError> {
        if selector != DIRECT_ABI_SELECTOR {
            return Err(XnuAdrenoError::UnsupportedMethod(method::DISPLAY_HOLD));
        }
        let req = crate::abi::NativeAdrenoAbiDisplayHold {
            ticket,
            op,
            reserved: 0,
        };
        let mut rep = crate::abi::NativeAdrenoAbiDisplayHoldReply::default();
        call_tunnel_raw(
            connect,
            DIRECT_ABI_SELECTOR,
            method::DISPLAY_HOLD,
            as_bytes(&req),
            crate::abi::as_bytes_mut(&mut rep),
        )?;
        Ok(rep.ticket)
    }

    impl IoKitAdrenoTransport {
        /// Opens an `AGXAccelerator` user client with open type `0x4147` (`'AG'`),
        /// probes sandbox-admitted selectors `0..256` with `{0x4e544e4c, 0xffffffff}`,
        /// and falls back to the `0xC0DE` shared mailbox page if no selector is admitted (#179.3).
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

            // Probe Sm8750Gpu direct IOKit ABI FIRST (selector 1 = QUERY, 0B in -> 24B
            // NativeAdrenoAbiParams with abi_version == 2). This avoids 256 rejected selector
            // probes on every macOS process launch on Adreno 830 / Sm8750Gpu while remaining a
            // harmless rejected call on A740/A750 'NTNL' tunnel drivers.
            let mut direct_params = NativeAdrenoAbiParams::default();
            let mut direct_len = size_of::<NativeAdrenoAbiParams>();
            let dkr: IoReturn = unsafe {
                IOConnectCallStructMethod(
                    connect,
                    method::QUERY,
                    core::ptr::null(),
                    0,
                    (&mut direct_params as *mut NativeAdrenoAbiParams).cast::<u8>(),
                    &mut direct_len,
                )
            };
            if dkr == KERN_SUCCESS
                && direct_len == size_of::<NativeAdrenoAbiParams>()
                && direct_params.abi_version == NATIVE_ADRENO_ABI_VERSION
            {
                return Ok(Self {
                    connect,
                    channel: TransportChannel::Direct,
                });
            }

            let mut probe_hdr = [0u8; 8];
            probe_hdr[0..4].copy_from_slice(&NATIVE_ADRENO_TUNNEL_MAGIC.to_le_bytes());
            probe_hdr[4..8].copy_from_slice(&NATIVE_ADRENO_PROBE_METHOD.to_le_bytes());

            let mut last_kr: IoReturn = dkr;
            if let Some(selector) = discover_tunnel_selector(|s| {
                let st = unsafe {
                    IOConnectCallStructMethod(
                        connect,
                        s,
                        probe_hdr.as_ptr(),
                        probe_hdr.len(),
                        core::ptr::null_mut(),
                        core::ptr::null_mut(),
                    )
                };
                last_kr = st;
                st
            }) {
                return Ok(Self {
                    connect,
                    channel: TransportChannel::Tunnel { selector },
                });
            }

            // No selector in 0..256 admitted by sandbox: try `0xC0DE` mailbox fallback
            // (`NativeAdrenoUserTest.h:83-88`).
            let mut addr: MachVmAddress = 0;
            let mut length: MachVmSize = 0;
            let mkr = unsafe {
                IOConnectMapMemory64(
                    connect,
                    NATIVE_ADRENO_MAILBOX_MEMORY_TYPE,
                    mach_task_self(),
                    &mut addr,
                    &mut length,
                    K_IO_MAP_ANYWHERE,
                )
            };
            if mkr == KERN_SUCCESS && addr != 0 && length >= 4096 {
                let base = addr as *mut u32;
                let magic = unsafe { read_volatile(base) };
                if magic == NATIVE_ADRENO_MAILBOX_MAGIC {
                    return Ok(Self {
                        connect,
                        channel: TransportChannel::Mailbox {
                            base,
                            seq: 0,
                            poisoned: false,
                        },
                    });
                }
                unsafe {
                    let _ = IOConnectUnmapMemory64(
                        connect,
                        NATIVE_ADRENO_MAILBOX_MEMORY_TYPE,
                        mach_task_self(),
                        addr,
                    );
                }
            }

            unsafe {
                let _ = IOServiceClose(connect);
            }
            Err(XnuAdrenoError::IoKitError {
                method: NATIVE_ADRENO_PROBE_METHOD,
                status: if mkr != KERN_SUCCESS { mkr } else { last_kr },
            })
        }

        pub const fn raw_connect(&self) -> IoConnect {
            self.connect
        }

        /// Returns `(connect, selector)` if running over sandbox-admitted tunnel or Sm8750Gpu
        /// Direct ABI (`DIRECT_ABI_SELECTOR`) allowing lock-free `WAIT_FENCE`, or `None` for
        /// the single-page `0xC0DE` mailbox.
        pub const fn wait_fence_handle(&self) -> Option<(IoConnect, u32)> {
            match self.channel {
                TransportChannel::Tunnel { selector } => Some((self.connect, selector)),
                TransportChannel::Direct => Some((self.connect, DIRECT_ABI_SELECTOR)),
                TransportChannel::Mailbox { .. } => None,
            }
        }

        pub const fn is_direct(&self) -> bool {
            matches!(self.channel, TransportChannel::Direct)
        }

        pub const fn is_mailbox(&self) -> bool {
            matches!(self.channel, TransportChannel::Mailbox { .. })
        }

        fn call_mailbox(
            base: *mut u32,
            seq_slot: &mut u32,
            poisoned: &mut bool,
            abi_method: u32,
            input: &[u8],
            output: &mut [u8],
        ) -> Result<usize, XnuAdrenoError> {
            // P1-2: Once a mailbox RPC times out, nativeAdrenoMailboxPoller may still complete
            // the stale request asynchronously and overwrite the shared page. Poison the channel
            // permanently so subsequent RPCs never read torn or mismatched replies.
            if *poisoned {
                return Err(XnuAdrenoError::IoKitError {
                    method: abi_method,
                    status: -2,
                });
            }
            if input.len() > NATIVE_ADRENO_MAILBOX_MAX_BYTES
                || output.len() > NATIVE_ADRENO_MAILBOX_MAX_BYTES
            {
                return Err(XnuAdrenoError::InvalidArgument(
                    "mailbox payload exceeds 0x700 bytes",
                ));
            }
            unsafe {
                if !input.is_empty() {
                    let in_dst = base.add(0x10).cast::<u8>();
                    core::ptr::copy_nonoverlapping(input.as_ptr(), in_dst, input.len());
                }
                write_volatile(base.add(3), abi_method);
                write_volatile(base.add(5), input.len() as u32);
                write_volatile(base.add(6), output.len() as u32);
                fence(Ordering::SeqCst);
                let next_seq = seq_slot.wrapping_add(1);
                *seq_slot = if next_seq == 0 { 1 } else { next_seq };
                let seq = *seq_slot;
                write_volatile(base.add(1), seq);
                fence(Ordering::SeqCst);

                let mut done = false;
                for _ in 0..6000 {
                    if read_volatile(base.add(2)) == seq {
                        done = true;
                        break;
                    }
                    std::thread::sleep(Duration::from_micros(500));
                }
                if !done {
                    *poisoned = true;
                    return Err(XnuAdrenoError::IoKitError {
                        method: abi_method,
                        status: -2,
                    });
                }
                fence(Ordering::SeqCst);
                let status = read_volatile(base.add(4)) as i32;
                if status != 0 {
                    return Err(XnuAdrenoError::IoKitError {
                        method: abi_method,
                        status,
                    });
                }
                if !output.is_empty() {
                    let out_src = base.add(0x200).cast::<u8>();
                    core::ptr::copy_nonoverlapping(out_src, output.as_mut_ptr(), output.len());
                }
            }
            Ok(output.len())
        }
    }

    impl Drop for IoKitAdrenoTransport {
        fn drop(&mut self) {
            if self.connect != 0 {
                if let TransportChannel::Mailbox { base, .. } = self.channel {
                    if !base.is_null() {
                        unsafe {
                            let _ = IOConnectUnmapMemory64(
                                self.connect,
                                NATIVE_ADRENO_MAILBOX_MEMORY_TYPE,
                                mach_task_self(),
                                base as MachVmAddress,
                            );
                        }
                    }
                }
                unsafe {
                    let _ = IOServiceClose(self.connect);
                }
                self.connect = 0;
            }
        }
    }

    impl XnuAdrenoTransport for IoKitAdrenoTransport {
        fn supports_submit(&self) -> bool {
            !self.is_mailbox()
        }

        fn is_direct_abi(&self) -> bool {
            self.is_direct()
        }

        fn call_tunnel(
            &mut self,
            abi_method: u32,
            input: &[u8],
            output: &mut [u8],
        ) -> Result<usize, XnuAdrenoError> {
            match &mut self.channel {
                TransportChannel::Mailbox { base, seq, poisoned } => {
                    Self::call_mailbox(*base, seq, poisoned, abi_method, input, output)
                }
                TransportChannel::Direct => {
                    call_tunnel_raw(self.connect, DIRECT_ABI_SELECTOR, abi_method, input, output)
                }
                TransportChannel::Tunnel { selector } => {
                    call_tunnel_raw(self.connect, *selector, abi_method, input, output)
                }
            }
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

        fn map_status_page(&mut self) -> Option<*const NativeAdrenoSharedStatus> {
            let mut addr: MachVmAddress = 0;
            let mut size: MachVmSize = 0;
            let kr = unsafe {
                IOConnectMapMemory64(
                    self.connect,
                    status_page::MEMORY_TYPE,
                    mach_task_self(),
                    &mut addr,
                    &mut size,
                    K_IO_MAP_ANYWHERE,
                )
            };
            if kr != KERN_SUCCESS || addr == 0 {
                return None;
            }
            if (size as usize) < size_of::<NativeAdrenoSharedStatus>() {
                unsafe {
                    let _ = IOConnectUnmapMemory64(
                        self.connect,
                        status_page::MEMORY_TYPE,
                        mach_task_self(),
                        addr,
                    );
                }
                return None;
            }
            let ptr = addr as *const NativeAdrenoSharedStatus;
            let (magic, version) = unsafe {
                (
                    core::ptr::read_volatile(&(*ptr).magic),
                    core::ptr::read_volatile(&(*ptr).version),
                )
            };
            if magic != status_page::MAGIC || version != status_page::VERSION {
                unsafe {
                    let _ = IOConnectUnmapMemory64(
                        self.connect,
                        status_page::MEMORY_TYPE,
                        mach_task_self(),
                        addr,
                    );
                }
                return None;
            }
            Some(ptr)
        }

        fn unmap_status_page(&mut self, ptr: *const NativeAdrenoSharedStatus) {
            if !ptr.is_null() && self.connect != 0 {
                unsafe {
                    let _ = IOConnectUnmapMemory64(
                        self.connect,
                        status_page::MEMORY_TYPE,
                        mach_task_self(),
                        ptr as MachVmAddress,
                    );
                }
            }
        }

        fn map_fence_page(&mut self) -> Option<*const NativeAdrenoAbiFencePage> {
            let mut addr: MachVmAddress = 0;
            let mut size: MachVmSize = 0;
            let kr = unsafe {
                IOConnectMapMemory64(
                    self.connect,
                    fence_page::MEMORY_TYPE,
                    mach_task_self(),
                    &mut addr,
                    &mut size,
                    K_IO_MAP_ANYWHERE | K_IO_MAP_READ_ONLY,
                )
            };
            if kr != KERN_SUCCESS || addr == 0 {
                return None;
            }
            if (size as usize) < size_of::<NativeAdrenoAbiFencePage>() {
                unsafe {
                    let _ = IOConnectUnmapMemory64(
                        self.connect,
                        fence_page::MEMORY_TYPE,
                        mach_task_self(),
                        addr,
                    );
                }
                return None;
            }
            let ptr = addr as *const NativeAdrenoAbiFencePage;
            let (magic, version) = unsafe {
                let m = &*(&(*ptr).magic as *const u32 as *const core::sync::atomic::AtomicU32);
                let v = &*(&(*ptr).version as *const u32 as *const core::sync::atomic::AtomicU32);
                (m.load(Ordering::Acquire), v.load(Ordering::Acquire))
            };
            if magic != fence_page::MAGIC || version != fence_page::VERSION {
                unsafe {
                    let _ = IOConnectUnmapMemory64(
                        self.connect,
                        fence_page::MEMORY_TYPE,
                        mach_task_self(),
                        addr,
                    );
                }
                return None;
            }
            Some(ptr)
        }

        fn unmap_fence_page(&mut self, ptr: *const NativeAdrenoAbiFencePage) {
            if !ptr.is_null() && self.connect != 0 {
                unsafe {
                    let _ = IOConnectUnmapMemory64(
                        self.connect,
                        fence_page::MEMORY_TYPE,
                        mach_task_self(),
                        ptr as MachVmAddress,
                    );
                }
            }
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
    mapped_permissions: u32,
    backing: Vec<u8>,
    cpu_token: Option<u32>,
}

// SAFETY: Used strictly under `&mut self` in single-owner tests.
unsafe impl Send for MockKernelBo {}

pub struct MockXnuTransport {
    pub params_flags: u32,
    pub direct_abi: bool,
    pub device_flags_override: Option<u32>,
    pub chip_id_override: Option<u32>,
    pub va_size_override: Option<u64>,
    pub fail_method: Option<u32>,
    /// Return `kIOReturnBusy` (`0xe000_02d5`) for the next N submit calls to test busy retry backoff.
    pub fail_submit_busy_count: u32,
    pub submit_busy_rejections: u32,
    pub fail_map_cpu_view: bool,
    /// When true, mirrors UniXNU `NativeAdrenoVm::preflight` (`aliasClass` check): rejects
    /// `BO_MAP` with `kIOReturnBadArgument` (`-536_870_206`) if another live imported BO covers
    /// overlapping host addresses with different `permissions & WRITE` (RO coherent vs RW non-coherent).
    pub enforce_import_alias_class: bool,
    pub last_mapped_permissions: Option<u32>,
    pub last_mapped_writeback: Option<u32>,
    pub last_mapped_shareability: Option<u32>,
    pub last_mapped_reserved: Option<u32>,
    /// Simulate kernel rejecting WB-IS coherent RW import (e.g. owner_uncached_ WC surface / boot-arg off).
    pub reject_rw_coherent_map: bool,
    /// Simulate kernel `entry->memory.ownerUncached()` (all pages verified VM_MEM_NOT_CACHEABLE / WC).
    pub mock_import_is_uncached: bool,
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
    pub get_status_calls: u64,
    pub wait_fence_calls: u64,
    pub manifest_submit_calls: u64,
    /// Method 21 calls that reached the kernel, and those it accepted.
    pub manifest_flex_attempts: u64,
    pub manifest_flex_submit_calls: u64,
    /// Bytes of the last accepted Method 21 record.
    pub last_flex_wire_bytes: usize,
    /// Refuse Method 21 with `kIOReturnUnsupported` although `params_flags` advertises it.
    pub reject_manifest_flex: bool,
    pub last_manifest_flags: u32,
    pub last_manifest_accesses: Vec<(u64, u32, u32, u64)>,
    pub last_submitted_buffers: Vec<crate::abi::NativeAdrenoAbiSubmitBuffer>,
    pub status_page_box: Box<NativeAdrenoSharedStatus>,
    pub auto_retire_status_page: bool,
    pub fence_page_box: Box<NativeAdrenoAbiFencePage>,
    pub auto_retire_fence_page: bool,
    pub display_hold_calls: Vec<(u64, u32)>,
    next_display_hold_ticket: u64,
}

impl Default for MockXnuTransport {
    fn default() -> Self {
        let sp = Box::new(NativeAdrenoSharedStatus {
            magic: status_page::MAGIC,
            version: status_page::VERSION,
            seq: 2,
            flags: status_page::FLAG_IRQ_RETIRE,
            submitted: 0,
            global_retired: 0,
            ring_retired: [0, 0],
            fault_epoch: 0,
            suspends: 0,
            recovery_epoch: 0,
            reserved: [0; 5],
        });
        let fp = Box::new(NativeAdrenoAbiFencePage {
            magic: fence_page::MAGIC,
            version: fence_page::VERSION,
            retired: 0,
            flags: 0,
            epoch: 1,
            reserved: 0,
        });
        Self {
            params_flags: params_flags::HOST_IMPORT | params_flags::OWNED_COHERENT,
            direct_abi: false,
            device_flags_override: None,
            chip_id_override: None,
            va_size_override: None,
            fail_method: None,
            fail_submit_busy_count: 0,
            submit_busy_rejections: 0,
            fail_map_cpu_view: false,
            enforce_import_alias_class: false,
            last_mapped_permissions: None,
            last_mapped_writeback: None,
            last_mapped_shareability: None,
            last_mapped_reserved: None,
            reject_rw_coherent_map: false,
            mock_import_is_uncached: false,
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
            get_status_calls: 0,
            wait_fence_calls: 0,
            manifest_submit_calls: 0,
            manifest_flex_attempts: 0,
            manifest_flex_submit_calls: 0,
            last_flex_wire_bytes: 0,
            reject_manifest_flex: false,
            last_manifest_flags: 0,
            last_manifest_accesses: Vec::new(),
            last_submitted_buffers: Vec::new(),
            status_page_box: sp,
            auto_retire_status_page: true,
            fence_page_box: fp,
            auto_retire_fence_page: true,
            display_hold_calls: Vec::new(),
            next_display_hold_ticket: 1,
        }
    }
}

impl MockXnuTransport {
    /// Constructs a mock transport mirroring real `Sm8750Gpu` (Adreno 830 / OPD2413):
    /// direct IOKit selectors `1..=17`, `chip_id = 0x44050001`, `params.flags = HOST_IMPORT | GPU_PRIVATE`,
    /// `device_flags = CLIENT_IOVA`, and read-only `'FN'` retired-fence page v2.
    pub fn new_sm8750_direct() -> Self {
        let mut tr = Self::default();
        tr.direct_abi = true;
        tr.chip_id_override = Some(ADRENO830_CHIP_ID);
        tr.params_flags = params_flags::HOST_IMPORT | params_flags::GPU_PRIVATE;
        tr.device_flags_override = Some(device_flags::CLIENT_IOVA);
        tr
    }

    pub fn publish_mock_fence_page(&mut self, retired: u32, flags: u32, epoch: u32) {
        self.fence_page_box.retired = retired;
        self.fence_page_box.flags = flags;
        self.fence_page_box.epoch = epoch;
    }
    pub fn live_bo_count(&self) -> usize {
        self.bos.len()
    }

    pub fn live_cpu_token_count(&self) -> usize {
        self.tokens.len()
    }

    pub fn bo_bytes(&self, handle: u64) -> Option<&[u8]> {
        self.bos.get(&handle).map(|b| b.backing.as_slice())
    }

    pub fn publish_mock_status_page(
        &mut self,
        flags: u32,
        submitted: u32,
        global_retired: u32,
        ring_retired: [u32; 2],
        fault_epoch: u32,
        suspends: u32,
    ) {
        let next_even = self.status_page_box.seq.wrapping_add(2);
        self.status_page_box.seq = next_even.wrapping_sub(1);
        self.status_page_box.flags = flags;
        self.status_page_box.submitted = submitted;
        self.status_page_box.global_retired = global_retired;
        self.status_page_box.ring_retired = ring_retired;
        self.status_page_box.fault_epoch = fault_epoch;
        self.status_page_box.suspends = suspends;
        self.status_page_box.seq = next_even;
    }
}

impl XnuAdrenoTransport for MockXnuTransport {
    fn call_tunnel(
        &mut self,
        abi_method: u32,
        input: &[u8],
        output: &mut [u8],
    ) -> Result<usize, XnuAdrenoError> {
        if self.fail_method == Some(abi_method) {
            return Err(XnuAdrenoError::IoKitError {
                method: abi_method,
                status: -536_870_212, // kIOReturnError
            });
        }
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
                let chip_id = self.chip_id_override.unwrap_or(ADRENO740_CHIP_ID);
                let prof = gpu_profile_for_chip_or_default(chip_id);
                let info = NativeAdrenoAbiDeviceInfo {
                    chip_id,
                    gmem_bytes: prof.gmem_total_bytes,
                    gmem_base: prof.gmem_base,
                    uche_trap_base: prof.uche_trap_base,
                    va_start: ADRENO740_VA_START,
                    va_size: self.va_size_override.unwrap_or(ADRENO740_VA_SIZE),
                    highest_bank_bit: prof.highest_bank_bit,
                    ubwc_swizzle: prof.ubwc_swizzle,
                    macrotile_mode: prof.macrotile_mode,
                    ubwc_version: prof.ubwc_version,
                    flags: self
                        .device_flags_override
                        .unwrap_or(device_flags::CLIENT_IOVA | device_flags::CACHED_COHERENT),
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
                        mapped_permissions: 0,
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
                        mapped_permissions: 0,
                        backing: Vec::new(),
                        cpu_token: None,
                    },
                );
                let rep = NativeAdrenoAbiBoAllocReply { handle: h };
                let b = as_bytes(&rep);
                output[..b.len()].copy_from_slice(b);
                Ok(b.len())
            }
            #[cfg(test)]
            method::SET_METADATA => {
                use crate::abi::{NativeAdrenoAbiMetadata, NATIVE_ADRENO_ABI_METADATA_BYTES};
                if input.len() != size_of::<NativeAdrenoAbiMetadata>() {
                    return Err(XnuAdrenoError::AbiMismatch("bad metadata size"));
                }
                let mut req = NativeAdrenoAbiMetadata {
                    handle: 0, bytes: 0, reserved: 0, text: [0; NATIVE_ADRENO_ABI_METADATA_BYTES],
                };
                crate::abi::as_bytes_mut(&mut req).copy_from_slice(input);
                if req.bytes != 4 || &req.text[..4] != b"DPUQ" {
                    return Err(XnuAdrenoError::UnsupportedMethod(abi_method));
                }
                if !self.bos.get(&req.handle).is_some_and(|b| b.imported_ptr.is_some()) {
                    return Err(XnuAdrenoError::InvalidBoHandle);
                }
                Ok(0)
            }
            method::BO_MAP => {
                let mut req = NativeAdrenoAbiBoMap::default();
                crate::abi::as_bytes_mut(&mut req).copy_from_slice(input);
                let (imp_ptr, imp_len) = {
                    let bo = self.bos.get(&req.handle).ok_or(XnuAdrenoError::InvalidBoHandle)?;
                    (bo.imported_ptr.map(|p| p as usize), bo.bytes)
                };
                if self.enforce_import_alias_class {
                    if let Some(a0) = imp_ptr {
                        let a1 = a0.saturating_add(imp_len);
                        let req_write = (req.permissions & crate::abi::map_perm::WRITE) != 0;
                        let conflict = self.bos.iter().any(|(&h, other)| {
                            if h == req.handle || other.iova.is_none() {
                                return false;
                            }
                            let Some(b0) = other.imported_ptr.map(|p| p as usize) else {
                                return false;
                            };
                            let b1 = b0.saturating_add(other.bytes);
                            let overlaps = a0 < b1 && b0 < a1;
                            let other_write =
                                (other.mapped_permissions & crate::abi::map_perm::WRITE) != 0;
                            overlaps && (other_write != req_write)
                        });
                        if conflict {
                            return Err(XnuAdrenoError::IoKitError {
                                method: method::BO_MAP,
                                status: 0xe000_02c2u32 as i32, // kIOReturnBadArgument
                            });
                        }
                    }
                }
                let require_uncached = req.reserved == crate::abi::map_flag::REQUIRE_UNCACHED;
                if req.reserved != 0 && !require_uncached {
                    return Err(XnuAdrenoError::IoKitError {
                        method: method::BO_MAP,
                        status: 0xe000_02c2u32 as i32, // kIOReturnBadArgument
                    });
                }
                if require_uncached {
                    if (self.params_flags & params_flags::IMPORT_UNCACHED_PROBE) == 0
                        || imp_ptr.is_none()
                        || (req.permissions & crate::abi::map_perm::WRITE) == 0
                        || req.writeback != 0
                        || req.shareability != crate::abi::map_perm::SHARE_OUTER
                    {
                        return Err(XnuAdrenoError::IoKitError {
                            method: method::BO_MAP,
                            status: 0xe000_02c2u32 as i32, // kIOReturnBadArgument
                        });
                    }
                    if !self.mock_import_is_uncached {
                        return Err(XnuAdrenoError::IoKitError {
                            method: method::BO_MAP,
                            status: 0xe000_02c7u32 as i32, // kIOReturnUnsupported
                        });
                    }
                }
                if (self.reject_rw_coherent_map || self.mock_import_is_uncached)
                    && imp_ptr.is_some()
                    && (req.permissions & crate::abi::map_perm::WRITE) != 0
                    && req.writeback != 0
                {
                    return Err(XnuAdrenoError::IoKitError {
                        method: method::BO_MAP,
                        status: 0xe000_02c2u32 as i32, // kIOReturnBadArgument
                    });
                }
                let bo = self.bos.get_mut(&req.handle).ok_or(XnuAdrenoError::InvalidBoHandle)?;
                bo.iova = Some(req.iova);
                bo.mapped_permissions = req.permissions;
                self.last_mapped_permissions = Some(req.permissions);
                self.last_mapped_writeback = Some(req.writeback);
                self.last_mapped_shareability = Some(req.shareability);
                self.last_mapped_reserved = Some(req.reserved);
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
                if self.fail_submit_busy_count > 0 {
                    self.fail_submit_busy_count -= 1;
                    self.submit_busy_rejections += 1;
                    return Err(XnuAdrenoError::IoKitError {
                        method: abi_method,
                        status: 0xe000_02d5u32 as i32, // kIOReturnBusy
                    });
                }
                let buffer_count: usize =
                    if input.len() == size_of::<NativeAdrenoAbiSubmit>() {
                        let mut req = NativeAdrenoAbiSubmit::default();
                        crate::abi::as_bytes_mut(&mut req).copy_from_slice(input);
                        if req.buffer_count == 0
                            || req.buffer_count as usize > crate::abi::NATIVE_ADRENO_ABI_MAX_BUFFERS
                        {
                            return Err(XnuAdrenoError::InvalidArgument(
                                "SUBMIT buffer_count out of range",
                            ));
                        }
                        let mut sub_bufs = Vec::with_capacity(req.buffer_count as usize);
                        for i in 0..req.buffer_count as usize {
                            let sb = req.buffers[i];
                            let bo = self.bos.get(&sb.handle).ok_or(XnuAdrenoError::InvalidBoHandle)?;
                            let mapped_iova = bo.iova.ok_or(XnuAdrenoError::InvalidBoHandle)?;
                            if sb.bytes == 0
                                || (sb.bytes & 3) != 0
                                || sb.iova < mapped_iova
                                || sb.iova - mapped_iova > bo.bytes as u64
                                || sb.bytes > (bo.bytes as u64) - (sb.iova - mapped_iova)
                            {
                                return Err(XnuAdrenoError::InvalidArgument("SUBMIT buffer out of BO range"));
                            }
                            self.submitted_words_total += (sb.bytes / 4) as usize;
                            sub_bufs.push(sb);
                        }
                        self.last_submitted_buffers = sub_bufs;
                        req.buffer_count as usize
                    } else if !self.direct_abi
                        && input.len() == size_of::<crate::abi::NativeAdrenoAbiSubmitScoped>()
                    {
                        let mut req = crate::abi::NativeAdrenoAbiSubmitScoped::default();
                        crate::abi::as_bytes_mut(&mut req).copy_from_slice(input);
                        let scoped = (req.reserved & crate::abi::NATIVE_ADRENO_SUBMIT_SCOPED_IMPORTS) != 0;
                        let import_count = if scoped {
                            (req.reserved & crate::abi::NATIVE_ADRENO_SUBMIT_SCOPED_IMPORT_MASK) as usize
                        } else {
                            0
                        };
                        if req.buffer_count == 0
                            || req.buffer_count as usize + import_count
                                > crate::abi::NATIVE_ADRENO_ABI_SCOPED_MAX_BUFFERS
                        {
                            return Err(XnuAdrenoError::InvalidArgument(
                                "scoped SUBMIT counts out of range",
                            ));
                        }
                        for i in 0..req.buffer_count as usize {
                            let sb = req.buffers[i];
                            if !self.bos.contains_key(&sb.handle) {
                                return Err(XnuAdrenoError::InvalidBoHandle);
                            }
                            self.submitted_words_total += (sb.bytes / 4) as usize;
                        }
                        for i in 0..import_count {
                            let sb = req.buffers[req.buffer_count as usize + i];
                            if sb.iova != 0 || (sb.bytes != 1 && sb.bytes != 3) {
                                return Err(XnuAdrenoError::InvalidArgument(
                                    "invalid scoped import entry",
                                ));
                            }
                            if !self.bos.contains_key(&sb.handle) {
                                return Err(XnuAdrenoError::InvalidBoHandle);
                            }
                        }
                        req.buffer_count as usize
                    } else {
                        return Err(XnuAdrenoError::AbiMismatch("bad SUBMIT size"));
                    };
                self.submitted_ib_count += buffer_count;
                let f = self.next_fence;
                self.next_fence += 1;
                self.timestamp_ticks += 1000;
                {
                    let f32v = f as u32;
                    let flags = self.status_page_box.flags;
                    let fe = self.status_page_box.fault_epoch;
                    let su = self.status_page_box.suspends;
                    if self.auto_retire_status_page {
                        self.publish_mock_status_page(flags, f32v, f32v, [f32v, 0], fe, su);
                    } else {
                        let gr = self.status_page_box.global_retired;
                        let rr = self.status_page_box.ring_retired;
                        self.publish_mock_status_page(flags, f32v, gr, rr, fe, su);
                    }
                    if self.auto_retire_fence_page {
                        self.fence_page_box.retired = f32v;
                    }
                }
                let rep = NativeAdrenoAbiSubmitReply { fence: f };
                let b = as_bytes(&rep);
                output[..b.len()].copy_from_slice(b);
                Ok(b.len())
            }
            method::SUBMIT_MANIFEST => {
                if self.direct_abi {
                    return Err(XnuAdrenoError::UnsupportedMethod(abi_method));
                }
                if self.fail_submit_busy_count > 0 {
                    self.fail_submit_busy_count -= 1;
                    self.submit_busy_rejections += 1;
                    return Err(XnuAdrenoError::IoKitError {
                        method: abi_method,
                        status: 0xe000_02d5u32 as i32, // kIOReturnBusy
                    });
                }
                if input.len() != size_of::<NativeAdrenoAbiSubmitManifest>() {
                    return Err(XnuAdrenoError::AbiMismatch("bad SUBMIT_MANIFEST size"));
                }
                let mut req = NativeAdrenoAbiSubmitManifest::default();
                crate::abi::as_bytes_mut(&mut req).copy_from_slice(input);
                if req.base.buffer_count == 0
                    || req.base.buffer_count as usize > crate::abi::NATIVE_ADRENO_ABI_MAX_BUFFERS
                    || req.base.reserved != 0
                    || (req.manifest_flags & !manifest_flags::KNOWN_MASK) != 0
                {
                    return Err(XnuAdrenoError::InvalidArgument("invalid SUBMIT_MANIFEST header"));
                }
                let has_cpu_tags = (req.manifest_flags & manifest_flags::HAS_CPU_TAGS) != 0;
                let max_entries = if has_cpu_tags {
                    NATIVE_ADRENO_ABI_MAX_MANIFEST_ACCESSES
                } else {
                    NATIVE_ADRENO_ABI_MAX_MANIFEST_LEGACY_ACCESSES
                };
                if req.access_count as usize > max_entries {
                    return Err(XnuAdrenoError::InvalidArgument(
                        "SUBMIT_MANIFEST access_count out of range",
                    ));
                }
                let mut sub_bufs = Vec::with_capacity(req.base.buffer_count as usize);
                for i in 0..req.base.buffer_count as usize {
                    let sb = req.base.buffers[i];
                    let bo = self.bos.get(&sb.handle).ok_or(XnuAdrenoError::InvalidBoHandle)?;
                    let mapped_iova = bo.iova.ok_or(XnuAdrenoError::InvalidBoHandle)?;
                    if sb.bytes == 0
                        || (sb.bytes & 3) != 0
                        || sb.iova < mapped_iova
                        || sb.iova - mapped_iova > bo.bytes as u64
                        || sb.bytes > (bo.bytes as u64) - (sb.iova - mapped_iova)
                    {
                        return Err(XnuAdrenoError::InvalidArgument("SUBMIT_MANIFEST buffer out of BO range"));
                    }
                    self.submitted_words_total += (sb.bytes / 4) as usize;
                    sub_bufs.push(sb);
                }
                self.last_submitted_buffers = sub_bufs;
                let mut parsed_accesses = Vec::with_capacity(req.access_count as usize);
                let raw_access_bytes = unsafe {
                    core::slice::from_raw_parts(
                        req.accesses.as_ptr().cast::<u8>(),
                        size_of::<NativeAdrenoAbiSubmitAccessLegacy>()
                            * NATIVE_ADRENO_ABI_MAX_MANIFEST_LEGACY_ACCESSES,
                    )
                };
                for i in 0..req.access_count as usize {
                    let (handle, offset_pages, pages_and_flags, cpu_tag) = if has_cpu_tags {
                        let a = req.accesses[i];
                        (a.handle, a.offset_pages, a.pages_and_flags, a.cpu_tag)
                    } else {
                        let mut leg = NativeAdrenoAbiSubmitAccessLegacy::default();
                        let off = i * size_of::<NativeAdrenoAbiSubmitAccessLegacy>();
                        crate::abi::as_bytes_mut(&mut leg).copy_from_slice(
                            &raw_access_bytes[off..off + size_of::<NativeAdrenoAbiSubmitAccessLegacy>()],
                        );
                        (leg.handle, leg.offset_pages, leg.pages_and_flags, 0u64)
                    };
                    let pages = pages_and_flags & access_flags::PAGE_COUNT_MASK;
                    let acc = (pages_and_flags >> 30) & 3u32;
                    let bo = self.bos.get(&handle).ok_or(XnuAdrenoError::InvalidBoHandle)?;
                    let off_bytes = (offset_pages as u64) << 12;
                    let len_bytes = (pages as u64) << 12;
                    if pages == 0
                        || acc == 0
                        || off_bytes > bo.bytes as u64
                        || len_bytes > (bo.bytes as u64).saturating_sub(off_bytes)
                    {
                        return Err(XnuAdrenoError::InvalidArgument(
                            "SUBMIT_MANIFEST access out of BO bounds",
                        ));
                    }
                    parsed_accesses.push((handle, offset_pages, pages_and_flags, cpu_tag));
                }
                self.manifest_submit_calls += 1;
                self.last_manifest_flags = req.manifest_flags;
                self.last_manifest_accesses = parsed_accesses;
                self.submitted_ib_count += req.base.buffer_count as usize;
                let f = self.next_fence;
                self.next_fence += 1;
                self.timestamp_ticks += 1000;
                {
                    let f32v = f as u32;
                    let flags = self.status_page_box.flags;
                    let fe = self.status_page_box.fault_epoch;
                    let su = self.status_page_box.suspends;
                    if self.auto_retire_status_page {
                        self.publish_mock_status_page(flags, f32v, f32v, [f32v, 0], fe, su);
                    } else {
                        let gr = self.status_page_box.global_retired;
                        let rr = self.status_page_box.ring_retired;
                        self.publish_mock_status_page(flags, f32v, gr, rr, fe, su);
                    }
                    if self.auto_retire_fence_page {
                        self.fence_page_box.retired = f32v;
                    }
                }
                let rep = NativeAdrenoAbiSubmitReply { fence: f };
                let b = as_bytes(&rep);
                output[..b.len()].copy_from_slice(b);
                Ok(b.len())
            }
            method::SUBMIT_MANIFEST_FLEX => {
                if self.direct_abi {
                    return Err(XnuAdrenoError::UnsupportedMethod(abi_method));
                }
                // The kernel refuses a method it does not know with kIOReturnUnsupported.
                const K_IORETURN_UNSUPPORTED: i32 = 0xe000_02c7u32 as i32;
                const K_IORETURN_BAD_ARGUMENT: i32 = 0xe000_02c2u32 as i32;
                if (self.params_flags & params_flags::SUBMIT_MANIFEST_FLEX) == 0 {
                    return Err(XnuAdrenoError::IoKitError {
                        method: abi_method,
                        status: K_IORETURN_UNSUPPORTED,
                    });
                }
                self.manifest_flex_attempts += 1;
                if self.reject_manifest_flex {
                    return Err(XnuAdrenoError::IoKitError {
                        method: abi_method,
                        status: K_IORETURN_UNSUPPORTED,
                    });
                }
                let bad = Err(XnuAdrenoError::IoKitError {
                    method: abi_method,
                    status: K_IORETURN_BAD_ARGUMENT,
                });
                let hdr_len = size_of::<NativeAdrenoAbiSubmitManifestFlexHdr>();
                if input.len() < hdr_len || input.len() > NATIVE_ADRENO_ABI_MAX_MANIFEST_FLEX_WIRE_BYTES {
                    return bad;
                }
                let mut hdr = NativeAdrenoAbiSubmitManifestFlexHdr::default();
                crate::abi::as_bytes_mut(&mut hdr).copy_from_slice(&input[..hdr_len]);
                let (n_ib, n_acc) = (hdr.buffer_count as usize, hdr.access_count as usize);
                if n_ib == 0
                    || n_ib > NATIVE_ADRENO_ABI_MAX_MANIFEST_FLEX_BUFFERS
                    || n_acc > NATIVE_ADRENO_ABI_MAX_MANIFEST_FLEX_ACCESSES
                    || n_ib + n_acc > NATIVE_ADRENO_ABI_MAX_MANIFEST_FLEX_ENTRIES
                    || hdr.reserved != 0
                    || (hdr.manifest_flags & !manifest_flags::KNOWN_MASK) != 0
                    || input.len() != hdr_len + 24 * (n_ib + n_acc)
                {
                    return bad;
                }
                let mut sub_bufs = Vec::with_capacity(n_ib);
                for i in 0..n_ib {
                    let mut sb = crate::abi::NativeAdrenoAbiSubmitBuffer::default();
                    let off = hdr_len + 24 * i;
                    crate::abi::as_bytes_mut(&mut sb).copy_from_slice(&input[off..off + 24]);
                    let bo = self.bos.get(&sb.handle).ok_or(XnuAdrenoError::InvalidBoHandle)?;
                    let mapped_iova = bo.iova.ok_or(XnuAdrenoError::InvalidBoHandle)?;
                    if sb.bytes == 0
                        || (sb.bytes & 3) != 0
                        || sb.iova < mapped_iova
                        || sb.iova - mapped_iova > bo.bytes as u64
                        || sb.bytes > (bo.bytes as u64) - (sb.iova - mapped_iova)
                    {
                        return bad;
                    }
                    self.submitted_words_total += (sb.bytes / 4) as usize;
                    sub_bufs.push(sb);
                }
                let has_cpu_tags = (hdr.manifest_flags & manifest_flags::HAS_CPU_TAGS) != 0;
                let mut parsed_accesses = Vec::with_capacity(n_acc);
                for i in 0..n_acc {
                    let mut a = crate::abi::NativeAdrenoAbiSubmitAccess::default();
                    let off = hdr_len + 24 * (n_ib + i);
                    crate::abi::as_bytes_mut(&mut a).copy_from_slice(&input[off..off + 24]);
                    let pages = a.pages_and_flags & access_flags::PAGE_COUNT_MASK;
                    let acc = (a.pages_and_flags >> 30) & 3u32;
                    let bo = self.bos.get(&a.handle).ok_or(XnuAdrenoError::InvalidBoHandle)?;
                    let off_bytes = (a.offset_pages as u64) << 12;
                    let len_bytes = (pages as u64) << 12;
                    if pages == 0
                        || acc == 0
                        || off_bytes > bo.bytes as u64
                        || len_bytes > (bo.bytes as u64).saturating_sub(off_bytes)
                    {
                        return bad;
                    }
                    let cpu_tag = if has_cpu_tags { a.cpu_tag } else { 0 };
                    parsed_accesses.push((a.handle, a.offset_pages, a.pages_and_flags, cpu_tag));
                }
                self.last_submitted_buffers = sub_bufs;
                self.manifest_flex_submit_calls += 1;
                self.last_flex_wire_bytes = input.len();
                self.last_manifest_flags = hdr.manifest_flags;
                self.last_manifest_accesses = parsed_accesses;
                self.submitted_ib_count += n_ib;
                let f = self.next_fence;
                self.next_fence += 1;
                self.timestamp_ticks += 1000;
                {
                    let f32v = f as u32;
                    let flags = self.status_page_box.flags;
                    let fe = self.status_page_box.fault_epoch;
                    let su = self.status_page_box.suspends;
                    if self.auto_retire_status_page {
                        self.publish_mock_status_page(flags, f32v, f32v, [f32v, 0], fe, su);
                    } else {
                        let gr = self.status_page_box.global_retired;
                        let rr = self.status_page_box.ring_retired;
                        self.publish_mock_status_page(flags, f32v, gr, rr, fe, su);
                    }
                    if self.auto_retire_fence_page {
                        self.fence_page_box.retired = f32v;
                    }
                }
                let rep = NativeAdrenoAbiSubmitReply { fence: f };
                let b = as_bytes(&rep);
                output[..b.len()].copy_from_slice(b);
                Ok(b.len())
            }
            method::GET_SURFACE_GEN => {
                if input.len() != size_of::<NativeAdrenoAbiSurfaceGenQuery>() {
                    return Err(XnuAdrenoError::AbiMismatch("bad GET_SURFACE_GEN size"));
                }
                let mut req = NativeAdrenoAbiSurfaceGenQuery::default();
                crate::abi::as_bytes_mut(&mut req).copy_from_slice(input);
                if !self.bos.contains_key(&req.handle) {
                    return Err(XnuAdrenoError::InvalidBoHandle);
                }
                let rep = NativeAdrenoAbiSurfaceGenReply { surface_gen: 1 };
                let b = as_bytes(&rep);
                output[..b.len()].copy_from_slice(b);
                Ok(b.len())
            }
            method::WAIT_FENCE => {
                self.wait_fence_calls += 1;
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
                self.get_status_calls += 1;
                let rep = NativeAdrenoAbiStatus {
                    faults: self.faults,
                    suspends: self.suspends,
                };
                let b = as_bytes(&rep);
                output[..b.len()].copy_from_slice(b);
                Ok(b.len())
            }
            method::SET_PRIORITY => {
                if self.direct_abi {
                    // Sm8750Gpu selector 17 is DISPLAY_HOLD (16B -> 8B), never SET_PRIORITY (8B -> 0B).
                    if input.len() != size_of::<NativeAdrenoAbiDisplayHold>()
                        || output.len() != size_of::<NativeAdrenoAbiDisplayHoldReply>()
                    {
                        return Err(XnuAdrenoError::AbiMismatch("bad DISPLAY_HOLD size"));
                    }
                    let mut req = NativeAdrenoAbiDisplayHold::default();
                    crate::abi::as_bytes_mut(&mut req).copy_from_slice(input);
                    if req.reserved != 0 {
                        return Err(XnuAdrenoError::InvalidArgument("non-zero DisplayHold reserved"));
                    }
                    self.display_hold_calls.push((req.ticket, req.op));
                    let ticket = match req.op {
                        display_hold_op::TAKE_OR_END if req.ticket == 0 => {
                            let t = self.next_display_hold_ticket;
                            self.next_display_hold_ticket = t.wrapping_add(1).max(1);
                            t
                        }
                        display_hold_op::TAKE_OR_END | display_hold_op::ABANDON => req.ticket,
                        display_hold_op::NOTE_SYNC => 0,
                        _ => {
                            return Err(XnuAdrenoError::InvalidArgument("invalid DisplayHold op"));
                        }
                    };
                    let rep = NativeAdrenoAbiDisplayHoldReply { ticket };
                    let b = as_bytes(&rep);
                    output[..b.len()].copy_from_slice(b);
                    return Ok(b.len());
                }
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
        if self.fail_map_cpu_view {
            return Err(XnuAdrenoError::IoKitError {
                method: method::BO_CPU_MAP,
                status: -536_870_212,
            });
        }
        let &handle = self.tokens.get(&token).ok_or(XnuAdrenoError::InvalidBoHandle)?;
        let bo = self.bos.get_mut(&handle).ok_or(XnuAdrenoError::InvalidBoHandle)?;
        Ok((bo.backing.as_mut_ptr(), bo.bytes))
    }

    fn unmap_cpu_view(&mut self, _token: u32, _addr: *mut u8) -> Result<(), XnuAdrenoError> {
        Ok(())
    }

    fn is_direct_abi(&self) -> bool {
        self.direct_abi
    }

    fn map_status_page(&mut self) -> Option<*const NativeAdrenoSharedStatus> {
        if !self.direct_abi && (self.params_flags & params_flags::STATUS_PAGE) != 0 {
            Some(&*self.status_page_box as *const NativeAdrenoSharedStatus)
        } else {
            None
        }
    }

    fn map_fence_page(&mut self) -> Option<*const NativeAdrenoAbiFencePage> {
        if self.direct_abi
            && self.fence_page_box.magic == fence_page::MAGIC
            && self.fence_page_box.version == fence_page::VERSION
        {
            Some(&*self.fence_page_box as *const NativeAdrenoAbiFencePage)
        } else {
            None
        }
    }
}
