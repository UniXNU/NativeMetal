// SPDX-License-Identifier: BSD-2-Clause-Patent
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
    access_flags, as_bytes, device_flags, manifest_flags, method, params_flags, status_page,
    NativeAdrenoAbiBoAlloc, NativeAdrenoAbiBoAllocReply, NativeAdrenoAbiBoCpuMap,
    NativeAdrenoAbiBoCpuMapReply, NativeAdrenoAbiBoCpuUnmap, NativeAdrenoAbiBoFree,
    NativeAdrenoAbiBoImport, NativeAdrenoAbiBoMap, NativeAdrenoAbiBoMapReply,
    NativeAdrenoAbiDeviceInfo, NativeAdrenoAbiParams, NativeAdrenoAbiQueueReply,
    NativeAdrenoAbiStatus, NativeAdrenoAbiSubmit, NativeAdrenoAbiSubmitAccessLegacy,
    NativeAdrenoAbiSubmitManifest, NativeAdrenoAbiSubmitManifestFlexHdr, NativeAdrenoAbiSubmitReply,
    NativeAdrenoAbiSurfaceGenQuery,
    NativeAdrenoAbiSurfaceGenReply, NativeAdrenoAbiTimestamp, NativeAdrenoAbiWaitFence,
    NativeAdrenoSharedStatus, NgpMode, NATIVE_ADRENO_ABI_MAX_MANIFEST_ACCESSES,
    NATIVE_ADRENO_ABI_MAX_MANIFEST_FLEX_ACCESSES, NATIVE_ADRENO_ABI_MAX_MANIFEST_FLEX_BUFFERS,
    NATIVE_ADRENO_ABI_MAX_MANIFEST_FLEX_ENTRIES, NATIVE_ADRENO_ABI_MAX_MANIFEST_FLEX_WIRE_BYTES,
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

/// # Safety
/// Mappings must remain valid for their advertised size until explicitly
/// unmapped, freed or closed by the owning backend. Shared references and
/// other handles must never be able to revoke or replace them.
pub unsafe trait XnuAdrenoTransport: Send {
    /// Terminal for all operations except checked close, even if close failed.
    fn is_closed(&self) -> bool;

    /// Only success proves that the user client released its mappings.
    /// A failed close must never turn into success merely because the handle is gone.
    fn close_connection(&mut self) -> Result<(), i32>;

    /// The owning connection for unlocked IOKit operations, valid until close.
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    fn direct_tunnel(&self) -> Option<(u32, u32)> {
        None
    }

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

    /// Maps the read-only shared fence/status page (`NativeAdrenoStatusPageType = 'STAT'`) when
    /// advertised via `params_flags::STATUS_PAGE` (`M4.9 R2-1`).
    fn map_status_page(&mut self) -> Option<*const NativeAdrenoSharedStatus> {
        None
    }

    /// Unmaps a previously mapped shared status page.
    fn unmap_status_page(&mut self, _ptr: *const NativeAdrenoSharedStatus) {}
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
        Closed,
        Tunnel { selector: u32 },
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
    pub(crate) fn call_tunnel_raw(
        connect: IoConnect,
        selector: u32,
        abi_method: u32,
        input: &[u8],
        output: &mut [u8],
    ) -> Result<usize, XnuAdrenoError> {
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
        let mut out_len = output.len();
        let (out_ptr, out_len_ptr) = if out_len == 0 {
            (core::ptr::null_mut(), core::ptr::null_mut())
        } else {
            (output.as_mut_ptr(), &mut out_len as *mut usize)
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
    pub(crate) fn map_cpu_view_raw(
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

    /// # Safety
    /// The caller must exclusively own this live connection's token and CPU view
    /// and exclude all readers until unmapping completes.
    pub(crate) unsafe fn unmap_cpu_view_raw(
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

            let mut probe_hdr = [0u8; 8];
            probe_hdr[0..4].copy_from_slice(&NATIVE_ADRENO_TUNNEL_MAGIC.to_le_bytes());
            probe_hdr[4..8].copy_from_slice(&NATIVE_ADRENO_PROBE_METHOD.to_le_bytes());

            let mut last_kr: IoReturn = -1;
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

        /// Returns `(connect, selector)` if running over direct sandbox-admitted tunnel
        /// (allowing lock-free `WAIT_FENCE`), or `None` if using the single-page `0xC0DE` mailbox.
        pub const fn wait_fence_handle(&self) -> Option<(IoConnect, u32)> {
            match self.channel {
                TransportChannel::Tunnel { selector } => Some((self.connect, selector)),
                TransportChannel::Mailbox { .. } | TransportChannel::Closed => None,
            }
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
                for iter in 0..6064u32 {
                    if read_volatile(base.add(2)) == seq {
                        done = true;
                        break;
                    }
                    if iter < 32 {
                        core::hint::spin_loop();
                    } else if iter < 64 {
                        std::thread::yield_now();
                    } else if iter < 128 {
                        std::thread::sleep(Duration::from_micros(50));
                    } else {
                        std::thread::sleep(Duration::from_micros(500));
                    }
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
                let _ = self.close_connection();
            }
        }
    }

    // SAFETY: The transport owns the connection and its kernel mappings.
    unsafe impl XnuAdrenoTransport for IoKitAdrenoTransport {
        fn is_closed(&self) -> bool {
            matches!(self.channel, TransportChannel::Closed)
        }

        fn close_connection(&mut self) -> Result<(), i32> {
            // IOServiceClose may consume the send right even on error. Never
            // issue a second close on a potentially recycled Mach port name.
            let channel = std::mem::replace(&mut self.channel, TransportChannel::Closed);
            let connect = std::mem::take(&mut self.connect);
            if connect == 0 {
                return Err(-1);
            }
            if let TransportChannel::Mailbox { base, .. } = channel {
                if !base.is_null() {
                    unsafe {
                        let _ = IOConnectUnmapMemory64(
                            connect,
                            NATIVE_ADRENO_MAILBOX_MEMORY_TYPE,
                            mach_task_self(),
                            base as MachVmAddress,
                        );
                    }
                }
            }
            match unsafe { IOServiceClose(connect) } {
                KERN_SUCCESS => Ok(()),
                status => Err(status),
            }
        }

        fn direct_tunnel(&self) -> Option<(u32, u32)> {
            self.wait_fence_handle()
        }

        fn supports_submit(&self) -> bool {
            matches!(self.channel, TransportChannel::Tunnel { .. })
        }

        fn call_tunnel(
            &mut self,
            abi_method: u32,
            input: &[u8],
            output: &mut [u8],
        ) -> Result<usize, XnuAdrenoError> {
            match &mut self.channel {
                TransportChannel::Closed => Err(XnuAdrenoError::ConnectionClosed),
                TransportChannel::Mailbox { base, seq, poisoned } => {
                    Self::call_mailbox(*base, seq, poisoned, abi_method, input, output)
                }
                TransportChannel::Tunnel { selector } => {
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

                    let mut out_len = output.len();
                    let (out_ptr, out_len_ptr) = if out_len == 0 {
                        (core::ptr::null_mut(), core::ptr::null_mut())
                    } else {
                        (output.as_mut_ptr(), &mut out_len as *mut usize)
                    };
                    let kr: IoReturn = unsafe {
                        IOConnectCallStructMethod(
                            self.connect,
                            *selector,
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
            }
        }

        fn map_cpu_view(&mut self, token: u32) -> Result<(*mut u8, usize), XnuAdrenoError> {
            if self.is_closed() {
                return Err(XnuAdrenoError::ConnectionClosed);
            }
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
            if self.is_closed() {
                return Err(XnuAdrenoError::ConnectionClosed);
            }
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
            if self.is_closed() {
                return None;
            }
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
    }

    #[test]
    fn close_disarms_mailbox_even_without_a_valid_port() {
        // No IOKit calls. An already consumed port still has to invalidate the channel.
        let mut page = [0u32; 1024];
        let mut tr = IoKitAdrenoTransport {
            connect: 0,
            channel: TransportChannel::Mailbox { base: page.as_mut_ptr(), seq: 0, poisoned: false },
        };
        assert!(tr.close_connection().is_err());
        assert!(tr.is_closed() && !tr.is_mailbox() && !tr.supports_submit());
        assert!(tr.wait_fence_handle().is_none());
        assert_eq!(tr.call_tunnel(method::QUERY, &[], &mut []), Err(XnuAdrenoError::ConnectionClosed));
        assert_eq!(page, [0; 1024]);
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
    backing_pa: Option<u64>,
    host_read_only: bool,
    mapped_permissions: u32,
    backing: Vec<u8>,
    cpu_token: Option<u32>,
    metadata_tag: [u8; 4],
    metadata_bytes: u32,
    ubwc_anchor_handle: u64,
    ubwc_anchor_pa: u64,
    anchor_comp_handle: u64,
    anchor_comp_pa: u64,
    anchor_comp_gen: u64,
}

// SAFETY: Used strictly under `&mut self` in single-owner tests.
unsafe impl Send for MockKernelBo {}

const MOCK_UBWC_MAX_ENTRIES: usize = 64;

fn mock_ubwc_covers(layout: [u32; 4]) -> bool {
    let [offset, pitch, flags, bytes] = layout;
    let right = u64::from(pitch / 4);
    let bottom = 1u64;
    bytes <= (64u32 << 20)
        && offset >= 4096
        && offset < bytes
        && (offset & 4095) == 0
        && pitch != 0
        && pitch <= 0xffff
        && (pitch & 255) == 0
        && flags != 0
        && flags <= 0xffff
        && (flags & 63) == 0
        && right != 0
        && bottom <= u64::from(bytes - offset) / u64::from(pitch)
        && (right + 15) / 16 <= u64::from(flags)
        && (bottom + 3) / 4 <= u64::from(offset / flags)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MockUbwcCompanion {
    pub anchor_addr: u64,
    pub comp_handle: u64,
    pub comp_addr: u64,
    pub layout: [u32; 4],
    pub comp_gen: u64,
    pub ready: bool,
    pub owned: bool,
}

pub struct MockXnuTransport {
    pub params_flags: u32,
    pub va_size_override: Option<u64>,
    pub fail_method: Option<u32>,
    /// Mock close failures before success. u32::MAX keeps the connection unresolved.
    pub close_failures: u32,
    closed: bool,
    /// Optional status returned as `IoKitError` from `SUBMIT` / `SUBMIT_MANIFEST` / `SUBMIT_MANIFEST_FLEX`.
    pub force_submit_status: Option<i32>,
    pub fail_map_cpu_view: bool,
    pub fail_unmap_cpu_view: bool,
    pub unmap_cpu_view_calls: u32,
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
    /// Simulates operational DPU UBWC readiness (`native_adreno_dpu_ubwc_ready()`).
    /// `"UBWI"` cleanup remains allowed even when this is `false`.
    pub mock_dpu_ubwc_ready: bool,
    /// Optional override for `native_adreno_ubwc_companion_state_ready()` (protocol capability).
    /// When `None`, follows `(self.params_flags & params_flags::UBWC_COMPANION_STATE) != 0`.
    pub mock_ubwc_state_ready: Option<bool>,
    /// Optional simulated active DPU scanout slot physical addresses for `"DPUQ"`.
    /// When `None`, `"DPUQ"` succeeds for any valid anchor while `mock_dpu_ubwc_ready` is true.
    pub mock_scanout_slots: Option<std::collections::BTreeSet<u64>>,
    /// Maps host virtual addresses to explicit physical identities for `BO_IMPORT` so distinct
    /// virtual mappings can exercise PA-collision rules.
    pub mock_import_pa_overrides: BTreeMap<u64, u64>,
    /// Host virtual addresses whose `BO_IMPORT` simulates protection-fallback read-only import
    /// (`entry->memory.readOnly()`).
    pub mock_read_only_import_addrs: std::collections::BTreeSet<u64>,
    pub ubwc_companions: BTreeMap<u64, MockUbwcCompanion>,
    /// Direct `"UBW4"` registry entries keyed by anchor physical address: `(layout, users)`.
    pub ubwc_direct_surfaces: BTreeMap<u64, ([u32; 4], u32)>,
    pub ubwc_meta_events: Vec<([u8; 4], u64, u64)>,
    pub ubwc_query_calls: u64,
    /// Simulated kernel `gUbwcEntries[]` mapping anchor host base address -> paired companion handle.
    pub ubwc_comp_by_anchor: BTreeMap<usize, u64>,
    /// Kernel BO handles that received `"UBW0"` `SET_METADATA` unpair calls.
    pub ubwc_unpair_handles: Vec<u64>,
    /// If non-zero, next `N` `"UBWC"` companion-pair `SET_METADATA` calls return `kIOReturnNoResources`.
    pub ubwc_pair_no_resources_remaining: u32,
    /// If true, `"UBW0"` `SET_METADATA` returns `kIOReturnUnsupported` (simulates older kernel).
    pub ubw0_unsupported: bool,
    /// Exact copy of the most recent `SET_METADATA` request accepted/seen for wire-format verification.
    pub last_metadata_request: Option<crate::abi::NativeAdrenoAbiMetadata>,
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
        Self {
            params_flags: params_flags::HOST_IMPORT | params_flags::OWNED_COHERENT,
            va_size_override: None,
            fail_method: None,
            close_failures: 0,
            closed: false,
            force_submit_status: None,
            fail_map_cpu_view: false,
            fail_unmap_cpu_view: false,
            unmap_cpu_view_calls: 0,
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
            mock_dpu_ubwc_ready: true,
            mock_ubwc_state_ready: None,
            mock_scanout_slots: None,
            mock_import_pa_overrides: BTreeMap::new(),
            mock_read_only_import_addrs: std::collections::BTreeSet::new(),
            ubwc_companions: BTreeMap::new(),
            ubwc_direct_surfaces: BTreeMap::new(),
            ubwc_meta_events: Vec::new(),
            ubwc_query_calls: 0,
            ubwc_comp_by_anchor: BTreeMap::new(),
            ubwc_unpair_handles: Vec::new(),
            ubwc_pair_no_resources_remaining: 0,
            ubw0_unsupported: false,
            last_metadata_request: None,
        }
    }
}

impl MockXnuTransport {
    pub fn live_bo_count(&self) -> usize {
        self.bos.len()
    }

    pub fn live_cpu_token_count(&self) -> usize {
        self.tokens.len()
    }

    pub fn bo_bytes(&self, handle: u64) -> Option<&[u8]> {
        self.bos.get(&handle).map(|b| b.backing.as_slice())
    }

    fn ubwc_state_ready(&self) -> bool {
        self.mock_ubwc_state_ready
            .unwrap_or((self.params_flags & params_flags::UBWC_COMPANION_STATE) != 0)
    }

    fn ubwc_entry_count(&self) -> usize {
        self.ubwc_companions.len() + self.ubwc_direct_surfaces.len()
    }

    fn anchor_alias_paired(&self, self_handle: u64, anchor_pa: u64) -> bool {
        self.bos.iter().any(|(&h, other)| {
            h != self_handle
                && other.imported_ptr.is_some()
                && other.backing_pa == Some(anchor_pa)
                && other.anchor_comp_handle != 0
        })
    }

    fn clear_ubwc_companion_pair(&mut self, anchor_handle: u64, invalidate_registry: bool) -> bool {
        let Some((anchor_pa, comp_handle, comp_gen)) = self.bos.get(&anchor_handle).map(|b| {
            (
                b.backing_pa.unwrap_or(0),
                b.anchor_comp_handle,
                b.anchor_comp_gen,
            )
        }) else {
            return false;
        };
        let mut invalidated = false;
        if invalidate_registry && anchor_pa != 0 && comp_handle != 0 && comp_gen != 0 {
            let matched = self.ubwc_companions.get(&anchor_handle).is_some_and(|e| {
                e.owned
                    && e.anchor_addr == anchor_pa
                    && e.comp_handle == comp_handle
                    && e.comp_gen == comp_gen
            });
            if matched {
                self.ubwc_companions.remove(&anchor_handle);
                self.ubwc_comp_by_anchor.remove(&(anchor_pa as usize));
                invalidated = true;
            }
        }
        if comp_handle != 0 {
            if let Some(comp) = self.bos.get_mut(&comp_handle) {
                if comp.ubwc_anchor_handle == anchor_handle
                    && comp.metadata_bytes == 12
                    && comp.metadata_tag == *b"UBWP"
                {
                    comp.metadata_tag = [0; 4];
                    comp.metadata_bytes = 0;
                    comp.ubwc_anchor_handle = 0;
                    comp.ubwc_anchor_pa = 0;
                }
            }
        }
        if let Some(anchor) = self.bos.get_mut(&anchor_handle) {
            anchor.anchor_comp_handle = 0;
            anchor.anchor_comp_pa = 0;
            anchor.anchor_comp_gen = 0;
        }
        invalidated
    }

    fn clear_ubwc_direct_surface(&mut self, pa: u64) {
        if pa == 0 {
            return;
        }
        if let Some((_, users)) = self.ubwc_direct_surfaces.get_mut(&pa) {
            if *users > 1 {
                *users -= 1;
                return;
            }
        }
        if self.ubwc_direct_surfaces.remove(&pa).is_some()
            && !self.ubwc_companions.values().any(|e| e.anchor_addr == pa)
        {
            self.ubwc_comp_by_anchor.remove(&(pa as usize));
        }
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

// SAFETY: BO storage and the status page have stable, privately owned allocations.
unsafe impl XnuAdrenoTransport for MockXnuTransport {
    fn is_closed(&self) -> bool {
        self.closed
    }

    fn supports_submit(&self) -> bool {
        !self.closed
    }

    fn close_connection(&mut self) -> Result<(), i32> {
        self.closed = true;
        if self.close_failures != 0 {
            if self.close_failures != u32::MAX {
                self.close_failures -= 1;
            }
            return Err(-536_870_212); // kIOReturnError
        }
        self.bos.clear();
        self.tokens.clear();
        Ok(())
    }

    fn call_tunnel(
        &mut self,
        abi_method: u32,
        input: &[u8],
        output: &mut [u8],
    ) -> Result<usize, XnuAdrenoError> {
        if self.closed {
            return Err(XnuAdrenoError::ConnectionClosed);
        }
        // During injected shutdown failures the queue also remains live.
        // This exercises the case where the kernel still owns mapped BOs.
        if self.fail_method == Some(abi_method)
            || (abi_method == method::CLOSE_QUEUE && self.close_failures != 0)
        {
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
                let info = NativeAdrenoAbiDeviceInfo {
                    chip_id: ADRENO740_CHIP_ID,
                    gmem_bytes: ADRENO740_GMEM_BYTES,
                    gmem_base: ADRENO740_GMEM_BASE,
                    uche_trap_base: ADRENO740_UCHE_TRAP_BASE,
                    va_start: ADRENO740_VA_START,
                    va_size: self.va_size_override.unwrap_or(ADRENO740_VA_SIZE),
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
                        backing_pa: None,
                        host_read_only: false,
                        mapped_permissions: 0,
                        backing: vec![0u8; req.bytes as usize],
                        cpu_token: None,
                        metadata_tag: [0; 4],
                        metadata_bytes: 0,
                        ubwc_anchor_handle: 0,
                        ubwc_anchor_pa: 0,
                        anchor_comp_handle: 0,
                        anchor_comp_pa: 0,
                        anchor_comp_gen: 0,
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
                let backing_pa = self
                    .mock_import_pa_overrides
                    .get(&req.address)
                    .copied()
                    .unwrap_or(req.address);
                let host_read_only = self.mock_read_only_import_addrs.contains(&req.address);
                self.bos.insert(
                    h,
                    MockKernelBo {
                        bytes: req.bytes as usize,
                        iova: None,
                        imported_ptr: Some(req.address as *mut u8),
                        backing_pa: Some(backing_pa),
                        host_read_only,
                        mapped_permissions: 0,
                        backing: Vec::new(),
                        cpu_token: None,
                        metadata_tag: [0; 4],
                        metadata_bytes: 0,
                        ubwc_anchor_handle: 0,
                        ubwc_anchor_pa: 0,
                        anchor_comp_handle: 0,
                        anchor_comp_pa: 0,
                        anchor_comp_gen: 0,
                    },
                );
                let rep = NativeAdrenoAbiBoAllocReply { handle: h };
                let b = as_bytes(&rep);
                output[..b.len()].copy_from_slice(b);
                Ok(b.len())
            }
            method::SET_METADATA => {
                use crate::abi::{NativeAdrenoAbiMetadata, NATIVE_ADRENO_ABI_METADATA_BYTES};
                const K_IORETURN_NO_RESOURCES: i32 = 0xe000_02beu32 as i32;
                const K_IORETURN_BAD_ARGUMENT: i32 = 0xe000_02c2u32 as i32;
                const K_IORETURN_UNSUPPORTED: i32 = 0xe000_02c7u32 as i32;
                const K_IORETURN_BUSY: i32 = 0xe000_02d5u32 as i32;
                const K_IORETURN_NOT_FOUND: i32 = 0xe000_02f0u32 as i32;
                if input.len() != size_of::<NativeAdrenoAbiMetadata>() {
                    return Err(XnuAdrenoError::AbiMismatch("bad metadata size"));
                }
                let mut req = NativeAdrenoAbiMetadata {
                    handle: 0, bytes: 0, reserved: 0, text: [0; NATIVE_ADRENO_ABI_METADATA_BYTES],
                };
                crate::abi::as_bytes_mut(&mut req).copy_from_slice(input);
                if req.reserved != 0 || (req.bytes as usize) > NATIVE_ADRENO_ABI_METADATA_BYTES {
                    return Err(XnuAdrenoError::IoKitError {
                        method: abi_method,
                        status: K_IORETURN_BAD_ARGUMENT,
                    });
                }
                let Some((
                    anchor_addr,
                    anchor_bytes,
                    anchor_ro,
                    anchor_meta_tag,
                    anchor_meta_bytes,
                    anchor_comp_handle,
                    anchor_comp_gen,
                )) = self.bos.get(&req.handle).and_then(|b| {
                    b.imported_ptr.map(|_| {
                        (
                            b.backing_pa.unwrap_or(0),
                            b.bytes,
                            b.host_read_only,
                            b.metadata_tag,
                            b.metadata_bytes,
                            b.anchor_comp_handle,
                            b.anchor_comp_gen,
                        )
                    })
                }) else {
                    return Err(XnuAdrenoError::InvalidBoHandle);
                };
                self.last_metadata_request = Some(req);
                // Mirror Adreno740 NativeAdrenoUserClient.cpp reserved-magic length guard BEFORE readiness checks.
                if req.bytes >= 4 {
                    let tag = &req.text[..4];
                    let expected_len = match tag {
                        b"DPUQ" | b"UBW0" => Some(4u32),
                        b"UBW4" => Some(20u32),
                        b"UBWC" | b"UBWQ" => Some(28u32),
                        b"UBWP" => Some(36u32),
                        b"UBWR" | b"UBWI" => Some(12u32),
                        _ => None,
                    };
                    if let Some(exp) = expected_len {
                        if req.bytes != exp {
                            return Err(XnuAdrenoError::IoKitError {
                                method: abi_method,
                                status: K_IORETURN_BAD_ARGUMENT,
                            });
                        }
                    }
                }
                if req.bytes == 4 && &req.text[..4] == b"UBW0" {
                    if anchor_addr == 0 {
                        return Err(XnuAdrenoError::IoKitError {
                            method: abi_method,
                            status: K_IORETURN_BAD_ARGUMENT,
                        });
                    }
                    if self.ubw0_unsupported {
                        return Err(XnuAdrenoError::IoKitError {
                            method: abi_method,
                            status: K_IORETURN_UNSUPPORTED,
                        });
                    }
                    self.ubwc_unpair_handles.push(req.handle);
                    if anchor_meta_bytes == 20 && anchor_meta_tag == *b"UBW4" {
                        self.clear_ubwc_direct_surface(anchor_addr);
                        if let Some(b) = self.bos.get_mut(&req.handle) {
                            b.metadata_tag = [0; 4];
                            b.metadata_bytes = 0;
                        }
                    } else if anchor_comp_handle != 0 || anchor_comp_gen != 0 {
                        // Owned pair: invalidate only this handle's exact tuple, never anchor-wide.
                        let _ = self.clear_ubwc_companion_pair(req.handle, true);
                    } else {
                        // Legacy unpair: restrict removal to unowned entries so another owner's pair survives.
                        self.ubwc_companions
                            .retain(|_, e| e.owned || e.anchor_addr != anchor_addr);
                        self.ubwc_direct_surfaces.remove(&anchor_addr);
                        if !self
                            .ubwc_companions
                            .values()
                            .any(|e| e.anchor_addr == anchor_addr)
                        {
                            self.ubwc_comp_by_anchor.remove(&(anchor_addr as usize));
                        }
                    }
                    return Ok(0);
                }
                if req.bytes == 28 && &req.text[..4] == b"UBWQ" {
                    if anchor_addr == 0 {
                        return Err(XnuAdrenoError::IoKitError {
                            method: abi_method,
                            status: K_IORETURN_BAD_ARGUMENT,
                        });
                    }
                    if !self.ubwc_state_ready() || !self.mock_dpu_ubwc_ready {
                        return Err(XnuAdrenoError::IoKitError {
                            method: abi_method,
                            status: K_IORETURN_UNSUPPORTED,
                        });
                    }
                    self.ubwc_query_calls += 1;
                    let comp_handle = u64::from_le_bytes(req.text[4..12].try_into().unwrap());
                    let layout = [
                        u32::from_le_bytes(req.text[12..16].try_into().unwrap()),
                        u32::from_le_bytes(req.text[16..20].try_into().unwrap()),
                        u32::from_le_bytes(req.text[20..24].try_into().unwrap()),
                        u32::from_le_bytes(req.text[24..28].try_into().unwrap()),
                    ];
                    let Some(comp_addr) = (comp_handle != req.handle)
                        .then(|| {
                            self.bos
                                .get(&comp_handle)
                                .filter(|b| b.imported_ptr.is_some() && b.bytes >= layout[3] as usize)
                                .and_then(|b| b.backing_pa)
                        })
                        .flatten()
                        .filter(|&ca| ca != 0 && ca != anchor_addr)
                    else {
                        return Err(XnuAdrenoError::IoKitError {
                            method: abi_method,
                            status: K_IORETURN_BAD_ARGUMENT,
                        });
                    };
                    let matched = self.ubwc_companions.values().any(|e| {
                        e.ready
                            && e.anchor_addr == anchor_addr
                            && e.comp_addr == comp_addr
                            && e.layout == layout
                    });
                    if matched {
                        return Ok(0);
                    }
                    return Err(XnuAdrenoError::IoKitError {
                        method: abi_method,
                        status: K_IORETURN_NOT_FOUND,
                    });
                }
                if req.bytes == 12 && &req.text[..4] == b"UBWI" {
                    if anchor_addr == 0 {
                        return Err(XnuAdrenoError::IoKitError {
                            method: abi_method,
                            status: K_IORETURN_BAD_ARGUMENT,
                        });
                    }
                    if !self.ubwc_state_ready() {
                        return Err(XnuAdrenoError::IoKitError {
                            method: abi_method,
                            status: K_IORETURN_UNSUPPORTED,
                        });
                    }
                    let comp_gen = u64::from_le_bytes(req.text[4..12].try_into().unwrap());
                    if comp_gen == 0 {
                        return Err(XnuAdrenoError::IoKitError {
                            method: abi_method,
                            status: K_IORETURN_BAD_ARGUMENT,
                        });
                    }
                    self.ubwc_meta_events.push((*b"UBWI", req.handle, comp_gen));
                    if anchor_comp_handle == 0 || anchor_comp_gen != comp_gen {
                        return Err(XnuAdrenoError::IoKitError {
                            method: abi_method,
                            status: K_IORETURN_NOT_FOUND,
                        });
                    }
                    let invalidated = self.clear_ubwc_companion_pair(req.handle, true);
                    if invalidated {
                        return Ok(0);
                    }
                    return Err(XnuAdrenoError::IoKitError {
                        method: abi_method,
                        status: K_IORETURN_NOT_FOUND,
                    });
                }
                if req.bytes == 12 && &req.text[..4] == b"UBWR" {
                    if anchor_addr == 0 {
                        return Err(XnuAdrenoError::IoKitError {
                            method: abi_method,
                            status: K_IORETURN_BAD_ARGUMENT,
                        });
                    }
                    if !self.ubwc_state_ready() || !self.mock_dpu_ubwc_ready {
                        return Err(XnuAdrenoError::IoKitError {
                            method: abi_method,
                            status: K_IORETURN_UNSUPPORTED,
                        });
                    }
                    let comp_gen = u64::from_le_bytes(req.text[4..12].try_into().unwrap());
                    if comp_gen == 0 {
                        return Err(XnuAdrenoError::IoKitError {
                            method: abi_method,
                            status: K_IORETURN_BAD_ARGUMENT,
                        });
                    }
                    self.ubwc_meta_events.push((*b"UBWR", req.handle, comp_gen));
                    let comp_ok = anchor_comp_handle != 0
                        && anchor_comp_gen == comp_gen
                        && self.bos.get(&anchor_comp_handle).is_some_and(|c| {
                            c.imported_ptr.is_some() && c.ubwc_anchor_handle == req.handle
                        });
                    if !comp_ok {
                        return Err(XnuAdrenoError::IoKitError {
                            method: abi_method,
                            status: K_IORETURN_NOT_FOUND,
                        });
                    }
                    match self.ubwc_companions.get_mut(&req.handle) {
                        Some(entry)
                            if entry.owned
                                && entry.anchor_addr == anchor_addr
                                && entry.comp_handle == anchor_comp_handle
                                && entry.comp_gen == comp_gen =>
                        {
                            entry.ready = true;
                            return Ok(0);
                        }
                        _ => {
                            return Err(XnuAdrenoError::IoKitError {
                                method: abi_method,
                                status: K_IORETURN_NOT_FOUND,
                            });
                        }
                    }
                }
                if req.bytes == 36 && &req.text[..4] == b"UBWP" {
                    if anchor_addr == 0 {
                        return Err(XnuAdrenoError::IoKitError {
                            method: abi_method,
                            status: K_IORETURN_BAD_ARGUMENT,
                        });
                    }
                    if !self.ubwc_state_ready() || !self.mock_dpu_ubwc_ready {
                        return Err(XnuAdrenoError::IoKitError {
                            method: abi_method,
                            status: K_IORETURN_UNSUPPORTED,
                        });
                    }
                    let comp_handle = u64::from_le_bytes(req.text[4..12].try_into().unwrap());
                    let layout = [
                        u32::from_le_bytes(req.text[12..16].try_into().unwrap()),
                        u32::from_le_bytes(req.text[16..20].try_into().unwrap()),
                        u32::from_le_bytes(req.text[20..24].try_into().unwrap()),
                        u32::from_le_bytes(req.text[24..28].try_into().unwrap()),
                    ];
                    let comp_gen = u64::from_le_bytes(req.text[28..36].try_into().unwrap());
                    let Some((comp_addr, comp_anchor_handle, comp_meta_tag, comp_meta_bytes)) =
                        (comp_gen != 0 && comp_handle != req.handle)
                            .then(|| {
                                self.bos
                                    .get(&comp_handle)
                                    .filter(|b| {
                                        b.imported_ptr.is_some()
                                            && !b.host_read_only
                                            && b.bytes >= layout[3] as usize
                                    })
                                    .and_then(|b| {
                                        b.backing_pa.map(|pa| {
                                            (pa, b.ubwc_anchor_handle, b.metadata_tag, b.metadata_bytes)
                                        })
                                    })
                            })
                            .flatten()
                            .filter(|&(ca, _, _, _)| ca != 0 && ca != anchor_addr)
                    else {
                        return Err(XnuAdrenoError::IoKitError {
                            method: abi_method,
                            status: K_IORETURN_BAD_ARGUMENT,
                        });
                    };
                    if comp_anchor_handle != 0 && comp_anchor_handle != req.handle {
                        return Err(XnuAdrenoError::IoKitError {
                            method: abi_method,
                            status: K_IORETURN_BUSY,
                        });
                    }
                    if self.anchor_alias_paired(req.handle, anchor_addr) {
                        return Err(XnuAdrenoError::IoKitError {
                            method: abi_method,
                            status: K_IORETURN_BUSY,
                        });
                    }
                    if anchor_comp_gen == comp_gen
                        && anchor_comp_handle != 0
                        && anchor_comp_handle != comp_handle
                    {
                        return Err(XnuAdrenoError::IoKitError {
                            method: abi_method,
                            status: K_IORETURN_BAD_ARGUMENT,
                        });
                    }
                    if self.ubwc_pair_no_resources_remaining > 0 {
                        self.ubwc_pair_no_resources_remaining -= 1;
                        return Err(XnuAdrenoError::IoKitError {
                            method: abi_method,
                            status: K_IORETURN_NO_RESOURCES,
                        });
                    }
                    if !mock_ubwc_covers(layout) {
                        return Err(XnuAdrenoError::IoKitError {
                            method: abi_method,
                            status: K_IORETURN_NO_RESOURCES,
                        });
                    }
                    let cross_collision = self.ubwc_companions.values().any(|e| {
                        (e.owned && e.comp_gen == comp_gen && e.comp_handle != comp_handle)
                            || (e.anchor_addr != anchor_addr
                                && (e.comp_handle == comp_handle || e.comp_addr == comp_addr))
                    });
                    if cross_collision || self.ubwc_direct_surfaces.contains_key(&anchor_addr) {
                        return Err(XnuAdrenoError::IoKitError {
                            method: abi_method,
                            status: K_IORETURN_NO_RESOURCES,
                        });
                    }
                    let mut preserve_existing_ready = false;
                    if let Some((&existing_handle, &existing)) = self
                        .ubwc_companions
                        .iter()
                        .find(|(_, e)| e.anchor_addr == anchor_addr)
                    {
                        if !existing.owned || existing_handle != req.handle {
                            return Err(XnuAdrenoError::IoKitError {
                                method: abi_method,
                                status: K_IORETURN_NO_RESOURCES,
                            });
                        }
                        let layout_parity =
                            existing.comp_addr == comp_addr && existing.layout == layout;
                        if existing.comp_handle == comp_handle && existing.comp_gen == comp_gen {
                            if !layout_parity {
                                return Err(XnuAdrenoError::IoKitError {
                                    method: abi_method,
                                    status: K_IORETURN_NO_RESOURCES,
                                });
                            }
                            preserve_existing_ready = true;
                        } else if comp_gen > existing.comp_gen {
                            // Mirror ShengDpu9Backend: reject layout-changing same-descriptor
                            // higher-gen replacement with kIOReturnNoResources.
                            if existing.comp_handle == comp_handle && !layout_parity {
                                return Err(XnuAdrenoError::IoKitError {
                                    method: abi_method,
                                    status: K_IORETURN_NO_RESOURCES,
                                });
                            }
                        } else {
                            return Err(XnuAdrenoError::IoKitError {
                                method: abi_method,
                                status: K_IORETURN_NO_RESOURCES,
                            });
                        }
                    } else if self.ubwc_entry_count() >= MOCK_UBWC_MAX_ENTRIES {
                        return Err(XnuAdrenoError::IoKitError {
                            method: abi_method,
                            status: K_IORETURN_NO_RESOURCES,
                        });
                    }
                    if !preserve_existing_ready {
                        if anchor_comp_handle != 0 || anchor_comp_gen != 0 {
                            let _ = self.clear_ubwc_companion_pair(req.handle, false);
                        }
                        if comp_meta_bytes == 20 && comp_meta_tag == *b"UBW4" {
                            self.clear_ubwc_direct_surface(comp_addr);
                        }
                        self.ubwc_comp_by_anchor.remove(&(comp_addr as usize));
                        self.ubwc_comp_by_anchor.insert(anchor_addr as usize, comp_handle);
                        self.ubwc_companions.insert(
                            req.handle,
                            MockUbwcCompanion {
                                anchor_addr,
                                comp_handle,
                                comp_addr,
                                layout,
                                comp_gen,
                                ready: false,
                                owned: true,
                            },
                        );
                    }
                    if let Some(comp) = self.bos.get_mut(&comp_handle) {
                        comp.metadata_tag = *b"UBWP";
                        comp.metadata_bytes = 12;
                        comp.ubwc_anchor_handle = req.handle;
                        comp.ubwc_anchor_pa = anchor_addr;
                    }
                    if let Some(anchor) = self.bos.get_mut(&req.handle) {
                        anchor.anchor_comp_handle = comp_handle;
                        anchor.anchor_comp_pa = comp_addr;
                        anchor.anchor_comp_gen = comp_gen;
                    }
                    self.ubwc_meta_events.push((*b"UBWP", req.handle, comp_gen));
                    return Ok(0);
                }
                if req.bytes == 4 && &req.text[..4] == b"DPUQ" {
                    if !self.mock_dpu_ubwc_ready {
                        return Err(XnuAdrenoError::IoKitError {
                            method: abi_method,
                            status: K_IORETURN_UNSUPPORTED,
                        });
                    }
                    if let Some(ref slots) = self.mock_scanout_slots {
                        if !slots.contains(&anchor_addr) {
                            return Err(XnuAdrenoError::IoKitError {
                                method: abi_method,
                                status: K_IORETURN_NOT_FOUND,
                            });
                        }
                    }
                    return Ok(0);
                }
                if req.bytes == 28 && &req.text[..4] == b"UBWC" {
                    if !self.mock_dpu_ubwc_ready {
                        return Err(XnuAdrenoError::IoKitError {
                            method: abi_method,
                            status: K_IORETURN_UNSUPPORTED,
                        });
                    }
                    let comp_handle = u64::from_le_bytes(req.text[4..12].try_into().unwrap());
                    let layout = [
                        u32::from_le_bytes(req.text[12..16].try_into().unwrap()),
                        u32::from_le_bytes(req.text[16..20].try_into().unwrap()),
                        u32::from_le_bytes(req.text[20..24].try_into().unwrap()),
                        u32::from_le_bytes(req.text[24..28].try_into().unwrap()),
                    ];
                    let Some((comp_addr, comp_meta_tag, comp_meta_bytes)) = (comp_handle != req.handle)
                        .then(|| {
                            self.bos
                                .get(&comp_handle)
                                .filter(|b| {
                                    b.imported_ptr.is_some()
                                        && !b.host_read_only
                                        && b.bytes >= layout[3] as usize
                                })
                                .and_then(|b| {
                                    b.backing_pa
                                        .map(|pa| (pa, b.metadata_tag, b.metadata_bytes))
                                })
                        })
                        .flatten()
                        .filter(|&(ca, _, _)| ca != 0 && ca != anchor_addr)
                    else {
                        return Err(XnuAdrenoError::IoKitError {
                            method: abi_method,
                            status: K_IORETURN_BAD_ARGUMENT,
                        });
                    };
                    if self.anchor_alias_paired(req.handle, anchor_addr) {
                        return Err(XnuAdrenoError::IoKitError {
                            method: abi_method,
                            status: K_IORETURN_BUSY,
                        });
                    }
                    if self.ubwc_pair_no_resources_remaining > 0 {
                        self.ubwc_pair_no_resources_remaining -= 1;
                        return Err(XnuAdrenoError::IoKitError {
                            method: abi_method,
                            status: K_IORETURN_NO_RESOURCES,
                        });
                    }
                    if !mock_ubwc_covers(layout) {
                        return Err(XnuAdrenoError::IoKitError {
                            method: abi_method,
                            status: K_IORETURN_NO_RESOURCES,
                        });
                    }
                    if self.ubwc_companions.values().any(|e| {
                        e.anchor_addr != anchor_addr
                            && (e.comp_handle == comp_handle || e.comp_addr == comp_addr)
                    }) || self.ubwc_direct_surfaces.contains_key(&anchor_addr)
                    {
                        return Err(XnuAdrenoError::IoKitError {
                            method: abi_method,
                            status: K_IORETURN_NO_RESOURCES,
                        });
                    }
                    let mut idempotent = false;
                    if let Some(existing) = self
                        .ubwc_companions
                        .values()
                        .find(|e| e.anchor_addr == anchor_addr)
                        .copied()
                    {
                        if !existing.owned
                            && existing.comp_handle == comp_handle
                            && existing.comp_addr == comp_addr
                            && existing.layout == layout
                        {
                            idempotent = true;
                        } else {
                            return Err(XnuAdrenoError::IoKitError {
                                method: abi_method,
                                status: K_IORETURN_NO_RESOURCES,
                            });
                        }
                    } else if self.ubwc_entry_count() >= MOCK_UBWC_MAX_ENTRIES {
                        return Err(XnuAdrenoError::IoKitError {
                            method: abi_method,
                            status: K_IORETURN_NO_RESOURCES,
                        });
                    }
                    if !idempotent {
                        if anchor_comp_handle != 0 || anchor_comp_gen != 0 {
                            let _ = self.clear_ubwc_companion_pair(req.handle, false);
                        }
                        if comp_meta_bytes == 20 && comp_meta_tag == *b"UBW4" {
                            self.clear_ubwc_direct_surface(comp_addr);
                        }
                        self.ubwc_comp_by_anchor.remove(&(comp_addr as usize));
                        self.ubwc_comp_by_anchor.insert(anchor_addr as usize, comp_handle);
                        self.ubwc_companions.insert(
                            req.handle,
                            MockUbwcCompanion {
                                anchor_addr,
                                comp_handle,
                                comp_addr,
                                layout,
                                comp_gen: 0,
                                ready: true,
                                owned: false,
                            },
                        );
                    }
                    if let Some(comp) = self.bos.get_mut(&comp_handle) {
                        comp.metadata_tag = *b"UBWC";
                        comp.metadata_bytes = 4;
                        comp.ubwc_anchor_handle = 0;
                        comp.ubwc_anchor_pa = 0;
                    }
                    self.ubwc_meta_events.push((*b"UBWC", req.handle, 0));
                    return Ok(0);
                }
                if req.bytes == 20 && &req.text[..4] == b"UBW4" {
                    if !self.mock_dpu_ubwc_ready {
                        return Err(XnuAdrenoError::IoKitError {
                            method: abi_method,
                            status: K_IORETURN_UNSUPPORTED,
                        });
                    }
                    if (anchor_meta_bytes == 20 && anchor_meta_tag == *b"UBW4")
                        || (anchor_meta_bytes == 4 && anchor_meta_tag == *b"UBWC")
                        || (anchor_meta_bytes == 12 && anchor_meta_tag == *b"UBWP")
                    {
                        return Err(XnuAdrenoError::IoKitError {
                            method: abi_method,
                            status: K_IORETURN_BUSY,
                        });
                    }
                    let layout = [
                        u32::from_le_bytes(req.text[4..8].try_into().unwrap()),
                        u32::from_le_bytes(req.text[8..12].try_into().unwrap()),
                        u32::from_le_bytes(req.text[12..16].try_into().unwrap()),
                        u32::from_le_bytes(req.text[16..20].try_into().unwrap()),
                    ];
                    if anchor_ro || anchor_addr == 0 || (layout[3] as usize) > anchor_bytes {
                        return Err(XnuAdrenoError::IoKitError {
                            method: abi_method,
                            status: K_IORETURN_BAD_ARGUMENT,
                        });
                    }
                    if !mock_ubwc_covers(layout)
                        || self
                            .ubwc_companions
                            .values()
                            .any(|e| e.anchor_addr == anchor_addr)
                    {
                        return Err(XnuAdrenoError::IoKitError {
                            method: abi_method,
                            status: K_IORETURN_NO_RESOURCES,
                        });
                    }
                    if let Some((existing_layout, users)) =
                        self.ubwc_direct_surfaces.get_mut(&anchor_addr)
                    {
                        if *existing_layout == layout && *users != u32::MAX {
                            *users += 1;
                        } else {
                            return Err(XnuAdrenoError::IoKitError {
                                method: abi_method,
                                status: K_IORETURN_NO_RESOURCES,
                            });
                        }
                    } else {
                        if self.ubwc_entry_count() >= MOCK_UBWC_MAX_ENTRIES {
                            return Err(XnuAdrenoError::IoKitError {
                                method: abi_method,
                                status: K_IORETURN_NO_RESOURCES,
                            });
                        }
                        self.ubwc_direct_surfaces.insert(anchor_addr, (layout, 1));
                        self.ubwc_comp_by_anchor
                            .insert(anchor_addr as usize, req.handle);
                    }
                    if let Some(b) = self.bos.get_mut(&req.handle) {
                        b.metadata_tag = *b"UBW4";
                        b.metadata_bytes = 20;
                    }
                    return Ok(0);
                }
                Err(XnuAdrenoError::UnsupportedMethod(abi_method))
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
                if let Some(bo) = self.bos.get(&req.handle) {
                    let bo_pa = bo.backing_pa.unwrap_or(0);
                    let bo_meta_tag = bo.metadata_tag;
                    let bo_meta_bytes = bo.metadata_bytes;
                    let bo_ubwc_anchor = bo.ubwc_anchor_handle;
                    let bo_has_owned_pair = bo.anchor_comp_handle != 0 || bo.anchor_comp_gen != 0;
                    if bo_has_owned_pair {
                        let _ = self.clear_ubwc_companion_pair(req.handle, true);
                    }
                    if bo_meta_bytes == 20 && bo_meta_tag == *b"UBW4" {
                        self.clear_ubwc_direct_surface(bo_pa);
                    } else if bo_meta_bytes == 12 && bo_meta_tag == *b"UBWP" && bo_ubwc_anchor != 0 {
                        let _ = self.clear_ubwc_companion_pair(bo_ubwc_anchor, true);
                    }
                }
                if let Some(bo) = self.bos.remove(&req.handle) {
                    // Owned UBWP pairs clear on either endpoint BO_FREE, while legacy UBWC
                    // registrations are descriptor-retained via companion BO (surviving temp anchor BO_FREE).
                    let removed_owned_anchor = self
                        .ubwc_companions
                        .get(&req.handle)
                        .filter(|e| e.owned)
                        .map(|e| e.anchor_addr as usize);
                    self.ubwc_companions.retain(|&anchor, e| {
                        if e.owned {
                            anchor != req.handle && e.comp_handle != req.handle
                        } else {
                            e.comp_handle != req.handle
                        }
                    });
                    if let Some(tok) = bo.cpu_token {
                        self.tokens.remove(&tok);
                    }
                    self.ubwc_comp_by_anchor.retain(|&a_addr, &mut comp_h| {
                        comp_h != req.handle && Some(a_addr) != removed_owned_anchor
                    });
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
                if let Some(status) = self.force_submit_status {
                    return Err(XnuAdrenoError::IoKitError {
                        method: abi_method,
                        status,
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
                    } else if input.len() == size_of::<crate::abi::NativeAdrenoAbiSubmitScoped>() {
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
                }
                let rep = NativeAdrenoAbiSubmitReply { fence: f };
                let b = as_bytes(&rep);
                output[..b.len()].copy_from_slice(b);
                Ok(b.len())
            }
            method::SUBMIT_MANIFEST => {
                if let Some(status) = self.force_submit_status {
                    return Err(XnuAdrenoError::IoKitError {
                        method: abi_method,
                        status,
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
                }
                let rep = NativeAdrenoAbiSubmitReply { fence: f };
                let b = as_bytes(&rep);
                output[..b.len()].copy_from_slice(b);
                Ok(b.len())
            }
            method::SUBMIT_MANIFEST_FLEX => {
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
                if let Some(status) = self.force_submit_status {
                    return Err(XnuAdrenoError::IoKitError {
                        method: abi_method,
                        status,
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
        if self.is_closed() {
            return Err(XnuAdrenoError::ConnectionClosed);
        }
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
        if self.is_closed() {
            return Err(XnuAdrenoError::ConnectionClosed);
        }
        self.unmap_cpu_view_calls += 1;
        if self.fail_unmap_cpu_view {
            return Err(XnuAdrenoError::IoKitError {
                method: method::BO_CPU_UNMAP,
                status: -536_870_212,
            });
        }
        Ok(())
    }

    fn map_status_page(&mut self) -> Option<*const NativeAdrenoSharedStatus> {
        if self.is_closed() {
            return None;
        }
        if (self.params_flags & params_flags::STATUS_PAGE) != 0 {
            Some(&*self.status_page_box as *const NativeAdrenoSharedStatus)
        } else {
            None
        }
    }
}
