//! macOS / XNU `NativeAdrenoABI` v2 backend implementing Contract 1 (`GpuBackendPrimitives`).
//!
//! Coherency Contract (explicit, zero guessing):
//! - Owned BOs when `NativeAdrenoParamsOwnedCoherent` is reported: mapped WB inner-shareable
//!   (`writeback=1, shareability=3`), `CoherencyMode::OwnedCoherent`, ZERO CPU cache maintenance.
//! - Imported `IOSurface` / host-pinned BOs (`BoImport`): GPU non-cacheable (`writeback=0,
//!   shareability=2`), `CoherencyMode::HostImportExplicitMaint`, explicit ARM64 `dc cvac` (clean)
//!   before GPU use and `dc civac` (clean+invalidate) after GPU writes.

pub mod abi;
pub mod transport;

use std::collections::{BTreeMap, VecDeque};

use metal_plan::{GpuBackendPrimitives, ResourceAllocRequest};
use native_metal_schema::{
    visibility_flags, BackendKind, CoherencyMode, NmFenceToken, NmGpuAddress,
    NmResourceDescriptor, NmResourceToken, NmVisibilityContract, ADRENO740_CHIP_ID,
    ADRENO740_PAGE_BYTES,
};

use crate::abi::{
    as_bytes, as_bytes_mut, map_perm, method, params_flags, NativeAdrenoAbiBoAlloc,
    NativeAdrenoAbiBoAllocReply, NativeAdrenoAbiBoCpuMap, NativeAdrenoAbiBoCpuMapReply,
    NativeAdrenoAbiBoCpuUnmap, NativeAdrenoAbiBoFree, NativeAdrenoAbiBoImport,
    NativeAdrenoAbiBoMap, NativeAdrenoAbiBoMapReply, NativeAdrenoAbiDeviceInfo,
    NativeAdrenoAbiParams, NativeAdrenoAbiPriority, NativeAdrenoAbiQueue,
    NativeAdrenoAbiQueueReply, NativeAdrenoAbiStatus, NativeAdrenoAbiSubmit,
    NativeAdrenoAbiSubmitBuffer, NativeAdrenoAbiSubmitReply, NativeAdrenoAbiTimestamp,
    NativeAdrenoAbiWaitFence, NgpMode, NATIVE_ADRENO_ABI_MAX_BUFFERS, NATIVE_ADRENO_ABI_VERSION,
    NATIVE_ADRENO_HANDOFF_BASE, NGP_METHOD_MODE,
};
use crate::transport::XnuAdrenoTransport;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum XnuAdrenoError {
    InvalidArgument(&'static str),
    AbiMismatch(&'static str),
    UnsupportedChip(u32),
    UnsupportedMethod(u32),
    InvalidBoHandle,
    VaSpaceExhausted,
    IoKitError { method: u32, status: i32 },
    GpuFault { faults_before: u64, faults_after: u64 },
    GpuSuspended { suspends_before: u64, suspends_after: u64 },
    EmptySubmission,
    TooManyIbs(usize),
}

#[derive(Debug)]
struct XnuBo {
    token: NmResourceToken,
    handle: u64,
    iova: u64,
    size_bytes: u64,
    cpu_ptr: Option<*mut u8>,
    cpu_token: Option<u32>,
    is_imported: bool,
    descriptor: NmResourceDescriptor,
}

// SAFETY: `XnuAdrenoBackend` owns all mapped BO views exclusively (`&mut self`).
unsafe impl Send for XnuBo {}

#[derive(Debug)]
struct PendingIbBo {
    fence: NmFenceToken,
    handle: u64,
    cpu_token: Option<u32>,
    cpu_ptr: Option<*mut u8>,
}

unsafe impl Send for PendingIbBo {}

/// Explicit ARM64 cache-line maintenance (64B CTR_EL0.DminLine safe stride).
#[inline]
fn arm64_clean_dcache_range(ptr: *const u8, len: usize) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        if ptr.is_null() || len == 0 {
            return;
        }
        const LINE: usize = 64;
        let start = (ptr as usize) & !(LINE - 1);
        let end = (ptr as usize).saturating_add(len);
        let mut cur = start;
        while cur < end {
            core::arch::asm!("dc cvac, {0}", in(reg) cur, options(nostack, preserves_flags));
            cur = cur.saturating_add(LINE);
        }
        core::arch::asm!("dsb sy", options(nostack, preserves_flags));
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = (ptr, len);
    }
}

#[inline]
fn arm64_clean_invalidate_dcache_range(ptr: *const u8, len: usize) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        if ptr.is_null() || len == 0 {
            return;
        }
        const LINE: usize = 64;
        let start = (ptr as usize) & !(LINE - 1);
        let end = (ptr as usize).saturating_add(len);
        let mut cur = start;
        while cur < end {
            core::arch::asm!("dc civac, {0}", in(reg) cur, options(nostack, preserves_flags));
            cur = cur.saturating_add(LINE);
        }
        core::arch::asm!("dsb sy", options(nostack, preserves_flags));
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = (ptr, len);
    }
}

pub struct XnuAdrenoBackend<T: XnuAdrenoTransport> {
    transport: T,
    params: NativeAdrenoAbiParams,
    dev_info: NativeAdrenoAbiDeviceInfo,
    queue_id: u64,
    address_space_generation: u64,
    next_token_id: u64,
    va_cursor: u64,
    va_end: u64,
    last_faults: u64,
    last_suspends: u64,
    bos: BTreeMap<u64, XnuBo>,
    pending_ibs: VecDeque<PendingIbBo>,
    pub cpu_clean_count: u64,
    pub cpu_invalidate_count: u64,
}

impl<T: XnuAdrenoTransport> XnuAdrenoBackend<T> {
    pub fn new(mut transport: T, address_space_generation: u64) -> Result<Self, XnuAdrenoError> {
        let mut params = NativeAdrenoAbiParams::default();
        transport.call_tunnel(method::QUERY, &[], as_bytes_mut(&mut params))?;
        if params.abi_version != NATIVE_ADRENO_ABI_VERSION {
            return Err(XnuAdrenoError::AbiMismatch("expected NativeAdrenoAbiVersion == 2"));
        }

        let mut dev_info = NativeAdrenoAbiDeviceInfo::default();
        transport.call_tunnel(method::GET_DEVICE_INFO, &[], as_bytes_mut(&mut dev_info))?;
        if dev_info.chip_id != ADRENO740_CHIP_ID {
            return Err(XnuAdrenoError::UnsupportedChip(dev_info.chip_id));
        }

        let q_req = NativeAdrenoAbiQueue { queue: 0 };
        let mut q_rep = NativeAdrenoAbiQueueReply::default();
        transport.call_tunnel(method::CREATE_QUEUE, as_bytes(&q_req), as_bytes_mut(&mut q_rep))?;

        let mut st = NativeAdrenoAbiStatus::default();
        transport.call_tunnel(method::GET_STATUS, &[], as_bytes_mut(&mut st))?;

        let va_end = dev_info
            .va_start
            .checked_add(dev_info.va_size)
            .ok_or(XnuAdrenoError::VaSpaceExhausted)?;

        Ok(Self {
            transport,
            params,
            dev_info,
            queue_id: q_rep.queue,
            address_space_generation,
            next_token_id: 1,
            va_cursor: dev_info.va_start,
            va_end,
            last_faults: st.faults,
            last_suspends: st.suspends,
            bos: BTreeMap::new(),
            pending_ibs: VecDeque::new(),
            cpu_clean_count: 0,
            cpu_invalidate_count: 0,
        })
    }

    pub const fn params(&self) -> NativeAdrenoAbiParams {
        self.params
    }

    pub const fn device_info(&self) -> NativeAdrenoAbiDeviceInfo {
        self.dev_info
    }

    pub const fn queue_id(&self) -> u64 {
        self.queue_id
    }

    pub fn transport(&self) -> &T {
        &self.transport
    }

    pub fn transport_mut(&mut self) -> &mut T {
        &mut self.transport
    }

    pub fn owned_is_coherent(&self) -> bool {
        (self.params.flags & params_flags::OWNED_COHERENT) != 0
    }

    pub fn has_memory_pressure(&mut self) -> Result<bool, XnuAdrenoError> {
        let mut p = NativeAdrenoAbiParams::default();
        self.transport.call_tunnel(method::QUERY, &[], as_bytes_mut(&mut p))?;
        self.params = p;
        Ok((p.flags & params_flags::MEMORY_PRESSURE) != 0)
    }

    fn alloc_iova(&mut self, size: u64, align: u64) -> Result<u64, XnuAdrenoError> {
        let a = align.max(u64::from(ADRENO740_PAGE_BYTES));
        let aligned_cur = (self.va_cursor + (a - 1)) & !(a - 1);
        let next = aligned_cur
            .checked_add(size)
            .ok_or(XnuAdrenoError::VaSpaceExhausted)?;
        if next > self.va_end {
            return Err(XnuAdrenoError::VaSpaceExhausted);
        }
        self.va_cursor = next;
        Ok(aligned_cur)
    }

    pub fn poll_status(&mut self) -> Result<NativeAdrenoAbiStatus, XnuAdrenoError> {
        let mut st = NativeAdrenoAbiStatus::default();
        self.transport
            .call_tunnel(method::GET_STATUS, &[], as_bytes_mut(&mut st))?;
        if st.faults != self.last_faults {
            let before = self.last_faults;
            self.last_faults = st.faults;
            self.address_space_generation += 1;
            return Err(XnuAdrenoError::GpuFault {
                faults_before: before,
                faults_after: st.faults,
            });
        }
        if st.suspends != self.last_suspends {
            let before = self.last_suspends;
            self.last_suspends = st.suspends;
            self.address_space_generation += 1;
            return Err(XnuAdrenoError::GpuSuspended {
                suspends_before: before,
                suspends_after: st.suspends,
            });
        }
        Ok(st)
    }

    pub fn query_timestamp(&mut self) -> Result<u64, XnuAdrenoError> {
        let mut ts = NativeAdrenoAbiTimestamp::default();
        self.transport
            .call_tunnel(method::GET_TIMESTAMP, &[], as_bytes_mut(&mut ts))?;
        Ok(ts.ticks)
    }

    pub fn set_priority(&mut self, foreground: u32, background: u32) -> Result<(), XnuAdrenoError> {
        let req = NativeAdrenoAbiPriority {
            foreground,
            background,
        };
        self.transport
            .call_tunnel(method::SET_PRIORITY, as_bytes(&req), &mut [])?;
        Ok(())
    }

    pub fn query_gop_mode(&mut self) -> Result<NgpMode, XnuAdrenoError> {
        let mut mode = NgpMode::default();
        self.transport.call_tunnel(
            NATIVE_ADRENO_HANDOFF_BASE + NGP_METHOD_MODE,
            &[],
            as_bytes_mut(&mut mode),
        )?;
        Ok(mode)
    }

    pub fn bo_cpu_ptr(&self, token: NmResourceToken) -> Option<(*mut u8, usize)> {
        self.bos.get(&token.id).and_then(|b| {
            if b.token == token {
                b.cpu_ptr.map(|p| (p, b.size_bytes as usize))
            } else {
                None
            }
        })
    }

    pub fn write_bo(&mut self, token: NmResourceToken, offset: u64, data: &[u8]) -> Result<(), XnuAdrenoError> {
        let bo = self
            .bos
            .get(&token.id)
            .filter(|b| b.token == token)
            .ok_or(XnuAdrenoError::InvalidBoHandle)?;
        let end = offset
            .checked_add(data.len() as u64)
            .ok_or(XnuAdrenoError::InvalidArgument("write_bo overflow"))?;
        if end > bo.size_bytes {
            return Err(XnuAdrenoError::InvalidArgument("write_bo out of bounds"));
        }
        let ptr = bo.cpu_ptr.ok_or(XnuAdrenoError::InvalidBoHandle)?;
        unsafe {
            core::ptr::copy_nonoverlapping(data.as_ptr(), ptr.add(offset as usize), data.len());
        }
        Ok(())
    }

    pub fn read_bo(&mut self, token: NmResourceToken, offset: u64, len: usize) -> Result<Vec<u8>, XnuAdrenoError> {
        let bo = self
            .bos
            .get(&token.id)
            .filter(|b| b.token == token)
            .ok_or(XnuAdrenoError::InvalidBoHandle)?;
        let end = offset
            .checked_add(len as u64)
            .ok_or(XnuAdrenoError::InvalidArgument("read_bo overflow"))?;
        if end > bo.size_bytes {
            return Err(XnuAdrenoError::InvalidArgument("read_bo out of bounds"));
        }
        let ptr = bo.cpu_ptr.ok_or(XnuAdrenoError::InvalidBoHandle)?;
        let mut out = vec![0u8; len];
        unsafe {
            core::ptr::copy_nonoverlapping(ptr.add(offset as usize), out.as_mut_ptr(), len);
        }
        Ok(out)
    }

    pub fn free_bo(&mut self, token: NmResourceToken) -> Result<(), XnuAdrenoError> {
        let bo = self
            .bos
            .remove(&token.id)
            .ok_or(XnuAdrenoError::InvalidBoHandle)?;
        if let (Some(tok), Some(ptr)) = (bo.cpu_token, bo.cpu_ptr) {
            let _ = self.transport.unmap_cpu_view(tok, ptr);
            let unmap_req = NativeAdrenoAbiBoCpuUnmap {
                handle: bo.handle,
                token: tok,
                reserved: 0,
            };
            let _ = self
                .transport
                .call_tunnel(method::BO_CPU_UNMAP, as_bytes(&unmap_req), &mut []);
        }
        let free_req = NativeAdrenoAbiBoFree { handle: bo.handle };
        self.transport
            .call_tunnel(method::BO_FREE, as_bytes(&free_req), &mut [])?;
        Ok(())
    }

    /// Uploads one or more PM4 IB word slices into kernel BOs and submits them via
    /// `NativeAdrenoMethodSubmit` (up to `NativeAdrenoAbiMaxBuffers = 128` IBs/submit).
    pub fn submit_ibs(
        &mut self,
        ibs: &[&[u32]],
        wait_fence: Option<NmFenceToken>,
        wait_timeout_ns: u64,
    ) -> Result<NmFenceToken, XnuAdrenoError> {
        if ibs.is_empty() {
            return Err(XnuAdrenoError::EmptySubmission);
        }
        if ibs.len() > NATIVE_ADRENO_ABI_MAX_BUFFERS {
            return Err(XnuAdrenoError::TooManyIbs(ibs.len()));
        }

        let mut sub = NativeAdrenoAbiSubmit {
            buffer_count: ibs.len() as u32,
            reserved: 0,
            queue: self.queue_id,
            wait_fence: wait_fence.map(|f| f.value).unwrap_or(0),
            wait_timeout_ns,
            ..NativeAdrenoAbiSubmit::default()
        };

        let mut uploaded: Vec<(u64, Option<u32>, Option<*mut u8>)> = Vec::with_capacity(ibs.len());
        let coherent = self.owned_is_coherent();
        for (idx, words) in ibs.iter().enumerate() {
            let byte_len = words.len() * 4;
            if byte_len == 0 {
                return Err(XnuAdrenoError::EmptySubmission);
            }
            let page_sz = u64::from(ADRENO740_PAGE_BYTES);
            let aligned_sz = ((byte_len as u64 + page_sz - 1) / page_sz) * page_sz;
            let alloc_req = NativeAdrenoAbiBoAlloc {
                bytes: aligned_sz,
                align_log2: 12,
                contiguous: 0,
            };
            let mut alloc_rep = NativeAdrenoAbiBoAllocReply::default();
            self.transport.call_tunnel(
                method::BO_ALLOC,
                as_bytes(&alloc_req),
                as_bytes_mut(&mut alloc_rep),
            )?;
            let iova = self.alloc_iova(aligned_sz, page_sz)?;
            let map_req = NativeAdrenoAbiBoMap {
                handle: alloc_rep.handle,
                iova,
                permissions: map_perm::READ,
                writeback: u32::from(coherent),
                shareability: if coherent { map_perm::SHARE_INNER } else { map_perm::SHARE_OUTER },
                reserved: 0,
            };
            let mut map_rep = NativeAdrenoAbiBoMapReply::default();
            self.transport.call_tunnel(
                method::BO_MAP,
                as_bytes(&map_req),
                as_bytes_mut(&mut map_rep),
            )?;

            let cmap_req = NativeAdrenoAbiBoCpuMap {
                handle: alloc_rep.handle,
            };
            let mut cmap_rep = NativeAdrenoAbiBoCpuMapReply::default();
            self.transport.call_tunnel(
                method::BO_CPU_MAP,
                as_bytes(&cmap_req),
                as_bytes_mut(&mut cmap_rep),
            )?;
            let (ptr, _) = self.transport.map_cpu_view(cmap_rep.token)?;
            unsafe {
                core::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), ptr, byte_len);
            }
            if !coherent {
                arm64_clean_dcache_range(ptr, byte_len);
                self.cpu_clean_count += 1;
            }
            sub.buffers[idx] = NativeAdrenoAbiSubmitBuffer {
                handle: alloc_rep.handle,
                iova: map_rep.iova,
                bytes: byte_len as u64,
            };
            uploaded.push((alloc_rep.handle, Some(cmap_rep.token), Some(ptr)));
        }

        let mut rep = NativeAdrenoAbiSubmitReply::default();
        self.transport
            .call_tunnel(method::SUBMIT, as_bytes(&sub), as_bytes_mut(&mut rep))?;

        let fence = NmFenceToken::new(
            BackendKind::XnuAdreno as u32,
            self.queue_id as u32,
            self.address_space_generation,
            rep.fence,
        );
        for (handle, cpu_token, cpu_ptr) in uploaded {
            self.pending_ibs.push_back(PendingIbBo {
                fence,
                handle,
                cpu_token,
                cpu_ptr,
            });
        }
        Ok(fence)
    }

    pub fn bo_descriptor(&self, token: NmResourceToken) -> Option<&NmResourceDescriptor> {
        self.bos.get(&token.id).and_then(|b| {
            if b.token == token {
                Some(&b.descriptor)
            } else {
                None
            }
        })
    }
    pub fn map_gpu_va(&mut self, token: NmResourceToken) -> Result<NmGpuAddress, XnuAdrenoError> {
        let bo = self
            .bos
            .get(&token.id)
            .filter(|b| b.token == token)
            .ok_or(XnuAdrenoError::InvalidBoHandle)?;
        Ok(NmGpuAddress {
            va: bo.iova,
            address_space_generation: self.address_space_generation,
            size_bytes: bo.size_bytes,
            align_bytes: bo.descriptor.gpu_addr.align_bytes,
            flags: 0,
        })
    }

    pub fn bo_is_imported(&self, token: NmResourceToken) -> bool {
        self.bos
            .get(&token.id)
            .is_some_and(|b| b.token == token && b.is_imported)
    }

    pub fn pending_ib_count(&self) -> usize {
        self.pending_ibs.len()
    }
}

impl<T: XnuAdrenoTransport> Drop for XnuAdrenoBackend<T> {
    fn drop(&mut self) {
        let tokens: Vec<NmResourceToken> = self.bos.values().map(|b| b.token).collect();
        for t in tokens {
            let _ = self.free_bo(t);
        }
        while let Some(ib) = self.pending_ibs.pop_front() {
            if let (Some(tok), Some(ptr)) = (ib.cpu_token, ib.cpu_ptr) {
                let _ = self.transport.unmap_cpu_view(tok, ptr);
                let unmap_req = NativeAdrenoAbiBoCpuUnmap {
                    handle: ib.handle,
                    token: tok,
                    reserved: 0,
                };
                let _ = self
                    .transport
                    .call_tunnel(method::BO_CPU_UNMAP, as_bytes(&unmap_req), &mut []);
            }
            let free_req = NativeAdrenoAbiBoFree { handle: ib.handle };
            let _ = self
                .transport
                .call_tunnel(method::BO_FREE, as_bytes(&free_req), &mut []);
        }
        if self.queue_id != 0 {
            let q = NativeAdrenoAbiQueue {
                queue: self.queue_id,
            };
            let _ = self
                .transport
                .call_tunnel(method::CLOSE_QUEUE, as_bytes(&q), &mut []);
            self.queue_id = 0;
        }
    }
}

impl<T: XnuAdrenoTransport> GpuBackendPrimitives for XnuAdrenoBackend<T> {
    type Error = XnuAdrenoError;

    fn backend_kind(&self) -> BackendKind {
        BackendKind::XnuAdreno
    }

    fn address_space_generation(&self) -> u64 {
        self.address_space_generation
    }

    fn allocate_or_import(
        &mut self,
        req: &ResourceAllocRequest,
    ) -> Result<NmResourceDescriptor, Self::Error> {
        let page_sz = u64::from(ADRENO740_PAGE_BYTES);
        let align = u64::from(req.align_bytes.max(ADRENO740_PAGE_BYTES));
        if !align.is_power_of_two() {
            return Err(XnuAdrenoError::InvalidArgument("align_bytes not power of two"));
        }
        let aligned_sz = ((req.size_bytes.max(1) + page_sz - 1) / page_sz) * page_sz;

        let (handle, cpu_ptr, cpu_token, is_imported, coherency, vis_flags) =
            if let Some(host_addr) = req.external_handle {
                if (self.params.flags & params_flags::HOST_IMPORT) == 0 {
                    return Err(XnuAdrenoError::UnsupportedMethod(method::BO_IMPORT));
                }
                let imp_req = NativeAdrenoAbiBoImport {
                    address: host_addr,
                    bytes: aligned_sz,
                };
                let mut imp_rep = NativeAdrenoAbiBoAllocReply::default();
                self.transport.call_tunnel(
                    method::BO_IMPORT,
                    as_bytes(&imp_req),
                    as_bytes_mut(&mut imp_rep),
                )?;
                (
                    imp_rep.handle,
                    Some(host_addr as *mut u8),
                    None,
                    true,
                    CoherencyMode::HostImportExplicitMaint,
                    visibility_flags::REQUIRES_CPU_CLEAN_BEFORE_GPU
                        | visibility_flags::REQUIRES_CPU_INVALIDATE_AFTER_GPU
                        | visibility_flags::EXTERNAL_SHARED
                        | visibility_flags::SCANOUT_COMPATIBLE,
                )
            } else {
                let align_log2 = align.trailing_zeros().clamp(12, 24);
                let alloc_req = NativeAdrenoAbiBoAlloc {
                    bytes: aligned_sz,
                    align_log2,
                    contiguous: 0,
                };
                let mut alloc_rep = NativeAdrenoAbiBoAllocReply::default();
                self.transport.call_tunnel(
                    method::BO_ALLOC,
                    as_bytes(&alloc_req),
                    as_bytes_mut(&mut alloc_rep),
                )?;
                let cmap_req = NativeAdrenoAbiBoCpuMap {
                    handle: alloc_rep.handle,
                };
                let mut cmap_rep = NativeAdrenoAbiBoCpuMapReply::default();
                self.transport.call_tunnel(
                    method::BO_CPU_MAP,
                    as_bytes(&cmap_req),
                    as_bytes_mut(&mut cmap_rep),
                )?;
                let (ptr, _) = self.transport.map_cpu_view(cmap_rep.token)?;
                let coherent = self.owned_is_coherent();
                let mode = if coherent {
                    CoherencyMode::OwnedCoherent
                } else {
                    CoherencyMode::NonCoherent
                };
                let mut flags = visibility_flags::GMEM_APPROVED_BY_BACKEND
                    | visibility_flags::SCANOUT_COMPATIBLE;
                if !coherent {
                    flags |= visibility_flags::REQUIRES_CPU_CLEAN_BEFORE_GPU
                        | visibility_flags::REQUIRES_CPU_INVALIDATE_AFTER_GPU;
                }
                (alloc_rep.handle, Some(ptr), Some(cmap_rep.token), false, mode, flags)
            };

        let iova = self.alloc_iova(aligned_sz, align)?;
        let writeback = u32::from(!is_imported && self.owned_is_coherent());
        let shareability = if writeback != 0 {
            map_perm::SHARE_INNER
        } else {
            map_perm::SHARE_OUTER
        };
        let map_req = NativeAdrenoAbiBoMap {
            handle,
            iova,
            permissions: map_perm::READ | map_perm::WRITE,
            writeback,
            shareability,
            reserved: 0,
        };
        let mut map_rep = NativeAdrenoAbiBoMapReply::default();
        self.transport
            .call_tunnel(method::BO_MAP, as_bytes(&map_req), as_bytes_mut(&mut map_rep))?;

        let id = self.next_token_id;
        self.next_token_id += 1;
        let token = NmResourceToken {
            id,
            generation: self.address_space_generation as u32,
            kind: req.kind,
            flags: 0,
        };
        let descriptor = NmResourceDescriptor {
            token,
            gpu_addr: NmGpuAddress {
                va: map_rep.iova,
                address_space_generation: self.address_space_generation,
                size_bytes: aligned_sz,
                align_bytes: align as u32,
                flags: 0,
            },
            visibility: NmVisibilityContract {
                coherency_mode: coherency as u32,
                cpu_access_mask: req.visibility.cpu_access_mask,
                gpu_access_mask: req.visibility.gpu_access_mask,
                capability_flags: req.visibility.capability_flags | vis_flags,
            },
            layout: req.layout,
            pixel_format: req.pixel_format,
            width: req.width,
            height: req.height,
            stride_bytes: req.stride_bytes,
        };

        self.bos.insert(
            id,
            XnuBo {
                token,
                handle,
                iova: map_rep.iova,
                size_bytes: aligned_sz,
                cpu_ptr,
                cpu_token,
                is_imported,
                descriptor,
            },
        );
        Ok(descriptor)
    }

    fn make_gpu_visible(&mut self, token: NmResourceToken) -> Result<(), Self::Error> {
        let bo = self
            .bos
            .get(&token.id)
            .filter(|b| b.token == token)
            .ok_or(XnuAdrenoError::InvalidBoHandle)?;
        // Explicit ARM64 cache clean ONLY when required by visibility contract
        // (HostImport / IOSurface or non-coherent BOs); ZERO cost on OwnedCoherent!
        if (bo.descriptor.visibility.capability_flags
            & visibility_flags::REQUIRES_CPU_CLEAN_BEFORE_GPU)
            != 0
        {
            if let Some(ptr) = bo.cpu_ptr {
                arm64_clean_dcache_range(ptr, bo.size_bytes as usize);
                self.cpu_clean_count += 1;
            }
        }
        Ok(())
    }

    fn make_cpu_visible(&mut self, token: NmResourceToken) -> Result<(), Self::Error> {
        let bo = self
            .bos
            .get(&token.id)
            .filter(|b| b.token == token)
            .ok_or(XnuAdrenoError::InvalidBoHandle)?;
        if (bo.descriptor.visibility.capability_flags
            & visibility_flags::REQUIRES_CPU_INVALIDATE_AFTER_GPU)
            != 0
        {
            if let Some(ptr) = bo.cpu_ptr {
                arm64_clean_invalidate_dcache_range(ptr, bo.size_bytes as usize);
                self.cpu_invalidate_count += 1;
            }
        }
        Ok(())
    }

    fn submit(
        &mut self,
        batch_bytes: &[u8],
        wait_fences: &[NmFenceToken],
    ) -> Result<NmFenceToken, Self::Error> {
        if batch_bytes.is_empty() || (batch_bytes.len() % 4) != 0 {
            return Err(XnuAdrenoError::InvalidArgument("batch_bytes must be non-empty 4-byte multiple"));
        }
        let words: Vec<u32> = batch_bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let last_wait = wait_fences.last().copied();
        self.submit_ibs(&[&words], last_wait, 5_000_000_000)
    }

    fn wait(&mut self, fence: NmFenceToken, timeout_ns: u64) -> Result<bool, Self::Error> {
        let req = NativeAdrenoAbiWaitFence {
            fence: fence.value,
            timeout_ns,
        };
        self.transport
            .call_tunnel(method::WAIT_FENCE, as_bytes(&req), &mut [])?;
        self.poll_status()?;
        Ok(true)
    }

    fn retire(&mut self, completed_fence: NmFenceToken) -> Result<Vec<NmResourceToken>, Self::Error> {
        let mut remaining = VecDeque::with_capacity(self.pending_ibs.len());
        while let Some(ib) = self.pending_ibs.pop_front() {
            if ib.fence.is_reached_by(&completed_fence) {
                if let (Some(tok), Some(ptr)) = (ib.cpu_token, ib.cpu_ptr) {
                    let _ = self.transport.unmap_cpu_view(tok, ptr);
                    let unmap_req = NativeAdrenoAbiBoCpuUnmap {
                        handle: ib.handle,
                        token: tok,
                        reserved: 0,
                    };
                    let _ = self
                        .transport
                        .call_tunnel(method::BO_CPU_UNMAP, as_bytes(&unmap_req), &mut []);
                }
                let free_req = NativeAdrenoAbiBoFree { handle: ib.handle };
                let _ = self
                    .transport
                    .call_tunnel(method::BO_FREE, as_bytes(&free_req), &mut []);
            } else {
                remaining.push_back(ib);
            }
        }
        self.pending_ibs = remaining;
        Ok(Vec::new())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport::MockXnuTransport;
    use native_metal_schema::{ImageLayout, PixelFormat, ResourceKind};

    #[test]
    fn xnu_backend_owned_coherent_vs_iosurface_host_import_cache_contract() {
        let mut backend = XnuAdrenoBackend::new(MockXnuTransport::default(), 1).unwrap();
        assert_eq!(backend.device_info().chip_id, ADRENO740_CHIP_ID);
        assert!(backend.owned_is_coherent());

        // 1. Owned BO -> OwnedCoherent -> ZERO cache maintenance!
        let owned_req = ResourceAllocRequest {
            kind: ResourceKind::Buffer as u16,
            size_bytes: 4096,
            align_bytes: 4096,
            layout: ImageLayout::Linear as u16,
            pixel_format: PixelFormat::None as u16,
            width: 4096,
            height: 1,
            stride_bytes: 4096,
            visibility: NmVisibilityContract {
                coherency_mode: CoherencyMode::OwnedCoherent as u32,
                cpu_access_mask: 3,
                gpu_access_mask: 3,
                capability_flags: 0,
            },
            external_handle: None,
        };
        let owned = backend.allocate_or_import(&owned_req).unwrap();
        assert_eq!(owned.visibility.coherency_mode, CoherencyMode::OwnedCoherent as u32);
        backend.write_bo(owned.token, 0, b"HELLO_A740").unwrap();
        backend.make_gpu_visible(owned.token).unwrap();
        backend.make_cpu_visible(owned.token).unwrap();
        assert_eq!(backend.cpu_clean_count, 0, "OwnedCoherent must NOT do CPU clean");
        assert_eq!(backend.cpu_invalidate_count, 0, "OwnedCoherent must NOT do CPU invalidate");
        assert_eq!(&backend.read_bo(owned.token, 0, 10).unwrap(), b"HELLO_A740");

        // 2. Imported IOSurface (host-pinned page-aligned buffer) -> explicit cache maintenance!
        #[repr(align(4096))]
        struct AlignedPage([u8; 4096]);
        let mut page = Box::new(AlignedPage([0u8; 4096]));
        let imp_req = ResourceAllocRequest {
            external_handle: Some(page.0.as_mut_ptr() as u64),
            kind: ResourceKind::ExternalIoSurface as u16,
            ..owned_req
        };
        let imp = backend.allocate_or_import(&imp_req).unwrap();
        assert_eq!(
            imp.visibility.coherency_mode,
            CoherencyMode::HostImportExplicitMaint as u32
        );
        backend.make_gpu_visible(imp.token).unwrap();
        backend.make_cpu_visible(imp.token).unwrap();
        assert_eq!(backend.cpu_clean_count, 1, "HostImport MUST clean before GPU");
        assert_eq!(backend.cpu_invalidate_count, 1, "HostImport MUST invalidate after GPU");

        // 3. Submit IB + wait + retire reclaims kernel IB BO!
        let nop_ib = [0x7010_0001u32, 0u32];
        let fence = backend.submit_ibs(&[&nop_ib], None, 1_000_000).unwrap();
        assert_eq!(backend.pending_ib_count(), 1);
        assert!(backend.wait(fence, 1_000_000).unwrap());
        let _ = backend.retire(fence).unwrap();
        assert_eq!(backend.pending_ib_count(), 0);
        assert_eq!(backend.transport().submitted_ib_count, 1);

        // 4. GOP scanout mode query & GPU priority
        let mode = backend.query_gop_mode().unwrap();
        assert_eq!(mode.width, 3048);
        assert_eq!(mode.height, 2032);
        backend.set_priority(1, 2).unwrap();
        assert_eq!(backend.transport().last_priority, Some((1, 2)));

        // 5. Fault detection bumps address_space_generation!
        backend.transport_mut().faults += 1;
        assert!(matches!(
            backend.poll_status(),
            Err(XnuAdrenoError::GpuFault { faults_before: 0, faults_after: 1 })
        ));
        assert_eq!(backend.address_space_generation(), 2);

        backend.free_bo(owned.token).unwrap();
        backend.free_bo(imp.token).unwrap();
        assert_eq!(backend.transport().live_bo_count(), 0);
    }
}
