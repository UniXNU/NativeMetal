// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Real Linux `drm/msm` backend (`/dev/dri/renderD128`) + `devfreq`/OPP/thermal reader.
//!
//! Strictly isolated from `backend-xnu-adreno` per Contract 1; zero Turnip/Vulkan linkage.
//! Implements all 6 Contract 1 primitives (`allocate_or_import`, `make_gpu_visible`,
//! `make_cpu_visible`, `submit`, `wait`, `retire`) over real `DRM_IOCTL_MSM_*` ioctls.

pub mod ioctl;
pub mod sysfs;

#[cfg(target_os = "linux")]
use std::collections::{BTreeMap, VecDeque};
#[cfg(not(target_os = "linux"))]
use std::collections::BTreeMap;
#[cfg(target_os = "linux")]
use std::fs::{File, OpenOptions};
#[cfg(not(target_os = "linux"))]
use std::fs::File;
use std::io;
#[cfg(target_os = "linux")]
use std::os::unix::io::{AsRawFd, RawFd};
#[cfg(target_os = "linux")]
use std::sync::atomic::{fence, Ordering};

use metal_plan::{GpuBackendPrimitives, ResourceAllocRequest};
#[cfg(target_os = "linux")]
use native_metal_schema::{
    gpu_profile_for_chip, visibility_flags, BackendKind, CoherencyMode, ImageLayout, NmFenceToken,
    NmGpuAddress, NmGpuProfile, NmResourceDescriptor, NmResourceToken, NmVisibilityContract,
    PixelFormat, ResourceKind, ADRENO740_CHIP_ID, ADRENO740_PAGE_BYTES,
};
#[cfg(not(target_os = "linux"))]
use native_metal_schema::{
    gpu_profile_for_chip, visibility_flags, BackendKind, CoherencyMode, NmFenceToken,
    NmGpuProfile, NmResourceDescriptor, NmResourceToken, ADRENO740_CHIP_ID,
};

use crate::ioctl::*;

pub const DEFAULT_DRM_RENDER_NODE: &str = "/dev/dri/renderD128";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LinuxMsmConfig {
    pub expected_chip_id: u32,
    pub backend_kind: BackendKind,
}

impl Default for LinuxMsmConfig {
    fn default() -> Self {
        Self {
            expected_chip_id: ADRENO740_CHIP_ID,
            backend_kind: BackendKind::LinuxMsm,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MsmHwParams {
    pub chip_id: u32,
    pub gmem_bytes: u32,
    pub gmem_base: u64,
    pub max_freq_hz: u64,
    pub va_start: u64,
    pub va_size: u64,
    pub highest_bank_bit: u32,
    pub ubwc_swizzle: u32,
    pub macrotile_mode: u32,
    pub uche_trap_base: u64,
    pub faults: u64,
    pub suspends: u64,
}

#[derive(Debug)]
pub enum LinuxMsmError {
    Io(io::Error),
    WrongChipId { expected: u32, got: u32 },
    UnsupportedChip { chip_id: u32, reason: &'static str },
    InvalidArgument(&'static str),
    StaleGeneration { expected: u64, got: u64 },
    UnknownBo(NmResourceToken),
    GpuFault { faults_before: u64, faults_after: u64 },
    GpuHang { fence: NmFenceToken },
    UnsupportedPlatform,
}

/// Resolve the authoritative GPU profile for a Linux `drm/msm` chip ID and verify whether
/// execution (PM4 emit) is enabled for that chip under Contract 7.
pub fn validate_msm_chip_support(chip_id: u32) -> Result<&'static NmGpuProfile, LinuxMsmError> {
    let profile = gpu_profile_for_chip(chip_id).ok_or(LinuxMsmError::UnsupportedChip {
        chip_id,
        reason: "unknown Adreno chip_id",
    })?;
    if !profile.supports_pm4_emit() || profile.gpu_gen != native_metal_schema::GpuGen::A7xx as u32 {
        return Err(LinuxMsmError::UnsupportedChip {
            chip_id,
            reason: "GPU profile known, but Linux MSM PM4 execution is not yet verified for this generation",
        });
    }
    Ok(profile)
}

impl From<io::Error> for LinuxMsmError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

#[derive(Debug)]
struct MsmBo {
    token: NmResourceToken,
    #[cfg(target_os = "linux")]
    gem_handle: u32,
    #[cfg(target_os = "linux")]
    iova: u64,
    #[cfg(target_os = "linux")]
    size_bytes: u64,
    #[cfg(target_os = "linux")]
    mmap_ptr: Option<*mut u8>,
    descriptor: NmResourceDescriptor,
}

// SAFETY: `LinuxMsmBackend` owns its BO mmaps exclusively (`&mut self` required for all operations).
unsafe impl Send for MsmBo {}

#[cfg(target_os = "linux")]
#[derive(Debug)]
struct PendingIbBo {
    fence: NmFenceToken,
    gem_handle: u32,
    mmap_ptr: Option<*mut u8>,
    size_bytes: u64,
}

#[cfg(target_os = "linux")]
unsafe impl Send for PendingIbBo {}

#[derive(Debug, Clone, Copy)]
pub struct MsmIbSubmitSlice<'a> {
    pub words: &'a [u32],
}

#[derive(Debug, Clone, Copy)]
pub struct MsmBoRef {
    pub token: NmResourceToken,
    pub write: bool,
    pub dump: bool,
}

pub struct LinuxMsmBackend {
    _file: File,
    #[cfg(target_os = "linux")]
    fd: RawFd,
    hw: MsmHwParams,
    gpu_profile: &'static NmGpuProfile,
    queue_id: u32,
    address_space_generation: u64,
    #[cfg(target_os = "linux")]
    next_token_id: u64,
    bos: BTreeMap<u64, MsmBo>,
    #[cfg(target_os = "linux")]
    pending_ibs: VecDeque<PendingIbBo>,
}

impl LinuxMsmBackend {
    pub fn gpu_profile(&self) -> &'static NmGpuProfile {
        self.gpu_profile
    }

    #[cfg(target_os = "linux")]
    pub fn open(node_path: &str, cfg: LinuxMsmConfig, as_generation: u64) -> Result<Self, LinuxMsmError> {
        let file = OpenOptions::new().read(true).write(true).open(node_path)?;
        let fd = file.as_raw_fd();

        let chip_id = Self::get_param_fd(fd, MSM_PARAM_CHIP_ID)? as u32;
        if cfg.expected_chip_id != 0 && chip_id != cfg.expected_chip_id {
            return Err(LinuxMsmError::WrongChipId {
                expected: cfg.expected_chip_id,
                got: chip_id,
            });
        }
        let gpu_profile = validate_msm_chip_support(chip_id)?;

        let hw = MsmHwParams {
            chip_id,
            gmem_bytes: Self::get_param_fd(fd, MSM_PARAM_GMEM_SIZE).unwrap_or(0) as u32,
            gmem_base: Self::get_param_fd(fd, MSM_PARAM_GMEM_BASE).unwrap_or(0),
            max_freq_hz: Self::get_param_fd(fd, MSM_PARAM_MAX_FREQ).unwrap_or(0),
            va_start: Self::get_param_fd(fd, MSM_PARAM_VA_START).unwrap_or(0),
            va_size: Self::get_param_fd(fd, MSM_PARAM_VA_SIZE).unwrap_or(0),
            highest_bank_bit: Self::get_param_fd(fd, MSM_PARAM_HIGHEST_BANK_BIT).unwrap_or(0) as u32,
            ubwc_swizzle: Self::get_param_fd(fd, MSM_PARAM_UBWC_SWIZZLE).unwrap_or(0) as u32,
            macrotile_mode: Self::get_param_fd(fd, MSM_PARAM_MACROTILE_MODE).unwrap_or(0) as u32,
            uche_trap_base: Self::get_param_fd(fd, MSM_PARAM_UCHE_TRAP_BASE).unwrap_or(0),
            faults: Self::get_param_fd(fd, MSM_PARAM_FAULTS).unwrap_or(0),
            suspends: Self::get_param_fd(fd, MSM_PARAM_SUSPENDS).unwrap_or(0),
        };

        let mut sq = DrmMsmSubmitqueue {
            flags: MSM_SUBMITQUEUE_ALLOW_PREEMPT,
            prio: 1,
            id: 0,
        };
        // Fallback to prio 0 / flags 0 if preemption flag unsupported on kernel.
        if unsafe { ioctl::raw::ioctl_ptr(fd, DRM_IOCTL_MSM_SUBMITQUEUE_NEW, &mut sq) }.is_err() {
            sq.flags = 0;
            sq.prio = 0;
            unsafe { ioctl::raw::ioctl_ptr(fd, DRM_IOCTL_MSM_SUBMITQUEUE_NEW, &mut sq) }?;
        }

        Ok(Self {
            _file: file,
            fd,
            hw,
            gpu_profile,
            queue_id: sq.id,
            address_space_generation: as_generation.max(1),
            next_token_id: 1,
            bos: BTreeMap::new(),
            pending_ibs: VecDeque::new(),
        })
    }

    #[cfg(not(target_os = "linux"))]
    pub fn open(_node_path: &str, _cfg: LinuxMsmConfig, _as_generation: u64) -> Result<Self, LinuxMsmError> {
        Err(LinuxMsmError::UnsupportedPlatform)
    }

    #[cfg(target_os = "linux")]
    fn get_param_fd(fd: RawFd, param: u32) -> Result<u64, LinuxMsmError> {
        let mut p = DrmMsmParam {
            pipe: MSM_PIPE_3D0,
            param,
            value: 0,
            len: 0,
            pad: 0,
        };
        unsafe { ioctl::raw::ioctl_ptr(fd, DRM_IOCTL_MSM_GET_PARAM, &mut p) }?;
        Ok(p.value)
    }

    pub const fn hw_params(&self) -> MsmHwParams {
        self.hw
    }

    pub const fn queue_id(&self) -> u32 {
        self.queue_id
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

    #[cfg(target_os = "linux")]
    pub fn query_faults(&self) -> Result<u64, LinuxMsmError> {
        Self::get_param_fd(self.fd, MSM_PARAM_FAULTS)
    }

    #[cfg(not(target_os = "linux"))]
    pub fn query_faults(&self) -> Result<u64, LinuxMsmError> {
        Err(LinuxMsmError::UnsupportedPlatform)
    }

    #[cfg(target_os = "linux")]
    pub fn query_timestamp(&self) -> Result<u64, LinuxMsmError> {
        Self::get_param_fd(self.fd, MSM_PARAM_TIMESTAMP)
    }

    #[cfg(not(target_os = "linux"))]
    pub fn query_timestamp(&self) -> Result<u64, LinuxMsmError> {
        Err(LinuxMsmError::UnsupportedPlatform)
    }

    #[cfg(target_os = "linux")]
    fn alloc_raw_gem(&self, size_bytes: u64, bo_flags: u32) -> Result<(u32, u64, *mut u8), LinuxMsmError> {
        let aligned = ((size_bytes.max(1) + u64::from(ADRENO740_PAGE_BYTES) - 1)
            / u64::from(ADRENO740_PAGE_BYTES))
            * u64::from(ADRENO740_PAGE_BYTES);

        let mut req = DrmMsmGemNew {
            size: aligned,
            flags: bo_flags,
            handle: 0,
        };
        unsafe { ioctl::raw::ioctl_ptr(self.fd, DRM_IOCTL_MSM_GEM_NEW, &mut req) }?;
        let handle = req.handle;

        let mut info_iova = DrmMsmGemInfo {
            handle,
            info: MSM_INFO_GET_IOVA,
            value: 0,
            len: 0,
            pad: 0,
        };
        if let Err(e) = unsafe { ioctl::raw::ioctl_ptr(self.fd, DRM_IOCTL_MSM_GEM_INFO, &mut info_iova) } {
            let _ = self.close_raw_gem(handle, None, 0);
            return Err(e.into());
        }

        let mut info_off = DrmMsmGemInfo {
            handle,
            info: MSM_INFO_GET_OFFSET,
            value: 0,
            len: 0,
            pad: 0,
        };
        if let Err(e) = unsafe { ioctl::raw::ioctl_ptr(self.fd, DRM_IOCTL_MSM_GEM_INFO, &mut info_off) } {
            let _ = self.close_raw_gem(handle, None, 0);
            return Err(e.into());
        }

        let ptr = match unsafe { ioctl::raw::mmap_bo(self.fd, aligned as usize, info_off.value) } {
            Ok(p) => p,
            Err(e) => {
                let _ = self.close_raw_gem(handle, None, 0);
                return Err(e.into());
            }
        };

        Ok((handle, info_iova.value, ptr))
    }

    #[cfg(target_os = "linux")]
    fn close_raw_gem(&self, handle: u32, mmap_ptr: Option<*mut u8>, len: u64) -> Result<(), LinuxMsmError> {
        if let Some(ptr) = mmap_ptr {
            let _ = unsafe { ioctl::raw::munmap_bo(ptr, len as usize) };
        }
        let mut close = DrmGemClose { handle, pad: 0 };
        unsafe { ioctl::raw::ioctl_ptr(self.fd, DRM_IOCTL_GEM_CLOSE, &mut close) }?;
        Ok(())
    }

    /// Write CPU bytes into a mapped BO at `offset` and ensure GPU visibility.
    #[cfg(not(target_os = "linux"))]
    pub fn write_bo(&mut self, _token: NmResourceToken, _offset: u64, _data: &[u8]) -> Result<(), LinuxMsmError> {
        Err(LinuxMsmError::UnsupportedPlatform)
    }

    #[cfg(target_os = "linux")]
    pub fn write_bo(&mut self, token: NmResourceToken, offset: u64, data: &[u8]) -> Result<(), LinuxMsmError> {
        let bo = self.bos.get(&token.id).ok_or(LinuxMsmError::UnknownBo(token))?;
        if bo.token != token {
            return Err(LinuxMsmError::UnknownBo(token));
        }
        let end = offset
            .checked_add(data.len() as u64)
            .ok_or(LinuxMsmError::InvalidArgument("write_bo offset overflow"))?;
        if end > bo.size_bytes {
            return Err(LinuxMsmError::InvalidArgument("write_bo out of bounds"));
        }
        let ptr = bo.mmap_ptr.ok_or(LinuxMsmError::InvalidArgument("bo not mapped"))?;
        self.make_cpu_visible(token)?;
        unsafe {
            core::ptr::copy_nonoverlapping(data.as_ptr(), ptr.add(offset as usize), data.len());
        }
        self.make_gpu_visible(token)?;
        Ok(())
    }

    /// Read GPU-written bytes from a mapped BO at `offset` after ensuring CPU visibility.
    #[cfg(not(target_os = "linux"))]
    pub fn read_bo(&mut self, _token: NmResourceToken, _offset: u64, _len: usize) -> Result<Vec<u8>, LinuxMsmError> {
        Err(LinuxMsmError::UnsupportedPlatform)
    }

    #[cfg(target_os = "linux")]
    pub fn read_bo(&mut self, token: NmResourceToken, offset: u64, len: usize) -> Result<Vec<u8>, LinuxMsmError> {
        let bo = self.bos.get(&token.id).ok_or(LinuxMsmError::UnknownBo(token))?;
        if bo.token != token {
            return Err(LinuxMsmError::UnknownBo(token));
        }
        let end = offset
            .checked_add(len as u64)
            .ok_or(LinuxMsmError::InvalidArgument("read_bo offset overflow"))?;
        if end > bo.size_bytes {
            return Err(LinuxMsmError::InvalidArgument("read_bo out of bounds"));
        }
        let ptr = bo.mmap_ptr.ok_or(LinuxMsmError::InvalidArgument("bo not mapped"))?;
        self.make_cpu_visible(token)?;
        let mut out = vec![0u8; len];
        unsafe {
            core::ptr::copy_nonoverlapping(ptr.add(offset as usize), out.as_mut_ptr(), len);
        }
        Ok(out)
    }

    #[cfg(not(target_os = "linux"))]
    pub fn free_bo(&mut self, _token: NmResourceToken) -> Result<(), LinuxMsmError> {
        Err(LinuxMsmError::UnsupportedPlatform)
    }

    #[cfg(target_os = "linux")]
    pub fn free_bo(&mut self, token: NmResourceToken) -> Result<(), LinuxMsmError> {
        let bo = self.bos.remove(&token.id).ok_or(LinuxMsmError::UnknownBo(token))?;
        self.close_raw_gem(bo.gem_handle, bo.mmap_ptr, bo.size_bytes)
    }

    /// Submit one or more A740 PM4 indirect buffers referencing existing BOs via `DRM_IOCTL_MSM_GEM_SUBMIT`.
    #[cfg(not(target_os = "linux"))]
    pub fn submit_ibs(
        &mut self,
        _ibs: &[MsmIbSubmitSlice<'_>],
        _bo_refs: &[MsmBoRef],
    ) -> Result<NmFenceToken, LinuxMsmError> {
        Err(LinuxMsmError::UnsupportedPlatform)
    }

    #[cfg(target_os = "linux")]
    pub fn submit_ibs(
        &mut self,
        ibs: &[MsmIbSubmitSlice<'_>],
        bo_refs: &[MsmBoRef],
    ) -> Result<NmFenceToken, LinuxMsmError> {
        if ibs.is_empty() || ibs.len() > 128 {
            return Err(LinuxMsmError::InvalidArgument("ib_count out of range 1..=128"));
        }

        let faults_before = self.query_faults().unwrap_or(self.hw.faults);

        let mut submit_bos: Vec<DrmMsmGemSubmitBo> = Vec::with_capacity(ibs.len() + bo_refs.len());
        let mut submit_cmds: Vec<DrmMsmGemSubmitCmd> = Vec::with_capacity(ibs.len());
        let mut temp_ib_bos: Vec<(u32, *mut u8, u64)> = Vec::with_capacity(ibs.len());

        // Attach referenced user BOs first (deduplicated by GEM handle).
        let mut seen_handles: BTreeMap<u32, usize> = BTreeMap::new();
        for bref in bo_refs {
            let bo = self
                .bos
                .get(&bref.token.id)
                .ok_or(LinuxMsmError::UnknownBo(bref.token))?;
            if bo.token != bref.token {
                return Err(LinuxMsmError::UnknownBo(bref.token));
            }
            let mut flags = MSM_SUBMIT_BO_READ | MSM_SUBMIT_BO_NO_IMPLICIT;
            if bref.write {
                flags |= MSM_SUBMIT_BO_WRITE;
            }
            if bref.dump {
                flags |= MSM_SUBMIT_BO_DUMP;
            }
            if let Some(&idx) = seen_handles.get(&bo.gem_handle) {
                submit_bos[idx].flags |= flags;
            } else {
                seen_handles.insert(bo.gem_handle, submit_bos.len());
                submit_bos.push(DrmMsmGemSubmitBo {
                    flags,
                    handle: bo.gem_handle,
                    presumed: bo.iova,
                });
            }
        }

        // Allocate temporary IB BOs, copy PM4 dwords, and register MSM_SUBMIT_CMD_BUF entries.
        for ib in ibs {
            if ib.words.is_empty() {
                continue;
            }
            let byte_len = (ib.words.len() * 4) as u64;
            let aligned = ((byte_len + u64::from(ADRENO740_PAGE_BYTES) - 1)
                / u64::from(ADRENO740_PAGE_BYTES))
                * u64::from(ADRENO740_PAGE_BYTES);
            let (gem_handle, iova, ptr) = match self.alloc_raw_gem(aligned, MSM_BO_WC) {
                Ok(v) => v,
                Err(e) => {
                    for (h, p, sz) in temp_ib_bos {
                        let _ = self.close_raw_gem(h, Some(p), sz);
                    }
                    return Err(e);
                }
            };
            unsafe {
                core::ptr::copy_nonoverlapping(
                    ib.words.as_ptr().cast::<u8>(),
                    ptr,
                    byte_len as usize,
                );
            }
            fence(Ordering::SeqCst);
            let bo_idx = submit_bos.len() as u32;
            submit_bos.push(DrmMsmGemSubmitBo {
                flags: MSM_SUBMIT_BO_READ | MSM_SUBMIT_BO_DUMP | MSM_SUBMIT_BO_NO_IMPLICIT,
                handle: gem_handle,
                presumed: iova,
            });
            submit_cmds.push(DrmMsmGemSubmitCmd {
                cmd_type: MSM_SUBMIT_CMD_BUF,
                submit_idx: bo_idx,
                submit_offset: 0,
                size: byte_len as u32,
                pad: 0,
                nr_relocs: 0,
                relocs_or_iova: 0,
            });
            temp_ib_bos.push((gem_handle, ptr, aligned));
        }

        if submit_cmds.is_empty() {
            return Err(LinuxMsmError::InvalidArgument("all IB slices empty"));
        }

        let mut submit = DrmMsmGemSubmit {
            flags: MSM_PIPE_3D0 | MSM_SUBMIT_NO_IMPLICIT,
            fence: 0,
            nr_bos: submit_bos.len() as u32,
            nr_cmds: submit_cmds.len() as u32,
            bos: submit_bos.as_ptr() as u64,
            cmds: submit_cmds.as_ptr() as u64,
            fence_fd: -1,
            queueid: self.queue_id,
            in_syncobjs: 0,
            out_syncobjs: 0,
            nr_in_syncobjs: 0,
            nr_out_syncobjs: 0,
            syncobj_stride: 0,
            pad: 0,
        };

        let rc = unsafe { ioctl::raw::ioctl_ptr(self.fd, DRM_IOCTL_MSM_GEM_SUBMIT, &mut submit) };
        if let Err(e) = rc {
            for (h, p, sz) in temp_ib_bos {
                let _ = self.close_raw_gem(h, Some(p), sz);
            }
            return Err(e.into());
        }

        let tok = NmFenceToken::new(
            BackendKind::LinuxMsm as u32,
            self.queue_id,
            self.address_space_generation,
            u64::from(submit.fence),
        );
        for (h, p, sz) in temp_ib_bos {
            self.pending_ibs.push_back(PendingIbBo {
                fence: tok,
                gem_handle: h,
                mmap_ptr: Some(p),
                size_bytes: sz,
            });
        }

        let faults_after = self.query_faults().unwrap_or(faults_before);
        if faults_after > faults_before {
            self.hw.faults = faults_after;
            return Err(LinuxMsmError::GpuFault {
                faults_before,
                faults_after,
            });
        }

        Ok(tok)
    }

    pub fn free_all_bos(&mut self) {
        #[cfg(target_os = "linux")]
        {
            let tokens: Vec<NmResourceToken> = self.bos.values().map(|b| b.token).collect();
            for t in tokens {
                let _ = self.free_bo(t);
            }
            while let Some(ib) = self.pending_ibs.pop_front() {
                let _ = self.close_raw_gem(ib.gem_handle, ib.mmap_ptr, ib.size_bytes);
            }
        }
    }
}

impl Drop for LinuxMsmBackend {
    fn drop(&mut self) {
        self.free_all_bos();
        #[cfg(target_os = "linux")]
        {
            let mut q = self.queue_id;
            let _ = unsafe { ioctl::raw::ioctl_ptr(self.fd, DRM_IOCTL_MSM_SUBMITQUEUE_CLOSE, &mut q) };
        }
    }
}

impl GpuBackendPrimitives for LinuxMsmBackend {
    type Error = LinuxMsmError;

    fn backend_kind(&self) -> BackendKind {
        BackendKind::LinuxMsm
    }

    fn address_space_generation(&self) -> u64 {
        self.address_space_generation
    }

    fn allocate_or_import(
        &mut self,
        request: &ResourceAllocRequest,
    ) -> Result<NmResourceDescriptor, Self::Error> {
        #[cfg(target_os = "linux")]
        {
            let aligned = ((request.size_bytes.max(1) + u64::from(ADRENO740_PAGE_BYTES) - 1)
                / u64::from(ADRENO740_PAGE_BYTES))
                * u64::from(ADRENO740_PAGE_BYTES);
            let ubwc_layout = if request.layout == ImageLayout::Ubwc4 as u16 {
                if self.hw.ubwc_swizzle == 0
                    || (request.visibility.capability_flags & visibility_flags::EXTERNAL_SHARED) != 0
                {
                    return Err(LinuxMsmError::InvalidArgument(
                        "UBWC 4.0 unavailable or unsupported on external shared BO",
                    ));
                }
                let Some(u) = [1u32, 2u32, 4u32].into_iter().find_map(|s| {
                    metal_plan::compute_ubwc4_layout(
                        request.width,
                        request.height,
                        request.pixel_format,
                        s,
                        1,
                        1,
                    )
                    .filter(|u| u.pixel_pitch == request.stride_bytes && aligned >= u.total_bo_bytes)
                }) else {
                    return Err(LinuxMsmError::InvalidArgument(
                        "UBWC 4.0 surface dimensions/stride/size mismatch",
                    ));
                };
                Some(u)
            } else {
                if request.layout == ImageLayout::Tiled6_3 as u16
                    && request.width > 0
                    && request.height > 0
                {
                    let ok = [1u32, 2u32, 4u32].into_iter().any(|s| {
                        metal_plan::compute_tiled63_layout(
                            request.width,
                            request.height,
                            request.pixel_format,
                            s,
                            1,
                        )
                        .is_some_and(|t| {
                            request.stride_bytes >= t.pixel_pitch
                                && (request.stride_bytes % t.pitch_align_bytes) == 0
                                && aligned >= t.total_bo_bytes
                        })
                    });
                    if !ok {
                        return Err(LinuxMsmError::InvalidArgument(
                            "TILE6_3 surface stride_bytes or size_bytes mismatch",
                        ));
                    }
                }
                None
            };
            let requested_flags =
                if request.visibility.coherency_mode == CoherencyMode::OwnedCoherent as u32 {
                    MSM_BO_CACHED_COHERENT
                } else {
                    MSM_BO_WC
                };
            let (actual_flags, (gem_handle, iova, ptr)) =
                match self.alloc_raw_gem(aligned, requested_flags) {
                    Ok(res) => (requested_flags, res),
                    Err(_) if requested_flags != MSM_BO_WC => {
                        (MSM_BO_WC, self.alloc_raw_gem(aligned, MSM_BO_WC)?)
                    }
                    Err(e) => return Err(e),
                };
            if let Some(u) = ubwc_layout {
                let flag_len = (u.flag_total_bytes as usize).min(aligned as usize);
                if !ptr.is_null() && flag_len > 0 {
                    unsafe {
                        core::ptr::write_bytes(
                            ptr,
                            metal_plan::ADRENO740_UBWC_UNCOMPRESSED_BYTE,
                            flag_len,
                        );
                    }
                }
            }

            let id = self.next_token_id;
            self.next_token_id += 1;
            let token = NmResourceToken {
                id,
                generation: self.address_space_generation as u32,
                kind: if request.kind == 0 {
                    ResourceKind::Buffer as u16
                } else {
                    request.kind
                },
                flags: 0,
            };

            let (actual_coherency, extra_cap_flags) = coherency_for_bo_flags(actual_flags);
            let mut vis = NmVisibilityContract {
                coherency_mode: actual_coherency as u32,
                cpu_access_mask: 3,
                gpu_access_mask: 3,
                capability_flags: request.visibility.capability_flags | extra_cap_flags,
            };
            if self.hw.gmem_bytes >= 3 * 1024 * 1024 {
                vis.capability_flags |= visibility_flags::GMEM_APPROVED_BY_BACKEND;
            }
            if self.hw.ubwc_swizzle != 0
                && (vis.capability_flags & visibility_flags::EXTERNAL_SHARED) == 0
            {
                vis.capability_flags |= visibility_flags::UBWC_APPROVED_BY_BACKEND;
            }

            let desc = NmResourceDescriptor {
                token,
                gpu_addr: NmGpuAddress {
                    va: iova,
                    address_space_generation: self.address_space_generation,
                    size_bytes: aligned,
                    align_bytes: ADRENO740_PAGE_BYTES,
                    flags: 0,
                },
                visibility: vis,
                layout: if request.layout == 0 {
                    ImageLayout::Linear as u16
                } else {
                    request.layout
                },
                pixel_format: if request.pixel_format == 0 {
                    PixelFormat::None as u16
                } else {
                    request.pixel_format
                },
                width: request.width,
                height: request.height,
                stride_bytes: request.stride_bytes,
            };

            self.bos.insert(
                id,
                MsmBo {
                    token,
                    gem_handle,
                    iova,
                    size_bytes: aligned,
                    mmap_ptr: Some(ptr),
                    descriptor: desc,
                },
            );
            Ok(desc)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = request;
            Err(LinuxMsmError::UnsupportedPlatform)
        }
    }

    fn make_gpu_visible(&mut self, token: NmResourceToken) -> Result<(), Self::Error> {
        #[cfg(target_os = "linux")]
        {
            let bo = self.bos.get(&token.id).ok_or(LinuxMsmError::UnknownBo(token))?;
            if bo.token != token {
                return Err(LinuxMsmError::UnknownBo(token));
            }
            fence(Ordering::SeqCst);
            let mut fini = DrmMsmGemCpuFini {
                handle: bo.gem_handle,
            };
            // Best-effort CPU_FINI (WC buffers may return 0 or EINVAL if not prepped).
            let _ = unsafe { ioctl::raw::ioctl_ptr(self.fd, DRM_IOCTL_MSM_GEM_CPU_FINI, &mut fini) };
            Ok(())
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = token;
            Err(LinuxMsmError::UnsupportedPlatform)
        }
    }

    fn make_cpu_visible(&mut self, token: NmResourceToken) -> Result<(), Self::Error> {
        #[cfg(target_os = "linux")]
        {
            let bo = self.bos.get(&token.id).ok_or(LinuxMsmError::UnknownBo(token))?;
            if bo.token != token {
                return Err(LinuxMsmError::UnknownBo(token));
            }
            let mut prep = DrmMsmGemCpuPrep {
                handle: bo.gem_handle,
                op: MSM_PREP_READ | MSM_PREP_WRITE,
                timeout: ioctl::raw::monotonic_deadline(5_000_000_000),
            };
            unsafe { ioctl::raw::ioctl_ptr(self.fd, DRM_IOCTL_MSM_GEM_CPU_PREP, &mut prep) }?;
            fence(Ordering::SeqCst);
            Ok(())
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = token;
            Err(LinuxMsmError::UnsupportedPlatform)
        }
    }

    fn submit(
        &mut self,
        batch_bytes: &[u8],
        _wait_fences: &[NmFenceToken],
    ) -> Result<NmFenceToken, Self::Error> {
        #[cfg(target_os = "linux")]
        {
            if batch_bytes.is_empty() || batch_bytes.len() % 4 != 0 {
                return Err(LinuxMsmError::InvalidArgument("PM4 IB bytes must be non-empty 4-byte multiple"));
            }
            let words: Vec<u32> = batch_bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let refs: Vec<MsmBoRef> = self
                .bos
                .values()
                .map(|b| MsmBoRef {
                    token: b.token,
                    write: true,
                    dump: false,
                })
                .collect();
            self.submit_ibs(&[MsmIbSubmitSlice { words: &words }], &refs)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = batch_bytes;
            Err(LinuxMsmError::UnsupportedPlatform)
        }
    }

    fn wait(&mut self, fence_tok: NmFenceToken, timeout_ns: u64) -> Result<bool, Self::Error> {
        #[cfg(target_os = "linux")]
        {
            if fence_tok.backend_kind != BackendKind::LinuxMsm as u32 {
                return Err(LinuxMsmError::InvalidArgument("wrong backend_kind for LinuxMsm wait"));
            }
            if fence_tok.generation != self.address_space_generation {
                return Err(LinuxMsmError::StaleGeneration {
                    expected: self.address_space_generation,
                    got: fence_tok.generation,
                });
            }
            let faults_before = self.query_faults().unwrap_or(self.hw.faults);
            let mut wf = DrmMsmWaitFence {
                fence: fence_tok.value as u32,
                flags: 0,
                timeout: ioctl::raw::monotonic_deadline(timeout_ns),
                queueid: fence_tok.ctx_id,
                pad: 0,
            };
            match unsafe { ioctl::raw::ioctl_ptr(self.fd, DRM_IOCTL_MSM_WAIT_FENCE, &mut wf) } {
                Ok(()) => {
                    let faults_after = self.query_faults().unwrap_or(faults_before);
                    if faults_after > faults_before {
                        self.hw.faults = faults_after;
                        return Err(LinuxMsmError::GpuFault {
                            faults_before,
                            faults_after,
                        });
                    }
                    Ok(true)
                }
                Err(e) if e.raw_os_error() == Some(110) => Err(LinuxMsmError::GpuHang { fence: fence_tok }), // ETIMEDOUT
                Err(e) => Err(e.into()),
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (fence_tok, timeout_ns);
            Err(LinuxMsmError::UnsupportedPlatform)
        }
    }

    fn retire(&mut self, completed_fence: NmFenceToken) -> Result<Vec<NmResourceToken>, Self::Error> {
        #[cfg(target_os = "linux")]
        {
            let mut remaining = VecDeque::with_capacity(self.pending_ibs.len());
            while let Some(ib) = self.pending_ibs.pop_front() {
                if ib.fence.is_reached_by(&completed_fence) {
                    let _ = self.close_raw_gem(ib.gem_handle, ib.mmap_ptr, ib.size_bytes);
                } else {
                    remaining.push_back(ib);
                }
            }
            self.pending_ibs = remaining;
            Ok(Vec::new())
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = completed_fence;
            Err(LinuxMsmError::UnsupportedPlatform)
        }
    }
}

/// Maps the actual kernel-admitted `MSM_BO_*` flag back to an honest Contract 1
/// `CoherencyMode` and visibility capability bitmask (#179.1).
pub const fn coherency_for_bo_flags(actual_flags: u32) -> (CoherencyMode, u32) {
    if actual_flags == MSM_BO_CACHED_COHERENT {
        (CoherencyMode::OwnedCoherent, 0)
    } else {
        (
            CoherencyMode::NonCoherent,
            visibility_flags::REQUIRES_CPU_CLEAN_BEFORE_GPU
                | visibility_flags::REQUIRES_CPU_INVALIDATE_AFTER_GPU,
        )
    }
}

/// Probes a Linux DRM render node via `DRM_IOCTL_VERSION` and `DRM_IOCTL_MSM_GET_PARAM`
/// (using `MSM_PIPE_3D0 = 0x10`) and returns the JSON object expected by BusyBox
/// `/usr/libexec/selftest.sh` (`--probe-only`, #179.1 + #179.2).
pub fn probe_drm_msm_json(dev_path: &str) -> Result<String, String> {
    #[cfg(target_os = "linux")]
    {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(dev_path)
            .map_err(|e| format!("open {} failed: {}", dev_path, e))?;
        let fd = file.as_raw_fd();

        let mut name_buf = [0u8; 64];
        let mut date_buf = [0u8; 64];
        let mut desc_buf = [0u8; 128];
        let mut ver = DrmVersion {
            version_major: 0,
            version_minor: 0,
            version_patchlevel: 0,
            name_len: name_buf.len(),
            name: name_buf.as_mut_ptr(),
            date_len: date_buf.len(),
            date: date_buf.as_mut_ptr(),
            desc_len: desc_buf.len(),
            desc: desc_buf.as_mut_ptr(),
        };
        unsafe { ioctl::raw::ioctl_ptr(fd, DRM_IOCTL_VERSION, &mut ver) }
            .map_err(|e| format!("DRM_IOCTL_VERSION failed: {}", e))?;
        let name_len = ver.name_len.min(name_buf.len());
        let driver = String::from_utf8_lossy(&name_buf[..name_len])
            .trim_end_matches('\0')
            .to_string();

        let get_opt = |param: u32| -> Option<u64> { LinuxMsmBackend::get_param_fd(fd, param).ok() };
        let chip_id = get_opt(MSM_PARAM_CHIP_ID);
        let gpu_id = get_opt(MSM_PARAM_GPU_ID);
        let gmem_size = get_opt(MSM_PARAM_GMEM_SIZE);
        let gmem_base = get_opt(MSM_PARAM_GMEM_BASE);
        let max_freq = get_opt(MSM_PARAM_MAX_FREQ);
        let timestamp = get_opt(MSM_PARAM_TIMESTAMP);
        let priorities = get_opt(MSM_PARAM_PRIORITIES);
        let faults = get_opt(MSM_PARAM_FAULTS);
        let suspends = get_opt(MSM_PARAM_SUSPENDS);
        let va_start = get_opt(MSM_PARAM_VA_START);
        let va_size = get_opt(MSM_PARAM_VA_SIZE);
        let hbb = get_opt(MSM_PARAM_HIGHEST_BANK_BIT);
        let ubwc_swizzle = get_opt(MSM_PARAM_UBWC_SWIZZLE);
        let macrotile = get_opt(MSM_PARAM_MACROTILE_MODE);
        let uche_trap = get_opt(MSM_PARAM_UCHE_TRAP_BASE);

        let chip_ok = chip_id
            .map(|v| v == u64::from(ADRENO740_CHIP_ID))
            .unwrap_or(false);
        let profile = chip_id.and_then(|v| gpu_profile_for_chip(v as u32));
        let chip_gen = profile.map(|p| u64::from(p.gpu_gen));
        let chip_known = profile.is_some();
        let chip_ready = profile.is_some_and(|p| {
            p.supports_pm4_emit() && p.gpu_gen == native_metal_schema::GpuGen::A7xx as u32
        });
        let fmt_u64 = |v: Option<u64>| v.map(|x| x.to_string()).unwrap_or_else(|| "null".into());
        let fmt_hex32 = |v: Option<u64>| {
            v.map(|x| format!("\"0x{:08x}\"", x))
                .unwrap_or_else(|| "null".into())
        };
        let fmt_hex64 = |v: Option<u64>| {
            v.map(|x| format!("\"0x{:x}\"", x))
                .unwrap_or_else(|| "null".into())
        };

        Ok(format!(
            "{{\"device\":\"{}\",\"drm_driver\":\"{}\",\"drm_version\":\"{}.{}.{}\",\
\"chip_id\":{},\"chip_id_hex\":{},\"chip_id_matches_a740\":{},\
\"chip_gen\":{},\"chip_known\":{},\"chip_execution_ready\":{},\
\"gpu_id\":{},\"gmem_size\":{},\"gmem_base_hex\":{},\"max_freq_hz\":{},\
\"timestamp\":{},\"priorities\":{},\"faults\":{},\"suspends\":{},\
\"va_start_hex\":{},\"va_size_hex\":{},\"highest_bank_bit\":{},\
\"ubwc_swizzle\":{},\"macrotile_mode\":{},\"uche_trap_base_hex\":{}}}",
            dev_path,
            driver,
            ver.version_major,
            ver.version_minor,
            ver.version_patchlevel,
            fmt_u64(chip_id),
            fmt_hex32(chip_id),
            chip_ok,
            fmt_u64(chip_gen),
            chip_known,
            chip_ready,
            fmt_u64(gpu_id),
            fmt_u64(gmem_size),
            fmt_hex64(gmem_base),
            fmt_u64(max_freq),
            fmt_u64(timestamp),
            fmt_u64(priorities),
            fmt_u64(faults),
            fmt_u64(suspends),
            fmt_hex64(va_start),
            fmt_hex64(va_size),
            fmt_u64(hbb),
            fmt_u64(ubwc_swizzle),
            fmt_u64(macrotile),
            fmt_hex64(uche_trap),
        ))
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = dev_path;
        Err("unsupported platform".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ioctl_numbers_match_linux_msm_drm_h() {
        // Verify exact Linux kernel uapi/drm/drm.h & uapi/drm/msm_drm.h values (#179.1):
        assert_eq!(MSM_PIPE_3D0, 0x10);
        // _IOWR('d', 0x00, 64) = 0xC0406400
        assert_eq!(DRM_IOCTL_VERSION, 0xC040_6400);
        // _IOWR('d', 0x40, 24) = (3<<30) | (24<<16) | (0x64<<8) | 0x40 = 0xC0186440
        assert_eq!(DRM_IOCTL_MSM_GET_PARAM, 0xC018_6440);
        // _IOWR('d', 0x42, 16) = 0xC0106442
        assert_eq!(DRM_IOCTL_MSM_GEM_NEW, 0xC010_6442);
        // _IOWR('d', 0x43, 24) = 0xC0186443
        assert_eq!(DRM_IOCTL_MSM_GEM_INFO, 0xC018_6443);
        // _IOWR('d', 0x46, 72) = 0xC0486446
        assert_eq!(DRM_IOCTL_MSM_GEM_SUBMIT, 0xC048_6446);
        // _IOW('d', 0x47, 32) = 0x40206447
        assert_eq!(DRM_IOCTL_MSM_WAIT_FENCE, 0x4020_6447);
        // _IOWR('d', 0x4A, 12) = 0xC00C644A
        assert_eq!(DRM_IOCTL_MSM_SUBMITQUEUE_NEW, 0xC00C_644A);
        // _IOW('d', 0x4B, 4) = 0x4004644B
        assert_eq!(DRM_IOCTL_MSM_SUBMITQUEUE_CLOSE, 0x4004_644B);
    }

    #[test]
    fn wc_fallback_reports_non_coherent_honestly() {
        let (mode_coh, flags_coh) = coherency_for_bo_flags(MSM_BO_CACHED_COHERENT);
        assert_eq!(mode_coh, CoherencyMode::OwnedCoherent);
        assert_eq!(flags_coh, 0);

        let (mode_wc, flags_wc) = coherency_for_bo_flags(MSM_BO_WC);
        assert_eq!(mode_wc, CoherencyMode::NonCoherent);
        assert_ne!(flags_wc & visibility_flags::REQUIRES_CPU_CLEAN_BEFORE_GPU, 0);
        assert_ne!(flags_wc & visibility_flags::REQUIRES_CPU_INVALIDATE_AFTER_GPU, 0);
    }

    #[test]
    fn msm_chip_support_accepts_a740_a750_and_gates_a830_honestly() {
        use native_metal_schema::{GpuGen, ADRENO750_CHIP_ID, ADRENO830_CHIP_ID};
        let p740 = validate_msm_chip_support(ADRENO740_CHIP_ID).unwrap();
        assert_eq!(p740.gpu_gen, GpuGen::A7xx as u32);
        let p750 = validate_msm_chip_support(ADRENO750_CHIP_ID).unwrap();
        assert_eq!(p750.gpu_gen, GpuGen::A7xx as u32);

        let err_a830 = validate_msm_chip_support(ADRENO830_CHIP_ID).unwrap_err();
        assert!(matches!(
            err_a830,
            LinuxMsmError::UnsupportedChip {
                chip_id: ADRENO830_CHIP_ID,
                ..
            }
        ));
        let err_unknown = validate_msm_chip_support(0x1234_5678).unwrap_err();
        assert!(matches!(
            err_unknown,
            LinuxMsmError::UnsupportedChip {
                chip_id: 0x1234_5678,
                ..
            }
        ));
    }
}
