// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Exact Linux `uapi/drm/drm.h` & `uapi/drm/msm_drm.h` ioctl ABI definitions.
//! Verified against `/usr/include/drm/msm_drm.h` (identical layout on x86_64 and aarch64).

use core::mem::size_of;

pub const DRM_IOCTL_BASE: u32 = b'd' as u32;
pub const DRM_COMMAND_BASE: u32 = 0x40;

const IOC_WRITE: u32 = 1;
const IOC_READ: u32 = 2;

const fn ioc(dir: u32, ty: u32, nr: u32, size: usize) -> u64 {
    (((dir & 0x3) << 30) | (((size as u32) & 0x3FFF) << 16) | ((ty & 0xFF) << 8) | (nr & 0xFF))
        as u64
}

const fn drm_iow<T>(nr: u32) -> u64 {
    ioc(IOC_WRITE, DRM_IOCTL_BASE, nr, size_of::<T>())
}

const fn drm_iowr<T>(nr: u32) -> u64 {
    ioc(IOC_READ | IOC_WRITE, DRM_IOCTL_BASE, nr, size_of::<T>())
}

/// Linux `uapi/drm/msm_drm.h`: `#define MSM_PIPE_3D0 0x10` (#179.1).
pub const MSM_PIPE_3D0: u32 = 0x10;

pub const MSM_PARAM_GPU_ID: u32 = 0x01;
pub const MSM_PARAM_GMEM_SIZE: u32 = 0x02;
pub const MSM_PARAM_CHIP_ID: u32 = 0x03;
pub const MSM_PARAM_MAX_FREQ: u32 = 0x04;
pub const MSM_PARAM_TIMESTAMP: u32 = 0x05;
pub const MSM_PARAM_GMEM_BASE: u32 = 0x06;
pub const MSM_PARAM_PRIORITIES: u32 = 0x07;
pub const MSM_PARAM_FAULTS: u32 = 0x09;
pub const MSM_PARAM_SUSPENDS: u32 = 0x0A;
pub const MSM_PARAM_VA_START: u32 = 0x0E;
pub const MSM_PARAM_VA_SIZE: u32 = 0x0F;
pub const MSM_PARAM_HIGHEST_BANK_BIT: u32 = 0x10;
pub const MSM_PARAM_UBWC_SWIZZLE: u32 = 0x12;
pub const MSM_PARAM_MACROTILE_MODE: u32 = 0x13;
pub const MSM_PARAM_UCHE_TRAP_BASE: u32 = 0x14;

pub const MSM_BO_SCANOUT: u32 = 0x0000_0001;
pub const MSM_BO_GPU_READONLY: u32 = 0x0000_0002;
pub const MSM_BO_NO_SHARE: u32 = 0x0000_0004;
pub const MSM_BO_CACHED: u32 = 0x0001_0000;
pub const MSM_BO_WC: u32 = 0x0002_0000;
pub const MSM_BO_CACHED_COHERENT: u32 = 0x0008_0000;

pub const MSM_INFO_GET_OFFSET: u32 = 0x00;
pub const MSM_INFO_GET_IOVA: u32 = 0x01;
pub const MSM_INFO_SET_IOVA: u32 = 0x04;
pub const MSM_INFO_GET_FLAGS: u32 = 0x05;

pub const MSM_PREP_READ: u32 = 0x01;
pub const MSM_PREP_WRITE: u32 = 0x02;
pub const MSM_PREP_NOSYNC: u32 = 0x04;
pub const MSM_PREP_BOOST: u32 = 0x08;

pub const MSM_SUBMIT_CMD_BUF: u32 = 0x0001;
pub const MSM_SUBMIT_CMD_IB_TARGET_BUF: u32 = 0x0002;

pub const MSM_SUBMIT_BO_READ: u32 = 0x0001;
pub const MSM_SUBMIT_BO_WRITE: u32 = 0x0002;
pub const MSM_SUBMIT_BO_DUMP: u32 = 0x0004;
pub const MSM_SUBMIT_BO_NO_IMPLICIT: u32 = 0x0008;

pub const MSM_SUBMIT_NO_IMPLICIT: u32 = 0x8000_0000;

pub const MSM_SUBMITQUEUE_ALLOW_PREEMPT: u32 = 0x0000_0001;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DrmVersion {
    pub version_major: i32,
    pub version_minor: i32,
    pub version_patchlevel: i32,
    pub name_len: usize,
    pub name: *mut u8,
    pub date_len: usize,
    pub date: *mut u8,
    pub desc_len: usize,
    pub desc: *mut u8,
}

impl Default for DrmVersion {
    fn default() -> Self {
        Self {
            version_major: 0,
            version_minor: 0,
            version_patchlevel: 0,
            name_len: 0,
            name: core::ptr::null_mut(),
            date_len: 0,
            date: core::ptr::null_mut(),
            desc_len: 0,
            desc: core::ptr::null_mut(),
        }
    }
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct DrmGemClose {
    pub handle: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct DrmMsmTimespec {
    pub tv_sec: i64,
    pub tv_nsec: i64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct DrmMsmParam {
    pub pipe: u32,
    pub param: u32,
    pub value: u64,
    pub len: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct DrmMsmGemNew {
    pub size: u64,
    pub flags: u32,
    pub handle: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct DrmMsmGemInfo {
    pub handle: u32,
    pub info: u32,
    pub value: u64,
    pub len: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct DrmMsmGemCpuPrep {
    pub handle: u32,
    pub op: u32,
    pub timeout: DrmMsmTimespec,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct DrmMsmGemCpuFini {
    pub handle: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct DrmMsmGemSubmitCmd {
    pub cmd_type: u32,
    pub submit_idx: u32,
    pub submit_offset: u32,
    pub size: u32,
    pub pad: u32,
    pub nr_relocs: u32,
    pub relocs_or_iova: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct DrmMsmGemSubmitBo {
    pub flags: u32,
    pub handle: u32,
    pub presumed: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct DrmMsmGemSubmit {
    pub flags: u32,
    pub fence: u32,
    pub nr_bos: u32,
    pub nr_cmds: u32,
    pub bos: u64,
    pub cmds: u64,
    pub fence_fd: i32,
    pub queueid: u32,
    pub in_syncobjs: u64,
    pub out_syncobjs: u64,
    pub nr_in_syncobjs: u32,
    pub nr_out_syncobjs: u32,
    pub syncobj_stride: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct DrmMsmWaitFence {
    pub fence: u32,
    pub flags: u32,
    pub timeout: DrmMsmTimespec,
    pub queueid: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct DrmMsmSubmitqueue {
    pub flags: u32,
    pub prio: u32,
    pub id: u32,
}

pub const DRM_IOCTL_VERSION: u64 = drm_iowr::<DrmVersion>(0x00);
pub const DRM_IOCTL_GEM_CLOSE: u64 = drm_iow::<DrmGemClose>(0x09);
pub const DRM_IOCTL_MSM_GET_PARAM: u64 = drm_iowr::<DrmMsmParam>(DRM_COMMAND_BASE + 0x00);
pub const DRM_IOCTL_MSM_GEM_NEW: u64 = drm_iowr::<DrmMsmGemNew>(DRM_COMMAND_BASE + 0x02);
pub const DRM_IOCTL_MSM_GEM_INFO: u64 = drm_iowr::<DrmMsmGemInfo>(DRM_COMMAND_BASE + 0x03);
pub const DRM_IOCTL_MSM_GEM_CPU_PREP: u64 = drm_iow::<DrmMsmGemCpuPrep>(DRM_COMMAND_BASE + 0x04);
pub const DRM_IOCTL_MSM_GEM_CPU_FINI: u64 = drm_iow::<DrmMsmGemCpuFini>(DRM_COMMAND_BASE + 0x05);
pub const DRM_IOCTL_MSM_GEM_SUBMIT: u64 = drm_iowr::<DrmMsmGemSubmit>(DRM_COMMAND_BASE + 0x06);
pub const DRM_IOCTL_MSM_WAIT_FENCE: u64 = drm_iow::<DrmMsmWaitFence>(DRM_COMMAND_BASE + 0x07);
pub const DRM_IOCTL_MSM_SUBMITQUEUE_NEW: u64 =
    drm_iowr::<DrmMsmSubmitqueue>(DRM_COMMAND_BASE + 0x0A);
pub const DRM_IOCTL_MSM_SUBMITQUEUE_CLOSE: u64 = drm_iow::<u32>(DRM_COMMAND_BASE + 0x0B);

const _: () = {
    assert!(MSM_PIPE_3D0 == 0x10);
    assert!(size_of::<DrmVersion>() == 64);
    assert!(size_of::<DrmGemClose>() == 8);
    assert!(size_of::<DrmMsmTimespec>() == 16);
    assert!(size_of::<DrmMsmParam>() == 24);
    assert!(size_of::<DrmMsmGemNew>() == 16);
    assert!(size_of::<DrmMsmGemInfo>() == 24);
    assert!(size_of::<DrmMsmGemCpuPrep>() == 24);
    assert!(size_of::<DrmMsmGemCpuFini>() == 4);
    assert!(size_of::<DrmMsmGemSubmitCmd>() == 32);
    assert!(size_of::<DrmMsmGemSubmitBo>() == 16);
    assert!(size_of::<DrmMsmGemSubmit>() == 72);
    assert!(size_of::<DrmMsmWaitFence>() == 32);
    assert!(size_of::<DrmMsmSubmitqueue>() == 12);
};

#[cfg(target_os = "linux")]
pub mod raw {
    use core::ffi::{c_int, c_ulong, c_void};
    use std::io;

    pub const PROT_READ: c_int = 0x1;
    pub const PROT_WRITE: c_int = 0x2;
    pub const MAP_SHARED: c_int = 0x01;
    pub const MAP_FAILED: *mut c_void = !0usize as *mut c_void;
    pub const CLOCK_MONOTONIC: c_int = 1;

    #[repr(C)]
    #[derive(Debug, Default, Clone, Copy)]
    pub struct Timespec {
        pub tv_sec: i64,
        pub tv_nsec: i64,
    }

    unsafe extern "C" {
        fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
        fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, length: usize) -> c_int;
        fn clock_gettime(clk_id: c_int, tp: *mut Timespec) -> c_int;
    }

    pub unsafe fn ioctl_ptr<T>(fd: c_int, req: u64, arg: *mut T) -> io::Result<()> {
        let rc = unsafe { ioctl(fd, req as c_ulong, arg) };
        if rc < 0 {
            Err(io::Error::last_os_error())
        } else {
            Ok(())
        }
    }

    pub unsafe fn mmap_bo(fd: c_int, len: usize, offset: u64) -> io::Result<*mut u8> {
        let ptr = unsafe {
            mmap(
                core::ptr::null_mut(),
                len,
                PROT_READ | PROT_WRITE,
                MAP_SHARED,
                fd,
                offset as i64,
            )
        };
        if ptr == MAP_FAILED || ptr.is_null() {
            Err(io::Error::last_os_error())
        } else {
            Ok(ptr.cast::<u8>())
        }
    }

    pub unsafe fn munmap_bo(ptr: *mut u8, len: usize) -> io::Result<()> {
        let rc = unsafe { munmap(ptr.cast::<c_void>(), len) };
        if rc < 0 {
            Err(io::Error::last_os_error())
        } else {
            Ok(())
        }
    }

    pub fn monotonic_deadline(timeout_ns: u64) -> super::DrmMsmTimespec {
        let mut ts = Timespec::default();
        unsafe {
            let _ = clock_gettime(CLOCK_MONOTONIC, &mut ts);
        }
        let add_sec = (timeout_ns / 1_000_000_000) as i64;
        let add_nsec = (timeout_ns % 1_000_000_000) as i64;
        let mut sec = ts.tv_sec.saturating_add(add_sec);
        let mut nsec = ts.tv_nsec + add_nsec;
        if nsec >= 1_000_000_000 {
            sec = sec.saturating_add(1);
            nsec -= 1_000_000_000;
        }
        super::DrmMsmTimespec {
            tv_sec: sec,
            tv_nsec: nsec,
        }
    }
}
