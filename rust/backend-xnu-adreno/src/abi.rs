// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Exact `#[repr(C)]` Rust bindings for UniXNU `NativeAdrenoABI.h` v2 and `NativeGOPWire.h` v1.
//! Every struct size is checked at compile time against the kernel headers' `static_assert`s.

use core::mem::size_of;

pub const NATIVE_ADRENO_ABI_VERSION: u32 = 2;
pub const NATIVE_ADRENO_ABI_MAX_BUFFERS: usize = 128;
pub const NATIVE_ADRENO_ABI_SCOPED_MAX_BUFFERS: usize = 160;
pub const NATIVE_ADRENO_ABI_MAX_MANIFEST_ACCESSES: usize = 40;
pub const NATIVE_ADRENO_ABI_MAX_MANIFEST_LEGACY_ACCESSES: usize = 60;
/// Method 21 (`NativeAdrenoMethodSubmitManifestFlex`) limits: IBs, accesses, IBs + accesses, record bytes.
pub const NATIVE_ADRENO_ABI_MAX_MANIFEST_FLEX_BUFFERS: usize = 32;
pub const NATIVE_ADRENO_ABI_MAX_MANIFEST_FLEX_ACCESSES: usize = 160;
pub const NATIVE_ADRENO_ABI_MAX_MANIFEST_FLEX_ENTRIES: usize = 168;
pub const NATIVE_ADRENO_ABI_MAX_MANIFEST_FLEX_WIRE_BYTES: usize = 4080;
pub const NATIVE_ADRENO_SUBMIT_SCOPED_IMPORTS: u32 = 0x8000_0000;
pub const NATIVE_ADRENO_SUBMIT_SCOPED_IMPORT_MASK: u32 = 0x0000_FFFF;
pub const NATIVE_ADRENO_ABI_METADATA_BYTES: usize = 64;
pub const NATIVE_ADRENO_NOTE_WORDS: usize = 30;

pub const NATIVE_ADRENO_PLUGIN_OPEN_TYPE: u32 = 0x4147; // 'AG'
pub const NATIVE_ADRENO_HANDOFF_OPEN_TYPE: u32 = 0x4148; // 'AH'
pub const NATIVE_ADRENO_TUNNEL_MAGIC: u32 = 0x4E54_4E4C; // 'NTNL'
pub const NATIVE_ADRENO_HANDOFF_BASE: u32 = 0x7000;
pub const NATIVE_ADRENO_SCANOUT_TYPE: u32 = 0x5343; // 'SC'

pub mod method {
    pub const QUERY: u32 = 1;
    pub const BO_ALLOC: u32 = 2;
    pub const BO_MAP: u32 = 3;
    pub const BO_FREE: u32 = 4;
    pub const SUBMIT: u32 = 5;
    pub const WAIT_FENCE: u32 = 6;
    pub const GET_TIMESTAMP: u32 = 7;
    pub const GET_STATUS: u32 = 8;
    pub const SET_METADATA: u32 = 9;
    pub const GET_METADATA: u32 = 10;
    pub const CREATE_QUEUE: u32 = 11;
    pub const CLOSE_QUEUE: u32 = 12;
    pub const BO_CPU_MAP: u32 = 13;
    pub const BO_CPU_UNMAP: u32 = 14;
    pub const GET_DEVICE_INFO: u32 = 15;
    pub const BO_IMPORT: u32 = 16;
    pub const SET_PRIORITY: u32 = 17;
    pub const NOTE: u32 = 18;
    pub const SUBMIT_MANIFEST: u32 = 19;
    pub const GET_SURFACE_GEN: u32 = 20;
    pub const SUBMIT_MANIFEST_FLEX: u32 = 21;
}

pub mod params_flags {
    pub const HOST_IMPORT: u32 = 1;
    pub const OWNED_COHERENT: u32 = 2;
    pub const MEMORY_PRESSURE: u32 = 4;
    pub const SUBMIT_MANIFEST: u32 = 8;
    pub const SUBMIT_MANIFEST_SEED: u32 = 16;
    pub const STATUS_PAGE: u32 = 32;
    /// Method 21 (`NativeAdrenoAbiSubmitManifestFlexHdr` + packed IBs and accesses) accepted.
    pub const SUBMIT_MANIFEST_FLEX: u32 = 64;
    /// Non-compositor client `VM_WIMG_DEFAULT` RW host imports (including `ExternalIoSurface`) may
    /// request hardware-coherent WB inner-shareable SMMU mappings (`writeback=1, shareability=3`).
    pub const IMPORT_RW_COHERENT: u32 = 128;
    /// `BO_MAP` accepts `reserved = map_flag::REQUIRE_UNCACHED` (`writeback=0, shareability=2`, RW import)
    /// and returns `Ok` iff kernel pmap verified every page is `owner_uncached` (WC/non-cacheable), else
    /// `kIOReturnUnsupported` (`0xe00002c7`) without mapping.
    pub const IMPORT_UNCACHED_PROBE: u32 = 256;
    /// 2-bit DPU UBWC 4.0 direct-scanout mode (0=unset/off, 1=apps, 2=all) advertised via
    /// `NativeAdreno` IOKit `QUERY` so sandboxed iOS clients do not rely on custom `hw.*` sysctls.
    pub const DPU_UBWC_MODE_SHIFT: u32 = 10;
    pub const DPU_UBWC_MODE_MASK: u32 = 3;
}

pub mod manifest_flags {
    pub const HAS_MANIFEST: u32 = 1 << 0;
    pub const COMPLETE: u32 = 1 << 1;
    pub const HAS_CPU_TAGS: u32 = 1 << 2;
    pub const REASON_SHIFT: u32 = 8;
    pub const REASON_MASK: u32 = 0xFF;
    pub const KNOWN_MASK: u32 = HAS_MANIFEST | COMPLETE | HAS_CPU_TAGS | (REASON_MASK << REASON_SHIFT);
    pub const REASON_UNRESOLVED_LEASE: u32 = 1 << 0; // kernel NativeAdrenoVm.cpp s[4] (inc[1] unbound)
    pub const REASON_TOO_MANY_ACCESSES: u32 = 1 << 4; // kernel NativeAdrenoVm.cpp s[8] (trunc, line 1000/1213)
}

pub mod access_flags {
    pub const PAGE_COUNT_MASK: u32 = 0x3FFF_FFFF;
    pub const READ: u32 = 1 << 30;
    pub const WRITE: u32 = 1 << 31;
}

pub mod status_page {
    pub const MEMORY_TYPE: u32 = 0x5354_4154; // 'STAT'
    pub const MAGIC: u32 = 0x4144_5253; // 'ADRS'
    pub const VERSION: u32 = 1;
    pub const FLAG_IRQ_RETIRE: u32 = 1 << 0;
    pub const FLAG_POISONED: u32 = 1 << 1;
    pub const FLAG_PREEMPTION: u32 = 1 << 2;
}

pub mod device_flags {
    pub const CLIENT_IOVA: u32 = 1;
    pub const CACHED_COHERENT: u32 = 2;
}

pub mod map_perm {
    pub const READ: u32 = 1 << 0;
    pub const WRITE: u32 = 1 << 1;
    pub const SHARE_OUTER: u32 = 2;
    pub const SHARE_INNER: u32 = 3;
}

pub mod map_flag {
    /// `NativeAdrenoAbiBoMap::reserved` flag requiring kernel-verified `ownerUncached` (WC/NC) RW import.
    pub const REQUIRE_UNCACHED: u32 = 1;
}

/// The direct form of the v2 ABI served by the onepluspad-2pro-macos `Sm8750Gpu` kext (Adreno 830,
/// `adreno830/NativeAdrenoABI.h` + `AGXDeviceUserClient::externalMethod`): the same open type
/// `0x4147`, but each method is its own IOKit selector `1..=16` taking exactly its wire record, with
/// no `'NTNL'` tunnel header and no `0xC0DE` mailbox. Methods `17..=21` do not exist there (its
/// selector 17 is the compositor's `DisplayHold`), and its `Query` flags are another namespace.
pub mod direct {
    use core::mem::size_of;

    use super::{
        method, NativeAdrenoAbiBoAlloc, NativeAdrenoAbiBoAllocReply, NativeAdrenoAbiBoCpuMap,
        NativeAdrenoAbiBoCpuMapReply, NativeAdrenoAbiBoCpuUnmap, NativeAdrenoAbiBoFree,
        NativeAdrenoAbiBoImport, NativeAdrenoAbiBoMap, NativeAdrenoAbiBoMapReply,
        NativeAdrenoAbiDeviceInfo, NativeAdrenoAbiMetadata, NativeAdrenoAbiParams,
        NativeAdrenoAbiQueue, NativeAdrenoAbiQueueReply, NativeAdrenoAbiStatus,
        NativeAdrenoAbiSubmit, NativeAdrenoAbiSubmitReply, NativeAdrenoAbiTimestamp,
        NativeAdrenoAbiWaitFence,
    };

    /// Highest method the direct table serves.
    pub const MAX_METHOD: u32 = method::BO_IMPORT;

    /// Stand-in "tunnel selector" for the raw IOKit helpers (`call_tunnel_raw`,
    /// `wait_fence_tunnel_raw`, `wait_fence_handle`): call the ABI method itself as the selector.
    /// Real selectors are below 256.
    pub const SELECTOR: u32 = u32::MAX;

    /// `NativeAdrenoAbiParams::flags` as the direct kernel defines them.
    pub mod kernel_params_flags {
        /// `NativeAdrenoParamsHostImport`: `BoImport` pins the caller's pages.
        pub const HOST_IMPORT: u32 = 1;
        /// `NativeAdrenoParamsGpuPrivate`: `BoAlloc` takes `contiguous = 4` (no CPU access).
        /// The same bit is `params_flags::MEMORY_PRESSURE` in the tunnel ABI.
        pub const GPU_PRIVATE: u32 = 4;
    }

    /// Exact `(input, output)` struct sizes of a direct method, or `None` when the kernel has no
    /// such selector. `IOUserClient::externalMethod` refuses any other size with
    /// `kIOReturnBadArgument` before the method runs.
    pub const fn wire_sizes(abi_method: u32) -> Option<(usize, usize)> {
        Some(match abi_method {
            method::QUERY => (0, size_of::<NativeAdrenoAbiParams>()),
            method::BO_ALLOC => (size_of::<NativeAdrenoAbiBoAlloc>(), size_of::<NativeAdrenoAbiBoAllocReply>()),
            method::BO_MAP => (size_of::<NativeAdrenoAbiBoMap>(), size_of::<NativeAdrenoAbiBoMapReply>()),
            method::BO_FREE => (size_of::<NativeAdrenoAbiBoFree>(), 0),
            method::SUBMIT => (size_of::<NativeAdrenoAbiSubmit>(), size_of::<NativeAdrenoAbiSubmitReply>()),
            method::WAIT_FENCE => (size_of::<NativeAdrenoAbiWaitFence>(), 0),
            method::GET_TIMESTAMP => (0, size_of::<NativeAdrenoAbiTimestamp>()),
            method::GET_STATUS => (0, size_of::<NativeAdrenoAbiStatus>()),
            method::SET_METADATA => (size_of::<NativeAdrenoAbiMetadata>(), 0),
            method::GET_METADATA => (size_of::<NativeAdrenoAbiMetadata>(), size_of::<NativeAdrenoAbiMetadata>()),
            method::CREATE_QUEUE => (size_of::<NativeAdrenoAbiQueue>(), size_of::<NativeAdrenoAbiQueueReply>()),
            method::CLOSE_QUEUE => (size_of::<NativeAdrenoAbiQueue>(), 0),
            method::BO_CPU_MAP => (size_of::<NativeAdrenoAbiBoCpuMap>(), size_of::<NativeAdrenoAbiBoCpuMapReply>()),
            method::BO_CPU_UNMAP => (size_of::<NativeAdrenoAbiBoCpuUnmap>(), 0),
            method::GET_DEVICE_INFO => (0, size_of::<NativeAdrenoAbiDeviceInfo>()),
            method::BO_IMPORT => (size_of::<NativeAdrenoAbiBoImport>(), size_of::<NativeAdrenoAbiBoAllocReply>()),
            _ => return None,
        })
    }

    /// Maps the direct kernel's `Query` flags onto `params_flags`. Only host import has a
    /// counterpart; GPU-private allocation is not used here, and none of the tunnel-only features
    /// (owned coherence, memory pressure, manifest submits, the `'STAT'` page, coherent or uncached
    /// import probes) exist on this kernel.
    pub const fn translate_params_flags(kernel_flags: u32) -> u32 {
        if (kernel_flags & kernel_params_flags::HOST_IMPORT) != 0 {
            super::params_flags::HOST_IMPORT
        } else {
            0
        }
    }

    /// Read-only retired-fence page served by the direct `Sm8750Gpu` kext via
    /// `clientMemoryForType(MEMORY_TYPE)` with `kIOMapReadOnly` (`adreno830/NativeAdrenoABI.h`).
    pub mod fence_page {
        pub const MEMORY_TYPE: u32 = 0x464E; // 'FN'
        pub const MAGIC: u32 = 0x464E_4331; // 'FNC1'
        pub const VERSION: u32 = 2;
        pub const FLAG_LOST: u32 = 1 << 0;
        pub const FLAG_POLLING: u32 = 1 << 1;
        pub const FLAG_RECOVERING: u32 = 1 << 2;
    }

    /// Byte offset of `NativeAdrenoAbiParams::flags` in a `Query` reply.
    pub const PARAMS_FLAGS_OFFSET: usize = core::mem::offset_of!(NativeAdrenoAbiParams, flags);
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiFencePage {
    pub magic: u32,
    pub version: u32,
    pub retired: u32,
    pub flags: u32,
    pub epoch: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiParams {
    pub abi_version: u32,
    pub input_bits: u32,
    pub output_bits: u32,
    pub flags: u32,
    pub max_bo_bytes: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiBoAlloc {
    pub bytes: u64,
    pub align_log2: u32,
    pub contiguous: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiBoAllocReply {
    pub handle: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiBoImport {
    pub address: u64,
    pub bytes: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiBoMap {
    pub handle: u64,
    pub iova: u64,
    pub permissions: u32,
    pub writeback: u32,
    pub shareability: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiBoMapReply {
    pub iova: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiBoFree {
    pub handle: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiSubmitBuffer {
    pub handle: u64,
    pub iova: u64,
    pub bytes: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiSubmit {
    pub buffer_count: u32,
    pub reserved: u32,
    pub queue: u64,
    pub wait_fence: u64,
    pub wait_timeout_ns: u64,
    pub buffers: [NativeAdrenoAbiSubmitBuffer; NATIVE_ADRENO_ABI_MAX_BUFFERS],
}

impl Default for NativeAdrenoAbiSubmit {
    fn default() -> Self {
        Self {
            buffer_count: 0,
            reserved: 0,
            queue: 0,
            wait_fence: 0,
            wait_timeout_ns: 0,
            buffers: [NativeAdrenoAbiSubmitBuffer::default(); NATIVE_ADRENO_ABI_MAX_BUFFERS],
        }
    }
}

/// Optional scoped-import submit wire struct (3872 bytes, max 160 entries). Trailing entries
/// `buffers[buffer_count .. buffer_count + import_count]` list only touched host-imported BOs
/// with `iova = 0` and `bytes = 1 (read) | 3 (read+write)` so kernels supporting scoped
/// maintenance skip full-VM sweeps (older kernels return kIOReturnBadArgument and fall back
/// automatically to the legacy 3104-byte NativeAdrenoAbiSubmit).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiSubmitScoped {
    pub buffer_count: u32,
    pub reserved: u32,
    pub queue: u64,
    pub wait_fence: u64,
    pub wait_timeout_ns: u64,
    pub buffers: [NativeAdrenoAbiSubmitBuffer; NATIVE_ADRENO_ABI_SCOPED_MAX_BUFFERS],
}

impl Default for NativeAdrenoAbiSubmitScoped {
    fn default() -> Self {
        Self {
            buffer_count: 0,
            reserved: 0,
            queue: 0,
            wait_fence: 0,
            wait_timeout_ns: 0,
            buffers: [NativeAdrenoAbiSubmitBuffer::default(); NATIVE_ADRENO_ABI_SCOPED_MAX_BUFFERS],
        }
    }
}

const _: () = {
    assert!(size_of::<NativeAdrenoAbiSubmitScoped>() == 3872);
};

/// Legacy M4.7 Method 19 submit manifest access entry (16 bytes, `HasCpuTags == 0`).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiSubmitAccessLegacy {
    pub handle: u64,
    pub offset_pages: u32,
    pub pages_and_flags: u32,
}

/// Upstream `UniXNU/Adreno740` Method 19 submit manifest access entry (24 bytes, `HasCpuTags == 1`).
/// `cpu_tag`: 0 = untracked/always clean; `bit63=1 | ((cpu_gen & 0x7fff_ffff) << 32) | iosurface_seed`.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiSubmitAccess {
    pub handle: u64,
    pub offset_pages: u32,
    pub pages_and_flags: u32,
    pub cpu_tag: u64,
}

/// Upstream `UniXNU/Adreno740` Method 19 (`NativeAdrenoMethodSubmitManifest`) 4,080-byte request.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiSubmitManifest {
    pub base: NativeAdrenoAbiSubmit,
    pub manifest_flags: u32,
    pub access_count: u32,
    pub manifest_seq: u64,
    pub accesses: [NativeAdrenoAbiSubmitAccess; NATIVE_ADRENO_ABI_MAX_MANIFEST_ACCESSES],
}

impl Default for NativeAdrenoAbiSubmitManifest {
    fn default() -> Self {
        Self {
            base: NativeAdrenoAbiSubmit::default(),
            manifest_flags: 0,
            access_count: 0,
            manifest_seq: 0,
            accesses: [NativeAdrenoAbiSubmitAccess::default(); NATIVE_ADRENO_ABI_MAX_MANIFEST_ACCESSES],
        }
    }
}

/// Upstream `UniXNU/Adreno740` Method 21 (`NativeAdrenoMethodSubmitManifestFlex`) header: followed by
/// `buffer_count` (`1..=32`) `NativeAdrenoAbiSubmitBuffer` and `access_count` (`0..=160`, at most 168
/// entries in all) `NativeAdrenoAbiSubmitAccess`; the record is exactly `48 + 24 * entries` bytes.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiSubmitManifestFlexHdr {
    pub buffer_count: u32,
    pub access_count: u32,
    pub manifest_flags: u32,
    pub reserved: u32,
    pub queue: u64,
    pub wait_fence: u64,
    pub wait_timeout_ns: u64,
    pub manifest_seq: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiSurfaceGenQuery {
    pub handle: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiSurfaceGenReply {
    pub surface_gen: u64,
}

/// M4.9 R2-1: 64-byte seqlock cache-line record at offset 0 of the RO `STAT` shared status page.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoSharedStatus {
    pub magic: u32,
    pub version: u32,
    pub seq: u32,
    pub flags: u32,
    pub submitted: u32,
    pub global_retired: u32,
    pub ring_retired: [u32; 2],
    pub fault_epoch: u32,
    pub suspends: u32,
    pub recovery_epoch: u32,
    pub reserved: [u32; 5],
}

const _: () = {
    assert!(size_of::<NativeAdrenoAbiSubmitAccessLegacy>() == 16);
    assert!(size_of::<NativeAdrenoAbiSubmitAccess>() == 24);
    assert!(
        size_of::<NativeAdrenoAbiSubmitAccessLegacy>() * NATIVE_ADRENO_ABI_MAX_MANIFEST_LEGACY_ACCESSES
            == size_of::<NativeAdrenoAbiSubmitAccess>() * NATIVE_ADRENO_ABI_MAX_MANIFEST_ACCESSES
    );
    assert!(size_of::<NativeAdrenoAbiSubmitManifest>() == 4080);
    assert!(size_of::<NativeAdrenoAbiSubmitManifestFlexHdr>() == 48);
    assert!(
        size_of::<NativeAdrenoAbiSubmitManifestFlexHdr>()
            + size_of::<NativeAdrenoAbiSubmitAccess>() * NATIVE_ADRENO_ABI_MAX_MANIFEST_FLEX_ENTRIES
            == NATIVE_ADRENO_ABI_MAX_MANIFEST_FLEX_WIRE_BYTES
    );
    assert!(size_of::<NativeAdrenoAbiSubmitBuffer>() == size_of::<NativeAdrenoAbiSubmitAccess>());
    assert!(size_of::<NativeAdrenoAbiSurfaceGenQuery>() == 8);
    assert!(size_of::<NativeAdrenoAbiSurfaceGenReply>() == 8);
    assert!(size_of::<NativeAdrenoSharedStatus>() == 64);
};

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiMetadata {
    pub handle: u64,
    pub bytes: u32,
    pub reserved: u32,
    pub text: [u8; NATIVE_ADRENO_ABI_METADATA_BYTES],
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiSubmitReply {
    pub fence: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiWaitFence {
    pub fence: u64,
    pub timeout_ns: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiTimestamp {
    pub ticks: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiBoCpuMap {
    pub handle: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiBoCpuMapReply {
    pub token: u32,
    pub reserved: u32,
    pub bytes: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiBoCpuUnmap {
    pub handle: u64,
    pub token: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiPriority {
    pub foreground: u32,
    pub background: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiNote {
    pub kind: u32,
    pub count: u32,
    pub words: [u32; NATIVE_ADRENO_NOTE_WORDS],
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiQueue {
    pub queue: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiQueueReply {
    pub queue: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiStatus {
    pub faults: u64,
    pub suspends: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiDeviceInfo {
    pub chip_id: u32,
    pub gmem_bytes: u32,
    pub gmem_base: u64,
    pub uche_trap_base: u64,
    pub va_start: u64,
    pub va_size: u64,
    pub highest_bank_bit: u32,
    pub ubwc_swizzle: u32,
    pub macrotile_mode: u32,
    pub ubwc_version: u32,
    pub flags: u32,
    pub reserved: u32,
}

// ---- NativeGOPWire.h v1 ----
pub const NGP_VERSION: u32 = 1;
pub const NGP_BGRX8888: u32 = 1;
pub const NGP_RGBA16F_LINEAR: u32 = 2;
pub const NGP_RGBA16F_ENCODED: u32 = 3;

pub const NGP_METHOD_MODE: u32 = 0;
pub const NGP_METHOD_PRESENT: u32 = 1;
pub const NGP_METHOD_WAIT_SWAP: u32 = 2;
pub const NGP_METHOD_COMPLETE_SWAP: u32 = 3;
pub const NGP_MEMORY_SCANOUT_RW: u32 = 1;

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NgpMode {
    pub version: u32,
    pub format: u32,
    pub width: u64,
    pub height: u64,
    pub stride: u64,
    pub bytes: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NgpPresent {
    pub address: u64,
    pub bytes: u64,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub format: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NgpTransfer {
    pub sequence: u64,
    pub bytes: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NgpWait {
    pub timeout_ms: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NgpSwap {
    pub sequence: u64,
    pub address: u64,
    pub bytes: u64,
    pub stride: u64,
    pub width: u32,
    pub height: u32,
    pub format: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NgpComplete {
    pub sequence: u64,
    pub status: u32,
    pub reserved: u32,
}

// Compile-time size proofs matching NativeAdrenoABI.h:166-181 and NativeGOPWire.h:18-19!
const _: () = {
    assert!(size_of::<NativeAdrenoAbiDeviceInfo>() == 64);
    assert!(size_of::<NativeAdrenoAbiFencePage>() == 24);
    assert!(size_of::<NativeAdrenoAbiParams>() == 24);
    assert!(size_of::<NativeAdrenoAbiBoAlloc>() == 16);
    assert!(size_of::<NativeAdrenoAbiBoAllocReply>() == 8);
    assert!(size_of::<NativeAdrenoAbiBoMap>() == 32);
    assert!(size_of::<NativeAdrenoAbiBoMapReply>() == 8);
    assert!(size_of::<NativeAdrenoAbiBoFree>() == 8);
    assert!(size_of::<NativeAdrenoAbiBoImport>() == 16);
    assert!(size_of::<NativeAdrenoAbiSubmitBuffer>() == 24);
    assert!(size_of::<NativeAdrenoAbiSubmit>() == 32 + 24 * NATIVE_ADRENO_ABI_MAX_BUFFERS);
    assert!(size_of::<NativeAdrenoAbiBoCpuMap>() == 8);
    assert!(size_of::<NativeAdrenoAbiBoCpuMapReply>() == 16);
    assert!(size_of::<NativeAdrenoAbiBoCpuUnmap>() == 16);
    assert!(size_of::<NativeAdrenoAbiQueue>() == 8);
    assert!(size_of::<NativeAdrenoAbiQueueReply>() == 8);
    assert!(size_of::<NativeAdrenoAbiMetadata>() == 80);
    assert!(size_of::<NativeAdrenoAbiWaitFence>() == 16);
    assert!(size_of::<NativeAdrenoAbiTimestamp>() == 8);
    assert!(size_of::<NativeAdrenoAbiStatus>() == 16);
    assert!(size_of::<NativeAdrenoAbiPriority>() == 8);
    assert!(size_of::<NativeAdrenoAbiNote>() == 128);
    assert!(size_of::<NgpWait>() == 8);
    assert!(size_of::<NgpSwap>() == 48);
    assert!(size_of::<NgpComplete>() == 16);
    assert!(size_of::<NgpMode>() == 40);
    assert!(size_of::<NgpPresent>() == 32);
    assert!(size_of::<NgpTransfer>() == 16);
};

/// Marker trait for verified zero-padding `#[repr(C)]` NativeAdrenoABI wire types (`C2-P2`).
///
/// # Safety
/// Implementors MUST be `#[repr(C)]` POD structs with zero uninitialized padding bytes and all
/// bit patterns valid.
pub unsafe trait AbiWirePod: Copy {}

unsafe impl AbiWirePod for NativeAdrenoAbiParams {}
unsafe impl AbiWirePod for NativeAdrenoAbiDeviceInfo {}
unsafe impl AbiWirePod for NativeAdrenoAbiQueue {}
unsafe impl AbiWirePod for NativeAdrenoAbiQueueReply {}
unsafe impl AbiWirePod for NativeAdrenoAbiBoAlloc {}
unsafe impl AbiWirePod for NativeAdrenoAbiBoAllocReply {}
unsafe impl AbiWirePod for NativeAdrenoAbiBoImport {}
unsafe impl AbiWirePod for NativeAdrenoAbiBoMap {}
unsafe impl AbiWirePod for NativeAdrenoAbiBoMapReply {}
unsafe impl AbiWirePod for NativeAdrenoAbiBoCpuMap {}
unsafe impl AbiWirePod for NativeAdrenoAbiBoCpuMapReply {}
unsafe impl AbiWirePod for NativeAdrenoAbiBoCpuUnmap {}
unsafe impl AbiWirePod for NativeAdrenoAbiBoFree {}
unsafe impl AbiWirePod for NativeAdrenoAbiSubmitBuffer {}
unsafe impl AbiWirePod for NativeAdrenoAbiSubmit {}
unsafe impl AbiWirePod for NativeAdrenoAbiSubmitScoped {}
unsafe impl AbiWirePod for NativeAdrenoAbiSubmitAccessLegacy {}
unsafe impl AbiWirePod for NativeAdrenoAbiSubmitAccess {}
unsafe impl AbiWirePod for NativeAdrenoAbiSubmitManifest {}
unsafe impl AbiWirePod for NativeAdrenoAbiSubmitManifestFlexHdr {}
unsafe impl AbiWirePod for NativeAdrenoAbiSurfaceGenQuery {}
unsafe impl AbiWirePod for NativeAdrenoAbiSurfaceGenReply {}
unsafe impl AbiWirePod for NativeAdrenoSharedStatus {}
unsafe impl AbiWirePod for NativeAdrenoAbiFencePage {}
unsafe impl AbiWirePod for NativeAdrenoAbiSubmitReply {}
unsafe impl AbiWirePod for NativeAdrenoAbiWaitFence {}
unsafe impl AbiWirePod for NativeAdrenoAbiMetadata {}
unsafe impl AbiWirePod for NativeAdrenoAbiTimestamp {}
unsafe impl AbiWirePod for NativeAdrenoAbiStatus {}
unsafe impl AbiWirePod for NativeAdrenoAbiPriority {}
unsafe impl AbiWirePod for NativeAdrenoAbiNote {}
unsafe impl AbiWirePod for NgpWait {}
unsafe impl AbiWirePod for NgpSwap {}
unsafe impl AbiWirePod for NgpComplete {}
unsafe impl AbiWirePod for NgpMode {}
unsafe impl AbiWirePod for NgpPresent {}
unsafe impl AbiWirePod for NgpTransfer {}

#[inline]
pub fn as_bytes<T: AbiWirePod>(val: &T) -> &[u8] {
    unsafe { core::slice::from_raw_parts((val as *const T).cast::<u8>(), size_of::<T>()) }
}

#[inline]
pub fn as_bytes_mut<T: AbiWirePod>(val: &mut T) -> &mut [u8] {
    unsafe { core::slice::from_raw_parts_mut((val as *mut T).cast::<u8>(), size_of::<T>()) }
}
