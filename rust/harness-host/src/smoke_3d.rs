// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Live Adreno 740 (`0x43050a01`) 3D Sysmem + GMEM + Multi-Draw silicon smoke suite
//! (`nm-harness --rpc-smoke-3d <host:port>`).
//!
//! All 5 shaders below were compiled from Metal source (`xcrun metal`) through
//! `NativeMetal/cpp/air-to-nir` + Mesa `85fda3b36405` `ir3` and disassembled with
//! `ir3-disasm -c 43050a01`. No hand-assembled machine code, no `m2v`, no Turnip runtime.
//! A runner on an Adreno 8xx gets the gen8 variants under `assets/a830/` instead (see
//! [`gen8_shaders`]).

use std::ffi::CString;
use std::time::Duration;

use metal_plan::{
    CacheOwnershipTracker, CommandPlan, MemoryLimits, RenderPassAttachment, RenderPassDescriptor,
    RenderPipelineState, ResourceRegistry, ScissorRect, ViewportRect,
};
use native_metal_schema::{
    batch_flags, visibility_flags, BackendKind, BlendFactor, BlendOp, CoherencyMode, CullMode,
    ImageLayout, LoadAction, NmFenceDependency, NmGpuAddress, NmIbSegmentDesc, NmRelocEntry,
    NmResourceDescriptor, NmResourceToken, NmVisibilityContract, PixelFormat, PrimitiveType,
    RenderMode, StoreAction, TestResultClass, ADRENO740_CHIP_ID,
};

use crate::report::json_escape;
use crate::rpc_client::{NmrpClient, RpcClientError};
use crate::sha256::sha256_hex;

/// Shader offsets inside the single 4 KiB 128B-aligned shader BO.
pub(crate) const OFF_VS_TRI: u64 = 0x000;
const OFF_VS_BOX_TRI: u64 = 0x100;
pub(crate) const OFF_FS_RED: u64 = 0x200;
pub(crate) const OFF_FS_GREEN: u64 = 0x300;
pub(crate) const OFF_FS_YELLOW: u64 = 0x400;
pub(crate) const SHADER_BO_BYTES: u64 = 4096;

/// `smoke_vs_tri`: fullscreen triangle from `[[vertex_id]]`:
///   vid=0: (-1,-1), vid=1: (3,-1), vid=2: (-1,3), z=0, w=1.
/// Reflection: instrlen=1, constlen=8, full_fp=2, half_fp=0, vtx_id=r0.x (0x0), pos=r0.w (0x3).
/// Linkage: stride_in_vpc=4, pos_loc=0, vs_out_reg[0]=0x00000f03, vs_vpc_dst[0]=0.
/// Immediates @ c1.x: [3.0f (0x40400000), -1.0f (0xbf800000), 0, 0].
const SMOKE_VS_TRI_IR3: [u8; 128] = [
    0x00, 0x00, 0x00, 0x20, 0x02, 0x40, 0xb5, 0x42, 0x00, 0x00, 0x01, 0x20, 0x03, 0x40, 0xb4, 0x42,
    0x01, 0x20, 0x00, 0x04, 0x00, 0x00, 0x93, 0x42, 0x00, 0x00, 0x00, 0x00, 0x05, 0xc0, 0x4c, 0x20,
    0x03, 0x04, 0x02, 0x04, 0x02, 0x40, 0x80, 0x43, 0x00, 0x00, 0x80, 0x3f, 0x06, 0xc0, 0x4c, 0x20,
    0x05, 0x10, 0x04, 0x10, 0x04, 0x00, 0x80, 0x64, 0x04, 0x10, 0x05, 0x10, 0x03, 0x00, 0x81, 0x64,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];
pub(crate) const SMOKE_VS_TRI_IMM: [u32; 4] = [0x4040_0000, 0xbf80_0000, 0, 0];

/// `smoke_vs_box_tri`: lower-left right triangle inside NDC [-0.5..0.5]:
///   vid=0: (-0.5, +0.5) -> screen (W/4, H/4)
///   vid=1: (-0.5, -0.5) -> screen (W/4, 3H/4)
///   vid=2: (+0.5, -0.5) -> screen (3W/4, 3H/4)
/// Reflection: instrlen=1, constlen=8, full_fp=2, half_fp=0, vtx_id=r0.x (0x0), pos=r0.z (0x2).
/// Linkage: stride_in_vpc=4, pos_loc=0, vs_out_reg[0]=0x00000f02, vs_vpc_dst[0]=0.
/// Immediates @ c1.x: [-0.5f (0xbf000000), +0.5f (0x3f000000), 0, 0].
const SMOKE_VS_BOX_TRI_IR3: [u8; 128] = [
    0x01, 0x20, 0x00, 0x00, 0x01, 0x00, 0x93, 0x42, 0x00, 0x00, 0x00, 0x00, 0x04, 0xc0, 0x4c, 0x20,
    0x00, 0x00, 0x80, 0x3f, 0x05, 0xc0, 0x4c, 0x20, 0x04, 0x10, 0x05, 0x10, 0x03, 0x00, 0x80, 0x64,
    0x04, 0x10, 0x05, 0x10, 0x02, 0x80, 0x80, 0x64, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];
const SMOKE_VS_BOX_TRI_IMM: [u32; 4] = [0xbf00_0000, 0x3f00_0000, 0, 0];

/// `smoke_fs_red`: RGBA(1.0, 0.0, 0.0, 1.0) -> BGRA8 memory [0, 0, 255, 255].
const SMOKE_FS_RED_IR3: [u8; 128] = [
    0x00, 0x00, 0x80, 0x3f, 0x00, 0xc0, 0x4c, 0x20, 0x00, 0x00, 0x00, 0x00, 0x01, 0xc0, 0x4c, 0x20,
    0x00, 0x00, 0x00, 0x00, 0x02, 0xc0, 0x4c, 0x20, 0x00, 0x00, 0x80, 0x3f, 0x03, 0xc0, 0x4c, 0x20,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];

/// `smoke_fs_green`: RGBA(0.0, 1.0, 0.0, 1.0) -> BGRA8 memory [0, 255, 0, 255].
const SMOKE_FS_GREEN_IR3: [u8; 128] = [
    0x00, 0x00, 0x00, 0x00, 0x00, 0xc0, 0x4c, 0x20, 0x00, 0x00, 0x80, 0x3f, 0x01, 0xc0, 0x4c, 0x20,
    0x00, 0x00, 0x00, 0x00, 0x02, 0xc0, 0x4c, 0x20, 0x00, 0x00, 0x80, 0x3f, 0x03, 0xc0, 0x4c, 0x20,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];

/// `smoke_fs_yellow`: RGBA(1.0, 1.0, 0.0, 1.0) -> BGRA8 memory [0, 255, 255, 255].
const SMOKE_FS_YELLOW_IR3: [u8; 128] = [
    0x00, 0x00, 0x80, 0x3f, 0x00, 0xc0, 0x4c, 0x20, 0x00, 0x00, 0x80, 0x3f, 0x01, 0xc0, 0x4c, 0x20,
    0x00, 0x00, 0x00, 0x00, 0x02, 0xc0, 0x4c, 0x20, 0x00, 0x00, 0x80, 0x3f, 0x03, 0xc0, 0x4c, 0x20,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];

#[repr(C)]
struct NmPm4EmitConfig {
    max_dwords_per_ib: u32,
    max_bo_refs_per_ib: u32,
    max_relocs_per_ib: u32,
    max_segments: u32,
    chip_id: u32,
    flags: u32,
    lrz_scratch_va: u64,
    lrz_scratch_bytes: u32,
    reserved_lrz: u32,
    lrz_tracker: *mut std::ffi::c_void,
    vsc_bo_va: u64,
    vsc_bo_bytes: u32,
    reserved_vsc: u32,
}
// Must match the C `NmPm4EmitConfig` byte for byte: the emitter reads the VSC fields, so a
// shorter Rust struct hands it stack garbage as a HW-VSC buffer.
const _: [(); 64] = [(); std::mem::size_of::<NmPm4EmitConfig>()];

#[repr(C)]
struct NmPm4Ib2Patch {
    segment_index: u32,
    ib1_word_offset: u32,
    ib2_word_offset: u32,
    ib2_word_count: u32,
}

#[repr(C)]
struct NmPm4SegmentedResult {
    words: *mut u32,
    word_count: u32,
    _pad0: u32,
    segments: *mut NmIbSegmentDesc,
    segment_count: u32,
    _pad1: u32,
    bo_refs: *mut NmResourceToken,
    bo_ref_count: u32,
    _pad2: u32,
    relocs: *mut NmRelocEntry,
    reloc_count: u32,
    _pad3: u32,
    fences: *mut NmFenceDependency,
    fence_count: u32,
    _pad4: u32,
    ib2_words: *mut u32,
    ib2_word_count: u32,
    _pad5: u32,
    ib2_patches: *mut NmPm4Ib2Patch,
    ib2_patch_count: u32,
    _pad6: u32,
}

unsafe extern "C" {
    fn nm_pm4_a740_emit_batch(
        batch_bytes: *const u8,
        batch_len: usize,
        expected_as_generation: u64,
        config: *const NmPm4EmitConfig,
        out_result: *mut NmPm4SegmentedResult,
    ) -> i32;
    fn nm_pm4_a740_emit_batch_inprocess_borrowed(
        batch_bytes: *const u8,
        batch_len: usize,
        expected_as_generation: u64,
        config: *const NmPm4EmitConfig,
        out_result: *mut NmPm4SegmentedResult,
    ) -> i32;
    fn nm_pm4_a740_release_borrowed();
    fn nm_pm4_a740_result_free(result: *mut NmPm4SegmentedResult);
    fn nm_pm4_a740_write_rd_for_chip(
        result: *const NmPm4SegmentedResult,
        base_ib_va: u64,
        out_path: *const std::ffi::c_char,
        chip_id: u32,
    ) -> i32;
    fn nm_pm4_a740_supports_chip(chip_id: u32) -> u32;
}

/// The chip a runner reports, as the emitter takes it (a runner that reports none gets A740).
pub fn emit_chip(reported_chip_id: u32) -> u32 {
    if reported_chip_id == 0 { ADRENO740_CHIP_ID } else { reported_chip_id }
}

/// `None` when the pm4 emitter linked into this harness drives `chip_id` (Adreno 740/750, and
/// Adreno 830 when built with `NM_PM4_ENABLE_A8XX=1`); otherwise the `hello_chip_id` outcome.
pub fn hello_chip_unsupported(chip_id: u32) -> Option<Smoke3dCaseOutcome> {
    if unsafe { nm_pm4_a740_supports_chip(chip_id) } != 0 {
        return None;
    }
    Some(Smoke3dCaseOutcome {
        name: "hello_chip_id".into(),
        class: TestResultClass::Unsupported,
        ib_segments: 0,
        ib_words: 0,
        elapsed_us: 0,
        fb_sha256: String::new(),
        detail: format!(
            "chip_id 0x{chip_id:08x} is not driven by this nm-harness build \
             (Adreno 830 needs NM_PM4_ENABLE_A8XX=1 when building it)"
        ),
    })
}

#[derive(Debug, Clone)]
pub struct EmittedSmokeIbs {
    pub segments: Vec<Vec<u32>>,
    pub total_words: usize,
}

/// Where a live RPC case writes its emitted IBs: `$NM_HARNESS_RD_DIR/<case>.rd` when that variable
/// names a directory, so a device result can be decoded with cffdump afterwards. Cases that read
/// back a BGRA8 render target also write it there as `<case>.bgra` (raw rows, no header).
pub fn live_rd_path(case: &str) -> Option<std::path::PathBuf> {
    let dir = std::env::var_os("NM_HARNESS_RD_DIR")?;
    let dir = std::path::PathBuf::from(dir);
    dir.is_dir().then(|| dir.join(format!("{case}.rd")))
}

/// Per-IB caps handed to the emitter. [`EmitLimits::SMOKE`] keeps the smoke cases small;
/// [`EmitLimits::DESKTOP`] matches the macOS runtime (`native-metal-v2-ffi` `DESKTOP_MAX_*`), so a
/// long render pass stays in one IB instead of failing with `UNSPLITTABLE_PASS`.
#[derive(Clone, Copy, Debug)]
pub struct EmitLimits {
    pub max_dwords_per_ib: u32,
    pub max_bo_refs_per_ib: u32,
    pub max_relocs_per_ib: u32,
    pub max_segments: u32,
}

impl EmitLimits {
    pub const SMOKE: Self = Self {
        max_dwords_per_ib: 65536,
        max_bo_refs_per_ib: 256,
        max_relocs_per_ib: 1024,
        max_segments: 16,
    };
    pub const DESKTOP: Self = Self {
        max_dwords_per_ib: 1_000_000,
        max_bo_refs_per_ib: 65_536,
        max_relocs_per_ib: 1_048_576,
        max_segments: 128,
    };
}

/// Emits `batch_bytes` with `chip_id`'s register layout (see [`emit_chip`]).
pub fn emit_batch_to_ibs(
    batch_bytes: &[u8],
    as_gen: u64,
    rd_out_path: Option<&std::path::Path>,
    chip_id: u32,
) -> Result<EmittedSmokeIbs, String> {
    emit_batch_to_ibs_limited(batch_bytes, as_gen, rd_out_path, chip_id, EmitLimits::SMOKE)
}

/// `NmPm4EmitConfig::flags` the macOS runtime's commit passes (`nm_v2_batch_commit`): no output
/// reloc tables, and GMEM draw bodies outlined into IB2 (on unless `NM_V2_DISABLE_GMEM_IB2=1`).
pub(crate) const RUNTIME_EMIT_FLAGS: u32 = NM_PM4_EMIT_FLAG_GMEM_IB2 | NM_PM4_EMIT_FLAG_NO_RELOC_TABLES;
const NM_PM4_EMIT_FLAG_GMEM_IB2: u32 = 1 << 0;
const NM_PM4_EMIT_FLAG_NO_RELOC_TABLES: u32 = 1 << 1;

/// The emit the macOS runtime's commit does: `nm_pm4_a740_emit_batch_inprocess_borrowed`, which
/// skips the CRC32 re-check of a batch serialised in the same process and hands back the IBs in the
/// emitter's thread-local buffers instead of copying them out. Returns the duration of that call
/// alone, the IB1 + IB2 dword count and the FNV-1a 64 of the segments' words in order followed by
/// the IB2 words.
pub(crate) fn emit_inprocess_borrowed_timed(
    batch_bytes: &[u8],
    as_gen: u64,
    chip_id: u32,
    limits: EmitLimits,
    flags: u32,
) -> Result<(std::time::Duration, usize, u64), String> {
    let mut cfg = emit_config(emit_chip(chip_id), limits);
    cfg.flags = flags;
    let mut res = empty_result();
    let t = std::time::Instant::now();
    let rc = unsafe {
        nm_pm4_a740_emit_batch_inprocess_borrowed(
            batch_bytes.as_ptr(),
            batch_bytes.len(),
            as_gen,
            &cfg,
            &mut res,
        )
    };
    let dur = t.elapsed();
    let out = if rc != 0 {
        Err(format!("nm_pm4_a740_emit_batch_inprocess_borrowed failed with status {rc}"))
    } else {
        let words: &[u32] = if res.word_count == 0 || res.words.is_null() {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(res.words, res.word_count as usize) }
        };
        let segs: &[NmIbSegmentDesc] = if res.segment_count == 0 || res.segments.is_null() {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(res.segments, res.segment_count as usize) }
        };
        let ib2: &[u32] = if res.ib2_word_count == 0 || res.ib2_words.is_null() {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(res.ib2_words, res.ib2_word_count as usize) }
        };
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut hash = |ws: &[u32]| {
            for b in ws.iter().flat_map(|w| w.to_le_bytes()) {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        let mut ok = true;
        for seg in segs {
            let (start, n) = (seg.word_offset as usize, seg.word_count as usize);
            let Some(ws) = words.get(start..start + n) else {
                ok = false;
                break;
            };
            hash(ws);
        }
        hash(ib2);
        if ok {
            Ok((dur, words.len() + ib2.len(), h))
        } else {
            Err("segment word range out of bounds".into())
        }
    };
    if rc == 0 {
        unsafe { nm_pm4_a740_release_borrowed() };
    }
    out
}

fn emit_config(chip_id: u32, limits: EmitLimits) -> NmPm4EmitConfig {
    NmPm4EmitConfig {
        max_dwords_per_ib: limits.max_dwords_per_ib,
        max_bo_refs_per_ib: limits.max_bo_refs_per_ib,
        max_relocs_per_ib: limits.max_relocs_per_ib,
        max_segments: limits.max_segments,
        chip_id,
        flags: 0,
        lrz_scratch_va: 0,
        lrz_scratch_bytes: 0,
        reserved_lrz: 0,
        lrz_tracker: std::ptr::null_mut(),
        vsc_bo_va: 0,
        vsc_bo_bytes: 0,
        reserved_vsc: 0,
    }
}

fn empty_result() -> NmPm4SegmentedResult {
    NmPm4SegmentedResult {
        words: std::ptr::null_mut(),
        word_count: 0,
        _pad0: 0,
        segments: std::ptr::null_mut(),
        segment_count: 0,
        _pad1: 0,
        bo_refs: std::ptr::null_mut(),
        bo_ref_count: 0,
        _pad2: 0,
        relocs: std::ptr::null_mut(),
        reloc_count: 0,
        _pad3: 0,
        fences: std::ptr::null_mut(),
        fence_count: 0,
        _pad4: 0,
        ib2_words: std::ptr::null_mut(),
        ib2_word_count: 0,
        _pad5: 0,
        ib2_patches: std::ptr::null_mut(),
        ib2_patch_count: 0,
        _pad6: 0,
    }
}

/// [`emit_batch_to_ibs`] with explicit per-IB caps.
pub fn emit_batch_to_ibs_limited(
    batch_bytes: &[u8],
    as_gen: u64,
    rd_out_path: Option<&std::path::Path>,
    chip_id: u32,
    limits: EmitLimits,
) -> Result<EmittedSmokeIbs, String> {
    let chip_id = emit_chip(chip_id);
    let cfg = emit_config(chip_id, limits);
    let mut res = empty_result();
    let rc = unsafe {
        nm_pm4_a740_emit_batch(
            batch_bytes.as_ptr(),
            batch_bytes.len(),
            as_gen,
            &cfg,
            &mut res,
        )
    };
    if rc != 0 {
        unsafe { nm_pm4_a740_result_free(&mut res) };
        return Err(format!("nm_pm4_a740_emit_batch failed with status {rc}"));
    }

    if let Some(p) = rd_out_path {
        let cpath = CString::new(p.to_string_lossy().as_bytes())
            .map_err(|e| format!("invalid rd path: {e}"))?;
        let wrc = unsafe {
            nm_pm4_a740_write_rd_for_chip(&res, 0x1_0000_0000u64, cpath.as_ptr(), chip_id)
        };
        if wrc != 0 {
            unsafe { nm_pm4_a740_result_free(&mut res) };
            return Err(format!("nm_pm4_a740_write_rd failed with status {wrc}"));
        }
    }

    let words_slice = if res.word_count == 0 || res.words.is_null() {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(res.words, res.word_count as usize) }
    };
    let segs_slice = if res.segment_count == 0 || res.segments.is_null() {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(res.segments, res.segment_count as usize) }
    };

    let mut segments = Vec::with_capacity(segs_slice.len());
    for seg in segs_slice {
        let start = seg.word_offset as usize;
        let end = start + seg.word_count as usize;
        if end > words_slice.len() {
            unsafe { nm_pm4_a740_result_free(&mut res) };
            return Err("segment word range out of bounds".into());
        }
        segments.push(words_slice[start..end].to_vec());
    }
    let total_words = words_slice.len();
    unsafe { nm_pm4_a740_result_free(&mut res) };
    Ok(EmittedSmokeIbs {
        segments,
        total_words,
    })
}

/// [`SMOKE_VS_TRI_IR3`] for Adreno 8xx. ir3 schedules gen8 with one more ALU delay slot than
/// gen7 (Mesa `ir3_compiler.c`: alu_to_alu 3 vs 2, non_alu 6 vs 5), so the A740 build reads its
/// `cmps` results one cycle early on an A830 and draws a degenerate triangle. Produced by
/// `tools/ir3_gen8_delays.py fix`: the same instructions and registers, plus the missing nops.
const SMOKE_VS_TRI_IR3_A830: &[u8; 128] = include_bytes!("../assets/a830/smoke_vs_tri.ir3.bin");

/// True when `reported_chip_id` runs gen8 shader code, which needs the `assets/a830/` variants of
/// the shaders that were scheduled for gen7.
pub fn gen8_shaders(reported_chip_id: u32) -> bool {
    native_metal_schema::adreno_chip_generation(emit_chip(reported_chip_id)) == Some(8)
}

/// The instrlen (16-instruction / 128-byte units) an ir3 binary needs: everything up to its last
/// non-zero instruction word, since ir3 pads the program with all-zero nops. A gen8 variant can
/// need more than its A7xx original when the added delay slots push `end` past a unit boundary.
pub fn ir3_instrlen(code: &[u8]) -> u32 {
    let used = code.chunks(8).rposition(|w| w.iter().any(|&b| b != 0)).map_or(0, |i| i + 1);
    used.div_ceil(16) as u32
}

pub(crate) fn pack_shader_bo_image(chip_id: u32) -> Vec<u8> {
    let vs_tri = if gen8_shaders(chip_id) { SMOKE_VS_TRI_IR3_A830 } else { &SMOKE_VS_TRI_IR3 };
    let mut img = vec![0u8; SHADER_BO_BYTES as usize];
    img[OFF_VS_TRI as usize..OFF_VS_TRI as usize + 128].copy_from_slice(vs_tri);
    img[OFF_VS_BOX_TRI as usize..OFF_VS_BOX_TRI as usize + 128]
        .copy_from_slice(&SMOKE_VS_BOX_TRI_IR3);
    img[OFF_FS_RED as usize..OFF_FS_RED as usize + 128].copy_from_slice(&SMOKE_FS_RED_IR3);
    img[OFF_FS_GREEN as usize..OFF_FS_GREEN as usize + 128].copy_from_slice(&SMOKE_FS_GREEN_IR3);
    img[OFF_FS_YELLOW as usize..OFF_FS_YELLOW as usize + 128].copy_from_slice(&SMOKE_FS_YELLOW_IR3);
    img
}

pub(crate) fn words_to_le_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

pub(crate) fn make_smoke_pso(
    shader_tok: NmResourceToken,
    vs_off: u64,
    vs_out_reg0: u32,
    fs_off: u64,
    chip_id: u32,
) -> RenderPipelineState {
    RenderPipelineState {
        vs_shader: shader_tok,
        vs_offset: vs_off,
        vs_constlen_vec4s: 8,
        vs_instrlen: 1,
        vs_full_regs: 2,
        vs_half_regs: 0,
        vs_branchstack: 0,
        vs_flags: 0,
        fs_shader: shader_tok,
        fs_offset: fs_off,
        fs_constlen_vec4s: 4,
        fs_instrlen: 1,
        fs_full_regs: 1,
        fs_half_regs: 0,
        fs_branchstack: 0,
        // ir3 reflects DOUBLE_THREADSIZE (THREAD128) for these FS on A7xx; gen8 has no double
        // threadsize, so its build reflects THREAD64 (the A8XX emitter refuses THREAD128).
        fs_flags: if gen8_shaders(chip_id) { 0 } else { 1u32 << 1 },
        vpc_stride: 4,
        pos_loc: 0,
        psize_loc: 0xFF,
        num_nonpos_var: 0,
        vs_out_count: 1,
        vfd_vertex_regid: 0x0,
        vfd_instance_regid: 0xFC,
        ps_ij_persp_pixel_regid: 0xFC,
        vs_out_reg: [vs_out_reg0, 0, 0, 0],
        vs_vpc_dst: [0, 0, 0, 0],
        cull_mode: CullMode::None,
        front_facing_cw: false,
        sample_count: 1,
        color_write_mask: 0xF,
        blend_enable: false,
        src_rgb_factor: BlendFactor::One,
        dst_rgb_factor: BlendFactor::Zero,
        rgb_blend_op: BlendOp::Add,
        src_alpha_factor: BlendFactor::One,
        dst_alpha_factor: BlendFactor::Zero,
        alpha_blend_op: BlendOp::Add,
        mrt0_format: PixelFormat::Bgra8Unorm as u16,
        ps_output_regid: 0x0,
        ps_sysval_regs: 0,
    }
}

pub(crate) fn register_smoke_resources(
    as_gen: u64,
    shader_tok: NmResourceToken,
    shader_va: u64,
    rt_tok: NmResourceToken,
    rt_va: u64,
    rt_w: u32,
    rt_h: u32,
    allow_gmem: bool,
) -> Result<ResourceRegistry, String> {
    let stride = rt_w * 4;
    let rt_bytes = u64::from(stride) * u64::from(rt_h);
    let mut reg = ResourceRegistry::new(as_gen, MemoryLimits::default());

    let shader_desc = NmResourceDescriptor {
        token: shader_tok,
        gpu_addr: NmGpuAddress {
            va: shader_va,
            address_space_generation: as_gen,
            size_bytes: SHADER_BO_BYTES,
            align_bytes: 4096,
            flags: 0,
        },
        visibility: NmVisibilityContract {
            coherency_mode: CoherencyMode::NonCoherent as u32,
            cpu_access_mask: 3,
            gpu_access_mask: 1,
            capability_flags: 0,
        },
        layout: ImageLayout::Linear as u16,
        pixel_format: PixelFormat::None as u16,
        width: SHADER_BO_BYTES as u32,
        height: 1,
        stride_bytes: SHADER_BO_BYTES as u32,
    };
    reg.register_resource(shader_desc, None, None)
        .map_err(|e| format!("register shader BO failed: {e:?}"))?;

    let cap_flags = if allow_gmem {
        visibility_flags::GMEM_APPROVED_BY_BACKEND
    } else {
        0
    };
    let rt_desc = NmResourceDescriptor {
        token: rt_tok,
        gpu_addr: NmGpuAddress {
            va: rt_va,
            address_space_generation: as_gen,
            size_bytes: rt_bytes,
            align_bytes: 4096,
            flags: 0,
        },
        visibility: NmVisibilityContract {
            coherency_mode: CoherencyMode::NonCoherent as u32,
            cpu_access_mask: 3,
            gpu_access_mask: 3,
            capability_flags: cap_flags,
        },
        layout: ImageLayout::Linear as u16,
        pixel_format: PixelFormat::Bgra8Unorm as u16,
        width: rt_w,
        height: rt_h,
        stride_bytes: stride,
    };
    reg.register_resource(rt_desc, None, None)
        .map_err(|e| format!("register RT BO failed: {e:?}"))?;

    Ok(reg)
}

/// Build Case 1 / Case 2 / Case 3: Clear to Blue (B=255,G=0,R=0,A=255) + draw red `smoke_vs_box_tri`.
/// `chip_id` (0 = Adreno 740) only picks the FS threadsize that chip's compiler reflects.
pub fn build_box_tri_batch(
    batch_id: u64,
    as_gen: u64,
    shader_tok: NmResourceToken,
    shader_va: u64,
    rt_tok: NmResourceToken,
    rt_va: u64,
    width: u32,
    height: u32,
    render_mode: RenderMode,
    chip_id: u32,
) -> Result<Vec<u8>, String> {
    let allow_gmem = render_mode == RenderMode::Gmem;
    let reg = register_smoke_resources(
        as_gen, shader_tok, shader_va, rt_tok, rt_va, width, height, allow_gmem,
    )?;
    let mut cache = CacheOwnershipTracker::default();
    let bflags = if allow_gmem {
        batch_flags::ALLOW_GMEM_BINNING
    } else {
        0
    };
    let mut plan = CommandPlan::new(batch_id, BackendKind::LinuxMsm, 0, bflags);
    plan.set_chip_id(emit_chip(chip_id));

    // Clear Blue in canonical RGBA float32 bits -> BGRA8 memory [255, 0, 0, 255].
    let clear_blue = [
        0.0f32.to_bits(),
        0.0f32.to_bits(),
        1.0f32.to_bits(),
        1.0f32.to_bits(),
    ];
    let rp = RenderPassDescriptor {
        color_attachments: vec![RenderPassAttachment {
            texture: rt_tok,
            resolve_texture: None,
            load_action: LoadAction::Clear,
            store_action: StoreAction::Store,
            clear_value: clear_blue,
        }],
        depth_stencil_attachment: None,
        render_width: width,
        render_height: height,
        sample_count: 1,
        render_mode,
        stencil_clear_value: 0,
        stencil_flags: 0,
    };
    plan.begin_render_pass_with_desc(rp, false)
        .map_err(|e| format!("begin_render_pass_with_desc: {e:?}"))?;
    let pso = make_smoke_pso(shader_tok, OFF_VS_BOX_TRI, 0x0000_0f02, OFF_FS_RED, chip_id);
    plan.bind_render_pipeline(pso)
        .map_err(|e| format!("bind_render_pipeline: {e:?}"))?;
    plan.set_viewport_and_scissor(
        ViewportRect {
            origin_x: 0.0,
            origin_y: 0.0,
            width: width as f32,
            height: height as f32,
            znear: 0.0,
            zfar: 1.0,
        },
        ScissorRect {
            x: 0,
            y: 0,
            width,
            height,
        },
        0,
    )
    .map_err(|e| format!("set_viewport_and_scissor: {e:?}"))?;
    // Upload VS immediate constants at c1.x ([-0.5f, +0.5f, 0, 0]).
    plan.set_graphics_constants(0, 1, words_to_le_bytes(&SMOKE_VS_BOX_TRI_IMM))
        .map_err(|e| format!("set_graphics_constants: {e:?}"))?;
    plan.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0)
        .map_err(|e| format!("draw_primitives: {e:?}"))?;
    plan.end_render_pass()
        .map_err(|e| format!("end_render_pass: {e:?}"))?;

    let frozen = plan
        .freeze_to_batch(&reg, &mut cache, 0)
        .map_err(|e| format!("freeze_to_batch: {e:?}"))?;
    Ok(frozen.batch_bytes)
}

/// Build a configurable 256x256 GMEM bisection probe batch (clear/draw/store independently toggled).
/// `chip_id` (0 = Adreno 740) only picks the FS threadsize that chip's compiler reflects.
pub fn build_gmem_probe_batch(
    batch_id: u64,
    as_gen: u64,
    shader_tok: NmResourceToken,
    shader_va: u64,
    rt_tok: NmResourceToken,
    rt_va: u64,
    load_action: LoadAction,
    do_draw: bool,
    store_action: StoreAction,
    chip_id: u32,
) -> Result<Vec<u8>, String> {
    let width = 256u32;
    let height = 256u32;
    let reg = register_smoke_resources(
        as_gen, shader_tok, shader_va, rt_tok, rt_va, width, height, true,
    )?;
    let mut cache = CacheOwnershipTracker::default();
    let mut plan = CommandPlan::new(
        batch_id,
        BackendKind::LinuxMsm,
        0,
        batch_flags::ALLOW_GMEM_BINNING,
    );
    plan.set_chip_id(emit_chip(chip_id));
    let clear_blue = [
        0.0f32.to_bits(),
        0.0f32.to_bits(),
        1.0f32.to_bits(),
        1.0f32.to_bits(),
    ];
    let rp = RenderPassDescriptor {
        color_attachments: vec![RenderPassAttachment {
            texture: rt_tok,
            resolve_texture: None,
            load_action,
            store_action,
            clear_value: clear_blue,
        }],
        depth_stencil_attachment: None,
        render_width: width,
        render_height: height,
        sample_count: 1,
        render_mode: RenderMode::Gmem,
        stencil_clear_value: 0,
        stencil_flags: 0,
    };
    plan.begin_render_pass_with_desc(rp, false)
        .map_err(|e| format!("begin_render_pass_with_desc: {e:?}"))?;
    if do_draw {
        let pso = make_smoke_pso(shader_tok, OFF_VS_BOX_TRI, 0x0000_0f02, OFF_FS_RED, chip_id);
        plan.bind_render_pipeline(pso)
            .map_err(|e| format!("bind_render_pipeline: {e:?}"))?;
        plan.set_viewport_and_scissor(
            ViewportRect {
                origin_x: 0.0,
                origin_y: 0.0,
                width: width as f32,
                height: height as f32,
                znear: 0.0,
                zfar: 1.0,
            },
            ScissorRect {
                x: 0,
                y: 0,
                width,
                height,
            },
            0,
        )
        .map_err(|e| format!("set_viewport_and_scissor: {e:?}"))?;
        plan.set_graphics_constants(0, 1, words_to_le_bytes(&SMOKE_VS_BOX_TRI_IMM))
            .map_err(|e| format!("set_graphics_constants: {e:?}"))?;
        plan.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0)
            .map_err(|e| format!("draw_primitives: {e:?}"))?;
    }
    plan.end_render_pass()
        .map_err(|e| format!("end_render_pass: {e:?}"))?;
    let frozen = plan
        .freeze_to_batch(&reg, &mut cache, 0)
        .map_err(|e| format!("freeze_to_batch: {e:?}"))?;
    Ok(frozen.batch_bytes)
}

/// Build Case 4: Single Sysmem 3D IB1 >= 2800 dwords reproducing Stage B Run #3 WindowServer's
/// `3222`-dword multi-draw / multi-PSO rebind IB1 pattern (clears to Dark Blue, executes 12
/// back-to-back PSO + viewport/scissor + VS-constant rebinds ending in Red left / Green right /
/// Yellow center).
/// `chip_id` (0 = Adreno 740) only picks the FS threadsize that chip's compiler reflects.
pub fn build_multidraw_3k_batch(
    batch_id: u64,
    as_gen: u64,
    shader_tok: NmResourceToken,
    shader_va: u64,
    rt_tok: NmResourceToken,
    rt_va: u64,
    chip_id: u32,
) -> Result<Vec<u8>, String> {
    const W: u32 = 256;
    const H: u32 = 256;
    let reg = register_smoke_resources(
        as_gen, shader_tok, shader_va, rt_tok, rt_va, W, H, false,
    )?;
    let mut cache = CacheOwnershipTracker::default();
    let mut plan = CommandPlan::new(batch_id, BackendKind::LinuxMsm, 0, 0);
    plan.set_chip_id(emit_chip(chip_id));

    // Clear Dark Blue (B=64/255, G=0, R=0, A=1) -> BGRA8 memory [64, 0, 0, 255].
    let clear_dark_blue = [
        0.0f32.to_bits(),
        0.0f32.to_bits(),
        (64.0f32 / 255.0f32).to_bits(),
        1.0f32.to_bits(),
    ];
    let rp = RenderPassDescriptor::sysmem_single_color(
        rt_tok,
        W,
        H,
        LoadAction::Clear,
        clear_dark_blue,
    );
    plan.begin_render_pass_with_desc(rp, false)
        .map_err(|e| format!("begin_render_pass_with_desc: {e:?}"))?;

    let pso_red = make_smoke_pso(shader_tok, OFF_VS_TRI, 0x0000_0f03, OFF_FS_RED, chip_id);
    let pso_green = make_smoke_pso(shader_tok, OFF_VS_TRI, 0x0000_0f03, OFF_FS_GREEN, chip_id);
    let pso_yellow = make_smoke_pso(shader_tok, OFF_VS_TRI, 0x0000_0f03, OFF_FS_YELLOW, chip_id);
    let imm_tri = words_to_le_bytes(&SMOKE_VS_TRI_IMM);

    // 4 rounds * 3 draws = 12 full PSO + viewport/scissor + VS-const + draw_primitives cycles
    // (~3400 dwords in one single IB1, directly matching WindowServer Run #3's 3222-dw IB1!).
    let draws: [(RenderPipelineState, u32, u32, u32, u32); 3] = [
        (pso_red, 0, 64, 128, 128),     // Left half [0..128, 64..192]
        (pso_green, 128, 64, 128, 128), // Right half [128..256, 64..192]
        (pso_yellow, 64, 64, 128, 128), // Center overlap [64..192, 64..192]
    ];
    for _round in 0..4 {
        for &(pso, sx, sy, sw, sh) in &draws {
            plan.bind_render_pipeline(pso)
                .map_err(|e| format!("bind_render_pipeline: {e:?}"))?;
            plan.set_viewport_and_scissor(
                ViewportRect {
                    origin_x: sx as f32,
                    origin_y: sy as f32,
                    width: sw as f32,
                    height: sh as f32,
                    znear: 0.0,
                    zfar: 1.0,
                },
                ScissorRect {
                    x: sx,
                    y: sy,
                    width: sw,
                    height: sh,
                },
                0,
            )
            .map_err(|e| format!("set_viewport_and_scissor: {e:?}"))?;
            plan.set_graphics_constants(0, 1, imm_tri.clone())
                .map_err(|e| format!("set_graphics_constants: {e:?}"))?;
            plan.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0)
                .map_err(|e| format!("draw_primitives: {e:?}"))?;
        }
    }
    plan.end_render_pass()
        .map_err(|e| format!("end_render_pass: {e:?}"))?;

    let frozen = plan
        .freeze_to_batch(&reg, &mut cache, 0)
        .map_err(|e| format!("freeze_to_batch: {e:?}"))?;
    Ok(frozen.batch_bytes)
}

fn pixel_at(fb: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
    let off = ((y as usize) * (width as usize) + (x as usize)) * 4;
    [fb[off], fb[off + 1], fb[off + 2], fb[off + 3]]
}

#[derive(Debug, Clone)]
pub struct Smoke3dCaseOutcome {
    pub name: String,
    pub class: TestResultClass,
    pub ib_segments: usize,
    pub ib_words: usize,
    pub elapsed_us: u32,
    pub fb_sha256: String,
    pub detail: String,
}

#[derive(Debug, Clone)]
pub struct Smoke3dSuiteReport {
    pub chip_id: u32,
    pub gmem_bytes: u32,
    pub gmem_base: u64,
    pub all_passed: bool,
    pub cases: Vec<Smoke3dCaseOutcome>,
    pub counters_after: String,
    pub coredump_excerpt: String,
}

impl Smoke3dSuiteReport {
    pub fn to_json(&self) -> String {
        let mut s = String::new();
        s.push_str("{\n");
        s.push_str(&format!("  \"chip_id\": \"0x{:08x}\",\n", self.chip_id));
        s.push_str(&format!("  \"gmem_bytes\": {},\n", self.gmem_bytes));
        s.push_str(&format!("  \"gmem_base\": \"0x{:08x}\",\n", self.gmem_base));
        s.push_str(&format!("  \"all_passed\": {},\n", self.all_passed));
        s.push_str("  \"cases\": [\n");
        for (i, c) in self.cases.iter().enumerate() {
            let comma = if i + 1 < self.cases.len() { "," } else { "" };
            s.push_str(&format!(
                "    {{\"name\":\"{}\",\"result_class\":\"{}\",\"ib_segments\":{},\"ib_words\":{},\"elapsed_us\":{},\"fb_sha256\":\"{}\",\"detail\":\"{}\"}}{}\n",
                json_escape(&c.name),
                c.class.as_str(),
                c.ib_segments,
                c.ib_words,
                c.elapsed_us,
                json_escape(&c.fb_sha256),
                json_escape(&c.detail),
                comma
            ));
        }
        s.push_str("  ],\n");
        s.push_str(&format!(
            "  \"counters_after\": {},\n",
            if self.counters_after.trim().is_empty() {
                "{}"
            } else {
                self.counters_after.trim()
            }
        ));
        s.push_str(&format!(
            "  \"coredump_excerpt\": \"{}\"\n",
            json_escape(&self.coredump_excerpt)
        ));
        s.push_str("}");
        s
    }
}

pub(crate) fn classify_rpc_err(e: &RpcClientError) -> (TestResultClass, String) {
    match e {
        RpcClientError::Remote(r) => {
            let cls = match r.result_class {
                x if x == TestResultClass::Hang as u32 => TestResultClass::Hang,
                x if x == TestResultClass::Fault as u32 => TestResultClass::Fault,
                x if x == TestResultClass::SyncMismatch as u32 => TestResultClass::SyncMismatch,
                x if x == TestResultClass::Unsupported as u32 => TestResultClass::Unsupported,
                _ => TestResultClass::Fault,
            };
            (
                cls,
                format!(
                    "remote err code={} poisoned={} fault_iova=0x{:x} detail={}",
                    r.error_code, r.poisoned, r.fault_iova, r.detail
                ),
            )
        }
        RpcClientError::Io(ioe) => (TestResultClass::Fault, format!("io error: {ioe}")),
        RpcClientError::Protocol(p) => (TestResultClass::Fault, format!("protocol error: {p}")),
    }
}

/// Execute all 4 live Adreno 740 3D silicon smoke tests against a BusyBox `pm4-runner`.
pub fn run_rpc_smoke_3d(addr: &str, timeout: Duration) -> Smoke3dSuiteReport {
    let mut rep = Smoke3dSuiteReport {
        chip_id: 0,
        gmem_bytes: 0,
        gmem_base: 0,
        all_passed: false,
        cases: Vec::new(),
        counters_after: String::new(),
        coredump_excerpt: String::new(),
    };

    let mut client = match NmrpClient::connect(addr, timeout) {
        Ok(c) => c,
        Err(e) => {
            let (cls, detail) = classify_rpc_err(&e);
            rep.cases.push(Smoke3dCaseOutcome {
                name: "connect".into(),
                class: cls,
                ib_segments: 0,
                ib_words: 0,
                elapsed_us: 0,
                fb_sha256: String::new(),
                detail,
            });
            return rep;
        }
    };

    let hi = match client.hello() {
        Ok(h) => h,
        Err(e) => {
            let (cls, detail) = classify_rpc_err(&e);
            rep.cases.push(Smoke3dCaseOutcome {
                name: "hello".into(),
                class: cls,
                ib_segments: 0,
                ib_words: 0,
                elapsed_us: 0,
                fb_sha256: String::new(),
                detail,
            });
            return rep;
        }
    };
    rep.chip_id = hi.chip_id;
    rep.gmem_bytes = hi.gmem_bytes;
    rep.gmem_base = hi.gmem_base;
    if let Some(outcome) = hello_chip_unsupported(hi.chip_id) {
        rep.cases.push(outcome);
        return rep;
    }
    let chip_id = hi.chip_id;

    let (_, as_gen) = match client.session_open() {
        Ok(v) => v,
        Err(e) => {
            let (cls, detail) = classify_rpc_err(&e);
            rep.cases.push(Smoke3dCaseOutcome {
                name: "session_open".into(),
                class: cls,
                ib_segments: 0,
                ib_words: 0,
                elapsed_us: 0,
                fb_sha256: String::new(),
                detail,
            });
            return rep;
        }
    };

    // Allocate & upload shared 4 KiB shader BO containing all 5 verified A740 IR3 shaders.
    let (shader_tok, shader_addr) = match client.bo_alloc(
        SHADER_BO_BYTES,
        4096,
        0,
        CoherencyMode::NonCoherent as u32,
    ) {
        Ok(v) => v,
        Err(e) => {
            let (cls, detail) = classify_rpc_err(&e);
            rep.cases.push(Smoke3dCaseOutcome {
                name: "alloc_shader_bo".into(),
                class: cls,
                ib_segments: 0,
                ib_words: 0,
                elapsed_us: 0,
                fb_sha256: String::new(),
                detail,
            });
            return rep;
        }
    };
    if let Err(e) = client.bo_write(shader_tok.id, 0, &pack_shader_bo_image(chip_id)) {
        let (cls, detail) = classify_rpc_err(&e);
        rep.cases.push(Smoke3dCaseOutcome {
            name: "upload_shaders".into(),
            class: cls,
            ib_segments: 0,
            ib_words: 0,
            elapsed_us: 0,
            fb_sha256: String::new(),
            detail,
        });
        return rep;
    }

    // Allocate 256x256 RT BO and 1024x1024 RT BO.
    let rt256_bytes: usize = 256 * 256 * 4;
    let rt1024_bytes: usize = 1024 * 1024 * 4;
    let (rt256_tok, rt256_addr) = match client.bo_alloc(
        rt256_bytes as u64,
        4096,
        0,
        CoherencyMode::NonCoherent as u32,
    ) {
        Ok(v) => v,
        Err(e) => {
            let (cls, detail) = classify_rpc_err(&e);
            rep.cases.push(Smoke3dCaseOutcome {
                name: "alloc_rt256".into(),
                class: cls,
                ib_segments: 0,
                ib_words: 0,
                elapsed_us: 0,
                fb_sha256: String::new(),
                detail,
            });
            return rep;
        }
    };
    let (rt1024_tok, rt1024_addr) = match client.bo_alloc(
        rt1024_bytes as u64,
        4096,
        0,
        CoherencyMode::NonCoherent as u32,
    ) {
        Ok(v) => v,
        Err(e) => {
            let (cls, detail) = classify_rpc_err(&e);
            rep.cases.push(Smoke3dCaseOutcome {
                name: "alloc_rt1024".into(),
                class: cls,
                ib_segments: 0,
                ib_words: 0,
                elapsed_us: 0,
                fb_sha256: String::new(),
                detail,
            });
            return rep;
        }
    };

    const BGRA_BLUE: [u8; 4] = [255, 0, 0, 255];
    const BGRA_DARK_BLUE: [u8; 4] = [64, 0, 0, 255];
    const BGRA_RED: [u8; 4] = [0, 0, 255, 255];
    const BGRA_GREEN: [u8; 4] = [0, 255, 0, 255];
    const BGRA_YELLOW: [u8; 4] = [0, 255, 255, 255];

    let mut case1_sha = String::new();
    let mut poisoned = false;

    // Helper closure to poison-fill RT with 0xCC, emit & submit IBs, and read back RT.
    let run_one = |client: &mut NmrpClient,
                   name: &str,
                   batch_bytes: &[u8],
                   rt_tok: NmResourceToken,
                   rt_bytes: usize|
     -> Result<(EmittedSmokeIbs, u32, Vec<u8>), Smoke3dCaseOutcome> {
        // Poison RT with 0xCC so stale GPU memory can NEVER cause a false pass!
        let poison = vec![0xCCu8; rt_bytes];
        if let Err(e) = client.bo_write(rt_tok.id, 0, &poison) {
            let (cls, detail) = classify_rpc_err(&e);
            return Err(Smoke3dCaseOutcome {
                name: name.into(),
                class: cls,
                ib_segments: 0,
                ib_words: 0,
                elapsed_us: 0,
                fb_sha256: String::new(),
                detail: format!("poison RT failed: {detail}"),
            });
        }
        let emitted = match emit_batch_to_ibs(batch_bytes, as_gen, live_rd_path(name).as_deref(), chip_id) {
            Ok(e) => e,
            Err(err) => {
                return Err(Smoke3dCaseOutcome {
                    name: name.into(),
                    class: TestResultClass::Fault,
                    ib_segments: 0,
                    ib_words: 0,
                    elapsed_us: 0,
                    fb_sha256: String::new(),
                    detail: err,
                });
            }
        };
        let slices: Vec<&[u32]> = emitted.segments.iter().map(|v| v.as_slice()).collect();
        let bo_refs = [shader_tok.id, rt_tok.id];
        let sub = match client.submit_ibs(&slices, &bo_refs, 5000) {
            Ok(r) => r,
            Err(e) => {
                let (cls, detail) = classify_rpc_err(&e);
                return Err(Smoke3dCaseOutcome {
                    name: name.into(),
                    class: cls,
                    ib_segments: emitted.segments.len(),
                    ib_words: emitted.total_words,
                    elapsed_us: 0,
                    fb_sha256: String::new(),
                    detail,
                });
            }
        };
        let fb = match client.bo_read(rt_tok.id, 0, rt_bytes) {
            Ok(b) => b,
            Err(e) => {
                let (cls, detail) = classify_rpc_err(&e);
                return Err(Smoke3dCaseOutcome {
                    name: name.into(),
                    class: cls,
                    ib_segments: emitted.segments.len(),
                    ib_words: emitted.total_words,
                    elapsed_us: sub.elapsed_us,
                    fb_sha256: String::new(),
                    detail: format!("bo_read failed: {detail}"),
                });
            }
        };
        Ok((emitted, sub.elapsed_us, fb))
    };

    // ---- Case 1: Sysmem 3D 256x256 Clear Blue + Draw Red Box Triangle ----
    {
        let batch = build_box_tri_batch(
            1,
            as_gen,
            shader_tok,
            shader_addr.va,
            rt256_tok,
            rt256_addr.va,
            256,
            256,
            RenderMode::Sysmem,
            chip_id,
        );
        match batch {
            Err(e) => {
                rep.cases.push(Smoke3dCaseOutcome {
                    name: "sysmem_3d_clear_draw".into(),
                    class: TestResultClass::Fault,
                    ib_segments: 0,
                    ib_words: 0,
                    elapsed_us: 0,
                    fb_sha256: String::new(),
                    detail: e,
                });
                poisoned = true;
            }
            Ok(bytes) => match run_one(&mut client, "sysmem_3d_clear_draw", &bytes, rt256_tok, rt256_bytes) {
                Err(o) => {
                    if matches!(o.class, TestResultClass::Hang | TestResultClass::Fault) {
                        poisoned = true;
                    }
                    rep.cases.push(o);
                }
                Ok((em, us, fb)) => {
                    let sha = sha256_hex(&fb);
                    case1_sha = sha.clone();
                    let checks = [
                        ("outside_tl", 16, 16, BGRA_BLUE),
                        ("outside_ur_diag", 160, 80, BGRA_BLUE),
                        ("outside_br", 220, 220, BGRA_BLUE),
                        ("inside_mid", 80, 160, BGRA_RED),
                        ("inside_bot", 100, 175, BGRA_RED),
                        ("inside_left", 72, 110, BGRA_RED),
                    ];
                    let mut mismatches = Vec::new();
                    for (lbl, x, y, exp) in checks {
                        let got = pixel_at(&fb, 256, x, y);
                        if got != exp {
                            mismatches.push(format!("{lbl}({x},{y}) got={got:?} exp={exp:?}"));
                        }
                    }
                    let (cls, detail) = if mismatches.is_empty() {
                        (
                            TestResultClass::Pass,
                            "Sysmem 3D 256x256 clear Blue + red box triangle bit-exact (6/6 probes)".into(),
                        )
                    } else {
                        (TestResultClass::PixelMismatch, mismatches.join("; "))
                    };
                    rep.cases.push(Smoke3dCaseOutcome {
                        name: "sysmem_3d_clear_draw".into(),
                        class: cls,
                        ib_segments: em.segments.len(),
                        ib_words: em.total_words,
                        elapsed_us: us,
                        fb_sha256: sha,
                        detail,
                    });
                }
            },
        }
    }

    // ---- Case 2: Sysmem 3D >=3000-dw Multi-Draw / Multi-PSO Rebind IB1 (WindowServer Run #3 repro) ----
    if !poisoned {
        let batch = build_multidraw_3k_batch(
            2,
            as_gen,
            shader_tok,
            shader_addr.va,
            rt256_tok,
            rt256_addr.va,
            chip_id,
        );
        match batch {
            Err(e) => {
                rep.cases.push(Smoke3dCaseOutcome {
                    name: "sysmem_3d_multidraw_rebind_3k_dw".into(),
                    class: TestResultClass::Fault,
                    ib_segments: 0,
                    ib_words: 0,
                    elapsed_us: 0,
                    fb_sha256: String::new(),
                    detail: e,
                });
                poisoned = true;
            }
            Ok(bytes) => match run_one(&mut client, "sysmem_3d_multidraw_rebind_3k_dw", &bytes, rt256_tok, rt256_bytes) {
                Err(o) => {
                    if matches!(o.class, TestResultClass::Hang | TestResultClass::Fault) {
                        poisoned = true;
                    }
                    rep.cases.push(o);
                }
                Ok((em, us, fb)) => {
                    let sha = sha256_hex(&fb);
                    let checks = [
                        ("bg_top", 16, 16, BGRA_DARK_BLUE),
                        ("bg_bot", 128, 220, BGRA_DARK_BLUE),
                        ("left_red", 32, 128, BGRA_RED),
                        ("center_yellow", 128, 128, BGRA_YELLOW),
                        ("right_green", 224, 128, BGRA_GREEN),
                    ];
                    let mut mismatches = Vec::new();
                    if em.total_words < 2800 {
                        mismatches.push(format!("expected >=2800 IB dwords, got {}", em.total_words));
                    }
                    for (lbl, x, y, exp) in checks {
                        let got = pixel_at(&fb, 256, x, y);
                        if got != exp {
                            mismatches.push(format!("{lbl}({x},{y}) got={got:?} exp={exp:?}"));
                        }
                    }
                    let (cls, detail) = if mismatches.is_empty() {
                        (
                            TestResultClass::Pass,
                            format!(
                                "Sysmem 3D 12-draw PSO/viewport rebind ({} dwords, 0 hangs) bit-exact (5/5 regions)",
                                em.total_words
                            ),
                        )
                    } else {
                        (TestResultClass::PixelMismatch, mismatches.join("; "))
                    };
                    rep.cases.push(Smoke3dCaseOutcome {
                        name: "sysmem_3d_multidraw_rebind_3k_dw".into(),
                        class: cls,
                        ib_segments: em.segments.len(),
                        ib_words: em.total_words,
                        elapsed_us: us,
                        fb_sha256: sha,
                        detail,
                    });
                }
            },
        }
    }

    // ---- Case 3: GMEM 3D 256x256 Clear + Draw + Resolve (bit-exact SHA-256 parity with Case 1) ----
    if !poisoned {
        let batch = build_box_tri_batch(
            3,
            as_gen,
            shader_tok,
            shader_addr.va,
            rt256_tok,
            rt256_addr.va,
            256,
            256,
            RenderMode::Gmem,
            chip_id,
        );
        match batch {
            Err(e) => {
                rep.cases.push(Smoke3dCaseOutcome {
                    name: "gmem_3d_clear_draw_resolve".into(),
                    class: TestResultClass::Fault,
                    ib_segments: 0,
                    ib_words: 0,
                    elapsed_us: 0,
                    fb_sha256: String::new(),
                    detail: e,
                });
                poisoned = true;
            }
            Ok(bytes) => match run_one(&mut client, "gmem_3d_clear_draw_resolve", &bytes, rt256_tok, rt256_bytes) {
                Err(o) => {
                    if matches!(o.class, TestResultClass::Hang | TestResultClass::Fault) {
                        poisoned = true;
                    }
                    rep.cases.push(o);
                }
                Ok((em, us, fb)) => {
                    let sha = sha256_hex(&fb);
                    let checks = [
                        ("outside_tl", 16, 16, BGRA_BLUE),
                        ("outside_ur_diag", 160, 80, BGRA_BLUE),
                        ("inside_mid", 80, 160, BGRA_RED),
                        ("inside_bot", 100, 175, BGRA_RED),
                    ];
                    let mut mismatches = Vec::new();
                    for (lbl, x, y, exp) in checks {
                        let got = pixel_at(&fb, 256, x, y);
                        if got != exp {
                            mismatches.push(format!("{lbl}({x},{y}) got={got:?} exp={exp:?}"));
                        }
                    }
                    if !case1_sha.is_empty() && sha != case1_sha {
                        mismatches.push(format!("sha256 mismatch vs sysmem: gmem={sha} sysmem={case1_sha}"));
                    }
                    let (cls, detail) = if mismatches.is_empty() {
                        (
                            TestResultClass::Pass,
                            "GMEM 3D 256x256 bit-exact SHA-256 match with Sysmem 3D".into(),
                        )
                    } else {
                        (TestResultClass::PixelMismatch, mismatches.join("; "))
                    };
                    rep.cases.push(Smoke3dCaseOutcome {
                        name: "gmem_3d_clear_draw_resolve".into(),
                        class: cls,
                        ib_segments: em.segments.len(),
                        ib_words: em.total_words,
                        elapsed_us: us,
                        fb_sha256: sha,
                        detail,
                    });
                }
            },
        }
    }

    // ---- Case 4: Multi-Tile GMEM 3D 1024x1024 (4 MiB > 3 MiB GMEM => forces multi-tile binning!) ----
    if !poisoned {
        let batch = build_box_tri_batch(
            4,
            as_gen,
            shader_tok,
            shader_addr.va,
            rt1024_tok,
            rt1024_addr.va,
            1024,
            1024,
            RenderMode::Gmem,
            chip_id,
        );
        match batch {
            Err(e) => {
                rep.cases.push(Smoke3dCaseOutcome {
                    name: "gmem_3d_multitile_1024x1024".into(),
                    class: TestResultClass::Fault,
                    ib_segments: 0,
                    ib_words: 0,
                    elapsed_us: 0,
                    fb_sha256: String::new(),
                    detail: e,
                });
                poisoned = true;
            }
            Ok(bytes) => match run_one(&mut client, "gmem_3d_multitile_1024x1024", &bytes, rt1024_tok, rt1024_bytes) {
                Err(o) => {
                    if matches!(o.class, TestResultClass::Hang | TestResultClass::Fault) {
                        poisoned = true;
                    }
                    rep.cases.push(o);
                }
                Ok((em, us, fb)) => {
                    let sha = sha256_hex(&fb);
                    let checks = [
                        ("outside_tl", 64, 64, BGRA_BLUE),
                        ("outside_ur_diag", 640, 320, BGRA_BLUE),
                        ("outside_br", 900, 900, BGRA_BLUE),
                        ("inside_mid", 320, 640, BGRA_RED),
                        ("inside_bot", 400, 700, BGRA_RED),
                        ("inside_right_tile", 600, 720, BGRA_RED),
                    ];
                    let mut mismatches = Vec::new();
                    for (lbl, x, y, exp) in checks {
                        let got = pixel_at(&fb, 1024, x, y);
                        if got != exp {
                            mismatches.push(format!("{lbl}({x},{y}) got={got:?} exp={exp:?}"));
                        }
                    }
                    let (cls, detail) = if mismatches.is_empty() {
                        (
                            TestResultClass::Pass,
                            "Multi-tile GMEM 3D 1024x1024 (>3 MiB GMEM) bit-exact across tile seams (6/6 probes)".into(),
                        )
                    } else {
                        (TestResultClass::PixelMismatch, mismatches.join("; "))
                    };
                    rep.cases.push(Smoke3dCaseOutcome {
                        name: "gmem_3d_multitile_1024x1024".into(),
                        class: cls,
                        ib_segments: em.segments.len(),
                        ib_words: em.total_words,
                        elapsed_us: us,
                        fb_sha256: sha,
                        detail,
                    });
                }
            },
        }
    }

    if poisoned || rep.cases.iter().any(|c| !c.class.is_pass()) {
        if let Ok(dump) = client.capture_dev_coredump("nm_smoke_3d_failure") {
            rep.coredump_excerpt = dump.chars().take(1024).collect();
        }
    }
    if let Ok(ctrs) = client.query_counters() {
        rep.counters_after = ctrs;
    }
    if !poisoned {
        let _ = client.bo_free(rt1024_tok.id);
        let _ = client.bo_free(rt256_tok.id);
        let _ = client.bo_free(shader_tok.id);
        let _ = client.session_close();
    }

    rep.all_passed = rep.cases.len() == 4 && rep.cases.iter().all(|c| c.class.is_pass());
    rep
}

/// Run 3 isolated 256x256 GMEM probes (`CLEAR+STORE`, `DRAW+STORE`, `CLEAR+DRAW`),
/// automatically resetting the GPU session between hangs to bisect GMEM phases in one shot.
pub fn run_rpc_bisect_gmem(addr: &str, timeout: Duration) -> Smoke3dSuiteReport {
    let mut rep = Smoke3dSuiteReport {
        chip_id: 0,
        gmem_bytes: 0,
        gmem_base: 0,
        all_passed: false,
        cases: Vec::new(),
        counters_after: String::new(),
        coredump_excerpt: String::new(),
    };

    let mut client = match NmrpClient::connect(addr, timeout) {
        Ok(c) => c,
        Err(e) => {
            let (cls, detail) = classify_rpc_err(&e);
            rep.cases.push(Smoke3dCaseOutcome {
                name: "connect".into(),
                class: cls,
                ib_segments: 0,
                ib_words: 0,
                elapsed_us: 0,
                fb_sha256: String::new(),
                detail,
            });
            return rep;
        }
    };
    let hi = match client.hello() {
        Ok(h) => h,
        Err(e) => {
            let (cls, detail) = classify_rpc_err(&e);
            rep.cases.push(Smoke3dCaseOutcome {
                name: "hello".into(),
                class: cls,
                ib_segments: 0,
                ib_words: 0,
                elapsed_us: 0,
                fb_sha256: String::new(),
                detail,
            });
            return rep;
        }
    };
    rep.chip_id = hi.chip_id;
    rep.gmem_bytes = hi.gmem_bytes;
    rep.gmem_base = hi.gmem_base;

    const BGRA_BLUE: [u8; 4] = [255, 0, 0, 255];
    const BGRA_RED: [u8; 4] = [0, 0, 255, 255];
    const POISON_CC: [u8; 4] = [0xCC, 0xCC, 0xCC, 0xCC];
    let rt256_bytes: usize = 256 * 256 * 4;

    let probes = [
        ("probe1_gmem_clear_store_only", LoadAction::Clear, false, StoreAction::Store),
        ("probe2_gmem_noclear_draw_store", LoadAction::DontCare, true, StoreAction::Store),
        ("probe3_gmem_clear_draw_nostore", LoadAction::Clear, true, StoreAction::DontCare),
    ];

    for (idx, (name, load_act, do_draw, store_act)) in probes.into_iter().enumerate() {
        let (_, as_gen) = match client.session_open() {
            Ok(v) => v,
            Err(e) => {
                let (cls, detail) = classify_rpc_err(&e);
                rep.cases.push(Smoke3dCaseOutcome {
                    name: name.into(),
                    class: cls,
                    ib_segments: 0,
                    ib_words: 0,
                    elapsed_us: 0,
                    fb_sha256: String::new(),
                    detail: format!("session_open failed: {detail}"),
                });
                let _ = client.reset_gpu_context();
                continue;
            }
        };
        let shader_alloc = client.bo_alloc(SHADER_BO_BYTES, 4096, 0, CoherencyMode::NonCoherent as u32);
        let rt_alloc = client.bo_alloc(rt256_bytes as u64, 4096, 0, CoherencyMode::NonCoherent as u32);
        let ((shader_tok, shader_addr), (rt_tok, rt_addr)) = match (shader_alloc, rt_alloc) {
            (Ok(s), Ok(r)) => (s, r),
            (Err(e), _) | (_, Err(e)) => {
                let (cls, detail) = classify_rpc_err(&e);
                rep.cases.push(Smoke3dCaseOutcome {
                    name: name.into(),
                    class: cls,
                    ib_segments: 0,
                    ib_words: 0,
                    elapsed_us: 0,
                    fb_sha256: String::new(),
                    detail: format!("bo_alloc failed: {detail}"),
                });
                let _ = client.reset_gpu_context();
                continue;
            }
        };
        if let Err(e) = client.bo_write(shader_tok.id, 0, &pack_shader_bo_image(rep.chip_id)) {
            let (cls, detail) = classify_rpc_err(&e);
            rep.cases.push(Smoke3dCaseOutcome {
                name: name.into(),
                class: cls,
                ib_segments: 0,
                ib_words: 0,
                elapsed_us: 0,
                fb_sha256: String::new(),
                detail: format!("shader upload failed: {detail}"),
            });
            let _ = client.reset_gpu_context();
            continue;
        }
        let poison = vec![0xCCu8; rt256_bytes];
        if let Err(e) = client.bo_write(rt_tok.id, 0, &poison) {
            let (cls, detail) = classify_rpc_err(&e);
            rep.cases.push(Smoke3dCaseOutcome {
                name: name.into(),
                class: cls,
                ib_segments: 0,
                ib_words: 0,
                elapsed_us: 0,
                fb_sha256: String::new(),
                detail: format!("RT poison failed: {detail}"),
            });
            let _ = client.reset_gpu_context();
            continue;
        }

        let batch = match build_gmem_probe_batch(
            (idx + 1) as u64,
            as_gen,
            shader_tok,
            shader_addr.va,
            rt_tok,
            rt_addr.va,
            load_act,
            do_draw,
            store_act,
            rep.chip_id,
        ) {
            Ok(b) => b,
            Err(detail) => {
                rep.cases.push(Smoke3dCaseOutcome {
                    name: name.into(),
                    class: TestResultClass::Fault,
                    ib_segments: 0,
                    ib_words: 0,
                    elapsed_us: 0,
                    fb_sha256: String::new(),
                    detail,
                });
                let _ = client.session_close();
                continue;
            }
        };
        let em = match emit_batch_to_ibs(&batch, as_gen, live_rd_path(name).as_deref(), rep.chip_id) {
            Ok(e) => e,
            Err(detail) => {
                rep.cases.push(Smoke3dCaseOutcome {
                    name: name.into(),
                    class: TestResultClass::Fault,
                    ib_segments: 0,
                    ib_words: 0,
                    elapsed_us: 0,
                    fb_sha256: String::new(),
                    detail,
                });
                let _ = client.session_close();
                continue;
            }
        };
        let slices: Vec<&[u32]> = em.segments.iter().map(|v| v.as_slice()).collect();
        let bo_refs = [shader_tok.id, rt_tok.id];
        match client.submit_ibs(&slices, &bo_refs, 5000) {
            Err(e) => {
                let (cls, detail) = classify_rpc_err(&e);
                rep.cases.push(Smoke3dCaseOutcome {
                    name: name.into(),
                    class: cls,
                    ib_segments: em.segments.len(),
                    ib_words: em.total_words,
                    elapsed_us: 0,
                    fb_sha256: String::new(),
                    detail,
                });
                if rep.coredump_excerpt.is_empty() {
                    if let Ok(dump) = client.capture_dev_coredump(name) {
                        rep.coredump_excerpt = dump.chars().take(1024).collect();
                    }
                }
                let _ = client.reset_gpu_context();
            }
            Ok(sub) => {
                let fb = match client.bo_read(rt_tok.id, 0, rt256_bytes) {
                    Ok(b) => b,
                    Err(e) => {
                        let (cls, detail) = classify_rpc_err(&e);
                        rep.cases.push(Smoke3dCaseOutcome {
                            name: name.into(),
                            class: cls,
                            ib_segments: em.segments.len(),
                            ib_words: em.total_words,
                            elapsed_us: sub.elapsed_us,
                            fb_sha256: String::new(),
                            detail: format!("bo_read failed: {detail}"),
                        });
                        let _ = client.reset_gpu_context();
                        continue;
                    }
                };
                let sha = sha256_hex(&fb);
                let mut mismatches = Vec::new();
                match idx {
                    0 => {
                        for (lbl, x, y) in [("tl", 16, 16), ("mid", 128, 128), ("br", 240, 240)] {
                            let got = pixel_at(&fb, 256, x, y);
                            if got != BGRA_BLUE {
                                mismatches.push(format!("{lbl}({x},{y}) got={got:?} exp={BGRA_BLUE:?}"));
                            }
                        }
                    }
                    1 => {
                        for (lbl, x, y) in [("inside_mid", 80, 160), ("inside_bot", 100, 175)] {
                            let got = pixel_at(&fb, 256, x, y);
                            if got != BGRA_RED {
                                mismatches.push(format!("{lbl}({x},{y}) got={got:?} exp={BGRA_RED:?}"));
                            }
                        }
                    }
                    _ => {
                        for (lbl, x, y) in [("tl", 16, 16), ("mid", 80, 160)] {
                            let got = pixel_at(&fb, 256, x, y);
                            if got != POISON_CC {
                                mismatches.push(format!("{lbl}({x},{y}) got={got:?} exp={POISON_CC:?}"));
                            }
                        }
                    }
                }
                let (cls, detail) = if mismatches.is_empty() {
                    (TestResultClass::Pass, format!("{name} passed (0 hangs, bit-exact)"))
                } else {
                    (TestResultClass::PixelMismatch, mismatches.join("; "))
                };
                rep.cases.push(Smoke3dCaseOutcome {
                    name: name.into(),
                    class: cls,
                    ib_segments: em.segments.len(),
                    ib_words: em.total_words,
                    elapsed_us: sub.elapsed_us,
                    fb_sha256: sha,
                    detail,
                });
                let _ = client.bo_free(rt_tok.id);
                let _ = client.bo_free(shader_tok.id);
                let _ = client.session_close();
            }
        }
    }

    if let Ok(ctrs) = client.query_counters() {
        rep.counters_after = ctrs;
    }
    rep.all_passed = rep.cases.len() == 3 && rep.cases.iter().all(|c| c.class.is_pass());
    rep
}

/// Build a configurable Sysmem 3D bisection probe (`use_vs_tri`, `num_draws`).
/// `chip_id` (0 = Adreno 740) only picks the FS threadsize that chip's compiler reflects.
pub fn build_sysmem_probe_batch(
    batch_id: u64,
    as_gen: u64,
    shader_tok: NmResourceToken,
    shader_va: u64,
    rt_tok: NmResourceToken,
    rt_va: u64,
    use_vs_tri: bool,
    num_draws: u32,
    chip_id: u32,
) -> Result<Vec<u8>, String> {
    let width = 256u32;
    let height = 256u32;
    let reg = register_smoke_resources(
        as_gen, shader_tok, shader_va, rt_tok, rt_va, width, height, false,
    )?;
    let mut cache = CacheOwnershipTracker::default();
    let mut plan = CommandPlan::new(batch_id, BackendKind::LinuxMsm, 0, 0);
    plan.set_chip_id(emit_chip(chip_id));
    let clear_blue = [
        0.0f32.to_bits(),
        0.0f32.to_bits(),
        1.0f32.to_bits(),
        1.0f32.to_bits(),
    ];
    let rp = RenderPassDescriptor::sysmem_single_color(
        rt_tok,
        width,
        height,
        LoadAction::Clear,
        clear_blue,
    );
    plan.begin_render_pass_with_desc(rp, false)
        .map_err(|e| format!("begin_render_pass_with_desc: {e:?}"))?;
    let (vs_off, vs_out, imm) = if use_vs_tri {
        (OFF_VS_TRI, 0x0000_0f03, words_to_le_bytes(&SMOKE_VS_TRI_IMM))
    } else {
        (OFF_VS_BOX_TRI, 0x0000_0f02, words_to_le_bytes(&SMOKE_VS_BOX_TRI_IMM))
    };
    let fs_offs = [OFF_FS_RED, OFF_FS_GREEN, OFF_FS_YELLOW];
    for d in 0..num_draws {
        let pso = make_smoke_pso(shader_tok, vs_off, vs_out, fs_offs[(d as usize) % 3], chip_id);
        plan.bind_render_pipeline(pso)
            .map_err(|e| format!("bind_render_pipeline: {e:?}"))?;
        plan.set_viewport_and_scissor(
            ViewportRect {
                origin_x: 0.0,
                origin_y: 0.0,
                width: width as f32,
                height: height as f32,
                znear: 0.0,
                zfar: 1.0,
            },
            ScissorRect {
                x: 0,
                y: 0,
                width,
                height,
            },
            0,
        )
        .map_err(|e| format!("set_viewport_and_scissor: {e:?}"))?;
        plan.set_graphics_constants(0, 1, imm.clone())
            .map_err(|e| format!("set_graphics_constants: {e:?}"))?;
        plan.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0)
            .map_err(|e| format!("draw_primitives: {e:?}"))?;
    }
    plan.end_render_pass()
        .map_err(|e| format!("end_render_pass: {e:?}"))?;
    let frozen = plan
        .freeze_to_batch(&reg, &mut cache, 0)
        .map_err(|e| format!("freeze_to_batch: {e:?}"))?;
    Ok(frozen.batch_bytes)
}

/// Run 3 isolated Sysmem 3D probes to bisect 2nd-submit vs VS shader vs multi-draw in one shot.
pub fn run_rpc_bisect_sysmem(addr: &str, timeout: Duration) -> Smoke3dSuiteReport {
    let mut rep = Smoke3dSuiteReport {
        chip_id: 0,
        gmem_bytes: 0,
        gmem_base: 0,
        all_passed: false,
        cases: Vec::new(),
        counters_after: String::new(),
        coredump_excerpt: String::new(),
    };
    let mut client = match NmrpClient::connect(addr, timeout) {
        Ok(c) => c,
        Err(e) => {
            let (cls, detail) = classify_rpc_err(&e);
            rep.cases.push(Smoke3dCaseOutcome {
                name: "connect".into(),
                class: cls,
                ib_segments: 0,
                ib_words: 0,
                elapsed_us: 0,
                fb_sha256: String::new(),
                detail,
            });
            return rep;
        }
    };
    if let Ok(hi) = client.hello() {
        rep.chip_id = hi.chip_id;
        rep.gmem_bytes = hi.gmem_bytes;
        rep.gmem_base = hi.gmem_base;
    }
    let rt256_bytes: usize = 256 * 256 * 4;
    let probes: [(&str, bool, u32, u32); 3] = [
        ("probe_s1_box_tri_2x_same_session", false, 1, 2),
        ("probe_s2_vs_tri_1draw_fresh", true, 1, 1),
        ("probe_s3_box_tri_12draws_fresh", false, 12, 1),
    ];
    for (idx, (name, use_vs_tri, num_draws, submits)) in probes.into_iter().enumerate() {
        let (_, as_gen) = match client.session_open() {
            Ok(v) => v,
            Err(e) => {
                let (cls, detail) = classify_rpc_err(&e);
                rep.cases.push(Smoke3dCaseOutcome {
                    name: name.into(),
                    class: cls,
                    ib_segments: 0,
                    ib_words: 0,
                    elapsed_us: 0,
                    fb_sha256: String::new(),
                    detail,
                });
                let _ = client.reset_gpu_context();
                continue;
            }
        };
        let s_alloc = client.bo_alloc(SHADER_BO_BYTES, 4096, 0, CoherencyMode::NonCoherent as u32);
        let r_alloc = client.bo_alloc(rt256_bytes as u64, 4096, 0, CoherencyMode::NonCoherent as u32);
        let ((shader_tok, shader_addr), (rt_tok, rt_addr)) = match (s_alloc, r_alloc) {
            (Ok(s), Ok(r)) => (s, r),
            (Err(e), _) | (_, Err(e)) => {
                let (cls, detail) = classify_rpc_err(&e);
                rep.cases.push(Smoke3dCaseOutcome {
                    name: name.into(),
                    class: cls,
                    ib_segments: 0,
                    ib_words: 0,
                    elapsed_us: 0,
                    fb_sha256: String::new(),
                    detail,
                });
                let _ = client.reset_gpu_context();
                continue;
            }
        };
        let _ = client.bo_write(shader_tok.id, 0, &pack_shader_bo_image(rep.chip_id));
        let mut total_us = 0u32;
        let mut last_words = 0usize;
        let mut last_segs = 0usize;
        let mut failed: Option<(TestResultClass, String)> = None;
        for sub_i in 0..submits {
            let batch = match build_sysmem_probe_batch(
                ((idx as u64) * 10) + u64::from(sub_i) + 1,
                as_gen,
                shader_tok,
                shader_addr.va,
                rt_tok,
                rt_addr.va,
                use_vs_tri,
                num_draws,
                rep.chip_id,
            ) {
                Ok(b) => b,
                Err(d) => {
                    failed = Some((TestResultClass::Fault, d));
                    break;
                }
            };
            let em = match emit_batch_to_ibs(&batch, as_gen, live_rd_path(name).as_deref(), rep.chip_id) {
                Ok(e) => e,
                Err(d) => {
                    failed = Some((TestResultClass::Fault, d));
                    break;
                }
            };
            last_words = em.total_words;
            last_segs = em.segments.len();
            let slices: Vec<&[u32]> = em.segments.iter().map(|v| v.as_slice()).collect();
            let bo_refs = [shader_tok.id, rt_tok.id];
            match client.submit_ibs(&slices, &bo_refs, 5000) {
                Ok(r) => total_us = total_us.saturating_add(r.elapsed_us),
                Err(e) => {
                    failed = Some(classify_rpc_err(&e));
                    break;
                }
            }
        }
        if let Some((cls, detail)) = failed {
            rep.cases.push(Smoke3dCaseOutcome {
                name: name.into(),
                class: cls,
                ib_segments: last_segs,
                ib_words: last_words,
                elapsed_us: total_us,
                fb_sha256: String::new(),
                detail,
            });
            let _ = client.reset_gpu_context();
        } else {
            let fb = client.bo_read(rt_tok.id, 0, rt256_bytes).unwrap_or_default();
            let sha = sha256_hex(&fb);
            rep.cases.push(Smoke3dCaseOutcome {
                name: name.into(),
                class: TestResultClass::Pass,
                ib_segments: last_segs,
                ib_words: last_words,
                elapsed_us: total_us,
                fb_sha256: sha,
                detail: format!("{name} passed ({submits} submit(s) x {num_draws} draw(s), 0 hangs)"),
            });
            let _ = client.bo_free(rt_tok.id);
            let _ = client.bo_free(shader_tok.id);
            let _ = client.session_close();
        }
    }
    if let Ok(ctrs) = client.query_counters() {
        rep.counters_after = ctrs;
    }
    rep.all_passed = rep.cases.len() == 3 && rep.cases.iter().all(|c| c.class.is_pass());
    rep
}

#[cfg(test)]
mod tests {
    use super::*;
    use native_metal_schema::{ResourceKind, ADRENO750_CHIP_ID, ADRENO830_CHIP_ID};
    use std::path::Path;
    use std::process::Command;

    #[test]
    fn offline_smoke_3d_batches_emit_run4_br_preamble_and_decode_via_cffdump() {
        let shader_tok = NmResourceToken {
            id: 1,
            generation: 1,
            kind: ResourceKind::Buffer as u16,
            flags: 0,
        };
        let rt_tok = NmResourceToken {
            id: 2,
            generation: 1,
            kind: ResourceKind::Texture2D as u16,
            flags: 0,
        };
        let shader_va = 0x1_0010_0000u64;
        let rt_va = 0x1_0020_0000u64;

        let b1 = build_box_tri_batch(1, 1, shader_tok, shader_va, rt_tok, rt_va, 256, 256, RenderMode::Sysmem, 0).unwrap();
        let b2 = build_box_tri_batch(2, 1, shader_tok, shader_va, rt_tok, rt_va, 256, 256, RenderMode::Gmem, 0).unwrap();
        let b3 = build_box_tri_batch(3, 1, shader_tok, shader_va, rt_tok, rt_va, 1024, 1024, RenderMode::Gmem, 0).unwrap();
        let b4 = build_multidraw_3k_batch(4, 1, shader_tok, shader_va, rt_tok, rt_va, 0).unwrap();
        let bp1 = build_gmem_probe_batch(5, 1, shader_tok, shader_va, rt_tok, rt_va, LoadAction::Clear, false, StoreAction::Store, 0).unwrap();
        let bp2 = build_gmem_probe_batch(6, 1, shader_tok, shader_va, rt_tok, rt_va, LoadAction::DontCare, true, StoreAction::Store, 0).unwrap();
        let bp3 = build_gmem_probe_batch(7, 1, shader_tok, shader_va, rt_tok, rt_va, LoadAction::Clear, true, StoreAction::DontCare, 0).unwrap();
        let bs1 = build_sysmem_probe_batch(8, 1, shader_tok, shader_va, rt_tok, rt_va, false, 1, 0).unwrap();
        let bs2 = build_sysmem_probe_batch(9, 1, shader_tok, shader_va, rt_tok, rt_va, true, 1, 0).unwrap();
        let bs3 = build_sysmem_probe_batch(10, 1, shader_tok, shader_va, rt_tok, rt_va, false, 12, 0).unwrap();

        let td = std::env::temp_dir().join(format!("nm_smoke3d_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&td);
        let cffdump: Option<std::path::PathBuf> = std::env::var_os("NM_CFFDUMP")
            .or_else(|| std::env::var_os("CFFDUMP"))
            .map(std::path::PathBuf::from)
            .or_else(|| {
                Path::new(env!("CARGO_MANIFEST_DIR"))
                    .ancestors()
                    .take(6)
                    .map(|p| p.join("sheng-gpu-golden-capture/tools/cffdump"))
                    .find(|p| p.is_file())
            });

        let cases = [
            ("case1_sysmem_256", b1, 100usize, Some("RM6_DIRECT_RENDER")),
            ("case2_gmem_256", b2, 100usize, Some("RM6_BIN_RENDER_START")),
            ("case3_gmem_1024", b3, 400usize, Some("RM6_BIN_RENDER_START")),
            ("case4_multidraw_3k", b4, 2800usize, Some("RM6_DIRECT_RENDER")),
            ("probe1_clear_store", bp1, 100usize, Some("BLIT_EVENT_CLEAR")),
            ("probe2_draw_store", bp2, 100usize, Some("BLIT_EVENT_STORE")),
            ("probe3_clear_draw", bp3, 100usize, Some("RM6_BIN_RENDER_START")),
            ("probe_s1_box_tri", bs1, 100usize, Some("RM6_DIRECT_RENDER")),
            ("probe_s2_vs_tri_1", bs2, 100usize, Some("RM6_DIRECT_RENDER")),
            ("probe_s3_box_tri_12", bs3, 2800usize, Some("RM6_DIRECT_RENDER")),
        ];

        for (name, bytes, min_words, req_tok) in cases {
            let rd = td.join(format!("{name}.rd"));
            let em = emit_batch_to_ibs(&bytes, 1, Some(&rd), ADRENO740_CHIP_ID).unwrap();
            assert_eq!(em.segments.len(), 1, "{name}: expected single IB1 segment");
            assert!(
                em.total_words >= min_words,
                "{name}: expected >= {min_words} words, got {}",
                em.total_words
            );
            // Word 0..3 MUST be CP_SET_MODE(0) + CP_THREAD_CONTROL(BOTH) before A740 static init,
            // followed by CP_THREAD_CONTROL(BR | CONCURRENT_BIN_DISABLE) at end of static init (A-P0.3)!
            let seg = &em.segments[0];
            assert_eq!(seg[1], 0x0000_0000, "{name}: CP_SET_MODE payload must be 0");
            assert_eq!(
                seg[3], 0x0000_0003,
                "{name}: initial CP_THREAD_CONTROL payload must be CP_SET_THREAD_BOTH (0x00000003)"
            );
            assert!(
                seg.contains(&0x0800_0001),
                "{name}: static init must emit CP_SET_THREAD_BR | CONCURRENT_BIN_DISABLE (0x08000001)"
            );
            if let Some(cffdump) = cffdump.as_deref().filter(|p| p.is_file()) {
                let mut cmd = Command::new(cffdump);
                if std::env::var_os("RNN_PATH").is_none() {
                    let rnn_xml = Path::new(env!("CARGO_MANIFEST_DIR"))
                        .join("../../cpp/pm4-a740/third_party/mesa-registers/xml");
                    if rnn_xml.is_dir() {
                        cmd.env("RNN_PATH", rnn_xml);
                    }
                }
                let out = cmd
                    .args(["--no-color", rd.to_str().unwrap()])
                    .output()
                    .expect("invoke cffdump");
                assert!(out.status.success(), "{name}: cffdump failed");
                let text = String::from_utf8_lossy(&out.stdout);
                assert!(text.contains("CP_SET_MODE"), "{name}: missing CP_SET_MODE");
                assert!(
                    text.contains("CP_SET_THREAD_BR | CONCURRENT_BIN_DISABLE"),
                    "{name}: missing BR|CONCURRENT_BIN_DISABLE"
                );
                assert!(text.contains("RB_CCU_CNTL"), "{name}: missing A740 3D static init");
                if let Some(tok) = req_tok {
                    assert!(text.contains(tok), "{name}: missing {tok}");
                }
                if name == "case3_gmem_1024" {
                    let tile_count = text.matches("RM6_BIN_RENDER_START").count();
                    assert!(
                        tile_count >= 2,
                        "case3_gmem_1024 MUST force multi-tile GMEM binning (>=2 tiles), got {tile_count}"
                    );
                }
            }
        }
        let _ = std::fs::remove_dir_all(&td);
    }

    /// A runner's HELLO is accepted for exactly the chips the linked pm4 emitter drives.
    #[test]
    fn hello_accepts_exactly_the_chips_the_linked_emitter_drives() {
        assert!(hello_chip_unsupported(ADRENO740_CHIP_ID).is_none());
        assert!(hello_chip_unsupported(ADRENO750_CHIP_ID).is_none());
        assert_eq!(hello_chip_unsupported(ADRENO830_CHIP_ID).is_none(), cfg!(nm_pm4_a8xx));
        let other = hello_chip_unsupported(0x1234_5678).expect("unknown chip is refused");
        assert_eq!(other.class, TestResultClass::Unsupported);
        assert!(other.detail.contains("0x12345678"), "{}", other.detail);
        assert_eq!(emit_chip(0), ADRENO740_CHIP_ID);
        assert_eq!(emit_chip(ADRENO830_CHIP_ID), ADRENO830_CHIP_ID);
    }

    /// An Adreno 8xx runner gets the gen8-scheduled fullscreen-triangle VS; A7xx keeps the original.
    #[test]
    fn shader_bo_uses_gen8_variants_only_on_adreno8xx() {
        let vs = |chip| pack_shader_bo_image(chip)[OFF_VS_TRI as usize..][..128].to_vec();
        assert_eq!(vs(0), SMOKE_VS_TRI_IR3);
        assert_eq!(vs(ADRENO740_CHIP_ID), SMOKE_VS_TRI_IR3);
        assert_eq!(vs(ADRENO750_CHIP_ID), SMOKE_VS_TRI_IR3);
        assert_eq!(vs(ADRENO830_CHIP_ID), SMOKE_VS_TRI_IR3_A830.to_vec());
        assert_ne!(SMOKE_VS_TRI_IR3_A830, &SMOKE_VS_TRI_IR3);
        // SP_VS_INSTR_SIZE stays 1 for both builds.
        assert_eq!(ir3_instrlen(&SMOKE_VS_TRI_IR3), 1);
        assert_eq!(ir3_instrlen(SMOKE_VS_TRI_IR3_A830), 1);
        let other = |chip| pack_shader_bo_image(chip)[OFF_VS_BOX_TRI as usize..][..128].to_vec();
        assert_eq!(other(ADRENO830_CHIP_ID), other(ADRENO740_CHIP_ID));
    }

    /// An `NM_PM4_ENABLE_A8XX=1` harness emits every smoke batch the erhai lab will run for the
    /// Adreno 830, with its own register layout rather than the A740 stream.
    #[cfg(nm_pm4_a8xx)]
    #[test]
    fn offline_smoke_3d_batches_emit_for_adreno830() {
        let shader_tok = NmResourceToken { id: 1, generation: 1, kind: ResourceKind::Buffer as u16, flags: 0 };
        let rt_tok = NmResourceToken { id: 2, generation: 1, kind: ResourceKind::Texture2D as u16, flags: 0 };
        let (shader_va, rt_va) = (0x1_0010_0000u64, 0x1_0020_0000u64);
        // Each chip gets the batch its own compiler reflection implies (`make_smoke_pso`); the bool
        // says whether the case binds a pipeline (`probe1_clear_store` only clears).
        let cases = |chip: u32| [
            ("case1_sysmem_256", true,
             build_box_tri_batch(1, 1, shader_tok, shader_va, rt_tok, rt_va, 256, 256, RenderMode::Sysmem, chip).unwrap()),
            ("case2_gmem_256", true,
             build_box_tri_batch(2, 1, shader_tok, shader_va, rt_tok, rt_va, 256, 256, RenderMode::Gmem, chip).unwrap()),
            ("case3_gmem_1024", true,
             build_box_tri_batch(3, 1, shader_tok, shader_va, rt_tok, rt_va, 1024, 1024, RenderMode::Gmem, chip).unwrap()),
            ("case4_multidraw_3k", true,
             build_multidraw_3k_batch(4, 1, shader_tok, shader_va, rt_tok, rt_va, chip).unwrap()),
            ("probe1_clear_store", false,
             build_gmem_probe_batch(5, 1, shader_tok, shader_va, rt_tok, rt_va, LoadAction::Clear, false,
                                    StoreAction::Store, chip).unwrap()),
            ("probe_s1_box_tri", true,
             build_sysmem_probe_batch(8, 1, shader_tok, shader_va, rt_tok, rt_va, false, 1, chip).unwrap()),
        ];
        let td = std::env::temp_dir().join(format!("nm_smoke3d_a830_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&td);
        let cffdump = std::env::var_os("NM_CFFDUMP").map(std::path::PathBuf::from).filter(|p| p.is_file());
        for ((name, binds_pso, bytes), (_, _, a740_bytes)) in cases(ADRENO830_CHIP_ID).into_iter().zip(cases(0)) {
            let rd = td.join(format!("{name}.rd"));
            let a830 = emit_batch_to_ibs(&bytes, 1, Some(&rd), ADRENO830_CHIP_ID)
                .unwrap_or_else(|e| panic!("{name}: A830 emission failed: {e}"));
            let a740 = emit_batch_to_ibs(&a740_bytes, 1, None, ADRENO740_CHIP_ID).unwrap();
            // The A7xx batch carries a THREAD128 FS, which gen8 cannot run: refused, never emitted.
            if binds_pso {
                assert!(emit_batch_to_ibs(&a740_bytes, 1, None, ADRENO830_CHIP_ID).is_err(),
                        "{name}: A830 must refuse a THREAD128 FS");
            }
            assert!(!a830.segments.is_empty() && a830.total_words >= 100, "{name}: {} words", a830.total_words);
            assert_ne!(a830.segments, a740.segments, "{name}: A830 stream must not be the A740 one");
            if let Some(cffdump) = cffdump.as_deref() {
                let out = Command::new(cffdump).args(["--no-color", rd.to_str().unwrap()]).output().unwrap();
                let text = String::from_utf8_lossy(&out.stdout);
                assert!(out.status.success(), "{name}: cffdump failed");
                assert!(text.contains("CP_SET_MODE"), "{name}: cffdump did not decode the A830 stream");
            }
        }
        let _ = std::fs::remove_dir_all(&td);
    }
}
