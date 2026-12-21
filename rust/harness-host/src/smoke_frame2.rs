// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Live Adreno 740 (`0x43050a01`) Frame #2 WindowServer / QuartzCore + Audit v6 feature stress suite
//! (`nm-harness --rpc-smoke-frame2 <host:port>`).
//!
//! Exercises EVERY Stage B Frame #2 & Audit v6 (`#362`) hardware path not covered by `--rpc-smoke-3d`:
//!   1. `f2_case1_vfd_dma_indexed_varying`         — VFD (`UNK30=1`, PKT4) + U16 DMA indexed draw
//!                                                   (`MAX_INDICES=6`) + VPC varyings + `bary.f (ei)`.
//!   2. `f2_case2_bindless_ubo_tex_prefetch`       — Real `shps/ldc.4.k.imm.base1/sam.base1/shpe`
//!                                                   preamble + `SP_GFX_BINDLESS_BASE[1]` (UBO +
//!                                                   2D texture + sampler) + `SP_PS_INITIAL_TEX_LOAD`
//!                                                   (`COUNT=1, ENDOFQUAD=1, BINDLESS=1`).
//!   3. `f2_case3_eoq_count0_latez_kill`           — `SP_PS_INITIAL_TEX_LOAD_CNTL(COUNT=0, ENDOFQUAD=1)`
//!                                                   + `A6XX_LATE_Z` (`FORCE_LATE_Z`) + `kill p0.x`.
//!   4. `f2_case4_display_3048x2032_sysmem_prefetch` — Full `sheng` 3K display (`3048x2032`, padded
//!                                                   `stride=12288`) Sysmem with VFD + DMA + bindless
//!                                                   UBO/Tex/Sampler + prefetch.
//!   5. `f2_case5_display_3048x2032_gmem_prefetch` — Full `sheng` 3K display (`3048x2032`, `stride=12288`)
//!                                                   multi-tile GMEM with VFD + DMA + bindless + prefetch.
//!   6. `f2_case6_quartzcore_pntc_bary_v6`         — `air-to-nir-v6` (`B1-P0.1`) `[[point_size]]` +
//!                                                   `[[point_coord]]` (`VPC_VARYING_REPLACE_MODE`) +
//!                                                   `bary.f` (`fs_ij_regid[0]=0x0`, `COUNT=0|ENDOFQUAD`).
//!   7. `f2_case7_fs_full16_thread64`              — `A-P0.1` `full=23` `THREAD64` FS (`SP_PS_CNTL_0` &
//!                                                   `SP_PS_WAVE_CNTL` both `THREAD64`, never `THREAD128`).
//!   8. `f2_case8_pvtmem_spill`                    — `A-P0.2`/`B2-P0.3` real `stp`/`ldp` FS spill
//!                                                   (`1024B/fiber`, `4 MiB/SP`, `24 MiB` BO via `ext2`).
//!   9. `f2_case9_long_cs_instrlen_gt127_indirect_tail` — `A-P0.3` compute-first IB1 preamble + `A-P0.4`
//!                                                   `instrlen=192 > 127` icache-miss errata (`DEBUG_LABEL`)
//!                                                   + `A-P0.5` misaligned 12B indirect CS tail staging.
//!  10. `f2_case10_display_3048x2032_gmem_bottom_row` — `A-P1` `3048x2032` fullscreen GMEM verifying
//!                                                   `BINH <= 2016 && BINH % 32 == 0` + bottom row `y=2024`.
//!  11. `f2_case11_half4_vs_io_color`             — `air-to-nir-v8` `half4` VS input/output + flat FS.
//!  12. `f2_case12_tristrip_prim_restart_u16`     — `#546` Bug 1a: U16 indexed `TRIANGLE_STRIP` with
//!                                                   `0xFFFF` HW primitive restart (`PC_RESTART_INDEX`,
//!                                                   `PC_CNTL/VPC_PC_CNTL.PRIMITIVE_RESTART`) separating
//!                                                   two disjoint quads with zero diagonal stitch.
//!  13. `f2_case13_gmem_multitile_stencil_reset`  — `#546` Bug 2: multi-tile `1536x1536` `BGRA8` +
//!                                                   `TILE6_3` `Stencil8` GMEM pass where Draw #1 relies on
//!                                                   Metal default disabled stencil and Draw #2 enables
//!                                                   `STENCIL_ENABLE | NOTEQUAL | REF=0`, proving Tile `ty>=1`
//!                                                   resets default stencil before replaying Draw #1.
//!  14. `f2_case14_cs_ssbo_8bit_v9`               — `#546` Bug 3 (`air-to-nir-v9`): live compute dispatch
//!                                                   of 8-bit/align-1 SSBO load+store on an odd 63-byte
//!                                                   buffer (`ldib.b.untyped.1d.u16` + `atomic.b.{and,or}`),
//!                                                   verifying all 63 bytes + untouched byte 63 sentinel.
//!
//! All shaders were compiled from Metal source (`xcrun -sdk macosx metal`) through
//! `NativeMetal/cpp/air-to-nir` (`--fs-desc-set-1`) + Mesa `85fda3b36405` `ir3` and verified with
//! `ir3-disasm -c 43050a01`. Zero `m2v`, zero `libLLVM`, zero Turnip runtime.

use std::time::Duration;

use metal_plan::{
    compute_tiled63_layout, CacheOwnershipTracker, CommandPlan, ComputePipelineReflectionPayload,
    DepthStencilState, MemoryLimits, RenderPassAttachment, RenderPassDescriptor,
    RenderPipelineState, ResourceRegistry, ScissorRect, VertexAttributeSpec,
    VertexBufferBindingSpec, ViewportRect,
};
use native_metal_schema::{
    attachment_flags, batch_flags, linkage_flags, visibility_flags, BackendKind, BlendFactor,
    BlendOp, CoherencyMode, CompareFunc, CullMode, ImageLayout, IndexType, LoadAction,
    NmFsPrefetchCmd, NmFsPrefetchPayload, NmGpuAddress, NmRenderPipelineExt2Payload,
    NmRenderPipelineLinkageExtPayload, NmResourceDescriptor, NmResourceToken, NmVisibilityContract,
    PixelFormat, PrimitiveType, RenderMode, StoreAction, TestResultClass, VertexFormat,
};

use crate::rpc_client::NmrpClient;
use crate::sha256::sha256_hex;
use crate::smoke_3d::{
    classify_rpc_err, emit_batch_to_ibs, hello_chip_unsupported, Smoke3dCaseOutcome,
    Smoke3dSuiteReport,
};

const F2_SHADER_BO_BYTES: u64 = 32768;
const OFF_F2_VS_VFD_VAR: u64 = 0x0000;
const OFF_F2_FS_VAR_BARY: u64 = 0x0100;
const OFF_F2_FS_TEX_UBO_PREFETCH: u64 = 0x0200;
const OFF_F2_FS_DISCARD_LATEZ: u64 = 0x0300;
const OFF_F2_V6_VS_PNTC: u64 = 0x0400;
const OFF_F2_V6_FS_PNTC: u64 = 0x0500;
const OFF_F2_FS_FULL16_THREAD64: u64 = 0x0600;
const OFF_F2_FS_PVTMEM_SPILL: u64 = 0x0C00;
const OFF_F2_CS_LONG_GT127: u64 = 0x1400;
const OFF_F2_V8_VS_HALF4_IO: u64 = 0x7800;
const OFF_F2_V8_FS_HALF4_IO: u64 = 0x7900;
const OFF_F2_V9_CS_SSBO8: u64 = 0x7A00;

const F2_V6_VS_PNTC_IR3: &[u8] = include_bytes!("../assets/frame2_v6/f2_v6_vs_pntc.ir3.bin");
const F2_V6_FS_PNTC_IR3: &[u8] = include_bytes!("../assets/frame2_v6/f2_v6_fs_pntc.ir3.bin");
const F2_FS_FULL16_THREAD64_IR3: &[u8] =
    include_bytes!("../assets/frame2_v6/f2_fs_full16_thread64.ir3.bin");
const F2_FS_PVTMEM_SPILL_IR3: &[u8] =
    include_bytes!("../assets/frame2_v6/f2_fs_pvtmem_spill.ir3.bin");
const F2_CS_LONG_GT127_IR3: &[u8] =
    include_bytes!("../assets/frame2_v6/f2_cs_long_instrlen_gt127.ir3.bin");
const F2_V8_VS_HALF4_IO_IR3: &[u8] =
    include_bytes!("../assets/frame2_v8/f2_v8_vs_half4_io.ir3.bin");
const F2_V8_FS_HALF4_IO_IR3: &[u8] =
    include_bytes!("../assets/frame2_v8/f2_v8_fs_half4_io.ir3.bin");
const F2_V9_CS_SSBO8_IR3: &[u8] =
    include_bytes!("../assets/frame2_v9/f2_v9_cs_ssbo8.ir3.bin");

// Adreno 8xx variants of the frame2 shaders that were scheduled for gen7: the same instructions
// and registers plus the delay slots gen8 needs (`tools/ir3_gen8_delays.py fix`; Mesa ir3 uses
// alu_to_alu 3 / non_alu 6 on gen8 against 2 / 5 on gen7). Each keeps its A7xx size, so the
// shader BO offsets hold for both; instrlen is derived from the binary in use because the
// added nops can push `end` into another 16-instruction unit (full16 9 -> 10, pvtmem 8 -> 9).
const F2_FS_TEX_UBO_PREFETCH_IR3_A830: &[u8; 256] =
    include_bytes!("../assets/a830/f2_fs_tex_ubo_prefetch.ir3.bin");
const F2_FS_DISCARD_LATEZ_IR3_A830: &[u8; 128] =
    include_bytes!("../assets/a830/f2_fs_discard_latez.ir3.bin");
const F2_V6_FS_PNTC_IR3_A830: &[u8] = include_bytes!("../assets/a830/f2_v6_fs_pntc.ir3.bin");
const F2_FS_FULL16_THREAD64_IR3_A830: &[u8] =
    include_bytes!("../assets/a830/f2_fs_full16_thread64.ir3.bin");
const F2_FS_PVTMEM_SPILL_IR3_A830: &[u8] =
    include_bytes!("../assets/a830/f2_fs_pvtmem_spill.ir3.bin");
const F2_CS_LONG_GT127_IR3_A830: &[u8] =
    include_bytes!("../assets/a830/f2_cs_long_instrlen_gt127.ir3.bin");
const F2_V9_CS_SSBO8_IR3_A830: &[u8] = include_bytes!("../assets/a830/f2_v9_cs_ssbo8.ir3.bin");

const F2_VTX_BO_BYTES: u64 = 4096;
const F2_IDX_BO_BYTES: u64 = 4096;
const F2_IDX_ACTIVE_BYTES: u64 = 12; // 6 * u16 -> MAX_INDICES = 6
const F2_IDX_TRISTRIP_RESTART_BYTES: u64 = 18; // 9 * u16 -> MAX_INDICES = 9 (4 + 0xFFFF + 4)
const F2_UBO_BO_BYTES: u64 = 4096;
const F2_TEX_W: u32 = 64;
const F2_TEX_H: u32 = 64;
const F2_TEX_STRIDE: u32 = F2_TEX_W * 4; // 256B (64B-aligned)
const F2_TEX_BO_BYTES: u64 = (F2_TEX_STRIDE as u64) * (F2_TEX_H as u64); // 16384B
const F2_BINDLESS_BO_BYTES: u64 = 16384; // 200+ 64B slots
const F2_PVTMEM_PER_ITEM: u32 = 1024;
const F2_PVTMEM_PER_SP: u32 = 4 * 1024 * 1024; // align_up(1024 * 4096, 4096)
const F2_PVTMEM_BO_BYTES: u64 = 6 * (F2_PVTMEM_PER_SP as u64); // 24 MiB across 6 SPs
const F2_CS_ELEMS: usize = 64;
const F2_CS_INDIRECT_TAIL_OFF: u64 = 4084; // 12B tail at end of 4096B BO, misaligned for SS6_INDIRECT!
const F2_SSBO8_BYTES: usize = 63; // odd non-4B-multiple byte buffer for air-to-nir-v9 8-bit SSBO RMW test
const F2_SSBO8_SENTINEL: u8 = 0xEE;

const DISPLAY_W: u32 = 3048;
const DISPLAY_H: u32 = 2032;
const DISPLAY_STRIDE: u32 = 12288; // 256B-aligned sheng IOSurface scanout pitch
const DISPLAY_BYTES: u64 = (DISPLAY_STRIDE as u64) * (DISPLAY_H as u64); // 24,969,216 B

const STENCIL_GMEM_W: u32 = 1536;
const STENCIL_GMEM_H: u32 = 1536;
const STENCIL_GMEM_STRIDE: u32 = STENCIL_GMEM_W * 4; // 6144B (256B-aligned)
const STENCIL_GMEM_BYTES: u64 = (STENCIL_GMEM_STRIDE as u64) * (STENCIL_GMEM_H as u64); // 9,437,184 B

const BGRA_BLUE: [u8; 4] = [255, 0, 0, 255];
const BGRA_VARYING_GREEN: [u8; 4] = [64, 255, 0, 255]; // RGBA(0.0, 1.0, 0.25, 1.0)
const BGRA_ORANGE: [u8; 4] = [0, 128, 255, 255]; // RGBA(1.0, 0.5, 0.0, 1.0)
const BGRA_TEX_TINTED: [u8; 4] = [51, 128, 128, 255]; // tex(1.0,0.5,0.8,1.0) * tint(0.5,1.0,0.25,1.0)
const BGRA_FULL16_OUT: [u8; 4] = [64, 230, 191, 255]; // RGBA(15/20=0.75, 18/20=0.90, 0.25, 1.0)
const BGRA_PVTMEM_OUT: [u8; 4] = [64, 223, 191, 255]; // RGBA(48/64=0.75, 56/64=0.875, 0.25, 1.0)
const BGRA_V8_HALF4_OUT: [u8; 4] = [64, 255, 191, 255]; // smooth(0.5,0.5,0.25,1.0)+flat(0.25,0.5,0,0) = RGBA(0.75,1.0,0.25,1.0)

/// `f2_vs_vfd_var`: VFD passthrough (`pos` @ r0.xyzw, `col` @ r1.xyzw, `uv` @ r2.xy).
/// Reflection: instrlen=1, constlen=8, full_fp=3, half_fp=0, bstack=0, vtx_id=0xfc, inst_id=0xfc.
/// Linkage: out0=col(r1.xyzw -> loc 0), out1=uv(r2.xy -> loc 4), out2=pos(r0.xyzw -> loc 6),
///          vpc_stride=10, pos_loc=6, num_nonpos_var=6.
const F2_VS_VFD_VAR_IR3: [u8; 128] = [
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];

/// `f2_fs_var_bary`: `(rpt3)bary.f (ei)r0.z, (r)0, (last)r0.x; end`.
/// Reflection: instrlen=1, constlen=4, full_fp=2, half_fp=0, bstack=0, sysval=2,
///             ij[0]=0x0, mrt0=0x2, total_in=4, varmask=[0xf,0,0,0].
const F2_FS_VAR_BARY_IR3: [u8; 128] = [
    0x00, 0x20, 0x00, 0x04, 0x02, 0x8b, 0x30, 0x47, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];

/// `f2_fs_tex_ubo_prefetch`: exact WindowServer/QuartzCore Frame #2 shader pattern:
///   `shps #l9; getone #l9; ldc.4.k.imm.base1 c[0], 0, 0; sam.base1 r63.x, r48.x, t#32, a1.x;
///    (sy)(ss)shpe; (jp)(eogm)nop; bary.f (ei)r63.x, 0, (last)r0.x;
///    (sy)(rpt3)mul.f r1.z, (last)(r)r0.z, (r)c0.x; end`.
/// Reflection: instrlen=1, constlen=4, full_fp=3, half_fp=0, bstack=2, sysval=2,
///             ij[0]=0x0, mrt0=0x6, total_in=6, varmask=[0x30,0,0,0],
///             EARLY_PREAMBLE | THREAD128 | NEED_PIXLOD | PREFETCH_END_OF_QUAD,
///             prefetch: count=1, eoq=1, src=4, bindless=1, base=1, sbid=160, tbid=32, dst=2, wm=0xf.
const F2_FS_TEX_UBO_PREFETCH_IR3: [u8; 256] = [
    0x09, 0x00, 0x00, 0x00, 0x00, 0x00, 0x82, 0x03, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x82, 0x02,
    0x00, 0x00, 0x00, 0x00, 0xf5, 0x88, 0x48, 0x20, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00,
    0x02, 0x81, 0xc7, 0x00, 0x03, 0x00, 0x36, 0xc0, 0x01, 0x05, 0x00, 0x00, 0xf5, 0x98, 0x48, 0x20,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x81, 0x01, 0x00, 0xe4, 0xfc, 0x9f, 0xc8, 0xa0,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x02, 0x14, 0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x08,
    0x00, 0x20, 0x00, 0x04, 0xfc, 0x80, 0x30, 0x47, 0x02, 0x04, 0x00, 0x10, 0x06, 0x0b, 0x78, 0x50,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];

/// `f2_fs_discard_latez`: discards fragments with `uv.x < 0.5`, else outputs `col`.
/// Reflection: instrlen=1, constlen=4, full_fp=2, half_fp=0, bstack=2, sysval=2,
///             ij[0]=0x0, mrt0=0x3, total_in=5, varmask=[0x1f,0,0,0], FORCE_LATE_Z.
const F2_FS_DISCARD_LATEZ_IR3: [u8; 128] = [
    0x04, 0x20, 0x00, 0x00, 0x02, 0x00, 0x30, 0x47, 0x00, 0x20, 0x00, 0x04, 0x03, 0x8b, 0x30, 0x47,
    0x02, 0x04, 0x01, 0x28, 0xf8, 0x08, 0xb8, 0x40, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00,
    0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x90, 0x00, 0x01, 0x20, 0x00, 0x10, 0xf4, 0x00, 0xa5, 0x42,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x80, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0b,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];

#[repr(C)]
struct NmA740TextureDescParams {
    gpu_va: u64,
    plane1_gpu_va: u64,
    width: u32,
    height: u32,
    depth_or_layers: u32,
    stride_bytes: u32,
    plane1_stride_bytes: u32,
    array_pitch_bytes: u32,
    mip_levels: u32,
    sample_count: u32,
    pixel_format: u16,
    layout: u16,
    tex_type: u32,
    chroma_midpoint_x: u32,
    chroma_midpoint_y: u32,
}

#[repr(C)]
struct NmA740SamplerDescParams {
    min_filter: u32,
    mag_filter: u32,
    mip_filter: u32,
    max_anisotropy: u32,
    addr_s: u32,
    addr_t: u32,
    addr_r: u32,
    compare_enable: u32,
    compare_func: u32,
    unnormalized_coords: u32,
    border_color: u32,
    chroma_linear: u32,
    lod_min_clamp: f32,
    lod_max_clamp: f32,
    lod_bias: f32,
}

// Texture, sampler and buffer descriptors differ between A7XX and A8XX, so they are packed for the
// chip the runner reports; UBO descriptors are the same on every chip.
unsafe extern "C" {
    fn nm_a740_pack_buffer_descriptor_for_chip(
        chip_id: u32,
        gpu_va: u64,
        size_bytes: u64,
        out_dwords: *mut u32,
    ) -> i32;
    fn nm_a740_pack_ubo_descriptor(gpu_va: u64, size_bytes: u64, out_dwords: *mut u32) -> i32;
    fn nm_a740_pack_texture_descriptor_for_chip(
        chip_id: u32,
        params: *const NmA740TextureDescParams,
        swizzle_rgba: *const u8,
        min_lod_clamp: f32,
        out_dwords: *mut u32,
    ) -> i32;
    fn nm_a740_pack_sampler_descriptor_for_chip(
        chip_id: u32,
        params: *const NmA740SamplerDescParams,
        out_dwords: *mut u32,
    ) -> i32;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Frame2CaseKind {
    VfdDmaIndexedVarying,
    BindlessUboTexPrefetch,
    EoqCount0LateZKill,
    Display3kSysmemPrefetch,
    Display3kGmemPrefetch,
    QuartzCorePntcBaryV6,
    FsFull16Thread64,
    PvtMemSpill,
    LongCsInstrlenGt127IndirectTail,
    Display3kGmemBottomRow,
    Half4VsIoColorV8,
    TriStripPrimRestartU16,
    GmemMultitileStencilReset,
    CsSsbo8BitV9,
}

#[derive(Debug, Clone, Copy)]
pub struct Frame2Bos {
    pub shader_tok: NmResourceToken,
    pub shader_va: u64,
    pub vtx_tok: NmResourceToken,
    pub vtx_va: u64,
    pub idx_tok: NmResourceToken,
    pub idx_va: u64,
    pub ubo_tok: NmResourceToken,
    pub ubo_va: u64,
    pub tex_tok: NmResourceToken,
    pub tex_va: u64,
    pub bindless_tok: NmResourceToken,
    pub bindless_va: u64,
    pub rt_tok: NmResourceToken,
    pub rt_va: u64,
    pub pvtmem_tok: Option<NmResourceToken>,
    pub pvtmem_va: u64,
    pub stencil_tok: Option<NmResourceToken>,
    pub stencil_va: u64,
}

fn pack_f2_shader_bo_image(chip_id: u32) -> Vec<u8> {
    let gen8 = crate::smoke_3d::gen8_shaders(chip_id);
    let pick = |a7xx: &'static [u8], a8xx: &'static [u8]| if gen8 { a8xx } else { a7xx };
    let tex_ubo_prefetch = pick(&F2_FS_TEX_UBO_PREFETCH_IR3, F2_FS_TEX_UBO_PREFETCH_IR3_A830);
    let discard_latez = pick(&F2_FS_DISCARD_LATEZ_IR3, F2_FS_DISCARD_LATEZ_IR3_A830);
    let fs_pntc = pick(F2_V6_FS_PNTC_IR3, F2_V6_FS_PNTC_IR3_A830);
    let full16 = pick(F2_FS_FULL16_THREAD64_IR3, F2_FS_FULL16_THREAD64_IR3_A830);
    let pvtmem = pick(F2_FS_PVTMEM_SPILL_IR3, F2_FS_PVTMEM_SPILL_IR3_A830);
    let cs_long = pick(F2_CS_LONG_GT127_IR3, F2_CS_LONG_GT127_IR3_A830);
    let ssbo8 = pick(F2_V9_CS_SSBO8_IR3, F2_V9_CS_SSBO8_IR3_A830);
    let mut img = vec![0u8; F2_SHADER_BO_BYTES as usize];
    img[OFF_F2_VS_VFD_VAR as usize..OFF_F2_VS_VFD_VAR as usize + 128]
        .copy_from_slice(&F2_VS_VFD_VAR_IR3);
    img[OFF_F2_FS_VAR_BARY as usize..OFF_F2_FS_VAR_BARY as usize + 128]
        .copy_from_slice(&F2_FS_VAR_BARY_IR3);
    img[OFF_F2_FS_TEX_UBO_PREFETCH as usize..OFF_F2_FS_TEX_UBO_PREFETCH as usize + 256]
        .copy_from_slice(tex_ubo_prefetch);
    img[OFF_F2_FS_DISCARD_LATEZ as usize..OFF_F2_FS_DISCARD_LATEZ as usize + 128]
        .copy_from_slice(discard_latez);
    img[OFF_F2_V6_VS_PNTC as usize..OFF_F2_V6_VS_PNTC as usize + F2_V6_VS_PNTC_IR3.len()]
        .copy_from_slice(F2_V6_VS_PNTC_IR3);
    img[OFF_F2_V6_FS_PNTC as usize..OFF_F2_V6_FS_PNTC as usize + fs_pntc.len()]
        .copy_from_slice(fs_pntc);
    img[OFF_F2_FS_FULL16_THREAD64 as usize
        ..OFF_F2_FS_FULL16_THREAD64 as usize + full16.len()]
        .copy_from_slice(full16);
    img[OFF_F2_FS_PVTMEM_SPILL as usize
        ..OFF_F2_FS_PVTMEM_SPILL as usize + pvtmem.len()]
        .copy_from_slice(pvtmem);
    img[OFF_F2_CS_LONG_GT127 as usize
        ..OFF_F2_CS_LONG_GT127 as usize + cs_long.len()]
        .copy_from_slice(cs_long);
    img[OFF_F2_V8_VS_HALF4_IO as usize
        ..OFF_F2_V8_VS_HALF4_IO as usize + F2_V8_VS_HALF4_IO_IR3.len()]
        .copy_from_slice(F2_V8_VS_HALF4_IO_IR3);
    img[OFF_F2_V8_FS_HALF4_IO as usize
        ..OFF_F2_V8_FS_HALF4_IO as usize + F2_V8_FS_HALF4_IO_IR3.len()]
        .copy_from_slice(F2_V8_FS_HALF4_IO_IR3);
    img[OFF_F2_V9_CS_SSBO8 as usize..OFF_F2_V9_CS_SSBO8 as usize + ssbo8.len()]
        .copy_from_slice(ssbo8);
    img
}

fn pack_f2_vertex_bo_image() -> Vec<u8> {
    // 21 vertices * 10 floats (40B stride): pos(float4), col(float4), uv(float2)
    //   0..3:   NDC [-0.5..+0.5] quad covering screen [W/4..3W/4, H/4..3H/4].
    //   4:      PointList center at NDC (-0.75, +0.75) -> screen (32, 32) on 256x256 (psize=32).
    //   5..8:   Fullscreen NDC [-1.0..+1.0] quad covering [0..W, 0..H] including bottom tile row!
    //   9..12:  TriStrip left quad NDC [-0.85..-0.35, -0.6..+0.6] in BGRA_VARYING_GREEN.
    //   13..16: TriStrip right quad NDC [+0.35..+0.85, -0.6..+0.6] in BGRA_ORANGE.
    //   17..20: Center NDC [-0.25..+0.25] quad in BGRA_ORANGE (culled by stencil NOTEQUAL ref=0).
    let verts: [[f32; 10]; 21] = [
        [-0.5, 0.5, 0.0, 1.0, 0.0, 1.0, 0.25, 1.0, 0.0, 0.0], // 0: quad top-left
        [-0.5, -0.5, 0.0, 1.0, 0.0, 1.0, 0.25, 1.0, 0.0, 1.0], // 1: quad bottom-left
        [0.5, -0.5, 0.0, 1.0, 0.0, 1.0, 0.25, 1.0, 1.0, 1.0], // 2: quad bottom-right
        [0.5, 0.5, 0.0, 1.0, 0.0, 1.0, 0.25, 1.0, 1.0, 0.0],  // 3: quad top-right
        [-0.75, 0.75, 0.0, 1.0, 0.0, 1.0, 0.25, 1.0, 0.5, 0.5], // 4: point sprite at (32, 32)
        [-1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.25, 1.0, 0.0, 0.0], // 5: fullscreen top-left
        [-1.0, -1.0, 0.0, 1.0, 0.0, 1.0, 0.25, 1.0, 0.0, 1.0], // 6: fullscreen bottom-left
        [1.0, -1.0, 0.0, 1.0, 0.0, 1.0, 0.25, 1.0, 1.0, 1.0], // 7: fullscreen bottom-right
        [1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.25, 1.0, 1.0, 0.0],  // 8: fullscreen top-right
        [-0.85, 0.6, 0.0, 1.0, 0.0, 1.0, 0.25, 1.0, 0.0, 0.0], // 9: left strip TL
        [-0.85, -0.6, 0.0, 1.0, 0.0, 1.0, 0.25, 1.0, 0.0, 1.0], // 10: left strip BL
        [-0.35, 0.6, 0.0, 1.0, 0.0, 1.0, 0.25, 1.0, 1.0, 0.0], // 11: left strip TR
        [-0.35, -0.6, 0.0, 1.0, 0.0, 1.0, 0.25, 1.0, 1.0, 1.0], // 12: left strip BR
        [0.35, 0.6, 0.0, 1.0, 1.0, 0.5, 0.0, 1.0, 0.0, 0.0],  // 13: right strip TL
        [0.35, -0.6, 0.0, 1.0, 1.0, 0.5, 0.0, 1.0, 0.0, 1.0], // 14: right strip BL
        [0.85, 0.6, 0.0, 1.0, 1.0, 0.5, 0.0, 1.0, 1.0, 0.0],  // 15: right strip TR
        [0.85, -0.6, 0.0, 1.0, 1.0, 0.5, 0.0, 1.0, 1.0, 1.0], // 16: right strip BR
        [-0.25, 0.25, 0.0, 1.0, 1.0, 0.5, 0.0, 1.0, 0.0, 0.0], // 17: center orange TL
        [-0.25, -0.25, 0.0, 1.0, 1.0, 0.5, 0.0, 1.0, 0.0, 1.0], // 18: center orange BL
        [0.25, -0.25, 0.0, 1.0, 1.0, 0.5, 0.0, 1.0, 1.0, 1.0], // 19: center orange BR
        [0.25, 0.25, 0.0, 1.0, 1.0, 0.5, 0.0, 1.0, 1.0, 0.0], // 20: center orange TR
    ];
    let mut img = vec![0u8; F2_VTX_BO_BYTES as usize];
    let mut off = 0usize;
    for v in &verts {
        for &f in v {
            img[off..off + 4].copy_from_slice(&f.to_le_bytes());
            off += 4;
        }
    }
    img
}

fn pack_f2_index_bo_image(kind: Frame2CaseKind) -> Vec<u8> {
    let mut img = vec![0u8; F2_IDX_BO_BYTES as usize];
    if kind == Frame2CaseKind::LongCsInstrlenGt127IndirectTail {
        // 12-byte MTLDispatchThreadgroupsIndirectArguments {4, 1, 1} placed at byte offset 4084
        // (12 bytes before page end AND misaligned for 16B SS6_INDIRECT!).
        let args: [u32; 3] = [4, 1, 1];
        let base = F2_CS_INDIRECT_TAIL_OFF as usize;
        for (i, &w) in args.iter().enumerate() {
            img[base + i * 4..base + i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        return img;
    }
    if kind == Frame2CaseKind::TriStripPrimRestartU16 {
        // Two disjoint triangle-strip quads separated by Metal default U16 primitive restart 0xFFFF.
        let indices: [u16; 9] = [9, 10, 11, 12, 0xFFFF, 13, 14, 15, 16];
        for (i, &idx) in indices.iter().enumerate() {
            img[i * 2..i * 2 + 2].copy_from_slice(&idx.to_le_bytes());
        }
        return img;
    }
    let indices: [u16; 6] = [0, 1, 2, 0, 2, 3];
    for (i, &idx) in indices.iter().enumerate() {
        img[i * 2..i * 2 + 2].copy_from_slice(&idx.to_le_bytes());
    }
    img
}

fn expected_ssbo8_src(i: usize) -> u8 {
    ((i * 37 + 11) & 0xFF) as u8
}

fn expected_ssbo8_dst(i: usize) -> u8 {
    let a = expected_ssbo8_src(i) as u32;
    let b = expected_ssbo8_src((i + 1) % F2_SSBO8_BYTES) as u32;
    let c = expected_ssbo8_src(F2_SSBO8_BYTES - 1 - i) as u32;
    ((a * 3 + b + c + (i as u32)) & 0xFF) as u8
}

fn expected_long_cs_word(input: u32) -> u32 {
    let mut x = input ^ 0x1357_9BDFu32;
    const PARAMS: [(u32, u32, u32); 8] = [
        (13, 7, 1),
        (11, 5, 3),
        (15, 9, 5),
        (17, 3, 7),
        (12, 6, 9),
        (14, 8, 11),
        (16, 4, 13),
        (10, 2, 15),
    ];
    for _ in 0..32 {
        for &(s1, s2, addc) in &PARAMS {
            x = (x ^ (x >> s1)).wrapping_mul(1664525u32).wrapping_add(addc);
            x = (x ^ (x << s2)).wrapping_add(1013904223u32);
        }
    }
    x
}

fn pack_f2_ubo_bo_image(kind: Frame2CaseKind) -> Vec<u8> {
    let mut img = vec![0u8; F2_UBO_BO_BYTES as usize];
    match kind {
        Frame2CaseKind::FsFull16Thread64 => {
            // LutParams { count=20, read_idx=15, stride=3, bias=0 } -> (15/20=0.75, 18/20=0.90, 0.25, 1.0)
            let params: [u32; 4] = [20, 15, 3, 0];
            for (i, &w) in params.iter().enumerate() {
                img[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
        }
        Frame2CaseKind::PvtMemSpill => {
            // LutParams { count=64, read_idx=48, stride=8, bias=0 } -> (48/64=0.75, 56/64=0.875, 0.25, 1.0)
            let params: [u32; 4] = [64, 48, 8, 0];
            for (i, &w) in params.iter().enumerate() {
                img[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
        }
        Frame2CaseKind::LongCsInstrlenGt127IndirectTail => {
            // 64 u32 input elements for f2_cs_long_instrlen_gt127
            for i in 0..F2_CS_ELEMS {
                let w = 0xA5A5_0000u32 | (i as u32);
                img[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
        }
        Frame2CaseKind::CsSsbo8BitV9 => {
            // 63 deterministic non-zero bytes for air-to-nir-v9 8-bit SSBO read + 0xCC canary past end.
            for i in 0..F2_SSBO8_BYTES {
                img[i] = expected_ssbo8_src(i);
            }
            for b in &mut img[F2_SSBO8_BYTES..] {
                *b = 0xCC;
            }
        }
        _ => {
            // tint = RGBA(0.5, 1.0, 0.25, 1.0) at offset 0 (4 vec4s = 64B read by ldc.4.k.imm.base1).
            let tint: [f32; 4] = [0.5, 1.0, 0.25, 1.0];
            for (i, &f) in tint.iter().enumerate() {
                img[i * 4..i * 4 + 4].copy_from_slice(&f.to_le_bytes());
            }
        }
    }
    img
}

fn pack_f2_tex_bo_image() -> Vec<u8> {
    // Solid BGRA8_UNORM = [204, 128, 255, 255] => RGBA(1.0, 0.502, 0.8, 1.0).
    let mut img = vec![0u8; F2_TEX_BO_BYTES as usize];
    for px in img.chunks_exact_mut(4) {
        px.copy_from_slice(&[204, 128, 255, 255]);
    }
    img
}

fn pack_f2_bindless_table(
    kind: Frame2CaseKind,
    ubo_va: u64,
    tex_va: u64,
    rt_va: u64,
    chip_id: u32,
) -> Result<Vec<u8>, String> {
    let chip = crate::smoke_3d::emit_chip(chip_id);
    let mut table = vec![0u8; F2_BINDLESS_BO_BYTES as usize];
    let write_slot = |tbl: &mut [u8], slot: usize, dwords: &[u32; 16]| {
        let base = slot * 64;
        for (i, &w) in dwords.iter().enumerate() {
            tbl[base + i * 4..base + i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
    };

    if kind == Frame2CaseKind::LongCsInstrlenGt127IndirectTail {
        // Compute SSBO descriptors: slot 0 = in_buf (ubo_va, 256B), slot 1 = out_buf (rt_va, 256B).
        let mut in_dw = [0u32; 16];
        let rc0 = unsafe {
            nm_a740_pack_buffer_descriptor_for_chip(chip, ubo_va, (F2_CS_ELEMS * 4) as u64, in_dw.as_mut_ptr())
        };
        if rc0 != 0 {
            return Err(format!("nm_a740_pack_buffer_descriptor(in_buf) failed: {rc0}"));
        }
        write_slot(&mut table, 0, &in_dw);
        let mut out_dw = [0u32; 16];
        let rc1 = unsafe {
            nm_a740_pack_buffer_descriptor_for_chip(chip, rt_va, (F2_CS_ELEMS * 4) as u64, out_dw.as_mut_ptr())
        };
        if rc1 != 0 {
            return Err(format!("nm_a740_pack_buffer_descriptor(out_buf) failed: {rc1}"));
        }
        write_slot(&mut table, 1, &out_dw);
        return Ok(table);
    }

    if kind == Frame2CaseKind::CsSsbo8BitV9 {
        // Odd 63-byte SSBO descriptors: exercises air-to-nir-v9 ldib.b.untyped.1d.u16 +
        // 32-bit atomic.b.{and,or} tail RMW with 4B-rounded even 16-bit element count!
        let mut src_dw = [0u32; 16];
        let rc0 = unsafe {
            nm_a740_pack_buffer_descriptor_for_chip(chip, ubo_va, F2_SSBO8_BYTES as u64, src_dw.as_mut_ptr())
        };
        if rc0 != 0 {
            return Err(format!("nm_a740_pack_buffer_descriptor(src63) failed: {rc0}"));
        }
        write_slot(&mut table, 0, &src_dw);
        let mut dst_dw = [0u32; 16];
        let rc1 = unsafe {
            nm_a740_pack_buffer_descriptor_for_chip(chip, rt_va, F2_SSBO8_BYTES as u64, dst_dw.as_mut_ptr())
        };
        if rc1 != 0 {
            return Err(format!("nm_a740_pack_buffer_descriptor(dst63) failed: {rc1}"));
        }
        write_slot(&mut table, 1, &dst_dw);
        return Ok(table);
    }

    // Slot 0: UBO (64B) for `ldc.4.k.imm.base1` / `ldc.u.offset*.base1`.
    let mut ubo_dw = [0u32; 16];
    let rc = unsafe { nm_a740_pack_ubo_descriptor(ubo_va, 64, ubo_dw.as_mut_ptr()) };
    if rc != 0 {
        return Err(format!("nm_a740_pack_ubo_descriptor failed: {rc}"));
    }
    write_slot(&mut table, 0, &ubo_dw);

    // Slot 32: 64x64 BGRA8_UNORM linear 2D texture for `t#32` + prefetch `tex_bindless_id=32`.
    let tex_params = NmA740TextureDescParams {
        gpu_va: tex_va,
        plane1_gpu_va: 0,
        width: F2_TEX_W,
        height: F2_TEX_H,
        depth_or_layers: 1,
        stride_bytes: F2_TEX_STRIDE,
        plane1_stride_bytes: 0,
        array_pitch_bytes: F2_TEX_BO_BYTES as u32,
        mip_levels: 1,
        sample_count: 1,
        pixel_format: PixelFormat::Bgra8Unorm as u16,
        layout: ImageLayout::Linear as u16,
        tex_type: 1, // NM_A740_TEX_2D
        chroma_midpoint_x: 0,
        chroma_midpoint_y: 0,
    };
    let mut tex_dw = [0u32; 16];
    let rc = unsafe {
        nm_a740_pack_texture_descriptor_for_chip(chip, &tex_params, std::ptr::null(), 0.0, tex_dw.as_mut_ptr())
    };
    if rc != 0 {
        return Err(format!("nm_a740_pack_texture_descriptor failed: {rc}"));
    }
    write_slot(&mut table, 32, &tex_dw);

    // Slot 160: nearest clamp-to-edge sampler for `a1.x = 1281` + prefetch `samp_bindless_id=160`.
    let samp_params = NmA740SamplerDescParams {
        min_filter: 0, // NEAREST
        mag_filter: 0, // NEAREST
        mip_filter: 0, // NONE
        max_anisotropy: 1,
        addr_s: 0, // CLAMP_TO_EDGE
        addr_t: 0,
        addr_r: 0,
        compare_enable: 0,
        compare_func: 0,
        unnormalized_coords: 0,
        border_color: 0,
        chroma_linear: 0,
        lod_min_clamp: 0.0,
        lod_max_clamp: 0.0,
        lod_bias: 0.0,
    };
    let mut samp_dw = [0u32; 16];
    let rc = unsafe { nm_a740_pack_sampler_descriptor_for_chip(chip, &samp_params, samp_dw.as_mut_ptr()) };
    if rc != 0 {
        return Err(format!("nm_a740_pack_sampler_descriptor failed: {rc}"));
    }
    write_slot(&mut table, 160, &samp_dw);

    Ok(table)
}

fn reg_buf(
    reg: &mut ResourceRegistry,
    as_gen: u64,
    token: NmResourceToken,
    va: u64,
    size_bytes: u64,
) -> Result<(), String> {
    let desc = NmResourceDescriptor {
        token,
        gpu_addr: NmGpuAddress {
            va,
            address_space_generation: as_gen,
            size_bytes,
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
        width: size_bytes as u32,
        height: 1,
        stride_bytes: size_bytes as u32,
    };
    reg.register_resource(desc, None, None)
        .map(|_| ())
        .map_err(|e| format!("register buffer {:?} failed: {e:?}", token.id))
}

fn reg_tex2d(
    reg: &mut ResourceRegistry,
    as_gen: u64,
    token: NmResourceToken,
    va: u64,
    w: u32,
    h: u32,
    stride: u32,
    gpu_access_mask: u32,
    allow_gmem: bool,
) -> Result<(), String> {
    let size_bytes = u64::from(stride) * u64::from(h);
    let cap_flags = if allow_gmem {
        visibility_flags::GMEM_APPROVED_BY_BACKEND
    } else {
        0
    };
    let desc = NmResourceDescriptor {
        token,
        gpu_addr: NmGpuAddress {
            va,
            address_space_generation: as_gen,
            size_bytes,
            align_bytes: 4096,
            flags: 0,
        },
        visibility: NmVisibilityContract {
            coherency_mode: CoherencyMode::NonCoherent as u32,
            cpu_access_mask: 3,
            gpu_access_mask,
            capability_flags: cap_flags,
        },
        layout: ImageLayout::Linear as u16,
        pixel_format: PixelFormat::Bgra8Unorm as u16,
        width: w,
        height: h,
        stride_bytes: stride,
    };
    reg.register_resource(desc, None, None)
        .map(|_| ())
        .map_err(|e| format!("register tex2d {:?} failed: {e:?}", token.id))
}

/// Build any of the 10 Frame #2 / Audit v6 command batches with exact `air-to-nir` reflection & linkage.
/// `chip_id` is the chip the runner reported (0 = Adreno 740); it only changes what the chip's
/// compiler would have reflected (gen8 has no double threadsize).
pub fn build_frame2_batch(
    batch_id: u64,
    as_gen: u64,
    bos: Frame2Bos,
    kind: Frame2CaseKind,
    chip_id: u32,
) -> Result<Vec<u8>, String> {
    let gen8 = native_metal_schema::adreno_chip_generation(crate::smoke_3d::emit_chip(chip_id)) == Some(8);
    let mut reg = ResourceRegistry::new(as_gen, MemoryLimits::default());
    let mut cache = CacheOwnershipTracker::default();

    // Case 9: Compute-only IB1 exercising A-P0.3 (compute-first CP_THREAD_CONTROL BOTH -> init ->
    // BR|CONCURRENT_BIN_DISABLE), A-P0.4 (instrlen=192 > 127 icache-miss errata DEBUG_LABEL +
    // SP_PS_WAVE_CNTL(THREAD64)), and A-P0.5 (misaligned 12B indirect tail at offset 4084 ->
    // CP_MEM_TO_MEM scratch staging -> SS6_INDIRECT + CP_EXEC_CS_INDIRECT).
    if kind == Frame2CaseKind::LongCsInstrlenGt127IndirectTail {
        let reg_buf_rw = |r: &mut ResourceRegistry,
                          tok: NmResourceToken,
                          va: u64,
                          size_bytes: u64|
         -> Result<(), String> {
            let desc = NmResourceDescriptor {
                token: tok,
                gpu_addr: NmGpuAddress {
                    va,
                    address_space_generation: as_gen,
                    size_bytes,
                    align_bytes: 4096,
                    flags: 0,
                },
                visibility: NmVisibilityContract {
                    coherency_mode: CoherencyMode::NonCoherent as u32,
                    cpu_access_mask: 3,
                    gpu_access_mask: 3,
                    capability_flags: 0,
                },
                layout: ImageLayout::Linear as u16,
                pixel_format: PixelFormat::None as u16,
                width: size_bytes as u32,
                height: 1,
                stride_bytes: size_bytes as u32,
            };
            r.register_resource(desc, None, None)
                .map(|_| ())
                .map_err(|e| format!("register rw buf {:?} failed: {e:?}", tok.id))
        };

        reg_buf(&mut reg, as_gen, bos.shader_tok, bos.shader_va, F2_SHADER_BO_BYTES)?;
        reg_buf_rw(&mut reg, bos.vtx_tok, bos.vtx_va, F2_VTX_BO_BYTES)?; // 16B-aligned scratch BO
        reg_buf(&mut reg, as_gen, bos.idx_tok, bos.idx_va, F2_IDX_BO_BYTES)?; // indirect args at 4084..4096
        reg_buf(&mut reg, as_gen, bos.ubo_tok, bos.ubo_va, F2_UBO_BO_BYTES)?; // in_buf (64 u32)
        reg_buf(&mut reg, as_gen, bos.bindless_tok, bos.bindless_va, F2_BINDLESS_BO_BYTES)?;
        reg_buf_rw(&mut reg, bos.rt_tok, bos.rt_va, 4096)?; // out_buf (64 u32)

        let mut plan = CommandPlan::new(batch_id, BackendKind::LinuxMsm, 0, 0);
        plan.set_chip_id(crate::smoke_3d::emit_chip(chip_id));
        let refl = ComputePipelineReflectionPayload {
            // 192 for the A7xx build (reflection); the gen8 build needs what its delay slots add.
            instrlen: crate::smoke_3d::ir3_instrlen(if gen8 { F2_CS_LONG_GT127_IR3_A830 } else { F2_CS_LONG_GT127_IR3 }),
            shared_size_bytes: 0,
            // THREAD128 (double_ts=1, full=6) on A7XX. Gen8 has no double threadsize, and the
            // shader's 6 full registers fit a single-threadsize wave, so it runs as THREAD64.
            threadsize_mode: if gen8 { 0 } else { 1 },
            flags: 0x1F,        // EARLY_PREAMBLE | BINDLESS_{TEX,SAMP,UAV,UBO}
            local_id_regid: 0x0,
            linear_local_id_regid: 0xFC,
            wgid_constid: 0xC0, // r48.x
            wgsize_constid: 0xFC,
            wgoffset_constid: 0xFC,
            wg_tile_width: 4,
            wg_tile_height: 4,
            ntex_nsamp_nuav: 0,
            pvtmem_va: 0,
            pvtmem_size_per_item: 0,
            pvtmem_hw_stack_size: 0,
            pvtmem_total_size: 0,
            pvtmem_stack_offset: 0,
        };
        plan.bind_compute_pipeline_with_reflection(
            bos.shader_tok,
            OFF_F2_CS_LONG_GT127,
            8,
            6,
            0,
            2,
            Some(refl),
        );
        // Push constants c0..c7 (128B):
        //   c0: overwritten by SS6_INDIRECT [4, 1, 1, 0]
        //   c1: unused [0, 0, 0, 0]
        //   c2: local_group_size [16, 1, 1, 0]
        //   c3: unused [0, 0, 0, 0]
        //   c4..c7: exact air-to-nir-v6 imm_words[16] @ imm_off=4
        let push_words: [u32; 32] = [
            0, 0, 0, 0, // c0
            0, 0, 0, 0, // c1
            16, 1, 1, 0, // c2 (wgsize = 16x1x1)
            0, 0, 0, 0, // c3
            0x3fff_ffff, 0x0065_9834, 0x0196_60d0, 0x1966_0d00, // c4
            0x0659_8340, 0x00cb_3068, 0x32cc_1a00, 0x032c_c1a0, // c5
            0x0cb3_0680, 0x1357_9bdf, 0x0019_660d, 0x3c6e_f35f, // c6
            0x0000_0a00, 0x0000_0240, 0x0000_0b00, 0x0000_0000, // c7
        ];
        let mut push_bytes = Vec::with_capacity(128);
        for w in push_words {
            push_bytes.extend_from_slice(&w.to_le_bytes());
        }
        plan.dispatch_compute_indirect_with_scratch(
            bos.idx_tok,
            F2_CS_INDIRECT_TAIL_OFF,
            [16, 1, 1],
            0x0, // c0.x receives num_workgroups via SS6_INDIRECT
            Some(bos.bindless_tok),
            vec![(bos.ubo_tok, 1), (bos.rt_tok, 2)],
            push_bytes,
            Some((bos.vtx_tok, 0)),
        )
        .map_err(|e| format!("dispatch_compute_indirect_with_scratch: {e:?}"))?;

        let frozen = plan
            .freeze_to_batch(&reg, &mut cache, 0)
            .map_err(|e| format!("freeze_to_batch(cs): {e:?}"))?;
        return Ok(frozen.batch_bytes);
    }

    // Case 14: Live air-to-nir-v9 8-bit/align-1 SSBO load+store compute regression on an odd
    // 63-byte buffer (`ldib.b.untyped.1d.u16` + `atomic.b.{and,or}.untyped.1d.u32`).
    if kind == Frame2CaseKind::CsSsbo8BitV9 {
        let reg_buf_rw = |r: &mut ResourceRegistry,
                          tok: NmResourceToken,
                          va: u64,
                          size_bytes: u64|
         -> Result<(), String> {
            let desc = NmResourceDescriptor {
                token: tok,
                gpu_addr: NmGpuAddress {
                    va,
                    address_space_generation: as_gen,
                    size_bytes,
                    align_bytes: 4096,
                    flags: 0,
                },
                visibility: NmVisibilityContract {
                    coherency_mode: CoherencyMode::NonCoherent as u32,
                    cpu_access_mask: 3,
                    gpu_access_mask: 3,
                    capability_flags: 0,
                },
                layout: ImageLayout::Linear as u16,
                pixel_format: PixelFormat::None as u16,
                width: size_bytes as u32,
                height: 1,
                stride_bytes: size_bytes as u32,
            };
            r.register_resource(desc, None, None)
                .map(|_| ())
                .map_err(|e| format!("register rw buf {:?} failed: {e:?}", tok.id))
        };

        reg_buf(&mut reg, as_gen, bos.shader_tok, bos.shader_va, F2_SHADER_BO_BYTES)?;
        reg_buf(&mut reg, as_gen, bos.ubo_tok, bos.ubo_va, F2_UBO_BO_BYTES)?; // src (63B active)
        reg_buf(
            &mut reg,
            as_gen,
            bos.bindless_tok,
            bos.bindless_va,
            F2_BINDLESS_BO_BYTES,
        )?;
        reg_buf_rw(&mut reg, bos.rt_tok, bos.rt_va, 4096)?; // dst (63B active + byte 63 sentinel)

        let mut plan = CommandPlan::new(batch_id, BackendKind::LinuxMsm, 0, 0);
        plan.set_chip_id(crate::smoke_3d::emit_chip(chip_id));
        let refl = ComputePipelineReflectionPayload {
            // 5 for the A7xx build (reflection).
            instrlen: crate::smoke_3d::ir3_instrlen(if gen8 { F2_V9_CS_SSBO8_IR3_A830 } else { F2_V9_CS_SSBO8_IR3 }),
            shared_size_bytes: 0,
            threadsize_mode: 0, // THREAD64 (air-to-nir-v9 double_threadsize=0, full=7)
            flags: 0x1F,        // EARLY_PREAMBLE | BINDLESS_{TEX,SAMP,UAV,UBO}
            local_id_regid: 0x0,
            linear_local_id_regid: 0xFC,
            wgid_constid: 0xC0, // r48.x
            wgsize_constid: 0xFC,
            wgoffset_constid: 0xFC,
            wg_tile_width: 4,
            wg_tile_height: 4,
            ntex_nsamp_nuav: 0,
            pvtmem_va: 0,
            pvtmem_size_per_item: 0,
            pvtmem_hw_stack_size: 0,
            pvtmem_total_size: 0,
            pvtmem_stack_offset: 0,
        };
        plan.bind_compute_pipeline_with_reflection(
            bos.shader_tok,
            OFF_F2_V9_CS_SSBO8,
            0,
            7,
            0,
            2,
            Some(refl),
        );
        plan.dispatch_compute(
            [1, 1, 1],
            [64, 1, 1],
            Some(bos.bindless_tok),
            vec![(bos.ubo_tok, 1), (bos.rt_tok, 2)],
            Vec::new(),
        );
        let frozen = plan
            .freeze_to_batch(&reg, &mut cache, 0)
            .map_err(|e| format!("freeze_to_batch(cs_ssbo8): {e:?}"))?;
        return Ok(frozen.batch_bytes);
    }

    let (rt_w, rt_h, rt_stride, render_mode) = match kind {
        Frame2CaseKind::Display3kSysmemPrefetch => {
            (DISPLAY_W, DISPLAY_H, DISPLAY_STRIDE, RenderMode::Sysmem)
        }
        Frame2CaseKind::Display3kGmemPrefetch | Frame2CaseKind::Display3kGmemBottomRow => {
            (DISPLAY_W, DISPLAY_H, DISPLAY_STRIDE, RenderMode::Gmem)
        }
        Frame2CaseKind::GmemMultitileStencilReset => (
            STENCIL_GMEM_W,
            STENCIL_GMEM_H,
            STENCIL_GMEM_STRIDE,
            RenderMode::Gmem,
        ),
        _ => (256u32, 256u32, 256u32 * 4, RenderMode::Sysmem),
    };
    let allow_gmem = render_mode == RenderMode::Gmem;
    let idx_active_bytes = if kind == Frame2CaseKind::TriStripPrimRestartU16 {
        F2_IDX_TRISTRIP_RESTART_BYTES
    } else {
        F2_IDX_ACTIVE_BYTES
    };

    reg_buf(&mut reg, as_gen, bos.shader_tok, bos.shader_va, F2_SHADER_BO_BYTES)?;
    reg_buf(&mut reg, as_gen, bos.vtx_tok, bos.vtx_va, F2_VTX_BO_BYTES)?;
    reg_buf(&mut reg, as_gen, bos.idx_tok, bos.idx_va, idx_active_bytes)?;
    reg_buf(&mut reg, as_gen, bos.ubo_tok, bos.ubo_va, F2_UBO_BO_BYTES)?;
    reg_tex2d(
        &mut reg,
        as_gen,
        bos.tex_tok,
        bos.tex_va,
        F2_TEX_W,
        F2_TEX_H,
        F2_TEX_STRIDE,
        1,
        false,
    )?;
    reg_buf(
        &mut reg,
        as_gen,
        bos.bindless_tok,
        bos.bindless_va,
        F2_BINDLESS_BO_BYTES,
    )?;
    reg_tex2d(
        &mut reg,
        as_gen,
        bos.rt_tok,
        bos.rt_va,
        rt_w,
        rt_h,
        rt_stride,
        3,
        allow_gmem,
    )?;
    if kind == Frame2CaseKind::PvtMemSpill {
        let pvt_tok = bos
            .pvtmem_tok
            .ok_or_else(|| "PvtMemSpill requires pvtmem_tok".to_string())?;
        let pvt_desc = NmResourceDescriptor {
            token: pvt_tok,
            gpu_addr: NmGpuAddress {
                va: bos.pvtmem_va,
                address_space_generation: as_gen,
                size_bytes: F2_PVTMEM_BO_BYTES,
                align_bytes: 4096,
                flags: 0,
            },
            visibility: NmVisibilityContract {
                coherency_mode: CoherencyMode::NonCoherent as u32,
                cpu_access_mask: 0,
                gpu_access_mask: 3,
                capability_flags: 0,
            },
            layout: ImageLayout::Linear as u16,
            pixel_format: PixelFormat::None as u16,
            width: F2_PVTMEM_BO_BYTES as u32,
            height: 1,
            stride_bytes: F2_PVTMEM_BO_BYTES as u32,
        };
        reg.register_resource(pvt_desc, None, None)
            .map_err(|e| format!("register pvtmem BO failed: {e:?}"))?;
    }

    if kind == Frame2CaseKind::GmemMultitileStencilReset {
        let s8_tok = bos
            .stencil_tok
            .ok_or_else(|| "GmemMultitileStencilReset requires stencil_tok".to_string())?;
        let s8_layout = compute_tiled63_layout(
            STENCIL_GMEM_W,
            STENCIL_GMEM_H,
            PixelFormat::Stencil8 as u16,
            1,
            1,
        )
        .ok_or_else(|| "compute_tiled63_layout(1536x1536 Stencil8) failed".to_string())?;
        let s8_desc = NmResourceDescriptor {
            token: s8_tok,
            gpu_addr: NmGpuAddress {
                va: bos.stencil_va,
                address_space_generation: as_gen,
                size_bytes: s8_layout.total_bo_bytes,
                align_bytes: 4096,
                flags: 0,
            },
            visibility: NmVisibilityContract {
                coherency_mode: CoherencyMode::NonCoherent as u32,
                cpu_access_mask: 0,
                gpu_access_mask: 3,
                capability_flags: visibility_flags::GMEM_APPROVED_BY_BACKEND,
            },
            layout: ImageLayout::Tiled6_3 as u16,
            pixel_format: PixelFormat::Stencil8 as u16,
            width: STENCIL_GMEM_W,
            height: STENCIL_GMEM_H,
            stride_bytes: s8_layout.pixel_pitch,
        };
        reg.register_resource(s8_desc, None, None)
            .map_err(|e| format!("register stencil BO failed: {e:?}"))?;
    }

    let bflags = if allow_gmem {
        batch_flags::ALLOW_GMEM_BINNING
    } else {
        0
    };
    let mut plan = CommandPlan::new(batch_id, BackendKind::LinuxMsm, 0, bflags);
    plan.set_chip_id(crate::smoke_3d::emit_chip(chip_id));

    let clear_blue = [
        0.0f32.to_bits(),
        0.0f32.to_bits(),
        1.0f32.to_bits(),
        1.0f32.to_bits(),
    ];
    let (ds_att, stencil_flags) = if kind == Frame2CaseKind::GmemMultitileStencilReset {
        let s8_tok = bos.stencil_tok.unwrap();
        let sf = attachment_flags::HAS_STENCIL_ACTIONS
            | ((LoadAction::Clear as u32) << attachment_flags::STENCIL_LOAD_SHIFT)
            | ((StoreAction::DontCare as u32) << attachment_flags::STENCIL_STORE_SHIFT);
        (
            Some(RenderPassAttachment {
                texture: s8_tok,
                resolve_texture: None,
                load_action: LoadAction::DontCare,
                store_action: StoreAction::DontCare,
                clear_value: [0; 4],
            }),
            sf,
        )
    } else {
        (None, 0)
    };
    let rp = RenderPassDescriptor {
        color_attachments: vec![RenderPassAttachment {
            texture: bos.rt_tok,
            resolve_texture: None,
            load_action: LoadAction::Clear,
            store_action: StoreAction::Store,
            clear_value: clear_blue,
        }],
        depth_stencil_attachment: ds_att,
        render_width: rt_w,
        render_height: rt_h,
        sample_count: 1,
        render_mode,
        stencil_clear_value: 0,
        stencil_flags,
    };
    plan.begin_render_pass_with_desc(rp, false)
        .map_err(|e| format!("begin_render_pass_with_desc: {e:?}"))?;

    // Per-case VS/FS reflection & linkage
    let mut vs_off = OFF_F2_VS_VFD_VAR;
    let mut fs_constlen = 4u32;
    let mut fs_instrlen = 1u32;
    let mut vpc_stride = 10u32;
    let mut pos_loc = 6u32;
    let mut psize_loc = 0xFFu32;
    let mut vs_out_count = 3u32;
    let mut sp_out_reg_count = 2u32;
    let mut vs_out_reg0 = 0x0308_0f04u32;
    let mut vs_out_reg1 = 0x0000_0f00u32;
    let mut vs_vpc_dst0 = 0x0006_0400u32;
    let mut ps_ij0 = 0x0u32;
    let mut ps_sysvals = 2u32;
    let mut repl0 = 0u32;
    let mut interp0 = 0u32;
    let mut uses_bindless_ubo_only = false;

    let (fs_off, fs_full_regs, fs_bstack, fs_flags, ps_out_regid, num_nonpos_var, varmask0, lx_flags, uses_bindless_prefetch) =
        match kind {
            Frame2CaseKind::VfdDmaIndexedVarying
            | Frame2CaseKind::TriStripPrimRestartU16
            | Frame2CaseKind::GmemMultitileStencilReset => (
                OFF_F2_FS_VAR_BARY,
                2u32,
                0u32,
                1u32 << 1, // THREAD128
                0x2u32,
                4u32,
                0x0Fu32,
                linkage_flags::HAS_VARMASK,
                false,
            ),
            Frame2CaseKind::BindlessUboTexPrefetch
            | Frame2CaseKind::Display3kSysmemPrefetch
            | Frame2CaseKind::Display3kGmemPrefetch
            | Frame2CaseKind::Display3kGmemBottomRow => (
                OFF_F2_FS_TEX_UBO_PREFETCH,
                3u32,
                2u32,
                1u32 | (1u32 << 1), // EARLY_PREAMBLE | THREAD128
                0x6u32,
                6u32,
                0x30u32,
                linkage_flags::HAS_VARMASK
                    | linkage_flags::NEED_PIXLOD
                    | linkage_flags::PREFETCH_END_OF_QUAD,
                true,
            ),
            Frame2CaseKind::EoqCount0LateZKill => (
                OFF_F2_FS_DISCARD_LATEZ,
                2u32,
                2u32,
                1u32 << 1, // THREAD128
                0x3u32,
                5u32,
                0x1Fu32,
                linkage_flags::HAS_VARMASK
                    | linkage_flags::FORCE_LATE_Z
                    | linkage_flags::PREFETCH_END_OF_QUAD,
                false,
            ),
            Frame2CaseKind::QuartzCorePntcBaryV6 => {
                vs_off = OFF_F2_V6_VS_PNTC;
                vpc_stride = 15;
                pos_loc = 10;
                psize_loc = 14;
                vs_out_count = 3;
                sp_out_reg_count = 2;
                vs_out_reg0 = 0x0f00_0704u32;
                vs_out_reg1 = 0x0000_010au32;
                vs_vpc_dst0 = 0x000e_0a00u32;
                repl0 = 0x0009_0000u32;
                (
                    OFF_F2_V6_FS_PNTC,
                    2u32,
                    0u32,
                    1u32 << 1, // THREAD128
                    0x2u32,
                    10u32,
                    0x0307u32,
                    linkage_flags::HAS_VARMASK | linkage_flags::PREFETCH_END_OF_QUAD,
                    false,
                )
            }
            Frame2CaseKind::FsFull16Thread64 => {
                fs_constlen = 12;
                // 9 for the A7xx build (reflection); the gen8 build's delay slots need a 10th unit.
                fs_instrlen = crate::smoke_3d::ir3_instrlen(if gen8 {
                    F2_FS_FULL16_THREAD64_IR3_A830
                } else {
                    F2_FS_FULL16_THREAD64_IR3
                });
                vpc_stride = 4;
                pos_loc = 0;
                vs_out_count = 1;
                sp_out_reg_count = 1;
                vs_out_reg0 = 0x0000_0f00u32;
                vs_out_reg1 = 0;
                vs_vpc_dst0 = 0x0000_0000u32;
                ps_ij0 = 0xFC;
                ps_sysvals = 0;
                uses_bindless_ubo_only = true;
                (
                    OFF_F2_FS_FULL16_THREAD64,
                    23u32, // full=23 >= 16 -> THREAD64!
                    2u32,
                    1u32, // EARLY_PREAMBLE ONLY (bit 1 DOUBLE_THREADSIZE = 0!)
                    0x57u32,
                    0u32,
                    0u32,
                    linkage_flags::HAS_VARMASK,
                    false,
                )
            }
            Frame2CaseKind::PvtMemSpill => {
                fs_constlen = 12;
                // 8 for the A7xx build (reflection); the gen8 build's delay slots need a 9th unit.
                fs_instrlen = crate::smoke_3d::ir3_instrlen(if gen8 {
                    F2_FS_PVTMEM_SPILL_IR3_A830
                } else {
                    F2_FS_PVTMEM_SPILL_IR3
                });
                vpc_stride = 4;
                pos_loc = 0;
                vs_out_count = 1;
                sp_out_reg_count = 1;
                vs_out_reg0 = 0x0000_0f00u32;
                vs_out_reg1 = 0;
                vs_vpc_dst0 = 0x0000_0000u32;
                ps_ij0 = 0xFC;
                ps_sysvals = 0;
                uses_bindless_ubo_only = true;
                (
                    OFF_F2_FS_PVTMEM_SPILL,
                    4u32,
                    2u32,
                    1u32 | (1u32 << 1), // EARLY_PREAMBLE | THREAD128
                    0x0Bu32,
                    0u32,
                    0u32,
                    linkage_flags::HAS_VARMASK,
                    false,
                )
            }
            Frame2CaseKind::Half4VsIoColorV8 => {
                // Stage B Run #9 (`air-to-nir-v8` `fc71e23`): Metal `half4` VS input + `half4`
                // smooth varying + `flat half4` varying -> 32-bit VFD/VPC/flat.b with distinct
                // full regs r0.x (pos), r1.x (smooth_col), r2.x (flat_col).
                vs_off = OFF_F2_V8_VS_HALF4_IO;
                vpc_stride = 12;
                pos_loc = 8;
                vs_out_count = 3;
                sp_out_reg_count = 2;
                vs_out_reg0 = 0x0f08_0f04u32;
                vs_out_reg1 = 0x0000_0f00u32;
                vs_vpc_dst0 = 0x0008_0400u32;
                interp0 = 0x0000_5500u32; // loc 0..3 smooth, loc 4..7 FLAT
                (
                    OFF_F2_V8_FS_HALF4_IO,
                    4u32,
                    0u32,
                    1u32 << 1, // THREAD128
                    0x0Au32,   // r2.z
                    8u32,
                    0x00FFu32,
                    linkage_flags::HAS_VARMASK,
                    false,
                )
            }
            Frame2CaseKind::LongCsInstrlenGt127IndirectTail | Frame2CaseKind::CsSsbo8BitV9 => {
                unreachable!()
            }
        };
    // The flags above are the A7xx reflection. Gen8 has no double threadsize, so its build of
    // these FS reflects THREAD64 (DOUBLE_THREADSIZE clear) and the A8XX emitter refuses THREAD128.
    let fs_flags = if gen8 { fs_flags & !(1u32 << 1) } else { fs_flags };

    let pso = RenderPipelineState {
        vs_shader: bos.shader_tok,
        vs_offset: vs_off,
        vs_constlen_vec4s: 8,
        vs_instrlen: 1,
        vs_full_regs: 3,
        vs_half_regs: 0,
        vs_branchstack: 0,
        vs_flags: 0,
        fs_shader: bos.shader_tok,
        fs_offset: fs_off,
        fs_constlen_vec4s: fs_constlen,
        fs_instrlen,
        fs_full_regs,
        fs_half_regs: 0,
        fs_branchstack: fs_bstack,
        fs_flags,
        vpc_stride,
        pos_loc,
        psize_loc,
        num_nonpos_var,
        vs_out_count,
        vfd_vertex_regid: 0xFC,
        vfd_instance_regid: 0xFC,
        ps_ij_persp_pixel_regid: ps_ij0,
        vs_out_reg: [vs_out_reg0, vs_out_reg1, 0, 0],
        vs_vpc_dst: [vs_vpc_dst0, 0, 0, 0],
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
        ps_output_regid: ps_out_regid,
        ps_sysval_regs: ps_sysvals,
    };

    let mut lx = NmRenderPipelineLinkageExtPayload::default();
    lx.flags = lx_flags;
    lx.sp_out_reg_count = sp_out_reg_count;
    lx.sp_vpc_dst_count = 1;
    lx.fs_ij_regid[0] = ps_ij0;
    lx.vs_out_reg[0] = vs_out_reg0;
    lx.vs_out_reg[1] = vs_out_reg1;
    lx.vs_vpc_dst[0] = vs_vpc_dst0;
    lx.varmask[0] = varmask0;
    lx.vpc_interp_mode[0] = interp0;
    lx.vpc_ps_repl_mode[0] = repl0;

    if kind == Frame2CaseKind::PvtMemSpill {
        let pvt_tok = bos.pvtmem_tok.unwrap();
        let ext2 = NmRenderPipelineExt2Payload {
            fs_pvtmem_va: bos.pvtmem_va,
            fs_pvtmem_size_per_item: F2_PVTMEM_PER_ITEM,
            fs_pvtmem_total_size: F2_PVTMEM_PER_SP,
            ..NmRenderPipelineExt2Payload::default()
        };
        plan.bind_render_pipeline_full_ext2(pso, None, Some(lx), Some(ext2), vec![pvt_tok], 0)
            .map_err(|e| format!("bind_render_pipeline_full_ext2: {e:?}"))?;
    } else {
        plan.bind_render_pipeline_full(pso, None, Some(lx))
            .map_err(|e| format!("bind_render_pipeline_full: {e:?}"))?;
    }

    plan.set_viewport_and_scissor(
        ViewportRect {
            origin_x: 0.0,
            origin_y: 0.0,
            width: rt_w as f32,
            height: rt_h as f32,
            znear: 0.0,
            zfar: 1.0,
        },
        ScissorRect {
            x: 0,
            y: 0,
            width: rt_w,
            height: rt_h,
        },
        0,
    )
    .map_err(|e| format!("set_viewport_and_scissor: {e:?}"))?;

    // VFD vertex input: 1 binding (stride 40B) + 3 attributes (pos, col, uv).
    // For Display3kGmemBottomRow & GmemMultitileStencilReset Draw #1, start at vertex 5 (byte offset 200) -> fullscreen [-1..+1] quad!
    let vtx_offset = if matches!(
        kind,
        Frame2CaseKind::Display3kGmemBottomRow | Frame2CaseKind::GmemMultitileStencilReset
    ) {
        5 * 40
    } else {
        0
    };
    plan.set_vertex_buffers(
        vec![VertexBufferBindingSpec {
            buffer: bos.vtx_tok,
            offset: vtx_offset,
            stride: 40,
            per_instance: false,
        }],
        vec![
            VertexAttributeSpec {
                buffer_index: 0,
                offset: 0,
                format: VertexFormat::Float4,
                dst_regid: 0x0, // r0.xyzw
            },
            VertexAttributeSpec {
                buffer_index: 0,
                offset: 16,
                format: VertexFormat::Float4,
                dst_regid: 0x4, // r1.xyzw
            },
            VertexAttributeSpec {
                buffer_index: 0,
                offset: 32,
                format: VertexFormat::Float2,
                dst_regid: 0x8, // r2.xy
            },
        ],
    )
    .map_err(|e| format!("set_vertex_buffers: {e:?}"))?;

    if uses_bindless_prefetch {
        plan.set_graphics_bindless_with_refs(
            1, // SP_GFX_BINDLESS_BASE[1] matching --fs-desc-set-1
            bos.bindless_tok,
            vec![(bos.ubo_tok, 1), (bos.tex_tok, 1)],
        )
        .map_err(|e| format!("set_graphics_bindless_with_refs: {e:?}"))?;

        let mut pf = NmFsPrefetchPayload::default();
        pf.count = 1;
        pf.ij_write_disable = 0;
        pf.end_of_quad = 1;
        pf.cmds[0] = NmFsPrefetchCmd {
            samp_bindless_id: 160,
            tex_bindless_id: 32,
            src: 4, // uv varying loc 4
            samp_id: 1,
            tex_id: 1,
            dst: 2, // r0.zw / r1.xy
            wrmask: 0xF,
            half_precision: 0,
            bindless: 1,
            cmd: 1, // TEX_PREFETCH_SAM
            reserved: 0,
        };
        plan.set_fs_prefetch(pf)
            .map_err(|e| format!("set_fs_prefetch: {e:?}"))?;
    } else if uses_bindless_ubo_only {
        plan.set_graphics_bindless_with_refs(
            1,
            bos.bindless_tok,
            vec![(bos.ubo_tok, 1)],
        )
        .map_err(|e| format!("set_graphics_bindless_with_refs(ubo): {e:?}"))?;
        let imm_words: [u32; 4] = if kind == Frame2CaseKind::FsFull16Thread64 {
            [0x0000_ffff, 0x4f7f_fffe, 0x3d4c_cccd, 0]
        } else {
            [0x0000_ffff, 0x4f7f_fffe, 0x3c80_0000, 0]
        };
        let mut imm_bytes = Vec::with_capacity(16);
        for w in imm_words {
            imm_bytes.extend_from_slice(&w.to_le_bytes());
        }
        plan.set_graphics_constants(4, 8, imm_bytes)
            .map_err(|e| format!("set_graphics_constants(imm@8): {e:?}"))?;
    } else if kind == Frame2CaseKind::QuartzCorePntcBaryV6 {
        let mut imm_bytes = Vec::with_capacity(16);
        for w in [0x3f00_0000u32, 0, 0, 0] {
            imm_bytes.extend_from_slice(&w.to_le_bytes());
        }
        plan.set_graphics_constants(4, 0, imm_bytes)
            .map_err(|e| format!("set_graphics_constants(pntc): {e:?}"))?;
        let pf = NmFsPrefetchPayload {
            count: 0,
            ij_write_disable: 0,
            end_of_quad: 1,
            reserved: 0,
            cmds: [NmFsPrefetchCmd::default(); 4],
        };
        plan.set_fs_prefetch(pf)
            .map_err(|e| format!("set_fs_prefetch(pntc): {e:?}"))?;
    } else if kind == Frame2CaseKind::EoqCount0LateZKill {
        // Upload zeroed FS c0.x (stage 4 = SB6_FS_SHADER) so `cmps.s.ne hup0.x, h(1), hc0.x` in kill path is deterministic.
        plan.set_graphics_constants(4, 0, vec![0u8; 16])
            .map_err(|e| format!("set_graphics_constants: {e:?}"))?;
        // Explicitly exercise count=0, end_of_quad=1 (QuartzCore fixed_frag_lph_cph, #337).
        let pf = NmFsPrefetchPayload {
            count: 0,
            ij_write_disable: 0,
            end_of_quad: 1,
            reserved: 0,
            cmds: [NmFsPrefetchCmd::default(); 4],
        };
        plan.set_fs_prefetch(pf)
            .map_err(|e| format!("set_fs_prefetch(count=0,eoq=1): {e:?}"))?;
    }

    let (prim_type, index_count) = if kind == Frame2CaseKind::TriStripPrimRestartU16 {
        (PrimitiveType::TriangleStrip, 9)
    } else {
        (PrimitiveType::TriangleList, 6)
    };
    plan.draw_indexed_primitives(
        prim_type,
        bos.idx_tok,
        0,
        IndexType::UInt16,
        index_count,
        1,
        0,
        0,
    )
    .map_err(|e| format!("draw_indexed_primitives: {e:?}"))?;

    if kind == Frame2CaseKind::GmemMultitileStencilReset {
        // Draw #2: enable STENCIL_ENABLE | NOTEQUAL | REF=0 (culled everywhere against cleared 0 stencil!).
        // On multi-tile GMEM (1536x1536, >=4 tiles, tile_count_y>=2), Tile k>=1 MUST reset Metal's
        // default disabled stencil state before replaying Draw #1 — otherwise Draw #1 would inherit
        // this Draw #2 stencil state and be culled across every tile after Tile (0,0)!
        let not_equal_keep = (1u32 << 16) | (CompareFunc::NotEqual as u32);
        plan.set_depth_stencil_state(DepthStencilState {
            depth_test_enable: false,
            depth_write_enable: false,
            depth_compare_func: CompareFunc::Always,
            stencil_enable: true,
            stencil_front_word: not_equal_keep,
            stencil_back_word: not_equal_keep,
            stencil_read_mask: 0xFF,
            stencil_back_read_mask: 0xFF,
            stencil_write_mask: 0x00,
            stencil_back_write_mask: 0x00,
            stencil_ref: 0,
            stencil_back_ref: 0,
        })
        .map_err(|e| format!("set_depth_stencil_state(stencil_reset): {e:?}"))?;

        // Rebind vertex buffer at vertex 17 (center orange quad) so a broken stencil test visibly
        // fails by painting BGRA_ORANGE at center (768, 768).
        plan.set_vertex_buffers(
            vec![VertexBufferBindingSpec {
                buffer: bos.vtx_tok,
                offset: 17 * 40,
                stride: 40,
                per_instance: false,
            }],
            vec![
                VertexAttributeSpec {
                    buffer_index: 0,
                    offset: 0,
                    format: VertexFormat::Float4,
                    dst_regid: 0x0,
                },
                VertexAttributeSpec {
                    buffer_index: 0,
                    offset: 16,
                    format: VertexFormat::Float4,
                    dst_regid: 0x4,
                },
                VertexAttributeSpec {
                    buffer_index: 0,
                    offset: 32,
                    format: VertexFormat::Float2,
                    dst_regid: 0x8,
                },
            ],
        )
        .map_err(|e| format!("set_vertex_buffers(draw2): {e:?}"))?;

        plan.draw_indexed_primitives(
            PrimitiveType::TriangleList,
            bos.idx_tok,
            0,
            IndexType::UInt16,
            6,
            1,
            0,
            0,
        )
        .map_err(|e| format!("draw_indexed_primitives(draw2): {e:?}"))?;
    }

    if kind == Frame2CaseKind::QuartzCorePntcBaryV6 {
        // Also draw a 32x32 PointList sprite at vertex 4 -> screen (32, 32) to prove
        // VARYING_SLOT_PSIZ + VARYING_SLOT_PNTC (VPC_VARYING_REPLACE_MODE) on live silicon!
        plan.draw_primitives(PrimitiveType::PointList, 4, 1, 1, 0)
            .map_err(|e| format!("draw_primitives(PointList): {e:?}"))?;
    }

    plan.end_render_pass()
        .map_err(|e| format!("end_render_pass: {e:?}"))?;

    let frozen = plan
        .freeze_to_batch(&reg, &mut cache, 0)
        .map_err(|e| format!("freeze_to_batch: {e:?}"))?;
    Ok(frozen.batch_bytes)
}

fn px_close(got: [u8; 4], exp: [u8; 4], tol: u8) -> bool {
    got.iter()
        .zip(exp.iter())
        .all(|(&a, &b)| a.abs_diff(b) <= tol)
}

fn read_pixel_at(
    client: &mut NmrpClient,
    bo_id: u64,
    stride: u32,
    x: u32,
    y: u32,
) -> Result<[u8; 4], String> {
    let off = u64::from(y) * u64::from(stride) + u64::from(x) * 4;
    let raw = client
        .bo_read(bo_id, off, 4)
        .map_err(|e| format!("bo_read({x},{y}): {e:?}"))?;
    if raw.len() != 4 {
        return Err(format!("bo_read({x},{y}) short read {}", raw.len()));
    }
    Ok([raw[0], raw[1], raw[2], raw[3]])
}

/// Run all 5 Frame #2 WindowServer/QuartzCore silicon stress probes against live `sheng` `pm4-runner`.
/// Each case runs in an isolated session and captures full devcd + resets GPU context on hang/fault.
pub fn run_rpc_smoke_frame2(addr: &str, timeout: Duration) -> Smoke3dSuiteReport {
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

    match client.hello() {
        Ok(hi) => {
            rep.chip_id = hi.chip_id;
            rep.gmem_bytes = hi.gmem_bytes;
            rep.gmem_base = hi.gmem_base;
            if let Some(outcome) = hello_chip_unsupported(hi.chip_id) {
                rep.cases.push(outcome);
                return rep;
            }
        }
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
    }

    let cases: [(&str, Frame2CaseKind); 14] = [
        (
            "f2_case1_vfd_dma_indexed_varying",
            Frame2CaseKind::VfdDmaIndexedVarying,
        ),
        (
            "f2_case2_bindless_ubo_tex_prefetch",
            Frame2CaseKind::BindlessUboTexPrefetch,
        ),
        (
            "f2_case3_eoq_count0_latez_kill",
            Frame2CaseKind::EoqCount0LateZKill,
        ),
        (
            "f2_case4_display_3048x2032_sysmem_prefetch",
            Frame2CaseKind::Display3kSysmemPrefetch,
        ),
        (
            "f2_case5_display_3048x2032_gmem_prefetch",
            Frame2CaseKind::Display3kGmemPrefetch,
        ),
        (
            "f2_case6_quartzcore_pntc_bary_v6",
            Frame2CaseKind::QuartzCorePntcBaryV6,
        ),
        (
            "f2_case7_fs_full16_thread64",
            Frame2CaseKind::FsFull16Thread64,
        ),
        ("f2_case8_pvtmem_spill", Frame2CaseKind::PvtMemSpill),
        (
            "f2_case9_long_cs_instrlen_gt127_indirect_tail",
            Frame2CaseKind::LongCsInstrlenGt127IndirectTail,
        ),
        (
            "f2_case10_display_3048x2032_gmem_bottom_row",
            Frame2CaseKind::Display3kGmemBottomRow,
        ),
        (
            "f2_case11_half4_vs_io_color",
            Frame2CaseKind::Half4VsIoColorV8,
        ),
        (
            "f2_case12_tristrip_prim_restart_u16",
            Frame2CaseKind::TriStripPrimRestartU16,
        ),
        (
            "f2_case13_gmem_multitile_stencil_reset",
            Frame2CaseKind::GmemMultitileStencilReset,
        ),
        ("f2_case14_cs_ssbo_8bit_v9", Frame2CaseKind::CsSsbo8BitV9),
    ];

    for (idx, (name, kind)) in cases.into_iter().enumerate() {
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

        let is_3k = matches!(
            kind,
            Frame2CaseKind::Display3kSysmemPrefetch
                | Frame2CaseKind::Display3kGmemPrefetch
                | Frame2CaseKind::Display3kGmemBottomRow
        );
        let is_stencil_gmem = kind == Frame2CaseKind::GmemMultitileStencilReset;
        let is_sampled_rt = is_3k || is_stencil_gmem;
        let is_cs = matches!(
            kind,
            Frame2CaseKind::LongCsInstrlenGt127IndirectTail | Frame2CaseKind::CsSsbo8BitV9
        );
        let rt_bytes = if is_3k {
            DISPLAY_BYTES
        } else if is_stencil_gmem {
            STENCIL_GMEM_BYTES
        } else if is_cs {
            4096
        } else {
            256 * 256 * 4
        };
        let rt_stride = if is_3k {
            DISPLAY_STRIDE
        } else if is_stencil_gmem {
            STENCIL_GMEM_STRIDE
        } else {
            256 * 4
        };
        let coh = CoherencyMode::NonCoherent as u32;

        let allocs = (|| {
            let (shader_tok, shader_addr) = client.bo_alloc(F2_SHADER_BO_BYTES, 4096, 0, coh)?;
            let (vtx_tok, vtx_addr) = client.bo_alloc(F2_VTX_BO_BYTES, 4096, 0, coh)?;
            let (idx_tok, idx_addr) = client.bo_alloc(F2_IDX_BO_BYTES, 4096, 0, coh)?;
            let (ubo_tok, ubo_addr) = client.bo_alloc(F2_UBO_BO_BYTES, 4096, 0, coh)?;
            let (tex_tok, tex_addr) = client.bo_alloc(F2_TEX_BO_BYTES, 4096, 0, coh)?;
            let (bindless_tok, bindless_addr) =
                client.bo_alloc(F2_BINDLESS_BO_BYTES, 4096, 0, coh)?;
            let (rt_tok, rt_addr) = client.bo_alloc(rt_bytes, 4096, 0, coh)?;
            let (pvtmem_tok, pvtmem_va) = if kind == Frame2CaseKind::PvtMemSpill {
                let (ptok, paddr) = client.bo_alloc(F2_PVTMEM_BO_BYTES, 4096, 0, coh)?;
                (Some(ptok), paddr.va)
            } else {
                (None, 0)
            };
            let (stencil_tok, stencil_va) = if is_stencil_gmem {
                let s8 = compute_tiled63_layout(
                    STENCIL_GMEM_W,
                    STENCIL_GMEM_H,
                    PixelFormat::Stencil8 as u16,
                    1,
                    1,
                )
                .expect("1536x1536 Stencil8 TILE6_3 layout");
                let (stok, saddr) = client.bo_alloc(s8.total_bo_bytes, 4096, 0, coh)?;
                (Some(stok), saddr.va)
            } else {
                (None, 0)
            };
            Ok(Frame2Bos {
                shader_tok,
                shader_va: shader_addr.va,
                vtx_tok,
                vtx_va: vtx_addr.va,
                idx_tok,
                idx_va: idx_addr.va,
                ubo_tok,
                ubo_va: ubo_addr.va,
                tex_tok,
                tex_va: tex_addr.va,
                bindless_tok,
                bindless_va: bindless_addr.va,
                rt_tok,
                rt_va: rt_addr.va,
                pvtmem_tok,
                pvtmem_va,
                stencil_tok,
                stencil_va,
            })
        })();

        let bos = match allocs {
            Ok(b) => b,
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

        let table_bytes = match pack_f2_bindless_table(kind, bos.ubo_va, bos.tex_va, bos.rt_va, rep.chip_id) {
            Ok(t) => t,
            Err(d) => {
                rep.cases.push(Smoke3dCaseOutcome {
                    name: name.into(),
                    class: TestResultClass::Fault,
                    ib_segments: 0,
                    ib_words: 0,
                    elapsed_us: 0,
                    fb_sha256: String::new(),
                    detail: d,
                });
                let _ = client.reset_gpu_context();
                continue;
            }
        };

        let upload = (|| {
            client.bo_write(bos.shader_tok.id, 0, &pack_f2_shader_bo_image(rep.chip_id))?;
            client.bo_write(bos.vtx_tok.id, 0, &pack_f2_vertex_bo_image())?;
            client.bo_write(bos.idx_tok.id, 0, &pack_f2_index_bo_image(kind))?;
            client.bo_write(bos.ubo_tok.id, 0, &pack_f2_ubo_bo_image(kind))?;
            client.bo_write(bos.tex_tok.id, 0, &pack_f2_tex_bo_image())?;
            client.bo_write(bos.bindless_tok.id, 0, &table_bytes)?;
            if kind == Frame2CaseKind::CsSsbo8BitV9 {
                client.bo_write(bos.rt_tok.id, 0, &vec![F2_SSBO8_SENTINEL; 4096])?;
            } else if is_cs {
                client.bo_write(bos.rt_tok.id, 0, &vec![0u8; 4096])?;
            }
            Ok(())
        })();
        if let Err(e) = upload {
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

        let batch = match build_frame2_batch((idx as u64) + 101, as_gen, bos, kind, rep.chip_id) {
            Ok(b) => b,
            Err(d) => {
                rep.cases.push(Smoke3dCaseOutcome {
                    name: name.into(),
                    class: TestResultClass::Fault,
                    ib_segments: 0,
                    ib_words: 0,
                    elapsed_us: 0,
                    fb_sha256: String::new(),
                    detail: d,
                });
                let _ = client.reset_gpu_context();
                continue;
            }
        };

        let em = match emit_batch_to_ibs(&batch, as_gen, crate::smoke_3d::live_rd_path(name).as_deref(), rep.chip_id) {
            Ok(e) => e,
            Err(d) => {
                rep.cases.push(Smoke3dCaseOutcome {
                    name: name.into(),
                    class: TestResultClass::Fault,
                    ib_segments: 0,
                    ib_words: 0,
                    elapsed_us: 0,
                    fb_sha256: String::new(),
                    detail: d,
                });
                let _ = client.reset_gpu_context();
                continue;
            }
        };

        let slices: Vec<&[u32]> = em.segments.iter().map(|v| v.as_slice()).collect();
        let mut bo_refs = vec![
            bos.shader_tok.id,
            bos.vtx_tok.id,
            bos.idx_tok.id,
            bos.ubo_tok.id,
            bos.tex_tok.id,
            bos.bindless_tok.id,
            bos.rt_tok.id,
        ];
        if let Some(ptok) = bos.pvtmem_tok {
            bo_refs.push(ptok.id);
        }
        if let Some(stok) = bos.stencil_tok {
            bo_refs.push(stok.id);
        }

        match client.submit_ibs(&slices, &bo_refs, 5000) {
            Err(e) => {
                let (cls, detail) = classify_rpc_err(&e);
                if rep.coredump_excerpt.is_empty() {
                    if let Ok(dump) = client.capture_dev_coredump(name) {
                        rep.coredump_excerpt = dump.chars().take(1536).collect();
                    }
                }
                rep.cases.push(Smoke3dCaseOutcome {
                    name: name.into(),
                    class: cls,
                    ib_segments: em.segments.len(),
                    ib_words: em.total_words,
                    elapsed_us: 0,
                    fb_sha256: String::new(),
                    detail,
                });
                let _ = client.reset_gpu_context();
            }
            Ok(sub) => {
                let mut mismatches: Vec<String> = Vec::new();
                let mut sha = String::new();
                if kind == Frame2CaseKind::CsSsbo8BitV9 {
                    match client.bo_read(bos.rt_tok.id, 0, F2_SSBO8_BYTES + 1) {
                        Ok(raw) => {
                            sha = sha256_hex(&raw);
                            for i in 0..F2_SSBO8_BYTES {
                                let got = raw[i];
                                let exp = expected_ssbo8_dst(i);
                                if got != exp {
                                    mismatches.push(format!(
                                        "ssbo8_dst[{i}] got=0x{got:02x} exp=0x{exp:02x}"
                                    ));
                                    if mismatches.len() >= 6 {
                                        break;
                                    }
                                }
                            }
                            let sentinel = raw[F2_SSBO8_BYTES];
                            if sentinel != F2_SSBO8_SENTINEL {
                                mismatches.push(format!(
                                    "ssbo8_sentinel[{}] got=0x{sentinel:02x} exp=0x{:02x}",
                                    F2_SSBO8_BYTES, F2_SSBO8_SENTINEL
                                ));
                            }
                        }
                        Err(e) => mismatches.push(format!("bo_read(ssbo8_dst) failed: {e:?}")),
                    }
                } else if is_cs {
                    match client.bo_read(bos.rt_tok.id, 0, F2_CS_ELEMS * 4) {
                        Ok(raw) => {
                            sha = sha256_hex(&raw);
                            for i in 0..F2_CS_ELEMS {
                                let got = u32::from_le_bytes([
                                    raw[i * 4],
                                    raw[i * 4 + 1],
                                    raw[i * 4 + 2],
                                    raw[i * 4 + 3],
                                ]);
                                let exp = expected_long_cs_word(0xA5A5_0000u32 | (i as u32));
                                if got != exp {
                                    mismatches.push(format!(
                                        "cs_out[{i}] got=0x{got:08x} exp=0x{exp:08x}"
                                    ));
                                    if mismatches.len() >= 4 {
                                        break;
                                    }
                                }
                            }
                        }
                        Err(e) => mismatches.push(format!("bo_read(cs_out) failed: {e:?}")),
                    }
                } else if !is_sampled_rt {
                    match client.bo_read(bos.rt_tok.id, 0, rt_bytes as usize) {
                        Ok(fb) => {
                            sha = sha256_hex(&fb);
                            if let Some(p) = crate::smoke_3d::live_rd_path(name) {
                                let _ = std::fs::write(p.with_extension("bgra"), &fb);
                            }
                            let px = |x: usize, y: usize| -> [u8; 4] {
                                let o = (y * 256 + x) * 4;
                                [fb[o], fb[o + 1], fb[o + 2], fb[o + 3]]
                            };
                            let checks: Vec<(&str, usize, usize, [u8; 4], u8)> = match kind {
                                Frame2CaseKind::VfdDmaIndexedVarying => vec![
                                    ("outside_tl", 16, 16, BGRA_BLUE, 0),
                                    ("inside_center", 128, 128, BGRA_VARYING_GREEN, 1),
                                    ("inside_br", 170, 170, BGRA_VARYING_GREEN, 1),
                                ],
                                Frame2CaseKind::TriStripPrimRestartU16 => vec![
                                    ("outside_tl", 16, 16, BGRA_BLUE, 0),
                                    ("left_quad", 50, 128, BGRA_VARYING_GREEN, 1),
                                    ("right_quad", 204, 128, BGRA_ORANGE, 1),
                                    ("gap_left", 110, 128, BGRA_BLUE, 0),
                                    ("gap_top", 128, 80, BGRA_BLUE, 0),
                                    ("gap_center", 128, 128, BGRA_BLUE, 0),
                                    ("gap_bottom", 128, 176, BGRA_BLUE, 0),
                                    ("gap_right", 146, 128, BGRA_BLUE, 0),
                                ],
                                Frame2CaseKind::BindlessUboTexPrefetch => vec![
                                    ("outside_tl", 16, 16, BGRA_BLUE, 0),
                                    ("inside_center", 128, 128, BGRA_TEX_TINTED, 2),
                                    ("inside_br", 170, 170, BGRA_TEX_TINTED, 2),
                                ],
                                Frame2CaseKind::EoqCount0LateZKill => vec![
                                    ("outside_tl", 16, 16, BGRA_BLUE, 0),
                                    ("discarded_left", 96, 128, BGRA_BLUE, 0),
                                    ("kept_right", 160, 128, BGRA_VARYING_GREEN, 1),
                                ],
                                Frame2CaseKind::FsFull16Thread64 => vec![
                                    ("outside_tl", 16, 16, BGRA_BLUE, 0),
                                    ("inside_center", 128, 128, BGRA_FULL16_OUT, 2),
                                    ("inside_br", 170, 170, BGRA_FULL16_OUT, 2),
                                ],
                                Frame2CaseKind::PvtMemSpill => vec![
                                    ("outside_tl", 16, 16, BGRA_BLUE, 0),
                                    ("inside_center", 128, 128, BGRA_PVTMEM_OUT, 2),
                                    ("inside_br", 170, 170, BGRA_PVTMEM_OUT, 2),
                                ],
                                Frame2CaseKind::Half4VsIoColorV8 => vec![
                                    ("outside_tl", 16, 16, BGRA_BLUE, 0),
                                    ("inside_tl", 96, 96, BGRA_V8_HALF4_OUT, 1),
                                    ("inside_center", 128, 128, BGRA_V8_HALF4_OUT, 1),
                                    ("inside_br", 160, 160, BGRA_V8_HALF4_OUT, 1),
                                ],
                                Frame2CaseKind::QuartzCorePntcBaryV6 => {
                                    // Verify outside clear, TriangleList bary.f col.b == 64 & alpha == 255,
                                    // AND PointList [[point_coord]] gradient across 32x32 sprite [16..48, 16..48]!
                                    let out_br = px(240, 240);
                                    if out_br != BGRA_BLUE {
                                        mismatches.push(format!(
                                            "outside_br(240,240) got={out_br:?} exp={BGRA_BLUE:?}"
                                        ));
                                    }
                                    let tri = px(128, 128);
                                    if tri[0].abs_diff(64) > 2 || tri[3] != 255 {
                                        mismatches.push(format!(
                                            "tri_bary(128,128) got={tri:?} exp B~64 A=255"
                                        ));
                                    }
                                    let p_tl = px(18, 18); // pc ~ (0.08, 0.08): R~10, G~138, B=64
                                    let p_mid = px(32, 32); // pc ~ (0.50, 0.50): R~64, G~191, B=64
                                    let p_br = px(46, 46); // pc ~ (0.92, 0.92): R~117, G~245, B=64
                                    if p_mid[0].abs_diff(64) > 2
                                        || p_mid[1].abs_diff(191) > 16
                                        || p_mid[2].abs_diff(64) > 16
                                        || p_br[2] < p_tl[2].saturating_add(70)
                                        || p_br[1] < p_tl[1].saturating_add(70)
                                    {
                                        mismatches.push(format!(
                                            "pntc_sprite tl={p_tl:?} mid={p_mid:?} br={p_br:?}"
                                        ));
                                    }
                                    Vec::new()
                                }
                                _ => Vec::new(),
                            };
                            for (lbl, x, y, exp, tol) in checks {
                                let got = px(x, y);
                                if !px_close(got, exp, tol) {
                                    mismatches.push(format!("{lbl}({x},{y}) got={got:?} exp={exp:?}"));
                                }
                            }
                        }
                        Err(e) => mismatches.push(format!("bo_read failed: {e:?}")),
                    }
                } else {
                    // Sample strategic coordinates across 3048x2032 or 1536x1536 multi-tile GMEM targets
                    let pts: Vec<(&str, u32, u32, [u8; 4], u8)> =
                        if kind == Frame2CaseKind::GmemMultitileStencilReset {
                            vec![
                                ("top_tile_left", 64u32, 64u32, BGRA_VARYING_GREEN, 1u8),
                                ("top_tile_mid", 768u32, 64u32, BGRA_VARYING_GREEN, 1u8),
                                ("top_tile_right", 1472u32, 64u32, BGRA_VARYING_GREEN, 1u8),
                                ("center_draw2_culled", 768u32, 768u32, BGRA_VARYING_GREEN, 1u8),
                                ("bot_tile_left", 64u32, 1472u32, BGRA_VARYING_GREEN, 1u8),
                                ("bot_tile_mid", 768u32, 1472u32, BGRA_VARYING_GREEN, 1u8),
                                ("bot_tile_right", 1472u32, 1472u32, BGRA_VARYING_GREEN, 1u8),
                            ]
                        } else if kind == Frame2CaseKind::Display3kGmemBottomRow {
                            vec![
                                ("top_tl", 16u32, 16u32, BGRA_TEX_TINTED, 2u8),
                                ("center", 1524u32, 1016u32, BGRA_TEX_TINTED, 2u8),
                                ("bottom_row_left", 16u32, 2024u32, BGRA_TEX_TINTED, 2u8),
                                ("bottom_row_mid", 1524u32, 2024u32, BGRA_TEX_TINTED, 2u8),
                                ("bottom_row_right", 3030u32, 2024u32, BGRA_TEX_TINTED, 2u8),
                            ]
                        } else {
                            vec![
                                ("outside_tl", 16u32, 16u32, BGRA_BLUE, 0u8),
                                ("outside_br", 3030u32, 2016u32, BGRA_BLUE, 0u8),
                                ("inside_center", 1524u32, 1016u32, BGRA_TEX_TINTED, 2u8),
                                ("inside_q4", 2100u32, 1400u32, BGRA_TEX_TINTED, 2u8),
                            ]
                        };
                    let mut sample_buf = Vec::with_capacity(pts.len() * 4);
                    for (lbl, x, y, exp, tol) in pts {
                        match read_pixel_at(&mut client, bos.rt_tok.id, rt_stride, x, y) {
                            Ok(got) => {
                                sample_buf.extend_from_slice(&got);
                                if !px_close(got, exp, tol) {
                                    mismatches.push(format!("{lbl}({x},{y}) got={got:?} exp={exp:?}"));
                                }
                            }
                            Err(e) => mismatches.push(e),
                        }
                    }
                    sha = sha256_hex(&sample_buf);
                }

                let (cls, detail) = if mismatches.is_empty() {
                    (
                        TestResultClass::Pass,
                        format!(
                            "{name} passed with verified {} output ({} us)",
                            if is_cs { "compute" } else { "pixel" },
                            sub.elapsed_us
                        ),
                    )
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

                for id in bo_refs.into_iter().rev() {
                    let _ = client.bo_free(id);
                }
                let _ = client.session_close();
            }
        }
    }

    if let Ok(ctrs) = client.query_counters() {
        rep.counters_after = ctrs;
    }
    rep.all_passed = rep.cases.len() == cases.len() && rep.cases.iter().all(|c| c.class.is_pass());
    rep
}

#[cfg(test)]
mod tests {
    use super::*;
    use native_metal_schema::{ResourceKind, ADRENO740_CHIP_ID};
    use std::path::Path;
    use std::process::Command;

    #[test]
    fn offline_frame2_batches_emit_valid_pm4_and_decode_via_cffdump() {
        let mk = |id: u64, kind: ResourceKind| NmResourceToken {
            id,
            generation: 1,
            kind: kind as u16,
            flags: 0,
        };
        let bos = Frame2Bos {
            shader_tok: mk(1, ResourceKind::Buffer),
            shader_va: 0x1_0010_0000,
            vtx_tok: mk(2, ResourceKind::Buffer),
            vtx_va: 0x1_0011_0000,
            idx_tok: mk(3, ResourceKind::Buffer),
            idx_va: 0x1_0012_0000,
            ubo_tok: mk(4, ResourceKind::Buffer),
            ubo_va: 0x1_0013_0000,
            tex_tok: mk(5, ResourceKind::Texture2D),
            tex_va: 0x1_0014_0000,
            bindless_tok: mk(6, ResourceKind::Buffer),
            bindless_va: 0x1_0015_0000,
            rt_tok: mk(7, ResourceKind::Texture2D),
            rt_va: 0x1_0100_0000,
            pvtmem_tok: Some(mk(8, ResourceKind::Buffer)),
            pvtmem_va: 0x1_0400_0000,
            stencil_tok: Some(mk(9, ResourceKind::Texture2D)),
            stencil_va: 0x1_0600_0000,
        };

        let table = pack_f2_bindless_table(
            Frame2CaseKind::BindlessUboTexPrefetch,
            bos.ubo_va,
            bos.tex_va,
            bos.rt_va,
            ADRENO740_CHIP_ID,
        )
        .unwrap();
        assert_eq!(table.len(), F2_BINDLESS_BO_BYTES as usize);
        // Verify UBO slot 0, Tex slot 32, and Sampler slot 160 are non-zero.
        assert!(table[0..8].iter().any(|&b| b != 0));
        assert!(table[32 * 64..32 * 64 + 64].iter().any(|&b| b != 0));
        assert!(table[160 * 64..160 * 64 + 16].iter().any(|&b| b != 0));
        let cs_table = pack_f2_bindless_table(
            Frame2CaseKind::LongCsInstrlenGt127IndirectTail,
            bos.ubo_va,
            bos.tex_va,
            bos.rt_va,
            ADRENO740_CHIP_ID,
        )
        .unwrap();
        assert!(cs_table[0..64].iter().any(|&b| b != 0));
        assert!(cs_table[64..128].iter().any(|&b| b != 0));
        let cs8_table = pack_f2_bindless_table(
            Frame2CaseKind::CsSsbo8BitV9,
            bos.ubo_va,
            bos.tex_va,
            bos.rt_va,
            ADRENO740_CHIP_ID,
        )
        .unwrap();
        assert!(cs8_table[0..64].iter().any(|&b| b != 0));
        assert!(cs8_table[64..128].iter().any(|&b| b != 0));

        let td = std::env::temp_dir().join(format!("nm_smoke_f2_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&td);
        let cffdump =
            Path::new("/home/rinnrei/Project/23-Temp/sheng-gpu-golden-capture/tools/cffdump");

        let cases = [
            ("f2_case1", Frame2CaseKind::VfdDmaIndexedVarying),
            ("f2_case2", Frame2CaseKind::BindlessUboTexPrefetch),
            ("f2_case3", Frame2CaseKind::EoqCount0LateZKill),
            ("f2_case4", Frame2CaseKind::Display3kSysmemPrefetch),
            ("f2_case5", Frame2CaseKind::Display3kGmemPrefetch),
            ("f2_case6", Frame2CaseKind::QuartzCorePntcBaryV6),
            ("f2_case7", Frame2CaseKind::FsFull16Thread64),
            ("f2_case8", Frame2CaseKind::PvtMemSpill),
            ("f2_case9", Frame2CaseKind::LongCsInstrlenGt127IndirectTail),
            ("f2_case10", Frame2CaseKind::Display3kGmemBottomRow),
            ("f2_case11", Frame2CaseKind::Half4VsIoColorV8),
            ("f2_case12", Frame2CaseKind::TriStripPrimRestartU16),
            ("f2_case13", Frame2CaseKind::GmemMultitileStencilReset),
            ("f2_case14", Frame2CaseKind::CsSsbo8BitV9),
        ];

        for (i, (name, kind)) in cases.into_iter().enumerate() {
            let bytes = build_frame2_batch((i as u64) + 1, 1, bos, kind, ADRENO740_CHIP_ID).unwrap();
            let rd = td.join(format!("{name}.rd"));
            let em = emit_batch_to_ibs(&bytes, 1, Some(&rd), ADRENO740_CHIP_ID).unwrap();
            assert_eq!(em.segments.len(), 1, "{name}: expected 1 IB1 segment");
            if cffdump.is_file() {
                let out = Command::new(cffdump)
                    .args(["--no-color", rd.to_str().unwrap()])
                    .output()
                    .expect("invoke cffdump");
                assert!(out.status.success(), "{name}: cffdump failed");
                let text = String::from_utf8_lossy(&out.stdout);
                assert!(
                    !text.to_lowercase().contains("could not find"),
                    "{name}: cffdump reported unknown register/opcode"
                );
                if kind == Frame2CaseKind::LongCsInstrlenGt127IndirectTail {
                    assert!(
                        text.contains("CP_SET_THREAD_BOTH")
                            && text.contains("CONCURRENT_BIN_DISABLE"),
                        "{name}: missing A-P0.3 compute-first CP_THREAD_CONTROL BOTH -> BR|CONCURRENT_BIN_DISABLE"
                    );
                    assert!(
                        text.contains("SP_PS_INSTR_SIZE: 192")
                            && text.contains("EVENT = DEBUG_LABEL")
                            && text.contains("SP_PS_WAVE_CNTL: { THREADSIZE = THREAD64"),
                        "{name}: missing A-P0.4 instrlen>127 DEBUG_LABEL / SP_PS_WAVE_CNTL errata"
                    );
                    assert!(
                        text.matches("opcode: CP_MEM_TO_MEM").count() == 3
                            && text.contains("SS6_INDIRECT")
                            && text.contains("CP_EXEC_CS_INDIRECT"),
                        "{name}: missing A-P0.5 3x CP_MEM_TO_MEM scratch copy -> SS6_INDIRECT -> CP_EXEC_CS_INDIRECT"
                    );
                    continue;
                }
                if kind == Frame2CaseKind::CsSsbo8BitV9 {
                    assert!(
                        text.contains("CP_SET_THREAD_BOTH")
                            && text.contains("CONCURRENT_BIN_DISABLE"),
                        "{name}: missing compute-first CP_THREAD_CONTROL"
                    );
                    assert!(
                        text.contains("CP_EXEC_CS")
                            && text.contains("SP_CS_CNTL_0:")
                            && text.contains("THREADSIZE = THREAD64")
                            && text.contains("SP_CS_BINDLESS_BASE[0]"),
                        "{name}: missing air-to-nir-v9 compute dispatch registers"
                    );
                    continue;
                }
                assert!(text.contains("UNK30"), "{name}: VFD_FETCH_INSTR missing UNK30");
                let exp_max_indices = if kind == Frame2CaseKind::TriStripPrimRestartU16 {
                    "MAX_INDICES = 0x9"
                } else {
                    "MAX_INDICES = 0x6"
                };
                assert!(
                    text.contains(exp_max_indices),
                    "{name}: CP_DRAW_INDX_OFFSET must encode element count {exp_max_indices}"
                );
                match kind {
                    Frame2CaseKind::BindlessUboTexPrefetch
                    | Frame2CaseKind::Display3kSysmemPrefetch
                    | Frame2CaseKind::Display3kGmemPrefetch
                    | Frame2CaseKind::Display3kGmemBottomRow => {
                        assert!(
                            text.contains("SP_GFX_BINDLESS_BASE[0x1]"),
                            "{name}: missing SP_GFX_BINDLESS_BASE[1]"
                        );
                        assert!(
                            text.contains("COUNT = 1 | ENDOFQUAD"),
                            "{name}: missing SP_PS_INITIAL_TEX_LOAD_CNTL COUNT=1|ENDOFQUAD"
                        );
                        assert!(
                            text.contains("SP_PS_INITIAL_TEX_INDEX[0]"),
                            "{name}: missing SP_PS_INITIAL_TEX_INDEX[0]"
                        );
                    }
                    Frame2CaseKind::EoqCount0LateZKill => {
                        assert!(
                            text.contains("COUNT = 0 | ENDOFQUAD"),
                            "{name}: missing SP_PS_INITIAL_TEX_LOAD_CNTL COUNT=0|ENDOFQUAD"
                        );
                        assert!(
                            text.contains("A6XX_LATE_Z"),
                            "{name}: missing A6XX_LATE_Z in RB/GRAS_SU_DEPTH_PLANE_CNTL"
                        );
                    }
                    Frame2CaseKind::QuartzCorePntcBaryV6 => {
                        assert!(
                            text.contains("COUNT = 0 | ENDOFQUAD"),
                            "{name}: missing SP_PS_INITIAL_TEX_LOAD_CNTL COUNT=0|ENDOFQUAD"
                        );
                        assert!(
                            text.contains("PSIZELOC = 14") || text.contains("PSIZELOC = 0xe"),
                            "{name}: missing PSIZELOC = 14"
                        );
                        assert!(
                            text.contains("VPC_VARYING_REPLACE_MODE[0]"),
                            "{name}: missing VPC_VARYING_REPLACE_MODE[0]"
                        );
                        assert!(
                            text.contains("DI_PT_POINTLIST"),
                            "{name}: missing PointList draw for [[point_coord]]"
                        );
                    }
                    Frame2CaseKind::FsFull16Thread64 => {
                        assert!(
                            text.contains("FULLREGFOOTPRINT = 23")
                                && text.contains("SP_PS_CNTL_0:")
                                && text.contains("THREADSIZE = THREAD64")
                                && text.contains("SP_PS_WAVE_CNTL: { THREADSIZE = THREAD64"),
                            "{name}: A-P0.1 full=23 FS must emit THREAD64 in BOTH SP_PS_CNTL_0 and SP_PS_WAVE_CNTL"
                        );
                        assert!(
                            !text.contains("SP_PS_WAVE_CNTL: { THREADSIZE = THREAD128"),
                            "{name}: A-P0.1 full=23 FS must NEVER emit THREAD128"
                        );
                    }
                    Frame2CaseKind::PvtMemSpill => {
                        assert!(
                            text.contains("SP_PS_PVT_MEM_PARAM:")
                                && text.contains("SP_PS_PVT_MEM_BASE: 0x104000000")
                                && text.contains("SP_PS_PVT_MEM_SIZE:")
                                && text.contains("SP_PS_PVT_MEM_STACK_OFFSET:"),
                            "{name}: A-P0.2 missing SP_PS_PVT_MEM_* registers for 1024B spill"
                        );
                    }
                    Frame2CaseKind::Half4VsIoColorV8 => {
                        assert!(
                            text.contains("VPC_VARYING_INTERP_MODE[0].MODE: 0x5500")
                                && text.contains("SP_VS_OUTPUT[0].REG: { A_REGID = r1.x | A_COMPMASK = 0xf | B_REGID = r2.x | B_COMPMASK = 0xf }")
                                && text.contains("SP_VS_OUTPUT[0x1].REG: { A_REGID = r0.x | A_COMPMASK = 0xf"),
                            "{name}: v8 half4 VS IO + flat FS must emit non-colliding 32-bit r1.x/r2.x/r0.x outputs and FLAT interp mode (0x5500)"
                        );
                    }
                    Frame2CaseKind::TriStripPrimRestartU16 => {
                        assert!(
                            text.contains("DI_PT_TRISTRIP"),
                            "{name}: missing DI_PT_TRISTRIP primitive type"
                        );
                        assert!(
                            text.contains("PC_RESTART_INDEX: 65535")
                                || text.contains("PC_RESTART_INDEX: 0xffff"),
                            "{name}: missing PC_RESTART_INDEX = 0xFFFF"
                        );
                        assert!(
                            text.lines()
                                .any(|l| l.contains("PC_CNTL:") && l.contains("PRIMITIVE_RESTART"))
                                && text.lines().any(|l| {
                                    l.contains("VPC_PC_CNTL:") && l.contains("PRIMITIVE_RESTART")
                                }),
                            "{name}: missing PRIMITIVE_RESTART enable in both PC_CNTL and VPC_PC_CNTL"
                        );
                    }
                    Frame2CaseKind::GmemMultitileStencilReset => {
                        let tiles = text.matches("MODE = RM6_BIN_RENDER_START").count();
                        assert!(
                            tiles >= 4,
                            "{name}: 1536x1536 BGRA8+Stencil8 GMEM must emit >=4 tiles, got {tiles}"
                        );
                        let stencil_en = text
                            .lines()
                            .filter(|l| {
                                l.contains("RB_STENCIL_CNTL:") && l.contains("STENCIL_ENABLE")
                            })
                            .count();
                        let stencil_dis = text
                            .lines()
                            .filter(|l| {
                                l.contains("RB_STENCIL_CNTL:") && !l.contains("STENCIL_ENABLE")
                            })
                            .count();
                        assert!(
                            stencil_en >= tiles * 2 && stencil_dis >= tiles * 2,
                            "{name}: expected per-tile disabled reset + enabled Draw #2 RB_STENCIL_CNTL across all {tiles} tiles, got dis={stencil_dis} en={stencil_en}"
                        );
                        assert!(
                            text.contains("Z_CLAMP_ENABLE"),
                            "{name}: missing Z_CLAMP_ENABLE in default RB_DEPTH_CNTL reset"
                        );
                    }
                    Frame2CaseKind::VfdDmaIndexedVarying
                    | Frame2CaseKind::LongCsInstrlenGt127IndirectTail
                    | Frame2CaseKind::CsSsbo8BitV9 => {}
                }
                if matches!(
                    kind,
                    Frame2CaseKind::Display3kGmemPrefetch
                        | Frame2CaseKind::Display3kGmemBottomRow
                        | Frame2CaseKind::GmemMultitileStencilReset
                ) {
                    let tiles = text.matches("RM6_BIN_RENDER_START").count();
                    assert!(
                        tiles >= 4,
                        "{name}: multi-tile GMEM must emit >=4 tiles, got {tiles}"
                    );
                    // A-P1: verify EVERY active (BINW != 0) BINH programmed in GRAS/RB_BIN_CNTL is <= 2016 and % 32 == 0!
                    let mut checked_binh = 0usize;
                    for line in text.lines() {
                        if line.contains("BINW = 0 ") {
                            continue; // epilogue SYSMEM restore zeroes BINW/BINH
                        }
                        if let Some(pos) = line.find("BINH = ") {
                            let rest = &line[pos + 7..];
                            let tok = rest
                                .split(|c: char| !c.is_ascii_alphanumeric())
                                .next()
                                .unwrap_or("");
                            let binh = if let Some(hx) = tok.strip_prefix("0x") {
                                u32::from_str_radix(hx, 16).unwrap()
                            } else {
                                tok.parse::<u32>().unwrap()
                            };
                            assert!(
                                binh > 0 && binh <= 2016 && (binh % 32) == 0,
                                "{name}: A-P1 invalid BINH={binh} (must be <=2016 and 32-aligned) in line: {line}"
                            );
                            if kind == Frame2CaseKind::GmemMultitileStencilReset {
                                assert!(
                                    binh < STENCIL_GMEM_H,
                                    "{name}: expected >=2 tile rows (BINH < 1536), got BINH={binh}"
                                );
                            }
                            checked_binh += 1;
                        }
                    }
                    assert!(checked_binh >= 2, "{name}: expected BINH fields in cffdump");
                }
            }
        }
        let _ = std::fs::remove_dir_all(&td);
    }

    /// The gen8 shader variants keep each A7xx shader's size (so BO offsets and instrlen hold) and
    /// are what an Adreno 8xx runner gets; A7xx runners keep the original builds.
    #[test]
    fn shader_bo_uses_gen8_variants_only_on_adreno8xx() {
        use native_metal_schema::ADRENO830_CHIP_ID;
        let pairs: [(u64, &[u8], &[u8]); 7] = [
            (OFF_F2_FS_TEX_UBO_PREFETCH, &F2_FS_TEX_UBO_PREFETCH_IR3, F2_FS_TEX_UBO_PREFETCH_IR3_A830),
            (OFF_F2_FS_DISCARD_LATEZ, &F2_FS_DISCARD_LATEZ_IR3, F2_FS_DISCARD_LATEZ_IR3_A830),
            (OFF_F2_V6_FS_PNTC, F2_V6_FS_PNTC_IR3, F2_V6_FS_PNTC_IR3_A830),
            (OFF_F2_FS_FULL16_THREAD64, F2_FS_FULL16_THREAD64_IR3, F2_FS_FULL16_THREAD64_IR3_A830),
            (OFF_F2_FS_PVTMEM_SPILL, F2_FS_PVTMEM_SPILL_IR3, F2_FS_PVTMEM_SPILL_IR3_A830),
            (OFF_F2_CS_LONG_GT127, F2_CS_LONG_GT127_IR3, F2_CS_LONG_GT127_IR3_A830),
            (OFF_F2_V9_CS_SSBO8, F2_V9_CS_SSBO8_IR3, F2_V9_CS_SSBO8_IR3_A830),
        ];
        let a740 = pack_f2_shader_bo_image(ADRENO740_CHIP_ID);
        let a830 = pack_f2_shader_bo_image(ADRENO830_CHIP_ID);
        assert_eq!(pack_f2_shader_bo_image(0), a740);
        for (off, a7xx, a8xx) in pairs {
            assert_eq!(a7xx.len(), a8xx.len(), "shader at {off:#x} changed size");
            assert_ne!(a7xx, a8xx, "shader at {off:#x} has no gen8 variant");
            assert_eq!(&a740[off as usize..][..a7xx.len()], a7xx);
            assert_eq!(&a830[off as usize..][..a8xx.len()], a8xx);
        }
        let vs = OFF_F2_VS_VFD_VAR as usize;
        assert_eq!(a830[vs..vs + 128], a740[vs..vs + 128]);
    }

    /// The instrlen derived from each binary reproduces the A7xx reflection, the gen8 builds that
    /// run with a fixed instrlen still fit it, and every build fits before the next shader's offset.
    #[test]
    fn shader_instrlen_covers_every_build() {
        use crate::smoke_3d::ir3_instrlen;
        assert_eq!(ir3_instrlen(F2_CS_LONG_GT127_IR3), 192);
        assert_eq!(ir3_instrlen(F2_V9_CS_SSBO8_IR3), 5);
        assert_eq!(ir3_instrlen(F2_FS_FULL16_THREAD64_IR3), 9);
        assert_eq!(ir3_instrlen(F2_FS_PVTMEM_SPILL_IR3), 8);
        for (fixed_instrlen, a8xx) in [
            (1, &F2_FS_TEX_UBO_PREFETCH_IR3_A830[..]),
            (1, &F2_FS_DISCARD_LATEZ_IR3_A830[..]),
            (1, F2_V6_FS_PNTC_IR3_A830),
        ] {
            assert!(ir3_instrlen(a8xx) <= fixed_instrlen);
        }
        for (off, next, code) in [
            (OFF_F2_FS_FULL16_THREAD64, OFF_F2_FS_PVTMEM_SPILL, F2_FS_FULL16_THREAD64_IR3_A830),
            (OFF_F2_FS_PVTMEM_SPILL, OFF_F2_CS_LONG_GT127, F2_FS_PVTMEM_SPILL_IR3_A830),
            (OFF_F2_CS_LONG_GT127, OFF_F2_V8_VS_HALF4_IO, F2_CS_LONG_GT127_IR3_A830),
            (OFF_F2_V9_CS_SSBO8, F2_SHADER_BO_BYTES, F2_V9_CS_SSBO8_IR3_A830),
        ] {
            assert!(off + 128 * u64::from(ir3_instrlen(code)) <= next, "shader at {off:#x}");
        }
    }

    /// An `NM_PM4_ENABLE_A8XX=1` harness emits every frame2 case for the Adreno 830, and packs its
    /// bindless tables in the A8XX descriptor layout (texture/sampler/buffer words differ from A7XX).
    #[cfg(nm_pm4_a8xx)]
    #[test]
    fn offline_frame2_batches_emit_for_adreno830() {
        use native_metal_schema::ADRENO830_CHIP_ID;
        let mk = |id: u64, kind: ResourceKind| NmResourceToken { id, generation: 1, kind: kind as u16, flags: 0 };
        let bos = Frame2Bos {
            shader_tok: mk(1, ResourceKind::Buffer),
            shader_va: 0x1_0010_0000,
            vtx_tok: mk(2, ResourceKind::Buffer),
            vtx_va: 0x1_0011_0000,
            idx_tok: mk(3, ResourceKind::Buffer),
            idx_va: 0x1_0012_0000,
            ubo_tok: mk(4, ResourceKind::Buffer),
            ubo_va: 0x1_0013_0000,
            tex_tok: mk(5, ResourceKind::Texture2D),
            tex_va: 0x1_0014_0000,
            bindless_tok: mk(6, ResourceKind::Buffer),
            bindless_va: 0x1_0015_0000,
            rt_tok: mk(7, ResourceKind::Texture2D),
            rt_va: 0x1_0100_0000,
            pvtmem_tok: Some(mk(8, ResourceKind::Buffer)),
            pvtmem_va: 0x1_0400_0000,
            stencil_tok: Some(mk(9, ResourceKind::Texture2D)),
            stencil_va: 0x1_0600_0000,
        };
        for kind in [
            Frame2CaseKind::BindlessUboTexPrefetch,
            Frame2CaseKind::LongCsInstrlenGt127IndirectTail,
            Frame2CaseKind::CsSsbo8BitV9,
        ] {
            let a830 = pack_f2_bindless_table(kind, bos.ubo_va, bos.tex_va, bos.rt_va, ADRENO830_CHIP_ID).unwrap();
            let a740 = pack_f2_bindless_table(kind, bos.ubo_va, bos.tex_va, bos.rt_va, ADRENO740_CHIP_ID).unwrap();
            assert_ne!(a830, a740, "{kind:?}: A830 bindless table must use the A8XX descriptor layout");
        }
        let cases = [
            Frame2CaseKind::VfdDmaIndexedVarying,
            Frame2CaseKind::BindlessUboTexPrefetch,
            Frame2CaseKind::EoqCount0LateZKill,
            Frame2CaseKind::Display3kSysmemPrefetch,
            Frame2CaseKind::Display3kGmemPrefetch,
            Frame2CaseKind::QuartzCorePntcBaryV6,
            Frame2CaseKind::FsFull16Thread64,
            Frame2CaseKind::PvtMemSpill,
            Frame2CaseKind::LongCsInstrlenGt127IndirectTail,
            Frame2CaseKind::Display3kGmemBottomRow,
            Frame2CaseKind::Half4VsIoColorV8,
            Frame2CaseKind::TriStripPrimRestartU16,
            Frame2CaseKind::GmemMultitileStencilReset,
            Frame2CaseKind::CsSsbo8BitV9,
        ];
        let mut failures = Vec::new();
        for (i, kind) in cases.into_iter().enumerate() {
            let bytes = build_frame2_batch((i as u64) + 1, 1, bos, kind, ADRENO830_CHIP_ID).unwrap();
            match emit_batch_to_ibs(&bytes, 1, None, ADRENO830_CHIP_ID) {
                Ok(em) => assert!(!em.segments.is_empty(), "{kind:?}: no IB"),
                Err(e) => failures.push(format!("{kind:?}: {e}")),
            }
        }
        assert!(failures.is_empty(), "A830 emission failed:\n{}", failures.join("\n"));
    }
}
