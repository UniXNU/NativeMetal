//! Live Adreno 740 (`0x43050a01`) Frame #2 WindowServer / QuartzCore feature stress suite
//! (`nm-harness --rpc-smoke-frame2 <host:port>`).
//!
//! Exercises EVERY Stage B Run #4 Frame #2 hardware path not covered by `--rpc-smoke-3d`:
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
//!
//! All 4 shaders below were compiled from Metal source (`xcrun -sdk macosx metal`) through
//! `NativeMetal/cpp/air-to-nir` (`--fs-desc-set-1`) + Mesa `85fda3b36405` `ir3` and verified with
//! `ir3-disasm -c 43050a01`. Zero `m2v`, zero `libLLVM`, zero Turnip runtime.

use std::time::Duration;

use metal_plan::{
    CacheOwnershipTracker, CommandPlan, MemoryLimits, RenderPassAttachment, RenderPassDescriptor,
    RenderPipelineState, ResourceRegistry, ScissorRect, VertexAttributeSpec,
    VertexBufferBindingSpec, ViewportRect,
};
use native_metal_schema::{
    batch_flags, linkage_flags, visibility_flags, BackendKind, BlendFactor, BlendOp, CoherencyMode,
    CullMode, ImageLayout, IndexType, LoadAction, NmFsPrefetchCmd, NmFsPrefetchPayload,
    NmGpuAddress, NmRenderPipelineLinkageExtPayload, NmResourceDescriptor, NmResourceToken,
    NmVisibilityContract, PixelFormat, PrimitiveType, RenderMode, StoreAction, TestResultClass,
    VertexFormat, ADRENO740_CHIP_ID,
};

use crate::rpc_client::NmrpClient;
use crate::sha256::sha256_hex;
use crate::smoke_3d::{
    classify_rpc_err, emit_batch_to_ibs, Smoke3dCaseOutcome, Smoke3dSuiteReport,
};

const F2_SHADER_BO_BYTES: u64 = 4096;
const OFF_F2_VS_VFD_VAR: u64 = 0x000;
const OFF_F2_FS_VAR_BARY: u64 = 0x100;
const OFF_F2_FS_TEX_UBO_PREFETCH: u64 = 0x200;
const OFF_F2_FS_DISCARD_LATEZ: u64 = 0x300;

const F2_VTX_BO_BYTES: u64 = 4096;
const F2_IDX_BO_BYTES: u64 = 4096;
const F2_IDX_ACTIVE_BYTES: u64 = 12; // 6 * u16 -> MAX_INDICES = 6
const F2_UBO_BO_BYTES: u64 = 4096;
const F2_TEX_W: u32 = 64;
const F2_TEX_H: u32 = 64;
const F2_TEX_STRIDE: u32 = F2_TEX_W * 4; // 256B (64B-aligned)
const F2_TEX_BO_BYTES: u64 = (F2_TEX_STRIDE as u64) * (F2_TEX_H as u64); // 16384B
const F2_BINDLESS_BO_BYTES: u64 = 16384; // 200+ 64B slots

const DISPLAY_W: u32 = 3048;
const DISPLAY_H: u32 = 2032;
const DISPLAY_STRIDE: u32 = 12288; // 256B-aligned sheng IOSurface scanout pitch
const DISPLAY_BYTES: u64 = (DISPLAY_STRIDE as u64) * (DISPLAY_H as u64); // 24,969,216 B

const BGRA_BLUE: [u8; 4] = [255, 0, 0, 255];
const BGRA_VARYING_GREEN: [u8; 4] = [64, 255, 0, 255]; // RGBA(0.0, 1.0, 0.25, 1.0)
const BGRA_TEX_TINTED: [u8; 4] = [51, 128, 128, 255]; // tex(1.0,0.5,0.8,1.0) * tint(0.5,1.0,0.25,1.0)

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

unsafe extern "C" {
    fn nm_a740_pack_ubo_descriptor(gpu_va: u64, size_bytes: u64, out_dwords: *mut u32) -> i32;
    fn nm_a740_pack_texture_descriptor(
        params: *const NmA740TextureDescParams,
        out_dwords: *mut u32,
    ) -> i32;
    fn nm_a740_pack_sampler_descriptor(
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
}

fn pack_f2_shader_bo_image() -> Vec<u8> {
    let mut img = vec![0u8; F2_SHADER_BO_BYTES as usize];
    img[OFF_F2_VS_VFD_VAR as usize..OFF_F2_VS_VFD_VAR as usize + 128]
        .copy_from_slice(&F2_VS_VFD_VAR_IR3);
    img[OFF_F2_FS_VAR_BARY as usize..OFF_F2_FS_VAR_BARY as usize + 128]
        .copy_from_slice(&F2_FS_VAR_BARY_IR3);
    img[OFF_F2_FS_TEX_UBO_PREFETCH as usize..OFF_F2_FS_TEX_UBO_PREFETCH as usize + 256]
        .copy_from_slice(&F2_FS_TEX_UBO_PREFETCH_IR3);
    img[OFF_F2_FS_DISCARD_LATEZ as usize..OFF_F2_FS_DISCARD_LATEZ as usize + 128]
        .copy_from_slice(&F2_FS_DISCARD_LATEZ_IR3);
    img
}

fn pack_f2_vertex_bo_image() -> Vec<u8> {
    // 4 vertices * 10 floats (40B stride): pos(float4), col(float4), uv(float2)
    // NDC [-0.5..+0.5] quad covering screen [W/4..3W/4, H/4..3H/4].
    let verts: [[f32; 10]; 4] = [
        [-0.5, 0.5, 0.0, 1.0, 0.0, 1.0, 0.25, 1.0, 0.0, 0.0], // top-left
        [-0.5, -0.5, 0.0, 1.0, 0.0, 1.0, 0.25, 1.0, 0.0, 1.0], // bottom-left
        [0.5, -0.5, 0.0, 1.0, 0.0, 1.0, 0.25, 1.0, 1.0, 1.0], // bottom-right
        [0.5, 0.5, 0.0, 1.0, 0.0, 1.0, 0.25, 1.0, 1.0, 0.0],  // top-right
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

fn pack_f2_index_bo_image() -> Vec<u8> {
    let indices: [u16; 6] = [0, 1, 2, 0, 2, 3];
    let mut img = vec![0u8; F2_IDX_BO_BYTES as usize];
    for (i, &idx) in indices.iter().enumerate() {
        img[i * 2..i * 2 + 2].copy_from_slice(&idx.to_le_bytes());
    }
    img
}

fn pack_f2_ubo_bo_image() -> Vec<u8> {
    // tint = RGBA(0.5, 1.0, 0.25, 1.0) at offset 0 (4 vec4s = 64B read by ldc.4.k.imm.base1).
    let tint: [f32; 4] = [0.5, 1.0, 0.25, 1.0];
    let mut img = vec![0u8; F2_UBO_BO_BYTES as usize];
    for (i, &f) in tint.iter().enumerate() {
        img[i * 4..i * 4 + 4].copy_from_slice(&f.to_le_bytes());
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

fn pack_f2_bindless_table(ubo_va: u64, tex_va: u64) -> Result<Vec<u8>, String> {
    let mut table = vec![0u8; F2_BINDLESS_BO_BYTES as usize];
    let write_slot = |tbl: &mut [u8], slot: usize, dwords: &[u32; 16]| {
        let base = slot * 64;
        for (i, &w) in dwords.iter().enumerate() {
            tbl[base + i * 4..base + i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
    };

    // Slot 0: UBO (64B) for `ldc.4.k.imm.base1 c[a1.x], 0, 0`.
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
    let rc = unsafe { nm_a740_pack_texture_descriptor(&tex_params, tex_dw.as_mut_ptr()) };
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
    let rc = unsafe { nm_a740_pack_sampler_descriptor(&samp_params, samp_dw.as_mut_ptr()) };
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

/// Build any of the 5 Frame #2 command batches with exact `air-to-nir` reflection & linkage.
pub fn build_frame2_batch(
    batch_id: u64,
    as_gen: u64,
    bos: Frame2Bos,
    kind: Frame2CaseKind,
) -> Result<Vec<u8>, String> {
    let (rt_w, rt_h, rt_stride, render_mode) = match kind {
        Frame2CaseKind::Display3kSysmemPrefetch => {
            (DISPLAY_W, DISPLAY_H, DISPLAY_STRIDE, RenderMode::Sysmem)
        }
        Frame2CaseKind::Display3kGmemPrefetch => {
            (DISPLAY_W, DISPLAY_H, DISPLAY_STRIDE, RenderMode::Gmem)
        }
        _ => (256u32, 256u32, 256u32 * 4, RenderMode::Sysmem),
    };
    let allow_gmem = render_mode == RenderMode::Gmem;

    let mut reg = ResourceRegistry::new(as_gen, MemoryLimits::default());
    reg_buf(&mut reg, as_gen, bos.shader_tok, bos.shader_va, F2_SHADER_BO_BYTES)?;
    reg_buf(&mut reg, as_gen, bos.vtx_tok, bos.vtx_va, F2_VTX_BO_BYTES)?;
    reg_buf(&mut reg, as_gen, bos.idx_tok, bos.idx_va, F2_IDX_ACTIVE_BYTES)?;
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

    let mut cache = CacheOwnershipTracker::default();
    let bflags = if allow_gmem {
        batch_flags::ALLOW_GMEM_BINNING
    } else {
        0
    };
    let mut plan = CommandPlan::new(batch_id, BackendKind::LinuxMsm, 0, bflags);

    let clear_blue = [
        0.0f32.to_bits(),
        0.0f32.to_bits(),
        1.0f32.to_bits(),
        1.0f32.to_bits(),
    ];
    let rp = RenderPassDescriptor {
        color_attachments: vec![RenderPassAttachment {
            texture: bos.rt_tok,
            resolve_texture: None,
            load_action: LoadAction::Clear,
            store_action: StoreAction::Store,
            clear_value: clear_blue,
        }],
        depth_stencil_attachment: None,
        render_width: rt_w,
        render_height: rt_h,
        sample_count: 1,
        render_mode,
        stencil_clear_value: 0,
        stencil_flags: 0,
    };
    plan.begin_render_pass_with_desc(rp, false)
        .map_err(|e| format!("begin_render_pass_with_desc: {e:?}"))?;

    let (fs_off, fs_full_regs, fs_bstack, fs_flags, ps_out_regid, num_nonpos_var, varmask0, lx_flags, uses_bindless_prefetch) =
        match kind {
            Frame2CaseKind::VfdDmaIndexedVarying => (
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
            | Frame2CaseKind::Display3kGmemPrefetch => (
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
        };

    // Exact VS->VPC linkage for `f2_vs_vfd_var`:
    //   out0 = col (r1.xyzw = 0x4, mask 0xf) -> loc 0
    //   out1 = uv  (r2.xy   = 0x8, mask 0x3) -> loc 4
    //   out2 = pos (r0.xyzw = 0x0, mask 0xf) -> loc 6
    let vs_out_reg0 = 0x0308_0f04u32;
    let vs_out_reg1 = 0x0000_0f00u32;
    let vs_vpc_dst0 = 0x0006_0400u32;

    let pso = RenderPipelineState {
        vs_shader: bos.shader_tok,
        vs_offset: OFF_F2_VS_VFD_VAR,
        vs_constlen_vec4s: 8,
        vs_instrlen: 1,
        vs_full_regs: 3,
        vs_half_regs: 0,
        vs_branchstack: 0,
        vs_flags: 0,
        fs_shader: bos.shader_tok,
        fs_offset: fs_off,
        fs_constlen_vec4s: 4,
        fs_instrlen: 1,
        fs_full_regs,
        fs_half_regs: 0,
        fs_branchstack: fs_bstack,
        fs_flags,
        vpc_stride: 10,
        pos_loc: 6,
        psize_loc: 0xFF,
        num_nonpos_var,
        vs_out_count: 3,
        vfd_vertex_regid: 0xFC,
        vfd_instance_regid: 0xFC,
        ps_ij_persp_pixel_regid: 0x0,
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
        ps_sysval_regs: 2,
    };

    let mut lx = NmRenderPipelineLinkageExtPayload::default();
    lx.flags = lx_flags;
    lx.sp_out_reg_count = 2;
    lx.sp_vpc_dst_count = 1;
    lx.fs_ij_regid[0] = 0x0; // IJ_PERSP_PIXEL -> r0.xy
    lx.vs_out_reg[0] = vs_out_reg0;
    lx.vs_out_reg[1] = vs_out_reg1;
    lx.vs_vpc_dst[0] = vs_vpc_dst0;
    lx.varmask[0] = varmask0;

    plan.bind_render_pipeline_full(pso, None, Some(lx))
        .map_err(|e| format!("bind_render_pipeline_full: {e:?}"))?;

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
    plan.set_vertex_buffers(
        vec![VertexBufferBindingSpec {
            buffer: bos.vtx_tok,
            offset: 0,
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
    .map_err(|e| format!("draw_indexed_primitives: {e:?}"))?;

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
            if hi.chip_id != ADRENO740_CHIP_ID {
                rep.cases.push(Smoke3dCaseOutcome {
                    name: "hello_chip_id".into(),
                    class: TestResultClass::Unsupported,
                    ib_segments: 0,
                    ib_words: 0,
                    elapsed_us: 0,
                    fb_sha256: String::new(),
                    detail: format!(
                        "unexpected chip_id 0x{:08x}, expected 0x{:08x}",
                        hi.chip_id, ADRENO740_CHIP_ID
                    ),
                });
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

    let cases: [(&str, Frame2CaseKind); 5] = [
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
            Frame2CaseKind::Display3kSysmemPrefetch | Frame2CaseKind::Display3kGmemPrefetch
        );
        let rt_bytes = if is_3k { DISPLAY_BYTES } else { 256 * 256 * 4 };
        let rt_stride = if is_3k { DISPLAY_STRIDE } else { 256 * 4 };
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

        let table_bytes = match pack_f2_bindless_table(bos.ubo_va, bos.tex_va) {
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
            client.bo_write(bos.shader_tok.id, 0, &pack_f2_shader_bo_image())?;
            client.bo_write(bos.vtx_tok.id, 0, &pack_f2_vertex_bo_image())?;
            client.bo_write(bos.idx_tok.id, 0, &pack_f2_index_bo_image())?;
            client.bo_write(bos.ubo_tok.id, 0, &pack_f2_ubo_bo_image())?;
            client.bo_write(bos.tex_tok.id, 0, &pack_f2_tex_bo_image())?;
            client.bo_write(bos.bindless_tok.id, 0, &table_bytes)?;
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

        let batch = match build_frame2_batch((idx as u64) + 101, as_gen, bos, kind) {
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

        let em = match emit_batch_to_ibs(&batch, as_gen, None) {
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
        let bo_refs = [
            bos.shader_tok.id,
            bos.vtx_tok.id,
            bos.idx_tok.id,
            bos.ubo_tok.id,
            bos.tex_tok.id,
            bos.bindless_tok.id,
            bos.rt_tok.id,
        ];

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
                if !is_3k {
                    match client.bo_read(bos.rt_tok.id, 0, rt_bytes as usize) {
                        Ok(fb) => {
                            sha = sha256_hex(&fb);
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
                    // Sample 4 strategic coordinates across 3048x2032 (padded stride=12288)
                    let pts = [
                        ("outside_tl", 16u32, 16u32, BGRA_BLUE, 0u8),
                        ("outside_br", 3030u32, 2016u32, BGRA_BLUE, 0u8),
                        ("inside_center", 1524u32, 1016u32, BGRA_TEX_TINTED, 2u8),
                        ("inside_q4", 2100u32, 1400u32, BGRA_TEX_TINTED, 2u8),
                    ];
                    let mut sample_buf = Vec::with_capacity(16);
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
                        format!("{name} passed with verified pixel output ({} us)", sub.elapsed_us),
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
    rep.all_passed = rep.cases.len() == 5 && rep.cases.iter().all(|c| c.class.is_pass());
    rep
}

#[cfg(test)]
mod tests {
    use super::*;
    use native_metal_schema::ResourceKind;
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
        };

        let table = pack_f2_bindless_table(bos.ubo_va, bos.tex_va).unwrap();
        assert_eq!(table.len(), F2_BINDLESS_BO_BYTES as usize);
        // Verify UBO slot 0, Tex slot 32, and Sampler slot 160 are non-zero.
        assert!(table[0..8].iter().any(|&b| b != 0));
        assert!(table[32 * 64..32 * 64 + 64].iter().any(|&b| b != 0));
        assert!(table[160 * 64..160 * 64 + 16].iter().any(|&b| b != 0));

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
        ];

        for (i, (name, kind)) in cases.into_iter().enumerate() {
            let bytes = build_frame2_batch((i as u64) + 1, 1, bos, kind).unwrap();
            let rd = td.join(format!("{name}.rd"));
            let em = emit_batch_to_ibs(&bytes, 1, Some(&rd)).unwrap();
            assert_eq!(em.segments.len(), 1, "{name}: expected 1 IB1 segment");
            if cffdump.is_file() {
                let out = Command::new(cffdump)
                    .args(["--no-color", rd.to_str().unwrap()])
                    .output()
                    .expect("invoke cffdump");
                assert!(out.status.success(), "{name}: cffdump failed");
                let text = String::from_utf8_lossy(&out.stdout);
                assert!(text.contains("UNK30"), "{name}: VFD_FETCH_INSTR missing UNK30");
                assert!(
                    text.contains("MAX_INDICES = 0x6"),
                    "{name}: CP_DRAW_INDX_OFFSET must encode element count MAX_INDICES = 0x6"
                );
                match kind {
                    Frame2CaseKind::BindlessUboTexPrefetch
                    | Frame2CaseKind::Display3kSysmemPrefetch
                    | Frame2CaseKind::Display3kGmemPrefetch => {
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
                    Frame2CaseKind::VfdDmaIndexedVarying => {}
                }
                if kind == Frame2CaseKind::Display3kGmemPrefetch {
                    let tiles = text.matches("RM6_BIN_RENDER_START").count();
                    assert!(
                        tiles >= 4,
                        "{name}: 3048x2032 GMEM must emit >=4 tiles, got {tiles}"
                    );
                }
            }
        }
        let _ = std::fs::remove_dir_all(&td);
    }
}
