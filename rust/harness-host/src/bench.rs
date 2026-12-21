// SPDX-License-Identifier: BSD-2-Clause-Patent
//! `nm-harness --rpc-bench <host:port>`: GPU-time benchmarks for comparing NativeMetal's PM4 with
//! Turnip's on the same device and kernel.
//!
//! `turnip-runner --bench-ab` (linux-busybox/src/turnip_runner.c) records the same scenes
//! through Vulkan. A scene is one render pass on a linear BGRA8 `W x H` target that is cleared to
//! (0, 0, 64/255, 1) and then gets `count` draws of a fullscreen triangle. Each draw binds its own
//! pipeline (red, green, yellow in turn), sets a viewport + scissor and 16 B of VS constants:
//! - `draws`: the rectangle walks [`DRAW_CELL`]-sized cells row by row (state-change bound);
//! - `fill`: the rectangle is the whole target (fill-rate bound).
//!
//! The GPU time is read the way Turnip implements `vkCmdWriteTimestamp`: CP_REG_TO_MEM of the
//! always-on counter in an IB ahead of the pass, and CP_WAIT_FOR_IDLE + CP_REG_TO_MEM after it.
//! Both drivers' final images are hashed with FNV-1a 64 over the tightly packed rows, so the two
//! sides can be checked against each other as well as against the CPU reference here.
//!
//! A scene binds its pipelines in one of two ways. `inline` re-emits the whole program state in
//! the IB at every bind. `sds` binds each pipeline's immutable state as a prebuilt
//! CP_SET_DRAW_STATE group 0, compiled once by `nm_pm4_a740_compile_pso_draw_state_for_chip` into
//! a BO, which is what the macOS runtime does for every pipeline it creates (Turnip does the same
//! with its pipeline draw states).

use std::time::{Duration, Instant};

use metal_plan::{
    compute_ubwc4_layout, CacheOwnershipTracker, CommandPlan, MemoryLimits, RenderPassAttachment,
    RenderPassDescriptor, RenderPipelineState, ResourceRegistry, ScissorRect, Ubwc4Layout,
    ViewportRect, ADRENO740_UBWC_UNCOMPRESSED_BYTE,
};
use native_metal_schema::{
    adreno_chip_generation, batch_flags, visibility_flags, BackendKind, CoherencyMode, ImageLayout,
    LoadAction, NmGpuAddress, NmRenderPipelineExt2Payload, NmRenderPipelineLinkageExtPayload,
    NmRenderPipelineMrtExtPayload, NmRenderPipelinePayload, NmResourceDescriptor, NmResourceToken,
    NmVisibilityContract, PixelFormat, PrimitiveType, RenderMode, StoreAction, TestResultClass,
};

use crate::report::json_escape;
use crate::rpc_client::{pm4_pkt7_hdr, NmrpClient, RpcClientError};
use crate::smoke_3d::{
    classify_rpc_err, emit_batch_to_ibs_limited, emit_chip, hello_chip_unsupported, live_rd_path,
    make_smoke_pso, pack_shader_bo_image, register_smoke_resources, words_to_le_bytes, EmitLimits,
    OFF_FS_GREEN, OFF_FS_RED, OFF_FS_YELLOW, OFF_VS_TRI, SHADER_BO_BYTES, SMOKE_VS_TRI_IMM,
};

/// Cell edge of the `draws` scene, in pixels.
pub const DRAW_CELL: u32 = 64;
/// Qualcomm's always-on counter ticks at 19.2 MHz (Turnip's timestampPeriod is 52.083 ns).
pub const ALWAYS_ON_HZ: f64 = 19_200_000.0;
const WARMUP_ITERS: usize = 3;
/// Plan builds timed after the first one.
const PLAN_REPEATS: usize = 7;

const CP_WAIT_FOR_IDLE: u32 = 0x26;
const CP_REG_TO_MEM: u32 = 0x3e;

/// BGRA8 bytes of the clear colour and of the three pipelines' colours, in draw order.
const BGRA_CLEAR: [u8; 4] = [64, 0, 0, 255];
const BGRA_DRAW: [[u8; 4]; 3] = [[0, 0, 255, 255], [0, 255, 0, 255], [0, 255, 255, 255]];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BenchKind {
    Draws,
    Fill,
}

impl BenchKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Draws => "draws",
            Self::Fill => "fill",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct BenchScene {
    pub kind: BenchKind,
    pub width: u32,
    pub height: u32,
    pub count: u32,
    pub mode: RenderMode,
    /// Bind the pipelines as prebuilt draw-state groups instead of inline program state.
    pub sds: bool,
    /// Render into a UBWC compressed target (decompressed via A2D blit after timing for verification).
    pub ubwc: bool,
}

impl BenchScene {
    pub fn name(&self) -> String {
        let mode = if self.mode == RenderMode::Gmem { "gmem" } else { "sysmem" };
        let bind = if self.sds { "_sds" } else { "" };
        let layout = if self.ubwc { "_ubwc" } else { "" };
        format!("{}{}_{}x{}_{}{}{}", self.kind.as_str(), self.count, self.width, self.height, mode, bind, layout)
    }

    /// The rectangle draw `i` covers: `(x, y, w, h)`.
    pub fn rect(&self, i: u32) -> (u32, u32, u32, u32) {
        match self.kind {
            BenchKind::Fill => (0, 0, self.width, self.height),
            BenchKind::Draws => {
                let cols = (self.width / DRAW_CELL).max(1);
                let rows = (self.height / DRAW_CELL).max(1);
                let c = i % (cols * rows);
                ((c % cols) * DRAW_CELL, (c / cols) * DRAW_CELL, DRAW_CELL, DRAW_CELL)
            }
        }
    }

    /// The image the scene must leave behind (tightly packed BGRA8 rows).
    pub fn expected_image(&self) -> Vec<u8> {
        let (w, h) = (self.width as usize, self.height as usize);
        let mut img = BGRA_CLEAR.repeat(w * h);
        // Only the last draw that covers a pixel matters.
        let first = match self.kind {
            BenchKind::Fill => self.count.saturating_sub(1),
            BenchKind::Draws => {
                let cells = (self.width / DRAW_CELL).max(1) * (self.height / DRAW_CELL).max(1);
                self.count.saturating_sub(cells)
            }
        };
        for i in first..self.count {
            let (x, y, rw, rh) = self.rect(i);
            let px = BGRA_DRAW[(i % 3) as usize];
            for row in y as usize..(y + rh).min(self.height) as usize {
                let start = (row * w + x as usize) * 4;
                let end = (row * w + (x + rw).min(self.width) as usize) * 4;
                for p in img[start..end].chunks_exact_mut(4) {
                    p.copy_from_slice(&px);
                }
            }
        }
        img
    }
}

/// The scenes `--rpc-bench` runs, each in sysmem and in GMEM, with inline and with SDS binds.
pub fn default_scenes() -> Vec<BenchScene> {
    let mut out = Vec::new();
    for (kind, width, height, count) in [
        (BenchKind::Draws, 256, 256, 1),
        (BenchKind::Draws, 1024, 1024, 3000),
        (BenchKind::Fill, 2048, 2048, 32),
    ] {
        for sds in [false, true] {
            for mode in [RenderMode::Sysmem, RenderMode::Gmem] {
                out.push(BenchScene { kind, width, height, count, mode, sds, ubwc: false });
            }
        }
    }
    out
}

unsafe extern "C" {
    fn nm_pm4_a740_compile_pso_draw_state_for_chip(
        chip_id: u32,
        pl: *const NmRenderPipelinePayload,
        mrt_ext: *const NmRenderPipelineMrtExtPayload,
        link_ext: *const NmRenderPipelineLinkageExtPayload,
        ext2: *const NmRenderPipelineExt2Payload,
        out_words: *mut u32,
        out_capacity_words: u32,
        out_word_count: *mut u32,
    ) -> i32;
}

/// The three solid-colour pipelines every scene cycles through.
fn bench_psos(shader_tok: NmResourceToken, chip_id: u32) -> [RenderPipelineState; 3] {
    [OFF_FS_RED, OFF_FS_GREEN, OFF_FS_YELLOW]
        .map(|fs| make_smoke_pso(shader_tok, OFF_VS_TRI, 0x0000_0f03, fs, chip_id))
}

/// Byte alignment of each pipeline's state in the SDS BO (CP_SET_DRAW_STATE needs 16).
const SDS_ALIGN: usize = 64;

/// The bench pipelines' prebuilt draw state, packed into one BO.
#[derive(Debug, Clone, Copy)]
pub struct SdsTable {
    pub tok: NmResourceToken,
    pub va: u64,
    pub size_bytes: u64,
    /// Byte offset in the BO and dword count of each pipeline's state, in [`bench_psos`] order.
    pub groups: [(u64, u32); 3],
}

/// Compiles the bench pipelines' immutable state for `chip_id` (the shaders at `shader_va`) the
/// way the macOS runtime does at pipeline creation. Returns the BO image and the
/// [`SdsTable::groups`].
pub fn compile_sds_image(
    shader_tok: NmResourceToken,
    shader_va: u64,
    chip_id: u32,
) -> Result<(Vec<u8>, [(u64, u32); 3]), String> {
    let mut img = Vec::new();
    let mut groups = [(0u64, 0u32); 3];
    for (i, pso) in bench_psos(shader_tok, chip_id).iter().enumerate() {
        let pl = pso.to_payload(shader_va + pso.vs_offset, shader_va + pso.fs_offset);
        let mut words = vec![0u32; 1024];
        let mut n = 0u32;
        let st = unsafe {
            nm_pm4_a740_compile_pso_draw_state_for_chip(
                emit_chip(chip_id),
                &pl,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                words.as_mut_ptr(),
                words.len() as u32,
                &mut n,
            )
        };
        if st != 0 || n == 0 {
            return Err(format!("compile_pso_draw_state pipeline {i}: status {st}, {n} dwords"));
        }
        img.resize(img.len().next_multiple_of(SDS_ALIGN), 0);
        groups[i] = (img.len() as u64, n);
        img.extend_from_slice(&words_to_le_bytes(&words[..n as usize]));
    }
    img.resize(img.len().next_multiple_of(4096), 0);
    Ok((img, groups))
}

fn register_sds_bo(reg: &mut ResourceRegistry, as_gen: u64, sds: &SdsTable) -> Result<(), String> {
    let desc = NmResourceDescriptor {
        token: sds.tok,
        gpu_addr: NmGpuAddress {
            va: sds.va,
            address_space_generation: as_gen,
            size_bytes: sds.size_bytes,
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
        width: sds.size_bytes as u32,
        height: 1,
        stride_bytes: sds.size_bytes as u32,
    };
    reg.register_resource(desc, None, None)
        .map(|_| ())
        .map_err(|e| format!("register SDS BO failed: {e:?}"))
}

pub fn fnv1a_64(data: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in data {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// The always-on counter register of `chip_id` (A6XX/A7XX 0x980, A8XX 0x8e7).
pub fn always_on_counter_reg(chip_id: u32) -> u32 {
    if adreno_chip_generation(emit_chip(chip_id)) == Some(8) { 0x8e7 } else { 0x980 }
}

/// CP_REG_TO_MEM of the 64-bit always-on counter to `va`, after a CP_WAIT_FOR_IDLE when `wfi`.
pub fn timestamp_ib(chip_id: u32, va: u64, wfi: bool) -> Vec<u32> {
    let mut ib = Vec::with_capacity(5);
    if wfi {
        ib.push(pm4_pkt7_hdr(CP_WAIT_FOR_IDLE, 0));
    }
    ib.extend_from_slice(&[
        pm4_pkt7_hdr(CP_REG_TO_MEM, 3),
        always_on_counter_reg(chip_id) | (2 << 18) | (1 << 30),
        va as u32,
        (va >> 32) as u32,
    ]);
    ib
}

/// Builds `scene` as a metal-plan batch drawing with the smoke-3d shaders. An `sds` scene binds
/// its pipelines from `sds`.
#[allow(clippy::too_many_arguments)]
pub fn build_bench_batch(
    scene: &BenchScene,
    batch_id: u64,
    as_gen: u64,
    shader_tok: NmResourceToken,
    shader_va: u64,
    rt_tok: NmResourceToken,
    rt_va: u64,
    chip_id: u32,
    sds: Option<&SdsTable>,
) -> Result<Vec<u8>, String> {
    let reg = bench_registry(scene, as_gen, shader_tok, shader_va, rt_tok, rt_va, sds)?;
    let mut cache = CacheOwnershipTracker::default();
    let mut plan = CommandPlan::new(batch_id, BackendKind::LinuxMsm, 0, bench_batch_flags(scene));
    plan.set_chip_id(emit_chip(chip_id));
    record_bench_scene(&mut plan, scene, shader_tok, rt_tok, chip_id, sds)?;
    let frozen = plan
        .freeze_to_batch(&reg, &mut cache, 0)
        .map_err(|e| format!("freeze_to_batch: {e:?}"))?;
    Ok(frozen.batch_bytes)
}

fn bench_batch_flags(scene: &BenchScene) -> u32 {
    let mut flags = 0u32;
    if scene.mode == RenderMode::Gmem {
        flags |= batch_flags::ALLOW_GMEM_BINNING;
    }
    if scene.ubwc {
        flags |= batch_flags::ALLOW_UBWC;
    }
    flags
}

fn bench_rt_ubwc_layout(scene: &BenchScene) -> Result<Option<Ubwc4Layout>, String> {
    if !scene.ubwc {
        return Ok(None);
    }
    let u = compute_ubwc4_layout(
        scene.width,
        scene.height,
        PixelFormat::Bgra8Unorm as u16,
        1,
        1,
        1,
    )
    .ok_or_else(|| {
        format!("UBWC layout unsupported for BGRA8 {}x{}", scene.width, scene.height)
    })?;
    Ok(Some(u))
}

/// Builds a standalone A2D `UBWC_4 -> LINEAR` decompress batch for verifying a `:ubwc` render
/// target without adding decompress overhead to the timed render-pass loop.
pub fn build_ubwc_decompress_batch(
    batch_id: u64,
    as_gen: u64,
    ubwc_tok: NmResourceToken,
    ubwc_va: u64,
    linear_tok: NmResourceToken,
    linear_va: u64,
    width: u32,
    height: u32,
    chip_id: u32,
) -> Result<Vec<u8>, String> {
    let ubwc = compute_ubwc4_layout(width, height, PixelFormat::Bgra8Unorm as u16, 1, 1, 1)
        .ok_or_else(|| format!("UBWC layout unsupported for BGRA8 {width}x{height}"))?;
    let linear_stride = width * 4;
    let linear_bytes = u64::from(linear_stride) * u64::from(height);
    let mut reg = ResourceRegistry::new(as_gen, MemoryLimits::default());
    let src_desc = NmResourceDescriptor {
        token: ubwc_tok,
        gpu_addr: NmGpuAddress {
            va: ubwc_va,
            address_space_generation: as_gen,
            size_bytes: ubwc.total_bo_bytes,
            align_bytes: 4096,
            flags: 0,
        },
        visibility: NmVisibilityContract {
            coherency_mode: CoherencyMode::NonCoherent as u32,
            cpu_access_mask: 3,
            gpu_access_mask: 3,
            capability_flags: visibility_flags::UBWC_APPROVED_BY_BACKEND,
        },
        layout: ImageLayout::Ubwc4 as u16,
        pixel_format: PixelFormat::Bgra8Unorm as u16,
        width,
        height,
        stride_bytes: ubwc.pixel_pitch,
    };
    let dst_desc = NmResourceDescriptor {
        token: linear_tok,
        gpu_addr: NmGpuAddress {
            va: linear_va,
            address_space_generation: as_gen,
            size_bytes: linear_bytes,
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
        pixel_format: PixelFormat::Bgra8Unorm as u16,
        width,
        height,
        stride_bytes: linear_stride,
    };
    reg.register_resource(src_desc, None, None)
        .map_err(|e| format!("register UBWC src failed: {e:?}"))?;
    reg.register_resource(dst_desc, None, None)
        .map_err(|e| format!("register linear dst failed: {e:?}"))?;

    let mut cache = CacheOwnershipTracker::default();
    let mut plan = CommandPlan::new(batch_id, BackendKind::LinuxMsm, 0, batch_flags::ALLOW_UBWC);
    plan.set_chip_id(emit_chip(chip_id));
    plan.blit_copy_texture(ubwc_tok, linear_tok, width, height);
    let frozen = plan
        .freeze_to_batch(&reg, &mut cache, 0)
        .map_err(|e| format!("freeze decompress batch: {e:?}"))?;
    Ok(frozen.batch_bytes)
}

/// The resources a `scene` batch references: the shader BO, the render target and, for an `sds`
/// scene, the SDS BO.
fn bench_registry(
    scene: &BenchScene,
    as_gen: u64,
    shader_tok: NmResourceToken,
    shader_va: u64,
    rt_tok: NmResourceToken,
    rt_va: u64,
    sds: Option<&SdsTable>,
) -> Result<ResourceRegistry, String> {
    let gmem = scene.mode == RenderMode::Gmem;
    let mut reg = if let Some(ubwc) = bench_rt_ubwc_layout(scene)? {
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
        let mut cap_flags = visibility_flags::UBWC_APPROVED_BY_BACKEND;
        if gmem {
            cap_flags |= visibility_flags::GMEM_APPROVED_BY_BACKEND;
        }
        let rt_desc = NmResourceDescriptor {
            token: rt_tok,
            gpu_addr: NmGpuAddress {
                va: rt_va,
                address_space_generation: as_gen,
                size_bytes: ubwc.total_bo_bytes,
                align_bytes: 4096,
                flags: 0,
            },
            visibility: NmVisibilityContract {
                coherency_mode: CoherencyMode::NonCoherent as u32,
                cpu_access_mask: 3,
                gpu_access_mask: 3,
                capability_flags: cap_flags,
            },
            layout: ImageLayout::Ubwc4 as u16,
            pixel_format: PixelFormat::Bgra8Unorm as u16,
            width: scene.width,
            height: scene.height,
            stride_bytes: ubwc.pixel_pitch,
        };
        reg.register_resource(rt_desc, None, None)
            .map_err(|e| format!("register UBWC RT BO failed: {e:?}"))?;
        reg
    } else {
        register_smoke_resources(
            as_gen, shader_tok, shader_va, rt_tok, rt_va, scene.width, scene.height, gmem,
        )?
    };
    match (scene.sds, sds) {
        (false, _) => {}
        (true, Some(t)) => register_sds_bo(&mut reg, as_gen, t)?,
        (true, None) => return Err("an sds scene needs the compiled SDS table".into()),
    }
    Ok(reg)
}

/// Records `scene`'s render pass into `plan` through the calls the macOS runtime makes for it.
fn record_bench_scene(
    plan: &mut CommandPlan,
    scene: &BenchScene,
    shader_tok: NmResourceToken,
    rt_tok: NmResourceToken,
    chip_id: u32,
    sds: Option<&SdsTable>,
) -> Result<(), String> {
    let sds = if scene.sds { sds } else { None };
    let clear = [
        0.0f32.to_bits(),
        0.0f32.to_bits(),
        (64.0f32 / 255.0f32).to_bits(),
        1.0f32.to_bits(),
    ];
    plan.begin_render_pass_with_desc(
        RenderPassDescriptor {
            color_attachments: vec![RenderPassAttachment {
                texture: rt_tok,
                resolve_texture: None,
                load_action: LoadAction::Clear,
                store_action: StoreAction::Store,
                clear_value: clear,
            }],
            depth_stencil_attachment: None,
            render_width: scene.width,
            render_height: scene.height,
            sample_count: 1,
            render_mode: scene.mode,
            stencil_clear_value: 0,
            stencil_flags: 0,
        },
        false,
    )
    .map_err(|e| format!("begin_render_pass_with_desc: {e:?}"))?;

    let psos = bench_psos(shader_tok, chip_id);
    let imm = words_to_le_bytes(&SMOKE_VS_TRI_IMM);
    for i in 0..scene.count {
        let (x, y, w, h) = scene.rect(i);
        let p = (i % 3) as usize;
        match sds {
            None => plan.bind_render_pipeline(psos[p]),
            Some(t) => plan.bind_render_pipeline_sds_slice(
                psos[p],
                None,
                None,
                None,
                &[],
                0,
                t.va + t.groups[p].0,
                t.groups[p].1,
                Some(t.tok),
            ),
        }
        .map_err(|e| format!("bind_render_pipeline: {e:?}"))?;
        plan.set_viewport_and_scissor(
            ViewportRect {
                origin_x: x as f32,
                origin_y: y as f32,
                width: w as f32,
                height: h as f32,
                znear: 0.0,
                zfar: 1.0,
            },
            ScissorRect { x, y, width: w, height: h },
            0,
        )
        .map_err(|e| format!("set_viewport_and_scissor: {e:?}"))?;
        plan.set_graphics_constants_slice(0, 1, &imm)
            .map_err(|e| format!("set_graphics_constants: {e:?}"))?;
        plan.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0)
            .map_err(|e| format!("draw_primitives: {e:?}"))?;
    }
    plan.end_render_pass()
        .map_err(|e| format!("end_render_pass: {e:?}"))
}

/// One scene's CPU timings from [`run_cpu_bench`]: per timed iteration, in µs.
#[derive(Debug, Clone)]
pub struct CpuBenchOutcome {
    pub scene: BenchScene,
    pub ok: bool,
    pub detail: String,
    /// `reset_for_reuse` + recording the pass.
    pub record_us: Vec<f64>,
    /// `prepare_inprocess_in_place_with_scratch` (validation, resources, hazards, cache state).
    pub prepare_us: Vec<f64>,
    /// `serialize_inprocess_into` (the wire batch).
    pub serialize_us: Vec<f64>,
    /// `nm_pm4_a740_emit_batch_inprocess_borrowed`.
    pub emit_us: Vec<f64>,
    /// `--rpc-bench`'s path for comparison: `build_bench_batch` (a new plan, `freeze_to_batch`) and
    /// `emit_batch_to_ibs_limited` (`nm_pm4_a740_emit_batch`, copying the IBs out).
    pub freeze_path_plan_us: Vec<f64>,
    pub freeze_path_emit_us: Vec<f64>,
    pub commands: usize,
    pub batch_bytes: usize,
    pub ib_words: usize,
    /// FNV-1a 64 of the last iteration's IB words, and of the IBs `build_bench_batch` +
    /// `nm_pm4_a740_emit_batch` give for the same scene (`--rpc-bench`'s path): equal when the
    /// runtime path does the same work.
    pub ib_fnv1a: u64,
    pub ib_fnv1a_reference: u64,
}

impl CpuBenchOutcome {
    pub fn to_json(&self) -> String {
        let m = |v: &[f64]| median(v);
        format!(
            "{{\"name\":\"{}\",\"ok\":{},\"iters\":{},\"commands\":{},\"batch_bytes\":{},\"ib_words\":{},\
             \"record_us\":{:.1},\"prepare_us\":{:.1},\"serialize_us\":{:.1},\"emit_us\":{:.1},\
             \"total_us\":{:.1},\"freeze_path_plan_us\":{:.1},\"freeze_path_emit_us\":{:.1},\
             \"ib_fnv1a\":\"0x{:016x}\",\"ib_fnv1a_reference\":\"0x{:016x}\",\"detail\":\"{}\"}}",
            self.scene.name(),
            self.ok,
            self.record_us.len(),
            self.commands,
            self.batch_bytes,
            self.ib_words,
            m(&self.record_us),
            m(&self.prepare_us),
            m(&self.serialize_us),
            m(&self.emit_us),
            m(&self.record_us) + m(&self.prepare_us) + m(&self.serialize_us) + m(&self.emit_us),
            m(&self.freeze_path_plan_us),
            m(&self.freeze_path_emit_us),
            self.ib_fnv1a,
            self.ib_fnv1a_reference,
            json_escape(&self.detail)
        )
    }
}

/// `nm-harness --cpu-bench`: the CPU side of the `--rpc-bench` scenes, offline (no runner, fixed
/// fake GPU addresses), the way the macOS runtime commits a command buffer: the plan is reused
/// (`reset_for_reuse`), frozen with `prepare_inprocess_in_place_with_scratch` and
/// `serialize_inprocess_into` on reused scratch and buffers, and emitted with
/// `nm_pm4_a740_emit_batch_inprocess_borrowed`. Each stage is timed separately.
pub fn run_cpu_bench(chip_id: u32, iters: usize, scenes: &[BenchScene]) -> Vec<CpuBenchOutcome> {
    use metal_plan::{PrepareScratch, PreparedVecs};
    use native_metal_schema::ResourceKind;
    use crate::smoke_3d::{emit_inprocess_borrowed_timed, RUNTIME_EMIT_FLAGS as EMIT_FLAGS};

    let tok = |id, kind: ResourceKind| NmResourceToken { id, generation: 1, kind: kind as u16, flags: 0 };
    let (shader_tok, rt_tok, sds_tok) =
        (tok(1, ResourceKind::Buffer), tok(2, ResourceKind::Texture2D), tok(3, ResourceKind::Buffer));
    let (shader_va, rt_va, sds_va, as_gen) = (0x1_0010_0000u64, 0x1_0400_0000u64, 0x1_0020_0000u64, 1u64);
    let sds = compile_sds_image(shader_tok, shader_va, chip_id)
        .map(|(img, groups)| SdsTable { tok: sds_tok, va: sds_va, size_bytes: img.len() as u64, groups });

    let mut out = Vec::new();
    for (n, scene) in scenes.iter().enumerate() {
        let mut o = CpuBenchOutcome {
            scene: *scene,
            ok: false,
            detail: String::new(),
            record_us: Vec::new(),
            prepare_us: Vec::new(),
            serialize_us: Vec::new(),
            emit_us: Vec::new(),
            freeze_path_plan_us: Vec::new(),
            freeze_path_emit_us: Vec::new(),
            commands: 0,
            batch_bytes: 0,
            ib_words: 0,
            ib_fnv1a: 0,
            ib_fnv1a_reference: 0,
        };
        let run = (|| -> Result<(), String> {
            let sds = match (&sds, scene.sds) {
                (Ok(t), true) => Some(t),
                (Err(e), true) => return Err(e.clone()),
                (_, false) => None,
            };
            let batch_id = n as u64 + 1;
            let us = |t: Instant| t.elapsed().as_secs_f64() * 1e6;
            for it in 0..WARMUP_ITERS + iters.min(PLAN_REPEATS) {
                let t0 = Instant::now();
                let reference = build_bench_batch(
                    scene, batch_id, as_gen, shader_tok, shader_va, rt_tok, rt_va, chip_id, sds,
                )?;
                let plan = us(t0);
                let t1 = Instant::now();
                emit_batch_to_ibs_limited(&reference, as_gen, None, chip_id, EmitLimits::DESKTOP)?;
                let emit = us(t1);
                if it >= WARMUP_ITERS {
                    o.freeze_path_plan_us.push(plan);
                    o.freeze_path_emit_us.push(emit);
                }
                // The freeze_to_batch batch through the runtime's emit: the reference IBs.
                o.ib_fnv1a_reference =
                    emit_inprocess_borrowed_timed(&reference, as_gen, chip_id, EmitLimits::DESKTOP, EMIT_FLAGS)?.2;
            }

            let reg = bench_registry(scene, as_gen, shader_tok, shader_va, rt_tok, rt_va, sds)?;
            let flags = bench_batch_flags(scene);
            let mut cache = CacheOwnershipTracker::default();
            let mut plan = CommandPlan::new(batch_id, BackendKind::LinuxMsm, 0, flags);
            plan.set_chip_id(emit_chip(chip_id));
            let mut scratch = PrepareScratch::default();
            let mut vecs = PreparedVecs::default();
            let mut wire = Vec::new();
            for it in 0..WARMUP_ITERS + iters {
                let t0 = Instant::now();
                plan.reset_for_reuse(batch_id, BackendKind::LinuxMsm, 0, flags);
                record_bench_scene(&mut plan, scene, shader_tok, rt_tok, chip_id, sds)?;
                let record = us(t0);
                let t1 = Instant::now();
                let prepared = plan
                    .prepare_inprocess_in_place_with_scratch(&reg, &mut cache, 0, &mut scratch, vecs)
                    .map_err(|e| format!("prepare_inprocess: {e:?}"))?;
                let prepare = us(t1);
                let t2 = Instant::now();
                let (mut frozen, recycled) = prepared
                    .serialize_inprocess_into(std::mem::take(&mut wire))
                    .map_err(|e| format!("serialize_inprocess: {e:?}"))?;
                let serialize = us(t2);
                vecs = recycled;
                let (emit, words, h) = emit_inprocess_borrowed_timed(
                    &frozen.batch_bytes,
                    as_gen,
                    chip_id,
                    EmitLimits::DESKTOP,
                    EMIT_FLAGS,
                )?;
                if h != o.ib_fnv1a_reference {
                    return Err(format!("iteration {it}: IBs differ from the freeze_to_batch path"));
                }
                o.commands = frozen.command_count;
                o.batch_bytes = frozen.batch_bytes.len();
                o.ib_words = words;
                o.ib_fnv1a = h;
                wire = std::mem::take(&mut frozen.batch_bytes);
                if it >= WARMUP_ITERS {
                    o.record_us.push(record);
                    o.prepare_us.push(prepare);
                    o.serialize_us.push(serialize);
                    o.emit_us.push(emit.as_secs_f64() * 1e6);
                }
            }
            Ok(())
        })();
        match run {
            Ok(()) => o.ok = true,
            Err(e) => o.detail = e,
        }
        out.push(o);
    }
    out
}

#[derive(Debug, Clone)]
pub struct BenchOutcome {
    pub scene: BenchScene,
    pub class: TestResultClass,
    pub ib_segments: usize,
    pub ib_words: usize,
    /// Host CPU time (the machine running nm-harness) to build + freeze the plan: the first build,
    /// and the median of [`PLAN_REPEATS`] more.
    pub host_plan_us_cold: u64,
    pub host_plan_us: u64,
    /// Host CPU time of the one PM4 emit whose IBs run (`nm-emit-bench` times it properly).
    pub host_emit_us: u64,
    /// Always-on-counter time from before the pass to after it went idle, per timed submit.
    pub gpu_us: Vec<f64>,
    /// The runner's submit + fence-wait wall time, per timed submit.
    pub submit_wait_us: Vec<u32>,
    /// Host wall time of one iteration (clear timestamps, submit, read timestamps). Above the
    /// 66 ms runtime-PM autosuspend delay the GPU powers down between submits and each submit
    /// pays a ~7 ms resume inside `submit_wait_us`.
    pub iter_us: Vec<u32>,
    /// FNV-1a 64 of the emitted IB words (segments in order, little-endian), to check that
    /// `nm-emit-bench` on another CPU emits the same IBs from the dumped batch.
    pub ib_fnv1a: u64,
    pub fb_fnv1a: u64,
    pub detail: String,
}

fn median(v: &[f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    s[s.len() / 2]
}

impl BenchOutcome {
    fn new(scene: BenchScene) -> Self {
        Self {
            scene,
            class: TestResultClass::Fault,
            ib_segments: 0,
            ib_words: 0,
            host_plan_us_cold: 0,
            host_plan_us: 0,
            host_emit_us: 0,
            gpu_us: Vec::new(),
            submit_wait_us: Vec::new(),
            iter_us: Vec::new(),
            ib_fnv1a: 0,
            fb_fnv1a: 0,
            detail: String::new(),
        }
    }

    pub fn to_json(&self) -> String {
        let gpu_min = self.gpu_us.iter().copied().fold(f64::INFINITY, f64::min);
        let gpu_max = self.gpu_us.iter().copied().fold(0.0, f64::max);
        let sw: Vec<f64> = self.submit_wait_us.iter().map(|&v| f64::from(v)).collect();
        let iters: Vec<f64> = self.iter_us.iter().map(|&v| f64::from(v)).collect();
        format!(
            "{{\"name\":\"{}\",\"kind\":\"{}\",\"mode\":\"{}\",\"bind\":\"{}\",\"layout\":\"{}\",\"width\":{},\"height\":{},\"count\":{},\
             \"result_class\":\"{}\",\"ib_segments\":{},\"ib_words\":{},\"host_plan_us_cold\":{},\"host_plan_us\":{},\
             \"host_emit_us\":{},\"iters\":{},\"gpu_us_median\":{:.1},\"gpu_us_min\":{:.1},\
             \"gpu_us_max\":{:.1},\"submit_wait_us_median\":{:.0},\"iter_us_median\":{:.0},\"ib_fnv1a\":\"0x{:016x}\",\"fb_fnv1a\":\"0x{:016x}\",\
             \"detail\":\"{}\"}}",
            self.scene.name(),
            self.scene.kind.as_str(),
            if self.scene.mode == RenderMode::Gmem { "gmem" } else { "sysmem" },
            if self.scene.sds { "sds" } else { "inline" },
            if self.scene.ubwc { "ubwc" } else { "linear" },
            self.scene.width,
            self.scene.height,
            self.scene.count,
            self.class.as_str(),
            self.ib_segments,
            self.ib_words,
            self.host_plan_us_cold,
            self.host_plan_us,
            self.host_emit_us,
            self.gpu_us.len(),
            median(&self.gpu_us),
            if self.gpu_us.is_empty() { 0.0 } else { gpu_min },
            gpu_max,
            median(&sw),
            median(&iters),
            self.ib_fnv1a,
            self.fb_fnv1a,
            json_escape(&self.detail)
        )
    }
}

#[derive(Debug, Clone, Default)]
pub struct BenchReport {
    pub chip_id: u32,
    pub devfreq_hz: u64,
    pub all_passed: bool,
    pub setup_error: String,
    /// Dwords of each pipeline's prebuilt draw state (zero when no sds scene ran).
    pub sds_dwords: [u32; 3],
    pub outcomes: Vec<BenchOutcome>,
    pub counters_after: String,
}

impl BenchReport {
    pub fn to_json(&self) -> String {
        let cases: Vec<String> = self.outcomes.iter().map(BenchOutcome::to_json).collect();
        let counters = self.counters_after.trim();
        format!(
            "{{\"suite\":\"rpc-bench\",\"chip_id\":\"0x{:08x}\",\"devfreq_hz\":{},\"all_passed\":{},\
             \"setup_error\":\"{}\",\"always_on_hz\":{},\"sds_dwords\":[{},{},{}],\"cases\":[{}],\
             \"counters_after\":{}}}",
            self.chip_id,
            self.devfreq_hz,
            self.all_passed,
            json_escape(&self.setup_error),
            ALWAYS_ON_HZ,
            self.sds_dwords[0],
            self.sds_dwords[1],
            self.sds_dwords[2],
            cases.join(","),
            if counters.starts_with('{') { counters } else { "null" }
        )
    }
}

#[derive(Debug, Clone)]
pub struct BenchOptions {
    /// Pin the GPU to this devfreq OPP first (it stays pinned afterwards, for the Turnip run).
    pub freq_hz: Option<u64>,
    pub iters: usize,
    pub scenes: Vec<BenchScene>,
}

impl Default for BenchOptions {
    fn default() -> Self {
        Self { freq_hz: None, iters: 15, scenes: default_scenes() }
    }
}

pub fn run_rpc_bench(addr: &str, timeout: Duration, opts: &BenchOptions) -> BenchReport {
    let mut rep = BenchReport::default();
    let setup = (|| -> Result<_, String> {
        let err = |what: &str, e| format!("{what}: {}", classify_rpc_err(&e).1);
        let mut client = NmrpClient::connect(addr, timeout).map_err(|e| err("connect", e))?;
        let hi = client.hello().map_err(|e| err("hello", e))?;
        rep.chip_id = hi.chip_id;
        rep.devfreq_hz = hi.devfreq_cur_hz;
        if let Some(o) = hello_chip_unsupported(hi.chip_id) {
            return Err(o.detail);
        }
        if let Some(f) = opts.freq_hz {
            rep.devfreq_hz = client.set_devfreq_opp(f).map_err(|e| err("set_devfreq_opp", e))?;
        }
        let (_, as_gen) = client.session_open().map_err(|e| err("session_open", e))?;
        Ok((client, hi.chip_id, as_gen))
    })();
    let (mut client, chip_id, as_gen) = match setup {
        Ok(v) => v,
        Err(e) => {
            rep.setup_error = e;
            return rep;
        }
    };

    let nc = CoherencyMode::NonCoherent as u32;
    let bufs = (|| -> Result<_, RpcClientError> {
        let shader = client.bo_alloc(SHADER_BO_BYTES, 4096, 0, nc)?;
        client.bo_write(shader.0.id, 0, &pack_shader_bo_image(chip_id))?;
        let ts = client.bo_alloc(4096, 4096, 0, nc)?;
        Ok((shader, ts))
    })();
    let ((shader_tok, shader_addr), (ts_tok, ts_addr)) = match bufs {
        Ok(v) => v,
        Err(e) => {
            rep.setup_error = format!("shader/timestamp BOs: {}", classify_rpc_err(&e).1);
            return rep;
        }
    };
    let ts_begin = timestamp_ib(chip_id, ts_addr.va, false);
    let ts_end = timestamp_ib(chip_id, ts_addr.va + 8, true);

    // Pipeline state for the sds scenes, compiled once like the runtime does at pipeline creation.
    let mut sds_table = None;
    if opts.scenes.iter().any(|s| s.sds) {
        let sds = (|| -> Result<SdsTable, String> {
            let (img, groups) = compile_sds_image(shader_tok, shader_addr.va, chip_id)?;
            let rpc = |what: &str, e| format!("{what}: {}", classify_rpc_err(&e).1);
            let (tok, addr) =
                client.bo_alloc(img.len() as u64, 4096, 0, nc).map_err(|e| rpc("alloc SDS BO", e))?;
            client.bo_write(tok.id, 0, &img).map_err(|e| rpc("write SDS BO", e))?;
            Ok(SdsTable { tok, va: addr.va, size_bytes: img.len() as u64, groups })
        })();
        match sds {
            Ok(t) => {
                rep.sds_dwords = t.groups.map(|g| g.1);
                sds_table = Some(t);
            }
            Err(e) => {
                rep.setup_error = e;
                return rep;
            }
        }
    }

    for (n, scene) in opts.scenes.iter().enumerate() {
        let mut out = BenchOutcome::new(*scene);
        let linear_bytes = scene.width as usize * scene.height as usize * 4;
        let ubwc_layout = match bench_rt_ubwc_layout(scene) {
            Ok(v) => v,
            Err(e) => {
                out.detail = e;
                rep.outcomes.push(out);
                continue;
            }
        };
        let rt_bytes = ubwc_layout.map_or(linear_bytes as u64, |u| u.total_bo_bytes);
        let (rt_tok, rt_addr) = match client.bo_alloc(rt_bytes, 4096, 0, nc) {
            Ok(v) => v,
            Err(e) => {
                out.detail = format!("alloc RT: {}", classify_rpc_err(&e).1);
                rep.outcomes.push(out);
                continue;
            }
        };
        let run = (|| -> Result<(), String> {
            let rpc = |what: &str, e| format!("{what}: {}", classify_rpc_err(&e).1);
            if let Some(u) = ubwc_layout {
                let init_flags = vec![ADRENO740_UBWC_UNCOMPRESSED_BYTE; u.flag_total_bytes as usize];
                client.bo_write(rt_tok.id, 0, &init_flags).map_err(|e| rpc("init UBWC flags", e))?;
            }
            let build = || {
                build_bench_batch(
                    scene,
                    n as u64 + 1,
                    as_gen,
                    shader_tok,
                    shader_addr.va,
                    rt_tok,
                    rt_addr.va,
                    chip_id,
                    sds_table.as_ref(),
                )
            };
            let t0 = Instant::now();
            let batch = build()?;
            out.host_plan_us_cold = t0.elapsed().as_micros() as u64;
            let mut warm = Vec::with_capacity(PLAN_REPEATS);
            for _ in 0..PLAN_REPEATS {
                let t = Instant::now();
                if build()? != batch {
                    return Err("rebuilding the plan gave a different batch".into());
                }
                warm.push(t.elapsed().as_micros() as f64);
            }
            out.host_plan_us = median(&warm) as u64;
            if let Some(dir) = std::env::var_os("NM_BENCH_BATCH_DIR") {
                let path = std::path::Path::new(&dir).join(format!("{}.nmbatch", scene.name()));
                std::fs::write(&path, &batch).map_err(|e| format!("write {}: {e}", path.display()))?;
            }
            let t1 = Instant::now();
            let ibs = emit_batch_to_ibs_limited(
                &batch,
                as_gen,
                live_rd_path(&scene.name()).as_deref(),
                chip_id,
                EmitLimits::DESKTOP,
            )?;
            out.host_emit_us = t1.elapsed().as_micros() as u64;
            out.ib_segments = ibs.segments.len();
            out.ib_words = ibs.total_words;
            let ib_bytes: Vec<u8> = ibs.segments.iter().flatten().flat_map(|w| w.to_le_bytes()).collect();
            out.ib_fnv1a = fnv1a_64(&ib_bytes);

            let mut slices: Vec<&[u32]> = vec![&ts_begin];
            slices.extend(ibs.segments.iter().map(Vec::as_slice));
            slices.push(&ts_end);
            let mut refs = vec![shader_tok.id, rt_tok.id, ts_tok.id];
            if let Some(t) = sds_table.as_ref().filter(|_| scene.sds) {
                refs.push(t.tok.id);
            }
            let rpc = |what: &str, e| format!("{what}: {}", classify_rpc_err(&e).1);
            for it in 0..WARMUP_ITERS + opts.iters {
                let t_iter = Instant::now();
                client.bo_write(ts_tok.id, 0, &[0u8; 16]).map_err(|e| rpc("clear ts", e))?;
                let sub = client.submit_ibs(&slices, &refs, 10_000).map_err(|e| rpc("submit", e))?;
                let ts = client.bo_read(ts_tok.id, 0, 16).map_err(|e| rpc("read ts", e))?;
                let begin = u64::from_le_bytes(ts[0..8].try_into().unwrap());
                let end = u64::from_le_bytes(ts[8..16].try_into().unwrap());
                if begin == 0 || end <= begin {
                    return Err(format!("bad timestamps begin={begin} end={end}"));
                }
                if it >= WARMUP_ITERS {
                    out.gpu_us.push((end - begin) as f64 * 1e6 / ALWAYS_ON_HZ);
                    out.submit_wait_us.push(sub.elapsed_us);
                    out.iter_us.push(t_iter.elapsed().as_micros().min(u128::from(u32::MAX)) as u32);
                }
            }
            let fb = if scene.ubwc {
                let (lin_tok, lin_addr) = client
                    .bo_alloc(linear_bytes as u64, 4096, 0, nc)
                    .map_err(|e| rpc("alloc UBWC readback", e))?;
                let res = (|| -> Result<Vec<u8>, String> {
                    let dec_batch = build_ubwc_decompress_batch(
                        (n as u64 + 1) | (1u64 << 32),
                        as_gen,
                        rt_tok,
                        rt_addr.va,
                        lin_tok,
                        lin_addr.va,
                        scene.width,
                        scene.height,
                        chip_id,
                    )?;
                    let dec_ibs = emit_batch_to_ibs_limited(
                        &dec_batch,
                        as_gen,
                        None,
                        chip_id,
                        EmitLimits::DESKTOP,
                    )?;
                    let dec_slices: Vec<&[u32]> = dec_ibs.segments.iter().map(Vec::as_slice).collect();
                    let dec_refs = [rt_tok.id, lin_tok.id];
                    client
                        .submit_ibs(&dec_slices, &dec_refs, 10_000)
                        .map_err(|e| rpc("submit UBWC decompress", e))?;
                    client.bo_read(lin_tok.id, 0, linear_bytes).map_err(|e| rpc("read UBWC readback", e))
                })();
                let _ = client.bo_free(lin_tok.id);
                res?
            } else {
                client.bo_read(rt_tok.id, 0, linear_bytes).map_err(|e| rpc("read RT", e))?
            };
            out.fb_fnv1a = fnv1a_64(&fb);
            let want = scene.expected_image();
            let bad = fb.chunks_exact(4).zip(want.chunks_exact(4)).filter(|(a, b)| a != b).count();
            if bad != 0 {
                let first = fb.chunks_exact(4).zip(want.chunks_exact(4)).position(|(a, b)| a != b);
                return Err(format!(
                    "{bad} pixels differ from the CPU reference (first at index {first:?}, \
                     expected fnv1a 0x{:016x})",
                    fnv1a_64(&want)
                ));
            }
            Ok(())
        })();
        match run {
            Ok(()) => out.class = TestResultClass::Pass,
            Err(e) => out.detail = e,
        }
        let _ = client.bo_free(rt_tok.id);
        rep.outcomes.push(out);
    }
    rep.counters_after = client.query_counters().unwrap_or_default();
    rep.all_passed = !rep.outcomes.is_empty() && rep.outcomes.iter().all(|o| o.class.is_pass());
    rep
}

/// Parses a scene spec as `turnip-runner --bench-ab` takes it: `<draws|fill> W H COUNT
/// <sysmem|gmem>`, joined with `:`, optionally followed by `:sds`/`:inline` and/or `:ubwc`/`:linear`
/// in either order, e.g. `draws:1024:1024:3000:gmem:sds` or `fill:2048:2048:32:gmem:sds:ubwc`.
pub fn parse_scene(spec: &str) -> Option<BenchScene> {
    let p: Vec<&str> = spec.split(':').collect();
    if p.len() < 5 || p.len() > 7 {
        return None;
    }
    let mut sds: Option<bool> = None;
    let mut ubwc: Option<bool> = None;
    for &opt in &p[5..] {
        match opt {
            "inline" if sds.is_none() => sds = Some(false),
            "sds" if sds.is_none() => sds = Some(true),
            "linear" if ubwc.is_none() => ubwc = Some(false),
            "ubwc" if ubwc.is_none() => ubwc = Some(true),
            _ => return None,
        }
    }
    let sds = sds.unwrap_or(false);
    let ubwc = ubwc.unwrap_or(false);
    let kind = match p[0] {
        "draws" => BenchKind::Draws,
        "fill" => BenchKind::Fill,
        _ => return None,
    };
    let mode = match p[4] {
        "sysmem" => RenderMode::Sysmem,
        "gmem" => RenderMode::Gmem,
        _ => return None,
    };
    let (width, height, count) = (p[1].parse().ok()?, p[2].parse().ok()?, p[3].parse().ok()?);
    if width == 0 || height == 0 || count == 0 {
        return None;
    }
    if ubwc && compute_ubwc4_layout(width, height, PixelFormat::Bgra8Unorm as u16, 1, 1, 1).is_none() {
        return None;
    }
    Some(BenchScene { kind, width, height, count, mode, sds, ubwc })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timestamp_ibs_and_scenes() {
        // CP_WAIT_FOR_IDLE | CP_REG_TO_MEM(cnt 3) | REG 0x8e7, CNT 2, 64B | lo | hi, as Turnip's
        // write_timestamp emits them.
        assert_eq!(
            timestamp_ib(0x4405_0001, 0x1_0000_1008, true),
            vec![0x7026_8000, 0x703e_8003, 0x8e7 | (2 << 18) | (1 << 30), 0x1008, 1]
        );
        assert_eq!(timestamp_ib(0x4305_0a01, 0x2000, false)[1], 0x980 | (2 << 18) | (1 << 30));
        assert_eq!(fnv1a_64(b"a"), 0xaf63_dc4c_8601_ec8c);

        let s = parse_scene("draws:128:64:5:gmem").unwrap();
        assert_eq!((s.kind, s.width, s.height, s.count, s.mode), (BenchKind::Draws, 128, 64, 5, RenderMode::Gmem));
        assert_eq!((s.rect(0), s.rect(1), s.rect(2)), ((0, 0, 64, 64), (64, 0, 64, 64), (0, 0, 64, 64)));
        // Draw 3 (red) overwrote cell 1 after green; draw 4 (green) overwrote cell 0.
        let img = s.expected_image();
        assert_eq!(&img[0..4], &BGRA_DRAW[1]);
        assert_eq!(&img[64 * 4..64 * 4 + 4], &BGRA_DRAW[0]);
        let f = parse_scene("fill:4:4:32:sysmem").unwrap();
        assert!(f.expected_image().chunks_exact(4).all(|p| p == BGRA_DRAW[31 % 3]));
        assert!(parse_scene("fill:4:4:0:sysmem").is_none());
        assert!(!f.sds && f.name() == "fill32_4x4_sysmem");
        let d = parse_scene("draws:256:256:1:gmem:sds").unwrap();
        assert!(d.sds && !d.ubwc && d.name() == "draws1_256x256_gmem_sds");
        let du = parse_scene("fill:2048:2048:32:gmem:sds:ubwc").unwrap();
        assert!(du.sds && du.ubwc && du.name() == "fill32_2048x2048_gmem_sds_ubwc");
        let ud = parse_scene("fill:256:256:4:sysmem:ubwc:sds").unwrap();
        assert!(ud.sds && ud.ubwc && ud.name() == "fill4_256x256_sysmem_sds_ubwc");
        let u_only = parse_scene("fill:256:256:4:gmem:ubwc").unwrap();
        assert!(!u_only.sds && u_only.ubwc && u_only.name() == "fill4_256x256_gmem_ubwc");
        assert!(parse_scene("fill:8:8:1:gmem:ubwc").is_none()); // < 16 px min UBWC width
        assert!(parse_scene("fill:256:256:1:gmem:ubwc:ubwc").is_none());
        assert!(!parse_scene("draws:256:256:1:gmem:inline").unwrap().sds);
        assert!(parse_scene("draws:256:256:1:gmem:x").is_none());
        assert!(parse_scene("draws:256:256:1:gmem:sds:1").is_none());
    }

    /// Binding prebuilt pipeline state (as the macOS runtime does) emits the same pass in far
    /// fewer IB dwords, and the IB points CP_SET_DRAW_STATE at the SDS BO.
    #[test]
    fn sds_binds_shrink_the_ib() {
        use native_metal_schema::{ResourceKind, ADRENO740_CHIP_ID};
        let tok = |id, kind: ResourceKind| NmResourceToken { id, generation: 1, kind: kind as u16, flags: 0 };
        let (shader_tok, rt_tok, sds_tok) =
            (tok(1, ResourceKind::Buffer), tok(2, ResourceKind::Texture2D), tok(3, ResourceKind::Buffer));
        let (shader_va, rt_va, sds_va) = (0x1_0010_0000u64, 0x1_0020_0000u64, 0x1_0800_0000u64);
        #[allow(unused_mut)]
        let mut chips = vec![ADRENO740_CHIP_ID];
        #[cfg(nm_pm4_a8xx)]
        chips.push(native_metal_schema::ADRENO830_CHIP_ID);
        for chip in chips {
            let (img, groups) = compile_sds_image(shader_tok, shader_va, chip).unwrap();
            let sds = SdsTable { tok: sds_tok, va: sds_va, size_bytes: img.len() as u64, groups };
            assert!(groups.iter().all(|&(off, n)| off % SDS_ALIGN as u64 == 0 && n > 0));
            for mode in [RenderMode::Sysmem, RenderMode::Gmem] {
                let words = |use_sds: bool| {
                    let scene = BenchScene { kind: BenchKind::Draws, width: 1024, height: 1024, count: 300, mode, sds: use_sds, ubwc: false };
                    let batch = build_bench_batch(&scene, 1, 1, shader_tok, shader_va, rt_tok, rt_va, chip, Some(&sds))
                        .unwrap();
                    let ibs = emit_batch_to_ibs_limited(&batch, 1, None, chip, EmitLimits::DESKTOP).unwrap();
                    ibs.segments.concat()
                };
                let (inline, with_sds) = (words(false), words(true));
                assert!(
                    with_sds.len() * 2 < inline.len(),
                    "chip 0x{chip:08x} {mode:?}: sds {} vs inline {} dwords",
                    with_sds.len(),
                    inline.len()
                );
                // A CP_SET_DRAW_STATE entry for group 0 with pipeline 0's dword count and address.
                let va = sds_va + groups[0].0;
                assert!(
                    with_sds.windows(3).any(|w| {
                        w[0] & 0xffff == groups[0].1
                            && (w[0] >> 24) & 0x1f == 0
                            && w[1] == va as u32
                            && w[2] == (va >> 32) as u32
                    }),
                    "chip 0x{chip:08x} {mode:?}: no CP_SET_DRAW_STATE entry for pipeline 0"
                );
            }
        }
    }

    #[test]
    fn ubwc_bench_scenes_and_decompress_emit_cleanly() {
        use native_metal_schema::{ResourceKind, ADRENO740_CHIP_ID};
        let tok = |id, kind: ResourceKind| NmResourceToken { id, generation: 1, kind: kind as u16, flags: 0 };
        let (ubwc_tok, lin_tok) = (tok(10, ResourceKind::Texture2D), tok(11, ResourceKind::Texture2D));
        #[allow(unused_mut)]
        let mut chips = vec![ADRENO740_CHIP_ID];
        #[cfg(nm_pm4_a8xx)]
        chips.push(native_metal_schema::ADRENO830_CHIP_ID);
        let scenes = [
            parse_scene("fill:256:256:4:sysmem:sds:ubwc").unwrap(),
            parse_scene("fill:256:256:4:gmem:sds:ubwc").unwrap(),
        ];
        for chip in chips {
            let outcomes = run_cpu_bench(chip, 1, &scenes);
            assert_eq!(outcomes.len(), 2);
            for o in outcomes {
                assert!(o.ok, "chip 0x{chip:08x} {}: {}", o.scene.name(), o.detail);
                assert_eq!(o.ib_fnv1a, o.ib_fnv1a_reference);
                assert!(o.ib_words > 0);
            }
            let dec = build_ubwc_decompress_batch(
                99, 1, ubwc_tok, 0x1_0400_0000, lin_tok, 0x1_0800_0000, 256, 256, chip,
            )
            .unwrap();
            let ibs = emit_batch_to_ibs_limited(&dec, 1, None, chip, EmitLimits::DESKTOP).unwrap();
            assert!(ibs.total_words > 0);
        }
    }
}
