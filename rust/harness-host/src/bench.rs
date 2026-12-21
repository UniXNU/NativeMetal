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

use std::time::{Duration, Instant};

use metal_plan::{
    CacheOwnershipTracker, CommandPlan, RenderPassAttachment, RenderPassDescriptor, ScissorRect,
    ViewportRect,
};
use native_metal_schema::{
    adreno_chip_generation, batch_flags, BackendKind, CoherencyMode, LoadAction, NmResourceToken,
    PrimitiveType, RenderMode, StoreAction, TestResultClass,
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
}

impl BenchScene {
    pub fn name(&self) -> String {
        let mode = if self.mode == RenderMode::Gmem { "gmem" } else { "sysmem" };
        format!("{}{}_{}x{}_{}", self.kind.as_str(), self.count, self.width, self.height, mode)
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

/// The scenes `--rpc-bench` runs, each in sysmem and in GMEM.
pub fn default_scenes() -> Vec<BenchScene> {
    let mut out = Vec::new();
    for (kind, width, height, count) in [
        (BenchKind::Draws, 256, 256, 1),
        (BenchKind::Draws, 1024, 1024, 3000),
        (BenchKind::Fill, 2048, 2048, 32),
    ] {
        for mode in [RenderMode::Sysmem, RenderMode::Gmem] {
            out.push(BenchScene { kind, width, height, count, mode });
        }
    }
    out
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

/// Builds `scene` as a metal-plan batch drawing with the smoke-3d shaders.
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
) -> Result<Vec<u8>, String> {
    let gmem = scene.mode == RenderMode::Gmem;
    let reg = register_smoke_resources(
        as_gen, shader_tok, shader_va, rt_tok, rt_va, scene.width, scene.height, gmem,
    )?;
    let mut cache = CacheOwnershipTracker::default();
    let flags = if gmem { batch_flags::ALLOW_GMEM_BINNING } else { 0 };
    let mut plan = CommandPlan::new(batch_id, BackendKind::LinuxMsm, 0, flags);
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

    let psos = [OFF_FS_RED, OFF_FS_GREEN, OFF_FS_YELLOW]
        .map(|fs| make_smoke_pso(shader_tok, OFF_VS_TRI, 0x0000_0f03, fs, chip_id));
    let imm = words_to_le_bytes(&SMOKE_VS_TRI_IMM);
    for i in 0..scene.count {
        let (x, y, w, h) = scene.rect(i);
        plan.bind_render_pipeline(psos[(i % 3) as usize])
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

#[derive(Debug, Clone)]
pub struct BenchOutcome {
    pub scene: BenchScene,
    pub class: TestResultClass,
    pub ib_segments: usize,
    pub ib_words: usize,
    /// Host CPU time to build + freeze the plan and to emit PM4 (the machine running nm-harness).
    pub host_plan_us: u64,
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
            "{{\"name\":\"{}\",\"kind\":\"{}\",\"mode\":\"{}\",\"width\":{},\"height\":{},\"count\":{},\
             \"result_class\":\"{}\",\"ib_segments\":{},\"ib_words\":{},\"host_plan_us\":{},\
             \"host_emit_us\":{},\"iters\":{},\"gpu_us_median\":{:.1},\"gpu_us_min\":{:.1},\
             \"gpu_us_max\":{:.1},\"submit_wait_us_median\":{:.0},\"iter_us_median\":{:.0},\"ib_fnv1a\":\"0x{:016x}\",\"fb_fnv1a\":\"0x{:016x}\",\
             \"detail\":\"{}\"}}",
            self.scene.name(),
            self.scene.kind.as_str(),
            if self.scene.mode == RenderMode::Gmem { "gmem" } else { "sysmem" },
            self.scene.width,
            self.scene.height,
            self.scene.count,
            self.class.as_str(),
            self.ib_segments,
            self.ib_words,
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
    pub outcomes: Vec<BenchOutcome>,
    pub counters_after: String,
}

impl BenchReport {
    pub fn to_json(&self) -> String {
        let cases: Vec<String> = self.outcomes.iter().map(BenchOutcome::to_json).collect();
        let counters = self.counters_after.trim();
        format!(
            "{{\"suite\":\"rpc-bench\",\"chip_id\":\"0x{:08x}\",\"devfreq_hz\":{},\"all_passed\":{},\
             \"setup_error\":\"{}\",\"always_on_hz\":{},\"cases\":[{}],\"counters_after\":{}}}",
            self.chip_id,
            self.devfreq_hz,
            self.all_passed,
            json_escape(&self.setup_error),
            ALWAYS_ON_HZ,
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

    for (n, scene) in opts.scenes.iter().enumerate() {
        let mut out = BenchOutcome::new(*scene);
        let rt_bytes = scene.width as usize * scene.height as usize * 4;
        let (rt_tok, rt_addr) = match client.bo_alloc(rt_bytes as u64, 4096, 0, nc) {
            Ok(v) => v,
            Err(e) => {
                out.detail = format!("alloc RT: {}", classify_rpc_err(&e).1);
                rep.outcomes.push(out);
                continue;
            }
        };
        let run = (|| -> Result<(), String> {
            let t0 = Instant::now();
            let batch = build_bench_batch(
                scene, n as u64 + 1, as_gen, shader_tok, shader_addr.va, rt_tok, rt_addr.va, chip_id,
            )?;
            out.host_plan_us = t0.elapsed().as_micros() as u64;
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
            let refs = [shader_tok.id, rt_tok.id, ts_tok.id];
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
            let fb = client.bo_read(rt_tok.id, 0, rt_bytes).map_err(|e| rpc("read RT", e))?;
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
/// <sysmem|gmem>`, joined with `:` (e.g. `draws:1024:1024:3000:gmem`).
pub fn parse_scene(spec: &str) -> Option<BenchScene> {
    let p: Vec<&str> = spec.split(':').collect();
    if p.len() != 5 {
        return None;
    }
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
    (width > 0 && height > 0 && count > 0).then_some(BenchScene { kind, width, height, count, mode })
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
    }
}
