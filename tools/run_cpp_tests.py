#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Compile and run NativeMetal C++ unit tests under ASan/UBSan and verify emitted PM4 with cffdump."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def _find_cffdump() -> Path:
    for key in ("NM_CFFDUMP", "CFFDUMP"):
        val = os.environ.get(key)
        if val:
            return Path(val)
    on_path = shutil.which("cffdump")
    if on_path:
        return Path(on_path)
    return Path("/home/rinnrei/Project/23-Temp/sheng-gpu-golden-capture/tools/cffdump")


GOLDEN_CFFDUMP = _find_cffdump()
GOLDEN_IR3_DIR = Path("/home/rinnrei/Project/23-Temp/sheng-gpu-golden-capture/04_turnip_pm4_ir3/ir3")


def run_compiler_shim_tests(repo_root: Path) -> None:
    shim_dir = repo_root / "cpp/compiler-shim"
    with tempfile.TemporaryDirectory() as td:
        bin_path = Path(td) / "compiler_shim_test"
        cmd = [
            "g++",
            "-std=c++20",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fsanitize=address,undefined",
            "-fno-omit-frame-pointer",
            f"-I{repo_root / 'schema/include'}",
            f"-I{shim_dir / 'include'}",
            str(shim_dir / "src/compiler_shim.cpp"),
            str(shim_dir / "tests/compiler_shim_test.cpp"),
            "-o",
            str(bin_path),
        ]
        subprocess.run(cmd, check=True)
        run_args = [str(bin_path)]
        if GOLDEN_IR3_DIR.is_dir():
            run_args.append(str(GOLDEN_IR3_DIR))
        subprocess.run(run_args, check=True)

        # Also verify pure C11 inclusion of compiler_shim_cabi.h, pm4_a740_cabi.h, pm4_a830_cabi.h, descriptors_a740.h, descriptors_a830.h, gmem_a740.h, and ubwc_a740.h
        c_check = Path(td) / "c11_cabi_check.c"
        c_check.write_text(
            '#include "compiler_shim/compiler_shim_cabi.h"\n'
            '#include "pm4_a740/pm4_a740_cabi.h"\n'
            '#include "pm4_a740/pm4_a830_cabi.h"\n'
            '#include "pm4_a740/descriptors_a740.h"\n'
            '#include "pm4_a740/descriptors_a830.h"\n'
            '#include "pm4_a740/gmem_a740.h"\n'
            '#include "pm4_a740/gmem_a830.h"\n'
            '#include "pm4_a740/ubwc_a740.h"\n'
            '#include "pm4_a740/ubwc_a830.h"\n'
            "int main(void) { return 0; }\n"
        )
        subprocess.run(
            [
                "gcc",
                "-std=c11",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{repo_root / 'schema/include'}",
                f"-I{shim_dir / 'include'}",
                f"-I{repo_root / 'cpp/pm4-a740/include'}",
                str(c_check),
                "-o",
                str(Path(td) / "c11_cabi_check"),
            ],
            check=True,
        )
        subprocess.run([str(Path(td) / "c11_cabi_check")], check=True)


def run_pm4_a740_tests(repo_root: Path) -> None:
    pm4_dir = repo_root / "cpp/pm4-a740"
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        bin_path = td_path / "pm4_a740_test"
        full_rd = td_path / "full_compute_blit.rd"
        split_rd = td_path / "auto_segment_split.rd"
        rd_3d = td_path / "sysmem_3d.rd"
        rd_gmem = td_path / "gmem_3d.rd"
        rd_ubwc = td_path / "ubwc4.rd"
        rd_msaa_vp16 = td_path / "msaa4x_vp16.rd"
        rd_layer67 = td_path / "layer6_7.rd"
        rd_layer8a = td_path / "layer8a.rd"
        rd_fusion = td_path / "phase5a_fusion.rd"
        rd_p01 = td_path / "p0_1_linkage_sysvals.rd"

        cmd = [
            "g++",
            "-std=c++20",
            "-Wall",
            "-Wextra",
            "-Wno-missing-field-initializers",
            "-Werror",
            "-fsanitize=address,undefined",
            "-fno-omit-frame-pointer",
            f"-I{repo_root / 'schema/include'}",
            f"-I{pm4_dir / 'include'}",
            f"-I{pm4_dir / 'third_party/mesa-registers/generated'}",
            str(pm4_dir / "src/ib_writer.cpp"),
            str(pm4_dir / "src/emitter.cpp"),
            str(pm4_dir / "src/emitter_a830.cpp"),
            str(pm4_dir / "src/sysmem_3d.cpp"),
            str(pm4_dir / "src/sysmem_3d_a830.cpp"),
            str(pm4_dir / "src/gmem_a740.cpp"),
            str(pm4_dir / "src/gmem_a830.cpp"),
            str(pm4_dir / "src/ubwc_a740.cpp"),
            str(pm4_dir / "src/ubwc_a830.cpp"),
            str(pm4_dir / "src/descriptors_a740.cpp"),
            str(pm4_dir / "src/descriptors_a830.cpp"),
            str(pm4_dir / "tests/pm4_a740_test.cpp"),
            "-o",
            str(bin_path),
        ]
        subprocess.run(cmd, check=True)
        subprocess.run(
            [str(bin_path), str(full_rd), str(split_rd), str(rd_3d), str(rd_gmem), str(rd_ubwc), str(rd_msaa_vp16), str(rd_layer67), str(rd_layer8a), str(rd_fusion), str(rd_p01)],
            check=True,
        )

        if not GOLDEN_CFFDUMP.is_file():
            raise SystemExit(f"Missing cffdump binary at {GOLDEN_CFFDUMP}")

        # Cross-check full Compute + Blit .rd packet-by-packet with cffdump!
        p_full = subprocess.run(
            [str(GOLDEN_CFFDUMP), "--no-color", str(full_rd)],
            capture_output=True,
            text=True,
            check=True,
        )
        out_full = p_full.stdout + p_full.stderr
        assert "could not find" not in out_full.lower(), f"cffdump missing BO in full_rd:\n{out_full}"
        required_full = [
            "0x43050a01",
            "CP_SET_MODE",
            "CP_THREAD_CONTROL",
            "CP_SET_THREAD_BR | CONCURRENT_BIN_DISABLE",
            "CP_CONTEXT_REG_BUNCH",
            "SP_CS_CONFIG",
            "BINDLESS_UAV",
            "SP_CS_BASE",
            "SP_CS_CNTL_0",
            "THREAD64",
            "EARLYPREAMBLE",
            "SP_CS_INSTR_SIZE",
            "SP_CS_PROGRAM_COUNTER_OFFSET",
            "SP_CS_PVT_MEM_PARAM",
            "SP_CS_PVT_MEM_BASE",
            "SP_CS_PVT_MEM_SIZE",
            "SP_CS_PVT_MEM_STACK_OFFSET",
            "SP_CS_CNTL_1",
            "SHARED_SIZE = 3",
            "SP_CS_WGE_CNTL",
            "SP_CS_WIE_CNTL_0",
            "SP_CS_WIE_CNTL_1",
            "WORKITEMRASTORDER_TILED",
            "CP_LOAD_STATE6_FRAG",
            "SP_CS_BINDLESS_BASE",
            "CP_SET_MARKER",
            "RM6_COMPUTE",
            "RM6_BLIT2DSCALE",
            "SP_CS_NDRANGE_0",
            "SP_CS_NDRANGE_7",
            "CP_EXEC_CS",
            "CP_EVENT_WRITE7",
            "CACHE_FLUSH7",
            "CACHE_INVALIDATE7",
            "CP_MEM_WRITE",
            "CP_MEM_TO_MEM",
            "RB_A2D_BLT_CNTL",
            "SP_A2D_OUTPUT_INFO",
            "HALF_PRECISION",
            "FMT6_16_16_16_16_FLOAT",
            "TPL1_A2D_SRC_TEXTURE_INFO",
            "UNK20",
            "UNK22",
            "GRAS_A2D_SCISSOR_TL",
            "GRAS_A2D_SCISSOR_BR",
            "CP_BLIT",
            "CP_REG_TO_MEM",
            "CP_ALWAYS_ON_COUNTER",
        ]
        for token in required_full:
            if token not in out_full:
                raise SystemExit(f"cffdump full_rd missing expected A740 token '{token}':\n{out_full}")

        # Cross-check auto-segmented .rd: must have >= 2 cmdstreams AND state restore in continuation IB!
        p_split = subprocess.run(
            [str(GOLDEN_CFFDUMP), "--no-color", str(split_rd)],
            capture_output=True,
            text=True,
            check=True,
        )
        out_split = p_split.stdout + p_split.stderr
        assert "could not find" not in out_split.lower(), f"cffdump missing BO in split_rd:\n{out_split}"
        assert out_split.count("cmdstream[") >= 2, f"Expected >=2 cmdstreams in split_rd:\n{out_split}"
        # SP_CS_BASE must appear at least twice (initial bind + state restore on continuation segment!)
        assert out_split.count("SP_CS_BASE:") >= 2, (
            f"Expected SP_CS_BASE restored in continuation IB:\n{out_split}"
        )
        assert "CACHE_INVALIDATE7" in out_split, "Expected pre-barrier CACHE_INVALIDATE7 on continuation IB"
        assert out_split.count("CP_SET_THREAD_BR | CONCURRENT_BIN_DISABLE") >= 2, (
            f"Expected CP_THREAD_CONTROL(BR|CONCURRENT_BIN_DISABLE) on every split segment:\n{out_split}"
        )

        # Cross-check Phase 3 Layer 1 Sysmem 3D .rd packet-by-packet with cffdump!
        p_3d = subprocess.run(
            [str(GOLDEN_CFFDUMP), "--no-color", str(rd_3d)],
            capture_output=True,
            text=True,
            check=True,
        )
        out_3d = p_3d.stdout + p_3d.stderr
        assert "could not find" not in out_3d.lower(), f"cffdump missing BO in sysmem_3d.rd:\n{out_3d}"
        required_3d = [
            "0x43050a01",
            "CP_SET_MODE",
            "CP_THREAD_CONTROL",
            "CP_SET_THREAD_BR | CONCURRENT_BIN_DISABLE",
            "LRZ_CACHE_INVALIDATE",
            "CP_SET_DRAW_STATE",
            "DISABLE_ALL_GROUPS",
            "CP_SKIP_IB2_ENABLE_GLOBAL",
            "CP_SET_VISIBILITY_OVERRIDE",
            "PC_MODE_CNTL",
            "VFD_MODE_CNTL",
            "TPL1_MODE_CNTL",
            "RB_MODE_CNTL",
            "GRAS_MODE_CNTL",
            "RB_PS_OUTPUT_CNTL",
            "RM6_BLIT2DSCALE",
            "CP_BLIT",
            "RM6_DIRECT_RENDER",
            "RB_CCU_CNTL",
            "RB_CCU_CACHE_CNTL",
            "RB_BUFFER_CNTL",
            "RT0_SYSMEM",
            "RB_RENDER_CNTL",
            "GRAS_SC_WINDOW_SCISSOR_BR",
            "RB_MRT[0].BUF_INFO",
            "RB_MRT[0].BASE",
            "RB_DEPTH_BUFFER_INFO",
            "DEPTH6_32",
            "SP_VS_BASE",
            "SP_VS_CONFIG",
            "BINDLESS_TEX",
            "SP_VS_PVT_MEM_PARAM",
            "SP_PS_BASE",
            "SP_PS_CONFIG",
            "SP_PS_CNTL_1",
            "SP_PS_MRT_CNTL",
            "SP_PS_OUTPUT_MASK",
            "SP_PS_OUTPUT_CNTL",
            "SP_BLEND_CNTL",
            "SP_SRGB_CNTL",
            "RB_SRGB_CNTL",
            "SP_LB_PARAM_LIMIT",
            "SP_PS_INITIAL_TEX_LOAD_CNTL",
            "SP_PS_INITIAL_TEX_LOAD[0].CMD",
            "SP_PS_INITIAL_TEX_INDEX[0].CMD",
            "VPC_VS_CNTL",
            "VPC_PS_CNTL",
            "VPC_VARYING_LM_TRANSFER_CNTL[0].DISABLE: 0xfffffff0",
            "VPC_VARYING_LM_TRANSFER_CNTL[0x1].DISABLE: 0xffffffff",
            "VPC_VARYING_INTERP_MODE[0].MODE",
            "VPC_VARYING_REPLACE_MODE[0].MODE",
            "PC_VS_CNTL",
            "VFD_STEREO_RENDERING_CNTL",
            "GRAS_SU_POINT_MINMAX",
            "GRAS_SU_POINT_SIZE",
            "GRAS_LRZ_CNTL",
            "RB_LRZ_CNTL",
            "VFD_VERTEX_BUFFER[0].BASE",
            "VFD_FETCH_INSTR[0].INSTR",
            "GRAS_CL_VIEWPORT[0].YSCALE: -256.000000",
            "GRAS_CL_GUARDBAND_CLIP_ADJ",
            "GRAS_SC_SCREEN_SCISSOR[0].BR",
            "RB_DEPTH_CNTL",
            "RB_STENCIL_CNTL",
            "RB_BLEND_CONSTANT_RED_FP32",
            "CP_LOAD_STATE6_GEOM",
            "ST6_UBO",
            "CP_LOAD_STATE6_FRAG",
            "SP_GFX_BINDLESS_BASE[0]",
            "CP_DRAW_INDX_OFFSET",
            "DI_PT_TRILIST",
            "DI_SRC_SEL_AUTO_INDEX",
            "DI_SRC_SEL_DMA",
            "INDEX4_SIZE_16_BIT",
            "CCU_CLEAN_COLOR",
            "CCU_CLEAN_DEPTH",
            "CP_SET_DRAW_STATE",
        "DISABLE_ALL_GROUPS",
        ]
        for token in required_3d:
            if token not in out_3d:
                raise SystemExit(f"cffdump sysmem_3d.rd missing expected A740 3D token '{token}':\n{out_3d}")

        # Cross-check Phase 3 Layer 2 GMEM Binning & Resolve .rd packet-by-packet with cffdump!
        p_gmem = subprocess.run(
            [str(GOLDEN_CFFDUMP), "--no-color", str(rd_gmem)],
            capture_output=True,
            text=True,
            check=True,
        )
        out_gmem = p_gmem.stdout + p_gmem.stderr
        assert "could not find" not in out_gmem.lower(), f"cffdump missing BO in gmem_3d.rd:\n{out_gmem}"
        required_gmem = [
            "0x43050a01",
            "CCU_CLEAN_COLOR",
            "CCU_CLEAN_DEPTH",
            "CCU_INVALIDATE_COLOR",
            "CCU_INVALIDATE_DEPTH",
            "CP_SKIP_IB2_ENABLE_GLOBAL",
            "RB_CCU_CACHE_CNTL",
            "COLOR_CACHE_SIZE = CCU_CACHE_SIZE_EIGHTH",
            "COLOR_OFFSET = 0xf4000",
            "RB_BUFFER_CNTL: { 0 }",
            "RB_CLEAR_TARGET",
            "CLEAR_MODE = CLEAR_MODE_GMEM",
            "RM6_BIN_RENDER_START",
            "USES_GMEM",
            "GRAS_SC_BIN_CNTL",
            "RB_CNTL",
            "RB_RESOLVE_CNTL_3",
            "VFD_RENDER_MODE",
            "CP_SET_VISIBILITY_OVERRIDE",
            "RB_WINDOW_OFFSET",
            "RB_RESOLVE_WINDOW_OFFSET",
            "SP_WINDOW_OFFSET",
            "TPL1_WINDOW_OFFSET",
            "RB_RESOLVE_OPERATION",
            "TYPE = BLIT_EVENT_CLEAR",
            "TYPE = BLIT_EVENT_LOAD",
            "TYPE = BLIT_EVENT_STORE",
            "CCU_RESOLVE",
            "CCU_END_RESOLVE_GROUP",
            "RM6_BIN_RESOLVE",
            "RM6_BIN_RENDER_END",
            "CCU_RESOLVE_CLEAN",
            "CLEAR_MODE = CLEAR_MODE_SYSMEM",
            "RT0_SYSMEM",
            "COLOR_OFFSET = 0x180000",
            "CP_DRAW_INDX_OFFSET",
        ]
        for token in required_gmem:
            if token not in out_gmem:
                raise SystemExit(f"cffdump gmem_3d.rd missing expected A740 GMEM token '{token}':\n{out_gmem}")
        # Verify multi-tile replay: Pass 1 (1024x768 8Bpp -> 3 tiles) + Pass 2 (1024x768 4Bpp -> 2 tiles) = 5 tiles
        tile_starts = out_gmem.count("MODE = RM6_BIN_RENDER_START")
        draw_count = out_gmem.count("opcode: CP_DRAW_INDX_OFFSET")
        assert tile_starts >= 4, f"Expected >=4 GMEM tiles across 2 passes, got {tile_starts}"
        assert draw_count == tile_starts, (
            f"Expected 1 draw replay per tile ({tile_starts}), got {draw_count}"
        )

        # Cross-check Phase 3 Layer 3 UBWC 4.0 (A2D clear + LINEAR<->UBWC4 + GMEM+UBWC4 + Sysmem+UBWC4) with cffdump!
        p_ubwc = subprocess.run(
            [str(GOLDEN_CFFDUMP), "--no-color", str(rd_ubwc)],
            capture_output=True,
            text=True,
            check=True,
        )
        out_ubwc = p_ubwc.stdout + p_ubwc.stderr
        assert "could not find" not in out_ubwc.lower(), f"cffdump missing BO in ubwc4.rd:\n{out_ubwc}"
        required_ubwc = [
            "0x43050a01",
            # Golden A A2D UBWC clear (bit-exact match to 01_desktop_idle__pid169__sub1.txt:995-1021)
            "RB_A2D_DEST_BUFFER_BASE: 0x105337000",
            "RB_A2D_DEST_FLAG_BUFFER_BASE: 0x105336000",
            "RB_A2D_DEST_FLAG_BUFFER_PITCH: { PITCH = 64 | ARRAY_PITCH = 1024 }",
            # TPL1 A2D UBWC_4 -> LINEAR hardware decompress transition
            "TPL1_A2D_SRC_TEXTURE_INFO",
            "TPL1_A2D_SRC_TEXTURE_FLAG_BASE",
            "TPL1_A2D_SRC_TEXTURE_FLAG_PITCH",
            # GMEM + UBWC 4.0 + Sysmem + UBWC 4.0
            "TILE6_3",
            "FLAGS",
            "LOSSLESSCOMPEN",
            "RB_COLOR_FLAG_BUFFER[0].ADDR",
            "RB_COLOR_FLAG_BUFFER[0].PITCH",
            "RB_DEPTH_FLAG_BUFFER_BASE",
            "RB_DEPTH_FLAG_BUFFER_PITCH",
            "RB_RESOLVE_SYSTEM_BUFFER_INFO",
            "RB_RESOLVE_SYSTEM_FLAG_BUFFER_BASE",
            "RB_RESOLVE_SYSTEM_FLAG_BUFFER_PITCH",
            "RM6_BIN_RENDER_START",
            "RM6_DIRECT_RENDER",
            "TYPE = BLIT_EVENT_LOAD",
            "TYPE = BLIT_EVENT_STORE",
        ]
        for token in required_ubwc:
            if token not in out_ubwc:
                raise SystemExit(f"cffdump ubwc4.rd missing expected A740 UBWC 4.0 token '{token}':\n{out_ubwc}")

        # #225.1 regression: ZERO TILE6_3 surfaces may ever emit COLOR_SWAP = WXYZ!
        # Mesa fd6_pipe2swap & all 170 A740 golden captures mandate WZYX for TILE6_3/UBWC4
        # and WXYZ for TILE6_LINEAR BGRA8 (e.g. UBWC4 -> LINEAR decompress).
        bad_tiled_swaps = [
            l.strip()
            for l in out_ubwc.splitlines()
            if "TILE6_3" in l and "COLOR_SWAP = WXYZ" in l
        ]
        if bad_tiled_swaps:
            raise SystemExit(
                f"#225.1 regression: TILE6_3/UBWC4 emitted WXYZ instead of WZYX:\n"
                + "\n".join(bad_tiled_swaps[:5])
            )
        assert any(
            "TPL1_A2D_SRC_TEXTURE_INFO" in l and "TILE6_3" in l and "FLAGS" in l and "COLOR_SWAP = WZYX" in l
            for l in out_ubwc.splitlines()
        ), "Expected UBWC_4 -> LINEAR BGRA8 src with TILE6_3 | FLAGS | COLOR_SWAP = WZYX"
        assert any(
            "RB_A2D_DEST_BUFFER_INFO" in l and "TILE6_LINEAR" in l and "COLOR_SWAP = WXYZ" in l
            for l in out_ubwc.splitlines()
        ), "Expected UBWC_4 -> LINEAR BGRA8 dst with TILE6_LINEAR | COLOR_SWAP = WXYZ"

        # #225.2 regression: Pass 2 (RM6_DIRECT_RENDER with DEPTH6_NONE) must explicitly zero
        # RB_DEPTH_FLAG_BUFFER_BASE and RB_DEPTH_FLAG_BUFFER_PITCH instead of inheriting Pass 1 UBWC depth flags!
        sysmem_idx = out_ubwc.find("MODE = RM6_DIRECT_RENDER")
        assert sysmem_idx != -1, "Expected RM6_DIRECT_RENDER pass in ubwc4.rd"
        sysmem_tail = out_ubwc[sysmem_idx:]
        assert "RB_DEPTH_FLAG_BUFFER_BASE: 0" in sysmem_tail and "RB_DEPTH_FLAG_BUFFER_PITCH: { PITCH = 0 | ARRAY_PITCH = 0 }" in sysmem_tail, (
            "#225.2 regression: Pass 2 (DEPTH6_NONE) failed to zero RB_DEPTH_FLAG_BUFFER_BASE/PITCH"
        )

        # Cross-check Phase 3 Layer 5 MSAA 4x + Hardware Resolve (GMEM UBWC4 + Sysmem EDR RGBA16F A2D)
        # + 16 Viewports & 16 Scissors packet-by-packet with cffdump!
        p_msaa = subprocess.run(
            [str(GOLDEN_CFFDUMP), "--no-color", str(rd_msaa_vp16)],
            capture_output=True,
            text=True,
            check=True,
        )
        out_msaa = p_msaa.stdout + p_msaa.stderr
        assert "could not find" not in out_msaa.lower(), f"cffdump missing BO in msaa4x_vp16.rd:\n{out_msaa}"
        required_msaa = [
            "0x43050a01",
            # MSAA 4x rasterization + sample pos + samplefreq
            "GRAS_SC_RAS_MSAA_CNTL",
            "GRAS_SC_DEST_MSAA_CNTL",
            "RB_RAS_MSAA_CNTL",
            "RB_DEST_MSAA_CNTL",
            "TPL1_RAS_MSAA_CNTL",
            "TPL1_DEST_MSAA_CNTL",
            "GRAS_SC_MSAA_SAMPLE_POS_CNTL",
            "RB_MSAA_SAMPLE_POS_CNTL",
            "TPL1_MSAA_SAMPLE_POS_CNTL",
            "RB_PS_SAMPLEFREQ_CNTL",
            "MSAA_FOUR",
            # 16 Viewports + 16 Scissors (golden sub3 match)
            "GRAS_CL_VIEWPORT[0xf].XOFFSET",
            "GRAS_SC_VIEWPORT_SCISSOR[0xf].BR",
            "GRAS_CL_VIEWPORT_ZCLAMP[0xf].MAX",
            "GRAS_SC_SCREEN_SCISSOR[0xf].BR",
            # #228.3: Viewport 0 sub-viewport [16,8,64,48] vs larger scissor [0,0,128,128]
            "GRAS_SC_VIEWPORT_SCISSOR[0].TL: { X = 16 | Y = 8 }",
            "GRAS_SC_VIEWPORT_SCISSOR[0].BR: { X = 79 | Y = 55 }",
            "GRAS_SC_SCREEN_SCISSOR[0].TL: { X = 0 | Y = 0 }",
            "GRAS_SC_SCREEN_SCISSOR[0].BR: { X = 127 | Y = 127 }",
            # Pass 1: GMEM 4x -> 1x UBWC 4.0 hardware resolve (BLIT_EVENT_STORE)
            "RB_RESOLVE_GMEM_BUFFER_INFO: { SAMPLES = MSAA_FOUR }",
            "RB_RESOLVE_SYSTEM_BUFFER_INFO",
            "TILE6_3",
            "FLAGS",
            "SAMPLES = MSAA_ONE",
            "TYPE = BLIT_EVENT_STORE",
            # Pass 2: EDR RGBA16F 4x MSAA stays in GMEM via Mesa store_cp_blit (TILE6_2 -> 1x MSAA_ONE, #228.1)
            "TILE6_2",
            "TPL1_A2D_SRC_TEXTURE_BASE: 0x1000000",
            "FMT6_16_16_16_16_FLOAT",
            "SAMPLES_AVERAGE",
            "CP_BLIT",
        ]
        for token in required_msaa:
            if token not in out_msaa:
                raise SystemExit(
                    f"cffdump msaa4x_vp16.rd missing expected A740 Layer 5 token '{token}':\n{out_msaa}"
                )

        # Cross-check Phase 3 Layer 6 + Layer 7 (Indirect Compute/Draw, A2D MipGen, Events, Multi-MRT 4x) with cffdump!
        p_l67 = subprocess.run(
            [str(GOLDEN_CFFDUMP), "--no-color", str(rd_layer67)],
            capture_output=True,
            text=True,
            check=True,
        )
        out_l67 = p_l67.stdout + p_l67.stderr
        assert "could not find" not in out_l67.lower(), f"cffdump missing BO in layer6_7.rd:\n{out_l67}"
        required_l67 = [
            "0x43050a01",
            # Layer 6: A2D bilinear mipmap generation
            "TPL1_A2D_SRC_TEXTURE_INFO",
            "FILTER",
            "CP_BLIT",
            # Layer 6: Indirect Compute Dispatch (golden sub5 match)
            "CP_WAIT_FOR_ME",
            "SS6_INDIRECT",
            "CP_EXEC_CS_INDIRECT",
            # Layer 7: GPU Event Signal + Wait
            "CP_MEM_WRITE",
            "CP_WAIT_MEM_WRITES",
            "CP_WAIT_REG_MEM",
            "WRITE_GE",
            "POLL_MEMORY",
            # Layer 6: Indirect Draw & Indirect Indexed Draw (Mesa tu_cmd_buffer match)
            "CP_DRAW_INDIRECT_MULTI",
            "INDIRECT_OP_NORMAL",
            "INDIRECT_OP_INDEXED",
            # Layer 7: Multi-MRT 4x (GMEM + Sysmem + per-MRT blend/sRGB/formats)
            "RB_PS_MRT_CNTL: { MRT = 4 }",
            "RB_PS_OUTPUT_MASK: { RT0 = 0xf | RT1 = 0xf | RT2 = 0xf | RT3 = 0xf | RT4 = 0 | RT5 = 0 | RT6 = 0 | RT7 = 0 }",
            "SP_PS_MRT[0x3].REG",
            "SP_PS_OUTPUT[0x3].REG",
            "RB_MRT[0x3].BUF_INFO",
            "RB_MRT[0x3].BASE_GMEM",
            "RB_SRGB_CNTL: { SRGB_MRT1 }",
            "SP_SRGB_CNTL: { SRGB_MRT1 }",
            "INDEPENDENT_BLEND_EN",
            "RM6_BIN_RENDER_START",
            "RM6_DIRECT_RENDER",
        ]
        for token in required_l67:
            if token not in out_l67:
                raise SystemExit(
                    f"cffdump layer6_7.rd missing expected A740 Layer 6+7 token '{token}':\n{out_l67}"
                )

        # Cross-check Phase 3 Layer 8A + #237 regressions (Desktop Formats + VS/FS Bindless0/1 + DepthBias/Clip + DepthOnly + Buf<->Tex)
        p_l8a = subprocess.run(
            [str(GOLDEN_CFFDUMP), "--no-color", str(rd_layer8a)],
            capture_output=True,
            text=True,
            check=True,
        )
        out_l8a = p_l8a.stdout + p_l8a.stderr
        assert "could not find" not in out_l8a.lower(), f"cffdump missing BO in layer8a.rd:\n{out_l8a}"
        required_l8a = [
            "0x43050a01",
            "FMT6_16_16_UINT",
            "COLOR_UINT",
            "FMT6_16_16_FLOAT",
            "FMT6_16_FLOAT",
            "FMT6_A8_UNORM",
            "DEPTH6_16",
            "SP_GFX_BINDLESS_BASE[0].DESCRIPTOR",
            "SP_GFX_BINDLESS_BASE[0x1].DESCRIPTOR",
            "GRAS_SU_POLY_OFFSET_SCALE",
            "GRAS_SU_POLY_OFFSET_OFFSET",
            "GRAS_SU_POLY_OFFSET_OFFSET_CLAMP",
            "POLY_OFFSET",
            "ZNEAR_CLIP_DISABLE",
            "ZFAR_CLIP_DISABLE",
            "Z_CLAMP_ENABLE",
            "SP_PS_MRT_CNTL: { MRT = 0 }",
            "RB_PS_MRT_CNTL: { MRT = 0 }",
            "CP_BLIT",
            "CP_MEM_TO_MEM",
            "LOSSLESSCOMPEN",
        ]
        for token in required_l8a:
            if token not in out_l8a:
                raise SystemExit(
                    f"cffdump layer8a.rd missing expected A740 Layer 8A token '{token}':\n{out_l8a}"
                )

        # Cross-check Phase 5A Legal Intra-CB GMEM Pass Fusion .rd with cffdump!
        p_fus = subprocess.run(
            [str(GOLDEN_CFFDUMP), "--no-color", str(rd_fusion)],
            capture_output=True,
            text=True,
            check=True,
        )
        out_fus = p_fus.stdout + p_fus.stderr
        assert "could not find" not in out_fus.lower(), f"cffdump missing BO in phase5a_fusion.rd:\n{out_fus}"
        assert out_fus.count("MODE = RM6_BIN_RENDER_START") == 1, f"Expected 1 fused GMEM pass:\n{out_fus}"
        assert out_fus.count("MODE = RM6_BIN_RENDER_END") == 1, f"Expected 1 fused GMEM pass end:\n{out_fus}"
        assert "BLIT_EVENT_LOAD" not in out_fus, f"Expected ZERO GMEM reload after fusion:\n{out_fus}"
        assert out_fus.count("TYPE = BLIT_EVENT_CLEAR") >= 2, f"Expected color+depth clears in fused GMEM pass:\n{out_fus}"
        assert out_fus.count("TYPE = BLIT_EVENT_STORE") >= 2, f"Expected color+depth stores in fused GMEM pass:\n{out_fus}"
        assert out_fus.count("opcode: CP_DRAW_INDX_OFFSET") == 2, f"Expected both P1 & P2 draws in fused tile body:\n{out_fus}"

        # Cross-check P0-1 Full 32-output VS->VPC->FS Linkage + A740 FS Sysvals .rd with cffdump!
        p_p01 = subprocess.run(
            [str(GOLDEN_CFFDUMP), "--no-color", str(rd_p01)],
            capture_output=True,
            text=True,
            check=True,
        )
        out_p01 = p_p01.stdout + p_p01.stderr
        assert "could not find" not in out_p01.lower(), f"cffdump missing BO in p0_1_linkage_sysvals.rd:\n{out_p01}"
        required_p01 = [
            "SP_VS_OUTPUT[0x5].REG",       # Output #10 & #11 (>8 VS outputs never truncated!)
            "SP_VS_VPC_DEST[0x2].REG",     # VPC destinations #8..#11 (pos_loc=44!)
            "OUTLOC3 = 44",
            "VPC_VARYING_INTERP_MODE[0].MODE: 0x55555555",
            "VPC_VARYING_REPLACE_MODE[0].MODE: 0x18",
            "VPC_VARYING_LM_TRANSFER_CNTL[0].DISABLE: 0xffffffcc",
            "VPC_VARYING_LM_TRANSFER_CNTL[0x1].DISABLE: 0xfffffff0",
            "LAYERLOC = 48",
            "VIEWLOC = 49",
            "PRIMIDLOC = 50",
            "VIEWIDLOC = 51",
            "SYSVAL_REGS_COUNT = 14",
            "SYSVAL_REGS_COUNT = 5",
            "SP_REG_PROG_ID_0",
            "FACEREGID = r2.x",
            "SAMPLEID = r2.y",
            "SAMPLEMASK = r2.z",
            "CENTERRHW = r3.z",
            "SP_REG_PROG_ID_1",
            "IJ_PERSP_PIXEL = r0.x",
            "IJ_LINEAR_PIXEL = r4.x",
            "SP_REG_PROG_ID_2",
            "IJ_PERSP_SAMPLE = r3.x",
            "XYCOORDREGID = r1.x",
            "ZWCOORDREGID = r1.z",
            "COORD_MASK = 0xf",
            "FACENESS",
            "CENTERRHW",
            "RB_PS_INPUT_CNTL",
            "FRAGCOORD_SAMPLE",
            "RB_PS_SAMPLEFREQ_CNTL: { PER_SAMP_MODE }",
            "GRAS_LRZ_PS_INPUT_CNTL",
            "GRAS_LRZ_PS_SAMPLEFREQ_CNTL: { PER_SAMP_MODE }",
            "PIXLODENABLE",
            "LODPIXMASK",
            "DUAL_COLOR_IN_ENABLE",
            "STENCILREF_REGID = r5.x",
            "COORD_MASK = 0x3",
        ]
        for token in required_p01:
            if token not in out_p01:
                raise SystemExit(
                    f"cffdump p0_1_linkage_sysvals.rd missing expected A740 P0-1 token '{token}':\n{out_p01}"
                )
        # Verify Pipeline 2 (A740 has_implicit_fragface_fragcoord_ij_linear=True):
        # GRAS_CL_INTERP_CNTL & RB_INTERP_CNTL with COORD_MASK = 0x3 MUST NOT force IJ_LINEAR_PIXEL!
        p2_interp_lines = [l for l in out_p01.splitlines() if "COORD_MASK = 0x3" in l]
        assert len(p2_interp_lines) >= 2, f"Expected >=2 COORD_MASK=0x3 interp lines, got:\n{p2_interp_lines}"
        for line in p2_interp_lines:
            assert "IJ_LINEAR_PIXEL" not in line, f"A740 implicit ij_linear violated: {line}"

        # Global A740 hardware invariants across ALL 10 .rd files (#225.1, #228.1, #228.2, #240.3, #240.4):
        for rd_name, rd_out in [
            ("full.rd", out_full),
            ("split.rd", out_split),
            ("sysmem_3d.rd", out_3d),
            ("gmem_3d.rd", out_gmem),
            ("ubwc4.rd", out_ubwc),
            ("msaa4x_vp16.rd", out_msaa),
            ("layer6_7.rd", out_l67),
            ("layer8a.rd", out_l8a),
            ("phase5a_fusion.rd", out_fus),
            ("p0_1_linkage_sysvals.rd", out_p01),
        ]:
            for line in rd_out.splitlines():
                if "TILE6_3" in line and "COLOR_SWAP = WXYZ" in line:
                    raise SystemExit(f"#225.1 regression in {rd_name}: {line.strip()}")
                if "RB_A2D_DEST_BUFFER_INFO" in line and (
                    "MSAA_TWO" in line or "MSAA_FOUR" in line or "MSAA_EIGHT" in line
                ):
                    raise SystemExit(f"#228.1 regression (A2D MSAA dst) in {rd_name}: {line.strip()}")
                if "RB_DEPTH_BUFFER_INFO" in line and "TILE6_LINEAR" in line and "DEPTH6_NONE" not in line:
                    raise SystemExit(f"#228.2 regression (Linear D/S) in {rd_name}: {line.strip()}")
                if "SP_PS_CONST_CONFIG" in line and "CONSTLEN = 0" in line:
                    raise SystemExit(f"#240.3 regression (FS CONSTLEN=0 quirk) in {rd_name}: {line.strip()}")
                if "SP_VS_CONST_CONFIG" in line and "CONSTLEN = 0" in line:
                    raise SystemExit(f"#240.3 regression (VS CONSTLEN=0) in {rd_name}: {line.strip()}")
                if "R2D_SNORM8" in line:
                    raise SystemExit(f"#240.4 regression (unused R2D_SNORM8) in {rd_name}: {line.strip()}")

        print(
            f"PASS: cffdump packet verification green "
            f"(full_rd: {len(required_full)}/{len(required_full)} A740 tokens; "
            f"split_rd: {out_split.count('cmdstream[')} IBs with SP_CS_BASE state restore; "
            f"sysmem_3d.rd: {len(required_3d)}/{len(required_3d)} A740 3D tokens; "
            f"gmem_3d.rd: {len(required_gmem)}/{len(required_gmem)} A740 GMEM tokens across {tile_starts} tiles; "
            f"ubwc4.rd: {len(required_ubwc)}/{len(required_ubwc)} A740 UBWC 4.0 tokens; "
            f"msaa4x_vp16.rd: {len(required_msaa)}/{len(required_msaa)} A740 MSAA4x+Resolve+16VP tokens; "
            f"layer6_7.rd: {len(required_l67)}/{len(required_l67)} A740 Layer6+7 tokens; "
            f"layer8a.rd: {len(required_l8a)}/{len(required_l8a)} A740 Layer8A+#237+#240 tokens; "
            f"phase5a_fusion.rd: 1 fused GMEM pass, 0 BLIT_EVENT_LOAD, 2 draws; "
            f"p0_1_linkage_sysvals.rd: {len(required_p01)}/{len(required_p01)} A740 P0-1 tokens)"
        )


def run_descriptors_a830_tests(repo_root: Path) -> None:
    pm4_dir = repo_root / "cpp/pm4-a740"
    with tempfile.TemporaryDirectory() as td:
        bin_path = Path(td) / "descriptors_a830_test"
        cmd = [
            "g++",
            "-std=c++20",
            "-Wall",
            "-Wextra",
            "-Wno-missing-field-initializers",
            "-Werror",
            "-fsanitize=address,undefined",
            "-fno-omit-frame-pointer",
            f"-I{repo_root / 'schema/include'}",
            f"-I{pm4_dir / 'include'}",
            f"-I{pm4_dir / 'third_party/mesa-registers/generated'}",
            str(pm4_dir / "src/ib_writer.cpp"),
            str(pm4_dir / "src/emitter.cpp"),
            str(pm4_dir / "src/emitter_a830.cpp"),
            str(pm4_dir / "src/sysmem_3d.cpp"),
            str(pm4_dir / "src/sysmem_3d_a830.cpp"),
            str(pm4_dir / "src/gmem_a740.cpp"),
            str(pm4_dir / "src/gmem_a830.cpp"),
            str(pm4_dir / "src/ubwc_a740.cpp"),
            str(pm4_dir / "src/ubwc_a830.cpp"),
            str(pm4_dir / "src/descriptors_a740.cpp"),
            str(pm4_dir / "src/descriptors_a830.cpp"),
            str(pm4_dir / "tests/descriptors_a830_test.cpp"),
            "-o",
            str(bin_path),
        ]
        subprocess.run(cmd, check=True)
        subprocess.run([str(bin_path)], check=True)


def run_pm4_a830_tests(repo_root: Path) -> None:
    pm4_dir = repo_root / "cpp/pm4-a740"
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        bin_path = td_path / "pm4_a830_test"
        full_rd = td_path / "a830_compute_blit.rd"
        split_rd = td_path / "a830_split.rd"
        rd_3d = td_path / "a830_sysmem_3d.rd"
        rd_gmem = td_path / "a830_gmem_vsc_lrz.rd"
        rd_ubwc = td_path / "a830_ubwc5.rd"
        rd_fb = td_path / "a830_fb_fetch.rd"
        cmd = [
            "g++",
            "-std=c++20",
            "-Wall",
            "-Wextra",
            "-Wno-missing-field-initializers",
            "-Werror",
            "-fsanitize=address,undefined",
            "-fno-omit-frame-pointer",
            f"-I{repo_root / 'schema/include'}",
            f"-I{pm4_dir / 'include'}",
            f"-I{pm4_dir / 'third_party/mesa-registers/generated'}",
            str(pm4_dir / "src/ib_writer.cpp"),
            str(pm4_dir / "src/emitter.cpp"),
            str(pm4_dir / "src/emitter_a830.cpp"),
            str(pm4_dir / "src/sysmem_3d.cpp"),
            str(pm4_dir / "src/sysmem_3d_a830.cpp"),
            str(pm4_dir / "src/gmem_a740.cpp"),
            str(pm4_dir / "src/gmem_a830.cpp"),
            str(pm4_dir / "src/ubwc_a740.cpp"),
            str(pm4_dir / "src/ubwc_a830.cpp"),
            str(pm4_dir / "src/descriptors_a740.cpp"),
            str(pm4_dir / "src/descriptors_a830.cpp"),
            str(pm4_dir / "tests/pm4_a830_test.cpp"),
            "-o",
            str(bin_path),
        ]
        subprocess.run(cmd, check=True)
        subprocess.run([str(bin_path), str(full_rd), str(split_rd), str(rd_3d), str(rd_gmem), str(rd_ubwc), str(rd_fb)], check=True)

        if GOLDEN_CFFDUMP.is_file():
            env = os.environ.copy()
            env.setdefault("RNN_PATH", str(pm4_dir / "third_party/mesa-registers/xml"))
            p_full = subprocess.run(
                [str(GOLDEN_CFFDUMP), "--no-color", str(full_rd)],
                capture_output=True,
                text=True,
                check=True,
                env=env,
            )
            out_full = p_full.stdout + p_full.stderr
            assert "could not find" not in out_full.lower(), f"cffdump missing BO in a830_compute_blit.rd:\n{out_full}"
            for token in (
                "0x44050001",
                "CP_SET_MODE",
                "CP_THREAD_CONTROL",
                "RB_CCU_CACHE_CNTL",
                "SP_UPDATE_CNTL",
                "SP_CS_BINDLESS_INVALIDATE",
                "SP_CS_BASE",
                "SP_CS_CNTL_0",
                "THREAD128",
                "SP_PS_WAVE_CNTL",
                "SP_CS_HYSTERESIS",
                "SP_CS_PVT_MEM_SIZE",
                "PERWAVEMEMLAYOUT",
                "CP_LOAD_STATE6_FRAG",
                "SS6_INDIRECT",
                "CP_EXEC_CS",
                "CP_EXEC_CS_INDIRECT",
                "CACHE_CLEAN",
                "CACHE_INVALIDATE7",
                "GRAS_A2D_BLT_CNTL",
                "TPL1_A2D_BLT_CNTL",
                "RB_A2D_BLT_CNTL",
                "CP_BLIT",
                "CP_MEM_TO_MEM",
                "CP_WAIT_REG_MEM",
                "CP_REG_TO_MEM",
                "CP_ALWAYS_ON_COUNTER",
            ):
                if token not in out_full:
                    raise SystemExit(f"cffdump a830_compute_blit.rd missing A830 token '{token}':\n{out_full}")
            for line in out_full.splitlines():
                if "TILE6_3" in line and "COLOR_SWAP = WXYZ" in line:
                    raise SystemExit(f"#225.1 regression in a830_compute_blit.rd: {line.strip()}")

            p_split = subprocess.run(
                [str(GOLDEN_CFFDUMP), "--no-color", str(split_rd)],
                capture_output=True,
                text=True,
                check=True,
                env=env,
            )
            out_split = p_split.stdout + p_split.stderr
            assert "could not find" not in out_split.lower(), f"cffdump missing BO in a830_split.rd:\n{out_split}"
            assert out_split.count("cmdstream[") >= 2, f"Expected >=2 cmdstreams in a830_split.rd:\n{out_split}"
            assert out_split.count("SP_CS_BASE:") >= 2, f"Expected SP_CS_BASE restored in a830_split.rd:\n{out_split}"

            p_3d = subprocess.run(
                [str(GOLDEN_CFFDUMP), "--no-color", str(rd_3d)],
                capture_output=True,
                text=True,
                check=True,
                env=env,
            )
            out_3d = p_3d.stdout + p_3d.stderr
            assert "could not find" not in out_3d.lower(), f"cffdump missing BO in a830_sysmem_3d.rd:\n{out_3d}"
            for token in (
                "0x44050001",
                "RM6_DIRECT_RENDER",
                "RB_CCU_CACHE_CNTL",
                "VPC_ATTR_BUF_GMEM_BASE",
                "VPC_POS_BUF_GMEM_BASE",
                "VPC_BV_POS_BUF_GMEM_BASE",
                "RB_PS_CNTL",
                "RB_LB_PARAM_LIMIT",
                "SP_MRT_BLEND_CNTL",
                "PC_VS_INPUT_CNTL",
                "GRAS_RAST_CNTL",
                "GRAS_SU_STEREO_CNTL",
                "RB_VIEWPORT_ZCLAMP_MIN",
                "RB_VIEWPORT_ZCLAMP_MAX",
                "SP_GFX_BINDLESS_INVALIDATE",
                "SP_VS_BASE",
                "SP_PS_BASE",
                "SP_VS_PVT_MEM_SIZE",
                "SP_PS_PVT_MEM_SIZE",
                "O_DEPTH_01_CLAMP_EN",
                "CP_DRAW_INDX_OFFSET",
                "CP_DRAW_INDIRECT_MULTI",
                "CP_SET_DRAW_STATE",
                "CP_BARRIER",
                "BLIT_EVENT_CLEAR",
                "CLEAR_MODE_SYSMEM",
                "CCU_CLEAN_COLOR",
                "CCU_CLEAN_DEPTH",
                "CCU_RESOLVE_CLEAN",
            ):
                if token not in out_3d:
                    raise SystemExit(f"cffdump a830_sysmem_3d.rd missing A830 3D token '{token}':\n{out_3d}")
            for line in out_3d.splitlines():
                if "TILE6_3" in line and "COLOR_SWAP = WXYZ" in line:
                    raise SystemExit(f"#225.1 regression in a830_sysmem_3d.rd: {line.strip()}")

            p_gmem = subprocess.run(
                [str(GOLDEN_CFFDUMP), "--no-color", str(rd_gmem)],
                capture_output=True,
                text=True,
                check=True,
                env=env,
            )
            out_gmem = p_gmem.stdout + p_gmem.stderr
            assert "could not find" not in out_gmem.lower(), f"cffdump missing BO in a830_gmem_vsc_lrz.rd:\n{out_gmem}"
            for token in (
                "0x44050001",
                "RB_CCU_CACHE_CNTL",
                "VPC_ATTR_BUF_GMEM_BASE",
                "VPC_POS_BUF_GMEM_BASE",
                "VPC_BV_POS_BUF_GMEM_BASE",
                "TPL1_BIN_SIZE",
                "TPL1_A2D_BIN_SIZE",
                "SP_BIN_SIZE",
                "RB_MRT_GMEM_DIMENSION",
                "RB_DEPTH_GMEM_DIMENSION",
                "RB_STENCIL_GMEM_DIMENSION",
                "GRAS_LRZ_BUFFER_SLICE_PITCH",
                "LRZ_CLEAR",
                "LRZ_CACHE_INVALIDATE",
                "VSC_BIN_SIZE",
                "VSC_BINNING_START",
                "VSC_BINNING_END",
                "CP_SET_PSEUDO_REG",
                "CP_SET_BIN_DATA5_OFFSET",
                "CP_REG_TO_MEM",
                "CP_MEM_TO_OC_MEM",
                "RM6_BIN_VISIBILITY",
                "RM6_BIN_RENDER_START",
                "RM6_BIN_END_OF_DRAWS",
                "RM6_BIN_RESOLVE",
                "RM6_BIN_RENDER_END",
                "BLIT_EVENT_CLEAR",
                "BLIT_EVENT_STORE",
                "CP_INDIRECT_BUFFER",
            ):
                if token not in out_gmem:
                    raise SystemExit(f"cffdump a830_gmem_vsc_lrz.rd missing A830 GMEM token '{token}':\n{out_gmem}")
            for line in out_gmem.splitlines():
                if "TILE6_3" in line and "COLOR_SWAP = WXYZ" in line:
                    raise SystemExit(f"#225.1 regression in a830_gmem_vsc_lrz.rd: {line.strip()}")

            p_ubwc = subprocess.run(
                [str(GOLDEN_CFFDUMP), "--no-color", str(rd_ubwc)],
                capture_output=True,
                text=True,
                check=True,
                env=env,
            )
            out_ubwc = p_ubwc.stdout + p_ubwc.stderr
            assert "could not find" not in out_ubwc.lower(), f"cffdump missing BO in a830_ubwc5.rd:\n{out_ubwc}"
            for token in (
                "0x44050001",
                "TILE6_3",
                "FLAGS",
                "LOSSLESSCOMPEN",
                "RB_A2D_DEST_FLAG_BUFFER_BASE",
                "RB_A2D_DEST_FLAG_BUFFER_PITCH",
                "TPL1_A2D_SRC_TEXTURE_FLAG_BASE",
                "TPL1_A2D_SRC_TEXTURE_FLAG_PITCH",
                "RB_COLOR_FLAG_BUFFER[0].ADDR",
                "RB_DEPTH_FLAG_BUFFER_BASE",
                "RB_DEPTH_FLAG_BUFFER_PITCH",
                "RB_RESOLVE_SYSTEM_FLAG_BUFFER_BASE",
                "RB_RESOLVE_SYSTEM_FLAG_BUFFER_PITCH",
                "RM6_DIRECT_RENDER",
                "RM6_BIN_RENDER_START",
                "TILE6_2",
                "CACHE_CLEAN",
                "CACHE_INVALIDATE7",
            ):
                if token not in out_ubwc:
                    raise SystemExit(f"cffdump a830_ubwc5.rd missing A830 UBWC 5.0 token '{token}':\n{out_ubwc}")
            for line in out_ubwc.splitlines():
                if "TILE6_3" in line and "COLOR_SWAP = WXYZ" in line:
                    raise SystemExit(f"#225.1 regression in a830_ubwc5.rd: {line.strip()}")
            print("PASS: cffdump A830 Gen8 (0x44050001) packet verification green (full + split + sysmem_3d + gmem_vsc_lrz + ubwc5 .rd)")


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    run_descriptors_a830_tests(repo_root)
    run_pm4_a830_tests(repo_root)
    run_pm4_a740_tests(repo_root)
    run_compiler_shim_tests(repo_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
