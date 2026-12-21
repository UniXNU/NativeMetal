#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""End-to-end cross-language integration check:
Rust (metal-plan) -> binary CommandBatch -> C++ (pm4-a740 under ASan/UBSan) -> Mesa cffdump."""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path


def _find_cffdump() -> Path:
    for env_key in ("NM_CFFDUMP", "CFFDUMP"):
        val = os.environ.get(env_key)
        if val:
            return Path(val)
    on_path = shutil.which("cffdump")
    if on_path:
        return Path(on_path)
    repo_root = Path(__file__).resolve().parents[1]
    candidates = [
        parent / "sheng-gpu-golden-capture/tools/cffdump"
        for parent in list(repo_root.parents)[:4]
    ]
    return next((p for p in candidates if p.is_file()), Path("cffdump"))


GOLDEN_CFFDUMP = _find_cffdump()


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    pm4_dir = repo_root / "cpp/pm4-a740"
    rnn_xml_dir = pm4_dir / "third_party/mesa-registers/xml"
    if rnn_xml_dir.is_dir():
        os.environ.setdefault("RNN_PATH", str(rnn_xml_dir))

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        batch_bin = td_path / "rust_plan.batch"
        out_rd = td_path / "rust_to_cpp_a740.rd"
        cli_bin = td_path / "pm4_batch_to_rd"

        # 1. Run Rust metal-plan example to produce binary CommandBatch
        subprocess.run(
            [
                "cargo",
                "run",
                "--quiet",
                "--manifest-path",
                str(repo_root / "Cargo.toml"),
                "-p",
                "metal-plan",
                "--example",
                "emit_sample_batch",
                "--",
                str(batch_bin),
            ],
            check=True,
        )

        # 2. Build & run C++ pm4-a740 CLI under ASan/UBSan
        subprocess.run(
            [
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
                str(pm4_dir / "tests/pm4_batch_to_rd.cpp"),
                "-o",
                str(cli_bin),
            ],
            check=True,
        )
        subprocess.run([str(cli_bin), str(batch_bin), "7", str(out_rd)], check=True)

        # 3. Decode with real Mesa cffdump and assert every A740 packet & auto-inserted barrier
        proc = subprocess.run(
            [str(GOLDEN_CFFDUMP), "--no-color", str(out_rd)],
            capture_output=True,
            text=True,
            check=True,
        )
        decoded = proc.stdout + proc.stderr
        assert "could not find" not in decoded.lower(), decoded
        for expected in (
            "0x43050a01",
            "SP_CS_BASE: 0x100100080",
            "SP_CS_BINDLESS_BASE",
            "CP_LOAD_STATE6_FRAG",
            "RM6_COMPUTE",
            "CP_EXEC_CS",
            "CACHE_FLUSH7",
            "CACHE_INVALIDATE7",
            "CP_MEM_WRITE",
            "CP_MEM_TO_MEM",
            "RB_A2D_BLT_CNTL",
            "TPL1_A2D_SRC_TEXTURE_INFO",
            "CP_BLIT",
            "CP_REG_TO_MEM",
            "CP_ALWAYS_ON_COUNTER",
        ):
            if expected not in decoded:
                raise SystemExit(f"Missing expected token '{expected}' in cffdump output:\n{decoded}")

        # 4. Phase 3 Layer 1 E2E: Rust metal-plan Sysmem 3D -> C++ pm4-a740 -> Mesa cffdump!
        batch_3d = td_path / "rust_sysmem_3d.batch"
        out_3d_rd = td_path / "rust_to_cpp_sysmem_3d.rd"
        subprocess.run(
            [
                "cargo",
                "run",
                "--quiet",
                "--manifest-path",
                str(repo_root / "Cargo.toml"),
                "-p",
                "metal-plan",
                "--example",
                "emit_sysmem_3d_batch",
                "--",
                str(batch_3d),
            ],
            check=True,
        )
        subprocess.run([str(cli_bin), str(batch_3d), "7", str(out_3d_rd)], check=True)
        proc_3d = subprocess.run(
            [str(GOLDEN_CFFDUMP), "--no-color", str(out_3d_rd)],
            capture_output=True,
            text=True,
            check=True,
        )
        decoded_3d = proc_3d.stdout + proc_3d.stderr
        assert "could not find" not in decoded_3d.lower(), decoded_3d
        for expected in (
            "0x43050a01",
            "RM6_BLIT2DSCALE",
            "RM6_DIRECT_RENDER",
            "RB_CCU_CNTL",
            "RT0_SYSMEM",
            "RB_MRT[0].BASE",
            "DEPTH6_32",
            "SP_VS_BASE",
            "SP_PS_BASE",
            "GRAS_CL_VIEWPORT[0].YSCALE: -256.000000",
            "VFD_VERTEX_BUFFER[0].BASE",
            "RB_DEPTH_CNTL",
            "CP_LOAD_STATE6_GEOM",
            "CP_LOAD_STATE6_FRAG",
            "SP_GFX_BINDLESS_BASE[0]",
            "CP_DRAW_INDX_OFFSET",
            "DI_SRC_SEL_AUTO_INDEX",
            "DI_SRC_SEL_DMA",
            "CP_SET_DRAW_STATE",
            "DISABLE_ALL_GROUPS",
        ):
            if expected not in decoded_3d:
                raise SystemExit(f"Missing expected 3D token '{expected}' in cffdump output:\n{decoded_3d}")

        # 5. Phase 3 Layer 2 E2E: Rust metal-plan GMEM 3D -> C++ pm4-a740 -> Mesa cffdump!
        batch_gmem = td_path / "rust_gmem_3d.batch"
        out_gmem_rd = td_path / "rust_to_cpp_gmem_3d.rd"
        subprocess.run(
            [
                "cargo",
                "run",
                "--quiet",
                "--manifest-path",
                str(repo_root / "Cargo.toml"),
                "-p",
                "metal-plan",
                "--example",
                "emit_gmem_3d_batch",
                "--",
                str(batch_gmem),
            ],
            check=True,
        )
        subprocess.run([str(cli_bin), str(batch_gmem), "7", str(out_gmem_rd)], check=True)
        proc_gmem = subprocess.run(
            [str(GOLDEN_CFFDUMP), "--no-color", str(out_gmem_rd)],
            capture_output=True,
            text=True,
            check=True,
        )
        decoded_gmem = proc_gmem.stdout + proc_gmem.stderr
        assert "could not find" not in decoded_gmem.lower(), decoded_gmem
        for expected in (
            "0x43050a01",
            "COLOR_CACHE_SIZE = CCU_CACHE_SIZE_EIGHTH",
            "COLOR_OFFSET = 0xf4000",
            "RB_BUFFER_CNTL: { 0 }",
            "CLEAR_MODE = CLEAR_MODE_GMEM",
            "MODE = RM6_BIN_RENDER_START",
            "USES_GMEM",
            "TYPE = BLIT_EVENT_CLEAR",
            "TYPE = BLIT_EVENT_LOAD",
            "TYPE = BLIT_EVENT_STORE",
            "CCU_RESOLVE",
            "CCU_END_RESOLVE_GROUP",
            "RM6_BIN_RESOLVE",
            "RM6_BIN_RENDER_END",
            "CCU_RESOLVE_CLEAN",
            "CLEAR_MODE = CLEAR_MODE_SYSMEM",
            "COLOR_OFFSET = 0x180000",
            "opcode: CP_DRAW_INDX_OFFSET",
        ):
            if expected not in decoded_gmem:
                raise SystemExit(f"Missing expected GMEM token '{expected}' in cffdump output:\n{decoded_gmem}")
        tiles = decoded_gmem.count("MODE = RM6_BIN_RENDER_START")
        draws = decoded_gmem.count("opcode: CP_DRAW_INDX_OFFSET")
        assert tiles == 5 and draws == 5, f"Expected 5 tiles & 5 draw replays, got tiles={tiles} draws={draws}"

        # 6. Phase 3 Layer 3 E2E: Rust metal-plan UBWC 4.0 (LINEAR<->UBWC4 + GMEM+UBWC4) -> C++ pm4-a740 -> Mesa cffdump!
        batch_ubwc = td_path / "rust_ubwc4.batch"
        out_ubwc_rd = td_path / "rust_to_cpp_ubwc4.rd"
        subprocess.run(
            [
                "cargo",
                "run",
                "--quiet",
                "--manifest-path",
                str(repo_root / "Cargo.toml"),
                "-p",
                "metal-plan",
                "--example",
                "emit_ubwc4_batch",
                "--",
                str(batch_ubwc),
            ],
            check=True,
        )
        subprocess.run([str(cli_bin), str(batch_ubwc), "7", str(out_ubwc_rd)], check=True)
        proc_ubwc = subprocess.run(
            [str(GOLDEN_CFFDUMP), "--no-color", str(out_ubwc_rd)],
            capture_output=True,
            text=True,
            check=True,
        )
        decoded_ubwc = proc_ubwc.stdout + proc_ubwc.stderr
        assert "could not find" not in decoded_ubwc.lower(), decoded_ubwc
        for expected in (
            "0x43050a01",
            "TILE6_3",
            "FLAGS",
            "LOSSLESSCOMPEN",
            "RB_A2D_DEST_FLAG_BUFFER_BASE",
            "RB_A2D_DEST_FLAG_BUFFER_PITCH",
            "TPL1_A2D_SRC_TEXTURE_FLAG_BASE",
            "TPL1_A2D_SRC_TEXTURE_FLAG_PITCH",
            "RB_COLOR_FLAG_BUFFER[0].ADDR",
            "RB_DEPTH_FLAG_BUFFER_BASE",
            "RB_RESOLVE_SYSTEM_FLAG_BUFFER_BASE",
            "MODE = RM6_BIN_RENDER_START",
            "TYPE = BLIT_EVENT_LOAD",
            "TYPE = BLIT_EVENT_STORE",
            "opcode: CP_DRAW_INDX_OFFSET",
        ):
            if expected not in decoded_ubwc:
                raise SystemExit(f"Missing expected UBWC 4.0 token '{expected}' in cffdump output:\n{decoded_ubwc}")
        ubwc_tiles = decoded_ubwc.count("MODE = RM6_BIN_RENDER_START")
        assert ubwc_tiles == 3, f"Expected 3 GMEM+UBWC4 tiles for 1024x768 8Bpp, got {ubwc_tiles}"

        # 7. Phase 3 Layer 4+5 E2E: Rust metal-plan (GMEM 4x MSAA -> UBWC4 resolve + 16VP +
        #    A2D UBWC4->Linear decompress + PresentDrawable + EDR RGBA16F 4x MSAA Sysmem A2D resolve)
        #    -> C++ pm4-a740 (ASan/UBSan) -> Mesa cffdump!
        batch_l5 = td_path / "rust_msaa4x_vp16.batch"
        out_l5_rd = td_path / "rust_to_cpp_msaa4x_vp16.rd"
        subprocess.run(
            [
                "cargo",
                "run",
                "--quiet",
                "--manifest-path",
                str(repo_root / "Cargo.toml"),
                "-p",
                "metal-plan",
                "--example",
                "emit_msaa4x_vp16_batch",
                "--",
                str(batch_l5),
            ],
            check=True,
        )
        subprocess.run([str(cli_bin), str(batch_l5), "7", str(out_l5_rd)], check=True)
        proc_l5 = subprocess.run(
            [str(GOLDEN_CFFDUMP), "--no-color", str(out_l5_rd)],
            capture_output=True,
            text=True,
            check=True,
        )
        decoded_l5 = proc_l5.stdout + proc_l5.stderr
        assert "could not find" not in decoded_l5.lower(), decoded_l5
        for expected in (
            "0x43050a01",
            "MSAA_FOUR",
            "GRAS_SC_MSAA_SAMPLE_POS_CNTL",
            "RB_PS_SAMPLEFREQ_CNTL",
            "GRAS_CL_VIEWPORT[0xf].XOFFSET",
            "GRAS_SC_VIEWPORT_SCISSOR[0xf].BR",
            "GRAS_SC_SCREEN_SCISSOR[0xf].BR",
            "RB_RESOLVE_GMEM_BUFFER_INFO: { SAMPLES = MSAA_FOUR }",
            "SAMPLES = MSAA_ONE",
            "TYPE = BLIT_EVENT_STORE",
            "TPL1_A2D_SRC_TEXTURE_FLAG_BASE",
            "TILE6_2",
            "TPL1_A2D_SRC_TEXTURE_BASE: 0x1000000",
            "FMT6_16_16_16_16_FLOAT",
            "SAMPLES_AVERAGE",
            "CACHE_FLUSH7",
        ):
            if expected not in decoded_l5:
                raise SystemExit(f"Missing expected Layer 4+5 token '{expected}' in cffdump output:\n{decoded_l5}")
        # 8. Phase 3 Layer 6+7 E2E: Rust metal-plan (Indirect Compute + Bilinear MipGen +
        #    MTLEvent GPU signal/wait + Multi-MRT 4x GMEM + MTLFence + Indirect Normal/Indexed Draws)
        #    -> C++ pm4-a740 (ASan/UBSan) -> Mesa cffdump!
        batch_l67 = td_path / "rust_layer6_7.batch"
        out_l67_rd = td_path / "rust_to_cpp_layer6_7.rd"
        subprocess.run(
            [
                "cargo",
                "run",
                "--quiet",
                "--manifest-path",
                str(repo_root / "Cargo.toml"),
                "-p",
                "metal-plan",
                "--example",
                "emit_layer6_7_batch",
                "--",
                str(batch_l67),
            ],
            check=True,
        )
        subprocess.run([str(cli_bin), str(batch_l67), "7", str(out_l67_rd)], check=True)
        proc_l67 = subprocess.run(
            [str(GOLDEN_CFFDUMP), "--no-color", str(out_l67_rd)],
            capture_output=True,
            text=True,
            check=True,
        )
        decoded_l67 = proc_l67.stdout + proc_l67.stderr
        assert "could not find" not in decoded_l67.lower(), decoded_l67
        for expected in (
            "0x43050a01",
            "CP_EXEC_CS_INDIRECT",
            "SS6_INDIRECT",
            "TPL1_A2D_SRC_TEXTURE_INFO",
            "FILTER",
            "CP_MEM_WRITE",
            "CP_WAIT_MEM_WRITES",
            "CP_WAIT_REG_MEM",
            "POLL_MEMORY",
            "WRITE_GE",
            "CP_DRAW_INDIRECT_MULTI",
            "INDIRECT_OP_NORMAL",
            "INDIRECT_OP_INDEXED",
            "RB_MRT[0x3].BASE",
            "SP_PS_MRT[0x3].REG",
            "SP_PS_OUTPUT[0x3].REG",
            "RB_SRGB_CNTL",
            "RB_PS_OUTPUT_MASK",
            "MODE = RM6_BIN_RENDER_START",
            "TYPE = BLIT_EVENT_STORE",
        ):
            if expected not in decoded_l67:
                raise SystemExit(f"Missing expected Layer 6+7 token '{expected}' in cffdump output:\n{decoded_l67}")

        # 9. Phase 3 Layer 8A + #237 E2E: Rust metal-plan (Desktop formats RG16U/RG16F-UBWC4/R16F/A8/D16 +
        #    VS/FS isolated bindless 0/1 + DepthBias/Clip + DepthOnly PSO + Buffer<->UBWC4 Texture)
        #    -> C++ pm4-a740 (ASan/UBSan) -> Mesa cffdump!
        batch_l8a = td_path / "rust_layer8a.batch"
        out_l8a_rd = td_path / "rust_to_cpp_layer8a.rd"
        subprocess.run(
            [
                "cargo",
                "run",
                "--quiet",
                "--manifest-path",
                str(repo_root / "Cargo.toml"),
                "-p",
                "metal-plan",
                "--example",
                "emit_layer8a_batch",
                "--",
                str(batch_l8a),
            ],
            check=True,
        )
        subprocess.run([str(cli_bin), str(batch_l8a), "7", str(out_l8a_rd)], check=True)
        proc_l8a = subprocess.run(
            [str(GOLDEN_CFFDUMP), "--no-color", str(out_l8a_rd)],
            capture_output=True,
            text=True,
            check=True,
        )
        decoded_l8a = proc_l8a.stdout + proc_l8a.stderr
        assert "could not find" not in decoded_l8a.lower(), decoded_l8a
        for expected in (
            "0x43050a01",
            "FMT6_16_16_UINT",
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
            "LOSSLESSCOMPEN",
        ):
            if expected not in decoded_l8a:
                raise SystemExit(f"Missing expected Layer 8A token '{expected}' in cffdump output:\n{decoded_l8a}")

        for stream_name, stream_out in (
            ("sysmem_3d", decoded_3d),
            ("gmem_3d", decoded_gmem),
            ("ubwc4", decoded_ubwc),
            ("msaa4x_vp16", decoded_l5),
            ("layer6_7", decoded_l67),
            ("layer8a", decoded_l8a),
        ):
            for line in stream_out.splitlines():
                assert not ("TILE6_3" in line and "COLOR_SWAP = WXYZ" in line), (
                    f"#225.1 regression in E2E {stream_name}: {line.strip()}"
                )
                assert not ("RB_A2D_DEST_BUFFER_INFO" in line and any(
                    m in line for m in ("MSAA_TWO", "MSAA_FOUR", "MSAA_EIGHT")
                )), f"#228.1 regression (A2D MSAA dst) in E2E {stream_name}: {line.strip()}"
                assert not (
                    "RB_DEPTH_BUFFER_INFO" in line and "TILE6_LINEAR" in line and "DEPTH6_NONE" not in line
                ), f"#228.2 regression (Linear D/S) in E2E {stream_name}: {line.strip()}"

        print("PASS: End-to-end Rust(metal-plan Compute/Blit + Sysmem 3D + GMEM L2 + UBWC4 L3 + MSAA4x/16VP/Present L4+5 + Indirect/MipGen/Events/MRT4 L6+7 + DesktopFormats/Bindless01/DepthBias/DepthOnly/BufTex L8A+#237) -> C++(pm4-a740 ASan/UBSan) -> Mesa cffdump verified!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
