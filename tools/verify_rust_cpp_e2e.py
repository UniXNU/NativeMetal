#!/usr/bin/env python3
"""End-to-end cross-language integration check:
Rust (metal-plan) -> binary CommandBatch -> C++ (pm4-a740 under ASan/UBSan) -> Mesa cffdump."""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

GOLDEN_CFFDUMP = Path("/home/rinnrei/Project/23-Temp/sheng-gpu-golden-capture/tools/cffdump")


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    pm4_dir = repo_root / "cpp/pm4-a740"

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

        print("PASS: End-to-end Rust(metal-plan) -> C++(pm4-a740 ASan/UBSan) -> Mesa cffdump verified!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
