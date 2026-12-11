#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Validate the 4 frozen JSON schemas, verify zero-padding math, and run C++ (ASan/UBSan) + Rust layout tests."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

PRIMITIVE_LAYOUT = {
    "u8": (1, 1),
    "i8": (1, 1),
    "u16": (2, 2),
    "i16": (2, 2),
    "u32": (4, 4),
    "i32": (4, 4),
    "f32": (4, 4),
    "u64": (8, 8),
    "i64": (8, 8),
    "f64": (8, 8),
}


def resolve_type_layout(ftype: str, known_structs: dict[str, tuple[int, int]]) -> tuple[int, int]:
    if ftype in PRIMITIVE_LAYOUT:
        return PRIMITIVE_LAYOUT[ftype]
    if ftype in known_structs:
        return known_structs[ftype]
    if ftype.startswith("[") and ftype.endswith("]") and ";" in ftype:
        inner, cnt_str = ftype[1:-1].rsplit(";", 1)
        elem_size, elem_align = resolve_type_layout(inner.strip(), known_structs)
        cnt = int(cnt_str.strip())
        return (elem_size * cnt, elem_align)
    raise SystemExit(f"Unknown field type {ftype}")

SCHEMA_FILES = [
    "resource_contract.schema",
    "fence_contract.schema",
    "command_batch.schema",
    "rpc_protocol.schema",
]


def verify_json_schemas(schema_dir: Path) -> None:
    known_structs: dict[str, tuple[int, int]] = {}
    for fname in SCHEMA_FILES:
        path = schema_dir / fname
        if not path.is_file():
            raise SystemExit(f"Missing schema file: {path}")
        doc = json.loads(path.read_text())
        assert doc["schema"] == "nativemetal-contract/v1", f"Bad schema header in {fname}"
        assert doc["endianness"] == "little", f"Bad endianness in {fname}"
        for sname, sdef in doc.get("structs", {}).items():
            cur_off = 0
            max_align = 1
            for field in sdef["fields"]:
                ftype = field["type"]
                fsize, falign = resolve_type_layout(ftype, known_structs)
                assert field["offset"] == cur_off, (
                    f"{sname}.{field['name']}: expected offset {cur_off} (zero padding), got {field['offset']}"
                )
                assert cur_off % falign == 0, (
                    f"{sname}.{field['name']}: offset {cur_off} misaligned for align {falign}"
                )
                cur_off += fsize
                max_align = max(max_align, falign)
            assert sdef["align"] == max_align, (
                f"{sname}: declared align {sdef['align']} != natural align {max_align}"
            )
            assert sdef["size"] == cur_off, (
                f"{sname}: declared size {sdef['size']} != packed size {cur_off} (implicit tail padding!)"
            )
            assert sdef["size"] % sdef["align"] == 0, (
                f"{sname}: size {sdef['size']} not multiple of align {sdef['align']}"
            )
            known_structs[sname] = (sdef["size"], sdef["align"])
    print(f"PASS: {len(SCHEMA_FILES)} schemas validated ({len(known_structs)} structs, 0 implicit padding)")


def run_cpp_asan_test(repo_root: Path) -> None:
    with tempfile.TemporaryDirectory() as td:
        bin_path = Path(td) / "schema_layout_test"
        cmd = [
            "g++",
            "-std=c++20",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fsanitize=address,undefined",
            "-fno-omit-frame-pointer",
            f"-I{repo_root / 'schema/include'}",
            str(repo_root / "schema/tests/schema_layout_test.cpp"),
            "-o",
            str(bin_path),
        ]
        subprocess.run(cmd, check=True)
        subprocess.run([str(bin_path)], check=True)

        # Also verify pure C11 header cleanliness
        c_test = Path(td) / "c11_header_check.c"
        c_test.write_text(
            '#include "native_metal/rpc_protocol.h"\nint main(void) { return 0; }\n'
        )
        subprocess.run(
            [
                "gcc",
                "-std=c11",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{repo_root / 'schema/include'}",
                str(c_test),
                "-o",
                str(Path(td) / "c11_header_check"),
            ],
            check=True,
        )
        subprocess.run([str(Path(td) / "c11_header_check")], check=True)


def run_rust_test(repo_root: Path) -> None:
    subprocess.run(
        [
            "cargo",
            "test",
            "--manifest-path",
            str(repo_root / "Cargo.toml"),
            "-p",
            "native-metal-schema",
        ],
        check=True,
    )


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    verify_json_schemas(repo_root / "schema")
    run_cpp_asan_test(repo_root)
    run_rust_test(repo_root)
    print("PASS: All cross-language schema contract checks green")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
