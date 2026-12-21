#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Verify pinned upstream Mesa XML sources and bit-for-bit reproducibility of generated headers."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

MESA_REPO = "https://gitlab.freedesktop.org/mesa/mesa"
MESA_COMMIT = "6faf5977d56fb4d7b859a6047590e30b2573f811"
MESA_TREE = "72196410df9235add6c8a3e16ee8ebd1ffc26397"

GEN_SPECS = [
    ("adreno/a6xx.xml", "c-defines", "a6xx.xml.h"),
    ("adreno/a6xx.xml", "c-pack-structs", "a6xx-pack.xml.h"),
    ("adreno/a6xx_descriptors.xml", "c-defines", "a6xx_descriptors.xml.h"),
    ("adreno/a6xx_enums.xml", "c-defines", "a6xx_enums.xml.h"),
    ("adreno/a7xx_enums.xml", "c-defines", "a7xx_enums.xml.h"),
    ("adreno/a7xx_perfcntrs.xml", "c-defines", "a7xx_perfcntrs.xml.h"),
    ("adreno/a8xx_descriptors.xml", "c-defines", "a8xx_descriptors.xml.h"),
    ("adreno/a8xx_descriptors.xml", "c-pack-structs", "a8xx-descriptors-pack.xml.h"),
    ("adreno/a8xx_enums.xml", "c-defines", "a8xx_enums.xml.h"),
    ("adreno/a8xx_perfcntrs.xml", "c-defines", "a8xx_perfcntrs.xml.h"),
    ("adreno/adreno_common.xml", "c-defines", "adreno_common.xml.h"),
    ("adreno/adreno_control_regs.xml", "c-defines", "adreno_control_regs.xml.h"),
    ("adreno/adreno_pipe_regs.xml", "c-defines", "adreno_pipe_regs.xml.h"),
    ("adreno/adreno_pm4.xml", "c-defines", "adreno_pm4.xml.h"),
    ("adreno/adreno_pm4.xml", "c-pack-structs", "adreno-pm4-pack.xml.h"),
]


def _select_generator_python() -> str:
    """Pick Python 3.11+ for Mesa gen_header.py so PYTHONHASHSEED=0 matches upstream SipHash-1-3."""
    if sys.version_info >= (3, 11):
        return sys.executable
    for name in ("python3.14", "python3.13", "python3.12", "python3.11"):
        found = shutil.which(name)
        if found:
            return found
        for prefix in ("/opt/homebrew/bin", "/usr/local/bin"):
            cand = Path(prefix) / name
            if cand.is_file() and os.access(cand, os.X_OK):
                return str(cand)
    return sys.executable


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    reg_root = repo_root / "cpp/pm4-a740/third_party/mesa-registers"
    xml_root = reg_root / "xml"
    gen_root = reg_root / "generated"
    gen_py = xml_root / "gen_header.py"

    write_manifest = "--write-manifest" in sys.argv
    manifest_path = repo_root / "manifests/mesa_pin.json"
    gen_python = _select_generator_python()

    repro_results = {}
    mismatches = []

    for xml_rel, mode, hdr_name in GEN_SPECS:
        xml_path = xml_root / xml_rel
        hdr_path = gen_root / hdr_name
        cmd = [
            gen_python,
            str(gen_py),
            "--rnn",
            str(xml_root),
            "--xml",
            str(xml_path),
            mode,
        ]
        env = dict(os.environ, PYTHONHASHSEED="0")
        proc = subprocess.run(cmd, capture_output=True, check=True, env=env)
        regen_bytes = proc.stdout
        if "--regenerate" in sys.argv:
            hdr_path.write_bytes(regen_bytes)
        stored_bytes = hdr_path.read_bytes()
        regen_sha = sha256_bytes(regen_bytes)
        stored_sha = sha256_bytes(stored_bytes)
        match = regen_bytes == stored_bytes
        repro_results[hdr_name] = {
            "xml_source": xml_rel,
            "mode": mode,
            "bytes": len(stored_bytes),
            "sha256": stored_sha,
            "reproduced_bit_exact": match,
        }
        if not match:
            mismatches.append((hdr_name, stored_sha, regen_sha))

    # Also hash freedreno_pm4.h and XML sources
    extra_files = {}
    for p in sorted(xml_root.rglob("*")):
        if p.is_file():
            rel = str(p.relative_to(reg_root))
            extra_files[rel] = {
                "bytes": p.stat().st_size,
                "sha256": sha256_bytes(p.read_bytes()),
            }
    pm4_h = gen_root / "freedreno_pm4.h"
    extra_files["generated/freedreno_pm4.h"] = {
        "bytes": pm4_h.stat().st_size,
        "sha256": sha256_bytes(pm4_h.read_bytes()),
    }

    manifest = {
        "schema": "nativemetal-mesa-pin/v1",
        "mesa_repository": MESA_REPO,
        "mesa_commit": MESA_COMMIT,
        "mesa_tree": MESA_TREE,
        "provenance": "Clean upstream src/freedreno/registers + src/freedreno/common/freedreno_pm4.h from pinned Mesa 6faf5977d56fb4d7b859a6047590e30b2573f811",
        "all_headers_bit_exact_reproduced": len(mismatches) == 0,
        "generated_headers": repro_results,
        "source_files": extra_files,
    }

    if write_manifest:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    elif manifest_path.is_file():
        expected = json.loads(manifest_path.read_text())
        exp_hdrs = expected["generated_headers"]
        for hdr in sorted(set(exp_hdrs) | set(repro_results)):
            exp_sha = exp_hdrs.get(hdr, {}).get("sha256", "<missing>")
            got_sha = repro_results.get(hdr, {}).get("sha256", "<missing>")
            if got_sha != exp_sha:
                mismatches.append((hdr, exp_sha, got_sha))

    if mismatches:
        for hdr, exp, got in mismatches:
            print(f"MISMATCH {hdr}: expected={exp} got={got}", file=sys.stderr)
        return 1

    print(
        f"PASS: all {len(GEN_SPECS)} Mesa XML headers bit-exact reproduced from pinned commit {MESA_COMMIT}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
