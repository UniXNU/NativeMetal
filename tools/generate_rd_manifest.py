#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Generate the authoritative 4-boolean Tier-2 .rd manifest for all 170 golden capture .rd dumps.

Enforces Contract 7 (strict honesty):
  - rd_decode_pass:
      True iff .rd binary is non-truncated, chip_id == 0x43050a01, and cffdump
      decoded chip_id + cmdstream cleanly with zero fatal errors.
  - shader_binding_complete:
      True iff rd_decode_pass AND could_not_find_count == 0 (no missing IB2/draw-state
      BOs that could hide shader bindings) AND every non-zero SP_*_{BASE,OBJ_START} VA
      in the decoded PM4 is backed by RD_BUFFER_CONTENTS inside the .rd (or verified
      .ir3.bin via ir3/events.jsonl). Pure blit-only submissions with 0 draws/dispatches
      and 0 missing IBs have 0 unresolved shader bindings (recorded with submission_kind="blit_only").
  - resource_binding_complete:
      True iff rd_decode_pass AND could_not_find_count == 0 AND at least one draw/dispatch/blit
      exists AND 100% of referenced non-zero resource/descriptor/target VAs (RB_MRT,
      RB_COLOR_FLAG_BUFFER, RB_DEPTH/STENCIL, RB_A2D_SRC/DEST, VFD_FETCH,
      SP_*_TEXMEMOBJ/TEXSAMP, SP_{GFX,CS}_BINDLESS_BASE) are backed by RD_BUFFER_CONTENTS
      inside the .rd.
  - pixel_replay_available:
      True iff rd_decode_pass AND shader_binding_complete AND resource_binding_complete.
      Raw .rd dumps that omit render targets or bindless descriptor pools are honestly
      marked pixel_replay_available=false (never conflated with rd_decode_pass or Tier-1
      ShengApiBoundary golden captures).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
import subprocess
import sys
from pathlib import Path

EXPECTED_CHIP_ID = 0x43050A01

RE_CNF = re.compile(r"could not find:", re.IGNORECASE)
RE_SP_SHADER = re.compile(
    r"(SP_(?:VS|HS|DS|GS|PS|FS|CS)_(?:BASE|OBJ_START)):\s*(0x[0-9a-fA-F]+)"
)
RE_RES_ADDR = re.compile(
    r"(RB_MRT\[[^\]]+\]\.BASE"
    r"|RB_COLOR_FLAG_BUFFER\[[^\]]+\]\.ADDR"
    r"|RB_DEPTH_BUFFER_BASE"
    r"|RB_STENCIL_BUFFER_BASE"
    r"|RB_A2D_(?:SRC|DEST)_BUFFER_BASE"
    r"|RB_A2D_(?:SRC|DEST)_FLAG_BUFFER_BASE"
    r"|VFD_FETCH\[[^\]]+\]\.BASE"
    r"|SP_(?:VS|HS|DS|GS|PS|FS|CS)_(?:TEXMEMOBJ|TEXSAMP)_BASE"
    r"|SP_(?:GFX|CS)_BINDLESS_BASE\[[^\]]+\]\.DESCRIPTOR[^\n]*ADDR\s*=)"
    r"\s*:?\s*(0x[0-9a-fA-F]+)"
)
RE_DRAW = re.compile(r"CP_DRAW_")
RE_EXEC_CS = re.compile(r"CP_EXEC_CS")
RE_BLIT = re.compile(r"CP_BLIT")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_rd_binary(rd_path: Path) -> dict:
    """Parse Mesa redump (.rd) TLV sections without assuming BO contents exist."""
    data = rd_path.read_bytes()
    off = 0
    bos: list[tuple[int, int, bool, int]] = []  # (va, declared_size, has_contents, content_len)
    cmdstreams: list[tuple[int, int]] = []
    chip_id: int | None = None

    while off + 8 <= len(data):
        sec_type, sec_size = struct.unpack_from("<II", data, off)
        off += 8
        if off + sec_size > len(data):
            return {
                "truncated": True,
                "chip_id": chip_id,
                "bos": bos,
                "cmdstreams": cmdstreams,
                "rd_bytes": len(data),
            }
        payload = data[off : off + sec_size]
        off += sec_size
        if sec_type == 3:  # RD_GPUADDR
            if sec_size == 12:
                lo, sz, hi = struct.unpack_from("<III", payload, 0)
                va = lo | (hi << 32)
            elif sec_size == 8:
                va, sz = struct.unpack_from("<II", payload, 0)
            elif sec_size == 16:
                va, sz = struct.unpack_from("<QQ", payload, 0)
            else:
                va, sz = 0, 0
            bos.append((va, sz, False, 0))
        elif sec_type == 12:  # RD_BUFFER_CONTENTS
            if bos:
                va, sz, _, _ = bos[-1]
                bos[-1] = (va, sz, True, sec_size)
        elif sec_type == 6:  # RD_CMDSTREAM_ADDR
            if sec_size == 12:
                lo, dwords, hi = struct.unpack_from("<III", payload, 0)
                va = lo | (hi << 32)
            elif sec_size == 8:
                va, dwords = struct.unpack_from("<II", payload, 0)
            else:
                va, dwords = 0, 0
            cmdstreams.append((va, dwords))
        elif sec_type == 14 and sec_size == 8:  # RD_CHIP_ID
            chip_id = struct.unpack_from("<Q", payload, 0)[0]

    return {
        "truncated": off != len(data),
        "chip_id": chip_id,
        "bos": bos,
        "cmdstreams": cmdstreams,
        "rd_bytes": len(data),
    }


def va_in_bos(va: int, bos: list[tuple[int, int, bool, int]]) -> bool:
    for bva, _bsz, has_contents, clen in bos:
        if has_contents and bva <= va < bva + clen:
            return True
    return False


def normalize_reg_class(raw: str) -> str:
    head = raw.split()[0].rstrip(":")
    return re.sub(r"\[[^\]]+\]", "[*]", head)


def build_manifest(capture_root: Path, run_cffdump: bool) -> dict:
    rd_dir = capture_root / "04_turnip_pm4_ir3/rd_dumps"
    dec_dir = capture_root / "04_turnip_pm4_ir3/cffdump_decoded"
    ir3_dir = capture_root / "04_turnip_pm4_ir3/ir3"
    corr_path = capture_root / "04_turnip_pm4_ir3/correlation/events.jsonl"
    ver_path = capture_root / "00_manifest/verification_report.json"
    cffdump_bin = capture_root / "tools/cffdump"

    corr_by_file: dict[str, dict] = {}
    if corr_path.is_file():
        for line in corr_path.read_text().splitlines():
            if line.strip():
                obj = json.loads(line)
                corr_by_file[obj["rd_file"]] = obj

    ir3_bins = {p.name.replace(".ir3.bin", "").lower() for p in ir3_dir.glob("*.ir3.bin")}
    ir3_by_pid_iova: dict[tuple[int | None, int], set[str]] = {}
    ir3_events_path = ir3_dir / "events.jsonl"
    if ir3_events_path.is_file():
        for line in ir3_events_path.read_text().splitlines():
            if line.strip():
                obj = json.loads(line)
                va = int(obj["iova"], 16)
                sha = obj["sha256"].lower()
                if sha in ir3_bins:
                    ir3_by_pid_iova.setdefault((obj.get("pid"), va), set()).add(sha)

    ver_failed: set[str] = set()
    if ver_path.is_file():
        ver = json.loads(ver_path.read_text())
        for item in ver.get("pm4_and_ir3", {}).get("rd_failed", []):
            if isinstance(item, dict) and "rd" in item:
                ver_failed.add(item["rd"])

    rd_files = sorted(rd_dir.glob("*.rd"))
    entries: list[dict] = []

    summary = {
        "rd_total": len(rd_files),
        "rd_decode_pass": 0,
        "rd_decode_fail": 0,
        "ib_chain_complete": 0,
        "ib_chain_incomplete_8mib_truncation": 0,
        "shader_binding_complete": 0,
        "shader_binding_complete_with_shaders": 0,
        "shader_binding_complete_blit_only": 0,
        "shader_binding_incomplete": 0,
        "resource_binding_complete": 0,
        "resource_binding_incomplete": 0,
        "pixel_replay_available": 0,
        "pixel_replay_unavailable": 0,
        "by_scenario": {},
    }

    for rd in rd_files:
        scenario = rd.name.split("__", 1)[0]
        corr = corr_by_file.get(rd.name, {})
        pid = corr.get("pid")
        parsed = parse_rd_binary(rd)
        bos = parsed["bos"]

        if run_cffdump:
            proc = subprocess.run(
                [str(cffdump_bin), "--no-color", str(rd)],
                capture_output=True,
                text=True,
                timeout=60,
            )
            cff_rc = proc.returncode
            txt = proc.stdout + ("\n--- STDERR ---\n" + proc.stderr if proc.stderr else "")
        else:
            dec_txt = dec_dir / f"{rd.stem}.txt"
            if dec_txt.is_file():
                txt = dec_txt.read_text(errors="replace")
                cff_rc = 0 if rd.name not in ver_failed else 1
            else:
                txt = ""
                cff_rc = 1

        has_chip_txt = ("0x43050a01" in txt) or ("chip_id:" in txt)
        has_cs_txt = "cmdstream[" in txt
        rd_decode_pass = (
            cff_rc == 0
            and not parsed["truncated"]
            and parsed["chip_id"] == EXPECTED_CHIP_ID
            and len(parsed["cmdstreams"]) > 0
            and has_chip_txt
            and has_cs_txt
        )

        cnf_count = len(RE_CNF.findall(txt))
        ib_chain_complete = rd_decode_pass and (cnf_count == 0)

        draw_count = len(RE_DRAW.findall(txt))
        cs_count = len(RE_EXEC_CS.findall(txt))
        blit_count = len(RE_BLIT.findall(txt))

        shader_vas = sorted(
            {int(m.group(2), 16) for m in RE_SP_SHADER.finditer(txt) if int(m.group(2), 16) != 0}
        )
        shader_in_rd = sum(1 for va in shader_vas if va_in_bos(va, bos))
        shader_in_ir3_idx = sum(1 for va in shader_vas if (pid, va) in ir3_by_pid_iova)

        if draw_count > 0 or cs_count > 0:
            submission_kind = "compute_and_draw" if (draw_count > 0 and cs_count > 0) else (
                "compute" if cs_count > 0 else "graphics"
            )
        elif blit_count > 0:
            submission_kind = "blit_only"
        else:
            submission_kind = "empty_or_truncated_ib2"

        if not ib_chain_complete:
            shader_binding_complete = False
        elif len(shader_vas) > 0:
            shader_binding_complete = all(
                va_in_bos(va, bos) or ((pid, va) in ir3_by_pid_iova) for va in shader_vas
            )
        elif submission_kind == "blit_only":
            shader_binding_complete = True
        else:
            shader_binding_complete = False

        # Resource / descriptor / render-target backing completeness inside .rd BOs
        res_refs: list[tuple[str, int]] = []
        seen_res_pairs: set[tuple[str, int]] = set()
        for m in RE_RES_ADDR.finditer(txt):
            va = int(m.group(2), 16)
            if va == 0:
                continue
            cls = normalize_reg_class(m.group(1))
            key = (cls, va)
            if key not in seen_res_pairs:
                seen_res_pairs.add(key)
                res_refs.append(key)

        res_in_rd = sum(1 for _cls, va in res_refs if va_in_bos(va, bos))
        missing_res_classes = sorted({cls for cls, va in res_refs if not va_in_bos(va, bos)})

        has_gpu_work = (draw_count + cs_count + blit_count) > 0
        resource_binding_complete = (
            ib_chain_complete
            and has_gpu_work
            and len(res_refs) > 0
            and len(missing_res_classes) == 0
        )

        # Contract 7 strict rule: raw .rd pixel replay requires all 3 upstream completeness flags
        pixel_replay_available = (
            rd_decode_pass and shader_binding_complete and resource_binding_complete
        )

        reasons: list[str] = []
        if not rd_decode_pass:
            reasons.append("rd_decode_failed")
        if cnf_count > 0:
            reasons.append(f"missing_ib2_bo_could_not_find:{cnf_count}")
        if missing_res_classes:
            reasons.append(
                "missing_resource_bos_in_rd:" + ",".join(missing_res_classes)
            )
        if not has_gpu_work:
            reasons.append("no_decoded_draw_compute_or_blit")
        if not pixel_replay_available:
            reasons.append("requires_fixture_or_tier1_harness_for_pixel_replay")

        bo_contents_bytes = sum(clen for _va, _sz, has_c, clen in bos if has_c)

        entry = {
            "rd_file": rd.name,
            "scenario": scenario,
            "pid": pid,
            "process": corr.get("process", "unknown"),
            "submit_seq": corr.get("submit_seq"),
            "fence": corr.get("fence"),
            "rd_bytes": parsed["rd_bytes"],
            "rd_sha256": sha256_file(rd),
            "chip_id": f"0x{parsed['chip_id']:08x}" if parsed["chip_id"] is not None else None,
            "rd_decode_pass": rd_decode_pass,
            "shader_binding_complete": shader_binding_complete,
            "resource_binding_complete": resource_binding_complete,
            "pixel_replay_available": pixel_replay_available,
            "ib_chain_complete": ib_chain_complete,
            "submission_kind": submission_kind,
            "ib_count": len(parsed["cmdstreams"]),
            "bo_count": len(bos),
            "bo_contents_bytes": bo_contents_bytes,
            "could_not_find_count": cnf_count,
            "draw_count": draw_count,
            "compute_dispatch_count": cs_count,
            "blit_count": blit_count,
            "shader_va_total": len(shader_vas),
            "shader_va_in_rd_bo": shader_in_rd,
            "shader_va_in_ir3_index": shader_in_ir3_idx,
            "resource_va_unique_total": len(res_refs),
            "resource_va_in_rd_bo": res_in_rd,
            "missing_resource_classes": missing_res_classes,
            "tier1_golden_pixels_in_scenario": scenario == "07_api_boundary",
            "classification_reasons": reasons,
        }
        entries.append(entry)

        # Update summary counters
        summary["rd_decode_pass" if rd_decode_pass else "rd_decode_fail"] += 1
        summary["ib_chain_complete" if ib_chain_complete else "ib_chain_incomplete_8mib_truncation"] += 1
        if shader_binding_complete:
            summary["shader_binding_complete"] += 1
            if len(shader_vas) > 0:
                summary["shader_binding_complete_with_shaders"] += 1
            else:
                summary["shader_binding_complete_blit_only"] += 1
        else:
            summary["shader_binding_incomplete"] += 1
        summary["resource_binding_complete" if resource_binding_complete else "resource_binding_incomplete"] += 1
        summary["pixel_replay_available" if pixel_replay_available else "pixel_replay_unavailable"] += 1

        sc = summary["by_scenario"].setdefault(
            scenario,
            {
                "total": 0,
                "rd_decode_pass": 0,
                "ib_chain_complete": 0,
                "shader_binding_complete": 0,
                "resource_binding_complete": 0,
                "pixel_replay_available": 0,
            },
        )
        sc["total"] += 1
        if rd_decode_pass:
            sc["rd_decode_pass"] += 1
        if ib_chain_complete:
            sc["ib_chain_complete"] += 1
        if shader_binding_complete:
            sc["shader_binding_complete"] += 1
        if resource_binding_complete:
            sc["resource_binding_complete"] += 1
        if pixel_replay_available:
            sc["pixel_replay_available"] += 1

    return {
        "schema": "nativemetal-rd-manifest/v1",
        "contract_7_policy": "Honest 4-boolean classification: rd_decode_pass != shader_binding_complete != resource_binding_complete != pixel_replay_available; missing/truncated/external BOs are never promoted to true.",
        "capture_root": str(capture_root),
        "expected_chip_id": f"0x{EXPECTED_CHIP_ID:08x}",
        "summary": summary,
        "entries": entries,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--capture-root",
        type=Path,
        default=Path("/home/rinnrei/Project/23-Temp/sheng-gpu-golden-capture"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "manifests/rd_170_manifest.json",
    )
    parser.add_argument(
        "--redecode",
        action="store_true",
        help="Re-run tools/cffdump live on every .rd instead of reading pre-decoded cffdump_decoded/*.txt",
    )
    args = parser.parse_args()

    manifest = build_manifest(args.capture_root, args.redecode)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest["summary"], indent=2))
    return 0 if manifest["summary"]["rd_total"] == 170 else 1


if __name__ == "__main__":
    raise SystemExit(main())
