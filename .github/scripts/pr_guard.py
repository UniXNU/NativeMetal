#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""PR guard for NativeMetal: file-count gate, line-count warnings, SPDX & hygiene checks, and impact summary."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

MAX_FILES_HARD = 40
WARN_LINES = 5000
WARN_SINGLE_FILE_ADD = 1000
ALLOW_LARGE_LABEL = "allow-large-pr"

EXCLUDED_COUNT_PREFIXES = ("cpp/pm4-a740/third_party/",)
EXCLUDED_COUNT_FILES = {"Cargo.lock"}

MACOS_CHECK_PREFIXES = (
    "objc/",
    "rust/native-metal-v2-ffi/",
    "cpp/pm4-a740/",
    "schema/",
)
MACOS_CHECK_FILES = {"tools/run_objc_tests.py"}

SOURCE_EXTS = {".c", ".h", ".cc", ".cpp", ".hpp", ".m", ".mm", ".rs", ".py", ".sh"}
SPDX_TOKEN = "SPDX-License-Identifier: BSD-2-Clause-Patent"

# Build regexes cleanly so this script does not trip its own checks if scanned.
HYGIENE_PATTERNS = [
    ("local Linux home path", re.compile(r"/home/[A-Za-z0-9._-]+/")),
    ("local macOS home path", re.compile(r"/Users/[A-Za-z0-9._-]+/")),
    ("local SSH endpoint", re.compile(r"127\.0\.0\.1:2226")),
    ("SSH private key path", re.compile(r"\.ssh/")),
]

HIGH_IMPACT_RULES = [
    (
        "ABI / Schema",
        lambda p: p.startswith("schema/") or p == "rust/backend-xnu-adreno/src/abi.rs",
        "Verify cross-language schema layout and kernel ABI compatibility.",
    ),
    (
        "Mesa Pin",
        lambda p: p == "manifests/mesa_pin.json" or p.startswith("cpp/pm4-a740/third_party/"),
        "Confirm pinned Mesa commit/XML headers stay bit-exact across chips.",
    ),
    (
        "Shared A740/A750 Path",
        lambda p: p in {
            "objc/NativeAdrenoMetalV2/NativeAdrenoMetalV2.mm",
            "cpp/pm4-a740/src/emitter.cpp",
            "cpp/pm4-a740/src/sysmem_3d.cpp",
            "cpp/pm4-a740/src/gmem_a740.cpp",
            "cpp/pm4-a740/src/ib_writer.cpp",
            "rust/backend-xnu-adreno/src/transport.rs",
        },
        "Please state A740/A750 verification status in the PR description.",
    ),
]


def is_excluded_generated(path: str) -> bool:
    return path in EXCLUDED_COUNT_FILES or path.startswith(EXCLUDED_COUNT_PREFIXES)


def needs_macos_check(paths: set[str] | list[str]) -> bool:
    return any(p in MACOS_CHECK_FILES or p.startswith(MACOS_CHECK_PREFIXES) for p in paths)


def write_output(key: str, value: str) -> None:
    out_path = os.environ.get("GITHUB_OUTPUT")
    if out_path:
        with open(out_path, "a", encoding="utf-8") as fh:
            fh.write(f"{key}={value}\n")


def classify_file(path: str) -> str:
    if is_excluded_generated(path):
        return "generated"
    if path.startswith(".github/") or path.endswith(".md"):
        return "docs_ci"
    name = Path(path).name
    if (
        "/tests/" in f"/{path}"
        or name.endswith(("_test.cpp", "_test.cc", "_test.c", "_test.mm", "_test.rs"))
        or name.startswith("test_")
    ):
        return "tests"
    return "prod"


def git_bytes(*args: str) -> bytes:
    return subprocess.check_output(["git", *args])


def load_event_context() -> tuple[str | None, str | None, set[str]]:
    event_path = os.environ.get("GITHUB_EVENT_PATH")
    if not event_path or not Path(event_path).is_file():
        return None, None, set()
    data = json.loads(Path(event_path).read_text(encoding="utf-8"))
    pr = data.get("pull_request")
    if not pr:
        return None, None, set()
    base = pr.get("base", {}).get("sha")
    head = pr.get("head", {}).get("sha")
    labels = {item.get("name", "") for item in pr.get("labels", []) if item.get("name")}
    return base, head, labels


def parse_name_status(base: str, head: str) -> dict[str, str]:
    raw = git_bytes("diff", "--name-status", "--no-renames", "-z", f"{base}...{head}")
    tokens = raw.decode("utf-8", errors="replace").split("\0")
    out: dict[str, str] = {}
    i = 0
    while i + 1 < len(tokens):
        status = tokens[i]
        path = tokens[i + 1]
        if status and path:
            out[path] = status[0]
        i += 2
    return out


def parse_numstat(base: str, head: str) -> dict[str, tuple[int, int, bool]]:
    raw = git_bytes("diff", "--numstat", "--no-renames", "-z", f"{base}...{head}")
    out: dict[str, tuple[int, int, bool]] = {}
    for entry in raw.decode("utf-8", errors="replace").split("\0"):
        if not entry:
            continue
        parts = entry.split("\t", 2)
        if len(parts) != 3:
            continue
        add_s, del_s, path = parts
        if add_s == "-" or del_s == "-":
            out[path] = (0, 0, True)
        else:
            out[path] = (int(add_s), int(del_s), False)
    return out


def check_spdx_new_files(head: str, statuses: dict[str, str]) -> list[str]:
    missing: list[str] = []
    for path, status in sorted(statuses.items()):
        if status != "A":
            continue
        if is_excluded_generated(path):
            continue
        if Path(path).suffix.lower() not in SOURCE_EXTS:
            continue
        blob = git_bytes("show", f"{head}:{path}").decode("utf-8", errors="replace")
        head_lines = "\n".join(blob.splitlines()[:10])
        if SPDX_TOKEN not in head_lines:
            missing.append(path)
    return missing


def check_added_hygiene(base: str, head: str) -> list[tuple[str, str, str]]:
    diff = git_bytes("diff", "-U0", "--no-color", "--no-renames", f"{base}...{head}").decode(
        "utf-8", errors="replace"
    )
    findings: list[tuple[str, str, str]] = []
    cur_file = ""
    for line in diff.splitlines():
        if line.startswith("+++ b/"):
            cur_file = line[6:]
            continue
        if line.startswith("+++ "):
            cur_file = ""
            continue
        if not line.startswith("+") or not cur_file:
            continue
        if is_excluded_generated(cur_file) or cur_file == ".github/scripts/pr_guard.py":
            continue
        content = line[1:]
        for label, pattern in HYGIENE_PATTERNS:
            if pattern.search(content):
                findings.append((cur_file, label, content.strip()[:120]))
                break
    return findings


def emit_annotation(level: str, message: str) -> None:
    if os.environ.get("GITHUB_ACTIONS") == "true":
        print(f"::{level}::{message}")
    else:
        print(f"{level.upper()}: {message}")


def write_summary(markdown: str) -> None:
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as fh:
            fh.write(markdown + "\n")
    print(markdown)


def main() -> int:
    ap = argparse.ArgumentParser(description="Run NativeMetal PR guard checks.")
    ap.add_argument("--base", default=None, help="Base git ref/SHA")
    ap.add_argument("--head", default=None, help="Head git ref/SHA")
    ap.add_argument("--labels", default="", help="Comma-separated PR labels for local testing")
    args = ap.parse_args()

    ev_base, ev_head, ev_labels = load_event_context()
    base = args.base or ev_base
    head = args.head or ev_head
    labels = set(ev_labels)
    if args.labels:
        labels.update(x.strip() for x in args.labels.split(",") if x.strip())

    if not base or not head:
        event_name = os.environ.get("GITHUB_EVENT_NAME", "")
        run_macos = event_name == "workflow_dispatch"
        write_output("run_macos", "true" if run_macos else "false")
        print(
            f"pr-guard: no pull request base/head context (event={event_name or 'local'}); "
            f"skipping PR diff checks (run_macos={str(run_macos).lower()})."
        )
        return 0

    statuses = parse_name_status(base, head)
    numstat = parse_numstat(base, head)
    run_macos = needs_macos_check(statuses.keys())
    write_output("run_macos", "true" if run_macos else "false")

    counts = {k: 0 for k in ("prod", "tests", "generated", "docs_ci")}
    lines_add = {k: 0 for k in counts}
    lines_del = {k: 0 for k in counts}
    counted_files = 0
    large_single_files: list[tuple[str, int]] = []

    for path in sorted(statuses):
        cat = classify_file(path)
        add_n, del_n, _is_bin = numstat.get(path, (0, 0, False))
        counts[cat] += 1
        lines_add[cat] += add_n
        lines_del[cat] += del_n
        if not is_excluded_generated(path):
            counted_files += 1
        if cat == "prod" and (add_n - del_n) > WARN_SINGLE_FILE_ADD:
            large_single_files.append((path, add_n - del_n))

    handwritten_lines = lines_add["prod"] + lines_del["prod"] + lines_add["tests"] + lines_del["tests"]
    has_allow_large = ALLOW_LARGE_LABEL in labels

    spdx_missing = check_spdx_new_files(head, statuses)
    hygiene_hits = check_added_hygiene(base, head)

    impact_hits = []
    for title, pred, note in HIGH_IMPACT_RULES:
        matched = [p for p in sorted(statuses) if pred(p)]
        if matched:
            impact_hits.append((title, len(matched), note, matched[:5]))

    errors: list[str] = []
    warnings: list[str] = []

    if counted_files > MAX_FILES_HARD:
        if has_allow_large:
            warnings.append(
                f"Changed file count ({counted_files}, excluding third_party/ and Cargo.lock) exceeds "
                f"{MAX_FILES_HARD}, waived by label `{ALLOW_LARGE_LABEL}`."
            )
        else:
            errors.append(
                f"PR changes {counted_files} non-generated files (limit: {MAX_FILES_HARD}). "
                f"Split into smaller PRs, or have a maintainer add label `{ALLOW_LARGE_LABEL}`."
            )

    if handwritten_lines > WARN_LINES:
        warnings.append(
            f"Handwritten diff is {handwritten_lines} lines (>{WARN_LINES} warning threshold). "
            "Not blocked by line count, but please ensure focused review and test evidence."
        )

    for path, net in sorted(large_single_files, key=lambda x: -x[1]):
        warnings.append(
            f"Large single-file growth: `{path}` (+{net} net lines, >{WARN_SINGLE_FILE_ADD} warning threshold). "
            "Consider extracting cohesive helpers into a separate file."
        )

    if spdx_missing:
        errors.append(
            f"{len(spdx_missing)} newly added first-party file(s) missing `{SPDX_TOKEN}`: "
            + ", ".join(spdx_missing[:10])
            + (" ..." if len(spdx_missing) > 10 else "")
        )

    if hygiene_hits:
        errors.append(
            f"{len(hygiene_hits)} added line(s) contain disallowed local/private paths: "
            + "; ".join(f"{f} ({lbl})" for f, lbl, _ in hygiene_hits[:5])
        )

    md_lines = [
        "## NativeMetal PR Guard Summary",
        "",
        "| Category | Files | Additions | Deletions |",
        "| --- | ---: | ---: | ---: |",
        f"| Production code | {counts['prod']} | +{lines_add['prod']} | -{lines_del['prod']} |",
        f"| Tests | {counts['tests']} | +{lines_add['tests']} | -{lines_del['tests']} |",
        f"| Docs / CI | {counts['docs_ci']} | +{lines_add['docs_ci']} | -{lines_del['docs_ci']} |",
        f"| Generated / third_party / lock (excluded from file limit) | {counts['generated']} | +{lines_add['generated']} | -{lines_del['generated']} |",
        f"| **Counted toward limit** | **{counted_files} / {MAX_FILES_HARD}** | - | - |",
        "",
        f"- **macOS ObjC++ check (`native-metal-macos`)**: {'triggered (matching paths modified)' if run_macos else 'skipped (no changes under `objc/`, `rust/native-metal-v2-ffi/`, `cpp/pm4-a740/`, `schema/`, or `tools/run_objc_tests.py`)'}",
        "",
    ]

    if impact_hits:
        md_lines.append("### Impact Areas")
        for title, n, note, sample in impact_hits:
            sample_str = ", ".join(f"`{s}`" for s in sample)
            more = f" (+{n - len(sample)} more)" if n > len(sample) else ""
            md_lines.append(f"- **{title}** ({n} file(s)): {sample_str}{more} - {note}")
        md_lines.append("")

    if warnings:
        md_lines.append("### Warnings (non-blocking)")
        for w in warnings:
            md_lines.append(f"- {w}")
            emit_annotation("warning", w)
        md_lines.append("")

    if errors:
        md_lines.append("### Failures (blocking)")
        for e in errors:
            md_lines.append(f"- {e}")
            emit_annotation("error", e)
        md_lines.append("")
    else:
        md_lines.append("All blocking PR guard checks passed.")

    write_summary("\n".join(md_lines))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
