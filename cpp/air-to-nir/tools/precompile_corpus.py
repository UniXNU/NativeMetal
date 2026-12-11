#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Phase 4 Offline Corpus Precompiler & Atomic Pipeline Cache Builder for NativeMetal (A740).

Sweeps all unique macOS 27.3 26C5035r .metallib blobs in a golden-capture manifest.json,
compiles every entry point via the Zero-m2v AIR -> Mesa NIR -> A740 IR3 compiler,
atomically populates a sharded `<cache_dir>/<h01>/<h23>/<sha256>.nmir3` binary cache,
and emits strict Contract-7 JSON accounting (`precompile_summary.json`).
"""
import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import tempfile
import time

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
AIR_DIR = os.path.join(REPO_ROOT, "cpp", "air-to-nir")
DEFAULT_MANIFEST = "/home/rinnrei/Project/23-Temp/Archive/sheng-gpu-golden-capture/02_shaders/static_metallibs/manifest.json"


def find_mesa_host(mesa_src, mesa_build):
    if mesa_src and mesa_build and os.path.isfile(os.path.join(mesa_build, "src/compiler/nir/libnir.a")):
        return mesa_src, mesa_build
    cands = [
        (os.path.abspath(os.path.join(REPO_ROOT, "..", "UniXNU", ".cache", "mesa-work")),
         os.path.abspath(os.path.join(REPO_ROOT, "..", "UniXNU", "build", "mesa-tu"))),
        ("/tmp/mesa-host-85fda3b36405/src", "/tmp/mesa-host-85fda3b36405/build"),
    ]
    for cand_src, cand_bld in cands:
        if os.path.isfile(os.path.join(cand_bld, "src/compiler/nir/libnir.a")):
            return cand_src, cand_bld
    return None, None


def build_worker(mesa_src, mesa_bld, out_bin):
    is_darwin = sys.platform == "darwin"
    cxx = "clang++" if is_darwin else "g++"
    mesa_libs = [
        os.path.join(mesa_bld, "src/freedreno/ir3/libfreedreno_ir3.a"),
        os.path.join(mesa_bld, "src/freedreno/isa/libir3encode.a"),
        os.path.join(mesa_bld, "src/freedreno/isa/libir3decode.a"),
        os.path.join(mesa_bld, "src/freedreno/common/libfreedreno_common.a"),
        os.path.join(mesa_bld, "src/compiler/nir/libnir.a"),
        os.path.join(mesa_bld, "src/compiler/isaspec/libisaspec.a"),
        os.path.join(mesa_bld, "src/compiler/libcompiler.a"),
        os.path.join(mesa_bld, "src/util/libmesa_util.a"),
        os.path.join(mesa_bld, "src/c11/impl/libmesa_util_c11.a"),
        os.path.join(mesa_bld, "src/util/libmesa_util_simd.a"),
        os.path.join(mesa_bld, "src/util/blake3/libblake3.a"),
    ]
    link_tail = []
    if is_darwin:
        link_tail.extend(mesa_libs)
        link_tail.extend(["-lpthread", "-lm", "-lz"])
        for zdir in ("/opt/homebrew/lib", "/usr/local/lib"):
            if os.path.exists(os.path.join(zdir, "libzstd.dylib")) or os.path.exists(os.path.join(zdir, "libzstd.a")):
                link_tail.extend([f"-L{zdir}", "-lzstd"])
                break
    else:
        link_tail.append("-Wl,--start-group")
        link_tail.extend(mesa_libs)
        link_tail.append("-Wl,--end-group")
        link_tail.extend(["-lpthread", "-lm", "-ldl", "-lz"])
    cmd = [
        cxx, "-std=c++20", "-O2", "-DNDEBUG", "-Wall", "-Wextra", "-Werror",
        "-DHAVE_FUNC_ATTRIBUTE_PACKED=1", "-DNM_AIR_HAS_MESA=1",
        "-DUTIL_ARCH_LITTLE_ENDIAN=1", "-DUTIL_ARCH_BIG_ENDIAN=0",
        "-DHAVE_PTHREAD=1", "-DHAVE_TIMESPEC_GET=1", "-DHAVE_STRUCT_TIMESPEC=1",
        "-I", os.path.join(AIR_DIR, "include"),
        "-I", os.path.join(AIR_DIR, "src"),
        "-isystem", os.path.join(mesa_src, "include"),
        "-isystem", os.path.join(mesa_src, "src"),
        "-isystem", os.path.join(mesa_src, "src/compiler"),
        "-isystem", os.path.join(mesa_src, "src/compiler/nir"),
        "-isystem", os.path.join(mesa_src, "src/freedreno"),
        "-isystem", os.path.join(mesa_src, "src/freedreno/common"),
        "-isystem", os.path.join(mesa_src, "src/freedreno/ir3"),
        "-isystem", os.path.join(mesa_bld, "src"),
        "-isystem", os.path.join(mesa_bld, "src/compiler"),
        "-isystem", os.path.join(mesa_bld, "src/compiler/nir"),
        "-isystem", os.path.join(mesa_bld, "src/freedreno/ir3"),
        "-isystem", os.path.join(mesa_bld, "src/freedreno/isa"),
        os.path.join(AIR_DIR, "src", "mtlb_parser.cpp"),
        os.path.join(AIR_DIR, "src", "bitcode_reader.cpp"),
        os.path.join(AIR_DIR, "src", "air_metadata.cpp"),
        os.path.join(AIR_DIR, "src", "air_to_nir.cpp"),
        os.path.join(AIR_DIR, "src", "ir3_pipeline.cpp"),
        os.path.join(AIR_DIR, "src", "air_to_nir_cabi.cpp"),
        os.path.join(AIR_DIR, "src", "air_cache.cpp"),
        os.path.join(AIR_DIR, "tools", "nm_air_precompile.cpp"),
        *link_tail,
        "-o", out_bin,
    ]
    subprocess.check_call(cmd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST)
    ap.add_argument("--cache-dir", default="", help="Output atomic binary cache directory (optional)")
    ap.add_argument("--report-json", default="", help="Write JSON summary report to this path")
    ap.add_argument("--mesa-src", default=os.environ.get("NM_MESA_SRC", ""))
    ap.add_argument("--mesa-build", default=os.environ.get("NM_MESA_BUILD", ""))
    ap.add_argument("--filter", default="", help="Optional substring filter on metallib path")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 8)
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--fs-desc-set-1", action="store_true")
    ap.add_argument("--chip", default="a740", help="Target GPU chip id (default: a740)")
    ap.add_argument("--fc-manifest", action="append", default=[], help="Runtime function-constant manifest JSON (repeatable)")
    args = ap.parse_args()

    mesa_src, mesa_bld = find_mesa_host(args.mesa_src, args.mesa_build)
    if not mesa_src:
        print("ERROR: Mesa host build not found (pass --mesa-src/--mesa-build)", file=sys.stderr)
        return 2

    m = json.load(open(args.manifest))
    base = os.path.dirname(args.manifest)
    unique_blobs = {}
    for e in m["entries"]:
        if args.filter and args.filter not in e["path"]:
            continue
        sha = e["sha256"]
        if sha not in unique_blobs:
            unique_blobs[sha] = {
                "sha256": sha,
                "path": e["path"],
                "cas_path": os.path.join(base, e["cas_relpath"]),
                "bytes": e.get("bytes", 0),
            }

    if args.cache_dir:
        os.makedirs(args.cache_dir, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="nm_air_precomp_") as tmp:
        worker_bin = os.path.join(tmp, "nm_air_precompile")
        build_worker(mesa_src, mesa_bld, worker_bin)

        t0 = time.time()

        def run_one(item):
            cmd = [worker_bin, item["cas_path"]]
            if args.cache_dir:
                cmd += ["--cache-dir", args.cache_dir]
            if args.fs_desc_set_1:
                cmd += ["--fs-desc-set-1"]
            if args.chip:
                cmd += ["--chip", args.chip]
            for fc in args.fc_manifest:
                cmd += ["--fc-manifest", fc]
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=args.timeout)
                if r.returncode != 0:
                    return (item, {"crash_rc": r.returncode, "stderr": r.stderr[:300]})
                lines = [ln for ln in r.stdout.strip().splitlines() if ln.strip().startswith("{")]
                if not lines:
                    return (item, {"exception": f"no json output: {r.stdout[:200]}"})
                return (item, json.loads(lines[-1]))
            except subprocess.TimeoutExpired:
                return (item, {"timeout": True})
            except Exception as ex:
                return (item, {"exception": str(ex)})

        results = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as ex:
            for res in ex.map(run_one, unique_blobs.values()):
                results.append(res)

        elapsed = time.time() - t0

    valid_blobs = non_mtlb = 0
    crashes, timeouts, exceptions = [], [], []
    tot_entries = tot_pass = tot_pass_fc0 = tot_pass_synth = tot_fail = tot_vis = tot_nobc = 0
    tot_hits = tot_stores = tot_ir3 = tot_fp16 = tot_sg = tot_ismp = 0
    status_hist, err_hist = {}, {}
    per_blob = []

    for item, r in results:
        if "crash_rc" in r:
            crashes.append({"path": item["path"], "rc": r["crash_rc"], "stderr": r.get("stderr", "")})
            continue
        if "timeout" in r:
            timeouts.append(item["path"])
            continue
        if "exception" in r:
            exceptions.append({"path": item["path"], "error": r["exception"]})
            continue
        if "list_status" in r:
            non_mtlb += 1
            continue
        valid_blobs += 1
        tot_entries += r["entries"]
        tot_pass += r["pass"]
        tot_pass_fc0 += r.get("pass_fc0", r["pass"])
        tot_pass_synth += r.get("pass_synthetic_fc", 0)
        tot_fail += r["fail"]
        tot_vis += r["skipped_vis"]
        tot_nobc += r["skipped_nobc"]
        tot_hits += r.get("cache_hits", 0)
        tot_stores += r.get("cache_stores", 0)
        tot_ir3 += r["ir3_bytes"]
        tot_fp16 += r["fp16"]
        tot_sg += r["sg"]
        tot_ismp += r["ismp"]
        for k, v in r["statuses"].items():
            status_hist[k] = status_hist.get(k, 0) + v
        for k, v in r["errs"].items():
            err_hist[k] = err_hist.get(k, 0) + v
        per_blob.append({
            "path": item["path"],
            "entries": r["entries"],
            "pass": r["pass"],
            "pass_fc0": r.get("pass_fc0", r["pass"]),
            "pass_synthetic_fc": r.get("pass_synthetic_fc", 0),
            "fail": r["fail"],
            "ir3_bytes": r["ir3_bytes"],
        })

    report = {
        "elapsed_sec": round(elapsed, 2),
        "unique_blobs": len(results),
        "valid_mtlb_blobs": valid_blobs,
        "non_mtlb_blobs": non_mtlb,
        "crashes": crashes,
        "timeouts": timeouts,
        "exceptions": exceptions,
        "entries": tot_entries,
        "pass": tot_pass,
        "pass_fc0": tot_pass_fc0,
        "pass_synthetic_fc": tot_pass_synth,
        "fail": tot_fail,
        "pass_rate_pct": round(100.0 * tot_pass / max(1, tot_entries), 2),
        "skipped_visible": tot_vis,
        "skipped_no_bitcode": tot_nobc,
        "cache_hits": tot_hits,
        "cache_stores": tot_stores,
        "ir3_bytes": tot_ir3,
        "fp16_shaders": tot_fp16,
        "subgroup_shaders": tot_sg,
        "inline_sampler_shaders": tot_ismp,
        "statuses": status_hist,
        "top_errors": sorted(err_hist.items(), key=lambda x: -x[1])[:50],
        "per_blob": sorted(per_blob, key=lambda x: -x["entries"])[:40],
    }

    if args.report_json:
        tmp_rep = args.report_json + ".tmp"
        with open(tmp_rep, "w") as f:
            json.dump(report, f, indent=2)
        os.replace(tmp_rep, args.report_json)

    print(f"\n=== NativeMetal Phase 4 Offline Precompile ({elapsed:.1f}s) ===")
    print(f"Blobs: {len(results)} unique ({valid_blobs} valid MTLB, {non_mtlb} non-MTLB) | "
          f"Crashes={len(crashes)} Timeouts={len(timeouts)} Exceptions={len(exceptions)}")
    print(f"Shaders: {tot_entries} entries (visible={tot_vis}, no_bc={tot_nobc}) | "
          f"PASS={tot_pass} ({report['pass_rate_pct']}%, fc0={tot_pass_fc0} synthetic_fc={tot_pass_synth}) | FAIL={tot_fail}")
    print(f"IR3={tot_ir3/1024/1024:.2f} MiB | Cache: hits={tot_hits} stores={tot_stores} | "
          f"FP16={tot_fp16} Subgroups={tot_sg} InlineSamplers={tot_ismp}")
    print(f"Status histogram: {status_hist}")
    if crashes:
        print("CRASHES:", crashes[:10])
    if timeouts:
        print("TIMEOUTS:", timeouts[:10])
    print("Top 20 Contract-7 rejections / errors:")
    for k, v in report["top_errors"][:20]:
        print(f"  {v:5d}x  {k}")

    return 1 if (crashes or exceptions) else 0


if __name__ == "__main__":
    sys.exit(main())
