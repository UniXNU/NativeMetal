#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Build and run the NativeAdrenoMetalV2 ObjC++ host runtime tests on macOS.

The test binary links:
  * `native-metal-v2-ffi` built with `--features host-mock` (Rust `MockXnuTransport`, NOP-IB submits),
  * the pm4-a740 sources,
  * NativeAdrenoMetalV2.mm compiled with `-DNM_V2_HOST_TEST=1 -DNM_V2_NO_AIR_COMPILER=1`,
  * objc/NativeAdrenoMetalV2/tests/nmv2_objc_runtime_test.mm,
against the host SDK's Metal.framework, so no Adreno hardware or kernel extension is needed.

With --mesa-src/--mesa-build (or NM_MESA_SRC/NM_MESA_BUILD, as for cpp/air-to-nir/tools/run_air_tests.py)
pointing at a host build of the pinned Mesa, cpp/air-to-nir is linked in instead and NM_V2_NO_AIR_COMPILER is not
defined, so the tests guarded by `#if !defined(NM_V2_NO_AIR_COMPILER)` (metallib loading, MTLCompiler requests)
run too. Those need the host's MTLCompiler service, so run them outside a sandbox that blocks it.

Environment:
  CARGO              cargo executable (default: `cargo` on PATH)
  CARGO_TARGET_DIR   reuse a cargo target dir (default: a temporary one)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import os
import subprocess
import sys
import tempfile
from pathlib import Path

PM4_SOURCES = (
    "src/ib_writer.cpp",
    "src/emitter.cpp",
    "src/sysmem_3d.cpp",
    "src/gmem_a740.cpp",
    "src/ubwc_a740.cpp",
    "src/descriptors_a740.cpp",
)

AIR_SOURCES = (
    "mtlb_parser.cpp",
    "bitcode_reader.cpp",
    "air_metadata.cpp",
    "air_to_nir.cpp",
    "ir3_pipeline.cpp",
    "air_to_nir_cabi.cpp",
    "air_cache.cpp",
)

MESA_LIBS = (
    "src/freedreno/ir3/libfreedreno_ir3.a",
    "src/freedreno/isa/libir3encode.a",
    "src/freedreno/isa/libir3decode.a",
    "src/freedreno/common/libfreedreno_common.a",
    "src/compiler/nir/libnir.a",
    "src/compiler/isaspec/libisaspec.a",
    "src/compiler/libcompiler.a",
    "src/util/libmesa_util.a",
    "src/c11/impl/libmesa_util_c11.a",
    "src/util/libmesa_util_simd.a",
    "src/util/blake3/libblake3.a",
)


def run(cmd: list[str], **kwargs) -> None:
    subprocess.run(cmd, check=True, **kwargs)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesa-src", default=os.environ.get("NM_MESA_SRC", ""))
    ap.add_argument("--mesa-build", default=os.environ.get("NM_MESA_BUILD", ""))
    args = ap.parse_args()
    with_air = bool(args.mesa_src or args.mesa_build)
    if with_air and (not args.mesa_src or not os.path.isfile(os.path.join(args.mesa_build, "src/compiler/nir/libnir.a"))):
        raise SystemExit("--mesa-src and --mesa-build must both point at a host Mesa build (src/compiler/nir/libnir.a)")

    if sys.platform != "darwin":
        print("SKIP: NativeAdrenoMetalV2 ObjC++ host runtime tests need macOS (Metal.framework)")
        return 0

    repo_root = Path(__file__).resolve().parents[1]
    sdk = subprocess.check_output(["xcrun", "--sdk", "macosx", "--show-sdk-path"], text=True).strip()

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        env = os.environ.copy()
        cargo_target = Path(env.get("CARGO_TARGET_DIR") or (td_path / "cargo-target"))
        env["CARGO_TARGET_DIR"] = str(cargo_target)

        run(
            [
                env.get("CARGO", "cargo"),
                "build",
                "--manifest-path",
                str(repo_root / "Cargo.toml"),
                "-p",
                "native-metal-v2-ffi",
                "--features",
                "host-mock",
            ],
            env=env,
        )
        ffi_a = cargo_target / "debug/libnative_metal_v2_ffi.a"
        if not ffi_a.is_file():
            raise SystemExit(f"Missing {ffi_a}")

        pm4_dir = repo_root / "cpp/pm4-a740"
        objc_dir = repo_root / "objc/NativeAdrenoMetalV2"
        clang = [
            "xcrun",
            "clang++",
            "-std=c++20",
            "-isysroot",
            sdk,
            "-Wall",
            "-Wextra",
            "-Wno-missing-field-initializers",
            "-Werror",
            "-DNM_V2_HOST_TEST=1",
            *([] if with_air else ["-DNM_V2_NO_AIR_COMPILER=1"]),
            f"-I{repo_root / 'schema/include'}",
            f"-I{pm4_dir / 'include'}",
            f"-I{pm4_dir / 'third_party/mesa-registers/generated'}",
            f"-I{objc_dir}",
            *([f"-I{repo_root / 'cpp/air-to-nir/include'}"] if with_air else []),
        ]
        objc_flags = ["-fobjc-arc", "-Wno-deprecated-declarations"]

        objs: list[str] = []
        for src_rel in PM4_SOURCES:
            obj = td_path / (Path(src_rel).stem + ".o")
            run(clang + ["-c", str(pm4_dir / src_rel), "-o", str(obj)])
            objs.append(str(obj))
        for src in (objc_dir / "NativeAdrenoMetalV2.mm", objc_dir / "tests/nmv2_objc_runtime_test.mm"):
            obj = td_path / (src.stem + ".o")
            run(clang + objc_flags + ["-c", str(src), "-o", str(obj)])
            objs.append(str(obj))

        mesa_libs: list[str] = []
        if with_air:
            air_dir = repo_root / "cpp/air-to-nir"
            mesa_flags = [
                "xcrun", "clang++", "-std=c++20", "-isysroot", sdk, "-O1", "-g", "-Wall", "-Wextra",
                "-DHAVE_FUNC_ATTRIBUTE_PACKED=1", "-DNM_AIR_HAS_MESA=1", "-DNDEBUG",
                "-DUTIL_ARCH_LITTLE_ENDIAN=1", "-DUTIL_ARCH_BIG_ENDIAN=0",
                "-DHAVE_PTHREAD=1", "-DHAVE_TIMESPEC_GET=1", "-DHAVE_STRUCT_TIMESPEC=1",
                f"-I{air_dir / 'include'}", f"-I{air_dir / 'src'}",
            ]
            for sub in ("include", "src", "src/compiler", "src/compiler/nir", "src/freedreno",
                        "src/freedreno/common", "src/freedreno/ir3"):
                mesa_flags += ["-isystem", os.path.join(args.mesa_src, sub)]
            for sub in ("src", "src/compiler", "src/compiler/nir", "src/freedreno/ir3", "src/freedreno/isa"):
                mesa_flags += ["-isystem", os.path.join(args.mesa_build, sub)]

            def compile_air(name: str) -> str:
                obj = td_path / ("air_" + Path(name).stem + ".o")
                run(mesa_flags + ["-c", str(air_dir / "src" / name), "-o", str(obj)])
                return str(obj)

            with concurrent.futures.ThreadPoolExecutor() as pool:
                air_objs = list(pool.map(compile_air, AIR_SOURCES))
                objs += air_objs
            mesa_libs = [os.path.join(args.mesa_build, lib) for lib in MESA_LIBS] + ["-lz"]
            for zdir in ("/opt/homebrew/lib", "/usr/local/lib"):
                if os.path.isfile(os.path.join(zdir, "libzstd.dylib")) or os.path.isfile(os.path.join(zdir, "libzstd.a")):
                    mesa_libs += [f"-L{zdir}", "-lzstd"]
                    break

            cache_test = td_path / "air_mem_cache_test"
            run(clang + [str(objc_dir / "tests/air_mem_cache_test.cpp"), *air_objs,
                         *mesa_libs, "-o", str(cache_test)])
            run([str(cache_test)])

        bin_path = td_path / "nmv2_objc_runtime_test"
        run(
            [
                "xcrun",
                "clang++",
                "-isysroot",
                sdk,
                # NativeAdrenoMetalDevice subclasses IOGPU.framework's private IOGPUMetalDevice.
                f"-F{sdk}/System/Library/PrivateFrameworks",
                *objs,
                str(ffi_a),
                *mesa_libs,
                "-framework",
                "Foundation",
                "-framework",
                "Metal",
                "-framework",
                "IOSurface",
                "-framework",
                "IOKit",
                "-framework",
                "OSLog",
                "-Wl,-weak_framework,IOGPU",
                "-o",
                str(bin_path),
            ]
        )
        run([str(bin_path)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
