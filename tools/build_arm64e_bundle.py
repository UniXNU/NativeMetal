#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Offline reproducible arm64e NativeAdrenoMetal.bundle builder (zero Vulkan / zero LLVM).

Designed to run inside the erhai-macos-build Linux container (LLVM 21, Meson, Ninja, Rust nightly
with rust-src, MacOSX26.1.sdk) and produce a standalone, ad-hoc signed Mach-O arm64e MH_BUNDLE
containing:
  * Pinned Mesa 6faf5977 pure-compiler static libraries (NIR + Freedreno IR3 only; no Vulkan/Turnip)
  * Rust `libnative_metal_v2_ffi.a` compiled natively for `arm64e-apple-darwin` (PAC-native)
  * C++ `pm4-a740` (A740/A750/A830), `compiler-shim`, and `air-to-nir` (`NM_AIR_HAS_MESA=1`)
  * ObjC++ `NativeAdrenoMetalV2.mm` (`NSPrincipalClass = NativeAdrenoMetalDevice`)

Hard post-link gates fail the build if the output is not a valid `arm64e` Mach-O bundle or if
any Vulkan, Turnip, metal2vulkan, or LLVM dylib/symbol dependency leaks into the binary.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import plistlib
import shutil
import struct
import subprocess
import sys
import tempfile

EXPECTED_MESA_COMMIT = "6faf5977d56fb4d7b859a6047590e30b2573f811"

PM4_SOURCES = (
    "src/ib_writer.cpp",
    "src/emitter.cpp",
    "src/emitter_a830.cpp",
    "src/sysmem_3d.cpp",
    "src/sysmem_3d_a830.cpp",
    "src/gmem_a740.cpp",
    "src/gmem_a830.cpp",
    "src/ubwc_a740.cpp",
    "src/ubwc_a830.cpp",
    "src/descriptors_a740.cpp",
    "src/descriptors_a830.cpp",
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

DEFAULT_ARM64E_TARGET_SPEC = {
    "abi-return-struct-as-int": True,
    "arch": "aarch64",
    "archive-format": "darwin",
    "binary-format": "mach-o",
    "cpu": "apple-m1",
    "crt-objects-fallback": "false",
    "data-layout": "e-m:o-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-n32:64-S128-Fn32",
    "debuginfo-kind": "dwarf-dsym",
    "dll-suffix": ".dylib",
    "dynamic-linking": True,
    "eh-frame-header": False,
    "emit-debug-gdb-scripts": False,
    "frame-pointer": "non-leaf",
    "function-sections": False,
    "has-rpath": True,
    "has-thread-local": True,
    "is-like-darwin": True,
    "link-env": ["ZERO_AR_DATE=1"],
    "link-env-remove": [
        "IPHONEOS_DEPLOYMENT_TARGET",
        "TVOS_DEPLOYMENT_TARGET",
        "XROS_DEPLOYMENT_TARGET",
    ],
    "linker-flavor": "darwin-cc",
    "linker-is-gnu": False,
    "lld-flavor": "darwin",
    "llvm-target": "arm64e-apple-macosx",
    "max-atomic-width": 128,
    "metadata": {
        "description": "ARM64e Apple Darwin with clang arm64e pointer authentication",
        "host_tools": True,
        "std": True,
        "tier": 3,
    },
    "os": "macos",
    "split-debuginfo": "packed",
    "stack-probes": {"kind": "inline"},
    "supported-sanitizers": ["address", "thread", "cfi"],
    "supported-split-debuginfo": ["packed", "unpacked", "off"],
    "target-family": ["unix"],
    "target-mcount": "\u0001mcount",
    "target-pointer-width": 64,
    "vendor": "apple",
    "abi": "pauthtest",
    "llvm-abiname": "pauthtest",
}

DEFAULT_IOGPU_TBD = """--- !tapi-tbd
tbd-version:     4
targets:         [ arm64e-macos ]
install-name:    '/System/Library/PrivateFrameworks/IOGPU.framework/Versions/A/IOGPU'
current-version: 162.11
exports:
  - targets:         [ arm64e-macos ]
    objc-classes:    [ IOGPUMetalDevice ]
...
"""


def run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
    str_cmd = [str(c) for c in cmd]
    print(f"+ {' '.join(str_cmd[:12])}{' ...' if len(str_cmd) > 12 else ''}", flush=True)
    return subprocess.run(str_cmd, check=True, **kwargs)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare_patched_mesa_src(
    mesa_src: Path, patches_dir: Path, work_dir: Path
) -> tuple[Path, str, list[str]]:
    """Apply repo-local Mesa compiler patches in a work-dir symlink overlay without touching mesa_src."""
    if (mesa_src / ".git").exists():
        head = subprocess.check_output(
            ["git", "-C", str(mesa_src), "rev-parse", "HEAD"], text=True
        ).strip()
        if head != EXPECTED_MESA_COMMIT:
            raise SystemExit(
                f"Mesa source commit mismatch: expected {EXPECTED_MESA_COMMIT}, got {head}"
            )

    patches = sorted(patches_dir.glob("*.patch")) if patches_dir.is_dir() else []
    if not patches:
        return mesa_src, "", []

    h = hashlib.sha256()
    touched_relpaths: set[Path] = set()
    for p in patches:
        raw = p.read_bytes()
        h.update(p.name.encode())
        h.update(b"\0")
        h.update(raw)
        h.update(b"\0")
        for line in raw.decode("utf-8", errors="replace").splitlines():
            if line.startswith("+++ b/"):
                rel = line[len("+++ b/"):].split("\t", 1)[0].strip()
                if rel and rel != "/dev/null":
                    touched_relpaths.add(Path(rel))
    patch_digest = h.hexdigest()

    overlay = work_dir / "mesa-src-patched"
    stamp = work_dir / ".nm_mesa_patches.sha256"
    if overlay.is_dir() and stamp.is_file() and stamp.read_text() == patch_digest:
        return overlay, patch_digest, [p.name for p in patches]

    shutil.rmtree(overlay, ignore_errors=True)
    overlay.mkdir(parents=True, exist_ok=True)

    expanded_dirs: set[Path] = {Path(".")}
    for rel in touched_relpaths:
        cur = rel.parent
        while cur != Path("."):
            expanded_dirs.add(cur)
            cur = cur.parent

    def _populate(rel_dir: Path) -> None:
        src_dir = mesa_src if rel_dir == Path(".") else (mesa_src / rel_dir)
        dst_dir = overlay if rel_dir == Path(".") else (overlay / rel_dir)
        dst_dir.mkdir(parents=True, exist_ok=True)
        for entry in src_dir.iterdir():
            if rel_dir == Path(".") and entry.name == ".git":
                continue
            rel_entry = Path(entry.name) if rel_dir == Path(".") else (rel_dir / entry.name)
            dst_entry = dst_dir / entry.name
            if rel_entry in expanded_dirs and entry.is_dir():
                _populate(rel_entry)
            elif rel_entry in touched_relpaths and entry.is_file():
                shutil.copy2(entry, dst_entry)
            else:
                dst_entry.symlink_to(entry.resolve())

    _populate(Path("."))

    for p in patches:
        run(["patch", "-p1", "--batch", "--forward", "-d", str(overlay), "-i", str(p)])

    stamp.write_text(patch_digest)
    return overlay, patch_digest, [p.name for p in patches]


def ensure_mesa_compiler_libs(
    mesa_src: Path,
    mesa_build: Path,
    sdk: Path,
    llvm_bin: Path,
    linker: Path,
    jobs: int,
    ccache: str | None,
    patch_digest: str = "",
) -> list[Path]:
    """Cross-compile the 11 pure-compiler Mesa static libraries for arm64e-apple-macos14.0."""
    mesa_build.mkdir(parents=True, exist_ok=True)
    flags = [
        "-target",
        "arm64e-apple-macos14.0",
        "-isysroot",
        str(sdk),
        "-fstack-protector-strong",
        "-O2",
    ]
    def _bin_entry(tool: str) -> str:
        if ccache:
            return f"['{ccache}', '{llvm_bin / tool}']"
        return f"'{llvm_bin / tool}'"

    cross_path = mesa_build / "arm64e-darwin.cross"
    cross_text = (
        "[binaries]\n"
        f"c = {_bin_entry('clang')}\n"
        f"cpp = {_bin_entry('clang++')}\n"
        f"objc = {_bin_entry('clang')}\n"
        f"ar = '{llvm_bin / 'llvm-ar'}'\n"
        "pkg-config = '/usr/bin/false'\n"
        "[host_machine]\n"
        "system = 'darwin'\n"
        "cpu_family = 'aarch64'\n"
        "cpu = 'arm64'\n"
        "endian = 'little'\n"
        "[properties]\n"
        "needs_exe_wrapper = true\n"
        "[built-in options]\n"
        + "".join(
            f"{k}_args = {flags!r}\n"
            f"{k}_link_args = {(flags + ['--ld-path=' + str(linker)])!r}\n"
            for k in ("c", "cpp", "objc")
        )
    )
    options = [
        "platforms=macos",
        "gallium-drivers=",
        "vulkan-drivers=",
        "tools=freedreno",
        "buildtype=release",
        "b_ndebug=true",
        "llvm=disabled",
        "glx=disabled",
        "egl=disabled",
        "gbm=disabled",
        "opengl=false",
        "gles1=disabled",
        "gles2=disabled",
        "shared-glapi=disabled",
        "shader-cache=disabled",
        "valgrind=disabled",
        "libunwind=disabled",
        "lmsensors=disabled",
        "expat=disabled",
        "zstd=disabled",
        "xmlconfig=disabled",
        "video-codecs=",
        "vulkan-layers=",
        "build-tests=false",
        "wrap_mode=nofallback",
    ]
    meson_build_txt = (mesa_src / "meson.build").read_text()
    if "with_tools.contains('freedreno')" not in meson_build_txt:
        raise SystemExit(
            f"{mesa_src / 'meson.build'} lacks freedreno-tools with_gfx_compute patch "
            "(needed for pure NIR/IR3 build without Vulkan/Gallium)"
        )

    setup_key = hashlib.sha256(
        (
            EXPECTED_MESA_COMMIT
            + "\0"
            + patch_digest
            + "\0"
            + str(mesa_src.resolve())
            + "\0"
            + cross_text
            + "\0"
            + " ".join(options)
        ).encode()
    ).hexdigest()
    stamp = mesa_build / ".nm_setup.sha256"
    compile_dir = mesa_build / "compile"
    if not (compile_dir / "build.ninja").is_file() or not stamp.is_file() or stamp.read_text() != setup_key:
        shutil.rmtree(compile_dir, ignore_errors=True)
        cross_path.write_text(cross_text)
        run(
            [
                "meson",
                "setup",
                str(compile_dir),
                str(mesa_src),
                "--cross-file",
                str(cross_path),
                *("-D" + o for o in options),
            ]
        )
        stamp.write_text(setup_key)

    run(["ninja", "-C", str(compile_dir), f"-j{jobs}", *MESA_LIBS])
    libs = [compile_dir / lib for lib in MESA_LIBS]
    for lib in libs:
        if not lib.is_file():
            raise SystemExit(f"Missing built Mesa static library: {lib}")
    return libs


def build_rust_ffi(
    repo: Path,
    work_dir: Path,
    sdk: Path,
    llvm_bin: Path,
    target_spec: Path,
    rust_toolchain: str,
    cargo_home: Path | None,
    rustup_home: Path | None,
    jobs: int,
) -> Path:
    """Build libnative_metal_v2_ffi.a natively for arm64e-apple-darwin with PAC."""
    triple = target_spec.stem
    key = triple.replace("-", "_")
    target_dir = work_dir / "rust-target"
    env = os.environ.copy()
    if cargo_home is not None:
        env["CARGO_HOME"] = str(cargo_home)
        env["PATH"] = f"{cargo_home / 'bin'}:{env.get('PATH', '')}"
    if rustup_home is not None:
        env["RUSTUP_HOME"] = str(rustup_home)
    env.update(
        RUSTFLAGS="-Zpointer-authentication=-init-fini",
        MACOSX_DEPLOYMENT_TARGET="14.0",
        SDKROOT=str(sdk),
        CARGO_BUILD_JOBS=str(jobs),
        CRATE_CC_NO_DEFAULTS="1",
        **{
            f"CC_{key}": str(llvm_bin / "clang"),
            f"CXX_{key}": str(llvm_bin / "clang++"),
            f"AR_{key}": str(llvm_bin / "llvm-ar"),
            f"CFLAGS_{key}": f"-target arm64e-apple-macos14.0 -isysroot {sdk} -O2",
            f"CXXFLAGS_{key}": f"-target arm64e-apple-macos14.0 -isysroot {sdk} -O2",
        },
    )
    cargo_bin = (
        str(cargo_home / "bin/cargo")
        if cargo_home is not None and (cargo_home / "bin/cargo").is_file()
        else "cargo"
    )
    run(
        [
            cargo_bin,
            f"+{rust_toolchain}",
            "build",
            "--release",
            "--offline",
            "--frozen",
            "-Zbuild-std=std,panic_unwind",
            "-Zjson-target-spec",
            "--manifest-path",
            str(repo / "Cargo.toml"),
            "-p",
            "native-metal-v2-ffi",
            "--target",
            str(target_spec),
            "--target-dir",
            str(target_dir),
        ],
        env=env,
    )
    out_lib = target_dir / triple / "release/libnative_metal_v2_ffi.a"
    if not out_lib.is_file():
        raise SystemExit(f"Missing Rust FFI archive: {out_lib}")
    return out_lib


def compile_cpp_and_objc(
    repo: Path,
    mesa_src: Path,
    mesa_compile_dir: Path,
    obj_dir: Path,
    sdk: Path,
    llvm_bin: Path,
    jobs: int,
    ccache: str | None,
) -> list[Path]:
    """Compile pm4-a740, compiler-shim, air-to-nir (NM_AIR_HAS_MESA=1), and NativeAdrenoMetalV2.mm."""
    obj_dir.mkdir(parents=True, exist_ok=True)
    cxx = [*( [ccache] if ccache else [] ), str(llvm_bin / "clang++")]
    base_flags = [
        "-target",
        "arm64e-apple-macos14.0",
        "-isysroot",
        str(sdk),
        "-O2",
        "-g",
        "-fstack-protector-strong",
        "-std=c++20",
        "-DNDEBUG",
    ]
    pm4_dir = repo / "cpp/pm4-a740"
    shim_dir = repo / "cpp/compiler-shim"
    air_dir = repo / "cpp/air-to-nir"
    objc_dir = repo / "objc/NativeAdrenoMetalV2"

    pm4_flags = [
        *base_flags,
        "-Wall",
        "-Wextra",
        "-Wno-missing-field-initializers",
        f"-I{repo / 'schema/include'}",
        f"-I{pm4_dir / 'include'}",
        f"-I{pm4_dir / 'third_party/mesa-registers/generated'}",
    ]
    shim_flags = [
        *base_flags,
        "-Wall",
        "-Wextra",
        f"-I{repo / 'schema/include'}",
        f"-I{shim_dir / 'include'}",
    ]
    air_flags = [
        *base_flags,
        "-Wall",
        "-Wextra",
        "-DHAVE_FUNC_ATTRIBUTE_PACKED=1",
        "-DNM_AIR_HAS_MESA=1",
        "-DUTIL_ARCH_LITTLE_ENDIAN=1",
        "-DUTIL_ARCH_BIG_ENDIAN=0",
        "-DHAVE_PTHREAD=1",
        "-DHAVE_TIMESPEC_GET=1",
        "-DHAVE_STRUCT_TIMESPEC=1",
        f"-I{air_dir / 'include'}",
        f"-I{air_dir / 'src'}",
        *(
            arg
            for sub in (
                "include",
                "src",
                "src/compiler",
                "src/compiler/nir",
                "src/freedreno",
                "src/freedreno/common",
                "src/freedreno/ir3",
            )
            for arg in ("-isystem", str(mesa_src / sub))
        ),
        *(
            arg
            for sub in (
                "src",
                "src/compiler",
                "src/compiler/nir",
                "src/freedreno/ir3",
                "src/freedreno/isa",
            )
            for arg in ("-isystem", str(mesa_compile_dir / sub))
        ),
    ]
    objc_flags = [
        *base_flags,
        "-fobjc-arc",
        "-Wno-deprecated-declarations",
        "-Wall",
        "-Wextra",
        "-Wno-missing-field-initializers",
        f"-I{repo / 'schema/include'}",
        f"-I{pm4_dir / 'include'}",
        f"-I{pm4_dir / 'third_party/mesa-registers/generated'}",
        f"-I{shim_dir / 'include'}",
        f"-I{air_dir / 'include'}",
        f"-I{objc_dir}",
        "-x",
        "objective-c++",
    ]

    units: list[tuple[Path, Path, list[str]]] = []
    for rel in PM4_SOURCES:
        src = pm4_dir / rel
        units.append((src, obj_dir / f"pm4_{src.stem}.o", pm4_flags))
    units.append((shim_dir / "src/compiler_shim.cpp", obj_dir / "compiler_shim.o", shim_flags))
    for name in AIR_SOURCES:
        src = air_dir / "src" / name
        units.append((src, obj_dir / f"air_{src.stem}.o", air_flags))
    units.append((objc_dir / "NativeAdrenoMetalV2.mm", obj_dir / "NativeAdrenoMetalV2.o", objc_flags))

    def _compile_one(item: tuple[Path, Path, list[str]]) -> Path:
        src, obj, flags = item
        run([*cxx, *flags, "-c", str(src), "-o", str(obj)])
        return obj

    with ThreadPoolExecutor(max_workers=max(1, min(jobs, len(units)))) as pool:
        objs = list(pool.map(_compile_one, units))
    return objs


def verify_macho_bundle(binary: Path, bundle_dir: Path, llvm_bin: Path, signer: Path | None) -> None:
    """Enforce arm64e MH_BUNDLE header, zero Vulkan/m2v/LLVM linkage, and valid signature."""
    hdr = binary.read_bytes()[:32]
    magic, cputype, cpusubtype, filetype = struct.unpack_from("<IIII", hdr, 0)
    if magic != 0xFEEDFACF:
        raise SystemExit(f"FAIL: {binary} is not a 64-bit little-endian Mach-O (magic={magic:#x})")
    if cputype != 0x0100000C:
        raise SystemExit(f"FAIL: {binary} cputype={cputype:#x} != CPU_TYPE_ARM64 (0x0100000c)")
    if (cpusubtype & 0x00FFFFFF) != 2:
        raise SystemExit(
            f"FAIL: {binary} cpusubtype={cpusubtype:#x} != CPU_SUBTYPE_ARM64E (2)"
        )
    if filetype != 8:
        raise SystemExit(f"FAIL: {binary} filetype={filetype} != MH_BUNDLE (8)")

    macos_entries = sorted(p.name for p in (bundle_dir / "Contents/MacOS").iterdir())
    if macos_entries != ["NativeAdrenoMetal"]:
        raise SystemExit(
            f"FAIL: unexpected files in Contents/MacOS (must be standalone zero-Vulkan): {macos_entries}"
        )

    otool = llvm_bin / "llvm-otool"
    nm = llvm_bin / "llvm-nm"
    otool_out = subprocess.check_output([str(otool), "-L", str(binary)], text=True)
    print("=== llvm-otool -L NativeAdrenoMetal ===\n" + otool_out.strip(), flush=True)
    for bad in ("vulkan", "freedreno", "metal2vulkan", "m2v", "llvm", "turnip"):
        if bad in otool_out.lower():
            raise SystemExit(f"FAIL: forbidden dylib dependency '{bad}' in {binary}")

    nm_out = subprocess.check_output([str(nm), "-u", str(binary)], text=True)
    bad_syms = [
        line.strip()
        for line in nm_out.splitlines()
        if any(
            tok in line
            for tok in (
                "vkCreate",
                "vkGetInstanceProcAddr",
                "vk_icd",
                "metal2vulkan",
                "LLVM",
                "m2v_",
            )
        )
    ]
    if bad_syms:
        raise SystemExit(f"FAIL: forbidden undefined symbols in {binary}:\n" + "\n".join(bad_syms[:20]))

    if signer is not None:
        code_res = bundle_dir / "Contents/_CodeSignature/CodeResources"
        if not code_res.is_file():
            raise SystemExit(f"FAIL: missing {code_res}")
        sig_info = subprocess.check_output(
            [str(signer), "print-signature-info", str(binary)], text=True
        )
        if "cdhash" not in sig_info.lower() and "code_directory" not in sig_info.lower():
            raise SystemExit(f"FAIL: unexpected rcodesign signature info:\n{sig_info[:400]}")

    print(
        f"PASS: verified arm64e MH_BUNDLE {binary} ({binary.stat().st_size} bytes, "
        f"sha256={sha256_file(binary)[:16]}..., 0 Vulkan/m2v/LLVM deps)",
        flush=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--mesa-src", type=Path, required=True)
    ap.add_argument("--sdk", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--llvm-bin", type=Path, default=Path("/usr/lib/llvm-21/bin"))
    ap.add_argument("--linker", type=Path, default=None)
    ap.add_argument("--signer", type=Path, default=None)
    ap.add_argument("--iogpu-frameworks", type=Path, default=None)
    ap.add_argument("--target-spec", type=Path, default=None)
    ap.add_argument("--rust-toolchain", default="nightly-2026-09-05-x86_64-unknown-linux-gnu")
    ap.add_argument("--cargo-home", type=Path, default=None)
    ap.add_argument("--rustup-home", type=Path, default=None)
    ap.add_argument("--jobs", type=int, default=max(1, int(os.environ.get("JOBS", "8"))))
    ap.add_argument("--no-publish-marker", action="store_true")
    args = ap.parse_args()

    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    default_apple_ld = Path("/opt/apple-toolchain/bin/aarch64-apple-darwin-ld")
    linker = args.linker or (default_apple_ld if default_apple_ld.is_file() else (args.llvm_bin / "ld64.lld"))
    default_signer = Path("/usr/local/bin/rcodesign")
    signer = args.signer or (default_signer if default_signer.is_file() else None)
    ccache = shutil.which("ccache")

    target_spec = args.target_spec
    if target_spec is None:
        target_spec = work_dir / "arm64e-apple-darwin.json"
        target_spec.write_text(json.dumps(DEFAULT_ARM64E_TARGET_SPEC, indent=2) + "\n")

    iogpu_fw = args.iogpu_frameworks
    if iogpu_fw is None:
        iogpu_fw = work_dir / "frameworks"
        tbd = iogpu_fw / "IOGPU.framework/IOGPU.tbd"
        tbd.parent.mkdir(parents=True, exist_ok=True)
        tbd.write_text(DEFAULT_IOGPU_TBD)

    effective_mesa_src, patch_digest, applied_patches = prepare_patched_mesa_src(
        args.mesa_src, args.repo / "patches/mesa", work_dir
    )
    mesa_build = work_dir / "mesa-arm64e"
    mesa_libs = ensure_mesa_compiler_libs(
        effective_mesa_src,
        mesa_build,
        args.sdk,
        args.llvm_bin,
        linker,
        args.jobs,
        ccache,
        patch_digest=patch_digest,
    )
    rust_ffi_a = build_rust_ffi(
        args.repo,
        work_dir,
        args.sdk,
        args.llvm_bin,
        target_spec,
        args.rust_toolchain,
        args.cargo_home,
        args.rustup_home,
        args.jobs,
    )
    objs = compile_cpp_and_objc(
        args.repo,
        effective_mesa_src,
        mesa_build / "compile",
        work_dir / "obj",
        args.sdk,
        args.llvm_bin,
        args.jobs,
        ccache,
    )

    plugin_bin = work_dir / "NativeAdrenoMetal"
    frameworks = ["Foundation", "Metal", "IOSurface", "IOKit", "CoreFoundation", "IOGPU"]
    link_cmd = [
        str(linker),
        "-arch",
        "arm64e",
        "-platform_version",
        "macos",
        "14.0",
        "26.1",
        "-syslibroot",
        str(args.sdk),
        f"-F{iogpu_fw}",
        "-bundle",
        "-dead_strip",
        "-S",
        "-o",
        str(plugin_bin),
        *(str(o) for o in objs),
        str(rust_ffi_a),
        *(str(lib) for lib in mesa_libs),
        *(tok for fw in frameworks for tok in ("-framework", fw)),
        "-lz",
        "-lobjc",
        "-lc++",
        "-lSystem",
        "-liconv",
    ]
    run(link_cmd)

    # Assemble NativeAdrenoMetal.bundle and seal with rcodesign if provided.
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        work = Path(scratch)
        assembled = work / "assembled" / output.name
        contents = assembled / "Contents"
        (contents / "MacOS").mkdir(parents=True, exist_ok=True)
        (contents / "Resources").mkdir(parents=True, exist_ok=True)

        info = {
            "CFBundleIdentifier": "org.erhai.NativeAdrenoMetal",
            "CFBundleExecutable": "NativeAdrenoMetal",
            "CFBundlePackageType": "BNDL",
            "CFBundleVersion": "1",
            "CFBundleShortVersionString": "1",
            "NSPrincipalClass": "NativeAdrenoMetalDevice",
            "CFBundleSupportedPlatforms": ["MacOSX"],
            "LSMinimumSystemVersion": "14.0",
        }
        (contents / "Info.plist").write_bytes(plistlib.dumps(info))
        dest_bin = contents / "MacOS/NativeAdrenoMetal"
        shutil.copy2(plugin_bin, dest_bin)
        dest_bin.chmod(0o755)

        if not args.no_publish_marker:
            (contents / "Resources/NativeAdrenoMetal.publish").write_text("native-v2\n")
        (contents / "Resources/gpu-build.json").write_text(
            json.dumps(
                {
                    "metal_source_sha256": sha256_file(dest_bin),
                    "metal_backend": "native-v2",
                    "mesa_commit": EXPECTED_MESA_COMMIT,
                    "mesa_patches": applied_patches,
                },
                indent=2,
            )
            + "\n"
        )

        final_stage = work / output.name
        if signer is not None:
            run(
                [str(signer), "sign", "--config-file", "/dev/null", str(assembled), str(final_stage)],
                umask=0o022,
            )
        else:
            shutil.move(str(assembled), str(final_stage))

        verify_macho_bundle(
            final_stage / "Contents/MacOS/NativeAdrenoMetal",
            final_stage,
            args.llvm_bin,
            signer,
        )

        if output.exists():
            shutil.rmtree(output)
        shutil.move(str(final_stage), str(output))

    print(f"BUILT: {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
