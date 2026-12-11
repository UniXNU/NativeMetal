#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Cross-compile & archive NativeMetal/cpp/air-to-nir for arm64e-apple-macos27.0 on the macOS VM
against Mesa 85fda3b36405 static compiler headers & verify zero m2v/Vulkan/LLVM linkage."""
import os
import subprocess
import sys

SSH_BASE = [
    "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
    "-i", "/home/rinnrei/.ssh/unixnu-build-vm", "-p", "2226",
    "-o", "UserKnownHostsFile=/mnt/Data/img/WorkSpaces-macOS/gpu/access/known_hosts",
    "rinnrei@127.0.0.1",
]
AIR_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def main():
    # Stream cpp/air-to-nir sources to isolated /tmp dir on VM, compile all .cpp to arm64e .o,
    # archive libair_to_nir.a, and verify a real arm64e link test against VM Mesa archives!
    remote_script = r"""
set -euo pipefail
WORK=/tmp/nm_air_arm64e_check
rm -rf "$WORK"
mkdir -p "$WORK/src_tree" "$WORK/obj"
tar -C "$WORK/src_tree" -xf -

SDK="$(xcrun --sdk macosx --show-sdk-path)"
TRIPLE="arm64e-apple-macos27.0"
MESA_SRC="$HOME/Developer/UniXNU-build/src/UniXNU/.cache/mesa-work"
MESA_BLD="$HOME/Developer/UniXNU-build/experiments/gpu-golden-capture/work/mesa-tu-macos27"

COMMON_FLAGS=(
  -target "$TRIPLE" -isysroot "$SDK" -O2 -g -fstack-protector-strong
  -std=c++20 -Wall -Wextra -Werror
  -DNM_AIR_HAS_MESA=1 -DNDEBUG
  -DUTIL_ARCH_LITTLE_ENDIAN=1 -DUTIL_ARCH_BIG_ENDIAN=0
  -DHAVE_PTHREAD=1 -DHAVE_TIMESPEC_GET=1 -DHAVE_STRUCT_TIMESPEC=1
  -I "$WORK/src_tree/include"
  -I "$WORK/src_tree/src"
  -isystem "$MESA_SRC/include"
  -isystem "$MESA_SRC/src"
  -isystem "$MESA_SRC/src/compiler"
  -isystem "$MESA_SRC/src/compiler/nir"
  -isystem "$MESA_SRC/src/freedreno"
  -isystem "$MESA_SRC/src/freedreno/common"
  -isystem "$MESA_SRC/src/freedreno/ir3"
  -isystem "$MESA_BLD/src"
  -isystem "$MESA_BLD/src/compiler"
  -isystem "$MESA_BLD/src/compiler/nir"
  -isystem "$MESA_BLD/src/freedreno/ir3"
  -isystem "$MESA_BLD/src/freedreno/isa"
)

OBJS=()
for f in mtlb_parser.cpp bitcode_reader.cpp air_metadata.cpp air_to_nir.cpp ir3_pipeline.cpp air_to_nir_cabi.cpp air_cache.cpp; do
  echo "Compiling $f -> arm64e..."
  xcrun --sdk macosx clang++ "${COMMON_FLAGS[@]}" -c "$WORK/src_tree/src/$f" -o "$WORK/obj/${f%.cpp}.o"
  lipo -info "$WORK/obj/${f%.cpp}.o"
  OBJS+=("$WORK/obj/${f%.cpp}.o")
done

libtool -static -o "$WORK/libair_to_nir.a" "${OBJS[@]}"
lipo -info "$WORK/libair_to_nir.a"

# Link a real arm64e Mach-O MH_BUNDLE against ONLY the non-Vulkan Mesa compiler archives!
cat <<'CPP' > "$WORK/link_smoke.cpp"
#include "air_to_nir/air_to_nir_cabi.h"
#include "air_to_nir/air_cache_cabi.h"
extern "C" int nm_air_bundle_smoke(void) {
    NmAirCompiler *c = nullptr;
    if (nm_air_compiler_create(NM_AIR_CHIP_ADRENO_740, &c) != NM_AIR_OK) return 1;
    int ok = nm_air_compiler_has_mesa_backend(c);
    NmAirCacheKey k{};
    NmAirCompileRequest req{};
    (void)nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_740, &req, &k);
    nm_air_compiler_destroy(c);
    return ok ? 0 : 2;
}
CPP

xcrun --sdk macosx clang++ -target "$TRIPLE" -isysroot "$SDK" -O2 -std=c++20 -bundle \
  -I "$WORK/src_tree/include" \
  "$WORK/link_smoke.cpp" "$WORK/libair_to_nir.a" \
  "$MESA_BLD/src/freedreno/ir3/libfreedreno_ir3.a" \
  "$MESA_BLD/src/freedreno/isa/libir3encode.a" \
  "$MESA_BLD/src/freedreno/isa/libir3decode.a" \
  "$MESA_BLD/src/freedreno/common/libfreedreno_common.a" \
  "$MESA_BLD/src/compiler/nir/libnir.a" \
  "$MESA_BLD/src/compiler/isaspec/libisaspec.a" \
  "$MESA_BLD/src/compiler/libcompiler.a" \
  "$MESA_BLD/src/util/libmesa_util.a" \
  "$MESA_BLD/src/c11/impl/libmesa_util_c11.a" \
  "$MESA_BLD/src/util/libmesa_util_simd.a" \
  "$MESA_BLD/src/util/blake3/libblake3.a" \
  -Wl,-dead_strip -lz \
  -o "$WORK/air_to_nir_smoke.bundle"

lipo -info "$WORK/air_to_nir_smoke.bundle"
echo "=== otool -L ==="
otool -L "$WORK/air_to_nir_smoke.bundle"
if otool -L "$WORK/air_to_nir_smoke.bundle" | grep -iE "vulkan|metal2vulkan|m2v|llvm|turnip"; then
  echo "FAIL: forbidden dylib linkage detected!" >&2
  exit 1
fi
if nm -u "$WORK/air_to_nir_smoke.bundle" | grep -iE "vkCreate|vk_icd|metal2vulkan|LLVM"; then
  echo "FAIL: forbidden undefined symbol detected!" >&2
  exit 1
fi
echo "ARM64E_LINK_VERIFY_PASS!"
"""
    tar_proc = subprocess.Popen(
        ["tar", "-C", AIR_DIR, "-cf", "-", "include", "src"],
        stdout=subprocess.PIPE,
    )
    ssh_proc = subprocess.Popen(
        SSH_BASE + [remote_script],
        stdin=tar_proc.stdout,
    )
    tar_proc.stdout.close()
    rc_ssh = ssh_proc.wait()
    rc_tar = tar_proc.wait()
    return rc_ssh or rc_tar


if __name__ == "__main__":
    sys.exit(main())
