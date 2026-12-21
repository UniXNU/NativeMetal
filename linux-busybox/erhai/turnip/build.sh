#!/bin/sh
# SPDX-License-Identifier: BSD-2-Clause-Patent
# build.sh WORK REPO: build the A/B tools for the erhai lab against the sysroot stage.sh made:
#   WORK/turnip-runner   linux-busybox/src/turnip_runner.c (--bench-ab), linked to Turnip's loader
#   WORK/nm-emit-bench   linux-busybox/src/nm_emit_bench.cpp + the cpp/pm4-a740 emitter (A8XX on)
# Both are aarch64 musl PIEs that load from /opt/turnip/lib on the tablet. Needs clang-21 and
# ld.lld (CLANG / CLANGXX override), python3, and glslc or glslangValidator + spirv-opt.
set -e
W=$(cd "${1:?usage: build.sh WORK REPO}" && pwd)
NM=$(cd "${2:?usage: build.sh WORK REPO}" && pwd)
CLANG=${CLANG:-clang-21}
CLANGXX=${CLANGXX:-clang++-21}
SYSROOT=$W/root
CXXV=$(ls "$SYSROOT/usr/include/c++")
mkdir -p "$W/gen"
python3 -I "$NM/linux-busybox/shaders/compile-shaders.py" \
    --shader-dir "$NM/linux-busybox/shaders" --out-header "$W/gen/turnip_shaders.h"

TARGET="--target=aarch64-linux-musl --sysroot=$SYSROOT -fuse-ld=lld -O2 -fPIE -pie"
LINK="-nostartfiles -nodefaultlibs -L$SYSROOT/usr/lib -L$SYSROOT/lib
      -Wl,-dynamic-linker,/opt/turnip/lib/ld-musl-aarch64.so.1 -Wl,-rpath,/opt/turnip/lib"
CRT_BEGIN="$SYSROOT/usr/lib/Scrt1.o $SYSROOT/usr/lib/crti.o"
CRT_END="$SYSROOT/usr/lib/libgcc_s.so.1 $SYSROOT/usr/lib/crtn.o"

# shellcheck disable=SC2086
$CLANG $TARGET -Wall -Wextra -Werror -I"$W/gen" $LINK \
    $CRT_BEGIN "$NM/linux-busybox/src/turnip_runner.c" -lvulkan -lc $CRT_END \
    -o "$W/turnip-runner"

SRCS="$NM/linux-busybox/src/nm_emit_bench.cpp"
for f in ib_writer emitter sysmem_3d gmem_a740 ubwc_a740 descriptors_a740; do
    SRCS="$SRCS $NM/cpp/pm4-a740/src/$f.cpp"
done
# shellcheck disable=SC2086
$CLANGXX $TARGET -std=c++20 -mno-outline-atomics -Wall -Wextra -Wno-missing-field-initializers \
    -nostdinc++ -isystem "$SYSROOT/usr/include/c++/$CXXV" \
    -isystem "$SYSROOT/usr/include/c++/$CXXV/aarch64-alpine-linux-musl" \
    -I"$NM/schema/include" -I"$NM/cpp/pm4-a740/include" \
    -I"$NM/cpp/pm4-a740/third_party/mesa-registers/generated" -DNM_PM4_ENABLE_A8XX=1 $LINK \
    $CRT_BEGIN $SRCS -lstdc++ -lc $CRT_END \
    -o "$W/nm-emit-bench"
ls -la "$W/turnip-runner" "$W/nm-emit-bench"
