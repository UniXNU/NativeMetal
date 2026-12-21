#!/bin/sh
# SPDX-License-Identifier: BSD-2-Clause-Patent
# Build the host replay tool for driver emit-failure dumps against this checkout's pm4-a740.
# Output: tools/nm-emit-replay/out/replay_emit_dump (git-ignored build product).
# Built with A8XX enabled like the shipped macOS bundle, so Adreno 830 dumps replay; extra compiler
# flags (e.g. -fsanitize=address,undefined) can be passed as arguments.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
NM=$(cd "$HERE/../.." && pwd)
P=$NM/cpp/pm4-a740
mkdir -p "$HERE/out"
c++ -std=c++20 -O1 -g -Wall -Wextra -Wno-missing-field-initializers -DNM_PM4_ENABLE_A8XX=1 "$@" \
  -I"$NM/schema/include" -I"$P/include" -I"$P/third_party/mesa-registers/generated" \
  "$P/src/ib_writer.cpp" "$P/src/emitter.cpp" "$P/src/sysmem_3d.cpp" "$P/src/gmem_a740.cpp" \
  "$P/src/ubwc_a740.cpp" "$P/src/descriptors_a740.cpp" "$HERE/replay_emit_dump.cpp" \
  -o "$HERE/out/replay_emit_dump"
echo "built $HERE/out/replay_emit_dump"
