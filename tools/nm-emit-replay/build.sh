#!/bin/sh
# SPDX-License-Identifier: BSD-2-Clause-Patent
# Build the host replay tool for driver emit-failure dumps against this checkout's pm4-a740.
# Output: tools/nm-emit-replay/out/replay_emit_dump (git-ignored build product).
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
NM=$(cd "$HERE/../.." && pwd)
P=$NM/cpp/pm4-a740
mkdir -p "$HERE/out"
c++ -std=c++20 -O1 -g -Wall -Wextra -Wno-missing-field-initializers \
  -I"$NM/schema/include" -I"$P/include" -I"$P/third_party/mesa-registers/generated" \
  "$P/src/ib_writer.cpp" "$P/src/emitter.cpp" "$P/src/emitter_a830.cpp" \
  "$P/src/sysmem_3d.cpp" "$P/src/sysmem_3d_a830.cpp" "$P/src/gmem_a740.cpp" "$P/src/gmem_a830.cpp" \
  "$P/src/ubwc_a740.cpp" "$P/src/ubwc_a830.cpp" "$P/src/descriptors_a740.cpp" "$P/src/descriptors_a830.cpp" \
  "$HERE/replay_emit_dump.cpp" \
  -o "$HERE/out/replay_emit_dump"
echo "built $HERE/out/replay_emit_dump"
