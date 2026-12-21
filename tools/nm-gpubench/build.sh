#!/bin/sh
# SPDX-License-Identifier: BSD-2-Clause-Patent
# Build nm-gpubench and ad-hoc sign it with 4 KiB code pages (needed on the tablet).
#   ARCH=arm64e (default; for the tablet)  ARCH=arm64 (for running on an ordinary Mac)
#   MACOSX_MIN=15.0 (default deployment target)
# Output: tools/nm-gpubench/out/nm-gpubench (git-ignored build product).
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
ARCH=${ARCH:-arm64e}
MACOSX_MIN=${MACOSX_MIN:-15.0}
OUT="$HERE/out"
BIN="$OUT/nm-gpubench"
mkdir -p "$OUT"
clang++ -std=c++20 -fobjc-arc -O2 -Wall -Wextra -Werror \
  -arch "$ARCH" -mmacosx-version-min="$MACOSX_MIN" \
  -framework Foundation -framework Metal -framework IOKit \
  "$HERE/nm_gpubench.mm" -o "$BIN"
codesign --force --sign - --pagesize 4096 --identifier org.unixnu.nmgpubench "$BIN"
echo "built $BIN ($ARCH)"
