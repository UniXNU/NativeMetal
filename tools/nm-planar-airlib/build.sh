#!/bin/sh
# SPDX-License-Identifier: BSD-2-Clause-Patent
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
tool=$(mktemp -d)
trap 'rm -rf "$tool"' EXIT
xcrun clang -fobjc-arc -framework Foundation -framework Metal "$root/tools/nm-planar-airlib/nm_planar_airlib.m" -o "$tool/airlib"
"$tool/airlib" "$root/objc/NativeAdrenoMetalV2/planar/planar_transfer.metal" \
    "$root/objc/NativeAdrenoMetalV2/planar/NativeMetalPlanarAir.h"
