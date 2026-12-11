#!/bin/sh
# SPDX-License-Identifier: BSD-2-Clause-Patent
# Isolated process launcher for upstream clean Turnip comparison tools.
# Enforces Blueprint Contract 6 / Doc 05: Turnip & Vulkan libraries reside ONLY
# under /opt/turnip/lib and are NEVER linked into /bin/pm4-runner or /lib.

TURNIP_ROOT="${TURNIP_ROOT:-/opt/turnip}"
ICD_JSON="${TURNIP_ICD_JSON:-$TURNIP_ROOT/icd/freedreno_icd.aarch64.json}"
LOADER="$TURNIP_ROOT/lib/ld-musl-aarch64.so.1"

if [ $# -lt 1 ]; then
    echo "Usage: $0 <binary> [args...]" >&2
    exit 2
fi

BIN="$1"
shift

export LD_LIBRARY_PATH="$TURNIP_ROOT/lib"
export VK_ICD_FILENAMES="$ICD_JSON"
export VK_DRIVER_FILES="$ICD_JSON"
export VK_LOADER_LAYERS_DISABLE="~all~"
export XDG_DATA_DIRS="$TURNIP_ROOT/share"
export XDG_CONFIG_DIRS="$TURNIP_ROOT/etc"

exec "$LOADER" --library-path "$TURNIP_ROOT/lib" "$BIN" "$@"
