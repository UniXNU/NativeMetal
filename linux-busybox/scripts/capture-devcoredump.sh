#!/bin/sh
# SPDX-License-Identifier: BSD-2-Clause-Patent
# Contract 6 CAPTURE_DEV_COREDUMP helper:
# Collects /sys/class/devcoredump, /sys/kernel/debug/dri/*, dmesg, devfreq,
# thermal, and boot selftest into a checksummed directory + tar.gz archive.
# Prints JSON manifest to stdout with source_path, bytes, sha256, status.

CLEAR_DEVCD="${1:-0}"
DUMP_ROOT="${DUMP_ROOT:-/run/devcoredumps}"
DEVCD_DIR="${DEVCD_DIR:-/sys/class/devcoredump}"
DRI_DEBUG_DIR="${DRI_DEBUG_DIR:-/sys/kernel/debug/dri}"
DEVFREQ_DIR="${DEVFREQ_DIR:-/sys/class/devfreq}"
RUNTIME_DIR="${RUNTIME_DIR:-/run}"

TS="$(date -u +%Y%m%dT%H%M%SZ 2>/dev/null || awk '{printf "%.0f", $1}' /proc/uptime)"
BASE="$DUMP_ROOT/dump_${TS}_$$"
DATA_DIR="$BASE/files"
mkdir -p "$DATA_DIR"

ENTRIES=""
add_entry() {
    src="$1"
    rel="$2"
    st="$3"
    sz="$4"
    sha="$5"
    e="{\"source_path\":\"$src\",\"archive_path\":\"$rel\",\"status\":\"$st\",\"bytes\":$sz,\"sha256\":\"$sha\"}"
    if [ -z "$ENTRIES" ]; then
        ENTRIES="$e"
    else
        ENTRIES="$ENTRIES,$e"
    fi
}

capture_file() {
    src="$1"
    rel="$2"
    dst="$DATA_DIR/$rel"
    mkdir -p "$(dirname "$dst")"
    if [ ! -e "$src" ]; then
        add_entry "$src" "$rel" "missing" 0 ""
        return 0
    fi
    if [ ! -r "$src" ]; then
        add_entry "$src" "$rel" "permission_denied" 0 ""
        return 0
    fi
    if (command -v timeout >/dev/null 2>&1 && timeout 2 cat "$src" > "$dst" 2>/dev/null) || \
       (! command -v timeout >/dev/null 2>&1 && cat "$src" > "$dst" 2>/dev/null); then
        sz="$(wc -c < "$dst" | tr -d ' ')"
        sha="$(sha256sum "$dst" | awk '{print $1}')"
        add_entry "$src" "$rel" "ok" "${sz:-0}" "$sha"
    else
        rm -f "$dst"
        add_entry "$src" "$rel" "read_error" 0 ""
    fi
}

# 1) dmesg snapshot
DMESG_DST="$DATA_DIR/dmesg.txt"
if dmesg > "$DMESG_DST" 2>/dev/null; then
    DMESG_ST="ok"
else
    : > "$DMESG_DST"
    DMESG_ST="permission_denied"
fi
sz="$(wc -c < "$DMESG_DST" | tr -d ' ')"
sha="$(sha256sum "$DMESG_DST" | awk '{print $1}')"
add_entry "/dev/kmsg(dmesg)" "dmesg.txt" "$DMESG_ST" "${sz:-0}" "$sha"

# 2) /sys/class/devcoredump/devcd*
DEVCD_COUNT=0
for devcd in "$DEVCD_DIR"/devcd*; do
    [ -d "$devcd" ] || continue
    DEVCD_COUNT=$((DEVCD_COUNT + 1))
    name="$(basename "$devcd")"
    capture_file "$devcd/data" "devcoredump/${name}_data.bin"
    if [ -L "$devcd/failing_device" ]; then
        readlink "$devcd/failing_device" > "$DATA_DIR/devcoredump/${name}_failing_device.txt" 2>/dev/null || true
    fi
    if [ "$CLEAR_DEVCD" = "1" ] && [ -w "$devcd/data" ]; then
        echo 1 > "$devcd/data" 2>/dev/null || true
    fi
done

# 3) /sys/kernel/debug/dri/* (non-blocking snapshot nodes only; skip streaming FIFOs rd/hangrd)
for dri in "$DRI_DEBUG_DIR"/*; do
    [ -d "$dri" ] || continue
    dname="$(basename "$dri")"
    for item in gpu gem mm clients framebuffer state; do
        [ -e "$dri/$item" ] && capture_file "$dri/$item" "debugfs_dri_${dname}/${item}"
    done
done

# 4) runtime & devfreq
for f in "$RUNTIME_DIR/boot-selftest.json" "$RUNTIME_DIR/devfreq-thermal.json" "$RUNTIME_DIR/usb-gadget.log"; do
    [ -e "$f" ] && capture_file "$f" "runtime/$(basename "$f")"
done

for df in "$DEVFREQ_DIR"/*; do
    [ -d "$df" ] || continue
    b="$(basename "$df")"
    for p in cur_freq min_freq max_freq governor available_frequencies trans_stat; do
        [ -e "$df/$p" ] && capture_file "$df/$p" "devfreq/${b}/${p}"
    done
done

TAR_PATH="$BASE/devcoredump_bundle.tar.gz"
tar -czf "$TAR_PATH" -C "$DATA_DIR" . 2>/dev/null || true
TAR_BYTES="$(wc -c < "$TAR_PATH" 2>/dev/null | tr -d ' ')"
TAR_SHA="$(sha256sum "$TAR_PATH" 2>/dev/null | awk '{print $1}')"

MANIFEST="$BASE/manifest.json"
cat <<EOF > "$MANIFEST"
{
  "timestamp": "$TS",
  "bundle_path": "$TAR_PATH",
  "bundle_bytes": ${TAR_BYTES:-0},
  "bundle_sha256": "$TAR_SHA",
  "devcoredump_count": $DEVCD_COUNT,
  "cleared_devcd": $([ "$CLEAR_DEVCD" = "1" ] && echo true || echo false),
  "files": [$ENTRIES]
}
EOF

cat "$MANIFEST"
