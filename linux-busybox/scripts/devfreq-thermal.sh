#!/bin/sh
# SPDX-License-Identifier: BSD-2-Clause-Patent
# Step 3 of Contract 6: Record (and optionally pin) Adreno devfreq OPP & thermal baseline.
# Optional arg $1: target frequency in Hz (e.g. 680000000) to pin via userspace governor.

TARGET_OPP_HZ="${1:-}"
OUT_JSON="${OUT_JSON:-/run/devfreq-thermal.json}"

GPU_DEVFREQ=""
for d in /sys/class/devfreq/*3d00000* /sys/class/devfreq/*gpu*; do
    [ -d "$d" ] || continue
    GPU_DEVFREQ="$d"
    break
done

PIN_RESULT="not_requested"
if [ -n "$GPU_DEVFREQ" ] && [ -n "$TARGET_OPP_HZ" ]; then
    if [ -w "$GPU_DEVFREQ/governor" ] && echo "userspace" > "$GPU_DEVFREQ/governor" 2>/dev/null; then
        if [ -w "$GPU_DEVFREQ/userspace/set_freq" ] && echo "$TARGET_OPP_HZ" > "$GPU_DEVFREQ/userspace/set_freq" 2>/dev/null; then
            PIN_RESULT="pinned_userspace"
        elif [ -w "$GPU_DEVFREQ/min_freq" ] && [ -w "$GPU_DEVFREQ/max_freq" ]; then
            echo "$TARGET_OPP_HZ" > "$GPU_DEVFREQ/min_freq" 2>/dev/null || true
            echo "$TARGET_OPP_HZ" > "$GPU_DEVFREQ/max_freq" 2>/dev/null || true
            PIN_RESULT="pinned_minmax"
        else
            PIN_RESULT="pin_failed"
        fi
    else
        PIN_RESULT="governor_write_failed"
    fi
fi

rd() { [ -r "$1" ] && tr -d '\r\n' < "$1" 2>/dev/null || echo ""; }

DF_NAME=""
DF_GOV=""
DF_CUR=""
DF_MIN=""
DF_MAX=""
DF_AVAIL=""
if [ -n "$GPU_DEVFREQ" ]; then
    DF_NAME="$(basename "$GPU_DEVFREQ")"
    DF_GOV="$(rd "$GPU_DEVFREQ/governor")"
    DF_CUR="$(rd "$GPU_DEVFREQ/cur_freq")"
    DF_MIN="$(rd "$GPU_DEVFREQ/min_freq")"
    DF_MAX="$(rd "$GPU_DEVFREQ/max_freq")"
    DF_AVAIL="$(rd "$GPU_DEVFREQ/available_frequencies")"
fi

THERMAL_ENTRIES=""
for tz in /sys/class/thermal/thermal_zone*; do
    [ -d "$tz" ] || continue
    zname="$(basename "$tz")"
    ztype="$(rd "$tz/type")"
    ztemp="$(rd "$tz/temp")"
    case "$ztemp" in
        ''|*[!0-9-]*) ztemp="null" ;;
    esac
    e="{\"zone\":\"$zname\",\"type\":\"$ztype\",\"temp_mc\":$ztemp}"
    if [ -z "$THERMAL_ENTRIES" ]; then
        THERMAL_ENTRIES="$e"
    else
        THERMAL_ENTRIES="$THERMAL_ENTRIES,$e"
    fi
done

mkdir -p "$(dirname "$OUT_JSON")"
cat <<EOF > "$OUT_JSON"
{
  "gpu_devfreq_path": "$GPU_DEVFREQ",
  "gpu_devfreq_name": "$DF_NAME",
  "governor": "$DF_GOV",
  "cur_freq_hz": "${DF_CUR}",
  "min_freq_hz": "${DF_MIN}",
  "max_freq_hz": "${DF_MAX}",
  "available_frequencies_hz": "${DF_AVAIL}",
  "requested_pin_hz": "${TARGET_OPP_HZ}",
  "pin_result": "$PIN_RESULT",
  "thermal_zones": [$THERMAL_ENTRIES]
}
EOF
