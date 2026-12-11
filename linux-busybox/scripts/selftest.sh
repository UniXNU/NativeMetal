#!/bin/sh
# SPDX-License-Identifier: BSD-2-Clause-Patent
# Contract 6 boot self-check:
#   - Verify DRM driver == msm and /dev/dri/renderD128 exists
#   - Verify A740 firmware files (/lib/firmware/qcom/*) with distinct errors for
#     missing vs permission_denied vs version_mismatch
#   - Verify chip_id == 0x43050a01 via pm4-runner --probe-only (DRM_IOCTL_MSM_GET_PARAM)
#   - Check dmesg for GMU & zap shader startup health
# Emits: $OUT_JSON (default /run/boot-selftest.json) and $OUT_SUMMARY.

FW_MANIFEST="${FW_MANIFEST:-/etc/firmware.sha256}"
OUT_JSON="${OUT_JSON:-/run/boot-selftest.json}"
OUT_SUMMARY="${OUT_SUMMARY:-/run/boot-selftest.summary}"
RENDER_NODE="${RENDER_NODE:-/dev/dri/renderD128}"
DRM_SYSFS_DRIVER="${DRM_SYSFS_DRIVER:-/sys/class/drm/renderD128/device/driver}"
PM4_RUNNER="${PM4_RUNNER:-/bin/pm4-runner}"
TURNIP_ROOT="${TURNIP_ROOT:-/opt/turnip}"
WAIT_STEPS="${WAIT_STEPS:-100}"
SKIP_HW_PROBE="${SKIP_HW_PROBE:-0}"
EXPECTED_CHIP_ID="0x43050a01"

OVERALL_OK=1
FW_JSON=""
FW_STATUS="ok"

# 1) Firmware verification (explicitly separating missing / permission_denied / version_mismatch)
if [ ! -f "$FW_MANIFEST" ]; then
    FW_STATUS="manifest_missing"
    OVERALL_OK=0
else
    while read -r expected_sha fw_path; do
        [ -z "$expected_sha" ] && continue
        case "$expected_sha" in \#*) continue ;; esac
        status="ok"
        actual_sha=""
        bytes=0
        if [ ! -e "$fw_path" ]; then
            status="missing"
            FW_STATUS="error"
            OVERALL_OK=0
        elif [ ! -r "$fw_path" ]; then
            status="permission_denied"
            FW_STATUS="error"
            OVERALL_OK=0
        else
            bytes="$(wc -c < "$fw_path" 2>/dev/null | tr -d ' ')"
            actual_sha="$(sha256sum "$fw_path" 2>/dev/null | awk '{print $1}')"
            if [ "$actual_sha" != "$expected_sha" ]; then
                status="version_mismatch"
                FW_STATUS="error"
                OVERALL_OK=0
            fi
        fi
        entry="{\"path\":\"$fw_path\",\"status\":\"$status\",\"bytes\":${bytes:-0},\"expected_sha256\":\"$expected_sha\",\"actual_sha256\":\"$actual_sha\"}"
        if [ -z "$FW_JSON" ]; then
            FW_JSON="$entry"
        else
            FW_JSON="$FW_JSON,$entry"
        fi
    done < "$FW_MANIFEST"
fi

RENDER_NODE_STATUS="not_tested"
DRM_DRIVER="unknown"
PROBE_JSON="{}"
CHIP_ID="unknown"
CHIP_MATCH="false"
GMU_STATUS="not_tested"

if [ "$SKIP_HW_PROBE" != "1" ]; then
    # 2) Wait for /dev/dri/renderD128
    i=0
    while [ "$i" -lt "$WAIT_STEPS" ]; do
        [ -c "$RENDER_NODE" ] && break
        sleep 0.1
        i=$((i + 1))
    done

    RENDER_NODE_STATUS="missing"
    if [ -c "$RENDER_NODE" ]; then
        if [ -r "$RENDER_NODE" ] && [ -w "$RENDER_NODE" ]; then
            RENDER_NODE_STATUS="ok"
        else
            RENDER_NODE_STATUS="permission_denied"
            OVERALL_OK=0
        fi
        if [ -L "$DRM_SYSFS_DRIVER" ]; then
            DRM_DRIVER="$(basename "$(readlink "$DRM_SYSFS_DRIVER")")"
        fi
    else
        OVERALL_OK=0
    fi

    case "$DRM_DRIVER" in
        msm|adreno) ;;
        *) OVERALL_OK=0 ;;
    esac

    # 3) Probe GPU via static pm4-runner --probe-only (DRM_IOCTL_MSM_GET_PARAM)
    if [ "$RENDER_NODE_STATUS" = "ok" ] && [ -x "$PM4_RUNNER" ]; then
        PROBE_OUT="$("$PM4_RUNNER" --probe-only "$RENDER_NODE" 2>/run/pm4-probe.err)"
        PROBE_RC=$?
        if [ "$PROBE_RC" -eq 0 ] && [ -n "$PROBE_OUT" ]; then
            PROBE_JSON="$PROBE_OUT"
            CHIP_ID="$(printf '%s' "$PROBE_OUT" | sed -n 's/.*"chip_id_hex":"\([^"]*\)".*/\1/p')"
            PROBE_DRV="$(printf '%s' "$PROBE_OUT" | sed -n 's/.*"drm_driver":"\([^"]*\)".*/\1/p')"
            if [ -n "$PROBE_DRV" ]; then
                DRM_DRIVER="$PROBE_DRV"
            fi
            if [ "$DRM_DRIVER" != "msm" ]; then
                OVERALL_OK=0
            fi
            case "$CHIP_ID" in
                "$EXPECTED_CHIP_ID"|0x*43050a01)
                    CHIP_MATCH="true"
                    ;;
                *)
                    OVERALL_OK=0
                    ;;
            esac
        else
            OVERALL_OK=0
        fi
    else
        OVERALL_OK=0
    fi

    # 4) Inspect dmesg for GMU / zap shader / firmware errors
    DMESG_TMP="${DMESG_TMP:-/run/boot-dmesg.txt}"
    dmesg > "$DMESG_TMP" 2>/dev/null || : > "$DMESG_TMP"

    GMU_STATUS="unknown"
    if grep -qiE "a6xx_gmu|gmu.*firmware|gmu.*start|adreno.*gmu" "$DMESG_TMP"; then
        GMU_STATUS="seen"
    fi
    if grep -qiE "gmu.*fail|gmu.*timeout|zap.*fail|Direct firmware load for qcom.*failed|failed to load.*a740|failed to load.*gmu" "$DMESG_TMP"; then
        GMU_STATUS="error"
        OVERALL_OK=0
    elif [ "$CHIP_MATCH" = "true" ]; then
        GMU_STATUS="healthy"
    fi
fi

# Check isolated /opt/turnip presence (must NOT be in /lib or /usr/lib)
TURNIP_ISOLATED="false"
if [ -x "$TURNIP_ROOT/run-turnip.sh" ] && [ -f "$TURNIP_ROOT/lib/libvulkan_freedreno.so" ] && [ ! -e /lib/libvulkan_freedreno.so ] && [ ! -e /usr/lib/libvulkan_freedreno.so ]; then
    TURNIP_ISOLATED="true"
fi

PASS_BOOL="false"
[ "$OVERALL_OK" -eq 1 ] && PASS_BOOL="true"

mkdir -p "$(dirname "$OUT_JSON")" "$(dirname "$OUT_SUMMARY")"
cat <<EOF > "$OUT_JSON"
{
  "overall_pass": $PASS_BOOL,
  "expected_chip_id": "$EXPECTED_CHIP_ID",
  "observed_chip_id": "$CHIP_ID",
  "chip_id_match": $CHIP_MATCH,
  "drm_driver": "$DRM_DRIVER",
  "render_node_status": "$RENDER_NODE_STATUS",
  "gmu_status": "$GMU_STATUS",
  "firmware_status": "$FW_STATUS",
  "firmware_files": [$FW_JSON],
  "turnip_isolated": $TURNIP_ISOLATED,
  "drm_msm_probe": $PROBE_JSON
}
EOF

cat <<EOF > "$OUT_SUMMARY"
SELFTEST: overall_pass=$PASS_BOOL | drm=$DRM_DRIVER ($RENDER_NODE_STATUS) | chip_id=$CHIP_ID (expect $EXPECTED_CHIP_ID)
FIRMWARE: status=$FW_STATUS | GMU=$GMU_STATUS | turnip_isolated=$TURNIP_ISOLATED
EOF

[ "$OVERALL_OK" -eq 1 ]
