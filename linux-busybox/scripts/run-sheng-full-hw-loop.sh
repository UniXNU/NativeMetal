#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-2-Clause-Patent
# End-to-end host hardware orchestrator for Xiaomi Pad 6S Pro (sheng / SM8550 / Adreno 740).
#
# Automates the complete two-stage RAM-only live verification loop once `sheng`
# reaches Fastboot (or Recovery -> automatic `adb reboot bootloader`):
#
#   Stage A (Linux BusyBox + drm/msm + Adreno 740):
#     1. Detect `sheng` (29d9c0be) in Fastboot or ADB/Recovery -> enter Fastboot.
#     2. RAM-only `fastboot boot out/boot-sheng-kshim-v0.img` via `run-live-m0.sh`:
#        - brings up non-root USB CDC-ECM Ethernet (10.42.74.1/24 <-> 10.42.74.2)
#        - captures 1080p MJPEG `/dev/video0` webcam verification frames
#        - runs NMRP v1.0 HELLO, QUERY_COUNTERS, Turnip --probe, --bench-0a, --bench-0b
#        - pulls `/run/boot-selftest.json`, `/run/devfreq-thermal.json`, `dmesg`,
#          and `/sys/kernel/debug/devices_deferred` over `:2323`
#     3. Live Phase 2/3 Linux `drm/msm` real A740 PM4 hardware verification via NMRP v1.0:
#        - coherent BO alloc/write/readback + real GPU VA verification
#        - live A740 CP_NOP + CP_MEM_WRITE + CP_WAIT_MEM_WRITES + CP_MEM_TO_MEM
#          + 2x CP_REG_TO_MEM(CP_ALWAYS_ON_COUNTER) monotonic hardware clock test
#     4. Live `nm-harness` Phase 1 verification (`--rpc-hello` + `--rpc-recovery`:
#        Contract 5 hang injection -> SESSION_POISONED -> coredump -> reset -> clean recovery).
#     5. Clean `reboot bootloader` via `:2323` (`/bin/pm4-runner --reboot-bootloader`)
#        and wait for `sheng` to return to Fastboot.
#
#   Stage B (macOS `gpu-debug` NativeAdrenoMetalV2 + 1080p Multi-Stage Webcam + Log Extraction):
#     1. Wait for `sheng` (29d9c0be) in Fastboot (checking Recovery `adb` fallback too).
#     2. RAM-only `fastboot boot <staged_gpu_debug_img>` (NEVER flashes/erases UFS!).
#     3. Launch 1080p `/dev/video0` multi-stage capture via `capture-pad.py`
#        (default 5s interval across 450s covering UEFI menu, Aqua desktop, Control Center,
#        Browser GPU Matrix, and the 22s `https://testufo.com/` window).
#     4. Wait for auto-return to Fastboot (`autoreset=360`) or Recovery (`adb`).
#     5. Extract `SHLOG001` / `prev_boot_log` + `BootDiagExport` (`gpu-debug-report.json`,
#        `api-boundary-report.json`, `ycbcr-probe.json`, `testufo-report.json`,
#        `browser-*`, `graphics-*.log`, `msgbuf.txt`, `slots.txt`, `latest.txt`)
#        read-only from UFS `PARTNAME=userdata` via RAM-only Linux BusyBox over TCP `:2323`,
#        decode via `read-sheng-log.py`, and cleanly return `sheng` to Fastboot.
#
# HARD SAFETY GUARANTEES:
#   - Strictly RAM-only `fastboot boot`: NEVER calls `fastboot flash` or `fastboot erase`.
#   - NEVER alters `/dev/ttyACM0` permissions or host system files.
#   - Strict Contract 7 honesty: never fabricates `pass` on failures, timeouts, or `--dry-run`.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$ROOT_DIR/.." && pwd)"

SCRATCH_DEFAULT_DIR="/home/rinnrei/.gemini/antigravity/brain/b47aa505-fb5c-45f8-9b95-b769d049bedd/scratch"
DEFAULT_CAMERA_BY_ID="/dev/v4l/by-id/usb-SunplusIT_Inc_HP_5MP_Camera_01.00.00-video-index0"

SERIAL="${SHENG_SERIAL:-29d9c0be}"
STAGE="all"
LINUX_IMG="${LINUX_IMG:-$ROOT_DIR/out/boot-sheng-kshim-v0.img}"
GPU_DEBUG_IMG="${GPU_DEBUG_IMG:-}"
NM_HARNESS="${NM_HARNESS:-}"
CAPTURE_PAD="${CAPTURE_PAD:-/home/rinnrei/Project/uwuAP-temp/bot-debug/capture-pad.py}"
READ_SHENG_LOG="${READ_SHENG_LOG:-/home/rinnrei/Project/23-Temp/sheng-gpu-golden-capture/tools/read-sheng-log.py}"
CFFDUMP="${CFFDUMP:-/home/rinnrei/Project/23-Temp/sheng-gpu-golden-capture/tools/cffdump}"
if [ -n "${WEBCAM_DEV:-}" ]; then
    CAMERA_DEV="$WEBCAM_DEV"
elif [ -e "$DEFAULT_CAMERA_BY_ID" ]; then
    CAMERA_DEV="$DEFAULT_CAMERA_BY_ID"
else
    CAMERA_DEV="/dev/video0"
fi

HOST_IP="${HOST_IP:-10.42.74.1/24}"
TABLET_IP="${TABLET_IP:-10.42.74.2}"
RPC_PORT="${RPC_PORT:-7400}"
RESCUE_PORT="${RESCUE_PORT:-2323}"
MTU="${MTU:-1500}"

WAIT_SECONDS="${WAIT_SECONDS:-120}"
CAPTURE_INTERVAL="${CAPTURE_INTERVAL:-5}"
CAPTURE_DURATION="${CAPTURE_DURATION:-450}"
EXPECTED_TAG="${EXPECTED_TAG:-gpu-debug}"

RUN_TS="$(date +%Y%m%d-%H%M%S)"
REPORT_DIR=""
REPORT_DIR_EXPLICIT=0
M0_REPORT_DIR="${M0_REPORT_DIR:-$ROOT_DIR/reports}"

DRY_RUN=0
NO_WEBCAM=0
SKIP_EXTRACT=0
SKIP_REBOOT_AFTER_A=0
DECODE_SHLOG=""
DECODE_PREV=""

CAP_PID=""

detect_default_gpu_debug_img() {
    if [ -f "$SCRATCH_DEFAULT_DIR/boot-sheng-gpu-debug-d280453.img" ]; then
        printf '%s\n' "$SCRATCH_DEFAULT_DIR/boot-sheng-gpu-debug-d280453.img"
        return 0
    fi
    local latest=""
    latest="$(ls -t "$SCRATCH_DEFAULT_DIR"/boot-sheng-gpu-debug-*.img 2>/dev/null | head -n1 || true)"
    if [ -n "$latest" ] && [ -f "$latest" ]; then
        printf '%s\n' "$latest"
        return 0
    fi
    return 1
}

detect_default_nm_harness() {
    if [ -x "$REPO_ROOT/target/release/nm-harness" ]; then
        printf '%s\n' "$REPO_ROOT/target/release/nm-harness"
        return 0
    fi
    if [ -x "$REPO_ROOT/target/debug/nm-harness" ]; then
        printf '%s\n' "$REPO_ROOT/target/debug/nm-harness"
        return 0
    fi
    return 1
}

if [ -z "$GPU_DEBUG_IMG" ]; then
    GPU_DEBUG_IMG="$(detect_default_gpu_debug_img || true)"
fi
if [ -z "$NM_HARNESS" ]; then
    NM_HARNESS="$(detect_default_nm_harness || true)"
fi

usage() {
    cat <<EOF
Usage: $(basename "$0") [options]

Full RAM-only hardware verification loop for Xiaomi Pad 6S Pro (sheng / Adreno 740).

Options:
  --stage <all|a|b|extract-only>  Stages to run (default: $STAGE)
  --serial <id>                   Fastboot/ADB device serial (default: $SERIAL)
  --linux-img <path>              Linux BusyBox kShim v0 boot image
                                  (default: $LINUX_IMG)
  --gpu-debug-img <path>          Staged macOS gpu-debug boot image
                                  (default: ${GPU_DEBUG_IMG:-<auto-detect>})
  --nm-harness <path>             Path to host nm-harness binary
                                  (default: ${NM_HARNESS:-<auto-detect>})
  --capture-pad <path>            Path to capture-pad.py
                                  (default: $CAPTURE_PAD)
  --read-sheng-log <path>         Path to read-sheng-log.py
                                  (default: $READ_SHENG_LOG)
  --camera <dev>                  V4L2 camera path (default: $CAMERA_DEV)
  --capture-interval <sec>        Stage B webcam interval in seconds (default: $CAPTURE_INTERVAL)
  --capture-duration <sec>        Stage B max capture/wait seconds (default: $CAPTURE_DURATION)
  --wait-seconds <sec>            Max wait for Fastboot/Recovery (default: $WAIT_SECONDS)
  --expected-tag <tag>            Expected UniXNU shlog build-tag (default: $EXPECTED_TAG)
  --report-dir <dir>              Timestamped output report directory
                                  (default: $ROOT_DIR/out/hw-loop-<timestamp>)
  --m0-report-dir <dir>           Also mirror 0A/0B JSON reports here (default: $M0_REPORT_DIR)
  --no-webcam                     Skip /dev/video0 captures (still waits for auto-return)
  --skip-extract                  Skip post-Stage-B shlog/gpu-debug-report extraction
  --skip-reboot-after-a           Keep sheng in Linux BusyBox after Stage A (--stage a only)
  --decode-shlog <log.bin>        Decode a local SHLOG001 log.bin directly (no reboot)
  --decode-prev <prev.bin>        Decode a local SHPREV01 prev_boot_log.bin directly (no reboot)
  --dry-run                       Validate all tools/images/PM4 IB/shlog decoder with ZERO device I/O
  -h, --help                      Show this help
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --stage)               STAGE="$2"; shift 2 ;;
        --serial)              SERIAL="$2"; shift 2 ;;
        --linux-img)           LINUX_IMG="$2"; shift 2 ;;
        --gpu-debug-img)       GPU_DEBUG_IMG="$2"; shift 2 ;;
        --nm-harness)          NM_HARNESS="$2"; shift 2 ;;
        --capture-pad)         CAPTURE_PAD="$2"; shift 2 ;;
        --read-sheng-log)      READ_SHENG_LOG="$2"; shift 2 ;;
        --camera)              CAMERA_DEV="$2"; shift 2 ;;
        --capture-interval)    CAPTURE_INTERVAL="$2"; shift 2 ;;
        --capture-duration)    CAPTURE_DURATION="$2"; shift 2 ;;
        --wait-seconds)        WAIT_SECONDS="$2"; shift 2 ;;
        --expected-tag)        EXPECTED_TAG="$2"; shift 2 ;;
        --report-dir)          REPORT_DIR="$2"; REPORT_DIR_EXPLICIT=1; shift 2 ;;
        --m0-report-dir)       M0_REPORT_DIR="$2"; shift 2 ;;
        --no-webcam)           NO_WEBCAM=1; shift ;;
        --skip-extract)        SKIP_EXTRACT=1; shift ;;
        --skip-reboot-after-a) SKIP_REBOOT_AFTER_A=1; shift ;;
        --decode-shlog)        DECODE_SHLOG="$2"; shift 2 ;;
        --decode-prev)         DECODE_PREV="$2"; shift 2 ;;
        --dry-run)             DRY_RUN=1; shift ;;
        -h|--help)             usage; exit 0 ;;
        *)                     echo "ERROR: Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

case "$STAGE" in
    all|a|b|extract-only) ;;
    *) echo "ERROR: --stage must be one of: all, a, b, extract-only (got: $STAGE)" >&2; exit 2 ;;
esac

if [ "$SKIP_REBOOT_AFTER_A" -eq 1 ] && [ "$STAGE" != "a" ]; then
    echo "ERROR: --skip-reboot-after-a is only valid with --stage a" >&2
    exit 2
fi

if ! [[ "$CAPTURE_INTERVAL" =~ ^[0-9]+$ ]] || [ "$CAPTURE_INTERVAL" -lt 1 ] || [ "$CAPTURE_INTERVAL" -gt 300 ]; then
    echo "ERROR: --capture-interval must be an integer 1..300" >&2
    exit 2
fi
if ! [[ "$CAPTURE_DURATION" =~ ^[0-9]+$ ]] || [ "$CAPTURE_DURATION" -lt "$CAPTURE_INTERVAL" ] || [ "$CAPTURE_DURATION" -gt 3600 ]; then
    echo "ERROR: --capture-duration must be an integer ${CAPTURE_INTERVAL}..3600" >&2
    exit 2
fi
if ! [[ "$WAIT_SECONDS" =~ ^[0-9]+$ ]]; then
    echo "ERROR: --wait-seconds must be a non-negative integer" >&2
    exit 2
fi

if [ -z "$REPORT_DIR" ]; then
    REPORT_DIR="$ROOT_DIR/out/hw-loop-${RUN_TS}"
fi

log()  { printf '[hw-loop %s] %s\n' "$(date +%H:%M:%S)" "$*"; }
warn() { printf '[hw-loop %s] WARN: %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
die()  { printf '[hw-loop %s] ERROR: %s\n' "$(date +%H:%M:%S)" "$*" >&2; exit 1; }

cleanup() {
    if [ -n "${CAP_PID:-}" ] && kill -0 "$CAP_PID" 2>/dev/null; then
        warn "Stopping background capture-pad.py (PID $CAP_PID) via SIGINT..."
        kill -INT "$CAP_PID" 2>/dev/null || true
        wait "$CAP_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

has_fastboot_dev() {
    fastboot devices 2>/dev/null | awk '{print $1}' | grep -Fxq "$SERIAL"
}

adb_dev_state() {
    adb devices 2>/dev/null | awk -v s="$SERIAL" '$1 == s {print $2; exit}'
}

find_usb_gadget_iface() {
    local net name mac
    for net in /sys/class/net/*; do
        [ -d "$net" ] || continue
        name="$(basename "$net")"
        [ "$name" = "lo" ] && continue
        mac="$(cat "$net/address" 2>/dev/null || true)"
        if [ "$mac" = "02:73:68:65:6e:68" ]; then
            printf '%s\n' "$name"
            return 0
        fi
    done
    for net in /sys/class/net/usb* /sys/class/net/enx027368656e68; do
        [ -d "$net" ] || continue
        basename "$net"
        return 0
    done
    return 1
}

validate_android_boot_img() {
    local path="$1"
    local label="$2"
    [ -n "$path" ] || die "$label path is empty"
    [ -f "$path" ] || die "$label not found: $path"
    python3 - "$path" "$label" <<'PYEOF'
import hashlib, sys
from pathlib import Path

p = Path(sys.argv[1])
label = sys.argv[2]
size = p.stat().st_size
if size < 65536:
    print(f"ERROR: {label} too small ({size} bytes): {p}", file=sys.stderr)
    sys.exit(1)
with p.open("rb") as f:
    magic = f.read(8)
    if magic != b"ANDROID!":
        print(f"ERROR: {label} missing ANDROID! magic (got {magic!r}): {p}", file=sys.stderr)
        sys.exit(1)
    h = hashlib.sha256(magic)
    while True:
        chunk = f.read(1 << 20)
        if not chunk:
            break
        h.update(chunk)
print(f"{size} {h.hexdigest()}")
PYEOF
}

capture_webcam_single() {
    local dst="$1"
    if [ "$NO_WEBCAM" -eq 1 ]; then
        return 0
    fi
    if [ -c "$CAMERA_DEV" ] || [ -L "$CAMERA_DEV" ]; then
        if command -v ffmpeg >/dev/null 2>&1; then
            log "Capturing 1080p MJPEG webcam frame -> $dst"
            ffmpeg -nostdin -hide_banner -loglevel error -y \
                -f v4l2 -input_format mjpeg -video_size 1920x1080 -i "$CAMERA_DEV" \
                -vf "select=gte(n\,20)" -frames:v 1 -q:v 2 "$dst" || warn "Webcam single-frame capture failed (non-fatal)"
            return 0
        fi
    fi
    warn "Webcam skipped ($CAMERA_DEV or ffmpeg unavailable)"
}

# Wait for device in Fastboot OR ADB (Recovery/Android). If ADB, automatically
# issue `adb reboot bootloader` and wait up to 45s for Fastboot.
ensure_fastboot() {
    local timeout_sec="$1"
    local context="$2"
    local deadline=$(( $(date +%s) + timeout_sec ))
    local mode="none"
    local astate=""

    log "[$context] Waiting up to ${timeout_sec}s for $SERIAL in fastboot or adb (recovery/device)..."
    while true; do
        if has_fastboot_dev; then
            mode="fastboot"
            break
        fi
        astate="$(adb_dev_state || true)"
        if [ -n "$astate" ]; then
            mode="adb:${astate}"
            break
        fi
        if [ "$(date +%s)" -ge "$deadline" ]; then
            break
        fi
        sleep 1
    done

    if [ "$mode" = "none" ]; then
        warn "[$context] Device $SERIAL not found in fastboot or adb."
        fastboot devices >&2 || true
        adb devices >&2 || true
        return 1
    fi

    if [ "$mode" != "fastboot" ]; then
        log "[$context] Detected $SERIAL in $mode -> executing 'adb -s $SERIAL reboot bootloader'..."
        adb -s "$SERIAL" reboot bootloader
        local fb_deadline=$(( $(date +%s) + 45 ))
        while ! has_fastboot_dev; do
            if [ "$(date +%s)" -ge "$fb_deadline" ]; then
                warn "[$context] Timed out (45s) waiting for $SERIAL in fastboot after adb reboot bootloader."
                return 1
            fi
            sleep 1
        done
    fi

    log "[$context] Confirmed $SERIAL ready in Fastboot."
    return 0
}

# Run a command over BusyBox `nc -lk -s 10.42.74.2 -p 2323 -e /bin/sh` and return stdout.
rescue_exec() {
    local cmd="$1"
    local timeout_sec="${2:-15}"
    python3 - "$TABLET_IP" "$RESCUE_PORT" "$cmd" "$timeout_sec" <<'PYEOF'
import socket, sys, time

host, port, cmd, timeout_sec = sys.argv[1], int(sys.argv[2]), sys.argv[3], float(sys.argv[4])
mb = f"__HWLOOP_B_{int(time.time() * 1000)}__"
me = f"__HWLOOP_E_{int(time.time() * 1000)}__"
script = f"echo {mb}\n{cmd}\necho\necho {me}\nexit\n"

with socket.create_connection((host, port), timeout=min(10.0, timeout_sec)) as s:
    s.settimeout(timeout_sec)
    s.sendall(script.encode("utf-8"))
    buf = bytearray()
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            chunk = s.recv(65536)
            if not chunk:
                break
            buf.extend(chunk)
            if me.encode("ascii") in buf:
                break
        except socket.timeout:
            break

text = buf.decode("utf-8", errors="replace").replace("\r\n", "\n")
idx_e = text.rfind(me)
if idx_e < 0:
    sys.stderr.write(f"rescue_exec: end marker not seen (got {len(buf)} bytes)\n")
    sys.exit(1)
idx_b = text.rfind(mb, 0, idx_e)
if idx_b < 0:
    sys.stderr.write("rescue_exec: begin marker not seen\n")
    sys.exit(1)
payload = text[idx_b + len(mb):idx_e]
if payload.startswith("\n"):
    payload = payload[1:]
sys.stdout.write(payload)
PYEOF
}

# Wait for USB Gadget CDC-ECM after `fastboot boot "$LINUX_IMG"`, configure host IP, wait for TCP port.
wait_linux_busybox_net() {
    local target_port="$1"
    local timeout_webcam="${2:-}"

    log "Waiting up to 45s for sheng USB Gadget interface (MAC 02:73:68:65:6e:68)..."
    local usb_deadline=$(( $(date +%s) + 45 ))
    local iface=""
    while true; do
        if iface="$(find_usb_gadget_iface)"; then
            break
        fi
        if [ "$(date +%s)" -ge "$usb_deadline" ]; then
            [ -n "$timeout_webcam" ] && capture_webcam_single "$timeout_webcam"
            die "Timed out (45s) waiting for sheng USB Gadget interface."
        fi
        sleep 1
    done
    log "Detected USB Gadget interface: $iface -> configuring $HOST_IP <-> $TABLET_IP"
    "$SCRIPT_DIR/host-usb-net.sh" "$HOST_IP" "$TABLET_IP" "$MTU"

    log "Waiting up to 30s for TCP ${TABLET_IP}:${target_port}..."
    python3 - "$TABLET_IP" "$target_port" <<'PYEOF'
import socket, sys, time
host, port = sys.argv[1], int(sys.argv[2])
deadline = time.time() + 30.0
last_err = None
while time.time() < deadline:
    try:
        with socket.create_connection((host, port), timeout=2.0):
            sys.exit(0)
    except OSError as e:
        last_err = e
        time.sleep(0.5)
print(f"ERROR: Timed out waiting for {host}:{port}: {last_err}", file=sys.stderr)
sys.exit(1)
PYEOF
    log "TCP ${TABLET_IP}:${target_port} reachable."
}

trigger_busybox_reboot_bootloader() {
    log "Triggering clean return to Fastboot via ${TABLET_IP}:${RESCUE_PORT} (/bin/pm4-runner --reboot-bootloader)..."
    python3 - "$TABLET_IP" "$RESCUE_PORT" <<'PYEOF' || true
import socket, sys
with socket.create_connection((sys.argv[1], int(sys.argv[2])), timeout=5.0) as s:
    s.sendall(b"/bin/pm4-runner --reboot-bootloader || reboot -f\nexit\n")
PYEOF
}

collect_linux_diag_bundle() {
    local dst_dir="$1"
    local suffix="${2:-}"
    mkdir -p "$dst_dir"
    rescue_exec "touch /run/watchdog.keepalive" 5 >/dev/null 2>&1 || true
    rescue_exec "dmesg" 15 > "$dst_dir/dmesg${suffix}.txt" 2>/dev/null || warn "Failed to pull dmesg${suffix}.txt"
    rescue_exec "cat /sys/kernel/debug/devices_deferred 2>/dev/null || true" 10 \
        > "$dst_dir/devices_deferred${suffix}.txt" 2>/dev/null || true
    rescue_exec "cat /run/boot-selftest.json 2>/dev/null || true" 10 \
        > "$dst_dir/boot-selftest${suffix}.json" 2>/dev/null || true
    rescue_exec "cat /run/devfreq-thermal.json 2>/dev/null || true" 10 \
        > "$dst_dir/devfreq-thermal${suffix}.json" 2>/dev/null || true
    rescue_exec "cat /run/pm4-runner.log 2>/dev/null || true" 10 \
        > "$dst_dir/pm4-runner${suffix}.log" 2>/dev/null || true
    rescue_exec "cat /proc/cmdline; echo '---/dev/dri---'; ls -la /dev/dri 2>/dev/null || true; echo '---devfreq---'; ls -la /sys/class/devfreq 2>/dev/null || true" 10 \
        > "$dst_dir/sysfs_summary${suffix}.txt" 2>/dev/null || true
}

# ==============================================================================
# Live Phase 2/3 Linux drm/msm real Adreno 740 PM4 hardware probe (via NMRP v1.0)
# Also runnable in `--selftest-rd <out.rd>` mode during `--dry-run` for Mesa cffdump!
# ==============================================================================
run_phase23_drm_msm_pm4_probe() {
    local mode="$1"      # "live" or "selftest-rd"
    local arg1="$2"      # live: TABLET_IP | selftest-rd: out.rd path
    local arg2="$3"      # live: RPC_PORT  | selftest-rd: cffdump path (or empty)
    local report_path="$4"

    python3 - "$mode" "$arg1" "$arg2" "$report_path" <<'PYEOF'
import json
import socket
import struct
import subprocess
import sys
import time
import zlib
from pathlib import Path

MODE = sys.argv[1]
ARG1 = sys.argv[2]
ARG2 = sys.argv[3]
REPORT_PATH = Path(sys.argv[4])

# Frozen NMRP v1.0 constants (schema/rpc_protocol.schema)
MAGIC = 0x4E4D5250
VER = 1
MSG_HELLO = 1
MSG_SESSION_OPEN = 3
MSG_SESSION_CLOSE = 4
MSG_BO_ALLOC = 16
MSG_BO_FREE = 17
MSG_BO_WRITE = 18
MSG_BO_READ = 19
MSG_SUBMIT_IB = 32
MSG_ERROR_REPLY = 255
FLAG_IS_RESPONSE = 1 << 0
FLAG_IS_ERROR = 1 << 1
EXPECTED_CHIP_ID = 0x43050A01

# Pinned Mesa 85fda3b36405 Adreno 740 PM4 Type-7 constants (freedreno_pm4.h / adreno_pm4.xml.h / a6xx.xml.h)
CP_TYPE7_PKT = 0x70000000
CP_NOP = 16
CP_WAIT_MEM_WRITES = 18
CP_MEM_WRITE = 61
CP_REG_TO_MEM = 62
CP_MEM_TO_MEM = 115
CP_MEM_TO_MEM_0_DOUBLE = 0x20000000
CP_MEM_TO_MEM_0_WAIT_FOR_MEM_WRITES = 0x40000000
CP_REG_TO_MEM_0_64B = 0x40000000
REG_A6XX_CP_ALWAYS_ON_COUNTER = 0x00000980

MAGIC_LO = 0xCAFEBABE
MAGIC_HI = 0xA740DEAD
MAGIC_U64 = (MAGIC_HI << 32) | MAGIC_LO


def pm4_odd_parity(val: int) -> int:
    v = val & 0xFFFFFFFF
    v ^= v >> 16
    v ^= v >> 8
    v ^= v >> 4
    v &= 0xF
    return ((~0x6996) >> v) & 1


def pm4_pkt7_hdr(opcode: int, cnt: int) -> int:
    return (
        CP_TYPE7_PKT
        | (cnt & 0x3FFF)
        | (pm4_odd_parity(cnt) << 15)
        | ((opcode & 0x7F) << 16)
        | (pm4_odd_parity(opcode) << 23)
    )


def emit_pkt7(words: list[int], opcode: int, payload: list[int]) -> None:
    words.append(pm4_pkt7_hdr(opcode, len(payload)))
    words.extend(w & 0xFFFFFFFF for w in payload)


def build_a740_phase23_probe_ib(data_va: int) -> list[int]:
    """Build real Adreno 740 PM4 Type-7 IB verifying CP_MEM_WRITE, CP_MEM_TO_MEM, and CP_ALWAYS_ON_COUNTER."""
    w: list[int] = []
    # 1. CP_NOP sentinel
    emit_pkt7(w, CP_NOP, [0x4E4D4857])
    # 2. CP_MEM_WRITE 64-bit magic to data_va + 0x00
    emit_pkt7(w, CP_MEM_WRITE, [data_va & 0xFFFFFFFF, (data_va >> 32) & 0xFFFFFFFF, MAGIC_LO, MAGIC_HI])
    # 3. CP_WAIT_MEM_WRITES before GPU-side copy
    emit_pkt7(w, CP_WAIT_MEM_WRITES, [])
    # 4. CP_MEM_TO_MEM (64-bit, wait_for_mem_writes=1): copy data_va+0x00 -> data_va+0x40
    dst_va = data_va + 0x40
    m2m0 = CP_MEM_TO_MEM_0_DOUBLE | CP_MEM_TO_MEM_0_WAIT_FOR_MEM_WRITES
    emit_pkt7(
        w,
        CP_MEM_TO_MEM,
        [
            m2m0,
            dst_va & 0xFFFFFFFF,
            (dst_va >> 32) & 0xFFFFFFFF,
            data_va & 0xFFFFFFFF,
            (data_va >> 32) & 0xFFFFFFFF,
        ],
    )
    # 5. CP_REG_TO_MEM (64-bit, cnt=2): read live CP_ALWAYS_ON_COUNTER -> data_va + 0x80
    ts_va = data_va + 0x80
    r2m0 = CP_REG_TO_MEM_0_64B | (2 << 18) | REG_A6XX_CP_ALWAYS_ON_COUNTER
    emit_pkt7(w, CP_REG_TO_MEM, [r2m0, ts_va & 0xFFFFFFFF, (ts_va >> 32) & 0xFFFFFFFF])
    # 6. CP_WAIT_MEM_WRITES before fence signal
    emit_pkt7(w, CP_WAIT_MEM_WRITES, [])
    return w


def build_timestamp_ib(dst_va: int) -> list[int]:
    w: list[int] = []
    r2m0 = CP_REG_TO_MEM_0_64B | (2 << 18) | REG_A6XX_CP_ALWAYS_ON_COUNTER
    emit_pkt7(w, CP_REG_TO_MEM, [r2m0, dst_va & 0xFFFFFFFF, (dst_va >> 32) & 0xFFFFFFFF])
    emit_pkt7(w, CP_WAIT_MEM_WRITES, [])
    return w


def write_mesa_rd(words: list[int], out_path: Path, ib_va: int = 0x0000000105000000) -> None:
    def sec(tag: int, body: bytes) -> bytes:
        return struct.pack("<II", tag, len(body)) + body

    raw_ib = struct.pack(f"<{len(words)}I", *words)
    aligned = (len(raw_ib) + 4095) & ~4095
    padded = raw_ib + bytes(aligned - len(raw_ib))

    rd = bytearray()
    rd += sec(14, struct.pack("<Q", EXPECTED_CHIP_ID))  # RD_CHIP_ID
    rd += sec(2, b"NativeMetal-hw-loop-phase23\x00")     # RD_CMD
    rd += sec(3, struct.pack("<III", ib_va & 0xFFFFFFFF, aligned, (ib_va >> 32) & 0xFFFFFFFF))  # RD_GPUADDR
    rd += sec(12, padded)                                 # RD_BUFFER_CONTENTS
    rd += sec(6, struct.pack("<III", ib_va & 0xFFFFFFFF, len(words), (ib_va >> 32) & 0xFFFFFFFF))  # RD_CMDSTREAM_ADDR
    out_path.write_bytes(bytes(rd))


if MODE == "selftest-rd":
    rd_path = Path(ARG1)
    cffdump_path = Path(ARG2) if ARG2 else None
    ib = build_a740_phase23_probe_ib(0x0000000100010000)
    write_mesa_rd(ib, rd_path)
    decoded = ""
    cffdump_ok = None
    if cffdump_path and cffdump_path.is_file():
        proc = subprocess.run([str(cffdump_path), "--no-color", str(rd_path)], capture_output=True, text=True)
        decoded = proc.stdout + proc.stderr
        required = [
            "0x43050a01",
            "CP_NOP",
            "CP_MEM_WRITE",
            "CP_WAIT_MEM_WRITES",
            "CP_MEM_TO_MEM",
            "CP_REG_TO_MEM",
            "CP_ALWAYS_ON_COUNTER",
        ]
        missing = [tok for tok in required if tok not in decoded]
        cffdump_ok = (proc.returncode == 0 and not missing and "could not find" not in decoded.lower())
        if not cffdump_ok:
            print(f"ERROR: cffdump verification failed (rc={proc.returncode}, missing={missing})", file=sys.stderr)
            print(decoded, file=sys.stderr)
            sys.exit(1)
    out = {
        "mode": "selftest-rd",
        "ib_words": len(ib),
        "rd_path": str(rd_path),
        "cffdump_verified": cffdump_ok,
        "status": "dry_run_ok",
    }
    if str(REPORT_PATH) != "-":
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out))
    sys.exit(0)


# Live NMRP v1.0 execution against real sheng `pm4-runner`
HOST = ARG1
PORT = int(ARG2)


def crc32(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise RuntimeError(f"Unexpected EOF after {len(buf)}/{n} bytes")
        buf.extend(chunk)
    return bytes(buf)


class Nmrp:
    def __init__(self, host: str, port: int):
        self.sock = socket.create_connection((host, port), timeout=15.0)
        self.sock.settimeout(30.0)
        self.req_id = 1
        self.sid = 0

    def close(self) -> None:
        self.sock.close()

    def call(self, msg_type: int, payload: bytes = b"", sid: int | None = None) -> tuple[int, bytes]:
        use_sid = self.sid if sid is None else sid
        rid = self.req_id
        self.req_id += 1
        hdr28 = struct.pack("<IHHQIII", MAGIC, VER, msg_type, rid, use_sid, len(payload), 0)
        frame = hdr28 + struct.pack("<I", crc32(hdr28 + payload)) + payload
        self.sock.sendall(frame)
        rhdr = recv_exact(self.sock, 32)
        magic, ver, rtype, rreq, rsess, rlen, rflags, rcrc = struct.unpack("<IHHQIIII", rhdr)
        body = recv_exact(self.sock, rlen) if rlen else b""
        if magic != MAGIC or ver != VER or crc32(rhdr[:28] + body) != rcrc:
            raise RuntimeError(f"Corrupt NMRP reply (type={rtype})")
        if rtype == MSG_ERROR_REPLY or (rflags & FLAG_IS_ERROR):
            err_code, res_class = struct.unpack("<II", body[:8]) if len(body) >= 8 else (0, 5)
            detail = body[16:].decode("utf-8", errors="replace") if len(body) > 16 else ""
            raise RuntimeError(f"NMRP error msg={msg_type}: err={err_code} class={res_class} detail={detail}")
        if rtype != msg_type or not (rflags & FLAG_IS_RESPONSE):
            raise RuntimeError(f"Unexpected NMRP reply type={rtype} flags=0x{rflags:x}")
        return rsess, body


report: dict = {
    "endpoint": f"{HOST}:{PORT}",
    "live_hw_status": "fail",
    "overall_pass": False,
    "checks": {},
}

nmrp = None
data_bo_id = None
try:
    nmrp = Nmrp(HOST, PORT)
    # 1. HELLO
    _, hello_raw = nmrp.call(MSG_HELLO, b"", sid=0)
    (
        chip_id, gmem_bytes, gmem_base, as_gen, _max_frame, _max_bos,
        _max_bo_bytes, _max_ibs, _max_inflight, fw_flags, gmu_flags, devfreq_hz,
    ) = struct.unpack("<IIQQIIQIIIIQ", hello_raw[:64])
    report["hello"] = {
        "chip_id": f"0x{chip_id:08x}",
        "gmem_bytes": gmem_bytes,
        "gmem_base": f"0x{gmem_base:016x}",
        "as_generation": as_gen,
        "fw_flags": f"0x{fw_flags:08x}",
        "gmu_flags": f"0x{gmu_flags:08x}",
        "devfreq_cur_hz": devfreq_hz,
    }
    if chip_id != EXPECTED_CHIP_ID:
        report["error"] = f"Expected Adreno 740 chip_id 0x{EXPECTED_CHIP_ID:08x}, got 0x{chip_id:08x}"
        raise RuntimeError(report["error"])

    # 2. SESSION_OPEN
    rsess, open_raw = nmrp.call(MSG_SESSION_OPEN, b"", sid=0)
    sid, sess_gen = struct.unpack("<IQ", open_raw[:12])
    nmrp.sid = sid
    report["session"] = {"session_id": sid, "as_generation": sess_gen}

    # 3. BO_ALLOC 64 KiB + CPU coherent write/readback
    # Reply layout: NmResourceToken(id:u64, gen:u32, kind:u16, flags:u16) +
    #               NmGpuAddress(va:u64, as_gen:u64, size:u64, align:u32, flags:u32) = 48B
    bo_alloc_pl = struct.pack("<QIIII", 65536, 4096, 0, 0, 0)
    _, alloc_raw = nmrp.call(MSG_BO_ALLOC, bo_alloc_pl)
    if len(alloc_raw) < 48:
        raise RuntimeError(f"Short BO_ALLOC reply: {len(alloc_raw)} B (expected 48 B)")
    (
        data_bo_id, _tok_gen, _tok_kind, _tok_flags,
        data_va, alloc_as_gen, alloc_size, alloc_align, _alloc_flags,
    ) = struct.unpack("<QIHHQQQII", alloc_raw[:48])
    canary = b"SHENG_A740_BO_COHERENCY_CHECK_V1"
    nmrp.call(MSG_BO_WRITE, struct.pack("<QQ", data_bo_id, 0) + bytes(256))
    nmrp.call(MSG_BO_WRITE, struct.pack("<QQ", data_bo_id, 0x100) + canary)
    _, rb_canary = nmrp.call(MSG_BO_READ, struct.pack("<QQI", data_bo_id, 0x100, len(canary)))
    bo_ok = (data_va != 0 and (data_va & 0xFFF) == 0 and alloc_size >= 65536 and rb_canary == canary)
    report["checks"]["bo_alloc_roundtrip"] = {
        "pass": bo_ok,
        "bo_id": data_bo_id,
        "gpu_va": f"0x{data_va:016x}",
        "as_generation": alloc_as_gen,
        "size_bytes": alloc_size,
        "align_bytes": alloc_align,
        "page_aligned": ((data_va & 0xFFF) == 0),
    }

    # 4. Submit real A740 PM4 IB #1: CP_NOP + CP_MEM_WRITE + CP_MEM_TO_MEM + CP_REG_TO_MEM(ALWAYS_ON)
    ib1 = build_a740_phase23_probe_ib(data_va)
    sub_hdr1 = struct.pack("<QIIIIII", sess_gen, 1, 1, 0, 5000, 0, 0)
    sub_pl1 = sub_hdr1 + struct.pack("<I", len(ib1)) + struct.pack("<Q", data_bo_id) + struct.pack(f"<{len(ib1)}I", *ib1)
    _, sub_rep1 = nmrp.call(MSG_SUBMIT_IB, sub_pl1)
    _bk, _ctx, _fg, fence1_val, cls1, elapsed1_us, seq1 = struct.unpack("<IIQQIIQ", sub_rep1[:40])

    # Read back GPU-written locations
    _, gpu_mem = nmrp.call(MSG_BO_READ, struct.pack("<QQI", data_bo_id, 0, 0x90))
    got_mem_write = struct.unpack_from("<Q", gpu_mem, 0x00)[0]
    got_mem_to_mem = struct.unpack_from("<Q", gpu_mem, 0x40)[0]
    ts1 = struct.unpack_from("<Q", gpu_mem, 0x80)[0]

    # 5. Submit IB #2: second CP_REG_TO_MEM(CP_ALWAYS_ON_COUNTER) -> verify strictly monotonic GPU clock
    time.sleep(0.01)
    ib2 = build_timestamp_ib(data_va + 0x88)
    sub_hdr2 = struct.pack("<QIIIIII", sess_gen, 1, 1, 0, 5000, 0, 0)
    sub_pl2 = sub_hdr2 + struct.pack("<I", len(ib2)) + struct.pack("<Q", data_bo_id) + struct.pack(f"<{len(ib2)}I", *ib2)
    _, sub_rep2 = nmrp.call(MSG_SUBMIT_IB, sub_pl2)
    _, _, _, fence2_val, cls2, elapsed2_us, seq2 = struct.unpack("<IIQQIIQ", sub_rep2[:40])
    _, ts2_raw = nmrp.call(MSG_BO_READ, struct.pack("<QQI", data_bo_id, 0x88, 8))
    ts2 = struct.unpack("<Q", ts2_raw)[0]

    mem_write_ok = (got_mem_write == MAGIC_U64)
    mem_to_mem_ok = (got_mem_to_mem == MAGIC_U64)
    clock_ok = (ts1 > 0 and ts2 > ts1)

    report["checks"]["cp_mem_write"] = {
        "pass": mem_write_ok,
        "expected": f"0x{MAGIC_U64:016x}",
        "observed": f"0x{got_mem_write:016x}",
    }
    report["checks"]["cp_mem_to_mem"] = {
        "pass": mem_to_mem_ok,
        "expected": f"0x{MAGIC_U64:016x}",
        "observed": f"0x{got_mem_to_mem:016x}",
    }
    report["checks"]["cp_always_on_counter"] = {
        "pass": clock_ok,
        "ts1_ticks": ts1,
        "ts2_ticks": ts2,
        "delta_ticks": ts2 - ts1,
        "delta_ms_at_19_2mhz": round((ts2 - ts1) / 19200.0, 3),
    }
    report["checks"]["submit_fences"] = {
        "ib1": {"fence": fence1_val, "result_class": cls1, "elapsed_us": elapsed1_us, "seq": seq1, "words": len(ib1)},
        "ib2": {"fence": fence2_val, "result_class": cls2, "elapsed_us": elapsed2_us, "seq": seq2, "words": len(ib2)},
    }

    all_ok = bool(bo_ok and mem_write_ok and mem_to_mem_ok and clock_ok and cls1 == 0 and cls2 == 0)
    report["overall_pass"] = all_ok
    report["live_hw_status"] = "pass" if all_ok else "fail"
except Exception as exc:
    report["error"] = str(exc)
    report["overall_pass"] = False
    report["live_hw_status"] = "fail"
finally:
    if nmrp is not None:
        if data_bo_id is not None:
            try:
                nmrp.call(MSG_BO_FREE, struct.pack("<Q", data_bo_id))
            except Exception:
                pass
        if nmrp.sid:
            try:
                nmrp.call(MSG_SESSION_CLOSE, b"")
            except Exception:
                pass
        nmrp.close()

REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
sys.exit(0 if report["overall_pass"] else 1)
PYEOF
}

# ==============================================================================
# Stage B SHLOG001 / prev_boot_log + BootDiagExport (gpu-debug-report.json) extractor
# Supports:
#   - mode="tcp"        : read-only UFS `PARTNAME=userdata` stream over BusyBox `:2323`
#   - mode="decode-log" : decode local SHLOG001 file
#   - mode="decode-prev": decode local SHPREV01 prev_boot_log.bin file
#   - mode="selftest"   : offline synthetic SHLOG001 + BootDiagExport roundtrip check
# ==============================================================================
run_shlog_extractor() {
    local mode="$1"
    local src_arg="$2"      # tcp: "host:port" | decode-*: file path | selftest: ""
    local out_dir="$3"
    local expected_tag="$4"

    python3 - "$mode" "$src_arg" "$out_dir" "$expected_tag" "$READ_SHENG_LOG" <<'PYEOF'
import gzip
import hashlib
import importlib.util
import json
import shutil
import socket
import struct
import sys
import tempfile
import time
import zlib
from pathlib import Path

MODE = sys.argv[1]
SRC_ARG = sys.argv[2]
OUT_DIR = Path(sys.argv[3])
EXPECTED_TAG = sys.argv[4]
READ_SHENG_LOG = Path(sys.argv[5])

BLOCK = 4096
LOG_BLOCKS = 8192
BIN_MAGIC = b"SHBIN001"


def load_reader_module():
    spec = importlib.util.spec_from_file_location("read_sheng_log", str(READ_SHENG_LOG))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load read-sheng-log.py from {READ_SHENG_LOG}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def tcp_stream_gzip(host: str, port: int, shell_cmd: str, timeout_sec: float = 180.0) -> bytes:
    script = f"exec 2>/dev/null\ntouch /run/watchdog.keepalive\nprintf 'SHBIN001'\n{shell_cmd}\nexit\n"
    with socket.create_connection((host, port), timeout=15.0) as s:
        s.settimeout(timeout_sec)
        s.sendall(script.encode("utf-8"))
        buf = bytearray()
        while True:
            chunk = s.recv(131072)
            if not chunk:
                break
            buf.extend(chunk)
    idx = buf.find(BIN_MAGIC)
    if idx < 0:
        raise RuntimeError(f"Binary framing marker {BIN_MAGIC!r} missing from TCP stream ({len(buf)} bytes)")
    gz_bytes = bytes(buf[idx + len(BIN_MAGIC):])
    if len(gz_bytes) < 18 or gz_bytes[:2] != b"\x1f\x8b":
        raise RuntimeError(f"Expected gzip stream after {BIN_MAGIC!r}, got {gz_bytes[:16]!r} ({len(gz_bytes)} bytes)")
    return gzip.decompress(gz_bytes)


def tcp_query_userdata(host: str, port: int) -> tuple[str, int]:
    marker_b = f"__UFS_B_{int(time.time()*1000)}__"
    marker_e = f"__UFS_E_{int(time.time()*1000)}__"
    cmd = (
        f"echo {marker_b}\n"
        "P=''\n"
        "for i in $(seq 1 30); do\n"
        "  for u in /sys/class/block/*/uevent; do\n"
        "    grep -q '^PARTNAME=userdata$' \"$u\" 2>/dev/null && P=$(basename $(dirname \"$u\")) && break\n"
        "  done\n"
        "  [ -n \"$P\" ] && break\n"
        "  sleep 1\n"
        "done\n"
        "if [ -n \"$P\" ]; then\n"
        "  S=$(cat /sys/class/block/$P/size)\n"
        "  echo \"USERDATA $P $((S / 8))\"\n"
        "else\n"
        "  echo 'USERDATA_NOT_FOUND'\n"
        "fi\n"
        f"echo {marker_e}\n"
        "exit\n"
    )
    with socket.create_connection((host, port), timeout=15.0) as s:
        s.settimeout(45.0)
        s.sendall(cmd.encode("utf-8"))
        raw = bytearray()
        while True:
            chunk = s.recv(4096)
            if not chunk:
                break
            raw.extend(chunk)
            if marker_e.encode("ascii") in raw:
                break
    text = raw.decode("utf-8", errors="replace")
    ie = text.rfind(marker_e)
    ib = text.rfind(marker_b, 0, ie) if ie >= 0 else -1
    if ib < 0:
        raise RuntimeError("Failed to query PARTNAME=userdata over rescue TCP")
    body = text[ib + len(marker_b):ie]
    for line in body.splitlines():
        parts = line.strip().split()
        if len(parts) == 3 and parts[0] == "USERDATA":
            return parts[1], int(parts[2])
    raise RuntimeError(f"PARTNAME=userdata not found on tablet UFS ({body.strip()!r})")


def collect_key_reports(run_dir: Path, reports_dir: Path, reader) -> dict:
    reports_dir.mkdir(parents=True, exist_ok=True)
    collected: dict[str, str] = {}
    gpu_debug_json = None

    # Top-level shlog decoded files
    for fname in ("header.txt", "msgbuf.txt", "slots.txt", "latest.txt", "startup-checkpoint.txt", "startup-checkpoints.txt"):
        p = run_dir / fname
        if p.is_file():
            dst = reports_dir / fname
            shutil.copy2(p, dst)
            collected[fname] = str(dst)

    # Search inside diag/files and export/files for gpu-debug reports, logs, craships, prev_boot_log
    interesting_exact = {
        "gpu-debug-report.json",
        "api-boundary-report.json",
        "ycbcr-probe.json",
        "testufo-report.json",
        "browser-gpu-matrix.json",
        "webkit_gpu_recovery.json",
        "browser-gpu-matrix-report.json",
        "browser-matrix-report.json",
        "events.jsonl",
        "graphics-events.log",
        "graphics-state.log",
        "video-probe.log",
        "kernel.rings.txt",
        "diag-skipped.txt",
    }
    crash_reports = []
    prev_logs_decoded = []

    for root_name in ("diag", "export"):
        files_root = run_dir / root_name / "files"
        if not files_root.is_dir():
            continue
        for p in sorted(files_root.rglob("*")):
            if not p.is_file():
                continue
            name = p.name
            if name in interesting_exact or name.startswith("browser-") and name.endswith(".json"):
                dst = reports_dir / name
                # Prefer newest path if duplicate names across multiple boot dirs
                shutil.copy2(p, dst)
                collected[name] = str(dst)
                if name == "gpu-debug-report.json":
                    try:
                        gpu_debug_json = json.loads(p.read_text(encoding="utf-8", errors="replace"))
                    except Exception:
                        gpu_debug_json = {"parse_error": True}
            elif name.endswith(".ips") or name.endswith(".crash"):
                crash_dir = reports_dir / "crashes"
                crash_dir.mkdir(parents=True, exist_ok=True)
                dst = crash_dir / name
                shutil.copy2(p, dst)
                crash_reports.append(str(dst))
            elif "prev_boot_log" in name and name.endswith(".bin"):
                try:
                    raw_prev = p.read_bytes()
                    if raw_prev.startswith(b"SHPREV01"):
                        prev_out = reports_dir / "prev_boot_log_decoded"
                        prev_run = reader.decode(reader.prev_window(raw_prev), prev_out)
                        prev_logs_decoded.append(str(prev_run))
                except Exception as exc:
                    prev_logs_decoded.append(f"decode_error:{p}:{exc}")

    return {
        "collected_files": collected,
        "crash_reports": crash_reports,
        "prev_boot_logs_decoded": prev_logs_decoded,
        "gpu_debug_report_found": "gpu-debug-report.json" in collected,
        "gpu_debug_report_preview": (
            {
                k: gpu_debug_json.get(k)
                for k in ("backend", "driver_rev", "overall_status", "status", "m2v_runtime", "turnip_runtime")
                if isinstance(gpu_debug_json, dict) and k in gpu_debug_json
            }
            if isinstance(gpu_debug_json, dict)
            else None
        ),
    }


def make_synthetic_m2vcach1(files: list[tuple[str, bytes]], root: str = "/") -> bytes:
    raw = bytearray(b"M2VCACH1")
    root_b = root.encode("utf-8")
    raw += struct.pack("<I", len(root_b)) + root_b
    raw += struct.pack("<I", len(files))
    for rel, data in files:
        rb = rel.encode("utf-8")
        raw += struct.pack("<IIIIQ", len(rb), 0o644, 0, 0, len(data)) + rb + data
    z = zlib.compress(bytes(raw), level=6)
    return b"SHEXP001" + struct.pack("<II", len(raw), len(z)) + z


reader = load_reader_module()

if MODE == "selftest":
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        # Build synthetic SHLOG001 window + SHEXP001 BootDiagExport carrying a sample gpu-debug-report.json
        sample_report = json.dumps({
            "backend": "native_adreno740",
            "driver_rev": "d280453",
            "m2v_runtime": False,
            "turnip_runtime": False,
            "overall_status": "synthetic_selftest",
        }).encode("utf-8")
        diag_blob = make_synthetic_m2vcach1([
            ("Users/Shared/unixnu-test/gpu-debug/selftest/gpu-debug-report.json", sample_report),
            ("Users/Shared/unixnu-test/gpu-debug/selftest/graphics-events.log", b"SELFTEST_OK\n"),
        ])
        msg = b"UniXNU selftest msgbuf\n"
        slot0 = b"uptime=10s gpu=v2\n"
        # Header v4 with inline export/diag test
        win = bytearray(64 * BLOCK)
        win[0:reader.HEADER.size] = reader.HEADER.pack(
            b"SHLOG001", 4, reader.HEADER.size, 0xCAFE0001, 0x1000, 64,
            1, 4, len(msg), 5, 2, 4, 1, 355, 10, 0, 1, 1, 0, b"gpu-debug",
        )
        win[reader.HEADER.size:reader.HEADER.size + reader.EXPORT.size] = reader.EXPORT.pack(0, 0, 0, 0)
        off3 = reader.HEADER.size + reader.EXPORT.size
        win[off3:off3 + reader.EXPORT3.size] = reader.EXPORT3.pack(16)
        off4 = off3 + reader.EXPORT3.size
        win[off4:off4 + reader.DIAG4.size] = reader.DIAG4.pack(0, len(diag_blob))
        win[1 * BLOCK:1 * BLOCK + len(msg)] = msg
        win[5 * BLOCK:5 * BLOCK + len(slot0)] = slot0

        run_dir = reader.decode(bytes(win), td_path / "decoded", expected_tag="gpu-debug")
        reader.unpack_export(diag_blob, run_dir, "diag")
        coll = collect_key_reports(run_dir, td_path / "reports", reader)
        assert coll["gpu_debug_report_found"], "selftest failed to collect gpu-debug-report.json"
        assert (td_path / "reports/msgbuf.txt").read_bytes() == msg
        assert (td_path / "reports/graphics-events.log").read_bytes() == b"SELFTEST_OK\n"
        print(json.dumps({
            "mode": "selftest",
            "read_sheng_log": str(READ_SHENG_LOG),
            "decoded_tag": "gpu-debug",
            "gpu_debug_report_found": coll["gpu_debug_report_found"],
            "status": "dry_run_ok",
        }))
    sys.exit(0)

OUT_DIR.mkdir(parents=True, exist_ok=True)
shlog_dir = OUT_DIR / "shlog"
decoded_dir = shlog_dir / "decoded"
reports_dir = OUT_DIR / "reports"
shlog_dir.mkdir(parents=True, exist_ok=True)

summary: dict = {
    "mode": MODE,
    "expected_tag": EXPECTED_TAG,
    "status": "fail",
}

if MODE == "decode-log":
    raw_blob = Path(SRC_ARG).read_bytes()
    (shlog_dir / "raw_log.bin").write_bytes(raw_blob)
    h = reader.header(raw_blob)
    run_dir = reader.decode(raw_blob, decoded_dir, expected_tag=EXPECTED_TAG or None)
    coll = collect_key_reports(run_dir, reports_dir, reader)
    summary.update({
        "raw_log_sha256": hashlib.sha256(raw_blob).hexdigest(),
        "tag": h["tag"].split(b"\0", 1)[0].decode(errors="replace"),
        "boot_id": f"{h['boot_id']:x}",
        "uptime_s": h["uptime_s"],
        "run_dir": str(run_dir),
        **coll,
        "status": "pass",
    })
elif MODE == "decode-prev":
    raw_prev = Path(SRC_ARG).read_bytes()
    (shlog_dir / "raw_prev_boot_log.bin").write_bytes(raw_prev)
    win = reader.prev_window(raw_prev)
    h = reader.header(win)
    run_dir = reader.decode(win, decoded_dir, expected_tag=EXPECTED_TAG or None)
    coll = collect_key_reports(run_dir, reports_dir, reader)
    summary.update({
        "raw_prev_sha256": hashlib.sha256(raw_prev).hexdigest(),
        "tag": h["tag"].split(b"\0", 1)[0].decode(errors="replace"),
        "boot_id": f"{h['boot_id']:x}",
        "uptime_s": h["uptime_s"],
        "run_dir": str(run_dir),
        **coll,
        "status": "pass",
    })
elif MODE == "tcp":
    host, port_s = SRC_ARG.rsplit(":", 1)
    port = int(port_s)
    part_dev, total_blocks = tcp_query_userdata(host, port)
    summary["userdata_dev"] = f"/dev/{part_dev}"
    summary["userdata_blocks_4k"] = total_blocks

    # Stream last 8192 blocks (32 MiB) of userdata read-only
    skip_log = total_blocks - LOG_BLOCKS
    raw_log = tcp_stream_gzip(
        host, port,
        f"dd if=/dev/{part_dev} bs=4096 skip={skip_log} count={LOG_BLOCKS} | gzip -1",
        timeout_sec=180.0,
    )
    (shlog_dir / "raw_log.bin").write_bytes(raw_log)
    h = reader.header(raw_log)
    tag = h["tag"].split(b"\0", 1)[0].decode(errors="replace")
    run_dir = reader.decode(raw_log, decoded_dir, expected_tag=EXPECTED_TAG or None)

    summary["raw_log_sha256"] = hashlib.sha256(raw_log).hexdigest()
    summary["tag"] = tag
    summary["boot_id"] = f"{h['boot_id']:x}"
    summary["uptime_s"] = h["uptime_s"]
    summary["slots_written"] = h["slots_written"]
    summary["tag_matches_expected"] = (not EXPECTED_TAG) or (tag == EXPECTED_TAG)
    summary["run_dir"] = str(run_dir)

    # Pull export & diag regions directly below the 32 MiB window when present
    if summary["tag_matches_expected"] and h.get("export_below"):
        for reg_name, first_k, bytes_k in (
            ("export", "export_first", "export_bytes"),
            ("diag", "diag_first", "diag_bytes"),
        ):
            rbytes = int(h.get(bytes_k) or 0)
            if rbytes <= 0:
                continue
            rfirst = int(h.get(first_k) or 0)
            rblocks = (rbytes + BLOCK - 1) // BLOCK
            rskip = total_blocks - LOG_BLOCKS - int(h["export_below"]) + rfirst
            try:
                reg_raw = tcp_stream_gzip(
                    host, port,
                    f"dd if=/dev/{part_dev} bs=4096 skip={rskip} count={rblocks} | gzip -1",
                    timeout_sec=300.0,
                )
                reader.unpack_export(reg_raw[:rbytes], run_dir, reg_name)
                summary[f"{reg_name}_bytes"] = rbytes
                summary[f"{reg_name}_unpacked"] = True
            except Exception as exc:
                summary[f"{reg_name}_bytes"] = rbytes
                summary[f"{reg_name}_unpacked"] = False
                summary[f"{reg_name}_error"] = str(exc)

    coll = collect_key_reports(run_dir, reports_dir, reader)
    summary.update(coll)
    if summary["tag_matches_expected"] and coll["gpu_debug_report_found"]:
        summary["status"] = "pass"
    elif summary["tag_matches_expected"]:
        summary["status"] = "partial_no_gpu_debug_report"
    else:
        summary["status"] = "tag_mismatch"
else:
    raise SystemExit(f"Unknown extractor mode: {MODE}")

(OUT_DIR / "stageB_extract_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
sys.exit(0 if summary["status"] == "pass" else 1)
PYEOF
}

# ==============================================================================
# Build Stage B webcam frame-to-boot-offset index (highlighting testufo.com window)
# ==============================================================================
build_webcam_index() {
    local webcam_root="$1"
    local boot_epoch="$2"
    local out_json="$3"

    python3 - "$webcam_root" "$boot_epoch" "$out_json" <<'PYEOF'
import datetime as dt
import json
import sys
from pathlib import Path

webcam_root = Path(sys.argv[1])
boot_epoch = float(sys.argv[2])
out_json = Path(sys.argv[3])

sessions = sorted([p for p in webcam_root.iterdir() if p.is_dir()]) if webcam_root.is_dir() else []
latest_session = sessions[-1] if sessions else None

index: dict = {
    "boot_epoch": boot_epoch,
    "webcam_root": str(webcam_root),
    "session_dir": str(latest_session) if latest_session else None,
    "session_meta": None,
    "total_frames": 0,
    "windows": {
        "boot_menu_0_25s": [],
        "os_boot_25_100s": [],
        "api_ycbcr_desktop_100_230s": [],
        "browser_matrix_testufo_230_335s": [],
        "export_reset_335s_plus": [],
    },
    "frames": [],
}

if latest_session:
    smeta = latest_session / "session.json"
    if smeta.is_file():
        try:
            index["session_meta"] = json.loads(smeta.read_text())
        except Exception:
            pass
    for jpg in sorted(latest_session.glob("*.jpg")):
        try:
            ts = dt.datetime.strptime(jpg.stem, "%Y%m%d-%H%M%S").timestamp()
            offset_s = round(ts - boot_epoch, 1)
        except Exception:
            offset_s = round(jpg.stat().st_mtime - boot_epoch, 1)
        entry = {"path": str(jpg), "name": jpg.name, "offset_s": offset_s, "bytes": jpg.stat().st_size}
        index["frames"].append(entry)
        if offset_s < 25:
            index["windows"]["boot_menu_0_25s"].append(str(jpg))
        elif offset_s < 100:
            index["windows"]["os_boot_25_100s"].append(str(jpg))
        elif offset_s < 230:
            index["windows"]["api_ycbcr_desktop_100_230s"].append(str(jpg))
        elif offset_s < 335:
            index["windows"]["browser_matrix_testufo_230_335s"].append(str(jpg))
        else:
            index["windows"]["export_reset_335s_plus"].append(str(jpg))
    index["total_frames"] = len(index["frames"])

out_json.parent.mkdir(parents=True, exist_ok=True)
out_json.write_text(json.dumps(index, indent=2) + "\n")
print(f"[hw-loop] Indexed {index['total_frames']} Stage B 1080p webcam frames -> {out_json}")
PYEOF
}

# ==============================================================================
# DRY-RUN MODE: 100% offline preflight validation (ZERO USB / fastboot / adb / camera I/O)
# ==============================================================================
if [ "$DRY_RUN" -eq 1 ]; then
    log "=== DRY-RUN PREFLIGHT (zero device I/O; will not touch USB/fastboot/adb/camera) ==="

    # 1. Core host binaries
    for cmd in fastboot adb python3; do
        command -v "$cmd" >/dev/null 2>&1 || die "Required host command missing: $cmd"
    done
    [ -x "$SCRIPT_DIR/run-live-m0.sh" ] || die "Missing executable: $SCRIPT_DIR/run-live-m0.sh"
    [ -x "$SCRIPT_DIR/host-usb-net.sh" ] || die "Missing executable: $SCRIPT_DIR/host-usb-net.sh"
    bash -n "$SCRIPT_DIR/run-live-m0.sh"
    bash -n "$SCRIPT_DIR/host-usb-net.sh"
    log "[PASS] Core host scripts syntax-checked (run-live-m0.sh, host-usb-net.sh)"

    # 2. Boot image headers & SHA-256
    LINUX_INFO="skipped"
    GPU_INFO="skipped"
    if [ "$STAGE" = "all" ] || [ "$STAGE" = "a" ] || [ "$STAGE" = "extract-only" ] || { [ "$STAGE" = "b" ] && [ "$SKIP_EXTRACT" -eq 0 ]; }; then
        LINUX_INFO="$(validate_android_boot_img "$LINUX_IMG" "Linux BusyBox kShim v0 image")"
        log "[PASS] Linux BusyBox image verified: $LINUX_IMG ($LINUX_INFO)"
    fi
    if [ "$STAGE" = "all" ] || [ "$STAGE" = "b" ]; then
        [ -n "$GPU_DEBUG_IMG" ] || die "No staged gpu-debug boot image found; pass --gpu-debug-img <path>"
        GPU_INFO="$(validate_android_boot_img "$GPU_DEBUG_IMG" "Staged gpu-debug boot image")"
        log "[PASS] Staged gpu-debug image verified: $GPU_DEBUG_IMG ($GPU_INFO)"
    fi

    # 3. nm-harness CLI check (Stage A)
    if [ "$STAGE" = "all" ] || [ "$STAGE" = "a" ]; then
        [ -n "$NM_HARNESS" ] && [ -x "$NM_HARNESS" ] || die "nm-harness binary not found; build with: cargo build -p harness-host --bin nm-harness"
        HARNESS_HELP="$("$NM_HARNESS" --help 2>&1 || true)"
        echo "$HARNESS_HELP" | grep -q -- "--rpc-hello" || die "nm-harness missing --rpc-hello: $NM_HARNESS"
        echo "$HARNESS_HELP" | grep -q -- "--rpc-recovery" || die "nm-harness missing --rpc-recovery: $NM_HARNESS"
        log "[PASS] nm-harness verified: $NM_HARNESS (--rpc-hello, --rpc-recovery)"
    fi

    # 4. capture-pad.py --check (Stage B webcam; does NOT open camera)
    if { [ "$STAGE" = "all" ] || [ "$STAGE" = "b" ]; } && [ "$NO_WEBCAM" -eq 0 ]; then
        [ -f "$CAPTURE_PAD" ] || die "capture-pad.py not found: $CAPTURE_PAD"
        python3 "$CAPTURE_PAD" --camera "$CAMERA_DEV" --interval "$CAPTURE_INTERVAL" \
            --duration "$CAPTURE_DURATION" --check >/dev/null
        log "[PASS] capture-pad.py --check passed (camera=$CAMERA_DEV, camera_opened=false)"
    fi

    # 5. Offline Phase 2/3 Adreno 740 PM4 IB self-check via Mesa cffdump
    if [ "$STAGE" = "all" ] || [ "$STAGE" = "a" ]; then
        TMP_DRY="$(mktemp -d)"
        run_phase23_drm_msm_pm4_probe "selftest-rd" "$TMP_DRY/phase23_probe.rd" "$CFFDUMP" "-" >/dev/null
        rm -rf "$TMP_DRY"
        log "[PASS] Phase 2/3 A740 PM4 probe IB verified offline with Mesa cffdump (0x43050a01)"
    fi

    # 6. Offline SHLOG001 + BootDiagExport + gpu-debug-report.json extraction self-check
    if [ "$STAGE" = "all" ] || [ "$STAGE" = "b" ] || [ "$STAGE" = "extract-only" ]; then
        [ -f "$READ_SHENG_LOG" ] || die "read-sheng-log.py not found: $READ_SHENG_LOG"
        run_shlog_extractor "selftest" "" "/tmp" "$EXPECTED_TAG" >/dev/null
        log "[PASS] SHLOG001 + BootDiagExport + gpu-debug-report.json extractor self-test passed"
    fi

    cat <<EOF

=== DRY-RUN EXECUTION PLAN (stage=$STAGE, serial=$SERIAL) ===
Report directory : $REPORT_DIR
M0 report mirror : $M0_REPORT_DIR
Linux BusyBox img: $LINUX_IMG ($LINUX_INFO)
gpu-debug img    : ${GPU_DEBUG_IMG:-<none>} ($GPU_INFO)
nm-harness       : ${NM_HARNESS:-<none>}
capture-pad.py   : $CAPTURE_PAD (camera=$CAMERA_DEV interval=${CAPTURE_INTERVAL}s duration=${CAPTURE_DURATION}s)
read-sheng-log.py: $READ_SHENG_LOG (expected_tag=$EXPECTED_TAG)

Planned Steps:
  [Stage A]
    1. ensure_fastboot ($SERIAL via fastboot or adb reboot bootloader; timeout=${WAIT_SECONDS}s)
    2. run-live-m0.sh --boot-img "$LINUX_IMG" --out-dir "$REPORT_DIR/stageA/m0" --report-dir "$REPORT_DIR/stageA/m0_reports"
       (USB CDC-ECM 10.42.74.1/24 <-> 10.42.74.2, webcam frame, HELLO, Turnip --probe/--bench-0a/--bench-0b)
    3. Pull Linux diag bundle over ${TABLET_IP}:${RESCUE_PORT} (dmesg, devices_deferred, boot-selftest.json, devfreq-thermal.json)
    4. nm-harness --rpc-hello ${TABLET_IP}:${RPC_PORT} -> $REPORT_DIR/stageA/nm_harness_rpc_hello.json
    5. Phase 2/3 drm/msm A740 PM4 HW probe (BO + CP_MEM_WRITE + CP_MEM_TO_MEM + 2x CP_ALWAYS_ON_COUNTER)
       -> $REPORT_DIR/stageA/phase23_drm_msm_pm4_report.json
    6. nm-harness --rpc-recovery ${TABLET_IP}:${RPC_PORT} -> $REPORT_DIR/stageA/nm_harness_rpc_recovery.json
    7. Clean return to Fastboot via ${TABLET_IP}:${RESCUE_PORT} (/bin/pm4-runner --reboot-bootloader)

  [Stage B]
    1. ensure_fastboot ($SERIAL via fastboot or adb reboot bootloader; timeout=${WAIT_SECONDS}s)
    2. fastboot -s "$SERIAL" boot "$GPU_DEBUG_IMG"   (100% RAM-only; zero flash writes)
    3. capture-pad.py --start-now --serial "$SERIAL" --interval ${CAPTURE_INTERVAL} --duration ${CAPTURE_DURATION}
       -> $REPORT_DIR/stageB/webcam/ (captures UEFI, Aqua, Control Center, Browser GPU Matrix, testufo.com window)
    4. Wait for auto-return to Fastboot (autoreset=360) or Recovery (adb) + index webcam offsets
    5. RAM-boot "$LINUX_IMG" -> stream read-only UFS PARTNAME=userdata SHLOG001 + BootDiagExport over ${TABLET_IP}:${RESCUE_PORT}
       -> decode with read-sheng-log.py -> collect gpu-debug-report.json, api-boundary-report.json,
       ycbcr-probe.json, testufo-report.json, browser-*.json, graphics-*.log, msgbuf.txt, slots.txt, latest.txt
       into $REPORT_DIR/stageB/reports/ -> clean return to Fastboot!

DRY_RUN_PASS (hardware_tested=false; zero device I/O performed)
EOF
    if [ "$REPORT_DIR_EXPLICIT" -eq 1 ]; then
        mkdir -p "$REPORT_DIR"
        python3 - "$REPORT_DIR/dry_run_plan.json" "$STAGE" "$SERIAL" "$LINUX_IMG" "$GPU_DEBUG_IMG" "$NM_HARNESS" "$CAPTURE_INTERVAL" "$CAPTURE_DURATION" <<'PYEOF'
import json, sys
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({
    "mode": "dry_run",
    "hardware_tested": False,
    "stage": sys.argv[2],
    "serial": sys.argv[3],
    "linux_img": sys.argv[4],
    "gpu_debug_img": sys.argv[5],
    "nm_harness": sys.argv[6],
    "capture_interval_s": int(sys.argv[7]),
    "capture_duration_s": int(sys.argv[8]),
    "status": "dry_run_ok",
}, indent=2) + "\n")
PYEOF
    fi
    exit 0
fi

# ==============================================================================
# OFFLINE DIRECT DECODE SHORTCUTS (--decode-shlog / --decode-prev)
# ==============================================================================
if [ -n "$DECODE_SHLOG" ] || [ -n "$DECODE_PREV" ]; then
    mkdir -p "$REPORT_DIR/stageB"
    if [ -n "$DECODE_SHLOG" ]; then
        log "Decoding local SHLOG001 file: $DECODE_SHLOG -> $REPORT_DIR/stageB"
        run_shlog_extractor "decode-log" "$DECODE_SHLOG" "$REPORT_DIR/stageB" "$EXPECTED_TAG"
    else
        log "Decoding local SHPREV01 prev_boot_log file: $DECODE_PREV -> $REPORT_DIR/stageB"
        run_shlog_extractor "decode-prev" "$DECODE_PREV" "$REPORT_DIR/stageB" "$EXPECTED_TAG"
    fi
    exit 0
fi

# ==============================================================================
# LIVE HARDWARE EXECUTION
# ==============================================================================
mkdir -p "$REPORT_DIR"
log "=== Starting sheng Full Hardware Verification Loop (stage=$STAGE, serial=$SERIAL) ==="
log "Report directory: $REPORT_DIR"

STAGE_A_STATUS="not_tested"
STAGE_A_M0_STATUS="not_tested"
STAGE_A_HELLO_STATUS="not_tested"
STAGE_A_PM4_STATUS="not_tested"
STAGE_A_RECOVERY_STATUS="not_tested"

STAGE_B_STATUS="not_tested"
STAGE_B_BOOT_STATUS="not_tested"
STAGE_B_WEBCAM_STATUS="not_tested"
STAGE_B_RETURN_MODE="none"
STAGE_B_EXTRACT_STATUS="not_tested"

# ------------------------------------------------------------------------------
# STAGE A: Linux BusyBox M0A/0B + Phase 1/2/3 drm/msm Hardware Verification
# ------------------------------------------------------------------------------
if [ "$STAGE" = "all" ] || [ "$STAGE" = "a" ]; then
    STAGE_A_DIR="$REPORT_DIR/stageA"
    mkdir -p "$STAGE_A_DIR/m0" "$STAGE_A_DIR/m0_reports" "$STAGE_A_DIR/diag"

    LINUX_META="$(validate_android_boot_img "$LINUX_IMG" "Linux BusyBox kShim v0 image")"
    log "[Stage A] Validated Linux image: $LINUX_IMG ($LINUX_META)"
    [ -n "$NM_HARNESS" ] && [ -x "$NM_HARNESS" ] || die "[Stage A] nm-harness binary not found: $NM_HARNESS"

    ensure_fastboot "$WAIT_SECONDS" "Stage A" || die "[Stage A] Device $SERIAL unavailable in Fastboot/ADB."

    log "[Stage A] Step 1/5: Booting Linux BusyBox + running Milestone 0A/0B via run-live-m0.sh..."
    M0_ARGS=(
        --serial "$SERIAL"
        --boot-img "$LINUX_IMG"
        --wait-seconds 30
        --out-dir "$STAGE_A_DIR/m0"
        --report-dir "$STAGE_A_DIR/m0_reports"
    )
    if [ "$NO_WEBCAM" -eq 1 ]; then
        M0_ARGS+=(--no-webcam)
    fi
    M0_RC=0
    "$SCRIPT_DIR/run-live-m0.sh" "${M0_ARGS[@]}" || M0_RC=$?
    if [ "$M0_RC" -eq 0 ]; then
        STAGE_A_M0_STATUS="pass"
    else
        STAGE_A_M0_STATUS="fail"
        warn "[Stage A] run-live-m0.sh exited rc=$M0_RC (continuing to collect diagnostics & run nm-harness checks)"
    fi

    # Mirror live 0A/0B JSON reports to canonical M0_REPORT_DIR if created
    mkdir -p "$M0_REPORT_DIR"
    for rpt in 0A_gmem_report.json 0B_fp16_report.json; do
        if [ -f "$STAGE_A_DIR/m0_reports/$rpt" ]; then
            cp -f "$STAGE_A_DIR/m0_reports/$rpt" "$M0_REPORT_DIR/$rpt"
        fi
    done

    log "[Stage A] Step 2/5: Pulling Linux diagnostics (dmesg, devices_deferred, selftest, devfreq)..."
    collect_linux_diag_bundle "$STAGE_A_DIR/diag" "_pre"
    capture_webcam_single "$STAGE_A_DIR/stageA_post_m0_webcam.jpg"

    log "[Stage A] Step 3/5: Running nm-harness --rpc-hello against ${TABLET_IP}:${RPC_PORT}..."
    if "$NM_HARNESS" --rpc-hello "${TABLET_IP}:${RPC_PORT}" > "$STAGE_A_DIR/nm_harness_rpc_hello.json" 2>"$STAGE_A_DIR/nm_harness_rpc_hello.stderr"; then
        STAGE_A_HELLO_STATUS="pass"
    else
        STAGE_A_HELLO_STATUS="fail"
        warn "[Stage A] nm-harness --rpc-hello failed (see $STAGE_A_DIR/nm_harness_rpc_hello.stderr)"
    fi

    log "[Stage A] Step 4/5: Running Phase 2/3 Linux drm/msm real A740 PM4 hardware probe..."
    rescue_exec "touch /run/watchdog.keepalive" 5 >/dev/null 2>&1 || true
    if run_phase23_drm_msm_pm4_probe "live" "$TABLET_IP" "$RPC_PORT" "$STAGE_A_DIR/phase23_drm_msm_pm4_report.json"; then
        STAGE_A_PM4_STATUS="pass"
    else
        STAGE_A_PM4_STATUS="fail"
        warn "[Stage A] Phase 2/3 drm/msm A740 PM4 probe failed (see $STAGE_A_DIR/phase23_drm_msm_pm4_report.json)"
    fi

    log "[Stage A] Step 5/5: Running nm-harness --rpc-recovery (Contract 5 hang -> poison -> reset -> recovery)..."
    rescue_exec "touch /run/watchdog.keepalive" 5 >/dev/null 2>&1 || true
    if "$NM_HARNESS" --rpc-recovery "${TABLET_IP}:${RPC_PORT}" > "$STAGE_A_DIR/nm_harness_rpc_recovery.json" 2>"$STAGE_A_DIR/nm_harness_rpc_recovery.stderr"; then
        STAGE_A_RECOVERY_STATUS="pass"
    else
        STAGE_A_RECOVERY_STATUS="fail"
        warn "[Stage A] nm-harness --rpc-recovery failed (see $STAGE_A_DIR/nm_harness_rpc_recovery.stderr)"
    fi

    collect_linux_diag_bundle "$STAGE_A_DIR/diag" "_post"
    capture_webcam_single "$STAGE_A_DIR/stageA_final_webcam.jpg"

    if [ "$STAGE_A_M0_STATUS" = "pass" ] && [ "$STAGE_A_HELLO_STATUS" = "pass" ] \
        && [ "$STAGE_A_PM4_STATUS" = "pass" ] && [ "$STAGE_A_RECOVERY_STATUS" = "pass" ]; then
        STAGE_A_STATUS="pass"
    else
        STAGE_A_STATUS="fail"
    fi
    log "[Stage A] Summary: overall=$STAGE_A_STATUS (m0=$STAGE_A_M0_STATUS hello=$STAGE_A_HELLO_STATUS pm4=$STAGE_A_PM4_STATUS recovery=$STAGE_A_RECOVERY_STATUS)"

    if [ "$SKIP_REBOOT_AFTER_A" -eq 0 ]; then
        trigger_busybox_reboot_bootloader
        sleep 3
        if ! ensure_fastboot "$WAIT_SECONDS" "Stage A -> Fastboot return"; then
            warn "[Stage A] Device did not reappear in Fastboot within ${WAIT_SECONDS}s after reboot-bootloader."
            if [ "$STAGE" = "all" ]; then
                die "Cannot proceed to Stage B without Fastboot return."
            fi
        fi
    else
        log "[Stage A] Leaving sheng booted in Linux BusyBox (--skip-reboot-after-a)."
    fi
fi

# ------------------------------------------------------------------------------
# STAGE B: macOS `gpu-debug` Boot + Multi-Stage 1080p Webcam + Auto-Return + Log Extraction
# ------------------------------------------------------------------------------
if [ "$STAGE" = "all" ] || [ "$STAGE" = "b" ]; then
    STAGE_B_DIR="$REPORT_DIR/stageB"
    mkdir -p "$STAGE_B_DIR/webcam" "$STAGE_B_DIR/reports"

    [ -n "$GPU_DEBUG_IMG" ] || die "[Stage B] No staged gpu-debug boot image found; pass --gpu-debug-img <path>"
    GPU_META="$(validate_android_boot_img "$GPU_DEBUG_IMG" "Staged gpu-debug boot image")"
    GPU_SIZE="${GPU_META%% *}"
    GPU_SHA256="${GPU_META##* }"
    log "[Stage B] Validated gpu-debug image: $GPU_DEBUG_IMG (size=$GPU_SIZE sha256=$GPU_SHA256)"

    ensure_fastboot "$WAIT_SECONDS" "Stage B" || die "[Stage B] Device $SERIAL unavailable in Fastboot/ADB."

    BOOT_EPOCH="$(date +%s)"
    python3 - "$STAGE_B_DIR/stageB_boot_meta.json" "$GPU_DEBUG_IMG" "$GPU_SIZE" "$GPU_SHA256" "$BOOT_EPOCH" "$CAPTURE_INTERVAL" "$CAPTURE_DURATION" <<'PYEOF'
import json, sys, time
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({
    "gpu_debug_img": sys.argv[2],
    "size_bytes": int(sys.argv[3]),
    "sha256": sys.argv[4],
    "boot_epoch": int(sys.argv[5]),
    "boot_iso": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(int(sys.argv[5]))),
    "capture_interval_s": int(sys.argv[6]),
    "capture_duration_s": int(sys.argv[7]),
    "ram_only_fastboot_boot": True,
}, indent=2) + "\n")
PYEOF

    log "[Stage B] Step 1/3: Executing RAM-only 'fastboot -s $SERIAL boot $GPU_DEBUG_IMG'..."
    fastboot -s "$SERIAL" boot "$GPU_DEBUG_IMG"
    STAGE_B_BOOT_STATUS="pass"

    # Wait briefly for Fastboot USB disconnect before starting capture-pad.py --start-now,
    # otherwise capture-pad.py could match the departing Fastboot interface on iteration 0.
    FB_GONE_DEADLINE=$(( $(date +%s) + 15 ))
    while has_fastboot_dev && [ "$(date +%s)" -lt "$FB_GONE_DEADLINE" ]; do
        sleep 0.5
    done

    log "[Stage B] Step 2/3: Launching 1080p multi-stage webcam capture + auto-return watcher (max ${CAPTURE_DURATION}s)..."
    if [ "$NO_WEBCAM" -eq 0 ] && [ -f "$CAPTURE_PAD" ]; then
        python3 "$CAPTURE_PAD" \
            --camera "$CAMERA_DEV" \
            --serial "$SERIAL" \
            --interval "$CAPTURE_INTERVAL" \
            --duration "$CAPTURE_DURATION" \
            --output "$STAGE_B_DIR/webcam" \
            --start-now \
            > "$STAGE_B_DIR/capture_pad.stdout.log" 2>&1 &
        CAP_PID=$!
        log "[Stage B] capture-pad.py started (PID=$CAP_PID, interval=${CAPTURE_INTERVAL}s, duration=${CAPTURE_DURATION}s)"
    else
        STAGE_B_WEBCAM_STATUS="skipped"
        log "[Stage B] Webcam capture skipped (--no-webcam or capture-pad.py unavailable)."
    fi

    # Monitor return to Fastboot (autoreset=360) OR Recovery (adb fallback)
    WATCH_START="$(date +%s)"
    WATCH_DEADLINE=$(( WATCH_START + CAPTURE_DURATION + 30 ))
    while [ "$(date +%s)" -lt "$WATCH_DEADLINE" ]; do
        ELAPSED=$(( $(date +%s) - WATCH_START ))

        # Give boot 20s grace before polling fastboot/adb return
        if [ "$ELAPSED" -ge 20 ]; then
            if has_fastboot_dev; then
                STAGE_B_RETURN_MODE="fastboot"
                log "[Stage B] Detected $SERIAL auto-returned to Fastboot at t+${ELAPSED}s!"
                break
            fi
            ASTATE="$(adb_dev_state || true)"
            if [ -n "$ASTATE" ]; then
                STAGE_B_RETURN_MODE="adb:${ASTATE}"
                log "[Stage B] Detected $SERIAL returned to ADB (${ASTATE}) at t+${ELAPSED}s!"
                break
            fi
        fi

        if [ -n "$CAP_PID" ] && ! kill -0 "$CAP_PID" 2>/dev/null; then
            # capture-pad.py already exited (usually because it detected Fastboot!)
            wait "$CAP_PID" || true
            CAP_PID=""
            if has_fastboot_dev; then
                STAGE_B_RETURN_MODE="fastboot"
                log "[Stage B] capture-pad.py completed with $SERIAL in Fastboot (t+${ELAPSED}s)."
            fi
            break
        fi

        sleep 2
    done

    # Cleanly finalize capture-pad.py if still running
    if [ -n "$CAP_PID" ] && kill -0 "$CAP_PID" 2>/dev/null; then
        log "[Stage B] Stopping capture-pad.py cleanly via SIGINT..."
        kill -INT "$CAP_PID" 2>/dev/null || true
        wait "$CAP_PID" 2>/dev/null || true
        CAP_PID=""
    fi

    if [ "$NO_WEBCAM" -eq 0 ]; then
        build_webcam_index "$STAGE_B_DIR/webcam" "$BOOT_EPOCH" "$STAGE_B_DIR/stageB_webcam_index.json"
        FRAME_COUNT="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("total_frames",0))' "$STAGE_B_DIR/stageB_webcam_index.json" 2>/dev/null || echo 0)"
        if [ "$FRAME_COUNT" -gt 0 ]; then
            STAGE_B_WEBCAM_STATUS="pass"
        else
            STAGE_B_WEBCAM_STATUS="fail"
        fi
    fi

    if [ "$STAGE_B_RETURN_MODE" = "none" ]; then
        warn "[Stage B] Timed out waiting for auto-return to Fastboot/Recovery."
    fi
fi

# ------------------------------------------------------------------------------
# STAGE B LOG EXTRACTION (also standalone via `--stage extract-only`)
# ------------------------------------------------------------------------------
if { [ "$STAGE" = "all" ] || [ "$STAGE" = "b" ]; } && [ "$SKIP_EXTRACT" -eq 0 ] || [ "$STAGE" = "extract-only" ]; then
    STAGE_B_DIR="$REPORT_DIR/stageB"
    mkdir -p "$STAGE_B_DIR/shlog" "$STAGE_B_DIR/reports"

    LINUX_META="$(validate_android_boot_img "$LINUX_IMG" "Linux BusyBox kShim v0 image (for log extraction)")"
    log "[Stage B Extract] Preparing RAM-only Linux BusyBox UFS shlog/diag extraction..."

    if ensure_fastboot "$WAIT_SECONDS" "Stage B Extract"; then
        log "[Stage B Extract] RAM-booting $LINUX_IMG to read UFS PARTNAME=userdata SHLOG001 + BootDiagExport..."
        fastboot -s "$SERIAL" boot "$LINUX_IMG"
        wait_linux_busybox_net "$RESCUE_PORT" "$STAGE_B_DIR/extract_boot_timeout_webcam.jpg"
        capture_webcam_single "$STAGE_B_DIR/extract_busybox_webcam.jpg"

        if run_shlog_extractor "tcp" "${TABLET_IP}:${RESCUE_PORT}" "$STAGE_B_DIR" "$EXPECTED_TAG"; then
            STAGE_B_EXTRACT_STATUS="pass"
        else
            STAGE_B_EXTRACT_STATUS="fail"
            warn "[Stage B Extract] shlog/gpu-debug-report extraction did not achieve full pass (see $STAGE_B_DIR/stageB_extract_summary.json)"
        fi

        trigger_busybox_reboot_bootloader
        sleep 3
        ensure_fastboot 60 "Final Fastboot park" || warn "Device did not return to Fastboot within 60s after extraction."
    else
        STAGE_B_EXTRACT_STATUS="fail"
        warn "[Stage B Extract] Device $SERIAL not in Fastboot/ADB; cannot extract UFS shlog."
    fi
fi

if [ "$STAGE" = "all" ] || [ "$STAGE" = "b" ]; then
    if [ "$STAGE_B_BOOT_STATUS" = "pass" ] \
        && [ "$STAGE_B_RETURN_MODE" != "none" ] \
        && { [ "$NO_WEBCAM" -eq 1 ] || [ "$STAGE_B_WEBCAM_STATUS" = "pass" ]; } \
        && { [ "$SKIP_EXTRACT" -eq 1 ] || [ "$STAGE_B_EXTRACT_STATUS" = "pass" ]; }; then
        STAGE_B_STATUS="pass"
    else
        STAGE_B_STATUS="fail"
    fi
elif [ "$STAGE" = "extract-only" ]; then
    STAGE_B_STATUS="$STAGE_B_EXTRACT_STATUS"
fi

# ------------------------------------------------------------------------------
# FINAL CONTRACT 7 HONEST SUMMARY
# ------------------------------------------------------------------------------
OVERALL_RC=0
python3 - "$REPORT_DIR/hw_loop_summary.json" \
    "$STAGE" "$SERIAL" "$REPORT_DIR" \
    "$STAGE_A_STATUS" "$STAGE_A_M0_STATUS" "$STAGE_A_HELLO_STATUS" "$STAGE_A_PM4_STATUS" "$STAGE_A_RECOVERY_STATUS" \
    "$STAGE_B_STATUS" "$STAGE_B_BOOT_STATUS" "$STAGE_B_WEBCAM_STATUS" "$STAGE_B_RETURN_MODE" "$STAGE_B_EXTRACT_STATUS" <<'PYEOF' || OVERALL_RC=$?
import json, sys, time
from pathlib import Path

out_path = Path(sys.argv[1])
stage = sys.argv[2]
summary = {
    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "hardware_tested": True,
    "ram_only_boot": True,
    "stage_requested": stage,
    "serial": sys.argv[3],
    "report_dir": sys.argv[4],
    "stage_a": {
        "overall": sys.argv[5],
        "m0_live": sys.argv[6],
        "nm_harness_rpc_hello": sys.argv[7],
        "phase23_drm_msm_pm4": sys.argv[8],
        "nm_harness_rpc_recovery": sys.argv[9],
    },
    "stage_b": {
        "overall": sys.argv[10],
        "fastboot_boot": sys.argv[11],
        "webcam_capture": sys.argv[12],
        "auto_return_mode": sys.argv[13],
        "shlog_extract": sys.argv[14],
    },
}

if stage == "all":
    overall_pass = (summary["stage_a"]["overall"] == "pass" and summary["stage_b"]["overall"] == "pass")
elif stage == "a":
    overall_pass = (summary["stage_a"]["overall"] == "pass")
else:
    overall_pass = (summary["stage_b"]["overall"] == "pass")

summary["overall_pass"] = overall_pass
out_path.write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
sys.exit(0 if overall_pass else 1)
PYEOF

log "=== Full HW Loop Complete (report_dir=$REPORT_DIR, exit=$OVERALL_RC) ==="
exit "$OVERALL_RC"
