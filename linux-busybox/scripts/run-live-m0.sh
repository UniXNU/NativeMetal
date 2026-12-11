#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-2-Clause-Patent
# One-shot host orchestrator for live sheng Linux BusyBox boot & Milestone 0A/0B.
#
# Flow:
#   1. Detect sheng (29d9c0be) in `fastboot devices`, OR in Recovery/Android via
#      `adb devices` (automatically running `adb reboot bootloader` and waiting
#      for fastboot).
#   2. Execute `fastboot boot out/boot-sheng-busybox.img`.
#   3. Wait for USB Gadget CDC-ECM/NCM/RNDIS interface (host MAC 02:73:68:65:6e:68)
#      and configure 10.42.74.1/24 MTU 1500 via scripts/host-usb-net.sh.
#   4. Capture a 1080p webcam verification frame from /dev/video0 if present.
#   5. Over frozen binary NMRP v1.0 TCP (10.42.74.2:7400) + rescue telnet (2323):
#      - HELLO (verify chip_id=0x43050a01, gmem_bytes, devfreq_cur_hz)
#      - Fetch /run/boot-selftest.json & /run/devfreq-thermal.json
#      - RUN_TURNIP_COMPARE --probe
#      - RUN_TURNIP_COMPARE --bench-0a -> reports/0A_gmem_report.json
#      - RUN_TURNIP_COMPARE --bench-0b -> reports/0B_fp16_report.json
#
# Strict Contract 7: never synthesizes pass reports on failure or offline runs.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

SERIAL="${SHENG_SERIAL:-29d9c0be}"
if [ -z "${BOOT_IMG:-}" ]; then
    if [ -f "$ROOT_DIR/out/boot-sheng-kshim-v0.img" ]; then
        BOOT_IMG="$ROOT_DIR/out/boot-sheng-kshim-v0.img"
    else
        BOOT_IMG="$ROOT_DIR/out/boot-sheng-busybox.img"
    fi
fi
HOST_IP="${HOST_IP:-10.42.74.1/24}"
TABLET_IP="${TABLET_IP:-10.42.74.2}"
RPC_PORT="${RPC_PORT:-7400}"
TELNET_PORT="${TELNET_PORT:-2323}"
MTU="${MTU:-1500}"
OUT_DIR="${OUT_DIR:-$ROOT_DIR/out/live-m0}"
REPORT_DIR="${REPORT_DIR:-$ROOT_DIR/reports}"
WAIT_SECONDS=0
SKIP_BOOT=0
NO_WEBCAM=0
SELF_CHECK_ONLY=0
REBOOT_BOOTLOADER=0
WEBCAM_DEV="${WEBCAM_DEV:-/dev/video0}"

usage() {
    cat <<EOF
Usage: $(basename "$0") [options]
  --serial <id>          Device serial (default: $SERIAL)
  --boot-img <path>      Boot image (default: $BOOT_IMG)
  --wait-seconds <N>     Poll up to N seconds for fastboot/adb device (default: 0)
  --skip-boot            Skip fastboot/adb & host-usb-net (use already-running RPC endpoint)
  --rpc-host <ip>        Override RPC host IP (default: $TABLET_IP)
  --rpc-port <port>      Override RPC TCP port (default: $RPC_PORT)
  --telnet-port <port>   Override rescue shell port (default: $TELNET_PORT; 0 disables)
  --out-dir <dir>        Diagnostic output dir (default: $OUT_DIR)
  --report-dir <dir>     Live M0A/M0B JSON output dir (default: $REPORT_DIR)
  --no-webcam            Skip /dev/video0 webcam capture
  --reboot-bootloader    Reboot sheng back to Fastboot via rescue shell after completion
  --self-check-only      Run HELLO + turnip-runner --self-check only (offline harness test)
  -h, --help             Show this help
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --serial)            SERIAL="$2"; shift 2 ;;
        --boot-img)          BOOT_IMG="$2"; shift 2 ;;
        --wait-seconds)      WAIT_SECONDS="$2"; shift 2 ;;
        --skip-boot)         SKIP_BOOT=1; shift ;;
        --rpc-host)          TABLET_IP="$2"; shift 2 ;;
        --rpc-port)          RPC_PORT="$2"; shift 2 ;;
        --telnet-port)       TELNET_PORT="$2"; shift 2 ;;
        --out-dir)           OUT_DIR="$2"; shift 2 ;;
        --report-dir)        REPORT_DIR="$2"; shift 2 ;;
        --no-webcam)         NO_WEBCAM=1; shift ;;
        --reboot-bootloader) REBOOT_BOOTLOADER=1; shift ;;
        --self-check-only)   SELF_CHECK_ONLY=1; shift ;;
        -h|--help)           usage; exit 0 ;;
        *)                   echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

mkdir -p "$OUT_DIR" "$REPORT_DIR"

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

capture_webcam() {
    local dst="$1"
    if [ "$NO_WEBCAM" -eq 1 ]; then
        return 0
    fi
    if [ -c "$WEBCAM_DEV" ] && command -v ffmpeg >/dev/null 2>&1; then
        echo "[run-live-m0] Capturing 1080p MJPEG webcam frame from $WEBCAM_DEV -> $dst"
        ffmpeg -nostdin -hide_banner -loglevel error -y \
            -f v4l2 -input_format mjpeg -video_size 1920x1080 -i "$WEBCAM_DEV" \
            -vf "select=gte(n\,20)" -frames:v 1 -q:v 2 "$dst" || \
            echo "[run-live-m0] WARN: webcam capture failed (non-fatal)" >&2
    else
        echo "[run-live-m0] Webcam skipped ($WEBCAM_DEV or ffmpeg unavailable)"
    fi
}

if [ "$SKIP_BOOT" -eq 0 ]; then
    if [ ! -f "$BOOT_IMG" ]; then
        echo "ERROR: Boot image not found: $BOOT_IMG" >&2
        echo "Build it first with: $ROOT_DIR/build-initramfs.sh" >&2
        exit 1
    fi

    echo "[run-live-m0] Checking device $SERIAL in fastboot or adb (recovery/device)..."
    deadline=$(( $(date +%s) + WAIT_SECONDS ))
    MODE="none"
    while true; do
        if has_fastboot_dev; then
            MODE="fastboot"
            break
        fi
        ASTATE="$(adb_dev_state || true)"
        if [ -n "$ASTATE" ]; then
            MODE="adb:$ASTATE"
            break
        fi
        if [ "$(date +%s)" -ge "$deadline" ]; then
            break
        fi
        sleep 1
    done

    if [ "$MODE" = "none" ]; then
        echo "ERROR: Device $SERIAL not found in fastboot or adb." >&2
        echo "--- fastboot devices ---" >&2
        fastboot devices >&2 || true
        echo "--- adb devices ---" >&2
        adb devices >&2 || true
        echo "--- lsusb ---" >&2
        lsusb >&2 || true
        exit 1
    fi

    if [ "$MODE" != "fastboot" ]; then
        echo "[run-live-m0] Detected $SERIAL in $MODE -> rebooting to bootloader via adb..."
        adb -s "$SERIAL" reboot bootloader
        fb_deadline=$(( $(date +%s) + 45 ))
        while ! has_fastboot_dev; do
            if [ "$(date +%s)" -ge "$fb_deadline" ]; then
                echo "ERROR: Timed out (45s) waiting for $SERIAL in fastboot after adb reboot bootloader." >&2
                exit 1
            fi
            sleep 1
        done
    fi

    echo "[run-live-m0] Booting $BOOT_IMG on $SERIAL via fastboot boot..."
    fastboot -s "$SERIAL" boot "$BOOT_IMG"

    echo "[run-live-m0] Waiting up to 45s for sheng USB Gadget interface..."
    usb_deadline=$(( $(date +%s) + 45 ))
    IFACE=""
    while true; do
        if IFACE="$(find_usb_gadget_iface)"; then
            break
        fi
        if [ "$(date +%s)" -ge "$usb_deadline" ]; then
            echo "ERROR: Timed out waiting for sheng USB Gadget interface after fastboot boot." >&2
            capture_webcam "$OUT_DIR/live_boot_timeout_webcam.jpg"
            ip -br link >&2 || true
            lsusb >&2 || true
            exit 1
        fi
        sleep 1
    done
    echo "[run-live-m0] Detected USB Gadget interface: $IFACE"
    "$SCRIPT_DIR/host-usb-net.sh" "$HOST_IP" "$TABLET_IP" "$MTU"

    echo "[run-live-m0] Waiting up to 30s for NMRP RPC ${TABLET_IP}:${RPC_PORT}..."
    python3 - "$TABLET_IP" "$RPC_PORT" <<'PYEOF'
import socket, sys, time
host, port = sys.argv[1], int(sys.argv[2])
deadline = time.time() + 30.0
last_err = None
while time.time() < deadline:
    try:
        with socket.create_connection((host, port), timeout=2.0):
            print(f"[run-live-m0] RPC endpoint {host}:{port} reachable.")
            sys.exit(0)
    except OSError as e:
        last_err = e
        time.sleep(0.5)
print(f"ERROR: Timed out waiting for {host}:{port}: {last_err}", file=sys.stderr)
sys.exit(1)
PYEOF
    capture_webcam "$OUT_DIR/live_boot_webcam.jpg"
fi

echo "[run-live-m0] Executing live NMRP v1.0 sequence against ${TABLET_IP}:${RPC_PORT}..."
RC=0
python3 - "$TABLET_IP" "$RPC_PORT" "$TELNET_PORT" "$OUT_DIR" "$REPORT_DIR" "$SELF_CHECK_ONLY" <<'PYEOF' || RC=$?
import json
import socket
import struct
import sys
import time
import zlib
from pathlib import Path

HOST = sys.argv[1]
RPC_PORT = int(sys.argv[2])
TELNET_PORT = int(sys.argv[3])
OUT_DIR = Path(sys.argv[4])
REPORT_DIR = Path(sys.argv[5])
SELF_CHECK_ONLY = (sys.argv[6] == "1")

MAGIC = 0x4E4D5250
VER = 1
MSG_HELLO = 1
MSG_QUERY_COUNTERS = 48
MSG_RUN_TURNIP_COMPARE = 80
MSG_ERROR_REPLY = 255
FLAG_IS_RESPONSE = 1 << 0
FLAG_IS_ERROR = 1 << 1
EXPECTED_CHIP_ID = 0x43050A01


def crc32(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def make_frame(msg_type: int, req_id: int, sess_id: int, payload: bytes = b"") -> bytes:
    hdr28 = struct.pack("<IHHQIII", MAGIC, VER, msg_type, req_id, sess_id, len(payload), 0)
    return hdr28 + struct.pack("<I", crc32(hdr28 + payload)) + payload


def recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise RuntimeError(f"Unexpected EOF after {len(buf)}/{n} bytes")
        buf.extend(chunk)
    return bytes(buf)


def rpc_call(sock: socket.socket, msg_type: int, req_id: int, payload: bytes = b"", timeout: float = 30.0):
    sock.settimeout(timeout)
    sock.sendall(make_frame(msg_type, req_id, 0, payload))
    hdr = recv_exact(sock, 32)
    magic, ver, rtype, rreq, rsess, rlen, rflags, rcrc = struct.unpack("<IHHQIIII", hdr)
    body = recv_exact(sock, rlen) if rlen else b""
    calc = crc32(hdr[:28] + body)
    if magic != MAGIC or ver != VER or calc != rcrc:
        raise RuntimeError(f"Corrupt NMRP frame: magic=0x{magic:08x} ver={ver} crc_ok={calc == rcrc}")
    if rtype == MSG_ERROR_REPLY or (rflags & FLAG_IS_ERROR):
        err_code, res_class = struct.unpack("<II", body[:8]) if len(body) >= 8 else (0, 5)
        detail = body[16:].decode("utf-8", errors="replace") if len(body) > 16 else ""
        raise RuntimeError(f"NMRP error reply for msg={msg_type}: err={err_code} class={res_class} detail={detail}")
    if rtype != msg_type or not (rflags & FLAG_IS_RESPONSE):
        raise RuntimeError(f"Unexpected reply type={rtype} flags=0x{rflags:x} for msg={msg_type}")
    return body


def fetch_telnet_file(host: str, port: int, remote_path: str) -> str | None:
    if port <= 0:
        return None
    marker_begin = f"__BEGIN_{int(time.time()*1000)}__"
    marker_end = f"__END_{int(time.time()*1000)}__"
    try:
        with socket.create_connection((host, port), timeout=5.0) as ts:
            ts.settimeout(5.0)
            time.sleep(0.3)
            try:
                ts.recv(4096)
            except socket.timeout:
                pass
            cmd = f"echo {marker_begin}; cat {remote_path} 2>/dev/null; echo; echo {marker_end}; exit\n"
            ts.sendall(cmd.encode("ascii"))
            raw = bytearray()
            deadline = time.time() + 8.0
            while time.time() < deadline:
                try:
                    chunk = ts.recv(4096)
                    if not chunk:
                        break
                    raw.extend(chunk)
                    if marker_end.encode("ascii") in raw:
                        break
                except socket.timeout:
                    break
        text = raw.decode("utf-8", errors="replace").replace("\r\n", "\n")
        # Find the last occurrence of marker_begin (skipping echoed command line)
        idx_e = text.rfind(marker_end)
        if idx_e < 0:
            return None
        idx_b = text.rfind(marker_begin, 0, idx_e)
        if idx_b < 0:
            return None
        payload = text[idx_b + len(marker_begin):idx_e].strip()
        return payload if payload else None
    except OSError:
        return None


summary = {
    "rpc_endpoint": f"{HOST}:{RPC_PORT}",
    "self_check_only": SELF_CHECK_ONLY,
    "overall_pass": False,
}

with socket.create_connection((HOST, RPC_PORT), timeout=15.0) as sock:
    # 1. HELLO
    hello_raw = rpc_call(sock, MSG_HELLO, 1)
    if len(hello_raw) < 64:
        raise RuntimeError(f"Short HELLO payload: {len(hello_raw)} B")
    (
        chip_id, gmem_bytes, gmem_base, as_gen, max_frame, max_bos,
        max_bo_bytes, max_ibs, max_inflight, fw_flags, gmu_flags, devfreq_cur_hz,
    ) = struct.unpack("<IIQQIIQIIIIQ", hello_raw[:64])
    hello = {
        "chip_id": f"0x{chip_id:08x}",
        "chip_id_matches_a740": (chip_id == EXPECTED_CHIP_ID),
        "gmem_bytes": gmem_bytes,
        "gmem_base": f"0x{gmem_base:016x}",
        "address_space_generation": as_gen,
        "max_frame_bytes": max_frame,
        "max_bos_per_session": max_bos,
        "max_bo_bytes_per_session": max_bo_bytes,
        "max_ibs_per_submit": max_ibs,
        "max_inflight_requests": max_inflight,
        "fw_flags": f"0x{fw_flags:08x}",
        "gmu_flags": f"0x{gmu_flags:08x}",
        "devfreq_cur_hz": devfreq_cur_hz,
    }
    (OUT_DIR / "live_hello.json").write_text(json.dumps(hello, indent=2) + "\n")
    summary["hello"] = hello
    print(f"[run-live-m0] HELLO: chip_id={hello['chip_id']} gmem={gmem_bytes} devfreq_hz={devfreq_cur_hz}")

    if SELF_CHECK_ONLY:
        sc_raw = rpc_call(sock, MSG_RUN_TURNIP_COMPARE, 2, b"--self-check", timeout=30.0)
        sc = json.loads(sc_raw.decode("utf-8"))
        (OUT_DIR / "turnip_self_check.json").write_text(json.dumps(sc, indent=2) + "\n")
        summary["turnip_self_check"] = sc
        summary["overall_pass"] = bool(hello["chip_id_matches_a740"] and sc.get("ok"))
        print(json.dumps(summary, indent=2))
        sys.exit(0 if summary["overall_pass"] else 1)

    # 2. Fetch boot selftest & devfreq/thermal baseline
    selftest_txt = fetch_telnet_file(HOST, TELNET_PORT, "/run/boot-selftest.json")
    if selftest_txt:
        try:
            st = json.loads(selftest_txt)
            (OUT_DIR / "live_boot_selftest.json").write_text(json.dumps(st, indent=2) + "\n")
            summary["boot_selftest_overall_pass"] = st.get("overall_pass")
            print(f"[run-live-m0] boot-selftest.json fetched: overall_pass={st.get('overall_pass')}")
        except json.JSONDecodeError:
            (OUT_DIR / "live_boot_selftest.raw.txt").write_text(selftest_txt)
            summary["boot_selftest_overall_pass"] = None
    else:
        summary["boot_selftest_overall_pass"] = None

    df_txt = fetch_telnet_file(HOST, TELNET_PORT, "/run/devfreq-thermal.json")
    if df_txt:
        try:
            df = json.loads(df_txt)
            (OUT_DIR / "live_devfreq_thermal.json").write_text(json.dumps(df, indent=2) + "\n")
        except json.JSONDecodeError:
            (OUT_DIR / "live_devfreq_thermal.raw.txt").write_text(df_txt)
    cnt_raw = rpc_call(sock, MSG_QUERY_COUNTERS, 2, b"", timeout=30.0)
    try:
        cnt = json.loads(cnt_raw.decode("utf-8"))
        (OUT_DIR / "live_counters.json").write_text(json.dumps(cnt, indent=2) + "\n")
        summary["counters"] = cnt
    except json.JSONDecodeError:
        (OUT_DIR / "live_counters.raw.txt").write_text(cnt_raw.decode("utf-8", errors="replace"))

    # 3. Isolated Turnip --probe
    print("[run-live-m0] Running isolated turnip-runner --probe...")
    probe_raw = rpc_call(sock, MSG_RUN_TURNIP_COMPARE, 3, b"--probe", timeout=60.0)
    probe = json.loads(probe_raw.decode("utf-8"))
    (OUT_DIR / "live_turnip_probe.json").write_text(json.dumps(probe, indent=2) + "\n")
    summary["turnip_probe_ok"] = bool(probe.get("ok"))
    print(f"[run-live-m0] turnip --probe ok={probe.get('ok')} devices={probe.get('device_count')}")

    # 4. Milestone 0A (--bench-0a)
    print("[run-live-m0] Running Milestone 0A (turnip-runner --bench-0a)...")
    m0a_raw = rpc_call(sock, MSG_RUN_TURNIP_COMPARE, 4, b"--bench-0a", timeout=180.0)
    m0a = json.loads(m0a_raw.decode("utf-8"))
    m0a_path = REPORT_DIR / "0A_gmem_report.json"
    m0a_path.write_text(json.dumps(m0a, indent=2) + "\n")
    summary["m0a"] = {
        "report": str(m0a_path),
        "live_hw_status": m0a.get("live_hw_status"),
        "all_controls_pixel_exact": m0a.get("pixel_result", {}).get("all_controls_pixel_exact"),
        "m2v_feedback_loop_overrides_tu_debug_gmem": m0a.get("gmem_eligibility", {}).get("m2v_feedback_loop_overrides_tu_debug_gmem"),
    }
    print(f"[run-live-m0] Milestone 0A written -> {m0a_path} (status={m0a.get('live_hw_status')})")

    # 5. Milestone 0B (--bench-0b)
    print("[run-live-m0] Running Milestone 0B (turnip-runner --bench-0b)...")
    m0b_raw = rpc_call(sock, MSG_RUN_TURNIP_COMPARE, 5, b"--bench-0b", timeout=180.0)
    m0b = json.loads(m0b_raw.decode("utf-8"))
    m0b_path = REPORT_DIR / "0B_fp16_report.json"
    m0b_path.write_text(json.dumps(m0b, indent=2) + "\n")
    summary["m0b"] = {
        "report": str(m0b_path),
        "live_hw_status": m0b.get("live_hw_status"),
        "ratios": m0b.get("ratios"),
        "attribution": m0b.get("attribution"),
    }
    print(f"[run-live-m0] Milestone 0B written -> {m0b_path} (status={m0b.get('live_hw_status')})")

    summary["overall_pass"] = bool(
        hello["chip_id_matches_a740"]
        and probe.get("ok")
        and m0a.get("live_hw_status") == "pass"
        and m0b.get("live_hw_status") == "pass"
    )

(OUT_DIR / "live_m0_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
sys.exit(0 if summary["overall_pass"] else 1)
PYEOF

if [ "$REBOOT_BOOTLOADER" -eq 1 ] && [ "$TELNET_PORT" -gt 0 ]; then
    echo "[run-live-m0] Triggering clean return to Fastboot via ${TABLET_IP}:${TELNET_PORT}..."
    python3 - "$TABLET_IP" "$TELNET_PORT" <<'PYEOF' || true
import socket, sys
with socket.create_connection((sys.argv[1], int(sys.argv[2])), timeout=5.0) as s:
    s.sendall(b"/bin/pm4-runner --reboot-bootloader || reboot -f\nexit\n")
PYEOF
fi
exit "$RC"
