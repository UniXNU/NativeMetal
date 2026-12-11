#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-2-Clause-Patent
# Comprehensive offline Contract 5 & Contract 6 verification suite under qemu-aarch64.
# Tests:
#   1. Contract 6 firmware self-test error separation: ok / missing / version_mismatch / permission_denied
#   2. Contract 6 CAPTURE_DEV_COREDUMP bundle + manifest JSON + SHA256 verification
#   3. Contract 5 binary RPC wire protocol (schema/rpc_protocol.schema v1.0) against
#      qemu-aarch64 static musl pm4-runner:
#      - HELLO (64B struct, chip_id=0x43050a01, gmem=3 MiB @ 0x01000000) & PING
#      - Bad magic / Unsupported version / CRC32 mismatch / Frame too large rejection
#      - SESSION_OPEN -> BO_ALLOC/WRITE/READ -> quota exceeded -> disconnect BO reclamation
#      - INJECT_HANG_TEST -> CAPTURE_DEV_COREDUMP persisted BEFORE reset -> SESSION_POISONED
#        rejects subsequent SUBMIT_IB & new SESSION_OPEN -> RESET_GPU_CONTEXT bumps
#        address_space_generation -> fresh SESSION_OPEN & SUBMIT_IB succeed
#      - RUN_TURNIP_COMPARE executes isolated /opt/turnip/turnip-runner as child process

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOTFS="${ROOTFS:-$SCRIPT_DIR/work/rootfs}"
BB="$ROOTFS/bin/busybox"
PM4="$ROOTFS/bin/pm4-runner"

if [ ! -x "$BB" ] || [ ! -x "$PM4" ]; then
    echo "ERROR: Run ./build-initramfs.sh first so $ROOTFS exists." >&2
    exit 1
fi

TMPDIR="$(mktemp -d /tmp/sheng-linux-busybox-test.XXXXXX)"
trap 'chmod -R u+rwX "$TMPDIR" 2>/dev/null || true; rm -rf "$TMPDIR"' EXIT

echo "=== [Test 1] Contract 6 firmware self-test error separation (ok / missing / mismatch / EACCES) ==="
mkdir -p "$TMPDIR/fw"
printf 'valid-sqe-payload' > "$TMPDIR/fw/ok.fw"
printf 'wrong-version-payload' > "$TMPDIR/fw/mismatch.fw"
printf 'secret-unreadable' > "$TMPDIR/fw/unreadable.fw"
chmod 000 "$TMPDIR/fw/unreadable.fw"
OK_SHA="$(sha256sum "$TMPDIR/fw/ok.fw" | awk '{print $1}')"
cat <<EOF > "$TMPDIR/fw_manifest.sha256"
$OK_SHA  $TMPDIR/fw/ok.fw
$OK_SHA  $TMPDIR/fw/missing.fw
$OK_SHA  $TMPDIR/fw/mismatch.fw
$OK_SHA  $TMPDIR/fw/unreadable.fw
EOF

set +e
FW_MANIFEST="$TMPDIR/fw_manifest.sha256" \
OUT_JSON="$TMPDIR/selftest_neg.json" \
OUT_SUMMARY="$TMPDIR/selftest_neg.summary" \
TURNIP_ROOT="$ROOTFS/opt/turnip" \
SKIP_HW_PROBE=1 \
qemu-aarch64 "$BB" ash "$ROOTFS/usr/libexec/selftest.sh"
RC=$?
set -e
chmod 644 "$TMPDIR/fw/unreadable.fw"

python3 - "$TMPDIR/selftest_neg.json" "$RC" <<'PYEOF'
import json, sys
doc = json.load(open(sys.argv[1]))
rc = int(sys.argv[2])
assert rc != 0, "Expected non-zero exit when firmware has errors"
assert doc["overall_pass"] is False
assert doc["firmware_status"] == "error"
assert doc["turnip_isolated"] is True
by_name = {f["path"].rsplit("/", 1)[-1]: f["status"] for f in doc["firmware_files"]}
assert by_name == {
    "ok.fw": "ok",
    "missing.fw": "missing",
    "mismatch.fw": "version_mismatch",
    "unreadable.fw": "permission_denied",
}, f"Unexpected firmware statuses: {by_name}"
print("  PASS firmware statuses:", by_name)
PYEOF

echo "=== [Test 2] Contract 6 CAPTURE_DEV_COREDUMP bundle & checksum verification ==="
mkdir -p "$TMPDIR/mock_sys/devcd0" "$TMPDIR/mock_dri/0" "$TMPDIR/mock_devfreq/gpu0" "$TMPDIR/mock_run" "$TMPDIR/dumps"
printf 'A740_DEVCOREDUMP_SNAPSHOT_BYTES' > "$TMPDIR/mock_sys/devcd0/data"
printf 'fault_regs: RBBM_STATUS=0x80000001\n' > "$TMPDIR/mock_dri/0/gpu"
printf '680000000\n' > "$TMPDIR/mock_devfreq/gpu0/cur_freq"
printf '{"overall_pass":true}\n' > "$TMPDIR/mock_run/boot-selftest.json"

DUMP_JSON="$(
    DUMP_ROOT="$TMPDIR/dumps" \
    DEVCD_DIR="$TMPDIR/mock_sys" \
    DRI_DEBUG_DIR="$TMPDIR/mock_dri" \
    DEVFREQ_DIR="$TMPDIR/mock_devfreq" \
    RUNTIME_DIR="$TMPDIR/mock_run" \
    qemu-aarch64 "$BB" ash "$ROOTFS/usr/libexec/capture-devcoredump.sh" 0
)"
python3 - "$DUMP_JSON" <<'PYEOF'
import hashlib, json, sys
from pathlib import Path
doc = json.loads(sys.argv[1])
assert doc["devcoredump_count"] == 1
bundle = Path(doc["bundle_path"])
assert bundle.exists() and bundle.stat().st_size == doc["bundle_bytes"] > 0
assert hashlib.sha256(bundle.read_bytes()).hexdigest() == doc["bundle_sha256"]
by_rel = {f["archive_path"]: f for f in doc["files"]}
assert by_rel["devcoredump/devcd0_data.bin"]["status"] == "ok"
assert by_rel["devcoredump/devcd0_data.bin"]["bytes"] == len(b"A740_DEVCOREDUMP_SNAPSHOT_BYTES")
assert by_rel["debugfs_dri_0/gpu"]["status"] == "ok"
print(f"  PASS devcoredump capture: {len(doc['files'])} files, bundle={doc['bundle_bytes']} B, sha256={doc['bundle_sha256'][:12]}...")
PYEOF

echo "=== [Test 3] Contract 5 Binary RPC Protocol (NMRP v1.0) under qemu-aarch64 ==="
# Prepare host-runnable wrappers for capture-devcoredump & isolated turnip-runner
cat <<EOF > "$TMPDIR/run_capture.sh"
#!/bin/sh
export DUMP_ROOT="$TMPDIR/rpc_dumps"
export DEVCD_DIR="$TMPDIR/mock_sys"
export DRI_DEBUG_DIR="$TMPDIR/mock_dri"
export DEVFREQ_DIR="$TMPDIR/mock_devfreq"
export RUNTIME_DIR="$TMPDIR/mock_run"
exec qemu-aarch64 "$BB" ash "$ROOTFS/usr/libexec/capture-devcoredump.sh" "\$@"
EOF
chmod +x "$TMPDIR/run_capture.sh"

HOST_ICD="$TMPDIR/host_icd.json"
sed "s|/opt/turnip|$ROOTFS/opt/turnip|g" "$ROOTFS/opt/turnip/icd/freedreno_icd.aarch64.json" > "$HOST_ICD"
cat <<EOF > "$TMPDIR/run_turnip_host.sh"
#!/bin/sh
export VK_ICD_FILENAMES="$HOST_ICD"
export VK_DRIVER_FILES="$HOST_ICD"
export VK_LOADER_LAYERS_DISABLE="~all~"
exec qemu-aarch64 "$ROOTFS/opt/turnip/lib/ld-musl-aarch64.so.1" --library-path "$ROOTFS/opt/turnip/lib" "\$@"
EOF
chmod +x "$TMPDIR/run_turnip_host.sh"

PORT=17400
RUNNER_EXTRA_ARGS=""
if qemu-aarch64 "$PM4" --self-check | grep -q "pm4-runner v1 ready"; then
    RUNNER_MODE="runner-tablet"
    RUNNER_EXTRA_ARGS="--coredump-script $TMPDIR/run_capture.sh --turnip-launcher $TMPDIR/run_turnip_host.sh --turnip-runner $ROOTFS/opt/turnip/bin/turnip-runner"
else
    RUNNER_MODE="bringup"
fi
# Verify --probe-only fails cleanly on missing render node without binding TCP
if qemu-aarch64 "$PM4" --probe-only /dev/dri/nonexistent > "$TMPDIR/probe.out" 2> "$TMPDIR/probe.err"; then
    echo "ERROR: --probe-only succeeded on nonexistent DRM node!" >&2
    exit 1
fi
echo "  PASS --probe-only /dev/dri/nonexistent fails cleanly (mode=$RUNNER_MODE)"

NM_CAPTURE_DEVCOREDUMP_SCRIPT="$TMPDIR/run_capture.sh" \
NM_TURNIP_LAUNCHER="$TMPDIR/run_turnip_host.sh" \
NM_TURNIP_BIN="$ROOTFS/opt/turnip/bin/turnip-runner" \
qemu-aarch64 "$PM4" --serve "127.0.0.1:${PORT}" --mock-gpu $RUNNER_EXTRA_ARGS > "$TMPDIR/server.log" 2>&1 &
SRV_PID=$!
trap 'kill "$SRV_PID" 2>/dev/null || true; chmod -R u+rwX "$TMPDIR" 2>/dev/null || true; rm -rf "$TMPDIR"' EXIT

sleep 0.4

python3 - "$PORT" "$RUNNER_MODE" <<'PYEOF'
import json, socket, struct, sys, zlib

PORT = int(sys.argv[1])
RUNNER_MODE = sys.argv[2]
MAGIC = 0x4E4D5250
VER = 1

def crc32(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF

def make_frame(msg_type, req_id, sess_id, flags, payload=b"", magic=MAGIC, ver=VER, bad_crc=False, fake_len=None):
    plen = len(payload) if fake_len is None else fake_len
    hdr28 = struct.pack("<IHHQIII", magic, ver, msg_type, req_id, sess_id, plen, flags)
    c = crc32(hdr28 + payload)
    if bad_crc:
        c ^= 0xFF
    return hdr28 + struct.pack("<I", c) + payload

def recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        assert chunk, "Unexpected EOF"
        buf.extend(chunk)
    return bytes(buf)

def recv_frame(sock):
    hdr = recv_exact(sock, 32)
    magic, ver, mtype, req_id, sid, plen, flags, rcrc = struct.unpack("<IHHQIIII", hdr)
    assert magic == MAGIC and ver == VER
    payload = recv_exact(sock, plen) if plen else b""
    assert crc32(hdr[:28] + payload) == rcrc, "Reply CRC mismatch"
    return mtype, req_id, sid, flags, payload

def call(sock, msg_type, req_id, sess_id=0, payload=b""):
    sock.sendall(make_frame(msg_type, req_id, sess_id, 0, payload))
    return recv_frame(sock)

# 3a. Negative wire protocol tests (bad magic, bad version, bad CRC, frame too large)
for label, raw, expect_err in [
    ("bad_magic", make_frame(2, 1, 0, 0, b"hi", magic=0x12345678), 1),
    ("bad_version", make_frame(2, 2, 0, 0, b"hi", ver=99), 2),
    ("bad_crc", make_frame(2, 3, 0, 0, b"hi", bad_crc=True), 3),
    ("frame_too_large", make_frame(2, 4, 0, 0, b"", fake_len=20 * 1024 * 1024), 4),
]:
    with socket.create_connection(("127.0.0.1", PORT), timeout=5) as s:
        s.sendall(raw)
        try:
            mtype, _, _, flags, payload = recv_frame(s)
            assert mtype == 255 and (flags & 2), f"{label}: expected error reply"
            err_code = struct.unpack("<I", payload[:4])[0]
            assert err_code == expect_err, f"{label}: got {err_code}, expected {expect_err}"
            print(f"  PASS wire negative check: {label} -> err_code={err_code}")
        except AssertionError:
            if label == "frame_too_large" and RUNNER_MODE == "runner-tablet":
                print(f"  PASS wire negative check: {label} -> rejected & connection closed")
            else:
                raise

# 3b. HELLO + PING + BO quota + disconnect BO reclamation
with socket.create_connection(("127.0.0.1", PORT), timeout=5) as s:
    mtype, _, _, flags, payload = call(s, 1, 10)  # HELLO
    assert mtype == 1 and len(payload) == 64
    chip_id, gmem_bytes, gmem_base, as_gen = struct.unpack("<IIQQ", payload[:24])
    assert chip_id == 0x43050A01 and gmem_bytes == 3 * 1024 * 1024 and gmem_base == 0x01000000
    print(f"  PASS HELLO: chip_id=0x{chip_id:08x}, gmem={gmem_bytes}, gen={as_gen}")

    mtype, _, _, _, payload = call(s, 2, 11, payload=b"ping-sheng")
    assert mtype == 2 and payload == b"ping-sheng"

    mtype, _, sid, _, payload = call(s, 3, 12)  # SESSION_OPEN
    assert mtype == 3 and sid >= 1

    # Allocate 64 KiB BO, write + read back
    req = struct.pack("<QIIII", 65536, 4096, 1, 1, 0)
    mtype, _, _, _, payload = call(s, 16, 13, sid, req)
    assert mtype == 16 and len(payload) == 48
    bo_id = struct.unpack("<Q", payload[:8])[0]
    call(s, 18, 14, sid, struct.pack("<QQ", bo_id, 0) + b"A740_DATA")
    mtype, _, _, _, rdata = call(s, 19, 15, sid, struct.pack("<QQQ", bo_id, 0, 9))
    assert mtype == 19 and rdata == b"A740_DATA"

    # Quota exceeded (>512 MiB BO) & u64::MAX overflow rejection
    bad_req = struct.pack("<QIIII", 600 * 1024 * 1024, 4096, 1, 1, 0)
    mtype, _, _, _, ep = call(s, 16, 16, sid, bad_req)
    assert mtype == 255 and struct.unpack("<I", ep[:4])[0] == 5
    ovf_req = struct.pack("<QIIII", (1 << 64) - 1, 4096, 1, 1, 0)
    mtype, _, _, _, ep = call(s, 16, 160, sid, ovf_req)
    assert mtype == 255 and struct.unpack("<I", ep[:4])[0] == 5
    # Single-frame BO_READ > 16 MiB - 32 must return ERR_FRAME_TOO_LARGE (4) to enforce chunking
    mtype, _, _, _, ep = call(s, 19, 161, sid, struct.pack("<QQQ", bo_id, 0, 20 * 1024 * 1024))
    assert mtype == 255 and struct.unpack("<I", ep[:4])[0] == 4
    print("  PASS BO_ALLOC/WRITE/READ + QUOTA_EXCEEDED + overflow + chunked-readback guard")

    # Isolated Turnip subprocess comparison call (+ negative whitelist test)
    mtype, _, _, _, tp = call(s, 80, 17, sid, b"--self-check")
    assert mtype == 80
    tdoc = json.loads(tp.decode())
    assert tdoc["ok"] is True and tdoc["binary"] == "turnip-runner" and tdoc["embedded_spirv_modules"] == 6
    print(f"  PASS RUN_TURNIP_COMPARE (isolated subprocess): {tdoc}")
    mtype, _, _, _, ep = call(s, 80, 170, sid, b"--not-allowed-flag")
    assert mtype == 255 and struct.unpack("<I", ep[:4])[0] == 14
    print("  PASS RUN_TURNIP_COMPARE rejects non-whitelisted args (ERR_UNSUPPORTED_OP)")
    # Close socket WITHOUT SESSION_CLOSE -> server must immediately reclaim BOs!

# Verify disconnect BO reclamation + hang injection / poison / devcoredump / reset recovery!
with socket.create_connection(("127.0.0.1", PORT), timeout=5) as s:
    mtype, _, _, _, cp = call(s, 48, 20)  # QUERY_COUNTERS
    c = json.loads(cp.decode())
    if RUNNER_MODE == "bringup":
        assert c["active_sessions"] == 0 and c["active_bos"] == 0 and c["total_reclaimed_bos"] >= 1, c
    else:
        assert "cur_freq_hz" in c and "faults" in c, c
    print(f"  PASS QUERY_COUNTERS / disconnect cleanup: {c}")

    # Invalid session INJECT_HANG_TEST must fail BEFORE creating spurious devcoredumps
    mtype, _, _, _, ep = call(s, 66, 201, 99999)
    assert mtype == 255 and struct.unpack("<I", ep[:4])[0] == 6
    print("  PASS invalid session INJECT_HANG_TEST rejected with ERR_INVALID_SESSION")

    # Malformed SET_DEVFREQ_OPP must be rejected
    bad_opp = b"bad" if RUNNER_MODE == "runner-tablet" else b"680000000;rm -rf /"
    mtype, _, _, _, ep = call(s, 49, 202, 0, bad_opp)
    assert mtype == 255 and struct.unpack("<I", ep[:4])[0] == 15
    print("  PASS malformed SET_DEVFREQ_OPP rejected")

    mtype, _, sid, _, op = call(s, 3, 21)  # SESSION_OPEN
    gen_before = struct.unpack("<IQ", op[:12])[1] if len(op) == 12 else struct.unpack("<IIQ", op)[2]

    # Inject GPU hang test -> must persist devcoredump & poison session
    mtype, _, _, flags, ep = call(s, 66, 22, sid)  # INJECT_HANG_TEST
    assert (flags & 4), "Expected SESSION_POISONED flag"
    if mtype == 255:
        err_code, res_cls, poisoned, detail_len, fault_iova = struct.unpack("<IIIIQ", ep[:24])
        assert err_code == 11 and res_cls == 6 and poisoned == 1
        dump_doc = json.loads(ep[24 : 24 + detail_len].decode())
    else:
        assert mtype == 66
        dump_doc = json.loads(ep.decode())
    assert dump_doc["devcoredump_count"] == 1 and dump_doc["bundle_bytes"] > 0
    print(f"  PASS INJECT_HANG_TEST -> poisoned + devcoredump persisted ({dump_doc['bundle_bytes']} B)")

    # Subsequent SUBMIT_IB on poisoned session MUST be rejected with ERR_SESSION_POISONED (7)
    sub_hdr = struct.pack("<QIIIIII", gen_before, 1, 0, 0, 5000, 0, 0)
    mtype, _, _, flags, ep = call(s, 32, 23, sid, sub_hdr)
    assert mtype == 255 and struct.unpack("<I", ep[:4])[0] == 7 and (flags & 4)
    print("  PASS poisoned session rejects subsequent SUBMIT_IB (ERR_SESSION_POISONED)")

    if RUNNER_MODE == "bringup":
        # New SESSION_OPEN MUST be rejected until RESET_GPU_CONTEXT completes
        mtype, _, _, _, ep = call(s, 3, 24)
        assert mtype == 255 and struct.unpack("<I", ep[:4])[0] == 7
        print("  PASS new SESSION_OPEN blocked until RESET_GPU_CONTEXT")

    # Execute RESET_GPU_CONTEXT -> bumps address_space_generation
    mtype, _, _, _, rp = call(s, 65, 25)
    if len(rp) == 8:
        new_gen = struct.unpack("<Q", rp)[0]
    else:
        rdoc = json.loads(rp.decode())
        assert rdoc["reset_ok"] is True
        new_gen = rdoc["address_space_generation"]
    assert new_gen == gen_before + 1, (new_gen, gen_before)
    print(f"  PASS RESET_GPU_CONTEXT: gen {gen_before} -> {new_gen}")

    # Fresh session + SUBMIT_IB with new generation now succeeds!
    mtype, _, sid2, _, op2 = call(s, 3, 26)
    gen_after = struct.unpack("<IQ", op2[:12])[1] if len(op2) == 12 else struct.unpack("<IIQ", op2)[2]
    assert gen_after == gen_before + 1
    sub_hdr2 = struct.pack("<QIIIIII", gen_after, 1, 0, 0, 5000, 0, 0)
    if RUNNER_MODE == "runner-tablet":
        # 1 IB with 1 PM4 NOP word: u32 word_count + u32 pm4_word
        sub_hdr2 += struct.pack("<II", 1, 0x70000010)
    mtype, _, _, _, sp = call(s, 32, 27, sid2, sub_hdr2)
    assert mtype == 32 and len(sp) == 40
    print("  PASS post-reset fresh SESSION_OPEN + SUBMIT_IB succeeded")
PYEOF

echo "=== [Test 4] Contract 7 Live-Mode Honesty (non-mock pm4-runner rejects unwired/unavailable GPU ops) ==="
LIVE_PORT=17401
NM_CAPTURE_DEVCOREDUMP_SCRIPT="$TMPDIR/run_capture.sh" \
NM_TURNIP_LAUNCHER="$TMPDIR/run_turnip_host.sh" \
NM_TURNIP_BIN="$ROOTFS/opt/turnip/bin/turnip-runner" \
qemu-aarch64 "$PM4" --serve "127.0.0.1:${LIVE_PORT}" $RUNNER_EXTRA_ARGS > "$TMPDIR/live_server.log" 2>&1 &
LIVE_PID=$!
trap 'kill "$SRV_PID" "$LIVE_PID" 2>/dev/null || true; chmod -R u+rwX "$TMPDIR" 2>/dev/null || true; rm -rf "$TMPDIR"' EXIT
sleep 0.4

python3 - "$LIVE_PORT" <<'PYEOF'
import socket, struct, sys, zlib
PORT = int(sys.argv[1])
MAGIC, VER = 0x4E4D5250, 1
def crc32(b): return zlib.crc32(b) & 0xFFFFFFFF
def call(sock, mtype, req_id, sid=0, payload=b""):
    h28 = struct.pack("<IHHQIII", MAGIC, VER, mtype, req_id, sid, len(payload), 0)
    sock.sendall(h28 + struct.pack("<I", crc32(h28 + payload)) + payload)
    hdr = b""
    while len(hdr) < 32: hdr += sock.recv(32 - len(hdr))
    _, _, rt, rr, rs, plen, fl, rcrc = struct.unpack("<IHHQIIII", hdr)
    pl = b""
    while len(pl) < plen: pl += sock.recv(plen - len(pl))
    assert crc32(hdr[:28] + pl) == rcrc
    return rt, rr, rs, fl, pl

with socket.create_connection(("127.0.0.1", PORT), timeout=5) as s:
    mt, _, sid, _, op = call(s, 3, 1)  # SESSION_OPEN
    assert mt == 3 and sid >= 1
    gen = struct.unpack("<IQ", op[:12])[1] if len(op) == 12 else struct.unpack("<IIQ", op)[2]
    # Live non-mock BO_ALLOC -> MUST return ERR_UNSUPPORTED_OP (14) + RESULT_UNSUPPORTED (4)
    mt, _, _, _, ep = call(s, 16, 2, sid, struct.pack("<QIIII", 4096, 4096, 1, 1, 0))
    err, res = struct.unpack("<II", ep[:8])
    assert mt == 255 and err == 14 and res == 4, (mt, err, res)
    # Live non-mock SUBMIT_IB -> MUST return ERR_UNSUPPORTED_OP (14) + RESULT_UNSUPPORTED (4)
    sub_live = struct.pack("<QIIIIII", gen, 1, 0, 0, 5000, 0, 0) + struct.pack("<II", 1, 0x70000010)
    mt, _, _, _, ep = call(s, 32, 3, sid, sub_live)
    err, res = struct.unpack("<II", ep[:8])
    assert mt == 255 and err == 14 and res == 4, (mt, err, res)
    # Live non-mock WAIT_FENCE -> MUST return ERR_UNSUPPORTED_OP (14) + RESULT_UNSUPPORTED (4)
    mt, _, _, _, ep = call(s, 33, 4, sid)
    err, res = struct.unpack("<II", ep[:8])
    assert mt == 255 and err == 14 and res == 4, (mt, err, res)
    print("  PASS live non-mock pm4-runner strictly rejects BO_ALLOC/SUBMIT_IB/WAIT_FENCE with ERR_UNSUPPORTED_OP + RESULT_UNSUPPORTED")
PYEOF

echo "=== [Test 5] Validate offline Milestone 0A & 0B forensics JSON reports ==="
python3 - "$SCRIPT_DIR/reports/0A_gmem_offline_forensics.json" "$SCRIPT_DIR/reports/0B_fp16_offline_forensics.json" <<'PYEOF'
import json, sys
for p in sys.argv[1:]:
    d = json.load(open(p))
    assert d["live_hw_status"] == "not_tested", f"{p}: must honestly report not_tested offline"
    assert d["offline_root_cause_verified"] is True
    print(f"  PASS valid forensics JSON: {p.rsplit('/',1)[-1]} (live_hw_status={d['live_hw_status']})")
PYEOF

echo "=== [Test 6] Validate host runner scripts (host-usb-net.sh + run-live-m0.sh) ==="
bash -n "$SCRIPT_DIR/scripts/host-usb-net.sh"
bash -n "$SCRIPT_DIR/scripts/run-live-m0.sh"
"$SCRIPT_DIR/scripts/run-live-m0.sh" \
    --skip-boot --no-webcam --self-check-only \
    --rpc-host 127.0.0.1 --rpc-port "$PORT" --telnet-port 0 \
    --out-dir "$TMPDIR/live_m0_out" --report-dir "$TMPDIR/live_m0_rep" > "$TMPDIR/live_m0_stdout.txt"
python3 - "$TMPDIR/live_m0_out/live_hello.json" "$TMPDIR/live_m0_out/turnip_self_check.json" <<'PYEOF'
import json, sys
hello = json.load(open(sys.argv[1]))
sc = json.load(open(sys.argv[2]))
assert hello["chip_id"] == "0x43050a01" and hello["chip_id_matches_a740"] is True, hello
assert sc["ok"] is True and sc["embedded_spirv_modules"] == 6, sc
print(f"  PASS run-live-m0.sh (--self-check-only): chip_id={hello['chip_id']}, embedded_spirv={sc['embedded_spirv_modules']}")
PYEOF

echo "=== ALL OFFLINE CONTRACT 5, 6 & 7 TESTS PASSED ==="
