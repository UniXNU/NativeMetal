#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Build the NativeMetal RAM lab image for the OnePlus Pad 2 Pro (erhai / SM8750 / Adreno 830).

Every platform input comes from an onepluspad-2pro-macos checkout and is checked against
manifest.json:
  * kernel, device tree and boot header from its RAM installer image (tools/installer-build),
    which already boots this tablet with `fastboot boot` and brings up USB gadget mode;
  * static busybox and reboot-bootloader from that image's own initramfs;
  * the Adreno 830 firmware (gen80000_*) from firmware/vendor/erhai/Adreno830.
The image is sealed with that checkout's tools/boot-hook.py (AVB hash footer sized to boot_a,
as the installer is): the bootloader refuses `fastboot boot` without one. Nothing is written
to the tablet by this script.

  build-erhai-lab.py --onepluspad ~/onepluspad-2pro-macos \\
      --installer-img ~/build-v0131/ram-installer/installer.img \\
      --pm4-runner target/aarch64-unknown-linux-musl/release/pm4-runner \\
      --out out/boot-erhai-nmlab.img

--pm4-runner is the static musl runner-tablet build (see README.md).
"""
import argparse
import gzip
import hashlib
import io
import json
import runpy
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAB = HERE.parent


def fail(msg):
    raise SystemExit(f"build-erhai-lab: {msg}")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def read_newc(data):
    """{path: (mode, bytes)} of a gzip'd newc cpio (regular files and symlinks only)."""
    raw = gzip.decompress(data)
    out = {}
    pos = 0
    while True:
        if raw[pos:pos + 6] != b"070701":
            fail(f"bad newc magic at {pos}")
        f = [int(raw[pos + 6 + 8 * i:pos + 14 + 8 * i], 16) for i in range(13)]
        mode, filesize, namesize = f[1], f[6], f[11]
        name_off = pos + 110
        name = raw[name_off:name_off + namesize - 1].decode()
        data_off = (name_off + namesize + 3) & ~3
        body = raw[data_off:data_off + filesize]
        pos = (data_off + filesize + 3) & ~3
        if name == "TRAILER!!!":
            return out
        if mode & 0o170000 in (0o100000, 0o120000):
            out[name] = (mode, body)


class Newc:
    """Reproducible newc writer: uid/gid 0, mtime 0, inodes in insertion order."""

    def __init__(self):
        self.buf = io.BytesIO()
        self.ino = 1

    def _rec(self, name, mode, body=b""):
        nb = name.encode() + b"\0"
        fields = [self.ino, mode, 0, 0, 1, 0, len(body), 0, 0, 0, 0, len(nb), 0]
        self.ino += 1
        hdr = b"070701" + b"".join(f"{v:08x}".encode() for v in fields)
        self.buf.write(hdr + nb + bytes(-(len(hdr) + len(nb)) % 4))
        self.buf.write(body + bytes(-len(body) % 4))

    def dir(self, name):
        self._rec(name, 0o040755)

    def file(self, name, body, mode=0o644):
        self._rec(name, 0o100000 | mode, body)

    def link(self, name, target):
        self._rec(name, 0o120777, target.encode())

    def finish(self):
        self._rec("TRAILER!!!", 0)
        return gzip.compress(self.buf.getvalue(), compresslevel=9, mtime=0)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--onepluspad", type=Path, required=True, help="onepluspad-2pro-macos checkout")
    p.add_argument("--installer-img", type=Path, required=True, help="its tools/installer-build installer.img")
    p.add_argument("--pm4-runner", type=Path, required=True, help="static aarch64 musl pm4-runner (runner-tablet)")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    manifest = json.loads((HERE / "manifest.json").read_text())
    src = manifest["source"]
    lab = manifest["lab"]
    hook = runpy.run_path(str(args.onepluspad / "tools/boot-hook.py"))
    avbtool = args.onepluspad / "tools/build-support/avbtool.py"

    image = args.installer_img.read_bytes()
    avb = hook["parse_avb_footer"](image)
    if avb is None:
        fail("installer image has no AVB footer")
    payload = image[:avb["original_size"]]
    v2 = hook["read_v2_boot"](payload)
    if v2 is None or v2["compressed"]:
        fail("installer image is not an uncompressed-kernel Android v2 boot image")
    if sha256(v2["kernel"]) != src["kernel_image_sha256"]:
        fail(f"kernel sha256 {sha256(v2['kernel'])} != manifest")
    if sha256(v2["dtb"]) != src["dtb_sha256"]:
        fail(f"dtb sha256 {sha256(v2['dtb'])} != manifest")
    # The installer's load addresses and header OS version (which ABL reads for a `fastboot boot`
    # image) carry over unchanged.
    version = v2["version"]

    initramfs = read_newc(v2["ramdisk"])
    reused = {}
    for path, want in src["initramfs_files"].items():
        if path not in initramfs or sha256(initramfs[path][1]) != want:
            fail(f"installer initramfs {path} missing or not the pinned build")
        reused[path] = initramfs[path][1]

    runner = args.pm4_runner.read_bytes()
    if runner[:4] != b"\x7fELF" or struct.unpack_from("<H", runner, 18)[0] != 183:
        fail("pm4-runner is not an aarch64 ELF")
    phoff, phentsize, phnum = struct.unpack_from("<Q", runner, 32)[0], *struct.unpack_from("<HH", runner, 54)
    for i in range(phnum):
        if struct.unpack_from("<I", runner, phoff + i * phentsize)[0] in (2, 3):  # PT_DYNAMIC, PT_INTERP
            fail("pm4-runner must be statically linked")

    cpio = Newc()
    for d in ("bin", "dev", "etc", "lib", "lib/firmware", "lib/firmware/qcom", "lib/firmware/qcom/sm8750",
              "lib/firmware/qcom/sm8750/erhai", "proc", "run", "sys", "tmp", "usr", "usr/libexec"):
        cpio.dir(d)
    cpio.file("init", (HERE / "init").read_bytes(), 0o755)
    cpio.file("bin/busybox", reused["bin/busybox"], 0o755)
    cpio.file("bin/reboot-bootloader", reused["bin/reboot-bootloader"], 0o755)
    cpio.file("bin/pm4-runner", runner, 0o755)
    # init and usr/libexec need these; the rest are for the serial/telnet shell.
    applets = ("sh awk base64 basename cat chmod cmp cp cttyhack cut date dd devmem df diff dirname dmesg "
               "echo env expr false find free grep gunzip gzip head hexdump hostname ifconfig insmod ip "
               "kill less ln ls md5sum mkdir mknod mount mv nc netstat od ping poweroff printf ps readlink "
               "reboot rm sed seq setsid sha256sum sleep sort stat stty sync tail tar telnetd test timeout "
               "top touch tr true umount uname uniq vi watchdog wc which xxd").split()
    for a in applets:
        cpio.link(f"bin/{a}", "busybox")
    for script in ("capture-devcoredump.sh", "devfreq-thermal.sh"):
        cpio.file(f"usr/libexec/{script}", (LAB / "scripts" / script).read_bytes(), 0o755)
    sums = []
    for rel, meta in manifest["firmware"].items():
        body = (args.onepluspad / meta["source"]).read_bytes()
        if len(body) != meta["bytes"] or sha256(body) != meta["sha256"]:
            fail(f"firmware {meta['source']} does not match manifest")
        cpio.file(f"lib/firmware/{rel}", body)
        sums.append(f"{meta['sha256']}  /lib/firmware/{rel}\n")
    cpio.file("etc/firmware.sha256", "".join(sums).encode())
    board = (f"USB_VENDOR={lab['usb_vendor']}\nUSB_PRODUCT={lab['usb_product']}\n"
             f"TABLET_IP={lab['tablet_ip']}\nDEV_MAC={lab['dev_mac']}\nHOST_MAC={lab['host_mac']}\n"
             f"RPC_PORT={lab['rpc_port']}\nRESCUE_PORT={lab['rescue_port']}\nIDLE_SECONDS={lab['idle_seconds']}\n")
    cpio.file("etc/nmlab-board", board.encode())
    ramdisk = cpio.finish()

    # The installer's command line with its mode switch swapped: the same console, panic and
    # cpuidle settings this kernel is known to boot with.
    cmdline = manifest["boot"]["cmdline"].encode()
    if v2["cmdline"].replace(b"erhai.installer=1", b"").split() != cmdline.replace(b"erhai.nmlab=1", b"").split():
        fail(f"installer command line {v2['cmdline']!r} no longer matches manifest boot.cmdline")
    boot = hook["write_v2_boot"](v2["kernel"], ramdisk, v2["dtb"], cmdline, version, v2["addresses"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    hook["seal_boot_image"](boot, len(image), avb, avbtool, args.out)
    sealed = args.out.read_bytes()
    check = hook["read_v2_boot"](sealed[:hook["parse_avb_footer"](sealed)["original_size"]])
    if check is None or check["kernel"] != v2["kernel"] or check["ramdisk"] != ramdisk:
        fail("sealed image does not read back")
    info = dict(image=str(args.out), image_bytes=len(sealed), image_sha256=sha256(sealed),
                payload_bytes=len(boot), initramfs_bytes=len(ramdisk), initramfs_sha256=sha256(ramdisk),
                pm4_runner_sha256=sha256(runner), kernel_sha256=src["kernel_image_sha256"],
                os_version=f"0x{version:08x}", cmdline=cmdline.decode())
    args.out.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    sys.exit(main())
