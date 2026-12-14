#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check the thin A830 bundle's SHA256 CodeDirectory. Does not establish macOS trust."""
import hashlib
import plistlib
import struct
import sys
from pathlib import Path


def require(ok, what):
    if not ok:
        raise SystemExit("FAIL " + what)


root = Path(sys.argv[1]) / "Contents"
info = (root / "Info.plist").read_bytes()
meta = plistlib.loads(info)
require(meta["CFBundleExecutable"] == "NMAdrenoMetal", "executable")
data = (root / "MacOS/NMAdrenoMetal").read_bytes()
magic, cpu, subtype, kind, count = struct.unpack_from("<5I", data)
require((magic, cpu, subtype & 0xffffff, kind) == (0xfeedfacf, 0x100000c, 2, 8), "arm64e MH_BUNDLE")
pos = 32
sig = None
version = None
for _ in range(count):
    cmd, size = struct.unpack_from("<II", data, pos)
    if cmd == 0x1d:
        sig, length = struct.unpack_from("<II", data, pos + 8)
    if cmd == 0x32:
        version = struct.unpack_from("<III", data, pos + 8)
    pos += size
require(version and version[:2] == (1, 27 << 16), "macOS 27.0")
require(sig and sig + length <= len(data), "signature range")
magic, total, slots = struct.unpack_from(">III", data, sig)
require(magic == 0xfade0cc0 and total <= length, "SuperBlob")
blobs = {}
for i in range(slots):
    slot, offset = struct.unpack_from(">II", data, sig + 12 + i * 8)
    start = sig + offset
    n = struct.unpack_from(">I", data, start + 4)[0]
    require(offset + n <= total, "blob range")
    blobs[slot] = data[start:start+n]
cd = blobs[0]
magic, _, _, flags, off, ident, special, pages, limit, width, algo, _, power = struct.unpack_from(">9I4B", cd)
require(magic == 0xfade0c02 and flags & 2 and (width, algo) == (32, 2), "ad hoc SHA256")
require(cd[ident:].split(b"\0", 1)[0].decode() == meta["CFBundleIdentifier"], "bundle id")
page = 1 << power
require(limit == sig and pages == (limit + page - 1) // page, "code coverage")


def check(index, raw):
    start = off + index * width
    require(hashlib.sha256(raw).digest() == cd[start:start+width], f"hash slot {index}")


for i in range(pages):
    check(i, data[i*page:min(limit, (i+1)*page)])
require(special >= 3, "bundle slots")
check(-1, info)
check(-3, (root / "_CodeSignature/CodeResources").read_bytes())
for i in range(2, special + 1):
    if i == 3:
        continue
    if i in blobs:
        check(-i, blobs[i])
    else:
        require(cd[off-i*width:off-(i-1)*width] == bytes(width), f"absent slot {i}")
print(f"PASS arm64e ad hoc SHA256: {pages} pages of {page}, {special} special slots")
print("cdhash", hashlib.sha256(cd).hexdigest()[:40])
