#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check the A830 profile itself, independently of neighbouring chips."""
from pathlib import Path
import re

root = Path(__file__).resolve().parents[1]
chip = (root / 'rust/backend-xnu-adreno/src/chip.rs').read_text()
profile = re.search(r'pub const ADRENO830_PROFILE: [^{]+\{(.*?)\n\};', chip, re.S)
if not profile or not re.search(r'^\s*pm4_backend_ready:\s*true,', profile[1], re.M):
    raise SystemExit('FAIL: missing or disabled ADRENO830_PROFILE')
for path in ('cpp/pm4-a830/src/pm4_a830.cpp', 'cpp/air-to-nir/src/ir3_pipeline.cpp',
             'rust/backend-xnu-adreno/src/abi.rs', 'rust/native-metal-v2-ffi/src/lib.rs',
             'objc/NativeAdrenoMetalV2/NativeAdrenoMetalV2.mm', 'Cargo.toml', 'Cargo.lock'):
    if not (root / path).is_file():
        raise SystemExit(f'FAIL: missing {path}')
print('PASS: A830 profile and source inputs')
