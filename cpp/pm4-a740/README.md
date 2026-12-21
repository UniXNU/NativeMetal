# `cpp/pm4-a740`: Adreno 740 PM4 Emitter

Directly `#include`s pinned upstream Mesa generated headers (`6faf5977d56fb4d7b859a6047590e30b2573f811`) stored in `third_party/mesa-registers/` (verified bit-exact by `tools/verify_mesa_pin.py`).

Enforces Contract 2 & Contract 3:
- Read-only consumption of immutable `NmCommandBatch` blobs (zero raw pointers, zero resource ownership).
- Bounds-checked auto-segmenting `IbWriter` returning `SegmentedBatch`, splitting only at legal pass boundaries and returning `NM_EMIT_ERR_UNSPLITTABLE_PASS` on over-budget passes.
- All unit tests compiled with ASan/UBSan and cross-checked packet-for-packet with `cffdump`.
