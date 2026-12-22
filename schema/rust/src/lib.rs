// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Authoritative Rust `#[repr(C)]` bindings for the 4 frozen NativeMetal schemas:
//! - `resource_contract.schema`
//! - `fence_contract.schema`
//! - `command_batch.schema`
//! - `rpc_protocol.schema`
//!
//! Zero external dependencies, zero OS/Mesa/ObjC/C++ dependencies, zero raw pointers.

pub mod command_batch;
pub mod fence;
pub mod resource;
pub mod rpc;

pub use command_batch::*;
pub use fence::*;
pub use resource::*;
pub use rpc::*;

/// Compile-time IEEE 802.3 CRC32 lookup table (reflected polynomial `0xEDB8_8320`).
const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut b = 0;
        while b < 8 {
            c = if (c & 1) != 0 {
                (c >> 1) ^ 0xEDB8_8320
            } else {
                c >> 1
            };
            b += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
};

/// IEEE 802.3 CRC32 (reflected polynomial `0xEDB8_8320`), bit-exact with `nm_crc32_update` in C.
#[must_use]
pub fn crc32_update(crc: u32, data: &[u8]) -> u32 {
    let mut c = !crc;
    for &byte in data {
        c = CRC32_TABLE[((c ^ u32::from(byte)) & 0xFF) as usize] ^ (c >> 8);
    }
    !c
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32_matches_standard_vector() {
        assert_eq!(crc32_update(0, b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32_update(0, b""), 0x0000_0000);
        // Verify incremental chaining matches one-shot across split boundaries.
        let part1 = crc32_update(0, b"1234");
        let part2 = crc32_update(part1, b"56789");
        assert_eq!(part2, 0xCBF4_3926);
    }

    #[test]
    fn gpu_profiles_resolve_a740_a750_a830_with_contract7_gates() {
        let p740 = gpu_profile_for_chip(ADRENO740_CHIP_ID).expect("A740 profile");
        let p750 = gpu_profile_for_chip(ADRENO750_CHIP_ID).expect("A750 profile");
        let p830 = gpu_profile_for_chip(ADRENO830_CHIP_ID).expect("A830 profile");
        assert!(gpu_profile_for_chip(0xDEAD_BEEF).is_none());
        assert_eq!(gpu_profile_for_chip_or_default(0).chip_id, ADRENO740_CHIP_ID);

        assert_eq!(p740.gpu_gen, GpuGen::A7xx as u32);
        assert_eq!(p740.gmem_base, ADRENO740_GMEM_BASE);
        assert_eq!(p740.gmem_total_bytes, ADRENO740_GMEM_BYTES);
        assert_eq!(p740.gmem_usable_bytes, ADRENO740_GMEM_USABLE_BYTES);
        assert!(is_supported_adreno_chip(ADRENO740_CHIP_ID));

        assert_eq!(p750.gpu_gen, GpuGen::A7xx as u32);
        assert_eq!(p750.gmem_usable_bytes, ADRENO750_GMEM_USABLE_BYTES);
        assert!(p750.has_feature(gpu_feature_flags::CONCURRENT_BINNING));
        assert!(is_supported_adreno_chip(ADRENO750_CHIP_ID));

        assert_eq!(p830.chip_id, ADRENO830_CHIP_ID);
        assert_eq!(p830.gpu_gen, GpuGen::A8xx as u32);
        assert_eq!(p830.gmem_base, 0x0000_0000_0400_0000);
        assert_eq!(p830.gmem_total_bytes, 0x00C0_0000);
        assert_eq!(p830.gmem_usable_bytes, 0x009C_C000);
        assert_eq!(p830.num_ccu, 6);
        assert_eq!(p830.num_slices, 3);
        assert_eq!(p830.tile_align_w, 96);
        assert_eq!(p830.tile_align_h, 32);
        assert_eq!(p830.tile_max_w, 16_416);
        assert_eq!(p830.tile_max_h, 16_384);
        assert_eq!(p830.ubwc_version, 5);
        assert_eq!(p830.highest_bank_bit, 16);
        assert_eq!(p830.ubwc_swizzle, 6);
        assert_eq!(p830.macrotile_mode, 1);
        assert_eq!(p830.min_access_length, 32);
        assert_eq!(p830.scanout_width, 3392);
        assert_eq!(p830.scanout_height, 2400);
        assert_eq!(p830.scanout_refresh_hz, 120);
        assert_eq!(p830.scanout_row_align, 64);
        assert!(p830.has_feature(gpu_feature_flags::EARLY_PREAMBLE_DEFAULT));
        assert!(p830.has_feature(gpu_feature_flags::PREAMBLE_CONSTS_DEFAULT));
        assert!(p830.has_feature(gpu_feature_flags::DUAL_WAVE_DISPATCH));
        assert!(p830.has_feature(gpu_feature_flags::PVTMEM_DOUBLE_PER_WAVE));
        assert!(p830.has_feature(gpu_feature_flags::SCANOUT_UBWC_DIRECT));
        // Contract 7 (Phase 6): A830 AIR->IR3, Compute/Blit, Sysmem 3D, 12 MiB GMEM binning,
        // UBWC 5.0 direct surfaces, XNU submit, and DPU 12.0 UBWC 5.0 scanout are enabled
        // (runtime-gated on Sm8750Gpu QUERY bits 11:10).
        assert!(is_known_adreno_chip(ADRENO830_CHIP_ID));
        assert!(is_supported_adreno_chip(ADRENO830_CHIP_ID));
        assert!(p830.supports_air_ir3());
        assert!(p830.supports_pm4_compute_blit());
        assert!(p830.supports_xnu_submit());
        assert!(p830.supports_pm4_emit());
        assert!(p830.supports_gmem_plan());
        assert!(p830.supports(gpu_support_flags::UBWC_DIRECT));
        assert!(p830.is_execution_ready());
    }
}
