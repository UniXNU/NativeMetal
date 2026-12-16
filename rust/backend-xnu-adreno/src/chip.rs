//! Adreno hardware chip profiles: `A740` (Gen7), `A830` (Gen8 `a8xx_gen1`, Elden's delta) and
//! `A840` (Gen8 `a8xx_gen2`, SM8850 / OnePlus Pad 4).
//!
//! Values are pinned directly to Mesa `85fda3b36405` (`src/freedreno/common/freedreno_devices.py`,
//! `fd6_gmem_cache.h`), the Elden SM8750 / Adreno 830 KMD (`A830Regs.h`, `Adreno830Start.cpp`) for
//! A830, and our kernel's GetDeviceInfo answer for A840 (kit2-all1 642f4b87 `AGXAccelerator.cpp`
//! :1506-1516, `hakios_iceland_gpu.c` `hakios_iceland_gpu_agx_facts`).
//!
//! Live PM4 submission is allowed only where `pm4_backend_ready` is true: A740, A830 and A840.
//! A840's A8XX emitter output passed its first device run (M4-lite on Arch / drm-msm: fence, A2D
//! clear / fill, CP_MEMCPY, CP_BLIT on the tablet). A830's emitter was proven on this device with
//! the compute/triangle smoke (`out[0]=cafebabe`, `faults=0`; green triangle, `faults=0`), so the
//! Route 3 dev branch enables it here; the check is deliberately a single profile bit so turning
//! it back off restores the old refusal without touching the emitter.

use native_metal_schema::{
    ADRENO740_CHIP_ID, ADRENO740_GMEM_BASE, ADRENO740_GMEM_BYTES, ADRENO740_HIGHEST_BANK_BIT,
    ADRENO740_MACROTILE_MODE, ADRENO740_UBWC_SWIZZLE, ADRENO740_UBWC_VERSION,
    ADRENO740_UCHE_TRAP_BASE, ADRENO830_CHIP_ID, ADRENO830_CHIP_ID_KGSL, ADRENO830_GMEM_BASE,
    ADRENO830_GMEM_BYTES, ADRENO830_HIGHEST_BANK_BIT, ADRENO830_MACROTILE_MODE, ADRENO830_NUM_CCU,
    ADRENO830_NUM_SLICES, ADRENO830_TILE_ALIGN_H, ADRENO830_TILE_ALIGN_W, ADRENO830_TILE_MAX_H,
    ADRENO830_TILE_MAX_W, ADRENO830_UBWC_SWIZZLE, ADRENO830_UBWC_VERSION,
    ADRENO830_UCHE_TRAP_BASE, ADRENO830_VA_SIZE_DEFAULT, ADRENO830_VA_START_DEFAULT,
    ADRENO840_CHIP_ID, ADRENO840_GMEM_BASE, ADRENO840_GMEM_BYTES, ADRENO840_GMEM_USABLE_BYTES,
    ADRENO840_HIGHEST_BANK_BIT, ADRENO840_MACROTILE_MODE, ADRENO840_NUM_CCU, ADRENO840_NUM_SLICES,
    ADRENO840_REG_SIZE_VEC4, ADRENO840_TILE_ALIGN_H, ADRENO840_TILE_ALIGN_W, ADRENO840_TILE_MAX_H,
    ADRENO840_TILE_MAX_W, ADRENO840_UBWC_SWIZZLE, ADRENO840_UBWC_VERSION,
    ADRENO840_UCHE_TRAP_BASE, ADRENO840_VA_SIZE_DEFAULT, ADRENO840_VA_START_DEFAULT,
};

use crate::abi::{device_flags, NativeAdrenoAbiDeviceInfo};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdrenoGeneration {
    Gen7,
    Gen8,
}

/// `enum a6xx_ccu_cache_size` field value (Mesa `freedreno_dev_info.py` `CCUColorCacheFraction`).
/// Value 3 is EIGHTH up to `a8xx_gen1` and THREE_QUARTER from `a8xx_gen2` on.
pub mod ccu_fraction {
    pub const FULL: u32 = 0;
    pub const HALF: u32 = 1;
    pub const QUARTER: u32 = 2;
    pub const EIGHTH: u32 = 3;
    pub const THREE_QUARTER_GEN2: u32 = 3;
}

/// The Gen8 per-CCU GMEM / sysmem carve-out (`fd6_calc_gmem_cache_offsets`, chip 8). Sizes are per
/// CCU in bytes; the carve-out is taken from the top of GMEM in the order bv_pos, attr, pos, color,
/// depth.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Gen8CcuLayout {
    pub vpc_attr_buf_size: u32,
    pub vpc_pos_buf_size: u32,
    pub vpc_bv_pos_buf_size: u32,
    pub color_cache_fraction: u32,
    pub color_cache_size: u32,
    pub depth_cache_fraction: u32,
    pub depth_cache_size: u32,
}

/// Offsets of one mode's carve-out (mirror of Mesa `struct fd6_gmem_config`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Gen8CcuOffsets {
    pub vpc_bv_pos_buf_offset: u32,
    pub vpc_attr_buf_offset: u32,
    pub vpc_pos_buf_offset: u32,
    pub color_ccu_offset: u32,
    pub depth_ccu_offset: u32,
}

impl Gen8CcuLayout {
    /// Mesa `__calc_gmem_cache_offsets`: returns the offsets and the GMEM left below them.
    #[must_use]
    pub const fn offsets(&self, gmem_bytes: u32, num_ccu: u32) -> (Gen8CcuOffsets, u32) {
        let bv = gmem_bytes - num_ccu * self.vpc_bv_pos_buf_size;
        let attr = bv - num_ccu * self.vpc_attr_buf_size;
        let pos = attr - num_ccu * self.vpc_pos_buf_size;
        let color = pos - num_ccu * self.color_cache_size;
        let depth = color - num_ccu * self.depth_cache_size;
        (
            Gen8CcuOffsets {
                vpc_bv_pos_buf_offset: bv,
                vpc_attr_buf_offset: attr,
                vpc_pos_buf_offset: pos,
                color_ccu_offset: color,
                depth_ccu_offset: depth,
            },
            depth,
        )
    }
}

/// Gen8-only properties (None on Gen7).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Gen8Props {
    /// `a8xx_gen1` = 1, `a8xx_gen2` = 2.
    pub sub_gen: u32,
    pub sysmem: Gen8CcuLayout,
    pub gmem: Gen8CcuLayout,
    /// `has_fs_tex_prefetch` (a7xx_base true; a8xx_gen2 false).
    pub has_fs_tex_prefetch: bool,
}

/// Static architecture facts and silicon errata flags per Adreno target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdrenoChipProfile {
    pub name: &'static str,
    pub chip_id: u32,
    pub generation: AdrenoGeneration,
    pub gmem_base: u64,
    pub gmem_bytes: u32,
    /// GMEM usable for tile attachments in GMEM mode.
    pub gmem_usable_bytes: u32,
    pub uche_trap_base: u64,
    pub num_ccu: u32,
    pub num_slices: u32,
    pub tile_align_w: u32,
    pub tile_align_h: u32,
    pub tile_max_w: u32,
    pub tile_max_h: u32,
    pub ubwc_version: u32,
    pub highest_bank_bit: u32,
    pub ubwc_swizzle: u32,
    pub macrotile_mode: u32,
    /// `reg_size_vec4` (a7xx_base / a8xx_base / a8xx_gen1 96, a8xx_gen2 128).
    pub reg_size_vec4: u32,
    /// `a7xx_gen3` / `a8xx_base`: shader immediates live in shader BO preamble rather than CP_LOAD_STATE6.
    pub load_shader_consts_via_preamble: bool,
    /// `a8xx_base`: dual-wave dispatch instead of THREAD128 (`DOUBLE_THREADSIZE`).
    pub supports_double_threadsize: bool,
    /// `a8xx_gen1` errata `QCTDD10982019`: double per-wave private memory allocation size.
    pub qctdd10982019_double_pvtmem_size: bool,
    /// `a8xx_gen1` / `a8xx_gen2`: SALU integer narrowing workaround in `ir3`.
    pub has_salu_int_narrowing_quirk: bool,
    pub gen8: Option<Gen8Props>,
    /// Whether live PM4 emission is implemented and verified on silicon for this chip.
    pub pm4_backend_ready: bool,
}

/// Mesa `a7xx_base` / `a7xx_gen1` (FD740). GMEM usable: metal-plan `ADRENO740_GMEM_USABLE_BYTES`.
pub const ADRENO740_PROFILE: AdrenoChipProfile = AdrenoChipProfile {
    name: "Adreno 740",
    chip_id: ADRENO740_CHIP_ID,
    generation: AdrenoGeneration::Gen7,
    gmem_base: ADRENO740_GMEM_BASE,
    gmem_bytes: ADRENO740_GMEM_BYTES,
    gmem_usable_bytes: 0x002F_4000,
    uche_trap_base: ADRENO740_UCHE_TRAP_BASE,
    num_ccu: 4,
    num_slices: 1,
    tile_align_w: 96,
    tile_align_h: 32,
    tile_max_w: 2016,
    tile_max_h: 2032,
    ubwc_version: ADRENO740_UBWC_VERSION,
    highest_bank_bit: ADRENO740_HIGHEST_BANK_BIT,
    ubwc_swizzle: ADRENO740_UBWC_SWIZZLE,
    macrotile_mode: ADRENO740_MACROTILE_MODE,
    reg_size_vec4: 96,
    load_shader_consts_via_preamble: false,
    supports_double_threadsize: true,
    qctdd10982019_double_pvtmem_size: false,
    has_salu_int_narrowing_quirk: false,
    gen8: None,
    pm4_backend_ready: true,
};

/// Mesa `a8xx_gen1` (`freedreno_devices.py:1286-1304`).
const A8XX_GEN1_SYSMEM: Gen8CcuLayout = Gen8CcuLayout {
    vpc_attr_buf_size: 131_072,
    vpc_pos_buf_size: 65_536,
    vpc_bv_pos_buf_size: 32_768,
    color_cache_fraction: ccu_fraction::FULL,
    color_cache_size: 128 * 1024,
    depth_cache_fraction: ccu_fraction::FULL,
    depth_cache_size: 256 * 1024,
};
/// Mesa `a8xx_gen1` / `a8xx_gen2` GMEM-mode carve-out (identical in both).
const A8XX_GMEM_MODE: Gen8CcuLayout = Gen8CcuLayout {
    vpc_attr_buf_size: 49_152,
    vpc_pos_buf_size: 24_576,
    vpc_bv_pos_buf_size: 32_768,
    color_cache_fraction: ccu_fraction::EIGHTH,
    color_cache_size: 16 * 1024,
    depth_cache_fraction: ccu_fraction::FULL,
    depth_cache_size: 256 * 1024,
};
/// Mesa `a8xx_gen2` (`freedreno_devices.py:1306-1325`): sysmem depth CCU THREE_QUARTER, 192 KiB.
const A8XX_GEN2_SYSMEM: Gen8CcuLayout = Gen8CcuLayout {
    vpc_attr_buf_size: 131_072,
    vpc_pos_buf_size: 65_536,
    vpc_bv_pos_buf_size: 32_768,
    color_cache_fraction: ccu_fraction::FULL,
    color_cache_size: 128 * 1024,
    depth_cache_fraction: ccu_fraction::THREE_QUARTER_GEN2,
    depth_cache_size: 192 * 1024,
};

pub const ADRENO830_PROFILE: AdrenoChipProfile = AdrenoChipProfile {
    name: "Adreno 830",
    chip_id: ADRENO830_CHIP_ID,
    generation: AdrenoGeneration::Gen8,
    gmem_base: ADRENO830_GMEM_BASE,
    gmem_bytes: ADRENO830_GMEM_BYTES,
    gmem_usable_bytes: A8XX_GMEM_MODE.offsets(ADRENO830_GMEM_BYTES, ADRENO830_NUM_CCU).1,
    uche_trap_base: ADRENO830_UCHE_TRAP_BASE,
    num_ccu: ADRENO830_NUM_CCU,
    num_slices: ADRENO830_NUM_SLICES,
    tile_align_w: ADRENO830_TILE_ALIGN_W,
    tile_align_h: ADRENO830_TILE_ALIGN_H,
    tile_max_w: ADRENO830_TILE_MAX_W,
    tile_max_h: ADRENO830_TILE_MAX_H,
    ubwc_version: ADRENO830_UBWC_VERSION,
    highest_bank_bit: ADRENO830_HIGHEST_BANK_BIT,
    ubwc_swizzle: ADRENO830_UBWC_SWIZZLE,
    macrotile_mode: ADRENO830_MACROTILE_MODE,
    reg_size_vec4: 96,
    load_shader_consts_via_preamble: true,
    supports_double_threadsize: false,
    qctdd10982019_double_pvtmem_size: true,
    has_salu_int_narrowing_quirk: true,
    gen8: Some(Gen8Props {
        sub_gen: 1,
        sysmem: A8XX_GEN1_SYSMEM,
        gmem: A8XX_GMEM_MODE,
        has_fs_tex_prefetch: true,
    }),
    pm4_backend_ready: true,
};

/// SM8850 / OnePlus Pad 4 Adreno 840: Mesa `a8xx_gen2` + the A840 entry (`freedreno_devices.py`
/// :1396-1415: 6 CCUs, 3 slices, tile align 96 x 32, tile max 16416 x 16384); GMEM 18 MiB, UBWC 6,
/// highest bank bit 16 and the [4 GB, 8 GB) window from our kernel. No QCTDD10982019 (gen1 only).
pub const ADRENO840_PROFILE: AdrenoChipProfile = AdrenoChipProfile {
    name: "Adreno 840",
    chip_id: ADRENO840_CHIP_ID,
    generation: AdrenoGeneration::Gen8,
    gmem_base: ADRENO840_GMEM_BASE,
    gmem_bytes: ADRENO840_GMEM_BYTES,
    gmem_usable_bytes: ADRENO840_GMEM_USABLE_BYTES,
    uche_trap_base: ADRENO840_UCHE_TRAP_BASE,
    num_ccu: ADRENO840_NUM_CCU,
    num_slices: ADRENO840_NUM_SLICES,
    tile_align_w: ADRENO840_TILE_ALIGN_W,
    tile_align_h: ADRENO840_TILE_ALIGN_H,
    tile_max_w: ADRENO840_TILE_MAX_W,
    tile_max_h: ADRENO840_TILE_MAX_H,
    ubwc_version: ADRENO840_UBWC_VERSION,
    highest_bank_bit: ADRENO840_HIGHEST_BANK_BIT,
    ubwc_swizzle: ADRENO840_UBWC_SWIZZLE,
    macrotile_mode: ADRENO840_MACROTILE_MODE,
    reg_size_vec4: ADRENO840_REG_SIZE_VEC4,
    load_shader_consts_via_preamble: true,
    supports_double_threadsize: false,
    qctdd10982019_double_pvtmem_size: false,
    has_salu_int_narrowing_quirk: true,
    gen8: Some(Gen8Props {
        sub_gen: 2,
        sysmem: A8XX_GEN2_SYSMEM,
        gmem: A8XX_GMEM_MODE,
        has_fs_tex_prefetch: false,
    }),
    // M4-lite (device run of the A8XX emitter's CP packet set on the tablet) passed.
    pm4_backend_ready: true,
};

#[inline]
pub const fn is_adreno830_chip_id(chip_id: u32) -> bool {
    chip_id == ADRENO830_CHIP_ID || chip_id == ADRENO830_CHIP_ID_KGSL
}

#[inline]
pub const fn lookup_chip_profile(chip_id: u32) -> Option<&'static AdrenoChipProfile> {
    if chip_id == ADRENO740_CHIP_ID {
        Some(&ADRENO740_PROFILE)
    } else if is_adreno830_chip_id(chip_id) {
        Some(&ADRENO830_PROFILE)
    } else if chip_id == ADRENO840_CHIP_ID {
        Some(&ADRENO840_PROFILE)
    } else {
        None
    }
}

/// Phase 0 reference `NativeAdrenoAbiDeviceInfo` matching Elden SM8750 / Adreno 830 KMD
/// (`Adreno830Start.cpp` + `EldenAdreno830MetalBoard.cpp` with `elden-a830-metal=232`).
#[must_use]
pub const fn a830_device_info_stub() -> NativeAdrenoAbiDeviceInfo {
    NativeAdrenoAbiDeviceInfo {
        chip_id: ADRENO830_CHIP_ID,
        gmem_bytes: ADRENO830_GMEM_BYTES,
        gmem_base: ADRENO830_GMEM_BASE,
        uche_trap_base: ADRENO830_UCHE_TRAP_BASE,
        va_start: ADRENO830_VA_START_DEFAULT,
        va_size: ADRENO830_VA_SIZE_DEFAULT,
        highest_bank_bit: ADRENO830_HIGHEST_BANK_BIT,
        ubwc_swizzle: ADRENO830_UBWC_SWIZZLE,
        macrotile_mode: ADRENO830_MACROTILE_MODE,
        ubwc_version: ADRENO830_UBWC_VERSION,
        flags: device_flags::CLIENT_IOVA | device_flags::CACHED_COHERENT,
        reserved: 0,
    }
}

/// The `NativeAdrenoAbiDeviceInfo` our kernel answers on the A840 (kit2-all1 642f4b87
/// AGXAccelerator.cpp mGetDeviceInfo: GMEM 18 MiB, highest bank bit 16, swizzle 6, macrotile 1,
/// UBWC 6, flags ClientIova only; hakios_iceland_gpu_agx_facts: chip, GMEM base, UCHE trap, window).
#[must_use]
pub const fn a840_device_info_stub() -> NativeAdrenoAbiDeviceInfo {
    NativeAdrenoAbiDeviceInfo {
        chip_id: ADRENO840_CHIP_ID,
        gmem_bytes: ADRENO840_GMEM_BYTES,
        gmem_base: ADRENO840_GMEM_BASE,
        uche_trap_base: ADRENO840_UCHE_TRAP_BASE,
        va_start: ADRENO840_VA_START_DEFAULT,
        va_size: ADRENO840_VA_SIZE_DEFAULT,
        highest_bank_bit: ADRENO840_HIGHEST_BANK_BIT,
        ubwc_swizzle: ADRENO840_UBWC_SWIZZLE,
        macrotile_mode: ADRENO840_MACROTILE_MODE,
        ubwc_version: ADRENO840_UBWC_VERSION,
        flags: device_flags::CLIENT_IOVA,
        reserved: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phase0_a830_profile_and_device_info_invariants() {
        let p7 = lookup_chip_profile(ADRENO740_CHIP_ID).expect("A740 profile");
        assert_eq!(p7.generation, AdrenoGeneration::Gen7);
        assert!(p7.pm4_backend_ready);
        assert!(!p7.load_shader_consts_via_preamble);
        assert!(p7.gen8.is_none());

        let p8 = lookup_chip_profile(ADRENO830_CHIP_ID).expect("A830 profile");
        assert_eq!(lookup_chip_profile(ADRENO830_CHIP_ID_KGSL), Some(p8));
        assert_eq!(p8.generation, AdrenoGeneration::Gen8);
        assert_eq!(p8.gmem_bytes, 12 * 1024 * 1024);
        assert_eq!(p8.gmem_base % (64 * 1024 * 1024), 0);
        assert_eq!(p8.num_ccu, 6);
        assert_eq!(p8.num_slices, 3);
        assert_eq!(p8.ubwc_version, 5);
        assert!(p8.load_shader_consts_via_preamble);
        assert!(!p8.supports_double_threadsize);
        assert!(p8.qctdd10982019_double_pvtmem_size);
        assert!(p8.has_salu_int_narrowing_quirk);
        assert!(p8.pm4_backend_ready, "A830 live A8XX submission");
        assert_eq!(lookup_chip_profile(0xDEAD_BEEF), None);

        let info = a830_device_info_stub();
        assert_eq!(info.chip_id, 0x4405_0000);
        assert_eq!(info.gmem_base, 0x0400_0000);
        assert_eq!(info.gmem_bytes, 0x00C0_0000);
        assert!(info.gmem_base + u64::from(info.gmem_bytes) <= info.va_start);
        assert_eq!(info.ubwc_version, 5);
        assert_eq!(info.highest_bank_bit, 16);
        assert_eq!(info.ubwc_swizzle, 6);
        assert_eq!(info.macrotile_mode, 1);
        assert_eq!(info.reserved, 0);
    }

    #[test]
    fn a840_gen2_profile_matches_mesa_and_our_kernel() {
        let p = lookup_chip_profile(0x4405_0A31).expect("A840 profile");
        assert_eq!(p.name, "Adreno 840");
        assert_eq!(p.generation, AdrenoGeneration::Gen8);
        assert_eq!(p.reg_size_vec4, 128);
        assert_eq!(p.gmem_bytes, 18 * 1024 * 1024);
        assert_eq!(p.gmem_base, 0x0400_0000);
        assert_eq!(p.ubwc_version, 6);
        assert_eq!((p.num_ccu, p.num_slices), (6, 3));
        assert_eq!((p.tile_align_w, p.tile_align_h, p.tile_max_w, p.tile_max_h), (96, 32, 16416, 16384));
        assert!(!p.qctdd10982019_double_pvtmem_size, "QCTDD10982019 is a8xx_gen1 only");
        assert!(!p.supports_double_threadsize);
        assert!(p.pm4_backend_ready, "A840 live A8XX submission after M4-lite");
        let g = p.gen8.expect("gen8 props");
        assert_eq!(g.sub_gen, 2);
        assert!(!g.has_fs_tex_prefetch);
        assert_eq!(g.sysmem.depth_cache_fraction, ccu_fraction::THREE_QUARTER_GEN2);
        assert_eq!(g.sysmem.depth_cache_size, 192 * 1024);
        assert_eq!(g.gmem.depth_cache_size, 256 * 1024);
        // Mesa fd6_calc_gmem_cache_offsets (chip 8), GMEM mode on 18 MiB with 6 CCUs.
        let (o, usable) = g.gmem.offsets(p.gmem_bytes, p.num_ccu);
        assert_eq!(usable, 0x00FC_C000);
        assert_eq!(usable, p.gmem_usable_bytes);
        assert_eq!(o.vpc_bv_pos_buf_offset, 0x0120_0000 - 6 * 32_768);
        assert_eq!(o.color_ccu_offset - o.depth_ccu_offset, 6 * 256 * 1024);
        // Sysmem mode: the three-quarter depth CCU sits lowest.
        let (s, _) = g.sysmem.offsets(p.gmem_bytes, p.num_ccu);
        assert_eq!(s.color_ccu_offset - s.depth_ccu_offset, 6 * 192 * 1024);
        for id in [ADRENO830_CHIP_ID, ADRENO830_CHIP_ID_KGSL] {
            assert_eq!(metal_plan::layout::gmem_usable_bytes_for_chip(id), ADRENO830_PROFILE.gmem_usable_bytes);
        }
        // A830's derived usable GMEM (12 MiB) for comparison.
        assert_eq!(ADRENO830_PROFILE.gmem_usable_bytes, 0x00C0_0000 - 6 * 385_024);

        let info = a840_device_info_stub();
        assert_eq!(info.chip_id, 0x4405_0A31);
        assert_eq!(info.gmem_bytes, 18 << 20);
        assert_eq!((info.va_start, info.va_size), (0x1_0000_0000, 0x1_0000_0000));
        assert!(info.gmem_base + u64::from(info.gmem_bytes) <= info.va_start);
        assert_eq!(info.flags, device_flags::CLIENT_IOVA);
    }
}
