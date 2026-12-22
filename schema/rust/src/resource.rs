// SPDX-License-Identifier: BSD-2-Clause-Patent
use core::mem::{align_of, offset_of, size_of};

pub const ADRENO740_CHIP_ID: u32 = 0x4305_0A01;
pub const ADRENO750_CHIP_ID: u32 = 0x4305_1401;
pub const ADRENO830_CHIP_ID: u32 = 0x4405_0001;

pub const ADRENO740_GMEM_BASE: u64 = 0x0000_0000_0100_0000;
pub const ADRENO740_GMEM_BYTES: u32 = 3_145_728;
pub const ADRENO740_GMEM_USABLE_BYTES: u32 = 0x002F_4000;
pub const ADRENO750_GMEM_BASE: u64 = 0x0000_0000_0100_0000;
pub const ADRENO750_GMEM_BYTES: u32 = 3_145_728;
pub const ADRENO750_GMEM_USABLE_BYTES: u32 = 0x002A_C000;
pub const ADRENO830_GMEM_BASE: u64 = 0x0000_0000_0400_0000;
pub const ADRENO830_GMEM_BYTES: u32 = 0x00C0_0000; // 12 MiB
pub const ADRENO830_GMEM_USABLE_BYTES: u32 = 0x009C_C000; // 12 MiB - 6*(32K+48K+24K+16K+256K)
pub const ADRENO740_VA_START: u64 = 0x0000_0001_0000_0000;
pub const ADRENO740_VA_SIZE: u64 = 0x0000_FFFF_0000_0000;
pub const ADRENO740_VA_INPUT_BITS: u32 = 48;
pub const ADRENO740_PA_OUTPUT_BITS: u32 = 40;
pub const ADRENO740_UCHE_TRAP_BASE: u64 = 0x0001_FFFF_FFFF_F000;
pub const ADRENO830_UCHE_TRAP_BASE: u64 = 0x0001_FFFF_FFFF_F000;
pub const ADRENO740_UBWC_VERSION: u32 = 4;
pub const ADRENO740_HIGHEST_BANK_BIT: u32 = 16;
pub const ADRENO740_UBWC_SWIZZLE: u32 = 6;
pub const ADRENO740_MACROTILE_MODE: u32 = 1;
pub const ADRENO830_UBWC_VERSION: u32 = 5;
pub const ADRENO830_HIGHEST_BANK_BIT: u32 = 16;
pub const ADRENO830_UBWC_SWIZZLE: u32 = 6;
pub const ADRENO830_MACROTILE_MODE: u32 = 1;
pub const ADRENO830_MIN_ACCESS_LENGTH: u32 = 32;
pub const ADRENO830_TILE_ALIGN_W: u32 = 96;
pub const ADRENO830_TILE_ALIGN_H: u32 = 32;
pub const ADRENO830_TILE_MAX_W: u32 = 16_416;
pub const ADRENO830_TILE_MAX_H: u32 = 16_384;
pub const ADRENO740_LINEAR_ALIGN_BGRA8: u32 = 256;
pub const ADRENO740_LINEAR_ALIGN_RGBA16F: u32 = 512;
pub const ADRENO740_PAGE_BYTES: u32 = 4096;

pub const GOP_SCANOUT_WIDTH: u32 = 3048;
pub const GOP_SCANOUT_HEIGHT: u32 = 2032;
pub const GOP_SCANOUT_REFRESH_HZ: u32 = 120;
pub const GOP_SCANOUT_STRIDE_BYTES: u32 = 12_192;
pub const GOP_SCANOUT_TOTAL_BYTES: u32 = 24_774_144;

pub const ADRENO830_SCANOUT_WIDTH: u32 = 3392;
pub const ADRENO830_SCANOUT_HEIGHT: u32 = 2400;
pub const ADRENO830_SCANOUT_REFRESH_HZ: u32 = 120;
pub const ADRENO830_SCANOUT_STRIDE_BYTES: u32 = 13_568;
pub const ADRENO830_SCANOUT_TOTAL_BYTES: u32 = 32_563_200;
pub const ADRENO830_SCANOUT_ROW_ALIGN: u32 = 64;

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuGen {
    Unknown = 0,
    A7xx = 7,
    A8xx = 8,
}

pub mod gpu_feature_flags {
    pub const GMEM_VPC_ATTR_BUF: u32 = 1 << 0;
    pub const GMEM_VPC_POS_BUF: u32 = 1 << 1;
    pub const CONCURRENT_BINNING: u32 = 1 << 2;
    pub const HW_VSC_DEFAULT: u32 = 1 << 3;
    pub const GENERIC_SYSMEM_CLEAR: u32 = 1 << 4;
    pub const FLUSH_PER_OVERLAP_OVERWRITE: u32 = 1 << 5;
    pub const STRICT_UCHE_CLEAN_BEFORE_INV: u32 = 1 << 6;
    pub const LARGE_SYSMEM_CCU: u32 = 1 << 7;
    pub const EARLY_PREAMBLE_DEFAULT: u32 = 1 << 8;
    pub const PREAMBLE_CONSTS_DEFAULT: u32 = 1 << 9;
    pub const NATIVE_MSAA_DEFAULT: u32 = 1 << 10;
    pub const SCHEDULED_PRESENT_DEFAULT: u32 = 1 << 11;
    pub const IOS_FEATURE_SETS_DEFAULT: u32 = 1 << 12;
    pub const SHARED_RT_UBWC_DEFAULT: u32 = 1 << 13;
    pub const TILED63_MIPS_DEFAULT: u32 = 1 << 14;
    pub const SMALL_CS_TILE63_DEFAULT: u32 = 1 << 15;
    pub const REEMIT_CS_CONSTS_ON_BINDLESS: u32 = 1 << 16;
    pub const BINNING_VS_DEFAULT: u32 = 1 << 17;
    pub const SHORT_PRESENT_IB: u32 = 1 << 18;
    pub const SCANOUT_UBWC_DIRECT: u32 = 1 << 19;
    pub const CLIENT_LOW_PRIORITY_DEFAULT: u32 = 1 << 20;
    pub const SHARED_RT_IOSURFACE_WC: u32 = 1 << 21;
    pub const DUAL_WAVE_DISPATCH: u32 = 1 << 22;
    pub const PVTMEM_DOUBLE_PER_WAVE: u32 = 1 << 23;
}

pub mod gpu_support_flags {
    pub const PROFILE_KNOWN: u32 = 1 << 0;
    pub const AIR_IR3: u32 = 1 << 1;
    pub const PM4_EMIT: u32 = 1 << 2;
    pub const XNU_SUBMIT: u32 = 1 << 3;
    pub const GMEM_PLAN: u32 = 1 << 4;
    pub const UBWC_DIRECT: u32 = 1 << 5;
    pub const PM4_COMPUTE_BLIT: u32 = 1 << 6;
    pub const EXECUTION_READY: u32 = AIR_IR3 | PM4_EMIT | XNU_SUBMIT;
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NmGpuProfile {
    pub chip_id: u32,
    pub gpu_gen: u32,
    pub gmem_base: u64,
    pub uche_trap_base: u64,
    pub gmem_total_bytes: u32,
    pub gmem_usable_bytes: u32,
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
    pub min_access_length: u32,
    pub lrz_active_slots: u32,
    pub lrz_scratch_bytes: u32,
    pub vsc_min_bo_bytes: u32,
    pub scanout_width: u32,
    pub scanout_height: u32,
    pub scanout_refresh_hz: u32,
    pub scanout_row_align: u32,
    pub feature_flags: u32,
    pub support_flags: u32,
}

impl NmGpuProfile {
    #[inline]
    pub const fn has_feature(&self, flag: u32) -> bool {
        (self.feature_flags & flag) == flag
    }

    #[inline]
    pub const fn supports(&self, flag: u32) -> bool {
        (self.support_flags & flag) == flag
    }

    #[inline]
    pub const fn supports_air_ir3(&self) -> bool {
        self.supports(gpu_support_flags::AIR_IR3)
    }

    #[inline]
    pub const fn supports_pm4_emit(&self) -> bool {
        self.supports(gpu_support_flags::PM4_EMIT)
    }

    #[inline]
    pub const fn supports_pm4_compute_blit(&self) -> bool {
        self.supports(gpu_support_flags::PM4_COMPUTE_BLIT)
    }

    #[inline]
    pub const fn supports_xnu_submit(&self) -> bool {
        self.supports(gpu_support_flags::XNU_SUBMIT)
    }

    #[inline]
    pub const fn supports_gmem_plan(&self) -> bool {
        self.supports(gpu_support_flags::GMEM_PLAN)
    }

    #[inline]
    pub const fn is_execution_ready(&self) -> bool {
        self.supports(gpu_support_flags::EXECUTION_READY)
    }
}

pub static ADRENO740_PROFILE: NmGpuProfile = NmGpuProfile {
    chip_id: ADRENO740_CHIP_ID,
    gpu_gen: GpuGen::A7xx as u32,
    gmem_base: ADRENO740_GMEM_BASE,
    uche_trap_base: ADRENO740_UCHE_TRAP_BASE,
    gmem_total_bytes: ADRENO740_GMEM_BYTES,
    gmem_usable_bytes: ADRENO740_GMEM_USABLE_BYTES,
    num_ccu: 6,
    num_slices: 1,
    tile_align_w: 96,
    tile_align_h: 32,
    tile_max_w: 2016,
    tile_max_h: 2032,
    ubwc_version: ADRENO740_UBWC_VERSION,
    highest_bank_bit: ADRENO740_HIGHEST_BANK_BIT,
    ubwc_swizzle: ADRENO740_UBWC_SWIZZLE,
    macrotile_mode: ADRENO740_MACROTILE_MODE,
    min_access_length: 32,
    lrz_active_slots: 12,
    lrz_scratch_bytes: 6 * 1024 * 1024,
    vsc_min_bo_bytes: 0x0060_2000,
    scanout_width: GOP_SCANOUT_WIDTH,
    scanout_height: GOP_SCANOUT_HEIGHT,
    scanout_refresh_hz: GOP_SCANOUT_REFRESH_HZ,
    scanout_row_align: ADRENO740_LINEAR_ALIGN_BGRA8,
    feature_flags: gpu_feature_flags::SCANOUT_UBWC_DIRECT
        | gpu_feature_flags::SHARED_RT_IOSURFACE_WC,
    support_flags: gpu_support_flags::PROFILE_KNOWN
        | gpu_support_flags::AIR_IR3
        | gpu_support_flags::PM4_EMIT
        | gpu_support_flags::XNU_SUBMIT
        | gpu_support_flags::GMEM_PLAN
        | gpu_support_flags::UBWC_DIRECT
        | gpu_support_flags::PM4_COMPUTE_BLIT,
};

pub static ADRENO750_PROFILE: NmGpuProfile = NmGpuProfile {
    chip_id: ADRENO750_CHIP_ID,
    gpu_gen: GpuGen::A7xx as u32,
    gmem_base: ADRENO750_GMEM_BASE,
    uche_trap_base: ADRENO740_UCHE_TRAP_BASE,
    gmem_total_bytes: ADRENO750_GMEM_BYTES,
    gmem_usable_bytes: ADRENO750_GMEM_USABLE_BYTES,
    num_ccu: 6,
    num_slices: 1,
    tile_align_w: 96,
    tile_align_h: 32,
    tile_max_w: 2016,
    tile_max_h: 2032,
    ubwc_version: ADRENO740_UBWC_VERSION,
    highest_bank_bit: ADRENO740_HIGHEST_BANK_BIT,
    ubwc_swizzle: ADRENO740_UBWC_SWIZZLE,
    macrotile_mode: ADRENO740_MACROTILE_MODE,
    min_access_length: 32,
    lrz_active_slots: 8,
    lrz_scratch_bytes: 12 * 1024 * 1024,
    vsc_min_bo_bytes: 0x0280_2000,
    scanout_width: GOP_SCANOUT_WIDTH,
    scanout_height: GOP_SCANOUT_HEIGHT,
    scanout_refresh_hz: GOP_SCANOUT_REFRESH_HZ,
    scanout_row_align: ADRENO740_LINEAR_ALIGN_BGRA8,
    feature_flags: gpu_feature_flags::GMEM_VPC_ATTR_BUF
        | gpu_feature_flags::CONCURRENT_BINNING
        | gpu_feature_flags::HW_VSC_DEFAULT
        | gpu_feature_flags::GENERIC_SYSMEM_CLEAR
        | gpu_feature_flags::FLUSH_PER_OVERLAP_OVERWRITE
        | gpu_feature_flags::STRICT_UCHE_CLEAN_BEFORE_INV
        | gpu_feature_flags::LARGE_SYSMEM_CCU
        | gpu_feature_flags::EARLY_PREAMBLE_DEFAULT
        | gpu_feature_flags::PREAMBLE_CONSTS_DEFAULT
        | gpu_feature_flags::NATIVE_MSAA_DEFAULT
        | gpu_feature_flags::SCHEDULED_PRESENT_DEFAULT
        | gpu_feature_flags::IOS_FEATURE_SETS_DEFAULT
        | gpu_feature_flags::SHARED_RT_UBWC_DEFAULT
        | gpu_feature_flags::TILED63_MIPS_DEFAULT
        | gpu_feature_flags::SMALL_CS_TILE63_DEFAULT
        | gpu_feature_flags::REEMIT_CS_CONSTS_ON_BINDLESS
        | gpu_feature_flags::BINNING_VS_DEFAULT
        | gpu_feature_flags::SHORT_PRESENT_IB
        | gpu_feature_flags::SCANOUT_UBWC_DIRECT
        | gpu_feature_flags::CLIENT_LOW_PRIORITY_DEFAULT,
    support_flags: gpu_support_flags::PROFILE_KNOWN
        | gpu_support_flags::AIR_IR3
        | gpu_support_flags::PM4_EMIT
        | gpu_support_flags::XNU_SUBMIT
        | gpu_support_flags::GMEM_PLAN
        | gpu_support_flags::UBWC_DIRECT
        | gpu_support_flags::PM4_COMPUTE_BLIT,
};

pub static ADRENO830_PROFILE: NmGpuProfile = NmGpuProfile {
    chip_id: ADRENO830_CHIP_ID,
    gpu_gen: GpuGen::A8xx as u32,
    gmem_base: ADRENO830_GMEM_BASE,
    uche_trap_base: ADRENO830_UCHE_TRAP_BASE,
    gmem_total_bytes: ADRENO830_GMEM_BYTES,
    gmem_usable_bytes: ADRENO830_GMEM_USABLE_BYTES,
    num_ccu: 6,
    num_slices: 3,
    tile_align_w: ADRENO830_TILE_ALIGN_W,
    tile_align_h: ADRENO830_TILE_ALIGN_H,
    tile_max_w: ADRENO830_TILE_MAX_W,
    tile_max_h: ADRENO830_TILE_MAX_H,
    ubwc_version: ADRENO830_UBWC_VERSION,
    highest_bank_bit: ADRENO830_HIGHEST_BANK_BIT,
    ubwc_swizzle: ADRENO830_UBWC_SWIZZLE,
    macrotile_mode: ADRENO830_MACROTILE_MODE,
    min_access_length: ADRENO830_MIN_ACCESS_LENGTH,
    lrz_active_slots: 8,
    lrz_scratch_bytes: 12 * 1024 * 1024,
    vsc_min_bo_bytes: 0x0280_2000,
    scanout_width: ADRENO830_SCANOUT_WIDTH,
    scanout_height: ADRENO830_SCANOUT_HEIGHT,
    scanout_refresh_hz: ADRENO830_SCANOUT_REFRESH_HZ,
    scanout_row_align: ADRENO830_SCANOUT_ROW_ALIGN,
    feature_flags: gpu_feature_flags::GMEM_VPC_ATTR_BUF
        | gpu_feature_flags::GMEM_VPC_POS_BUF
        | gpu_feature_flags::CONCURRENT_BINNING
        | gpu_feature_flags::STRICT_UCHE_CLEAN_BEFORE_INV
        | gpu_feature_flags::EARLY_PREAMBLE_DEFAULT
        | gpu_feature_flags::PREAMBLE_CONSTS_DEFAULT
        | gpu_feature_flags::NATIVE_MSAA_DEFAULT
        | gpu_feature_flags::SCHEDULED_PRESENT_DEFAULT
        | gpu_feature_flags::REEMIT_CS_CONSTS_ON_BINDLESS
        | gpu_feature_flags::SCANOUT_UBWC_DIRECT
        | gpu_feature_flags::DUAL_WAVE_DISPATCH
        | gpu_feature_flags::PVTMEM_DOUBLE_PER_WAVE,
    // Contract 7 (Phase 6): AIR->IR3, Gen8 Compute/2D Blit, Sysmem 3D, 12 MiB GMEM binning,
    // UBWC 5.0 direct surfaces, Sm8750Gpu XNU submit, and DPU 12.0 UBWC 5.0 direct scanout
    // (runtime-gated on Sm8750Gpu QUERY bits 11:10; fail-closed linear on older kernels).
    support_flags: gpu_support_flags::PROFILE_KNOWN
        | gpu_support_flags::AIR_IR3
        | gpu_support_flags::PM4_EMIT
        | gpu_support_flags::PM4_COMPUTE_BLIT
        | gpu_support_flags::XNU_SUBMIT
        | gpu_support_flags::GMEM_PLAN
        | gpu_support_flags::UBWC_DIRECT,
};

#[inline]
pub const fn gpu_profile_for_chip(chip_id: u32) -> Option<&'static NmGpuProfile> {
    match chip_id {
        ADRENO740_CHIP_ID => Some(&ADRENO740_PROFILE),
        ADRENO750_CHIP_ID => Some(&ADRENO750_PROFILE),
        ADRENO830_CHIP_ID => Some(&ADRENO830_PROFILE),
        _ => None,
    }
}

#[inline]
pub const fn gpu_profile_for_chip_or_default(chip_id: u32) -> &'static NmGpuProfile {
    match gpu_profile_for_chip(chip_id) {
        Some(p) => p,
        None => &ADRENO740_PROFILE,
    }
}

#[inline]
pub const fn is_known_adreno_chip(chip_id: u32) -> bool {
    gpu_profile_for_chip(chip_id).is_some()
}

#[inline]
pub const fn is_supported_adreno_chip(chip_id: u32) -> bool {
    match gpu_profile_for_chip(chip_id) {
        Some(p) => p.is_execution_ready(),
        None => false,
    }
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BackendKind {
    Invalid = 0,
    LinuxMsm = 1,
    XnuAdreno = 2,
}

impl BackendKind {
    pub const fn from_u32(v: u32) -> Option<Self> {
        match v {
            1 => Some(Self::LinuxMsm),
            2 => Some(Self::XnuAdreno),
            _ => None,
        }
    }
}

#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResourceKind {
    Invalid = 0,
    Buffer = 1,
    Texture2D = 2,
    TextureView = 3,
    Heap = 4,
    ExternalIoSurface = 5,
    ExternalDmaBuf = 6,
    DescriptorPool = 7,
    CommandBufferIb = 8,
    ShaderBinary = 9,
}

#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ImageLayout {
    Linear = 0,
    Ubwc4 = 1,
    Gmem = 2,
    Tiled6_3 = 3,
    ScanoutLinear = 4,
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CoherencyMode {
    Invalid = 0,
    NonCoherent = 1,
    OwnedCoherent = 2,
    HostImportExplicitMaint = 3,
}

pub mod visibility_flags {
    pub const REQUIRES_CPU_CLEAN_BEFORE_GPU: u32 = 1 << 0;
    pub const REQUIRES_CPU_INVALIDATE_AFTER_GPU: u32 = 1 << 1;
    pub const GMEM_APPROVED_BY_BACKEND: u32 = 1 << 2;
    pub const UBWC_APPROVED_BY_BACKEND: u32 = 1 << 3;
    pub const SCANOUT_COMPATIBLE: u32 = 1 << 4;
    pub const EXTERNAL_SHARED: u32 = 1 << 5;
    pub const ALIASED_IN_HEAP: u32 = 1 << 6;
    pub const NO_CPU_MAP: u32 = 1 << 7;
}

#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PixelFormat {
    None = 0,
    A8Unorm = 1,
    R8Unorm = 10,
    R8UnormSrgb = 11,
    R8Snorm = 12,
    R8Uint = 13,
    R8Sint = 14,
    R16Unorm = 20,
    R16Snorm = 22,
    R16Uint = 23,
    R16Sint = 24,
    R16Float = 25,
    Rg8Unorm = 30,
    Rg8UnormSrgb = 31,
    Rg8Snorm = 32,
    Rg8Uint = 33,
    Rg8Sint = 34,
    B5G6R5Unorm = 40,
    A1Bgr5Unorm = 41,
    Abgr4Unorm = 42,
    Bgr5A1Unorm = 43,
    R32Uint = 53,
    R32Sint = 54,
    R32Float = 55,
    Rg16Unorm = 60,
    Rg16Snorm = 62,
    Rg16Uint = 63,
    Rg16Sint = 64,
    Rg16Float = 65,
    Rgba8Unorm = 70,
    Rgba8UnormSrgb = 71,
    Rgba8Snorm = 72,
    Rgba8Uint = 73,
    Rgba8Sint = 74,
    Bgra8Unorm = 80,
    Bgra8UnormSrgb = 81,
    Rgb10A2Unorm = 90,
    Rgb10A2Uint = 91,
    Rg11B10Float = 92,
    Rgb9E5Float = 93,
    Bgr10A2Unorm = 94,
    Rg32Uint = 103,
    Rg32Sint = 104,
    Rg32Float = 105,
    Rgba16Unorm = 110,
    Rgba16Snorm = 112,
    Rgba16Uint = 113,
    Rgba16Sint = 114,
    Rgba16Float = 115,
    Rgba32Uint = 123,
    Rgba32Sint = 124,
    Rgba32Float = 125,
    Bc1Rgba = 130,
    Bc1RgbaSrgb = 131,
    Bc2Rgba = 132,
    Bc2RgbaSrgb = 133,
    Bc3Rgba = 134,
    Bc3RgbaSrgb = 135,
    Bc4RUnorm = 140,
    Bc4RSnorm = 141,
    Bc5RgUnorm = 142,
    Bc5RgSnorm = 143,
    Bc6hRgbFloat = 150,
    Bc6hRgbUfloat = 151,
    Bc7RgbaUnorm = 152,
    Bc7RgbaUnormSrgb = 153,
    EacR11Unorm = 170,
    EacR11Snorm = 172,
    EacRg11Unorm = 174,
    EacRg11Snorm = 176,
    EacRgba8 = 178,
    EacRgba8Srgb = 179,
    Etc2Rgb8 = 180,
    Etc2Rgb8Srgb = 181,
    Etc2Rgb8A1 = 182,
    Etc2Rgb8A1Srgb = 183,
    Astc4x4Srgb = 186,
    Astc5x4Srgb = 187,
    Astc5x5Srgb = 188,
    Astc6x5Srgb = 189,
    Astc6x6Srgb = 190,
    Astc8x5Srgb = 192,
    Astc8x6Srgb = 193,
    Astc8x8Srgb = 194,
    Astc10x5Srgb = 195,
    Astc10x6Srgb = 196,
    Astc10x8Srgb = 197,
    Astc10x10Srgb = 198,
    Astc12x10Srgb = 199,
    Astc12x12Srgb = 200,
    Astc4x4Ldr = 204,
    Astc5x4Ldr = 205,
    Astc5x5Ldr = 206,
    Astc6x5Ldr = 207,
    Astc6x6Ldr = 208,
    Astc8x5Ldr = 210,
    Astc8x6Ldr = 211,
    Astc8x8Ldr = 212,
    Astc10x5Ldr = 213,
    Astc10x6Ldr = 214,
    Astc10x8Ldr = 215,
    Astc10x10Ldr = 216,
    Astc12x10Ldr = 217,
    Astc12x12Ldr = 218,
    Astc4x4Hdr = 222,
    Astc5x4Hdr = 223,
    Astc5x5Hdr = 224,
    Astc6x5Hdr = 225,
    Astc6x6Hdr = 226,
    Astc8x5Hdr = 228,
    Astc8x6Hdr = 229,
    Astc8x8Hdr = 230,
    Astc10x5Hdr = 231,
    Astc10x6Hdr = 232,
    Astc10x8Hdr = 233,
    Astc10x10Hdr = 234,
    Astc12x10Hdr = 235,
    Astc12x12Hdr = 236,
    Gbgr422 = 240,
    Bgrg422 = 241,
    Depth16Unorm = 250,
    Depth32Float = 252,
    Stencil8 = 253,
    Depth32FloatStencil8 = 260,
    YCbCr420v = 500,
    YCbCr420f = 501,
    YCbCrP010 = 502,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NmResourceToken {
    pub id: u64,
    pub generation: u32,
    pub kind: u16,
    pub flags: u16,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NmGpuAddress {
    pub va: u64,
    pub address_space_generation: u64,
    pub size_bytes: u64,
    pub align_bytes: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NmVisibilityContract {
    pub coherency_mode: u32,
    pub cpu_access_mask: u32,
    pub gpu_access_mask: u32,
    pub capability_flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NmResourceDescriptor {
    pub token: NmResourceToken,
    pub gpu_addr: NmGpuAddress,
    pub visibility: NmVisibilityContract,
    pub layout: u16,
    pub pixel_format: u16,
    pub width: u32,
    pub height: u32,
    pub stride_bytes: u32,
}

const _: () = {
    assert!(size_of::<NmResourceToken>() == 16);
    assert!(align_of::<NmResourceToken>() == 8);
    assert!(offset_of!(NmResourceToken, id) == 0);
    assert!(offset_of!(NmResourceToken, generation) == 8);
    assert!(offset_of!(NmResourceToken, kind) == 12);
    assert!(offset_of!(NmResourceToken, flags) == 14);

    assert!(size_of::<NmGpuAddress>() == 32);
    assert!(align_of::<NmGpuAddress>() == 8);
    assert!(offset_of!(NmGpuAddress, va) == 0);
    assert!(offset_of!(NmGpuAddress, address_space_generation) == 8);
    assert!(offset_of!(NmGpuAddress, size_bytes) == 16);
    assert!(offset_of!(NmGpuAddress, align_bytes) == 24);
    assert!(offset_of!(NmGpuAddress, flags) == 28);

    assert!(size_of::<NmVisibilityContract>() == 16);
    assert!(align_of::<NmVisibilityContract>() == 4);
    assert!(offset_of!(NmVisibilityContract, coherency_mode) == 0);
    assert!(offset_of!(NmVisibilityContract, cpu_access_mask) == 4);
    assert!(offset_of!(NmVisibilityContract, gpu_access_mask) == 8);
    assert!(offset_of!(NmVisibilityContract, capability_flags) == 12);

    assert!(size_of::<NmResourceDescriptor>() == 80);
    assert!(align_of::<NmResourceDescriptor>() == 8);
    assert!(offset_of!(NmResourceDescriptor, token) == 0);
    assert!(offset_of!(NmResourceDescriptor, gpu_addr) == 16);
    assert!(offset_of!(NmResourceDescriptor, visibility) == 48);
    assert!(offset_of!(NmResourceDescriptor, layout) == 64);
    assert!(offset_of!(NmResourceDescriptor, pixel_format) == 66);
    assert!(offset_of!(NmResourceDescriptor, width) == 68);
    assert!(offset_of!(NmResourceDescriptor, height) == 72);
    assert!(offset_of!(NmResourceDescriptor, stride_bytes) == 76);

    assert!(size_of::<NmGpuProfile>() == 112);
    assert!(align_of::<NmGpuProfile>() == 8);
    assert!(offset_of!(NmGpuProfile, chip_id) == 0);
    assert!(offset_of!(NmGpuProfile, gpu_gen) == 4);
    assert!(offset_of!(NmGpuProfile, gmem_base) == 8);
    assert!(offset_of!(NmGpuProfile, uche_trap_base) == 16);
    assert!(offset_of!(NmGpuProfile, gmem_total_bytes) == 24);
    assert!(offset_of!(NmGpuProfile, gmem_usable_bytes) == 28);
    assert!(offset_of!(NmGpuProfile, num_ccu) == 32);
    assert!(offset_of!(NmGpuProfile, num_slices) == 36);
    assert!(offset_of!(NmGpuProfile, tile_align_w) == 40);
    assert!(offset_of!(NmGpuProfile, tile_align_h) == 44);
    assert!(offset_of!(NmGpuProfile, tile_max_w) == 48);
    assert!(offset_of!(NmGpuProfile, tile_max_h) == 52);
    assert!(offset_of!(NmGpuProfile, ubwc_version) == 56);
    assert!(offset_of!(NmGpuProfile, highest_bank_bit) == 60);
    assert!(offset_of!(NmGpuProfile, ubwc_swizzle) == 64);
    assert!(offset_of!(NmGpuProfile, macrotile_mode) == 68);
    assert!(offset_of!(NmGpuProfile, min_access_length) == 72);
    assert!(offset_of!(NmGpuProfile, lrz_active_slots) == 76);
    assert!(offset_of!(NmGpuProfile, lrz_scratch_bytes) == 80);
    assert!(offset_of!(NmGpuProfile, vsc_min_bo_bytes) == 84);
    assert!(offset_of!(NmGpuProfile, scanout_width) == 88);
    assert!(offset_of!(NmGpuProfile, scanout_height) == 92);
    assert!(offset_of!(NmGpuProfile, scanout_refresh_hz) == 96);
    assert!(offset_of!(NmGpuProfile, scanout_row_align) == 100);
    assert!(offset_of!(NmGpuProfile, feature_flags) == 104);
    assert!(offset_of!(NmGpuProfile, support_flags) == 108);
};
