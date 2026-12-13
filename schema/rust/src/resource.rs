use core::mem::{align_of, offset_of, size_of};

pub const ADRENO740_CHIP_ID: u32 = 0x4305_0A01;
pub const ADRENO750_CHIP_ID: u32 = 0x4305_1401;
/// Adreno 840 (SM8850, `a8xx_gen2`): Mesa 85fda3b `freedreno_devices.py:1397` `0xffff44050A31`,
/// the chip id our kernel's GetDeviceInfo answers (AGXAccelerator.cpp `agx_soft_facts`, msm's).
pub const ADRENO840_CHIP_ID: u32 = 0x4405_0A31;

/// Chips the planner and the XNU backend accept. A840 is accepted for planning, compiling and
/// host decode; live PM4 submission on it is gated by `AdrenoChipProfile::pm4_backend_ready`.
#[inline]
pub const fn is_supported_adreno_chip(chip_id: u32) -> bool {
    chip_id == ADRENO740_CHIP_ID || chip_id == ADRENO750_CHIP_ID || chip_id == ADRENO840_CHIP_ID
        || (cfg!(feature = "a830") && matches!(chip_id, ADRENO830_CHIP_ID | ADRENO830_CHIP_ID_KGSL))
}

/// Gen8 (A8XX) chips: A830 (Elden's delta) and A840 (ours). Selects the A8XX PM4 emitter.
#[inline]
pub const fn is_gen8_adreno_chip(chip_id: u32) -> bool {
    chip_id == ADRENO830_CHIP_ID || chip_id == ADRENO830_CHIP_ID_KGSL || chip_id == ADRENO840_CHIP_ID
}
pub const ADRENO740_GMEM_BASE: u64 = 0x0000_0000_0100_0000;
pub const ADRENO740_GMEM_BYTES: u32 = 3_145_728;
pub const ADRENO740_VA_START: u64 = 0x0000_0001_0000_0000;
pub const ADRENO740_VA_SIZE: u64 = 0x0000_FFFF_0000_0000;
pub const ADRENO740_VA_INPUT_BITS: u32 = 48;
pub const ADRENO740_PA_OUTPUT_BITS: u32 = 40;
pub const ADRENO740_UCHE_TRAP_BASE: u64 = 0x0001_FFFF_FFFF_F000;
pub const ADRENO740_UBWC_VERSION: u32 = 4;
pub const ADRENO740_HIGHEST_BANK_BIT: u32 = 16;
pub const ADRENO740_UBWC_SWIZZLE: u32 = 6;
pub const ADRENO740_MACROTILE_MODE: u32 = 1;
pub const ADRENO740_LINEAR_ALIGN_BGRA8: u32 = 256;
pub const ADRENO740_LINEAR_ALIGN_RGBA16F: u32 = 512;
pub const ADRENO740_PAGE_BYTES: u32 = 4096;

pub const GOP_SCANOUT_WIDTH: u32 = 3048;
pub const GOP_SCANOUT_HEIGHT: u32 = 2032;
pub const GOP_SCANOUT_REFRESH_HZ: u32 = 120;
pub const GOP_SCANOUT_STRIDE_BYTES: u32 = 12_192;
pub const GOP_SCANOUT_TOTAL_BYTES: u32 = 24_774_144;

// SM8750 / Adreno 830 (`a8xx_gen1`) hardware constants (Elden A830 delta 79eaf1d, MIT)
// verified against Mesa `85fda3b36405` (`freedreno_devices.py`) and Elden KMD (`A830Regs.h`).
pub const ADRENO830_CHIP_ID: u32 = 0x4405_0000;
pub const ADRENO830_CHIP_ID_KGSL: u32 = 0x4405_0001;
pub const ADRENO830_GMEM_BASE: u64 = 0x0000_0000_0400_0000; // 64 MiB aligned
pub const ADRENO830_GMEM_BYTES: u32 = 12 * 1024 * 1024; // 12 MiB (`0x00C0_0000`)
pub const ADRENO830_UCHE_TRAP_BASE: u64 = 0x0001_FFFF_FFFF_F000;
pub const ADRENO830_VA_START_DEFAULT: u64 = 0x0000_0000_2000_0000;
pub const ADRENO830_VA_SIZE_DEFAULT: u64 = 0x0000_0003_E000_0000;
pub const ADRENO830_NUM_CCU: u32 = 6;
pub const ADRENO830_NUM_SLICES: u32 = 3;
pub const ADRENO830_TILE_ALIGN_W: u32 = 96;
pub const ADRENO830_TILE_ALIGN_H: u32 = 32;
pub const ADRENO830_TILE_MAX_W: u32 = 16_416;
pub const ADRENO830_TILE_MAX_H: u32 = 16_384;
pub const ADRENO830_UBWC_VERSION: u32 = 5;
pub const ADRENO830_HIGHEST_BANK_BIT: u32 = 16;
pub const ADRENO830_UBWC_SWIZZLE: u32 = 6;
pub const ADRENO830_MACROTILE_MODE: u32 = 1;
pub const ADRENO830_PAGE_BYTES: u32 = 4096;

// OnePlus Pad 4 / SM8850 / Adreno 840 (`a8xx_gen2`) hardware constants: Mesa 85fda3b
// `freedreno_devices.py:1306-1325` (a8xx_gen2) + `:1396-1415` (the A840 entry) and our kernel's
// GetDeviceInfo answer (kit2-all1 642f4b87 AGXAccelerator.cpp:1506-1516, hakios_iceland_gpu.c
// hakios_iceland_gpu_agx_facts: GMEM_RANGE_MIN, UCHE_TRAP_BASE, the [4 GB, 8 GB) window).
pub const ADRENO840_GMEM_BASE: u64 = 0x0000_0000_0400_0000;
pub const ADRENO840_GMEM_BYTES: u32 = 18 * 1024 * 1024; // 18 MiB (`0x0120_0000`)
/// GMEM below the per-CCU carve-out in GMEM mode (Mesa `fd6_gmem_cache.h` `__calc_gmem_cache_offsets`,
/// chip 8: 6 CCUs x (bv_pos 32 KiB + attr 48 KiB + pos 24 KiB + color 16 KiB + depth 256 KiB)).
pub const ADRENO840_GMEM_USABLE_BYTES: u32 = 0x00FC_C000; // 16,564,224 B (15.80 MiB)
pub const ADRENO840_UCHE_TRAP_BASE: u64 = 0x0001_FFFF_FFFF_F000;
pub const ADRENO840_VA_START_DEFAULT: u64 = 0x0000_0001_0000_0000;
pub const ADRENO840_VA_SIZE_DEFAULT: u64 = 0x0000_0001_0000_0000;
pub const ADRENO840_NUM_CCU: u32 = 6;
pub const ADRENO840_NUM_SLICES: u32 = 3;
pub const ADRENO840_TILE_ALIGN_W: u32 = 96;
pub const ADRENO840_TILE_ALIGN_H: u32 = 32;
pub const ADRENO840_TILE_MAX_W: u32 = 16_416;
pub const ADRENO840_TILE_MAX_H: u32 = 16_384;
pub const ADRENO840_UBWC_VERSION: u32 = 6;
pub const ADRENO840_HIGHEST_BANK_BIT: u32 = 16;
pub const ADRENO840_UBWC_SWIZZLE: u32 = 6;
pub const ADRENO840_MACROTILE_MODE: u32 = 1;
pub const ADRENO840_REG_SIZE_VEC4: u32 = 128;
pub const ADRENO840_PAGE_BYTES: u32 = 4096;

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
    Etc2Rgb8a1 = 182,
    Etc2Rgb8a1Srgb = 183,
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
    Depth24Stencil8 = 255,
    Depth32FloatStencil8 = 260,
    X24S8Uint = 262,
    YCbCr420v = 500,
    YCbCr420f = 501,
    YCbCrP010 = 502,
    Bgr10XrUnorm = 554,
    Bgr10XrSrgb = 555,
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
};
