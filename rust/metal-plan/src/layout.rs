// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Rules 6 & 9: Image layout (Linear / UBWC / GMEM), backend-approved GMEM/UBWC eligibility,
//! GOP 3048x2032@120Hz scanout contract, and complete 10-dimension PipelineCacheKey (Phase 4 ready).

use native_metal_schema::{
    gpu_feature_flags, gpu_profile_for_chip, gpu_profile_for_chip_or_default,
    is_known_adreno_chip, visibility_flags, ImageLayout, NmResourceDescriptor, PixelFormat,
    ADRENO740_CHIP_ID, ADRENO740_LINEAR_ALIGN_BGRA8, ADRENO740_LINEAR_ALIGN_RGBA16F,
    ADRENO830_SCANOUT_HEIGHT, ADRENO830_SCANOUT_STRIDE_BYTES, ADRENO830_SCANOUT_WIDTH,
    GOP_SCANOUT_HEIGHT, GOP_SCANOUT_STRIDE_BYTES, GOP_SCANOUT_WIDTH,
};

/// Adreno 740 (`0x43050a01`, FD740) / Adreno 750 (`0x43051401`, FD750) / Adreno 830
/// (`0x44050001`, Gen8) GMEM hardware constants locked to Mesa (`freedreno_devices.py`,
/// `tu_pass.cc`, `fd6_gmem_cache.h`).
pub use native_metal_schema::{
    ADRENO740_GMEM_USABLE_BYTES, ADRENO750_GMEM_USABLE_BYTES, ADRENO830_GMEM_USABLE_BYTES,
};

#[inline]
pub const fn gmem_usable_bytes_for_chip(chip_id: u32) -> u32 {
    gpu_profile_for_chip_or_default(chip_id).gmem_usable_bytes
}
pub const ADRENO740_TILE_ALIGN_W: u32 = 96;
pub const ADRENO740_TILE_ALIGN_H: u32 = 32;
pub const ADRENO740_TILE_MAX_W: u32 = 2016;
pub const ADRENO740_TILE_MAX_H: u32 = 2032;
pub const ADRENO740_GMEM_ALIGN_W: u32 = 16;
pub const ADRENO740_GMEM_ALIGN_H: u32 = 4;
pub const ADRENO740_GMEM_MAX_TILES: u32 = 256;

/// Adreno 830 (`0x44050001`, Gen8 / `a8xx_gen1`, 3 slices / 6 CCUs, 12 MiB GMEM @ `0x04000000`)
/// hardware GMEM partition constants locked to Mesa `6faf5977` (`freedreno_devices.py`,
/// `fd6_gmem_cache.h`, `tu_pass.cc`).
pub const ADRENO830_NUM_SLICES: u32 = 3;
pub const ADRENO830_NUM_CCU: u32 = 6;
pub const ADRENO830_TILE_ALIGN_W: u32 = 96;
pub const ADRENO830_TILE_ALIGN_H: u32 = 32;
pub const ADRENO830_TILE_MAX_W: u32 = 16416;
pub const ADRENO830_TILE_MAX_H: u32 = 16384;
pub const ADRENO830_GMEM_ALIGN_W: u32 = 16;
pub const ADRENO830_GMEM_ALIGN_H: u32 = 4;
pub const ADRENO830_GMEM_MAX_TILES: u32 = 256;
pub const ADRENO830_GMEM_DEPTH_CCU_OFFSET: u32 = 0x009C_C000;
pub const ADRENO830_GMEM_COLOR_CCU_OFFSET: u32 = 0x00B4_C000;
pub const ADRENO830_GMEM_VPC_POS_OFFSET: u32 = 0x00B6_4000;
pub const ADRENO830_GMEM_VPC_ATTR_OFFSET: u32 = 0x00B8_8000;
pub const ADRENO830_GMEM_VPC_BV_POS_OFFSET: u32 = 0x00BD_0000;

/// Adreno 740 (`0x43050a01`) UBWC 4.0 hardware layout constants locked to Mesa `85fda3b36405`
/// (`fd6_layout.c`, `fd6_view.cc`) and `cpp/pm4-a740/include/pm4_a740/ubwc_a740.h`.
pub const ADRENO740_UBWC_MIN_WIDTH: u32 = 16;
pub const ADRENO740_UBWC_BASE_ALIGN: u64 = 4096;
pub const ADRENO740_UBWC_FLAG_PITCH_ALIGN: u32 = 64;
pub const ADRENO740_UBWC_FLAG_HEIGHT_ALIGN: u32 = 16;
pub const ADRENO740_UBWC_FLAG_PLANE_ALIGN: u64 = 4096;
/// UBWC 4.0 uncompressed block sentinel byte (`0x1F`, bits[4:0]=0x1F, bits[7:5]=0).
/// Verified on real Adreno 750 silicon across all 17 UBWC 4.0 color/depth formats:
/// hardware itself emits `0x1F` for incompressible blocks, whereas `0xFF` (bits[7:5]=0b111)
/// corrupts 13/17 formats (`RGBA16F`, `RG11B10F`, `RG16F`, `R32F`, `RG32F`, `RGBA32F`,
/// `Depth32F`, `RG8`, `R16*`, `RGBA16*`, `RGBA32*`) by triggering undefined compressed modes.
pub const ADRENO740_UBWC_UNCOMPRESSED_BYTE: u8 = 0x1F;
pub const ADRENO740_UBWC_UNCOMPRESSED_U32: u32 = 0x1F1F_1F1F;

/// Adreno 830 (`0x44050001`, Gen8 / `a8xx_gen1`) UBWC 5.0 hardware layout & global config
/// constants locked to Mesa `6faf5977` (`fd6_layout.c`, `fd6_view.cc`, `freedreno_devices.py`),
/// `Sm8750Gpu` (`A830Regs.h` / `A830Cp.cpp`), and `cpp/pm4-a740/include/pm4_a740/ubwc_a830.h`.
pub const ADRENO830_UBWC_VERSION: u32 = 5;
pub const ADRENO830_UBWC_HIGHEST_BANK_BIT: u32 = 16;
pub const ADRENO830_UBWC_SWIZZLE: u32 = 6;
pub const ADRENO830_UBWC_MACROTILE_MODE: u32 = 1;
pub const ADRENO830_UBWC_MIN_ACCESS_LENGTH: u32 = 32;
pub const ADRENO830_UBWC_MIN_WIDTH: u32 = 16;
pub const ADRENO830_UBWC_BASE_ALIGN: u64 = 4096;
pub const ADRENO830_UBWC_FLAG_PITCH_ALIGN: u32 = 64;
pub const ADRENO830_UBWC_FLAG_HEIGHT_ALIGN: u32 = 16;
pub const ADRENO830_UBWC_FLAG_MIP_H_ALIGN: u32 = 64;
pub const ADRENO830_UBWC_FLAG_PLANE_ALIGN: u64 = 4096;
pub const ADRENO830_UBWC_MAX_MIP_LEVELS: usize = 15;
pub const ADRENO830_UBWC_UNCOMPRESSED_BYTE: u8 = 0x1F;
pub const ADRENO830_UBWC_UNCOMPRESSED_U32: u32 = 0x1F1F_1F1F;

/// Adreno 830 UBWC 5.0 global hardware parameters programmed by `Sm8750Gpu::hwInit`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ubwc5Config {
    pub ubwc_version: u32,
    pub highest_bank_bit: u32,
    pub ubwc_swizzle: u32,
    pub macrotile_mode: u32,
    pub min_access_length: u32,
}

impl Ubwc5Config {
    pub const fn adreno830() -> Self {
        Self {
            ubwc_version: ADRENO830_UBWC_VERSION,
            highest_bank_bit: ADRENO830_UBWC_HIGHEST_BANK_BIT,
            ubwc_swizzle: ADRENO830_UBWC_SWIZZLE,
            macrotile_mode: ADRENO830_UBWC_MACROTILE_MODE,
            min_access_length: ADRENO830_UBWC_MIN_ACCESS_LENGTH,
        }
    }
}

/// Bit-exact Rust mirror of `NmA830Ubwc5Layout` (`cpp/pm4-a740/include/pm4_a740/ubwc_a830.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ubwc5Layout {
    pub config: Ubwc5Config,
    pub block_width: u32,
    pub block_height: u32,
    pub cpp: u32,
    pub pitchalign_rel: u32,
    pub pixel_pitch: u32,
    pub pixel_height_aligned: u32,
    pub pixel_layer_size: u32,
    pub pixel_offset: u64,
    pub flag_pitch: u32,
    pub flag_height_aligned: u32,
    pub flag_layer_size: u32,
    pub flag_total_bytes: u64,
    pub flag_logw: u32,
    pub flag_logh: u32,
    /// `RB_*_FLAG_BUFFER_PITCH` / `RB_A2D_DEST_FLAG_BUFFER_PITCH` / `RB_RESOLVE_SYSTEM_FLAG_BUFFER_PITCH`.
    pub flag_pitch_reg_val: u32,
    /// `TPL1_A2D_SRC_TEXTURE_FLAG_PITCH` (`0xb2cc`, 8-bit `flag_pitch >> 6`, zero high bits).
    pub tpl_flag_pitch_reg_val: u32,
    pub total_bo_bytes: u64,
}

/// Bit-exact Rust mirror of `NmA830Ubwc5MipLayout` (`cpp/pm4-a740/include/pm4_a740/ubwc_a830.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ubwc5MipLayout {
    pub base: Ubwc5Layout,
    pub width0: u32,
    pub height0: u32,
    pub mip_levels: u32,
    pub layers: u32,
    pub pixel_level_offset: [u32; ADRENO830_UBWC_MAX_MIP_LEVELS],
    pub pixel_level_pitch: [u32; ADRENO830_UBWC_MAX_MIP_LEVELS],
    pub pixel_level_size: [u32; ADRENO830_UBWC_MAX_MIP_LEVELS],
    pub pixel_level_height_aligned: [u32; ADRENO830_UBWC_MAX_MIP_LEVELS],
    pub flag_level_offset: [u32; ADRENO830_UBWC_MAX_MIP_LEVELS],
    pub flag_level_pitch: [u32; ADRENO830_UBWC_MAX_MIP_LEVELS],
    pub flag_level_size: [u32; ADRENO830_UBWC_MAX_MIP_LEVELS],
}

/// Bit-exact Rust mirror of `NmA740Ubwc4Layout` (`cpp/pm4-a740/include/pm4_a740/ubwc_a740.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ubwc4Layout {
    pub block_width: u32,
    pub block_height: u32,
    pub cpp: u32,
    pub pitchalign_rel: u32,
    pub pixel_pitch: u32,
    pub pixel_height_aligned: u32,
    pub pixel_layer_size: u32,
    pub pixel_offset: u64,
    pub flag_pitch: u32,
    pub flag_height_aligned: u32,
    pub flag_layer_size: u32,
    pub flag_total_bytes: u64,
    pub flag_logw: u32,
    pub flag_logh: u32,
    pub flag_pitch_reg_val: u32,
    pub total_bo_bytes: u64,
}

#[inline]
const fn align_up_u64(v: u64, a: u64) -> u64 {
    (v + a - 1) / a * a
}

#[inline]
const fn ceil_div_u32(v: u32, d: u32) -> u32 {
    (((v as u64) + (d as u64) - 1) / (d as u64)) as u32
}

#[inline]
const fn ceil_log2_u32(v: u32) -> u32 {
    if v <= 1 {
        0
    } else {
        32 - (v - 1).leading_zeros()
    }
}

const fn is_r8g8_2comp_format(pixel_format: u16) -> bool {
    pixel_format == PixelFormat::Rg8Unorm as u16
        || pixel_format == PixelFormat::Rg8UnormSrgb as u16
        || pixel_format == PixelFormat::Rg8Snorm as u16
        || pixel_format == PixelFormat::Rg8Uint as u16
        || pixel_format == PixelFormat::Rg8Sint as u16
}

const fn base_cpp_ubwc(pixel_format: u16) -> u32 {
    // Match Mesa 85fda3b36405 tu_image.cc:341-357, fd6_resource.cc:80-113, and freedreno_devices.py:
    // Adreno 740/750 have `has_8bpp_ubwc = false` (8bpp R8*/A8Unorm must NOT use UBWC), and
    // Rgb9E5Float (`VK_FORMAT_E5B9G9R9_UFLOAT_PACK32`) does not support UBWC.
    if pixel_format == PixelFormat::R16Unorm as u16
        || pixel_format == PixelFormat::R16Uint as u16
        || pixel_format == PixelFormat::R16Sint as u16
        || pixel_format == PixelFormat::R16Float as u16
        || pixel_format == PixelFormat::Rg8Unorm as u16
        || pixel_format == PixelFormat::Rg8UnormSrgb as u16
        || pixel_format == PixelFormat::Rg8Uint as u16
        || pixel_format == PixelFormat::Rg8Sint as u16
        || pixel_format == PixelFormat::Depth16Unorm as u16
    {
        2
    } else if pixel_format == PixelFormat::R32Uint as u16
        || pixel_format == PixelFormat::R32Sint as u16
        || pixel_format == PixelFormat::R32Float as u16
        || pixel_format == PixelFormat::Rg16Unorm as u16
        || pixel_format == PixelFormat::Rg16Uint as u16
        || pixel_format == PixelFormat::Rg16Sint as u16
        || pixel_format == PixelFormat::Rg16Float as u16
        || pixel_format == PixelFormat::Rgba8Unorm as u16
        || pixel_format == PixelFormat::Rgba8UnormSrgb as u16
        || pixel_format == PixelFormat::Rgba8Uint as u16
        || pixel_format == PixelFormat::Rgba8Sint as u16
        || pixel_format == PixelFormat::Bgra8Unorm as u16
        || pixel_format == PixelFormat::Bgra8UnormSrgb as u16
        || pixel_format == PixelFormat::Rgb10A2Unorm as u16
        || pixel_format == PixelFormat::Rgb10A2Uint as u16
        || pixel_format == PixelFormat::Bgr10A2Unorm as u16
        || pixel_format == PixelFormat::Rg11B10Float as u16
        || pixel_format == PixelFormat::Depth32Float as u16
        || pixel_format == PixelFormat::Depth32FloatStencil8 as u16
    {
        4
    } else if pixel_format == PixelFormat::Rg32Uint as u16
        || pixel_format == PixelFormat::Rg32Sint as u16
        || pixel_format == PixelFormat::Rg32Float as u16
        || pixel_format == PixelFormat::Rgba16Unorm as u16
        || pixel_format == PixelFormat::Rgba16Uint as u16
        || pixel_format == PixelFormat::Rgba16Sint as u16
        || pixel_format == PixelFormat::Rgba16Float as u16
    {
        8
    } else if pixel_format == PixelFormat::Rgba32Uint as u16
        || pixel_format == PixelFormat::Rgba32Sint as u16
        || pixel_format == PixelFormat::Rgba32Float as u16
    {
        16
    } else {
        0
    }
}

const fn ubwc_blocksize(pixel_format: u16, base_cpp: u32, samples: u32) -> Option<(u32, u32)> {
    if is_r8g8_2comp_format(pixel_format) && samples == 1 {
        return Some((16, 8));
    }
    if base_cpp <= 2 && samples > 1 {
        return match samples {
            2 => Some((8, 4)),
            4 => Some((4, 4)),
            _ => None,
        };
    }
    match base_cpp * samples {
        1 | 2 | 4 => Some((16, 4)),
        8 => Some((8, 4)),
        16 => Some((4, 4)),
        32 => Some((4, 2)),
        _ => None,
    }
}

/// Computes the exact Adreno 740 UBWC 4.0 layout matching `nm_a740_compute_ubwc4_layout` and
/// pinned Mesa `85fda3b36405` (`fd6_layout.c`, `fd6_view.cc`) bit-for-bit.
pub fn compute_ubwc4_layout(
    width: u32,
    height: u32,
    pixel_format: u16,
    sample_count: u32,
    mip_levels: u32,
    layers: u32,
) -> Option<Ubwc4Layout> {
    if width == 0 || height == 0 || width > 16384 || height > 16384 {
        return None;
    }
    if width < ADRENO740_UBWC_MIN_WIDTH {
        return None;
    }
    let samples = if sample_count == 0 { 1 } else { sample_count };
    if !matches!(samples, 1 | 2 | 4) {
        return None;
    }
    let mips = if mip_levels == 0 { 1 } else { mip_levels };
    let nlayers = if layers == 0 { 1 } else { layers };
    if mips > 15
        || nlayers > 2048
        || (mips > 1 && samples > 1)
        || (pixel_format == PixelFormat::Depth32FloatStencil8 as u16 && (mips > 1 || nlayers > 1))
    {
        return None;
    }
    let base_cpp = base_cpp_ubwc(pixel_format);
    if base_cpp == 0 {
        return None;
    }
    let (bw, bh) = ubwc_blocksize(pixel_format, base_cpp, samples)?;
    let cpp = base_cpp * samples;
    let cpp_shift = cpp.trailing_zeros();

    let (pitchalign_rel, height_align) = if (is_r8g8_2comp_format(pixel_format) && samples == 1)
        || cpp == 1
    {
        (1u32, 32u32)
    } else if cpp == 2 {
        (2u32, 16u32)
    } else {
        (cpp_shift, 16u32)
    };
    let pitch_align_bytes = 1u64 << (pitchalign_rel + 6);
    let pitch0_64 = align_up_u64(u64::from(width) * u64::from(cpp), pitch_align_bytes);
    if pitch0_64 > 0x3F_FFC0 {
        return None;
    }
    let pitch0 = pitch0_64 as u32;
    let ubwc_w0_tex = if mips > 1 { width.next_power_of_two() } else { width };
    let ubwc_h0_tex = if mips > 1 { height.next_power_of_two() } else { height };
    let ubwc_h_align = if mips > 1 { 64u32 } else { ADRENO740_UBWC_FLAG_HEIGHT_ALIGN };
    let flag_pitch = align_up_u32(ceil_div_u32(ubwc_w0_tex, bw), ADRENO740_UBWC_FLAG_PITCH_ALIGN);
    let flag_height_aligned = align_up_u32(ceil_div_u32(ubwc_h0_tex, bh), ubwc_h_align);
    let mut pixel_layer_size = 0u64;
    let mut flag_layer_size = 0u64;
    let mut h0_aligned = 0u32;
    for lvl in 0..mips {
        let lh = (height >> lvl).max(1);
        let l_pitch = align_up_u32((pitch0 >> lvl).max(1), pitch_align_bytes as u32);
        let mut l_h = align_up_u32(lh, height_align);
        if lvl + 1 == mips {
            l_h = align_up_u32(l_h, 4);
        }
        if lvl == 0 {
            h0_aligned = l_h;
        }
        let l_sz = align_up_u64(
            u64::from(l_h).checked_mul(u64::from(l_pitch))?,
            ADRENO740_UBWC_BASE_ALIGN,
        );
        pixel_layer_size = pixel_layer_size.checked_add(l_sz)?;

        let mp = align_up_u32((flag_pitch >> lvl).max(1), ADRENO740_UBWC_FLAG_PITCH_ALIGN);
        let mh = align_up_u32((flag_height_aligned >> lvl).max(1), ubwc_h_align);
        let m_sz = align_up_u64(
            u64::from(mp).checked_mul(u64::from(mh))?,
            ADRENO740_UBWC_FLAG_PLANE_ALIGN,
        );
        flag_layer_size = flag_layer_size.checked_add(m_sz)?;
    }
    pixel_layer_size = align_up_u64(pixel_layer_size, ADRENO740_UBWC_BASE_ALIGN);

    if pixel_layer_size > u64::from(u32::MAX)
        || flag_layer_size > u64::from(u32::MAX)
        || ((flag_pitch >> 6) & 0xFFFF_FF80) != 0
        || (((flag_layer_size >> 2) >> 4) & 0xFFFE_0000) != 0
    {
        return None;
    }

    let flag_total_bytes = flag_layer_size.checked_mul(u64::from(nlayers))?;
    let pixel_total_bytes = pixel_layer_size.checked_mul(u64::from(nlayers))?;
    let mut total_bo_bytes = flag_total_bytes.checked_add(pixel_total_bytes)?;
    if pixel_format == PixelFormat::Depth32FloatStencil8 as u16 {
        let st_tiled = compute_tiled63_layout(
            width,
            height,
            PixelFormat::Stencil8 as u16,
            samples,
            1,
        )?;
        total_bo_bytes = total_bo_bytes.checked_add(u64::from(st_tiled.layer_size))?;
    }

    // Exact A6XX_RB_*_FLAG_BUFFER_PITCH encoding: (pitch >> 6) | (((flag_layer_size >> 2) >> 7) << 11)
    let flag_pitch_reg_val = (flag_pitch >> 6) | ((((flag_layer_size as u32) >> 2) >> 7) << 11);

    Some(Ubwc4Layout {
        block_width: bw,
        block_height: bh,
        cpp,
        pitchalign_rel,
        pixel_pitch: pitch0,
        pixel_height_aligned: h0_aligned,
        pixel_layer_size: pixel_layer_size as u32,
        pixel_offset: flag_total_bytes,
        flag_pitch,
        flag_height_aligned,
        flag_layer_size: flag_layer_size as u32,
        flag_total_bytes,
        flag_logw: ceil_log2_u32(ceil_div_u32(width, bw)),
        flag_logh: ceil_log2_u32(ceil_div_u32(height, bh)),
        flag_pitch_reg_val,
        total_bo_bytes,
    })
}

/// Validates an allocated UBWC 4.0 surface descriptor (4 KiB base VA, exact macrotile pitch,
/// and sufficient backing BO size).
pub fn validate_ubwc4_surface(
    desc: &NmResourceDescriptor,
    sample_count: u32,
) -> Option<Ubwc4Layout> {
    if desc.gpu_addr.va == 0 || (desc.gpu_addr.va & (ADRENO740_UBWC_BASE_ALIGN - 1)) != 0 {
        return None;
    }
    let ubwc = compute_ubwc4_layout(
        desc.width,
        desc.height,
        desc.pixel_format,
        sample_count,
        1,
        1,
    )?;
    if desc.stride_bytes != ubwc.pixel_pitch || desc.gpu_addr.size_bytes < ubwc.total_bo_bytes {
        return None;
    }
    Some(ubwc)
}

const fn base_cpp_ubwc5(pixel_format: u16) -> u32 {
    // Match Mesa 6faf5977 tu_image.cc:347-366 & freedreno_devices.py (a830 = a7xx_gen3 + a8xx_gen1):
    // - `has_8bpp_ubwc = false` (A8/R8*/Stencil8 never use UBWC)
    // - `ubwc_unorm_snorm_int_compatible = true` & `ubwc_all_formats_compatible = true`
    //   (SNORM formats and packed 16-bit RGB565/RGBA4/RGB5A1 are UBWC 5.0 eligible; Sm8750Gpu
    //    enables `rgb565_predicator=1` and `amsbc=1` in `RB_CMP_NC_MODE_CNTL`).
    // - Compressed formats, RGB9E5_FLOAT, YUV 422, and STENCIL8 never use UBWC.
    let c4 = base_cpp_ubwc(pixel_format);
    if c4 != 0 {
        return c4;
    }
    if pixel_format == PixelFormat::R16Snorm as u16
        || pixel_format == PixelFormat::Rg8Snorm as u16
        || pixel_format == PixelFormat::B5G6R5Unorm as u16
        || pixel_format == PixelFormat::A1Bgr5Unorm as u16
        || pixel_format == PixelFormat::Abgr4Unorm as u16
        || pixel_format == PixelFormat::Bgr5A1Unorm as u16
    {
        2
    } else if pixel_format == PixelFormat::Rg16Snorm as u16
        || pixel_format == PixelFormat::Rgba8Snorm as u16
    {
        4
    } else if pixel_format == PixelFormat::Rgba16Snorm as u16 {
        8
    } else {
        0
    }
}

/// Computes the exact Adreno 830 UBWC 5.0 multi-mip (`TILE_ALL`) layout matching
/// `nm_a830_compute_ubwc5_mip_layout` and Mesa `6faf5977` (`fd6_layout.c`, `fd6_view.cc`).
pub fn compute_ubwc5_mip_layout(
    width: u32,
    height: u32,
    pixel_format: u16,
    sample_count: u32,
    mip_levels: u32,
    layers: u32,
) -> Option<Ubwc5MipLayout> {
    if width == 0 || height == 0 || width > 16384 || height > 16384 {
        return None;
    }
    if width < ADRENO830_UBWC_MIN_WIDTH {
        return None;
    }
    let samples = if sample_count == 0 { 1 } else { sample_count };
    if !matches!(samples, 1 | 2 | 4) {
        return None;
    }
    let mips = if mip_levels == 0 { 1 } else { mip_levels };
    let nlayers = if layers == 0 { 1 } else { layers };
    if mips as usize > ADRENO830_UBWC_MAX_MIP_LEVELS
        || nlayers > 2048
        || (mips > 1 && samples > 1)
        || (pixel_format == PixelFormat::Depth32FloatStencil8 as u16 && (mips > 1 || nlayers > 1))
    {
        return None;
    }
    let base_cpp = base_cpp_ubwc5(pixel_format);
    if base_cpp == 0 {
        return None;
    }
    let (bw, bh) = ubwc_blocksize(pixel_format, base_cpp, samples)?;
    let cpp = base_cpp * samples;
    let cpp_shift = cpp.trailing_zeros();

    let (pitchalign_rel, height_align) = if (is_r8g8_2comp_format(pixel_format) && samples == 1)
        || cpp == 1
    {
        (1u32, 32u32)
    } else if cpp == 2 {
        (2u32, 16u32)
    } else {
        (cpp_shift, 16u32)
    };
    let pitch_align_bytes = 1u64 << (pitchalign_rel + 6);
    let pitch0_64 = align_up_u64(u64::from(width) * u64::from(cpp), pitch_align_bytes);
    // Hardware limits: A8XX_TEX_MEMOBJ_6_TEX_LINE_OFFSET (pitch * 8 fits in 24 bits) and
    // RB/A2D 16-bit shifted pitch (<= 0x3FFFC0 -> pitch * 8 <= 0x1FFFE00, so check <= 0x1FFFC0).
    if pitch0_64 > 0x1F_FFC0 {
        return None;
    }
    let pitch0 = pitch0_64 as u32;
    let ubwc_w0_tex = if mips > 1 { width.next_power_of_two() } else { width };
    let ubwc_h0_tex = if mips > 1 { height.next_power_of_two() } else { height };
    let ubwc_h_align = if mips > 1 {
        ADRENO830_UBWC_FLAG_MIP_H_ALIGN
    } else {
        ADRENO830_UBWC_FLAG_HEIGHT_ALIGN
    };
    let flag_pitch = align_up_u32(ceil_div_u32(ubwc_w0_tex, bw), ADRENO830_UBWC_FLAG_PITCH_ALIGN);
    let flag_height_aligned = align_up_u32(ceil_div_u32(ubwc_h0_tex, bh), ubwc_h_align);

    let mut pixel_level_offset = [0u32; ADRENO830_UBWC_MAX_MIP_LEVELS];
    let mut pixel_level_pitch = [0u32; ADRENO830_UBWC_MAX_MIP_LEVELS];
    let mut pixel_level_size = [0u32; ADRENO830_UBWC_MAX_MIP_LEVELS];
    let mut pixel_level_height_aligned = [0u32; ADRENO830_UBWC_MAX_MIP_LEVELS];
    let mut flag_level_offset = [0u32; ADRENO830_UBWC_MAX_MIP_LEVELS];
    let mut flag_level_pitch = [0u32; ADRENO830_UBWC_MAX_MIP_LEVELS];
    let mut flag_level_size = [0u32; ADRENO830_UBWC_MAX_MIP_LEVELS];

    let mut pixel_layer_size = 0u64;
    let mut flag_layer_size = 0u64;
    let mut h0_aligned = 0u32;
    for lvl in 0..mips {
        let li = lvl as usize;
        let lh = (height >> lvl).max(1);
        let l_pitch = align_up_u32((pitch0 >> lvl).max(1), pitch_align_bytes as u32);
        let mut l_h = align_up_u32(lh, height_align);
        if lvl + 1 == mips {
            l_h = align_up_u32(l_h, 4);
        }
        if lvl == 0 {
            h0_aligned = l_h;
        }
        let l_sz = align_up_u64(
            u64::from(l_h).checked_mul(u64::from(l_pitch))?,
            ADRENO830_UBWC_BASE_ALIGN,
        );
        if pixel_layer_size > u64::from(u32::MAX) || l_sz > u64::from(u32::MAX) {
            return None;
        }
        pixel_level_offset[li] = pixel_layer_size as u32;
        pixel_level_pitch[li] = l_pitch;
        pixel_level_size[li] = l_sz as u32;
        pixel_level_height_aligned[li] = l_h;
        pixel_layer_size = pixel_layer_size.checked_add(l_sz)?;

        let mp = align_up_u32((flag_pitch >> lvl).max(1), ADRENO830_UBWC_FLAG_PITCH_ALIGN);
        let mh = align_up_u32((flag_height_aligned >> lvl).max(1), ubwc_h_align);
        let m_sz = align_up_u64(
            u64::from(mp).checked_mul(u64::from(mh))?,
            ADRENO830_UBWC_FLAG_PLANE_ALIGN,
        );
        if flag_layer_size > u64::from(u32::MAX) || m_sz > u64::from(u32::MAX) {
            return None;
        }
        flag_level_offset[li] = flag_layer_size as u32;
        flag_level_pitch[li] = mp;
        flag_level_size[li] = m_sz as u32;
        flag_layer_size = flag_layer_size.checked_add(m_sz)?;
    }
    pixel_layer_size = align_up_u64(pixel_layer_size, ADRENO830_UBWC_BASE_ALIGN);

    // Hardware bitfield bounds across RB & A8XX TPL1:
    // - RB_DEPTH_FLAG_BUFFER_PITCH.PITCH: 7 bits (flag_pitch >> 6 <= 0x7F)
    // - RB_DEPTH_FLAG_BUFFER_PITCH.ARRAY_PITCH: 17 bits ((flag_layer_size >> 2) >> 7 <= 0x1FFFF)
    // - A8XX_TEX_MEMOBJ_5_FLAG_BUFFER_PITCH & TPL1_A2D_SRC_TEXTURE_FLAG_PITCH: 8 bits
    // - A8XX_TEX_MEMOBJ_8_FLAG_ARRAY_PITCH: 15 bits (flag_layer_size >> 12 <= 0x7FFF)
    if pixel_layer_size > u64::from(u32::MAX)
        || flag_layer_size > u64::from(u32::MAX)
        || ((flag_pitch >> 6) & 0xFFFF_FF80) != 0
        || ((flag_layer_size >> 9) & 0xFFFE_0000) != 0
        || ((flag_layer_size >> 12) & 0xFFFF_8000) != 0
    {
        return None;
    }

    let flag_total_bytes = flag_layer_size.checked_mul(u64::from(nlayers))?;
    let pixel_total_bytes = pixel_layer_size.checked_mul(u64::from(nlayers))?;
    let mut total_bo_bytes = flag_total_bytes.checked_add(pixel_total_bytes)?;
    if pixel_format == PixelFormat::Depth32FloatStencil8 as u16 {
        let st_tiled = compute_tiled63_layout(
            width,
            height,
            PixelFormat::Stencil8 as u16,
            samples,
            1,
        )?;
        total_bo_bytes = total_bo_bytes.checked_add(u64::from(st_tiled.layer_size))?;
    }

    let flag_pitch_reg_val = (flag_pitch >> 6) | ((((flag_layer_size as u32) >> 2) >> 7) << 11);
    let tpl_flag_pitch_reg_val = (flag_pitch >> 6) & 0xFF;

    Some(Ubwc5MipLayout {
        base: Ubwc5Layout {
            config: Ubwc5Config::adreno830(),
            block_width: bw,
            block_height: bh,
            cpp,
            pitchalign_rel,
            pixel_pitch: pitch0,
            pixel_height_aligned: h0_aligned,
            pixel_layer_size: pixel_layer_size as u32,
            pixel_offset: flag_total_bytes,
            flag_pitch,
            flag_height_aligned,
            flag_layer_size: flag_layer_size as u32,
            flag_total_bytes,
            flag_logw: ceil_log2_u32(ceil_div_u32(width, bw)),
            flag_logh: ceil_log2_u32(ceil_div_u32(height, bh)),
            flag_pitch_reg_val,
            tpl_flag_pitch_reg_val,
            total_bo_bytes,
        },
        width0: width,
        height0: height,
        mip_levels: mips,
        layers: nlayers,
        pixel_level_offset,
        pixel_level_pitch,
        pixel_level_size,
        pixel_level_height_aligned,
        flag_level_offset,
        flag_level_pitch,
        flag_level_size,
    })
}

/// Computes the exact Adreno 830 UBWC 5.0 single- or multi-layer surface layout matching
/// `nm_a830_compute_ubwc5_layout` and Mesa `6faf5977` (`fd6_layout.c`, `fd6_view.cc`).
pub fn compute_ubwc5_layout(
    width: u32,
    height: u32,
    pixel_format: u16,
    sample_count: u32,
    mip_levels: u32,
    layers: u32,
) -> Option<Ubwc5Layout> {
    compute_ubwc5_mip_layout(width, height, pixel_format, sample_count, mip_levels, layers)
        .map(|m| m.base)
}

/// Chip-dispatched UBWC layout calculator projecting UBWC 4.0 (A7xx) and UBWC 5.0 (A830/Gen8)
/// into the shared `Ubwc4Layout` geometry structure. Returns `None` for unknown chips or
/// chips whose `UBWC_DIRECT` support gate is disabled.
pub fn compute_ubwc_layout_for_chip(
    chip_id: u32,
    width: u32,
    height: u32,
    pixel_format: u16,
    sample_count: u32,
    mip_levels: u32,
    layers: u32,
) -> Option<Ubwc4Layout> {
    let profile = if chip_id == 0 {
        &native_metal_schema::ADRENO740_PROFILE
    } else {
        native_metal_schema::gpu_profile_for_chip(chip_id)?
    };
    if !profile.supports(native_metal_schema::gpu_support_flags::UBWC_DIRECT) {
        return None;
    }
    if profile.ubwc_version >= ADRENO830_UBWC_VERSION {
        let u5 = compute_ubwc5_layout(width, height, pixel_format, sample_count, mip_levels, layers)?;
        Some(Ubwc4Layout {
            block_width: u5.block_width,
            block_height: u5.block_height,
            cpp: u5.cpp,
            pitchalign_rel: u5.pitchalign_rel,
            pixel_pitch: u5.pixel_pitch,
            pixel_height_aligned: u5.pixel_height_aligned,
            pixel_layer_size: u5.pixel_layer_size,
            pixel_offset: u5.pixel_offset,
            flag_pitch: u5.flag_pitch,
            flag_height_aligned: u5.flag_height_aligned,
            flag_layer_size: u5.flag_layer_size,
            flag_total_bytes: u5.flag_total_bytes,
            flag_logw: u5.flag_logw,
            flag_logh: u5.flag_logh,
            flag_pitch_reg_val: u5.flag_pitch_reg_val,
            total_bo_bytes: u5.total_bo_bytes,
        })
    } else {
        compute_ubwc4_layout(width, height, pixel_format, sample_count, mip_levels, layers)
    }
}

/// Validates an allocated Adreno 830 UBWC 5.0 surface descriptor (4 KiB base VA, exact
/// macrotile pitch, and sufficient backing BO size).
pub fn validate_ubwc5_surface(
    desc: &NmResourceDescriptor,
    sample_count: u32,
) -> Option<Ubwc5Layout> {
    if desc.gpu_addr.va == 0 || (desc.gpu_addr.va & (ADRENO830_UBWC_BASE_ALIGN - 1)) != 0 {
        return None;
    }
    let ubwc = compute_ubwc5_layout(
        desc.width,
        desc.height,
        desc.pixel_format,
        sample_count,
        1,
        1,
    )?;
    if desc.stride_bytes != ubwc.pixel_pitch || desc.gpu_addr.size_bytes < ubwc.total_bo_bytes {
        return None;
    }
    Some(ubwc)
}

/// Chip-dispatched UBWC surface validation (A740/A750 -> UBWC 4.0, A830/Gen8 -> UBWC 5.0).
pub fn validate_ubwc_surface_for_chip(
    chip_id: u32,
    desc: &NmResourceDescriptor,
    sample_count: u32,
) -> Option<Ubwc4Layout> {
    let profile = if chip_id == 0 {
        &native_metal_schema::ADRENO740_PROFILE
    } else {
        native_metal_schema::gpu_profile_for_chip(chip_id)?
    };
    if !profile.supports(native_metal_schema::gpu_support_flags::UBWC_DIRECT) {
        return None;
    }
    if profile.ubwc_version >= ADRENO830_UBWC_VERSION {
        let u5 = validate_ubwc5_surface(desc, sample_count)?;
        Some(Ubwc4Layout {
            block_width: u5.block_width,
            block_height: u5.block_height,
            cpp: u5.cpp,
            pitchalign_rel: u5.pitchalign_rel,
            pixel_pitch: u5.pixel_pitch,
            pixel_height_aligned: u5.pixel_height_aligned,
            pixel_layer_size: u5.pixel_layer_size,
            pixel_offset: u5.pixel_offset,
            flag_pitch: u5.flag_pitch,
            flag_height_aligned: u5.flag_height_aligned,
            flag_layer_size: u5.flag_layer_size,
            flag_total_bytes: u5.flag_total_bytes,
            flag_logw: u5.flag_logw,
            flag_logh: u5.flag_logh,
            flag_pitch_reg_val: u5.flag_pitch_reg_val,
            total_bo_bytes: u5.total_bo_bytes,
        })
    } else {
        validate_ubwc4_surface(desc, sample_count)
    }
}

/// Chip-dispatched explicit per-mip / per-slice UBWC surface validation.
pub fn validate_explicit_ubwc_surface_for_chip(
    chip_id: u32,
    desc: &NmResourceDescriptor,
    sample_count: u32,
    meta: crate::resource::ExplicitUbwcMeta,
) -> Option<(u32, u32, u32, u32)> {
    let profile = if chip_id == 0 {
        &native_metal_schema::ADRENO740_PROFILE
    } else {
        native_metal_schema::gpu_profile_for_chip(chip_id)?
    };
    if !profile.supports(native_metal_schema::gpu_support_flags::UBWC_DIRECT) {
        return None;
    }
    if profile.ubwc_version >= ADRENO830_UBWC_VERSION {
        validate_explicit_ubwc5_surface(desc, sample_count, meta)
    } else {
        validate_explicit_ubwc4_surface(desc, sample_count, meta)
    }
}

/// Validates an explicit per-mip / per-slice Adreno 830 UBWC 5.0 surface attachment (works for
/// any mip width, including `< 16` under `TILE_ALL`). Returns `(pixel_pitch, pixel_height_aligned, cpp, slice_bytes)`.
pub fn validate_explicit_ubwc5_surface(
    desc: &NmResourceDescriptor,
    sample_count: u32,
    meta: crate::resource::ExplicitUbwcMeta,
) -> Option<(u32, u32, u32, u32)> {
    let samples = if sample_count == 0 { 1 } else { sample_count };
    if !matches!(samples, 1 | 2 | 4)
        || desc.width == 0
        || desc.height == 0
        || desc.width > 16384
        || desc.height > 16384
    {
        return None;
    }
    if meta.pixel_va == 0
        || (meta.pixel_va & (ADRENO830_UBWC_BASE_ALIGN - 1)) != 0
        || meta.flag_va == 0
        || (meta.flag_va & (ADRENO830_UBWC_BASE_ALIGN - 1)) != 0
        || meta.pixel_va <= meta.flag_va
        || meta.pixel_va - meta.flag_va > u64::from(u32::MAX)
        || meta.flag_pitch == 0
        || (meta.flag_pitch & (ADRENO830_UBWC_FLAG_PITCH_ALIGN - 1)) != 0
        || ((meta.flag_pitch >> 6) & 0xFFFF_FF80) != 0
        || meta.flag_layer_size == 0
        || (meta.flag_layer_size & 4095) != 0
        || ((meta.flag_layer_size >> 12) & 0xFFFF_8000) != 0
    {
        return None;
    }
    let base_cpp = base_cpp_ubwc5(desc.pixel_format);
    if base_cpp == 0 {
        return None;
    }
    let _ = ubwc_blocksize(desc.pixel_format, base_cpp, samples)?;
    let cpp = base_cpp * samples;
    let cpp_shift = cpp.trailing_zeros();
    let (pitchalign_rel, height_align) = if (is_r8g8_2comp_format(desc.pixel_format) && samples == 1)
        || cpp == 1
    {
        (1u32, 32u32)
    } else if cpp == 2 {
        (2u32, 16u32)
    } else {
        (cpp_shift, 16u32)
    };
    let pitch_align_bytes = 1u64 << (pitchalign_rel + 6);
    let min_pitch = align_up_u64(u64::from(desc.width) * u64::from(cpp), pitch_align_bytes);
    if u64::from(desc.stride_bytes) < min_pitch
        || (u64::from(desc.stride_bytes) % pitch_align_bytes) != 0
        || desc.stride_bytes > 0x1F_FFC0
    {
        return None;
    }
    let h_aligned = align_up_u32(desc.height, height_align);
    let slice_bytes = align_up_u64(
        u64::from(h_aligned).checked_mul(u64::from(desc.stride_bytes))?,
        ADRENO830_UBWC_BASE_ALIGN,
    );
    if slice_bytes > u64::from(u32::MAX) || desc.gpu_addr.size_bytes < slice_bytes {
        return None;
    }
    Some((desc.stride_bytes, h_aligned, cpp, slice_bytes as u32))
}

/// Bit-exact Rust mirror of `NmA740Tiled63Layout` (`cpp/pm4-a740/include/pm4_a740/ubwc_a740.h`)
/// and Mesa `85fda3b36405` `fd6_layout.c:78-92` (`fdl6_tile_alignment`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tiled63Layout {
    pub cpp: u32,
    pub pitchalign_rel: u32,
    pub pitch_align_bytes: u32,
    pub height_align: u32,
    pub pixel_pitch: u32,
    pub pixel_height_aligned: u32,
    pub layer_size: u32,
    pub total_bo_bytes: u64,
}

const fn base_cpp_tiled63(pixel_format: u16) -> u32 {
    if pixel_format == PixelFormat::A8Unorm as u16
        || pixel_format == PixelFormat::R8Unorm as u16
        || pixel_format == PixelFormat::R8UnormSrgb as u16
        || pixel_format == PixelFormat::R8Snorm as u16
        || pixel_format == PixelFormat::R8Uint as u16
        || pixel_format == PixelFormat::R8Sint as u16
        || pixel_format == PixelFormat::Stencil8 as u16
    {
        1
    } else if pixel_format == PixelFormat::R16Unorm as u16
        || pixel_format == PixelFormat::R16Snorm as u16
        || pixel_format == PixelFormat::R16Uint as u16
        || pixel_format == PixelFormat::R16Sint as u16
        || pixel_format == PixelFormat::R16Float as u16
        || pixel_format == PixelFormat::Rg8Unorm as u16
        || pixel_format == PixelFormat::Rg8UnormSrgb as u16
        || pixel_format == PixelFormat::Rg8Snorm as u16
        || pixel_format == PixelFormat::Rg8Uint as u16
        || pixel_format == PixelFormat::Rg8Sint as u16
        || pixel_format == PixelFormat::B5G6R5Unorm as u16
        || pixel_format == PixelFormat::A1Bgr5Unorm as u16
        || pixel_format == PixelFormat::Abgr4Unorm as u16
        || pixel_format == PixelFormat::Bgr5A1Unorm as u16
        || pixel_format == PixelFormat::Depth16Unorm as u16
    {
        2
    } else if pixel_format == PixelFormat::R32Uint as u16
        || pixel_format == PixelFormat::R32Sint as u16
        || pixel_format == PixelFormat::R32Float as u16
        || pixel_format == PixelFormat::Rg16Unorm as u16
        || pixel_format == PixelFormat::Rg16Snorm as u16
        || pixel_format == PixelFormat::Rg16Uint as u16
        || pixel_format == PixelFormat::Rg16Sint as u16
        || pixel_format == PixelFormat::Rg16Float as u16
        || pixel_format == PixelFormat::Rgba8Unorm as u16
        || pixel_format == PixelFormat::Rgba8UnormSrgb as u16
        || pixel_format == PixelFormat::Rgba8Snorm as u16
        || pixel_format == PixelFormat::Rgba8Uint as u16
        || pixel_format == PixelFormat::Rgba8Sint as u16
        || pixel_format == PixelFormat::Bgra8Unorm as u16
        || pixel_format == PixelFormat::Bgra8UnormSrgb as u16
        || pixel_format == PixelFormat::Rgb10A2Unorm as u16
        || pixel_format == PixelFormat::Rgb10A2Uint as u16
        || pixel_format == PixelFormat::Bgr10A2Unorm as u16
        || pixel_format == PixelFormat::Rg11B10Float as u16
        || pixel_format == PixelFormat::Rgb9E5Float as u16
        || pixel_format == PixelFormat::Depth32Float as u16
        || pixel_format == PixelFormat::Depth32FloatStencil8 as u16
    {
        4
    } else if pixel_format == PixelFormat::Rg32Uint as u16
        || pixel_format == PixelFormat::Rg32Sint as u16
        || pixel_format == PixelFormat::Rg32Float as u16
        || pixel_format == PixelFormat::Rgba16Unorm as u16
        || pixel_format == PixelFormat::Rgba16Snorm as u16
        || pixel_format == PixelFormat::Rgba16Uint as u16
        || pixel_format == PixelFormat::Rgba16Sint as u16
        || pixel_format == PixelFormat::Rgba16Float as u16
        || pixel_format == PixelFormat::Bc1Rgba as u16
        || pixel_format == PixelFormat::Bc1RgbaSrgb as u16
        || pixel_format == PixelFormat::Bc4RUnorm as u16
        || pixel_format == PixelFormat::Bc4RSnorm as u16
        || pixel_format == PixelFormat::EacR11Unorm as u16
        || pixel_format == PixelFormat::EacR11Snorm as u16
        || pixel_format == PixelFormat::Etc2Rgb8 as u16
        || pixel_format == PixelFormat::Etc2Rgb8Srgb as u16
        || pixel_format == PixelFormat::Etc2Rgb8A1 as u16
        || pixel_format == PixelFormat::Etc2Rgb8A1Srgb as u16
    {
        8
    } else if pixel_format == PixelFormat::Rgba32Uint as u16
        || pixel_format == PixelFormat::Rgba32Sint as u16
        || pixel_format == PixelFormat::Rgba32Float as u16
        || pixel_format == PixelFormat::Bc2Rgba as u16
        || pixel_format == PixelFormat::Bc2RgbaSrgb as u16
        || pixel_format == PixelFormat::Bc3Rgba as u16
        || pixel_format == PixelFormat::Bc3RgbaSrgb as u16
        || pixel_format == PixelFormat::Bc5RgUnorm as u16
        || pixel_format == PixelFormat::Bc5RgSnorm as u16
        || pixel_format == PixelFormat::Bc6hRgbFloat as u16
        || pixel_format == PixelFormat::Bc6hRgbUfloat as u16
        || pixel_format == PixelFormat::Bc7RgbaUnorm as u16
        || pixel_format == PixelFormat::Bc7RgbaUnormSrgb as u16
        || pixel_format == PixelFormat::EacRg11Unorm as u16
        || pixel_format == PixelFormat::EacRg11Snorm as u16
        || pixel_format == PixelFormat::EacRgba8 as u16
        || pixel_format == PixelFormat::EacRgba8Srgb as u16
        || (pixel_format >= PixelFormat::Astc4x4Srgb as u16
            && pixel_format <= PixelFormat::Astc12x12Hdr as u16
            && format_block_info(pixel_format).2 == 16)
    {
        16
    } else {
        0
    }
}

/// Computes the exact Adreno 740 non-UBWC macrotiled (`TILE6_3`) layout matching
/// `nm_a740_compute_tiled63_layout` and Mesa `fd6_layout.c:78-92`.
/// For 4x4 block-compressed formats (`BC1..BC7`), `pixel_height_aligned` is expressed in
/// block rows (`align(ceil(height / 4), height_align)`) and `samples` must be `1`.
pub fn compute_tiled63_layout(
    width: u32,
    height: u32,
    pixel_format: u16,
    sample_count: u32,
    layers: u32,
) -> Option<Tiled63Layout> {
    if width == 0 || height == 0 || width > 16384 || height > 16384 {
        return None;
    }
    let samples = if sample_count == 0 { 1 } else { sample_count };
    if !matches!(samples, 1 | 2 | 4) {
        return None;
    }
    let (bw, bh, bpb) = format_block_info(pixel_format);
    if bpb == 0 {
        return None;
    }
    if (bw > 1 || bh > 1) && samples != 1 {
        return None;
    }
    let nlayers = if layers == 0 { 1 } else { layers };
    if nlayers > 2048 {
        return None;
    }
    let base_cpp = base_cpp_tiled63(pixel_format);
    if base_cpp == 0 {
        return None;
    }
    let cpp = base_cpp * samples;
    let cpp_shift = cpp.trailing_zeros();
    let (pitchalign_rel, height_align) =
        if (is_r8g8_2comp_format(pixel_format) && samples == 1) || cpp == 1 {
            (1u32, 32u32)
        } else if cpp == 2 {
            (2u32, 16u32)
        } else {
            (cpp_shift, 16u32)
        };
    let pitch_align_bytes = 1u32 << (pitchalign_rel + 6);
    let blocks_x = ceil_div_u32(width, bw);
    let blocks_y = ceil_div_u32(height, bh);
    let pitch_64 = align_up_u64(
        u64::from(blocks_x) * u64::from(cpp),
        u64::from(pitch_align_bytes),
    );
    if pitch_64 > 0x3F_FFC0 {
        return None;
    }
    let pixel_pitch = pitch_64 as u32;
    let pixel_height_aligned = align_up_u32(align_up_u32(blocks_y, height_align), 4);
    let mut layer_size = align_up_u64(
        u64::from(pixel_height_aligned) * u64::from(pixel_pitch),
        ADRENO740_UBWC_BASE_ALIGN,
    );
    if pixel_format == PixelFormat::Depth32FloatStencil8 as u16 {
        let st_layout = compute_tiled63_layout(width, height, PixelFormat::Stencil8 as u16, samples, 1)?;
        layer_size = layer_size.checked_add(u64::from(st_layout.layer_size))?;
    }
    if layer_size > u64::from(u32::MAX) {
        return None;
    }
    let total_bo_bytes = layer_size.checked_mul(u64::from(nlayers))?;
    Some(Tiled63Layout {
        cpp,
        pitchalign_rel,
        pitch_align_bytes,
        height_align,
        pixel_pitch,
        pixel_height_aligned,
        layer_size: layer_size as u32,
        total_bo_bytes,
    })
}

/// Validates an allocated `TILE6_3` surface descriptor (4 KiB base VA, macrotile-aligned pitch,
/// and sufficient backing BO size).
pub fn validate_tiled63_surface(
    desc: &NmResourceDescriptor,
    sample_count: u32,
) -> Option<Tiled63Layout> {
    if desc.gpu_addr.va == 0 || (desc.gpu_addr.va & (ADRENO740_UBWC_BASE_ALIGN - 1)) != 0 {
        return None;
    }
    let mut tiled = compute_tiled63_layout(
        desc.width,
        desc.height,
        desc.pixel_format,
        sample_count,
        1,
    )?;
    if desc.stride_bytes < tiled.pixel_pitch || (desc.stride_bytes % tiled.pitch_align_bytes) != 0 {
        return None;
    }
    let mut eff_layer = align_up_u64(
        u64::from(tiled.pixel_height_aligned) * u64::from(desc.stride_bytes),
        ADRENO740_UBWC_BASE_ALIGN,
    );
    if desc.pixel_format == PixelFormat::Depth32FloatStencil8 as u16 {
        let st_layout = compute_tiled63_layout(
            desc.width,
            desc.height,
            PixelFormat::Stencil8 as u16,
            sample_count,
            1,
        )?;
        eff_layer = eff_layer.checked_add(u64::from(st_layout.layer_size))?;
    }
    if eff_layer > u64::from(u32::MAX) || desc.gpu_addr.size_bytes < eff_layer {
        return None;
    }
    tiled.pixel_pitch = desc.stride_bytes;
    tiled.layer_size = eff_layer as u32;
    tiled.total_bo_bytes = eff_layer;
    Some(tiled)
}

pub const ADRENO740_MAX_MIP_LEVELS: usize = 15;

/// Exact Adreno 740 linear mipmap + array-layer layout matching `nm_a740_compute_linear_mip_layout`
/// (`cpp/pm4-a740/src/descriptors_a740.cpp`) and pinned Mesa `85fda3b36405` (`fd6_layout.c` / `fdl_pitch`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LinearMipLayout {
    pub width0: u32,
    pub height0: u32,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub cpp: u32,
    pub pitchalign_shift: u32,
    pub level_offset: [u32; ADRENO740_MAX_MIP_LEVELS],
    pub level_pitch: [u32; ADRENO740_MAX_MIP_LEVELS],
    pub level_size: [u32; ADRENO740_MAX_MIP_LEVELS],
    pub layer_size_bytes: u32,
    pub total_bo_bytes: u64,
}

/// Computes the exact Adreno 740 linear mipmap chain layout:
/// - `pitch0 = align_up(ceil(width0 / block_w) * bytes_per_block, 64)`
/// - `level_pitch[L] = align_up(max(pitch0 >> L, 1), 64)` (matches hardware `fdl_pitch`)
/// - `nblocksy[L] = ceil(max(height0 >> L, 1) / block_h)`, last level aligned up to 4 block rows
/// - `layer_size_bytes` aligned up to 4096 bytes for `TEX_MEMOBJ_3_ARRAY_PITCH`.
pub fn compute_linear_mip_layout_with_pitch0(
    width0: u32,
    height0: u32,
    pixel_format: u16,
    mip_levels: u32,
    array_layers: u32,
    pitch0_override: u32,
) -> Option<LinearMipLayout> {
    if width0 == 0 || height0 == 0 || width0 > 16384 || height0 > 16384 {
        return None;
    }
    let mips = mip_levels.max(1);
    let layers = array_layers.max(1);
    if mips as usize > ADRENO740_MAX_MIP_LEVELS || layers > 2048 {
        return None;
    }
    let (bw, bh, cpp) = format_block_info(pixel_format);
    if cpp == 0 {
        return None;
    }
    let blocks_x0 = ceil_div_u32(width0, bw);
    let min_pitch0_64 = align_up_u64(u64::from(blocks_x0) * u64::from(cpp), 64);
    if min_pitch0_64 > 0x3F_FFC0 {
        return None;
    }
    let pitch0 = if pitch0_override != 0 {
        if (pitch0_override & 63) != 0
            || u64::from(pitch0_override) < min_pitch0_64
            || u64::from(pitch0_override) > 0x3F_FFC0
        {
            return None;
        }
        pitch0_override
    } else {
        min_pitch0_64 as u32
    };
    let mut level_offset = [0u32; ADRENO740_MAX_MIP_LEVELS];
    let mut level_pitch = [0u32; ADRENO740_MAX_MIP_LEVELS];
    let mut level_size = [0u32; ADRENO740_MAX_MIP_LEVELS];
    let mut off = 0u64;

    for lvl in 0..mips {
        let li = lvl as usize;
        let lh_raw = (height0 >> lvl).max(1);
        let rows_raw = ceil_div_u32(lh_raw, bh);
        let lh = if lvl + 1 == mips {
            align_up_u32(rows_raw, 4)
        } else {
            rows_raw
        };
        let lp = align_up_u32((pitch0 >> lvl).max(1), 64);
        let lsz = u64::from(lp).checked_mul(u64::from(lh))?;
        if off > u64::from(u32::MAX) || lsz > u64::from(u32::MAX) {
            return None;
        }
        level_offset[li] = off as u32;
        level_pitch[li] = lp;
        level_size[li] = lsz as u32;
        off = off.checked_add(lsz)?;
    }

    let layer_size_64 = align_up_u64(off.max(4096), 4096);
    if layer_size_64 > u64::from(u32::MAX) {
        return None;
    }
    let layer_size_bytes = layer_size_64 as u32;
    let total_bo_bytes = layer_size_64.checked_mul(u64::from(layers))?;
    Some(LinearMipLayout {
        width0,
        height0,
        mip_levels: mips,
        array_layers: layers,
        cpp,
        pitchalign_shift: 6,
        level_offset,
        level_pitch,
        level_size,
        layer_size_bytes,
        total_bo_bytes,
    })
}

pub fn compute_linear_mip_layout(
    width0: u32,
    height0: u32,
    pixel_format: u16,
    mip_levels: u32,
    array_layers: u32,
) -> Option<LinearMipLayout> {
    compute_linear_mip_layout_with_pitch0(width0, height0, pixel_format, mip_levels, array_layers, 0)
}

/// Exact Adreno 740/750 TILE6_3 (TILE_ALL) mipmap + array-layer layout matching
/// `nm_a740_compute_tiled63_mip_layout_ex` and Mesa `fd6_layout.c` / `fdl_pitch`.
pub fn compute_tiled63_mip_layout_with_pitch0(
    width0: u32,
    height0: u32,
    pixel_format: u16,
    mip_levels: u32,
    array_layers: u32,
    pitch0_override: u32,
) -> Option<LinearMipLayout> {
    if width0 == 0 || height0 == 0 || width0 > 16384 || height0 > 16384 {
        return None;
    }
    let mips = mip_levels.max(1);
    let layers = array_layers.max(1);
    if mips as usize > ADRENO740_MAX_MIP_LEVELS || layers > 2048 {
        return None;
    }
    if pixel_format == PixelFormat::Depth32FloatStencil8 as u16
        || pixel_format == PixelFormat::YCbCr420v as u16
        || pixel_format == PixelFormat::YCbCr420f as u16
        || pixel_format == PixelFormat::YCbCrP010 as u16
    {
        return None;
    }
    let base_t = compute_tiled63_layout(width0, height0, pixel_format, 1, 1)?;
    let (_bw, bh, _cpp) = format_block_info(pixel_format);
    let pitch_align = base_t.pitch_align_bytes;
    let height_align = base_t.height_align;
    let pitch0 = if pitch0_override != 0 {
        if (pitch0_override % pitch_align) != 0
            || pitch0_override < base_t.pixel_pitch
            || pitch0_override > 0x3F_FFC0
        {
            return None;
        }
        pitch0_override
    } else {
        base_t.pixel_pitch
    };
    let mut level_offset = [0u32; ADRENO740_MAX_MIP_LEVELS];
    let mut level_pitch = [0u32; ADRENO740_MAX_MIP_LEVELS];
    let mut level_size = [0u32; ADRENO740_MAX_MIP_LEVELS];
    let mut off = 0u64;

    for lvl in 0..mips {
        let li = lvl as usize;
        let lh_raw = (height0 >> lvl).max(1);
        let rows_raw = ceil_div_u32(lh_raw, bh);
        let lh = align_up_u32(rows_raw, height_align);
        let lp = align_up_u32((pitch0 >> lvl).max(1), pitch_align);
        let lsz = u64::from(lp).checked_mul(u64::from(lh))?;
        if off > u64::from(u32::MAX) || lsz > u64::from(u32::MAX) {
            return None;
        }
        level_offset[li] = off as u32;
        level_pitch[li] = lp;
        level_size[li] = lsz as u32;
        off = off.checked_add(lsz)?;
    }

    let layer_size_64 = align_up_u64(off.max(4096), 4096);
    if layer_size_64 > u64::from(u32::MAX) {
        return None;
    }
    let layer_size_bytes = layer_size_64 as u32;
    let total_bo_bytes = layer_size_64.checked_mul(u64::from(layers))?;
    Some(LinearMipLayout {
        width0,
        height0,
        mip_levels: mips,
        array_layers: layers,
        cpp: base_t.cpp,
        pitchalign_shift: base_t.pitchalign_rel + 6,
        level_offset,
        level_pitch,
        level_size,
        layer_size_bytes,
        total_bo_bytes,
    })
}

pub fn compute_tiled63_mip_layout(
    width0: u32,
    height0: u32,
    pixel_format: u16,
    mip_levels: u32,
    array_layers: u32,
) -> Option<LinearMipLayout> {
    compute_tiled63_mip_layout_with_pitch0(
        width0,
        height0,
        pixel_format,
        mip_levels,
        array_layers,
        0,
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RenderModeDecision {
    Gmem {
        bin_width: u32,
        bin_height: u32,
        gmem_bytes_per_bin: u32,
    },
    Sysmem {
        reason: &'static str,
    },
}

/// Detailed GMEM tile & per-allocation layout computed by the profile-driven planner
/// (matching `nm_a740_plan_gmem_tiles_mrt_for_chip_ex` and `nm_a830_plan_gmem_tiles_mrt_ex`
/// bit-for-bit).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GmemTilePlan {
    pub bin_width: u32,
    pub bin_height: u32,
    pub tile_count_x: u32,
    pub tile_count_y: u32,
    pub total_tiles: u32,
    pub gmem_bytes_used: u32,
    pub gmem_bytes_per_bin: u32,
    pub alloc_offsets: Vec<u32>,
}

#[inline]
const fn align_up_u32(v: u32, a: u32) -> u32 {
    (v + a - 1) / a * a
}

/// Depth plane cpp for A740 GMEM (`Depth32FloatStencil8` depth plane is 4B; stencil plane is separate).
pub const fn bytes_per_pixel_gmem(pixel_format: u16) -> u32 {
    if pixel_format == PixelFormat::Depth32FloatStencil8 as u16 {
        4
    } else {
        bytes_per_pixel(pixel_format)
    }
}

/// Exact mirror of `nm_a740_gmem_blit_can_resolve` and Mesa `tu_clear_blit.cc:5690-5722`:
/// `BLIT_EVENT_STORE` hardware MSAA resolve averages <=10-bit unsigned normalized color formats.
/// Formats like `Rgba16Float` or `Rg8Unorm` route to A2D MSAA resolve (`SAMPLES_AVERAGE`).
pub const fn blit_can_resolve(pixel_format: u16) -> bool {
    pixel_format == PixelFormat::A8Unorm as u16
        || pixel_format == PixelFormat::R8Unorm as u16
        || pixel_format == PixelFormat::Rgba8Unorm as u16
        || pixel_format == PixelFormat::Rgba8UnormSrgb as u16
        || pixel_format == PixelFormat::Bgra8Unorm as u16
        || pixel_format == PixelFormat::Bgra8UnormSrgb as u16
        || pixel_format == PixelFormat::Rgb10A2Unorm as u16
        || pixel_format == PixelFormat::Bgr10A2Unorm as u16
}

/// Exact mirror of `cpp/pm4-a740/src/gmem_a740.cpp::attachment_safe_for_fast_gmem_resolve`
/// and Mesa `tu_clear_blit.cc:5765` (`tu_attachment_unpadded`):
/// `CCU_RESOLVE` moves whole `16x4` blocks, so attachments performing LOAD/STORE must either
/// have `16x4`-aligned render dimensions or backing stride & size padded up to `16x4`.
pub fn attachment_safe_for_fast_gmem_resolve_msaa(
    desc: &NmResourceDescriptor,
    render_w: u32,
    render_h: u32,
    samples: u32,
    needs_mem_io: bool,
) -> bool {
    if desc.width < render_w || desc.height < render_h {
        return false;
    }
    let cpp = bytes_per_pixel_gmem(desc.pixel_format);
    if cpp == 0 {
        return false;
    }
    let eff_samples = samples.max(1);
    // Stage B Run #8 + Item 4: Support standalone Stencil8 (253, TILE6_3) and combined
    // Depth32FloatStencil8 (260, TILE6_3 or dual-plane UBWC4 D32F + TILE6_3 S8) in GMEM.
    if desc.pixel_format == PixelFormat::Stencil8 as u16
        || desc.pixel_format == PixelFormat::Depth32FloatStencil8 as u16
    {
        let is_s8_only = desc.pixel_format == PixelFormat::Stencil8 as u16;
        if is_s8_only && desc.layout == ImageLayout::Ubwc4 as u16 {
            return false;
        }
        if !needs_mem_io {
            return (desc.gpu_addr.va & 63) == 0 && (desc.stride_bytes & 63) == 0;
        }
        let aligned_w = align_up_u32(render_w, ADRENO740_GMEM_ALIGN_W);
        let aligned_h = align_up_u32(render_h, ADRENO740_GMEM_ALIGN_H);
        if !is_s8_only && desc.layout == ImageLayout::Ubwc4 as u16 {
            if (desc.visibility.capability_flags & visibility_flags::UBWC_APPROVED_BY_BACKEND) == 0
                || (desc.visibility.capability_flags & visibility_flags::EXTERNAL_SHARED) != 0
            {
                return false;
            }
            let Some(ubwc) = validate_ubwc4_surface(desc, eff_samples) else {
                return false;
            };
            if u64::from(ubwc.pixel_pitch)
                < u64::from(aligned_w).saturating_mul(u64::from(ubwc.cpp))
                || ubwc.pixel_height_aligned < aligned_h
            {
                return false;
            }
            let Some(st_tiled) = compute_tiled63_layout(
                desc.width,
                desc.height,
                PixelFormat::Stencil8 as u16,
                eff_samples,
                1,
            ) else {
                return false;
            };
            return u64::from(st_tiled.pixel_pitch)
                >= u64::from(aligned_w).saturating_mul(u64::from(st_tiled.cpp))
                && st_tiled.pixel_height_aligned >= aligned_h;
        }
        if desc.layout != ImageLayout::Tiled6_3 as u16 {
            return false;
        }
        let Some(tiled) = validate_tiled63_surface(desc, eff_samples) else {
            return false;
        };
        if u64::from(tiled.pixel_pitch) < u64::from(aligned_w).saturating_mul(u64::from(tiled.cpp))
            || tiled.pixel_height_aligned < aligned_h
        {
            return false;
        }
        if !is_s8_only {
            let Some(st_tiled) = compute_tiled63_layout(
                desc.width,
                desc.height,
                PixelFormat::Stencil8 as u16,
                eff_samples,
                1,
            ) else {
                return false;
            };
            if u64::from(st_tiled.pixel_pitch)
                < u64::from(aligned_w).saturating_mul(u64::from(st_tiled.cpp))
                || st_tiled.pixel_height_aligned < aligned_h
            {
                return false;
            }
        }
        return true;
    }
    let is_depth = desc.pixel_format == PixelFormat::Depth16Unorm as u16
        || desc.pixel_format == PixelFormat::Depth32Float as u16
        || desc.pixel_format == PixelFormat::Stencil8 as u16
        || desc.pixel_format == PixelFormat::Depth32FloatStencil8 as u16;
    // Contract 7 (#228.2): Linear Depth/Stencil (TILE6_LINEAR) is unsupported by A740 HW.
    if is_depth && needs_mem_io && desc.layout == ImageLayout::Linear as u16 {
        return false;
    }
    // Phase 3 Layer 3: GMEM + UBWC 4.0 combined!
    // Require explicit backend approval, 4 KiB VA, exact macrotile pitch,
    // and backing size >= flag_plane + macrotile_pixels.
    if desc.layout == ImageLayout::Ubwc4 as u16 {
        if (desc.visibility.capability_flags & visibility_flags::UBWC_APPROVED_BY_BACKEND) == 0
            || !ubwc_external_scanout_ok(desc)
        {
            return false;
        }
        if !needs_mem_io && desc.gpu_addr.va == 0 {
            return (desc.stride_bytes & 63) == 0;
        }
        let Some(ubwc) = validate_ubwc4_surface(desc, eff_samples) else {
            return false;
        };
        let aligned_w = align_up_u32(render_w, ADRENO740_GMEM_ALIGN_W);
        let aligned_h = align_up_u32(render_h, ADRENO740_GMEM_ALIGN_H);
        return u64::from(ubwc.pixel_pitch) >= u64::from(aligned_w).saturating_mul(u64::from(ubwc.cpp))
            && ubwc.pixel_height_aligned >= aligned_h;
    }
    if desc.layout == ImageLayout::Tiled6_3 as u16 {
        if !needs_mem_io && desc.gpu_addr.va == 0 {
            return (desc.stride_bytes & 63) == 0;
        }
        let Some(tiled) = validate_tiled63_surface(desc, eff_samples) else {
            return false;
        };
        let aligned_w = align_up_u32(render_w, ADRENO740_GMEM_ALIGN_W);
        let aligned_h = align_up_u32(render_h, ADRENO740_GMEM_ALIGN_H);
        return u64::from(tiled.pixel_pitch)
            >= u64::from(aligned_w).saturating_mul(u64::from(tiled.cpp))
            && tiled.pixel_height_aligned >= aligned_h;
    }
    if !needs_mem_io {
        // Transient attachment (DONT_CARE/CLEAR load + DONT_CARE/MULTISAMPLE_RESOLVE) never touches DDR.
        return (desc.gpu_addr.va & 63) == 0 && (desc.stride_bytes & 63) == 0;
    }
    if desc.gpu_addr.va == 0 || (desc.gpu_addr.va & 63) != 0 {
        return false;
    }
    if desc.stride_bytes == 0 || (desc.stride_bytes & 63) != 0 {
        return false;
    }
    let eff_cpp = u64::from(cpp).saturating_mul(u64::from(eff_samples));
    let aligned_w = align_up_u32(render_w, ADRENO740_GMEM_ALIGN_W);
    let aligned_h = align_up_u32(render_h, ADRENO740_GMEM_ALIGN_H);
    if render_w % ADRENO740_GMEM_ALIGN_W == 0 && render_h % ADRENO740_GMEM_ALIGN_H == 0 {
        let min_row = u64::from(render_w).saturating_mul(eff_cpp);
        let min_bytes = u64::from(desc.stride_bytes).saturating_mul(u64::from(render_h));
        u64::from(desc.stride_bytes) >= min_row && desc.gpu_addr.size_bytes >= min_bytes
    } else {
        let padded_row = u64::from(aligned_w).saturating_mul(eff_cpp);
        let padded_bytes = u64::from(desc.stride_bytes).saturating_mul(u64::from(aligned_h));
        u64::from(desc.stride_bytes) >= padded_row && desc.gpu_addr.size_bytes >= padded_bytes
    }
}

pub fn attachment_safe_for_fast_gmem_resolve(
    desc: &NmResourceDescriptor,
    render_w: u32,
    render_h: u32,
    needs_mem_io: bool,
) -> bool {
    attachment_safe_for_fast_gmem_resolve_msaa(desc, render_w, render_h, 1, needs_mem_io)
}

/// One attachment of a pass for the GMEM decision, with its load/store and colour/depth role.
/// Validates an explicit per-mip / per-slice UBWC 4.0 surface attachment (works for any mip width,
/// including `< 16` under `TILE_ALL`). Returns `(pixel_pitch, pixel_height_aligned, cpp, slice_bytes)`.
pub fn validate_explicit_ubwc4_surface(
    desc: &NmResourceDescriptor,
    sample_count: u32,
    meta: crate::resource::ExplicitUbwcMeta,
) -> Option<(u32, u32, u32, u32)> {
    let samples = if sample_count == 0 { 1 } else { sample_count };
    if !matches!(samples, 1 | 2 | 4)
        || desc.width == 0
        || desc.height == 0
        || desc.width > 16384
        || desc.height > 16384
    {
        return None;
    }
    if meta.pixel_va == 0
        || (meta.pixel_va & (ADRENO740_UBWC_BASE_ALIGN - 1)) != 0
        || meta.flag_va == 0
        || (meta.flag_va & (ADRENO740_UBWC_BASE_ALIGN - 1)) != 0
        || meta.pixel_va <= meta.flag_va
        || meta.pixel_va - meta.flag_va > u64::from(u32::MAX)
        || meta.flag_pitch == 0
        || (meta.flag_pitch & (ADRENO740_UBWC_FLAG_PITCH_ALIGN - 1)) != 0
        || ((meta.flag_pitch >> 6) & 0xFFFF_FF80) != 0
        || meta.flag_layer_size == 0
        || (meta.flag_layer_size & 4095) != 0
        || ((meta.flag_layer_size >> 12) & 0xFFFF_0000) != 0
    {
        return None;
    }
    let base_cpp = base_cpp_ubwc(desc.pixel_format);
    if base_cpp == 0 {
        return None;
    }
    let _ = ubwc_blocksize(desc.pixel_format, base_cpp, samples)?;
    let cpp = base_cpp * samples;
    let cpp_shift = cpp.trailing_zeros();
    let (pitchalign_rel, height_align) = if (is_r8g8_2comp_format(desc.pixel_format) && samples == 1)
        || cpp == 1
    {
        (1u32, 32u32)
    } else if cpp == 2 {
        (2u32, 16u32)
    } else {
        (cpp_shift, 16u32)
    };
    let pitch_align_bytes = 1u64 << (pitchalign_rel + 6);
    let min_pitch = align_up_u64(u64::from(desc.width) * u64::from(cpp), pitch_align_bytes);
    if u64::from(desc.stride_bytes) < min_pitch
        || (u64::from(desc.stride_bytes) % pitch_align_bytes) != 0
        || desc.stride_bytes > 0x3F_FFC0
    {
        return None;
    }
    let h_aligned = align_up_u32(desc.height, height_align);
    let slice_bytes = align_up_u64(
        u64::from(h_aligned).checked_mul(u64::from(desc.stride_bytes))?,
        ADRENO740_UBWC_BASE_ALIGN,
    );
    if slice_bytes > u64::from(u32::MAX) || desc.gpu_addr.size_bytes < slice_bytes {
        return None;
    }
    Some((desc.stride_bytes, h_aligned, cpp, slice_bytes as u32))
}

#[derive(Debug, Clone, Copy)]
pub struct GmemAttachmentCheck<'a> {
    pub desc: &'a NmResourceDescriptor,
    pub needs_load: bool,
    pub needs_store: bool,
    pub is_color: bool,
    pub skip_stencil_plane: bool,
    pub stencil_plane_only: bool,
    pub explicit_ubwc: Option<crate::resource::ExplicitUbwcMeta>,
}

/// A 1x linear colour attachment that is not loaded is stored from GMEM with an exact-rect
/// `store_cp_blit` (`nm_a740_gmem_color_store_uses_cp_blit`), so it only needs memory for the
/// render rect, not for the 16x4-aligned store rect, nor the backend's GMEM approval (which
/// covers that padding). `BLIT_EVENT_LOAD` reads whole 16x4 blocks, so a load still needs both.
fn exact_rect_color_store_ok(check: &GmemAttachmentCheck<'_>, samples: u32, render_w: u32, render_h: u32) -> bool {
    let desc = check.desc;
    if !check.is_color || check.needs_load || samples != 1 || desc.layout != ImageLayout::Linear as u16 {
        return false;
    }
    let cpp = bytes_per_pixel_gmem(desc.pixel_format);
    let row_bytes = u64::from(render_w).saturating_mul(u64::from(cpp));
    let min_bytes = u64::from(render_h.saturating_sub(1))
        .saturating_mul(u64::from(desc.stride_bytes))
        .saturating_add(row_bytes);
    cpp > 0
        && desc.width >= render_w
        && desc.height >= render_h
        && desc.gpu_addr.va != 0
        && (desc.gpu_addr.va & 63) == 0
        && desc.stride_bytes != 0
        && (desc.stride_bytes & 63) == 0
        && u64::from(desc.stride_bytes) >= row_bytes
        && desc.gpu_addr.size_bytes >= min_bytes
}

/// Full Phase 3 Layer 2/5/7 GMEM vs SYSMEM decision supporting Multi-MRT `1..=8` and per-MRT
/// optional 1x MSAA resolve targets (`BLIT_EVENT_STORE` or Mesa `store_cp_blit`), matching
/// `nm_a740_plan_gmem_tiles_mrt` bit-for-bit.
pub fn decide_render_mode_for_pass_mrt(
    attachments: &[(&NmResourceDescriptor, bool)],
    resolves: &[&NmResourceDescriptor],
    render_w: u32,
    render_h: u32,
    sample_count: u32,
    allow_gmem_flag: bool,
    has_self_feedback: bool,
) -> RenderModeDecision {
    decide_render_mode_for_pass_mrt_for_chip(
        ADRENO740_CHIP_ID,
        attachments,
        resolves,
        render_w,
        render_h,
        sample_count,
        allow_gmem_flag,
        has_self_feedback,
    )
}

pub fn decide_render_mode_for_pass_mrt_for_chip(
    chip_id: u32,
    attachments: &[(&NmResourceDescriptor, bool)],
    resolves: &[&NmResourceDescriptor],
    render_w: u32,
    render_h: u32,
    sample_count: u32,
    allow_gmem_flag: bool,
    has_self_feedback: bool,
) -> RenderModeDecision {
    // Without load/store roles every attachment needs the 16x4 store padding, as before.
    let checks: Vec<GmemAttachmentCheck<'_>> = attachments
        .iter()
        .map(|&(desc, needs_mem_io)| GmemAttachmentCheck {
            desc,
            needs_load: needs_mem_io,
            needs_store: needs_mem_io,
            is_color: false,
            skip_stencil_plane: false,
            stencil_plane_only: false,
            explicit_ubwc: None,
        })
        .collect();
    decide_render_mode_for_pass_mrt_checked_for_chip(
        chip_id,
        &checks,
        resolves,
        render_w,
        render_h,
        sample_count,
        allow_gmem_flag,
        has_self_feedback,
    )
}

/// [`decide_render_mode_for_pass_mrt`] with per-attachment load/store and colour/depth roles,
/// so 1x linear colour attachments that are not loaded can stay in GMEM without 16x4 padding
/// (exact-rect `store_cp_blit` store), matching `nm_a740_plan_gmem_tiles_mrt`.
pub fn decide_render_mode_for_pass_mrt_checked(
    attachments: &[GmemAttachmentCheck<'_>],
    resolves: &[&NmResourceDescriptor],
    render_w: u32,
    render_h: u32,
    sample_count: u32,
    allow_gmem_flag: bool,
    has_self_feedback: bool,
) -> RenderModeDecision {
    decide_render_mode_for_pass_mrt_checked_for_chip(
        ADRENO740_CHIP_ID,
        attachments,
        resolves,
        render_w,
        render_h,
        sample_count,
        allow_gmem_flag,
        has_self_feedback,
    )
}

/// Pure profile-driven GMEM tile layout planner shared by A740, A750, and A830 (12 MiB GMEM).
/// Enforces `profile.supports_ubwc_direct()` so chips without UBWC enabled (e.g. A830 in Phase 4A)
/// cleanly decline UBWC surfaces while planning Linear + `TILE6_3` passes.
/// When `enforce_support_gate` is `true`, returns `Err("gmem_plan_not_implemented_for_chip")`
/// if `!profile.supports_gmem_plan()`.
#[allow(clippy::too_many_arguments)]
pub fn plan_gmem_tiles_for_profile(
    profile: &native_metal_schema::NmGpuProfile,
    attachments: &[GmemAttachmentCheck<'_>],
    resolves: &[&NmResourceDescriptor],
    render_w: u32,
    render_h: u32,
    sample_count: u32,
    allow_gmem_flag: bool,
    has_self_feedback: bool,
    enforce_support_gate: bool,
) -> Result<GmemTilePlan, &'static str> {
    if !allow_gmem_flag {
        return Err("gmem_disabled_by_batch_flag");
    }
    if enforce_support_gate && !profile.supports_gmem_plan() {
        return Err("gmem_plan_not_implemented_for_chip");
    }
    if has_self_feedback {
        return Err("real_self_feedback_loop");
    }
    if attachments.is_empty()
        || render_w == 0
        || render_h == 0
        || render_w > 16384
        || render_h > 16384
    {
        return Err("invalid_render_area_or_no_attachments");
    }
    let samples = sample_count.max(1);
    if !matches!(samples, 1 | 2 | 4) {
        return Err("unsupported_sample_count");
    }
    let allow_ubwc = profile.supports(native_metal_schema::gpu_support_flags::UBWC_DIRECT);
    let is_ubwc5 = profile.ubwc_version >= ADRENO830_UBWC_VERSION;
    let ubwc_att_fast_ok = |desc: &NmResourceDescriptor, s: u32, needs_io: bool| -> bool {
        if (desc.visibility.capability_flags & visibility_flags::UBWC_APPROVED_BY_BACKEND) == 0 {
            return false;
        }
        if desc.pixel_format == PixelFormat::Stencil8 as u16 {
            return false;
        }
        if desc.pixel_format == PixelFormat::Depth32FloatStencil8 as u16 {
            if (desc.visibility.capability_flags & visibility_flags::EXTERNAL_SHARED) != 0 {
                return false;
            }
            if !needs_io {
                return (desc.gpu_addr.va & 63) == 0 && (desc.stride_bytes & 63) == 0;
            }
            let Some((pitch, h_al, cpp)) = (if is_ubwc5 {
                validate_ubwc5_surface(desc, s)
                    .map(|u| (u.pixel_pitch, u.pixel_height_aligned, u.cpp))
            } else {
                validate_ubwc4_surface(desc, s)
                    .map(|u| (u.pixel_pitch, u.pixel_height_aligned, u.cpp))
            }) else {
                return false;
            };
            let aligned_w = align_up_u32(render_w, ADRENO740_GMEM_ALIGN_W);
            let aligned_h = align_up_u32(render_h, ADRENO740_GMEM_ALIGN_H);
            if u64::from(pitch) < u64::from(aligned_w).saturating_mul(u64::from(cpp))
                || h_al < aligned_h
            {
                return false;
            }
            let Some(st_tiled) = compute_tiled63_layout(
                desc.width,
                desc.height,
                PixelFormat::Stencil8 as u16,
                s,
                1,
            ) else {
                return false;
            };
            return u64::from(st_tiled.pixel_pitch)
                >= u64::from(aligned_w).saturating_mul(u64::from(st_tiled.cpp))
                && st_tiled.pixel_height_aligned >= aligned_h;
        }
        if !ubwc_external_scanout_ok(desc) {
            return false;
        }
        if !needs_io && desc.gpu_addr.va == 0 {
            return (desc.stride_bytes & 63) == 0;
        }
        let Some((pitch, h_al, cpp)) = (if is_ubwc5 {
            validate_ubwc5_surface(desc, s).map(|u| (u.pixel_pitch, u.pixel_height_aligned, u.cpp))
        } else {
            validate_ubwc4_surface(desc, s).map(|u| (u.pixel_pitch, u.pixel_height_aligned, u.cpp))
        }) else {
            return false;
        };
        let aligned_w = align_up_u32(render_w, ADRENO740_GMEM_ALIGN_W);
        let aligned_h = align_up_u32(render_h, ADRENO740_GMEM_ALIGN_H);
        u64::from(pitch) >= u64::from(aligned_w).saturating_mul(u64::from(cpp)) && h_al >= aligned_h
    };
    for &res_desc in resolves {
        if samples <= 1 {
            return Err("resolve_requires_msaa");
        }
        if !allow_ubwc && res_desc.layout == ImageLayout::Ubwc4 as u16 {
            return Err("ubwc_not_implemented_for_chip");
        }
        let approved =
            (res_desc.visibility.capability_flags & visibility_flags::GMEM_APPROVED_BY_BACKEND) != 0;
        let resolve_ok = if res_desc.width < render_w || res_desc.height < render_h {
            false
        } else if res_desc.layout == ImageLayout::Ubwc4 as u16 {
            (approved && ubwc_att_fast_ok(res_desc, 1, true))
                || (if is_ubwc5 {
                    validate_ubwc5_surface(res_desc, 1).is_some()
                } else {
                    validate_ubwc4_surface(res_desc, 1).is_some()
                })
        } else if approved
            && attachment_safe_for_fast_gmem_resolve_msaa(res_desc, render_w, render_h, 1, true)
        {
            true
        } else if res_desc.layout == ImageLayout::Linear as u16 {
            let cpp = bytes_per_pixel_gmem(res_desc.pixel_format);
            let row_bytes = u64::from(render_w).saturating_mul(u64::from(cpp));
            let min_bytes = u64::from(render_h.saturating_sub(1))
                .saturating_mul(u64::from(res_desc.stride_bytes))
                .saturating_add(row_bytes);
            cpp > 0
                && res_desc.gpu_addr.va != 0
                && (res_desc.gpu_addr.va & 63) == 0
                && res_desc.stride_bytes != 0
                && (res_desc.stride_bytes & 63) == 0
                && u64::from(res_desc.stride_bytes) >= row_bytes
                && res_desc.gpu_addr.size_bytes >= min_bytes
        } else if res_desc.layout == ImageLayout::Tiled6_3 as u16 {
            validate_tiled63_surface(res_desc, 1).is_some()
        } else {
            false
        };
        if !resolve_ok {
            return Err("resolve_target_unsafe_for_gmem");
        }
    }

    let mut cpps = Vec::with_capacity(attachments.len());
    let mut min_cpp = u32::MAX;
    let mut cpp_total = 0u32;
    for check in attachments {
        let att = check.desc;
        if !allow_ubwc && (att.layout == ImageLayout::Ubwc4 as u16 || check.explicit_ubwc.is_some())
        {
            return Err("ubwc_not_implemented_for_chip");
        }
        let needs_mem_io = check.needs_load || check.needs_store;
        let approved =
            (att.visibility.capability_flags & visibility_flags::GMEM_APPROVED_BY_BACKEND) != 0;
        let fast_gmem_ok = if let Some(meta) = check.explicit_ubwc {
            let valid_ex = if is_ubwc5 {
                validate_explicit_ubwc5_surface(att, samples, meta)
            } else {
                validate_explicit_ubwc4_surface(att, samples, meta)
            };
            approved
                && att.layout == ImageLayout::Ubwc4 as u16
                && (att.visibility.capability_flags & visibility_flags::UBWC_APPROVED_BY_BACKEND)
                    != 0
                && ubwc_external_scanout_ok(att)
                && valid_ex.is_some_and(|(pitch, h_al, cpp, _)| {
                    let aligned_w = align_up_u32(render_w, ADRENO740_GMEM_ALIGN_W);
                    let aligned_h = align_up_u32(render_h, ADRENO740_GMEM_ALIGN_H);
                    u64::from(pitch) >= u64::from(aligned_w).saturating_mul(u64::from(cpp))
                        && h_al >= aligned_h
                })
        } else if att.layout == ImageLayout::Ubwc4 as u16 {
            approved && att.width >= render_w && att.height >= render_h && ubwc_att_fast_ok(att, samples, needs_mem_io)
        } else {
            approved
                && attachment_safe_for_fast_gmem_resolve_msaa(
                    att,
                    render_w,
                    render_h,
                    samples,
                    needs_mem_io,
                )
        };
        if !fast_gmem_ok && !exact_rect_color_store_ok(check, samples, render_w, render_h) {
            return Err(if approved {
                "attachment_unsafe_for_fast_gmem_resolve"
            } else {
                "attachment_not_gmem_approved_by_backend"
            });
        }
        let cpp = if check.stencil_plane_only {
            samples
        } else {
            bytes_per_pixel_gmem(att.pixel_format).saturating_mul(samples)
        };
        if cpp == 0 {
            return Err("zero_bpp_attachment");
        }
        min_cpp = min_cpp.min(cpp);
        cpp_total = cpp_total.saturating_add(cpp);
        cpps.push(cpp);
        if !check.skip_stencil_plane
            && !check.stencil_plane_only
            && att.pixel_format == PixelFormat::Depth32FloatStencil8 as u16
        {
            // Allocate separate 1B/px * samples stencil plane in GMEM (Mesa tu_pass.cc).
            let stencil_cpp = samples;
            min_cpp = min_cpp.min(stencil_cpp);
            cpp_total = cpp_total.saturating_add(stencil_cpp);
            cpps.push(stencil_cpp);
        }
    }

    // Exact Mesa 6faf5977 tu_pass.cc:792-880 GMEM block layout math driven by NmGpuProfile:
    // A740/A750/A830: tile_align_w = 96 (192 if min_cpp == 1), tile_align_h = 32,
    // gmem_align = (1 << block_align_shift) * tile_align_w * tile_align_h = 24576 B (0x6000).
    let mut tile_align_w = profile.tile_align_w;
    let mut block_align_shift = 3u32;
    if min_cpp == 1 && (tile_align_w % 64) != 0 {
        tile_align_w *= 2;
        block_align_shift -= 1;
    }
    let tile_align_h = profile.tile_align_h;
    let gmem_align = (1u32 << block_align_shift) * tile_align_w * tile_align_h;
    let mut gmem_blocks = profile.gmem_usable_bytes / gmem_align;
    let mut rem_cpp = cpp_total;
    let mut offset = 0u32;
    let mut max_pixels = u32::MAX;
    let mut alloc_offsets = Vec::with_capacity(cpps.len());

    for cpp in cpps {
        let align = (cpp >> block_align_shift).max(1);
        let raw_blocks = (gmem_blocks * cpp) / rem_cpp;
        let nblocks = (raw_blocks & !(align - 1)).max(align);
        if nblocks > gmem_blocks {
            return Err("exceeds_a740_gmem_block_budget");
        }
        alloc_offsets.push(offset);
        offset = offset.saturating_add(nblocks.saturating_mul(gmem_align));
        gmem_blocks -= nblocks;
        rem_cpp -= cpp;
        max_pixels = max_pixels.min((nblocks * gmem_align) / cpp);
    }

    let max_w = (profile.tile_max_w.min(align_up_u32(render_w, tile_align_w)) / tile_align_w)
        * tile_align_w;
    let max_h = (profile.tile_max_h.min(align_up_u32(render_h, tile_align_h)) / tile_align_h)
        * tile_align_h;
    let mut best_w = 0u32;
    let mut best_h = 0u32;
    let mut best_tiles = u32::MAX;
    let mut best_aspect = u32::MAX;

    let mut bw = tile_align_w;
    while bw <= max_w {
        let bh = (max_h.min(max_pixels / bw) / tile_align_h) * tile_align_h;
        if bh >= tile_align_h {
            let tx = (render_w + bw - 1) / bw;
            let ty = (render_h + bh - 1) / bh;
            let n_tiles = tx.saturating_mul(ty);
            let aspect = bw.abs_diff(bh);
            if n_tiles < best_tiles || (n_tiles == best_tiles && aspect < best_aspect) {
                best_w = bw;
                best_h = bh;
                best_tiles = n_tiles;
                best_aspect = aspect;
            }
        }
        bw += tile_align_w;
    }

    let max_tiles = if profile.gpu_gen == native_metal_schema::GpuGen::A8xx as u32 {
        ADRENO830_GMEM_MAX_TILES
    } else {
        ADRENO740_GMEM_MAX_TILES
    };
    if best_w == 0 || best_h == 0 || best_tiles == 0 || best_tiles > max_tiles {
        return Err("exceeds_a740_gmem_tile_limits");
    }

    let tile_count_x = (render_w + best_w - 1) / best_w;
    let tile_count_y = (render_h + best_h - 1) / best_h;
    let bytes_per_bin = best_w.saturating_mul(best_h).saturating_mul(cpp_total);
    Ok(GmemTilePlan {
        bin_width: best_w,
        bin_height: best_h,
        tile_count_x,
        tile_count_y,
        total_tiles: best_tiles,
        gmem_bytes_used: offset,
        gmem_bytes_per_bin: bytes_per_bin,
        alloc_offsets,
    })
}

pub fn decide_render_mode_for_pass_mrt_checked_for_chip(
    chip_id: u32,
    attachments: &[GmemAttachmentCheck<'_>],
    resolves: &[&NmResourceDescriptor],
    render_w: u32,
    render_h: u32,
    sample_count: u32,
    allow_gmem_flag: bool,
    has_self_feedback: bool,
) -> RenderModeDecision {
    let Some(profile) = (if chip_id == 0 {
        Some(&native_metal_schema::ADRENO740_PROFILE)
    } else {
        native_metal_schema::gpu_profile_for_chip(chip_id)
    }) else {
        return RenderModeDecision::Sysmem {
            reason: "gmem_plan_not_implemented_for_chip",
        };
    };
    match plan_gmem_tiles_for_profile(
        profile,
        attachments,
        resolves,
        render_w,
        render_h,
        sample_count,
        allow_gmem_flag,
        has_self_feedback,
        true,
    ) {
        Ok(plan) => RenderModeDecision::Gmem {
            bin_width: plan.bin_width,
            bin_height: plan.bin_height,
            gmem_bytes_per_bin: plan.gmem_bytes_per_bin,
        },
        Err(reason) => RenderModeDecision::Sysmem { reason },
    }
}

pub fn decide_render_mode_for_pass_with_resolve(
    attachments: &[(&NmResourceDescriptor, bool)],
    resolve_color0: Option<&NmResourceDescriptor>,
    render_w: u32,
    render_h: u32,
    sample_count: u32,
    allow_gmem_flag: bool,
    has_self_feedback: bool,
) -> RenderModeDecision {
    let mut res_slice = Vec::new();
    if let Some(r) = resolve_color0 {
        res_slice.push(r);
    }
    decide_render_mode_for_pass_mrt(
        attachments,
        &res_slice,
        render_w,
        render_h,
        sample_count,
        allow_gmem_flag,
        has_self_feedback,
    )
}

pub fn decide_render_mode_for_pass(
    attachments: &[(&NmResourceDescriptor, bool)],
    render_w: u32,
    render_h: u32,
    sample_count: u32,
    allow_gmem_flag: bool,
    has_self_feedback: bool,
) -> RenderModeDecision {
    decide_render_mode_for_pass_with_resolve(
        attachments,
        None,
        render_w,
        render_h,
        sample_count,
        allow_gmem_flag,
        has_self_feedback,
    )
}

/// Decides GMEM vs SYSMEM without guessing backend capabilities (Contract 1):
/// GMEM is ONLY chosen when every attachment is explicitly backend-approved (`GMEM_APPROVED_BY_BACKEND`)
/// and fits within Adreno 740's `0x2F4000` usable GMEM window.
pub fn decide_render_mode(
    attachments: &[&NmResourceDescriptor],
    sample_count: u32,
    allow_gmem_flag: bool,
) -> RenderModeDecision {
    if !allow_gmem_flag {
        return RenderModeDecision::Sysmem {
            reason: "gmem_disabled_by_batch_flag",
        };
    }
    if attachments.is_empty() {
        return RenderModeDecision::Sysmem {
            reason: "no_attachments",
        };
    }
    let render_w = attachments[0].width.max(ADRENO740_TILE_ALIGN_W);
    let render_h = attachments[0].height.max(ADRENO740_TILE_ALIGN_H);
    let pairs: Vec<(&NmResourceDescriptor, bool)> =
        attachments.iter().map(|&a| (a, false)).collect();
    decide_render_mode_for_pass(&pairs, render_w, render_h, sample_count, allow_gmem_flag, false)
}

/// External UBWC 4.0 surfaces are allowed ONLY when backend explicitly marks a BGRA8 surface
/// as both `UBWC_APPROVED_BY_BACKEND` and `SCANOUT_COMPATIBLE` (SM8650 DPU 10.0 UBWC4 direct scanout).
#[inline]
pub fn ubwc_external_scanout_ok(desc: &NmResourceDescriptor) -> bool {
    (desc.visibility.capability_flags & visibility_flags::EXTERNAL_SHARED) == 0
        || ((desc.visibility.capability_flags & visibility_flags::SCANOUT_COMPATIBLE) != 0
            && (desc.pixel_format == PixelFormat::Bgra8Unorm as u16
                || desc.pixel_format == PixelFormat::Bgra8UnormSrgb as u16))
}

/// Checks whether UBWC layout is valid, supported on `profile`, AND approved by the backend.
/// When `enforce_support_gate` is `true`, returns `false` if `!profile.supports(UBWC_DIRECT)`.
pub fn ubwc_eligible_for_profile(
    profile: &native_metal_schema::NmGpuProfile,
    desc: &NmResourceDescriptor,
    allow_ubwc_flag: bool,
    enforce_support_gate: bool,
) -> bool {
    if !allow_ubwc_flag {
        return false;
    }
    if enforce_support_gate
        && !profile.supports(native_metal_schema::gpu_support_flags::UBWC_DIRECT)
    {
        return false;
    }
    if (desc.visibility.capability_flags & visibility_flags::UBWC_APPROVED_BY_BACKEND) == 0 {
        return false;
    }
    if !ubwc_external_scanout_ok(desc) {
        return false;
    }
    if profile.ubwc_version >= ADRENO830_UBWC_VERSION {
        desc.width >= ADRENO830_UBWC_MIN_WIDTH && base_cpp_ubwc5(desc.pixel_format) != 0
    } else {
        desc.width >= ADRENO740_UBWC_MIN_WIDTH && base_cpp_ubwc(desc.pixel_format) != 0
    }
}

/// Checks whether UBWC layout is valid, supported on `chip_id`, AND approved by the backend.
pub fn ubwc_eligible_for_chip(
    chip_id: u32,
    desc: &NmResourceDescriptor,
    allow_ubwc_flag: bool,
) -> bool {
    let Some(profile) = (if chip_id == 0 {
        Some(&native_metal_schema::ADRENO740_PROFILE)
    } else {
        native_metal_schema::gpu_profile_for_chip(chip_id)
    }) else {
        return false;
    };
    ubwc_eligible_for_profile(profile, desc, allow_ubwc_flag, true)
}

/// Checks whether UBWC 5.0 layout is valid AND approved by the platform backend (ignoring the
/// chip-level `UBWC_DIRECT` support bit; callers enforcing Contract 7 must use
/// [`ubwc_eligible_for_chip`]).
pub fn ubwc5_eligible(desc: &NmResourceDescriptor, allow_ubwc_flag: bool) -> bool {
    ubwc_eligible_for_profile(
        &native_metal_schema::ADRENO830_PROFILE,
        desc,
        allow_ubwc_flag,
        false,
    )
}

/// Checks whether UBWC 4.0 layout is valid AND approved by the platform backend.
pub fn ubwc_eligible(desc: &NmResourceDescriptor, allow_ubwc_flag: bool) -> bool {
    if !allow_ubwc_flag {
        return false;
    }
    if (desc.visibility.capability_flags & visibility_flags::UBWC_APPROVED_BY_BACKEND) == 0 {
        return false;
    }
    if !ubwc_external_scanout_ok(desc) {
        return false;
    }
    if desc.width < ADRENO740_UBWC_MIN_WIDTH {
        return false;
    }
    base_cpp_ubwc(desc.pixel_format) != 0
}

pub const fn bytes_per_pixel(pixel_format: u16) -> u32 {
    if pixel_format == PixelFormat::None as u16 {
        0
    } else if pixel_format == PixelFormat::A8Unorm as u16
        || pixel_format == PixelFormat::R8Unorm as u16
        || pixel_format == PixelFormat::R8UnormSrgb as u16
        || pixel_format == PixelFormat::R8Snorm as u16
        || pixel_format == PixelFormat::R8Uint as u16
        || pixel_format == PixelFormat::R8Sint as u16
        || pixel_format == PixelFormat::Stencil8 as u16
    {
        1
    } else if pixel_format == PixelFormat::R16Unorm as u16
        || pixel_format == PixelFormat::R16Snorm as u16
        || pixel_format == PixelFormat::R16Uint as u16
        || pixel_format == PixelFormat::R16Sint as u16
        || pixel_format == PixelFormat::R16Float as u16
        || pixel_format == PixelFormat::Rg8Unorm as u16
        || pixel_format == PixelFormat::Rg8UnormSrgb as u16
        || pixel_format == PixelFormat::Rg8Snorm as u16
        || pixel_format == PixelFormat::Rg8Uint as u16
        || pixel_format == PixelFormat::Rg8Sint as u16
        || pixel_format == PixelFormat::Gbgr422 as u16
        || pixel_format == PixelFormat::Bgrg422 as u16
        || pixel_format == PixelFormat::B5G6R5Unorm as u16
        || pixel_format == PixelFormat::A1Bgr5Unorm as u16
        || pixel_format == PixelFormat::Abgr4Unorm as u16
        || pixel_format == PixelFormat::Bgr5A1Unorm as u16
        || pixel_format == PixelFormat::Depth16Unorm as u16
    {
        2
    } else if pixel_format == PixelFormat::Rg32Uint as u16
        || pixel_format == PixelFormat::Rg32Sint as u16
        || pixel_format == PixelFormat::Rg32Float as u16
        || pixel_format == PixelFormat::Rgba16Unorm as u16
        || pixel_format == PixelFormat::Rgba16Snorm as u16
        || pixel_format == PixelFormat::Rgba16Uint as u16
        || pixel_format == PixelFormat::Rgba16Sint as u16
        || pixel_format == PixelFormat::Rgba16Float as u16
        || pixel_format == PixelFormat::Depth32FloatStencil8 as u16
    {
        8
    } else if pixel_format == PixelFormat::Rgba32Uint as u16
        || pixel_format == PixelFormat::Rgba32Sint as u16
        || pixel_format == PixelFormat::Rgba32Float as u16
    {
        16
    } else if pixel_format == PixelFormat::R32Uint as u16
        || pixel_format == PixelFormat::R32Sint as u16
        || pixel_format == PixelFormat::R32Float as u16
        || pixel_format == PixelFormat::Rg16Unorm as u16
        || pixel_format == PixelFormat::Rg16Snorm as u16
        || pixel_format == PixelFormat::Rg16Uint as u16
        || pixel_format == PixelFormat::Rg16Sint as u16
        || pixel_format == PixelFormat::Rg16Float as u16
        || pixel_format == PixelFormat::Rgba8Unorm as u16
        || pixel_format == PixelFormat::Rgba8UnormSrgb as u16
        || pixel_format == PixelFormat::Rgba8Snorm as u16
        || pixel_format == PixelFormat::Rgba8Uint as u16
        || pixel_format == PixelFormat::Rgba8Sint as u16
        || pixel_format == PixelFormat::Bgra8Unorm as u16
        || pixel_format == PixelFormat::Bgra8UnormSrgb as u16
        || pixel_format == PixelFormat::Rgb10A2Unorm as u16
        || pixel_format == PixelFormat::Rgb10A2Uint as u16
        || pixel_format == PixelFormat::Rg11B10Float as u16
        || pixel_format == PixelFormat::Rgb9E5Float as u16
        || pixel_format == PixelFormat::Bgr10A2Unorm as u16
        || pixel_format == PixelFormat::Depth32Float as u16
    {
        4
    } else {
        // Multi-plane YCbCr (420v/420f/P010), 4x4 block-compressed BC1..BC7 (use `format_block_info`),
        // and unknown formats have no single-pixel bpp.
        0
    }
}

/// Returns `(block_width, block_height, bytes_per_block)` for any known single-plane `PixelFormat`.
/// - Uncompressed formats: `(1, 1, bytes_per_pixel(fmt))`
/// - `BC1` / `BC4` / `EAC_R11` / `ETC2_RGB8` / `ETC2_RGB8A1`: `(4, 4, 8)`
/// - `BC2` / `BC3` / `BC5` / `BC6H` / `BC7` / `EAC_RG11` / `EAC_RGBA8`: `(4, 4, 16)`
/// - `ASTC_WxH` (all 14 footprints, sRGB/LDR/HDR): `(W, H, 16)`
/// - `None`, multi-plane YCbCr, or unknown formats: `(0, 0, 0)`.
pub const fn format_block_info(pixel_format: u16) -> (u32, u32, u32) {
    match pixel_format {
        // 4x4 8-byte blocks (BC1, BC4, EAC_R11, ETC2_RGB8, ETC2_RGB8A1)
        130 | 131 | 140 | 141 | 170 | 172 | 180 | 181 | 182 | 183 => (4, 4, 8),
        // 4x4 16-byte blocks (BC2, BC3, BC5, BC6H, BC7, EAC_RG11, EAC_RGBA8, ASTC 4x4)
        132 | 133 | 134 | 135 | 142 | 143 | 150 | 151 | 152 | 153 | 174 | 176 | 178 | 179
        | 186 | 204 | 222 => (4, 4, 16),
        // ASTC non-4x4 footprints (16 bytes/block, sRGB / LDR / HDR)
        187 | 205 | 223 => (5, 4, 16),
        188 | 206 | 224 => (5, 5, 16),
        189 | 207 | 225 => (6, 5, 16),
        190 | 208 | 226 => (6, 6, 16),
        192 | 210 | 228 => (8, 5, 16),
        193 | 211 | 229 => (8, 6, 16),
        194 | 212 | 230 => (8, 8, 16),
        195 | 213 | 231 => (10, 5, 16),
        196 | 214 | 232 => (10, 6, 16),
        197 | 215 | 233 => (10, 8, 16),
        198 | 216 | 234 => (10, 10, 16),
        199 | 217 | 235 => (12, 10, 16),
        200 | 218 | 236 => (12, 12, 16),
        _ => {
            let bpp = bytes_per_pixel(pixel_format);
            if bpp > 0 {
                (1, 1, bpp)
            } else {
                (0, 0, 0)
            }
        }
    }
}

/// Returns `true` for block-compressed formats (`BC1..BC7`).
pub const fn is_compressed_format(pixel_format: u16) -> bool {
    let (bw, bh, bpb) = format_block_info(pixel_format);
    bpb > 0 && (bw > 1 || bh > 1)
}

pub const fn is_bc_format(pixel_format: u16) -> bool {
    is_compressed_format(pixel_format)
}

pub const fn block_width(pixel_format: u16) -> u32 {
    let (bw, _, bpb) = format_block_info(pixel_format);
    if bpb > 0 { bw } else { 1 }
}

pub const fn block_height(pixel_format: u16) -> u32 {
    let (_, bh, bpb) = format_block_info(pixel_format);
    if bpb > 0 { bh } else { 1 }
}

pub const fn block_size_bytes(pixel_format: u16) -> u32 {
    format_block_info(pixel_format).2
}

/// Number of block rows required to cover `height` texels (`height` for uncompressed,
/// `ceil(height / 4)` for 4x4 block-compressed `BC1..BC7`).
pub const fn format_block_rows(pixel_format: u16, height: u32) -> u32 {
    let (_, bh, bpb) = format_block_info(pixel_format);
    if bpb == 0 || height == 0 {
        0
    } else if bh <= 1 {
        height
    } else {
        ceil_div_u32(height, bh)
    }
}

/// Tight unaligned byte width of one block-row covering `width` texels (`width * bpp` for
/// uncompressed, `ceil(width / 4) * bytes_per_block` for 4x4 `BC1..BC7`).
pub const fn format_tight_row_bytes(pixel_format: u16, width: u32) -> u64 {
    let (bw, _, bpb) = format_block_info(pixel_format);
    if bpb == 0 || width == 0 {
        0
    } else if bw <= 1 {
        (width as u64).saturating_mul(bpb as u64)
    } else {
        let blocks_x = ((width as u64).saturating_add((bw - 1) as u64)) / (bw as u64);
        blocks_x.saturating_mul(bpb as u64)
    }
}

pub const fn required_linear_row_alignment(pixel_format: u16) -> u32 {
    if is_compressed_format(pixel_format) {
        64
    } else if bytes_per_pixel(pixel_format) >= 8 {
        ADRENO740_LINEAR_ALIGN_RGBA16F
    } else {
        ADRENO740_LINEAR_ALIGN_BGRA8
    }
}

pub const fn required_linear_bytes_per_row_msaa(
    pixel_format: u16,
    width: u32,
    sample_count: u32,
) -> u32 {
    let samples = if sample_count == 0 { 1 } else { sample_count };
    let (bw, bh, bpb) = format_block_info(pixel_format);
    if bpb > 0 && (bw > 1 || bh > 1) {
        if samples > 1 {
            return 0;
        }
        let w = if width == 0 { 1 } else { width };
        let blocks_x = ceil_div_u32(w, bw);
        let raw = blocks_x.saturating_mul(bpb);
        let align = 64u32;
        let rem = raw % align;
        return if rem == 0 {
            raw
        } else {
            raw.saturating_add(align - rem)
        };
    }
    let bpp = bytes_per_pixel(pixel_format);
    let bpp_eff = if bpp == 0 { 1 } else { bpp };
    let align = if samples > 1 {
        let min_msaa_align = 16u32.saturating_mul(bpp_eff).saturating_mul(samples);
        if min_msaa_align > 64 { min_msaa_align } else { 64 }
    } else {
        let base = required_linear_row_alignment(pixel_format);
        if base > 64 { base } else { 64 }
    };
    let w = if width == 0 { 1 } else { width };
    let raw = w.saturating_mul(bpp_eff).saturating_mul(samples);
    let rem = raw % align;
    if rem == 0 {
        raw
    } else {
        raw.saturating_add(align - rem)
    }
}

/// Phase 3 Layer 4: Validate arbitrary `CAMetalLayer` / `IOSurface` drawable target before
/// presentation sync (`presentDrawable:`). Rejects direct UBWC scanout (must A2D decompress to
/// Linear first) and validates valid Linear layout + non-zero backing.
pub fn validate_present_drawable_target(desc: &NmResourceDescriptor) -> Result<(), &'static str> {
    if desc.gpu_addr.va == 0 || desc.width == 0 || desc.height == 0 || desc.stride_bytes == 0 {
        return Err("present drawable lacks valid linear backing");
    }
    let ubwc4_scanout_ok = desc.layout == ImageLayout::Ubwc4 as u16
        && (desc.visibility.capability_flags
            & (visibility_flags::UBWC_APPROVED_BY_BACKEND | visibility_flags::SCANOUT_COMPATIBLE))
            == (visibility_flags::UBWC_APPROVED_BY_BACKEND | visibility_flags::SCANOUT_COMPATIBLE)
        && (desc.pixel_format == PixelFormat::Bgra8Unorm as u16
            || desc.pixel_format == PixelFormat::Bgra8UnormSrgb as u16);
    if desc.layout != ImageLayout::Linear as u16
        && desc.layout != ImageLayout::ScanoutLinear as u16
        && !ubwc4_scanout_ok
    {
        return Err("present drawable requires linear layout (UBWC must decompress via A2D first)");
    }
    let valid_fmt = desc.pixel_format == PixelFormat::Bgra8Unorm as u16
        || desc.pixel_format == PixelFormat::Bgra8UnormSrgb as u16
        || desc.pixel_format == PixelFormat::Rgba8Unorm as u16
        || desc.pixel_format == PixelFormat::Rgba8UnormSrgb as u16
        || desc.pixel_format == PixelFormat::Rgb10A2Unorm as u16
        || desc.pixel_format == PixelFormat::Bgr10A2Unorm as u16
        || desc.pixel_format == PixelFormat::Rgba16Float as u16;
    if !valid_fmt {
        return Err("unsupported present drawable pixel format");
    }
    Ok(())
}

/// Rule 9: Validate `GopFramebuffer` scanout compatibility (supports sheng 3048x2032 and
/// caihong 3000x2120 linear scanout surfaces at 120 Hz).
pub fn validate_gop_scanout_target(desc: &NmResourceDescriptor) -> Result<(), &'static str> {
    if (desc.visibility.capability_flags & visibility_flags::SCANOUT_COMPATIBLE) == 0 {
        return Err("target missing SCANOUT_COMPATIBLE backend flag");
    }
    let is_sheng = desc.width == GOP_SCANOUT_WIDTH && desc.height == GOP_SCANOUT_HEIGHT;
    let is_caihong = desc.width == 3000 && desc.height == 2120;
    if !is_sheng && !is_caihong {
        return Err("scanout dimensions must match 3048x2032 or 3000x2120");
    }
    let ubwc4_scanout_ok = is_caihong
        && desc.layout == ImageLayout::Ubwc4 as u16
        && (desc.visibility.capability_flags & visibility_flags::UBWC_APPROVED_BY_BACKEND) != 0
        && (desc.pixel_format == PixelFormat::Bgra8Unorm as u16
            || desc.pixel_format == PixelFormat::Bgra8UnormSrgb as u16);
    if desc.layout != ImageLayout::Linear as u16
        && desc.layout != ImageLayout::ScanoutLinear as u16
        && !ubwc4_scanout_ok
    {
        return Err("GopFramebuffer scanout requires linear layout");
    }
    let valid_fmt = desc.pixel_format == PixelFormat::Bgra8Unorm as u16
        || desc.pixel_format == PixelFormat::Bgra8UnormSrgb as u16
        || desc.pixel_format == PixelFormat::Rgba16Float as u16;
    if !valid_fmt {
        return Err("unsupported GopFramebuffer scanout pixel format");
    }
    if desc.pixel_format == PixelFormat::Bgra8Unorm as u16 {
        let min_stride = if is_caihong { 3000u32 * 4u32 } else { GOP_SCANOUT_STRIDE_BYTES };
        let min_bytes = u64::from(min_stride) * u64::from(desc.height);
        if desc.stride_bytes < min_stride || desc.gpu_addr.size_bytes < min_bytes {
            return Err("scanout stride or backing size smaller than linear BGRX8888 frame");
        }
    }
    Ok(())
}

/// Profile-driven scanout validator covering A740/A750 (`3048x2032` / `3000x2120`, optional UBWC4
/// direct scanout) and A830 / OPD2413 `Sm8750Dpu` (`3392x2400`, linear `'BGRA'` 64B-aligned only).
pub fn validate_scanout_target_for_chip(
    chip_id: u32,
    desc: &NmResourceDescriptor,
) -> Result<(), &'static str> {
    let profile = gpu_profile_for_chip(chip_id).ok_or("unknown GPU chip_id for scanout validation")?;
    if (desc.visibility.capability_flags & visibility_flags::SCANOUT_COMPATIBLE) == 0 {
        return Err("target missing SCANOUT_COMPATIBLE backend flag");
    }
    if profile.gpu_gen == native_metal_schema::GpuGen::A8xx as u32 {
        if desc.width != profile.scanout_width || desc.height != profile.scanout_height {
            return Err("scanout dimensions must match Adreno 830 panel geometry (3392x2400)");
        }
        if desc.layout != ImageLayout::Linear as u16
            && desc.layout != ImageLayout::ScanoutLinear as u16
        {
            return Err("Adreno 830 Sm8750Dpu scanout requires linear BGRA layout");
        }
        let valid_fmt = desc.pixel_format == PixelFormat::Bgra8Unorm as u16
            || desc.pixel_format == PixelFormat::Bgra8UnormSrgb as u16;
        if !valid_fmt {
            return Err("Adreno 830 Sm8750Dpu direct flip requires BGRA8 pixel format");
        }
        let row_align = profile.scanout_row_align.max(1);
        let min_stride = ADRENO830_SCANOUT_STRIDE_BYTES.max(desc.width.saturating_mul(4));
        let min_bytes = u64::from(desc.stride_bytes).saturating_mul(u64::from(desc.height));
        if (desc.stride_bytes % row_align) != 0
            || desc.stride_bytes < min_stride
            || desc.gpu_addr.size_bytes < min_bytes
        {
            return Err("Adreno 830 scanout stride or backing size violates 64B-aligned linear BGRA frame");
        }
        return Ok(());
    }
    let _ = (ADRENO830_SCANOUT_WIDTH, ADRENO830_SCANOUT_HEIGHT, gpu_feature_flags::SCANOUT_UBWC_DIRECT);
    validate_gop_scanout_target(desc)
}

/// Phase 4 / Contract 7 pipeline cache key covering all 10 mandatory dimensions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipelineCacheKeyInput {
    pub chip_id: u32,
    pub compiler_rev: String,
    pub shader_abi: u32,
    pub shader_content_hash: [u8; 32],
    pub function_constants_hash: [u8; 32],
    pub attachment_formats: Vec<u16>,
    pub sample_count: u32,
    pub linked_function_hashes: Vec<[u8; 32]>,
    pub missing_linked_functions: Vec<String>,
    pub resource_layout_hash: [u8; 32],
    pub specialization_hash: [u8; 32],
    pub driver_feature_bits: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PipelineCacheDigest(pub [u8; 16]);

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PipelineKeyError {
    WrongChipId(u32),
    MissingLinkedFunction(String),
    EmptyCompilerRev,
}

impl PipelineCacheKeyInput {
    /// Computes deterministic 128-bit digest across all 10 required dimensions.
    /// Contract 7: missing linked functions ALWAYS error — never silently stubbed!
    pub fn compute_digest(&self) -> Result<PipelineCacheDigest, PipelineKeyError> {
        if !is_known_adreno_chip(self.chip_id) {
            return Err(PipelineKeyError::WrongChipId(self.chip_id));
        }
        if self.compiler_rev.is_empty() {
            return Err(PipelineKeyError::EmptyCompilerRev);
        }
        if let Some(missing) = self.missing_linked_functions.first() {
            return Err(PipelineKeyError::MissingLinkedFunction(missing.clone()));
        }

        // Two independent 64-bit FNV-1a lanes with distinct offsets -> deterministic 128-bit key.
        let mut h0: u64 = 0xcbf2_9ce4_8422_2325;
        let mut h1: u64 = 0x8422_2325_cbf2_9ce4;
        let mix = |a: &mut u64, b: &mut u64, bytes: &[u8]| {
            for &byte in bytes {
                *a ^= u64::from(byte);
                *a = a.wrapping_mul(0x0000_0100_0000_01b3);
                *b ^= u64::from(byte).wrapping_add(0x9e);
                *b = b.wrapping_mul(0x0000_0100_0000_01b3);
            }
            // Domain separator on BOTH lanes
            *a ^= 0xFF;
            *a = a.wrapping_mul(0x0000_0100_0000_01b3);
            *b ^= 0xA5;
            *b = b.wrapping_mul(0x0000_0100_0000_01b3);
        };

        mix(&mut h0, &mut h1, &self.chip_id.to_le_bytes());
        mix(&mut h0, &mut h1, &(self.compiler_rev.len() as u64).to_le_bytes());
        mix(&mut h0, &mut h1, self.compiler_rev.as_bytes());
        mix(&mut h0, &mut h1, &self.shader_abi.to_le_bytes());
        mix(&mut h0, &mut h1, &self.shader_content_hash);
        mix(&mut h0, &mut h1, &self.function_constants_hash);
        mix(&mut h0, &mut h1, &(self.attachment_formats.len() as u64).to_le_bytes());
        for fmt in &self.attachment_formats {
            mix(&mut h0, &mut h1, &fmt.to_le_bytes());
        }
        mix(&mut h0, &mut h1, &self.sample_count.to_le_bytes());
        mix(&mut h0, &mut h1, &(self.linked_function_hashes.len() as u64).to_le_bytes());
        for lf in &self.linked_function_hashes {
            mix(&mut h0, &mut h1, lf);
        }
        mix(&mut h0, &mut h1, &self.resource_layout_hash);
        mix(&mut h0, &mut h1, &self.specialization_hash);
        mix(&mut h0, &mut h1, &self.driver_feature_bits.to_le_bytes());

        let mut out = [0u8; 16];
        out[0..8].copy_from_slice(&h0.to_le_bytes());
        out[8..16].copy_from_slice(&h1.to_le_bytes());
        Ok(PipelineCacheDigest(out))
    }
}
