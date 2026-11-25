//! Rules 6 & 9: Image layout (Linear / UBWC / GMEM), backend-approved GMEM/UBWC eligibility,
//! GOP 3048x2032@120Hz scanout contract, and complete 10-dimension PipelineCacheKey (Phase 4 ready).

use native_metal_schema::{
    visibility_flags, ImageLayout, NmResourceDescriptor, PixelFormat, ADRENO740_CHIP_ID,
    ADRENO740_GMEM_BYTES, ADRENO740_LINEAR_ALIGN_BGRA8, ADRENO740_LINEAR_ALIGN_RGBA16F,
    GOP_SCANOUT_HEIGHT, GOP_SCANOUT_STRIDE_BYTES, GOP_SCANOUT_TOTAL_BYTES, GOP_SCANOUT_WIDTH,
};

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

/// Decides GMEM vs SYSMEM without guessing backend capabilities (Contract 1):
/// GMEM is ONLY chosen when every attachment is explicitly backend-approved (`GMEM_APPROVED_BY_BACKEND`)
/// and fits within Adreno 740's 3 MiB GMEM window.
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
    let samples = sample_count.max(1);
    if !matches!(samples, 1 | 2 | 4) {
        return RenderModeDecision::Sysmem {
            reason: "unsupported_sample_count",
        };
    }

    let mut bpp_sum = 0u32;
    for att in attachments {
        if (att.visibility.capability_flags & visibility_flags::GMEM_APPROVED_BY_BACKEND) == 0 {
            return RenderModeDecision::Sysmem {
                reason: "attachment_not_gmem_approved_by_backend",
            };
        }
        bpp_sum = bpp_sum.saturating_add(bytes_per_pixel(att.pixel_format));
    }
    if bpp_sum == 0 {
        return RenderModeDecision::Sysmem {
            reason: "zero_bpp_attachment",
        };
    }

    // Choose largest A740 tile (multiples of 32x16) fitting within 3 MiB GMEM.
    let candidates = [(256u32, 256u32), (128, 256), (128, 128), (64, 128), (64, 64), (32, 32)];
    for (bw, bh) in candidates {
        let bytes = bw
            .saturating_mul(bh)
            .saturating_mul(bpp_sum)
            .saturating_mul(samples);
        if bytes <= ADRENO740_GMEM_BYTES {
            return RenderModeDecision::Gmem {
                bin_width: bw,
                bin_height: bh,
                gmem_bytes_per_bin: bytes,
            };
        }
    }

    RenderModeDecision::Sysmem {
        reason: "exceeds_a740_3mib_gmem_budget",
    }
}

/// Checks whether UBWC 4.0 layout is valid AND approved by the platform backend.
pub fn ubwc_eligible(desc: &NmResourceDescriptor, allow_ubwc_flag: bool) -> bool {
    if !allow_ubwc_flag {
        return false;
    }
    if (desc.visibility.capability_flags & visibility_flags::UBWC_APPROVED_BY_BACKEND) == 0 {
        return false;
    }
    if (desc.visibility.capability_flags & visibility_flags::EXTERNAL_SHARED) != 0
        && desc.layout == ImageLayout::Linear as u16
    {
        return false;
    }
    matches!(
        desc.pixel_format,
        x if x == PixelFormat::Bgra8Unorm as u16
            || x == PixelFormat::Bgra8UnormSrgb as u16
            || x == PixelFormat::Rgba8Unorm as u16
            || x == PixelFormat::Rgba8UnormSrgb as u16
            || x == PixelFormat::Rgb10A2Unorm as u16
            || x == PixelFormat::Rgba16Float as u16
            || x == PixelFormat::Depth32Float as u16
    )
}

pub const fn bytes_per_pixel(pixel_format: u16) -> u32 {
    if pixel_format == PixelFormat::R8Unorm as u16 {
        1
    } else if pixel_format == PixelFormat::Rg8Unorm as u16 {
        2
    } else if pixel_format == PixelFormat::Rgba16Float as u16
        || pixel_format == PixelFormat::Depth32FloatStencil8 as u16
    {
        8
    } else if pixel_format == PixelFormat::None as u16 {
        0
    } else {
        4
    }
}

pub const fn required_linear_row_alignment(pixel_format: u16) -> u32 {
    if pixel_format == PixelFormat::Rgba16Float as u16 {
        ADRENO740_LINEAR_ALIGN_RGBA16F
    } else {
        ADRENO740_LINEAR_ALIGN_BGRA8
    }
}

/// Rule 9: Validate `GopFramebuffer` 3048x2032@120Hz scanout compatibility.
pub fn validate_gop_scanout_target(desc: &NmResourceDescriptor) -> Result<(), &'static str> {
    if (desc.visibility.capability_flags & visibility_flags::SCANOUT_COMPATIBLE) == 0 {
        return Err("target missing SCANOUT_COMPATIBLE backend flag");
    }
    if desc.width != GOP_SCANOUT_WIDTH || desc.height != GOP_SCANOUT_HEIGHT {
        return Err("scanout dimensions must match 3048x2032");
    }
    if desc.layout != ImageLayout::Linear as u16 && desc.layout != ImageLayout::ScanoutLinear as u16 {
        return Err("GopFramebuffer scanout requires linear layout");
    }
    let valid_fmt = desc.pixel_format == PixelFormat::Bgra8Unorm as u16
        || desc.pixel_format == PixelFormat::Bgra8UnormSrgb as u16
        || desc.pixel_format == PixelFormat::Rgba16Float as u16;
    if !valid_fmt {
        return Err("unsupported GopFramebuffer scanout pixel format");
    }
    if desc.pixel_format == PixelFormat::Bgra8Unorm as u16
        && (desc.stride_bytes < GOP_SCANOUT_STRIDE_BYTES
            || desc.gpu_addr.size_bytes < u64::from(GOP_SCANOUT_TOTAL_BYTES))
    {
        return Err("scanout stride or backing size smaller than 3048x2032 BGRX8888");
    }
    Ok(())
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
        if self.chip_id != ADRENO740_CHIP_ID {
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
