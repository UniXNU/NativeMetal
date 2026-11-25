//! Pure platform-agnostic Metal execution planner for Adreno 740 (`chip_id = 0x43050a01`).
//!
//! Enforces Contract 1: depends ONLY on `native-metal-schema` — zero Linux, XNU, Mesa,
//! Vulkan, `m2v`, ObjC, or C++ dependencies.

use native_metal_schema::{
    BackendKind, EmitStatus, NmFenceToken, NmGpuAddress, NmResourceDescriptor, NmResourceToken,
    NmVisibilityContract,
};

/// Contract 1: Platform-isolated backend primitive trait implemented separately by
/// `backend-linux-msm` and `backend-xnu-adreno`.
pub trait GpuBackendPrimitives {
    type Error;

    fn backend_kind(&self) -> BackendKind;
    fn address_space_generation(&self) -> u64;

    /// 1. Allocate, import, or map a resource and return its backend-approved descriptor.
    fn allocate_or_import(
        &mut self,
        request: &ResourceAllocRequest,
    ) -> Result<NmResourceDescriptor, Self::Error>;

    /// 2. Make CPU writes visible to the GPU per the resource's visibility contract.
    fn make_gpu_visible(&mut self, token: NmResourceToken) -> Result<(), Self::Error>;

    /// 3. Make GPU writes visible to the CPU per the resource's visibility contract.
    fn make_cpu_visible(&mut self, token: NmResourceToken) -> Result<(), Self::Error>;

    /// 4. Submit an encoded command batch / segmented IB bundle and return its typed FenceToken.
    fn submit(
        &mut self,
        batch_bytes: &[u8],
        wait_fences: &[NmFenceToken],
    ) -> Result<NmFenceToken, Self::Error>;

    /// 5. Synchronously wait on a typed FenceToken (sync point only; never sole reclamation mechanism).
    fn wait(&mut self, fence: NmFenceToken, timeout_ns: u64) -> Result<bool, Self::Error>;

    /// 6. Poll GPU completion and retire resources whose completion fence has been reached.
    fn retire(&mut self, completed_fence: NmFenceToken) -> Result<Vec<NmResourceToken>, Self::Error>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResourceAllocRequest {
    pub kind: u16,
    pub size_bytes: u64,
    pub align_bytes: u32,
    pub layout: u16,
    pub pixel_format: u16,
    pub width: u32,
    pub height: u32,
    pub stride_bytes: u32,
    pub visibility: NmVisibilityContract,
    pub external_handle: Option<u64>,
}

/// Validates that a GPU address belongs to the current address-space generation and non-zero VA range.
pub fn validate_gpu_address(
    addr: &NmGpuAddress,
    current_as_generation: u64,
) -> Result<(), EmitStatus> {
    if addr.va == 0 || addr.size_bytes == 0 {
        return Err(EmitStatus::InvalidArgument);
    }
    if addr.address_space_generation != current_as_generation {
        return Err(EmitStatus::AddressSpaceGenMismatch);
    }
    if addr.va.checked_add(addr.size_bytes).is_none() {
        return Err(EmitStatus::BoundsOverflow);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use native_metal_schema::ADRENO740_VA_START;

    #[test]
    fn gpu_address_rejects_stale_generation_and_overflow() {
        let ok_addr = NmGpuAddress {
            va: ADRENO740_VA_START,
            address_space_generation: 3,
            size_bytes: 4096,
            align_bytes: 4096,
            flags: 0,
        };
        assert_eq!(validate_gpu_address(&ok_addr, 3), Ok(()));
        assert_eq!(
            validate_gpu_address(&ok_addr, 4),
            Err(EmitStatus::AddressSpaceGenMismatch)
        );

        let overflow = NmGpuAddress {
            va: u64::MAX - 16,
            address_space_generation: 3,
            size_bytes: 64,
            align_bytes: 4096,
            flags: 0,
        };
        assert_eq!(
            validate_gpu_address(&overflow, 3),
            Err(EmitStatus::BoundsOverflow)
        );
    }
}
