//! XNU `NativeAdrenoABI v2` (`AGXAccelerator` `0x4147` tunnel) + `GopFramebuffer` backend.
//!
//! Strictly isolated from `backend-linux-msm` per Contract 1; zero `m2v`/Turnip dependency.

use native_metal_schema::{BackendKind, ADRENO740_CHIP_ID};

pub const XNU_NATIVE_ADRENO_ABI_VERSION: u32 = 2;
pub const XNU_AGX_TUNNEL_OPEN_TYPE: u32 = 0x4147;
pub const XNU_AGX_TUNNEL_SELECTOR: u32 = 0;
pub const XNU_AGX_TUNNEL_MAGIC: u32 = 0x4E54_4E4C;
pub const XNU_MAX_SUBMIT_BUFFERS: usize = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct XnuAdrenoConfig {
    pub abi_version: u32,
    pub expected_chip_id: u32,
    pub backend_kind: BackendKind,
}

impl Default for XnuAdrenoConfig {
    fn default() -> Self {
        Self {
            abi_version: XNU_NATIVE_ADRENO_ABI_VERSION,
            expected_chip_id: ADRENO740_CHIP_ID,
            backend_kind: BackendKind::XnuAdreno,
        }
    }
}
