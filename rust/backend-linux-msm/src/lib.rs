//! Linux `drm/msm` backend (`/dev/dri/renderD128`) + `devfreq`/OPP/thermal/counter reader.
//!
//! Strictly isolated from `backend-xnu-adreno` per Contract 1; zero Turnip/Vulkan linkage.

use native_metal_schema::{BackendKind, ADRENO740_CHIP_ID};

pub const DEFAULT_DRM_RENDER_NODE: &str = "/dev/dri/renderD128";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LinuxMsmConfig {
    pub expected_chip_id: u32,
    pub backend_kind: BackendKind,
}

impl Default for LinuxMsmConfig {
    fn default() -> Self {
        Self {
            expected_chip_id: ADRENO740_CHIP_ID,
            backend_kind: BackendKind::LinuxMsm,
        }
    }
}
