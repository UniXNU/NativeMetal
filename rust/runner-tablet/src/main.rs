//! Static `pm4-runner` binary for BusyBox initramfs (Contracts 5 & 6).
//!
//! Zero Vulkan/Turnip linkage: `/opt/turnip/turnip-runner` is always invoked as a separate process.

use backend_linux_msm::LinuxMsmConfig;
use native_metal_schema::{NM_RPC_DEFAULT_TCP_PORT, NM_RPC_PROTOCOL_VERSION};

fn main() {
    let cfg = LinuxMsmConfig::default();
    println!(
        "pm4-runner v{} ready (chip_id=0x{:08x}, default_port={})",
        NM_RPC_PROTOCOL_VERSION, cfg.expected_chip_id, NM_RPC_DEFAULT_TCP_PORT
    );
}
