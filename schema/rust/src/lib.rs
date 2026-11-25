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

/// IEEE 802.3 CRC32 (reflected polynomial `0xEDB8_8320`), bit-exact with `nm_crc32_update` in C.
#[must_use]
pub fn crc32_update(crc: u32, data: &[u8]) -> u32 {
    let mut c = !crc;
    for &byte in data {
        c ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (c & 1).wrapping_neg();
            c = (c >> 1) ^ (0xEDB8_8320 & mask);
        }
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
    }
}
