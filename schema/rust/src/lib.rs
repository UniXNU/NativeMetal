// SPDX-License-Identifier: BSD-2-Clause-Patent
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

/// Compile-time IEEE 802.3 CRC32 lookup table (reflected polynomial `0xEDB8_8320`).
const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut b = 0;
        while b < 8 {
            c = if (c & 1) != 0 {
                (c >> 1) ^ 0xEDB8_8320
            } else {
                c >> 1
            };
            b += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
};

/// IEEE 802.3 CRC32 (reflected polynomial `0xEDB8_8320`), bit-exact with `nm_crc32_update` in C.
#[must_use]
pub fn crc32_update(crc: u32, data: &[u8]) -> u32 {
    let mut c = !crc;
    for &byte in data {
        c = CRC32_TABLE[((c ^ u32::from(byte)) & 0xFF) as usize] ^ (c >> 8);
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
        // Verify incremental chaining matches one-shot across split boundaries.
        let part1 = crc32_update(0, b"1234");
        let part2 = crc32_update(part1, b"56789");
        assert_eq!(part2, 0xCBF4_3926);
    }
}
