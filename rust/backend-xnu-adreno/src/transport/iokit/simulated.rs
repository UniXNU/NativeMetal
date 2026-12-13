// SPDX-License-Identifier: MIT
//! Linux-only IOKit doubles exercise the production selector and buffer handling.
#![allow(non_snake_case)]
use super::*;
use crate::XnuAdrenoBackend;
use std::cell::RefCell;

const TIMEOUT: i32 = 0xe00002d6u32 as i32;

#[derive(Default)]
struct Trace {
    calls: Vec<u32>,
    flags: u32,
    short: bool,
    wrong_chip: bool,
    bad_window: bool,
    bad_queue: bool,
    closed: bool,
    storage: Vec<u32>,
    mapped: bool,
    refuse: bool,
}
thread_local! { static TRACE: RefCell<Trace> = RefCell::default(); }

pub(super) unsafe fn mach_task_self() -> u32 {
    1
}
pub(super) unsafe fn IOServiceOpen(_: u32, _: u32, ty: u32, port: &mut u32) -> i32 {
    assert_eq!(ty, 0x4147);
    *port = 42;
    0
}
pub(super) unsafe fn IOServiceClose(port: u32) -> i32 {
    assert_eq!(port, 42);
    TRACE.with_borrow_mut(|t| t.closed = true);
    0
}
pub(super) unsafe fn IOConnectMapMemory64(
    _: u32,
    ty: u32,
    _: u32,
    addr: &mut u64,
    size: &mut u64,
    _: u32,
) -> i32 {
    if ty == status_page::MEMORY_TYPE {
        return -1;
    }
    assert_eq!(ty, 31);
    TRACE.with_borrow_mut(|t| {
        assert!(!t.mapped);
        *addr = t.storage.as_mut_ptr() as u64;
        *size = t.storage.len() as u64 * 4;
        t.mapped = true;
    });
    0
}
pub(super) unsafe fn IOConnectUnmapMemory64(_: u32, ty: u32, _: u32, addr: u64) -> i32 {
    assert_eq!(ty, 31);
    TRACE.with_borrow_mut(|t| {
        assert!(t.mapped);
        assert_eq!(addr, t.storage.as_ptr() as u64);
        t.mapped = false;
    });
    0
}
pub(super) unsafe fn IOConnectCallStructMethod(
    port: u32,
    sel: u32,
    input: *const u8,
    n: usize,
    output: *mut u8,
    count: *mut usize,
) -> i32 {
    assert_eq!(port, 42);
    assert_eq!(input.is_null(), n == 0);
    assert_eq!(output.is_null(), count.is_null());
    let bytes = if n == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(input, n) }
    };
    TRACE.with_borrow_mut(|t| {
        t.calls.push(sel);
        let reply = |data: &[u8]| {
            assert!(!count.is_null());
            unsafe {
                assert_eq!(*count, data.len());
                output.copy_from_nonoverlapping(data.as_ptr(), data.len());
            }
        };
        match sel {
            1 => {
                assert_eq!(n, 0);
                reply(as_bytes(&NativeAdrenoAbiParams {
                    abi_version: 2,
                    flags: t.flags,
                    input_bits: 36,
                    output_bits: 40,
                    max_bo_bytes: 1 << 28,
                }));
                if t.short {
                    unsafe {
                        *count -= 1;
                    }
                }
            }
            15 => {
                assert_eq!(n, 0);
                let mut info = crate::chip::a830_device_info_stub();
                if t.flags == 41 {
                    info.chip_id = native_metal_schema::ADRENO830_CHIP_ID_KGSL;
                }
                if t.bad_window {
                    info.va_size = 1 << 37;
                }
                if t.wrong_chip {
                    info.chip_id = ADRENO740_CHIP_ID;
                }
                reply(as_bytes(&info));
            }
            11 => {
                assert_eq!(bytes, &[0; 8]);
                reply(&(if t.bad_queue { 8u64 } else { 1u64 }).to_le_bytes());
            }
            8 => {
                assert_eq!(n, 0);
                reply(&[0; 16]);
            }
            2 => {
                assert_eq!(n, 16);
                assert!(t.storage.is_empty());
                let size = u64::from_le_bytes(bytes[..8].try_into().unwrap());
                assert!((4096..=16 * 1024 * 1024).contains(&size));
                t.storage.resize(size as usize / 4, 0);
                reply(&11u64.to_le_bytes());
            }
            3 => {
                assert_eq!(n, 32);
                reply(&bytes[8..16]);
            }
            13 => {
                assert_eq!(bytes, &11u64.to_le_bytes());
                reply(as_bytes(&NativeAdrenoAbiBoCpuMapReply {
                    token: 31,
                    reserved: 0,
                    bytes: t.storage.len() as u64 * 4,
                }));
            }
            14 => {
                assert_eq!(n, 16);
                assert!(!t.mapped);
            }
            4 => {
                assert_eq!(bytes, &11u64.to_le_bytes());
                assert!(!t.mapped);
                t.storage.clear();
            }
            5 | 19 => {
                assert_eq!(n, if sel == 5 { 3104 } else { 4080 });
                assert_eq!(&bytes[..4], &1u32.to_le_bytes());
                if sel == 19 && !t.storage.is_empty() {
                    assert_eq!(t.storage[0], 0x12345678);
                    assert_eq!(&bytes[3104..3108], &3u32.to_le_bytes());
                    assert_eq!(&bytes[3108..3112], &0u32.to_le_bytes());
                    if t.refuse {
                        return 0xe00002c2u32 as i32;
                    }
                }
                reply(&7u64.to_le_bytes());
            }
            6 => {
                assert!(count.is_null());
                assert_eq!(
                    bytes,
                    as_bytes(&NativeAdrenoAbiWaitFence {
                        fence: 7,
                        timeout_ns: 123
                    })
                );
                return TIMEOUT;
            }
            12 => {
                assert_eq!(bytes, &1u64.to_le_bytes());
                assert!(count.is_null());
            }
            17 | 20 => {
                assert_eq!(n, 8);
                return 0xe00002c7u32 as i32;
            }
            _ => panic!("unexpected selector {sel}"),
        }
        0
    })
}

#[test]
fn direct_lifecycle() {
    for flags in [8, 41] {
        TRACE.replace(Trace {
            flags,
            ..Default::default()
        });
        let mut backend = XnuAdrenoBackend::new(IoKitAdrenoTransport::open(1).unwrap(), 1).unwrap();
        assert!(!backend.scoped_submit_supported);
        assert!(backend.alloc_iova((1 << 28) + 4096, 4096).is_err());
        assert!(!backend.status_page_active());
        assert!(backend.manifest_submit_active());
        let t = backend.transport_mut();
        for (sel, size) in [(5, 3104), (19, 4080)] {
            let mut request = vec![0; size];
            request[0] = 1;
            let mut reply = [0; 8];
            assert_eq!(t.call_tunnel(sel, &request, &mut reply).unwrap(), 8);
            assert_eq!(u64::from_le_bytes(reply), 7);
        }
        let (port, sel) = t.wait_fence_handle().unwrap();
        assert_eq!(sel, 6);
        let req = NativeAdrenoAbiWaitFence {
            fence: 7,
            timeout_ns: 123,
        };
        for result in [
            wait_fence_tunnel_raw(port, sel, 7, 123),
            t.call_tunnel(6, as_bytes(&req), &mut []).map(|_| ()),
        ] {
            assert!(matches!(
                result,
                Err(XnuAdrenoError::IoKitError {
                    method: 6,
                    status: TIMEOUT
                })
            ));
        }
        assert!(t.call_tunnel(17, &[0; 8], &mut []).is_err());
        assert!(t.call_tunnel(20, &[0; 8], &mut [0; 8]).is_err());
        assert!(matches!(
            t.call_tunnel(21, &[], &mut []),
            Err(XnuAdrenoError::UnsupportedMethod(21))
        ));
        drop(backend);
        TRACE.with_borrow(|t| {
            assert_eq!(t.calls, [1, 15, 11, 8, 5, 19, 6, 6, 17, 20, 12]);
            assert!(t.closed);
        });
    }
}

#[test]
fn reject_incompatible_before_queue() {
    for (flags, short, wrong_chip) in [
        (8, true, false),
        (8, false, true),
        (0, false, false),
        (12, false, false),
        (24, false, false),
        (72, false, false),
    ] {
        TRACE.replace(Trace {
            flags,
            short,
            wrong_chip,
            ..Default::default()
        });
        assert!(XnuAdrenoBackend::new(IoKitAdrenoTransport::open(1).unwrap(), 1).is_err());
        TRACE.with_borrow(|t| assert!(t.closed && !t.calls.contains(&11)));
    }
}

#[test]
fn upload_manifest_and_release() {
    for refuse in [false, true] {
        TRACE.replace(Trace {
            flags: 9,
            refuse,
            ..Default::default()
        });
        let mut backend = XnuAdrenoBackend::new(IoKitAdrenoTransport::open(1).unwrap(), 1).unwrap();
        let result = backend.submit_ibs_with_manifest(&[&[0x12345678]], &[], None, 0);
        if refuse {
            assert!(matches!(
                result,
                Err(XnuAdrenoError::IoKitError { method: 19, .. })
            ));
        } else {
            assert_eq!(result.unwrap().value, 7);
        }
        drop(backend);
        TRACE.with_borrow(|t| {
            assert_eq!(t.calls.iter().filter(|&&sel| sel == 19).count(), 1);
            assert!(!t.calls.contains(&5));
            assert!(t.closed && t.storage.is_empty() && !t.mapped);
        });
    }
}

#[test]
fn reject_bad_address_space_or_queue() {
    for bad_window in [true, false] {
        TRACE.replace(Trace {
            flags: 9,
            bad_window,
            bad_queue: !bad_window,
            ..Default::default()
        });
        assert!(XnuAdrenoBackend::new(IoKitAdrenoTransport::open(1).unwrap(), 1).is_err());
        TRACE.with_borrow(|t| assert!(t.closed && !t.calls.contains(&8)));
    }
}
