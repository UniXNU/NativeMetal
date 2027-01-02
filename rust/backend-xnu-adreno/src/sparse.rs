// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Scoped, owned sparse storage. An exclusive backend borrow keeps the
//! address space stable. No outstanding submission may reference this range.
use super::*;

struct Page {
    handle: u64,
    mapped: bool,
}

pub struct SparseRange<'a, T: XnuAdrenoTransport> {
    backend: &'a mut XnuAdrenoBackend<T>,
    base: u64,
    size: u64,
    page: u64,
    // Allocated only for resident slots, independent of virtual size.
    live: BTreeMap<u64, Page>,
    pending: Option<(NmFenceToken, NmResourceToken)>,
}

impl<T: XnuAdrenoTransport> XnuAdrenoBackend<T> {
    pub fn reserve_sparse(
        &mut self,
        pages: u64,
        page: u64,
    ) -> Result<SparseRange<'_, T>, XnuAdrenoError> {
        if pages == 0 || !matches!(page, 16384 | 65536 | 262144) {
            return Err(XnuAdrenoError::InvalidArgument("invalid sparse extent"));
        }
        let size = pages
            .checked_mul(page)
            .ok_or(XnuAdrenoError::VaSpaceExhausted)?;
        let base = self.alloc_iova(size, page)?;
        Ok(SparseRange {
            backend: self,
            base,
            size,
            page,
            live: BTreeMap::new(),
            pending: None,
        })
    }
}

impl<T: XnuAdrenoTransport> SparseRange<'_, T> {
    pub fn base(&self) -> u64 {
        self.base
    }
    pub fn resident_bytes(&self) -> u64 {
        self.live.values().filter(|page| page.mapped).count() as u64 * self.page
    }

    // Small synchronous transfers for bring-up. Resolve each dword through
    // the reservation so a caller cannot submit a hole or a foreign address.
    fn word_va(&self, offset: u64) -> Result<u64, XnuAdrenoError> {
        if offset % 4 != 0
            || offset >= self.size
            || !self
                .live
                .get(&(offset / self.page))
                .is_some_and(|p| p.mapped)
        {
            return Err(XnuAdrenoError::InvalidArgument("invalid sparse word"));
        }
        Ok(self.base + offset)
    }

    pub fn write_word(&mut self, offset: u64, value: u32) -> Result<(), XnuAdrenoError> {
        self.transfer_word(offset, Some(value)).map(|_| ())
    }

    pub fn read_word(&mut self, offset: u64) -> Result<u32, XnuAdrenoError> {
        self.transfer_word(offset, None)
    }

    fn transfer_word(&mut self, offset: u64, write: Option<u32>) -> Result<u32, XnuAdrenoError> {
        let va = self.word_va(offset)?;
        if self.pending.is_some() || !self.backend.owned_is_coherent() {
            return Err(XnuAdrenoError::InvalidArgument(
                "sparse transfer requires idle coherent storage",
            ));
        }
        let staging = self.backend.allocate_or_import(&ResourceAllocRequest {
            kind: native_metal_schema::ResourceKind::Buffer as u16,
            size_bytes: 16384,
            align_bytes: 16384,
            layout: native_metal_schema::ImageLayout::Linear as u16,
            pixel_format: native_metal_schema::PixelFormat::None as u16,
            width: 16384,
            height: 1,
            stride_bytes: 16384,
            visibility: NmVisibilityContract {
                coherency_mode: CoherencyMode::OwnedCoherent as u32,
                cpu_access_mask: 3,
                gpu_access_mask: 3,
                capability_flags: 0,
            },
            external_handle: None,
        })?;
        let token = staging.token;
        let result = (|| {
            let (ptr, len) = self
                .backend
                .bo_cpu_ptr(token)
                .ok_or(XnuAdrenoError::InvalidBoHandle)?;
            if ptr.is_null() || len < 4 || (ptr as usize) % 4 != 0 {
                return Err(XnuAdrenoError::InvalidBoHandle);
            }
            let local = staging.gpu_addr.va;
            let (src, dst) = if let Some(value) = write {
                // SAFETY: the private staging BO has an aligned CPU mapping
                // and has not been submitted yet.
                unsafe {
                    ptr.cast::<u32>().write_volatile(value);
                }
                self.backend.make_gpu_visible(token)?;
                (local, va)
            } else {
                (va, local)
            };
            // A740 CP_MEM_TO_MEM, one dword, then CP_WAIT_MEM_WRITES.
            // Headers use the parity encoding in freedreno_pm4.h.
            let ib = [
                0x7073_8005,
                0,
                dst as u32,
                (dst >> 32) as u32,
                src as u32,
                (src >> 32) as u32,
                0x7092_8000,
            ];
            let fence = self.backend.submit_ibs(&[&ib], None, 1_000_000_000)?;
            self.pending = Some((fence, token));
            self.complete_transfer()?;
            if let Some(value) = write {
                return Ok(value);
            }
            self.backend.make_cpu_visible(token)?;
            // SAFETY: fence completed and staging is still owned here.
            Ok(unsafe { ptr.cast::<u32>().read_volatile() })
        })();
        if self.pending.is_none() {
            self.backend.free_bo(token)?;
        }
        result
    }

    fn complete_transfer(&mut self) -> Result<(), XnuAdrenoError> {
        if let Some((fence, _)) = self.pending {
            if !self.backend.wait(fence, 1_000_000_000)? {
                return Err(XnuAdrenoError::InvalidArgument(
                    "sparse transfer still pending",
                ));
            }
            self.backend.retire(fence)?;
            self.pending = None;
        }
        Ok(())
    }

    pub fn drain(&mut self) -> Result<(), XnuAdrenoError> {
        if let Some((_, token)) = self.pending {
            self.complete_transfer()?;
            self.backend.free_bo(token)?;
        }
        Ok(())
    }

    pub fn bind(&mut self, slot: u64) -> Result<u64, XnuAdrenoError> {
        self.drain()?;
        if slot >= self.size / self.page || self.live.contains_key(&slot) {
            return Err(XnuAdrenoError::InvalidArgument(
                "invalid or occupied sparse slot",
            ));
        }
        let va = self.base + slot * self.page;
        let alloc = NativeAdrenoAbiBoAlloc {
            bytes: self.page,
            align_log2: self.page.trailing_zeros(),
            contiguous: 0,
        };
        let mut bo = NativeAdrenoAbiBoAllocReply::default();
        self.backend.transport.call_tunnel(
            method::BO_ALLOC,
            as_bytes(&alloc),
            as_bytes_mut(&mut bo),
        )?;
        let coherent = self.backend.owned_is_coherent();
        let map = NativeAdrenoAbiBoMap {
            handle: bo.handle,
            iova: va,
            permissions: map_perm::READ | map_perm::WRITE,
            writeback: u32::from(coherent),
            shareability: if coherent {
                map_perm::SHARE_INNER
            } else {
                map_perm::SHARE_OUTER
            },
            reserved: 0,
        };
        let mut result = NativeAdrenoAbiBoMapReply::default();
        self.live.insert(
            slot,
            Page {
                handle: bo.handle,
                mapped: false,
            },
        );
        let status = self.backend.transport.call_tunnel(
            method::BO_MAP,
            as_bytes(&map),
            as_bytes_mut(&mut result),
        );
        if status.is_err() || result.iova != va {
            // If rollback fails, keep ownership and refuse slot reuse.
            self.unbind(slot)?;
            status?;
            return Err(XnuAdrenoError::AbiMismatch("sparse IOVA mismatch"));
        }
        self.live.get_mut(&slot).unwrap().mapped = true;
        Ok(result.iova)
    }

    pub fn unbind(&mut self, slot: u64) -> Result<(), XnuAdrenoError> {
        self.drain()?;
        let handle = self
            .live
            .get(&slot)
            .ok_or(XnuAdrenoError::InvalidArgument("unbound sparse slot"))?
            .handle;
        self.backend.transport.call_tunnel(
            method::BO_FREE,
            as_bytes(&NativeAdrenoAbiBoFree { handle }),
            &mut [],
        )?;
        self.live.remove(&slot);
        Ok(())
    }
}

impl<T: XnuAdrenoTransport> Drop for SparseRange<'_, T> {
    fn drop(&mut self) {
        // Fail closed on a persistent fence error. Keep the reservation
        // and staging alive until client teardown rather than recycling VA.
        if self.drain().is_err() && self.pending.is_some() {
            return;
        }
        // Return holes immediately. For owned pages only recycle the
        // address after BO_FREE, retaining failed frees in quarantine.
        let mut cursor = self.base;
        for (&slot, page) in &self.live {
            let handle = page.handle;
            let va = self.base + slot * self.page;
            if cursor < va {
                self.backend.iova_alloc.free(cursor, va - cursor);
            }
            self.backend.release_or_quarantine_ib(
                handle,
                None,
                None,
                va,
                self.page,
                self.backend.address_space_generation,
            );
            cursor = va + self.page;
        }
        let end = self.base + self.size;
        if cursor < end {
            self.backend.iova_alloc.free(cursor, end - cursor);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport::MockXnuTransport;
    #[test]
    fn failed_wait_keeps_pages_and_staging_until_retry() {
        let mut device = XnuAdrenoBackend::new(MockXnuTransport::default(), 1).unwrap();
        device.status_epoch_valid = false;
        let before = device.free_iova_bytes();
        {
            let mut pages = device.reserve_sparse(2, 16384).unwrap();
            pages.bind(0).unwrap();
            pages.backend.transport_mut().fail_method = Some(method::WAIT_FENCE);
            assert!(pages.write_word(0, 17).is_err());
            assert!(pages.pending.is_some());
            assert!(pages.unbind(0).is_err());
            assert!(pages.bind(1).is_err());
            assert_eq!(pages.resident_bytes(), 16384);
            pages.backend.transport_mut().fail_method = None;
            pages.unbind(0).unwrap();
            assert!(pages.pending.is_none());
        }
        device.purge_ib_pool();
        assert_eq!(device.free_iova_bytes(), before);
    }

    #[test]
    fn sparse_rebind_and_failure_ownership() {
        let mut device = XnuAdrenoBackend::new(MockXnuTransport::default(), 1).unwrap();
        let before = device.free_iova_bytes();
        assert!(device.reserve_sparse(u64::MAX, 16384).is_err());
        {
            let mut pages = device.reserve_sparse(3, 16384).unwrap();
            let base = pages.base();
            assert_eq!(pages.bind(2).unwrap(), base + 32768);
            assert_eq!(pages.bind(0).unwrap(), base);
            pages.live.get_mut(&0).unwrap().mapped = false;
            assert!(pages.word_va(0).is_err() && pages.bind(0).is_err());
            assert_eq!(pages.resident_bytes(), 16384);
            pages.live.get_mut(&0).unwrap().mapped = true;
            assert_eq!(pages.word_va(16380).unwrap(), base + 16380);
            for offset in [1, 16384, 49152, u64::MAX] {
                assert!(pages.read_word(offset).is_err());
                assert!(pages.write_word(offset, 42).is_err());
            }
            assert!(pages.bind(2).is_err() && pages.bind(3).is_err());
            pages.backend.transport_mut().fail_method = Some(method::BO_FREE);
            assert!(pages.unbind(0).is_err());
            assert!(pages.bind(0).is_err());
            pages.backend.transport_mut().fail_method = Some(method::BO_MAP);
            assert!(pages.bind(1).is_err());
            assert_eq!(pages.resident_bytes(), 32768);
            pages.backend.transport_mut().fail_method = None;
            pages.unbind(0).unwrap();
            assert_eq!(pages.bind(0).unwrap(), base);
        }
        assert_eq!(device.free_iova_bytes(), before);
    }
}
