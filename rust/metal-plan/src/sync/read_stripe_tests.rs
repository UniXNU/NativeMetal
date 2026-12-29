// SPDX-License-Identifier: BSD-2-Clause-Patent
use super::*;
use crate::{HeapSubRange, MemoryLimits};
use native_metal_schema::{
    ADRENO740_VA_START, CoherencyMode, ImageLayout, NmGpuAddress, PixelFormat, ResourceKind,
};

#[test]
fn independent_stripes_and_wrap_do_not_revalidate_cached_reads() {
    let mut h = HazardTracker::default();
    let original = h.read_version(7);
    h.ro_cache[2] = (11, 1, 1, 0, 2, ACCESS_READ, original, 7);
    h.invalidate_reads(8);
    assert_eq!(h.read_version(7), original);
    assert_ne!(h.read_version(8), original);
    h.ro_versions[7] = u32::MAX;
    h.invalidate_reads(7);
    assert_eq!(h.ro_versions[7], 0);
    assert_ne!(h.read_version(7), original);
    h.ro_epoch = u64::from(u32::MAX) << 32;
    h.clear();
    assert_eq!(h.read_version(7), original);
    assert_eq!(h.ro_cache[2].6, 0);
}

fn registered_aliases() -> (ResourceRegistry, Vec<NmResourceToken>) {
    let mut registry = ResourceRegistry::new(1, MemoryLimits::default());
    let mut tokens = Vec::new();
    let mut add = |id: u64, parent: Option<usize>, offset: u64, size: u64, range: bool| {
        let parent = parent.map(|i| tokens[i]);
        let va = if let Some(t) = parent {
            RegistryView::Live(&registry)
                .get_descriptor(t)
                .unwrap()
                .gpu_addr
                .va
                + offset
        } else {
            ADRENO740_VA_START + id * 0x100000
        };
        let kind = if id == 811 {
            ResourceKind::Heap
        } else {
            ResourceKind::Buffer
        };
        let descriptor = NmResourceDescriptor {
            token: NmResourceToken {
                id,
                generation: 1,
                kind: kind as u16,
                flags: 0,
            },
            gpu_addr: NmGpuAddress {
                va,
                address_space_generation: 1,
                size_bytes: size,
                align_bytes: 4096,
                flags: 0,
            },
            visibility: ResourceRegistry::default_visibility_for(
                CoherencyMode::OwnedCoherent,
                false,
            ),
            layout: ImageLayout::Linear as u16,
            pixel_format: PixelFormat::None as u16,
            width: size as u32,
            height: 1,
            stride_bytes: size as u32,
        };
        let region = range.then(|| HeapSubRange {
            heap_token: parent.unwrap(),
            offset,
            size,
        });
        tokens.push(
            registry
                .register_resource(descriptor, parent, region)
                .unwrap(),
        );
    };
    let stripe = |id| HazardTracker::domain_slot(id) % HazardTracker::HEAP_STRIPE;
    let collision = (100..4096).find(|&x| stripe(x) == stripe(99)).unwrap();
    // A root, a nested view tree, a colliding root and its own view.
    add(99, None, 0, 262144, false);
    add(2, Some(0), 0, 65536, false);
    add(4, Some(1), 0, 65536, false);
    add(collision, None, 0, 262144, false);
    add(5, Some(3), 0, 65536, false);
    // An entire heap, siblings and nested unranged aliases.
    add(811, None, 0, 262144, false);
    add(7, Some(5), 0, 65536, false);
    add(8, Some(6), 0, 65536, false);
    add(9, Some(5), 0, 65536, false);
    // A range backed by a standalone root crosses both invalidation domains.
    add(10, Some(0), 0, 65536, true);
    for (k, (offset, size)) in [
        (0, 8192),
        (4096, 8192),
        (4096, 0),
        (4096, 0),
        (65536, 32768),
        (0, 131072),
        (12288, 16384),
    ]
    .into_iter()
    .enumerate()
    {
        add(12 + k as u64, Some(5), offset, size, true);
    }
    (registry, tokens)
}

#[test]
fn aliases_and_collisions_match_uncached_accesses() {
    let (r1, tokens) = registered_aliases();
    let (r2, other) = registered_aliases();
    assert_eq!(tokens, other);
    let mut h = HazardTracker::default();
    let mut reference = HazardTracker::default();
    let mut seed = 0x743d29u64;
    for i in 0..100_000 {
        let reg = if (i / 353) % 2 == 0 { &r1 } else { &r2 };
        if i % 2039 == 0 {
            h.clear();
            reference.clear();
        }
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let token = tokens[(seed >> 45) as usize % tokens.len()];
        let access = [
            ACCESS_READ,
            ACCESS_WRITE,
            ACCESS_READ | ACCESS_WRITE,
            ACCESS_EXEC,
        ][(seed >> 10) as usize % 4];
        let stage = 1 << ((seed >> 26) % 5);
        let run = |tracker: &mut HazardTracker| {
            if i % 2 == 0 {
                tracker.seed_alias_domain(
                    reg.registry_id(),
                    reg.domain_epoch(),
                    token,
                    reg.alias_domain(token),
                );
            }
            tracker.record_access_inner(
                RegistryView::Live(reg),
                token,
                stage,
                access,
                (seed >> 31) & 1 == 0,
                ((seed >> 31) & 3) == 0 || ((seed >> 31) & 3) == 3,
            )
        };
        reference.ro_cache.fill((0, 0, 0, 0, 0, 0, 0, 0));
        assert_eq!(run(&mut h), run(&mut reference), "access {i}");
    }
}
