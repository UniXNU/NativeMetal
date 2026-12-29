// SPDX-License-Identifier: BSD-2-Clause-Patent
//! CPU microbenchmark only. Run the identical example before and after planner changes.
use metal_plan::{ACCESS_READ, ACCESS_WRITE, HazardTracker, MemoryLimits, ResourceRegistry};
use native_metal_schema::{
    ADRENO740_VA_START, CoherencyMode, ImageLayout, NmGpuAddress, NmResourceDescriptor,
    NmResourceToken, PixelFormat, ResourceKind, stage_mask,
};
use std::{hint::black_box, time::Instant};

fn main() {
    let mut reg = ResourceRegistry::new(1, MemoryLimits::default());
    let tokens: Vec<_> = (1..=64)
        .map(|id| {
            let desc = NmResourceDescriptor {
                token: NmResourceToken {
                    id,
                    generation: 1,
                    kind: ResourceKind::Buffer as u16,
                    flags: 0,
                },
                gpu_addr: NmGpuAddress {
                    va: ADRENO740_VA_START + id * 4096,
                    address_space_generation: 1,
                    size_bytes: 4096,
                    align_bytes: 4096,
                    flags: 0,
                },
                visibility: ResourceRegistry::default_visibility_for(
                    CoherencyMode::OwnedCoherent,
                    false,
                ),
                layout: ImageLayout::Linear as u16,
                pixel_format: PixelFormat::None as u16,
                width: 4096,
                height: 1,
                stride_bytes: 4096,
            };
            reg.register_resource(desc, None, None).unwrap()
        })
        .collect();

    for (label, reads, writers) in [
        ("read-only", 16, 0),
        ("desktop", 16, 4),
        ("mixed", 4, 16),
        ("write-only", 0, 32),
        ("same-resource", 1, 1),
    ] {
        let mut tracker = HazardTracker::default();
        let mut times = Vec::new();
        let mut count = 0;
        for round in 0..10 {
            tracker.clear();
            let start = Instant::now();
            let mut barriers = 0;
            let n = 1_000_000 / (reads + usize::from(writers != 0));
            for i in 0..n {
                for &tok in &tokens[..reads] {
                    let req = tracker.record_access(
                        &reg,
                        black_box(tok),
                        stage_mask::FRAGMENT,
                        ACCESS_READ,
                    );
                    barriers += usize::from(black_box(req).is_some());
                }
                if writers != 0 {
                    let slot = if label == "same-resource" {
                        0
                    } else {
                        reads + i % writers
                    };
                    let req = tracker.record_access(
                        &reg,
                        black_box(tokens[slot]),
                        stage_mask::COMPUTE,
                        ACCESS_WRITE,
                    );
                    barriers += usize::from(black_box(req).is_some());
                }
            }
            let elapsed = start.elapsed().as_nanos();
            if round > 0 {
                times.push(elapsed);
                assert_eq!(count, barriers);
            }
            count = barriers;
        }
        times.sort_unstable();
        println!(
            "{label} median_ns={} barriers={count}",
            times[times.len() / 2]
        );
    }
}
