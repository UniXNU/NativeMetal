// SPDX-License-Identifier: BSD-2-Clause-Patent
use core::mem::{align_of, offset_of, size_of};

use crate::resource::NmResourceToken;

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FenceOpKind {
    Invalid = 0,
    Wait = 1,
    Signal = 2,
    MemoryBarrier = 3,
    EventSignal = 4,
    EventWait = 5,
}

pub mod stage_mask {
    pub const TOP_OF_PIPE: u32 = 1 << 0;
    pub const VERTEX: u32 = 1 << 1;
    pub const FRAGMENT: u32 = 1 << 2;
    pub const COMPUTE: u32 = 1 << 3;
    pub const BLIT: u32 = 1 << 4;
    pub const COLOR_OUTPUT: u32 = 1 << 5;
    pub const DEPTH_STENCIL: u32 = 1 << 6;
    pub const HOST: u32 = 1 << 7;
    pub const ALL_COMMANDS: u32 = 0xFF;
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NmFenceToken {
    pub backend_kind: u32,
    pub ctx_id: u32,
    pub generation: u64,
    pub value: u64,
}

impl NmFenceToken {
    pub const fn new(backend_kind: u32, ctx_id: u32, generation: u64, value: u64) -> Self {
        Self {
            backend_kind,
            ctx_id,
            generation,
            value,
        }
    }

    pub const fn same_domain(&self, other: &Self) -> bool {
        self.backend_kind == other.backend_kind
            && self.ctx_id == other.ctx_id
            && self.generation == other.generation
    }

    pub const fn is_reached_by(&self, completed: &Self) -> bool {
        self.same_domain(completed) && completed.value >= self.value
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NmFenceDependency {
    pub token: NmFenceToken,
    pub op_kind: u32,
    pub stage_mask: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NmRetireRecord {
    pub fence: NmFenceToken,
    pub resource_token: NmResourceToken,
}

const _: () = {
    assert!(size_of::<NmFenceToken>() == 24);
    assert!(align_of::<NmFenceToken>() == 8);
    assert!(offset_of!(NmFenceToken, backend_kind) == 0);
    assert!(offset_of!(NmFenceToken, ctx_id) == 4);
    assert!(offset_of!(NmFenceToken, generation) == 8);
    assert!(offset_of!(NmFenceToken, value) == 16);

    assert!(size_of::<NmFenceDependency>() == 32);
    assert!(align_of::<NmFenceDependency>() == 8);
    assert!(offset_of!(NmFenceDependency, token) == 0);
    assert!(offset_of!(NmFenceDependency, op_kind) == 24);
    assert!(offset_of!(NmFenceDependency, stage_mask) == 28);

    assert!(size_of::<NmRetireRecord>() == 40);
    assert!(align_of::<NmRetireRecord>() == 8);
    assert!(offset_of!(NmRetireRecord, fence) == 0);
    assert!(offset_of!(NmRetireRecord, resource_token) == 24);
};
