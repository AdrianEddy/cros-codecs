// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! Property 9 of `ReferencePlanner` (`10-fork-changes.md` section 4.2): zero heap allocations.

#![cfg(feature = "backend")]

use std::alloc::GlobalAlloc;
use std::alloc::Layout;
use std::alloc::System;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use cros_codecs::encoder::plan::PlannerConfig;
use cros_codecs::encoder::plan::ReferencePlanner;

struct CountingAlloc;

static ALLOCS: AtomicUsize = AtomicUsize::new(0);
static DEALLOCS: AtomicUsize = AtomicUsize::new(0);

// SAFETY: delegates directly to `std::alloc::System` while incrementing atomic counters.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        System.alloc(layout)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        DEALLOCS.fetch_add(1, Ordering::Relaxed);
        System.dealloc(ptr, layout)
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

#[test]
fn reference_planner_performs_zero_heap_allocations() {
    ALLOCS.store(0, Ordering::SeqCst);
    DEALLOCS.store(0, Ordering::SeqCst);

    let mut state: u64 = 0x1234_5678_9abc_def0;
    for slots in 2u8..=8 {
        for period in [1u32, 2, 15, 30, 300, u32::MAX] {
            let mut planner =
                ReferencePlanner::new(PlannerConfig { idr_period: period, slots }).unwrap();
            for step in 0..250u64 {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                if step > 0 && state.is_multiple_of(53) {
                    planner.restart();
                }
                let plan = planner.next(step, state.is_multiple_of(19));
                std::hint::black_box(plan);
            }
        }
    }

    let allocs = ALLOCS.load(Ordering::SeqCst);
    let deallocs = DEALLOCS.load(Ordering::SeqCst);
    assert_eq!(allocs, 0, "ReferencePlanner allocated {allocs} times");
    assert_eq!(deallocs, 0, "ReferencePlanner deallocated {deallocs} times");
}
