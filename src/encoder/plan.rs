// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! Codec-neutral, pure reference planner for stateless hardware encoders.
//!
//! Pure by design: no I/O, no clock, no logging, no codec syntax, and zero heap allocation.
//! Every [`FramePlan`] is derived solely from the planner's state and inputs, so identical call
//! sequences yield identical plans.

use arrayvec::ArrayVec;

/// Coding kind of a planned frame.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FrameKind {
    Idr,
    P,
}

/// Index of a reconstructed-picture slot in the encoder's DPB.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct RefSlot(pub u8);

/// Per-frame reference and storage plan produced by [`ReferencePlanner::next`].
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct FramePlan {
    /// Display order, passed through unchanged from the caller.
    pub display: u64,
    /// Coding order since the numbering began (0 on the first frame after `new` or `restart`).
    pub coding: u64,
    /// Whether this frame is an IDR or a P frame.
    pub kind: FrameKind,
    /// Reconstructed slots this frame predicts from; empty for an IDR.
    pub refs: ArrayVec<RefSlot, 8>,
    /// Reconstructed slot where this frame's reconstruction is stored.
    pub store: Option<RefSlot>,
}

/// Configuration for [`ReferencePlanner`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PlannerConfig {
    /// Frames from one IDR to the next, at least 1; `u32::MAX` means only when forced.
    pub idr_period: u32,
    /// Number of reconstructed-picture slots, at least 2 (one to read and one to write).
    pub slots: u8,
}

/// Errors returned by [`ReferencePlanner::new`].
#[derive(Clone, Copy, PartialEq, Eq, Debug, thiserror::Error)]
pub enum PlanError {
    #[error("the IDR period is 0")]
    NoPeriod,
    #[error("{0} slots: at least 2 are needed, one to read and one to write")]
    TooFewSlots(u8),
}

/// Pure low-delay reference planner (one reference, no reordering).
#[derive(Clone, Debug)]
pub struct ReferencePlanner {
    config: PlannerConfig,
    /// Frames since the last IDR (0 on the IDR itself, incremented after returning the plan).
    n: u32,
    /// Coding order since `new` or `restart`.
    coding: u64,
    /// Slot written by the immediately preceding frame, or `None` before the first frame.
    last: Option<RefSlot>,
}

impl ReferencePlanner {
    /// Creates a new planner. Refuses `idr_period == 0` or `slots < 2`.
    pub fn new(config: PlannerConfig) -> Result<Self, PlanError> {
        if config.idr_period == 0 {
            return Err(PlanError::NoPeriod);
        }
        if config.slots < 2 {
            return Err(PlanError::TooFewSlots(config.slots));
        }
        Ok(Self { config, n: 0, coding: 0, last: None })
    }

    /// Plans the next frame in coding order.
    pub fn next(&mut self, display: u64, force_idr: bool) -> FramePlan {
        let mut refs = ArrayVec::new();
        let kind = match self.last {
            None => {
                self.n = 0;
                FrameKind::Idr
            }
            Some(_)
                if force_idr
                    || (self.config.idr_period != u32::MAX
                        && self.n == self.config.idr_period) =>
            {
                self.n = 0;
                FrameKind::Idr
            }
            Some(prev) => {
                refs.push(prev);
                FrameKind::P
            }
        };

        let slot = RefSlot((self.coding % u64::from(self.config.slots)) as u8);
        self.last = Some(slot);

        let plan = FramePlan { display, coding: self.coding, kind, refs, store: Some(slot) };

        self.n = self.n.saturating_add(1);
        self.coding += 1;

        plan
    }

    /// Resets the planner so the next frame is an IDR with `coding == 0`.
    pub fn restart(&mut self) {
        self.last = None;
        self.n = 0;
        self.coding = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic xorshift64* PRNG for repeatable property checks with zero dependencies.
    struct Rng(u64);

    impl Rng {
        fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_f491_4f6c_dd1d)
        }

        fn gen_range(&mut self, low: u64, high_inclusive: u64) -> u64 {
            low + self.next_u64() % (high_inclusive - low + 1)
        }

        fn chance(&mut self, num: u64, den: u64) -> bool {
            self.next_u64() % den < num
        }
    }

    /// Small model decoder remembering what each reconstructed slot holds to verify
    /// properties 2, 3, and 7.
    struct ModelDecoder {
        /// Epoch (IDR generation) and coding number stored in each slot.
        slots: Vec<Option<(u64, u64)>>,
        /// Current IDR epoch (incremented on every IDR).
        epoch: u64,
        /// Coding number of the immediately preceding frame, if any since restart.
        prev_coding: Option<u64>,
    }

    impl ModelDecoder {
        fn new(num_slots: u8) -> Self {
            Self { slots: vec![None; usize::from(num_slots)], epoch: 0, prev_coding: None }
        }

        fn restart(&mut self) {
            self.slots.fill(None);
            self.epoch += 1;
            self.prev_coding = None;
        }

        fn decode(&mut self, plan: &FramePlan) {
            let store = plan.store.expect("first version always stores reconstruction");
            assert!(usize::from(store.0) < self.slots.len(), "store slot out of range");

            // Property 3: store is never one of refs.
            assert!(
                !plan.refs.contains(&store),
                "frame {} overwrites referenced slot {:?}",
                plan.coding,
                store
            );

            match plan.kind {
                FrameKind::Idr => {
                    // Property 2 (IDR): no references.
                    assert!(plan.refs.is_empty(), "IDR must have empty refs");
                    self.epoch += 1;
                }
                FrameKind::P => {
                    // Property 2 (P): exactly one reference, and it is the frame before it.
                    assert_eq!(plan.refs.len(), 1, "P frame must have exactly 1 ref");
                    let r = plan.refs[0];
                    let entry = self.slots[usize::from(r.0)]
                        .expect("P frame references an unwritten slot");
                    // Property 7: referenced slot was written after the last IDR and not
                    // overwritten since.
                    assert_eq!(
                        entry.0, self.epoch,
                        "referenced slot {:?} was written before the last IDR",
                        r
                    );
                    assert_eq!(
                        Some(entry.1),
                        self.prev_coding,
                        "P frame {} must reference immediately preceding frame {:?}, got {}",
                        plan.coding,
                        self.prev_coding,
                        entry.1
                    );
                }
            }

            self.slots[usize::from(store.0)] = Some((self.epoch, plan.coding));
            self.prev_coding = Some(plan.coding);
        }
    }

    #[test]
    fn config_validation() {
        assert_eq!(
            ReferencePlanner::new(PlannerConfig { idr_period: 0, slots: 2 }).unwrap_err(),
            PlanError::NoPeriod
        );
        assert_eq!(
            ReferencePlanner::new(PlannerConfig { idr_period: 30, slots: 0 }).unwrap_err(),
            PlanError::TooFewSlots(0)
        );
        assert_eq!(
            ReferencePlanner::new(PlannerConfig { idr_period: 30, slots: 1 }).unwrap_err(),
            PlanError::TooFewSlots(1)
        );
        assert!(ReferencePlanner::new(PlannerConfig { idr_period: 1, slots: 2 }).is_ok());
        assert!(ReferencePlanner::new(PlannerConfig { idr_period: u32::MAX, slots: 8 }).is_ok());
    }

    #[test]
    fn property_1_through_8_random_sequences() {
        let mut rng = Rng::new(0x9e37_79b9_7f4a_7c15);

        for trial in 0..200u64 {
            let idr_period = match trial {
                0 => 1,
                1 => 2,
                2 => 30,
                3 => 300,
                4 => u32::MAX,
                _ => rng.gen_range(1, 300) as u32,
            };
            let slots = if trial < 7 { (2 + (trial % 7)) as u8 } else { rng.gen_range(2, 8) as u8 };

            let config = PlannerConfig { idr_period, slots };
            let mut planner_a = ReferencePlanner::new(config).unwrap();
            let mut planner_b = ReferencePlanner::new(config).unwrap();
            let mut model = ModelDecoder::new(slots);

            let mut expect_first = true;
            let mut expected_coding = 0u64;
            let mut since_idr: u64 = 0;

            for step in 0..400u64 {
                // Occasional restart (Property 1).
                if step > 0 && rng.chance(1, 60) {
                    planner_a.restart();
                    planner_b.restart();
                    model.restart();
                    expect_first = true;
                    expected_coding = 0;
                    since_idr = 0;
                }

                let display = step * 1000 + trial;
                // Test both unforced stretches and random forced IDRs.
                let force_idr = if trial % 3 == 0 { false } else { rng.chance(1, 17) };

                let plan_a = planner_a.next(display, force_idr);
                let plan_b = planner_b.next(display, force_idr);

                // Property 8: deterministic — same calls yield identical plans.
                assert_eq!(plan_a, plan_b);

                // Property 6: display passes through unchanged; coding grows by 1 per frame.
                assert_eq!(plan_a.display, display);
                assert_eq!(plan_a.coding, expected_coding);

                if expect_first {
                    // Property 1: first plan after new/restart is IDR with coding 0.
                    assert_eq!(plan_a.kind, FrameKind::Idr);
                    assert_eq!(plan_a.coding, 0);
                    expect_first = false;
                    since_idr = 0;
                } else {
                    since_idr += 1;
                    // Property 4 & 5: two IDRs are at most idr_period apart, exactly idr_period
                    // when not forced, and a forced IDR begins a new period.
                    let must_be_idr = force_idr
                        || (idr_period != u32::MAX && since_idr == u64::from(idr_period));
                    if must_be_idr {
                        assert_eq!(plan_a.kind, FrameKind::Idr);
                        since_idr = 0;
                    } else {
                        assert_eq!(plan_a.kind, FrameKind::P);
                        assert!(since_idr < u64::from(idr_period));
                    }
                }

                // Properties 2, 3, 7 verified by the model decoder.
                model.decode(&plan_a);

                expected_coding += 1;
            }
        }
    }

    #[test]
    fn forced_idr_restarts_period_exactly() {
        let mut planner = ReferencePlanner::new(PlannerConfig { idr_period: 5, slots: 2 }).unwrap();
        // 0: IDR (initial)
        assert_eq!(planner.next(0, false).kind, FrameKind::Idr);
        // 1: P
        assert_eq!(planner.next(1, false).kind, FrameKind::P);
        // 2: forced IDR -> starts new period of 5
        assert_eq!(planner.next(2, true).kind, FrameKind::Idr);
        // 3, 4, 5, 6: P (distances 1, 2, 3, 4 from forced IDR)
        for d in 3..=6 {
            assert_eq!(planner.next(d, false).kind, FrameKind::P);
        }
        // 7: IDR (distance 5 from forced IDR)
        assert_eq!(planner.next(7, false).kind, FrameKind::Idr);
    }

    #[test]
    fn unforced_idr_period_exact_across_periods_1_to_300() {
        for period in [1u32, 2, 3, 15, 30, 60, 120, 300] {
            for slots in 2u8..=8 {
                let mut planner =
                    ReferencePlanner::new(PlannerConfig { idr_period: period, slots }).unwrap();
                let mut model = ModelDecoder::new(slots);
                let total = u64::from(period) * 3 + 1;
                for i in 0..total {
                    let plan = planner.next(i, false);
                    model.decode(&plan);
                    let expected_kind =
                        if i % u64::from(period) == 0 { FrameKind::Idr } else { FrameKind::P };
                    assert_eq!(plan.kind, expected_kind);
                }
            }
        }
    }

    #[test]
    fn max_period_never_emits_spontaneous_idr() {
        let mut planner =
            ReferencePlanner::new(PlannerConfig { idr_period: u32::MAX, slots: 2 }).unwrap();
        let mut model = ModelDecoder::new(2);
        let p0 = planner.next(0, false);
        assert_eq!(p0.kind, FrameKind::Idr);
        model.decode(&p0);
        for i in 1..2000u64 {
            let p = planner.next(i, false);
            assert_eq!(p.kind, FrameKind::P);
            model.decode(&p);
        }

        // Jump counter directly near u32::MAX to verify force-only mode neither emits an
        // unsolicited IDR at n == u32::MAX nor overflows on subsequent frames.
        planner.n = u32::MAX - 2;
        for step in 0..8u64 {
            let p = planner.next(2000 + step, false);
            assert_eq!(p.kind, FrameKind::P);
            model.decode(&p);
        }
        assert_eq!(planner.n, u32::MAX);

        // Explicit force_idr still works after saturation and resets n.
        let forced = planner.next(2008, true);
        assert_eq!(forced.kind, FrameKind::Idr);
        model.decode(&forced);
        assert_eq!(planner.n, 1);

        let after = planner.next(2009, false);
        assert_eq!(after.kind, FrameKind::P);
        model.decode(&after);
    }
}
