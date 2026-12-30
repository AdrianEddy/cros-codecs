// Copyright 2024 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

use std::collections::VecDeque;
use std::rc::Rc;

use crate::encoder::plan::FrameKind;
use crate::encoder::plan::FramePlan;
use crate::encoder::plan::PlannerConfig;
use crate::encoder::plan::RefSlot;
use crate::encoder::plan::ReferencePlanner;
use crate::encoder::stateless::Predictor;
use crate::encoder::EncodeError;
use crate::encoder::EncodeResult;
use crate::encoder::FrameMetadata;
use crate::encoder::RateControl;
use crate::encoder::Tunings;

/// Number of reconstructed-picture slots managed by [`ReferencePlanner`] for [`LowDelay`].
const PLANNER_SLOTS: usize = 2;

/// Implementation of [`LowDelay`] prediction structure. See [`LowDelay`] for details.
///
/// [`LowDelay`]: crate::encoder::PredictionStructure::LowDelay
pub(crate) struct LowDelay<Picture, Reference, Delegate, Request> {
    /// Pending frames for encoding
    pub(super) queue: VecDeque<(Picture, FrameMetadata)>,

    /// Available frames for references (retained for multi-reference direct injection tests and
    /// direct delegate unit tests; [`Self::slot_refs`] is authoritative in normal single-reference
    /// operation).
    pub(super) references: VecDeque<Rc<Reference>>,

    /// Current frame counter within the GOP (modulo [`Self::limit`], and reset to 0 on H.264
    /// forced IDRs).
    pub(super) counter: usize,

    /// Monotonic count of committed frame requests, independent of GOP `counter` wraps or resets.
    pub(super) frame_ordinal: u64,

    /// The number of frames between intra frames
    pub(super) limit: u16,

    /// Codec specific delegate. Holds codec specific state. Is also used to differentiate
    /// [`LowDelay`] implementations between codecs.
    pub(super) delegate: Delegate,

    /// Currently set tunings for the stream
    pub(super) tunings: Tunings,

    /// Pending [`Tunings`] to be applied with the [`Self::frame_ordinal`] when to set them.
    /// In this way we ensure that the requested frames prior to a tuning request are encoded using
    /// previous tunings, even across GOP counter wraps or forced-IDR resets.
    pub(super) tunings_queue: VecDeque<(u64, Tunings)>,

    /// Pure reference planner driving IDR/P frame decisions and reference-slot tracking.
    ///
    /// Configured with `idr_period = u32::MAX` so each codec preserves its historical GOP-grid
    /// behaviour on forced keyframes: H.264 resets `counter` to 0 on a forced IDR, whereas HEVC
    /// and AV1 let the old grid counter keep running.
    pub(super) planner: ReferencePlanner,

    /// Active [`FramePlan`] for the request currently being built by the delegate, if any.
    pub(super) current_plan: Option<FramePlan>,

    /// Reconstructed picture held in each [`ReferencePlanner`] slot.
    pub(super) slot_refs: [Option<Rc<Reference>>; PLANNER_SLOTS],

    /// Store slots of emitted requests awaiting their [`Predictor::reconstructed`] callback, in
    /// submission order. `None` marks an in-flight request superseded by a subsequent IDR whose
    /// delayed reconstruction must be discarded on arrival to keep FIFO alignment with
    /// `StatelessEncoder::recon_queue`.
    pub(super) pending_store_slots: VecDeque<Option<RefSlot>>,

    pub(super) _phantom: std::marker::PhantomData<Request>,
}

impl<Picture, Reference, Delegate, Request> LowDelay<Picture, Reference, Delegate, Request> {
    pub(super) fn with_delegate(delegate: Delegate, limit: u16, tunings: Tunings) -> Self {
        let planner = ReferencePlanner::new(PlannerConfig {
            idr_period: u32::MAX,
            slots: PLANNER_SLOTS as u8,
        })
        .expect("LowDelay planner config is statically valid");
        Self {
            queue: Default::default(),
            references: Default::default(),
            counter: 0,
            frame_ordinal: 0,
            limit,
            delegate,
            tunings,
            tunings_queue: Default::default(),
            planner,
            current_plan: None,
            slot_refs: std::array::from_fn(|_| None),
            pending_store_slots: Default::default(),
            _phantom: std::marker::PhantomData,
        }
    }

    /// Returns true if every slot required by `plan.refs` is populated in [`Self::slot_refs`].
    fn plan_refs_ready(&self, plan: &FramePlan) -> bool {
        plan.refs.iter().all(|slot| self.slot_refs[usize::from(slot.0)].is_some())
    }

    /// Resolves the reference slots listed in `plan` against [`Self::slot_refs`].
    fn resolve_plan_refs(&self, plan: &FramePlan) -> Vec<Rc<Reference>> {
        let resolved: Vec<Rc<Reference>> = plan
            .refs
            .iter()
            .filter_map(|slot| self.slot_refs[usize::from(slot.0)].clone())
            .collect();
        debug_assert_eq!(
            resolved.len(),
            plan.refs.len(),
            "ReferencePlanner planned slots {:?} must all be populated in slot_refs",
            plan.refs
        );
        resolved
    }

    /// Reference list for H.264 P frames.
    ///
    /// Authoritatively resolves [`ReferencePlanner`]'s planned slot reference in normal
    /// single-reference operation (never silently falling back to a stale `self.references`
    /// entry), while preserving every reference held by `self.references` (newest first) when more
    /// than one reconstructed picture is queued or when invoked directly in unit tests.
    pub(super) fn planned_refs_all(&self) -> Vec<Rc<Reference>> {
        if self.references.len() > 1 {
            return self.references.iter().rev().cloned().collect();
        }
        match self.current_plan.as_ref() {
            Some(plan) => self.resolve_plan_refs(plan),
            None => self.references.iter().rev().cloned().collect(),
        }
    }

    /// Planned single reference for HEVC P frames.
    ///
    /// Authoritatively resolves [`Self::slot_refs`] in normal single-reference operation; uses the
    /// newest queued reference only when multiple reconstructed pictures are queued or when
    /// invoked directly in unit tests.
    pub(super) fn planned_ref_newest(&self) -> Option<Rc<Reference>> {
        if self.references.len() > 1 {
            return self.references.back().cloned();
        }
        match self.current_plan.as_ref() {
            Some(plan) => self.resolve_plan_refs(plan).into_iter().next(),
            None => self.references.back().cloned(),
        }
    }

    /// Planned single reference for AV1 and VP9 inter frames.
    ///
    /// Authoritatively resolves [`Self::slot_refs`] in normal single-reference operation; uses the
    /// oldest queued reference only when multiple reconstructed pictures are queued or when
    /// invoked directly in unit tests.
    pub(super) fn planned_ref_oldest(&self) -> Option<Rc<Reference>> {
        if self.references.len() > 1 {
            return self.references.front().cloned();
        }
        match self.current_plan.as_ref() {
            Some(plan) => self.resolve_plan_refs(plan).into_iter().next(),
            None => self.references.front().cloned(),
        }
    }
}

/// Helper trait enabling forcing [`LowDelay`] to implement codec specific functions.
pub(crate) trait LowDelayDelegate<Picture, Reference, Request> {
    /// Creates keyframe or IDR request for the codec backend
    fn request_keyframe(
        &mut self,
        input: Picture,
        input_meta: FrameMetadata,
        idr: bool,
    ) -> EncodeResult<Request>;

    /// Creates interframe request for the codec backend
    fn request_interframe(
        &mut self,
        input: Picture,
        input_meta: FrameMetadata,
    ) -> EncodeResult<Request>;

    /// Checks if the `_tunings` can be applied
    fn try_tunings(&self, _tunings: &Tunings) -> EncodeResult<()> {
        Err(EncodeError::Unsupported)
    }

    /// Applies `_tunings`
    fn apply_tunings(&mut self, _tunings: &Tunings) -> EncodeResult<()> {
        Err(EncodeError::Unsupported)
    }
}

impl<Picture, Reference, Delegate, Request> LowDelay<Picture, Reference, Delegate, Request>
where
    Self: LowDelayDelegate<Picture, Reference, Request>,
{
    fn pop_tunings(&mut self) -> EncodeResult<()> {
        while let Some((when_ordinal, _)) = self.tunings_queue.front() {
            if self.frame_ordinal < *when_ordinal {
                log::trace!(
                    "Pending tuning skipped frame_ordinal={} scheduled={}",
                    self.frame_ordinal,
                    when_ordinal
                );
                break;
            }

            // Apply before popping so a failed `apply_tunings` leaves `tunings_queue` intact.
            let tunings = self.tunings_queue.front().unwrap().1.clone();
            log::info!("Applying tuning {tunings:?}");
            self.apply_tunings(&tunings)?;
            self.tunings_queue.pop_front();
            self.tunings = tunings;
        }

        Ok(())
    }

    fn next_request(&mut self) -> EncodeResult<Vec<Request>> {
        log::trace!("Pending frames in the queue: {}", self.queue.len());

        if self.queue.is_empty() {
            return Ok(Vec::new());
        }

        self.pop_tunings()?;

        let Some((input, meta)) = self.queue.pop_front() else {
            return Ok(Vec::new());
        };

        let regular_keyframe = self.counter == 0;
        let force_idr = regular_keyframe || meta.force_keyframe;

        let prev_planner = self.planner.clone();
        let plan = self.planner.next(meta.timestamp, force_idr);

        if plan.kind == FrameKind::P && !self.plan_refs_ready(&plan) {
            log::trace!("Awaiting more reconstructed frames");
            // Planned reference slot is not reconstructed yet.
            self.planner = prev_planner;
            self.queue.push_front((input, meta));
            return Ok(Vec::new());
        }

        self.current_plan = Some(plan.clone());

        let request = match plan.kind {
            FrameKind::Idr => {
                log::trace!("Requesting keyframe/IDR for timestamp={}", meta.timestamp);
                let result = self.request_keyframe(input, meta, regular_keyframe);
                self.current_plan = None;
                let request = match result {
                    Ok(request) => request,
                    Err(err) => {
                        self.planner = prev_planner;
                        return Err(err);
                    }
                };

                // Commit reference/slot/FIFO state only after `request_keyframe` succeeds.
                // TODO: Maybe don't clear references on just keyframe (!= IDR)
                self.references.clear();
                self.slot_refs.fill(None);

                // Invalidate in-flight pending slots in-place instead of clearing, preserving
                // 1-to-1 FIFO alignment with `StatelessEncoder::recon_queue` so obsolete pre-IDR
                // reconstructions are discarded on arrival rather than written into this IDR's
                // slot.
                for slot in &mut self.pending_store_slots {
                    *slot = None;
                }
                self.pending_store_slots.push_back(plan.store);

                request
            }
            FrameKind::P => {
                log::trace!("Requesting interframe for timestamp={}", meta.timestamp);
                let result = self.request_interframe(input, meta);
                self.current_plan = None;
                let request = match result {
                    Ok(request) => request,
                    Err(err) => {
                        self.planner = prev_planner;
                        return Err(err);
                    }
                };

                // Centralize reference cleanup after interframe emission so no Rc<Reference>
                // lingers in either `slot_refs` or `references`.
                self.slot_refs.fill(None);
                self.references.clear();
                self.pending_store_slots.push_back(plan.store);

                request
            }
        };

        self.counter = self.counter.wrapping_add(1) % (self.limit as usize);
        self.frame_ordinal += 1;

        Ok(vec![request])
    }
}

impl<Picture, Reference, Delegate, Request> Predictor<Picture, Reference, Request>
    for LowDelay<Picture, Reference, Delegate, Request>
where
    Self: LowDelayDelegate<Picture, Reference, Request>,
{
    fn new_frame(
        &mut self,
        input: Picture,
        frame_metadata: FrameMetadata,
    ) -> EncodeResult<Vec<Request>> {
        log::trace!("New frame added to queue timestamp={}", frame_metadata.timestamp);
        // Add new frame in the request queue and request new encoding if possible
        self.queue.push_back((input, frame_metadata));
        self.next_request()
    }

    fn reconstructed(&mut self, reference: Reference) -> EncodeResult<Vec<Request>> {
        log::trace!("A frame was reconstructed");
        match self.pending_store_slots.pop_front() {
            Some(Some(slot)) => {
                let rc = Rc::new(reference);
                self.slot_refs[usize::from(slot.0)] = Some(Rc::clone(&rc));
                self.references.push_back(rc);
                self.next_request()
            }
            Some(None) => {
                // Obsolete pre-IDR (or non-stored) reconstruction: drop immediately to free the
                // backend surface without polluting `slot_refs` or `references`.
                drop(reference);
                Ok(Vec::new())
            }
            None => {
                // Direct unit-test injection with no matching pending request.
                let rc = Rc::new(reference);
                self.references.push_back(rc);
                self.next_request()
            }
        }
    }

    fn cancel_pending_recons(&mut self, count: usize) {
        for _ in 0..count {
            self.pending_store_slots.pop_back();
        }
    }

    fn tune(&mut self, tunings: Tunings) -> EncodeResult<()> {
        log::trace!("Tuning requested with {tunings:?}");
        if !RateControl::is_same_variant(&self.tunings.rate_control, &tunings.rate_control) {
            // TODO(bgrzesik): consider enabling switching between RateControl variants
            log::error!("Changing RateControl variant is not supported at the moment");
            return Err(EncodeError::Unsupported);
        }

        // Reject invariant-violating parameters (e.g. VBR peak below average)
        // before the tunings are queued for the backend.
        tunings.rate_control.validate()?;

        // Check if the tunings are or will be the same, in such case we skip.
        let skip = match self.tunings_queue.back() {
            Some((_, preceding_tunings)) if preceding_tunings == &tunings => true,
            None if self.tunings == tunings => true,
            _ => false,
        };

        if skip {
            log::debug!("Tuning skipped, the requested values are the same.");
            return Ok(());
        }

        // Check if applying tunings will succeed.
        self.try_tunings(&tunings)?;

        let when_ordinal = self.frame_ordinal + self.queue.len() as u64;
        self.tunings_queue.push_back((when_ordinal, tunings));

        Ok(())
    }

    fn drain(&mut self) -> EncodeResult<Vec<Request>> {
        // [`LowDelay`] will not hold any frames, therefore the drain function shall never be called.
        Err(EncodeError::InvalidInternalState)
    }
}

#[cfg(test)]
mod tests {
    use crate::Fourcc;

    use super::*;

    #[derive(Debug, PartialEq, Eq)]
    enum MockRequest {
        KeyFrameRequest(u32, Tunings),
        InterframerRequest(u32, Tunings),
    }

    struct MockDelegate;

    impl LowDelayDelegate<u32, u32, MockRequest> for LowDelay<u32, u32, MockDelegate, MockRequest> {
        fn request_interframe(
            &mut self,
            input: u32,
            _input_meta: FrameMetadata,
        ) -> EncodeResult<MockRequest> {
            Ok(MockRequest::InterframerRequest(input, self.tunings.clone()))
        }

        fn request_keyframe(
            &mut self,
            input: u32,
            _input_meta: FrameMetadata,
            _idr: bool,
        ) -> EncodeResult<MockRequest> {
            Ok(MockRequest::KeyFrameRequest(input, self.tunings.clone()))
        }

        fn try_tunings(&self, _tunings: &Tunings) -> EncodeResult<()> {
            Ok(())
        }

        fn apply_tunings(&mut self, _tunings: &Tunings) -> EncodeResult<()> {
            Ok(())
        }
    }

    fn dummy_frame_meta(timestamp: u64, force_keyframe: bool) -> FrameMetadata {
        FrameMetadata {
            timestamp,
            layout: crate::FrameLayout {
                format: (Fourcc::from(b"NV12"), 0),
                size: crate::Resolution { width: 0, height: 0 },
                planes: vec![],
            },
            force_keyframe,
        }
    }

    /// This test ensures that Tunings change applies to only frames following the change
    #[test]
    fn test_tuning_delay() {
        let _ = env_logger::try_init();

        let tunings_prev = Tunings { framerate: 1, ..Default::default() };

        let mut predictor: LowDelay<u32, u32, MockDelegate, MockRequest> =
            LowDelay::with_delegate(MockDelegate, 1028, tunings_prev.clone());

        let mut requests = Vec::new();

        requests.extend(predictor.new_frame(0, dummy_frame_meta(0, false)).unwrap());
        requests.extend(predictor.new_frame(1, dummy_frame_meta(1, false)).unwrap());
        requests.extend(predictor.new_frame(2, dummy_frame_meta(2, false)).unwrap());
        requests.extend(predictor.new_frame(3, dummy_frame_meta(3, false)).unwrap());

        let tunings_next = Tunings { framerate: 2, ..Default::default() };

        predictor.tune(tunings_next.clone()).unwrap();

        assert_eq!(predictor.tunings, tunings_prev);

        requests.extend(predictor.new_frame(4, dummy_frame_meta(4, false)).unwrap());

        requests.extend(predictor.reconstructed(0).unwrap());
        requests.extend(predictor.reconstructed(1).unwrap());
        requests.extend(predictor.reconstructed(2).unwrap());

        assert_eq!(predictor.tunings, tunings_prev);
        requests.extend(predictor.reconstructed(3).unwrap());

        assert_eq!(predictor.tunings, tunings_next);
        requests.extend(predictor.reconstructed(4).unwrap());

        assert_eq!(
            requests,
            vec![
                MockRequest::KeyFrameRequest(0, tunings_prev.clone()),
                MockRequest::InterframerRequest(1, tunings_prev.clone()),
                MockRequest::InterframerRequest(2, tunings_prev.clone()),
                MockRequest::InterframerRequest(3, tunings_prev.clone()),
                MockRequest::InterframerRequest(4, tunings_next.clone()),
            ]
        );
    }

    #[test]
    fn test_keyframes() {
        const FRAME_COUNT: u32 = 1028;
        const IDR_PERIOD: u16 = 37;
        const KEYFRAME_REQUEST_PERIOD: u32 = 31;

        let _ = env_logger::try_init();

        let tunings = Tunings::default();
        let mut predictor: LowDelay<u32, u32, MockDelegate, MockRequest> =
            LowDelay::with_delegate(MockDelegate, IDR_PERIOD, tunings.clone());

        let mut requests = Vec::new();

        for i in 0..FRAME_COUNT {
            let keyframe = i % KEYFRAME_REQUEST_PERIOD == 0;
            requests.extend(predictor.new_frame(i, dummy_frame_meta(i as u64, keyframe)).unwrap());
        }

        for i in 0..FRAME_COUNT {
            requests.extend(predictor.reconstructed(i).unwrap());
        }

        let mut expected = Vec::new();
        for i in 0..FRAME_COUNT {
            if (i % IDR_PERIOD as u32 == 0) || (i % KEYFRAME_REQUEST_PERIOD) == 0 {
                expected.push(MockRequest::KeyFrameRequest(i, tunings.clone()));
            } else {
                expected.push(MockRequest::InterframerRequest(i, tunings.clone()));
            }
        }

        assert_eq!(requests, expected);
    }

    #[test]
    fn test_planner_drives_slot_refs_without_leaking_handles() {
        let mut predictor: LowDelay<u32, u32, MockDelegate, MockRequest> =
            LowDelay::with_delegate(MockDelegate, 4, Tunings::default());

        // Frame 0: IDR -> slot 0 pending, no slots held.
        let r0 = predictor.new_frame(0, dummy_frame_meta(0, false)).unwrap();
        assert_eq!(r0.len(), 1);
        assert!(predictor.slot_refs.iter().all(Option::is_none));
        assert!(predictor.current_plan.is_none());

        // Frame 1 queued before reconstruction -> still waits, planner does not advance.
        assert!(predictor.new_frame(1, dummy_frame_meta(1, false)).unwrap().is_empty());

        // Reconstructing frame 0 populates slot 0, immediately unblocks frame 1 (which reads
        // slot 0 and clears it so no extra Rc<Reference> lingers after emission).
        let r1 = predictor.reconstructed(100).unwrap();
        assert_eq!(r1.len(), 1);
        assert!(predictor.slot_refs.iter().all(Option::is_none));
        assert!(predictor.current_plan.is_none());

        // Reconstructing frame 1 while no frame is queued holds the handle in slot 1; a forced
        // keyframe clears both references and slot_refs immediately.
        assert!(predictor.reconstructed(101).unwrap().is_empty());
        assert!(predictor.slot_refs[1].is_some());
        let r2 = predictor.new_frame(2, dummy_frame_meta(2, true)).unwrap();
        assert_eq!(r2.len(), 1);
        assert!(predictor.slot_refs.iter().all(Option::is_none));
        assert!(predictor.references.is_empty());
    }

    #[derive(Debug, PartialEq, Eq)]
    enum TrackedRequest {
        KeyFrame(u32, Tunings),
        InterFrame(u32, Option<u32>, Tunings),
    }

    /// Reference wrapper that records drops so tests can prove obsolete pre-IDR reconstructions
    /// are freed immediately without touching `slot_refs` or `references`.
    struct TrackedRef {
        id: u32,
        dropped: Rc<std::cell::RefCell<Vec<u32>>>,
    }

    impl Drop for TrackedRef {
        fn drop(&mut self) {
            self.dropped.borrow_mut().push(self.id);
        }
    }

    struct ConfigurableDelegate {
        fail_keyframe: bool,
    }

    impl LowDelayDelegate<u32, TrackedRef, TrackedRequest>
        for LowDelay<u32, TrackedRef, ConfigurableDelegate, TrackedRequest>
    {
        fn request_keyframe(
            &mut self,
            input: u32,
            _input_meta: FrameMetadata,
            _idr: bool,
        ) -> EncodeResult<TrackedRequest> {
            if self.delegate.fail_keyframe {
                return Err(EncodeError::Unsupported);
            }
            Ok(TrackedRequest::KeyFrame(input, self.tunings.clone()))
        }

        fn request_interframe(
            &mut self,
            input: u32,
            _input_meta: FrameMetadata,
        ) -> EncodeResult<TrackedRequest> {
            let ref_id = self.planned_ref_newest().map(|r| r.id);
            Ok(TrackedRequest::InterFrame(input, ref_id, self.tunings.clone()))
        }

        fn try_tunings(&self, _tunings: &Tunings) -> EncodeResult<()> {
            Ok(())
        }

        fn apply_tunings(&mut self, _tunings: &Tunings) -> EncodeResult<()> {
            Ok(())
        }
    }

    #[test]
    fn test_pipelined_consecutive_keyframes_discards_obsolete_recon() {
        let dropped = Rc::new(std::cell::RefCell::new(Vec::new()));
        let make_ref = |id| TrackedRef { id, dropped: Rc::clone(&dropped) };

        let mut predictor: LowDelay<u32, TrackedRef, ConfigurableDelegate, TrackedRequest> =
            LowDelay::with_delegate(ConfigurableDelegate { fail_keyframe: false }, 30, Tunings::default());

        // K0 submitted (slot 0 pending).
        let r0 = predictor.new_frame(0, dummy_frame_meta(0, false)).unwrap();
        assert_eq!(r0, vec![TrackedRequest::KeyFrame(0, Tunings::default())]);
        assert_eq!(predictor.pending_store_slots, VecDeque::from([Some(RefSlot(0))]));

        // K1 forced IDR submitted while K0 is still in flight -> K0's pending entry is invalidated
        // in-place (`None`) and K1 takes slot 1.
        let r1 = predictor.new_frame(1, dummy_frame_meta(1, true)).unwrap();
        assert_eq!(r1, vec![TrackedRequest::KeyFrame(1, Tunings::default())]);
        assert_eq!(predictor.pending_store_slots, VecDeque::from([None, Some(RefSlot(1))]));

        // P2 queued behind K1 -> waits for K1's reconstruction.
        assert!(predictor.new_frame(2, dummy_frame_meta(2, false)).unwrap().is_empty());

        // K0's obsolete reconstruction arrives first: must be dropped immediately without
        // populating K1's slot or unblocking P2.
        assert!(predictor.reconstructed(make_ref(100)).unwrap().is_empty());
        assert_eq!(*dropped.borrow(), vec![100], "obsolete K0 surface must be released immediately");
        assert!(predictor.slot_refs.iter().all(Option::is_none));
        assert!(predictor.references.is_empty());

        // K1's reconstruction arrives next: populates slot 1, unblocks P2 referencing K1 (101),
        // and clears both slot_refs and references after emission.
        let r2 = predictor.reconstructed(make_ref(101)).unwrap();
        assert_eq!(r2, vec![TrackedRequest::InterFrame(2, Some(101), Tunings::default())]);
        assert!(predictor.slot_refs.iter().all(Option::is_none));
        assert!(predictor.references.is_empty());
        assert_eq!(*dropped.borrow(), vec![100, 101]);
    }

    #[test]
    fn test_pipelined_interframe_then_idr_discards_obsolete_recon() {
        let dropped = Rc::new(std::cell::RefCell::new(Vec::new()));
        let make_ref = |id| TrackedRef { id, dropped: Rc::clone(&dropped) };

        let mut predictor: LowDelay<u32, TrackedRef, ConfigurableDelegate, TrackedRequest> =
            LowDelay::with_delegate(ConfigurableDelegate { fail_keyframe: false }, 30, Tunings::default());

        // K0 -> reconstructed -> P1 submitted (slot 1 in flight).
        assert_eq!(predictor.new_frame(0, dummy_frame_meta(0, false)).unwrap().len(), 1);
        assert!(predictor.reconstructed(make_ref(200)).unwrap().is_empty());
        let r1 = predictor.new_frame(1, dummy_frame_meta(1, false)).unwrap();
        assert_eq!(r1, vec![TrackedRequest::InterFrame(1, Some(200), Tunings::default())]);
        assert_eq!(predictor.pending_store_slots, VecDeque::from([Some(RefSlot(1))]));

        // Forced IDR K2 submitted while P1 is still in flight -> P1's pending slot becomes `None`,
        // K2 takes slot 0.
        let r2 = predictor.new_frame(2, dummy_frame_meta(2, true)).unwrap();
        assert_eq!(r2, vec![TrackedRequest::KeyFrame(2, Tunings::default())]);
        assert_eq!(predictor.pending_store_slots, VecDeque::from([None, Some(RefSlot(0))]));

        // P3 queued -> waits for K2.
        assert!(predictor.new_frame(3, dummy_frame_meta(3, false)).unwrap().is_empty());

        // P1's obsolete reconstruction arrives -> dropped immediately, P3 still waits.
        assert!(predictor.reconstructed(make_ref(201)).unwrap().is_empty());
        assert!(dropped.borrow().contains(&201));
        assert!(predictor.slot_refs.iter().all(Option::is_none));
        assert!(predictor.references.is_empty());

        // K2's reconstruction arrives -> P3 references K2 (202).
        let r3 = predictor.reconstructed(make_ref(202)).unwrap();
        assert_eq!(r3, vec![TrackedRequest::InterFrame(3, Some(202), Tunings::default())]);
        assert!(predictor.slot_refs.iter().all(Option::is_none));
        assert!(predictor.references.is_empty());
    }

    #[test]
    fn test_failed_request_keyframe_preserves_planner_and_references() {
        let dropped = Rc::new(std::cell::RefCell::new(Vec::new()));
        let make_ref = |id| TrackedRef { id, dropped: Rc::clone(&dropped) };

        let mut predictor: LowDelay<u32, TrackedRef, ConfigurableDelegate, TrackedRequest> =
            LowDelay::with_delegate(ConfigurableDelegate { fail_keyframe: false }, 30, Tunings::default());

        // Establish K0 and reconstruct it into slot 0.
        assert_eq!(predictor.new_frame(0, dummy_frame_meta(0, false)).unwrap().len(), 1);
        assert!(predictor.reconstructed(make_ref(300)).unwrap().is_empty());
        assert_eq!(predictor.slot_refs[0].as_ref().map(|r| r.id), Some(300));
        assert_eq!(predictor.references.len(), 1);
        assert_eq!(predictor.counter, 1);
        assert_eq!(predictor.frame_ordinal, 1);
        assert!(predictor.pending_store_slots.is_empty());

        // Trigger a keyframe failure: planner, slot_refs, references, counter, frame_ordinal, and
        // pending_store_slots must all be preserved untouched.
        predictor.delegate.fail_keyframe = true;
        let err = predictor.new_frame(1, dummy_frame_meta(1, true)).unwrap_err();
        assert!(matches!(err, EncodeError::Unsupported));
        assert_eq!(predictor.slot_refs[0].as_ref().map(|r| r.id), Some(300));
        assert!(predictor.slot_refs[1].is_none());
        assert_eq!(predictor.references.len(), 1);
        assert_eq!(predictor.counter, 1);
        assert_eq!(predictor.frame_ordinal, 1);
        assert!(predictor.pending_store_slots.is_empty());
        assert!(predictor.current_plan.is_none());
        assert!(dropped.borrow().is_empty(), "live reference must not be dropped on failure");

        // A subsequent P-frame must still succeed using the preserved planner state and slot 0 ref.
        predictor.delegate.fail_keyframe = false;
        let r2 = predictor.new_frame(2, dummy_frame_meta(2, false)).unwrap();
        assert_eq!(r2, vec![TrackedRequest::InterFrame(2, Some(300), Tunings::default())]);
        assert_eq!(predictor.counter, 2);
        assert_eq!(predictor.frame_ordinal, 2);
    }

    #[test]
    fn test_queued_tune_fires_across_gop_counter_wrap() {
        let tunings_prev = Tunings { framerate: 30, ..Default::default() };
        let tunings_next = Tunings { framerate: 60, ..Default::default() };

        // Exact regression scenario: limit = 3, counter = 2, 1 queued frame. Previously
        // `when_counter = counter + queue.len() = 3` was permanently unreachable because `counter`
        // wraps modulo `limit` (0, 1, 2, 0, ...).
        let mut predictor: LowDelay<u32, u32, MockDelegate, MockRequest> =
            LowDelay::with_delegate(MockDelegate, 3, tunings_prev.clone());

        // Frame 0 (IDR): counter 0 -> 1, ordinal 0 -> 1.
        let r0 = predictor.new_frame(0, dummy_frame_meta(0, false)).unwrap();
        assert_eq!(r0, vec![MockRequest::KeyFrameRequest(0, tunings_prev.clone())]);
        assert!(predictor.reconstructed(0).unwrap().is_empty());

        // Frame 1 (P): counter 1 -> 2, ordinal 1 -> 2 (still in flight).
        let r1 = predictor.new_frame(1, dummy_frame_meta(1, false)).unwrap();
        assert_eq!(r1, vec![MockRequest::InterframerRequest(1, tunings_prev.clone())]);
        assert_eq!(predictor.counter, 2);
        assert_eq!(predictor.frame_ordinal, 2);

        // Frame 2 (P): queued while frame 1 is in flight -> queue.len() == 1 at counter == 2.
        assert!(predictor.new_frame(2, dummy_frame_meta(2, false)).unwrap().is_empty());
        assert_eq!(predictor.queue.len(), 1);

        // Queue tuning change: must NOT apply to frame 2, MUST apply to frame 3 (which wraps
        // counter back to 0).
        predictor.tune(tunings_next.clone()).unwrap();
        assert_eq!(predictor.tunings, tunings_prev);

        // Frame 3 (next GOP IDR): queued behind frame 2.
        assert!(predictor.new_frame(3, dummy_frame_meta(3, false)).unwrap().is_empty());

        // Frame 1 finishes -> emits frame 2 with `tunings_prev`; counter wraps 2 -> 0, ordinal -> 3.
        let r2 = predictor.reconstructed(1).unwrap();
        assert_eq!(r2, vec![MockRequest::InterframerRequest(2, tunings_prev.clone())]);
        assert_eq!(predictor.counter, 0);
        assert_eq!(predictor.frame_ordinal, 3);
        assert_eq!(predictor.tunings, tunings_prev);

        // Frame 2 finishes -> applies `tunings_next` and emits frame 3 with `tunings_next`.
        let r3 = predictor.reconstructed(2).unwrap();
        assert_eq!(r3, vec![MockRequest::KeyFrameRequest(3, tunings_next.clone())]);
        assert_eq!(predictor.tunings, tunings_next);
        assert!(predictor.tunings_queue.is_empty());
    }
}
