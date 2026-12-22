// Copyright 2025 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! [`C2Wrapper::stop`] tells a worker that ran to its end from one whose thread panicked.

use super::*;
use crate::video_frame::generic_dma_video_frame::GenericDmaVideoFrame;

type DecodeJob = C2DecodeJob<GenericDmaVideoFrame>;

/// A worker whose loop panics when its options say so, as one does whose callback panics.
struct Worker {
    panics: bool,
}

impl C2Worker<DecodeJob> for Worker {
    type Options = bool;

    fn new(
        _input_fourcc: Fourcc,
        _output_fourcc: Fourcc,
        _awaiting_job_event: Arc<EventFd>,
        _error_cb: Arc<Mutex<dyn FnMut(C2Status) + Send + 'static>>,
        _work_done_cb: Arc<Mutex<dyn FnMut(DecodeJob) + Send + 'static>>,
        _work_queue: Arc<Mutex<VecDeque<DecodeJob>>>,
        _state: Arc<Mutex<C2State>>,
        _framepool_hint_cb: Arc<Mutex<dyn FnMut(StreamInfo) + Send + 'static>>,
        _alloc_cb: Arc<Mutex<dyn FnMut() -> Option<GenericDmaVideoFrame> + Send + 'static>>,
        panics: bool,
    ) -> Result<Self, String> {
        Ok(Self { panics })
    }

    fn process_loop(&mut self) {
        assert!(!self.panics, "the worker panics, as the test asks");
    }
}

fn stop_after(panics: bool) -> C2Status {
    let mut wrapper: C2Wrapper<DecodeJob, Worker> = C2Wrapper::new(
        Fourcc::from(b"H264"),
        Fourcc::from(b"NV12"),
        |_| (),
        |_| (),
        |_| (),
        || None,
        panics,
    );
    assert_eq!(wrapper.start(), C2Status::C2Ok);
    wrapper.stop()
}

#[test]
fn stop_reports_a_worker_that_panicked() {
    assert_eq!(stop_after(false), C2Status::C2Ok);
    assert_eq!(stop_after(true), C2Status::C2BadState);
}
