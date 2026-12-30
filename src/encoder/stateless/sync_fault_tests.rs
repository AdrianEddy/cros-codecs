// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! A fault the encoder meets outside `encode` is answered in output order: the
//! outputs submitted before it, then the fault, once, then `EncodeError::Ended`.
//! An output synced before the fault is not lost behind it, and no output after
//! a failed sync, coded from the frame it lost, is synced or answered: through
//! `poll`, `poll_blocking`, and `drain` with the polls after it.
//!
//! The H.264 encoder runs over a host-only backend whose coded outputs are
//! scripted by their frame's number: which are ready, which one's sync fails
//! as radeonsi's VCN job that left no bitstream does (`NoCodedBytes`), and
//! which frame's submit the backend refuses.

use std::cell::RefCell;
use std::collections::HashSet;
use std::rc::Rc;

use crate::codec::h264::parser::Level;
use crate::codec::h264::parser::Profile;
use crate::encoder::h264::EncoderConfig;
use crate::encoder::h264::H264;
use crate::encoder::stateless::h264::BackendRequest;
use crate::encoder::stateless::h264::StatelessEncoder;
use crate::encoder::stateless::h264::StatelessH264EncoderBackend;
use crate::encoder::stateless::BackendPromise;
use crate::encoder::stateless::ReadyPromise;
use crate::encoder::stateless::StatelessBackendError;
use crate::encoder::stateless::StatelessBackendResult;
use crate::encoder::stateless::StatelessEncoderBackendImport;
use crate::encoder::stateless::StatelessVideoEncoderBackend;
use crate::encoder::CodedBitstreamBuffer;
use crate::encoder::EncodeError;
use crate::encoder::EncodeResult;
use crate::encoder::FrameMetadata;
use crate::encoder::PredictionStructure;
use crate::encoder::Tunings;
use crate::encoder::VideoEncoder;
use crate::BlockingMode;
use crate::Fourcc;
use crate::FrameLayout;
use crate::Resolution;

/// What the backend does with each frame, by its number, and the syncs it saw.
#[derive(Default)]
struct Script {
    /// The frames whose coded output is ready.
    ready: HashSet<u64>,
    /// The frame whose coded output's sync fails: the driver coded no byte for it.
    lost: Option<u64>,
    /// The frame whose submit the backend refuses.
    refused: Option<u64>,
    /// The frames whose coded output was synced, in order.
    synced: Vec<u64>,
}

type Shared = Rc<RefCell<Script>>;

/// A frame's coded output, ready and synced as the script says.
struct CodedOutput {
    frame: u64,
    script: Shared,
}

impl BackendPromise for CodedOutput {
    type Output = Vec<u8>;

    fn sync(self) -> StatelessBackendResult<Vec<u8>> {
        let mut script = self.script.borrow_mut();
        script.synced.push(self.frame);
        if script.lost == Some(self.frame) {
            return Err(StatelessBackendError::NoCodedBytes { backend_bytes: 0 });
        }
        Ok(vec![0, 0, 0, 1])
    }

    fn is_ready(&self) -> bool {
        self.script.borrow().ready.contains(&self.frame)
    }
}

struct HostBackend {
    script: Shared,
}

impl StatelessVideoEncoderBackend<H264> for HostBackend {
    type Picture = u64;
    type Reconstructed = ();
    type CodedPromise = CodedOutput;
    type ReconPromise = ReadyPromise<()>;
}

impl StatelessEncoderBackendImport<u64, u64> for HostBackend {
    fn import_picture(
        &mut self,
        _metadata: &FrameMetadata,
        frame: u64,
    ) -> StatelessBackendResult<u64> {
        Ok(frame)
    }
}

impl StatelessH264EncoderBackend for HostBackend {
    fn encode_slice(
        &mut self,
        request: BackendRequest<u64, ()>,
    ) -> StatelessBackendResult<(ReadyPromise<()>, CodedOutput)> {
        if self.script.borrow().refused == Some(request.input) {
            return Err(StatelessBackendError::Other(anyhow::anyhow!(
                "the driver refused the frame"
            )));
        }
        let output = CodedOutput { frame: request.input, script: Rc::clone(&self.script) };
        Ok((ReadyPromise::from(()), output))
    }
}

fn meta(timestamp: u64) -> FrameMetadata {
    FrameMetadata {
        timestamp,
        layout: FrameLayout {
            format: (Fourcc::from(b"NV12"), 0),
            size: Resolution { width: 320, height: 240 },
            planes: vec![],
        },
        force_keyframe: false,
    }
}

/// An encoder over the scripted backend, its outputs polled without blocking.
fn encoder(script: Script) -> (StatelessEncoder<u64, HostBackend>, Shared) {
    let script = Rc::new(RefCell::new(script));
    let config = EncoderConfig {
        resolution: Resolution { width: 320, height: 240 },
        profile: Profile::Main,
        level: Level::L3,
        pred_structure: PredictionStructure::LowDelay { limit: 30 },
        initial_tunings: Tunings::default(),
        color: None,
        emit_parameter_sets: true,
        cabac: true,
        transform_8x8: true,
    };
    let encoder = StatelessEncoder::new_h264(
        HostBackend { script: Rc::clone(&script) },
        config,
        BlockingMode::NonBlocking,
    )
    .expect("an encoder on the host backend");
    (encoder, script)
}

/// Submits frames `0..n`, none of them ready: the poll after each hands the
/// predictor the reconstruction the next frame predicts from, so each frame is
/// submitted at its encode.
fn submit(encoder: &mut StatelessEncoder<u64, HostBackend>, n: u64) {
    for frame in 0..n {
        encoder.encode(meta(frame), frame).expect("the frame is submitted");
        assert!(encoder.poll().expect("no fault yet").is_none(), "no output is ready yet");
    }
}

/// The frame an answer is the output of.
fn output(answer: EncodeResult<Option<CodedBitstreamBuffer>>) -> u64 {
    match answer {
        Ok(Some(coded)) => coded.metadata.timestamp,
        Ok(None) => panic!("no output"),
        Err(e) => panic!("a fault, not an output: {e:?}"),
    }
}

/// The fault an answer is.
fn fault(answer: EncodeResult<Option<CodedBitstreamBuffer>>) -> EncodeError {
    match answer {
        Err(e) => e,
        Ok(Some(coded)) => panic!("frame {}'s output, not a fault", coded.metadata.timestamp),
        Ok(None) => panic!("no answer, not a fault"),
    }
}

fn assert_lost(e: EncodeError) {
    assert!(
        matches!(
            e,
            EncodeError::StatelessBackendError(StatelessBackendError::NoCodedBytes {
                backend_bytes: 0
            })
        ),
        "not the lost frame's typed failure: {e:?}"
    );
}

fn assert_ended(e: EncodeError) {
    assert!(matches!(e, EncodeError::Ended), "not the end: {e:?}");
}

/// Frames 0 to 3 are coded and ready when a poll syncs them, frame 2's sync
/// failing: that poll answers frame 0 and the next frame 1, though both were
/// synced before the failure, then the failure, then the end. Frame 3, coded
/// from the frame the engine lost, is never synced.
#[test]
fn a_poll_answers_the_outputs_before_a_failed_sync_then_the_failure() {
    let (mut encoder, script) = encoder(Script { lost: Some(2), ..Default::default() });
    submit(&mut encoder, 4);
    script.borrow_mut().ready.extend(0..4);
    assert_eq!(output(encoder.poll()), 0);
    assert_eq!(output(encoder.poll()), 1);
    assert_lost(fault(encoder.poll()));
    assert_ended(fault(encoder.poll()));
    assert_eq!(script.borrow().synced, [0, 1, 2], "no output after the failed sync is synced");
}

/// Frame 0 is still coding and frame 1 is ready, its sync failing:
/// `poll_blocking` waits for frame 0 and answers it, though the same call meets
/// the failure, then the failure, then the end. Frame 2 is never synced.
#[test]
fn poll_blocking_answers_the_output_it_waited_for_before_a_failed_sync() {
    let (mut encoder, script) = encoder(Script { lost: Some(1), ..Default::default() });
    submit(&mut encoder, 3);
    script.borrow_mut().ready.insert(1);
    assert_eq!(output(encoder.poll_blocking()), 0);
    assert_lost(fault(encoder.poll_blocking()));
    assert_ended(fault(encoder.poll_blocking()));
    assert_eq!(script.borrow().synced, [0, 1], "no output after the failed sync is synced");
}

/// `drain` syncs the tail, frame 2's sync failing, and answers `Ok`: the polls
/// after it answer frames 0 and 1, then the failure, then the end. Frame 3 is
/// never synced.
#[test]
fn a_drain_leaves_the_outputs_before_a_failed_sync_to_the_polls_before_the_failure() {
    let (mut encoder, script) = encoder(Script { lost: Some(2), ..Default::default() });
    submit(&mut encoder, 4);
    encoder.drain().expect("the polls answer the failure");
    assert_eq!(script.borrow().synced, [0, 1, 2], "no output after the failed sync is synced");
    assert_eq!(output(encoder.poll()), 0);
    assert_eq!(output(encoder.poll()), 1);
    assert_lost(fault(encoder.poll()));
    assert_ended(fault(encoder.poll()));
}

/// Frame 1 waits in the predictor for frame 0's reconstruction, and the backend
/// refuses its submit when a poll hands that over, frame 0 still coding: frame
/// 0, submitted before the refusal, is answered once it is ready, then the
/// refusal, then the end.
#[test]
fn a_refused_submit_is_answered_after_the_outputs_submitted_before_it() {
    let (mut encoder, script) = encoder(Script { refused: Some(1), ..Default::default() });
    encoder.encode(meta(0), 0).expect("frame 0 is submitted");
    // No poll between them: frame 1 waits for frame 0's reconstruction.
    encoder.encode(meta(1), 1).expect("frame 1 is taken");
    assert!(
        encoder.poll().expect("frame 0 is answered before the refusal").is_none(),
        "frame 0 is not ready yet"
    );
    script.borrow_mut().ready.insert(0);
    assert_eq!(output(encoder.poll()), 0);
    match fault(encoder.poll()) {
        EncodeError::StatelessBackendError(StatelessBackendError::Other(e)) => {
            assert_eq!(e.to_string(), "the driver refused the frame")
        }
        other => panic!("not the refusal: {other:?}"),
    }
    assert_ended(fault(encoder.poll()));
    assert_eq!(script.borrow().synced, [0]);
}

/// When `encode` fails inside backend submission (`execute`), no `ReconPromise` enters
/// `recon_queue`. `StatelessEncoder` must cancel the predictor's pending reconstruction entry so
/// a subsequent forced keyframe's reconstruction is not discarded as obsolete and following P
/// frames code cleanly.
#[test]
fn a_refused_encode_keeps_pending_recons_aligned_for_forced_idr_recovery() {
    let (mut encoder, script) = encoder(Script { refused: Some(1), ..Default::default() });
    // Frame 0 (IDR) succeeds and its reconstruction is delivered.
    encoder.encode(meta(0), 0).expect("frame 0 is submitted");
    assert!(encoder.poll().expect("poll after frame 0").is_none());

    // Frame 1 (P) is refused synchronously during `encode`.
    let err = encoder.encode(meta(1), 1).expect_err("frame 1 is refused by backend");
    assert!(matches!(err, EncodeError::StatelessBackendError(StatelessBackendError::Other(_))));

    // Frame 2 (forced IDR) recovers; its reconstruction must populate the predictor rather than
    // being dropped against an orphaned pending slot from refused frame 1.
    let mut forced_meta = meta(2);
    forced_meta.force_keyframe = true;
    encoder.encode(forced_meta, 2).expect("forced IDR recovers");
    assert!(encoder.poll().expect("poll delivers frame 2 recon").is_none());

    // Frame 3 (P) must code immediately off frame 2's reconstruction.
    encoder.encode(meta(3), 3).expect("frame 3 codes off recovered IDR");
    script.borrow_mut().ready.extend([0, 2, 3]);
    assert_eq!(output(encoder.poll()), 0);
    assert_eq!(output(encoder.poll()), 2);
    assert_eq!(output(encoder.poll()), 3);
    assert!(encoder.poll().expect("drained").is_none());
}
