// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! A frame whose import the backend refuses (`import_picture`) fails the encode
//! as `EncodeError::ImportFailed`, the backend's error kept, apart from a
//! refusal of the frame's coding: the predictor never saw the frame, so the
//! stream codes on as if it had not been offered. A host that resubmits it gets
//! the inter frame it would have got, not a key frame.
//!
//! The H.264 encoder runs over a host-only backend that codes nothing: it
//! imports a frame by its number, refuses the ones marked so, and records each
//! request it is given.

use std::cell::RefCell;
use std::rc::Rc;

use crate::codec::h264::parser::Level;
use crate::codec::h264::parser::Profile;
use crate::encoder::h264::EncoderConfig;
use crate::encoder::h264::H264;
use crate::encoder::stateless::h264::BackendRequest;
use crate::encoder::stateless::h264::StatelessEncoder;
use crate::encoder::stateless::h264::StatelessH264EncoderBackend;
use crate::encoder::stateless::ReadyPromise;
use crate::encoder::stateless::StatelessBackendError;
use crate::encoder::stateless::StatelessBackendResult;
use crate::encoder::stateless::StatelessEncoderBackendImport;
use crate::encoder::stateless::StatelessVideoEncoderBackend;
use crate::encoder::EncodeError;
use crate::encoder::FrameMetadata;
use crate::encoder::PredictionStructure;
use crate::encoder::Tunings;
use crate::encoder::VideoEncoder;
use crate::BlockingMode;
use crate::Fourcc;
use crate::FrameLayout;
use crate::Resolution;

/// An input frame: its number, or one the backend cannot import.
enum Input {
    Frame(u64),
    Unimportable,
}

/// A coded request: its input frame's number, whether it is an IDR, its
/// `frame_num`.
type Coded = (u64, bool, u32);

struct HostBackend {
    coded: Rc<RefCell<Vec<Coded>>>,
}

impl StatelessVideoEncoderBackend<H264> for HostBackend {
    type Picture = u64;
    type Reconstructed = ();
    type CodedPromise = ReadyPromise<Vec<u8>>;
    type ReconPromise = ReadyPromise<()>;
}

impl StatelessEncoderBackendImport<Input, u64> for HostBackend {
    fn import_picture(
        &mut self,
        _metadata: &FrameMetadata,
        handle: Input,
    ) -> StatelessBackendResult<u64> {
        match handle {
            Input::Frame(number) => Ok(number),
            Input::Unimportable => {
                Err(StatelessBackendError::Other(anyhow::anyhow!("no surface takes the frame")))
            }
        }
    }
}

impl StatelessH264EncoderBackend for HostBackend {
    fn encode_slice(
        &mut self,
        request: BackendRequest<u64, ()>,
    ) -> StatelessBackendResult<(ReadyPromise<()>, ReadyPromise<Vec<u8>>)> {
        self.coded.borrow_mut().push((request.input, request.is_idr, request.dpb_meta.frame_num));
        Ok((ReadyPromise::from(()), ReadyPromise::from(request.coded_output)))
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

#[test]
fn a_refused_import_leaves_the_stream_coding_on() {
    let coded = Rc::new(RefCell::new(Vec::new()));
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
    let mut encoder: StatelessEncoder<Input, HostBackend> = StatelessEncoder::new_h264(
        HostBackend { coded: Rc::clone(&coded) },
        config,
        BlockingMode::Blocking,
    )
    .expect("an encoder on the host backend");
    // Each frame's reconstruction is back before the next frame comes, as the
    // backend's promises are ready at once.
    let code = |encoder: &mut StatelessEncoder<Input, HostBackend>, timestamp, input| {
        let result = encoder.encode(meta(timestamp), input);
        while encoder.poll().expect("poll").is_some() {}
        result
    };
    code(&mut encoder, 0, Input::Frame(0)).expect("frame 0");
    code(&mut encoder, 1, Input::Frame(1)).expect("frame 1");
    match code(&mut encoder, 2, Input::Unimportable) {
        Err(EncodeError::ImportFailed(StatelessBackendError::Other(e))) => {
            assert_eq!(e.to_string(), "no surface takes the frame", "the backend's error, kept")
        }
        other => panic!("a refused import: {other:?}"),
    }
    assert_eq!(coded.borrow().len(), 2, "nothing was coded for the refused frame");
    code(&mut encoder, 2, Input::Frame(2)).expect("frame 2, resubmitted");
    code(&mut encoder, 3, Input::Frame(3)).expect("frame 3");
    encoder.drain().expect("the predictor holds no frame but the ones it took");
    assert_eq!(
        *coded.borrow(),
        [(0, true, 0), (1, false, 1), (2, false, 2), (3, false, 3)],
        "an IDR, then P frames counted on, the resubmitted frame among them"
    );
}
