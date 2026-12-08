// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! The encoder's errors are `std::error::Error`s whose wrapping variants return
//! what they wrap from `source()`.

use std::error::Error;

use super::EncodeError;
use super::InvalidRateControlError;
use crate::bitstream_utils::BitWriterError;
use crate::codec::h264::nalu_writer::NaluWriterError;
use crate::codec::h264::synthesizer::SynthesizerError as H264SynthesizerError;

/// The encoder's error is a `std::error::Error` whose wrapping variants
/// return the error they wrap from `source()`, down to the writer's I/O
/// error, so a caller keeps the chain typed rather than as text.
#[test]
fn encode_errors_return_what_they_wrap_as_their_source() {
    let io = std::io::Error::new(std::io::ErrorKind::WriteZero, "the sink is full");
    let e = EncodeError::H264SynthesizerError(H264SynthesizerError::NaluWriter(
        NaluWriterError::BitWriterError(BitWriterError::Io(io)),
    ));
    let mut levels = 0;
    let mut level: Option<&(dyn Error + 'static)> = Some(&e);
    let mut last = None;
    while let Some(this) = level {
        levels += 1;
        last = Some(this);
        level = this.source();
    }
    assert_eq!(
        levels, 5,
        "EncodeError, the synthesizer's, the NALU writer's, the bit writer's, the I/O error"
    );
    let io =
        last.and_then(|l| l.downcast_ref::<std::io::Error>()).expect("the I/O error at the root");
    assert_eq!(io.kind(), std::io::ErrorKind::WriteZero);

    let tunings = EncodeError::InvalidTunings(InvalidRateControlError("zero average"));
    assert!(tunings.source().is_some_and(|s| s.is::<InvalidRateControlError>()));
    for leaf in [EncodeError::Unsupported, EncodeError::InvalidInternalState, EncodeError::Ended] {
        assert!(leaf.source().is_none(), "{leaf}");
    }
}
