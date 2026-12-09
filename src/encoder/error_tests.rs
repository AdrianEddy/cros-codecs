// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! The encoder's errors are `std::error::Error`s whose wrapping variants return
//! what they wrap from `source()` and state their own step alone.

use std::error::Error;

use super::EncodeError;
use super::InvalidRateControlError;
use crate::bitstream_utils::BitWriterError;
use crate::codec::h264::nalu_writer::NaluWriterError;
use crate::codec::h264::synthesizer::SynthesizerError as H264SynthesizerError;
use crate::encoder::stateful::StatefulBackendError;
use crate::encoder::stateless::StatelessBackendError;

/// `e`, then each error below it (`source()` after `source()`).
fn chain<'e>(e: &'e (dyn Error + 'static)) -> Vec<&'e (dyn Error + 'static)> {
    std::iter::successors(Some(e), |&level| level.source()).collect()
}

/// What each level of `e`'s chain says.
fn texts(e: &(dyn Error + 'static)) -> Vec<String> {
    chain(e).iter().map(ToString::to_string).collect()
}

fn sink_full() -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::WriteZero, "the sink is full")
}

/// The encoder's error is a `std::error::Error` whose wrapping variants
/// return the error they wrap from `source()`, down to the writer's I/O
/// error, so a caller keeps the chain typed rather than as text. Each level
/// says its own step alone, so the chain says each once.
#[test]
fn encode_errors_return_what_they_wrap_as_their_source() {
    let e = EncodeError::H264SynthesizerError(H264SynthesizerError::NaluWriter(
        NaluWriterError::BitWriterError(BitWriterError::Io(sink_full())),
    ));
    assert_eq!(
        texts(&e),
        ["synthesizing an H.264 header", "NAL unit writer", "bit writer", "io", "the sink is full"],
        "EncodeError, the synthesizer's, the NALU writer's, the bit writer's, the I/O error"
    );
    let levels = chain(&e);
    let io = levels.last().and_then(|l| l.downcast_ref::<std::io::Error>());
    assert_eq!(io.map(std::io::Error::kind), Some(std::io::ErrorKind::WriteZero), "the I/O error");

    let tunings = EncodeError::InvalidTunings(InvalidRateControlError("zero average"));
    assert!(tunings.source().is_some_and(|s| s.is::<InvalidRateControlError>()));
    assert_eq!(
        texts(&tunings),
        ["invalid tunings", "invalid rate control parameters: zero average"]
    );
    for leaf in [EncodeError::Unsupported, EncodeError::InvalidInternalState, EncodeError::Ended] {
        assert!(leaf.source().is_none(), "{leaf}");
    }
}

/// A backend's error held in `anyhow` (`Other`, which is transparent) is the
/// level below the encoder's own: the error `anyhow` holds, typed (a backend's
/// own error, with a `VAStatus` or a `VkResult` in it), under the contexts the
/// backend put over it. A backend error of another variant is that level as it
/// is.
#[test]
fn a_backends_error_held_in_anyhow_is_the_level_below_the_encoders() {
    let held = [
        EncodeError::StatelessBackendError(StatelessBackendError::Other(anyhow::Error::new(
            sink_full(),
        ))),
        EncodeError::ImportFailed(StatelessBackendError::Other(anyhow::Error::new(sink_full()))),
        EncodeError::StatefulBackendError(StatefulBackendError::Other(anyhow::Error::new(
            sink_full(),
        ))),
    ];
    for e in &held {
        let levels = chain(e);
        assert_eq!(levels.len(), 2, "{:?}", texts(e));
        assert!(levels[1].is::<std::io::Error>(), "the error anyhow holds: {:?}", texts(e));
    }
    assert_eq!(texts(&held[0]), ["backend", "the sink is full"]);
    assert_eq!(texts(&held[1]), ["importing the input frame", "the sink is full"]);

    let under_context = EncodeError::StatelessBackendError(StatelessBackendError::Other(
        anyhow::Error::new(sink_full()).context("picture end"),
    ));
    assert_eq!(texts(&under_context), ["backend", "picture end", "the sink is full"]);
    assert!(chain(&under_context).last().is_some_and(|root| root.is::<std::io::Error>()));

    let own = EncodeError::StatelessBackendError(StatelessBackendError::UnsupportedProfile);
    assert!(own.source().is_some_and(|s| s.is::<StatelessBackendError>()));
    assert_eq!(texts(&own), ["backend", "unsupported profile"]);
}
