// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! VP9 lets a frame that is no key frame change the size and predict from references of the old
//! one, scaled. The decoder flushes at a change of size, its references with it, and then handed
//! the backend that frame with no picture in any of them. AMD's decoder hung on it. The references
//! are lost, and the decoder says so; decoding goes on at the next key frame.
//!
//! On the host-only backend (`host_backend`) over `test-25fps.vp9`, a key frame and the inter
//! frames after it. The size the decoder last saw is changed in its state, so that the next frame
//! differs from it.

use crate::bitstream_utils::IvfIterator;
use crate::decoder::stateless::host_backend::HostBackend;
use crate::decoder::stateless::host_backend::HostFrame;
use crate::decoder::stateless::vp9::Vp9;
use crate::decoder::stateless::DecodeError;
use crate::decoder::stateless::StatelessDecoder;
use crate::decoder::stateless::StatelessVideoDecoder;
use crate::decoder::BlockingMode;
use crate::decoder::DecoderEvent;

type Decoder = StatelessDecoder<Vp9, HostBackend>;

/// Decode `unit`, taking the events: how many pictures came out.
fn decode(decoder: &mut Decoder, unit: &[u8]) -> Result<usize, DecodeError> {
    let mut pictures = 0;
    loop {
        let decoded = decoder.decode(0, unit, &mut || Some(HostFrame));
        while let Some(event) = decoder.next_event() {
            pictures += usize::from(matches!(event, DecoderEvent::FrameReady(_)));
        }
        match decoded {
            Ok(_) => return Ok(pictures),
            Err(DecodeError::CheckEvents) => (),
            Err(e) => return Err(e),
        }
    }
}

#[test]
fn an_inter_frame_that_changes_the_size_has_lost_its_references() {
    let stream = include_bytes!("../../../codec/vp9/test_data/test-25fps.vp9");
    let units: Vec<&[u8]> = IvfIterator::new(stream).take(3).collect();
    let mut decoder = Decoder::new(HostBackend::default(), BlockingMode::Blocking)
        .expect("a decoder on the host backend");
    let change_size = |decoder: &mut Decoder| {
        decoder.codec.negotiation_info.coded_resolution.width *= 2;
    };
    assert_eq!(decode(&mut decoder, units[0]).expect("the key frame"), 1);
    assert_eq!(decode(&mut decoder, units[1]).expect("an inter frame"), 1);

    change_size(&mut decoder);
    let changed = decode(&mut decoder, units[2]);
    assert!(matches!(changed, Err(DecodeError::LostReferences(_))), "{changed:?}");

    // As a client restarts: from the key frame, whose size may be another one too.
    decoder.flush().expect("a flush");
    change_size(&mut decoder);
    assert_eq!(decode(&mut decoder, units[0]).expect("the key frame again"), 1);
    assert_eq!(decode(&mut decoder, units[1]).expect("its inter frame"), 1);

    // Nor has a decoder that was flushed.
    decoder.flush().expect("a flush");
    let flushed = decode(&mut decoder, units[2]);
    assert!(matches!(flushed, Err(DecodeError::LostReferences(_))), "{flushed:?}");
    assert_eq!(decode(&mut decoder, units[0]).expect("a key frame"), 1);
    assert_eq!(decode(&mut decoder, units[1]).expect("its inter frame"), 1);

    // Nor a new one, which a client may make for the new size: once it knows the format.
    let mut new = Decoder::new(HostBackend::default(), BlockingMode::Blocking)
        .expect("a decoder on the host backend");
    assert_eq!(decode(&mut new, units[0]).expect("a key frame"), 1);
    new.codec.reference_frames = Default::default();
    let without = decode(&mut new, units[2]);
    assert!(matches!(without, Err(DecodeError::LostReferences(_))), "{without:?}");
}
