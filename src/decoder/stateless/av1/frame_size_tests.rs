// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! The backend is told of a sequence once, when its header comes, whatever size its frames are of
//! or are to be rendered at: what it creates for one (a decode context) has to last as long as the
//! frames that refer to each other. It was told again at every frame OBU whose render size was not
//! that of the last frame before the sequence, so a stream that changed its size got a new decode
//! context for each picture, and an inter frame referred to pictures its context never decoded.
//!
//! On the host-only backend (`host_backend`), which decodes nothing.

use crate::codec::av1::test_streams::low_overhead;
use crate::codec::av1::test_streams::Frame;
use crate::codec::av1::test_streams::Sequence;
use crate::codec::av1::test_streams::TestObu;
use crate::decoder::stateless::av1::Av1;
use crate::decoder::stateless::host_backend::HostBackend;
use crate::decoder::stateless::host_backend::HostFrame;
use crate::decoder::stateless::host_backend::HostHandle;
use crate::decoder::stateless::DecodeError;
use crate::decoder::stateless::StatelessDecoder;
use crate::decoder::stateless::StatelessVideoDecoder;
use crate::decoder::BlockingMode;
use crate::decoder::DecoderEvent;
use crate::Resolution;

/// Decode a unit of each of `frames`, in the sequence beside it, whose header comes with the
/// first. Returns the pictures shown, and the size of every sequence the backend was told of.
fn decode(
    frames: &[(&Sequence, Frame)],
    as_frame_obus: bool,
) -> (Vec<HostHandle>, Vec<Resolution>) {
    let mut decoder =
        StatelessDecoder::<Av1, HostBackend>::new(HostBackend::default(), BlockingMode::Blocking)
            .expect("a decoder on the host backend");
    let mut shown = vec![];
    for (n, (sequence, frame)) in frames.iter().enumerate() {
        let mut obus = vec![TestObu::temporal_delimiter()];
        if n == 0 || !std::ptr::eq(frames[n - 1].0, *sequence) {
            obus.push(sequence.header());
        }
        match as_frame_obus {
            true => obus.push(sequence.frame(frame)),
            false => obus.extend([
                sequence.frame_header(frame),
                sequence.tile_group_of(0..=sequence.two_tiles.into()),
            ]),
        }
        let (unit, mut at) = (low_overhead(&obus), 0);
        while at < unit.len() {
            match decoder.decode(n as u64, &unit[at..], &mut || Some(HostFrame)) {
                Ok(read) => at += read,
                Err(DecodeError::CheckEvents) => (),
                Err(e) => panic!("unit {n} at {at}, frame OBUs: {as_frame_obus}: {e}"),
            }
            while let Some(event) = decoder.next_event() {
                if let DecoderEvent::FrameReady(handle) = event {
                    shown.push(handle);
                }
            }
        }
    }
    (shown, decoder.backend.negotiated().to_vec())
}

/// The sizes of the sequences below, whose frames are one tile or two.
const ONE_TILE: Resolution = Resolution { width: 64, height: 64 };
const TWO_TILES: Resolution = Resolution { width: 128, height: 64 };

#[test]
fn a_sequence_of_another_size_is_negotiated_once() {
    let small = Sequence::default();
    let large = Sequence { two_tiles: true, ..Default::default() };
    let frames = [
        (&small, Frame::shown_key()),
        (&small, Frame::shown_inter()),
        (&large, Frame::shown_key()),
        (&large, Frame::shown_inter()),
        (&large, Frame::shown_inter()),
        (&small, Frame::shown_key()),
        (&small, Frame::shown_inter()),
    ];
    for as_frame_obus in [true, false] {
        let (shown, negotiated) = decode(&frames, as_frame_obus);
        assert_eq!(shown.len(), frames.len(), "frame OBUs: {as_frame_obus}");
        let expected = [ONE_TILE, TWO_TILES, ONE_TILE];
        assert_eq!(negotiated, expected, "frame OBUs: {as_frame_obus}");
    }
}

#[test]
fn a_frame_of_another_size_goes_on_with_the_sequence() {
    let sequence = Sequence::default();
    let frames = [
        Frame::shown_key(),
        Frame { size: Some((32, 48)), refresh_frame_flags: 1, ..Frame::shown_inter() },
        Frame { render_size: Some((320, 240)), ..Frame::shown_inter() },
        Frame { size: Some((48, 32)), render_size: Some((16, 8)), ..Frame::shown_inter() },
        Frame::shown_inter(),
    ]
    .map(|frame| (&sequence, frame));
    for as_frame_obus in [true, false] {
        let (shown, negotiated) = decode(&frames, as_frame_obus);
        assert_eq!(shown.len(), frames.len(), "frame OBUs: {as_frame_obus}");
        assert_eq!(negotiated, [ONE_TILE], "frame OBUs: {as_frame_obus}");
    }
}

/// A sequence starts at a shown key frame, which refreshes every slot. Where a hidden one that
/// refreshes slot 0 alone comes instead, the others hold nothing, not the sequence before.
#[test]
fn no_picture_of_the_sequence_before_is_a_reference() {
    let small = Sequence::default();
    let large = Sequence { two_tiles: true, ..Default::default() };
    let frames = [
        (&small, Frame::shown_key()),
        (&large, Frame { refresh_frame_flags: 1, ..Default::default() }),
        (&large, Frame { ref_frame_idx: [0, 1, 2, 3, 4, 5, 6], ..Frame::shown_inter() }),
    ];
    let (shown, _) = decode(&frames, true);
    let references: Vec<_> =
        shown[1].picture.references.iter().map(|r| r.as_ref().map(|r| r.index)).collect();
    assert_eq!(references, [Some(1), None, None, None, None, None, None]);
}

/// Decode `sequence`'s header and a shown key frame, then `obus`: what the first OBU that is
/// refused is refused for.
fn refused(sequence: &Sequence, obus: &[TestObu]) -> Option<DecodeError> {
    let mut decoder =
        StatelessDecoder::<Av1, HostBackend>::new(HostBackend::default(), BlockingMode::Blocking)
            .expect("a decoder on the host backend");
    let key = [sequence.header(), sequence.frame(&Frame::shown_key())];
    for (n, unit) in [low_overhead(&key), low_overhead(obus)].iter().enumerate() {
        let mut at = 0;
        while at < unit.len() {
            match decoder.decode(n as u64, &unit[at..], &mut || Some(HostFrame)) {
                Ok(read) => at += read,
                Err(DecodeError::CheckEvents) => (),
                Err(e) => return Some(e),
            }
            while decoder.next_event().is_some() {}
        }
    }
    None
}

/// A frame is at most as large as its sequence says (6.8.4), which is what the backend made its
/// surfaces for.
#[test]
fn a_frame_larger_than_its_sequence_is_refused() {
    let sequence = Sequence::default();
    let Resolution { width, height } = ONE_TILE;
    let refusal = |size| {
        refused(&sequence, &[sequence.frame(&Frame { size: Some(size), ..Frame::shown_key() })])
    };
    assert!(refusal((width, height)).is_none(), "as large as the sequence");
    for size in [(width + 1, height), (width, height + 1)] {
        let refusal = refusal(size);
        assert!(matches!(refusal, Some(DecodeError::ParseFrameError(_))), "{size:?}: {refusal:?}");
    }
}

/// A new sequence leaves nothing of the one before to refer to. After a hidden key frame that
/// refreshes slot 0 alone, a frame that refers to other slots alone has lost its references, and
/// is not decoded from none.
#[test]
fn a_frame_that_refers_to_empty_slots_alone_has_lost_its_references() {
    let small = Sequence::default();
    let large = Sequence { two_tiles: true, ..Default::default() };
    let hidden_key = Frame { refresh_frame_flags: 1, ..Default::default() };
    let refusal = |ref_frame_idx| {
        let inter = Frame { ref_frame_idx, ..Frame::shown_inter() };
        refused(&small, &[large.header(), large.frame(&hidden_key), large.frame(&inter)])
    };
    assert!(refusal([0; 7]).is_none(), "the slot of the key frame");
    let refusal = refusal([1, 2, 3, 4, 5, 6, 7]);
    assert!(matches!(refusal, Some(DecodeError::LostReferences(_))), "{refusal:?}");
}
