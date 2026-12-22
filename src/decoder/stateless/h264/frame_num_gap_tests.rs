// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! Gaps in `frame_num` in a stream that allows them (H.264 8.2.5.2): the frames inferred for one
//! take the places of the pictures the stream left out, once, and are never referred to.
//!
//! On the host-only backend (`host_backend`) over `test-25fps.h264`, a B picture after each P one,
//! under an SPS that allows gaps.

use crate::decoder::stateless::h264::list_command_tests::name_references;
use crate::decoder::stateless::h264::list_command_tests::SliceReferences;
use crate::decoder::stateless::h264::H264;
use crate::decoder::stateless::host_backend::HostBackend;
use crate::decoder::stateless::host_backend::HostFrame;
use crate::decoder::stateless::lost_reference_tests::assert_recovers;
use crate::decoder::stateless::lost_reference_tests::clean_decode;
use crate::decoder::stateless::lost_reference_tests::h264_allow_gaps;
use crate::decoder::stateless::lost_reference_tests::h264_stream;
use crate::decoder::stateless::lost_reference_tests::AccessUnit;
use crate::decoder::stateless::lost_reference_tests::Loss;
use crate::decoder::stateless::lost_reference_tests::Stream;
use crate::decoder::stateless::DecodeError;
use crate::decoder::stateless::StatelessDecoder;
use crate::decoder::stateless::StatelessVideoDecoder;
use crate::decoder::BlockingMode;

fn stream(reference_frames: u8) -> Stream {
    let mut stream = h264_stream(include_bytes!("../../../codec/h264/test_data/test-25fps.h264"));
    stream.units.truncate(140);
    h264_allow_gaps(&mut stream, reference_frames);
    stream
}

/// Whether other pictures may refer to the unit's.
fn is_reference(unit: &AccessUnit) -> bool {
    unit.parts.iter().any(|part| part[4] & 0x60 != 0 && matches!(part[4] & 0x1f, 1 | 5))
}

/// After a gap in front of a non-reference picture, 7.4.3 counts the next picture from the frames
/// inferred for that gap (PrevRefFrameNum), not from the last reference picture. The gap was filled
/// again at that picture, and the sliding window pushed pictures the stream refers to out for it.
#[test]
fn a_gap_before_a_non_reference_picture_is_filled_once() {
    let mut stream = stream(4);
    // The fourth P picture is left out, and a B picture is the next one. The P picture after that
    // refers to the one before the gap.
    let references = |unit: &(usize, &AccessUnit)| is_reference(unit.1);
    let (lost, _) = stream.units.iter().enumerate().filter(references).nth(4).unwrap();
    assert!(!is_reference(&stream.units[lost + 1]) && is_reference(&stream.units[lost + 2]));
    name_references(&mut stream, |slice: &SliceReferences| {
        (slice.unit == lost + 2).then(|| vec![slice.list0[1]])
    });
    let mut decoder =
        StatelessDecoder::<H264, HostBackend>::new(HostBackend::default(), BlockingMode::Blocking)
            .expect("a decoder on the host backend");
    for (at, unit) in stream.units.iter().enumerate().take(lost + 4) {
        if at == lost {
            continue;
        }
        for part in &unit.parts {
            while let Err(e) = decoder.decode(at as u64, part, &mut || Some(HostFrame)) {
                assert!(matches!(e, DecodeError::CheckEvents), "unit {at}: {e}");
                while decoder.next_event().is_some() {}
            }
            while decoder.next_event().is_some() {}
        }
    }
    let held: Vec<(u32, bool)> = decoder
        .codec
        .dpb
        .short_term_refs_iter()
        .map(|entry| entry.pic.borrow())
        .map(|pic| (pic.frame_num, pic.nonexisting))
        .collect();
    assert_eq!(held, [(2, false), (3, false), (4, true), (5, false)]);
}

/// A list modification command never names a frame inferred for a gap (8.2.5.2 c), and where one
/// does, the picture was lost (NOTE 4). The slice was decoded with no picture in that place, as
/// long as it had another reference.
#[test]
fn a_command_that_names_a_frame_inferred_for_a_gap_has_found_a_lost_picture() {
    let mut stream = stream(4);
    stream.units.retain(is_reference);
    name_references(&mut stream, |slice: &SliceReferences| {
        Some(slice.list0.iter().take(2).copied().collect())
    });
    let clean = clean_decode::<H264>(&stream);
    let second_key = 1 + stream.units[1..].iter().position(|unit| unit.key).expect("a key frame");
    for lost in 1..second_key - 1 {
        assert!(assert_recovers::<H264>(&stream, &clean, lost, Loss::NeverArrives), "unit {lost}");
    }
}
