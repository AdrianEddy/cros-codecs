// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! A frame ends with its last tile, wherever that comes: a frame OBU may hold only the first of its
//! tile groups (5.10), and the frame after it in the temporal unit is coded against what this one
//! left in the reference slots (7.4, 7.20).
//!
//! On the host-only backend (`host_backend`), which decodes nothing.

use crate::codec::av1::test_streams::low_overhead;
use crate::codec::av1::test_streams::Frame;
use crate::codec::av1::test_streams::Sequence;
use crate::codec::av1::test_streams::TestObu;
use crate::codec::av1::test_streams::INTER_FRAME;
use crate::decoder::stateless::av1::Av1;
use crate::decoder::stateless::host_backend::decode_units;

fn sequence() -> Sequence {
    Sequence { frame_ids: Some((2, 0)), order_hint_bits: 5, two_tiles: true, ..Default::default() }
}

/// The pictures shown, each with its references, by number.
fn decode(units: &[Vec<TestObu>]) -> Vec<(usize, Vec<Option<usize>>)> {
    let units: Vec<_> = units.iter().map(|obus| low_overhead(obus)).collect();
    decode_units::<Av1>(&units)
        .iter()
        .map(|handle| {
            let references = handle.picture.references.iter();
            let references = references.map(|r| r.as_ref().map(|r| r.index)).collect();
            (handle.picture.index, references)
        })
        .collect()
}

/// A frame predicted from the one before it, in slot 0, that takes its place.
fn next(id: u32, show_frame: bool) -> Frame {
    Frame {
        frame_type: INTER_FRAME,
        show_frame,
        id,
        order_hint: id,
        refresh_frame_flags: 1,
        ref_ids: [id - 1; 7],
        ..Default::default()
    }
}

fn first_unit() -> Vec<TestObu> {
    let key = Frame { id: 1, order_hint: 1, ..Frame::shown_key() };
    vec![TestObu::temporal_delimiter(), sequence().header(), sequence().frame(&key)]
}

#[test]
fn tile_groups_after_a_frame_obu_belong_to_its_frame() {
    let units = [
        first_unit(),
        vec![
            TestObu::temporal_delimiter(),
            sequence().frame_of(&next(2, false), 0..=0),
            TestObu::padding(3),
            sequence().tile_group_of(1..=1),
            sequence().frame_of(&next(3, true), 0..=0),
            sequence().tile_group_of(1..=1),
        ],
        vec![TestObu::temporal_delimiter(), sequence().frame(&next(4, true))],
    ];
    let expected = [(0, vec![]), (2, vec![Some(1); 7]), (3, vec![Some(2); 7])];
    assert_eq!(decode(&units), expected);
}

#[test]
fn a_frame_header_is_read_against_the_frame_before_it_in_its_unit() {
    let units = [
        first_unit(),
        vec![
            TestObu::temporal_delimiter(),
            sequence().frame_header(&next(2, false)),
            sequence().tile_group_of(0..=1),
            sequence().frame_header(&next(3, false)),
            sequence().tile_group_of(0..=0),
            sequence().tile_group_of(1..=1),
            sequence().frame(&next(4, false)),
            sequence().frame_header(&next(5, true)),
            sequence().tile_group_of(0..=1),
            TestObu::padding(1),
        ],
    ];
    assert_eq!(decode(&units), [(0, vec![]), (4, vec![Some(3); 7])]);
}
