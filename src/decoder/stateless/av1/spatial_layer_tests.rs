// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! Of the spatial layers of a temporal unit, the one shown is the highest that is both in the
//! operating point and in the unit (7.18.1): not every unit has the operating point's highest, and
//! the frames of a stream may have no layer at all.
//!
//! On the host-only backend (`host_backend`), which decodes nothing.

use crate::codec::av1::test_streams::length_delimited;
use crate::codec::av1::test_streams::low_overhead;
use crate::codec::av1::test_streams::Frame;
use crate::codec::av1::test_streams::Sequence;
use crate::codec::av1::test_streams::TestObu;
use crate::decoder::stateless::av1::Av1;
use crate::decoder::stateless::host_backend::decode_units;

/// Spatial layers 0 and 2 of temporal layer 0.
fn sequence() -> Sequence {
    Sequence { operating_points: vec![0x501], ..Default::default() }
}

fn units() -> Vec<Vec<TestObu>> {
    let sequence = sequence();
    let td = TestObu::temporal_delimiter;
    let key = |layer| sequence.frame(&Frame::shown_key()).in_layer(0, layer);
    let inter = |layer| sequence.frame(&Frame::shown_inter()).in_layer(0, layer);
    vec![
        // Pictures 0 and 1: the highest layer, which comes last.
        vec![td(), sequence.header(), key(0), inter(2)],
        // Picture 2: layer 0 alone, with padding after it.
        vec![td(), inter(0), TestObu::padding(1)],
        // Picture 3: layer 0, as layer 1 is not in the operating point.
        vec![td(), inter(0), inter(1)],
        // Pictures 4 and 5
        vec![td(), inter(0), inter(2)],
        // Picture 6: a frame without a layer.
        vec![td(), sequence.frame(&Frame::shown_inter())],
        // Picture 7 is hidden.
        vec![td(), sequence.frame(&Frame { show_frame: false, ..Frame::shown_inter() })],
        // Picture 8, the last of the stream.
        vec![td(), inter(0)],
    ]
}

const SHOWN: [(u64, usize); 6] = [(0, 1), (1, 2), (2, 3), (3, 5), (4, 6), (6, 8)];

/// The pictures shown: timestamp and number.
fn shown(units: &[Vec<u8>]) -> Vec<(u64, usize)> {
    let shown = decode_units::<Av1>(units);
    shown.iter().map(|handle| (handle.timestamp, handle.picture.index)).collect()
}

#[test]
fn the_highest_layer_of_a_unit_is_shown() {
    let low_overhead: Vec<_> = units().iter().map(|obus| low_overhead(obus)).collect();
    assert_eq!(shown(&low_overhead), SHOWN);
    let length_delimited: Vec<_> = units().iter().map(|obus| length_delimited(&[obus])).collect();
    assert_eq!(shown(&length_delimited), SHOWN);
}

/// Units handed over at once end where the next begins.
#[test]
fn units_handed_over_at_once_each_show_a_picture() {
    let all: Vec<u8> = units().iter().flat_map(|obus| low_overhead(obus)).collect();
    let pictures: Vec<usize> = shown(&[all]).iter().map(|&(_, picture)| picture).collect();
    assert_eq!(pictures, SHOWN.map(|(_, picture)| picture));
}
