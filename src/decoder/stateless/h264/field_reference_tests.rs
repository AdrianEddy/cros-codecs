// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! Which fields and frames a picture refers to by default (H.264 8.2.4.2).

use crate::codec::h264::picture::Field;
use crate::decoder::stateless::h264::coded_fields::parameter_sets;
use crate::decoder::stateless::h264::coded_fields::Coded;
use crate::decoder::stateless::h264::coded_fields::Player;
use crate::decoder::stateless::h264::coded_fields::Shape;
use crate::decoder::stateless::h264::coded_fields::Slice;
use crate::decoder::stateless::host_backend::HostBackend;

/// What the last picture of `coded` names, in its lists one after the other: the number of the
/// picture in whose surface each reference lies, and its parity.
fn references(coded: &[Coded]) -> Vec<(usize, Field)> {
    let mut player = Player::new(HostBackend::default(), &parameter_sets(4, 4, 4, false));
    for (time, pic) in coded.iter().enumerate() {
        player.decode(time, pic).unwrap_or_else(|e| panic!("picture {time}: {e}"));
    }
    player.references(coded.len() - 1).expect("it was decoded")
}

/// How a picture coded as a frame stands in a list, its two counts being equal: by the field that
/// is its first in the DPB.
const FRAME: Field = Field::Bottom;

/// Index 0 for the current picture.
fn long_term() -> Vec<Vec<u32>> {
    vec![vec![4, 1], vec![6, 0]]
}

/// keeps it. 7.4.3.3 demands this for a pair whose first field is a long-term reference.
#[test]
fn both_fields_of_a_pair_keep_their_long_term_index() {
    for idr in [false, true] {
        for shape in [Shape::Top, Shape::Bottom] {
            let first = match idr {
                true => Coded { long_term: true, ..Coded::idr(shape) },
                false => Coded { operations: long_term(), ..Coded::new(shape, true, 1, 4) },
            };
            let (frame_num, lsb) = (first.frame_num, first.lsb + 1);
            let second = Coded {
                operations: vec![vec![6, 0]],
                second: true,
                ..Coded::new(shape.opposite(), true, frame_num, lsb)
            };
            let mut coded = vec![Coded::idr(Shape::Frame), first, second];
            let last = |shape| Coded::new(shape, true, frame_num + 1, 12).with(Slice::P(4));

            let field = if shape == Shape::Top { Field::Top } else { Field::Bottom };
            let before: &[_] = if idr { &[] } else { &[(0, FRAME)] };
            coded.push(last(Shape::Frame));
            assert_eq!(references(&coded), [before, &[(1, field)]].concat(), "{idr} {shape:?}");
            coded.pop();
            coded.push(last(shape));
            let named = references(&coded);
            let pair = [(1, field), (1, field.opposite())];
            assert!(named.ends_with(&pair), "{idr} {shape:?}: {named:?}");
        }
    }
}
