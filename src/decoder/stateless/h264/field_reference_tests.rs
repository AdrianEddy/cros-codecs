// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! Which fields and frames a picture refers to by default, where a field has no partner, or a frame
//! has one field marked (H.264 8.2.4.2).

use crate::codec::h264::picture::Field;
use crate::decoder::stateless::h264::coded_fields::parameter_sets;
use crate::decoder::stateless::h264::coded_fields::Coded;
use crate::decoder::stateless::h264::coded_fields::Player;
use crate::decoder::stateless::h264::coded_fields::Shape;
use crate::decoder::stateless::h264::coded_fields::Slice;
use crate::decoder::stateless::host_backend::HostBackend;
use crate::decoder::stateless::DecodeError;

/// What the last picture of `coded` names, in its lists one after the other: the number of the
/// picture in whose surface each reference lies, and its parity.
fn references(coded: &[Coded]) -> Vec<(usize, Field)> {
    let mut player = Player::new(HostBackend::default(), &parameter_sets(4, 4, 4, false));
    for (time, pic) in coded.iter().enumerate() {
        match player.decode(time, pic) {
            // A reference field without a partner is reported, and the picture decoded.
            Ok(()) | Err(DecodeError::LostReferences(_)) => (),
            Err(e) => panic!("picture {time}: {e}"),
        }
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

/// A frame refers to no field without a partner (8.2.4.2.1, 8.2.4.2.3), a field does (8.2.4.2.2,
/// 8.2.4.2.4), whether it is a short-term or a long-term reference.
#[test]
fn only_a_field_refers_to_a_field_without_a_partner() {
    for operations in [Vec::new(), long_term()] {
        let lone = Coded { operations, ..Coded::new(Shape::Top, true, 1, 8) };
        let before = [Coded::idr(Shape::Frame), lone];
        let with = |last: Coded| references(&[&before[..], &[last]].concat());
        let pic = |shape, slice| Coded::new(shape, false, 2, 4).with(slice);

        let frame = (0, FRAME);
        assert_eq!(with(pic(Shape::Frame, Slice::P(4))), [frame]);
        assert_eq!(with(pic(Shape::Frame, Slice::B(4, 4))), [frame, frame]);

        let named = |slice| {
            let named = with(pic(Shape::Top, slice));
            named.iter().filter(|reference| **reference == (1, Field::Top)).count()
        };
        assert_eq!(named(Slice::P(4)), 1);
        assert_eq!(named(Slice::B(4, 4)), 2);
    }
}

/// 8.2.5.4.6: the index that operation 6 gives to a second field is its first one's already, which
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

/// NOTE 3 of 7.4.3.3: operation 2 can name a picture that got its long-term index from an
/// operation 3 before it.
#[test]
fn an_operation_names_a_picture_by_the_index_it_just_got() {
    let frame = |frame_num| Coded::new(Shape::Frame, true, frame_num, 4 * frame_num);
    // Frame 1 gets index 1, and loses its marking.
    let second = Coded { operations: vec![vec![4, 2], vec![3, 0, 1], vec![2, 1]], ..frame(2) };
    let last = frame(3).with(Slice::P(4));
    let named = references(&[Coded::idr(Shape::Frame), frame(1), second, last]);
    assert_eq!(named, [(2, FRAME), (0, FRAME)]);
}

/// 8.2.4.2.4: both lists of a B field end with the long-term fields.
#[test]
fn both_lists_of_a_b_field_have_the_long_term_fields() {
    let long_term = Coded { operations: long_term(), ..Coded::new(Shape::Frame, true, 1, 8) };
    let last = Coded::new(Shape::Top, false, 2, 4).with(Slice::B(4, 4));
    let named = references(&[Coded::idr(Shape::Frame), long_term, last]);
    let short_term = [(0, Field::Top), (0, Field::Bottom)];
    let long_term = [(1, Field::Top), (1, Field::Bottom)];
    // Being the same, they begin with the first two entries the other way round.
    let swapped = [short_term[1], short_term[0]];
    assert_eq!(named, [short_term, long_term, swapped, long_term].concat());
}
