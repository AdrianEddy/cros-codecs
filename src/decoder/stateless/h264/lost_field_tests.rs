// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! Fields that never came. After a reference field without a partner every picture that refers to
//! others is reported, and none is refused for it. A picture of one field says which one it has.

use crate::codec::h264::picture::Field;
use crate::decoder::stateless::h264::coded_fields::for_each_seed;
use crate::decoder::stateless::h264::coded_fields::parameter_sets;
use crate::decoder::stateless::h264::coded_fields::split;
use crate::decoder::stateless::h264::coded_fields::Bits;
use crate::decoder::stateless::h264::coded_fields::Coded;
use crate::decoder::stateless::h264::coded_fields::Player;
use crate::decoder::stateless::h264::coded_fields::Random;
use crate::decoder::stateless::h264::coded_fields::Shape;
use crate::decoder::stateless::h264::coded_fields::Slice;
use crate::decoder::stateless::h264::coded_fields::MAX_FRAME_NUM;
use crate::decoder::stateless::h264::field_output_tests::stream;
use crate::decoder::stateless::h264::MissingRef;
use crate::decoder::stateless::host_backend::HostBackend;
use crate::decoder::stateless::DecodeError;
use crate::decoder::stateless::StatelessVideoDecoder;

fn player() -> Player {
    Player::new(HostBackend::default(), &parameter_sets(4, 4, 4, false))
}

/// The pictures of `coded` whose decoding said that references were lost.
fn reported(player: &mut Player, coded: &[Coded]) -> Vec<usize> {
    let reported = coded.iter().enumerate().filter(|(time, pic)| match player.decode(*time, pic) {
        Ok(()) => false,
        Err(DecodeError::LostReferences(_)) => true,
        Err(e) => panic!("picture {time}: {e}"),
    });
    reported.map(|(time, _)| time).collect()
}

/// A reference field in the middle, and what comes after it.
fn with_lone_field(after: impl IntoIterator<Item = Coded>) -> Vec<Coded> {
    let lone = Coded::new(Shape::Top, true, 1, 4);
    [Coded::idr(Shape::Frame), lone].into_iter().chain(after).collect()
}

/// It can be a stream that has such a field by intent, so all its pictures are decoded.
#[test]
fn a_missing_reference_field_is_reported_and_nothing_is_refused() {
    let p = |shape, frame_num| Coded::new(shape, true, frame_num, 4 * frame_num).with(Slice::P(4));
    for shape in [Shape::Frame, Shape::Top, Shape::Bottom] {
        let coded = with_lone_field([2, 3, 4].map(|frame_num| p(shape, frame_num)));
        let mut player = player();
        assert_eq!(reported(&mut player, &coded), [2, 3, 4], "{shape:?}");
        player.flush();
        let shown: Vec<_> = player.shown.iter().map(|shown| shown.0).collect();
        assert_eq!(shown, [0, 1, 2, 3, 4], "{shape:?}");
        assert_eq!(player.shown[1].1, Some(Field::Top));
    }
}

/// The lost field can have changed the marking of any picture, by the sliding window or by operations,
/// and each later picture can hand that on. So every picture with lists is reported, whatever its
/// lists and whoever heard of it before, up to one that nothing before it harms.
#[test]
fn every_picture_with_lists_after_a_missing_reference_field_is_reported() {
    let i = |frame_num| Coded::new(Shape::Frame, true, frame_num, 4 * frame_num);
    let p = |frame_num, active| i(frame_num).with(Slice::P(active));
    let b = |frame_num, lsb| Coded::new(Shape::Frame, false, frame_num, lsb).with(Slice::B(1, 1));
    let reset = Coded { resets: true, count: 0, ..i(3) };
    for (after, expected) in [
        (vec![i(2), p(3, 1), i(4), p(5, 4)], vec![3, 5]),
        // A picture that is no reference hears of it first.
        (vec![b(2, 2), p(2, 1), p(3, 1)], vec![2, 3, 4]),
        // The window of four slides over the field that is left.
        (vec![i(2), i(3), i(4), i(5), p(6, 1), p(7, 1)], vec![6, 7]),
        (vec![p(2, 1), Coded::idr(Shape::Frame), p(1, 1)], vec![2]),
        (vec![p(2, 1), reset, p(1, 1)], vec![2]),
    ] {
        let coded = with_lone_field(after);
        assert_eq!(reported(&mut player(), &coded), expected, "{coded:#?}");
        let sets = parameter_sets(4, 4, 4, false);
        let mut player = Player::new(HostBackend::with_failed_pictures(), &sets);
        assert!(reported(&mut player, &coded).is_empty());
        let missing = player.decoder.backend.missing.borrow();
        let told: Vec<_> = missing.iter().map(|missing| missing.0 as usize).collect();
        assert_eq!(told, expected, "{coded:#?}");
    }
}

/// A picture without inter prediction has no lists, and after an IDR picture or operation 5 no list
/// has anything from before (8.2.5.1).
#[test]
fn a_missing_reference_field_that_harms_no_list_is_not_reported() {
    let i = |frame_num| Coded::new(Shape::Frame, true, frame_num, 4 * frame_num);
    let p = |frame_num| i(frame_num).with(Slice::P(4));
    assert!(reported(&mut player(), &with_lone_field([i(2), i(3)])).is_empty());
    let after_idr = [Coded::idr(Shape::Frame), p(1)];
    assert!(reported(&mut player(), &with_lone_field(after_idr)).is_empty());
    let reset = Coded { resets: true, count: 0, ..i(2) };
    assert!(reported(&mut player(), &with_lone_field([reset, p(1)])).is_empty());
    // A flush, as for a seek, to an I picture that is no IDR picture.
    let mut player = player();
    assert!(reported(&mut player, &with_lone_field([])).is_empty());
    player.flush();
    player.decoder.begin_at_next_unit();
    assert!(reported(&mut player, &[i(5), p(6)]).is_empty());
}

/// The leading pictures of a recovery point refer to pictures from before the start, which are no
/// loss. Those after them hear of the field.
#[test]
fn a_leading_picture_does_not_report_a_missing_field() {
    let lone = Coded::new(Shape::Top, true, 6, 24);
    let leading = Coded::new(Shape::Frame, false, 7, 28).with(Slice::B(1, 1));
    let after = Coded::new(Shape::Frame, true, 7, 48).with(Slice::P(1));
    let coded = [Coded::new(Shape::Frame, true, 5, 40), lone, leading, after];
    assert_eq!(reported(&mut player(), &coded), [3]);
}

/// 7.4.3.3, NOTE 7 and 8: a frame names frames and pairs with operations 1 and 2. Where it means a
/// pair of which one field was lost, what is left makes room too.
#[test]
fn a_frame_unmarks_what_is_left_of_a_pair() {
    for long_term in [false, true] {
        let mut lone = Coded::new(Shape::Top, true, 1, 4);
        if long_term {
            lone.operations = vec![vec![4, 1], vec![6, 0]];
        }
        let operation = if long_term { vec![2, 0] } else { vec![1, 0] };
        let frame = |frame_num| Coded::new(Shape::Frame, true, frame_num, 4 * frame_num);
        let p = |frame_num| frame(frame_num).with(Slice::P(1));
        let unmarks = Coded { operations: vec![operation], ..frame(2) };
        let coded = [Coded::idr(Shape::Frame), lone, unmarks, p(3), p(4)];
        let mut player = Player::new(HostBackend::default(), &parameter_sets(2, 2, 2, false));
        assert_eq!(reported(&mut player, &coded), [3, 4], "{long_term}");
        player.flush();
        let shown: Vec<_> = player.shown.iter().map(|shown| shown.0).collect();
        assert_eq!(shown, [0, 1, 2, 3, 4], "{long_term}");
    }
}

/// A call reports one fault. Another one waits for the next call, whatever that is, and neither
/// hides the other or changes its kind.
#[test]
fn every_fault_is_reported_in_turn() {
    let frame = |reference, frame_num, lsb| Coded::new(Shape::Frame, reference, frame_num, lsb);
    let p = |frame_num, lsb| frame(true, frame_num, lsb).with(Slice::P(1)).unit();
    for next in ["decode", "finish", "flush"] {
        let mut player = player();
        player.feed(0, &Coded::idr(Shape::Frame).unit()).unwrap();
        player.feed(1, &Coded::new(Shape::Top, true, 1, 4).unit()).unwrap();
        player.feed(2, &frame(false, 2, 8).unit()).unwrap();
        player.decoder.backend.fail_next_submit();
        // Picture 2 fails, and picture 3 misses the field.
        let first = player.feed(3, &p(2, 12)).unwrap_err();
        assert!(matches!(first, DecodeError::BackendError(_)), "{first}");
        let second = match next {
            "decode" => player.feed(4, &p(3, 16)),
            "finish" => player.decoder.finish_access_unit(),
            _ => player.decoder.flush(),
        };
        let second = second.unwrap_err();
        assert!(matches!(second, DecodeError::LostReferences(_)), "{next}: {second}");
        player.flush();
        let shown: Vec<_> = player.shown.iter().map(|shown| shown.0).collect();
        assert_eq!(shown, if next == "decode" { vec![0, 1, 3, 4] } else { vec![0, 1, 3] });
    }
}

/// A flush is a whole one whatever fails, returns the first fault that the client wasn't told of, and
/// leaves nothing for the stream after it.
#[test]
fn a_flush_ends_the_stream_with_its_faults() {
    let frame = |reference, frame_num, lsb| Coded::new(Shape::Frame, reference, frame_num, lsb);
    let p = |frame_num, lsb| frame(true, frame_num, lsb).with(Slice::P(1)).unit();
    // Of the last picture, with another one that waits, and of two that wait.
    for (waits, more) in [(false, false), (true, false), (true, true)] {
        let mut player = player();
        player.feed(0, &Coded::idr(Shape::Frame).unit()).unwrap();
        player.feed(1, &Coded::new(Shape::Top, true, 1, 4).unit()).unwrap();
        player.feed(2, &frame(false, 2, 8).unit()).unwrap();
        if waits {
            player.decoder.backend.fail_next_submit();
        }
        player.feed(3, &p(2, 12)).unwrap_err();
        player.decoder.backend.fail_next_submit();
        if more {
            player.feed(4, &p(3, 16)).unwrap_err();
        }
        player.decoder.flush().unwrap_err();
        player.feed(10, &Coded::idr(Shape::Frame).unit()).unwrap();
        player.feed(11, &p(1, 4)).unwrap();
        player.flush();
        let shown: Vec<_> = player.shown.iter().map(|shown| shown.0).collect();
        let expected: &[_] = if waits { &[0, 1, 10, 11] } else { &[0, 1, 2, 10, 11] };
        assert_eq!(shown, expected, "{waits} {more}");
    }
}

/// A change of the format ends the stream as well. The call that takes the SPS returns the fault, and
/// decoding goes on, here at I pictures that are no IDR pictures.
#[test]
fn a_change_of_the_format_ends_the_stream_with_its_faults() {
    let frame = |reference, frame_num, lsb| Coded::new(Shape::Frame, reference, frame_num, lsb);
    for (waits, last_fails) in [(false, false), (true, false), (false, true), (true, true)] {
        let mut player = player();
        player.feed(0, &Coded::idr(Shape::Frame).unit()).unwrap();
        player.feed(1, &frame(true, 1, 4).unit()).unwrap();
        player.feed(2, &Coded::new(Shape::Top, true, 2, 8).unit()).unwrap();
        player.feed(3, &frame(false, 3, 12).unit()).unwrap();
        if waits {
            player.decoder.backend.fail_next_submit();
        }
        // It misses a field.
        player.feed(4, &frame(true, 3, 16).with(Slice::P(1)).unit()).unwrap_err();
        if last_fails {
            player.decoder.backend.fail_next_submit();
        }
        let changed = player.feed(5, &parameter_sets(2, 2, 2, false));
        assert_eq!(changed.is_err(), waits || last_fails);
        for n in 4..7 {
            player.feed(n as usize + 2, &frame(true, n, 4 * n + 4).unit()).unwrap();
        }
        player.flush();
        let shown: Vec<_> = player.shown.iter().map(|shown| shown.0).collect();
        let lost = [(waits, 3), (last_fails, 4)].map(|(is_lost, time)| is_lost.then_some(time));
        let expected =
            [0, 1, 2, 3, 4, 6, 7, 8].into_iter().filter(|&time| !lost.contains(&Some(time)));
        assert_eq!(shown, expected.collect::<Vec<_>>(), "{waits} {last_fails}");
    }
}

/// The same where a slice changes the format. It refers to nothing from before, so it hears of a
/// picture that failed, and of no loss.
#[test]
fn a_slice_that_changes_the_format_hears_of_no_loss() {
    for (waits, last_fails) in [(false, false), (true, false), (false, true), (true, true)] {
        let mut player = player();
        player.feed(0, &Coded::idr(Shape::Frame).unit()).unwrap();
        player.feed(1, &Coded::new(Shape::Top, true, 1, 4).unit()).unwrap();
        player.feed(2, &Coded::new(Shape::Frame, false, 2, 8).unit()).unwrap();
        if waits {
            player.decoder.backend.fail_next_submit();
        }
        let p = Coded::new(Shape::Frame, true, 2, 12).with(Slice::P(1));
        player.feed(3, &p.unit()).unwrap_err();
        // The sets are stored, and the first slice that refers to them changes the format.
        for unit in split(&parameter_sets(2, 2, 2, false)) {
            player.decoder.keep_parameter_set(unit).unwrap();
        }
        if last_fails {
            player.decoder.backend.fail_next_submit();
        }
        let changed = player.feed(4, &Coded::idr(Shape::Frame).unit());
        let only_fails = matches!(changed, Err(DecodeError::BackendError(_)));
        assert!(if last_fails { only_fails } else { changed.is_ok() }, "{waits} {changed:?}");
        player.feed(5, &Coded::new(Shape::Frame, true, 1, 4).with(Slice::P(1)).unit()).unwrap();
        player.flush();
        let shown: Vec<_> = player.shown.iter().map(|shown| shown.0).collect();
        let lost = [(waits, 2), (last_fails, 3)].map(|(is_lost, time)| is_lost.then_some(time));
        let expected = (0..6).filter(|&time| !lost.contains(&Some(time)));
        assert_eq!(shown, expected.collect::<Vec<_>>(), "{waits} {last_fails}");
    }
}

/// The first picture of a new format can't be read. What comes after it refers to it, and is refused up
/// to the next IDR picture, whether the SPS came with the stream or was stored before.
#[test]
fn a_lost_first_picture_of_a_new_format_is_not_forgotten() {
    for stored in [false, true] {
        let mut player = player();
        player.feed(0, &Coded::idr(Shape::Frame).unit()).unwrap();
        let sets = parameter_sets(2, 2, 2, false);
        if stored {
            for unit in split(&sets) {
                player.decoder.keep_parameter_set(unit).unwrap();
            }
        } else {
            player.feed(1, &sets).unwrap();
        }
        // An IDR slice that names a PPS that never came.
        let unreadable = Bits::default().ue(0).ue(7).ue(9).u(16, 0).nal(0x65);
        player.feed(1, &unreadable).unwrap_err();
        for frame_num in 1..3 {
            let p = Coded::new(Shape::Frame, true, frame_num, 4 * frame_num).with(Slice::P(1));
            let refused = player.feed(1 + frame_num as usize, &p.unit());
            assert!(matches!(refused, Err(DecodeError::LostReferences(_))), "{stored} {refused:?}");
        }
        player.feed(4, &Coded::idr(Shape::Frame).unit()).unwrap();
        player.flush();
        assert_eq!(player.shown, [(0, None), (4, None)], "{stored}");
    }
}

/// A reference picture finds no room. The IDR picture after it needs nothing of it, and is decoded, also
/// where it begins another format. The client hears of the loss with it.
#[test]
fn an_idr_picture_behind_a_picture_without_room_is_decoded() {
    for new_format in [false, true] {
        let mut player = Player::new(HostBackend::default(), &parameter_sets(1, 1, 1, false));
        player.feed(0, &Coded::idr(Shape::Frame).unit()).unwrap();
        // Its operation names no picture, so the first one stays.
        let operations = vec![vec![1, 5]];
        let full = Coded { operations, ..Coded::new(Shape::Frame, true, 1, 4) };
        player.feed(1, &full.unit()).unwrap();
        if new_format {
            for unit in split(&parameter_sets(2, 2, 2, false)) {
                player.decoder.keep_parameter_set(unit).unwrap();
            }
        }
        let heard = player.feed(2, &Coded::idr(Shape::Frame).unit());
        assert!(matches!(heard, Err(DecodeError::LostReferences(_))), "{new_format} {heard:?}");
        let p = Coded::new(Shape::Frame, true, 1, 4).with(Slice::P(1));
        player.feed(3, &p.unit()).unwrap();
        player.flush();
        let shown: Vec<_> = player.shown.iter().map(|shown| shown.0).collect();
        assert_eq!(shown, [0, 2, 3], "{new_format}");
    }
}

/// 7.4.3: a reference field that has the frame_num of the one before it is its second field,
/// whatever unreadable unit came between. Nothing is missing, and a frame refers to the pair.
#[test]
fn reference_fields_are_a_pair_across_an_unreadable_unit() {
    for finishes in [false, true] {
        let mut player = player();
        let feed = |player: &mut Player, time, unit: &[u8]| {
            let fed = player.feed(time, unit);
            if finishes {
                fed.and(player.decoder.finish_access_unit())
            } else {
                fed
            }
        };
        let field = |shape, lsb| Coded::new(shape, true, 1, lsb).unit();
        feed(&mut player, 0, &Coded::idr(Shape::Frame).unit()).unwrap();
        feed(&mut player, 1, &field(Shape::Top, 4)).unwrap();
        // A slice that names a PPS that never came.
        feed(&mut player, 2, &Bits::default().ue(0).ue(7).ue(9).u(16, 0).nal(0x01)).unwrap_err();
        feed(&mut player, 3, &field(Shape::Bottom, 5)).unwrap();
        let p = Coded::new(Shape::Frame, true, 2, 8).with(Slice::P(1));
        feed(&mut player, 4, &p.unit()).unwrap();
        player.flush();
        assert_eq!(player.references(4).unwrap(), [(1, Field::Top)], "{finishes}");
        assert_eq!(player.shown, [(0, None), (1, None), (4, None)], "{finishes}");
    }
}

/// A backend that keeps failed pictures is told of the missing field by its number (8.2.4.1), also
/// where the DPB holds nothing of its frame any more: it says how long ago the loss was.
#[test]
fn a_backend_hears_which_field_is_missing() {
    let missing = |coded: &[Coded]| {
        let sets = parameter_sets(4, 4, 4, false);
        let mut player = Player::new(HostBackend::with_failed_pictures(), &sets);
        assert!(reported(&mut player, coded).is_empty());
        let missing = player.decoder.backend.missing.borrow();
        missing.iter().map(|&(_, which)| which).collect::<Vec<_>>()
    };
    let short = |pic_num| MissingRef::ShortTerm { pic_num };
    for (shape, pic_num) in [(Shape::Frame, 1), (Shape::Top, 2), (Shape::Bottom, 3)] {
        let p = Coded::new(shape, true, 2, 8).with(Slice::P(1));
        assert_eq!(missing(&with_lone_field([p])), [short(pic_num)], "the bottom field of 1");
    }
    // frame_num starts over twice (8-27).
    let i = |n: u32| Coded::new(Shape::Frame, true, n % MAX_FRAME_NUM, 4 * n);
    let p = |n| i(n).with(Slice::P(1));
    let coded = with_lone_field((2..=600).map(|n| if n % 200 == 0 { p(n) } else { i(n) }));
    let max = MAX_FRAME_NUM as i32;
    assert_eq!(missing(&coded), [short(1), short(1 - max), short(1 - 2 * max)]);
}

/// 8.2.4.1: a frame has no number for a field without a partner. One that names it refers to the
/// pair as it was.
#[test]
fn a_command_of_a_frame_does_not_find_the_field_that_is_left() {
    // Short-term: the picture number 1 less than its own. Long-term: index 0.
    let short = (Vec::new(), [0, 0]);
    let long = (vec![vec![4, 1], vec![6, 0]], [2, 0]);
    for (operations, command) in [short, long] {
        let mut lone = Coded::new(Shape::Bottom, true, 1, 5);
        lone.operations = operations;
        let p = Coded::new(Shape::Frame, true, 2, 8).with(Slice::P(1));
        let p = Coded { command: Some(command), ..p };
        let coded = [Coded::idr(Shape::Frame), lone, p, Coded::new(Shape::Frame, true, 3, 12)];
        let mut player = player();
        // The P picture isn't decoded, so what follows it is refused.
        assert_eq!(reported(&mut player, &coded), [2, 3]);
        assert_eq!(player.references(2), None);
    }
}

/// 7.4.3: after a reference field, only the field that completes its pair has its frame_num again.
/// Another picture that has it follows one that was lost, and what comes then is refused up to the
/// next IDR picture, whether that picture is a reference or not.
#[test]
fn a_frame_num_that_repeats_says_that_a_reference_field_was_lost() {
    for shape in [Shape::Top, Shape::Frame] {
        for reference in [true, false] {
            let next = Coded::new(shape, reference, 1, 8);
            let refused = Coded::new(Shape::Frame, true, 2, 12);
            let coded = with_lone_field([next, refused, Coded::idr(Shape::Frame)]);
            assert_eq!(reported(&mut player(), &coded), [2, 3], "{shape:?} {reference}");
        }
    }
}

/// Decoding can begin at a picture that is no IDR picture. The gap before a pair is its first
/// field's, and the second one finds it.
#[test]
fn decoding_begins_at_a_non_reference_pair() {
    for (gaps, refs) in [(true, 4), (true, 2), (false, 4)] {
        let mut player = Player::new(HostBackend::default(), &parameter_sets(refs, 0, 4, gaps));
        let first = Coded::new(Shape::Top, false, 5, 20);
        let second = Coded::new(Shape::Bottom, false, 5, 21);
        let later = (5..11).map(|n| Coded::new(Shape::Frame, true, n, 4 * n + 4));
        let coded: Vec<_> = [first, second].into_iter().chain(later).collect();
        // Without gaps allowed, the first reference after the start is no loss either: nothing
        // was decoded before it that it could follow.
        let reported = reported(&mut player, &coded);
        player.flush();
        let shown: Vec<_> = player.shown.iter().map(|shown| shown.0).collect();
        if gaps {
            assert!(reported.is_empty(), "{refs}: {reported:?}");
            assert_eq!(shown, [0, 2, 3, 4, 5, 6, 7], "{refs}");
        } else {
            assert_eq!(shown[0], 0);
            assert!(!reported.contains(&1));
        }
        assert_eq!(player.shown[0].1, None, "it is a whole picture");
    }
}

/// A picture that can't be read, or that the backend fails, stood between a field and the next
/// one: they are no pair.
#[test]
fn a_field_is_not_paired_across_a_lost_picture() {
    for finishes in [false, true] {
        for fails in [false, true] {
            let sets = parameter_sets(1, 2, 2, false);
            let mut player = Player::new(HostBackend::default(), &sets);
            let decode = |player: &mut Player, time, unit: &[u8]| {
                let decoded = player.feed(time, unit).is_ok();
                let finished = !finishes || player.decoder.finish_access_unit().is_ok();
                decoded && finished
            };
            assert!(decode(&mut player, 0, &Coded::idr(Shape::Frame).unit()));
            assert!(decode(&mut player, 1, &Coded::new(Shape::Top, false, 1, 4).unit()));
            let mut refused = 0;
            if fails {
                // The second field of the pair: its submit fails, when it or the next one ends it.
                if !finishes {
                    player.decoder.finish_access_unit().unwrap();
                }
                player.decoder.backend.fail_next_submit();
                refused += u32::from(!decode(
                    &mut player,
                    2,
                    &Coded::new(Shape::Bottom, false, 1, 5).unit(),
                ));
            } else {
                // A slice that names a PPS that never came.
                let unreadable = Bits::default().ue(0).ue(7).ue(9).u(16, 0).nal(0x01);
                refused += u32::from(!decode(&mut player, 2, &unreadable));
            }
            refused +=
                u32::from(!decode(&mut player, 3, &Coded::new(Shape::Bottom, false, 1, 9).unit()));
            assert_eq!(refused, 1, "{finishes} {fails}");
            player.flush();
            let (top, bottom) = (Some(Field::Top), Some(Field::Bottom));
            assert_eq!(player.shown, [(0, None), (1, top), (3, bottom)], "{finishes} {fails}");
        }
    }
}

/// 3.36, 3.37: a pair is two reference fields or two others. A non-reference field after a
/// reference field of its frame_num, which 7.4.3 doesn't allow, is taken for its second one.
#[test]
fn which_fields_are_a_pair() {
    let field = |shape, reference| Coded::new(shape, reference, 1, 4);
    let idr = Coded { reference: true, ..Coded::idr(Shape::Bottom) };
    let reset = Coded { resets: true, count: 0, ..field(Shape::Bottom, true) };
    for (first, second, paired) in [
        (field(Shape::Top, true), field(Shape::Bottom, true), true),
        (field(Shape::Top, false), field(Shape::Bottom, false), true),
        (field(Shape::Top, true), field(Shape::Bottom, false), true),
        (field(Shape::Top, false), field(Shape::Bottom, true), false),
        (field(Shape::Top, true), reset, false),
        (Coded { frame_num: 0, ..Coded::idr(Shape::Top) }, idr, false),
    ] {
        let mut player = player();
        let about = format!("{first:?} {second:?}");
        player.decode(0, &Coded::idr(Shape::Frame)).unwrap();
        player.decode(1, &first).unwrap();
        player.decode(2, &second).unwrap();
        player.flush();
        let (top, bottom) = (Some(Field::Top), Some(Field::Bottom));
        let expected: &[_] = if paired { &[(1, None)] } else { &[(1, top), (2, bottom)] };
        assert_eq!(player.shown[1..], *expected, "{about}");
    }
}

/// One picture of a stream is missing. Every later one refers to what it refers to in the whole
/// stream, or the client, or a backend that keeps failed pictures, hears of it with that picture. And
/// what was decoded comes out, once. The missing one can have had operations, which the others then
/// lack. A later one can be left without room in the DPB by that, and the client hears that it was
/// refused.
///
/// There is one exception. Where the first field of a pair is missing, nothing tells the second
/// one from a first field, so it refers to what is there. A reference field comes out as a picture
/// of one field then. Another one can be taken for the first field of the next pair (3.36).
#[test]
fn no_picture_refers_to_wrong_ones_without_a_report() {
    let counts = for_each_seed(3000, |seed| {
        let mut random = Random::of(seed);
        let buffering = 1 + random.below(4);
        let refs = 1 + random.below(buffering);
        let coded = stream(&mut random, refs, buffering, true).into_iter().map(|(pic, _)| {
            let mut active = || 1 + random.below(3);
            let slice = match active() {
                _ if pic.idr => Slice::I,
                1 => Slice::I,
                2 => Slice::P(active()),
                _ => Slice::B(active(), active()),
            };
            pic.with(slice)
        });
        let coded: Vec<_> = coded.collect();
        let sets = parameter_sets(refs, buffering, buffering, false);
        let about = |lost| {
            format!(
                "seed {seed}, without {lost:?}: {:#?}",
                coded.iter().enumerate().collect::<Vec<_>>()
            )
        };
        let play = |lost: Option<usize>| {
            let keeps_failed = seed % 2 == 1;
            let backend = if keeps_failed {
                HostBackend::with_failed_pictures()
            } else {
                HostBackend::default()
            };
            let mut player = Player::new(backend, &sets);
            let mut heard = Vec::new();
            let mut refused = 0;
            for (time, pic) in coded.iter().enumerate().filter(|(time, _)| Some(*time) != lost) {
                let fed = player.feed(time, &pic.unit());
                let finished = player.decoder.finish_access_unit();
                for fault in [fed, finished].into_iter().filter_map(Result::err) {
                    let DecodeError::LostReferences(why) = fault else {
                        panic!("picture {time}: {fault}: {}", about(lost));
                    };
                    heard.push(time);
                    refused += usize::from(why.to_string() == "DPB is full");
                }
            }
            player.flush();
            heard
                .extend(player.decoder.backend.missing.borrow().iter().map(|told| told.0 as usize));
            (player, heard, refused)
        };
        // The access unit that each named field is of.
        let named = |player: &Player, time: usize| {
            let references = player.references(time)?;
            let unit = |(surface, parity): (usize, Field)| {
                let own = match coded[surface].shape {
                    Shape::Frame => true,
                    shape => (shape == Shape::Bottom) == (parity == Field::Bottom),
                };
                (surface + usize::from(!own), parity)
            };
            Some(references.into_iter().map(unit).collect::<Vec<_>>())
        };
        let (whole, heard, _) = play(None);
        assert_eq!(heard, [], "{}", about(None));
        // Without one that resets the numbers the later ones have no meaning.
        let can_be_lost = |time: &usize| !coded[*time].idr && !coded[*time].resets;
        let can_be_lost: Vec<_> = (0..coded.len()).filter(can_be_lost).collect();
        let lost = *random.pick(&can_be_lost).unwrap();
        let (damaged, heard, refused) = play(Some(lost));
        let is_left = |time: usize| time == lost + 1 && coded[time].second;
        for time in 0..coded.len() {
            if is_left(time) && coded[time].reference && !heard.contains(&time) {
                let only_field = damaged.shown.iter().find(|shown| shown.0 == time).unwrap().1;
                assert!(only_field.is_some(), "{}", about(Some(lost)));
            }
            if time == lost || is_left(time) || heard.contains(&time) {
                continue;
            }
            assert_eq!(
                named(&damaged, time),
                named(&whole, time),
                "picture {time}, {}",
                about(Some(lost))
            );
        }
        if !coded[lost].reference {
            assert_eq!(heard, [], "{}", about(Some(lost)));
        }
        let mut shown: Vec<_> = damaged.shown.iter().map(|shown| shown.0).collect();
        let submitted = damaged.decoder.backend.submitted();
        assert_eq!(shown.len() + refused, submitted, "{}", about(Some(lost)));
        shown.sort();
        assert!(shown.windows(2).all(|w| w[0] < w[1]), "{shown:?}, {}", about(Some(lost)));
        let had_operations = !coded[lost].operations.is_empty();
        [usize::from(coded[lost].reference), had_operations.into(), usize::from(!heard.is_empty())]
    });
    assert!(counts.iter().all(|&count| count > 500), "{counts:?}");
}
