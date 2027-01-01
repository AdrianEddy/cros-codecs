// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! When the H.264 DPB outputs a picture: as soon as the stream's reorder limit (E.2.1) or the
//! client says that no later one can precede it, and never before one that does.

use super::Dpb;
use crate::codec::h264::parser::Level;
use crate::codec::h264::parser::Profile;
use crate::codec::h264::parser::Sps;
use crate::codec::h264::picture::Field;
use crate::codec::h264::picture::PictureData;
use crate::codec::h264::picture::RcPictureData;
use crate::codec::h264::picture::Reference;
use crate::codec::output_order::OutputOrder;

/// A reference picture at `order_count`, also its timestamp, the second field of `first` where
/// there is one.
fn picture(field: Field, order_count: i32, first: Option<&RcPictureData>) -> RcPictureData {
    let mut pic = PictureData::default();
    if let Some(first) = first {
        pic.set_first_field_to(first);
    }
    pic.field = field;
    pic.pic_order_cnt = order_count;
    pic.timestamp = order_count as u64;
    pic.set_reference(Reference::ShortTerm, false);
    pic.into_rc()
}

/// Store `pic` under `handle` as the decoder does, and answer what comes out.
fn decode(dpb: &mut Dpb<i32>, pic: &RcPictureData, handle: i32) -> Vec<i32> {
    let mut out = Vec::new();
    if !pic.borrow().is_second_field() {
        dpb.close_field(&mut out);
    }
    dpb.note_decoded(&pic.borrow());
    dpb.bump_as_needed(&pic.borrow(), &mut out);
    dpb.store_picture(pic.clone(), Some(handle)).unwrap();
    dpb.output_ready(&mut out);
    out
}

/// [`decode`] of the frame at `order_count`, which is also its handle.
fn frame(dpb: &mut Dpb<i32>, order_count: i32) -> Vec<i32> {
    decode(dpb, &picture(Field::Frame, order_count, None), order_count)
}

/// A buffer for a stream that states how many frames it reorders.
fn dpb(max_num_reorder_frames: usize) -> Dpb<i32> {
    let mut dpb = Dpb::default();
    dpb.set_limits(16, max_num_reorder_frames);
    dpb.states_reordering = max_num_reorder_frames > 0;
    dpb
}

fn drain(dpb: &mut Dpb<i32>) -> Vec<i32> {
    let mut out = Vec::new();
    dpb.drain(&mut out);
    out
}

const fn index(to_come: i64, decoding_times: bool) -> OutputOrder {
    OutputOrder::Indexed { to_come, decoding_times }
}

#[test]
fn a_frame_comes_out_once_more_wait_than_may_be_reordered() {
    // A pyramid: 0, 8, 4, 2, 6. Two frames, 8 and 4, precede 2 and follow it.
    let mut pyramid = dpb(2);
    let out: Vec<_> = [0, 8, 4, 2, 6].map(|count| frame(&mut pyramid, count)).into();
    assert_eq!(out, [vec![], vec![], vec![0], vec![2], vec![4]]);
    assert_eq!(drain(&mut pyramid), [6, 8]);

    let mut in_order = dpb(0);
    assert_eq!([0, 2, 4].map(|count| frame(&mut in_order, count)), [[0], [2], [4]]);
}

#[test]
fn a_cleared_dpb_keeps_the_limit() {
    let mut dpb = dpb(1);
    frame(&mut dpb, 0);
    dpb.clear();
    assert!(dpb.is_empty());
    assert_eq!(dpb.max_num_pics(), 16);
    assert!(frame(&mut dpb, 8).is_empty(), "a picture may still precede it");
    assert_eq!(frame(&mut dpb, 4), [4]);
}

#[test]
fn a_complementary_pair_is_one_frame_and_nothing_overtakes_its_first_field() {
    let mut dpb = dpb(1);
    dpb.set_interlaced(true);
    // One frame of two fields waits: that is one, not two.
    let top = picture(Field::Top, 8, None);
    assert!(decode(&mut dpb, &top, 8).is_empty());
    assert!(decode(&mut dpb, &picture(Field::Bottom, 9, Some(&top)), 8).is_empty());

    // The first field of a frame that goes before it. 8 has to wait for the second one, however
    // many wait and whatever the client knows.
    let bottom = picture(Field::Bottom, 4, None);
    assert!(decode(&mut dpb, &bottom, 4).is_empty());
    let mut out = Vec::new();
    dpb.rule.set_order(OutputOrder::Decoding);
    dpb.output_ready(&mut out);
    assert!(out.is_empty());
    dpb.rule.set_order(OutputOrder::Stated);
    assert_eq!(decode(&mut dpb, &picture(Field::Top, 5, Some(&bottom)), 4), [4]);

    // One that goes after it lets it out: its frame is decoded after 8 and shown after it.
    assert_eq!(decode(&mut dpb, &picture(Field::Top, 12, None), 12), [8]);

    // Its second field never came: it is a picture by itself.
    assert_eq!(frame(&mut dpb, 20), [12]);
    assert_eq!(frame(&mut dpb, 16), [16]);
}

/// An index says of each picture whether an earlier one is still to come, sooner than the limit
/// does and also where the limit is too low.
#[test]
fn an_index_says_whose_turn_it_is() {
    for stated in [16, 0] {
        let mut dpb = dpb(stated);
        let mut out = Vec::new();
        for (count, to_come) in [(0, 2), (8, 2), (4, 2), (2, 6), (6, i64::MAX)] {
            dpb.rule.set_order(index(to_come, false));
            out.push(frame(&mut dpb, count));
        }
        let expected: [&[i32]; 5] = [&[0], &[], &[], &[2, 4], &[6, 8]];
        assert_eq!(out, expected, "{stated} stated");
        assert_eq!(dpb.num_ref_frames(), 5, "the references stay");
        assert!(drain(&mut dpb).is_empty(), "each picture comes out once");
    }
}

/// A sample table that lost the order: B pictures whose times are those they are decoded at.
#[test]
fn an_index_that_lost_the_order_misplaces_one_picture_at_most() {
    let coded = [0, 8, 4, 2, 6, 16, 12, 10, 14];
    let play = |mut dpb: Dpb<i32>, decoding_times| {
        let mut out = Vec::new();
        for (time, count) in coded.into_iter().enumerate() {
            let pic = picture(Field::Frame, count, None);
            pic.borrow_mut().timestamp = time as u64;
            dpb.rule.set_order(index(time as i64 + 1, decoding_times));
            out.extend(decode(&mut dpb, &pic, count));
        }
        out.extend(drain(&mut dpb));
        out
    };
    // The stream states its reordering: the index is not used at all.
    assert_eq!(play(dpb(2), true), [0, 2, 4, 6, 8, 10, 12, 14, 16]);
    // It states nothing, or some offsets of the table survived: 4 shows that 8 came too soon.
    let mut unstated = dpb(16);
    unstated.states_reordering = false;
    assert_eq!(play(unstated, true), [0, 8, 2, 4, 6, 10, 12, 14, 16]);
    assert_eq!(play(dpb(2), false), [0, 8, 2, 4, 6, 10, 12, 14, 16]);
    // It states that there is none: two pictures, and then the full buffer decides.
    assert_eq!(play(dpb(0), true), [0, 8, 4, 2, 6, 10, 12, 14, 16]);
}

/// Two waiting frames at one order count, as in a damaged stream, each come out once.
#[test]
fn two_frames_at_one_order_count_come_out_once_each() {
    let mut dpb = dpb(0);
    assert_eq!(decode(&mut dpb, &picture(Field::Frame, 4, None), 1), [1]);
    assert_eq!(decode(&mut dpb, &picture(Field::Frame, 4, None), 2), [2]);
    assert!(drain(&mut dpb).is_empty());
}

/// A picture that is no reference, in a buffer of one frame that is full.
fn beside_a_full_buffer(field: Field, order_count: i32) -> PictureData {
    let mut pic = PictureData::default();
    pic.field = field;
    pic.pic_order_cnt = order_count;
    pic
}

/// C.4.5.2: a picture is output without being stored only if it precedes all that wait. One at the
/// same order count, as in a damaged stream, doesn't.
#[test]
fn a_picture_at_the_count_of_one_that_waits_comes_after_it() {
    let mut dpb = Dpb::default();
    dpb.set_limits(1, 1);
    let mut out = Vec::new();
    dpb.store_or_output(beside_a_full_buffer(Field::Frame, 4), Some(1), &mut out).unwrap();
    dpb.store_or_output(beside_a_full_buffer(Field::Frame, 4), Some(2), &mut out).unwrap();
    assert_eq!(out, [1]);
    assert_eq!(drain(&mut dpb), [2]);
}

/// A field that was output without being stored counts for what the order is taken from: an index
/// that has a picture come after one that it precedes is wrong.
#[test]
fn a_field_that_is_not_stored_is_noted_in_the_output_order() {
    let mut dpb = dpb(1);
    dpb.set_limits(1, 1);
    dpb.set_interlaced(true);
    let mut out = Vec::new();
    // A reference that was shown fills the buffer.
    dpb.rule.set_order(index(1, false));
    assert_eq!(frame(&mut dpb, 0), [0]);
    dpb.store_or_output(beside_a_full_buffer(Field::Top, 8), Some(8), &mut out).unwrap();
    assert!(out.is_empty(), "its second field can follow");
    dpb.close_field(&mut out);
    assert_eq!(out, [8]);
    dpb.note_decoded(&beside_a_full_buffer(Field::Frame, 4));
    assert!(dpb.rule.is_disproved());
}

/// C.4.4: a frame that was shown and is no reference any more takes no room, so it pushes nothing
/// out before its turn.
#[test]
fn a_released_frame_makes_room_before_any_picture_is_pushed_out() {
    let mut dpb = Dpb::default();
    dpb.set_limits(2, 2);
    dpb.rule.set_order(index(4, false));
    assert_eq!(frame(&mut dpb, 0), [0]);
    assert!(frame(&mut dpb, 8).is_empty());
    // The next picture's marking releases frame 0.
    dpb.entries()[0].pic.borrow_mut().set_reference(Reference::None, false);
    assert!(frame(&mut dpb, 4).is_empty(), "4 goes before 8");
    assert_eq!(drain(&mut dpb), [4, 8]);
}

#[test]
fn the_reorder_limit_is_the_stated_or_the_inferred_one() {
    // Level 4 holds 4 frames of this size.
    let sps = || Sps {
        profile_idc: Profile::High as u8,
        level_idc: Level::L4,
        pic_width_in_mbs_minus1: 119,
        pic_height_in_map_units_minus1: 67,
        frame_mbs_only_flag: true,
        max_num_ref_frames: 2,
        ..Default::default()
    };
    assert_eq!(sps().max_num_reorder_frames(), 4, "nothing stated: MaxDpbFrames");
    assert!(!sps().states_reordering());

    let stated = |frames| {
        let mut sps = Sps { vui_parameters_present_flag: true, ..sps() };
        sps.vui_parameters.max_num_reorder_frames = frames;
        sps.vui_parameters.max_dec_frame_buffering = 3;
        sps.vui_parameters.bitstream_restriction_flag = true;
        sps
    };
    assert_eq!(stated(0).max_num_reorder_frames(), 0);
    assert_eq!(stated(2).max_num_reorder_frames(), 2);
    assert_eq!([0, 2].map(|frames| stated(frames).states_reordering()), [false, true]);
    assert_eq!(stated(9).max_num_reorder_frames(), 3, "no more than the DPB holds");
    let mut unrestricted = stated(1);
    unrestricted.vui_parameters.bitstream_restriction_flag = false;
    assert_eq!(unrestricted.max_num_reorder_frames(), 4, "a VUI without the restriction");

    for profile_idc in [44, 86, 100, 110, 122, 244] {
        let intra = Sps { profile_idc, constraint_set3_flag: true, ..sps() };
        assert_eq!(
            intra.max_num_reorder_frames(),
            0,
            "profile {profile_idc} codes no inter picture"
        );
    }
    let main = Sps { profile_idc: 77, constraint_set3_flag: true, ..sps() };
    assert_eq!(main.max_num_reorder_frames(), 4);
    let in_decoding_order = Sps { pic_order_cnt_type: 2, ..stated(2) };
    assert_eq!(in_decoding_order.max_num_reorder_frames(), 0);
}
