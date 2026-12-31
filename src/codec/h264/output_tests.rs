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

/// A reference picture at `order_count`, the second field of `first` where there is one.
fn picture(field: Field, order_count: i32, first: Option<&RcPictureData>) -> RcPictureData {
    let mut pic = PictureData::default();
    if let Some(first) = first {
        pic.set_first_field_to(first);
    }
    pic.field = field;
    pic.pic_order_cnt = order_count;
    pic.set_reference(Reference::ShortTerm, false);
    pic.into_rc()
}

/// Store the frame at `order_count`, which is also its handle, and output what is due.
fn frame(dpb: &mut Dpb<i32>, order_count: i32) -> Vec<i32> {
    dpb.store_picture(picture(Field::Frame, order_count, None), Some(order_count)).unwrap();
    dpb.bump_reordered().into_iter().flatten().collect()
}

fn dpb(max_num_reorder_frames: usize) -> Dpb<i32> {
    let mut dpb = Dpb::default();
    dpb.set_limits(16, max_num_reorder_frames);
    dpb
}

#[test]
fn a_frame_comes_out_once_more_wait_than_may_be_reordered() {
    // A pyramid: 0, 8, 4, 2, 6. Two frames, 8 and 4, precede 2 and follow it.
    let mut pyramid = dpb(2);
    let out: Vec<_> = [0, 8, 4, 2, 6].map(|count| frame(&mut pyramid, count)).into();
    assert_eq!(out, [vec![], vec![], vec![0], vec![2], vec![4]]);
    assert_eq!(pyramid.output_all(), [Some(6), Some(8)]);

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
    dpb.store_picture(top.clone(), Some(8)).unwrap();
    assert!(dpb.bump_reordered().is_empty());
    dpb.store_picture(picture(Field::Bottom, 9, Some(&top)), Some(8)).unwrap();
    assert!(dpb.bump_reordered().is_empty());

    // The first field of a frame that goes before it. 8 has to wait for the second one, however
    // many wait and whatever the client knows.
    let bottom = picture(Field::Bottom, 4, None);
    dpb.store_picture(bottom.clone(), Some(4)).unwrap();
    assert!(dpb.bump_reordered().is_empty());
    assert!(dpb.output_due(|_| true).is_empty());
    dpb.store_picture(picture(Field::Top, 5, Some(&bottom)), Some(4)).unwrap();
    assert_eq!(dpb.bump_reordered(), [Some(4)]);

    // One that goes after it lets it out: its frame is decoded after 8 and shown after it.
    dpb.store_picture(picture(Field::Top, 12, None), Some(12)).unwrap();
    assert_eq!(dpb.bump_reordered(), [Some(8)]);

    // Its second field never came. It isn't counted, and holds nothing back.
    assert!(frame(&mut dpb, 20).is_empty());
    assert_eq!(frame(&mut dpb, 16), [16]);
}

#[test]
fn the_client_can_say_whose_turn_it_is() {
    let mut dpb = dpb(16);
    for count in [0, 8, 4] {
        assert!(frame(&mut dpb, count).is_empty());
    }
    let mut asked = Vec::new();
    let out = dpb.output_due(|&handle| {
        asked.push(handle);
        handle < 8
    });
    assert_eq!((out, asked), (vec![Some(0), Some(4)], vec![0, 4, 8]));
    assert_eq!(dpb.num_ref_frames(), 3, "the references stay");
    assert_eq!(dpb.output_due(|_| true), [Some(8)], "each picture comes out once");
}

/// C.4.4: a frame that was shown and is no reference any more takes no room, so it pushes nothing
/// out before its turn.
#[test]
fn a_released_frame_makes_room_before_any_picture_is_pushed_out() {
    let mut dpb = Dpb::default();
    dpb.set_limits(2, 2);
    frame(&mut dpb, 0);
    assert_eq!(dpb.output_due(|_| true), [Some(0)]);
    frame(&mut dpb, 8);
    // The next picture's marking releases frame 0.
    dpb.entries()[0].pic.borrow_mut().set_reference(Reference::None, false);
    let next = picture(Field::Frame, 4, None);
    assert!(dpb.bump_as_needed(&next.borrow()).is_empty(), "4 goes before 8");
    dpb.store_picture(next, Some(4)).expect("room for it");
    assert_eq!(dpb.output_all(), [Some(4), Some(8)]);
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

    let stated = |frames| {
        let mut sps = Sps { vui_parameters_present_flag: true, ..sps() };
        sps.vui_parameters.max_num_reorder_frames = frames;
        sps.vui_parameters.max_dec_frame_buffering = 3;
        sps.vui_parameters.bitstream_restriction_flag = true;
        sps
    };
    assert_eq!(stated(0).max_num_reorder_frames(), 0);
    assert_eq!(stated(2).max_num_reorder_frames(), 2);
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
