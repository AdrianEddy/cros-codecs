// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! Picture order count type 1 (H.264 8.2.1.2). A picture's expected count is
//! the whole cycles before it plus `offset_for_ref_frame` from entry 0 to
//! `frameNumInPicOrderCntCycle`, that entry included. The decoder added the
//! whole cycle instead, so every reference frame of a cycle got the count of
//! the cycle's last one.
//!
//! The expected values are worked out by hand from the equations of 8.2.1.2.

use std::rc::Rc;

use super::H264DecoderState;
use super::H264;
use crate::codec::h264::parser::Sps;
use crate::codec::h264::parser::SpsBuilder;
use crate::codec::h264::picture::Field;
use crate::codec::h264::picture::IsIdr;
use crate::codec::h264::picture::PictureData;
use crate::decoder::stateless::host_backend::HostBackend;
use crate::decoder::stateless::host_backend::HostHandle;
use crate::decoder::stateless::host_backend::PendingPicture;
use crate::decoder::stateless::StatelessDecoder;
use crate::decoder::BlockingMode;

type State = H264DecoderState<HostHandle, PendingPicture>;

/// A type 1 SPS with `MaxFrameNum` 16 and the cycle `offset_for_ref_frame`.
fn sps(offset_for_ref_frame: &[i32]) -> Sps {
    let mut sps = Rc::into_inner(SpsBuilder::new().pic_order_cnt_type(1).max_frame_num(16).build())
        .expect("a fresh SPS");
    sps.num_ref_frames_in_pic_order_cnt_cycle = offset_for_ref_frame.len() as u8;
    sps.offset_for_ref_frame[..offset_for_ref_frame.len()].copy_from_slice(offset_for_ref_frame);
    // (7-12), as the parser derives it.
    sps.expected_delta_per_pic_order_cnt_cycle =
        offset_for_ref_frame.iter().fold(0, |sum: i32, offset| sum.saturating_add(*offset));
    sps
}

/// A reference frame.
fn frame(frame_num: u32) -> PictureData {
    let mut pic = PictureData::default();
    pic.pic_order_cnt_type = 1;
    pic.frame_num = frame_num;
    pic.nal_ref_idc = 1;
    pic
}

/// The IDR picture that opens a sequence.
fn idr() -> PictureData {
    let mut pic = frame(0);
    pic.is_idr = IsIdr::Yes { idr_pic_id: 0 };
    pic
}

/// A frame no other picture refers to.
fn non_ref_frame(frame_num: u32) -> PictureData {
    let mut pic = frame(frame_num);
    pic.nal_ref_idc = 0;
    pic
}

/// `pic`'s top and bottom field order counts, as the picture that follows the
/// ones `state` has seen.
fn order_cnts(state: &mut State, sps: &Sps, mut pic: PictureData) -> anyhow::Result<(i32, i32)> {
    state.compute_pic_order_count(&mut pic, sps)?;
    state.prev_pic_info.fill(&pic);
    Ok((pic.top_field_order_cnt, pic.bottom_field_order_cnt))
}

#[test]
fn a_frame_counts_the_cycle_up_to_its_own_entry() {
    let mut sps = sps(&[4, 2, 6]);
    sps.offset_for_non_ref_pic = -3;
    sps.offset_for_top_to_bottom_field = 1;

    let mut state = State::default();
    let mut tops = Vec::new();
    let mut count = |pic| {
        let (top, bottom) = order_cnts(&mut state, &sps, pic).expect("counts in range");
        assert_eq!(bottom, top + 1, "offset_for_top_to_bottom_field apart");
        tops.push(top);
    };
    count(idr());
    // absFrameNum 1 to 4: the first cycle, entry by entry, and the next one's
    // first entry.
    (1..=4).for_each(|frame_num| count(frame(frame_num)));
    // A non-reference frame counts from the reference frame before it
    // (absFrameNum 4), and the reference frame after it shares its frame_num.
    count(non_ref_frame(5));
    (5..=15).for_each(|frame_num| count(frame(frame_num)));
    // frame_num wraps: absFrameNum 16 and 17.
    (0..=1).for_each(|frame_num| count(frame(frame_num)));

    assert_eq!(
        tops,
        [0, 4, 6, 12, 16, 13, 18, 24, 28, 30, 36, 40, 42, 48, 52, 54, 60, 64, 66],
        "in decoding order"
    );
}

#[test]
fn a_field_counts_the_cycle_up_to_its_own_entry() {
    let mut sps = sps(&[4, 2, 6]);
    sps.offset_for_top_to_bottom_field = 1;

    let mut state = State::default();
    order_cnts(&mut state, &sps, idr()).expect("the IDR picture's counts");

    let field = |field, delta| {
        let mut pic = frame(2);
        pic.field = field;
        pic.delta_pic_order_cnt0 = delta;
        pic
    };
    // absFrameNum 2: entries 0 and 1. A field has the one count of its parity.
    assert_eq!(order_cnts(&mut state, &sps, field(Field::Top, 10)).unwrap(), (4 + 2 + 10, 0));
    assert_eq!(
        order_cnts(&mut state, &sps, field(Field::Bottom, 20)).unwrap(),
        (0, 4 + 2 + 1 + 20)
    );
}

/// Counts a conforming stream never has (8.2.1 bounds them to 32 bits) are an
/// error, not an overflow.
#[test]
fn a_count_out_of_range_is_an_error() {
    /// The counts of `pic` after an IDR picture.
    fn after_idr(sps: &Sps, pic: PictureData) -> anyhow::Result<(i32, i32)> {
        let mut state = State::default();
        order_cnts(&mut state, sps, idr()).expect("the IDR picture's counts");
        order_cnts(&mut state, sps, pic)
    }

    // Within a cycle, below and above the range.
    assert!(after_idr(&sps(&[i32::MAX, 1]), frame(2)).is_err());
    assert!(after_idr(&sps(&[i32::MIN, -1]), frame(2)).is_err());
    // Over whole cycles.
    assert!(after_idr(&sps(&[i32::MAX]), frame(15)).is_err());

    // By the offsets added to the cycle's.
    let mut non_ref = sps(&[i32::MAX]);
    non_ref.offset_for_non_ref_pic = 1;
    assert!(after_idr(&non_ref, non_ref_frame(2)).is_err());
    let mut bottom = sps(&[i32::MAX]);
    bottom.offset_for_top_to_bottom_field = 1;
    assert!(after_idr(&bottom, frame(1)).is_err());
    let mut delta = frame(1);
    delta.delta_pic_order_cnt0 = 1;
    assert!(after_idr(&sps(&[i32::MAX]), delta).is_err());

    // Only the counts are bounded, not the sums on the way to them.
    let mut back_in_range = frame(2);
    back_in_range.delta_pic_order_cnt0 = -i32::MAX;
    assert_eq!(
        after_idr(&sps(&[i32::MAX, i32::MAX]), back_in_range).unwrap(),
        (i32::MAX, i32::MAX)
    );

    // FrameNumOffset itself, one wrap of frame_num past 32 bits.
    let mut state = State::default();
    state.prev_pic_info.frame_num = 1;
    state.prev_pic_info.frame_num_offset = u32::MAX - 15;
    assert!(order_cnts(&mut state, &sps(&[0]), frame(0)).is_err());
    // The last offset that fits, with absFrameNum past 32 bits.
    state.prev_pic_info.frame_num = 0;
    assert_eq!(order_cnts(&mut state, &sps(&[0]), frame(15)).unwrap(), (0, 0));
}

/// The frames inferred for a gap in `frame_num` (8.2.5.2) have counts of the
/// sequence's type: a B slice orders its initial reference lists by them,
/// unless the type is 0 (8.2.4.2.3).
#[test]
fn a_frame_num_gap_is_counted_by_the_sequences_type() {
    let mut sps = sps(&[4, 2, 6]);
    sps.gaps_in_frame_num_value_allowed_flag = true;
    sps.max_num_ref_frames = 4;

    let mut decoder =
        StatelessDecoder::<H264, HostBackend>::new(HostBackend::default(), BlockingMode::Blocking)
            .expect("a decoder on the host backend");
    decoder.codec.dpb.set_limits(4, 0);
    order_cnts(&mut decoder.codec, &sps, idr()).expect("the IDR picture's counts");
    decoder.codec.dpb.store_picture(idr().into_rc(), None).expect("room for the IDR picture");

    decoder.handle_frame_num_gap(&sps, 4, 0).expect("the sequence allows gaps");

    let gap: Vec<_> = decoder
        .codec
        .dpb
        .entries()
        .iter()
        .map(|entry| entry.pic.borrow())
        .filter(|pic| pic.nonexisting)
        .map(|pic| (pic.frame_num, pic.pic_order_cnt))
        .collect();
    assert_eq!(gap, [(1, 4), (2, 6), (3, 12)]);
}
