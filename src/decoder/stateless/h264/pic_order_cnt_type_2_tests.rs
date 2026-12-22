// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! Picture order count type 2 (H.264 8.2.1.3): twice `FrameNumOffset +
//! frame_num`, less one for a picture no other refers to. A field order count
//! that leaves 32 bits (8.2.1) is an error, not an overflow.
//!
//! The expected values are worked out by hand from the equations of 8.2.1.3,
//! with `MaxFrameNum` 16.

use std::rc::Rc;

use super::H264DecoderState;
use crate::codec::h264::parser::Sps;
use crate::codec::h264::parser::SpsBuilder;
use crate::codec::h264::picture::Field;
use crate::codec::h264::picture::IsIdr;
use crate::codec::h264::picture::PictureData;
use crate::decoder::stateless::host_backend::HostHandle;
use crate::decoder::stateless::host_backend::PendingPicture;

type State = H264DecoderState<HostHandle, PendingPicture>;

fn sps() -> Rc<Sps> {
    SpsBuilder::new().pic_order_cnt_type(2).max_frame_num(16).build()
}

fn picture(field: Field, frame_num: u32, nal_ref_idc: u8) -> PictureData {
    let mut pic = PictureData::default();
    pic.pic_order_cnt_type = 2;
    pic.field = field;
    pic.frame_num = frame_num;
    pic.nal_ref_idc = nal_ref_idc;
    pic
}

/// `pic`'s top and bottom field order counts, as the picture that follows the
/// ones `state` has seen.
fn order_cnts(state: &mut State, mut pic: PictureData) -> anyhow::Result<(i32, i32)> {
    state.compute_pic_order_count(&mut pic, &sps())?;
    state.prev_pic_info.fill(&pic);
    Ok((pic.top_field_order_cnt, pic.bottom_field_order_cnt))
}

/// The counts of `pic` after a picture of `frame_num_offset` and `frame_num`.
fn after(frame_num_offset: u32, frame_num: u32, pic: PictureData) -> anyhow::Result<(i32, i32)> {
    let mut state = State::default();
    state.prev_pic_info.frame_num_offset = frame_num_offset;
    state.prev_pic_info.frame_num = frame_num;
    order_cnts(&mut state, pic)
}

#[test]
fn a_count_is_twice_the_frame_number() {
    let mut state = State::default();
    let mut idr = picture(Field::Frame, 0, 1);
    idr.is_idr = IsIdr::Yes { idr_pic_id: 0 };
    assert_eq!(order_cnts(&mut state, idr).unwrap(), (0, 0));

    let mut count = |frame_num, nal_ref_idc| {
        order_cnts(&mut state, picture(Field::Frame, frame_num, nal_ref_idc)).unwrap()
    };
    assert_eq!(count(1, 1), (2, 2));
    // A non-reference frame, and the reference frame that shares its frame_num.
    assert_eq!(count(2, 0), (3, 3));
    assert_eq!(count(2, 1), (4, 4));
    assert_eq!(count(15, 1), (30, 30));
    // frame_num wraps.
    assert_eq!(count(0, 1), (32, 32));
    assert_eq!(count(1, 0), (33, 33));

    assert_eq!(order_cnts(&mut state, picture(Field::Top, 2, 1)).unwrap(), (36, 0));
    assert_eq!(order_cnts(&mut state, picture(Field::Bottom, 2, 1)).unwrap(), (0, 36));
}

#[test]
fn a_count_out_of_range_is_an_error() {
    // Twice this offset is 2^31 - 32, twice the next one 2^31.
    const LAST_OFFSET: u32 = (1 << 30) - 16;

    let last = i32::MAX;
    assert_eq!(after(LAST_OFFSET, 0, picture(Field::Frame, 15, 1)).unwrap(), (last - 1, last - 1));
    for field in [Field::Frame, Field::Top, Field::Bottom] {
        assert!(after(LAST_OFFSET, 15, picture(field, 0, 1)).is_err(), "{field:?}");
    }
    // A non-reference picture's count is one lower: 2^31 - 1 still fits, though
    // 2^31 on the way to it does not.
    assert_eq!(after(LAST_OFFSET, 15, picture(Field::Frame, 0, 0)).unwrap(), (last, last));
    assert!(after(LAST_OFFSET, 15, picture(Field::Frame, 1, 0)).is_err());

    // Counts past 32 bits that wrap back into the range.
    assert!(after(1 << 31, 0, picture(Field::Frame, 1, 1)).is_err());

    // FrameNumOffset itself, one wrap of frame_num past 32 bits.
    assert!(after(u32::MAX - 15, 1, picture(Field::Frame, 0, 1)).is_err());
    // The last offset that fits, with the sum past them: MaxFrameNum was larger.
    assert!(after(u32::MAX - 15, 0, picture(Field::Frame, 16, 1)).is_err());
}
