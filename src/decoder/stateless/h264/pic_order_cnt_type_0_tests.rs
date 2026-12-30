// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! Picture order count type 0 (H.264 8.2.1.1): `PicOrderCntMsb` follows the
//! wraps of `pic_order_cnt_lsb` from the previous reference picture's
//! `prevPicOrderCntLsb`, and a field order count that leaves 32 bits (8.2.1) is
//! an error, not an overflow.
//!
//! The expected values are worked out by hand from the equations of 8.2.1.1,
//! with `MaxPicOrderCntLsb` 16.

use std::rc::Rc;

use super::H264DecoderState;
use crate::codec::h264::parser::RefPicMarkingInner;
use crate::codec::h264::parser::Sps;
use crate::codec::h264::parser::SpsBuilder;
use crate::codec::h264::picture::Field;
use crate::codec::h264::picture::IsIdr;
use crate::codec::h264::picture::PictureData;
use crate::decoder::stateless::host_backend::HostHandle;
use crate::decoder::stateless::host_backend::PendingPicture;

type State = H264DecoderState<HostHandle, PendingPicture>;

/// The first and last `PicOrderCntMsb` of 32 bits.
const FIRST_MSB: i32 = i32::MIN;
const LAST_MSB: i32 = i32::MAX - 15;

fn sps() -> Rc<Sps> {
    SpsBuilder::new().pic_order_cnt_type(0).max_pic_order_cnt_lsb(16).build()
}

/// A reference picture, `delta` being its `delta_pic_order_cnt_bottom`.
fn picture(field: Field, lsb: i32, delta: i32) -> PictureData {
    let mut pic = PictureData::default();
    pic.nal_ref_idc = 1;
    pic.field = field;
    pic.pic_order_cnt_lsb = lsb;
    pic.delta_pic_order_cnt_bottom = delta;
    pic
}

/// `pic`'s top and bottom field order counts, as the reference picture that
/// follows the ones `state` has seen.
fn order_cnts(state: &mut State, mut pic: PictureData) -> anyhow::Result<(i32, i32)> {
    state.compute_pic_order_count(&mut pic, &sps())?;
    let order_cnts = (pic.top_field_order_cnt, pic.bottom_field_order_cnt);
    state.handle_memory_management_ops(&mut pic, false)?;
    state.prev_ref_pic_info.fill(&pic);
    Ok(order_cnts)
}

/// The counts of `pic` after a reference picture of `prev_msb` and `prev_lsb`.
fn after(prev_msb: i32, prev_lsb: i32, pic: PictureData) -> anyhow::Result<(i32, i32)> {
    let mut state = State::default();
    state.prev_ref_pic_info.pic_order_cnt_msb = prev_msb;
    state.prev_ref_pic_info.pic_order_cnt_lsb = prev_lsb;
    order_cnts(&mut state, pic)
}

#[test]
fn a_count_follows_the_wraps_of_its_lsb() {
    let mut state = State::default();
    let mut idr = picture(Field::Frame, 0, 0);
    idr.is_idr = IsIdr::Yes { idr_pic_id: 0 };
    assert_eq!(order_cnts(&mut state, idr).unwrap(), (0, 0));

    // Half of MaxPicOrderCntLsb up is no wrap, and the same step down is one.
    let mut count = |lsb| order_cnts(&mut state, picture(Field::Frame, lsb, 1)).unwrap();
    assert_eq!(count(8), (8, 9));
    assert_eq!(count(0), (16, 17));
    // More than half up is a wrap back.
    assert_eq!(count(9), (9, 10));
    assert_eq!(count(1), (17, 18));
}

/// After a picture with MMCO 5, `prevPicOrderCntLsb` is the `TopFieldOrderCnt`
/// that operation left it, not the picture's own `pic_order_cnt_lsb`, in both
/// comparisons of (8-3).
#[test]
fn after_mmco_5_the_lsb_wraps_from_the_top_field_order_count() {
    let with_mmco_5 = |field, delta| {
        let mut pic = picture(field, 0, delta);
        pic.ref_pic_marking.adaptive_ref_pic_marking_mode_flag = true;
        pic.ref_pic_marking.inner = vec![RefPicMarkingInner {
            memory_management_control_operation: 5,
            ..Default::default()
        }];
        pic
    };

    // The bottom field comes first: the operation leaves the counts 8 and 0.
    let mut state = State::default();
    assert_eq!(order_cnts(&mut state, with_mmco_5(Field::Frame, -8)).unwrap(), (0, -8));
    assert_eq!(state.prev_ref_pic_info.top_field_order_cnt, 8);
    // 8 below that count is a wrap, though not below the picture's lsb of 0.
    assert_eq!(order_cnts(&mut state, picture(Field::Frame, 0, 0)).unwrap(), (16, 16));

    // 7 below it is none.
    let mut state = State::default();
    order_cnts(&mut state, with_mmco_5(Field::Frame, -8)).unwrap();
    assert_eq!(order_cnts(&mut state, picture(Field::Frame, 1, 0)).unwrap(), (1, 1));

    // After a bottom field both are 0.
    let mut state = State::default();
    order_cnts(&mut state, with_mmco_5(Field::Bottom, 0)).unwrap();
    assert_eq!(order_cnts(&mut state, picture(Field::Frame, 8, 0)).unwrap(), (8, 8));
}

#[test]
fn a_count_above_the_range_is_an_error() {
    // The last counts that fit.
    let last = i32::MAX;
    assert_eq!(after(LAST_MSB, 15, picture(Field::Frame, 15, 0)).unwrap(), (last, last));
    assert_eq!(after(LAST_MSB, 15, picture(Field::Frame, 14, 1)).unwrap(), (last - 1, last));
    // delta_pic_order_cnt_bottom takes the bottom field past them.
    assert!(after(LAST_MSB, 15, picture(Field::Frame, 15, 1)).is_err());
    assert!(after(0, 0, picture(Field::Frame, 1, i32::MAX)).is_err());
    // So does a wrap of the lsb, in a frame and in either field.
    for field in [Field::Frame, Field::Top, Field::Bottom] {
        assert!(after(LAST_MSB, 15, picture(field, 0, 0)).is_err(), "{field:?}");
    }
}

#[test]
fn a_count_below_the_range_is_an_error() {
    // The first counts that fit.
    let first = i32::MIN;
    assert_eq!(after(FIRST_MSB, 0, picture(Field::Frame, 0, 0)).unwrap(), (first, first));
    assert_eq!(after(FIRST_MSB, 0, picture(Field::Frame, 1, -1)).unwrap(), (first + 1, first));
    // delta_pic_order_cnt_bottom takes the bottom field past them.
    assert!(after(FIRST_MSB, 0, picture(Field::Frame, 0, -1)).is_err());
    // So does a wrap back of the lsb, in a frame and in either field.
    for field in [Field::Frame, Field::Top, Field::Bottom] {
        assert!(after(FIRST_MSB, 0, picture(field, 15, 0)).is_err(), "{field:?}");
    }
}

/// Memory management control operation 5 counts from the lower of the picture's
/// two counts (8.2.1). A difference that leaves 32 bits fails the picture: it is
/// not skipped as an operation on a picture the DPB does not hold is.
#[test]
fn mmco_5_with_counts_too_far_apart_is_an_error() {
    let mut state = State::default();
    let mut pic = picture(Field::Frame, 0, 0);
    pic.top_field_order_cnt = i32::MAX;
    pic.bottom_field_order_cnt = -1;
    pic.pic_order_cnt = -1;
    pic.ref_pic_marking.inner =
        vec![RefPicMarkingInner { memory_management_control_operation: 5, ..Default::default() }];

    assert!(state.handle_memory_management_ops(&mut pic, false).is_err());
}
