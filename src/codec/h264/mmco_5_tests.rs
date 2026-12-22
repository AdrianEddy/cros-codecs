// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! Memory management control operation 5 and the current picture's order counts
//! (H.264 8.2.1): `tempPicOrderCnt`, the lower of a frame's two counts, comes
//! off both.

use super::Dpb;
use super::MmcoError;
use crate::codec::h264::picture::Field;
use crate::codec::h264::picture::PictureData;
use crate::codec::h264::picture::Reference;

/// A picture of `field` whose decoding gave it these counts.
fn picture(field: Field, top: i32, bottom: i32) -> PictureData {
    let mut pic = PictureData::default();
    pic.field = field;
    pic.frame_num = 3;
    pic.top_field_order_cnt = top;
    pic.bottom_field_order_cnt = bottom;
    pic.pic_order_cnt = match field {
        Field::Frame => top.min(bottom),
        Field::Top => top,
        Field::Bottom => bottom,
    };
    pic
}

/// The counts of the picture, top and bottom, after MMCO 5.
fn after_mmco_5(field: Field, top: i32, bottom: i32) -> Result<(i32, i32), MmcoError> {
    let mut pic = picture(field, top, bottom);
    Dpb::<()>::default().mmco_op_5(&mut pic)?;
    assert!(pic.has_mmco_5);
    assert_eq!((pic.frame_num, pic.pic_order_cnt), (0, 0));
    Ok((pic.top_field_order_cnt, pic.bottom_field_order_cnt))
}

#[test]
fn the_lower_count_comes_off_both() {
    assert_eq!(after_mmco_5(Field::Frame, 40, 41).unwrap(), (0, 1));
    assert_eq!(after_mmco_5(Field::Frame, 41, 40).unwrap(), (1, 0));
    assert_eq!(after_mmco_5(Field::Frame, -40, -38).unwrap(), (0, 2));
    assert_eq!(after_mmco_5(Field::Top, 40, 0).unwrap(), (0, 0));
    assert_eq!(after_mmco_5(Field::Bottom, 0, 40).unwrap(), (0, 0));

    // The farthest apart two counts can be.
    assert_eq!(after_mmco_5(Field::Frame, i32::MAX, 0).unwrap(), (i32::MAX, 0));
    assert_eq!(after_mmco_5(Field::Frame, i32::MIN, -1).unwrap(), (0, i32::MAX));
}

#[test]
fn counts_too_far_apart_are_an_error() {
    let mut held = PictureData::default();
    held.set_reference(Reference::ShortTerm, false);
    let held = held.into_rc();
    let mut dpb = Dpb::<()>::default();
    dpb.set_limits(4, 0);
    dpb.store_picture(held.clone(), None).expect("room for one picture");

    for (top, bottom) in [(i32::MAX, -1), (-1, i32::MAX), (i32::MAX, i32::MIN)] {
        let err = dpb
            .mmco_op_5(&mut picture(Field::Frame, top, bottom))
            .expect_err("a difference past 32 bits");
        assert!(matches!(err, MmcoError::FieldOrderCntOutOfRange), "{err:?}");
        assert_eq!(*held.borrow().reference(), Reference::ShortTerm, "the DPB is as it was");
    }
}
