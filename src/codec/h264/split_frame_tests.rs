// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! The DPB of an interlaced stream holds a frame as its two fields. Memory
//! management control operation 6 marks a frame before it is split, and assigns
//! its LongTermFrameIdx to both fields (H.264 8.2.5.4.6). The second field had
//! index 0 instead: other fields found it under the picture numbers of index 0,
//! and it stayed a reference when its frame's index went to another frame.

use super::Field;
use super::PictureData;
use super::RcPictureData;
use super::Reference;
use crate::codec::h264::dpb::Dpb;
use crate::codec::h264::parser::RefPicMarkingInner;

/// The DPB of an interlaced stream.
fn interlaced_dpb() -> Dpb<()> {
    let mut dpb = Dpb::default();
    dpb.set_limits(4, 0);
    dpb.set_interlaced(true);
    dpb
}

/// Stores frame `frame_num`, which operation 6 gives `long_term_frame_idx`, and
/// returns its fields, top field first.
fn store_long_term_frame(
    dpb: &mut Dpb<()>,
    frame_num: u32,
    long_term_frame_idx: u32,
) -> [RcPictureData; 2] {
    let mut pic = PictureData {
        frame_num,
        top_field_order_cnt: 2 * frame_num as i32,
        bottom_field_order_cnt: 2 * frame_num as i32 + 1,
        ..Default::default()
    };
    let marking = RefPicMarkingInner {
        memory_management_control_operation: 6,
        long_term_frame_idx,
        ..Default::default()
    };
    dpb.mmco_op_6(&mut pic, &marking);

    let (top, bottom) = pic.split_frame();
    assert_eq!((top.borrow().field, bottom.borrow().field), (Field::Top, Field::Bottom));
    dpb.store_picture(top.clone(), None).expect("room for the top field");
    dpb.store_picture(bottom.clone(), None).expect("room for the bottom field");
    [top, bottom]
}

#[test]
fn both_fields_have_the_long_term_index_of_their_frame() {
    for long_term_frame_idx in 0..4 {
        for field in store_long_term_frame(&mut interlaced_dpb(), 5, long_term_frame_idx) {
            let field = field.borrow();
            assert_eq!(*field.reference(), Reference::LongTerm, "{:?}", field.field);
            assert_eq!(field.long_term_frame_idx, long_term_frame_idx, "{:?}", field.field);
        }
    }
}

/// LongTermPicNum is 2 * LongTermFrameIdx + 1 for a field of the current one's
/// parity and 2 * LongTermFrameIdx for the other (8.2.4.1), and the initial list
/// of a P field takes the fields in the order of that index, parity by turns
/// (8.2.4.2.2, 8.2.4.2.5).
#[test]
fn a_field_refers_to_both_fields_of_a_long_term_frame() {
    let mut dpb = interlaced_dpb();
    let index_2 = store_long_term_frame(&mut dpb, 5, 2);
    let index_1 = store_long_term_frame(&mut dpb, 6, 1);

    let current = PictureData { field: Field::Top, ..Default::default() };
    dpb.update_pic_nums(7, 16, &current);

    let pic_nums = |fields: &[RcPictureData; 2]| {
        [fields[0].borrow().long_term_pic_num, fields[1].borrow().long_term_pic_num]
    };
    assert_eq!(pic_nums(&index_2), [5, 4]);
    assert_eq!(pic_nums(&index_1), [3, 2]);
    // The entries of the DPB: index 1's top and bottom field, then index 2's.
    assert_eq!(dpb.build_ref_pic_lists(&current).ref_pic_list_p0, [2, 3, 0, 1]);
}

#[test]
fn an_index_that_goes_to_another_frame_frees_both_fields() {
    let mut dpb = interlaced_dpb();
    let old = store_long_term_frame(&mut dpb, 5, 1);
    let new = store_long_term_frame(&mut dpb, 6, 1);
    let marks = |fields: &[RcPictureData; 2]| {
        [*fields[0].borrow().reference(), *fields[1].borrow().reference()]
    };
    assert_eq!(marks(&old), [Reference::None; 2]);
    assert_eq!(marks(&new), [Reference::LongTerm; 2]);
}
