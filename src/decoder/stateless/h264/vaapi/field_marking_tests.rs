// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! A field picture can take the marking off one field of a frame (H.264 8.2.5.4.1, 8.2.5.4.2). The
//! driver is told of the field that is left, by its parity, and not of the other one. The frame was
//! left out where the second field was the one left, and announced whole where the first was.

use libva::BufferType;
use libva::SliceParameter;
use libva::VA_INVALID_SURFACE;
use libva::VA_PICTURE_H264_BOTTOM_FIELD;
use libva::VA_PICTURE_H264_INVALID;
use libva::VA_PICTURE_H264_LONG_TERM_REFERENCE;
use libva::VA_PICTURE_H264_SHORT_TERM_REFERENCE;
use libva::VA_PICTURE_H264_TOP_FIELD;

use super::build_slice_param;
use super::frame_num_gap_tests::dpb;
use super::frame_num_gap_tests::reference_frames;
use super::frame_num_gap_tests::TestDpb;
use crate::codec::h264::parser::PpsBuilder;
use crate::codec::h264::parser::SliceHeader;
use crate::codec::h264::parser::SpsBuilder;
use crate::codec::h264::picture::Field;
use crate::codec::h264::picture::PictureData;
use crate::codec::h264::picture::Reference;

const MARKINGS: [(Reference, u32, u32); 2] = [
    (Reference::ShortTerm, 5, VA_PICTURE_H264_SHORT_TERM_REFERENCE),
    (Reference::LongTerm, 2, VA_PICTURE_H264_LONG_TERM_REFERENCE),
];

/// A DPB with a reference frame in two fields, `first` decoded first.
fn with_frame(first: Field, reference: Reference) -> TestDpb {
    let mut frame = PictureData::default();
    (frame.frame_num, frame.long_term_frame_idx) = (5, 2);
    (frame.top_field_order_cnt, frame.bottom_field_order_cnt) =
        if first == Field::Top { (10, 11) } else { (11, 10) };
    frame.set_reference(reference, false);
    let (first_field, second_field) = PictureData::split_frame(frame);
    assert_eq!(first_field.borrow().field, first);
    let mut dpb = dpb(true);
    dpb.store_picture(first_field, None).unwrap();
    dpb.store_picture(second_field, None).unwrap();
    dpb
}

#[test]
fn the_field_that_is_still_marked_is_announced_alone() {
    for first in [Field::Top, Field::Bottom] {
        for (reference, index, flag) in MARKINGS {
            let counts = if first == Field::Top { [10, 11] } else { [11, 10] };
            let whole = reference_frames(&with_frame(first, reference));
            assert_eq!(whole, [(VA_INVALID_SURFACE, index, flag, counts)], "{first:?} first");

            for unmarked in [0, 1] {
                let dpb = with_frame(first, reference);
                dpb.entries()[unmarked].pic.borrow_mut().set_reference(Reference::None, false);
                let left = dpb.entries()[1 - unmarked].pic.borrow().field;
                let (parity, counts) = match left {
                    Field::Top => (VA_PICTURE_H264_TOP_FIELD, [counts[0], 0]),
                    _ => (VA_PICTURE_H264_BOTTOM_FIELD, [0, counts[1]]),
                };
                assert_eq!(
                    reference_frames(&dpb),
                    [(VA_INVALID_SURFACE, index, flag | parity, counts)],
                    "{first:?} first, {left:?} left"
                );
            }
        }
    }
}

/// A picture coded as a field refers to fields, one coded as a frame to whole frames.
#[test]
fn a_list_names_fields_for_a_field_and_frames_for_a_frame() {
    let sps = SpsBuilder::new().build();
    let pps = PpsBuilder::new(sps.clone()).build();
    for (reference, _, flag) in MARKINGS {
        let dpb = with_frame(Field::Top, reference);
        let [top, bottom] = [&dpb.entries()[0], &dpb.entries()[1]];
        let named = |list: &[_], field_pic_flag| {
            let hdr = SliceHeader { field_pic_flag, ..Default::default() };
            let param = build_slice_param(&hdr, 0, list, &[], &sps, &pps).unwrap();
            let BufferType::SliceParameter(SliceParameter::H264(param)) = param else {
                panic!("not an H.264 slice parameter buffer");
            };
            let entries = &param.inner()[0].RefPicList0;
            assert!(entries[list.len()..].iter().all(|e| e.flags == VA_PICTURE_H264_INVALID));
            let named = entries[..list.len()].iter();
            let named = named.map(|e| (e.flags, e.TopFieldOrderCnt, e.BottomFieldOrderCnt));
            named.collect::<Vec<_>>()
        };
        assert_eq!(
            named(&[bottom, top], true),
            [
                (flag | VA_PICTURE_H264_BOTTOM_FIELD, 0, 11),
                (flag | VA_PICTURE_H264_TOP_FIELD, 10, 0)
            ]
        );
        assert_eq!(named(&[top], false), [(flag, 10, 11)]);
    }
}
