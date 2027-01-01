// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! The frames inferred for a gap in frame_num (H.264 8.2.5.2) have to reach
//! the driver, flagged as "non-existing". They were left out, and AMD's
//! decoder, which does the reference marking itself, then predicted from the
//! wrong frames in MR4_TANDBERG_C and MR5_TANDBERG_C.

use libva::BufferType;
use libva::PictureParameter;
use libva::VASurfaceID;
use libva::VA_INVALID_SURFACE;
use libva::VA_PICTURE_H264_INVALID;
use libva::VA_PICTURE_H264_LONG_TERM_REFERENCE;
use libva::VA_PICTURE_H264_SHORT_TERM_REFERENCE;

use super::build_pic_param;
use super::VADecodedHandle;
use super::VA_PICTURE_H264_NON_EXISTING;
use crate::codec::h264::dpb::Dpb;
use crate::codec::h264::parser::PpsBuilder;
use crate::codec::h264::parser::SliceHeader;
use crate::codec::h264::parser::SpsBuilder;
use crate::codec::h264::picture::PictureData;
use crate::codec::h264::picture::Reference;
use crate::decoder::stateless::host_backend::HostFrame;

pub(super) const CURRENT_SURFACE: VASurfaceID = 7;
const GAP_FRAME: u32 = VA_PICTURE_H264_SHORT_TERM_REFERENCE | VA_PICTURE_H264_NON_EXISTING;

pub(super) type TestDpb = Dpb<VADecodedHandle<HostFrame>>;

pub(super) fn dpb(interlaced: bool) -> TestDpb {
    let mut dpb = TestDpb::default();
    dpb.set_limits(16, 0);
    dpb.set_interlaced(interlaced);
    dpb
}

/// A decoded reference frame. The tests have no device, so it has no surface.
fn frame(frame_num: u32, reference: Reference) -> PictureData {
    let mut pic = PictureData::default();
    pic.frame_num = frame_num;
    pic.long_term_frame_idx = frame_num;
    pic.set_reference(reference, false);
    pic
}

/// The frame inferred for the missing `frame_num`.
fn gap_frame(frame_num: u32) -> PictureData {
    let mut pic = PictureData::new_non_existing(frame_num, 0);
    pic.top_field_order_cnt = 2 * frame_num as i32;
    pic.bottom_field_order_cnt = 2 * frame_num as i32 + 1;
    pic
}

/// The entries of `ReferenceFrames` that are in use: surface, frame_idx, flags
/// and field order counts. All others must be invalid and come after them.
pub(super) fn reference_frames(dpb: &TestDpb) -> Vec<(VASurfaceID, u32, u32, [i32; 2])> {
    let sps = SpsBuilder::new().build();
    let pps = PpsBuilder::new(sps.clone()).build();
    let current = PictureData::default();
    let param =
        build_pic_param(&SliceHeader::default(), &current, CURRENT_SURFACE, dpb, &sps, &pps)
            .unwrap();
    let BufferType::PictureParameter(PictureParameter::H264(param)) = param else {
        panic!("not an H.264 picture parameter buffer");
    };

    let refs = &param.inner().ReferenceFrames;
    let used = refs.iter().take_while(|pic| pic.flags != VA_PICTURE_H264_INVALID).count();
    assert!(refs[used..].iter().all(|pic| pic.flags == VA_PICTURE_H264_INVALID));
    refs[..used]
        .iter()
        .map(|pic| {
            let order_counts = [pic.TopFieldOrderCnt, pic.BottomFieldOrderCnt];
            (pic.picture_id, pic.frame_idx, pic.flags, order_counts)
        })
        .collect()
}

#[test]
fn gap_frames_follow_the_decoded_references() {
    let mut dpb = dpb(false);
    dpb.store_picture(frame(3, Reference::LongTerm).into_rc(), None).unwrap();
    dpb.store_picture(gap_frame(4).into_rc(), None).unwrap();
    dpb.store_picture(gap_frame(5).into_rc(), None).unwrap();
    dpb.store_picture(frame(6, Reference::ShortTerm).into_rc(), None).unwrap();

    assert_eq!(
        reference_frames(&dpb),
        [
            (VA_INVALID_SURFACE, 6, VA_PICTURE_H264_SHORT_TERM_REFERENCE, [0, 0]),
            (VA_INVALID_SURFACE, 3, VA_PICTURE_H264_LONG_TERM_REFERENCE, [0, 0]),
            (CURRENT_SURFACE, 4, GAP_FRAME, [8, 9]),
            (CURRENT_SURFACE, 5, GAP_FRAME, [10, 11]),
        ]
    );
}

/// The DPB of an interlaced stream holds a gap frame as two fields.
#[test]
fn a_gap_frame_split_into_fields_is_one_entry() {
    let mut dpb = dpb(true);
    let (first_field, second_field) = PictureData::split_frame(gap_frame(4));
    dpb.store_picture(first_field, None).unwrap();
    dpb.store_picture(second_field, None).unwrap();

    assert_eq!(reference_frames(&dpb), [(CURRENT_SURFACE, 4, GAP_FRAME, [8, 9])]);
}

/// Once the marking process drops a gap frame, the driver must not see it.
#[test]
fn an_unmarked_gap_frame_is_left_out() {
    let mut dpb = dpb(false);
    let gap = gap_frame(4).into_rc();
    dpb.store_picture(gap.clone(), None).unwrap();
    gap.borrow_mut().set_reference(Reference::None, false);

    assert_eq!(reference_frames(&dpb), []);
}
