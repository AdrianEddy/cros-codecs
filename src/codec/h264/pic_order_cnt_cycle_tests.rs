// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! The picture order count cycle of a type 1 SPS (H.264 7.3.2.1.1): the
//! synthesizer writes `num_ref_frames_in_pic_order_cnt_cycle` offsets, no more,
//! and the parser refuses a cycle whose sum, `ExpectedDeltaPerPicOrderCntCycle`
//! (7-12), no 32-bit count can follow.

use std::io::Cursor;
use std::rc::Rc;

use crate::codec::h264::parser::Level;
use crate::codec::h264::parser::Nalu;
use crate::codec::h264::parser::Parser;
use crate::codec::h264::parser::Profile;
use crate::codec::h264::parser::Sps;
use crate::codec::h264::parser::SpsBuilder;
use crate::codec::h264::synthesizer::Synthesizer;

/// A type 1 SPS with the cycle `offset_for_ref_frame`, written and read back.
fn read_back(offset_for_ref_frame: &[i32]) -> Result<Rc<Sps>, String> {
    let mut sps = Rc::into_inner(
        SpsBuilder::new()
            .profile_idc(Profile::Main)
            .level_idc(Level::L3)
            .resolution(320, 240)
            .chroma_format_idc(1)
            .frame_mbs_only_flag(true)
            .direct_8x8_inference_flag(true)
            .max_num_ref_frames(3)
            .pic_order_cnt_type(1)
            .build(),
    )
    .expect("a fresh SPS");
    sps.offset_for_non_ref_pic = -3;
    sps.offset_for_top_to_bottom_field = 1;
    sps.num_ref_frames_in_pic_order_cnt_cycle = offset_for_ref_frame.len() as u8;
    sps.offset_for_ref_frame[..offset_for_ref_frame.len()].copy_from_slice(offset_for_ref_frame);

    let mut stream = Vec::new();
    Synthesizer::<Sps, _>::synthesize(3, &sps, &mut stream, true).expect("the SPS is written");
    let nalu = Nalu::next(&mut Cursor::new(&stream[..])).expect("a NAL unit");
    Parser::default().parse_sps(&nalu).cloned()
}

#[test]
fn a_cycle_reads_back_as_written() {
    let sps = read_back(&[4, 2, -6, 8]).expect("a valid SPS");
    assert_eq!(sps.num_ref_frames_in_pic_order_cnt_cycle, 4);
    assert_eq!(sps.offset_for_ref_frame[..5], [4, 2, -6, 8, 0]);
    assert_eq!(sps.expected_delta_per_pic_order_cnt_cycle, 8);
    assert_eq!((sps.offset_for_non_ref_pic, sps.offset_for_top_to_bottom_field), (-3, 1));
    // The syntax elements after the cycle.
    assert_eq!(sps.max_num_ref_frames, 3);
    assert_eq!((sps.width(), sps.height()), (320, 240));
}

#[test]
fn a_cycle_whose_sum_overflows_is_refused() {
    const LARGE: i32 = 1 << 30;
    assert!(read_back(&[LARGE, LARGE]).is_err());
    assert!(read_back(&[1 - LARGE, 1 - LARGE, 1 - LARGE]).is_err());
    // Up to the bound, the sum is kept.
    let sps = read_back(&[LARGE, LARGE - 1]).expect("a sum of i32::MAX");
    assert_eq!(sps.expected_delta_per_pic_order_cnt_cycle, i32::MAX);
}
