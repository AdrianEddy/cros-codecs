// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! C.5.2.3: a picture is output once more than `sps_max_num_reorder_pics` wait, or once
//! SpsMaxLatencyPictures (7-9) decoded after it are to be shown before it.

use std::cell::RefCell;
use std::rc::Rc;

use super::Dpb;
use crate::codec::h265::parser::Sps;
use crate::codec::h265::picture::PictureData;

/// What comes out as the pictures of these order counts, shown or not, are decoded.
fn outputs(reorder: u8, latency_increase_plus1: u32, pictures: &[(i32, bool)]) -> Vec<Vec<i32>> {
    let mut sps = Sps::default();
    sps.max_dec_pic_buffering_minus1[0] = 15;
    sps.max_num_reorder_pics[0] = reorder;
    sps.max_latency_increase_plus1[0] = latency_increase_plus1;
    let mut dpb = Dpb::default();
    dpb.set_max_num_pics(16);
    let mut decode = |&(order_count, shown): &(i32, bool)| {
        let mut pic = PictureData::default();
        pic.pic_order_cnt_val = order_count;
        pic.pic_output_flag = shown;
        dpb.store_picture(Rc::new(RefCell::new(pic)), order_count).unwrap();
        let mut out = Vec::new();
        while dpb.needs_additional_bumping(&sps) {
            out.extend(dpb.bump(false).map(|entry| entry.1));
        }
        out
    };
    pictures.iter().map(&mut decode).collect()
}

const PYRAMID: [(i32, bool); 5] = [(0, true), (8, true), (4, true), (2, true), (6, true)];

#[test]
fn the_reorder_limit_outputs_the_first_picture() {
    let expected: [&[i32]; 5] = [&[], &[], &[0], &[2], &[4]];
    assert_eq!(outputs(2, 0, &PYRAMID), expected);
}

#[test]
fn the_latency_limit_is_the_reorder_limit_plus_the_increase() {
    // 2, 4 and 6 are decoded after 8 and shown before it: 2 + 2 - 1. A decoder that took the
    // syntax element for the limit let 4 and 8 out before 2 was decoded.
    let expected: [&[i32]; 5] = [&[], &[], &[0], &[2], &[4, 6, 8]];
    assert_eq!(outputs(2, 2, &PYRAMID), expected);
    // The syntax element's largest value is no limit in practice.
    assert_eq!(outputs(2, u32::MAX - 1, &PYRAMID), outputs(2, 0, &PYRAMID));
}

#[test]
fn only_pictures_shown_before_it_count_towards_a_pictures_latency() {
    // Three pictures after 8 in decoding order, none of which is shown before it: two follow it,
    // and one is never shown. 4 can still come.
    let pictures = [(8, true), (12, true), (2, false), (16, true), (4, true)];
    let expected: [&[i32]; 5] = [&[], &[], &[], &[], &[4]];
    assert_eq!(outputs(3, 1, &pictures), expected);
}
