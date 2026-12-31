// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! C.5.2.2 and C.5.2.3: a picture is output once more than `sps_max_num_reorder_pics` wait, once
//! SpsMaxLatencyPictures (7-9) decoded after it are to be shown before it, or for want of room; or
//! when the client's order says so.

use std::cell::RefCell;
use std::rc::Rc;

use super::Dpb;
use crate::codec::h265::parser::Sps;
use crate::codec::h265::picture::PictureData;
use crate::codec::output_order::OutputOrder;

fn sps(reorder: u8, latency_increase_plus1: u32) -> Sps {
    let mut sps = Sps::default();
    sps.max_dec_pic_buffering_minus1[0] = 15;
    sps.max_num_reorder_pics[0] = reorder;
    sps.max_latency_increase_plus1[0] = latency_increase_plus1;
    sps
}

fn dpb() -> Dpb<i32> {
    let mut dpb = Dpb::default();
    dpb.set_max_num_pics(16);
    dpb
}

/// Decode the picture at `order_count`, which is also its timestamp, under the handle `handle`.
fn decode(dpb: &mut Dpb<i32>, sps: &Sps, order_count: i32, shown: bool, handle: i32) -> Vec<i32> {
    let mut out = Vec::new();
    dpb.output_before_decoding(sps, &mut out);
    let mut pic = PictureData::default();
    pic.pic_order_cnt_val = order_count;
    pic.timestamp = order_count as u64;
    pic.pic_output_flag = shown;
    dpb.store_picture(Rc::new(RefCell::new(pic)), handle, sps).unwrap();
    dpb.output_ready(sps, &mut out);
    out
}

/// What comes out as the pictures of these order counts, shown or not, are decoded.
fn outputs(sps: &Sps, pictures: &[(i32, bool)]) -> Vec<Vec<i32>> {
    let mut dpb = dpb();
    pictures.iter().map(|&(count, shown)| decode(&mut dpb, sps, count, shown, count)).collect()
}

const PYRAMID: [(i32, bool); 5] = [(0, true), (8, true), (4, true), (2, true), (6, true)];

#[test]
fn the_reorder_limit_outputs_the_first_picture() {
    let expected: [&[i32]; 5] = [&[], &[], &[0], &[2], &[4]];
    assert_eq!(outputs(&sps(2, 0), &PYRAMID), expected);
}

#[test]
fn the_latency_limit_is_the_reorder_limit_plus_the_increase() {
    // 2, 4 and 6 are decoded after 8 and shown before it: 2 + 2 - 1. A decoder that took the
    // syntax element for the limit let 4 and 8 out before 2 was decoded.
    let expected: [&[i32]; 5] = [&[], &[], &[0], &[2], &[4, 6, 8]];
    assert_eq!(outputs(&sps(2, 2), &PYRAMID), expected);
    // The syntax element's largest value is no limit in practice.
    assert_eq!(outputs(&sps(2, u32::MAX - 1), &PYRAMID), outputs(&sps(2, 0), &PYRAMID));
}

#[test]
fn only_pictures_shown_before_it_count_towards_a_pictures_latency() {
    // Three pictures after 8 in decoding order, none of which is shown before it: two follow it,
    // and one is never shown. 4 can still come.
    let pictures = [(8, true), (12, true), (2, false), (16, true), (4, true)];
    let expected: [&[i32]; 5] = [&[], &[], &[], &[], &[4]];
    assert_eq!(outputs(&sps(3, 1), &pictures), expected);
}

/// A reference that is out already and a picture that waits, at one order count, as in a damaged
/// stream. The one that waits comes out, once.
#[test]
fn of_two_pictures_at_one_order_count_the_waiting_one_comes_out() {
    let sps = sps(0, 0);
    let mut dpb = dpb();
    assert_eq!(decode(&mut dpb, &sps, 4, true, 1), [1]);
    assert_eq!(decode(&mut dpb, &sps, 4, true, 2), [2]);
    assert_eq!(dpb.len(), 2, "both are references");
    let mut out = Vec::new();
    dpb.output_ready(&sps, &mut out);
    dpb.drain(&mut out);
    assert!(out.is_empty(), "nothing waits: {out:?}");

    // Both waiting: in the order they were decoded in.
    let sps = self::sps(2, 0);
    assert!(decode(&mut dpb, &sps, 4, true, 1).is_empty());
    assert!(decode(&mut dpb, &sps, 4, true, 2).is_empty());
    dpb.drain(&mut out);
    assert_eq!(out, [1, 2]);
}

/// A full buffer of pictures that are out already has nothing to give, and says so.
#[test]
fn a_full_buffer_with_nothing_waiting_ends_the_output() {
    let mut sps = sps(0, 0);
    sps.max_dec_pic_buffering_minus1[0] = 1;
    let mut dpb = dpb();
    for count in [0, 2] {
        assert_eq!(decode(&mut dpb, &sps, count, true, count), [count]);
    }
    let mut out = Vec::new();
    dpb.output_before_decoding(&sps, &mut out);
    assert!(out.is_empty());
}

/// An index that names an earlier picture holds one back beyond what the SPS allows, and a buffer
/// without room outputs it all the same.
#[test]
fn an_index_holds_a_picture_back_while_there_is_room() {
    let mut sps = sps(0, 0);
    let mut dpb = dpb();
    // The picture being decoded is still to come until its access unit is finished.
    let index = |to_come| OutputOrder::Indexed { to_come, decoding_times: false };
    dpb.rule.set_order(index(2));
    assert!(decode(&mut dpb, &sps, 8, true, 8).is_empty());
    assert!(decode(&mut dpb, &sps, 4, true, 4).is_empty());
    assert!(decode(&mut dpb, &sps, 2, true, 2).is_empty());
    dpb.rule.set_order(index(6));
    let mut out = Vec::new();
    dpb.output_ready(&sps, &mut out);
    assert_eq!(out, [2, 4]);

    sps.max_dec_pic_buffering_minus1[0] = 2;
    dpb.output_before_decoding(&sps, &mut out);
    assert_eq!(out, [2, 4, 8]);
}
