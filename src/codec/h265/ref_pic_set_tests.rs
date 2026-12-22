// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! Reference picture sets of more pictures than a DPB of any level holds, 16 (A.4.2), are refused.
//! `num_long_term_pics` codes up to 32 and the parser indexed past the slice header's 16 entries;
//! a short-term set predicted from another (`inter_ref_pic_set_prediction_flag`) may have one more
//! picture than that one, and the decoder indexed past its 16.

use std::io::Cursor;
use std::rc::Rc;

use super::Nalu;
use super::NaluType;
use super::Parser;
use super::Pps;
use super::ShortTermRefPicSet;
use super::SliceHeader;
use super::Sps;
use crate::bitstream_utils::BitReader;
use crate::bitstream_utils::BitWriter;
use crate::codec::h264::nalu_writer::NaluWriter;

const VIDEO: &[u8] = include_bytes!("test_data/test-25fps.h265");

/// A parser that holds the stream's parameter sets, the SPS changed to have no short-term set,
/// `candidates` long-term reference candidates and picture order counts of 4 low bits.
fn parser(candidates: u8) -> Parser {
    let mut parser = Parser::default();
    let mut cursor = Cursor::new(VIDEO);
    while parser.get_pps(0).is_none() {
        let nalu = Nalu::next(&mut cursor).expect("a NAL unit");
        match nalu.header.type_ {
            NaluType::SpsNut => drop(parser.parse_sps(&nalu).expect("the SPS")),
            NaluType::PpsNut => drop(parser.parse_pps(&nalu).expect("the PPS")),
            _ => (),
        }
    }
    let mut pps = Pps::clone(parser.get_pps(0).unwrap());
    let mut sps = Sps::clone(&pps.sps);
    sps.num_short_term_ref_pic_sets = 0;
    sps.short_term_ref_pic_set.clear();
    sps.long_term_ref_pics_present_flag = true;
    sps.num_long_term_ref_pics_sps = candidates;
    sps.log2_max_pic_order_cnt_lsb_minus4 = 0;
    pps.sps = Rc::new(sps);
    parser.active_ppses.insert(0, Rc::new(pps));
    parser
}

/// The slice header of a TRAIL_R picture that states `from_sps` long-term pictures of the SPS's
/// candidates and `explicit` of its own, each with the `delta_poc_msb_cycle_lt` given, if any. The
/// rest of the header is ones: each flag set, each Exp-Golomb code 0.
fn parse(from_sps: u32, explicit: u32, msb_cycle: Option<u32>) -> Result<SliceHeader, String> {
    let candidates = if from_sps > 0 { 32 } else { 0 };
    let mut unit = Vec::new();
    let mut w = NaluWriter::new(&mut unit, true);
    w.write_header_hevc(NaluType::TrailR as u8, 0, 1).unwrap();
    w.write_u(1, 1u32).unwrap(); // first_slice_segment_in_pic_flag
    w.write_ue(0u32).unwrap(); // slice_pic_parameter_set_id
    w.write_ue(2u32).unwrap(); // slice_type: I
    w.write_u(4, 1u32).unwrap(); // slice_pic_order_cnt_lsb
    w.write_u(1, 0u32).unwrap(); // short_term_ref_pic_set_sps_flag
    w.write_ue(0u32).unwrap(); // num_negative_pics
    w.write_ue(0u32).unwrap(); // num_positive_pics
    if candidates > 0 {
        w.write_ue(from_sps).unwrap(); // num_long_term_sps
    }
    w.write_ue(explicit).unwrap(); // num_long_term_pics
    for i in 0..from_sps + explicit {
        if i < from_sps {
            w.write_u(5, i).unwrap(); // lt_idx_sps
        } else {
            w.write_u(4, i % 16).unwrap(); // poc_lsb_lt
            w.write_u(1, 0u32).unwrap(); // used_by_curr_pic_lt_flag
        }
        w.write_u(1, msb_cycle.is_some()).unwrap(); // delta_poc_msb_present_flag
        if let Some(cycle) = msb_cycle {
            w.write_ue(cycle).unwrap(); // delta_poc_msb_cycle_lt
        }
    }
    for _ in 0..8 {
        w.write_u(8, 0xffu32).unwrap();
    }
    w.flush_padded().unwrap();
    drop(w);
    let nalu = Nalu::next(&mut Cursor::new(&unit[..])).expect("a NAL unit");
    let slice = parser(candidates).parse_slice_header(nalu)?;
    Ok(slice.header)
}

/// 16 long-term pictures are read, whichever way they are stated.
#[test]
fn as_many_long_term_pictures_as_a_dpb_holds_are_read() {
    for (from_sps, explicit) in [(0, 16), (16, 0), (7, 9)] {
        let header = parse(from_sps, explicit, None).expect("16 long-term pictures");
        assert_eq!(u32::from(header.num_long_term_sps), from_sps);
        assert_eq!(u32::from(header.num_long_term_pics), explicit);
    }
}

/// More are refused, up to the 32 their counts code.
#[test]
fn more_long_term_pictures_than_a_dpb_holds_are_refused() {
    for (from_sps, explicit) in [(0, 17), (17, 0), (8, 9), (0, 32), (32, 0), (16, 16)] {
        let refused = parse(from_sps, explicit, None).expect_err("too many long-term pictures");
        let why = format!("{} long-term reference pictures", from_sps + explicit);
        assert!(refused.contains(&why), "{from_sps} and {explicit}: {refused}");
    }
}

/// Each `delta_poc_msb_cycle_lt` adds to the one before it (equation 7-52): 16 of the largest,
/// 2^28 at 4 low bits, overflow 32 bits.
#[test]
fn a_long_term_msb_cycle_past_32_bits_is_refused() {
    let header = parse(0, 15, Some(1 << 28)).expect("a cycle of 15 * 2^28");
    assert_eq!(header.delta_poc_msb_cycle_lt[14], 15 << 28);
    let refused = parse(0, 16, Some(1 << 28)).expect_err("a cycle of 2^32");
    assert!(refused.contains("delta_poc_msb_cycle_lt[15]"), "{refused}");
}

/// The short-term set predicted from one of `count` pictures, before the current picture where
/// `before` and after it else, by keeping all of them and the reference set's own picture.
fn predicted(count: u8, before: bool) -> Result<ShortTermRefPicSet, String> {
    let mut from = ShortTermRefPicSet { num_delta_pocs: count.into(), ..Default::default() };
    let deltas = if before {
        from.num_negative_pics = count;
        &mut from.delta_poc_s0
    } else {
        from.num_positive_pics = count;
        &mut from.delta_poc_s1
    };
    for (i, delta) in deltas.iter_mut().take(count.into()).enumerate() {
        *delta = (i as i32 + 1) * if before { -1 } else { 1 };
    }
    let sps = Sps {
        num_short_term_ref_pic_sets: 2,
        short_term_ref_pic_set: vec![from],
        ..Default::default()
    };

    let mut data = Vec::new();
    let mut w = BitWriter::new(&mut data);
    w.write_f(1, 1u32).unwrap(); // inter_ref_pic_set_prediction_flag
    w.write_f(1, before).unwrap(); // delta_rps_sign
    w.write_f(1, 1u32).unwrap(); // abs_delta_rps_minus1: 0
    for _ in 0..=count {
        w.write_f(1, 1u32).unwrap(); // used_by_curr_pic_flag
    }
    w.flush().unwrap();
    drop(w);

    let mut set = ShortTermRefPicSet::default();
    Parser::parse_short_term_ref_pic_set(&sps, &mut set, &mut BitReader::new(&data, false), 1)?;
    Ok(set)
}

/// A predicted set has up to the 16 pictures a DPB holds; the seventeenth is refused.
#[test]
fn a_predicted_short_term_set_of_more_pictures_than_a_dpb_holds_is_refused() {
    for before in [true, false] {
        let set = predicted(15, before).expect("16 pictures");
        assert_eq!(set.num_delta_pocs, 16);
        let refused = predicted(16, before).expect_err("17 pictures");
        assert!(refused.contains("17 short-term reference pictures"), "{refused}");
    }
}
