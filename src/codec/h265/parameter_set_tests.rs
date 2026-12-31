// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! Parameter sets that are sent again, as they were or changed (7.4.2.4.2).

use std::io::Cursor;

use super::*;
use crate::codec::h265::synthesizer::Synthesizer;

const STREAM: &[u8] = include_bytes!("test_data/64x64-I.h265");

fn nalu(unit: &[u8]) -> Nalu<'_> {
    Nalu::next(&mut Cursor::new(unit)).expect("a NAL unit")
}

fn sps_unit(sps: &Sps) -> Vec<u8> {
    let mut unit = Vec::new();
    Synthesizer::<'_, Sps, _>::synthesize(sps, &mut unit, true).expect("an SPS");
    unit
}

fn pps_unit(pps: &Pps) -> Vec<u8> {
    let mut unit = Vec::new();
    Synthesizer::<'_, Pps, _>::synthesize(pps, &mut unit, true).expect("a PPS");
    unit
}

/// The SPS and the PPS of a stream of one 64x64 picture.
fn sets() -> (Sps, Pps) {
    let mut parser = Parser::default();
    let mut cursor = Cursor::new(STREAM);
    while let Ok(nalu) = Nalu::next(&mut cursor) {
        match nalu.header.type_ {
            NaluType::SpsNut => drop(parser.parse_sps(&nalu).expect("an SPS")),
            NaluType::PpsNut => drop(parser.parse_pps(&nalu).expect("a PPS")),
            _ => (),
        }
    }
    let pps = Pps::clone(parser.get_pps(0).expect("PPS 0"));
    (Sps::clone(&pps.sps), pps)
}

/// A PPS names its SPS by the id, so it goes with whichever SPS has that id now. What it derives
/// from the SPS changes with it: here how the tiles divide the picture.
#[test]
fn a_changed_sps_counts_for_the_ppses_that_name_it() {
    let (mut sps, mut pps) = sets();
    sps.pic_width_in_luma_samples = 640;
    sps.pic_height_in_luma_samples = 640;
    pps.tiles_enabled_flag = true;
    pps.num_tile_columns_minus1 = 1;
    pps.uniform_spacing_flag = true;

    let mut parser = Parser::default();
    parser.parse_sps(&nalu(&sps_unit(&sps))).expect("an SPS");
    parser.parse_pps(&nalu(&pps_unit(&pps))).expect("a PPS");
    let first = Rc::clone(parser.get_pps(0).unwrap());

    // As they were: nothing is replaced.
    parser.parse_sps(&nalu(&sps_unit(&sps))).expect("an SPS");
    parser.parse_pps(&nalu(&pps_unit(&pps))).expect("a PPS");
    assert!(Rc::ptr_eq(parser.get_pps(0).unwrap(), &first));

    sps.pic_width_in_luma_samples = 1280;
    parser.parse_sps(&nalu(&sps_unit(&sps))).expect("an SPS");
    let changed = parser.get_pps(0).expect("the PPS stays");
    assert_eq!(changed.sps.pic_width_in_luma_samples, 1280);
    assert!(changed.column_width_minus1[0] > first.column_width_minus1[0]);

    // Two columns don't fit in one coding tree block. Another SPS brings the PPS back.
    sps.pic_width_in_luma_samples = 8;
    parser.parse_sps(&nalu(&sps_unit(&sps))).expect("an SPS");
    assert!(parser.get_pps(0).is_none());
    sps.pic_width_in_luma_samples = 640;
    parser.parse_sps(&nalu(&sps_unit(&sps))).expect("an SPS");
    assert_eq!(**parser.get_pps(0).expect("it fits again"), *first);
}
