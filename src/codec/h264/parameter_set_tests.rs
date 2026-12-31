// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! Parameter sets that are sent again, as they were or changed (7.4.1.2.1).

use super::*;

/// Baseline, 64x64: `level_idc` is the fourth byte of the unit.
const SPS: [u8; 11] = [0, 0, 0, 1, 0x67, 0x42, 0xc0, 0x0a, 0xda, 0x10, 0x99];
const PPS: [u8; 8] = [0, 0, 0, 1, 0x68, 0xce, 0x38, 0x80];

fn nalu(unit: &[u8]) -> Nalu<'_> {
    Nalu::next(&mut Cursor::new(unit)).expect("a NAL unit")
}

/// A PPS names its SPS by the id, so it goes with whichever SPS has that id now.
#[test]
fn a_changed_sps_counts_for_the_ppses_that_name_it() {
    let mut parser = Parser::default();
    parser.parse_sps(&nalu(&SPS)).expect("an SPS");
    parser.parse_pps(&nalu(&PPS)).expect("a PPS");
    let (sps, pps) = (Rc::clone(parser.get_sps(0).unwrap()), Rc::clone(parser.get_pps(0).unwrap()));

    // As they were: nothing is replaced.
    parser.parse_sps(&nalu(&SPS)).expect("an SPS");
    parser.parse_pps(&nalu(&PPS)).expect("a PPS");
    assert!(Rc::ptr_eq(parser.get_sps(0).unwrap(), &sps));
    assert!(Rc::ptr_eq(parser.get_pps(0).unwrap(), &pps));

    let mut level_1_1 = SPS;
    level_1_1[7] = 0x0b;
    parser.parse_sps(&nalu(&level_1_1)).expect("an SPS");
    let changed = parser.get_pps(0).expect("the PPS stays");
    assert_eq!(changed.sps.level_idc, Level::L1_1);
    assert!(Rc::ptr_eq(&changed.sps, parser.get_sps(0).unwrap()));
    assert_eq!(pps.sps.level_idc, Level::L1, "a picture that began with it keeps it");

    // An SPS that can't be read changes neither.
    parser.parse_sps(&nalu(&SPS[..7])).expect_err("cut short");
    assert_eq!(parser.get_pps(0).unwrap().sps.level_idc, Level::L1_1);
}
