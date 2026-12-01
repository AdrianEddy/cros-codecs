// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! Level 8.5 (`general_level_idc` 255), the level Annex A sets no limits for,
//! which x265 writes into every lossless stream: its parameter sets parse,
//! where the parser refused them as "Invalid Level 255", and the level gives
//! the largest MaxDpbSize at any picture size (Equation A-2 with no
//! MaxLumaPs).

use std::io::Cursor;

use super::Level;
use super::Nalu;
use super::Parser;

/// The parameter sets x265 wrote for one 64 x 64 4:2:0 8-bit picture it coded
/// lossless, each with its two-byte NAL unit header and its emulation
/// prevention: FFmpeg n9.0.2's libx265, `-pix_fmt yuv420p -x265-params
/// lossless=1:total-frames=1:vui-timing-info=0:vui-hrd-info=0` (a Main Still
/// Picture stream at level 8.5, `ff` after its profile, tier and constraint
/// flags).
const VPS: &[u8] = &[
    0x40, 0x01, 0x0c, 0x01, 0xff, 0xff, 0x03, 0x70, 0x00, 0x00, 0x03, 0x00, 0x90, 0x00, 0x00, 0x03,
    0x00, 0x00, 0x03, 0x00, 0xff, 0x95, 0x98, 0x09,
];
const SPS: &[u8] = &[
    0x42, 0x01, 0x01, 0x03, 0x70, 0x00, 0x00, 0x03, 0x00, 0x90, 0x00, 0x00, 0x03, 0x00, 0x00, 0x03,
    0x00, 0xff, 0xa0, 0x20, 0x81, 0x05, 0x96, 0x56, 0x69, 0x24, 0xca, 0xf0, 0x16, 0x80, 0x10,
];
const PPS: &[u8] = &[0x44, 0x01, 0xc1, 0x71, 0xa9, 0x12];

#[test]
fn level_8_5_is_the_level_idc_255() {
    assert_eq!(Level::try_from(255u8), Ok(Level::L8_5));
    assert_eq!(Level::L8_5 as u8, 255);
    for not_a_level in [0u8, 31, 187, 210, 254] {
        assert!(Level::try_from(not_a_level).is_err(), "general_level_idc {not_a_level}");
    }
}

#[test]
fn a_lossless_stream_s_parameter_sets_parse_at_level_8_5() {
    let stream: Vec<u8> =
        [VPS, SPS, PPS].into_iter().flat_map(|unit| [&[0u8, 0, 0, 1][..], unit].concat()).collect();
    let mut cursor = Cursor::new(stream.as_slice());
    let mut parser = Parser::default();

    let vps = Nalu::next(&mut cursor).expect("the VPS");
    let vps = parser.parse_vps(&vps).expect("a level 8.5 VPS parses");
    assert_eq!(vps.profile_tier_level.general_level_idc, Level::L8_5);

    let sps = Nalu::next(&mut cursor).expect("the SPS");
    let sps = parser.parse_sps(&sps).expect("a level 8.5 SPS parses").clone();
    assert_eq!(sps.profile_tier_level.general_profile_idc, 3, "Main Still Picture");
    assert_eq!(sps.profile_tier_level.general_level_idc, Level::L8_5);
    assert_eq!((sps.pic_width_in_luma_samples, sps.pic_height_in_luma_samples), (64, 64));

    let pps = Nalu::next(&mut cursor).expect("the PPS");
    parser.parse_pps(&pps).expect("its PPS parses");

    // No MaxLumaPs: the largest MaxDpbSize, at the largest picture a SPS can
    // state too, where level 6.2's MaxLumaPs leaves its smallest.
    assert_eq!(sps.max_dpb_size(), 16);
    let mut largest = sps.clone();
    largest.pic_size_in_samples_y = 16888 * 16888;
    assert_eq!(largest.max_dpb_size(), 16);
    largest.profile_tier_level.general_level_idc = Level::L6_2;
    assert_eq!(largest.max_dpb_size(), 6, "level 6.2's MaxDpbSize past its MaxLumaPs");
}
