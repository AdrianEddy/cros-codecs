// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! Level 8.5 (`general_level_idc` 255), the level Annex A sets no limits for,
//! which x265 writes into every lossless stream: its parameter sets parse,
//! where the parser refused them as "Invalid Level 255", and the level gives
//! the largest MaxDpbSize at any picture size (it has no MaxLumaPs). H.265 V9's
//! other new levels, 6.3, 7, 7.1 and 7.2, are named with their Table A.8
//! limits, and a level 7 picture parses at the largest size they allow.

use std::io::Cursor;

use super::Level;
use super::Nalu;
use super::Parser;
use super::ProfileTierLevel;
use super::Sps;
use crate::codec::h265::synthesizer::Synthesizer;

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
    for not_a_level in [0u8, 31, 187, 211, 254] {
        assert!(Level::try_from(not_a_level).is_err(), "general_level_idc {not_a_level}");
    }
}

/// Every level of H.265 V9's Table A.8 is its `general_level_idc`, 30 times
/// the level number, with the table's MaxLumaPs, and no other value but level
/// 8.5's 255 is a level.
#[test]
fn every_level_of_table_a_8_is_named_with_its_max_luma_ps() {
    let table = [
        (30u8, Level::L1, 36864u32),
        (60, Level::L2, 122880),
        (63, Level::L2_1, 245760),
        (90, Level::L3, 552960),
        (93, Level::L3_1, 983040),
        (120, Level::L4, 2228224),
        (123, Level::L4_1, 2228224),
        (150, Level::L5, 8912896),
        (153, Level::L5_1, 8912896),
        (156, Level::L5_2, 8912896),
        (180, Level::L6, 35651584),
        (183, Level::L6_1, 35651584),
        (186, Level::L6_2, 35651584),
        (189, Level::L6_3, 80216064),
        (210, Level::L7, 142606336),
        (213, Level::L7_1, 142606336),
        (216, Level::L7_2, 142606336),
    ];
    for (idc, level, max_luma_ps) in table {
        assert_eq!(Level::try_from(idc), Ok(level), "general_level_idc {idc}");
        assert_eq!(level as u8, idc);
        let ptl = ProfileTierLevel { general_level_idc: level, ..Default::default() };
        assert_eq!(ptl.max_luma_ps(), Some(max_luma_ps), "{level:?}");
    }
    for idc in 0..=u8::MAX {
        let named = idc == 255 || table.iter().any(|&(level_idc, ..)| level_idc == idc);
        assert_eq!(Level::try_from(idc).is_ok(), named, "general_level_idc {idc}");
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

    // No MaxLumaPs: the largest MaxDpbSize at any picture size, the largest an
    // SPS can hold (past 2^31 samples) too, where level 6.2's MaxLumaPs leaves
    // its smallest.
    assert_eq!(sps.profile_tier_level.max_luma_ps(), None);
    assert_eq!(sps.max_dpb_size(), 16);
    let mut largest = sps.clone();
    largest.pic_size_in_samples_y = u32::from(u16::MAX) * u32::from(u16::MAX);
    assert_eq!(largest.max_dpb_size(), 16);
    largest.profile_tier_level.general_level_idc = Level::L6_2;
    assert_eq!(largest.max_dpb_size(), 6, "level 6.2's MaxDpbSize past its MaxLumaPs");
}

/// A Main SPS at level 7 for a `width` x `height` picture (4:2:0, 8-bit, CTB
/// 64), written by the synthesizer and parsed back.
fn level_7_sps(width: u16, height: u16) -> Result<Sps, String> {
    let mut compat = [false; 32];
    compat[1] = true;
    let mut max_dec_pic_buffering_minus1 = [0u8; 7];
    max_dec_pic_buffering_minus1[0] = 4;
    let sps = Sps {
        profile_tier_level: ProfileTierLevel {
            general_profile_idc: 1,
            general_profile_compatibility_flag: compat,
            general_progressive_source_flag: true,
            general_frame_only_constraint_flag: true,
            general_level_idc: Level::L7,
            ..Default::default()
        },
        chroma_format_idc: 1,
        pic_width_in_luma_samples: width,
        pic_height_in_luma_samples: height,
        log2_max_pic_order_cnt_lsb_minus4: 4,
        sub_layer_ordering_info_present_flag: true,
        max_dec_pic_buffering_minus1,
        log2_diff_max_min_luma_coding_block_size: 3,
        log2_diff_max_min_luma_transform_block_size: 3,
        ..Default::default()
    };
    let mut unit = Vec::new();
    Synthesizer::<'_, Sps, _>::synthesize(&sps, &mut unit, true).expect("the SPS is written");
    let nalu = Nalu::next(&mut Cursor::new(unit.as_slice())).expect("the SPS");
    let mut parser = Parser::default();
    let parsed = parser.parse_sps(&nalu)?.clone();
    Ok(parsed)
}

/// Level 7's pictures are as wide and as tall as Sqrt(MaxLumaPs * 8), 33776
/// luma samples (A.4.1 b, c), the most any level with limits allows: such a
/// picture parses, at the MaxDpbSize Equation A-2 gives it, and one a coding
/// block wider or taller is refused.
#[test]
fn a_level_7_picture_parses_as_large_as_any_level_allows() {
    let sps = level_7_sps(33776, 33776).expect("a 33776 x 33776 picture at level 7");
    assert_eq!(sps.profile_tier_level.general_level_idc, Level::L7);
    assert_eq!((sps.pic_width_in_luma_samples, sps.pic_height_in_luma_samples), (33776, 33776));
    assert_eq!(sps.pic_size_in_samples_y, 33776 * 33776);
    assert_eq!(sps.max_dpb_size(), 6, "past three quarters of level 7's MaxLumaPs");
    assert!(level_7_sps(33784, 64).is_err(), "a picture wider than any level allows");
    assert!(level_7_sps(64, 33784).is_err(), "a picture taller than any level allows");
}
