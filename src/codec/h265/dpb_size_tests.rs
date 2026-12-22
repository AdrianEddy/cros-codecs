// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! `sps_max_dec_pic_buffering_minus1` is at most MaxDpbSize - 1 (H.265 7.4.3.2.1), and so 15 at any
//! level (A.4.2). The parser took 16, a DPB of one picture more than any decoder has.

use std::io::Cursor;

use super::Level;
use super::Nalu;
use super::Parser;
use super::ProfileTierLevel;
use super::Sps;
use crate::codec::h265::synthesizer::Synthesizer;

/// A Main SPS for a 64 x 64 picture whose DPB holds `pictures`, written by the synthesizer and
/// parsed back.
fn sps_of(pictures: u8) -> Result<u8, String> {
    let mut compat = [false; 32];
    compat[1] = true;
    let sps = Sps {
        profile_tier_level: ProfileTierLevel {
            general_profile_idc: 1,
            general_profile_compatibility_flag: compat,
            general_level_idc: Level::L4,
            ..Default::default()
        },
        chroma_format_idc: 1,
        pic_width_in_luma_samples: 64,
        pic_height_in_luma_samples: 64,
        sub_layer_ordering_info_present_flag: true,
        max_dec_pic_buffering_minus1: [pictures - 1, 0, 0, 0, 0, 0, 0],
        log2_diff_max_min_luma_coding_block_size: 3,
        log2_diff_max_min_luma_transform_block_size: 3,
        ..Default::default()
    };
    let mut unit = Vec::new();
    Synthesizer::<'_, Sps, _>::synthesize(&sps, &mut unit, true).expect("the SPS is written");
    let nalu = Nalu::next(&mut Cursor::new(unit.as_slice())).expect("the SPS");
    let mut parser = Parser::default();
    let parsed = parser.parse_sps(&nalu)?;
    Ok(parsed.max_dec_pic_buffering_minus1[0] + 1)
}

#[test]
fn a_dpb_holds_at_most_16_pictures() {
    assert_eq!(sps_of(16), Ok(16));
    assert!(sps_of(17).is_err());
}
