// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! An SPS's conformance cropping window (7.4.3.2.1) as `Sps::visible_rectangle`
//! states it: `min` the window's first luma sample and `max` one past its last.
//! `max` was the window's size, which every reader took as its far corner, so a
//! picture cropped at its left or top came out short by that crop. The parser
//! refuses a window that keeps no column or row of the picture: it read the
//! offsets unchecked, and `visible_rectangle` scaled and subtracted them in u32,
//! overflowing on a large offset.

use std::io::Cursor;

use super::Level;
use super::Nalu;
use super::Parser;
use super::Point;
use super::ProfileTierLevel;
use super::Rect;
use super::Sps;
use crate::codec::h265::synthesizer::Synthesizer;

/// A Main SPS at level 4 for a `width` x `height` picture of
/// `chroma_format_idc` (CTB 64, coding blocks of 8 and up), stating the
/// conformance window `window` (left, right, top, bottom offsets, in units of
/// SubWidthC and SubHeightC) where it is `Some`.
fn sps(chroma_format_idc: u8, width: u16, height: u16, window: Option<[u32; 4]>) -> Sps {
    let mut compat = [false; 32];
    compat[1] = true;
    let mut max_dec_pic_buffering_minus1 = [0u8; 7];
    max_dec_pic_buffering_minus1[0] = 4;
    let [left, right, top, bottom] = window.unwrap_or_default();
    Sps {
        profile_tier_level: ProfileTierLevel {
            general_profile_idc: 1,
            general_profile_compatibility_flag: compat,
            general_progressive_source_flag: true,
            general_frame_only_constraint_flag: true,
            general_level_idc: Level::L4,
            ..Default::default()
        },
        chroma_format_idc,
        pic_width_in_luma_samples: width,
        pic_height_in_luma_samples: height,
        conformance_window_flag: window.is_some(),
        conf_win_left_offset: left,
        conf_win_right_offset: right,
        conf_win_top_offset: top,
        conf_win_bottom_offset: bottom,
        log2_max_pic_order_cnt_lsb_minus4: 4,
        sub_layer_ordering_info_present_flag: true,
        max_dec_pic_buffering_minus1,
        log2_diff_max_min_luma_coding_block_size: 3,
        log2_diff_max_min_luma_transform_block_size: 3,
        ..Default::default()
    }
}

/// `sps` as the parser reads it back from its synthesized NAL unit.
fn parsed(sps: &Sps) -> Result<Sps, String> {
    let mut unit = Vec::new();
    Synthesizer::<'_, Sps, _>::synthesize(sps, &mut unit, true).expect("the SPS is written");
    let nalu = Nalu::next(&mut Cursor::new(unit.as_slice())).expect("the SPS");
    let mut parser = Parser::default();
    let parsed = parser.parse_sps(&nalu)?.clone();
    Ok(parsed)
}

/// The window's first sample at (`x0`, `y0`), one past its last at (`x1`, `y1`).
fn rect(x0: u32, y0: u32, x1: u32, y1: u32) -> Rect<u32> {
    Rect { min: Point { x: x0, y: y0 }, max: Point { x: x1, y: y1 } }
}

/// A 320 x 240 picture's window of offsets 8 left, 4 right, 4 top and 2 bottom,
/// in chroma samples: 4:2:0 crops 16, 8, 8 and 4 luma samples, so the window's
/// first sample is (16, 8) and one past its last (312, 236), 296 x 228; 4:2:2
/// crops rows in luma samples; 4:4:4 and monochrome crop luma samples each way.
/// A picture with no window is its whole.
#[test]
fn a_window_runs_from_its_first_sample_to_one_past_its_last() {
    let window = Some([8, 4, 4, 2]);
    for (chroma_format_idc, visible) in [
        (1, rect(16, 8, 312, 236)),
        (2, rect(16, 4, 312, 238)),
        (3, rect(8, 4, 316, 238)),
        (0, rect(8, 4, 316, 238)),
    ] {
        let sps = parsed(&sps(chroma_format_idc, 320, 240, window)).expect("the SPS parses");
        assert_eq!(sps.visible_rectangle(), visible, "chroma_format_idc {chroma_format_idc}");
    }
    let whole = parsed(&sps(1, 320, 240, None)).expect("the SPS parses");
    assert_eq!(whole.visible_rectangle(), rect(0, 0, 320, 240));
}

/// SubWidthC * (left + right) is less than the picture's width and SubHeightC *
/// (top + bottom) less than its height (7.4.3.2.1): a 4:2:0 window of 160
/// columns of chroma on a 320-wide picture keeps nothing and is refused, as is
/// one of 120 rows on a 240-tall one, and of 320 columns of a monochrome one;
/// one less keeps 2 luma samples (1 for monochrome). Offsets whose sum or scaled
/// sum passes u32 are refused, never wrapped.
#[test]
fn a_window_that_keeps_no_column_or_row_is_refused() {
    assert!(parsed(&sps(1, 320, 240, Some([80, 80, 0, 0]))).is_err(), "as wide as the picture");
    assert!(parsed(&sps(1, 320, 240, Some([0, 0, 60, 60]))).is_err(), "as tall as the picture");
    assert!(parsed(&sps(0, 320, 240, Some([160, 160, 0, 0]))).is_err(), "monochrome, as wide");

    let narrowest = parsed(&sps(1, 320, 240, Some([80, 79, 0, 0]))).expect("2 columns kept");
    assert_eq!(narrowest.visible_rectangle(), rect(160, 0, 162, 240));
    let shortest = parsed(&sps(1, 320, 240, Some([0, 0, 60, 59]))).expect("2 rows kept");
    assert_eq!(shortest.visible_rectangle(), rect(0, 120, 320, 122));
    let one_column = parsed(&sps(0, 320, 240, Some([160, 159, 0, 0]))).expect("1 column kept");
    assert_eq!(one_column.visible_rectangle(), rect(160, 0, 161, 240));

    for (left, right) in [(1 << 31, 0), (u32::MAX - 1, 2)] {
        assert!(parsed(&sps(1, 320, 240, Some([left, right, 0, 0]))).is_err(), "{left} + {right}");
    }
    for (top, bottom) in [(1 << 31, 0), (u32::MAX - 1, 2)] {
        assert!(parsed(&sps(1, 320, 240, Some([0, 0, top, bottom]))).is_err(), "{top} + {bottom}");
    }
}
