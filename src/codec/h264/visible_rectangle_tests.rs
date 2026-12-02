// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! An SPS's cropping rectangle (7.4.2.1.1) as `Sps::visible_rectangle` states
//! it: `min` the window's first luma sample and `max` one past its last, so a
//! picture's `display_resolution` (`max - min`) is the size the window keeps,
//! its left and top crop taken off once. `max` was the window's size, which
//! every reader took as its far corner, so a frame cropped at its left or top
//! came out short by that crop, or underflowed. The parser refuses a crop that
//! keeps no column or row of the frame (it took one as wide or as tall as the
//! frame).

use std::borrow::Cow;
use std::io::Cursor;
use std::rc::Rc;

use super::Level;
use super::Nalu;
use super::NaluHeader;
use super::NaluType;
use super::Parser;
use super::Point;
use super::Profile;
use super::Rect;
use super::Slice;
use super::SliceHeader;
use super::Sps;
use super::SpsBuilder;
use crate::codec::h264::picture::PictureData;
use crate::codec::h264::synthesizer::Synthesizer;
use crate::Resolution;

/// A High 4:2:0 frame-coded SPS of `width` x `height` luma samples (whole
/// macroblocks), cropping `offsets` crop units (top, bottom, left, right; a
/// crop unit is 2 luma samples each way) where it is `Some`.
fn sps(width: u32, height: u32, offsets: Option<[u32; 4]>) -> Rc<Sps> {
    let builder = SpsBuilder::new()
        .seq_parameter_set_id(0)
        .profile_idc(Profile::High)
        .level_idc(Level::L4)
        .resolution(width, height)
        .chroma_format_idc(1)
        .frame_mbs_only_flag(true)
        .direct_8x8_inference_flag(true)
        .max_num_ref_frames(1)
        .max_frame_num(16)
        .pic_order_cnt_type(0)
        .max_pic_order_cnt_lsb(32)
        .bit_depth_luma(8)
        .bit_depth_chroma(8);
    let builder = match offsets {
        Some([top, bottom, left, right]) => builder.frame_crop_offsets(top, bottom, left, right),
        None => builder,
    };
    builder.build()
}

/// `sps` as the parser reads it back from its synthesized NAL unit.
fn parsed(sps: &Sps) -> Result<Rc<Sps>, String> {
    let mut unit = Vec::new();
    Synthesizer::<'_, Sps, _>::synthesize(3, sps, &mut unit, true).expect("the SPS is written");
    let nalu = Nalu::next(&mut Cursor::new(unit.as_slice())).expect("the SPS");
    let mut parser = Parser::default();
    let parsed = parser.parse_sps(&nalu)?.clone();
    Ok(parsed)
}

/// The window's first sample at (`x0`, `y0`), one past its last at (`x1`, `y1`).
fn rect(x0: u32, y0: u32, x1: u32, y1: u32) -> Rect<u32> {
    Rect { min: Point { x: x0, y: y0 }, max: Point { x: x1, y: y1 } }
}

/// The size of an IDR picture on `sps` (`PictureData` reads the slice's header
/// and its NAL unit header only).
fn picture_size(sps: &Sps) -> Resolution {
    let slice = Slice {
        header: SliceHeader::default(),
        nalu: Nalu {
            header: NaluHeader { ref_idc: 3, type_: NaluType::SliceIdr, idr_pic_flag: true },
            data: Cow::Borrowed(&[]),
            size: 0,
            offset: 0,
        },
    };
    PictureData::new_from_slice(&slice, sps, 0, None).display_resolution
}

/// A 640 x 368 frame (40 x 23 macroblocks) cropped 16 in from its left, 8 from
/// its right, 8 down from its top and 8 up from its bottom: the window's first
/// sample is (16, 8) and one past its last (632, 360), and a picture on it is
/// 616 x 352 (it was 600 x 344). A frame that crops nothing is its whole.
#[test]
fn a_cropped_frame_s_window_runs_from_its_first_sample_to_one_past_its_last() {
    let cropped = parsed(&sps(640, 368, Some([4, 4, 8, 4]))).expect("the cropped SPS parses");
    assert_eq!(cropped.visible_rectangle(), rect(16, 8, 632, 360));
    assert_eq!(picture_size(&cropped), Resolution { width: 616, height: 352 });

    let whole = parsed(&sps(320, 240, None)).expect("the SPS parses");
    assert_eq!(whole.visible_rectangle(), rect(0, 0, 320, 240));
    assert_eq!(picture_size(&whole), Resolution { width: 320, height: 240 });
}

/// A frame cropped down to its right-most columns or bottom-most rows, its left
/// (top) crop larger than what the window keeps, which the standard allows (it
/// bounds only the two crops' sum): a 64 x 48 frame cropped 40 in from its left
/// and 4 from its right keeps 20 columns from x 40; cropped 36 down from its top
/// and 4 up from its bottom, 8 rows from y 36. The size came out as
/// (W - L - R) - L, which underflowed.
#[test]
fn a_frame_cropped_to_its_far_columns_or_rows_keeps_them() {
    let right_most = parsed(&sps(64, 48, Some([0, 0, 20, 2]))).expect("the SPS parses");
    assert_eq!(right_most.visible_rectangle(), rect(40, 0, 60, 48));
    assert_eq!(picture_size(&right_most), Resolution { width: 20, height: 48 });

    let bottom_most = parsed(&sps(64, 48, Some([18, 2, 0, 0]))).expect("the SPS parses");
    assert_eq!(bottom_most.visible_rectangle(), rect(0, 36, 64, 44));
    assert_eq!(picture_size(&bottom_most), Resolution { width: 64, height: 8 });
}

/// A crop keeps at least one crop unit of the frame each way (7.4.2.1.1): left
/// and right offsets of 32 crop units on a 64-wide frame keep no column and are
/// refused, as are top and bottom ones of 24 on a 48-tall frame; one unit less
/// keeps 2 columns or rows. Offsets whose sum or scaled sum passes u32 are
/// refused, never wrapped.
#[test]
fn a_crop_that_keeps_no_column_or_row_is_refused() {
    assert!(parsed(&sps(64, 48, Some([0, 0, 16, 16]))).is_err(), "a crop as wide as the frame");
    assert!(parsed(&sps(64, 48, Some([12, 12, 0, 0]))).is_err(), "a crop as tall as the frame");

    let narrowest = parsed(&sps(64, 48, Some([0, 0, 16, 15]))).expect("2 columns kept");
    assert_eq!(narrowest.visible_rectangle(), rect(32, 0, 34, 48));
    let shortest = parsed(&sps(64, 48, Some([12, 11, 0, 0]))).expect("2 rows kept");
    assert_eq!(shortest.visible_rectangle(), rect(0, 24, 64, 26));

    for (left, right) in [(1 << 31, 0), (u32::MAX - 1, 2)] {
        assert!(parsed(&sps(64, 48, Some([0, 0, left, right]))).is_err(), "{left} + {right}");
    }
}
