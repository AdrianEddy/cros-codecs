// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! The visible rectangle the VA-API and V4L2 backends state for an H.264 or
//! H.265 stream (`visible_rect`), whose size (`Resolution::from`) is the
//! stream's `StreamInfo::display_resolution` and every decoded picture's: a
//! picture cropped at its left and top shows the size its window keeps, from the
//! window's first sample. Both took the left and top crop off a second time:
//! the rectangle's `width` and `height` held the window's size as the parsers
//! stated it, and `Resolution::from` took `x` and `y` off them.

use std::rc::Rc;

use crate::codec::h264::parser::Sps;
use crate::codec::h264::parser::SpsBuilder;
use crate::Rect;
use crate::Resolution;

/// A 640 x 368 4:2:0 H.264 frame cropped 16 in from its left, 8 from its right,
/// 8 down from its top and 8 up from its bottom (crop units of 2 luma samples):
/// 616 x 352 from (16, 8).
fn h264_sps() -> Rc<Sps> {
    SpsBuilder::new()
        .chroma_format_idc(1)
        .frame_mbs_only_flag(true)
        .resolution(640, 368)
        .frame_crop_offsets(4, 4, 8, 4)
        .build()
}

#[cfg(feature = "vaapi")]
#[test]
fn vaapi_states_an_h264_or_h265_stream_s_window_at_the_size_it_keeps() {
    use crate::backend::vaapi::decoder::VaStreamInfo;
    use crate::codec::h265::parser::Sps as H265Sps;

    let h264 = h264_sps();
    let visible = (&h264).visible_rect();
    assert_eq!(visible, Rect { x: 16, y: 8, width: 616, height: 352 });
    assert_eq!(Resolution::from(visible), Resolution { width: 616, height: 352 });

    // A 320 x 240 4:2:0 picture whose window crops 16 luma samples from its
    // left, 8 from its right, 8 from its top and 4 from its bottom: 296 x 228
    // from (16, 8).
    let h265 = H265Sps {
        chroma_format_idc: 1,
        chroma_array_type: 1,
        pic_width_in_luma_samples: 320,
        pic_height_in_luma_samples: 240,
        conformance_window_flag: true,
        conf_win_left_offset: 8,
        conf_win_right_offset: 4,
        conf_win_top_offset: 4,
        conf_win_bottom_offset: 2,
        ..Default::default()
    };
    let visible = (&h265).visible_rect();
    assert_eq!(visible, Rect { x: 16, y: 8, width: 296, height: 228 });
    assert_eq!(Resolution::from(visible), Resolution { width: 296, height: 228 });
}

#[cfg(feature = "v4l2")]
#[test]
fn v4l2_states_an_h264_stream_s_window_at_the_size_it_keeps() {
    use crate::backend::v4l2::decoder::V4l2StreamInfo;

    let h264 = h264_sps();
    let visible = (&h264).visible_rect();
    assert_eq!(visible, Rect { x: 16, y: 8, width: 616, height: 352 });
    assert_eq!(Resolution::from(visible), Resolution { width: 616, height: 352 });
}
