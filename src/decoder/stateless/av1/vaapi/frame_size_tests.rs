// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! A picture shows its own frame, whatever OBU its header came in: neither the largest frame of
//! the sequence nor the render size, which a frame of any size may state up to 65536 x 65536.

use super::visible_rect;
use crate::codec::av1::parser::FrameHeaderObu;
use crate::Rect;

#[test]
fn a_picture_shows_its_frame_after_superres_whatever_its_render_size() {
    for (render_width, render_height) in [(320, 240), (160, 120), (65536, 65536)] {
        let hdr = FrameHeaderObu {
            frame_width: 160,
            upscaled_width: 320,
            frame_height: 240,
            render_width,
            render_height,
            ..Default::default()
        };
        assert_eq!(visible_rect(&hdr), Rect { x: 0, y: 0, width: 320, height: 240 });
    }
}
