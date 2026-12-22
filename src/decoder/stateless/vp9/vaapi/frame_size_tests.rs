// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! A VP9 frame is up to 65536 pixels wide and high, one more than VA-API's 16-bit sizes hold: such
//! a frame is refused with an error, where it panicked.

use super::build_pic_param;
use crate::codec::vp9::parser::Header;
use crate::codec::vp9::parser::NUM_REF_FRAMES;

#[test]
fn a_frame_size_past_16_bits_is_refused() {
    let build = |width, height| {
        build_pic_param(&Header { width, height, ..Default::default() }, [0; NUM_REF_FRAMES])
    };
    assert!(build(65535, 65535).is_ok());
    assert!(build(65536, 64).is_err());
    assert!(build(64, 65536).is_err());
}
