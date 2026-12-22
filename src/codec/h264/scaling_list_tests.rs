// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! The scaling list syntax (H.264 7.3.2.1.1.1): each entry is the one before it
//! plus `delta_scale`, modulo 256, for any `delta_scale` a signed Exp-Golomb
//! code can hold.

use super::Parser;
use crate::bitstream_utils::BitReader;
use crate::codec::h264::nalu_writer::NaluWriter;

/// The 4x4 list that `delta_scales` code.
fn scaling_list(delta_scales: [i32; 16]) -> [u8; 16] {
    let mut bits = Vec::new();
    let mut writer = NaluWriter::new(&mut bits, false);
    for delta_scale in delta_scales {
        writer.write_se(delta_scale).expect("a signed code");
    }
    writer.flush_padded().expect("the last byte");
    drop(writer);

    let mut list = [0; 16];
    let mut use_default = false;
    Parser::parse_scaling_list(&mut BitReader::new(&bits, false), &mut list, &mut use_default)
        .expect("a scaling list");
    assert!(!use_default);
    list
}

#[test]
fn entries_add_up_modulo_256() {
    let mut delta_scales = [1; 16];
    // From 8: 9, 10, then back to 5 and past 255 to 4.
    delta_scales[2] = -5;
    delta_scales[3] = 255;
    let list = scaling_list(delta_scales);
    assert_eq!(list[..6], [9, 10, 5, 4, 5, 6]);
}

#[test]
fn the_largest_delta_scale_does_not_overflow() {
    let mut delta_scales = [1; 16];
    // 2^31 - 1 is 255 modulo 256, and its negative 1.
    delta_scales[0] = i32::MAX;
    delta_scales[1] = -i32::MAX;
    let list = scaling_list(delta_scales);
    assert_eq!(list[..4], [7, 8, 9, 10]);
}
