// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! segmentation_params() codes a feature as a magnitude, feature_value, and a sign where the
//! feature has one (6.2.11). The magnitude was read as a two's complement number: its top half came
//! out negative, and the skip feature's, which has no bits, panicked with overflow checks.

use super::Parser;
use super::SegmentationParams;
use crate::bitstream_utils::BitReader;
use crate::bitstream_utils::BitWriter;

/// The feature data of segment 0, and which of its features are on, from its coded features.
fn segment_0(features: &[(usize, u32)]) -> ([i16; 4], [bool; 4]) {
    let mut data = Vec::new();
    let mut w = BitWriter::new(&mut data);
    let head = [
        (1, 1), // segmentation_enabled
        (1, 0), // segmentation_update_map
        (1, 1), // segmentation_update_data
        (1, 1), // segmentation_abs_or_delta_update
    ];
    // The other segments have no feature.
    for &(bits, value) in head.iter().chain(features).chain(&[(28, 0)]) {
        w.write_f(bits, value).unwrap();
    }
    w.flush().unwrap();
    drop(w);

    let mut seg = SegmentationParams::default();
    Parser::parse_segmentation_params(&mut BitReader::new(&data, false), &mut seg)
        .expect("the segmentation params");
    assert_eq!(seg.feature_enabled[1..], [[false; 4]; 7]);
    (seg.feature_data[0], seg.feature_enabled[0])
}

#[test]
fn a_feature_is_its_magnitude_and_sign() {
    // Every feature: the quantizer, the loop filter level, the reference frame and skip.
    let on = [true; 4];
    let features = |q, q_sign, lf, lf_sign, frame| {
        [(1, 1), (8, q), (1, q_sign), (1, 1), (6, lf), (1, lf_sign), (1, 1), (2, frame), (1, 1)]
    };
    assert_eq!(segment_0(&features(200, 0, 40, 1, 3)), ([200, -40, 3, 0], on));
    assert_eq!(segment_0(&features(255, 1, 63, 0, 2)), ([-255, 63, 2, 0], on));
    assert_eq!(segment_0(&features(100, 0, 31, 1, 1)), ([100, -31, 1, 0], on));

    // Skip alone.
    assert_eq!(segment_0(&[(1, 0), (1, 0), (1, 0), (1, 1)]), ([0; 4], [false, false, false, true]));
}
