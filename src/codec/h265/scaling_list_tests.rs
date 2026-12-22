// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! The scaling list syntax (H.265 7.3.4): a list predicted from another names
//! it by its distance, `scaling_list_pred_matrix_id_delta` (7-42), which 7.4.5
//! bounds to matrixId, or matrixId / 3 for the 32x32 lists. A larger distance
//! underflowed the index of the list: a panic, or, where it wrapped back into
//! range, a list the stream had not coded.

use super::Parser;
use super::ScalingLists;
use crate::bitstream_utils::BitReader;
use crate::codec::h264::nalu_writer::NaluWriter;

/// The matrixId step of a size: only two 32x32 lists are coded.
fn step(size_id: usize) -> usize {
    if size_id == 3 {
        3
    } else {
        1
    }
}

/// The value of every coefficient of a list that is coded, not predicted.
fn flat(size_id: usize, matrix_id: usize) -> u8 {
    (20 + 10 * size_id + matrix_id) as u8
}

/// Parses `scaling_list_data()` with every list coded as its `flat` value, but
/// the one of `size_id` and `matrix_id` predicted by `delta`.
fn with_predicted(size_id: usize, matrix_id: usize, delta: u32) -> Result<ScalingLists, String> {
    let mut bits = Vec::new();
    let mut w = NaluWriter::new(&mut bits, false);
    for size in 0..4 {
        for matrix in (0..6).step_by(step(size)) {
            if (size, matrix) == (size_id, matrix_id) {
                w.write_u(1, 0u32).unwrap(); // scaling_list_pred_mode_flag
                w.write_ue(delta).unwrap(); // scaling_list_pred_matrix_id_delta
                continue;
            }
            // From 8 to the value at the first coefficient, or, of the sizes
            // that have one, at the DC coefficient; then no change.
            let from_8 = i32::from(flat(size, matrix)) - 8;
            w.write_u(1, 1u32).unwrap(); // scaling_list_pred_mode_flag
            w.write_se(from_8).unwrap(); // scaling_list_dc_coef_minus8 or scaling_list_delta_coef
            let coefs = if size == 0 { 16 } else { 64 };
            for _ in 0..if size > 1 { coefs } else { coefs - 1 } {
                w.write_se(0).unwrap(); // scaling_list_delta_coef
            }
        }
    }
    w.write_u(1, 1u32).unwrap(); // the bit after the lists
    w.flush_padded().unwrap();
    drop(w);

    let mut lists = ScalingLists::default();
    Parser::parse_scaling_list_data(&mut lists, &mut BitReader::new(&bits, false))?;
    Ok(lists)
}

#[test]
fn a_list_is_predicted_from_any_list_of_its_size_before_it() {
    for size_id in 0..4 {
        for matrix_id in (0..6).step_by(step(size_id)) {
            for delta in 1..=matrix_id / step(size_id) {
                let lists = with_predicted(size_id, matrix_id, delta as u32).unwrap();
                let value = flat(size_id, matrix_id - delta * step(size_id));
                let dc_minus8 = i16::from(value) - 8;
                match size_id {
                    0 => assert_eq!(lists.scaling_list_4x4[matrix_id], [value; 16]),
                    1 => assert_eq!(lists.scaling_list_8x8[matrix_id], [value; 64]),
                    2 => {
                        assert_eq!(lists.scaling_list_16x16[matrix_id], [value; 64]);
                        assert_eq!(lists.scaling_list_dc_coef_minus8_16x16[matrix_id], dc_minus8);
                    }
                    _ => {
                        assert_eq!(lists.scaling_list_32x32[matrix_id], [value; 64]);
                        assert_eq!(lists.scaling_list_dc_coef_minus8_32x32[matrix_id], dc_minus8);
                    }
                }
            }
        }
    }
}

#[test]
fn a_delta_past_the_first_list_is_refused() {
    for size_id in 0..4 {
        for matrix_id in (0..6).step_by(step(size_id)) {
            let past_the_first = (matrix_id / step(size_id) + 1) as u32;
            // The largest value of a ue(v), and one whose triple is 1 modulo
            // 2^32: 32x32 list 3 then named list 2, which is not coded.
            for delta in [past_the_first, u32::MAX - 1, 0xaaaa_aaab] {
                assert!(
                    with_predicted(size_id, matrix_id, delta).is_err(),
                    "size {size_id}, matrix {matrix_id}, delta {delta}"
                );
            }
        }
    }
}
