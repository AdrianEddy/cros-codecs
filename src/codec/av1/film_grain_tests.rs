// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! Film grain parameters state at most 14 luma and 10 Cb and Cr scaling points
//! (film_grain_params() semantics), though each count is coded in 4 bits: more
//! are refused, where they went on to drivers beside arrays of 14 and 10.

use super::FilmGrainParams;
use super::FrameHeaderObu;
use super::Parser;
use crate::bitstream_utils::BitWriter;
use crate::codec::av1::reader::Reader;

/// film_grain_params() of a 4:4:4 key frame with `y`, `cb` and `cr` scaling
/// points, all of it present, whatever the counts: point `i` of each is at `i`,
/// scaled to `100 + i`.
fn film_grain(y: u32, cb: u32, cr: u32) -> Vec<u8> {
    let points = |count: u32| (0..count).flat_map(|i| [(8, i), (8, 100 + i)]);
    let mut fields = vec![
        (1, 1),       // apply_grain
        (16, 0x1234), // grain_seed
        (4, y),       // num_y_points
    ];
    fields.extend(points(y));
    fields.push((1, 0)); // chroma_scaling_from_luma
    fields.push((4, cb)); // num_cb_points
    fields.extend(points(cb));
    fields.push((4, cr)); // num_cr_points
    fields.extend(points(cr));
    fields.push((2, 3)); // grain_scaling_minus_8
    fields.push((2, 0)); // ar_coeff_lag
    fields.push((8, 0x81)); // ar_coeffs_cb_plus_128[0]
    fields.push((8, 0x82)); // ar_coeffs_cr_plus_128[0]
    fields.push((2, 1)); // ar_coeff_shift_minus_6
    fields.push((2, 2)); // grain_scale_shift
    fields.extend([(8, 11), (8, 12), (9, 13)]); // cb_mult, cb_luma_mult, cb_offset
    fields.extend([(8, 21), (8, 22), (9, 23)]); // cr_mult, cr_luma_mult, cr_offset
    fields.push((1, 1)); // overlap_flag
    fields.push((1, 0)); // clip_to_restricted_range

    let mut out = Vec::new();
    let mut w = BitWriter::new(&mut out);
    for (bits, value) in fields {
        w.write_f(bits, value).unwrap();
    }
    w.flush().unwrap();
    drop(w);
    out
}

/// What the parser reads from [`film_grain`] of these counts.
fn parse(y: u32, cb: u32, cr: u32) -> Result<FilmGrainParams, String> {
    let mut fh = FrameHeaderObu { show_frame: true, ..Default::default() };
    let data = film_grain(y, cb, cr);
    Parser::default().parse_film_grain_parameters(
        &mut Reader::new(&data),
        &mut fh,
        true,
        false,
        false,
        false,
    )?;
    Ok(fh.film_grain_params)
}

/// The most points a frame may state are all read, and so is what follows them.
#[test]
fn as_many_scaling_points_as_allowed_are_read() {
    let fg = parse(14, 10, 10).expect("14, 10 and 10 points");
    assert_eq!((fg.num_y_points, fg.num_cb_points, fg.num_cr_points), (14, 10, 10));
    assert_eq!((fg.point_y_value[13], fg.point_y_scaling[13]), (13, 113));
    assert_eq!((fg.point_cb_value[9], fg.point_cb_scaling[9]), (9, 109));
    assert_eq!((fg.point_cr_value[9], fg.point_cr_scaling[9]), (9, 109));
    assert_eq!((fg.cr_mult, fg.cr_luma_mult, fg.cr_offset), (21, 22, 23));
    assert!(fg.overlap_flag && !fg.clip_to_restricted_range);
}

/// Each count past its limit is refused, up to the 15 its 4 bits can state.
#[test]
fn more_scaling_points_than_allowed_are_refused() {
    assert_eq!(parse(15, 10, 10), Err("Invalid num_y_points 15".into()));
    for count in 11..=15 {
        assert_eq!(parse(14, count, 10), Err(format!("Invalid num_cb_points {count}")));
        assert_eq!(parse(14, 10, count), Err(format!("Invalid num_cr_points {count}")));
    }
}
