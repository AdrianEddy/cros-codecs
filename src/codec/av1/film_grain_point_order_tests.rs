// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! The values of the film grain scaling points increase from each point to the next, luma's as Cb's
//! and Cr's (film_grain_params() semantics): luma points that don't are refused, where they went on
//! to drivers.

use super::FilmGrainParams;
use super::FrameHeaderObu;
use super::Parser;
use crate::bitstream_utils::BitWriter;
use crate::codec::av1::reader::Reader;

/// What the parser reads from film_grain_params() of a 4:4:4 key frame whose scaling points have
/// the values `y`, `cb` and `cr`, each scaled to 100, all that follows them 0.
fn parse(y: &[u8], cb: &[u8], cr: &[u8]) -> Result<FilmGrainParams, String> {
    let mut data = Vec::new();
    let mut w = BitWriter::new(&mut data);
    w.write_f(1, 1u32).unwrap(); // apply_grain
    w.write_f(16, 0x1234u32).unwrap(); // grain_seed
    for (component, values) in [y, cb, cr].into_iter().enumerate() {
        w.write_f(4, values.len() as u32).unwrap(); // num_{y,cb,cr}_points
        for &value in values {
            w.write_f(8, value).unwrap(); // point_{y,cb,cr}_value
            w.write_f(8, 100u32).unwrap(); // point_{y,cb,cr}_scaling
        }
        if component == 0 {
            w.write_f(1, 0u32).unwrap(); // chroma_scaling_from_luma
        }
    }
    for _ in 0..16 {
        w.write_f(8, 0u32).unwrap();
    }
    w.flush().unwrap();
    drop(w);

    let mut fh = FrameHeaderObu { show_frame: true, ..Default::default() };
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

/// Points of increasing values are read, from 0 to 255 and by steps of 1.
#[test]
fn increasing_scaling_points_are_read() {
    for values in [&[][..], &[0], &[255], &[0, 1, 2], &[0, 128, 255]] {
        let fg = parse(values, values, values).expect("increasing values");
        let count = values.len();
        assert_eq!(usize::from(fg.num_y_points), count);
        assert_eq!(&fg.point_y_value[..count], values);
        assert_eq!(&fg.point_y_scaling[..count], &vec![100; count]);
        assert_eq!(&fg.point_cb_value[..count], values);
        assert_eq!(&fg.point_cr_value[..count], values);
    }
}

/// A point whose value is that of the point before it, or less, is refused in every component.
#[test]
fn scaling_points_that_do_not_increase_are_refused() {
    for (values, at) in [(&[9, 1][..], 1), (&[5, 5], 1), (&[0, 0], 1), (&[1, 9, 8, 10], 2)] {
        let refused = |name: &str| Err(format!("Invalid point_{name}_value[{at}] {}", values[at]));
        let read = |parsed: Result<FilmGrainParams, String>| parsed.map(|_| ());
        assert_eq!(read(parse(values, &[], &[])), refused("y"), "{values:?}");
        assert_eq!(read(parse(&[], values, &[])), refused("cb"), "{values:?}");
        assert_eq!(read(parse(&[], &[], values)), refused("cr"), "{values:?}");
    }
}
