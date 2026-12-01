// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! The NAL unit header parse names every type a header can hold but 20 (an MVC
//! slice extension, which it refuses as unsupported): a stream walk returns a
//! reserved or unspecified unit whole, as a unit of its type, for the decoder
//! to ignore (7.4.1). It refused types 17, 18 and 22 to 31 as invalid, Dolby
//! Vision's RPU (28) among them.

use std::io::Cursor;

use super::Nalu;
use super::NaluType;

/// The payload of every unit but an end of sequence or of stream, which is a
/// header alone: `rbsp_stop_one_bit` and its alignment.
const PAYLOAD: u8 = 0x80;

#[test]
fn every_type_but_the_mvc_slice_extension_parses_as_a_unit_of_its_own() {
    let types: Vec<u8> = (0..32).filter(|&t| t != 20).collect();
    let stream: Vec<u8> = types.iter().flat_map(|&t| [0, 0, 0, 1, t, PAYLOAD]).collect();
    let mut cursor = Cursor::new(stream.as_slice());
    for &t in &types {
        let nalu = Nalu::next(&mut cursor).unwrap_or_else(|err| panic!("type {t}: {err}"));
        assert_eq!(nalu.header.type_ as u8, t);
        let unit: &[u8] = match nalu.header.type_ {
            NaluType::SeqEnd | NaluType::StreamEnd => &[t],
            _ => &[t, PAYLOAD],
        };
        assert_eq!(nalu.as_ref(), unit, "type {t}");
    }
    assert!(Nalu::next(&mut cursor).is_err(), "no unit past the last");

    assert_eq!(NaluType::try_from(28u8), Ok(NaluType::Unspecified28), "Dolby Vision's RPU");
    assert_eq!(NaluType::try_from(30u8), Ok(NaluType::Unspecified30), "its enhancement layer");
}
