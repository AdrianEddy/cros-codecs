// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! The NAL unit header parse names every type a header can hold: a stream walk
//! returns a reserved or unspecified unit whole, as a unit of its type, for the
//! decoder to ignore (7.4.2.2). It refused UNSPEC48 to UNSPEC63 as invalid,
//! Dolby Vision's RPU (UNSPEC62) among them.

use std::io::Cursor;

use super::Nalu;
use super::NaluType;

/// The payload of every unit but an end of sequence or of bitstream, which is
/// a header alone: `rbsp_stop_one_bit` and its alignment.
const PAYLOAD: u8 = 0x80;

/// The two header bytes of a unit of type `t`, `nuh_layer_id` 0 and
/// `nuh_temporal_id_plus1` 1.
fn header(t: u8) -> [u8; 2] {
    [t << 1, 1]
}

#[test]
fn every_type_parses_as_a_unit_of_its_own() {
    let stream: Vec<u8> = (0..64)
        .flat_map(|t| {
            let [h0, h1] = header(t);
            [0, 0, 0, 1, h0, h1, PAYLOAD]
        })
        .collect();
    let mut cursor = Cursor::new(stream.as_slice());
    for t in 0..64 {
        let nalu = Nalu::next(&mut cursor).unwrap_or_else(|err| panic!("type {t}: {err}"));
        assert_eq!(nalu.header.type_ as u8, t);
        assert_eq!(nalu.header.nuh_layer_id, 0, "type {t}");
        assert_eq!(nalu.header.nuh_temporal_id_plus1, 1, "type {t}");
        let [h0, h1] = header(t);
        let unit: &[u8] = match nalu.header.type_ {
            NaluType::EosNut | NaluType::EobNut => &[h0, h1],
            _ => &[h0, h1, PAYLOAD],
        };
        assert_eq!(nalu.as_ref(), unit, "type {t}");
    }
    assert!(Nalu::next(&mut cursor).is_err(), "no unit past the last");

    assert_eq!(NaluType::try_from(62u32), Ok(NaluType::Unspec62), "Dolby Vision's RPU");
    assert_eq!(NaluType::try_from(63u32), Ok(NaluType::Unspec63), "its enhancement layer");
}
