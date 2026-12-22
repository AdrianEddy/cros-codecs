// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! Values the specification keeps for later use are no error: a decoder ignores
//! obu_reserved_1bit and extension_header_reserved_3bits (6.2.2, 6.2.3), and the colour codes
//! H.273 has not assigned yet (6.4.2) say nothing it knows.

use super::ColorPrimaries;
use super::MatrixCoefficients;
use super::ObuAction;
use super::ParsedObu;
use super::Parser;
use super::TransferCharacteristics;
use crate::codec::av1::test_streams::low_overhead;
use crate::codec::av1::test_streams::Sequence;
use crate::codec::av1::test_streams::TestObu;

#[test]
fn reserved_bits_of_an_obu_header_are_ignored() {
    for obu in [TestObu::padding(3), TestObu::padding(3).in_layer(5, 2)] {
        let read = |obu: TestObu| {
            let data = low_overhead(&[obu]);
            let Ok(ObuAction::Process(obu)) = Parser::default().read_obu(&data) else {
                panic!("an OBU");
            };
            (obu.header.clone(), obu.bytes_used, obu.as_ref().to_vec())
        };
        assert_eq!(read(obu.clone().with_reserved_bits()), read(obu));
    }
}

#[test]
fn a_colour_code_not_assigned_is_unspecified() {
    let color_config = |color_description| {
        let sequence =
            Sequence { color_description: Some(color_description), ..Default::default() };
        let data = low_overhead(&[sequence.header()]);
        let mut parser = Parser::default();
        let Ok(ObuAction::Process(obu)) = parser.read_obu(&data) else {
            panic!("an OBU");
        };
        let Ok(ParsedObu::SequenceHeader(header)) = parser.parse_obu(obu) else {
            panic!("the sequence header with colours {color_description:?}");
        };
        // What follows the colours is read.
        assert!(header.color_config.subsampling_x && header.color_config.subsampling_y);
        let config = &header.color_config;
        (config.color_primaries, config.transfer_characteristics, config.matrix_coefficients)
    };
    use ColorPrimaries::Bt2020;
    use MatrixCoefficients::Bt2020Ncl;
    use TransferCharacteristics::Smpte2084;
    assert_eq!(color_config([9, 16, 9]), (Bt2020, Smpte2084, Bt2020Ncl));
    for reserved in [61, 255] {
        let unspecified = ColorPrimaries::Unspecified;
        assert_eq!(color_config([reserved, 16, 9]), (unspecified, Smpte2084, Bt2020Ncl));
        let unspecified = TransferCharacteristics::Unspecified;
        assert_eq!(color_config([9, reserved, 9]), (Bt2020, unspecified, Bt2020Ncl));
        let unspecified = MatrixCoefficients::Unspecified;
        assert_eq!(color_config([9, 16, reserved]), (Bt2020, Smpte2084, unspecified));
    }
}
