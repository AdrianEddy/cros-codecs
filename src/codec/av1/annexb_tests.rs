// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! The length-delimited format (Annex B): each temporal unit and each frame unit has a size of its
//! own, counted from its start.

use super::ObuAction;
use super::ObuType;
use super::Parser;
use crate::codec::av1::test_streams::length_delimited;
use crate::codec::av1::test_streams::Frame;
use crate::codec::av1::test_streams::Sequence;
use crate::codec::av1::test_streams::TestObu;

/// Read `data` to its end, and count its OBUs by type.
fn read(parser: &mut Parser, data: &[u8]) -> Result<Vec<ObuType>, String> {
    let (mut at, mut types) = (0, vec![]);
    while at < data.len() {
        match parser.read_obu(&data[at..])? {
            ObuAction::Process(obu) => {
                at += obu.bytes_used;
                types.push(obu.header.obu_type);
            }
            ObuAction::Drop(len) => at += len as usize,
        }
    }
    Ok(types)
}

/// Temporal units of one, two and three frame units, of different sizes.
fn units() -> [(Vec<u8>, Vec<ObuType>); 3] {
    let sequence = Sequence::default();
    let td = TestObu::temporal_delimiter;
    let key = || sequence.frame(&Frame::shown_key());
    let inter = || sequence.frame(&Frame::shown_inter());
    [
        (
            length_delimited(&[&[td(), sequence.header(), key()]]),
            vec![ObuType::TemporalDelimiter, ObuType::SequenceHeader, ObuType::Frame],
        ),
        (
            length_delimited(&[&[td(), inter()], &[inter(), TestObu::padding(200)]]),
            vec![ObuType::TemporalDelimiter, ObuType::Frame, ObuType::Frame, ObuType::Padding],
        ),
        (
            length_delimited(&[&[td(), inter()], &[inter()], &[TestObu::padding(1)]]),
            vec![ObuType::TemporalDelimiter, ObuType::Frame, ObuType::Frame, ObuType::Padding],
        ),
    ]
}

#[test]
fn temporal_units_are_read_one_after_another() {
    // Handed over one at a time, and all at once.
    let mut parser = Parser::default();
    for (unit, types) in units() {
        assert_eq!(read(&mut parser, &unit), Ok(types));
    }

    let (data, types): (Vec<_>, Vec<_>) = units().into_iter().unzip();
    assert_eq!(read(&mut Parser::default(), &data.concat()), Ok(types.concat()));
}

/// frame_unit( 0 ) holds no OBU, and its size takes a byte of the temporal unit.
#[test]
fn an_empty_frame_unit_is_counted() {
    let sequence = Sequence::default();
    let first =
        [TestObu::temporal_delimiter(), sequence.header(), sequence.frame(&Frame::shown_key())];
    let unit = length_delimited(&[&first, &[], &[TestObu::padding(1)]]);
    let mut parser = Parser::default();
    for _ in 0..2 {
        let types = read(&mut parser, &unit).expect("a temporal unit");
        assert_eq!(types.last(), Some(&ObuType::Padding));
        assert_eq!(types.len(), 4);
    }
}

/// What comes after a unit the client gave up is a unit from its start.
#[test]
fn a_unit_after_an_abandoned_one_is_read_from_its_start() {
    let mut parser = Parser::default();
    let [(first, first_types), (second, second_types), _] = units();
    let Ok(ObuAction::Process(_)) = parser.read_obu(&first) else {
        panic!("the temporal delimiter is read");
    };
    parser.abandon_frame();
    assert_eq!(read(&mut parser, &first), Ok(first_types));
    assert_eq!(read(&mut parser, &second), Ok(second_types));
}
