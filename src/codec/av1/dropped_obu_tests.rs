// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! An OBU outside the operating point is dropped whole (drop_obu(), 6.2.1: the position moves on by
//! obu_size): the OBU after it is read next, not its payload.

use super::ObuAction;
use super::ObuType;
use super::Parser;
use crate::codec::av1::test_streams::length_delimited;
use crate::codec::av1::test_streams::low_overhead;
use crate::codec::av1::test_streams::Frame;
use crate::codec::av1::test_streams::Sequence;
use crate::codec::av1::test_streams::TestObu;

/// The OBUs of `unit`: the type of each that is in the operating point, `None` for a dropped one.
fn read(unit: &[u8]) -> Vec<Option<ObuType>> {
    let mut parser = Parser::default();
    let (mut at, mut read) = (0, vec![]);
    while at < unit.len() {
        match parser.read_obu(&unit[at..]).expect("an OBU") {
            ObuAction::Process(obu) => {
                at += obu.bytes_used;
                read.push(Some(obu.header.obu_type));
                parser.parse_obu(obu).expect("a valid OBU");
            }
            ObuAction::Drop(len) => {
                at += len as usize;
                read.push(None);
            }
        }
    }
    assert_eq!(at, unit.len());
    read
}

#[test]
fn a_dropped_obu_is_passed_over_whole() {
    // Operating point 0 has temporal layer 0 of spatial layer 0.
    let sequence = Sequence { operating_points: vec![0x101], ..Default::default() };
    let key_frame = sequence.frame(&Frame::shown_key());
    let obus = [
        TestObu::temporal_delimiter(),
        sequence.header(),
        key_frame.clone().in_layer(0, 0),
        key_frame.clone().in_layer(1, 0),
        // Its size takes two bytes.
        TestObu::padding(300).in_layer(0, 1),
        TestObu::padding(1),
    ];
    let expected = [
        Some(ObuType::TemporalDelimiter),
        Some(ObuType::SequenceHeader),
        Some(ObuType::Frame),
        None,
        None,
        Some(ObuType::Padding),
    ];
    assert_eq!(read(&low_overhead(&obus)), expected);
    assert_eq!(read(&length_delimited(&[&obus[..3], &obus[3..]])), expected);
}
