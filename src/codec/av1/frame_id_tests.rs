// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! Frame ids (6.8.2): current_frame_id is compared with that of the frame before, which the first
//! frame does not have (7.6.5); display_frame_id is the id of the frame shown; and showing a key
//! frame makes its id the current one (7.21).

use super::FrameHeaderObu;
use super::ParsedObu;
use super::Parser;
use crate::codec::av1::test_streams::low_overhead;
use crate::codec::av1::test_streams::Frame;
use crate::codec::av1::test_streams::Sequence;
use crate::codec::av1::test_streams::TestObu;
use crate::codec::av1::test_streams::INTER_FRAME;
use crate::codec::av1::test_streams::PRIMARY_REF_NONE;

/// Ids of 15 bits, differences of 14.
fn sequence() -> Sequence {
    Sequence { frame_ids: Some((12, 0)), ..Default::default() }
}

fn hidden_key(id: u32, refresh_frame_flags: u32) -> TestObu {
    sequence().frame(&Frame { id, refresh_frame_flags, ..Default::default() })
}

/// A frame predicted from slot 0, which the frame `key_id` is in, that refreshes slot 1.
fn inter(id: u32, key_id: u32, show_frame: bool) -> TestObu {
    sequence().frame(&Frame {
        frame_type: INTER_FRAME,
        show_frame,
        id,
        primary_ref_frame: PRIMARY_REF_NONE,
        refresh_frame_flags: 0b10,
        ref_ids: [key_id; 7],
        ..Default::default()
    })
}

fn show(slot: u32, display_frame_id: u32) -> TestObu {
    sequence().show_existing_frame(slot, display_frame_id, 0)
}

/// Parse `obu`, and move the references on if it is a frame's.
fn decode(parser: &mut Parser, obu: TestObu) -> Result<Option<FrameHeaderObu>, String> {
    let data = low_overhead(&[obu]);
    let super::ObuAction::Process(obu) = parser.read_obu(&data)? else {
        panic!("the stream has no layers");
    };
    let header = match parser.parse_obu(obu)? {
        ParsedObu::Frame(frame) => frame.header,
        ParsedObu::FrameHeader(header) => header,
        _ => return Ok(None),
    };
    parser.ref_frame_update(&header)?;
    Ok(Some(header))
}

fn parser() -> Parser {
    let mut parser = Parser::default();
    decode(&mut parser, sequence().header()).expect("the sequence header");
    parser
}

#[test]
fn a_hidden_key_frame_that_comes_first_may_have_any_id() {
    // 0 is what an id not yet read was taken for, and 20000 is half the ids away from it.
    for id in [0, 1, 20_000, 32_767] {
        let mut parser = parser();
        decode(&mut parser, hidden_key(id, 1)).unwrap_or_else(|e| panic!("id {id}: {e}"));

        // From the second frame on the ids are compared.
        assert!(decode(&mut parser.clone(), inter(id, id, true)).is_err(), "id {id} again");
        let far = (id + (1 << 14)) % (1 << 15);
        assert!(decode(&mut parser.clone(), hidden_key(far, 1)).is_err(), "id {far} after {id}");
        decode(&mut parser, inter((id + 1) % (1 << 15), id, true)).expect("the next id");
    }
}

/// Decoding that starts again at a hidden key frame has no frame before it either.
#[test]
fn the_first_frame_after_an_abandoned_one_may_have_any_id() {
    let mut parser = parser();
    decode(&mut parser, hidden_key(100, 1)).expect("the first frame");
    parser.abandon_frame();
    decode(&mut parser, hidden_key(100, 1)).expect("the first frame again");
    assert!(decode(&mut parser, hidden_key(100, 1)).is_err());
}

#[test]
fn display_frame_id_is_the_id_of_the_frame_shown() {
    let mut parser = parser();
    decode(&mut parser, hidden_key(5, 0xff)).expect("the key frame");
    decode(&mut parser, inter(6, 5, false)).expect("a hidden frame in slot 1");
    for wrong in [0, 5, 7] {
        assert!(decode(&mut parser.clone(), show(1, wrong)).is_err(), "id {wrong}");
    }
    let shown = decode(&mut parser, show(1, 6)).expect("the hidden frame shown").unwrap();
    assert_eq!((shown.display_frame_id, shown.refresh_frame_flags), (6, 0));

    // No key frame, so the current id is still 6, and the ids go on from it.
    assert!(decode(&mut parser.clone(), inter(6, 5, true)).is_err());
    decode(&mut parser, inter(7, 5, true)).expect("the frame after it");
}

#[test]
fn ids_go_on_from_that_of_a_key_frame_shown_again() {
    let mut parser = parser();
    decode(&mut parser, hidden_key(5, 1)).expect("the key frame");
    decode(&mut parser, inter(6, 5, true)).expect("a frame before it is shown");
    decode(&mut parser, inter(7, 5, true)).expect("another");
    let shown = decode(&mut parser, show(0, 5)).expect("the key frame shown").unwrap();
    assert_eq!((shown.current_frame_id, shown.refresh_frame_flags), (5, 0xff));

    assert!(decode(&mut parser.clone(), inter(5, 5, true)).is_err(), "the key frame's id again");
    decode(&mut parser, inter(6, 5, true)).expect("the id after the key frame's");
}
