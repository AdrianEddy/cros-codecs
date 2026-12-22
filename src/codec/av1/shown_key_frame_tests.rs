// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! A key frame shown by show_existing_frame refreshes every slot with what was saved of it (7.20,
//! 7.21), its order hint included: the frames after it are predicted by their distance from it.

use super::ParsedObu;
use super::Parser;
use super::ReferenceFrameType;
use crate::codec::av1::test_streams::low_overhead;
use crate::codec::av1::test_streams::Frame;
use crate::codec::av1::test_streams::Sequence;
use crate::codec::av1::test_streams::TestObu;

#[test]
fn a_key_frame_shown_later_keeps_its_order_hint() {
    let sequence = Sequence { order_hint_bits: 7, ..Default::default() };
    let mut parser = Parser::default();
    let mut decode = |obu: TestObu| {
        let data = low_overhead(&[obu]);
        let super::ObuAction::Process(obu) = parser.read_obu(&data).expect("an OBU") else {
            panic!("the stream has no layers");
        };
        let header = match parser.parse_obu(obu).expect("a valid OBU") {
            ParsedObu::Frame(frame) => frame.header,
            ParsedObu::FrameHeader(header) => header,
            _ => return None,
        };
        parser.ref_frame_update(&header).expect("the reference update");
        Some(header)
    };

    decode(sequence.header());
    decode(sequence.frame(&Frame { order_hint: 1, ..Frame::shown_key() }));
    decode(sequence.frame(&Frame { order_hint: 9, refresh_frame_flags: 1, ..Default::default() }));
    let shown = decode(sequence.show_existing_frame(0, 0, 0)).expect("the key frame shown");
    assert_eq!(shown.order_hint, 9);

    let next = decode(sequence.frame(&Frame {
        order_hint: 5,
        ref_frame_idx: [0, 1, 2, 3, 4, 5, 7],
        ..Frame::shown_inter()
    }));
    let next = next.expect("the frame after it");
    assert_eq!(next.order_hints[ReferenceFrameType::Last as usize..], [9; 7]);
    assert_eq!(next.ref_frame_sign_bias[..7], [true; 7], "it comes before the key frame");
}
