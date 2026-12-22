// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! Sequences with timing_info() and a decoder model, whose ticks take 32 bits and whose times take
//! up to 32: the sequence header, the presentation times (temporal_point_info(), read where
//! equal_picture_interval is 0) and the buffer removal times are read, and the header goes on after
//! them.

use super::FrameHeaderObu;
use super::ObuAction;
use super::ParsedObu;
use super::Parser;
use crate::codec::av1::test_streams::low_overhead;
use crate::codec::av1::test_streams::Frame;
use crate::codec::av1::test_streams::Sequence;
use crate::codec::av1::test_streams::TestObu;
use crate::codec::av1::test_streams::INTER_FRAME;

fn decode(parser: &mut Parser, obu: TestObu) -> Option<FrameHeaderObu> {
    let data = low_overhead(&[obu]);
    let Ok(ObuAction::Process(obu)) = parser.read_obu(&data) else {
        panic!("an OBU of the operating point");
    };
    let header = match parser.parse_obu(obu).expect("a valid OBU") {
        ParsedObu::Frame(frame) => frame.header,
        ParsedObu::FrameHeader(header) => header,
        _ => return None,
    };
    parser.ref_frame_update(&header).expect("the reference update");
    Some(header)
}

#[test]
fn a_sequence_header_with_a_decoder_model_is_read() {
    for equal_picture_interval in [false, true] {
        let mut parser = Parser::default();
        let sequence = Sequence { timing: Some(equal_picture_interval), ..Default::default() };
        decode(&mut parser, sequence.header());
        let header = parser.sequence_header.as_ref().expect("the sequence header");
        assert_eq!(header.timing_info.num_units_in_display_tick, 0x8000_0001);
        assert_eq!(header.timing_info.time_scale, 0xffff_fffe);
        assert_eq!(header.timing_info.equal_picture_interval, equal_picture_interval);
        assert_eq!(header.decoder_model_info.num_units_in_decoding_tick, 0x9abc_def0);
        assert_eq!(header.operating_points[0].decoder_buffer_delay, 0xdead_beef);
        assert_eq!(header.operating_points[0].encoder_buffer_delay, 0xfeed_f00d);
        assert_eq!((header.max_frame_width_minus_1, header.max_frame_height_minus_1), (63, 63));
    }
}

#[test]
fn presentation_times_are_read_where_the_interval_is_not_equal() {
    for equal_picture_interval in [false, true] {
        let sequence = Sequence { timing: Some(equal_picture_interval), ..Default::default() };
        let time = |time| if equal_picture_interval { 0 } else { time };
        let mut parser = Parser::default();
        decode(&mut parser, sequence.header());

        let key = Frame { frame_presentation_time: 0xc000_0003, ..Frame::shown_key() };
        let key = decode(&mut parser, sequence.frame(&key)).expect("the key frame");
        assert_eq!(key.frame_presentation_time, time(0xc000_0003));
        assert_eq!((key.frame_width, key.quantization_params.base_q_idx), (64, 100));

        // A hidden frame has none; showing it does.
        let hidden = Frame { show_frame: false, ..Frame::shown_inter() };
        let hidden = Frame { refresh_frame_flags: 0b100, ..hidden };
        let hidden = decode(&mut parser, sequence.frame(&hidden)).expect("the hidden frame");
        assert_eq!((hidden.frame_presentation_time, hidden.refresh_frame_flags), (0, 0b100));
        let shown = sequence.show_existing_frame(2, 0, 0x8000_0009);
        let shown = decode(&mut parser, shown).expect("the hidden frame shown");
        assert_eq!(shown.frame_presentation_time, time(0x8000_0009));
        assert_eq!(shown.frame_to_show_map_idx, 2);
    }
}

#[test]
fn buffer_removal_times_are_those_of_the_operating_points_a_frame_is_in() {
    // Temporal layers 0 and 1; layer 0; layer 1.
    let operating_points = vec![0x103, 0x101, 0x102];
    let sequence = Sequence { timing: Some(true), operating_points, ..Default::default() };
    let mut parser = Parser::default();
    decode(&mut parser, sequence.header());

    let key = Frame { buffer_removal_times: vec![0xf000_0001, 2], ..Frame::shown_key() };
    let key = decode(&mut parser, sequence.frame(&key).in_layer(0, 0)).expect("the key frame");
    assert!(key.buffer_removal_time_present_flag);
    assert_eq!(key.buffer_removal_time[..3], [0xf000_0001, 2, 0]);
    assert_eq!(key.refresh_frame_flags, 0xff);

    let inter = Frame {
        frame_type: INTER_FRAME,
        refresh_frame_flags: 0b1000,
        buffer_removal_times: vec![3, 0xf000_0004],
        ..Frame::shown_inter()
    };
    let inter =
        decode(&mut parser, sequence.frame(&inter).in_layer(1, 0)).expect("a layer 1 frame");
    assert_eq!(inter.buffer_removal_time[..3], [3, 0, 0xf000_0004]);
    assert_eq!(inter.refresh_frame_flags, 0b1000);
}
