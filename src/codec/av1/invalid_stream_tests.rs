// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! Streams that break the specification's rules are refused with an error, where each of these
//! made the parser panic: an OBU longer than the data, an operating point without a spatial layer,
//! a frame OBU before the frame under way has all its tiles, a frame size taken from a reference
//! slot that never held a frame, a frame id from before a sequence with shorter ids, and a tile
//! group after a refused frame header.

use std::borrow::Cow;

use super::AnnexBState;
use super::Obu;
use super::ObuAction;
use super::ObuHeader;
use super::ObuType;
use super::ParsedObu;
use super::Parser;
use super::StreamFormat;
use crate::bitstream_utils::BitWriter;

/// `fields`, each `(bits, value)`, MSB first, the last byte completed with zero bits.
fn bits(fields: &[(usize, u32)]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut w = BitWriter::new(&mut out);
    for &(bits, value) in fields {
        w.write_f(bits, value).unwrap();
    }
    w.flush().unwrap();
    drop(w);
    out
}

fn obu(obu_type: ObuType, data: Vec<u8>) -> Obu<'static> {
    Obu {
        header: ObuHeader { obu_type, ..Default::default() },
        bytes_used: data.len(),
        data: Cow::Owned(data),
    }
}

/// The sequence header of 64 x 64 frames with one operating point, that of the layers
/// `operating_point_idc` names, and, where given, frame ids: `(delta_frame_id_length_minus_2,
/// additional_frame_id_length_minus_1)`.
fn sequence_header(operating_point_idc: u32, frame_ids: Option<(u32, u32)>) -> Obu<'static> {
    let mut fields = vec![
        (3, 0), // seq_profile
        (1, 0), // still_picture
        (1, 0), // reduced_still_picture_header
        (1, 0), // timing_info_present_flag
        (1, 0), // initial_display_delay_present_flag
        (5, 0), // operating_points_cnt_minus_1
        (12, operating_point_idc),
        (5, 0),   // seq_level_idx
        (4, 15),  // frame_width_bits_minus_1
        (4, 15),  // frame_height_bits_minus_1
        (16, 63), // max_frame_width_minus_1
        (16, 63), // max_frame_height_minus_1
        (1, frame_ids.is_some().into()),
    ];
    if let Some((delta, additional)) = frame_ids {
        fields.extend([(4, delta), (3, additional)]);
    }
    fields.extend([
        (3, 0), // use_128x128_superblock, enable_filter_intra, enable_intra_edge_filter
        (4, 0), // enable_{interintra_compound,masked_compound,warped_motion,dual_filter}
        (1, 0), // enable_order_hint
        (1, 0), // seq_choose_screen_content_tools
        (1, 0), // seq_force_screen_content_tools
        (3, 0), // enable_superres, enable_cdef, enable_restoration
        (1, 0), // high_bitdepth
        (1, 0), // mono_chrome
        (1, 0), // color_description_present_flag
        (1, 0), // color_range
        (2, 0), // chroma_sample_position
        (1, 0), // separate_uv_delta_q
        (1, 0), // film_grain_params_present
        (1, 1), // trailing_one_bit
    ]);
    obu(ObuType::SequenceHeader, bits(&fields))
}

/// From quantization_params() to the end of the header of a frame that uses no tool.
const QUANTIZATION_TO_TX_MODE: [(usize, u32); 9] = [
    (8, 100), // base_q_idx
    (3, 0),   // no delta: DeltaQYDc, DeltaQUDc, DeltaQUAc
    (1, 0),   // using_qmatrix
    (1, 0),   // segmentation_enabled
    (1, 0),   // delta_q_present
    (12, 0),  // loop_filter_level
    (3, 0),   // loop_filter_sharpness
    (1, 0),   // loop_filter_delta_enabled
    (1, 0),   // tx_mode_select
];

/// The header of a shown key frame of one tile, with `frame_id`: `(bits, current_frame_id)`.
fn key_frame_header(frame_id: Option<(usize, u32)>) -> Vec<(usize, u32)> {
    let mut fields = vec![
        (1, 0), // show_existing_frame
        (2, 0), // frame_type: KEY_FRAME
        (1, 1), // show_frame
        (1, 1), // disable_cdf_update
    ];
    fields.extend(frame_id);
    fields.extend([
        (1, 0), // frame_size_override_flag
        (1, 0), // render_and_frame_size_different
        (1, 1), // uniform_tile_spacing_flag
    ]);
    fields.extend(QUANTIZATION_TO_TX_MODE);
    fields.push((1, 0)); // reduced_tx_set
    fields
}

/// The header of an inter frame whose size is that of the frame in reference slot 0.
fn inter_frame_header_sized_by_slot_0() -> Vec<(usize, u32)> {
    let mut fields = vec![
        (1, 0),  // show_existing_frame
        (2, 1),  // frame_type: INTER_FRAME
        (1, 1),  // show_frame
        (1, 0),  // error_resilient_mode
        (1, 1),  // disable_cdf_update
        (1, 1),  // frame_size_override_flag
        (3, 7),  // primary_ref_frame: PRIMARY_REF_NONE
        (8, 0),  // refresh_frame_flags
        (21, 0), // ref_frame_idx: slot 0, seven times
        (1, 1),  // found_ref
        (1, 0),  // allow_high_precision_mv
        (1, 1),  // is_filter_switchable
        (1, 0),  // is_motion_mode_switchable
        (1, 0),  // uniform_tile_spacing_flag: the sizes of one tile take no bits
    ];
    fields.extend(QUANTIZATION_TO_TX_MODE);
    fields.extend([
        (1, 0), // reference_select
        (1, 0), // reduced_tx_set
        (7, 0), // is_global
    ]);
    fields
}

fn frame_header(mut fields: Vec<(usize, u32)>) -> Obu<'static> {
    fields.push((1, 1)); // trailing_one_bit
    obu(ObuType::FrameHeader, bits(&fields))
}

/// A frame OBU of `fields` and one tile of `tile` bytes.
fn frame(fields: Vec<(usize, u32)>, tile: usize) -> Obu<'static> {
    let mut data = bits(&fields);
    data.resize(data.len() + tile, 0xa5);
    obu(ObuType::Frame, data)
}

fn parser_with(sequence: Obu) -> Parser {
    let mut parser = Parser::default();
    parser.parse_obu(sequence).expect("the sequence header");
    parser
}

/// Parse the key frame `key_frame` and refresh every reference slot with it.
fn decode_key_frame(parser: &mut Parser, key_frame: Obu) {
    let Ok(ParsedObu::Frame(frame)) = parser.parse_obu(key_frame) else {
        panic!("the key frame parses");
    };
    assert_eq!((frame.header.frame_width, frame.header.frame_height), (64, 64));
    parser.ref_frame_update(&frame.header).expect("the reference update");
}

/// A temporal unit cut anywhere before its last OBU's end is refused at the OBU it cuts, and whole
/// it is read to its end.
#[test]
fn an_obu_longer_than_the_data_is_refused() {
    // A temporal delimiter and a padding OBU of 300 bytes, whose size takes two bytes.
    let mut unit = vec![0x12, 0x00, 0x7a, 0xac, 0x02];
    unit.resize(5 + 300, 0x80);

    let read = |data: &[u8]| -> Result<usize, String> {
        let mut parser = Parser::default();
        let mut at = 0;
        while at < data.len() {
            match parser.read_obu(&data[at..])? {
                ObuAction::Process(obu) => at += obu.bytes_used,
                ObuAction::Drop(_) => unreachable!("the stream has no layers"),
            }
        }
        Ok(at)
    };
    assert_eq!(read(&unit), Ok(305));
    for len in 3..unit.len() {
        assert!(read(&unit[..len]).is_err(), "the unit cut to {len} bytes");
    }

    // The largest size leb128() codes.
    assert!(read(&[0x12, 0x00, 0x7a, 0xff, 0xff, 0xff, 0xff, 0x0f, 0x80]).is_err());
}

/// The same for the length-delimited format, whose OBUs may leave their size out.
#[test]
fn a_length_delimited_obu_longer_than_the_data_is_refused() {
    let read = |obu_length: u8, obu: &[u8]| {
        let mut parser = Parser {
            stream_format: StreamFormat::AnnexB(AnnexBState::default()),
            should_probe_for_annexb: false,
            ..Default::default()
        };
        // temporal_unit_size, frame_unit_size, obu_length
        let unit = [&[102, 101, obu_length], obu].concat();
        parser.read_obu(&unit).map(|action| match action {
            ObuAction::Process(obu) => obu.data.len(),
            ObuAction::Drop(_) => unreachable!("the stream has no layers"),
        })
    };
    // Padding without obu_size, then with it.
    assert_eq!(read(4, &[0x78, 1, 2, 0x80]), Ok(3));
    assert!(read(5, &[0x78, 1, 2, 0x80]).is_err());
    assert!(read(100, &[0x78, 1, 2, 0x80]).is_err());
    assert_eq!(read(4, &[0x7a, 2, 1, 0x80]), Ok(2));
    assert!(read(4, &[0x7a, 3, 1, 0x80]).is_err());
}

/// Bits 8 to 11 of operating_point_idc name spatial layers: with temporal layers alone it selects
/// no frame. A refused sequence header leaves the one before it in force.
#[test]
fn an_operating_point_without_a_spatial_layer_is_refused() {
    // One spatial and two temporal layers; then three spatial ones.
    let mut parser = parser_with(sequence_header(0x103, None));
    assert_eq!(parser.highest_operating_point(), Some(0));
    parser.parse_obu(sequence_header(0x701, None)).expect("three spatial layers");
    assert_eq!(parser.highest_operating_point(), Some(2));

    let before = parser.sequence_header.clone();
    for idc in [0x001, 0x020, 0x0ff] {
        assert!(parser.parse_obu(sequence_header(idc, None)).is_err(), "idc {idc:#05x}");
        assert_eq!(parser.sequence_header, before);
        assert_eq!(parser.highest_operating_point(), Some(2));
    }

    parser.parse_obu(sequence_header(0, None)).expect("no layers");
    assert_eq!(parser.highest_operating_point(), None);
}

/// A frame OBU is a frame of its own, not a copy of the header before it (6.8.1), which it took the
/// length of that header from.
#[test]
fn a_frame_obu_before_the_frame_under_way_is_complete_is_refused() {
    let mut parser = parser_with(sequence_header(0, None));
    parser.parse_obu(frame_header(key_frame_header(None))).expect("a frame header");
    // Shorter than that header, and longer.
    for data in [vec![], vec![0x10], vec![0x10; 100]] {
        assert!(parser.parse_obu(obu(ObuType::Frame, data)).is_err());
    }

    // The frame under way goes on: its tile group is the one that completes it.
    let tile_group = parser.parse_obu(obu(ObuType::TileGroup, vec![0xa5; 8]));
    assert!(
        matches!(tile_group, Ok(ParsedObu::TileGroup(tile_group)) if tile_group.tiles.len() == 1)
    );
    parser.parse_obu(frame(key_frame_header(None), 8)).expect("the frame after it");
}

#[test]
fn a_frame_size_of_an_empty_reference_slot_is_refused() {
    let mut parser = parser_with(sequence_header(0, None));
    assert!(parser.parse_obu(frame(inter_frame_header_sized_by_slot_0(), 8)).is_err());

    decode_key_frame(&mut parser, frame(key_frame_header(None), 8));
    let Ok(ParsedObu::Frame(inter)) =
        parser.parse_obu(frame(inter_frame_header_sized_by_slot_0(), 8))
    else {
        panic!("slot 0 holds a frame");
    };
    assert_eq!((inter.header.frame_width, inter.header.frame_height), (64, 64));
}

/// The frame id before a sequence header is not one of the ids after it, if those are shorter: a
/// frame that is no random access point is refused for it, and a shown key frame is not.
#[test]
fn a_frame_id_of_longer_ids_before_is_refused() {
    let mut parser = parser_with(sequence_header(0, Some((12, 1))));
    decode_key_frame(&mut parser, frame(key_frame_header(Some((16, 60_000))), 8));

    parser.parse_obu(sequence_header(0, Some((0, 0)))).expect("ids of 3 bits");
    let mut intra_only = key_frame_header(Some((3, 1)));
    intra_only[1] = (2, 2); // frame_type: INTRA_ONLY_FRAME
    intra_only.insert(3, (1, 1)); // error_resilient_mode
    let before = parser.clone();
    let refused = parser.parse_obu(frame(intra_only, 8)).err().expect("the frame is refused");
    assert!(refused.contains("prev_frame_id = 60000, current_frame_id = 1"), "{refused}");

    parser = before;
    decode_key_frame(&mut parser, frame(key_frame_header(Some((3, 1))), 8));
}

/// A refused frame header is no frame's: the tile group after it has none.
#[test]
fn a_tile_group_after_a_refused_frame_header_is_refused() {
    let mut parser = parser_with(sequence_header(0, None));
    let whole = bits(&key_frame_header(None));
    let cut = obu(ObuType::FrameHeader, whole[..2].to_vec());
    assert!(parser.parse_obu(cut).is_err());
    assert!(parser.parse_obu(obu(ObuType::TileGroup, vec![0xa5; 8])).is_err());

    // Nor is the next header a copy of it.
    let next = parser.parse_obu(frame_header(key_frame_header(None)));
    assert!(matches!(next, Ok(ParsedObu::FrameHeader(header)) if header.frame_width == 64));
}
