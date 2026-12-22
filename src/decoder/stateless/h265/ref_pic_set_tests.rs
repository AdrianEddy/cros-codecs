// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! The reference picture set (8.3.2) of slices only a malformed stream has, through the decoder:
//! each is decoded or refused, where it panicked, and the IDR picture after a refused one decodes.
//! The most references a slice header can state fit the set; more than 8 for the current picture
//! (A.4.1 e)) are refused, as is a long-term reference whose picture order count (equation 8-5) is
//! no 32-bit value.
//!
//! The slices are headers alone, behind the IDR picture `test-25fps.h265` starts with (320 × 240),
//! under its parameter sets with room in the SPS for these references; the host-only backend
//! decodes nothing.

use std::io::Cursor;
use std::rc::Rc;

use crate::codec::h265::parser::Nalu;
use crate::codec::h265::parser::NaluType;
use crate::codec::h265::parser::Parser;
use crate::codec::h265::parser::Pps;
use crate::codec::h265::parser::ShortTermRefPicSet;
use crate::codec::h265::parser::SliceHeader;
use crate::codec::h265::parser::SliceType;
use crate::codec::h265::parser::Sps;
use crate::codec::h265::synthesizer::Synthesizer;
use crate::decoder::stateless::h265::forget_stream_tests::new_decoder;
use crate::decoder::stateless::h265::forget_stream_tests::picture;
use crate::decoder::stateless::host_backend::HostFrame;
use crate::decoder::stateless::DecodeError;
use crate::decoder::stateless::StatelessVideoDecoder;
use crate::decoder::DecodedHandle;
use crate::decoder::DecoderEvent;

const VIDEO: &[u8] = include_bytes!("../../../codec/h265/test_data/test-25fps.h265");

/// The NAL units of the stream's IDR picture and of the parameter sets before it, the SPS changed
/// to have long-term references and a DPB of 16 pictures, the most of any level.
pub(super) fn idr_picture() -> Vec<Vec<u8>> {
    let mut units = picture(VIDEO, 0, &[]);
    for unit in &mut units {
        let nalu = Nalu::next(&mut Cursor::new(&unit[..])).expect("a NAL unit");
        if nalu.header.type_ == NaluType::SpsNut {
            let mut parser = Parser::default();
            let mut sps = Sps::clone(parser.parse_sps(&nalu).expect("the SPS"));
            sps.long_term_ref_pics_present_flag = true;
            sps.max_dec_pic_buffering_minus1[usize::from(sps.max_sub_layers_minus1)] = 15;
            let mut changed = Vec::new();
            Synthesizer::<'_, Sps, _>::synthesize(&sps, &mut changed, true).expect("an SPS");
            *unit = changed;
        }
    }
    units
}

/// The PPS of [`idr_picture`], with its SPS.
pub(super) fn parameter_sets() -> Rc<Pps> {
    let mut parser = Parser::default();
    for unit in idr_picture() {
        let nalu = Nalu::next(&mut Cursor::new(&unit[..])).expect("a NAL unit");
        match nalu.header.type_ {
            NaluType::SpsNut => drop(parser.parse_sps(&nalu).expect("the SPS")),
            NaluType::PpsNut => drop(parser.parse_pps(&nalu).expect("the PPS")),
            _ => (),
        }
    }
    Rc::clone(parser.get_pps(0).expect("PPS 0"))
}

/// A slice of type `type_`, the first of the picture of order count 100, that states `short_term`
/// short-term references before it, and `long_term` long-term ones, all of them of the current
/// picture where `used`, else of the pictures after it.
fn slice_header(type_: SliceType, short_term: u8, long_term: u8, used: bool) -> SliceHeader {
    let mut rps = ShortTermRefPicSet { num_negative_pics: short_term, ..Default::default() };
    for i in 0..usize::from(short_term) {
        rps.delta_poc_s0[i] = -1 - i as i32;
        rps.used_by_curr_pic_s0[i] = used;
    }
    let mut header = SliceHeader {
        first_slice_segment_in_pic_flag: true,
        type_,
        pic_order_cnt_lsb: 100,
        short_term_ref_pic_set: rps,
        num_ref_idx_active_override_flag: true,
        num_long_term_pics: long_term,
        ..Default::default()
    };
    for i in 0..usize::from(long_term) {
        header.poc_lsb_lt[i] = i as u32;
        header.used_by_curr_pic_lt[i] = used;
    }
    header
}

/// Decode the stream's IDR picture (timestamp 0), a TRAIL_R picture of the slice `header` (1) and
/// the IDR picture again (2): the refusal of the slice, if it was refused, and the timestamps of
/// the pictures output.
fn decode(header: &SliceHeader) -> (Option<String>, Vec<u64>) {
    let pps = parameter_sets();
    let mut slice = Vec::new();
    Synthesizer::<'_, SliceHeader, _>::synthesize(
        NaluType::TrailR,
        header,
        &pps.sps,
        &pps,
        &mut slice,
        true,
    )
    .expect("a slice header");

    let mut decoder = new_decoder();
    let (mut refusal, mut pictures) = (None, Vec::new());
    for (timestamp, units) in [(0, idr_picture()), (1, vec![slice]), (2, idr_picture())] {
        for unit in units {
            let mut consumed = 0;
            while consumed < unit.len() {
                match decoder.decode(timestamp, &unit[consumed..], &mut || Some(HostFrame)) {
                    Ok(n) => consumed += n,
                    Err(DecodeError::CheckEvents) => (),
                    Err(e) => {
                        assert_eq!(timestamp, 1, "{e}");
                        refusal = Some(e.to_string());
                        break;
                    }
                }
                while let Some(event) = decoder.next_event() {
                    if let DecoderEvent::FrameReady(handle) = event {
                        pictures.push(handle.timestamp());
                    }
                }
            }
        }
    }
    decoder.flush().expect("the flush");
    while let Some(event) = decoder.next_event() {
        if let DecoderEvent::FrameReady(handle) = event {
            pictures.push(handle.timestamp());
        }
    }
    (refusal, pictures)
}

/// The slice of `header` is refused, for `why`.
fn assert_refused(header: &SliceHeader, why: &str) {
    let (refusal, pictures) = decode(header);
    let refusal = refusal.expect("a refusal");
    assert!(refusal.contains(why), "{refusal}");
    assert_eq!(pictures, [0, 2]);
}

/// The most short-term and long-term references a slice header states, whether of the current
/// picture or not.
#[test]
fn the_most_references_a_slice_header_states_are_decoded() {
    for used in [false, true] {
        assert_eq!(decode(&slice_header(SliceType::I, 15, 16, used)), (None, vec![0, 1, 2]));
    }
}

/// Eight current references decode; from nine on, they are refused, up to the 31 a slice header
/// can state.
#[test]
fn more_than_eight_current_references_are_refused() {
    for type_ in [SliceType::P, SliceType::B] {
        for (short_term, long_term) in [(8, 0), (4, 4), (0, 8)] {
            let header = slice_header(type_, short_term, long_term, true);
            assert_eq!(decode(&header), (None, vec![0, 1, 2]), "{type_:?}");
        }
        for (short_term, long_term) in [(9, 0), (8, 1), (0, 9), (15, 1), (15, 2), (15, 16)] {
            let why = format!("NumPicTotalCurr {} ", short_term + long_term);
            assert_refused(&slice_header(type_, short_term, long_term, true), &why);
        }
    }
}

/// `delta_poc_msb_cycle_lt` spans 32 bits of picture order count: the most it can state takes a
/// long-term reference out of a picture order count's range, and half of it doesn't.
#[test]
fn a_long_term_reference_out_of_range_is_refused() {
    let most = 1 << (28 - parameter_sets().sps.log2_max_pic_order_cnt_lsb_minus4);
    let mut header = slice_header(SliceType::I, 0, 1, true);
    header.delta_poc_msb_present_flag[0] = true;
    header.delta_poc_msb_cycle_lt[0] = most / 2;
    assert_eq!(decode(&header), (None, vec![0, 1, 2]));
    header.delta_poc_msb_cycle_lt[0] = most;
    assert_refused(&header, "out of range");
}
