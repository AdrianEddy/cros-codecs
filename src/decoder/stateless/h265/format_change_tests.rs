// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! A picture whose SPS changes the format waits for the client to take the `FormatChanged` event,
//! then comes again, and decoding goes on from it, whichever IRAP picture it is. Only an SPS or an
//! IDR picture resumed decoding there, so a CRA or BLA picture and all that followed it were
//! dropped without an error.
//!
//! That picture starts a coded video sequence, so its RASL pictures are dropped, whether or not an
//! end of sequence NAL unit came before it: they refer to pictures of the sequence before. The
//! pictures of that sequence still waiting for output are discarded where C.5.2.2 has it so, as
//! where the format stays; a change of format output them all.
//!
//! The slices are headers alone, of intra pictures, under the parameter sets of `test-25fps.h265`
//! (320 × 240) at two widths; the host-only backend decodes nothing.

use std::io::Cursor;
use std::rc::Rc;

use crate::codec::h265::parser::Nalu;
use crate::codec::h265::parser::NaluType;
use crate::codec::h265::parser::Parser;
use crate::codec::h265::parser::Pps;
use crate::codec::h265::parser::SliceHeader;
use crate::codec::h265::parser::SliceType;
use crate::codec::h265::parser::Sps;
use crate::codec::h265::synthesizer::Synthesizer;
use crate::decoder::stateless::h265::forget_stream_tests::decode;
use crate::decoder::stateless::h265::forget_stream_tests::feed;
use crate::decoder::stateless::h265::forget_stream_tests::new_decoder;
use crate::decoder::stateless::h265::forget_stream_tests::picture;
use crate::decoder::stateless::h265::forget_stream_tests::Decoder;
use crate::decoder::stateless::h265::forget_stream_tests::Outputs;
use crate::decoder::stateless::h265::forget_stream_tests::VIDEO;
use crate::decoder::stateless::StatelessVideoDecoder;

const EOS: [u8; 6] = [0, 0, 0, 1, (NaluType::EosNut as u8) << 1, 1];

/// The stream's PPS, its SPS stating pictures `width` samples wide.
fn parameter_sets(width: u16) -> Pps {
    let mut parser = Parser::default();
    for unit in picture(VIDEO, 0, &[]) {
        let nalu = Nalu::next(&mut Cursor::new(&unit[..])).expect("a NAL unit");
        match nalu.header.type_ {
            NaluType::SpsNut => drop(parser.parse_sps(&nalu).expect("the SPS")),
            NaluType::PpsNut => drop(parser.parse_pps(&nalu).expect("the PPS")),
            _ => (),
        }
    }
    let mut pps = Pps::clone(parser.get_pps(0).expect("PPS 0"));
    let mut sps = Sps::clone(&pps.sps);
    sps.pic_width_in_luma_samples = width;
    // One picture waits for output.
    sps.max_num_reorder_pics = [1; 7];
    sps.max_latency_increase_plus1 = [0; 7];
    sps.max_dec_pic_buffering_minus1 = [4; 7];
    pps.sps = Rc::new(sps);
    pps
}

/// Feed the SPS and the PPS of `pps`.
fn feed_parameter_sets(decoder: &mut Decoder, pps: &Pps, outputs: &mut Outputs) {
    let (mut sps_unit, mut pps_unit) = (Vec::new(), Vec::new());
    Synthesizer::<'_, Sps, _>::synthesize(&pps.sps, &mut sps_unit, true).expect("an SPS");
    Synthesizer::<'_, Pps, _>::synthesize(pps, &mut pps_unit, true).expect("a PPS");
    feed(decoder, 0, &[sps_unit, pps_unit], outputs).expect("the parameter sets");
}

/// A slice header of an intra picture that keeps no reference.
fn header(pic_order_cnt_lsb: u16) -> SliceHeader {
    SliceHeader {
        first_slice_segment_in_pic_flag: true,
        type_: SliceType::I,
        pic_order_cnt_lsb,
        ..Default::default()
    }
}

fn slice(type_: NaluType, header: &SliceHeader, pps: &Pps) -> Vec<u8> {
    let mut unit = Vec::new();
    Synthesizer::<'_, SliceHeader, _>::synthesize(type_, header, &pps.sps, pps, &mut unit, true)
        .expect("a slice header");
    unit
}

/// Decode the IRAP picture of the slice `irap` (timestamp 2), its RASL picture (3) and a trailing
/// picture (4), then flush the decoder.
fn decode_from(decoder: &mut Decoder, irap: Vec<u8>, pps: &Pps, outputs: &mut Outputs) {
    let rasl = slice(NaluType::RaslR, &header(6), pps);
    let trailing = slice(NaluType::TrailR, &header(9), pps);
    feed(decoder, 2, &[irap], outputs).expect("the IRAP picture");
    feed(decoder, 3, &[rasl], outputs).expect("the RASL picture");
    decode(decoder, 4, &[trailing], outputs).expect("the trailing picture");
}

/// What a decoder outputs of an IDR picture (timestamp 0), a trailing picture (1), which waits for
/// output, an end of sequence NAL unit if `ended`, and the pictures of [`decode_from`] in another
/// format, the IRAP picture of the type `irap` stating `no_output_of_prior_pics_flag`.
fn across_a_format_change(
    ended: bool,
    irap: NaluType,
    no_output_of_prior_pics_flag: bool,
) -> Vec<u64> {
    let (before, after) = (parameter_sets(320), parameter_sets(640));
    let mut decoder = new_decoder();
    let mut outputs = Outputs::default();
    feed_parameter_sets(&mut decoder, &before, &mut outputs);
    let idr = slice(NaluType::IdrWRadl, &header(0), &before);
    feed(&mut decoder, 0, &[idr], &mut outputs).expect("the IDR picture");
    let trailing = slice(NaluType::TrailR, &header(1), &before);
    feed(&mut decoder, 1, &[trailing], &mut outputs).expect("a trailing picture");
    if ended {
        feed(&mut decoder, 1, &[EOS.to_vec()], &mut outputs).expect("the end of sequence");
    }
    feed_parameter_sets(&mut decoder, &after, &mut outputs);
    let irap = slice(irap, &SliceHeader { no_output_of_prior_pics_flag, ..header(8) }, &after);
    decode_from(&mut decoder, irap, &after, &mut outputs);

    assert_eq!(outputs.sequences, 2);
    let negotiated = decoder.stream_info().expect("a sequence").coded_resolution;
    assert_eq!((negotiated.width, negotiated.height), (640, 240));
    outputs.pictures
}

#[test]
fn a_cra_or_bla_picture_that_changes_the_format_decodes() {
    assert_eq!(across_a_format_change(false, NaluType::CraNut, false), [0, 1, 2, 4]);
    assert_eq!(across_a_format_change(false, NaluType::BlaWLp, false), [0, 1, 2, 4]);
    assert_eq!(across_a_format_change(true, NaluType::BlaWLp, false), [0, 1, 2, 4]);
}

/// A CRA picture after an end of sequence discards the pictures before it that wait for output,
/// whatever its `no_output_of_prior_pics_flag`; a BLA picture does if its flag says so.
#[test]
fn pictures_waiting_for_output_are_discarded_where_the_standard_has_it_so() {
    assert_eq!(across_a_format_change(true, NaluType::CraNut, false), [0, 2, 4]);
    assert_eq!(across_a_format_change(true, NaluType::BlaWLp, true), [0, 2, 4]);
}

/// A decoder flushed before it saw any stream (a seek right after a file was opened) negotiates
/// the format at its first picture, not at the SPS.
#[test]
fn a_decoder_flushed_before_any_stream_decodes_from_a_cra_picture() {
    let pps = parameter_sets(320);
    let mut decoder = new_decoder();
    let mut outputs = Outputs::default();
    decoder.flush().expect("a flush before any stream");
    feed_parameter_sets(&mut decoder, &pps, &mut outputs);
    let cra = slice(NaluType::CraNut, &header(8), &pps);
    decode_from(&mut decoder, cra, &pps, &mut outputs);
    assert_eq!(outputs, Outputs { pictures: vec![2, 4], sequences: 1 });
}
