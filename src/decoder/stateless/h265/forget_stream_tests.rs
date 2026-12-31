// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! A decoder that forgot its stream (`StatelessDecoder::forget_stream`, after a flush) decodes
//! what comes next as a new decoder does. A flush alone keeps the stream's parameter sets, which
//! a seek within the stream resumes under: a picture that names a parameter set its own bitstream
//! never brought then decodes under the stream's before it, and a stream of another format is
//! negotiated at its first picture's slice, not at its sequence header.
//!
//! The decoder runs on the host-only backend (`host_backend`), which decodes nothing and numbers
//! the pictures it is asked for, fed one NAL unit at a time. Streams: `64x64-I.h265` (one IDR
//! picture, 64 × 64), the first picture of `test-25fps.h265` (an IDR picture, 320 × 240) and the
//! last of `64x64-IDR-P-CRA.h265` (a CRA picture behind parameter sets of its own, 64 × 64).

use std::io::Cursor;

use crate::codec::h265::dpb::Dpb;
use crate::codec::h265::parser::Nalu;
use crate::codec::h265::parser::NaluType;
use crate::codec::h265::parser::Pps;
use crate::codec::h265::parser::Slice;
use crate::codec::h265::parser::Sps;
use crate::codec::h265::picture::PictureData;
use crate::decoder::stateless::h265::RefPicListEntry;
use crate::decoder::stateless::h265::RefPicSet;
use crate::decoder::stateless::h265::StatelessH265DecoderBackend;
use crate::decoder::stateless::h265::H265;
use crate::decoder::stateless::host_backend::HostBackend;
use crate::decoder::stateless::host_backend::HostFrame;
use crate::decoder::stateless::host_backend::HostHandle;
use crate::decoder::stateless::host_backend::PendingPicture;
use crate::decoder::stateless::host_backend::Place;
use crate::decoder::stateless::DecodeError;
use crate::decoder::stateless::NewPictureResult;
use crate::decoder::stateless::StatelessBackendResult;
use crate::decoder::stateless::StatelessDecoder;
use crate::decoder::stateless::StatelessDecoderBackendPicture;
use crate::decoder::stateless::StatelessVideoDecoder;
use crate::decoder::BlockingMode;
use crate::decoder::DecodedHandle;
use crate::decoder::DecoderEvent;
use crate::Resolution;

pub(super) const STILL: &[u8] = include_bytes!("../../../codec/h265/test_data/64x64-I.h265");
pub(crate) const VIDEO: &[u8] = include_bytes!("../../../codec/h265/test_data/test-25fps.h265");
const CRA: &[u8] = include_bytes!("../../../codec/h265/test_data/64x64-IDR-P-CRA.h265");

impl StatelessDecoderBackendPicture<H265> for HostBackend {
    type Picture = PendingPicture;
}

impl StatelessH265DecoderBackend for HostBackend {
    fn new_sequence(&mut self, sps: &Sps) -> StatelessBackendResult<()> {
        self.negotiate(sps.width().into(), sps.height().into(), sps.max_dpb_size());
        Ok(())
    }

    fn new_picture(
        &mut self,
        timestamp: u64,
        alloc_cb: &mut dyn FnMut() -> Option<HostFrame>,
    ) -> NewPictureResult<PendingPicture> {
        self.pending_picture(timestamp, alloc_cb)
    }

    fn begin_picture(
        &mut self,
        picture: &mut PendingPicture,
        picture_data: &PictureData,
        _sps: &Sps,
        _pps: &Pps,
        _dpb: &Dpb<HostHandle>,
        rps: &RefPicSet<HostHandle>,
        _slice: &Slice,
    ) -> StatelessBackendResult<()> {
        let mut present_pocs = Vec::new();
        let mut missing_pocs = Vec::new();
        let mut present_handles = Vec::new();

        for i in 0..rps.num_poc_st_curr_before() {
            if let Some(entry) = &rps.ref_pic_set_st_curr_before()[i] {
                present_pocs.push(rps.poc_st_curr_before()[i]);
                present_handles.push(Some(&entry.1));
            } else {
                missing_pocs.push((rps.poc_st_curr_before()[i], true));
                present_handles.push(None);
            }
        }
        for i in 0..rps.num_poc_st_curr_after() {
            if let Some(entry) = &rps.ref_pic_set_st_curr_after()[i] {
                present_pocs.push(rps.poc_st_curr_after()[i]);
                present_handles.push(Some(&entry.1));
            } else {
                missing_pocs.push((rps.poc_st_curr_after()[i], true));
                present_handles.push(None);
            }
        }
        for i in 0..rps.num_poc_lt_curr() {
            if let Some(entry) = &rps.ref_pic_set_lt_curr()[i] {
                present_pocs.push(rps.poc_lt_curr()[i]);
                present_handles.push(Some(&entry.1));
            } else {
                missing_pocs.push((rps.poc_lt_curr()[i], rps.curr_delta_poc_msb_present_flag()[i]));
                present_handles.push(None);
            }
        }
        // 8.3.1: the order counts are those of a coded video sequence.
        let place = Place {
            begins_sequence: picture_data.nalu_type.is_irap() && picture_data.no_rasl_output_flag,
            order_count: picture_data.pic_order_cnt_val,
            is_field: false,
            shown: picture_data.pic_output_flag,
            discards_prior: picture_data.no_output_of_prior_pics_flag,
        };
        self.place(picture, place);
        picture.name_references(present_handles);
        picture.record_hevc_rps(present_pocs, missing_pocs);
        Ok(())
    }

    fn decode_slice(
        &mut self,
        _picture: &mut PendingPicture,
        _slice: &Slice,
        _sps: &Sps,
        _pps: &Pps,
        _ref_pic_list0: &[Option<RefPicListEntry<HostHandle>>; 16],
        _ref_pic_list1: &[Option<RefPicListEntry<HostHandle>>; 16],
    ) -> StatelessBackendResult<()> {
        Ok(())
    }

    fn submit_picture(&mut self, picture: PendingPicture) -> StatelessBackendResult<HostHandle> {
        self.submit(picture)
    }

    fn fail_picture(&mut self, picture: &mut PendingPicture, why: &str) {
        picture.mark_failed(why);
    }
}

pub(super) type Decoder = StatelessDecoder<H265, HostBackend>;

pub(super) fn new_decoder() -> Decoder {
    Decoder::new(HostBackend::default(), BlockingMode::Blocking)
        .expect("a decoder on the host backend")
}

/// The NAL units of `stream`'s picture `index` (in decoding order; each picture of these streams
/// is one slice segment) and of the parameter sets and SEI after the picture before it, each
/// behind a four-byte start code, but those of the types `without`.
pub(crate) fn picture(stream: &[u8], index: usize, without: &[NaluType]) -> Vec<Vec<u8>> {
    let mut cursor = Cursor::new(stream);
    let (mut units, mut seen) = (Vec::new(), 0);
    while let Ok(nalu) = Nalu::next(&mut cursor) {
        let kind = nalu.header.type_;
        if !without.contains(&kind) {
            units.push([&[0, 0, 0, 1][..], nalu.as_ref()].concat());
        }
        // Types 0 to 31 are coded slice segments.
        if kind < NaluType::VpsNut {
            if seen == index {
                return units;
            }
            seen += 1;
            units.clear();
        }
    }
    panic!("the stream has no picture {index}");
}

/// What a decoder answered: the timestamps of the pictures it output, in order, and how many
/// sequences it negotiated (its `FormatChanged` events).
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Outputs {
    pub(super) pictures: Vec<u64>,
    pub(super) sequences: usize,
}

/// Take every event `decoder` holds into `outputs`; whether it held one.
fn take_events(decoder: &mut Decoder, outputs: &mut Outputs) -> bool {
    let mut took = false;
    while let Some(event) = decoder.next_event() {
        took = true;
        match event {
            DecoderEvent::FrameReady(handle) => outputs.pictures.push(handle.timestamp()),
            DecoderEvent::FormatChanged => outputs.sequences += 1,
        }
    }
    took
}

/// Feed `units` to `decoder` under `timestamp`, one NAL unit per call, taking the events a unit
/// waits for; the first error ends it.
pub(super) fn feed(
    decoder: &mut Decoder,
    timestamp: u64,
    units: &[Vec<u8>],
    outputs: &mut Outputs,
) -> Result<(), DecodeError> {
    for unit in units {
        let mut consumed = 0;
        while consumed < unit.len() {
            match decoder.decode(timestamp, &unit[consumed..], &mut || Some(HostFrame)) {
                Ok(n) => consumed += n,
                Err(DecodeError::CheckEvents) => {
                    assert!(take_events(decoder, outputs), "asked to take events, and none held")
                }
                Err(e) => return Err(e),
            }
        }
    }
    Ok(())
}

/// [`feed`], then flush the decoder and take what it outputs.
pub(super) fn decode(
    decoder: &mut Decoder,
    timestamp: u64,
    units: &[Vec<u8>],
    outputs: &mut Outputs,
) -> Result<(), DecodeError> {
    feed(decoder, timestamp, units, outputs)?;
    decoder.flush()?;
    take_events(decoder, outputs);
    Ok(())
}

/// A flushed decoder keeps its stream's parameter sets: the still's picture without its PPS
/// decodes under the PPS the still before it brought, in the sequence negotiated for it. Once the
/// decoder forgot that stream, the same picture fails at its slice, which names a PPS the stream
/// never brought, as it fails on a new decoder.
#[test]
fn a_forgotten_stream_takes_its_parameter_sets_with_it() {
    let without_pps = picture(STILL, 0, &[NaluType::PpsNut]);
    let mut decoder = new_decoder();
    let mut outputs = Outputs::default();
    decode(&mut decoder, 0, &picture(STILL, 0, &[]), &mut outputs).expect("the still");
    decode(&mut decoder, 1, &without_pps, &mut outputs).expect("under the PPS the flush kept");
    assert_eq!(outputs, Outputs { pictures: vec![0, 1], sequences: 1 });

    decoder.forget_stream();
    let forgotten = decode(&mut decoder, 2, &without_pps, &mut outputs)
        .expect_err("a slice naming a PPS its stream never brought");
    let new = decode(&mut new_decoder(), 2, &without_pps, &mut Outputs::default())
        .expect_err("on a new decoder");
    assert!(
        matches!(&forgotten, DecodeError::ParseFrameError(why)
            if why == "Could not get PPS for pic_parameter_set_id 0"),
        "{forgotten}"
    );
    assert_eq!(forgotten.to_string(), new.to_string());
}

/// A decoder that forgot each stream decodes the next as a new decoder does, each negotiated at
/// its own sequence header (one `FormatChanged`) and its picture output: the still, a picture of
/// another size, a CRA picture of another format again, which a stream may start at as at an IDR
/// picture, and the second picture again.
#[test]
fn a_decoder_that_forgot_its_stream_decodes_the_next_as_a_new_decoder() {
    let streams = [
        (picture(STILL, 0, &[]), (64, 64)),
        (picture(VIDEO, 0, &[]), (320, 240)),
        (picture(CRA, 2, &[]), (64, 64)),
        (picture(VIDEO, 0, &[]), (320, 240)),
    ];
    let mut decoder = new_decoder();
    for (index, (units, (width, height))) in streams.iter().enumerate() {
        let timestamp = index as u64;
        let mut forgotten = Outputs::default();
        decode(&mut decoder, timestamp, units, &mut forgotten)
            .unwrap_or_else(|e| panic!("stream {index}: {e}"));
        let mut new = Outputs::default();
        decode(&mut new_decoder(), timestamp, units, &mut new)
            .unwrap_or_else(|e| panic!("stream {index} on a new decoder: {e}"));
        assert_eq!(forgotten, new, "stream {index}");
        assert_eq!(
            forgotten,
            Outputs { pictures: vec![timestamp], sequences: 1 },
            "stream {index}"
        );
        let negotiated = decoder.stream_info().expect("a sequence").coded_resolution;
        assert_eq!(negotiated, Resolution { width: *width, height: *height }, "stream {index}");
        decoder.forget_stream();
    }
}

/// The pictures a stream decoded that are not yet taken stay with the decoder that forgot it.
#[test]
fn a_forgotten_stream_s_pictures_are_still_taken() {
    let mut decoder = new_decoder();
    let mut outputs = Outputs::default();
    feed(&mut decoder, 0, &picture(STILL, 0, &[]), &mut outputs).expect("the still");
    decoder.flush().expect("the flush");
    decoder.forget_stream();
    take_events(&mut decoder, &mut outputs);
    assert_eq!(outputs, Outputs { pictures: vec![0], sequences: 1 });
}
