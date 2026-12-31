// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! A client that finishes each access unit, and says that pictures are shown in decoding order,
//! has each before it feeds the next: one picture a unit, in decoding order, whatever the stream says of
//! its reordering, and the references of the pictures after it stay. Without it the same units
//! output nothing until a later one shows the picture whole, which is what the first assertion
//! pins.
//!
//! H.264 and H.265 on the host-only backend (`host_backend`), fed one NAL unit at a time.

use std::io::Cursor;
use std::rc::Rc;

use crate::codec::output_order::OutputOrder;
use crate::decoder::stateless::h264::H264;
use crate::decoder::stateless::h265::H265;
use crate::decoder::stateless::host_backend::HostBackend;
use crate::decoder::stateless::host_backend::HostFrame;
use crate::decoder::stateless::host_backend::HostHandle;
use crate::decoder::stateless::host_backend::PendingPicture;
use crate::decoder::stateless::lost_reference_tests::same_decode;
use crate::decoder::stateless::DecodeError;
use crate::decoder::stateless::StatelessCodec;
use crate::decoder::stateless::StatelessDecoder;
use crate::decoder::stateless::StatelessDecoderBackendPicture;
use crate::decoder::stateless::StatelessVideoDecoder;
use crate::decoder::BlockingMode;
use crate::decoder::DecodedHandle;
use crate::decoder::DecoderEvent;

/// A NAL unit of a stream behind a four-byte start code, with the picture it goes with (in
/// decoding order: a parameter set goes with the picture after it), whether it is a slice, and
/// whether that slice is an IDR picture's. These streams code one slice per picture.
struct Unit {
    picture: u64,
    bytes: Vec<u8>,
    slice: bool,
    idr: bool,
}

fn h264_units(stream: &[u8]) -> Vec<Unit> {
    use crate::codec::h264::parser::Nalu;
    use crate::codec::h264::parser::NaluType;

    let mut cursor = Cursor::new(stream);
    let (mut units, mut picture) = (Vec::new(), 0);
    while let Ok(nalu) = Nalu::next(&mut cursor) {
        let kind = nalu.header.type_;
        let slice = matches!(kind, NaluType::Slice | NaluType::SliceIdr);
        let idr = kind == NaluType::SliceIdr;
        units.push(Unit {
            picture,
            bytes: [&[0, 0, 0, 1][..], nalu.as_ref()].concat(),
            slice,
            idr,
        });
        picture += u64::from(slice);
    }
    units
}

fn h265_units(stream: &[u8]) -> Vec<Unit> {
    use crate::codec::h265::parser::Nalu;
    use crate::codec::h265::parser::NaluType;

    let mut cursor = Cursor::new(stream);
    let (mut units, mut picture) = (Vec::new(), 0);
    while let Ok(nalu) = Nalu::next(&mut cursor) {
        let kind = nalu.header.type_;
        // Types 0 to 31 are coded slice segments.
        let slice = kind < NaluType::VpsNut;
        let idr = kind.is_idr();
        units.push(Unit {
            picture,
            bytes: [&[0, 0, 0, 1][..], nalu.as_ref()].concat(),
            slice,
            idr,
        });
        picture += u64::from(slice);
    }
    units
}

/// Take every picture `decoder` holds ready: their handles, in output order.
fn take_handles<C>(decoder: &mut StatelessDecoder<C, HostBackend>) -> Vec<HostHandle>
where
    C: StatelessCodec,
    HostBackend: StatelessDecoderBackendPicture<C, Picture = PendingPicture>,
    StatelessDecoder<C, HostBackend>: StatelessVideoDecoder<Handle = HostHandle>,
{
    let mut handles = Vec::new();
    while let Some(event) = decoder.next_event() {
        match event {
            DecoderEvent::FrameReady(handle) => handles.push(handle),
            DecoderEvent::FormatChanged => (),
        }
    }
    handles
}

/// Feed one NAL unit to `decoder` until consumed, handling `CheckEvents` along the way.
fn feed_nalu<C>(
    decoder: &mut StatelessDecoder<C, HostBackend>,
    timestamp: u64,
    bytes: &[u8],
    ready: &mut Vec<HostHandle>,
) -> Result<(), DecodeError>
where
    C: StatelessCodec,
    HostBackend: StatelessDecoderBackendPicture<C, Picture = PendingPicture>,
    StatelessDecoder<C, HostBackend>: StatelessVideoDecoder<Handle = HostHandle>,
{
    let mut consumed = 0;
    while consumed < bytes.len() {
        match decoder.decode(timestamp, &bytes[consumed..], &mut || Some(HostFrame)) {
            Ok(n) => consumed += n,
            Err(DecodeError::CheckEvents) => (),
            Err(e) => return Err(e),
        }
        ready.extend(take_handles(decoder));
    }
    Ok(())
}

/// Feed `units` one access unit at a time and answer the handles ready after each, with the unit
/// finished or not. When `finish` is false, flushes at the end into a separate vector so the
/// caller can compare the complete reference graphs.
fn handles_after_each_unit<C>(
    units: &[Unit],
    finish: bool,
) -> (Vec<Vec<HostHandle>>, Vec<HostHandle>)
where
    C: StatelessCodec,
    C::DecoderState<HostHandle, PendingPicture>: Default,
    HostBackend: StatelessDecoderBackendPicture<C, Picture = PendingPicture>,
    StatelessDecoder<C, HostBackend>: StatelessVideoDecoder<Handle = HostHandle>,
{
    let mut decoder =
        StatelessDecoder::<C, HostBackend>::new(HostBackend::default(), BlockingMode::Blocking)
            .expect("a decoder on the host backend");
    if finish {
        decoder.set_output_order(OutputOrder::Decoding);
    }
    let mut after_each = Vec::new();
    for access_unit in units.chunk_by(|a, b| a.picture == b.picture) {
        let mut ready = Vec::new();
        for unit in access_unit {
            feed_nalu(&mut decoder, unit.picture, &unit.bytes, &mut ready)
                .unwrap_or_else(|e| panic!("picture {}: {e}", unit.picture));
        }
        if finish {
            decoder.finish_access_unit().expect("the unit is whole");
            ready.extend(take_handles(&mut decoder));
        }
        after_each.push(ready);
    }
    let mut flushed = Vec::new();
    if !finish {
        decoder.flush().expect("a clean flush");
        flushed.extend(take_handles(&mut decoder));
    }
    (after_each, flushed)
}

fn each_finished_unit_outputs_its_picture<C>(units: &[Unit])
where
    C: StatelessCodec,
    C::DecoderState<HostHandle, PendingPicture>: Default,
    HostBackend: StatelessDecoderBackendPicture<C, Picture = PendingPicture>,
    StatelessDecoder<C, HostBackend>: StatelessVideoDecoder<Handle = HostHandle>,
{
    assert!(
        units.iter().any(|unit| unit.picture == 0 && unit.idr),
        "the first access unit begins with an IDR slice"
    );
    let (unfinished, flushed) = handles_after_each_unit::<C>(units, false);
    assert!(unfinished[0].is_empty(), "an unfinished unit's picture is not whole yet");
    let slices = units.iter().filter(|unit| unit.slice).count() as u64;
    let (finished, _) = handles_after_each_unit::<C>(units, true);
    let timestamps: Vec<Vec<u64>> =
        finished.iter().map(|group| group.iter().map(DecodedHandle::timestamp).collect()).collect();
    assert_eq!(timestamps, (0..slices).map(|picture| vec![picture]).collect::<Vec<_>>());

    // References stay intact across `finish_access_unit`: every picture decoded with it has the
    // exact same reference graph as in the unfinished decode.
    let clean: Vec<HostHandle> = unfinished.into_iter().flatten().chain(flushed).collect();
    for handle in finished.into_iter().flatten() {
        let baseline = clean
            .iter()
            .find(|h| h.timestamp() == handle.timestamp())
            .expect("the clean decode outputs every picture");
        assert!(
            same_decode(&handle.picture, &baseline.picture),
            "picture {} decoded against different references after finish_access_unit",
            handle.timestamp()
        );
    }
}

#[test]
fn a_finished_h264_unit_outputs_its_picture() {
    let units = h264_units(include_bytes!("../../codec/h264/test_data/64x64-I-P-B-P.h264"));
    each_finished_unit_outputs_its_picture::<H264>(&units);
}

#[test]
fn a_finished_h265_unit_outputs_its_picture() {
    let units = h265_units(include_bytes!("../../codec/h265/test_data/64x64-I-P-B-P.h265"));
    each_finished_unit_outputs_its_picture::<H265>(&units);
}

/// After `finish_access_unit()`, a trailing H.264 slice with `first_mb_in_slice > 0` must be
/// skipped and reported as `LostReferences` rather than starting a new picture in the middle.
#[test]
fn h264_continuation_slice_after_finish_access_unit_is_skipped_and_reported() {
    use crate::codec::h264::parser::Nalu;
    use crate::codec::h264::parser::NaluType;

    // `test-25fps.h264` codes two slices per picture and has both reference (I/P) and
    // non-reference (B) pictures.
    let stream = include_bytes!("../../codec/h264/test_data/test-25fps.h264");
    let mut cursor = Cursor::new(&stream[..]);
    let mut access_units: Vec<Vec<(NaluType, u8, bool, Vec<u8>)>> = Vec::new();
    let mut has_slice = true;
    while let Ok(nalu) = Nalu::next(&mut cursor) {
        let kind = nalu.header.type_;
        let ref_idc = nalu.header.ref_idc;
        let slice = matches!(kind, NaluType::Slice | NaluType::SliceIdr);
        let first_mb_zero = slice && nalu.as_ref().get(1).is_some_and(|b| b & 0x80 != 0);
        if has_slice && !(slice && !first_mb_zero) {
            access_units.push(Vec::new());
            has_slice = false;
        }
        let bytes = [&[0, 0, 0, 1][..], nalu.as_ref()].concat();
        access_units.last_mut().unwrap().push((kind, ref_idc, slice && !first_mb_zero, bytes));
        has_slice |= slice;
        if access_units.len() >= 5 && has_slice {
            // Keep collecting continuation slices of the 5th picture.
        }
    }
    assert!(access_units.len() >= 5);
    let cont_pos_0 = access_units[0]
        .iter()
        .position(|(_, _, is_cont, _)| *is_cont)
        .expect("picture 0 has a second slice with first_mb_in_slice > 0");

    // Case 1: split a reference picture (IDR at AU 0) before its continuation slice.
    {
        let mut decoder = StatelessDecoder::<H264, HostBackend>::new(
            HostBackend::default(),
            BlockingMode::Blocking,
        )
        .expect("a decoder on the host backend");
        decoder.set_output_order(OutputOrder::Decoding);
        let mut ready = Vec::new();
        for (_, _, _, bytes) in &access_units[0][..cont_pos_0] {
            feed_nalu(&mut decoder, 0, bytes, &mut ready).expect("prefix + first slice");
        }
        decoder.finish_access_unit().expect("finish truncated reference picture");
        ready.extend(take_handles(&mut decoder));
        assert_eq!(ready.len(), 1);
        assert_eq!(decoder.backend.submitted(), 1);

        // Feeding the continuation slice after `finish_access_unit()` reports a loss and does
        // not start a new picture.
        let cont_bytes = &access_units[0][cont_pos_0].3;
        let err = feed_nalu(&mut decoder, 0, cont_bytes, &mut ready)
            .expect_err("continuation slice after finish_access_unit must report loss");
        assert!(matches!(err, DecodeError::LostReferences(_)), "{err:?}");
        assert_eq!(
            decoder.backend.submitted(),
            1,
            "no new picture started from continuation slice"
        );

        // Another trailing slice of the same lost picture is skipped silently without starting
        // a picture.
        feed_nalu(&mut decoder, 0, cont_bytes, &mut ready)
            .expect("further continuation slice is skipped");
        assert_eq!(decoder.backend.submitted(), 1);

        // Because the truncated picture was a reference (`nal_ref_idc != 0`), the next non-IDR
        // picture also reports `LostReferences`.
        let next_slice = &access_units[1]
            .iter()
            .find(|(kind, _, is_cont, _)| {
                matches!(kind, NaluType::Slice | NaluType::SliceIdr) && !*is_cont
            })
            .expect("picture 1 has a first slice")
            .3;
        let err = feed_nalu(&mut decoder, 1, next_slice, &mut ready)
            .expect_err("picture depending on truncated reference must report loss");
        assert!(matches!(err, DecodeError::LostReferences(_)), "{err:?}");
        assert_eq!(decoder.backend.submitted(), 1);
    }

    // Case 2: split a non-reference picture (first B picture with `nal_ref_idc == 0`).
    let non_ref_au = access_units
        .iter()
        .position(|au| au.iter().any(|(_, ref_idc, is_cont, _)| *is_cont && *ref_idc == 0))
        .expect("test-25fps.h264 has a multi-slice non-reference picture");
    assert!(non_ref_au + 1 < access_units.len());
    {
        let mut decoder = StatelessDecoder::<H264, HostBackend>::new(
            HostBackend::default(),
            BlockingMode::Blocking,
        )
        .expect("a decoder on the host backend");
        decoder.set_output_order(OutputOrder::Decoding);
        let mut ready = Vec::new();
        for (idx, au) in access_units[..non_ref_au].iter().enumerate() {
            for (_, _, _, bytes) in au {
                feed_nalu(&mut decoder, idx as u64, bytes, &mut ready).expect("clean AU");
            }
            decoder.finish_access_unit().expect("finish clean AU");
            ready.extend(take_handles(&mut decoder));
        }
        let cont_pos = access_units[non_ref_au]
            .iter()
            .position(|(_, _, is_cont, _)| *is_cont)
            .expect("continuation slice");
        for (_, _, _, bytes) in &access_units[non_ref_au][..cont_pos] {
            feed_nalu(&mut decoder, non_ref_au as u64, bytes, &mut ready).expect("first slice");
        }
        decoder.finish_access_unit().expect("finish truncated non-ref picture");
        ready.extend(take_handles(&mut decoder));
        let submitted_before = decoder.backend.submitted();

        let cont_bytes = &access_units[non_ref_au][cont_pos].3;
        let err = feed_nalu(&mut decoder, non_ref_au as u64, cont_bytes, &mut ready)
            .expect_err("continuation slice of non-ref picture reports loss");
        assert!(matches!(err, DecodeError::LostReferences(_)), "{err:?}");
        assert_eq!(decoder.backend.submitted(), submitted_before);

        // Next complete picture (`first_mb_in_slice == 0`) still decodes cleanly since the
        // truncated picture was not a reference.
        ready.clear();
        for (_, _, _, bytes) in &access_units[non_ref_au + 1] {
            feed_nalu(&mut decoder, (non_ref_au + 1) as u64, bytes, &mut ready)
                .expect("next picture decodes cleanly");
        }
        decoder.finish_access_unit().expect("finish next picture");
        ready.extend(take_handles(&mut decoder));
        assert_eq!(ready.len(), 1);
        assert_eq!(ready[0].timestamp(), (non_ref_au + 1) as u64);
        assert_eq!(decoder.backend.submitted(), submitted_before + 1);
    }
}

/// After `finish_access_unit()`, a trailing H.265 slice segment with
/// `first_slice_segment_in_pic_flag == 0` (independent or dependent) must be skipped and reported
/// as `LostReferences` rather than starting a new picture in the middle.
#[test]
fn h265_continuation_slice_after_finish_access_unit_is_skipped_and_reported() {
    use crate::codec::h265::parser::Nalu;
    use crate::codec::h265::parser::NaluType;
    use crate::codec::h265::parser::Parser;
    use crate::codec::h265::parser::Pps;
    use crate::codec::h265::parser::ShortTermRefPicSet;
    use crate::codec::h265::parser::SliceHeader;
    use crate::codec::h265::parser::SliceType;
    use crate::codec::h265::synthesizer::Synthesizer;

    let video = include_bytes!("../../codec/h265/test_data/test-25fps.h265");
    let mut cursor = Cursor::new(&video[..]);
    let mut parser = Parser::default();
    let mut idr_au = Vec::new();
    while let Ok(nalu) = Nalu::next(&mut cursor) {
        match nalu.header.type_ {
            NaluType::SpsNut => drop(parser.parse_sps(&nalu).expect("SPS")),
            NaluType::PpsNut => drop(parser.parse_pps(&nalu).expect("PPS")),
            _ => (),
        }
        idr_au.push([&[0, 0, 0, 1][..], nalu.as_ref()].concat());
        if nalu.header.type_.is_idr() {
            break;
        }
    }
    let mut pps = Pps::clone(parser.get_pps(0).expect("PPS 0"));
    pps.dependent_slice_segments_enabled_flag = true;
    let mut dep_pps_nalu = Vec::new();
    Synthesizer::<'_, Pps, _>::synthesize(&pps, &mut dep_pps_nalu, true)
        .expect("synthesized H.265 PPS");
    // Replace the stream's PPS with one that enables dependent slice segments so we can test
    // both independent and dependent continuation slices.
    let pps_pos = idr_au
        .iter()
        .position(|u| ((u[4] >> 1) & 0x3f) == NaluType::PpsNut as u8)
        .expect("IDR AU contains a PPS");
    idr_au[pps_pos] = dep_pps_nalu;

    let synth = |header: &SliceHeader| {
        let mut bytes = Vec::new();
        Synthesizer::<'_, SliceHeader, _>::synthesize(
            NaluType::TrailR,
            header,
            &pps.sps,
            &pps,
            &mut bytes,
            true,
        )
        .expect("synthesized H.265 slice header");
        bytes
    };

    let mut rps =
        ShortTermRefPicSet { num_negative_pics: 1, num_delta_pocs: 1, ..Default::default() };
    rps.delta_poc_s0[0] = -1;
    rps.used_by_curr_pic_s0[0] = true;

    let first_slice_1 = SliceHeader {
        first_slice_segment_in_pic_flag: true,
        type_: SliceType::P,
        pic_order_cnt_lsb: 1,
        short_term_ref_pic_set: rps.clone(),
        num_ref_idx_active_override_flag: true,
        ..Default::default()
    };
    let indep_cont = SliceHeader {
        first_slice_segment_in_pic_flag: false,
        segment_address: 1,
        ..first_slice_1.clone()
    };
    let dep_cont = SliceHeader {
        first_slice_segment_in_pic_flag: false,
        dependent_slice_segment_flag: true,
        segment_address: 2,
        ..Default::default()
    };
    let first_slice_2 = SliceHeader {
        first_slice_segment_in_pic_flag: true,
        type_: SliceType::P,
        pic_order_cnt_lsb: 2,
        short_term_ref_pic_set: rps,
        num_ref_idx_active_override_flag: true,
        ..Default::default()
    };

    let mut decoder =
        StatelessDecoder::<H265, HostBackend>::new(HostBackend::default(), BlockingMode::Blocking)
            .expect("a decoder on the host backend");
    decoder.set_output_order(OutputOrder::Decoding);
    let mut ready = Vec::new();
    for unit in &idr_au {
        feed_nalu(&mut decoder, 0, unit, &mut ready).expect("IDR AU");
    }
    decoder.finish_access_unit().expect("finish IDR");
    ready.extend(take_handles(&mut decoder));
    assert_eq!(ready.len(), 1);

    // Feed slice 0 of picture 1, then prematurely finish the access unit.
    ready.clear();
    feed_nalu(&mut decoder, 1, &synth(&first_slice_1), &mut ready).expect("pic 1 slice 0");
    decoder.finish_access_unit().expect("finish pic 1");
    ready.extend(take_handles(&mut decoder));
    assert_eq!(ready.len(), 1);
    let submitted = decoder.backend.submitted();

    // Independent continuation slice after `finish_access_unit()` reports loss and starts nothing.
    let err = feed_nalu(&mut decoder, 1, &synth(&indep_cont), &mut ready)
        .expect_err("independent continuation slice must report loss");
    assert!(matches!(err, DecodeError::LostReferences(_)), "{err:?}");
    assert_eq!(decoder.backend.submitted(), submitted);

    // Further dependent continuation slice of the same picture is skipped without error.
    feed_nalu(&mut decoder, 1, &synth(&dep_cont), &mut ready)
        .expect("further continuation slice is skipped");
    assert_eq!(decoder.backend.submitted(), submitted);

    // Next picture (`first_slice_segment_in_pic_flag == true`) decodes cleanly.
    ready.clear();
    feed_nalu(&mut decoder, 2, &synth(&first_slice_2), &mut ready).expect("pic 2 slice 0");
    decoder.finish_access_unit().expect("finish pic 2");
    ready.extend(take_handles(&mut decoder));
    assert_eq!(ready.len(), 1);
    assert_eq!(ready[0].timestamp(), 2);
    assert_eq!(decoder.backend.submitted(), submitted + 1);

    // A dependent continuation slice arriving right after `finish_access_unit()` also reports
    // `LostReferences` (not a missing-independent-header error) and starts nothing.
    let err = feed_nalu(&mut decoder, 2, &synth(&dep_cont), &mut ready)
        .expect_err("dependent continuation slice after finish_access_unit must report loss");
    assert!(matches!(err, DecodeError::LostReferences(_)), "{err:?}");
    assert_eq!(decoder.backend.submitted(), submitted + 1);
}

/// `finish_access_unit()` on H.264 immediately releases non-reference entries from the DPB so
/// their frame handles are not pinned until the next picture arrives, while keeping references.
#[test]
fn h264_finish_access_unit_releases_non_reference_dpb_entries() {
    use crate::codec::h264::parser::Nalu;
    use crate::codec::h264::parser::NaluType;

    let stream = include_bytes!("../../codec/h264/test_data/test-25fps.h264");
    let mut cursor = Cursor::new(&stream[..]);
    let mut decoder =
        StatelessDecoder::<H264, HostBackend>::new(HostBackend::default(), BlockingMode::Blocking)
            .expect("a decoder on the host backend");
    decoder.set_output_order(OutputOrder::Decoding);

    let mut cur_au: Vec<Vec<u8>> = Vec::new();
    let mut cur_ref = false;
    let mut has_slice = false;
    let mut pic_idx = 0u64;
    let mut saw_ref = false;
    let mut saw_non_ref = false;

    while let Ok(nalu) = Nalu::next(&mut cursor) {
        let kind = nalu.header.type_;
        let slice = matches!(kind, NaluType::Slice | NaluType::SliceIdr);
        let first_mb_zero = slice && nalu.as_ref().get(1).is_some_and(|b| b & 0x80 != 0);
        if has_slice && !(slice && !first_mb_zero) {
            let mut ready = Vec::new();
            for unit in &cur_au {
                feed_nalu(&mut decoder, pic_idx, unit, &mut ready).expect("clean AU");
            }
            decoder.finish_access_unit().expect("finish AU");
            ready.extend(take_handles(&mut decoder));
            assert_eq!(ready.len(), 1);
            let strong = Rc::strong_count(&ready[0].picture);
            if cur_ref {
                assert!(strong > 1, "reference picture {pic_idx} must remain in the DPB");
                saw_ref = true;
            } else {
                assert_eq!(
                    strong, 1,
                    "non-reference picture {pic_idx} must be evicted from the DPB after finish_access_unit"
                );
                saw_non_ref = true;
            }
            pic_idx += 1;
            cur_au.clear();
            cur_ref = false;
            has_slice = false;
            if saw_ref && saw_non_ref {
                break;
            }
        }
        cur_au.push([&[0, 0, 0, 1][..], nalu.as_ref()].concat());
        if slice {
            cur_ref |= nalu.header.ref_idc != 0;
            has_slice = true;
        }
    }
    assert!(saw_ref && saw_non_ref, "stream exercised both reference and non-reference pictures");
}

/// Calling `finish_access_unit()` outside `Decoding` (`AwaitingStreamInfo`, `AwaitingFormat`,
/// `Reset`) is a safe no-op.
#[test]
fn finish_access_unit_outside_decoding_state_is_noop() {
    fn check<C>(units: &[Unit])
    where
        C: StatelessCodec,
        C::DecoderState<HostHandle, PendingPicture>: Default,
        HostBackend: StatelessDecoderBackendPicture<C, Picture = PendingPicture>,
        StatelessDecoder<C, HostBackend>: StatelessVideoDecoder<Handle = HostHandle>,
    {
        let mut decoder =
            StatelessDecoder::<C, HostBackend>::new(HostBackend::default(), BlockingMode::Blocking)
                .expect("a decoder on the host backend");
        decoder.set_output_order(OutputOrder::Decoding);

        // AwaitingStreamInfo
        decoder.finish_access_unit().expect("noop before stream info");
        assert!(take_handles(&mut decoder).is_empty());

        // Feed until AwaitingFormat (CheckEvents) without consuming the FormatChanged event.
        for unit in units {
            match decoder.decode(0, &unit.bytes, &mut || Some(HostFrame)) {
                Ok(_) => (),
                Err(DecodeError::CheckEvents) => {
                    decoder.finish_access_unit().expect("noop while awaiting format");
                    break;
                }
                Err(e) => panic!("unexpected error: {e}"),
            }
        }

        // Flush into Reset state and call finish_access_unit again.
        let _ = take_handles(&mut decoder);
        decoder.flush().expect("flush to Reset");
        decoder.finish_access_unit().expect("noop in Reset state");
        assert!(take_handles(&mut decoder).is_empty());
    }

    let h264 = h264_units(include_bytes!("../../codec/h264/test_data/64x64-I-P-B-P.h264"));
    let h265 = h265_units(include_bytes!("../../codec/h265/test_data/64x64-I-P-B-P.h265"));
    check::<H264>(&h264);
    check::<H265>(&h265);
}
