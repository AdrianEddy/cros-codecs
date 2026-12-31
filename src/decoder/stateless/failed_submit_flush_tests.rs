// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! A flush whose pending picture's submit fails leaves the rest of the flush to the next one,
//! which drains the pictures the DPB held and resets the decoder, as the first would have had
//! the submit gone through. The failed submit already took the picture, so the next flush makes
//! no backend call for it and never outputs it. A client that flushes again after such a fault on
//! the picture alone (the end of a stream, a seek that discards the picture) relies on this:
//! oxivideo's VA-API lane does, at its end-of-stream drain and at a seek.
//!
//! H.264 and H.265, each on the host-only backend (`host_backend`), which decodes nothing,
//! numbers the pictures it is asked for and fails one submit when asked, fed one NAL unit at a
//! time: `64x64-I-P-B-P-high.h264` and `64x64-I-P-B-P.h265`, whose last picture is still pending when
//! the flush comes, with pictures before it held in the DPB.

use std::io::Cursor;

use crate::decoder::stateless::h264::H264;
use crate::decoder::stateless::h265::H265;
use crate::decoder::stateless::host_backend::HostBackend;
use crate::decoder::stateless::host_backend::HostFrame;
use crate::decoder::stateless::host_backend::HostHandle;
use crate::decoder::stateless::host_backend::PendingPicture;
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

/// Take every picture `decoder` holds ready: their timestamps, in output order.
fn take_pictures<C>(decoder: &mut StatelessDecoder<C, HostBackend>) -> Vec<u64>
where
    C: StatelessCodec,
    HostBackend: StatelessDecoderBackendPicture<C, Picture = PendingPicture>,
    StatelessDecoder<C, HostBackend>: StatelessVideoDecoder<Handle = HostHandle>,
{
    let mut pictures = Vec::new();
    while let Some(event) = decoder.next_event() {
        match event {
            DecoderEvent::FrameReady(handle) => pictures.push(handle.timestamp()),
            DecoderEvent::FormatChanged => (),
        }
    }
    pictures
}

/// Feed each unit of `units` under its picture's timestamp (`base` plus its picture), one NAL
/// unit per call, taking the pictures it outputs into `outputs`.
fn feed<'a, C>(
    decoder: &mut StatelessDecoder<C, HostBackend>,
    base: u64,
    units: impl IntoIterator<Item = &'a Unit>,
    outputs: &mut Vec<u64>,
) where
    C: StatelessCodec,
    HostBackend: StatelessDecoderBackendPicture<C, Picture = PendingPicture>,
    StatelessDecoder<C, HostBackend>: StatelessVideoDecoder<Handle = HostHandle>,
{
    for unit in units {
        let mut consumed = 0;
        while consumed < unit.bytes.len() {
            match decoder
                .decode(base + unit.picture, &unit.bytes[consumed..], &mut || Some(HostFrame))
            {
                Ok(n) => consumed += n,
                Err(DecodeError::CheckEvents) => (),
                Err(e) => panic!("picture {}: {e}", unit.picture),
            }
            outputs.extend(take_pictures(decoder));
        }
    }
}

fn new_decoder<C>() -> StatelessDecoder<C, HostBackend>
where
    C: StatelessCodec,
    C::DecoderState<HostHandle, PendingPicture>: Default,
    HostBackend: StatelessDecoderBackendPicture<C, Picture = PendingPicture>,
{
    StatelessDecoder::<C, HostBackend>::new(HostBackend::default(), BlockingMode::Blocking)
        .expect("a decoder on the host backend")
}

/// The stream `units` decoded whole, its last picture still pending at the flush, whose submit
/// fails: that flush fails and outputs nothing; the next one drains every picture the DPB held,
/// in the order a decode with no fault outputs them, the failed picture never among them, and
/// resets the decoder: with no backend call, and a picture after it decodes only from an IDR
/// picture on, as after any flush.
fn a_flush_after_a_failed_submit_drains_and_resets<C>(units: &[Unit])
where
    C: StatelessCodec,
    C::DecoderState<HostHandle, PendingPicture>: Default,
    HostBackend: StatelessDecoderBackendPicture<C, Picture = PendingPicture>,
    StatelessDecoder<C, HostBackend>: StatelessVideoDecoder<Handle = HostHandle>,
{
    let last = units.iter().filter(|u| u.slice).map(|u| u.picture).max().expect("a picture");
    assert!(last >= 2, "the stream codes pictures before its last");

    // The order a decode with no fault outputs the stream's pictures in.
    let mut clean = new_decoder::<C>();
    let mut clean_order = Vec::new();
    feed(&mut clean, 0, units, &mut clean_order);
    clean.flush().expect("a flush with no fault");
    clean_order.extend(take_pictures(&mut clean));
    assert_eq!(clean_order.len() as u64, last + 1, "every picture comes out of a clean decode");

    let mut decoder = new_decoder::<C>();
    let mut outputs = Vec::new();
    feed(&mut decoder, 0, units, &mut outputs);
    assert!(!outputs.contains(&last), "the last picture is still pending");
    let held: Vec<u64> =
        clean_order.iter().copied().filter(|p| *p != last && !outputs.contains(p)).collect();
    assert!(!held.is_empty(), "the DPB holds pictures the flush must drain");
    let submitted = decoder.backend.submitted();
    eprintln!("clean output order {clean_order:?}; out before the flush {outputs:?}; held {held:?}; pending {last}");

    decoder.backend.fail_next_submit();
    decoder.flush().expect_err("the flush whose pending picture's submit fails");
    assert_eq!(take_pictures(&mut decoder), Vec::<u64>::new(), "the failed flush drains nothing");
    assert_eq!(decoder.backend.submitted(), submitted, "the failed picture was not decoded");

    decoder.flush().expect("the flush after the failed one");
    assert_eq!(decoder.backend.submitted(), submitted, "the second flush submits nothing");
    outputs.extend(take_pictures(&mut decoder));
    let expected: Vec<u64> = clean_order.iter().copied().filter(|p| *p != last).collect();
    assert_eq!(outputs, expected, "every picture but the failed one, in the clean decode's order");

    // Reset: a picture that is not an IDR picture decodes nothing, the next IDR picture does.
    let base = 100;
    let inter: Vec<&Unit> = units.iter().filter(|u| u.slice && !u.idr).take(1).collect();
    let key: Vec<&Unit> = units.iter().filter(|u| u.slice && u.idr).take(1).collect();
    assert_eq!((inter.len(), key.len()), (1, 1), "the stream has an IDR picture and another");
    let mut after = Vec::new();
    feed(&mut decoder, base, inter, &mut after);
    decoder.flush().expect("a flush of nothing decoded");
    after.extend(take_pictures(&mut decoder));
    assert_eq!(after, Vec::<u64>::new(), "a reset decoder decodes no picture before an IDR one");
    assert_eq!(decoder.backend.submitted(), submitted, "nothing decoded before the IDR picture");
    feed(&mut decoder, base, key.iter().copied(), &mut after);
    decoder.flush().expect("a flush after the IDR picture");
    after.extend(take_pictures(&mut decoder));
    assert_eq!(after, vec![base + key[0].picture], "the IDR picture decodes and comes out");
    assert_eq!(decoder.backend.submitted(), submitted + 1);
}

#[test]
fn an_h264_flush_after_a_failed_submit_drains_and_resets() {
    let units = h264_units(include_bytes!("../../codec/h264/test_data/64x64-I-P-B-P-high.h264"));
    a_flush_after_a_failed_submit_drains_and_resets::<H264>(&units);
}

#[test]
fn an_h265_flush_after_a_failed_submit_drains_and_resets() {
    let units = h265_units(include_bytes!("../../codec/h265/test_data/64x64-I-P-B-P.h265"));
    a_flush_after_a_failed_submit_drains_and_resets::<H265>(&units);
}
