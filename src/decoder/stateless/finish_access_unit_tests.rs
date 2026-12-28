// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! A client that finishes each access unit has its picture before it feeds the next: one picture
//! a unit, in decoding order, whatever the stream says of its reordering, and the references of
//! the pictures after it stay. Without it the same units output nothing until a later one shows
//! the picture whole, which is what the first assertion pins.
//!
//! H.264 and H.265 on the host-only backend (`host_backend`), fed one NAL unit at a time.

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

/// Feed `units` one access unit at a time and answer the pictures ready after each, with the unit
/// finished or not.
fn pictures_after_each_unit<C>(units: &[Unit], finish: bool) -> Vec<Vec<u64>>
where
    C: StatelessCodec,
    C::DecoderState<HostHandle, PendingPicture>: Default,
    HostBackend: StatelessDecoderBackendPicture<C, Picture = PendingPicture>,
    StatelessDecoder<C, HostBackend>: StatelessVideoDecoder<Handle = HostHandle>,
{
    let mut decoder =
        StatelessDecoder::<C, HostBackend>::new(HostBackend::default(), BlockingMode::Blocking)
            .expect("a decoder on the host backend");
    let mut after_each = Vec::new();
    for access_unit in units.chunk_by(|a, b| a.picture == b.picture) {
        let mut ready = Vec::new();
        for unit in access_unit {
            let mut consumed = 0;
            while consumed < unit.bytes.len() {
                match decoder.decode(unit.picture, &unit.bytes[consumed..], &mut || Some(HostFrame))
                {
                    Ok(n) => consumed += n,
                    Err(DecodeError::CheckEvents) => (),
                    Err(e) => panic!("picture {}: {e}", unit.picture),
                }
                ready.extend(take_pictures(&mut decoder));
            }
        }
        if finish {
            decoder.finish_access_unit().expect("the unit is whole");
            ready.extend(take_pictures(&mut decoder));
        }
        after_each.push(ready);
    }
    after_each
}

fn each_finished_unit_outputs_its_picture<C>(units: &[Unit])
where
    C: StatelessCodec,
    C::DecoderState<HostHandle, PendingPicture>: Default,
    HostBackend: StatelessDecoderBackendPicture<C, Picture = PendingPicture>,
    StatelessDecoder<C, HostBackend>: StatelessVideoDecoder<Handle = HostHandle>,
{
    let unfinished = pictures_after_each_unit::<C>(units, false);
    assert!(unfinished[0].is_empty(), "an unfinished unit's picture is not whole yet");
    let slices = units.iter().filter(|unit| unit.slice).count() as u64;
    let finished = pictures_after_each_unit::<C>(units, true);
    assert_eq!(finished, (0..slices).map(|picture| vec![picture]).collect::<Vec<_>>());
}

#[test]
fn a_finished_h264_unit_outputs_its_picture() {
    let units = h264_units(include_bytes!("../../codec/h264/test_data/64x64-I-P-B-P.h264"));
    assert!(units[..3].iter().any(|unit| unit.idr));
    each_finished_unit_outputs_its_picture::<H264>(&units);
}

#[test]
fn a_finished_h265_unit_outputs_its_picture() {
    let units = h265_units(include_bytes!("../../codec/h265/test_data/64x64-I-P-B-P.h265"));
    each_finished_unit_outputs_its_picture::<H265>(&units);
}
