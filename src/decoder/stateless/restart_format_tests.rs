// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! The format a decoder decodes under once it was flushed and restarts at a key frame, with the
//! container's parameter sets in front of it, as a seek does.
//!
//! - AV1: a file states a sequence header in its `av1C` box and another in the stream, which may
//!   differ (an encoder states tools and levels it settles on later). The one next to the frame
//!   holds. The decoder compared it with the sequence before the flush, not with the `av1C` one it
//!   had just taken and still awaited the client's confirmation of, found nothing new, and decoded
//!   the frame under the `av1C` one.
//! - H.264: a decoder flushed before it saw any stream (a seek right after a file was opened)
//!   negotiates the format at its first picture. Confirming it left the decoder waiting for an IDR
//!   picture, so a stream entered at a recovery point decoded nothing up to the next one.
//!
//! On the host-only backend (`host_backend`), which decodes nothing.

use std::io::Cursor;

use crate::bitstream_utils::IvfIterator;
use crate::codec::h264::parser::Nalu;
use crate::codec::h264::parser::NaluType;
use crate::decoder::stateless::av1::Av1;
use crate::decoder::stateless::h264::H264;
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
use crate::decoder::DecoderEvent;
use crate::Resolution;

/// Decode `unit` whole, taking the events only when the decoder asks for it: how many pictures came
/// out.
fn decode<C>(decoder: &mut StatelessDecoder<C, HostBackend>, unit: &[u8]) -> usize
where
    C: StatelessCodec,
    HostBackend: StatelessDecoderBackendPicture<C, Picture = PendingPicture>,
    StatelessDecoder<C, HostBackend>: StatelessVideoDecoder<Handle = HostHandle>,
{
    let (mut consumed, mut pictures) = (0, 0);
    while consumed < unit.len() {
        match decoder.decode(0, &unit[consumed..], &mut || Some(HostFrame)) {
            Ok(n) => consumed += n,
            Err(DecodeError::CheckEvents) => pictures += take_pictures(decoder),
            Err(e) => panic!("{e}"),
        }
    }
    pictures
}

fn take_pictures<C>(decoder: &mut StatelessDecoder<C, HostBackend>) -> usize
where
    C: StatelessCodec,
    HostBackend: StatelessDecoderBackendPicture<C, Picture = PendingPicture>,
    StatelessDecoder<C, HostBackend>: StatelessVideoDecoder<Handle = HostHandle>,
{
    std::iter::from_fn(|| decoder.next_event())
        .filter(|event| matches!(event, DecoderEvent::FrameReady(_)))
        .count()
}

#[test]
fn an_av1_key_frame_after_a_flush_decodes_under_the_sequence_header_next_to_it() {
    let stream = include_bytes!("../../codec/av1/test_data/test-25fps.av1.ivf");
    let key_frame = IvfIterator::new(stream).next().expect("a key frame");
    // The unit's temporal delimiter (2 bytes), then its sequence header OBU: a header byte, a size
    // byte and 11 bytes. The container's states a picture one sample narrower: the last bit of
    // `max_frame_width_minus_1` is bit 45.
    let mut container = key_frame[2..15].to_vec();
    assert_eq!(container[..2], [0x0a, 11], "the sequence header OBU");
    container[2 + 5] ^= 0x04;

    let mut decoder =
        StatelessDecoder::<Av1, HostBackend>::new(HostBackend::default(), BlockingMode::Blocking)
            .expect("a decoder on the host backend");
    for start in ["the first", "the one after a flush"] {
        let mut pictures = decode(&mut decoder, &container);
        pictures += decode(&mut decoder, key_frame);
        decoder.flush().expect("flush");
        pictures += take_pictures(&mut decoder);
        assert_eq!(pictures, 1, "{start}: the key frame comes out");
        assert_eq!(
            decoder.stream_info().map(|info| info.coded_resolution),
            Some(Resolution { width: 320, height: 240 }),
            "{start}: the size the sequence header next to the key frame states"
        );
    }
}

#[test]
fn an_h264_decoder_flushed_before_any_stream_decodes_from_a_recovery_point() {
    let stream = include_bytes!("../../codec/h264/test_data/64x64-open-gop.h264");
    let mut cursor = Cursor::new(&stream[..]);
    let mut units = Vec::new();
    while let Ok(nalu) = Nalu::next(&mut cursor) {
        units.push((nalu.header.type_, [&[0, 0, 0, 1][..], nalu.as_ref()].concat()));
    }
    // The second SPS starts the second key frame, a recovery point.
    let is_sps = |(kind, _): &(NaluType, Vec<u8>)| *kind == NaluType::Sps;
    let entry = 1 + units[1..].iter().position(is_sps).expect("a second SPS");
    let slices = units[entry..].iter().filter(|(kind, _)| *kind == NaluType::Slice).count();
    assert!(units[entry..].iter().all(|(kind, _)| *kind != NaluType::SliceIdr), "no IDR picture");

    let mut decoder =
        StatelessDecoder::<H264, HostBackend>::new(HostBackend::default(), BlockingMode::Blocking)
            .expect("a decoder on the host backend");
    decoder.flush().expect("a flush before any stream");
    let mut pictures = 0;
    for (_, unit) in &units[entry..] {
        pictures += decode(&mut decoder, unit);
        pictures += take_pictures(&mut decoder);
    }
    decoder.flush().expect("flush");
    pictures += take_pictures(&mut decoder);
    assert_eq!(pictures, slices, "every picture from the recovery point on comes out");
}
