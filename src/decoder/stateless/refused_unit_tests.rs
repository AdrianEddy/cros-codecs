// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! A unit whose sizes run past its end costs an error, not the decoder: `decode` returns
//! [`DecodeError::ParseFrameError`], where it panicked and took the client's thread with it, and
//! the same decoder decodes the stream from the next key frame on.
//!
//! The decoders run on the host-only backend (`host_backend`). Streams: the first units of
//! `test-25fps.av1.ivf` and `test-25fps.vp9`, which start with a key frame.

use crate::bitstream_utils::IvfIterator;
use crate::decoder::stateless::av1::Av1;
use crate::decoder::stateless::host_backend::HostBackend;
use crate::decoder::stateless::host_backend::HostFrame;
use crate::decoder::stateless::host_backend::HostHandle;
use crate::decoder::stateless::host_backend::PendingPicture;
use crate::decoder::stateless::vp9::Vp9;
use crate::decoder::stateless::DecodeError;
use crate::decoder::stateless::StatelessCodec;
use crate::decoder::stateless::StatelessDecoder;
use crate::decoder::stateless::StatelessDecoderBackendPicture;
use crate::decoder::stateless::StatelessVideoDecoder;
use crate::decoder::BlockingMode;
use crate::decoder::DecoderEvent;

fn first_units(stream: &[u8]) -> Vec<Vec<u8>> {
    IvfIterator::new(stream).take(5).map(<[u8]>::to_vec).collect()
}

/// Decode `unit` to its end or to an error, and count the pictures that come out.
fn decode_unit<C>(
    decoder: &mut StatelessDecoder<C, HostBackend>,
    unit: &[u8],
) -> (usize, Result<(), DecodeError>)
where
    C: StatelessCodec,
    HostBackend: StatelessDecoderBackendPicture<C, Picture = PendingPicture>,
    StatelessDecoder<C, HostBackend>: StatelessVideoDecoder<Handle = HostHandle>,
{
    let (mut consumed, mut pictures) = (0, 0);
    while consumed < unit.len() {
        match decoder.decode(0, &unit[consumed..], &mut || Some(HostFrame)) {
            Ok(n) => consumed += n,
            Err(DecodeError::CheckEvents) => (),
            Err(e) => return (pictures, Err(e)),
        }
        while let Some(event) = decoder.next_event() {
            pictures += usize::from(matches!(event, DecoderEvent::FrameReady(_)));
        }
    }
    (pictures, Ok(()))
}

/// `units`, a stream of a shown picture a unit, decodes; `damaged` is refused; `units` decodes again.
fn assert_refused_and_recovers<C>(units: &[Vec<u8>], damaged: &[u8])
where
    C: StatelessCodec,
    C::DecoderState<HostHandle, PendingPicture>: Default,
    HostBackend: StatelessDecoderBackendPicture<C, Picture = PendingPicture>,
    StatelessDecoder<C, HostBackend>: StatelessVideoDecoder<Handle = HostHandle>,
{
    let mut decoder =
        StatelessDecoder::<C, HostBackend>::new(HostBackend::default(), BlockingMode::Blocking)
            .expect("a decoder on the host backend");
    for round in 0..2 {
        for (at, unit) in units.iter().enumerate() {
            let (pictures, decoded) = decode_unit(&mut decoder, unit);
            assert!(decoded.is_ok(), "round {round}, unit {at}: {decoded:?}");
            assert_eq!(pictures, 1, "round {round}, unit {at}");
        }
        let (pictures, refused) = decode_unit(&mut decoder, damaged);
        assert!(matches!(refused, Err(DecodeError::ParseFrameError(_))), "{refused:?}");
        assert_eq!(pictures, 0);
    }
}

#[test]
fn an_av1_unit_cut_short_is_refused() {
    let units = first_units(include_bytes!("../../codec/av1/test_data/test-25fps.av1.ivf"));
    let cut = &units[3][..units[3].len() / 2];
    assert_refused_and_recovers::<Av1>(&units, cut);
}

#[test]
fn a_vp9_superframe_longer_than_its_chunk_is_refused() {
    let units = first_units(include_bytes!("../../codec/vp9/test_data/test-25fps.vp9"));
    // An index of one frame, twice as long as the frame there is.
    let marker = 0b1101_1000;
    let size = 2 * units[3].len() as u32;
    let chunk = [&units[3][..], &[marker], &size.to_le_bytes(), &[marker]].concat();
    assert_refused_and_recovers::<Vp9>(&units, &chunk);
}
