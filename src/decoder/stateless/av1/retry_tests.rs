// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! An OBU the decoder could not take yet, short of an output buffer or awaiting the client's word
//! on a format, comes again, and is read as if for the first time: the pictures are those of a
//! decode that never ran short.
//!
//! On the host-only backend (`host_backend`), which decodes nothing.

use crate::codec::av1::test_streams::length_delimited;
use crate::codec::av1::test_streams::low_overhead;
use crate::codec::av1::test_streams::Frame;
use crate::codec::av1::test_streams::Sequence;
use crate::codec::av1::test_streams::TestObu;
use crate::codec::av1::test_streams::INTER_FRAME;
use crate::codec::av1::test_streams::PRIMARY_REF_NONE;
use crate::decoder::stateless::av1::Av1;
use crate::decoder::stateless::host_backend::HostBackend;
use crate::decoder::stateless::host_backend::HostFrame;
use crate::decoder::stateless::DecodeError;
use crate::decoder::stateless::StatelessDecoder;
use crate::decoder::stateless::StatelessVideoDecoder;
use crate::decoder::BlockingMode;
use crate::decoder::DecoderEvent;

/// A picture shown: its timestamp, its number, and those of its references.
type Shown = (u64, usize, Vec<Option<usize>>);

/// Decode `units`, unit `i` under timestamp `i`. `short`: without a buffer for any OBU the first
/// time it comes. Returns the pictures shown, and how often a buffer was missing.
fn decode(units: &[Vec<u8>], short: bool) -> (Vec<Shown>, usize) {
    let mut decoder =
        StatelessDecoder::<Av1, HostBackend>::new(HostBackend::default(), BlockingMode::Blocking)
            .expect("a decoder on the host backend");
    let (mut shown, mut missing) = (vec![], 0);
    for (timestamp, unit) in (0..).zip(units) {
        let (mut at, mut buffer) = (0, !short);
        while at < unit.len() {
            match decoder.decode(timestamp, &unit[at..], &mut || buffer.then_some(HostFrame)) {
                Ok(n) => (at, buffer) = (at + n, !short),
                Err(DecodeError::NotEnoughOutputBuffers(_)) if !buffer => {
                    (missing, buffer) = (missing + 1, true)
                }
                Err(DecodeError::CheckEvents) => (),
                Err(e) => panic!("unit {timestamp} at {at}, short {short}: {e}"),
            }
            while let Some(event) = decoder.next_event() {
                let DecoderEvent::FrameReady(handle) = event else { continue };
                let references = handle.picture.references.iter();
                let references = references.map(|r| r.as_ref().map(|r| r.index)).collect();
                shown.push((handle.timestamp, handle.picture.index, references));
            }
        }
    }
    (shown, missing)
}

/// The OBUs of a stream with frame ids: a shown key frame, then inter frames, each predicted from
/// the frame before it, which is in slot 0.
fn units(sequence: &Sequence, as_frame_obus: bool) -> Vec<Vec<TestObu>> {
    (0..6)
        .map(|n| {
            let frame = match n {
                0 => Frame { id: 7, ..Frame::shown_key() },
                _ => Frame {
                    frame_type: INTER_FRAME,
                    show_frame: true,
                    id: 7 + n,
                    order_hint: n,
                    primary_ref_frame: if n % 2 == 0 { 0 } else { PRIMARY_REF_NONE },
                    refresh_frame_flags: 1,
                    ref_ids: [7 + n - 1; 7],
                    ..Default::default()
                },
            };
            let mut obus = vec![TestObu::temporal_delimiter()];
            if n % 3 == 0 {
                obus.push(sequence.header());
            }
            match as_frame_obus {
                true => obus.push(sequence.frame(&frame)),
                false => {
                    obus.push(sequence.frame_header(&frame));
                    obus.push(sequence.tile_group_of(0..=0));
                    obus.push(sequence.tile_group_of(1..=1));
                }
            }
            obus
        })
        .collect()
}

#[test]
fn a_frame_short_of_a_buffer_is_decoded_when_it_comes_again() {
    let expected: Vec<Shown> =
        (0..6).map(|n| (n as u64, n, if n == 0 { vec![] } else { vec![Some(n - 1); 7] })).collect();
    for as_frame_obus in [true, false] {
        let sequence = Sequence {
            frame_ids: Some((2, 0)),
            order_hint_bits: 5,
            two_tiles: true,
            ..Default::default()
        };
        for format in ["low-overhead", "length-delimited"] {
            let write = |unit: Vec<TestObu>| match format {
                "low-overhead" => low_overhead(&unit),
                _ => length_delimited(&[&unit]),
            };
            let units: Vec<_> = units(&sequence, as_frame_obus).into_iter().map(write).collect();
            let what = format!("{format}, frame OBUs: {as_frame_obus}");
            assert_eq!(decode(&units, false), (expected.clone(), 0), "{what}");
            assert_eq!(decode(&units, true), (expected.clone(), 6), "{what}, short");
        }
    }
}
