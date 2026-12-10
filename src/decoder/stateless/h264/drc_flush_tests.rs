// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! An SPS that changes the format while the decoder decodes flushes the
//! pictures decoded so far into the ready queue (`FlushingForDRC`): `decode`
//! then answers `CheckEvents` until the client has taken every one of them. Each
//! such `decode` cleared the awaiting format event, a blocking eventfd, by
//! reading it. The first read took the format change's token, and the next
//! `decode` with a picture still queued blocked on the empty counter for ever:
//! a client that offers its input again before it takes its pictures hung.
//!
//! The decoder runs on the host-only backend (`host_backend`) over
//! `64x64-I-P-B-P.h264` followed by `test-25fps.h264`, whose 320x240 SPS
//! changes the format.

use std::io::Cursor;
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

use crate::codec::h264::parser::Nalu;
use crate::codec::h264::parser::NaluType;
use crate::decoder::stateless::h264::H264;
use crate::decoder::stateless::host_backend::HostBackend;
use crate::decoder::stateless::host_backend::HostFrame;
use crate::decoder::stateless::DecodeError;
use crate::decoder::stateless::StatelessDecoder;
use crate::decoder::stateless::StatelessVideoDecoder;
use crate::decoder::BlockingMode;
use crate::decoder::DecoderEvent;
use crate::Resolution;

/// Each NAL unit of `stream` behind a four-byte start code, with its type.
fn units(stream: &[u8]) -> Vec<(NaluType, Vec<u8>)> {
    let mut cursor = Cursor::new(stream);
    let mut units = Vec::new();
    while let Ok(nalu) = Nalu::next(&mut cursor) {
        units.push((nalu.header.type_, [&[0, 0, 0, 1][..], nalu.as_ref()].concat()));
    }
    units
}

/// The events the client took: pictures out and format changes.
#[derive(Default)]
struct Taken {
    pictures: usize,
    format_changes: usize,
}

impl Taken {
    fn take(&mut self, decoder: &mut StatelessDecoder<H264, HostBackend>) {
        while let Some(event) = decoder.next_event() {
            match event {
                DecoderEvent::FrameReady(_) => self.pictures += 1,
                DecoderEvent::FormatChanged => self.format_changes += 1,
            }
        }
    }
}

/// Decode `unit` whole under `timestamp`, taking the events after each call.
fn decode_unit(
    decoder: &mut StatelessDecoder<H264, HostBackend>,
    timestamp: u64,
    unit: &[u8],
    taken: &mut Taken,
) {
    let mut consumed = 0;
    while consumed < unit.len() {
        match decoder.decode(timestamp, &unit[consumed..], &mut || Some(HostFrame)) {
            Ok(n) => consumed += n,
            Err(DecodeError::CheckEvents) => (),
            Err(e) => panic!("unit {timestamp}: {e}"),
        }
        taken.take(decoder);
    }
}

fn offer_a_format_change_again_before_taking_the_pictures() {
    let first = units(include_bytes!("../../../codec/h264/test_data/64x64-I-P-B-P.h264"));
    let second = units(include_bytes!("../../../codec/h264/test_data/test-25fps.h264"));
    let sps_at = second.iter().position(|(t, _)| *t == NaluType::Sps).expect("an SPS");
    // The second stream's parameter sets and IDR picture: every unit before its
    // first non-IDR slice.
    let picture_end = sps_at
        + second[sps_at..].iter().position(|(t, _)| *t == NaluType::Slice).expect("a P slice");

    let mut decoder =
        StatelessDecoder::<H264, HostBackend>::new(HostBackend::default(), BlockingMode::Blocking)
            .expect("a decoder on the host backend");
    let mut taken = Taken::default();
    let mut timestamp = 0;
    for (_, unit) in first.iter().chain(&second[..sps_at]) {
        decode_unit(&mut decoder, timestamp, unit, &mut taken);
        timestamp += 1;
    }
    let first_pictures = taken.pictures;
    assert_eq!(taken.format_changes, 1, "the first stream's format");

    // The SPS that changes the format flushes the 64x64 pictures still held into
    // the ready queue, and the decoder waits for the client to take them.
    let sps = &second[sps_at].1;
    assert!(matches!(
        decoder.decode(timestamp, sps, &mut || Some(HostFrame)),
        Err(DecodeError::CheckEvents)
    ));
    assert!(!decoder.ready_queue.queue.is_empty(), "the flush queued a picture");

    // Offered again with the pictures still queued, twice: the decoder answers
    // `CheckEvents` each time, without blocking.
    for attempt in 1..=2 {
        assert!(
            matches!(
                decoder.decode(timestamp, sps, &mut || Some(HostFrame)),
                Err(DecodeError::CheckEvents)
            ),
            "attempt {attempt} with a picture queued"
        );
    }

    // Once the client takes the pictures, the stream goes on at its new format.
    taken.take(&mut decoder);
    assert!(taken.pictures > first_pictures, "the flushed pictures come out");
    let flushed = taken.pictures;
    for (_, unit) in &second[sps_at..picture_end] {
        decode_unit(&mut decoder, timestamp, unit, &mut taken);
        timestamp += 1;
    }
    decoder.flush().expect("flush");
    taken.take(&mut decoder);
    assert_eq!(taken.format_changes, 2, "the second stream's format");
    assert_eq!(taken.pictures, flushed + 1, "the 320x240 IDR picture comes out");
    assert_eq!(
        decoder.stream_info().map(|info| info.coded_resolution),
        Some(Resolution { width: 320, height: 240 })
    );
}

#[test]
fn decode_answers_check_events_until_the_pictures_before_a_format_change_are_taken() {
    // A regression blocks a `decode` for ever: run the decoder on a thread of its
    // own, so that the test fails instead of hanging the run.
    let (done, finished) = mpsc::channel();
    let decoding = thread::spawn(move || {
        offer_a_format_change_again_before_taking_the_pictures();
        let _ = done.send(());
    });
    match finished.recv_timeout(Duration::from_secs(10)) {
        Ok(()) => decoding.join().expect("the decoding thread"),
        // The thread panicked: rethrow its panic.
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            std::panic::resume_unwind(decoding.join().expect_err("a panic"))
        }
        Err(mpsc::RecvTimeoutError::Timeout) => {
            panic!("a decode blocked with the flushed pictures queued")
        }
    }
}
