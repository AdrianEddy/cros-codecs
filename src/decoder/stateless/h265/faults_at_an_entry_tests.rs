// Copyright 2027 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! Faults where a stream can be entered: an IDR picture is decoded whatever became of the picture
//! before it, and one that is lost is not forgotten, also where it was to begin a new format.
//!
//! On the host-only backend (`host_backend`), which decodes nothing.

use std::io::Cursor;

use crate::codec::h265::parser::Nalu;
use crate::codec::h265::parser::NaluType;
use crate::decoder::stateless::h265::H265;
use crate::decoder::stateless::host_backend::HostBackend;
use crate::decoder::stateless::host_backend::HostFrame;
use crate::decoder::stateless::DecodeError;
use crate::decoder::stateless::StatelessDecoder;
use crate::decoder::stateless::StatelessVideoDecoder;
use crate::decoder::BlockingMode;
use crate::decoder::DecodedHandle;
use crate::decoder::DecoderEvent;

const SMALL: &[u8] = include_bytes!("../../../codec/h265/test_data/64x64-I-P.h265");
const LARGE: &[u8] = include_bytes!("../../../codec/h265/test_data/test-25fps.h265");

/// The NAL units of `stream` up to its slice number `slices`.
fn units(stream: &[u8], slices: usize) -> Vec<(NaluType, Vec<u8>)> {
    let mut cursor = Cursor::new(stream);
    let (mut units, mut seen) = (Vec::new(), 0);
    while seen < slices {
        let Ok(nalu) = Nalu::next(&mut cursor) else { break };
        let kind = nalu.header.type_;
        seen += usize::from(kind < NaluType::VpsNut);
        units.push((kind, [&[0, 0, 0, 1][..], nalu.as_ref()].concat()));
    }
    units
}

struct Player {
    decoder: StatelessDecoder<H265, HostBackend>,
    /// The time of each picture that came out, and how many references it misses.
    shown: Vec<(u64, usize)>,
}

impl Player {
    fn new() -> Self {
        let decoder =
            StatelessDecoder::new(HostBackend::default(), BlockingMode::Blocking).unwrap();
        Self { decoder, shown: Vec::new() }
    }

    fn take(&mut self) {
        while let Some(event) = self.decoder.next_event() {
            if let DecoderEvent::FrameReady(handle) = event {
                let missing = handle.picture.hevc_missing_pocs.len();
                self.shown.push((handle.timestamp(), missing));
            }
        }
    }

    fn feed(&mut self, time: u64, unit: &[u8]) -> Result<(), DecodeError> {
        loop {
            let decoded = self.decoder.decode(time, unit, &mut || Some(HostFrame));
            self.take();
            match decoded {
                Err(DecodeError::CheckEvents) => (),
                decoded => return decoded.map(|_| ()),
            }
        }
    }

    fn flush(&mut self) -> Result<(), DecodeError> {
        let flushed = self.decoder.flush();
        self.take();
        flushed
    }
}

/// Each picture says itself which references it misses, so nothing has to be kept of the lost one.
#[test]
fn a_lost_first_picture_of_a_new_format_is_missed_by_the_next() {
    let mut player = Player::new();
    for (_, unit) in units(LARGE, 1) {
        player.feed(0, &unit).unwrap();
    }
    for (kind, unit) in units(SMALL, 2) {
        if kind.is_idr() {
            // Nothing of its header but the first byte.
            player.feed(1, &unit[..7]).unwrap_err();
        } else {
            player.feed(2, &unit).unwrap();
        }
    }
    player.flush().unwrap();
    assert_eq!(player.shown, [(0, 0), (2, 1)], "the second one misses a reference");
}

/// The client hears of the picture that failed with the unit that showed it, which is taken.
#[test]
fn an_idr_picture_behind_a_failed_one_is_decoded() {
    for (stream, what) in [(SMALL, "the same format"), (LARGE, "another one")] {
        let mut player = Player::new();
        for (_, unit) in units(SMALL, 1) {
            player.feed(0, &unit).unwrap();
        }
        player.decoder.backend.fail_next_submit();
        let mut heard = 0;
        for (_, unit) in units(stream, 1) {
            heard += usize::from(player.feed(1, &unit).is_err());
        }
        player.flush().unwrap();
        assert_eq!((heard, &player.shown[..]), (1, &[(1, 0)][..]), "{what}");
    }
}
