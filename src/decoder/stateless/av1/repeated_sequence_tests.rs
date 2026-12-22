// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! A sequence header repeated within a coded video sequence starts no new one, though it comes in
//! an OBU of another layer or with other operating_parameters_info() (7.5): the frames after it go
//! on, where after a format change the decoder waits for a key frame.
//!
//! On the host-only backend (`host_backend`), which decodes nothing.

use crate::codec::av1::test_streams::low_overhead;
use crate::codec::av1::test_streams::Frame;
use crate::codec::av1::test_streams::Sequence;
use crate::codec::av1::test_streams::TestObu;
use crate::decoder::stateless::av1::Av1;
use crate::decoder::stateless::host_backend::decode_units;

/// The units that show a picture: one with a key frame, one with an inter frame, then an inter
/// frame after `repeated`.
fn shown(sequence: &Sequence, repeated: TestObu) -> Vec<u64> {
    let inter = || sequence.frame(&Frame { buffer_removal_times: vec![1], ..Frame::shown_inter() });
    let td = TestObu::temporal_delimiter;
    let units = [
        low_overhead(&[td(), sequence.header(), sequence.frame(&Frame::shown_key())]),
        low_overhead(&[td(), inter()]),
        low_overhead(&[td(), repeated, inter()]),
    ];
    decode_units::<Av1>(&units).iter().map(|handle| handle.timestamp).collect()
}

#[test]
fn a_repeated_sequence_header_goes_on_with_the_sequence() {
    let sequence = Sequence { timing: Some(false), ..Default::default() };
    assert_eq!(shown(&sequence, sequence.header()), [0, 1, 2]);
    assert_eq!(shown(&sequence, sequence.header().in_layer(1, 0)), [0, 1, 2]);
    let operating_parameters = Sequence { low_delay: true, ..sequence.clone() };
    assert_eq!(shown(&sequence, operating_parameters.header()), [0, 1, 2]);

    // Anything else is a new sequence, which starts at a key frame.
    let ticks = Sequence { timing: Some(true), ..sequence.clone() };
    let layers = Sequence { operating_points: vec![0x101], ..sequence.clone() };
    for other in [ticks, layers] {
        assert_eq!(shown(&sequence, other.header()), [0, 1]);
    }
}
