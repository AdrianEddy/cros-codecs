// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! The decoder decodes a stream's base layer: it drops the NAL units of every other layer (a
//! `nuh_layer_id` other than 0: MV-HEVC's other views, an alpha layer), as 7.4.2.2 has a decoder
//! of the Annex A profiles do. Their pictures decoded as the base layer's, and their parameter
//! sets, which share its identifiers, replaced its own.
//!
//! Streams, on the host-only backend: the pictures `forget_stream_tests` decodes.

use crate::decoder::stateless::h265::forget_stream_tests::decode;
use crate::decoder::stateless::h265::forget_stream_tests::new_decoder;
use crate::decoder::stateless::h265::forget_stream_tests::picture;
use crate::decoder::stateless::h265::forget_stream_tests::Outputs;
use crate::decoder::stateless::h265::forget_stream_tests::STILL;
use crate::decoder::stateless::h265::forget_stream_tests::VIDEO;
use crate::decoder::stateless::StatelessVideoDecoder;
use crate::Resolution;

/// `unit`, a NAL unit behind a four-byte start code, in the layer `nuh_layer_id`.
fn in_layer(unit: &[u8], nuh_layer_id: u8) -> Vec<u8> {
    let mut unit = unit.to_vec();
    unit[4] = (unit[4] & 0xfe) | (nuh_layer_id >> 5);
    unit[5] = (nuh_layer_id << 3) | (unit[5] & 0x07);
    unit
}

/// Each access unit holds a picture of the base layer and, in two other layers, the same picture
/// and an end of sequence: the base layer's pictures alone are output, in one sequence.
#[test]
fn pictures_of_other_layers_are_dropped() {
    let mut decoder = new_decoder();
    let mut outputs = Outputs::default();
    let base = picture(VIDEO, 0, &[]);
    let mut units = base.clone();
    for layer in [1, 62] {
        units.extend(base.iter().map(|unit| in_layer(unit, layer)));
        units.push(in_layer(&[0, 0, 0, 1, 36 << 1, 1], layer)); // EOS_NUT
    }
    for timestamp in 0..2 {
        decode(&mut decoder, timestamp, &units, &mut outputs).expect("the access unit");
    }
    assert_eq!(outputs, Outputs { pictures: vec![0, 1], sequences: 1 });
}

/// A parameter set of another layer leaves the base layer's of the same identifier in place, before
/// the base layer's first picture as after it.
#[test]
fn parameter_sets_of_other_layers_leave_the_base_layer_s_in_place() {
    let mut decoder = new_decoder();
    let mut outputs = Outputs::default();
    let mut base = picture(VIDEO, 0, &[]);
    let slice = base.pop().expect("the picture's slice");
    let other: Vec<_> = picture(STILL, 0, &[]).iter().map(|unit| in_layer(unit, 1)).collect();

    let first = [&other[..], &base[..], &other[..], &[slice.clone()][..]].concat();
    decode(&mut decoder, 0, &first, &mut outputs).expect("the first access unit");
    let second = [&other[..], &[slice][..]].concat();
    decode(&mut decoder, 1, &second, &mut outputs).expect("the second access unit");

    assert_eq!(outputs, Outputs { pictures: vec![0, 1], sequences: 1 });
    let negotiated = decoder.stream_info().expect("a sequence").coded_resolution;
    assert_eq!(negotiated, Resolution { width: 320, height: 240 });
}

/// After a flush the decoder resumes at the base layer's next IDR picture, not at another layer's
/// beside a base layer picture that isn't one.
#[test]
fn an_idr_picture_of_another_layer_does_not_resume_decoding() {
    let mut decoder = new_decoder();
    let mut outputs = Outputs::default();
    let idr = picture(VIDEO, 0, &[]);
    decode(&mut decoder, 0, &idr, &mut outputs).expect("the first picture");

    let slice = idr.last().expect("the picture's slice");
    let trailing = picture(VIDEO, 1, &[]).pop().expect("the second picture's slice");
    let access_unit = [trailing, in_layer(slice, 1)].concat();
    decode(&mut decoder, 1, &[access_unit], &mut outputs).expect("the second access unit");
    decode(&mut decoder, 2, std::slice::from_ref(slice), &mut outputs).expect("an IDR picture");
    assert_eq!(outputs, Outputs { pictures: vec![0, 2], sequences: 1 });
}
