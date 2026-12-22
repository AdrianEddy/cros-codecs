// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! Decoding that starts at a key frame which is no IDR picture, after a seek or after a loss, meets
//! that key frame's leading pictures: decoded after it, shown before it, and free to refer to the
//! pictures before it, which the decoder does not hold. D.2.8 has a decoder expect that. No picture
//! was lost, so the decoder goes on, and every picture from the key frame on in output order comes
//! out decoded from the right references. The leading pictures come out too, and are the client's
//! to drop.
//!
//! What a leading picture refers to shows where its slices name it by a list modification command.
//! The decoder took a picture so named for a lost one, at every key frame it was restarted at, so
//! that nothing of such a stream but its key frames came out after a seek.
//!
//! On the host-only backend (`host_backend`) over `64x64-open-gop.h264`, whose key frames after the
//! first are recovery points, each with three leading pictures, one of them a reference.

use std::collections::HashSet;

use crate::decoder::stateless::h264::list_command_tests::name_references;
use crate::decoder::stateless::h264::list_command_tests::SliceReferences;
use crate::decoder::stateless::h264::H264;
use crate::decoder::stateless::lost_reference_tests::assert_an_h264_stream_recovers;
use crate::decoder::stateless::lost_reference_tests::clean_decode;
use crate::decoder::stateless::lost_reference_tests::decode;
use crate::decoder::stateless::lost_reference_tests::h264_stream;
use crate::decoder::stateless::lost_reference_tests::same_decode;
use crate::decoder::stateless::lost_reference_tests::AccessUnit;
use crate::decoder::stateless::lost_reference_tests::Decoded;
use crate::decoder::stateless::lost_reference_tests::Stream;

fn open_gop() -> Stream {
    h264_stream(include_bytes!("../../../codec/h264/test_data/64x64-open-gop.h264"))
}

/// The key frames after the first.
fn later_keys(stream: &Stream) -> Vec<usize> {
    (1..stream.units.len()).filter(|&unit| stream.units[unit].key).collect()
}

/// The leading pictures of each key frame after the first: decoded after it, output before it.
fn leading(stream: &Stream, whole: &Decoded) -> HashSet<usize> {
    let order = whole.timestamps();
    let place = |unit: usize| order.iter().position(|&u| u == unit).expect("every unit comes out");
    let keys = later_keys(stream);
    let of = |key: usize| (key + 1..stream.units.len()).filter(move |&u| place(u) < place(key));
    keys.into_iter().flat_map(of).collect()
}

/// The stream with the leading pictures' lists stated by commands, which name the pictures those
/// lists hold anyway: a decode of the whole stream is the same.
fn open_gop_with_named_references() -> Stream {
    let mut stream = open_gop();
    let whole = clean_decode::<H264>(&stream);
    let leading = leading(&stream, &whole);
    assert_eq!(leading.len(), 3 * later_keys(&stream).len(), "three leading pictures a key frame");
    name_references(&mut stream, |slice: &SliceReferences| {
        let used = slice.active.min(slice.list0.len());
        leading.contains(&slice.unit).then(|| slice.list0[..used].to_vec())
    });
    let named = clean_decode::<H264>(&stream);
    assert_eq!(named.timestamps(), whole.timestamps());
    for (named, whole) in named.outputs.iter().zip(&whole.outputs) {
        assert!(same_decode(&named.picture, &whole.picture), "unit {}", whole.timestamp);
    }
    stream
}

/// `stream` from its unit `key` on, as a seek to it feeds it: the units before it are empty, so
/// that each unit keeps its number.
fn from_key(stream: &Stream, key: usize) -> Stream {
    let mut entered = h264_stream(&[]);
    entered.parameter_sets = stream.parameter_sets.clone();
    entered.units = stream.units.clone();
    entered.units[..key].fill(AccessUnit { parts: Vec::new(), key: false });
    entered.units[key].parts.splice(..0, stream.parameter_sets.iter().cloned());
    entered
}

/// Start decoding at each later key frame of `stream`: no reference is found lost, every picture
/// comes out in its place, and those from the key frame on are decoded from the right pictures.
fn assert_decoding_starts_at_each_key_frame(stream: &Stream) {
    let whole = clean_decode::<H264>(stream);
    let order = whole.timestamps();
    for key in later_keys(stream) {
        let entered = decode::<H264>(&from_key(stream, key), None);
        assert_eq!(entered.lost_at, Vec::<usize>::new(), "references found lost after {key}");
        let owed: Vec<usize> = order.iter().copied().filter(|&unit| unit >= key).collect();
        assert_eq!(entered.timestamps(), owed, "the pictures after a start at {key}");
        let place = |unit: usize| order.iter().position(|&u| u == unit).unwrap();
        for output in &entered.outputs {
            let unit = output.timestamp as usize;
            assert!(
                place(unit) < place(key)
                    || same_decode(&output.picture, &whole.outputs[place(unit)].picture),
                "unit {unit} is decoded from the wrong pictures after a start at {key}"
            );
        }
    }
}

#[test]
fn decoding_starts_at_a_recovery_point_whose_leading_pictures_have_no_commands() {
    assert_decoding_starts_at_each_key_frame(&open_gop());
}

#[test]
fn decoding_starts_at_a_recovery_point_whose_leading_pictures_name_the_ones_before_it() {
    assert_decoding_starts_at_each_key_frame(&open_gop_with_named_references());
}

/// A lost picture costs the pictures up to the next key frame, once: the restart there does not
/// find the pictures its leading pictures name lost again.
#[test]
fn a_loss_is_found_once_where_leading_pictures_name_the_ones_before_their_key_frame() {
    assert_an_h264_stream_recovers(open_gop_with_named_references(), 50);
}

/// A picture after the key frame in output order needs none of the ones before it. Where it names
/// one all the same, the decoder cannot tell whether it uses it: that is a loss.
#[test]
fn a_picture_after_the_key_frame_that_names_one_before_it_has_lost_it() {
    let mut stream = open_gop();
    let whole = clean_decode::<H264>(&stream);
    let key = later_keys(&stream)[0];
    let trailing = (key + 1..).find(|unit| !leading(&stream, &whole).contains(unit)).unwrap();
    name_references(&mut stream, |slice: &SliceReferences| {
        if slice.unit != trailing {
            return None;
        }
        // Of the pictures the DPB holds, the first in output order is from before the key frame.
        let oldest = slice.list0.iter().min_by_key(|entry| entry.pic.borrow().pic_order_cnt);
        assert!(oldest.unwrap().pic.borrow().timestamp < key as u64);
        oldest.map(|&oldest| vec![oldest])
    });
    let entered = decode::<H264>(&from_key(&stream, key), None);
    assert_eq!(entered.lost_at, [trailing]);
}
