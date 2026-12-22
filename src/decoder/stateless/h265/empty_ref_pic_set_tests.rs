// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! A P or B slice whose picture has no current reference picture is refused: 8.3.2 forbids
//! NumPicTotalCurr 0 there, and equations 8-8 and 8-10 fill their lists in rounds over those
//! references, so with none of them a round adds nothing and the lists are never full. The
//! references are the picture's, derived at its first slice, not those the slice itself states. A
//! picture that references itself (`pps_curr_pic_ref_enabled_flag`) has one.
//!
//! Without the refusal, building the lists never ends, so every test runs under a time limit
//! ([`within`]). The slices are headers alone, on the parameter sets and behind the
//! IDR picture `test-25fps.h265` starts with (320 × 240); the host-only backend decodes nothing.

use std::io::Cursor;
use std::rc::Rc;
use std::sync::mpsc;
use std::sync::mpsc::RecvTimeoutError;
use std::thread;
use std::time::Duration;

use crate::codec::h265::parser::Nalu;
use crate::codec::h265::parser::NaluType;
use crate::codec::h265::parser::Parser;
use crate::codec::h265::parser::Pps;
use crate::codec::h265::parser::ShortTermRefPicSet;
use crate::codec::h265::parser::SliceHeader;
use crate::codec::h265::parser::SliceType;
use crate::codec::h265::picture::PictureData;
use crate::codec::h265::synthesizer::Synthesizer;
use crate::decoder::stateless::h265::RefPicListEntry;
use crate::decoder::stateless::h265::RefPicSet;
use crate::decoder::stateless::h265::H265;
use crate::decoder::stateless::host_backend::HostBackend;
use crate::decoder::stateless::host_backend::HostFrame;
use crate::decoder::stateless::DecodeError;
use crate::decoder::stateless::StatelessDecoder;
use crate::decoder::stateless::StatelessVideoDecoder;
use crate::decoder::BlockingMode;
use crate::decoder::DecodedHandle;
use crate::decoder::DecoderEvent;

const VIDEO: &[u8] = include_bytes!("../../../codec/h265/test_data/test-25fps.h265");

const REFUSAL: &str = "no current reference picture";

/// What `body` returns, on a thread of its own; a body still running after ten seconds fails the
/// test, and its thread ends with the test process.
fn within<T: Send + 'static>(body: impl FnOnce() -> T + Send + 'static) -> T {
    let (done, result) = mpsc::channel();
    let thread = thread::spawn(move || done.send(body()));
    match result.recv_timeout(Duration::from_secs(10)) {
        Ok(value) => value,
        Err(RecvTimeoutError::Timeout) => panic!("still running after 10 s"),
        Err(RecvTimeoutError::Disconnected) => {
            std::panic::resume_unwind(thread.join().expect_err("a body that returned nothing"))
        }
    }
}

/// The NAL units of the stream's first picture, an IDR picture of one slice segment, and of the
/// parameter sets before it, each behind a start code.
fn idr_picture() -> Vec<Vec<u8>> {
    let mut cursor = Cursor::new(VIDEO);
    let mut units = Vec::new();
    while let Ok(nalu) = Nalu::next(&mut cursor) {
        units.push([&[0, 0, 0, 1][..], nalu.as_ref()].concat());
        if nalu.header.type_.is_idr() {
            return units;
        }
    }
    panic!("the stream has no IDR picture");
}

/// The PPS the stream's first picture decodes under, with its SPS.
fn parameter_sets() -> Rc<Pps> {
    let mut parser = Parser::default();
    for unit in idr_picture() {
        let nalu = Nalu::next(&mut Cursor::new(&unit[..])).expect("a NAL unit");
        match nalu.header.type_ {
            NaluType::SpsNut => drop(parser.parse_sps(&nalu).expect("the SPS")),
            NaluType::PpsNut => drop(parser.parse_pps(&nalu).expect("the PPS")),
            _ => (),
        }
    }
    Rc::clone(parser.get_pps(0).expect("PPS 0"))
}

/// A slice of type `type_` that starts the picture of order count `poc`, stating `rps`.
fn first_slice(type_: SliceType, poc: u16, rps: ShortTermRefPicSet) -> SliceHeader {
    SliceHeader {
        first_slice_segment_in_pic_flag: true,
        type_,
        pic_order_cnt_lsb: poc,
        short_term_ref_pic_set: rps,
        num_ref_idx_active_override_flag: true,
        ..Default::default()
    }
}

/// A short-term RPS of one picture, the one before the current in output order: a reference of the
/// current picture where `used`, else kept for the pictures after it.
fn picture_before(used: bool) -> ShortTermRefPicSet {
    let mut rps =
        ShortTermRefPicSet { num_negative_pics: 1, num_delta_pocs: 1, ..Default::default() };
    rps.delta_poc_s0[0] = -1;
    rps.used_by_curr_pic_s0[0] = used;
    rps
}

/// The NAL unit of a slice of `header`, with no slice data.
fn slice(type_: NaluType, header: &SliceHeader) -> Vec<u8> {
    let pps = parameter_sets();
    let mut unit = Vec::new();
    Synthesizer::<'_, SliceHeader, _>::synthesize(type_, header, &pps.sps, &pps, &mut unit, true)
        .expect("a slice header");
    unit
}

/// What a decoder answered: the refusal of each unit it refused, with the unit's index, and the
/// timestamps of the pictures it output, each the index of its first unit.
#[derive(Debug, PartialEq, Eq)]
struct Answers {
    refused: Vec<(usize, String)>,
    pictures: Vec<u64>,
}

/// Decode the stream's IDR picture (timestamp 0), then `units`, the first under timestamp 1, going
/// on after a refused unit, then flush.
fn decode(units: Vec<Vec<u8>>) -> Answers {
    within(move || {
        let mut decoder = StatelessDecoder::<H265, HostBackend>::new(
            HostBackend::default(),
            BlockingMode::Blocking,
        )
        .expect("a decoder on the host backend");
        let mut answers = Answers { refused: Vec::new(), pictures: Vec::new() };
        let idr = idr_picture().into_iter().map(|unit| (0, unit));
        let units = idr.chain(units.into_iter().enumerate().map(|(i, unit)| (i + 1, unit)));
        for (index, unit) in units {
            let mut consumed = 0;
            while consumed < unit.len() {
                let answer =
                    decoder.decode(index as u64, &unit[consumed..], &mut || Some(HostFrame));
                match answer {
                    Ok(n) => consumed += n,
                    Err(DecodeError::CheckEvents) => (),
                    Err(e) => {
                        answers.refused.push((index, e.to_string()));
                        break;
                    }
                }
                take_pictures(&mut decoder, &mut answers.pictures);
            }
        }
        decoder.flush().expect("the flush");
        take_pictures(&mut decoder, &mut answers.pictures);
        answers
    })
}

fn take_pictures(decoder: &mut StatelessDecoder<H265, HostBackend>, pictures: &mut Vec<u64>) {
    while let Some(event) = decoder.next_event() {
        if let DecoderEvent::FrameReady(handle) = event {
            pictures.push(handle.timestamp());
        }
    }
}

/// `answers` refused the unit `index` alone, for its missing references, and output `pictures`.
fn assert_refused(answers: &Answers, index: usize, pictures: &[u64]) {
    let [(refused, why)] = &answers.refused[..] else { panic!("one refusal: {answers:?}") };
    assert_eq!(*refused, index, "{answers:?}");
    assert!(why.contains(REFUSAL), "{why}");
    assert_eq!(answers.pictures, pictures);
}

/// The slices refused below decode once their picture has a current reference.
#[test]
fn a_p_or_b_slice_with_a_current_reference_decodes() {
    for type_ in [SliceType::P, SliceType::B] {
        let header = first_slice(type_, 1, picture_before(true));
        let answers = decode(vec![slice(NaluType::TrailR, &header)]);
        assert_eq!(answers, Answers { refused: vec![], pictures: vec![0, 1] }, "{type_:?}");
    }
}

/// A picture with an empty RPS, and one whose RPS keeps a picture only for the pictures after it,
/// have no reference for a P or B slice. The IDR picture after the refused slice decodes.
#[test]
fn a_p_or_b_slice_with_no_current_reference_is_refused() {
    for type_ in [SliceType::P, SliceType::B] {
        for rps in [ShortTermRefPicSet::default(), picture_before(false)] {
            let mut units = vec![slice(NaluType::TrailR, &first_slice(type_, 1, rps))];
            units.push(idr_picture().pop().unwrap());
            assert_refused(&decode(units), 1, &[0, 2]);
        }
    }
}

/// An IDR picture has no RPS, so a P or B slice in one has no reference.
#[test]
fn a_p_or_b_slice_in_an_idr_picture_is_refused() {
    for type_ in [SliceType::P, SliceType::B] {
        let header = first_slice(type_, 0, ShortTermRefPicSet::default());
        assert_refused(&decode(vec![slice(NaluType::IdrWRadl, &header)]), 1, &[0]);
    }
}

/// The lists are built from the RPS of the picture's first slice: a later P or B slice that states
/// a reference the first slice didn't has none.
#[test]
fn a_later_slice_that_states_a_reference_its_picture_lacks_is_refused() {
    for type_ in [SliceType::P, SliceType::B] {
        let first = first_slice(SliceType::I, 1, ShortTermRefPicSet::default());
        let later = SliceHeader {
            first_slice_segment_in_pic_flag: false,
            segment_address: 1,
            ..first_slice(type_, 1, picture_before(true))
        };
        let units = vec![slice(NaluType::TrailR, &first), slice(NaluType::TrailR, &later)];
        assert_refused(&decode(units), 2, &[0]);
    }
}

/// Under a PPS with a screen content coding extension, a picture that doesn't reference itself is
/// refused as under any other. One that does has that reference alone, in both lists.
#[test]
fn a_picture_that_references_itself_has_a_reference() {
    /// The kinds of the entries of lists 0 and 1: whether each is the current picture.
    type Kinds = [Vec<bool>; 2];

    fn lists(type_: SliceType, references_itself: bool) -> Result<Kinds, String> {
        within(move || {
            let mut pps = Pps::clone(&parameter_sets());
            pps.scc_extension_flag = true;
            pps.scc_extension.curr_pic_ref_enabled_flag = references_itself;
            let header = SliceHeader {
                num_pic_total_curr: references_itself.into(),
                ..first_slice(type_, 1, ShortTermRefPicSet::default())
            };
            let lists = RefPicSet::<u32>::default()
                .build_ref_pic_lists(&header, &pps, &PictureData::default())
                .map_err(|e| e.to_string())?;
            Ok([lists.ref_pic_list0, lists.ref_pic_list1].map(|list| {
                let entries = list.iter().flatten();
                entries.map(|e| matches!(e, RefPicListEntry::CurrentPicture(_))).collect()
            }))
        })
    }

    for type_ in [SliceType::P, SliceType::B] {
        let refused = lists(type_, false).expect_err("no reference");
        assert!(refused.contains(REFUSAL), "{type_:?}: {refused}");
    }
    assert_eq!(lists(SliceType::P, true), Ok([vec![true], vec![]]));
    assert_eq!(lists(SliceType::B, true), Ok([vec![true], vec![true]]));
}
