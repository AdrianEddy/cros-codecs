// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! A picture that never arrives, is refused or fails to decode costs the pictures that depend on
//! it and no others. The decoder reports the first of them as [`DecodeError::LostReferences`],
//! never decodes one against the wrong references, and decodes right again from the next key frame
//! on, for a client that restarts there as a seek does: it flushes the decoder, skips to the key
//! frame and gives the parameter sets before it.
//!
//! The decoders run on the host-only backend (`host_backend`), which decodes nothing and records
//! which pictures each one names as references. So an output is right when its picture has the
//! references, and they theirs, that it has in a decode of the whole stream.
//!
//! Streams:
//! - `test-25fps.h264`, its first 140 pictures: an IDR picture every 64, a B picture after each P,
//!   two slices a picture.
//! - `64x64-open-gop.h264`: 50 pictures whose key frames after the first are recovery points, not
//!   IDR pictures, with leading B pictures (one of each three a reference) that need the pictures
//!   before the key frame.
//! - `show-existing-frame-10bit.ivf` (AV1) and `vp90-2-10-show-existing-frame.vp9.ivf` (VP9), each
//!   twice in a row, so that a key frame follows: hidden pictures shown later, several pictures in
//!   a unit. The AV1 units have no temporal delimiter, as in an MP4 file.

use std::collections::HashSet;
use std::io::Cursor;
use std::rc::Rc;

use crate::bitstream_utils::IvfIterator;
use crate::decoder::stateless::av1::Av1;
use crate::decoder::stateless::h264::H264;
use crate::decoder::stateless::host_backend::HostBackend;
use crate::decoder::stateless::host_backend::HostFrame;
use crate::decoder::stateless::host_backend::HostHandle;
use crate::decoder::stateless::host_backend::HostPicture;
use crate::decoder::stateless::host_backend::PendingPicture;
use crate::decoder::stateless::vp9::Vp9;
use crate::decoder::stateless::DecodeError;
use crate::decoder::stateless::StatelessCodec;
use crate::decoder::stateless::StatelessDecoder;
use crate::decoder::stateless::StatelessDecoderBackendPicture;
use crate::decoder::stateless::StatelessVideoDecoder;
use crate::decoder::BlockingMode;
use crate::decoder::DecoderEvent;

/// What the container calls a sample: a picture shown, with what goes before it.
#[derive(Clone)]
pub(super) struct AccessUnit {
    /// What the client hands the decoder at a time: a NAL unit (H.264), the whole unit (AV1, VP9).
    pub(super) parts: Vec<Vec<u8>>,
    /// Decoding can start here.
    pub(super) key: bool,
}

pub(super) struct Stream {
    pub(super) units: Vec<AccessUnit>,
    /// What the client gives the decoder before the key frame it restarts at.
    pub(super) parameter_sets: Vec<Vec<u8>>,
    /// The picture of a unit is submitted when the next unit's begins (H.264), not with its own.
    submits_late: bool,
}

/// How the pictures of a unit get lost.
#[derive(Clone, Copy, Debug)]
pub(super) enum Loss {
    NeverArrives,
    /// The parser refuses the unit, damaged to these parts.
    Refused(fn(&AccessUnit) -> Vec<Vec<u8>>),
    /// The backend fails to decode it.
    FailedSubmit,
}

pub(super) struct Decoded {
    pub(super) outputs: Vec<HostHandle>,
    /// The units [`DecodeError::LostReferences`] was reported at.
    pub(super) lost_at: Vec<usize>,
}

impl Decoded {
    pub(super) fn timestamps(&self) -> Vec<usize> {
        self.outputs.iter().map(|h| h.timestamp as usize).collect()
    }
}

/// Decode `stream` with `loss`, as a client that drops what is refused and goes on, and restarts at
/// the next key frame when references were lost.
pub(super) fn decode<C>(stream: &Stream, loss: Option<(usize, Loss)>) -> Decoded
where
    C: StatelessCodec,
    C::DecoderState<HostHandle, PendingPicture>: Default,
    HostBackend: StatelessDecoderBackendPicture<C, Picture = PendingPicture>,
    StatelessDecoder<C, HostBackend>: StatelessVideoDecoder<Handle = HostHandle>,
{
    let mut decoder =
        StatelessDecoder::<C, HostBackend>::new(HostBackend::default(), BlockingMode::Blocking)
            .expect("a decoder on the host backend");
    let mut decoded = Decoded { outputs: Vec::new(), lost_at: Vec::new() };
    let mut restarting = false;
    for (at, unit) in stream.units.iter().enumerate() {
        let loss = loss.and_then(|(lost, how)| (lost == at).then_some(how));
        let parts = match loss {
            Some(Loss::NeverArrives) => continue,
            Some(Loss::Refused(damage)) => damage(unit),
            _ => unit.parts.clone(),
        };
        if restarting && !unit.key {
            continue;
        }
        if matches!(loss, Some(Loss::FailedSubmit)) && !stream.submits_late {
            decoder.backend.fail_next_submit();
        }
        // A key frame that finds references lost decodes at the second attempt, after the flush.
        for _attempt in 0..2 {
            let parameter_sets =
                if restarting { stream.parameter_sets.as_slice() } else { Default::default() };
            restarting = false;
            for part in parameter_sets.iter().chain(&parts) {
                // Any other fault is the unit's own: the client drops what is refused and goes on.
                let decoded_part = decode_part(&mut decoder, at, part, &mut decoded.outputs);
                if let Err(DecodeError::LostReferences(_)) = decoded_part {
                    decoded.lost_at.push(at);
                    decoder.flush().expect("a flush after references were lost");
                    take_outputs(&mut decoder, &mut decoded.outputs);
                    restarting = true;
                    break;
                }
            }
            if !(restarting && unit.key) {
                break;
            }
        }
        if matches!(loss, Some(Loss::FailedSubmit)) && stream.submits_late {
            decoder.backend.fail_next_submit();
        }
    }
    // A flush whose pending picture failed is made again (`failed_submit_flush_tests`).
    if decoder.flush().is_err() {
        decoder.flush().expect("the flush after a failed one");
    }
    take_outputs(&mut decoder, &mut decoded.outputs);
    decoded
}

fn decode_part<C>(
    decoder: &mut StatelessDecoder<C, HostBackend>,
    timestamp: usize,
    part: &[u8],
    outputs: &mut Vec<HostHandle>,
) -> Result<(), DecodeError>
where
    C: StatelessCodec,
    HostBackend: StatelessDecoderBackendPicture<C, Picture = PendingPicture>,
    StatelessDecoder<C, HostBackend>: StatelessVideoDecoder<Handle = HostHandle>,
{
    let mut consumed = 0;
    while consumed < part.len() {
        match decoder.decode(timestamp as u64, &part[consumed..], &mut || Some(HostFrame)) {
            Ok(n) => consumed += n,
            Err(DecodeError::CheckEvents) => (),
            Err(e) => return Err(e),
        }
        take_outputs(decoder, outputs);
    }
    Ok(())
}

fn take_outputs<C>(decoder: &mut StatelessDecoder<C, HostBackend>, outputs: &mut Vec<HostHandle>)
where
    C: StatelessCodec,
    HostBackend: StatelessDecoderBackendPicture<C, Picture = PendingPicture>,
    StatelessDecoder<C, HostBackend>: StatelessVideoDecoder<Handle = HostHandle>,
{
    while let Some(event) = decoder.next_event() {
        if let DecoderEvent::FrameReady(handle) = event {
            outputs.push(handle);
        }
    }
}

/// Whether `a` and `b` are the same picture of the stream, decoded from the same pictures all the
/// way back.
pub(super) fn same_decode(a: &Rc<HostPicture>, b: &Rc<HostPicture>) -> bool {
    let mut pairs = vec![(a, b)];
    let mut seen = HashSet::new();
    while let Some((a, b)) = pairs.pop() {
        if !seen.insert((Rc::as_ptr(a), Rc::as_ptr(b))) {
            continue;
        }
        if a.decoded_at != b.decoded_at || a.references.len() != b.references.len() {
            return false;
        }
        for references in a.references.iter().zip(&b.references) {
            match references {
                (Some(a), Some(b)) => pairs.push((a, b)),
                (None, None) => (),
                _ => return false,
            }
        }
    }
    true
}

/// Whether `picture` was decoded in the unit `unit`, or from a picture that was, all the way back.
fn depends_on(picture: &Rc<HostPicture>, unit: usize) -> bool {
    let mut pictures = vec![picture];
    let mut seen = HashSet::new();
    while let Some(picture) = pictures.pop() {
        if picture.decoded_at == unit as u64 {
            return true;
        }
        if seen.insert(Rc::as_ptr(picture)) {
            pictures.extend(picture.references.iter().flatten());
        }
    }
    false
}

/// Lose the unit `lost` of `stream` as `how` says, and hold the decode to the one of the whole
/// stream, `clean`: every picture that comes out is right, and all do but the ones that depend on
/// the lost unit's and the ones between where the decoder found references lost and the key frame
/// it restarted at. The leading pictures of that key frame, which come out before it and need the
/// pictures before it, are the client's to drop. Returns whether references were lost.
pub(super) fn assert_recovers<C>(stream: &Stream, clean: &Decoded, lost: usize, how: Loss) -> bool
where
    C: StatelessCodec,
    C::DecoderState<HostHandle, PendingPicture>: Default,
    HostBackend: StatelessDecoderBackendPicture<C, Picture = PendingPicture>,
    StatelessDecoder<C, HostBackend>: StatelessVideoDecoder<Handle = HostHandle>,
{
    let what = format!("unit {lost} lost ({how:?})");
    let damaged = decode::<C>(stream, Some((lost, how)));
    let order = clean.timestamps();
    let place = |unit: usize| order.iter().position(|&u| u == unit).expect("every unit comes out");
    // The key frame a restart after unit `at` decodes from.
    let entry = |at: usize| {
        (at..stream.units.len()).find(|&u| stream.units[u].key && u != lost).unwrap_or(usize::MAX)
    };
    let entries: Vec<usize> = damaged.lost_at.iter().map(|&at| entry(at)).collect();
    let leading = |unit: usize| {
        entries.iter().any(|&e| e != usize::MAX && unit > e && place(unit) < place(e))
    };
    for output in &damaged.outputs {
        let unit = output.timestamp as usize;
        assert!(
            leading(unit) || same_decode(&output.picture, &clean.outputs[place(unit)].picture),
            "{what}: unit {unit} came out decoded from the wrong pictures"
        );
    }
    let came_out: HashSet<usize> = damaged.timestamps().into_iter().collect();
    // Where decoding stopped and went on again: nowhere if no picture depends on the lost one.
    let (stop, entry) = match (&damaged.lost_at[..], &entries[..]) {
        ([], []) => (stream.units.len(), stream.units.len()),
        ([stop], [entry]) => (*stop, *entry),
        (lost_at, _) => panic!("{what}: references were lost again, at {lost_at:?}"),
    };
    for unit in 0..stream.units.len() {
        assert!(
            !(came_out.contains(&unit) && (stop..entry).contains(&unit)),
            "{what}: unit {unit} came out between the loss found at {stop} and the restart at {entry}"
        );
        assert!(
            came_out.contains(&unit)
                || unit == lost
                || (stop..entry).contains(&unit)
                || leading(unit)
                || (unit < entry && depends_on(&clean.outputs[place(unit)].picture, lost)),
            "{what}: unit {unit} did not come out (stopped at {stop}, restarted at {entry})"
        );
    }
    !entries.is_empty()
}

pub(super) fn clean_decode<C>(stream: &Stream) -> Decoded
where
    C: StatelessCodec,
    C::DecoderState<HostHandle, PendingPicture>: Default,
    HostBackend: StatelessDecoderBackendPicture<C, Picture = PendingPicture>,
    StatelessDecoder<C, HostBackend>: StatelessVideoDecoder<Handle = HostHandle>,
{
    let clean = decode::<C>(stream, None);
    assert_eq!(clean.lost_at, Vec::<usize>::new(), "the whole stream loses nothing");
    assert_eq!(clean.outputs.len(), stream.units.len(), "every unit shows a picture");
    assert!(stream.units[1..].iter().any(|u| u.key), "a key frame follows the first");
    clean
}

/// The access units of an H.264 stream of frames. A key frame is an IDR picture or one with a
/// recovery point SEI message (type 6).
pub(super) fn h264_stream(bytes: &[u8]) -> Stream {
    use crate::codec::h264::parser::Nalu;
    use crate::codec::h264::parser::NaluType;

    let mut cursor = Cursor::new(bytes);
    let mut units: Vec<AccessUnit> = Vec::new();
    let mut parameter_sets = Vec::new();
    // Whether the last unit has a slice: what is no further slice of that picture starts the next.
    let mut has_slice = true;
    while let Ok(nalu) = Nalu::next(&mut cursor) {
        let (kind, nal) = (nalu.header.type_, nalu.as_ref());
        let slice = matches!(kind, NaluType::Slice | NaluType::SliceIdr);
        // `first_mb_in_slice`, first in a slice's header, is 0 where its first bit is set.
        if has_slice && !(slice && nal[1] & 0x80 == 0) {
            units.push(AccessUnit { parts: Vec::new(), key: false });
            has_slice = false;
        }
        let part = [&[0, 0, 0, 1][..], nal].concat();
        if matches!(kind, NaluType::Sps | NaluType::Pps) && units.len() == 1 {
            parameter_sets.push(part.clone());
        }
        let unit = units.last_mut().expect("the first NAL unit starts a unit");
        unit.key |= kind == NaluType::SliceIdr || (kind == NaluType::Sei && nal[1] == 6);
        unit.parts.push(part);
        has_slice |= slice;
    }
    Stream { units, parameter_sets, submits_late: true }
}

/// `stream` under an SPS that allows gaps in `frame_num` and holds `reference_frames`.
pub(super) fn h264_allow_gaps(stream: &mut Stream, reference_frames: u8) {
    use crate::codec::h264::parser::Nalu;
    use crate::codec::h264::parser::Parser;
    use crate::codec::h264::parser::Sps;
    use crate::codec::h264::synthesizer::Synthesizer;

    let units = stream.units.iter_mut().flat_map(|unit| &mut unit.parts);
    for part in stream.parameter_sets.iter_mut().chain(units).filter(|part| part[4] & 0x1f == 7) {
        let nalu = Nalu::next(&mut Cursor::new(&part[..])).expect("the SPS");
        let mut parser = Parser::default();
        let sps = Rc::clone(parser.parse_sps(&nalu).expect("the SPS"));
        drop(parser);
        let mut sps = Rc::into_inner(sps).expect("the parser held the other one");
        sps.max_num_ref_frames = reference_frames;
        sps.gaps_in_frame_num_value_allowed_flag = true;
        part.clear();
        Synthesizer::<Sps, _>::synthesize(3, &sps, part, true).expect("an SPS");
    }
}

/// The unit with each slice's header cut after its first byte.
fn h264_cut_slices(unit: &AccessUnit) -> Vec<Vec<u8>> {
    let mut parts = unit.parts.clone();
    for part in parts.iter_mut().filter(|part| matches!(part[4] & 0x1f, 1 | 5)) {
        part.truncate(6);
    }
    parts
}

/// The unit with the header of its first slice cut after its first byte.
fn h264_cut_first_slice(unit: &AccessUnit) -> Vec<Vec<u8>> {
    let mut parts = unit.parts.clone();
    let first = parts.iter_mut().find(|part| matches!(part[4] & 0x1f, 1 | 5));
    first.expect("a slice").truncate(6);
    parts
}

/// The unit with the header of its last slice cut after its first byte.
fn h264_cut_last_slice(unit: &AccessUnit) -> Vec<Vec<u8>> {
    let mut parts = unit.parts.clone();
    parts.last_mut().expect("a slice").truncate(6);
    parts
}

/// Lose every picture up to the one after the second key frame in turn, in every way, in the
/// stream's first `length` pictures, and require references to be found lost whenever a later
/// picture depends on the lost one.
pub(super) fn assert_an_h264_stream_recovers(mut stream: Stream, length: usize) {
    stream.units.truncate(length);
    let clean = clean_decode::<H264>(&stream);
    let second_key = 1 + stream.units[1..].iter().position(|unit| unit.key).expect("a key frame");
    for lost in 1..=second_key + 1 {
        let needed = clean
            .outputs
            .iter()
            .any(|h| h.timestamp != lost as u64 && depends_on(&h.picture, lost));
        for how in [
            Loss::NeverArrives,
            Loss::Refused(h264_cut_slices),
            Loss::Refused(h264_cut_first_slice),
            Loss::Refused(h264_cut_last_slice),
            Loss::FailedSubmit,
        ] {
            let found = assert_recovers::<H264>(&stream, &clean, lost, how);
            assert!(found || !needed, "unit {lost} lost ({how:?}): nothing found its loss");
        }
    }
}

#[test]
fn h264_decodes_right_from_the_idr_picture_after_a_lost_picture() {
    let stream = include_bytes!("../../codec/h264/test_data/test-25fps.h264");
    assert_an_h264_stream_recovers(h264_stream(stream), 140);
}

#[test]
fn h264_decodes_right_from_the_recovery_point_after_a_lost_picture() {
    let stream = include_bytes!("../../codec/h264/test_data/64x64-open-gop.h264");
    assert_an_h264_stream_recovers(h264_stream(stream), 50);
}

/// A stream that allows gaps in `frame_num`, as phones and action cameras write whether they leave
/// pictures out or not, does not tell a picture that never arrived from one left out. Where each
/// picture refers to the one before it alone, the loss shows all the same: what fills a gap is
/// never referred to, and there is nothing else.
#[test]
fn h264_finds_a_lost_picture_where_the_stream_allows_gaps() {
    // The IDR and P pictures of the stream, under an SPS with one reference frame and gaps allowed.
    let mut stream = h264_stream(include_bytes!("../../codec/h264/test_data/test-25fps.h264"));
    stream.units.truncate(140);
    stream
        .units
        .retain(|unit| unit.parts.iter().any(|part| part[4] & 0x60 != 0 && part[4] & 0x1f < 6));
    h264_allow_gaps(&mut stream, 1);

    let clean = clean_decode::<H264>(&stream);
    let second_key = 1 + stream.units[1..].iter().position(|unit| unit.key).expect("a key frame");
    for lost in 1..second_key - 1 {
        assert!(assert_recovers::<H264>(&stream, &clean, lost, Loss::NeverArrives), "unit {lost}");
    }
}

/// The stream `units` twice in a row: the second time, its first unit is a key frame that follows.
fn twice(units: Vec<Vec<u8>>) -> Stream {
    let units: Vec<AccessUnit> = units
        .into_iter()
        .enumerate()
        .map(|(i, unit)| AccessUnit { parts: vec![unit], key: i == 0 })
        .collect();
    Stream { units: [&units[..], &units[..]].concat(), parameter_sets: vec![], submits_late: false }
}

/// The OBUs of an AV1 temporal unit, each with its header byte. Every size field here is short.
fn av1_obus(unit: &[u8]) -> Vec<&[u8]> {
    let (mut obus, mut at) = (Vec::new(), 0);
    while at < unit.len() {
        assert_eq!(unit[at] & 0b110, 0b010, "an OBU with a size field and no extension");
        let (mut size, mut length) = (0, 1);
        loop {
            let byte = unit[at + length];
            size |= usize::from(byte & 0x7f) << (7 * (length - 1));
            length += 1;
            if byte & 0x80 == 0 {
                break;
            }
        }
        obus.push(&unit[at..at + length + size]);
        at += length + size;
    }
    obus
}

fn av1_kind(obu: &[u8]) -> u8 {
    obu[0] >> 3 & 0xf
}

const AV1_TEMPORAL_DELIMITER: u8 = 2;
const AV1_FRAME: u8 = 6;

/// The unit with a reserved bit set in the header of its first frame's OBU, which is refused
/// before its type is read.
fn av1_reserved_bit(unit: &AccessUnit) -> Vec<Vec<u8>> {
    let obus = av1_obus(&unit.parts[0]);
    let first = obus.iter().position(|o| av1_kind(o) == AV1_FRAME).unwrap_or(0);
    let damaged = obus.iter().enumerate().flat_map(|(i, obu)| {
        obu.iter().enumerate().map(move |(at, byte)| byte | u8::from(i == first && at == 0))
    });
    vec![damaged.collect()]
}

/// The unit with its first frame's OBU cut after the first byte of the frame header.
fn av1_cut_header(unit: &AccessUnit) -> Vec<Vec<u8>> {
    let mut obus: Vec<Vec<u8>> = av1_obus(&unit.parts[0]).into_iter().map(<[u8]>::to_vec).collect();
    if let Some(frame) = obus.iter_mut().find(|o| av1_kind(o) == AV1_FRAME) {
        let payload = frame.len() - frame[1..].iter().position(|b| b & 0x80 == 0).unwrap() - 2;
        *frame = vec![frame[0], 1, frame[frame.len() - payload]];
    }
    vec![obus.concat()]
}

#[test]
fn av1_decodes_right_from_the_key_frame_after_a_lost_picture() {
    let units =
        IvfIterator::new(include_bytes!("../../codec/av1/test_data/show-existing-frame-10bit.ivf"))
            .map(|unit| {
                let mut obus = av1_obus(unit);
                obus.retain(|obu| av1_kind(obu) != AV1_TEMPORAL_DELIMITER);
                obus.concat()
            })
            .collect();
    let stream = twice(units);
    let clean = clean_decode::<Av1>(&stream);
    let mut found = [0; 3];
    for lost in 1..stream.units.len() {
        // A unit that shows a picture again decodes none.
        let decodes =
            av1_obus(&stream.units[lost].parts[0]).iter().any(|o| av1_kind(o) == AV1_FRAME);
        if !decodes {
            continue;
        }
        let ways =
            [Loss::Refused(av1_reserved_bit), Loss::Refused(av1_cut_header), Loss::FailedSubmit];
        for (how, found) in ways.into_iter().zip(&mut found) {
            *found += usize::from(assert_recovers::<Av1>(&stream, &clean, lost, how));
        }
    }
    assert!(found.iter().all(|&n| n > 0), "a loss of each kind was found: {found:?}");
}

/// The unit cut after its first byte.
fn vp9_cut(unit: &AccessUnit) -> Vec<Vec<u8>> {
    vec![unit.parts[0][..1].to_vec()]
}

#[test]
fn vp9_decodes_right_from_the_key_frame_after_a_lost_picture() {
    let units = IvfIterator::new(include_bytes!(
        "../../codec/vp9/test_data/vp90-2-10-show-existing-frame.vp9.ivf"
    ))
    .map(<[u8]>::to_vec)
    .collect();
    let stream = twice(units);
    let clean = clean_decode::<Vp9>(&stream);
    let mut found = [0; 2];
    for lost in 1..stream.units.len() {
        // A unit of one byte shows a picture again and decodes none.
        if stream.units[lost].parts[0].len() == 1 {
            continue;
        }
        for (how, found) in [Loss::Refused(vp9_cut), Loss::FailedSubmit].into_iter().zip(&mut found)
        {
            *found += usize::from(assert_recovers::<Vp9>(&stream, &clean, lost, how));
        }
    }
    assert!(found.iter().all(|&n| n > 0), "a loss of each kind was found: {found:?}");
}
