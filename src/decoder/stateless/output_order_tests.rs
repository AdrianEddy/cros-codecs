// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! The order pictures come out in, on the host-only backend, which notes each frame's coded video
//! sequence and order count: however soon they are output, all of them are, once each and in order.

use std::io::Cursor;
use std::path::Path;
use std::rc::Rc;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use crate::codec::h264::parser::Nalu;
use crate::codec::h264::parser::Parser;
use crate::codec::h264::parser::Sps;
use crate::codec::h264::synthesizer::Synthesizer;
use crate::codec::output_order::OutputOrder;
use crate::decoder::stateless::h264::H264;
use crate::decoder::stateless::h265::H265;
use crate::decoder::stateless::host_backend::HostBackend;
use crate::decoder::stateless::host_backend::HostFrame;
use crate::decoder::stateless::host_backend::HostHandle;
use crate::decoder::stateless::host_backend::PendingPicture;
use crate::decoder::stateless::host_backend::PlacedFrame;
use crate::decoder::stateless::DecodeError;
use crate::decoder::stateless::StatelessCodec;
use crate::decoder::stateless::StatelessDecoder;
use crate::decoder::stateless::StatelessDecoderBackendPicture;
use crate::decoder::stateless::StatelessVideoDecoder;
use crate::decoder::BlockingMode;
use crate::decoder::DecoderEvent;

/// A frame that came out.
#[derive(Clone, Debug)]
struct Output {
    /// Which one, in decoding order.
    index: usize,
    /// How many had been submitted when it came out.
    submitted: usize,
}

/// What a client got of a stream.
struct Decoded {
    outputs: Vec<Output>,
    /// Every frame the backend was given, in decoding order.
    frames: Vec<PlacedFrame>,
    /// The access units with a unit that the decoder refused, or that it couldn't end, and why.
    refused: Vec<(usize, String)>,
}

/// What the client tells the decoder.
#[derive(Clone, Copy)]
enum Client<'a> {
    /// Nothing but the units.
    Plain,
    /// Where each access unit ends.
    Finishes,
    /// That, and for each access unit when it is shown, as a container does.
    Indexed(&'a [i64]),
}

/// The NAL units of `stream`, each behind a start code, and whether each begins an access unit.
fn units(stream: &[u8], h265: bool) -> Vec<(Vec<u8>, bool)> {
    let starts: Vec<usize> =
        (0..stream.len().saturating_sub(3)).filter(|&i| stream[i..i + 3] == [0, 0, 1]).collect();
    let mut units = Vec::new();
    let mut after_slice = true;
    for (i, &start) in starts.iter().enumerate() {
        let end = starts.get(i + 1).copied().unwrap_or(stream.len());
        let mut nal = &stream[start + 3..end];
        while let [rest @ .., 0] = nal {
            nal = rest;
        }
        if nal.len() < 2 {
            continue;
        }
        // Whether it is a slice, one that begins a picture, or a unit that belongs to the access
        // unit before it.
        let (slice, first_slice, trails) = if h265 {
            let kind = (nal[0] >> 1) & 0x3f;
            (
                kind < 32,
                nal.get(2).is_some_and(|byte| byte & 0x80 != 0),
                matches!(kind, 36..=38 | 40),
            )
        } else {
            let kind = nal[0] & 0x1f;
            let trails = matches!(kind, 3 | 4 | 10..=12 | 19 | 20);
            (matches!(kind, 1 | 2 | 5), nal[1] & 0x80 != 0, trails)
        };
        let begins = after_slice && !trails && (!slice || first_slice);
        after_slice = slice || (after_slice && !begins);
        units.push(([&[0, 0, 1][..], nal].concat(), begins));
    }
    units
}

/// Decode `units`. What the decoder refuses is noted and passed over.
fn decode<C>(units: &[(Vec<u8>, bool)], client: Client) -> Decoded
where
    C: StatelessCodec,
    C::DecoderState<HostHandle, PendingPicture>: Default,
    HostBackend: StatelessDecoderBackendPicture<C, Picture = PendingPicture>,
    StatelessDecoder<C, HostBackend>: StatelessVideoDecoder<Handle = HostHandle>,
{
    let backend = HostBackend::with_failed_pictures();
    let mut decoder = StatelessDecoder::<C, HostBackend>::new(backend, BlockingMode::Blocking)
        .expect("a decoder on the host backend");
    let (mut outputs, mut refused) = (Vec::new(), Vec::new());
    let mut take = |decoder: &mut StatelessDecoder<C, HostBackend>| {
        while let Some(event) = decoder.next_event() {
            if let DecoderEvent::FrameReady(handle) = event {
                let submitted = decoder.backend.submitted();
                outputs.push(Output { index: handle.picture.index, submitted });
            }
        }
    };
    // An access unit without an index is decoded under its number.
    let mut access_unit = 0;
    let time = |access_unit: usize| match client {
        Client::Indexed(times) => times[access_unit],
        _ => access_unit as i64,
    };
    let order = |access_unit: usize, finished: bool| match client {
        Client::Indexed(times) => OutputOrder::Indexed {
            to_come: times[access_unit + usize::from(finished)..]
                .iter()
                .copied()
                .min()
                .unwrap_or(i64::MAX),
            decoding_times: false,
        },
        _ => OutputOrder::Stated,
    };
    for (i, unit) in units.iter().enumerate() {
        decoder.set_output_order(order(access_unit, false));
        // A new format is announced once, and once more after what was decoded has come out.
        for _ in 0..4 {
            let timestamp = time(access_unit) as u64;
            let decoded = decoder.decode(timestamp, &unit.0, &mut || Some(HostFrame));
            take(&mut decoder);
            match decoded {
                Err(DecodeError::CheckEvents) => continue,
                Err(e) => refused.push((access_unit, e.to_string())),
                Ok(_) => (),
            }
            break;
        }
        if units.get(i + 1).is_none_or(|next| next.1) {
            decoder.set_output_order(order(access_unit, true));
            if !matches!(client, Client::Plain) {
                if let Err(e) = decoder.finish_access_unit() {
                    refused.push((access_unit, e.to_string()));
                }
                take(&mut decoder);
            }
            access_unit += 1;
        }
    }
    // One that fails drops its picture and is called again, as any client does.
    while let Err(e) = decoder.flush() {
        assert!(refused.len() <= units.len(), "flushing fails without end: {e}");
        refused.push((access_unit, e.to_string()));
    }
    take(&mut decoder);
    let frames = decoder.backend.placed.take();
    assert_eq!(frames.len(), decoder.backend.submitted(), "each frame was submitted");
    Decoded { outputs, frames, refused }
}

/// When a container would show each of `access_units` access units: the frames in output order, two
/// apart, and a second field one after its first.
fn times(frames: &[PlacedFrame], access_units: usize) -> Vec<i64> {
    let mut in_order: Vec<&PlacedFrame> = frames.iter().collect();
    in_order.sort_by_key(|frame| frame.order);
    // One that no frame came from is after them all.
    let mut times = vec![2 * in_order.len() as i64; access_units];
    for (place, frame) in in_order.into_iter().enumerate() {
        times[frame.decoded_at as usize] = 2 * place as i64;
        if let Some(at) = frame.second_field_at.filter(|&at| at != frame.decoded_at) {
            times[at as usize] = 2 * place as i64 + 1;
        }
    }
    times
}

/// What is wrong with the output of `decoded`, if anything. It has to be every frame to be shown,
/// each once and in order. Frames may be missing whose sequence is ended by a picture that has those
/// before it discarded (`no_output_of_prior_pics_flag`), unless the client has an index: then they
/// are all out before that picture. Frames of one order count, as colour planes coded apart are to
/// this decoder, are compared as a group.
///
/// Of a stream with refused units nothing says which frames there are to be. What comes out has to
/// be in order, and each frame once.
fn wrong_with(decoded: &Decoded, indexed: bool) -> Option<String> {
    let frames = &decoded.frames;
    let discards_prior =
        |sequence| frames.iter().any(|f| f.order.0 == sequence + 1 && f.discards_prior);
    let mut expected: Vec<usize> =
        (0..frames.len()).filter(|&i| frames[i].whole && frames[i].shown).collect();
    let shown: Vec<usize> = decoded.outputs.iter().map(|o| o.index).collect();
    expected.retain(|i| shown.contains(i) || indexed || !discards_prior(frames[*i].order.0));
    expected.sort_by_key(|&i| (frames[i].order, i));
    if !shown.windows(2).all(|w| frames[w[0]].order <= frames[w[1]].order) {
        return Some(format!("out of order: {shown:?}"));
    }
    let mut grouped = shown;
    grouped.sort_by_key(|&i| (frames[i].order, i));
    if !decoded.refused.is_empty() {
        let twice = grouped.windows(2).any(|w| w[0] == w[1]);
        return twice.then(|| format!("a frame came out twice: {grouped:?}"));
    }
    (grouped != expected).then(|| format!("{grouped:?} came out, and not {expected:?}"))
}

/// The output of `units` as each client gets it: with nothing but the units, with the ends of the
/// access units, and with an index.
fn for_each_client<C>(units: &[(Vec<u8>, bool)]) -> [Decoded; 3]
where
    C: StatelessCodec,
    C::DecoderState<HostHandle, PendingPicture>: Default,
    HostBackend: StatelessDecoderBackendPicture<C, Picture = PendingPicture>,
    StatelessDecoder<C, HostBackend>: StatelessVideoDecoder<Handle = HostHandle>,
{
    let plain = decode::<C>(units, Client::Plain);
    let access_units = units.iter().filter(|unit| unit.1).count();
    let times = times(&plain.frames, access_units);
    let finished = decode::<C>(units, Client::Finishes);
    let indexed = decode::<C>(units, Client::Indexed(&times));
    [plain, finished, indexed]
}

/// What is wrong with what the clients got, if anything.
fn wrong_with_any([plain, finished, indexed]: &[Decoded; 3]) -> Option<String> {
    let of = |name: &str, decoded, indexed| {
        wrong_with(decoded, indexed).map(|wrong| format!("{name}: {wrong}"))
    };
    of("plain", plain, false)
        .or_else(|| of("finished", finished, false))
        .or_else(|| of("indexed", indexed, true))
        .or_else(|| {
            let whole = [plain, finished, indexed].map(|decoded| decoded.refused.is_empty());
            (whole[1..] != [whole[0]; 2]).then(|| format!("refused for some clients: {whole:?}"))
        })
}

/// `stream` comes out whole and in order for every client, never later the more it says; and as
/// soon as every frame before is decoded where it has an index.
fn comes_out_sooner_in_the_same_order<C>(name: &str, stream: &[u8], h265: bool)
where
    C: StatelessCodec,
    C::DecoderState<HostHandle, PendingPicture>: Default,
    HostBackend: StatelessDecoderBackendPicture<C, Picture = PendingPicture>,
    StatelessDecoder<C, HostBackend>: StatelessVideoDecoder<Handle = HostHandle>,
{
    let clients = for_each_client::<C>(&units(stream, h265));
    assert_eq!(wrong_with_any(&clients), None, "{name}");
    let [plain, finished, indexed] = clients;
    assert!(plain.outputs.len() > 2 && plain.refused.is_empty(), "{name}: {:?}", plain.refused);
    let mut last = 0;
    for ((plain, finished), indexed) in
        plain.outputs.iter().zip(&finished.outputs).zip(&indexed.outputs)
    {
        last = last.max(indexed.index + 1);
        assert!(finished.submitted <= plain.submitted, "{name}: {finished:?} after {plain:?}");
        assert_eq!(indexed.submitted, last, "{name}: {indexed:?} waited for a frame after it");
    }
}

macro_rules! streams {
    ($($codec:ty, $h265:literal: $($path:literal),+;)+) => {
        $($(comes_out_sooner_in_the_same_order::<$codec>(
            $path,
            include_bytes!(concat!("../../codec/", $path)),
            $h265,
        );)+)+
    };
}

#[test]
fn pictures_come_out_sooner_in_the_same_order() {
    streams! {
        H264, false:
            "h264/test_data/64x64-I-P-B-P.h264",
            "h264/test_data/64x64-I-P-B-P-high.h264",
            "h264/test_data/64x64-open-gop.h264",
            "h264/test_data/test-25fps.h264",
            "h264/test_data/test-25fps-interlaced.h264";
        H265, true:
            "h265/test_data/64x64-I-P-B-P.h265",
            "h265/test_data/bbb.h265",
            "h265/test_data/bear.h265",
            "h265/test_data/test-25fps.h265";
    }
}

/// C.5.2.2: a CRA picture after an end of sequence has the pictures that wait discarded. A client
/// whose index lists them before it has them already.
#[test]
fn an_index_has_the_pictures_out_that_the_next_sequence_would_discard() {
    let mut stream = units(include_bytes!("../../codec/h265/test_data/64x64-I-P-B-P.h265"), true);
    let shown_before = stream.iter().filter(|(unit, _)| unit[3] >> 1 & 0x3f < 32).count();
    // An end of sequence NAL unit, then the other stream's parameter sets and CRA picture.
    stream.push((vec![0, 0, 1, 36 << 1, 1], false));
    let next = units(include_bytes!("../../codec/h265/test_data/64x64-IDR-P-CRA.h265"), true);
    let (sets, slices): (Vec<_>, Vec<_>) =
        next.into_iter().partition(|(unit, _)| unit[3] >> 1 & 0x3f >= 32);
    let cra = slices.last().expect("the CRA picture").clone();
    assert_eq!(cra.0[3] >> 1 & 0x3f, 21);
    let mut begins = true;
    for (unit, _) in sets.into_iter().chain([cra]) {
        stream.push((unit, std::mem::take(&mut begins)));
    }

    let clients = for_each_client::<H265>(&stream);
    assert_eq!(wrong_with_any(&clients), None);
    let [plain, finished, indexed] = clients.map(|decoded| decoded.outputs.len());
    assert_eq!(indexed, shown_before + 1);
    assert!(plain < indexed && finished < indexed, "the stream discards pictures: {plain}");
}

/// An SPS that differs in nothing but `max_num_reorder_frames` begins no new format, and its limit
/// holds from its first picture on.
#[test]
fn a_new_reorder_limit_needs_no_new_format() {
    let stream = include_bytes!("../../codec/h264/test_data/64x64-I-P-B-P-high.h264");
    let first = units(stream, false);
    let position = first.iter().position(|(unit, _)| unit[3] & 0x1f == 7).expect("an SPS");
    let mut parser = Parser::default();
    let nalu = Nalu::next(&mut Cursor::new(&first[position].0[..])).unwrap();
    let sps = Rc::clone(parser.parse_sps(&nalu).unwrap());
    drop(parser);
    let mut sps = Rc::into_inner(sps).expect("the parser's was the other one");
    assert_eq!(sps.max_num_reorder_frames(), 1);
    sps.vui_parameters.max_num_reorder_frames = 3;
    let mut second = first.clone();
    second[position].0.clear();
    Synthesizer::<'_, Sps, _>::synthesize(3, &sps, &mut second[position].0, true).unwrap();

    let outputs = decode::<H264>(&[first, second].concat(), Client::Finishes);
    let seen: Vec<_> = outputs.outputs.iter().map(|o| (o.index, o.submitted)).collect();
    // I P B, in the order I B P. One waits at most, then three; the ends of a stream output all.
    assert_eq!(seen, [(0, 2), (2, 3), (1, 3), (3, 6), (5, 6), (4, 6)]);
}

/// The clients of a file, by its name. `None` for a container.
fn decode_file(path: &Path) -> Option<[Decoded; 3]> {
    let name = path.file_name()?.to_str()?.to_ascii_lowercase();
    if name.ends_with(".mp4") {
        return None;
    }
    let h265 = ["hevc", "__rext__", "__scc__", "h265"].iter().any(|mark| name.contains(mark));
    let units = units(&std::fs::read(path).expect("a readable stream"), h265);
    Some(if h265 { for_each_client::<H265>(&units) } else { for_each_client::<H264>(&units) })
}

/// Every H.264 and H.265 stream of the directory `CROS_CODECS_STREAMS` names (the ITU's
/// conformance suites) comes out whole and in order for every client. One line per stream goes to
/// standard output, to compare revisions by.
#[test]
#[ignore = "needs a directory of streams: CROS_CODECS_STREAMS"]
fn conformance_streams_come_out_in_order() {
    let dir = std::env::var_os("CROS_CODECS_STREAMS").expect("CROS_CODECS_STREAMS is a directory");
    let mut paths: Vec<_> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).collect();
    paths.sort();
    let next = AtomicUsize::new(0);
    let late = |decoded: &Decoded| -> usize {
        decoded.outputs.iter().map(|o| o.submitted - o.index - 1).sum()
    };
    let work = || {
        let mut lines = Vec::new();
        while let Some(path) = paths.get(next.fetch_add(1, Ordering::Relaxed)) {
            let Some(clients) = decode_file(path) else { continue };
            let wrong = wrong_with_any(&clients);
            let [plain, finished, indexed] = &clients;
            let name = path.file_name().unwrap().to_string_lossy();
            let indices: Vec<usize> = plain.outputs.iter().map(|o| o.index).collect();
            let line = format!(
                "{name}\t{}\tin_order={}\tlate={}\t{indices:?}\tfinished {} late {}\tindexed {} \
                 late {}\trefused {}\t{}",
                indices.len(),
                wrong.is_none(),
                late(plain),
                finished.outputs.len(),
                late(finished),
                indexed.outputs.len(),
                late(indexed),
                plain.refused.len(),
                wrong.as_deref().unwrap_or_default()
            );
            lines.push((line, wrong.is_none()));
        }
        lines
    };
    let mut lines: Vec<(String, bool)> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..32).map(|_| scope.spawn(work)).collect();
        workers.into_iter().flat_map(|worker| worker.join().unwrap()).collect()
    });
    lines.sort();
    assert!(!lines.is_empty(), "no stream was decoded");
    for (line, _) in &lines {
        println!("{line}");
    }
    let refused = lines.iter().filter(|(line, _)| !line.contains("\trefused 0\t")).count();
    println!("{} streams whole, {refused} with refused units", lines.len() - refused);
    let wrong = lines.iter().filter(|(_, right)| !right).count();
    assert_eq!(wrong, 0, "{wrong} of {} streams came out wrong", lines.len());
}
