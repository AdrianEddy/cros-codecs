// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! The order pictures come out in, on the host-only backend, which notes each picture's coded
//! video sequence and order count: however soon pictures are output, none follows a later one.

use std::io::Cursor;
use std::path::Path;
use std::rc::Rc;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use crate::codec::h264::parser::Nalu;
use crate::codec::h264::parser::Parser;
use crate::codec::h264::parser::Sps;
use crate::codec::h264::synthesizer::Synthesizer;
use crate::decoder::stateless::h264::H264;
use crate::decoder::stateless::h265::H265;
use crate::decoder::stateless::host_backend::HostBackend;
use crate::decoder::stateless::host_backend::HostFrame;
use crate::decoder::stateless::host_backend::HostHandle;
use crate::decoder::stateless::host_backend::PendingPicture;
use crate::decoder::stateless::DecodeError;
use crate::decoder::stateless::StatelessCodec;
use crate::decoder::stateless::StatelessDecoder;
use crate::decoder::stateless::StatelessDecoderBackendPicture;
use crate::decoder::stateless::StatelessVideoDecoder;
use crate::decoder::BlockingMode;
use crate::decoder::DecoderEvent;

/// A picture that came out.
#[derive(Clone, Debug)]
struct Output {
    /// Which one, in decoding order.
    index: usize,
    /// The timestamp it was decoded under.
    decoded_at: u64,
    /// Its coded video sequence and order count.
    order: (u32, i32),
    /// How many had been submitted when it came out.
    submitted: usize,
}

/// What the client tells the decoder.
#[derive(Clone, Copy)]
enum Client<'a> {
    /// Nothing but the units.
    Plain,
    /// Where each access unit ends.
    Finishes,
    /// That, and whose turn it is, from an index of every picture: here, how they came out before.
    KnowsTheOrder(&'a [Output]),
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
        if nal.len() < 3 {
            continue;
        }
        // Whether it is a slice, one that begins a picture, or a unit that belongs to the access
        // unit before it.
        let (slice, first_slice, trails) = if h265 {
            let kind = (nal[0] >> 1) & 0x3f;
            (kind < 32, nal[2] & 0x80 != 0, matches!(kind, 36..=38 | 40))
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

/// Decode `units`. What the decoder refuses is passed over.
fn decode<C>(units: &[(Vec<u8>, bool)], client: Client) -> Vec<Output>
where
    C: StatelessCodec,
    C::DecoderState<HostHandle, PendingPicture>: Default,
    HostBackend: StatelessDecoderBackendPicture<C, Picture = PendingPicture>,
    StatelessDecoder<C, HostBackend>: StatelessVideoDecoder<Handle = HostHandle>,
{
    let backend = HostBackend::with_failed_pictures();
    let mut decoder = StatelessDecoder::<C, HostBackend>::new(backend, BlockingMode::Blocking)
        .expect("a decoder on the host backend");
    let mut outputs = Vec::new();
    let mut take = |decoder: &mut StatelessDecoder<C, HostBackend>| {
        while let Some(event) = decoder.next_event() {
            if let DecoderEvent::FrameReady(handle) = event {
                outputs.push(Output {
                    index: handle.picture.index,
                    decoded_at: handle.picture.decoded_at,
                    order: handle.picture.order.get(),
                    submitted: decoder.backend.submitted(),
                });
            }
        }
    };
    for (timestamp, (unit, begins)) in units.iter().enumerate() {
        if *begins && !matches!(client, Client::Plain) {
            let _ = decoder.finish_access_unit();
            if let Client::KnowsTheOrder(index) = client {
                decoder.output_due(&mut |at| {
                    // `timestamp` is that of the first unit still to come.
                    index.iter().find(|p| p.decoded_at == at).is_some_and(|next| {
                        let mut to_come = index.iter().filter(|p| p.decoded_at >= timestamp as u64);
                        to_come.all(|p| p.order > next.order)
                    })
                });
            }
            take(&mut decoder);
        }
        // A new format is announced once, and once more after what was decoded has come out.
        for _ in 0..4 {
            let decoded = decoder.decode(timestamp as u64, unit, &mut || Some(HostFrame));
            take(&mut decoder);
            if !matches!(decoded, Err(DecodeError::CheckEvents)) {
                break;
            }
        }
    }
    let _ = decoder.flush();
    take(&mut decoder);
    outputs
}

/// The pictures of a file as `client` gets them. `None` for a container.
fn decode_file(path: &Path, client: Client) -> Option<Vec<Output>> {
    let name = path.file_name()?.to_str()?.to_ascii_lowercase();
    if name.ends_with(".mp4") {
        return None;
    }
    let h265 = ["hevc", "__rext__", "__scc__", "h265"].iter().any(|mark| name.contains(mark));
    let units = units(&std::fs::read(path).expect("a readable stream"), h265);
    Some(if h265 { decode::<H265>(&units, client) } else { decode::<H264>(&units, client) })
}

/// Whether `sooner` came out in the order of `plain`: all of it, and perhaps pictures
/// that `plain` gave up for a `no_output_of_prior_pics_flag` that came before their turn.
fn same_order(plain: &[Output], sooner: &[Output]) -> bool {
    let mut sooner = sooner.iter();
    plain.iter().all(|p| sooner.any(|s| s.index == p.index))
}

/// `stream` comes out the same, and never later, the more the client says; and as soon as every
/// picture before it is decoded where the client knows them all.
fn comes_out_sooner_in_the_same_order<C>(name: &str, stream: &[u8], h265: bool)
where
    C: StatelessCodec,
    C::DecoderState<HostHandle, PendingPicture>: Default,
    HostBackend: StatelessDecoderBackendPicture<C, Picture = PendingPicture>,
    StatelessDecoder<C, HostBackend>: StatelessVideoDecoder<Handle = HostHandle>,
{
    let units = units(stream, h265);
    let plain = decode::<C>(&units, Client::Plain);
    assert!(plain.len() > 2, "{name}");
    assert!(plain.windows(2).all(|w| w[0].order < w[1].order), "{name}: out of order");
    let finished = decode::<C>(&units, Client::Finishes);
    let known = decode::<C>(&units, Client::KnowsTheOrder(&plain));
    let indices = |outputs: &[Output]| outputs.iter().map(|o| o.index).collect::<Vec<_>>();
    assert_eq!(indices(&finished), indices(&plain), "{name}");
    assert_eq!(indices(&known), indices(&plain), "{name}");
    let mut last = 0;
    for ((plain, finished), known) in plain.iter().zip(&finished).zip(&known) {
        last = last.max(known.index + 1);
        assert!(finished.submitted <= plain.submitted, "{name}: {finished:?} after {plain:?}");
        assert_eq!(known.submitted, last, "{name}: {known:?} waited for a picture after it");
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
    let seen: Vec<_> = outputs.iter().map(|o| (o.index, o.submitted)).collect();
    // I P B, in the order I B P. One waits at most, then three; the ends of a stream output all.
    assert_eq!(seen, [(0, 2), (2, 3), (1, 3), (3, 6), (5, 6), (4, 6)]);
}

/// Every H.264 and H.265 stream of the directory `CROS_CODECS_STREAMS` names (the ITU's
/// conformance suites) comes out in order, and in the same one for every client. One line per
/// stream goes to standard output, to compare revisions by.
#[test]
#[ignore = "needs a directory of streams: CROS_CODECS_STREAMS"]
fn conformance_streams_come_out_in_order() {
    let dir = std::env::var_os("CROS_CODECS_STREAMS").expect("CROS_CODECS_STREAMS is a directory");
    let mut paths: Vec<_> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).collect();
    paths.sort();
    let next = AtomicUsize::new(0);
    let late =
        |outputs: &[Output]| -> usize { outputs.iter().map(|o| o.submitted - o.index - 1).sum() };
    let work = || {
        let mut lines = Vec::new();
        while let Some(path) = paths.get(next.fetch_add(1, Ordering::Relaxed)) {
            let Some(plain) = decode_file(path, Client::Plain) else { continue };
            let known = decode_file(path, Client::KnowsTheOrder(&plain)).unwrap();
            let finished = decode_file(path, Client::Finishes).unwrap();
            // Colour planes coded apart are pictures of one order count here, and one access unit
            // that `units` takes for three.
            let planes_apart = plain.windows(2).any(|w| w[0].order == w[1].order);
            let in_order = plain.windows(2).all(|w| w[0].order <= w[1].order)
                && (planes_apart || (same_order(&plain, &finished) && same_order(&plain, &known)));
            let name = path.file_name().unwrap().to_string_lossy();
            let indices: Vec<usize> = plain.iter().map(|o| o.index).collect();
            let line = format!(
                "{name}\t{}\tin_order={in_order}\tlate={}\t{indices:?}\tknown {} late {}",
                plain.len(),
                late(&plain),
                known.len(),
                late(&known)
            );
            lines.push((line, in_order));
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
    let wrong = lines.iter().filter(|(_, in_order)| !in_order).count();
    assert_eq!(wrong, 0, "{wrong} of {} streams came out in the wrong order", lines.len());
}
