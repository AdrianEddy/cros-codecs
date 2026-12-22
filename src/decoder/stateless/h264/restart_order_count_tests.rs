// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! A decoder restarted at a recovery point, whose picture states only the low bits of its order
//! count, counts the pictures from there on past every picture before the restart, and as far apart
//! as in a decode with no restart. One of them that took the count of a picture from before it was
//! mistaken for that picture by AMD's firmware, through VA-API and Vulkan Video alike.
//!
//! On the host-only backend (`host_backend`) over `64x64-open-gop.h264`, whose key frames after the
//! first are recovery points.
//!
//! Order counts of type 1 and 2 follow from `frame_num`, so a restart picture took the count of the
//! picture before it that shared its `frame_num`: those count on by whole ranges of `frame_num`.

use std::io::Cursor;

use crate::codec::h264::parser::Nalu;
use crate::codec::h264::parser::NaluType;
use crate::codec::h264::parser::SpsBuilder;
use crate::codec::h264::picture::PictureData;
use crate::decoder::stateless::h264::H264;
use crate::decoder::stateless::host_backend::HostBackend;
use crate::decoder::stateless::host_backend::HostFrame;
use crate::decoder::stateless::DecodeError;
use crate::decoder::stateless::StatelessDecoder;
use crate::decoder::stateless::StatelessVideoDecoder;
use crate::decoder::BlockingMode;

/// Decode `units`: the order count of each picture they start.
fn order_counts(
    decoder: &mut StatelessDecoder<H264, HostBackend>,
    units: &[(NaluType, Vec<u8>)],
) -> Vec<i32> {
    let mut counts = Vec::new();
    for (kind, unit) in units {
        while let Err(e) = decoder.decode(0, unit, &mut || Some(HostFrame)) {
            assert!(matches!(e, DecodeError::CheckEvents), "{e}");
            while decoder.next_event().is_some() {}
        }
        while decoder.next_event().is_some() {}
        // One slice a picture.
        if matches!(kind, NaluType::Slice | NaluType::SliceIdr) {
            counts.push(decoder.codec.current_pic.as_ref().expect("a picture").pic.pic_order_cnt);
        }
    }
    counts
}

#[test]
fn a_restart_counts_its_pictures_past_the_ones_before_it() {
    let stream = include_bytes!("../../../codec/h264/test_data/64x64-open-gop.h264");
    let mut cursor = Cursor::new(&stream[..]);
    let mut units = Vec::new();
    while let Ok(nalu) = Nalu::next(&mut cursor) {
        units.push((nalu.header.type_, [&[0, 0, 0, 1][..], nalu.as_ref()].concat()));
    }
    // Each key frame starts with an SPS.
    let starts: Vec<usize> =
        (0..units.len()).filter(|&i| units[i].0 == NaluType::Sps).chain([units.len()]).collect();
    let group = |i: usize| &units[starts[i]..starts[i + 1]];
    let new_decoder = || {
        StatelessDecoder::<H264, HostBackend>::new(HostBackend::default(), BlockingMode::Blocking)
            .expect("a decoder on the host backend")
    };

    let mut unbroken = new_decoder();
    let first = order_counts(&mut unbroken, group(0));
    let second = order_counts(&mut unbroken, group(1));
    let from_the_entry = |counts: &[i32]| counts.iter().map(|c| c - counts[0]).collect::<Vec<_>>();

    // Restarted once the first `before` units (a picture, or the whole group) were decoded, once
    // or as often as a user may scrub through a file with no IDR picture but its first: the counts
    // start over where they would leave their range.
    for (before, restarts, starts_over) in [(4, 1, 0), (group(0).len(), 10_000, 1)] {
        let mut decoder = new_decoder();
        let mut highest = *order_counts(&mut decoder, &group(0)[..before]).iter().max().unwrap();
        assert!(highest <= *first.iter().max().unwrap());
        let mut started_over = 0;
        for restart in 0..restarts {
            decoder.flush().expect("flush");
            let units = if restart == 0 { group(1) } else { &group(1)[..4] };
            let counts = order_counts(&mut decoder, units);
            let whole = &from_the_entry(&second)[..counts.len()];
            assert_eq!(from_the_entry(&counts), whole, "restart {restart}: the distances");
            started_over += i32::from(counts.iter().any(|&count| count <= highest));
            highest = *counts.iter().max().unwrap();
        }
        assert_eq!(started_over, starts_over, "after {before} units, {restarts} restarts");
    }
}

#[test]
fn a_restart_counts_past_the_frame_numbers_before_it() {
    for order_cnt_type in [1, 2] {
        let mut sps =
            SpsBuilder::new().pic_order_cnt_type(order_cnt_type).max_frame_num(16).build();
        let sps = std::rc::Rc::get_mut(&mut sps).expect("a fresh SPS");
        // Type 1 counts by a cycle of two frames, 2 and 4 apart.
        sps.num_ref_frames_in_pic_order_cnt_cycle = 2;
        sps.offset_for_ref_frame[..2].copy_from_slice(&[2, 4]);
        sps.expected_delta_per_pic_order_cnt_cycle = 6;

        let mut decoder = StatelessDecoder::<H264, HostBackend>::new(
            HostBackend::default(),
            BlockingMode::Blocking,
        )
        .expect("a decoder on the host backend");
        // The counts of the pictures of `frame_nums`, the last one with MMCO 5 if `ends`.
        let count = |decoder: &mut StatelessDecoder<H264, HostBackend>,
                     frame_nums: std::ops::Range<u32>,
                     ends: bool| {
            let last = frame_nums.end - 1;
            let counts = frame_nums.map(|frame_num| {
                let mut pic = PictureData::default();
                pic.pic_order_cnt_type = order_cnt_type;
                pic.frame_num = frame_num;
                pic.nal_ref_idc = 1;
                decoder.codec.compute_pic_order_count(&mut pic, sps).expect("counts in range");
                pic.has_mmco_5 = ends && frame_num == last;
                decoder.codec.prev_pic_info.fill(&pic);
                pic.pic_order_cnt
            });
            counts.collect::<Vec<_>>()
        };
        let distances = |counts: &[i32]| counts.iter().map(|c| c - counts[0]).collect::<Vec<_>>();

        let unbroken = count(&mut decoder, 5..11, false);
        let mut before = unbroken.clone();
        // As often as a user may scrub through a file: the counts start over at times, well after
        // the pictures of the same counts.
        for restart in 0..10_000 {
            decoder.flush().expect("flush");
            let after = count(&mut decoder, 5..11, restart % 3 == 0);
            assert_eq!(distances(&after), distances(&unbroken), "restart {restart}");
            assert!(
                after.iter().all(|count| !before.contains(count)),
                "type {order_cnt_type}, restart {restart}: {after:?} after {before:?}"
            );
            before = after;
        }
    }
}
