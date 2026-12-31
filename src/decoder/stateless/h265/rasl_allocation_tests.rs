// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! F4: HEVC RASL pictures are decided before backend surface allocation (`new_picture`), so a
//! buffer pool sized to the DPB never runs dry on dropped RASL pictures.
//!
//! `first_picture_after_eos` and `first_picture_in_bitstream` are cleared only once a picture is
//! actually begun or dropped (never before a `NotEnoughOutputBuffers` retry), and continuation
//! slices (`first_slice_segment_in_pic_flag == 0`) of a dropped RASL picture are skipped cleanly.

use std::io::Cursor;
use std::rc::Rc;

use crate::codec::h265::parser::Nalu;
use crate::codec::h265::parser::NaluType;
use crate::codec::h265::parser::Parser;
use crate::codec::h265::parser::Pps;
use crate::codec::h265::parser::ShortTermRefPicSet;
use crate::codec::h265::parser::SliceHeader;
use crate::codec::h265::parser::SliceType;
use crate::codec::h265::parser::Sps;
use crate::codec::h265::synthesizer::Synthesizer;
use crate::decoder::stateless::h265::forget_stream_tests::new_decoder;
use crate::decoder::stateless::h265::forget_stream_tests::picture;
use crate::decoder::stateless::h265::forget_stream_tests::Decoder;
use crate::decoder::stateless::h265::forget_stream_tests::VIDEO;
use crate::decoder::stateless::host_backend::HostFrame;
use crate::decoder::stateless::DecodeError;
use crate::decoder::stateless::StatelessVideoDecoder;
use crate::decoder::DecodedHandle;
use crate::decoder::DecoderEvent;

const EOS: [u8; 6] = [0, 0, 0, 1, (NaluType::EosNut as u8) << 1, 1];

fn base_pps() -> Pps {
    let mut parser = Parser::default();
    for unit in picture(VIDEO, 0, &[]) {
        let nalu = Nalu::next(&mut Cursor::new(&unit[..])).expect("a NAL unit");
        match nalu.header.type_ {
            NaluType::SpsNut => drop(parser.parse_sps(&nalu).expect("SPS")),
            NaluType::PpsNut => drop(parser.parse_pps(&nalu).expect("PPS")),
            _ => (),
        }
    }
    let mut pps = Pps::clone(parser.get_pps(0).expect("PPS 0"));
    let mut sps = Sps::clone(&pps.sps);
    sps.max_num_reorder_pics = [2; 7];
    sps.max_latency_increase_plus1 = [0; 7];
    sps.max_dec_pic_buffering_minus1 = [3; 7];
    pps.sps = Rc::new(sps);
    pps
}

fn sps_and_pps(pps: &Pps) -> Vec<Vec<u8>> {
    let (mut sps_unit, mut pps_unit) = (Vec::new(), Vec::new());
    Synthesizer::<'_, Sps, _>::synthesize(&pps.sps, &mut sps_unit, true).expect("SPS");
    Synthesizer::<'_, Pps, _>::synthesize(pps, &mut pps_unit, true).expect("PPS");
    vec![sps_unit, pps_unit]
}

fn synth_slice(type_: NaluType, header: &SliceHeader, pps: &Pps) -> Vec<u8> {
    let mut unit = Vec::new();
    Synthesizer::<'_, SliceHeader, _>::synthesize(type_, header, &pps.sps, pps, &mut unit, true)
        .expect("slice header");
    unit
}

fn st_rps(deltas: &[(i32, bool)]) -> ShortTermRefPicSet {
    let mut rps = ShortTermRefPicSet::default();
    for &(delta, used) in deltas {
        if delta < 0 {
            let i = usize::from(rps.num_negative_pics);
            rps.delta_poc_s0[i] = delta;
            rps.used_by_curr_pic_s0[i] = used;
            rps.num_negative_pics += 1;
        } else {
            let i = usize::from(rps.num_positive_pics);
            rps.delta_poc_s1[i] = delta;
            rps.used_by_curr_pic_s1[i] = used;
            rps.num_positive_pics += 1;
        }
        rps.num_delta_pocs += 1;
    }
    rps
}

fn drain_events(decoder: &mut Decoder, outputs: &mut Vec<u64>) {
    while let Some(event) = decoder.next_event() {
        if let DecoderEvent::FrameReady(handle) = event {
            outputs.push(handle.timestamp());
        }
    }
}

fn feed_unit_counting(
    decoder: &mut Decoder,
    timestamp: u64,
    unit: &[u8],
    outputs: &mut Vec<u64>,
    alloc_calls: &mut usize,
) -> Result<(), DecodeError> {
    let mut consumed = 0;
    while consumed < unit.len() {
        let res = decoder.decode(timestamp, &unit[consumed..], &mut || {
            *alloc_calls += 1;
            Some(HostFrame)
        });
        drain_events(decoder, outputs);
        match res {
            Ok(n) => consumed += n,
            Err(DecodeError::CheckEvents) => (),
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Entering at a CRA picture drops its RASL pictures (including multi-slice RASL pictures)
/// without ever invoking `new_picture` or `alloc_cb`, so surface allocations equal output
/// pictures exactly.
#[test]
fn rasl_pictures_at_cra_entry_allocate_zero_surfaces() {
    let pps = base_pps();
    let param_sets = sps_and_pps(&pps);

    let cra = synth_slice(
        NaluType::CraNut,
        &SliceHeader {
            first_slice_segment_in_pic_flag: true,
            type_: SliceType::I,
            pic_order_cnt_lsb: 8,
            ..Default::default()
        },
        &pps,
    );
    // Two multi-slice RASL pictures (POC 4 and POC 6) referencing before the CRA.
    let rasl_1_hdr = SliceHeader {
        first_slice_segment_in_pic_flag: true,
        type_: SliceType::B,
        pic_order_cnt_lsb: 4,
        short_term_ref_pic_set: st_rps(&[(-4, true), (4, true)]),
        ..Default::default()
    };
    let rasl_1_slice0 = synth_slice(NaluType::RaslR, &rasl_1_hdr, &pps);
    let rasl_1_slice1 = synth_slice(
        NaluType::RaslR,
        &SliceHeader { first_slice_segment_in_pic_flag: false, segment_address: 1, ..rasl_1_hdr },
        &pps,
    );
    let rasl_2_hdr = SliceHeader {
        first_slice_segment_in_pic_flag: true,
        type_: SliceType::B,
        pic_order_cnt_lsb: 6,
        short_term_ref_pic_set: st_rps(&[(-2, true), (2, true)]),
        ..Default::default()
    };
    let rasl_2_slice0 = synth_slice(NaluType::RaslN, &rasl_2_hdr, &pps);
    let rasl_2_slice1 = synth_slice(
        NaluType::RaslN,
        &SliceHeader { first_slice_segment_in_pic_flag: false, segment_address: 1, ..rasl_2_hdr },
        &pps,
    );
    let trail_1 = synth_slice(
        NaluType::TrailR,
        &SliceHeader {
            first_slice_segment_in_pic_flag: true,
            type_: SliceType::P,
            pic_order_cnt_lsb: 12,
            short_term_ref_pic_set: st_rps(&[(-4, true)]),
            ..Default::default()
        },
        &pps,
    );
    let trail_2 = synth_slice(
        NaluType::TrailR,
        &SliceHeader {
            first_slice_segment_in_pic_flag: true,
            type_: SliceType::P,
            pic_order_cnt_lsb: 16,
            short_term_ref_pic_set: st_rps(&[(-4, true)]),
            ..Default::default()
        },
        &pps,
    );

    let mut decoder = new_decoder();
    let mut outputs = Vec::new();
    let mut alloc_calls = 0usize;

    for ps in &param_sets {
        feed_unit_counting(&mut decoder, 0, ps, &mut outputs, &mut alloc_calls).expect("ps");
    }
    feed_unit_counting(&mut decoder, 10, &cra, &mut outputs, &mut alloc_calls).expect("CRA");
    assert_eq!(alloc_calls, 1, "CRA allocates one surface");
    assert_eq!(decoder.backend.allocated(), 1);

    // Feed both multi-slice RASL pictures: ZERO allocations and ZERO errors.
    feed_unit_counting(&mut decoder, 11, &rasl_1_slice0, &mut outputs, &mut alloc_calls)
        .expect("RASL 1 slice 0");
    feed_unit_counting(&mut decoder, 11, &rasl_1_slice1, &mut outputs, &mut alloc_calls)
        .expect("RASL 1 slice 1");
    feed_unit_counting(&mut decoder, 12, &rasl_2_slice0, &mut outputs, &mut alloc_calls)
        .expect("RASL 2 slice 0");
    feed_unit_counting(&mut decoder, 12, &rasl_2_slice1, &mut outputs, &mut alloc_calls)
        .expect("RASL 2 slice 1");
    assert_eq!(alloc_calls, 1, "dropped RASL pictures must not ask the backend for surfaces");
    assert_eq!(decoder.backend.allocated(), 1);

    feed_unit_counting(&mut decoder, 13, &trail_1, &mut outputs, &mut alloc_calls)
        .expect("Trail 1");
    feed_unit_counting(&mut decoder, 14, &trail_2, &mut outputs, &mut alloc_calls)
        .expect("Trail 2");
    decoder.flush().expect("flush");
    drain_events(&mut decoder, &mut outputs);

    assert_eq!(outputs, vec![10, 13, 14], "exact output order: CRA then trailing pictures");
    assert_eq!(alloc_calls, outputs.len(), "allocations == output pictures");
    assert_eq!(decoder.backend.allocated(), outputs.len());
    assert_eq!(decoder.backend.submitted(), outputs.len());
}

/// If the CRA picture first hits `NotEnoughOutputBuffers`, `first_picture_in_bitstream` and
/// `first_picture_after_eos` must NOT have been cleared yet, so the retried CRA still sets
/// `irap_no_rasl_output_flag = true` and subsequent RASL pictures are dropped without allocation.
#[test]
fn cra_retry_after_not_enough_output_buffers_still_drops_rasl_without_allocation() {
    let pps = base_pps();
    let param_sets = sps_and_pps(&pps);

    let cra = synth_slice(
        NaluType::CraNut,
        &SliceHeader {
            first_slice_segment_in_pic_flag: true,
            type_: SliceType::I,
            pic_order_cnt_lsb: 8,
            ..Default::default()
        },
        &pps,
    );
    let rasl = synth_slice(
        NaluType::RaslN,
        &SliceHeader {
            first_slice_segment_in_pic_flag: true,
            type_: SliceType::B,
            pic_order_cnt_lsb: 4,
            short_term_ref_pic_set: st_rps(&[(-4, true), (4, true)]),
            ..Default::default()
        },
        &pps,
    );
    let trail = synth_slice(
        NaluType::TrailR,
        &SliceHeader {
            first_slice_segment_in_pic_flag: true,
            type_: SliceType::P,
            pic_order_cnt_lsb: 12,
            short_term_ref_pic_set: st_rps(&[(-4, true)]),
            ..Default::default()
        },
        &pps,
    );

    let mut decoder = new_decoder();
    let mut outputs = Vec::new();
    let mut alloc_calls = 0usize;

    for ps in &param_sets {
        feed_unit_counting(&mut decoder, 0, ps, &mut outputs, &mut alloc_calls).expect("ps");
    }

    // First attempt on CRA: pool is empty -> NotEnoughOutputBuffers(1).
    let res = decoder.decode(1, &cra, &mut || None);
    assert!(matches!(res, Err(DecodeError::NotEnoughOutputBuffers(1))), "{res:?}");
    assert_eq!(decoder.backend.allocated(), 0);

    // Retry CRA with a buffer available.
    feed_unit_counting(&mut decoder, 1, &cra, &mut outputs, &mut alloc_calls).expect("CRA retry");
    assert_eq!(alloc_calls, 1);

    // RASL arrives with an empty pool (alloc_cb returns None!): because RASL is dropped BEFORE
    // calling `new_picture`, it succeeds without `NotEnoughOutputBuffers` and without allocation!
    let res = decoder.decode(2, &rasl, &mut || None);
    assert_eq!(res.expect("RASL dropped without needing a buffer"), rasl.len());
    assert_eq!(decoder.backend.allocated(), 1);

    feed_unit_counting(&mut decoder, 3, &trail, &mut outputs, &mut alloc_calls).expect("Trail");
    decoder.flush().expect("flush");
    drain_events(&mut decoder, &mut outputs);

    assert_eq!(outputs, vec![1, 3]);
    assert_eq!(decoder.backend.allocated(), 2);
}

/// A CRA in the middle of a stream (without EOS) decodes its RASL pictures normally, while a CRA
/// after an EOS drops its RASL pictures without allocation.
#[test]
fn mid_stream_cra_decodes_rasl_and_post_eos_cra_drops_rasl_without_allocation() {
    let pps = base_pps();
    let param_sets = sps_and_pps(&pps);

    let idr = synth_slice(
        NaluType::IdrNLp,
        &SliceHeader {
            first_slice_segment_in_pic_flag: true,
            type_: SliceType::I,
            pic_order_cnt_lsb: 0,
            ..Default::default()
        },
        &pps,
    );
    let cra_mid = synth_slice(
        NaluType::CraNut,
        &SliceHeader {
            first_slice_segment_in_pic_flag: true,
            type_: SliceType::I,
            pic_order_cnt_lsb: 8,
            ..Default::default()
        },
        &pps,
    );
    let rasl_mid = synth_slice(
        NaluType::RaslN,
        &SliceHeader {
            first_slice_segment_in_pic_flag: true,
            type_: SliceType::B,
            pic_order_cnt_lsb: 4,
            short_term_ref_pic_set: st_rps(&[(-4, true), (4, true)]),
            ..Default::default()
        },
        &pps,
    );
    let trail_mid = synth_slice(
        NaluType::TrailR,
        &SliceHeader {
            first_slice_segment_in_pic_flag: true,
            type_: SliceType::P,
            pic_order_cnt_lsb: 12,
            short_term_ref_pic_set: st_rps(&[(-4, true)]),
            ..Default::default()
        },
        &pps,
    );
    let cra_after_eos = synth_slice(
        NaluType::CraNut,
        &SliceHeader {
            first_slice_segment_in_pic_flag: true,
            type_: SliceType::I,
            pic_order_cnt_lsb: 16,
            ..Default::default()
        },
        &pps,
    );
    let rasl_after_eos = synth_slice(
        NaluType::RaslN,
        &SliceHeader {
            first_slice_segment_in_pic_flag: true,
            type_: SliceType::B,
            pic_order_cnt_lsb: 12,
            short_term_ref_pic_set: st_rps(&[(-4, true), (4, true)]),
            ..Default::default()
        },
        &pps,
    );

    let mut decoder = new_decoder();
    let mut outputs = Vec::new();
    let mut alloc_calls = 0usize;

    for ps in &param_sets {
        feed_unit_counting(&mut decoder, 0, ps, &mut outputs, &mut alloc_calls).expect("ps");
    }
    feed_unit_counting(&mut decoder, 1, &idr, &mut outputs, &mut alloc_calls).expect("IDR");
    feed_unit_counting(&mut decoder, 2, &cra_mid, &mut outputs, &mut alloc_calls).expect("CRA mid");
    feed_unit_counting(&mut decoder, 3, &rasl_mid, &mut outputs, &mut alloc_calls)
        .expect("RASL mid");
    feed_unit_counting(&mut decoder, 4, &trail_mid, &mut outputs, &mut alloc_calls)
        .expect("Trail mid");
    assert_eq!(alloc_calls, 4, "mid-stream RASL is decoded and allocates a surface");

    // Flush the first coded video sequence cleanly before EOS -> SPS -> CRA -> RASL.
    decoder.flush().expect("flush before EOS");
    drain_events(&mut decoder, &mut outputs);
    assert_eq!(outputs, vec![1, 3, 2, 4], "mid-stream RASL outputs before CRA in POC order");

    // Feed SPS (to exit Reset state) + EOS + CRA + RASL: CRA starts a new CVS with
    // no_rasl_output_flag = true, so the RASL picture allocates zero surfaces.
    feed_unit_counting(&mut decoder, 4, &param_sets[0], &mut outputs, &mut alloc_calls)
        .expect("SPS");
    feed_unit_counting(&mut decoder, 4, &EOS, &mut outputs, &mut alloc_calls).expect("EOS");
    feed_unit_counting(&mut decoder, 5, &cra_after_eos, &mut outputs, &mut alloc_calls)
        .expect("CRA after EOS");
    assert_eq!(alloc_calls, 5);

    feed_unit_counting(&mut decoder, 6, &rasl_after_eos, &mut outputs, &mut alloc_calls)
        .expect("RASL after EOS");
    assert_eq!(alloc_calls, 5, "post-EOS RASL allocates zero surfaces");

    decoder.flush().expect("flush");
    drain_events(&mut decoder, &mut outputs);

    // Output order: IDR (1), RASL mid (3), CRA mid (2), Trail mid (4), CRA after EOS (5).
    assert_eq!(outputs, vec![1, 3, 2, 4, 5]);
    assert_eq!(decoder.backend.allocated(), 5);
    assert_eq!(decoder.backend.submitted(), 5);
}

/// The parameter sets that come with a RASL picture that is dropped are in force after it. So are
/// those of an access unit that the client doesn't feed, once it hands them over, and decoding
/// begins at a CRA picture that brings none.
#[test]
fn the_parameter_sets_of_dropped_pictures_stay_in_force() {
    let pps = base_pps();
    let picture = |type_, pps: &Pps, lsb, refs: &[(i32, bool)]| {
        let header = SliceHeader {
            first_slice_segment_in_pic_flag: true,
            pic_parameter_set_id: pps.pic_parameter_set_id,
            type_: if refs.is_empty() { SliceType::I } else { SliceType::P },
            pic_order_cnt_lsb: lsb,
            short_term_ref_pic_set: st_rps(refs),
            ..Default::default()
        };
        synth_slice(type_, &header, pps)
    };
    // PPSs that nothing but the dropped pictures' access units carry.
    let [with_rasl, not_fed] = [1, 2].map(|id| Pps { pic_parameter_set_id: id, ..pps.clone() });
    let [with_rasl_unit, not_fed_unit] =
        [&with_rasl, &not_fed].map(|pps| sps_and_pps(pps).remove(1));

    let mut decoder = new_decoder();
    let (mut outputs, mut allocated) = (Vec::new(), 0);
    let mut feed = |decoder: &mut Decoder, timestamp, unit: &[u8]| {
        feed_unit_counting(decoder, timestamp, unit, &mut outputs, &mut allocated)
            .expect("decodes");
    };
    for unit in &sps_and_pps(&pps) {
        feed(&mut decoder, 0, unit);
    }
    feed(&mut decoder, 1, &picture(NaluType::CraNut, &pps, 8, &[]));
    feed(&mut decoder, 2, &with_rasl_unit);
    feed(&mut decoder, 2, &picture(NaluType::RaslN, &with_rasl, 4, &[(-4, true)]));
    feed(&mut decoder, 3, &picture(NaluType::TrailR, &with_rasl, 12, &[(-4, true)]));

    decoder.flush().expect("flush");
    decoder.keep_parameter_set(&not_fed_unit).expect("a PPS");
    let skipped = picture(NaluType::TrailR, &not_fed, 16, &[(-4, true)]);
    decoder.keep_parameter_set(&skipped).expect("a slice is no parameter set");
    decoder.begin_at_next_unit();
    feed(&mut decoder, 5, &picture(NaluType::CraNut, &not_fed, 8, &[]));
    decoder.flush().expect("flush");
    drain_events(&mut decoder, &mut outputs);
    assert_eq!(outputs, [1, 3, 5]);
}
