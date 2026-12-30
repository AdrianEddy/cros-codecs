// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! F11b: opt-in failed pictures and missing-reference reporting (`keeps_failed_pictures() == true`)
//! over the host-only backend (`host_backend`).
//!
//! Covers:
//! - H.264 named cases 3, 6, 7, 9, 10 (both tables), 11, 12 (both tables) of `05-decode.md` §6.6
//! - HEVC named cases 4, 5, 8 of `05-decode.md` §6.6
//! - H.264 leading pictures (`64x64-open-gop.h264`), inferred frames named by list commands,
//!   occupied long-term index freed when MMCO 3 names a missing picture, unreadable continuation
//!   vs. first slices, and disallowed `frame_num` gaps
//! - HEVC unreadable continuation vs. first slices
//! - VP9 size-change inter frames with empty slots, `show_existing_frame` on empty slot, and
//!   unreadable headers
//! - AV1 empty reference slots, `show_existing_frame` on empty slot, corrupted tile groups, and
//!   unreadable frame headers

use std::collections::HashSet;
use std::io::Cursor;
use std::rc::Rc;

use crate::bitstream_utils::IvfIterator;
use crate::codec::av1::parser::FrameHeaderObu as Av1FrameHeaderObu;
use crate::codec::av1::parser::StreamInfo as Av1StreamInfo;
use crate::codec::av1::parser::TileGroupObu as Av1TileGroupObu;
use crate::codec::av1::parser::NUM_REF_FRAMES as AV1_NUM_REF_FRAMES;
use crate::codec::av1::test_streams::length_delimited;
use crate::codec::av1::test_streams::low_overhead;
use crate::codec::av1::test_streams::Frame as Av1Frame;
use crate::codec::av1::test_streams::Sequence as Av1Sequence;
use crate::codec::av1::test_streams::TestObu;
use crate::codec::av1::test_streams::INTER_FRAME as AV1_INTER_FRAME;
use crate::codec::h264::parser::MaxLongTermFrameIdx;
use crate::codec::h264::parser::Nalu as H264Nalu;
use crate::codec::h264::parser::NaluType as H264NaluType;
use crate::codec::h264::parser::Parser as H264Parser;
use crate::codec::h264::parser::Pps as H264Pps;
use crate::codec::h264::parser::RefPicListModification;
use crate::codec::h264::parser::RefPicMarking;
use crate::codec::h264::parser::RefPicMarkingInner;
use crate::codec::h264::parser::SliceHeader as H264SliceHeader;
use crate::codec::h264::parser::SliceType as H264SliceType;
use crate::codec::h264::parser::Sps as H264Sps;
use crate::codec::h264::synthesizer::Synthesizer as H264Synthesizer;
use crate::codec::h265::parser::Nalu as H265Nalu;
use crate::codec::h265::parser::NaluType as H265NaluType;
use crate::codec::h265::parser::Parser as H265Parser;
use crate::codec::h265::parser::Pps as H265Pps;
use crate::codec::h265::parser::ShortTermRefPicSet;
use crate::codec::h265::parser::SliceHeader as H265SliceHeader;
use crate::codec::h265::parser::SliceType as H265SliceType;
use crate::codec::h265::parser::Sps as H265Sps;
use crate::codec::h265::synthesizer::Synthesizer as H265Synthesizer;
use crate::decoder::stateless::av1::Av1;
use crate::decoder::stateless::av1::StatelessAV1DecoderBackend;
use crate::decoder::stateless::h264::list_command_tests::name_references;
use crate::decoder::stateless::h264::list_command_tests::SliceReferences;
use crate::decoder::stateless::h264::MissingRef;
use crate::decoder::stateless::h264::H264;
use crate::decoder::stateless::h265::forget_stream_tests::picture as h265_picture;
use crate::decoder::stateless::h265::forget_stream_tests::VIDEO as H265_VIDEO;
use crate::decoder::stateless::h265::H265;
use crate::decoder::stateless::host_backend::HostBackend;
use crate::decoder::stateless::host_backend::HostFrame;
use crate::decoder::stateless::host_backend::HostHandle;
use crate::decoder::stateless::host_backend::PendingPicture;
use crate::decoder::stateless::lost_reference_tests::clean_decode;
use crate::decoder::stateless::lost_reference_tests::h264_allow_gaps;
use crate::decoder::stateless::lost_reference_tests::h264_stream;
use crate::decoder::stateless::lost_reference_tests::AccessUnit;
use crate::decoder::stateless::lost_reference_tests::Stream;
use crate::decoder::stateless::vp9::Vp9;
use crate::decoder::stateless::DecodeError;
use crate::decoder::stateless::NewPictureResult;
use crate::decoder::stateless::StatelessBackendError;
use crate::decoder::stateless::StatelessBackendResult;
use crate::decoder::stateless::StatelessCodec;
use crate::decoder::stateless::StatelessDecoder;
use crate::decoder::stateless::StatelessDecoderBackend;
use crate::decoder::stateless::StatelessDecoderBackendPicture;
use crate::decoder::stateless::StatelessVideoDecoder;
use crate::decoder::BlockingMode;
use crate::decoder::DecoderEvent;
use crate::decoder::StreamInfo;

// ---------------------------------------------------------------------------
// Generic helpers
// ---------------------------------------------------------------------------

fn new_f11b_decoder<C>() -> StatelessDecoder<C, HostBackend>
where
    C: StatelessCodec,
    C::DecoderState<HostHandle, PendingPicture>: Default,
    HostBackend: StatelessDecoderBackendPicture<C, Picture = PendingPicture>,
{
    StatelessDecoder::<C, HostBackend>::new(
        HostBackend::with_failed_pictures(),
        BlockingMode::Blocking,
    )
    .expect("F11b host decoder")
}

fn drain_handles<C>(decoder: &mut StatelessDecoder<C, HostBackend>, out: &mut Vec<HostHandle>)
where
    C: StatelessCodec,
    HostBackend: StatelessDecoderBackendPicture<C, Picture = PendingPicture>,
    StatelessDecoder<C, HostBackend>: StatelessVideoDecoder<Handle = HostHandle>,
{
    while let Some(ev) = decoder.next_event() {
        if let DecoderEvent::FrameReady(h) = ev {
            out.push(h);
        }
    }
}

fn feed_bytes<C>(
    decoder: &mut StatelessDecoder<C, HostBackend>,
    timestamp: u64,
    bytes: &[u8],
    out: &mut Vec<HostHandle>,
) -> Result<(), DecodeError>
where
    C: StatelessCodec,
    HostBackend: StatelessDecoderBackendPicture<C, Picture = PendingPicture>,
    StatelessDecoder<C, HostBackend>: StatelessVideoDecoder<Handle = HostHandle>,
{
    let mut consumed = 0;
    while consumed < bytes.len() {
        match decoder.decode(timestamp, &bytes[consumed..], &mut || Some(HostFrame)) {
            Ok(n) => consumed += n,
            Err(DecodeError::CheckEvents) => (),
            Err(e) => return Err(e),
        }
        drain_handles(decoder, out);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// H.264 synthesis helpers
// ---------------------------------------------------------------------------

fn h264_base_sps_pps(
    max_num_ref_frames: u8,
    gaps_allowed: bool,
    log2_max_frame_num_minus4: u8,
) -> (H264Sps, H264Pps, Vec<u8>, Vec<u8>) {
    let raw = include_bytes!("../../codec/h264/test_data/64x64-I-P-B-P.h264");
    let mut cursor = Cursor::new(&raw[..]);
    let mut parser = H264Parser::default();
    while let Ok(nalu) = H264Nalu::next(&mut cursor) {
        match nalu.header.type_ {
            H264NaluType::Sps => drop(parser.parse_sps(&nalu).expect("SPS")),
            H264NaluType::Pps => drop(parser.parse_pps(&nalu).expect("PPS")),
            _ => (),
        }
    }
    let sps_rc = Rc::clone(parser.get_sps(0).expect("SPS 0"));
    let pps_rc = Rc::clone(parser.get_pps(0).expect("PPS 0"));
    drop(parser);
    let mut pps = Rc::into_inner(pps_rc).expect("sole PPS owner");
    pps.sps = Rc::new(H264Sps::default());
    let mut sps = Rc::into_inner(sps_rc).expect("sole SPS owner");
    sps.max_num_ref_frames = max_num_ref_frames;
    sps.gaps_in_frame_num_value_allowed_flag = gaps_allowed;
    sps.log2_max_frame_num_minus4 = log2_max_frame_num_minus4;
    sps.pic_order_cnt_type = 0;
    sps.log2_max_pic_order_cnt_lsb_minus4 = 4; // MaxPicOrderCntLsb = 256
    // Keep DPB capacity >= max_num_ref_frames (the base 64x64 SPS has VUI max_dec_frame_buffering = 3).
    sps.vui_parameters.bitstream_restriction_flag = false;

    let mut sps_bytes = Vec::new();
    H264Synthesizer::<H264Sps, _>::synthesize(3, &sps, &mut sps_bytes, true).expect("synth SPS");
    // Reparse our synthesized SPS so `pps.sps` holds an identical owned copy.
    let mut reparser = H264Parser::default();
    let sps_nalu = H264Nalu::next(&mut Cursor::new(&sps_bytes[..])).expect("SPS NALU");
    pps.sps = Rc::clone(reparser.parse_sps(&sps_nalu).expect("reparse SPS"));

    let mut pps_bytes = Vec::new();
    H264Synthesizer::<H264Pps, _>::synthesize(3, &pps, &mut pps_bytes, true).expect("synth PPS");
    (sps, pps, sps_bytes, pps_bytes)
}

fn h264_synth_slice(
    ref_idc: u8,
    nalu_type: H264NaluType,
    header: &H264SliceHeader,
    sps: &H264Sps,
    pps: &H264Pps,
) -> Vec<u8> {
    let mut out = Vec::new();
    H264Synthesizer::<H264SliceHeader, _>::synthesize(
        ref_idc, nalu_type, header, sps, pps, &mut out, true,
    )
    .expect("synth H.264 slice header");
    out.push(0x80);
    out
}

fn h264_rplm_st_sub(abs_diff_minus1: u32) -> RefPicListModification {
    RefPicListModification {
        modification_of_pic_nums_idc: 0,
        abs_diff_pic_num_minus1: abs_diff_minus1,
        ..Default::default()
    }
}

fn h264_rplm_lt(long_term_pic_num: u32) -> RefPicListModification {
    RefPicListModification {
        modification_of_pic_nums_idc: 2,
        long_term_pic_num,
        ..Default::default()
    }
}

fn h264_rplm_end() -> RefPicListModification {
    RefPicListModification { modification_of_pic_nums_idc: 3, ..Default::default() }
}

fn h264_mmco_set_max_lt(max_idx_plus1: u32) -> RefPicMarkingInner {
    RefPicMarkingInner {
        memory_management_control_operation: 4,
        max_long_term_frame_idx: if max_idx_plus1 == 0 {
            MaxLongTermFrameIdx::NoLongTermFrameIndices
        } else {
            MaxLongTermFrameIdx::Idx(max_idx_plus1 - 1)
        },
        ..Default::default()
    }
}

fn h264_mmco_assign_lt(diff_pic_nums_minus1: u32, lt_idx: u32) -> RefPicMarkingInner {
    RefPicMarkingInner {
        memory_management_control_operation: 3,
        difference_of_pic_nums_minus1: diff_pic_nums_minus1,
        long_term_frame_idx: lt_idx,
        ..Default::default()
    }
}

fn h264_mmco_end() -> RefPicMarkingInner {
    RefPicMarkingInner { memory_management_control_operation: 0, ..Default::default() }
}

fn by_timestamp(handles: &[HostHandle], ts: u64) -> &HostHandle {
    handles.iter().find(|h| h.timestamp == ts).unwrap_or_else(|| panic!("no output for ts {ts}"))
}

// ---------------------------------------------------------------------------
// Named H.264 cases from 05-decode.md §6.6
// ---------------------------------------------------------------------------

/// Case 3: Refresh with B pictures, entered at a recovery point into an empty DPB.
#[test]
fn h264_case_3_refresh_with_b_pictures_entered_at_sei() {
    let (sps, pps, sps_bytes, pps_bytes) = h264_base_sps_pps(4, false, 2); // MaxFrameNum = 64
    let mut decoder = new_f11b_decoder::<H264>();
    let mut out = Vec::new();
    feed_bytes(&mut decoder, 0, &sps_bytes, &mut out).expect("SPS");
    feed_bytes(&mut decoder, 0, &pps_bytes, &mut out).expect("PPS");

    // Pic 1: P, frame_num 10, POC 0; list command names older frame_num 9 (pic_num 9).
    let p1 = h264_synth_slice(
        3,
        H264NaluType::Slice,
        &H264SliceHeader {
            slice_type: H264SliceType::P,
            frame_num: 10,
            pic_order_cnt_lsb: 0,
            num_ref_idx_active_override_flag: true,
            num_ref_idx_l0_active_minus1: 0,
            ref_pic_list_modification_flag_l0: true,
            ref_pic_list_modification_l0: vec![h264_rplm_st_sub(0), h264_rplm_end()],
            ..Default::default()
        },
        &sps,
        &pps,
    );
    // Pic 2: P, frame_num 11, POC 8; refers to Pic 1.
    let p2 = h264_synth_slice(
        3,
        H264NaluType::Slice,
        &H264SliceHeader {
            slice_type: H264SliceType::P,
            frame_num: 11,
            pic_order_cnt_lsb: 8,
            num_ref_idx_active_override_flag: true,
            num_ref_idx_l0_active_minus1: 0,
            ..Default::default()
        },
        &sps,
        &pps,
    );
    // Pic 3: B ref, frame_num 12, POC 4 (recovery picture); refers to Pic 1 and Pic 2.
    let p3 = h264_synth_slice(
        2,
        H264NaluType::Slice,
        &H264SliceHeader {
            slice_type: H264SliceType::B,
            frame_num: 12,
            pic_order_cnt_lsb: 4,
            num_ref_idx_active_override_flag: true,
            num_ref_idx_l0_active_minus1: 0,
            num_ref_idx_l1_active_minus1: 0,
            ..Default::default()
        },
        &sps,
        &pps,
    );
    // Pic 4: b non-ref, frame_num 13, POC 2; refers to Pic 1 and Pic 3.
    let p4 = h264_synth_slice(
        0,
        H264NaluType::Slice,
        &H264SliceHeader {
            slice_type: H264SliceType::B,
            frame_num: 13,
            pic_order_cnt_lsb: 2,
            num_ref_idx_active_override_flag: true,
            num_ref_idx_l0_active_minus1: 0,
            num_ref_idx_l1_active_minus1: 0,
            ..Default::default()
        },
        &sps,
        &pps,
    );
    // Pic 5: b non-ref, frame_num 13, POC 6; refers to Pic 2 and Pic 3.
    let p5 = h264_synth_slice(
        0,
        H264NaluType::Slice,
        &H264SliceHeader {
            slice_type: H264SliceType::B,
            frame_num: 13,
            pic_order_cnt_lsb: 6,
            num_ref_idx_active_override_flag: true,
            num_ref_idx_l0_active_minus1: 0,
            num_ref_idx_l1_active_minus1: 0,
            ..Default::default()
        },
        &sps,
        &pps,
    );

    for (ts, slice) in [(1, &p1), (2, &p2), (3, &p3), (4, &p4), (5, &p5)] {
        feed_bytes(&mut decoder, ts, slice, &mut out).unwrap_or_else(|e| panic!("pic {ts}: {e}"));
    }
    decoder.flush().expect("flush");
    drain_handles(&mut decoder, &mut out);

    // Output order by POC: 0 (ts 1), 2 (ts 4), 4 (ts 3), 6 (ts 5), 8 (ts 2).
    let order: Vec<u64> = out.iter().map(|h| h.timestamp).collect();
    assert_eq!(order, vec![1, 4, 3, 5, 2]);
    assert_eq!(by_timestamp(&out, 1).picture.missing_refs, vec![MissingRef::ShortTerm { pic_num: 9 }]);
    for ts in [2, 3, 4, 5] {
        assert_eq!(by_timestamp(&out, ts).picture.missing_refs, vec![], "pic {ts}");
    }
}

/// Case 6: Two overlapping refreshes and a failed picture before the first.
#[test]
fn h264_case_6_two_overlapping_refreshes_with_failed_picture() {
    let (sps, pps, sps_bytes, pps_bytes) = h264_base_sps_pps(4, false, 2);
    let mut decoder = new_f11b_decoder::<H264>();
    let mut out = Vec::new();
    feed_bytes(&mut decoder, 0, &sps_bytes, &mut out).expect("SPS");
    feed_bytes(&mut decoder, 0, &pps_bytes, &mut out).expect("PPS");

    let idr = h264_synth_slice(
        3,
        H264NaluType::SliceIdr,
        &H264SliceHeader { slice_type: H264SliceType::I, frame_num: 0, pic_order_cnt_lsb: 0, ..Default::default() },
        &sps,
        &pps,
    );
    feed_bytes(&mut decoder, 1, &idr, &mut out).expect("IDR");

    for n in 1..=9u16 {
        let p = h264_synth_slice(
            3,
            H264NaluType::Slice,
            &H264SliceHeader {
                slice_type: H264SliceType::P,
                frame_num: n,
                pic_order_cnt_lsb: n * 2,
                num_ref_idx_active_override_flag: true,
                num_ref_idx_l0_active_minus1: 0,
                ..Default::default()
            },
            &sps,
            &pps,
        );
        // Picture 2 (frame_num 1) is submitted when picture 3 (frame_num 2) begins: fail it!
        if n == 2 {
            decoder.backend.fail_next_submit();
        }
        feed_bytes(&mut decoder, u64::from(n) + 1, &p, &mut out).expect("P pic");
    }
    decoder.flush().expect("flush");
    drain_handles(&mut decoder, &mut out);

    assert_eq!(out.len(), 10);
    assert!(!by_timestamp(&out, 1).picture.failed);
    assert!(by_timestamp(&out, 2).picture.failed, "pic 2 returned a failed handle");
    for ts in 3..=10 {
        let pic = &by_timestamp(&out, ts).picture;
        assert!(!pic.failed, "pic {ts}");
        assert!(pic.missing_refs.is_empty(), "pic {ts}");
        assert_eq!(pic.references.len(), 1);
        assert_eq!(pic.references[0].as_ref().unwrap().decoded_at, ts - 1);
    }
}

/// Case 7: A damaged picture still waiting for output when the next IDR is decoded.
#[test]
fn h264_case_7_damaged_picture_output_when_next_idr_begins() {
    let (sps, pps, sps_bytes, pps_bytes) = h264_base_sps_pps(4, false, 2);
    let mut decoder = new_f11b_decoder::<H264>();
    let mut out = Vec::new();
    feed_bytes(&mut decoder, 0, &sps_bytes, &mut out).expect("SPS");
    feed_bytes(&mut decoder, 0, &pps_bytes, &mut out).expect("PPS");

    let pic1 = h264_synth_slice(
        3,
        H264NaluType::SliceIdr,
        &H264SliceHeader { slice_type: H264SliceType::I, frame_num: 0, pic_order_cnt_lsb: 0, ..Default::default() },
        &sps,
        &pps,
    );
    let pic2 = h264_synth_slice(
        3,
        H264NaluType::Slice,
        &H264SliceHeader {
            slice_type: H264SliceType::P,
            frame_num: 1,
            pic_order_cnt_lsb: 2,
            num_ref_idx_active_override_flag: true,
            num_ref_idx_l0_active_minus1: 0,
            ..Default::default()
        },
        &sps,
        &pps,
    );
    let pic3 = h264_synth_slice(
        3,
        H264NaluType::Slice,
        &H264SliceHeader {
            slice_type: H264SliceType::P,
            frame_num: 2,
            pic_order_cnt_lsb: 4,
            num_ref_idx_active_override_flag: true,
            num_ref_idx_l0_active_minus1: 0,
            ..Default::default()
        },
        &sps,
        &pps,
    );
    let pic4 = h264_synth_slice(
        3,
        H264NaluType::SliceIdr,
        &H264SliceHeader { slice_type: H264SliceType::I, frame_num: 0, pic_order_cnt_lsb: 0, idr_pic_id: 1, ..Default::default() },
        &sps,
        &pps,
    );

    feed_bytes(&mut decoder, 1, &pic1, &mut out).expect("pic 1");
    feed_bytes(&mut decoder, 2, &pic2, &mut out).expect("pic 2");
    decoder.backend.fail_next_submit(); // fails pic 2 when pic 3 begins
    feed_bytes(&mut decoder, 3, &pic3, &mut out).expect("pic 3");
    feed_bytes(&mut decoder, 4, &pic4, &mut out).expect("pic 4");
    decoder.flush().expect("flush");
    drain_handles(&mut decoder, &mut out);

    assert_eq!(out.iter().map(|h| h.timestamp).collect::<Vec<_>>(), vec![1, 2, 3, 4]);
    assert!(by_timestamp(&out, 2).picture.failed);
    assert_eq!(by_timestamp(&out, 3).picture.references[0].as_ref().unwrap().decoded_at, 2);
    assert!(by_timestamp(&out, 4).picture.references.is_empty());
}

/// Case 9: `frame_num` wraps (`MaxFrameNum = 16`) between a loss and a refresh; a missing
/// reference from before the wrap reports its signed wrapped `pic_num` (`-2` for `frame_num 14`
/// when `cur_pic.frame_num == 2`).
#[test]
fn h264_case_9_frame_num_wraps_between_loss_and_refresh() {
    let (sps, pps, sps_bytes, pps_bytes) = h264_base_sps_pps(2, false, 0); // MaxFrameNum = 16
    let mut decoder = new_f11b_decoder::<H264>();
    let mut out = Vec::new();
    feed_bytes(&mut decoder, 0, &sps_bytes, &mut out).expect("SPS");
    feed_bytes(&mut decoder, 0, &pps_bytes, &mut out).expect("PPS");

    let idr = h264_synth_slice(
        3,
        H264NaluType::SliceIdr,
        &H264SliceHeader { slice_type: H264SliceType::I, frame_num: 0, pic_order_cnt_lsb: 0, ..Default::default() },
        &sps,
        &pps,
    );
    feed_bytes(&mut decoder, 1, &idr, &mut out).expect("IDR");

    // Pictures 2..=19: frame_num 1..=15, 0, 1, 2. Pic 15 (frame_num 14) fails.
    for u in 1..=18u16 {
        let frame_num = u % 16;
        // On pic 19 (u == 18, frame_num == 2): name pic_num = -2 (wrapped frame_num 14, already
        // evicted from the 2-frame DPB) via sub(3): pic_num_lx_no_wrap = 2 - 4 + 16 = 14 > 2 => -2.
        let mut hdr = H264SliceHeader {
            slice_type: H264SliceType::P,
            frame_num,
            pic_order_cnt_lsb: (u * 2) % 256,
            num_ref_idx_active_override_flag: true,
            num_ref_idx_l0_active_minus1: 0,
            ..Default::default()
        };
        if u == 18 {
            hdr.ref_pic_list_modification_flag_l0 = true;
            hdr.ref_pic_list_modification_l0 = vec![h264_rplm_st_sub(3), h264_rplm_end()];
        }
        let p = h264_synth_slice(3, H264NaluType::Slice, &hdr, &sps, &pps);
        if u == 15 {
            // Fails pic 15 (u == 14, frame_num == 14) when pic 16 (u == 15) starts.
            decoder.backend.fail_next_submit();
        }
        feed_bytes(&mut decoder, u64::from(u) + 1, &p, &mut out).expect("P");
    }
    decoder.flush().expect("flush");
    drain_handles(&mut decoder, &mut out);

    assert_eq!(out.len(), 19);
    assert!(by_timestamp(&out, 15).picture.failed, "frame_num 14 failed");
    assert_eq!(
        by_timestamp(&out, 19).picture.missing_refs,
        vec![MissingRef::ShortTerm { pic_num: -2 }],
        "wrapped frame_num 14 has pic_num = -2 at frame_num 2 (MaxFrameNum 16)"
    );
}

/// Case 10 (both tables): long-term references assigned before and after the SEI picture.
#[test]
fn h264_case_10_long_term_references_before_and_after_sei() {
    // Table 1: gaps allowed, seek into empty DPB.
    {
        let (sps, pps, sps_bytes, pps_bytes) = h264_base_sps_pps(4, true, 2); // MaxFrameNum = 64
        let mut decoder = new_f11b_decoder::<H264>();
        let mut out = Vec::new();
        feed_bytes(&mut decoder, 0, &sps_bytes, &mut out).expect("SPS");
        feed_bytes(&mut decoder, 0, &pps_bytes, &mut out).expect("PPS");

        // Pic 1: I, frame_num 20.
        let p1 = h264_synth_slice(
            3,
            H264NaluType::Slice,
            &H264SliceHeader { slice_type: H264SliceType::I, frame_num: 20, pic_order_cnt_lsb: 0, ..Default::default() },
            &sps,
            &pps,
        );
        // Pic 2: P, frame_num 21; list names Pic 1 (ST 20) and LT 0 (missing!).
        let p2 = h264_synth_slice(
            3,
            H264NaluType::Slice,
            &H264SliceHeader {
                slice_type: H264SliceType::P,
                frame_num: 21,
                pic_order_cnt_lsb: 2,
                num_ref_idx_active_override_flag: true,
                num_ref_idx_l0_active_minus1: 1,
                ref_pic_list_modification_flag_l0: true,
                ref_pic_list_modification_l0: vec![
                    h264_rplm_st_sub(0), // 21 - 1 = 20 (Pic 1)
                    h264_rplm_lt(0),     // LT 0 (missing!)
                    h264_rplm_end(),
                ],
                ..Default::default()
            },
            &sps,
            &pps,
        );
        // frame_num 22 is lost -> inferred frame!
        // Pic 3: P, frame_num 23; list holds Pic 2 (ST 21) only; MMCO 4 + MMCO 3 assigns LT 1 to 22.
        let p3 = h264_synth_slice(
            3,
            H264NaluType::Slice,
            &H264SliceHeader {
                slice_type: H264SliceType::P,
                frame_num: 23,
                pic_order_cnt_lsb: 6,
                num_ref_idx_active_override_flag: true,
                num_ref_idx_l0_active_minus1: 0,
                ref_pic_list_modification_flag_l0: true,
                ref_pic_list_modification_l0: vec![
                    h264_rplm_st_sub(1), // 23 - 2 = 21 (Pic 2)
                    h264_rplm_end(),
                ],
                dec_ref_pic_marking: RefPicMarking {
                    adaptive_ref_pic_marking_mode_flag: true,
                    inner: vec![
                        h264_mmco_set_max_lt(2),
                        h264_mmco_assign_lt(0, 1), // 23 - 1 = 22 (inferred!) -> LT 1
                        h264_mmco_end(),
                    ],
                    ..Default::default()
                },
                ..Default::default()
            },
            &sps,
            &pps,
        );
        // Pic 4: P, frame_num 24; list holds Pic 3 (ST 23) and LT 1 (inferred 22, lost!).
        let p4 = h264_synth_slice(
            3,
            H264NaluType::Slice,
            &H264SliceHeader {
                slice_type: H264SliceType::P,
                frame_num: 24,
                pic_order_cnt_lsb: 8,
                num_ref_idx_active_override_flag: true,
                num_ref_idx_l0_active_minus1: 1,
                ref_pic_list_modification_flag_l0: true,
                ref_pic_list_modification_l0: vec![
                    h264_rplm_st_sub(0), // 24 - 1 = 23 (Pic 3)
                    h264_rplm_lt(1),     // LT 1 -> inferred frame_num 22!
                    h264_rplm_end(),
                ],
                ..Default::default()
            },
            &sps,
            &pps,
        );

        for (ts, s) in [(1, &p1), (2, &p2), (3, &p3), (4, &p4)] {
            feed_bytes(&mut decoder, ts, s, &mut out).unwrap_or_else(|e| panic!("t1 pic {ts}: {e}"));
        }
        decoder.flush().expect("flush");
        drain_handles(&mut decoder, &mut out);

        assert_eq!(by_timestamp(&out, 1).picture.missing_refs, vec![]);
        assert_eq!(
            by_timestamp(&out, 2).picture.missing_refs,
            vec![MissingRef::LongTerm { long_term_pic_num: 0 }]
        );
        assert_eq!(by_timestamp(&out, 3).picture.missing_refs, vec![]);
        assert_eq!(
            by_timestamp(&out, 4).picture.missing_refs,
            vec![MissingRef::Inferred { frame_num: 22 }]
        );
    }

    // Table 2: index given after SEI to a picture from before SEI (frame_num 18, missing).
    {
        let (sps, pps, sps_bytes, pps_bytes) = h264_base_sps_pps(4, false, 2);
        let mut decoder = new_f11b_decoder::<H264>();
        let mut out = Vec::new();
        feed_bytes(&mut decoder, 0, &sps_bytes, &mut out).expect("SPS");
        feed_bytes(&mut decoder, 0, &pps_bytes, &mut out).expect("PPS");

        let p1 = h264_synth_slice(
            3,
            H264NaluType::Slice,
            &H264SliceHeader { slice_type: H264SliceType::I, frame_num: 20, pic_order_cnt_lsb: 0, ..Default::default() },
            &sps,
            &pps,
        );
        let p2 = h264_synth_slice(
            3,
            H264NaluType::Slice,
            &H264SliceHeader {
                slice_type: H264SliceType::P,
                frame_num: 21,
                pic_order_cnt_lsb: 2,
                num_ref_idx_active_override_flag: true,
                num_ref_idx_l0_active_minus1: 0,
                ..Default::default()
            },
            &sps,
            &pps,
        );
        // Pic 3: P, frame_num 22; MMCO 3 assigns LT 0 to missing frame_num 18 (diff = 22-18-1 = 3).
        let p3 = h264_synth_slice(
            3,
            H264NaluType::Slice,
            &H264SliceHeader {
                slice_type: H264SliceType::P,
                frame_num: 22,
                pic_order_cnt_lsb: 4,
                num_ref_idx_active_override_flag: true,
                num_ref_idx_l0_active_minus1: 0,
                dec_ref_pic_marking: RefPicMarking {
                    adaptive_ref_pic_marking_mode_flag: true,
                    inner: vec![
                        h264_mmco_set_max_lt(1),
                        h264_mmco_assign_lt(3, 0), // 22 - 4 = 18 (not in DPB)
                        h264_mmco_end(),
                    ],
                    ..Default::default()
                },
                ..Default::default()
            },
            &sps,
            &pps,
        );
        // Pic 4: P, frame_num 23; list names Pic 3 (ST 22) and LT 0 (missing!).
        let p4 = h264_synth_slice(
            3,
            H264NaluType::Slice,
            &H264SliceHeader {
                slice_type: H264SliceType::P,
                frame_num: 23,
                pic_order_cnt_lsb: 6,
                num_ref_idx_active_override_flag: true,
                num_ref_idx_l0_active_minus1: 1,
                ref_pic_list_modification_flag_l0: true,
                ref_pic_list_modification_l0: vec![
                    h264_rplm_st_sub(0),
                    h264_rplm_lt(0),
                    h264_rplm_end(),
                ],
                ..Default::default()
            },
            &sps,
            &pps,
        );

        for (ts, s) in [(1, &p1), (2, &p2), (3, &p3), (4, &p4)] {
            feed_bytes(&mut decoder, ts, s, &mut out).unwrap_or_else(|e| panic!("t2 pic {ts}: {e}"));
        }
        decoder.flush().expect("flush");
        drain_handles(&mut decoder, &mut out);

        assert_eq!(by_timestamp(&out, 1).picture.missing_refs, vec![]);
        assert_eq!(by_timestamp(&out, 2).picture.missing_refs, vec![]);
        assert_eq!(by_timestamp(&out, 3).picture.missing_refs, vec![]);
        assert_eq!(
            by_timestamp(&out, 4).picture.missing_refs,
            vec![MissingRef::LongTerm { long_term_pic_num: 0 }]
        );
    }
}

/// Case 11: A long-term assignment names an inferred frame, followed by an I picture and then a P
/// picture referencing that long-term index (which must report `MissingRef::Inferred`).
#[test]
fn h264_case_11_long_term_assignment_to_inferred_frame_then_i_picture() {
    let (sps, pps, sps_bytes, pps_bytes) = h264_base_sps_pps(4, true, 2);
    let mut decoder = new_f11b_decoder::<H264>();
    let mut out = Vec::new();
    feed_bytes(&mut decoder, 0, &sps_bytes, &mut out).expect("SPS");
    feed_bytes(&mut decoder, 0, &pps_bytes, &mut out).expect("PPS");

    // Pic 1: IDR, frame_num 0.
    let p1 = h264_synth_slice(
        3,
        H264NaluType::SliceIdr,
        &H264SliceHeader { slice_type: H264SliceType::I, frame_num: 0, pic_order_cnt_lsb: 0, ..Default::default() },
        &sps,
        &pps,
    );
    // frame_num 1 is lost -> inferred frame.
    // Pic 2: P, frame_num 2; list holds Pic 1 (ST 0) only; assigns LT 0 to frame_num 1.
    let p2 = h264_synth_slice(
        3,
        H264NaluType::Slice,
        &H264SliceHeader {
            slice_type: H264SliceType::P,
            frame_num: 2,
            pic_order_cnt_lsb: 4,
            num_ref_idx_active_override_flag: true,
            num_ref_idx_l0_active_minus1: 0,
            ref_pic_list_modification_flag_l0: true,
            ref_pic_list_modification_l0: vec![h264_rplm_st_sub(1), h264_rplm_end()],
            dec_ref_pic_marking: RefPicMarking {
                adaptive_ref_pic_marking_mode_flag: true,
                inner: vec![
                    h264_mmco_set_max_lt(1),
                    h264_mmco_assign_lt(0, 0), // 2 - 1 = 1 (inferred!) -> LT 0
                    h264_mmco_end(),
                ],
                ..Default::default()
            },
            ..Default::default()
        },
        &sps,
        &pps,
    );
    // Pic 3: I, frame_num 3.
    let p3 = h264_synth_slice(
        3,
        H264NaluType::Slice,
        &H264SliceHeader { slice_type: H264SliceType::I, frame_num: 3, pic_order_cnt_lsb: 6, ..Default::default() },
        &sps,
        &pps,
    );
    // Pic 4: P, frame_num 4; list holds Pic 3 (ST 3) and LT 0 (inferred frame_num 1!).
    let p4 = h264_synth_slice(
        3,
        H264NaluType::Slice,
        &H264SliceHeader {
            slice_type: H264SliceType::P,
            frame_num: 4,
            pic_order_cnt_lsb: 8,
            num_ref_idx_active_override_flag: true,
            num_ref_idx_l0_active_minus1: 1,
            ref_pic_list_modification_flag_l0: true,
            ref_pic_list_modification_l0: vec![
                h264_rplm_st_sub(0),
                h264_rplm_lt(0),
                h264_rplm_end(),
            ],
            ..Default::default()
        },
        &sps,
        &pps,
    );

    for (ts, s) in [(1, &p1), (2, &p2), (3, &p3), (4, &p4)] {
        feed_bytes(&mut decoder, ts, s, &mut out).unwrap_or_else(|e| panic!("pic {ts}: {e}"));
    }
    decoder.flush().expect("flush");
    drain_handles(&mut decoder, &mut out);

    assert_eq!(by_timestamp(&out, 1).picture.missing_refs, vec![]);
    assert_eq!(by_timestamp(&out, 2).picture.missing_refs, vec![]);
    assert_eq!(by_timestamp(&out, 3).picture.missing_refs, vec![]);
    assert_eq!(
        by_timestamp(&out, 4).picture.missing_refs,
        vec![MissingRef::Inferred { frame_num: 1 }]
    );
}

/// Case 12 (both tables): Lists holding only inferred frames (Sign 3) vs. lists holding inferred
/// frames alongside an existing reference (no sign).
#[test]
fn h264_case_12_lists_holding_inferred_frames() {
    // Table 1: max_num_ref_frames = 2; inferred frames 1 and 2 push IDR 0 out.
    {
        let (sps, pps, sps_bytes, pps_bytes) = h264_base_sps_pps(2, true, 2);
        let mut decoder = new_f11b_decoder::<H264>();
        let mut out = Vec::new();
        feed_bytes(&mut decoder, 0, &sps_bytes, &mut out).expect("SPS");
        feed_bytes(&mut decoder, 0, &pps_bytes, &mut out).expect("PPS");

        let p1 = h264_synth_slice(
            3,
            H264NaluType::SliceIdr,
            &H264SliceHeader { slice_type: H264SliceType::I, frame_num: 0, pic_order_cnt_lsb: 0, ..Default::default() },
            &sps,
            &pps,
        );
        // frame_num 1 and 2 inferred -> push IDR 0 out.
        let p2 = h264_synth_slice(
            3,
            H264NaluType::Slice,
            &H264SliceHeader {
                slice_type: H264SliceType::P,
                frame_num: 3,
                pic_order_cnt_lsb: 6,
                num_ref_idx_active_override_flag: true,
                num_ref_idx_l0_active_minus1: 1,
                ..Default::default()
            },
            &sps,
            &pps,
        );
        feed_bytes(&mut decoder, 1, &p1, &mut out).expect("IDR");
        feed_bytes(&mut decoder, 2, &p2, &mut out).expect("P 3");
        decoder.flush().expect("flush");
        drain_handles(&mut decoder, &mut out);

        assert_eq!(by_timestamp(&out, 1).picture.missing_refs, vec![]);
        assert_eq!(
            by_timestamp(&out, 2).picture.missing_refs,
            vec![MissingRef::Inferred { frame_num: 2 }, MissingRef::Inferred { frame_num: 1 }]
        );
    }

    // Table 2: max_num_ref_frames = 3; list holds inferred 2, 1 AND existing IDR 0 -> no sign!
    {
        let (sps, pps, sps_bytes, pps_bytes) = h264_base_sps_pps(3, true, 2);
        let mut decoder = new_f11b_decoder::<H264>();
        let mut out = Vec::new();
        feed_bytes(&mut decoder, 0, &sps_bytes, &mut out).expect("SPS");
        feed_bytes(&mut decoder, 0, &pps_bytes, &mut out).expect("PPS");

        let p1 = h264_synth_slice(
            3,
            H264NaluType::SliceIdr,
            &H264SliceHeader { slice_type: H264SliceType::I, frame_num: 0, pic_order_cnt_lsb: 0, ..Default::default() },
            &sps,
            &pps,
        );
        let p2 = h264_synth_slice(
            3,
            H264NaluType::Slice,
            &H264SliceHeader {
                slice_type: H264SliceType::P,
                frame_num: 3,
                pic_order_cnt_lsb: 6,
                num_ref_idx_active_override_flag: true,
                num_ref_idx_l0_active_minus1: 2,
                ..Default::default()
            },
            &sps,
            &pps,
        );
        feed_bytes(&mut decoder, 1, &p1, &mut out).expect("IDR");
        feed_bytes(&mut decoder, 2, &p2, &mut out).expect("P 3");
        decoder.flush().expect("flush");
        drain_handles(&mut decoder, &mut out);

        assert_eq!(by_timestamp(&out, 1).picture.missing_refs, vec![]);
        assert_eq!(by_timestamp(&out, 2).picture.missing_refs, vec![]);
    }
}

/// An occupied long-term index assigned by MMCO 3 to a picture that is NOT in the DPB must be
/// freed (marking the former occupant unused), so a later picture naming that index reports
/// `MissingRef::LongTerm` instead of silently predicting from the stale occupant.
#[test]
fn h264_occupied_long_term_index_is_freed_when_assigned_to_missing_picture() {
    let (sps, pps, sps_bytes, pps_bytes) = h264_base_sps_pps(4, false, 2);
    let mut decoder = new_f11b_decoder::<H264>();
    let mut out = Vec::new();
    feed_bytes(&mut decoder, 0, &sps_bytes, &mut out).expect("SPS");
    feed_bytes(&mut decoder, 0, &pps_bytes, &mut out).expect("PPS");

    // Pic 1: IDR with long_term_reference_flag = true -> occupies long-term index 0!
    let p1 = h264_synth_slice(
        3,
        H264NaluType::SliceIdr,
        &H264SliceHeader {
            slice_type: H264SliceType::I,
            frame_num: 0,
            pic_order_cnt_lsb: 0,
            dec_ref_pic_marking: RefPicMarking {
                long_term_reference_flag: true,
                ..Default::default()
            },
            ..Default::default()
        },
        &sps,
        &pps,
    );
    // Pic 2: P, frame_num 1; MMCO 3 assigns LT 0 to missing pic_num_x = 1 - 6 = -5.
    let p2 = h264_synth_slice(
        3,
        H264NaluType::Slice,
        &H264SliceHeader {
            slice_type: H264SliceType::P,
            frame_num: 1,
            pic_order_cnt_lsb: 2,
            num_ref_idx_active_override_flag: true,
            num_ref_idx_l0_active_minus1: 0,
            dec_ref_pic_marking: RefPicMarking {
                adaptive_ref_pic_marking_mode_flag: true,
                inner: vec![h264_mmco_assign_lt(5, 0), h264_mmco_end()],
                ..Default::default()
            },
            ..Default::default()
        },
        &sps,
        &pps,
    );
    // Pic 3: P, frame_num 2; list command names LT 0 -> must report MissingRef::LongTerm(0)!
    let p3 = h264_synth_slice(
        3,
        H264NaluType::Slice,
        &H264SliceHeader {
            slice_type: H264SliceType::P,
            frame_num: 2,
            pic_order_cnt_lsb: 4,
            num_ref_idx_active_override_flag: true,
            num_ref_idx_l0_active_minus1: 0,
            ref_pic_list_modification_flag_l0: true,
            ref_pic_list_modification_l0: vec![h264_rplm_lt(0), h264_rplm_end()],
            ..Default::default()
        },
        &sps,
        &pps,
    );

    feed_bytes(&mut decoder, 1, &p1, &mut out).expect("IDR");
    feed_bytes(&mut decoder, 2, &p2, &mut out).expect("P 2");
    feed_bytes(&mut decoder, 3, &p3, &mut out).expect("P 3");
    decoder.flush().expect("flush");
    drain_handles(&mut decoder, &mut out);

    assert_eq!(by_timestamp(&out, 1).picture.missing_refs, vec![]);
    assert_eq!(by_timestamp(&out, 2).picture.missing_refs, vec![]);
    assert_eq!(
        by_timestamp(&out, 3).picture.missing_refs,
        vec![MissingRef::LongTerm { long_term_pic_num: 0 }]
    );
}

/// Leading pictures (`64x64-open-gop.h264`, entered at each later key frame, with list commands
/// naming older pictures): no error, every older ref reported via `missing_reference`, and none
/// reported from the key frame onward in output order.
#[test]
fn h264_leading_pictures_report_older_refs_without_error() {
    let mut stream = h264_stream(include_bytes!("../../codec/h264/test_data/64x64-open-gop.h264"));
    let whole = clean_decode::<H264>(&stream);
    let order = whole.timestamps();
    let place = |unit: usize| order.iter().position(|&u| u == unit).unwrap();
    let later_keys: Vec<usize> =
        (1..stream.units.len()).filter(|&u| stream.units[u].key).collect();
    let leading_set: HashSet<usize> = later_keys
        .iter()
        .flat_map(|&key| (key + 1..stream.units.len()).filter(move |&u| place(u) < place(key)))
        .collect();
    assert!(!later_keys.is_empty());
    assert_eq!(leading_set.len(), 3 * later_keys.len());

    // Rewrite leading pictures so their list 0 states all older references by list commands, and
    // record which older `pic_num`s each leading picture names.
    name_references(&mut stream, |slice: &SliceReferences| {
        let used = slice.active.min(slice.list0.len());
        leading_set.contains(&slice.unit).then(|| slice.list0[..used].to_vec())
    });

    for key in later_keys {
        let mut decoder = new_f11b_decoder::<H264>();
        let mut out = Vec::new();
        for ps in &stream.parameter_sets {
            feed_bytes(&mut decoder, key as u64, ps, &mut out).expect("ps");
        }
        for (at, unit) in stream.units.iter().enumerate().skip(key) {
            for part in &unit.parts {
                feed_bytes(&mut decoder, at as u64, part, &mut out)
                    .unwrap_or_else(|e| panic!("key {key} unit {at}: {e}"));
            }
        }
        decoder.flush().expect("flush");
        drain_handles(&mut decoder, &mut out);

        let expected_units: Vec<usize> =
            order.iter().copied().filter(|&u| u >= key).collect();
        assert_eq!(
            out.iter().map(|h| h.timestamp as usize).collect::<Vec<_>>(),
            expected_units,
            "key {key}: all pictures come out in order"
        );
        let key_leading: Vec<usize> =
            (key + 1..stream.units.len()).filter(|&u| place(u) < place(key)).collect();
        assert_eq!(key_leading.len(), 3);
        for &u in &key_leading {
            let missing = &by_timestamp(&out, u as u64).picture.missing_refs;
            assert!(
                !missing.is_empty()
                    && missing.iter().all(|m| matches!(m, MissingRef::ShortTerm { .. })),
                "key {key} leading unit {u} must report its older short-term refs: {missing:?}"
            );
        }
        for handle in &out {
            let u = handle.timestamp as usize;
            if place(u) >= place(key) {
                assert!(
                    handle.picture.missing_refs.is_empty(),
                    "key {key} unit {u} (from key frame onward) must report no missing refs: {:?}",
                    handle.picture.missing_refs
                );
            }
        }
    }
}

/// Inferred frame named by a list command (Sign 1) on the `frame_num_gap_tests` stream: no error,
/// reported as `MissingRef::Inferred { frame_num }` on the naming picture and on subsequent
/// pictures whose lists still hold that inferred frame.
#[test]
fn h264_inferred_frame_named_by_list_command_reports_inferred() {
    let mut stream: Stream =
        h264_stream(include_bytes!("../../codec/h264/test_data/test-25fps.h264"));
    stream.units.truncate(60);
    let is_ref = |u: &AccessUnit| {
        u.parts.iter().any(|p| p[4] & 0x60 != 0 && matches!(p[4] & 0x1f, 1 | 5))
    };
    stream.units.retain(is_ref);
    h264_allow_gaps(&mut stream, 4);
    name_references(&mut stream, |slice: &SliceReferences| {
        Some(slice.list0.iter().take(2).copied().collect())
    });

    // Drop unit 3 (frame_num 3): unit 4 names frame_num 3 by list command (Sign 1), and unit 5's
    // list also holds frame_num 3 (now marked lost!).
    let lost = 3usize;
    let mut decoder = new_f11b_decoder::<H264>();
    let mut out = Vec::new();
    for (at, unit) in stream.units.iter().enumerate().take(8) {
        if at == lost {
            continue;
        }
        for part in &unit.parts {
            feed_bytes(&mut decoder, at as u64, part, &mut out)
                .unwrap_or_else(|e| panic!("unit {at}: {e}"));
        }
    }
    decoder.flush().expect("flush");
    drain_handles(&mut decoder, &mut out);

    // `test-25fps.h264` codes two slices per picture, so each slice reports `Inferred { frame_num: 3 }`.
    let pic4_missing = &by_timestamp(&out, 4).picture.missing_refs;
    assert!(!pic4_missing.is_empty() && pic4_missing.iter().all(|m| *m == MissingRef::Inferred { frame_num: 3 }), "{pic4_missing:?}");
    let pic5_missing = &by_timestamp(&out, 5).picture.missing_refs;
    assert!(!pic5_missing.is_empty() && pic5_missing.iter().all(|m| *m == MissingRef::Inferred { frame_num: 3 }), "{pic5_missing:?}");
}

/// Unreadable continuation slice fails the picture in progress AT ONCE and submits a failed
/// handle into the DPB; unreadable first slice and disallowed `frame_num` gap still return
/// `DecodeError::LostReferences`.
#[test]
fn h264_unreadable_slices_and_disallowed_gap() {
    let stream = h264_stream(include_bytes!("../../codec/h264/test_data/test-25fps.h264"));
    // Find a multi-slice reference picture after the IDR.
    let target = (1..10)
        .find(|&i| {
            stream.units[i]
                .parts
                .iter()
                .filter(|p| matches!(p[4] & 0x1f, 1 | 5))
                .count()
                >= 2
                && stream.units[i].parts.iter().any(|p| p[4] & 0x60 != 0)
        })
        .expect("a multi-slice reference picture");

    // 1. Cut the second slice of `target`: fail_picture runs at once, submit_picture still runs,
    //    no error, and the next picture sees the failed handle in its references.
    {
        let mut decoder = new_f11b_decoder::<H264>();
        let mut out = Vec::new();
        for at in 0..=target + 2 {
            let mut parts = stream.units[at].parts.clone();
            if at == target {
                parts.last_mut().unwrap().truncate(6); // corrupt continuation slice header
            }
            for part in &parts {
                feed_bytes(&mut decoder, at as u64, part, &mut out)
                    .unwrap_or_else(|e| panic!("unit {at}: {e}"));
            }
        }
        decoder.flush().expect("flush");
        drain_handles(&mut decoder, &mut out);

        let failed_pic = &by_timestamp(&out, target as u64).picture;
        assert!(failed_pic.failed, "picture with unreadable continuation slice must be failed");
        assert!(failed_pic.fail_reason.is_some());
        let next_ref = out.iter().any(|h| {
            h.timestamp > target as u64
                && h.picture
                    .references
                    .iter()
                    .flatten()
                    .any(|r| r.decoded_at == target as u64 && r.failed)
        });
        assert!(next_ref, "failed handle entered the DPB and is referenced by later pictures");
    }

    // 2. Cut the first slice of `target`: place in stream is unknown -> LostReferences!
    {
        let mut decoder = new_f11b_decoder::<H264>();
        let mut out = Vec::new();
        for at in 0..target {
            for part in &stream.units[at].parts {
                feed_bytes(&mut decoder, at as u64, part, &mut out).expect("clean unit");
            }
        }
        let mut first_slice = stream.units[target]
            .parts
            .iter()
            .find(|p| matches!(p[4] & 0x1f, 1 | 5))
            .unwrap()
            .clone();
        first_slice.truncate(6);
        let err = feed_bytes(&mut decoder, target as u64, &first_slice, &mut out)
            .expect_err("unreadable first slice must return LostReferences");
        assert!(matches!(err, DecodeError::LostReferences(_)), "{err:?}");
    }

    // 3. Disallowed frame_num gap still returns LostReferences.
    {
        let (sps, pps, sps_bytes, pps_bytes) = h264_base_sps_pps(4, false, 2);
        let mut decoder = new_f11b_decoder::<H264>();
        let mut out = Vec::new();
        feed_bytes(&mut decoder, 0, &sps_bytes, &mut out).expect("SPS");
        feed_bytes(&mut decoder, 0, &pps_bytes, &mut out).expect("PPS");
        let p0 = h264_synth_slice(
            3,
            H264NaluType::SliceIdr,
            &H264SliceHeader { slice_type: H264SliceType::I, frame_num: 0, pic_order_cnt_lsb: 0, ..Default::default() },
            &sps,
            &pps,
        );
        let p2 = h264_synth_slice(
            3,
            H264NaluType::Slice,
            &H264SliceHeader { slice_type: H264SliceType::P, frame_num: 2, pic_order_cnt_lsb: 4, ..Default::default() },
            &sps,
            &pps,
        );
        feed_bytes(&mut decoder, 1, &p0, &mut out).expect("IDR");
        let err = feed_bytes(&mut decoder, 2, &p2, &mut out)
            .expect_err("disallowed frame_num gap must return LostReferences");
        assert!(matches!(err, DecodeError::LostReferences(_)), "{err:?}");
    }
}

// ---------------------------------------------------------------------------
// Named HEVC cases (4, 5, 8) and unreadable slices
// ---------------------------------------------------------------------------

fn hevc_base_pps() -> (H265Pps, Vec<u8>, Vec<u8>) {
    let mut parser = H265Parser::default();
    for unit in h265_picture(H265_VIDEO, 0, &[]) {
        let nalu = H265Nalu::next(&mut Cursor::new(&unit[..])).expect("NALU");
        match nalu.header.type_ {
            H265NaluType::SpsNut => drop(parser.parse_sps(&nalu).expect("SPS")),
            H265NaluType::PpsNut => drop(parser.parse_pps(&nalu).expect("PPS")),
            _ => (),
        }
    }
    let mut pps = H265Pps::clone(parser.get_pps(0).expect("PPS 0"));
    let mut sps = H265Sps::clone(&pps.sps);
    sps.max_num_reorder_pics = [2; 7];
    sps.max_latency_increase_plus1 = [0; 7];
    sps.max_dec_pic_buffering_minus1 = [4; 7];
    pps.sps = Rc::new(sps);
    let mut sps_bytes = Vec::new();
    let mut pps_bytes = Vec::new();
    H265Synthesizer::<'_, H265Sps, _>::synthesize(&pps.sps, &mut sps_bytes, true).expect("SPS");
    H265Synthesizer::<'_, H265Pps, _>::synthesize(&pps, &mut pps_bytes, true).expect("PPS");
    (pps, sps_bytes, pps_bytes)
}

fn hevc_st_rps(deltas: &[(i32, bool)]) -> ShortTermRefPicSet {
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

fn hevc_synth_slice(type_: H265NaluType, hdr: &H265SliceHeader, pps: &H265Pps) -> Vec<u8> {
    let mut out = Vec::new();
    H265Synthesizer::<'_, H265SliceHeader, _>::synthesize(type_, hdr, &pps.sps, pps, &mut out, true)
        .expect("HEVC slice");
    out
}

/// HEVC cases 4, 5, and 8 of `05-decode.md` §6.6.
#[test]
fn hevc_cases_4_5_and_8_with_failed_pictures() {
    let (pps, sps_bytes, pps_bytes) = hevc_base_pps();

    // Case 4: IDR POC 0, P POC 8 (ref 0), B POC 4 lost, B POC 6 (refs 4, 8), P POC 12 (ref 8).
    {
        let mut decoder = new_f11b_decoder::<H265>();
        let mut out = Vec::new();
        feed_bytes(&mut decoder, 0, &sps_bytes, &mut out).expect("SPS");
        feed_bytes(&mut decoder, 0, &pps_bytes, &mut out).expect("PPS");

        let p1 = hevc_synth_slice(
            H265NaluType::IdrNLp,
            &H265SliceHeader {
                first_slice_segment_in_pic_flag: true,
                type_: H265SliceType::I,
                pic_order_cnt_lsb: 0,
                ..Default::default()
            },
            &pps,
        );
        let p2 = hevc_synth_slice(
            H265NaluType::TrailR,
            &H265SliceHeader {
                first_slice_segment_in_pic_flag: true,
                type_: H265SliceType::P,
                pic_order_cnt_lsb: 8,
                short_term_ref_pic_set: hevc_st_rps(&[(-8, true)]),
                ..Default::default()
            },
            &pps,
        );
        // B POC 4 lost!
        let p3 = hevc_synth_slice(
            H265NaluType::TrailR,
            &H265SliceHeader {
                first_slice_segment_in_pic_flag: true,
                type_: H265SliceType::B,
                pic_order_cnt_lsb: 6,
                short_term_ref_pic_set: hevc_st_rps(&[(-2, true), (2, true)]),
                ..Default::default()
            },
            &pps,
        );
        let p4 = hevc_synth_slice(
            H265NaluType::TrailR,
            &H265SliceHeader {
                first_slice_segment_in_pic_flag: true,
                type_: H265SliceType::P,
                pic_order_cnt_lsb: 12,
                short_term_ref_pic_set: hevc_st_rps(&[(-4, true)]),
                ..Default::default()
            },
            &pps,
        );
        for (ts, s) in [(1, &p1), (2, &p2), (3, &p3), (4, &p4)] {
            feed_bytes(&mut decoder, ts, s, &mut out).expect("case 4");
        }
        decoder.flush().expect("flush");
        drain_handles(&mut decoder, &mut out);

        assert_eq!(by_timestamp(&out, 3).picture.hevc_missing_pocs, vec![(4, true)]);
        assert_eq!(by_timestamp(&out, 3).picture.hevc_present_pocs, vec![8]);
        assert_eq!(by_timestamp(&out, 4).picture.hevc_missing_pocs, vec![]);
        assert_eq!(by_timestamp(&out, 4).picture.hevc_present_pocs, vec![8]);
    }

    // Case 5: IDR 0, P 4 (failed), P 7 (ref 4), P 10 (ref 7), B 6 (refs 7, 10).
    {
        let mut decoder = new_f11b_decoder::<H265>();
        let mut out = Vec::new();
        feed_bytes(&mut decoder, 0, &sps_bytes, &mut out).expect("SPS");
        feed_bytes(&mut decoder, 0, &pps_bytes, &mut out).expect("PPS");

        let p1 = hevc_synth_slice(
            H265NaluType::IdrNLp,
            &H265SliceHeader {
                first_slice_segment_in_pic_flag: true,
                type_: H265SliceType::I,
                pic_order_cnt_lsb: 0,
                ..Default::default()
            },
            &pps,
        );
        let p2 = hevc_synth_slice(
            H265NaluType::TrailR,
            &H265SliceHeader {
                first_slice_segment_in_pic_flag: true,
                type_: H265SliceType::P,
                pic_order_cnt_lsb: 4,
                short_term_ref_pic_set: hevc_st_rps(&[(-4, true)]),
                ..Default::default()
            },
            &pps,
        );
        let p3 = hevc_synth_slice(
            H265NaluType::TrailR,
            &H265SliceHeader {
                first_slice_segment_in_pic_flag: true,
                type_: H265SliceType::P,
                pic_order_cnt_lsb: 7,
                short_term_ref_pic_set: hevc_st_rps(&[(-3, true)]),
                ..Default::default()
            },
            &pps,
        );
        let p4 = hevc_synth_slice(
            H265NaluType::TrailR,
            &H265SliceHeader {
                first_slice_segment_in_pic_flag: true,
                type_: H265SliceType::P,
                pic_order_cnt_lsb: 10,
                short_term_ref_pic_set: hevc_st_rps(&[(-3, true)]),
                ..Default::default()
            },
            &pps,
        );
        let p5 = hevc_synth_slice(
            H265NaluType::TrailN,
            &H265SliceHeader {
                first_slice_segment_in_pic_flag: true,
                type_: H265SliceType::B,
                pic_order_cnt_lsb: 6,
                short_term_ref_pic_set: hevc_st_rps(&[(1, true), (4, true)]),
                ..Default::default()
            },
            &pps,
        );
        feed_bytes(&mut decoder, 1, &p1, &mut out).expect("p1");
        feed_bytes(&mut decoder, 2, &p2, &mut out).expect("p2");
        decoder.backend.fail_next_submit(); // fails p2 when p3 starts
        feed_bytes(&mut decoder, 3, &p3, &mut out).expect("p3");
        feed_bytes(&mut decoder, 4, &p4, &mut out).expect("p4");
        feed_bytes(&mut decoder, 5, &p5, &mut out).expect("p5");
        decoder.flush().expect("flush");
        drain_handles(&mut decoder, &mut out);

        assert!(by_timestamp(&out, 2).picture.failed);
        assert_eq!(by_timestamp(&out, 3).picture.references[0].as_ref().unwrap().decoded_at, 2);
        assert_eq!(by_timestamp(&out, 4).picture.references[0].as_ref().unwrap().decoded_at, 3);
        let p5_refs: Vec<u64> = by_timestamp(&out, 5)
            .picture
            .references
            .iter()
            .flatten()
            .map(|r| r.decoded_at)
            .collect();
        assert_eq!(p5_refs, vec![3, 4]);
    }

    // Case 8: IDR_W_RADL POC 0, RADL POC -4 lost, RADL POC -2 (refs -4, 0), TrailR POC 4 (ref 0).
    {
        let mut decoder = new_f11b_decoder::<H265>();
        let mut out = Vec::new();
        feed_bytes(&mut decoder, 0, &sps_bytes, &mut out).expect("SPS");
        feed_bytes(&mut decoder, 0, &pps_bytes, &mut out).expect("PPS");

        let max_poc_lsb = 1u16 << (pps.sps.log2_max_pic_order_cnt_lsb_minus4 + 4);
        let p1 = hevc_synth_slice(
            H265NaluType::IdrWRadl,
            &H265SliceHeader {
                first_slice_segment_in_pic_flag: true,
                type_: H265SliceType::I,
                pic_order_cnt_lsb: 0,
                ..Default::default()
            },
            &pps,
        );
        // RADL POC -4 lost!
        // RADL POC -2 has pic_order_cnt_lsb = max_poc_lsb - 2 -> poc_val = -2.
        let p2 = hevc_synth_slice(
            H265NaluType::RadlN,
            &H265SliceHeader {
                first_slice_segment_in_pic_flag: true,
                type_: H265SliceType::B,
                pic_order_cnt_lsb: max_poc_lsb - 2,
                short_term_ref_pic_set: hevc_st_rps(&[(-2, true), (2, true)]),
                ..Default::default()
            },
            &pps,
        );
        let p3 = hevc_synth_slice(
            H265NaluType::TrailR,
            &H265SliceHeader {
                first_slice_segment_in_pic_flag: true,
                type_: H265SliceType::P,
                pic_order_cnt_lsb: 4,
                short_term_ref_pic_set: hevc_st_rps(&[(-4, true)]),
                ..Default::default()
            },
            &pps,
        );
        for (ts, s) in [(1, &p1), (2, &p2), (3, &p3)] {
            feed_bytes(&mut decoder, ts, s, &mut out).expect("case 8");
        }
        decoder.flush().expect("flush");
        drain_handles(&mut decoder, &mut out);

        assert_eq!(by_timestamp(&out, 2).picture.hevc_missing_pocs, vec![(-4, true)]);
        assert_eq!(by_timestamp(&out, 2).picture.hevc_present_pocs, vec![0]);
        assert_eq!(by_timestamp(&out, 3).picture.hevc_missing_pocs, vec![]);
        assert_eq!(by_timestamp(&out, 3).picture.hevc_present_pocs, vec![0]);
    }
}

/// HEVC unreadable continuation slice fails picture in progress immediately and still submits a
/// failed handle into the DPB; unreadable first slice returns `LostReferences`.
#[test]
fn hevc_unreadable_continuation_and_first_slices() {
    let (pps, sps_bytes, pps_bytes) = hevc_base_pps();
    let idr = hevc_synth_slice(
        H265NaluType::IdrNLp,
        &H265SliceHeader {
            first_slice_segment_in_pic_flag: true,
            type_: H265SliceType::I,
            pic_order_cnt_lsb: 0,
            ..Default::default()
        },
        &pps,
    );
    let p_next = hevc_synth_slice(
        H265NaluType::TrailR,
        &H265SliceHeader {
            first_slice_segment_in_pic_flag: true,
            type_: H265SliceType::P,
            pic_order_cnt_lsb: 4,
            short_term_ref_pic_set: hevc_st_rps(&[(-4, true)]),
            ..Default::default()
        },
        &pps,
    );
    // Corrupt continuation slice: first_slice_segment_in_pic_flag == 0 (bit 7 = 0), non-zero
    // byte so Annex B trailing-zero stripping preserves it, truncated before the slice header ends.
    let bad_cont = vec![0, 0, 0, 1, (H265NaluType::IdrNLp as u8) << 1, 1, 0x40];
    // Corrupt first slice: first_slice_segment_in_pic_flag == 1 (bit 7 = 1), truncated.
    let bad_first = vec![0, 0, 0, 1, (H265NaluType::TrailR as u8) << 1, 1, 0x80];

    let mut decoder = new_f11b_decoder::<H265>();
    let mut out = Vec::new();
    feed_bytes(&mut decoder, 0, &sps_bytes, &mut out).expect("SPS");
    feed_bytes(&mut decoder, 0, &pps_bytes, &mut out).expect("PPS");
    feed_bytes(&mut decoder, 1, &idr, &mut out).expect("IDR slice 0");
    // Unreadable continuation slice fails IDR at once without returning an error.
    feed_bytes(&mut decoder, 1, &bad_cont, &mut out).expect("corrupt continuation slice");
    // Next picture triggers submit_picture on the failed IDR, which enters DPB and is referenced!
    feed_bytes(&mut decoder, 2, &p_next, &mut out).expect("next P");
    decoder.flush().expect("flush");
    drain_handles(&mut decoder, &mut out);

    assert!(by_timestamp(&out, 1).picture.failed, "IDR failed at continuation slice");
    assert_eq!(by_timestamp(&out, 2).picture.references[0].as_ref().unwrap().decoded_at, 1);

    // Unreadable first slice returns LostReferences.
    let mut decoder2 = new_f11b_decoder::<H265>();
    let mut out2 = Vec::new();
    feed_bytes(&mut decoder2, 0, &sps_bytes, &mut out2).expect("SPS");
    feed_bytes(&mut decoder2, 0, &pps_bytes, &mut out2).expect("PPS");
    let err = feed_bytes(&mut decoder2, 1, &bad_first, &mut out2)
        .expect_err("unreadable first slice must return LostReferences");
    assert!(matches!(err, DecodeError::LostReferences(_)), "{err:?}");
}

// ---------------------------------------------------------------------------
// VP9 F11b tests
// ---------------------------------------------------------------------------

/// A VP9 frame header that shows reference slot 0 (`show_existing_frame = 1, map_idx = 0`).
const VP9_SHOW_SLOT_0: [u8; 1] = [0b1000_1000];

/// VP9 size change with `keeps_failed_pictures() == true`: inter frame is submitted with empty
/// (`None`) reference slots without `LostReferences`, its failed handle enters refreshed slots,
/// subsequent frames see it without error, and `show_existing_frame` on an empty slot produces
/// neither picture nor error.
#[test]
fn vp9_size_change_and_show_existing_on_empty_slot() {
    let stream = include_bytes!("../../codec/vp9/test_data/test-25fps.vp9");
    let units: Vec<&[u8]> = IvfIterator::new(stream).take(4).collect();
    let mut decoder = new_f11b_decoder::<Vp9>();
    let mut out = Vec::new();

    feed_bytes(&mut decoder, 0, units[0], &mut out).expect("key frame");
    feed_bytes(&mut decoder, 1, units[1], &mut out).expect("inter 1");
    assert_eq!(out.len(), 2);

    // Trigger a size-change DRC flush (which empties `reference_frames`).
    decoder.codec.double_negotiated_width();
    // Let the engine return a failed handle for the inter frame that sees empty slots.
    decoder.backend.fail_next_submit();
    feed_bytes(&mut decoder, 2, units[2], &mut out)
        .expect("inter frame after size change succeeds without LostReferences");
    assert_eq!(out.len(), 3);
    let pic2 = &out[2].picture;
    assert!(pic2.failed, "backend returned a failed handle");
    assert!(
        pic2.references.iter().all(Option::is_none),
        "inter frame after size change received None slots"
    );

    // Subsequent inter frame refers to the failed handle in refreshed slots without error.
    feed_bytes(&mut decoder, 3, units[3], &mut out).expect("inter 3 after failed handle");
    assert_eq!(out.len(), 4);
    assert!(
        out[3].picture.references.iter().flatten().any(|r| r.decoded_at == 2 && r.failed),
        "failed handle entered refreshed slots and is visible to later frames"
    );

    // Empty all slots (as after a flush/entry) and feed show_existing_frame on empty slot 0:
    // produces neither picture nor error, and leaves slots untouched.
    decoder.flush().expect("flush");
    // Re-enter Decoding state with the same format (negotiation_info matches) by feeding
    // `show_existing_frame` directly after clearing slots while Decoding.
    feed_bytes(&mut decoder, 4, units[0], &mut out).expect("key frame to enter Decoding");
    let count_before = out.len();
    decoder.codec.clear_reference_frames();
    feed_bytes(&mut decoder, 5, &VP9_SHOW_SLOT_0, &mut out)
        .expect("show_existing_frame on empty slot must not error");
    assert_eq!(out.len(), count_before, "show_existing_frame on empty slot outputs no picture");
    assert!(
        decoder.codec.reference_frames().iter().all(Option::is_none),
        "show_existing_frame on empty slot changes no slots"
    );

    // Unreadable VP9 frame header still returns LostReferences.
    let err = feed_bytes(&mut decoder, 6, &units[1][..1], &mut out)
        .expect_err("unreadable VP9 header must return LostReferences");
    assert!(matches!(err, DecodeError::LostReferences(_)), "{err:?}");
}

// ---------------------------------------------------------------------------
// AV1 F11b tests
// ---------------------------------------------------------------------------

/// AV1 with `keeps_failed_pictures() == true`:
/// - inter frame finding empty slots is submitted with `None` slots (no `LostReferences`);
/// - `show_existing_frame` on an empty slot produces neither picture nor error;
/// - corrupted tile group inside an `OBU_FRAME` fails the picture immediately and submits a
///   failed handle into refreshed slots;
/// - unreadable frame header returns `LostReferences`.
#[test]
fn av1_empty_slots_failed_tile_group_and_show_existing() {
    // 1. Inter frame with empty slots -> submitted with None slots, no LostReferences.
    {
        let seq = Av1Sequence::default();
        let key = Av1Frame::shown_key();
        let inter = Av1Frame {
            frame_type: AV1_INTER_FRAME,
            show_frame: true,
            refresh_frame_flags: 1,
            ..Default::default()
        };
        let tu0 = low_overhead(&[TestObu::temporal_delimiter(), seq.header(), seq.frame(&key)]);
        let tu1 = low_overhead(&[TestObu::temporal_delimiter(), seq.frame(&inter)]);

        let mut decoder = new_f11b_decoder::<Av1>();
        let mut out = Vec::new();
        feed_bytes(&mut decoder, 0, &tu0, &mut out).expect("key frame");
        decoder.codec.clear_reference_frames();
        decoder.backend.fail_next_submit();
        feed_bytes(&mut decoder, 1, &tu1, &mut out)
            .expect("inter frame with empty slots must not return LostReferences");
        let pic1 = &by_timestamp(&out, 1).picture;
        assert!(pic1.failed);
        assert!(pic1.references.iter().all(Option::is_none));

        // show_existing_frame targeting empty slot 1 (temporal delimiter + frame header OBU:
        // show_existing_frame = 1, frame_to_show_map_idx = 1).
        decoder.codec.clear_reference_frames();
        let before = out.len();
        let show_slot_1 = [0x12u8, 0x00, 0x1a, 0x01, 0x98];
        feed_bytes(&mut decoder, 2, &show_slot_1, &mut out)
            .expect("show_existing_frame on empty slot must not error");
        assert_eq!(out.len(), before, "no picture emitted for empty slot");
        assert!(decoder.codec.reference_frames().iter().all(Option::is_none));
    }

    // 2. Corrupted second tile group of a multi-tile picture in progress: `fail_picture` runs
    //    immediately, any remaining tile group of that picture is skipped, `submit_picture` puts
    //    the failed handle into refreshed slots, and the next frame sees that failed handle!
    {
        let seq = Av1Sequence { two_tiles: true, ..Default::default() };
        let key = Av1Frame::shown_key();
        let f1 = Av1Frame {
            frame_type: AV1_INTER_FRAME,
            show_frame: true,
            refresh_frame_flags: 1,
            ..Default::default()
        };
        let f2 = Av1Frame {
            frame_type: AV1_INTER_FRAME,
            show_frame: true,
            refresh_frame_flags: 1,
            ..Default::default()
        };

        let tu0 = low_overhead(&[TestObu::temporal_delimiter(), seq.header(), seq.frame(&key)]);
        // Frame 1: valid frame header, valid tile 0..=0, corrupt tile group (repeats 0..=0 when
        // parser expects tile_num == 1!), followed by another tile group that must be skipped.
        let tu1 = low_overhead(&[
            TestObu::temporal_delimiter(),
            seq.frame_header(&f1),
            seq.tile_group_of(0..=0),
            seq.tile_group_of(0..=0), // fails parse_tile_group_obu!
            seq.tile_group_of(1..=1), // skipped because skip_tiles == true!
        ]);
        let tu2 = low_overhead(&[TestObu::temporal_delimiter(), seq.frame(&f2)]);

        let mut decoder = new_f11b_decoder::<Av1>();
        let mut out = Vec::new();
        feed_bytes(&mut decoder, 0, &tu0, &mut out).expect("key frame");
        feed_bytes(&mut decoder, 1, &tu1, &mut out)
            .expect("corrupted tile group fails picture without error");
        feed_bytes(&mut decoder, 2, &tu2, &mut out)
            .expect("next frame after failed handle decodes cleanly");

        assert_eq!(out.len(), 3);
        assert!(!by_timestamp(&out, 0).picture.failed);
        assert!(by_timestamp(&out, 1).picture.failed, "frame 1 failed on corrupt tile group");
        assert!(by_timestamp(&out, 1).picture.fail_reason.is_some());
        assert!(
            by_timestamp(&out, 2)
                .picture
                .references
                .iter()
                .flatten()
                .any(|r| r.decoded_at == 1 && r.failed),
            "frame 2 references frame 1's failed handle"
        );

        // Unreadable AV1 frame header still returns LostReferences.
        let bad_header = [0x12u8, 0x00, 0x1a, 0x01, 0x00];
        let err = feed_bytes(&mut decoder, 3, &bad_header, &mut out)
            .expect_err("unreadable AV1 frame header must return LostReferences");
        assert!(matches!(err, DecodeError::LostReferences(_)), "{err:?}");
    }
}

/// AV1 incomplete temporal units (standalone `FrameHeader` with no tile group, non-final
/// `TileGroup` missing its last tile, or a new `ObuType::Frame` arriving while a prior frame is
/// still incomplete) must never commit the incomplete picture as valid:
/// - under `keeps_failed_pictures() == true`, an incomplete TU calls `fail_picture` and submits a
///   single failed handle; a mid-frame `ObuType::Frame` drops the incomplete frame and reports
///   `LostReferences` without emitting it;
/// - under `keeps_failed_pictures() == false`, an incomplete TU drops the picture, emits no
///   handle, and marks its refreshed slots lost.
#[test]
fn av1_incomplete_tu_fails_and_never_commits_as_valid() {
    let seq = Av1Sequence { two_tiles: true, ..Default::default() };
    let key = Av1Frame::shown_key();
    let f1 = Av1Frame {
        frame_type: AV1_INTER_FRAME,
        show_frame: true,
        refresh_frame_flags: 1,
        ..Default::default()
    };
    let f2 = Av1Frame {
        frame_type: AV1_INTER_FRAME,
        show_frame: true,
        refresh_frame_flags: 1,
        ..Default::default()
    };

    let tu0 = low_overhead(&[TestObu::temporal_delimiter(), seq.header(), seq.frame(&key)]);
    let tu_header_only = low_overhead(&[TestObu::temporal_delimiter(), seq.frame_header(&f1)]);
    let tu_partial_tiles = low_overhead(&[
        TestObu::temporal_delimiter(),
        seq.frame_header(&f1),
        seq.tile_group_of(0..=0),
    ]);
    let tu_frame_before_last_tile = low_overhead(&[
        TestObu::temporal_delimiter(),
        seq.frame_header(&f1),
        seq.tile_group_of(0..=0),
        seq.frame(&f2),
    ]);
    let tu_next = low_overhead(&[TestObu::temporal_delimiter(), seq.frame(&f2)]);

    // 1. keeps_failed == true: standalone FrameHeader and partial TileGroup each fail_picture and
    //    submit exactly one failed handle (never a valid handle).
    for (name, incomplete_tu) in
        [("standalone FrameHeader", &tu_header_only), ("partial TileGroup", &tu_partial_tiles)]
    {
        let mut decoder = new_f11b_decoder::<Av1>();
        let mut out = Vec::new();
        feed_bytes(&mut decoder, 0, &tu0, &mut out).expect("key");
        feed_bytes(&mut decoder, 1, incomplete_tu, &mut out)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(out.len(), 2, "{name}: emitted once");
        let pic1 = &by_timestamp(&out, 1).picture;
        assert!(pic1.failed, "{name}: incomplete picture must be marked failed");
        assert!(pic1.fail_reason.is_some(), "{name}: fail_picture must be called");

        // Subsequent frame decodes cleanly and sees the failed handle in slot 0.
        feed_bytes(&mut decoder, 2, &tu_next, &mut out).unwrap_or_else(|e| panic!("{name} next: {e}"));
        assert_eq!(out.len(), 3, "{name}: next frame emitted");
        assert!(
            by_timestamp(&out, 2)
                .picture
                .references
                .iter()
                .flatten()
                .any(|r| r.decoded_at == 1 && r.failed),
            "{name}: next frame sees failed handle"
        );
    }

    // 2. keeps_failed == true: ObuType::Frame arriving while still in frame must NOT submit the
    //    incomplete prior frame as valid; it drops the unit and returns LostReferences.
    {
        let mut decoder = new_f11b_decoder::<Av1>();
        let mut out = Vec::new();
        feed_bytes(&mut decoder, 0, &tu0, &mut out).expect("key");
        let err = feed_bytes(&mut decoder, 1, &tu_frame_before_last_tile, &mut out)
            .expect_err("ObuType::Frame mid-frame must error");
        assert!(matches!(err, DecodeError::LostReferences(_)), "{err:?}");
        assert_eq!(out.len(), 1, "incomplete prior frame must never be committed as valid");

        // All reference slots were invalidated by drop_unit(false).
        let err2 = feed_bytes(&mut decoder, 2, &tu_next, &mut out)
            .expect_err("subsequent inter frame must observe invalidated slots");
        assert!(matches!(err2, DecodeError::LostReferences(_)), "{err2:?}");
    }

    // 3. keeps_failed == false: incomplete TU drops the incomplete picture (no handle committed)
    //    and marks its refreshed slots lost so the next dependent inter frame fails with
    //    LostReferences.
    for (name, incomplete_tu) in
        [("standalone FrameHeader", &tu_header_only), ("partial TileGroup", &tu_partial_tiles)]
    {
        let mut decoder =
            StatelessDecoder::<Av1, HostBackend>::new(HostBackend::default(), BlockingMode::Blocking)
                .expect("default host decoder");
        let mut out = Vec::new();
        feed_bytes(&mut decoder, 0, &tu0, &mut out).expect("key");
        feed_bytes(&mut decoder, 1, incomplete_tu, &mut out)
            .unwrap_or_else(|e| panic!("!keeps_failed {name}: {e}"));
        assert_eq!(out.len(), 1, "!keeps_failed {name}: incomplete picture must not be emitted");

        let err = feed_bytes(&mut decoder, 2, &tu_next, &mut out)
            .expect_err("!keeps_failed: next frame depending on dropped slot must see LostReferences");
        assert!(matches!(err, DecodeError::LostReferences(_)), "{name}: {err:?}");
    }
}

/// AV1 Annex-B mid-TU tile failure under `keeps_failed_pictures() == true` must preserve Annex-B
/// temporal/frame-unit counters and `current_frame_id` for the next OBU/frame in the same TU.
#[test]
fn av1_annexb_mid_tu_tile_failure_preserves_framing_and_frame_id() {
    let seq = Av1Sequence {
        frame_ids: Some((2, 0)),
        order_hint_bits: 5,
        two_tiles: true,
        ..Default::default()
    };
    let key = Av1Frame { id: 1, order_hint: 1, ..Av1Frame::shown_key() };
    let f2_hidden = Av1Frame {
        frame_type: AV1_INTER_FRAME,
        show_frame: false,
        id: 2,
        order_hint: 2,
        refresh_frame_flags: 1,
        ref_ids: [1; 7],
        ..Default::default()
    };
    let f3_shown = Av1Frame {
        frame_type: AV1_INTER_FRAME,
        show_frame: true,
        id: 3,
        order_hint: 3,
        refresh_frame_flags: 1,
        ref_ids: [2; 7],
        ..Default::default()
    };

    // TU 0: key frame in Annex-B length-delimited format.
    let tu0 = length_delimited(&[&[TestObu::temporal_delimiter(), seq.header(), seq.frame(&key)]]);
    // TU 1: two frame units in ONE Annex-B temporal unit:
    //   - frame unit 0: f2 fails on duplicate tile group 0..=0, remaining tile group 1..=1 skipped;
    //   - frame unit 1: f3 follows in the SAME TU and references f2 (id 2).
    let tu1 = length_delimited(&[
        &[
            TestObu::temporal_delimiter(),
            seq.frame_header(&f2_hidden),
            seq.tile_group_of(0..=0),
            seq.tile_group_of(0..=0), // corrupt -> fail_and_submit_current_pic -> finish_frame()
            seq.tile_group_of(1..=1), // skipped cleanly without breaking Annex-B framing
        ],
        &[seq.frame(&f3_shown)],
    ]);

    let mut decoder = new_f11b_decoder::<Av1>();
    let mut out = Vec::new();
    feed_bytes(&mut decoder, 0, &tu0, &mut out).expect("Annex-B key frame");
    feed_bytes(&mut decoder, 1, &tu1, &mut out)
        .expect("Annex-B mid-TU tile failure must preserve framing for frame 3");

    assert_eq!(out.len(), 2, "key frame and frame 3 emitted");
    assert!(!by_timestamp(&out, 0).picture.failed);
    let pic3 = &by_timestamp(&out, 1).picture;
    assert!(!pic3.failed, "frame 3 decoded cleanly after mid-TU tile failure");
    assert!(
        pic3.references.iter().flatten().any(|r| r.decoded_at == 1 && r.failed),
        "frame 3 references f2's failed handle from the same TU"
    );

    // Verify `current_frame_id` was NOT cleared by `fail_and_submit_current_pic`: a duplicate
    // frame_id (id == 2 right after f2 failed) must be rejected as an invalid frame_id!
    let f2_dup_id = Av1Frame {
        frame_type: AV1_INTER_FRAME,
        show_frame: true,
        id: 2,
        order_hint: 3,
        refresh_frame_flags: 1,
        ref_ids: [2; 7],
        ..Default::default()
    };
    let tu1_dup = length_delimited(&[
        &[
            TestObu::temporal_delimiter(),
            seq.frame_header(&f2_hidden),
            seq.tile_group_of(0..=0),
            seq.tile_group_of(0..=0), // fails f2 (id == 2)
        ],
        &[seq.frame(&f2_dup_id)], // duplicate id == 2 must fail frame_id conformance check!
    ]);
    let mut decoder2 = new_f11b_decoder::<Av1>();
    let mut out2 = Vec::new();
    feed_bytes(&mut decoder2, 0, &tu0, &mut out2).expect("key");
    let err = feed_bytes(&mut decoder2, 1, &tu1_dup, &mut out2)
        .expect_err("duplicate frame_id after mid-TU tile failure must be rejected");
    assert!(matches!(err, DecodeError::LostReferences(_)), "{err:?}");
}

/// AV1 unreadable frame header at the end of a TU (`last_of_unit == true`) under
/// `keeps_failed_pictures() == true` must invalidate ALL reference slots (`drop_unit(false)`), so
/// a subsequent inter frame fed without a restart still fails with `LostReferences`.
#[test]
fn av1_unreadable_frame_header_at_end_of_tu_invalidates_all_slots() {
    let seq = Av1Sequence::default();
    let key = Av1Frame::shown_key();
    let inter = Av1Frame {
        frame_type: AV1_INTER_FRAME,
        show_frame: true,
        refresh_frame_flags: 1,
        ..Default::default()
    };
    let tu0 = low_overhead(&[TestObu::temporal_delimiter(), seq.header(), seq.frame(&key)]);
    let tu_inter = low_overhead(&[TestObu::temporal_delimiter(), seq.frame(&inter)]);

    // Truncated FrameHeader OBU (last OBU of TU) and truncated Frame OBU (last OBU of TU).
    let bad_frame_header_tu = [0x12u8, 0x00, 0x1a, 0x01, 0x00];
    let bad_frame_obu_tu = [0x12u8, 0x00, 0x32, 0x01, 0x00];

    for (name, bad_tu) in [
        ("truncated FrameHeader at TU end", &bad_frame_header_tu[..]),
        ("truncated Frame OBU at TU end", &bad_frame_obu_tu[..]),
    ] {
        let mut decoder = new_f11b_decoder::<Av1>();
        let mut out = Vec::new();
        feed_bytes(&mut decoder, 0, &tu0, &mut out).expect("key frame");
        assert_eq!(out.len(), 1);

        let err = feed_bytes(&mut decoder, 1, bad_tu, &mut out)
            .expect_err("unreadable header at TU end must return LostReferences");
        assert!(matches!(err, DecodeError::LostReferences(_)), "{name}: {err:?}");

        // Without flushing/restarting, the next inter frame MUST still see LostReferences because
        // `drop_unit(false)` marked all reference slots lost.
        let err_next = feed_bytes(&mut decoder, 2, &tu_inter, &mut out)
            .expect_err("inter frame after unreadable header must fail with LostReferences");
        assert!(matches!(err_next, DecodeError::LostReferences(_)), "{name} next: {err_next:?}");
        assert_eq!(out.len(), 1, "{name}: no inter frame decoded against invalidated slots");
    }
}

/// AV1 `DecodingState::Reset` with `show_existing_frame`:
/// - a valid `show_existing_frame` (even when stale `ref_info` holds a hidden `KeyFrame` and/or
///   `frame_id_numbers_present_flag` + `decoder_model_info_present_flag` are enabled) is skipped
///   with `Ok(())` and stays in `Reset` (does NOT transition to `Decoding`);
/// - a corrupt/truncated `show_existing_frame` OBU (missing trailing bits, truncated
///   `display_frame_id`, or truncated `frame_presentation_time`) is rejected rather than silently
///   swallowed as `Ok(())`.
#[test]
fn av1_reset_show_existing_frame_stays_in_reset_and_rejects_corrupt() {
    let seq = Av1Sequence {
        timing: Some(false), // decoder_model_info_present_flag && !equal_picture_interval
        frame_ids: Some((2, 0)),
        order_hint_bits: 5,
        ..Default::default()
    };
    // Hidden key frame in slot 0 (showable_frame = true, frame_type = KeyFrame!) so stale
    // `ref_info[0]` after `flush()` has `ref_frame_type == KeyFrame`!
    let hidden_key = Av1Frame {
        id: 1,
        order_hint: 1,
        show_frame: false,
        refresh_frame_flags: 1,
        ..Default::default()
    };
    let inter = Av1Frame {
        frame_type: AV1_INTER_FRAME,
        show_frame: true,
        id: 2,
        order_hint: 2,
        refresh_frame_flags: 1,
        ref_ids: [1; 7],
        ..Default::default()
    };
    let next_key = Av1Frame { id: 10, order_hint: 10, ..Av1Frame::shown_key() };

    let tu0 = low_overhead(&[TestObu::temporal_delimiter(), seq.header(), seq.frame(&hidden_key)]);
    // Valid show_existing_frame targeting slot 0 (even with a different display_frame_id from a
    // later GOP while waiting for a key frame in Reset!).
    let tu_valid_show =
        low_overhead(&[TestObu::temporal_delimiter(), seq.show_existing_frame(0, 7, 0x1234_5678)]);
    let tu_inter = low_overhead(&[TestObu::temporal_delimiter(), seq.frame(&inter)]);
    let tu_next_key = low_overhead(&[TestObu::temporal_delimiter(), seq.frame(&next_key)]);

    // 1. Valid show_existing_frame in Reset returns Ok(()) and stays in Reset.
    for keeps_failed in [false, true] {
        let backend = if keeps_failed {
            HostBackend::with_failed_pictures()
        } else {
            HostBackend::default()
        };
        let mut decoder =
            StatelessDecoder::<Av1, HostBackend>::new(backend, BlockingMode::Blocking)
                .expect("AV1 decoder");
        let mut out = Vec::new();
        feed_bytes(&mut decoder, 0, &tu0, &mut out).expect("hidden key");
        decoder.flush().expect("flush into Reset");

        // Valid show_existing_frame in Reset: skipped cleanly, no picture emitted, stays in Reset!
        feed_bytes(&mut decoder, 1, &tu_valid_show, &mut out)
            .expect("valid show_existing_frame in Reset must succeed");
        assert!(out.is_empty(), "show_existing_frame in Reset emits no picture");

        // Prove we stayed in Reset: an inter frame right after is ALSO skipped cleanly (whereas if
        // Reset had wrongly transitioned to Decoding, this inter frame would decode or fail!).
        feed_bytes(&mut decoder, 2, &tu_inter, &mut out)
            .expect("inter frame after show_existing_frame is still skipped in Reset");
        assert!(out.is_empty(), "decoder stayed in Reset");

        // A real KeyFrame resumes Decoding and emits output.
        feed_bytes(&mut decoder, 3, &tu_next_key, &mut out).expect("real key frame resumes");
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].timestamp, 3);
    }

    // 2. Corrupt/truncated show_existing_frame OBUs whose first bit is 1 MUST be rejected (both in
    //    Reset and in Decoding with keeps_failed == true):
    //    - 1-byte payload 0x80: show_existing_frame=1, slot=0, missing presentation time/frame_id/trailing_one_bit
    //    - simple sequence (no timing/frame_ids): 0x80 (missing trailing_one_bit) and [0x98, 0xff] (non-zero trailing bits)
    {
        let mut decoder = new_f11b_decoder::<Av1>();
        let mut out = Vec::new();
        feed_bytes(&mut decoder, 0, &tu0, &mut out).expect("hidden key");
        decoder.flush().expect("flush into Reset");

        let truncated_show = [0x12u8, 0x00, 0x1a, 0x01, 0x98]; // lacks 32-bit presentation_time & 5-bit frame_id
        let err = feed_bytes(&mut decoder, 1, &truncated_show, &mut out)
            .expect_err("truncated show_existing_frame in Reset must be rejected");
        assert!(matches!(err, DecodeError::LostReferences(_)), "{err:?}");
    }

    {
        let simple_seq = Av1Sequence::default();
        let simple_key = Av1Frame::shown_key();
        let simple_tu0 = low_overhead(&[
            TestObu::temporal_delimiter(),
            simple_seq.header(),
            simple_seq.frame(&simple_key),
        ]);
        // Missing trailing_one_bit (0x80 = 0b1000_0000) and non-zero trailing byte ([0x98, 0xff]).
        let no_trailing_one = [0x12u8, 0x00, 0x1a, 0x01, 0x80];
        let bad_trailing_zero = [0x12u8, 0x00, 0x1a, 0x02, 0x98, 0xff];

        for (name, corrupt_show) in [
            ("missing trailing_one_bit", &no_trailing_one[..]),
            ("non-zero trailing bits", &bad_trailing_zero[..]),
        ] {
            // In Reset (with !keeps_failed -> ParseFrameError).
            let mut dec_reset = StatelessDecoder::<Av1, HostBackend>::new(
                HostBackend::default(),
                BlockingMode::Blocking,
            )
            .expect("decoder");
            let mut out = Vec::new();
            feed_bytes(&mut dec_reset, 0, &simple_tu0, &mut out).expect("key");
            dec_reset.flush().expect("flush");
            let err = feed_bytes(&mut dec_reset, 1, corrupt_show, &mut out)
                .expect_err("corrupt show_existing_frame in Reset must be rejected");
            assert!(matches!(err, DecodeError::ParseFrameError(_)), "{name} reset: {err:?}");

            // In Decoding with empty slots + keeps_failed == true -> LostReferences (NOT Ok(())!).
            let mut dec_f11b = new_f11b_decoder::<Av1>();
            let mut out2 = Vec::new();
            feed_bytes(&mut dec_f11b, 0, &simple_tu0, &mut out2).expect("key");
            dec_f11b.codec.clear_reference_frames();
            let err2 = feed_bytes(&mut dec_f11b, 1, corrupt_show, &mut out2)
                .expect_err("corrupt show_existing_frame on empty slot must be rejected");
            assert!(matches!(err2, DecodeError::LostReferences(_)), "{name} f11b: {err2:?}");
        }
    }
}

/// Wrapper around `HostBackend` with `keeps_failed_pictures() == true` that can inject a fatal
/// `StatelessBackendError` on the next `decode_tile_group` call.
struct FailTileGroupAv1Backend {
    inner: HostBackend,
    fail_next_tile_group: bool,
    fail_picture_calls: usize,
}

impl FailTileGroupAv1Backend {
    fn new() -> Self {
        Self {
            inner: HostBackend::with_failed_pictures(),
            fail_next_tile_group: false,
            fail_picture_calls: 0,
        }
    }
}

impl StatelessDecoderBackend for FailTileGroupAv1Backend {
    type Handle = HostHandle;

    fn stream_info(&self) -> Option<&StreamInfo> {
        self.inner.stream_info()
    }

    fn reset_backend(&mut self) -> anyhow::Result<()> {
        self.inner.reset_backend()
    }

    fn duplicate_handle(&self, handle: &HostHandle, timestamp: u64) -> HostHandle {
        self.inner.duplicate_handle(handle, timestamp)
    }

    fn keeps_failed_pictures(&self) -> bool {
        true
    }
}

impl StatelessDecoderBackendPicture<Av1> for FailTileGroupAv1Backend {
    type Picture = PendingPicture;
}

impl StatelessAV1DecoderBackend for FailTileGroupAv1Backend {
    fn change_stream_info(&mut self, stream_info: &Av1StreamInfo) -> StatelessBackendResult<()> {
        self.inner.change_stream_info(stream_info)
    }

    fn new_picture(
        &mut self,
        hdr: &Av1FrameHeaderObu,
        timestamp: u64,
        alloc_cb: &mut dyn FnMut() -> Option<HostFrame>,
    ) -> NewPictureResult<PendingPicture> {
        self.inner.new_picture(hdr, timestamp, alloc_cb)
    }

    fn begin_picture(
        &mut self,
        picture: &mut PendingPicture,
        stream_info: &Av1StreamInfo,
        hdr: &Av1FrameHeaderObu,
        reference_frames: &[Option<HostHandle>; AV1_NUM_REF_FRAMES],
    ) -> StatelessBackendResult<()> {
        self.inner.begin_picture(picture, stream_info, hdr, reference_frames)
    }

    fn decode_tile_group(
        &mut self,
        picture: &mut PendingPicture,
        tile_group: Av1TileGroupObu,
    ) -> StatelessBackendResult<()> {
        if self.fail_next_tile_group {
            self.fail_next_tile_group = false;
            return Err(StatelessBackendError::Other(anyhow::anyhow!(
                "injected backend failure in decode_tile_group"
            )));
        }
        self.inner.decode_tile_group(picture, tile_group)
    }

    fn submit_picture(&mut self, picture: PendingPicture) -> StatelessBackendResult<HostHandle> {
        self.inner.submit_picture(picture)
    }

    fn fail_picture(&mut self, picture: &mut PendingPicture, why: &str) {
        self.fail_picture_calls += 1;
        self.inner.fail_picture(picture, why);
    }
}

fn feed_av1_custom(
    decoder: &mut StatelessDecoder<Av1, FailTileGroupAv1Backend>,
    timestamp: u64,
    bytes: &[u8],
    out: &mut Vec<HostHandle>,
) -> Result<(), DecodeError> {
    let mut consumed = 0;
    while consumed < bytes.len() {
        match decoder.decode(timestamp, &bytes[consumed..], &mut || Some(HostFrame)) {
            Ok(n) => consumed += n,
            Err(DecodeError::CheckEvents) => (),
            Err(e) => return Err(e),
        }
        while let Some(ev) = decoder.next_event() {
            if let DecoderEvent::FrameReady(h) = ev {
                out.push(h);
            }
        }
    }
    Ok(())
}

/// Fatal `DecodeError::BackendError` returned from AV1 `decode_tile_group` must propagate under
/// `keeps_failed_pictures() == true` (for both `ObuType::Frame` and standalone `ObuType::TileGroup`)
/// without invoking `fail_picture` or committing a handle, and must mark the frame's refreshed
/// slots lost.
#[test]
fn av1_backend_error_in_decode_tile_group_propagates_under_keeps_failed() {
    let seq = Av1Sequence { two_tiles: true, ..Default::default() };
    let key = Av1Frame::shown_key();
    let f1 = Av1Frame {
        frame_type: AV1_INTER_FRAME,
        show_frame: true,
        refresh_frame_flags: 1,
        ..Default::default()
    };
    let f2 = Av1Frame {
        frame_type: AV1_INTER_FRAME,
        show_frame: true,
        refresh_frame_flags: 1,
        ..Default::default()
    };

    let tu0 = low_overhead(&[TestObu::temporal_delimiter(), seq.header(), seq.frame(&key)]);
    let tu_frame = low_overhead(&[TestObu::temporal_delimiter(), seq.frame(&f1)]);
    let tu_split = low_overhead(&[
        TestObu::temporal_delimiter(),
        seq.frame_header(&f1),
        seq.tile_group_of(0..=1),
    ]);
    let tu_next = low_overhead(&[TestObu::temporal_delimiter(), seq.frame(&f2)]);

    for (name, target_tu) in [("ObuType::Frame", &tu_frame), ("ObuType::TileGroup", &tu_split)] {
        let mut decoder = StatelessDecoder::<Av1, FailTileGroupAv1Backend>::new(
            FailTileGroupAv1Backend::new(),
            BlockingMode::Blocking,
        )
        .expect("custom AV1 decoder");
        let mut out = Vec::new();
        feed_av1_custom(&mut decoder, 0, &tu0, &mut out).expect("key");
        assert_eq!(out.len(), 1);

        decoder.backend.fail_next_tile_group = true;
        let err = feed_av1_custom(&mut decoder, 1, target_tu, &mut out)
            .expect_err("BackendError in decode_tile_group must propagate");
        assert!(matches!(err, DecodeError::BackendError(_)), "{name}: {err:?}");
        assert_eq!(
            decoder.backend.fail_picture_calls, 0,
            "{name}: fatal BackendError must not fall into fail_picture recovery"
        );
        assert_eq!(out.len(), 1, "{name}: no handle committed on BackendError");

        // The failed frame's refreshed slot (slot 0) was marked lost, so a subsequent inter frame
        // referencing slot 0 fails with LostReferences.
        let err_next = feed_av1_custom(&mut decoder, 2, &tu_next, &mut out)
            .expect_err("slot refreshed by BackendError frame must be marked lost");
        assert!(matches!(err_next, DecodeError::LostReferences(_)), "{name} next: {err_next:?}");
    }
}
