// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! Deterministic request-trace tests for the stateless LowDelay predictors (H.264, H.265, AV1).
//!
//! Captures every field of every [`BackendRequest`] plus synthesized parameter sets and slice /
//! frame headers across:
//! - regular GOPs with IDR and P frames,
//! - mid-GOP forced keyframes (verifying GOP-reset in H.264 vs fixed-grid in H.265/AV1, and
//!   preserved `order_hint` continuity in AV1),
//! - back-to-back forced keyframes and `limit == 1`,
//! - wraparound past 255 frames (`frame_num`, `pic_order_cnt_lsb`, AV1 8-bit `order_hint`),
//! - mid-GOP dynamic `tune()` changes (bitrate, quality bounds, framerate),
//! - refused-request recovery via a forced keyframe,
//! - pipelined `new_frame` batches followed by `reconstructed` callbacks,
//! - single-ref and multi-ref reconstructed queues.

use std::fmt::Write as _;

use crate::codec::av1::parser::BitDepth as Av1BitDepth;
use crate::codec::av1::parser::Profile as Av1Profile;
use crate::codec::av1::parser::SequenceHeaderObu;
use crate::codec::av1::synthesizer::Synthesizer as Av1Synthesizer;
use crate::codec::h264::parser::Level as H264Level;
use crate::codec::h264::parser::Pps as H264Pps;
use crate::codec::h264::parser::Profile as H264Profile;
use crate::codec::h264::parser::SliceHeader as H264SliceHeader;
use crate::codec::h264::parser::Sps as H264Sps;
use crate::codec::h264::synthesizer::Synthesizer as H264Synthesizer;
use crate::codec::h265::parser::Level as H265Level;
use crate::codec::h265::parser::Pps as H265Pps;
use crate::codec::h265::parser::Profile as H265Profile;
use crate::codec::h265::parser::SliceHeader as H265SliceHeader;
use crate::codec::h265::parser::Sps as H265Sps;
use crate::codec::h265::parser::Vps as H265Vps;
use crate::codec::h265::synthesizer::Synthesizer as H265Synthesizer;
use crate::encoder::av1::EncoderConfig as Av1Config;
use crate::encoder::h264::EncoderConfig as H264Config;
use crate::encoder::h265::BlockSizes as H265BlockSizes;
use crate::encoder::h265::EncoderConfig as H265Config;
use crate::encoder::stateless::av1::predictor::LowDelayAV1;
use crate::encoder::stateless::av1::BackendRequest as Av1Request;
use crate::encoder::stateless::h264::predictor::LowDelayH264;
use crate::encoder::stateless::h264::BackendRequest as H264Request;
use crate::encoder::stateless::h264::DpbEntry as H264DpbEntry;
use crate::encoder::stateless::h264::DpbEntryMeta as H264DpbEntryMeta;
use crate::encoder::stateless::h264::IsReference as H264IsReference;
use crate::encoder::stateless::h265::predictor::LowDelayH265;
use crate::encoder::stateless::h265::BackendRequest as H265Request;
use crate::encoder::stateless::h265::DpbEntry as H265DpbEntry;
use crate::encoder::stateless::h265::DpbEntryMeta as H265DpbEntryMeta;
use crate::encoder::stateless::Predictor;
use crate::encoder::EncoderColorInfo;
use crate::encoder::FrameMetadata;
use crate::encoder::PredictionStructure;
use crate::encoder::RateControl;
use crate::encoder::Tunings;
use crate::Fourcc;
use crate::FrameLayout;
use crate::Resolution;

/// FNV-1a 64-bit hash for compact, deterministic byte-vector fingerprinting without extra deps.
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn frame_meta(timestamp: u64, force_keyframe: bool) -> FrameMetadata {
    FrameMetadata {
        timestamp,
        layout: FrameLayout {
            format: (Fourcc::from(b"NV12"), 0),
            size: Resolution { width: 1280, height: 720 },
            planes: vec![],
        },
        force_keyframe,
    }
}

fn h264_config(limit: u16, emit_parameter_sets: bool) -> H264Config {
    H264Config {
        resolution: Resolution { width: 1280, height: 720 },
        profile: H264Profile::High,
        level: H264Level::L4,
        pred_structure: PredictionStructure::LowDelay { limit },
        initial_tunings: Tunings::default(),
        color: Some(EncoderColorInfo { primaries: 1, transfer: 1, matrix: 1, full_range: false }),
        emit_parameter_sets,
        cabac: true,
        transform_8x8: true,
    }
}

fn h265_config(limit: u16) -> H265Config {
    H265Config {
        resolution: Resolution { width: 1280, height: 720 },
        profile: H265Profile::Main,
        level: H265Level::L4,
        pred_structure: PredictionStructure::LowDelay { limit },
        initial_tunings: Tunings::default(),
        color: Some(EncoderColorInfo { primaries: 1, transfer: 1, matrix: 1, full_range: false }),
        block_sizes: H265BlockSizes::CONSERVATIVE,
    }
}

fn av1_config(limit: u16) -> Av1Config {
    Av1Config {
        profile: Av1Profile::Profile0,
        bit_depth: Av1BitDepth::Depth8,
        resolution: Resolution { width: 1280, height: 720 },
        pred_structure: PredictionStructure::LowDelay { limit },
        initial_tunings: Tunings {
            rate_control: RateControl::ConstantQuality(128),
            ..Default::default()
        },
        color: Some(EncoderColorInfo { primaries: 1, transfer: 1, matrix: 1, full_range: false }),
    }
}

fn format_h264_request(req: &H264Request<u64, u64>) -> String {
    let mut sps_bytes = Vec::new();
    H264Synthesizer::<'_, H264Sps, _>::synthesize(3, &req.sps, &mut sps_bytes, true).unwrap();
    let mut pps_bytes = Vec::new();
    H264Synthesizer::<'_, H264Pps, _>::synthesize(3, &req.pps, &mut pps_bytes, true).unwrap();
    let (nal_ref_idc, nalu_type) = req.slice_nal_header();
    let mut slice_bytes = Vec::new();
    let padding = H264Synthesizer::<'_, H264SliceHeader, _>::synthesize(
        nal_ref_idc,
        nalu_type,
        &req.header,
        &req.sps,
        &req.pps,
        &mut slice_bytes,
        true,
    )
    .unwrap();

    let ref0: Vec<(u64, i32, u32, H264IsReference)> = req
        .ref_list_0
        .iter()
        .map(|r| (r.recon_pic, r.meta.poc, r.meta.frame_num, r.meta.is_reference))
        .collect();
    let ref1: Vec<(u64, i32, u32, H264IsReference)> = req
        .ref_list_1
        .iter()
        .map(|r| (r.recon_pic, r.meta.poc, r.meta.frame_num, r.meta.is_reference))
        .collect();

    format!(
        "H264 in={} ts={} fk={} idr={} ps={:?} dpb=({},{},{:?}) nal=({},{:?}) \
         hdr=(st={:?},fn={},poc_lsb={},idr_id={},mb0={}) r0={:?} r1={:?} \
         ip=({},{}) mbs={} tune={:?} sps=({},{:016x}) pps=({},{:016x}) \
         slc=({},{},{:016x}) out=({},{:016x})",
        req.input,
        req.input_meta.timestamp,
        req.input_meta.force_keyframe,
        req.is_idr,
        req.parameter_sets,
        req.dpb_meta.poc,
        req.dpb_meta.frame_num,
        req.dpb_meta.is_reference,
        nal_ref_idc,
        nalu_type,
        req.header.slice_type,
        req.header.frame_num,
        req.header.pic_order_cnt_lsb,
        req.header.idr_pic_id,
        req.header.first_mb_in_slice,
        ref0,
        ref1,
        req.intra_period,
        req.ip_period,
        req.num_macroblocks,
        req.tunings,
        sps_bytes.len(),
        fnv1a_64(&sps_bytes),
        pps_bytes.len(),
        fnv1a_64(&pps_bytes),
        slice_bytes.len(),
        padding,
        fnv1a_64(&slice_bytes),
        req.coded_output.len(),
        fnv1a_64(&req.coded_output),
    )
}

fn format_h265_request(req: &H265Request<u64, u64>) -> String {
    let mut vps_bytes = Vec::new();
    H265Synthesizer::<'_, H265Vps, _>::synthesize(&req.vps, &mut vps_bytes, true).unwrap();
    let mut sps_bytes = Vec::new();
    H265Synthesizer::<'_, H265Sps, _>::synthesize(&req.sps, &mut sps_bytes, true).unwrap();
    let mut pps_bytes = Vec::new();
    H265Synthesizer::<'_, H265Pps, _>::synthesize(&req.pps, &mut pps_bytes, true).unwrap();
    let mut slice_bytes = Vec::new();
    H265Synthesizer::<'_, H265SliceHeader, _>::synthesize(
        req.nalu_type,
        &req.header,
        &req.sps,
        &req.pps,
        &mut slice_bytes,
        true,
    )
    .unwrap();

    let ref0: Vec<(u64, i32, crate::codec::h265::parser::NaluType)> =
        req.ref_list_0.iter().map(|r| (r.recon_pic, r.meta.poc, r.meta.nalu_type)).collect();
    let rps = &req.header.short_term_ref_pic_set;

    format!(
        "H265 in={} ts={} fk={} idr={} nalu={:?} dpb=({},{:?}) \
         hdr=(st={:?},poc_lsb={},rps=({},{},{},{}),rps_idx={},qp_d={}) r0={:?} \
         ip=({},{}) ctus={} tune={:?} vps=({},{:016x}) sps=({},{:016x}) pps=({},{:016x}) \
         slc=({},{:016x}) out=({},{:016x})",
        req.input,
        req.input_meta.timestamp,
        req.input_meta.force_keyframe,
        req.is_idr,
        req.nalu_type,
        req.dpb_meta.poc,
        req.dpb_meta.nalu_type,
        req.header.type_,
        req.header.pic_order_cnt_lsb,
        rps.num_negative_pics,
        rps.num_positive_pics,
        rps.delta_poc_s0[0],
        rps.used_by_curr_pic_s0[0],
        req.header.curr_rps_idx,
        req.header.qp_delta,
        ref0,
        req.intra_period,
        req.ip_period,
        req.num_ctu_in_slice,
        req.tunings,
        vps_bytes.len(),
        fnv1a_64(&vps_bytes),
        sps_bytes.len(),
        fnv1a_64(&sps_bytes),
        pps_bytes.len(),
        fnv1a_64(&pps_bytes),
        slice_bytes.len(),
        fnv1a_64(&slice_bytes),
        req.coded_output.len(),
        fnv1a_64(&req.coded_output),
    )
}

fn format_av1_request(req: &Av1Request<u64, u64>) -> String {
    let mut seq_bytes = Vec::new();
    Av1Synthesizer::<'_, SequenceHeaderObu, _>::synthesize(&req.sequence, &mut seq_bytes).unwrap();
    let refs: Vec<Option<u64>> = req.references.iter().map(|r| r.as_deref().copied()).collect();

    // Note: `req.coded_output` already contains the full synthesized TemporalDelimiterObu,
    // optional SequenceHeaderObu, and FrameHeaderObu bytes; hashing it pins every bit of every
    // header without exposing any internal filter field values.
    format!(
        "AV1 in={} ts={} fk={} ft={:?} show=({},{}) intra={} pref={} rff={:#x} err={} \
         oh={} roh={:?} rfi={:?} lfi={} q={} refs={:?} l0={:?} l1={:?} \
         ip=({},{}) tune={:?} seq=({},{:016x}) out=({},{:016x})",
        req.input,
        req.input_meta.timestamp,
        req.input_meta.force_keyframe,
        req.frame.frame_type,
        req.frame.show_frame,
        req.frame.showable_frame,
        req.frame.frame_is_intra,
        req.frame.primary_ref_frame,
        req.frame.refresh_frame_flags,
        req.frame.error_resilient_mode,
        req.frame.order_hint,
        req.frame.ref_order_hint,
        req.frame.ref_frame_idx,
        req.frame.last_frame_idx,
        req.frame.quantization_params.base_q_idx,
        refs,
        req.ref_frame_ctrl_l0,
        req.ref_frame_ctrl_l1,
        req.intra_period,
        req.ip_period,
        req.tunings,
        seq_bytes.len(),
        fnv1a_64(&seq_bytes),
        req.coded_output.len(),
        fnv1a_64(&req.coded_output),
    )
}

fn trace_h264_scenarios() -> String {
    let mut out = String::new();

    // Scenario A: 30-frame GOP over 120 frames with mid-GOP forced keyframes, back-to-back forced
    // keyframes, and mid-GOP tunings (bitrate, quality bounds, framerate).
    for emit_ps in [true, false] {
        writeln!(out, "== H264 scenario A (emit_ps={emit_ps}) ==").unwrap();
        let mut pred: LowDelayH264<u64, u64> =
            LowDelayH264::new(h264_config(30, emit_ps), 30);
        for n in 0..120u64 {
            match n {
                5 => pred
                    .tune(Tunings {
                        rate_control: RateControl::ConstantBitrate(500_000),
                        ..Default::default()
                    })
                    .unwrap(),
                12 => pred
                    .tune(Tunings {
                        rate_control: RateControl::ConstantBitrate(500_000),
                        min_quality: 15,
                        max_quality: 35,
                        framerate: 60,
                    })
                    .unwrap(),
                _ => {}
            }
            let fk = matches!(n, 7 | 19 | 20 | 30 | 31 | 75);
            let mut pending = pred.new_frame(n, frame_meta(n, fk)).unwrap();
            while let Some(req) = pending.pop() {
                writeln!(out, "{}", format_h264_request(&req)).unwrap();
                let recon = H264DpbEntry { recon_pic: req.input, meta: req.dpb_meta };
                pending.extend(pred.reconstructed(recon).unwrap());
            }
        }
    }

    // Scenario B: Wraparound > 255 frames (limit=300, 320 frames) with mid-GOP forced keyframe
    // past frame 260.
    writeln!(out, "== H264 scenario B (wraparound >255) ==").unwrap();
    let mut pred: LowDelayH264<u64, u64> = LowDelayH264::new(h264_config(300, true), 300);
    for n in 0..320u64 {
        let fk = n == 270;
        let mut pending = pred.new_frame(n, frame_meta(n, fk)).unwrap();
        while let Some(req) = pending.pop() {
            writeln!(out, "{}", format_h264_request(&req)).unwrap();
            let recon = H264DpbEntry { recon_pic: req.input, meta: req.dpb_meta };
            pending.extend(pred.reconstructed(recon).unwrap());
        }
    }

    // Scenario C: limit=1 (every frame IDR).
    writeln!(out, "== H264 scenario C (limit=1) ==").unwrap();
    let mut pred: LowDelayH264<u64, u64> = LowDelayH264::new(h264_config(1, true), 1);
    for n in 0..5u64 {
        let reqs = pred.new_frame(n, frame_meta(n, false)).unwrap();
        for req in reqs {
            writeln!(out, "{}", format_h264_request(&req)).unwrap();
            let recon = H264DpbEntry { recon_pic: req.input, meta: req.dpb_meta };
            assert!(pred.reconstructed(recon).unwrap().is_empty());
        }
    }

    // Scenario D: Multi-ref reconstructed queue (2 reconstructed frames queued before interframe).
    writeln!(out, "== H264 scenario D (multi-ref queue) ==").unwrap();
    let mut pred: LowDelayH264<u64, u64> = LowDelayH264::new(h264_config(30, true), 30);
    let r0 = pred.new_frame(0, frame_meta(0, false)).unwrap();
    for req in r0 {
        writeln!(out, "{}", format_h264_request(&req)).unwrap();
        assert!(pred
            .reconstructed(H264DpbEntry { recon_pic: 100, meta: req.dpb_meta })
            .unwrap()
            .is_empty());
    }
    assert!(pred
        .reconstructed(H264DpbEntry {
            recon_pic: 101,
            meta: H264DpbEntryMeta {
                poc: 2,
                frame_num: 1,
                is_reference: H264IsReference::ShortTerm,
            },
        })
        .unwrap()
        .is_empty());
    let r1 = pred.new_frame(1, frame_meta(1, false)).unwrap();
    assert_eq!(r1.len(), 1);
    writeln!(out, "{}", format_h264_request(&r1[0])).unwrap();

    // Scenario E: Pipelined batch of frames with overlapping keyframes + refused-frame recovery.
    writeln!(out, "== H264 scenario E (pipelined + refused recovery) ==").unwrap();
    let mut pred: LowDelayH264<u64, u64> = LowDelayH264::new(h264_config(10, true), 10);
    let mut emitted = Vec::new();
    for n in 0..45u64 {
        let fk = matches!(n, 9 | 10 | 23 | 24);
        emitted.extend(pred.new_frame(n, frame_meta(n, fk)).unwrap());
    }
    let mut idx = 0;
    while idx < emitted.len() {
        writeln!(out, "{}", format_h264_request(&emitted[idx])).unwrap();
        let recon = H264DpbEntry {
            recon_pic: emitted[idx].input,
            meta: emitted[idx].dpb_meta.clone(),
        };
        emitted.extend(pred.reconstructed(recon).unwrap());
        idx += 1;
    }
    assert_eq!(emitted.len(), 45);

    // Refused P-frame followed by forced keyframe recovery.
    let refused_p = pred.new_frame(45, frame_meta(45, false)).unwrap();
    assert_eq!(refused_p.len(), 1);
    writeln!(out, "refused: {}", format_h264_request(&refused_p[0])).unwrap();
    // Do NOT call reconstructed() for frame 45; cancel its pending recon slot just as
    // `StatelessEncoder::execute_requests` does on a refused submission.
    pred.cancel_pending_recons(refused_p.len());
    let recovered = pred.new_frame(46, frame_meta(46, true)).unwrap();
    assert_eq!(recovered.len(), 1);
    writeln!(out, "{}", format_h264_request(&recovered[0])).unwrap();
    let after = pred
        .reconstructed(H264DpbEntry {
            recon_pic: recovered[0].input,
            meta: recovered[0].dpb_meta.clone(),
        })
        .unwrap();
    assert!(after.is_empty());
    let next_p = pred.new_frame(47, frame_meta(47, false)).unwrap();
    assert_eq!(next_p.len(), 1);
    writeln!(out, "{}", format_h264_request(&next_p[0])).unwrap();

    out
}

fn trace_h265_scenarios() -> String {
    let mut out = String::new();

    // Scenario A: 30-frame GOP over 120 frames with mid-GOP forced keyframes, back-to-back forced
    // keyframes, and mid-GOP tunings.
    writeln!(out, "== H265 scenario A ==").unwrap();
    let mut pred: LowDelayH265<u64, u64> = LowDelayH265::new(h265_config(30), 30);
    for n in 0..120u64 {
        if n == 12 {
            pred.tune(Tunings {
                rate_control: RateControl::ConstantBitrate(500_000),
                min_quality: 15,
                max_quality: 35,
                framerate: 60,
            })
            .unwrap();
        }
        let fk = matches!(n, 7 | 19 | 20 | 30 | 31 | 75);
        let mut pending = pred.new_frame(n, frame_meta(n, fk)).unwrap();
        while let Some(req) = pending.pop() {
            writeln!(out, "{}", format_h265_request(&req)).unwrap();
            let recon = H265DpbEntry { recon_pic: req.input, meta: req.dpb_meta };
            pending.extend(pred.reconstructed(recon).unwrap());
        }
    }

    // Scenario B: Wraparound > 255 frames (limit=300, 320 frames).
    writeln!(out, "== H265 scenario B (wraparound >255) ==").unwrap();
    let mut pred: LowDelayH265<u64, u64> = LowDelayH265::new(h265_config(300), 300);
    for n in 0..320u64 {
        let fk = n == 270;
        let mut pending = pred.new_frame(n, frame_meta(n, fk)).unwrap();
        while let Some(req) = pending.pop() {
            writeln!(out, "{}", format_h265_request(&req)).unwrap();
            let recon = H265DpbEntry { recon_pic: req.input, meta: req.dpb_meta };
            pending.extend(pred.reconstructed(recon).unwrap());
        }
    }

    // Scenario C: limit=1.
    writeln!(out, "== H265 scenario C (limit=1) ==").unwrap();
    let mut pred: LowDelayH265<u64, u64> = LowDelayH265::new(h265_config(1), 1);
    for n in 0..5u64 {
        let reqs = pred.new_frame(n, frame_meta(n, false)).unwrap();
        for req in reqs {
            writeln!(out, "{}", format_h265_request(&req)).unwrap();
            let recon = H265DpbEntry { recon_pic: req.input, meta: req.dpb_meta };
            assert!(pred.reconstructed(recon).unwrap().is_empty());
        }
    }

    // Scenario D: Multi-ref queue (2 reconstructed frames before interframe -> HEVC picks back()).
    writeln!(out, "== H265 scenario D (multi-ref queue) ==").unwrap();
    let mut pred: LowDelayH265<u64, u64> = LowDelayH265::new(h265_config(30), 30);
    let r0 = pred.new_frame(0, frame_meta(0, false)).unwrap();
    for req in r0 {
        writeln!(out, "{}", format_h265_request(&req)).unwrap();
        assert!(pred
            .reconstructed(H265DpbEntry { recon_pic: 100, meta: req.dpb_meta })
            .unwrap()
            .is_empty());
    }
    assert!(pred
        .reconstructed(H265DpbEntry {
            recon_pic: 101,
            meta: H265DpbEntryMeta {
                poc: 0,
                nalu_type: crate::codec::h265::parser::NaluType::IdrWRadl,
            },
        })
        .unwrap()
        .is_empty());
    let r1 = pred.new_frame(1, frame_meta(1, false)).unwrap();
    assert_eq!(r1.len(), 1);
    writeln!(out, "{}", format_h265_request(&r1[0])).unwrap();

    // Scenario E: Pipelined batch of frames with overlapping keyframes.
    writeln!(out, "== H265 scenario E (pipelined) ==").unwrap();
    let mut pred: LowDelayH265<u64, u64> = LowDelayH265::new(h265_config(10), 10);
    let mut emitted = Vec::new();
    for n in 0..45u64 {
        let fk = matches!(n, 9 | 10 | 23 | 24);
        emitted.extend(pred.new_frame(n, frame_meta(n, fk)).unwrap());
    }
    let mut idx = 0;
    while idx < emitted.len() {
        writeln!(out, "{}", format_h265_request(&emitted[idx])).unwrap();
        let recon = H265DpbEntry {
            recon_pic: emitted[idx].input,
            meta: emitted[idx].dpb_meta.clone(),
        };
        emitted.extend(pred.reconstructed(recon).unwrap());
        idx += 1;
    }
    assert_eq!(emitted.len(), 45);

    out
}

fn trace_av1_scenarios() -> String {
    let mut out = String::new();

    // Scenario A: 30-frame GOP over 120 frames with mid-GOP forced keyframes, back-to-back forced
    // keyframes, and mid-GOP tunings.
    writeln!(out, "== AV1 scenario A ==").unwrap();
    let mut pred: LowDelayAV1<u64, u64> = LowDelayAV1::new(av1_config(30), 30);
    for n in 0..120u64 {
        if n == 12 {
            pred.tune(Tunings {
                rate_control: RateControl::ConstantQuality(96),
                min_quality: 10,
                max_quality: 200,
                framerate: 60,
            })
            .unwrap();
        }
        let fk = matches!(n, 7 | 19 | 20 | 30 | 31 | 75);
        let mut pending = pred.new_frame(n, frame_meta(n, fk)).unwrap();
        while let Some(req) = pending.pop() {
            writeln!(out, "{}", format_av1_request(&req)).unwrap();
            pending.extend(pred.reconstructed(req.input).unwrap());
        }
    }

    // Scenario B: Wraparound > 255 frames (limit=300, 320 frames) — exercises 8-bit order_hint
    // wrapping 255 -> 0 -> 1 AND non-reset of order_hint on forced keyframe at 270!
    writeln!(out, "== AV1 scenario B (wraparound >255) ==").unwrap();
    let mut pred: LowDelayAV1<u64, u64> = LowDelayAV1::new(av1_config(300), 300);
    for n in 0..320u64 {
        let fk = n == 270;
        let mut pending = pred.new_frame(n, frame_meta(n, fk)).unwrap();
        while let Some(req) = pending.pop() {
            writeln!(out, "{}", format_av1_request(&req)).unwrap();
            pending.extend(pred.reconstructed(req.input).unwrap());
        }
    }

    // Scenario C: limit=1.
    writeln!(out, "== AV1 scenario C (limit=1) ==").unwrap();
    let mut pred: LowDelayAV1<u64, u64> = LowDelayAV1::new(av1_config(1), 1);
    for n in 0..5u64 {
        let reqs = pred.new_frame(n, frame_meta(n, false)).unwrap();
        for req in reqs {
            writeln!(out, "{}", format_av1_request(&req)).unwrap();
            assert!(pred.reconstructed(req.input).unwrap().is_empty());
        }
    }

    // Scenario D: Multi-ref queue (2 reconstructed frames before interframe -> AV1 picks front()).
    writeln!(out, "== AV1 scenario D (multi-ref queue) ==").unwrap();
    let mut pred: LowDelayAV1<u64, u64> = LowDelayAV1::new(av1_config(30), 30);
    let r0 = pred.new_frame(0, frame_meta(0, false)).unwrap();
    for req in r0 {
        writeln!(out, "{}", format_av1_request(&req)).unwrap();
        assert!(pred.reconstructed(100).unwrap().is_empty());
    }
    assert!(pred.reconstructed(101).unwrap().is_empty());
    let r1 = pred.new_frame(1, frame_meta(1, false)).unwrap();
    assert_eq!(r1.len(), 1);
    writeln!(out, "{}", format_av1_request(&r1[0])).unwrap();

    // Scenario E: Pipelined batch of frames with overlapping keyframes.
    writeln!(out, "== AV1 scenario E (pipelined) ==").unwrap();
    let mut pred: LowDelayAV1<u64, u64> = LowDelayAV1::new(av1_config(10), 10);
    let mut emitted = Vec::new();
    for n in 0..45u64 {
        let fk = matches!(n, 9 | 10 | 23 | 24);
        emitted.extend(pred.new_frame(n, frame_meta(n, fk)).unwrap());
    }
    let mut idx = 0;
    while idx < emitted.len() {
        writeln!(out, "{}", format_av1_request(&emitted[idx])).unwrap();
        let recon = emitted[idx].input;
        emitted.extend(pred.reconstructed(recon).unwrap());
        idx += 1;
    }
    assert_eq!(emitted.len(), 45);

    out
}

#[test]
fn request_traces_match_baseline() {
    let h264 = trace_h264_scenarios();
    let h265 = trace_h265_scenarios();
    let av1 = trace_av1_scenarios();

    if let Ok(dir) = std::env::var("CROSS_CODECS_DUMP_TRACE_DIR") {
        let dir = std::path::Path::new(&dir);
        std::fs::write(dir.join("h264.trace"), &h264).unwrap();
        std::fs::write(dir.join("h265.trace"), &h265).unwrap();
        std::fs::write(dir.join("av1.trace"), &av1).unwrap();
    }

    let h264_hash = fnv1a_64(h264.as_bytes());
    let h265_hash = fnv1a_64(h265.as_bytes());
    let av1_hash = fnv1a_64(av1.as_bytes());

    // Split out Scenarios A-D from Scenario E so we independently pin:
    // 1. Scenarios A-D to their exact, byte-for-byte pre-F10 baseline fingerprints (zero drift).
    // 2. Full traces (A-E) after the P1 FIFO-alignment fix, which eliminates the pre-F10
    //    cross-IDR reference desync in Scenario E (previously frames 9/10 and 23/24 leaked
    //    obsolete pre-IDR reconstructions, producing illegal positive HEVC `delta_poc` values,
    //    AV1 frame 41 referencing pre-keyframe 38, and H.264 frame 45 referencing `[44, 43, 42]`).
    let (h264_ad, h264_e) = h264.split_once("== H264 scenario E").unwrap();
    let (h265_ad, h265_e) = h265.split_once("== H265 scenario E").unwrap();
    let (av1_ad, av1_e) = av1.split_once("== AV1 scenario E").unwrap();

    const BASELINE_H264_AD_HASH: u64 = 0x1bac_cb07_6bda_1b2f;
    const BASELINE_H265_AD_HASH: u64 = 0x580a_07ba_6a84_05b6;
    const BASELINE_AV1_AD_HASH: u64 = 0xf558_78fe_e791_1a82;

    assert_eq!(
        fnv1a_64(h264_ad.as_bytes()),
        BASELINE_H264_AD_HASH,
        "H.264 Scenarios A-D diverged from pre-F10 baseline"
    );
    assert_eq!(
        fnv1a_64(h265_ad.as_bytes()),
        BASELINE_H265_AD_HASH,
        "H.265 Scenarios A-D diverged from pre-F10 baseline"
    );
    assert_eq!(
        fnv1a_64(av1_ad.as_bytes()),
        BASELINE_AV1_AD_HASH,
        "AV1 Scenarios A-D diverged from pre-F10 baseline"
    );

    const EXPECTED_H264_FULL_HASH: u64 = 0x1e9f_6d37_ea83_2078;
    const EXPECTED_H265_FULL_HASH: u64 = 0x4fef_d554_ba16_995f;
    const EXPECTED_AV1_FULL_HASH: u64 = 0x0f1c_f163_faeb_e93f;

    assert_eq!(h264_hash, EXPECTED_H264_FULL_HASH, "H.264 full request trace diverged");
    assert_eq!(h265_hash, EXPECTED_H265_FULL_HASH, "H.265 full request trace diverged");
    assert_eq!(av1_hash, EXPECTED_AV1_FULL_HASH, "AV1 full request trace diverged");

    // Verify Scenario E pipelined-keyframe invariants explicitly: every P-frame following an IDR
    // references that IDR (never an obsolete pre-IDR frame), and every HEVC P-frame uses
    // `delta_poc = -1`.
    assert!(h264_e.contains("H264 in=11 ts=11 fk=false idr=false ps=None dpb=(2,1,ShortTerm) nal=(2,Slice) hdr=(st=P,fn=1,poc_lsb=2,idr_id=0,mb0=0) r0=[(10, 0, 0, ShortTerm)]"));
    assert!(h264_e.contains("H264 in=25 ts=25 fk=false idr=false ps=None dpb=(2,1,ShortTerm) nal=(2,Slice) hdr=(st=P,fn=1,poc_lsb=2,idr_id=0,mb0=0) r0=[(24, 0, 0, ShortTerm)]"));
    assert!(h264_e.contains("refused: H264 in=45 ts=45 fk=false idr=false ps=None dpb=(2,1,ShortTerm) nal=(2,Slice) hdr=(st=P,fn=1,poc_lsb=2,idr_id=0,mb0=0) r0=[(44, 0, 0, ShortTerm)]"));
    assert!(h265_e.contains("H265 in=11 ts=11 fk=false idr=false nalu=TrailR dpb=(1,TrailR) hdr=(st=P,poc_lsb=1,rps=(1,0,-1,true),rps_idx=0,qp_d=0) r0=[(10, 0, IdrWRadl)]"));
    assert!(h265_e.contains("H265 in=21 ts=21 fk=false idr=false nalu=TrailR dpb=(1,TrailR) hdr=(st=P,poc_lsb=1,rps=(1,0,-1,true),rps_idx=0,qp_d=0) r0=[(20, 0, IdrWRadl)]"));
    assert!(h265_e.contains("H265 in=41 ts=41 fk=false idr=false nalu=TrailR dpb=(1,TrailR) hdr=(st=P,poc_lsb=1,rps=(1,0,-1,true),rps_idx=0,qp_d=0) r0=[(40, 0, IdrWRadl)]"));
    assert!(av1_e.contains("AV1 in=11 ts=11 fk=false ft=InterFrame show=(true,true) intra=false pref=7 rff=0x1 err=true oh=1 roh=[0, 0, 0, 0, 0, 0, 0, 0] rfi=[0, 0, 0, 0, 0, 0, 0] lfi=0 q=128 refs=[Some(10), None, None, None, None, None, None]"));
    assert!(av1_e.contains("AV1 in=41 ts=41 fk=false ft=InterFrame show=(true,true) intra=false pref=7 rff=0x1 err=true oh=1 roh=[0, 0, 0, 0, 0, 0, 0, 0] rfi=[0, 0, 0, 0, 0, 0, 0] lfi=0 q=128 refs=[Some(40), None, None, None, None, None, None]"));

    // Sanity-check key behavioral invariants directly in addition to full-trace pinning:
    // 1. H.264 resets GOP on forced keyframe (frame 7 -> next natural IDR at 37, NOT 30;
    //    frame 75 -> next natural IDR at 105).
    assert!(h264.contains("H264 in=7 ts=7 fk=true idr=true ps=SpsAndPps dpb=(0,0,ShortTerm)"));
    assert!(h264.contains("H264 in=8 ts=8 fk=false idr=false ps=None dpb=(2,1,ShortTerm)"));
    assert!(h264.contains("H264 in=105 ts=105 fk=false idr=true ps=SpsAndPps dpb=(0,0,ShortTerm)"));
    // 2. H.265 keeps the old GOP grid on forced keyframe (frame 7 -> POC resets to 0, frame 8 ->
    //    POC 1, next natural IDR on old grid at 30, and frame 75 -> next natural IDR at 90).
    assert!(h265.contains("H265 in=7 ts=7 fk=true idr=true nalu=IdrWRadl dpb=(0,IdrWRadl)"));
    assert!(h265.contains("H265 in=8 ts=8 fk=false idr=false nalu=TrailR dpb=(1,TrailR)"));
    assert!(h265.contains("H265 in=90 ts=90 fk=false idr=true nalu=IdrWRadl dpb=(0,IdrWRadl)"));
    // 3. AV1 keeps the old GOP grid AND does NOT reset order_hint on forced keyframe (frame 7 ->
    //    oh=7, frame 8 -> oh=8 roh=[7, 0, ...], frame 90 -> natural KeyFrame oh=0; and across
    //    wraparound >255, frame 256 -> oh=0 roh=[255, 0, ...], frame 270 forced -> oh=14).
    assert!(av1.contains("AV1 in=7 ts=7 fk=true ft=KeyFrame show=(true,false) intra=true pref=7 rff=0xff err=true oh=7 "));
    assert!(av1.contains("AV1 in=8 ts=8 fk=false ft=InterFrame show=(true,true) intra=false pref=7 rff=0x1 err=true oh=8 roh=[7, 0, 0, 0, 0, 0, 0, 0]"));
    assert!(av1.contains("AV1 in=90 ts=90 fk=false ft=KeyFrame show=(true,false) intra=true pref=7 rff=0xff err=true oh=0 "));
    assert!(av1.contains("AV1 in=256 ts=256 fk=false ft=InterFrame show=(true,true) intra=false pref=7 rff=0x1 err=true oh=0 roh=[255, 0, 0, 0, 0, 0, 0, 0]"));
    assert!(av1.contains("AV1 in=270 ts=270 fk=true ft=KeyFrame show=(true,false) intra=true pref=7 rff=0xff err=true oh=14 "));
    // 4. Multi-ref queue invariants (H.264 takes all in rev order [101, 100]; H.265 takes back
    //    [101]; AV1 takes front [Some(100)]).
    assert!(h264.contains("r0=[(101, 2, 1, ShortTerm), (100, 0, 0, ShortTerm)]"));
    assert!(h265.contains("r0=[(101, 0, IdrWRadl)]"));
    assert!(av1.contains("refs=[Some(100), None, None, None, None, None, None]"));
}
