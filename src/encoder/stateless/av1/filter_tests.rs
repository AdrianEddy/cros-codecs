// Copyright 2024 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! Host (GPU-independent) unit tests for the AV1 encoder's in-loop filters: the deblocking
//! levels and CDEF strengths the predictor derives from the frame's quantizer, the sequence
//! header that enables CDEF, both round-tripped through the synthesizer and the parser; and the
//! frame header layout a VA-API rate controller rewrites the quantizer and filters at.

use crate::codec::av1::parser::BitDepth;
use crate::codec::av1::parser::CdefParams;
use crate::codec::av1::parser::FrameHeaderObu;
use crate::codec::av1::parser::FrameType;
use crate::codec::av1::parser::ObuAction;
use crate::codec::av1::parser::ParsedObu;
use crate::codec::av1::parser::Parser;
use crate::codec::av1::parser::Profile;
use crate::codec::av1::parser::SequenceHeaderObu;
use crate::codec::av1::reader::Reader;
use crate::codec::av1::synthesizer::FrameHeaderLayout;
use crate::codec::av1::synthesizer::Synthesizer;
use crate::encoder::av1::EncoderConfig;
use crate::encoder::stateless::av1::predictor::in_loop_filters;
use crate::encoder::stateless::av1::predictor::LowDelayAV1;
use crate::encoder::stateless::av1::predictor::MAX_BASE_QINDEX;
use crate::encoder::stateless::av1::predictor::MIN_BASE_QINDEX;
use crate::encoder::stateless::av1::BackendRequest;
use crate::encoder::stateless::predictor::LowDelayDelegate;
use crate::encoder::stateless::FrameMetadata;
use crate::encoder::stateless::Predictor;
use crate::encoder::PredictionStructure;
use crate::encoder::RateControl;
use crate::encoder::Tunings;
use crate::Fourcc;
use crate::FrameLayout;
use crate::Resolution;

fn frame_meta(timestamp: u64) -> FrameMetadata {
    FrameMetadata {
        timestamp,
        layout: FrameLayout {
            format: (Fourcc::from(b"NV12"), 0),
            size: Resolution { width: 1920, height: 1080 },
            planes: vec![],
        },
        force_keyframe: false,
    }
}

fn predictor(rate_control: RateControl) -> LowDelayAV1<(), ()> {
    let config = EncoderConfig {
        profile: Profile::Profile0,
        bit_depth: BitDepth::Depth8,
        resolution: Resolution { width: 1920, height: 1080 },
        pred_structure: PredictionStructure::LowDelay { limit: 1024 },
        initial_tunings: Tunings { rate_control, ..Default::default() },
        color: None,
    };
    LowDelayAV1::new(config, 1024)
}

/// A key frame's request at constant quality `q`.
fn keyframe(q: u32) -> BackendRequest<(), ()> {
    predictor(RateControl::ConstantQuality(q)).request_keyframe((), frame_meta(0), true).unwrap()
}

/// The four CDEF candidates `(primary, secondary)` of `cdef`, luma and chroma alike.
fn candidates(cdef: &CdefParams) -> Vec<(u32, u32)> {
    let n = 1usize << cdef.cdef_bits;
    assert_eq!(&cdef.cdef_y_pri_strength[..n], &cdef.cdef_uv_pri_strength[..n], "luma = chroma");
    assert_eq!(&cdef.cdef_y_sec_strength[..n], &cdef.cdef_uv_sec_strength[..n], "luma = chroma");
    (0..n).map(|i| (cdef.cdef_y_pri_strength[i], cdef.cdef_y_sec_strength[i])).collect()
}

/// FFmpeg's derivation (dad02dc2d7) at the points its commit message names: the luma level
/// `(q - 32)^2 * 7 >> 12` reaches 15 (chroma 8) at q 128, as libva-utils' fixed values, and its
/// cap 63 at q 224; CDEF starts at q 32 with damping `3 + q / 64` and candidates `{p, 1}`, off,
/// `{p / 2, 1}`, `{2p, 2}` of `p = q / 32`.
#[test]
fn filters_follow_the_quantizer() {
    // Up to q 32 no deblocking; below it no CDEF either.
    for q in [MIN_BASE_QINDEX, 16, 31] {
        let (lf, cdef) = in_loop_filters(q);
        assert_eq!(lf.loop_filter_level, [0; 4], "q {q}");
        assert_eq!((cdef.cdef_bits, cdef.cdef_damping), (0, 3), "q {q}");
        assert_eq!(candidates(&cdef), [(0, 0)], "q {q}");
    }

    let (lf, cdef) = in_loop_filters(32);
    assert_eq!(lf.loop_filter_level, [0; 4]);
    assert_eq!((cdef.cdef_bits, cdef.cdef_damping), (2, 3));
    assert_eq!(candidates(&cdef), [(1, 1), (0, 0), (0, 1), (2, 2)]);

    let (lf, cdef) = in_loop_filters(128);
    assert_eq!(lf.loop_filter_level, [15, 15, 8, 8]);
    assert_eq!((cdef.cdef_bits, cdef.cdef_damping), (2, 5));
    assert_eq!(candidates(&cdef), [(4, 1), (0, 0), (2, 1), (8, 2)]);

    let (lf, _) = in_loop_filters(223);
    assert_eq!(lf.loop_filter_level[0], 62);
    let (lf, _) = in_loop_filters(224);
    assert_eq!(lf.loop_filter_level, [63, 63, 32, 32]);

    // The top of the range stays within the syntax: a 4-bit primary strength, 2-bit damping.
    let (lf, cdef) = in_loop_filters(MAX_BASE_QINDEX);
    assert_eq!(lf.loop_filter_level, [63, 63, 32, 32]);
    assert_eq!((cdef.cdef_bits, cdef.cdef_damping), (2, 6));
    assert_eq!(candidates(&cdef), [(7, 1), (0, 0), (3, 1), (14, 2)]);

    // Sharpness 0, no deltas, and the reference deltas a frame without a primary reference
    // frame has.
    assert_eq!(lf.loop_filter_sharpness, 0);
    assert!(!lf.loop_filter_delta_enabled);
    assert_eq!(lf.loop_filter_ref_deltas, [1, 0, 0, 0, -1, 0, -1, -1]);
    assert_eq!(lf.loop_filter_mode_deltas, [0, 0]);
}

/// The sequence header enables CDEF, and every frame header states the filters of its
/// quantizer, the key frame's and the inter frame's.
#[test]
fn frame_headers_state_the_filters_of_their_quantizer() {
    let mut pred = predictor(RateControl::ConstantQuality(128));
    let key = pred.new_frame((), frame_meta(0)).unwrap();
    assert_eq!(key.len(), 1);
    assert_eq!(key[0].frame.frame_type, FrameType::KeyFrame);
    assert!(key[0].sequence.enable_cdef);

    let (lf, cdef) = in_loop_filters(128);
    assert_eq!(key[0].frame.loop_filter_params, lf);
    assert_eq!(key[0].frame.cdef_params, cdef);

    assert!(pred.new_frame((), frame_meta(1)).unwrap().is_empty());
    let inter = pred.reconstructed(()).unwrap();
    assert_eq!(inter.len(), 1);
    assert_eq!(inter[0].frame.frame_type, FrameType::InterFrame);
    assert_eq!(inter[0].frame.loop_filter_params, lf);
    assert_eq!(inter[0].frame.cdef_params, cdef);
}

/// A constant quality of 0 would code a lossless frame, which takes another header: the
/// predictor codes from `MIN_BASE_QINDEX`, as the frame header's syntax assumes.
#[test]
fn constant_quality_never_codes_lossless() {
    assert_eq!(keyframe(0).frame.quantization_params.base_q_idx, MIN_BASE_QINDEX);
}

/// Parses `sequence` and then `frame` (the OBUs as synthesized) and returns the frame header.
fn parse(sequence: &[u8], frame: &[u8]) -> FrameHeaderObu {
    let mut parser = Parser::default();
    for (data, want_frame) in [(sequence, false), (frame, true)] {
        let obu = match parser.read_obu(data).unwrap() {
            ObuAction::Process(obu) => obu,
            ObuAction::Drop(_) => panic!("an OBU was dropped"),
        };
        match parser.parse_obu(obu).unwrap() {
            ParsedObu::SequenceHeader(_) if !want_frame => {}
            ParsedObu::FrameHeader(fh) if want_frame => return fh,
            other => panic!("unexpected {:?}", other.obu_type()),
        }
    }
    unreachable!()
}

fn synth_sequence(seq: &SequenceHeaderObu) -> Vec<u8> {
    let mut buf = Vec::new();
    Synthesizer::<'_, SequenceHeaderObu, _>::synthesize(seq, &mut buf).unwrap();
    buf
}

fn synth_frame(
    frame: &FrameHeaderObu,
    seq: &SequenceHeaderObu,
    obu_size_bytes: usize,
) -> (Vec<u8>, FrameHeaderLayout) {
    let mut buf = Vec::new();
    let layout = Synthesizer::<'_, FrameHeaderObu, _>::synthesize_with_layout(
        frame,
        seq,
        obu_size_bytes,
        &mut buf,
    )
    .unwrap();
    (buf, layout)
}

/// The filters a decoder reads back are the predictor's, at every quantizer the derivation
/// treats apart.
#[test]
fn filters_round_trip_through_the_parser() {
    for q in [MIN_BASE_QINDEX, 31, 32, 100, 128, 224, MAX_BASE_QINDEX] {
        let req = keyframe(q);
        let (frame, _) = synth_frame(&req.frame, &req.sequence, 0);
        let parsed = parse(&synth_sequence(&req.sequence), &frame);
        assert_eq!(parsed.quantization_params.base_q_idx, q);
        let (lf, cdef) = (&req.frame.loop_filter_params, &req.frame.cdef_params);
        assert_eq!(parsed.loop_filter_params.loop_filter_level, lf.loop_filter_level, "q {q}");
        assert_eq!(parsed.loop_filter_params.loop_filter_sharpness, 0);
        assert!(!parsed.loop_filter_params.loop_filter_delta_enabled);
        assert_eq!(parsed.cdef_params, *cdef, "q {q}");
    }
}

/// Chroma deblocking levels follow when either luma level is non-zero (AV1 5.9.11): a header
/// that filters vertical luma edges alone still states its chroma levels.
#[test]
fn chroma_levels_follow_either_luma_level() {
    let req = keyframe(128);
    let mut frame = req.frame.clone();
    frame.loop_filter_params.loop_filter_level = [0, 9, 5, 4];
    let (buf, _) = synth_frame(&frame, &req.sequence, 0);
    let parsed = parse(&synth_sequence(&req.sequence), &buf);
    assert_eq!(parsed.loop_filter_params.loop_filter_level, [0, 9, 5, 4]);
}

/// Reads `bits` bits of `data` from bit `at`.
fn bits(data: &[u8], at: u32, bits: usize) -> u32 {
    let mut r = Reader::new(data);
    r.0.skip_bits(at as usize).unwrap();
    r.0.read_bits::<u32>(bits).unwrap()
}

/// The layout points at the syntax a VA-API rate controller rewrites: `base_q_idx`, the first
/// loop filter level and the CDEF damping and bits, the CDEF syntax's length (four candidates of
/// 12 bits behind 4), `obu_size` coded in the fixed length asked for, and the OBU's length.
#[test]
fn layout_locates_the_quantizer_and_the_filters() {
    let req = keyframe(128);
    for obu_size_bytes in [0, 1, 2, 4] {
        let (buf, layout) = synth_frame(&req.frame, &req.sequence, obu_size_bytes);

        assert_eq!(layout.obu_size_byte, 1, "obu_size follows the 1-byte OBU header");
        let size_len = buf.len() - 1 - Reader::new(&buf[1..]).read_leb128().unwrap() as usize;
        if obu_size_bytes != 0 {
            assert_eq!(size_len, obu_size_bytes);
        }
        assert_eq!(layout.size_in_bits as usize, buf.len() * 8);

        assert_eq!(bits(&buf, layout.base_q_idx, 8), 128);
        assert_eq!(bits(&buf, layout.loop_filter_params, 6), 15);
        assert_eq!(bits(&buf, layout.loop_filter_params + 6, 6), 15);
        assert_eq!(bits(&buf, layout.cdef_params, 2), 5 - 3, "cdef_damping_minus_3");
        assert_eq!(bits(&buf, layout.cdef_params + 2, 2), 2, "cdef_bits");
        assert_eq!(layout.cdef_params_size, 4 + 4 * 12);
        assert!(layout.base_q_idx < layout.loop_filter_params);
        assert!(layout.loop_filter_params < layout.cdef_params);

        // The fixed-length size field parses as the same header.
        let parsed = parse(&synth_sequence(&req.sequence), &buf);
        assert_eq!(parsed.cdef_params, req.frame.cdef_params);
    }
}

/// Without CDEF strengths (a quantizer below 32) `cdef_params()` is the damping and the bits
/// alone, and its layout says so.
#[test]
fn layout_of_a_header_without_cdef_strengths() {
    let req = keyframe(16);
    let (buf, layout) = synth_frame(&req.frame, &req.sequence, 4);
    assert_eq!(bits(&buf, layout.base_q_idx, 8), 16);
    assert_eq!(bits(&buf, layout.loop_filter_params, 12), 0);
    assert_eq!(layout.cdef_params_size, 4 + 12);
}

/// A fixed `obu_size` length no `leb128()` has (more than 8 bytes) is refused, not written.
#[test]
fn obu_size_longer_than_leb128_is_refused() {
    let req = keyframe(128);
    let mut buf = Vec::new();
    let res = Synthesizer::<'_, FrameHeaderObu, _>::synthesize_with_layout(
        &req.frame,
        &req.sequence,
        9,
        &mut buf,
    );
    assert!(res.is_err());
}
