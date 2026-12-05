// Copyright 2024 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! Host (GPU-independent) unit tests for CABAC and the 8x8 transform in the H.264 predictor: the
//! PPS codes each where the configuration asks for it and the profile has it (never in Baseline,
//! the 8x8 transform only in the High profiles), and a parser reads the PPS and a CABAC P slice's
//! header back as the predictor built them.

use std::io::Cursor;

use crate::codec::h264::parser::Level;
use crate::codec::h264::parser::Nalu;
use crate::codec::h264::parser::Parser;
use crate::codec::h264::parser::Pps;
use crate::codec::h264::parser::Profile;
use crate::codec::h264::parser::SliceHeader;
use crate::codec::h264::parser::Sps;
use crate::codec::h264::synthesizer::Synthesizer;
use crate::encoder::h264::EncoderConfig;
use crate::encoder::stateless::h264::predictor::LowDelayH264;
use crate::encoder::stateless::h264::BackendRequest;
use crate::encoder::stateless::predictor::LowDelayDelegate;
use crate::encoder::stateless::FrameMetadata;
use crate::encoder::PredictionStructure;
use crate::Fourcc;
use crate::FrameLayout;
use crate::Resolution;

fn frame_meta(timestamp: u64) -> FrameMetadata {
    FrameMetadata {
        timestamp,
        layout: FrameLayout {
            format: (Fourcc::from(b"NV12"), 0),
            size: Resolution { width: 1280, height: 720 },
            planes: vec![],
        },
        force_keyframe: false,
    }
}

fn config(profile: Profile, cabac: bool, transform_8x8: bool) -> EncoderConfig {
    EncoderConfig {
        resolution: Resolution { width: 1280, height: 720 },
        profile,
        level: Level::L4,
        pred_structure: PredictionStructure::LowDelay { limit: 30 },
        cabac,
        transform_8x8,
        ..Default::default()
    }
}

/// The IDR's and the following P frame's requests of a predictor over `config`.
fn idr_and_p(config: EncoderConfig) -> (BackendRequest<(), ()>, BackendRequest<(), ()>) {
    let mut pred: LowDelayH264<(), ()> = LowDelayH264::new(config, 30);
    let idr = pred.request_keyframe((), frame_meta(0), true).unwrap();
    pred.counter = 1;
    let p = pred.request_interframe((), frame_meta(1)).unwrap();
    (idr, p)
}

/// `(entropy_coding_mode_flag, transform_8x8_mode_flag)` of the PPS a predictor over `config`
/// states.
fn pps_flags(config: EncoderConfig) -> (bool, bool) {
    let (idr, _) = idr_and_p(config);
    (idr.pps.entropy_coding_mode_flag, idr.pps.transform_8x8_mode_flag)
}

/// CABAC in every profile but Baseline and Extended, the 8x8 transform in the High profiles
/// alone, both on by default.
#[test]
fn the_profile_decides_what_the_pps_may_code() {
    for (profile, want) in [
        (Profile::Baseline, (false, false)),
        (Profile::Extended, (false, false)),
        (Profile::Main, (true, false)),
        (Profile::High, (true, true)),
        (Profile::High10, (true, true)),
        (Profile::High422P, (true, true)),
    ] {
        assert_eq!(pps_flags(config(profile, true, true)), want, "profile_idc {}", profile as u8);
        let default = EncoderConfig { profile, ..Default::default() };
        assert_eq!(pps_flags(default), want, "profile_idc {} by default", profile as u8);
    }
}

/// A configuration that asks for neither gets neither, in any profile.
#[test]
fn a_configuration_that_asks_for_neither_gets_neither() {
    assert_eq!(pps_flags(config(Profile::High, false, false)), (false, false));
    assert_eq!(pps_flags(config(Profile::High, false, true)), (false, true));
    assert_eq!(pps_flags(config(Profile::High, true, false)), (true, false));
    assert_eq!(pps_flags(config(Profile::Main, false, true)), (false, false));
}

/// The SPS and PPS of `req` synthesized, and a parser that has read them.
fn parser_of(req: &BackendRequest<(), ()>) -> Parser {
    let mut parameter_sets = Vec::new();
    Synthesizer::<'_, Sps, _>::synthesize(3, &req.sps, &mut parameter_sets, true).unwrap();
    Synthesizer::<'_, Pps, _>::synthesize(3, &req.pps, &mut parameter_sets, true).unwrap();
    let mut parser = Parser::default();
    let mut cursor = Cursor::new(&parameter_sets[..]);
    parser.parse_sps(&Nalu::next(&mut cursor).unwrap()).unwrap();
    parser.parse_pps(&Nalu::next(&mut cursor).unwrap()).unwrap();
    parser
}

/// The High profile PPS reads back with CABAC and the 8x8 transform (its trailing
/// `transform_8x8_mode_flag`, `pic_scaling_matrix_present_flag` and `second_chroma_qp_index_offset`
/// syntax), the Main profile one with CABAC and none of that syntax.
#[test]
fn the_pps_reads_back_as_built() {
    for (profile, want) in [(Profile::High, (true, true)), (Profile::Main, (true, false))] {
        let (idr, _) = idr_and_p(config(profile, true, true));
        let parser = parser_of(&idr);
        let pps = parser.get_pps(0).expect("no PPS read");
        assert_eq!((pps.entropy_coding_mode_flag, pps.transform_8x8_mode_flag), want);
        assert!(!pps.pic_scaling_matrix_present_flag);
        assert_eq!(pps.second_chroma_qp_index_offset, pps.chroma_qp_index_offset);
    }
}

/// A CABAC P slice's header states `cabac_init_idc` (H.264 7.3.3), which a CAVLC one has not; a
/// parser that holds the PPS reads the header back field for field.
#[test]
fn a_cabac_p_slice_header_reads_back() {
    let (idr, p) = idr_and_p(config(Profile::High, true, true));
    let parser = parser_of(&idr);
    let (nal_ref_idc, nalu_type) = p.slice_nal_header();
    let mut packed = Vec::new();
    let padding = Synthesizer::<'_, SliceHeader, _>::synthesize(
        nal_ref_idc,
        nalu_type,
        &p.header,
        &p.sps,
        &p.pps,
        &mut packed,
        true,
    )
    .unwrap();
    let cabac_bits = packed.len() * 8 - usize::from(padding);
    // The slice data's first bit, so the header's last byte reads whole.
    if padding == 0 {
        packed.push(0x80);
    } else {
        *packed.last_mut().unwrap() |= 1 << (padding - 1);
    }
    let header = parser.parse_slice_header(Nalu::next(&mut Cursor::new(&packed[..])).unwrap());
    let header = header.unwrap().header;
    assert!(header.slice_type.is_p());
    assert_eq!(header.cabac_init_idc, p.header.cabac_init_idc);
    assert_eq!(header.frame_num, p.header.frame_num);
    assert_eq!(header.pic_order_cnt_lsb, p.header.pic_order_cnt_lsb);
    assert_eq!(header.slice_qp_delta, p.header.slice_qp_delta);
    assert_eq!(header.disable_deblocking_filter_idc, p.header.disable_deblocking_filter_idc);

    // The CAVLC header is one `cabac_init_idc` (`ue(v)` 0, one bit) shorter.
    let (_, cavlc) = idr_and_p(config(Profile::High, false, true));
    let mut cavlc_packed = Vec::new();
    let cavlc_padding = Synthesizer::<'_, SliceHeader, _>::synthesize(
        nal_ref_idc,
        nalu_type,
        &cavlc.header,
        &cavlc.sps,
        &cavlc.pps,
        &mut cavlc_packed,
        true,
    )
    .unwrap();
    assert_eq!(cabac_bits, cavlc_packed.len() * 8 - usize::from(cavlc_padding) + 1);
}
