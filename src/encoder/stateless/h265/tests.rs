// Copyright 2024 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! Host (GPU-independent) unit tests for the HEVC encoder: the packed-header
//! attribute decision between application-packed and driver-generated headers,
//! and the predictor's VPS / SPS /
//! PPS / slice-header field selection round-tripped through the synthesizer.

use std::io::Cursor;
use std::rc::Rc;

use crate::codec::h264::nalu::Nalu;
use crate::codec::h265::parser::Level;
use crate::codec::h265::parser::NaluHeader;
use crate::codec::h265::parser::NaluType;
use crate::codec::h265::parser::Parser;
use crate::codec::h265::parser::Pps;
use crate::codec::h265::parser::Profile;
use crate::codec::h265::parser::SliceHeader;
use crate::codec::h265::parser::SliceType;
use crate::codec::h265::parser::Sps;
use crate::codec::h265::parser::Vps;
use crate::codec::h265::synthesizer::Synthesizer;
use crate::encoder::h265::BlockSizes;
use crate::encoder::h265::EncoderConfig;
use crate::encoder::stateless::h265::predictor::build_parameter_sets;
use crate::encoder::stateless::h265::predictor::low_delay_rps;
use crate::encoder::stateless::h265::predictor::LowDelayH265;
#[cfg(feature = "vaapi")]
use crate::encoder::stateless::h265::vaapi::coding_type_for_slice;
#[cfg(feature = "vaapi")]
use crate::backend::vaapi::encoder::decide_packed_headers;
use crate::encoder::stateless::h265::DpbEntry;
use crate::encoder::stateless::h265::DpbEntryMeta;
use crate::encoder::stateless::predictor::LowDelayDelegate;
use crate::encoder::stateless::FrameMetadata;
use crate::encoder::EncoderColorInfo;
use crate::encoder::PredictionStructure;
use crate::encoder::RateControl;
use crate::encoder::Tunings;
use crate::Fourcc;
use crate::FrameLayout;
use crate::Resolution;

fn config(width: u32, height: u32, limit: u16) -> EncoderConfig {
    EncoderConfig {
        resolution: Resolution { width, height },
        profile: Profile::Main,
        level: Level::L4,
        pred_structure: PredictionStructure::LowDelay { limit },
        initial_tunings: Tunings::default(),
        color: None,
        block_sizes: BlockSizes::CONSERVATIVE,
    }
}

/// A `config` with backend-declared block sizes, for the capability-derived
/// geometry round-trips.
fn config_blocks(width: u32, height: u32, limit: u16, block_sizes: BlockSizes) -> EncoderConfig {
    EncoderConfig { block_sizes, ..config(width, height, limit) }
}

/// A `config` with an explicit profile and optional CICP colour, for the
/// Main10 / Main 4:2:2 10 / VUI round-trip tests.
fn config_profile(
    width: u32,
    height: u32,
    limit: u16,
    profile: Profile,
    color: Option<EncoderColorInfo>,
) -> EncoderConfig {
    EncoderConfig { profile, color, ..config(width, height, limit) }
}

fn frame_meta(timestamp: u64, force_keyframe: bool) -> FrameMetadata {
    FrameMetadata {
        timestamp,
        layout: FrameLayout {
            format: (Fourcc::from(b"NV12"), 0),
            size: Resolution { width: 1920, height: 1080 },
            planes: vec![],
        },
        force_keyframe,
    }
}

/// A stand-in reconstructed reference at `poc` for driving `request_interframe`
/// in the host tests (the predictor only reads its `meta.poc`).
fn recon_ref(poc: i32) -> Rc<DpbEntry<()>> {
    Rc::new(DpbEntry { recon_pic: (), meta: DpbEntryMeta { poc, nalu_type: NaluType::TrailR } })
}

fn synth_vps(vps: &Vps) -> Vec<u8> {
    let mut buf = Vec::new();
    Synthesizer::<'_, Vps, _>::synthesize(vps, &mut buf, true).unwrap();
    buf
}

fn synth_sps(sps: &Sps) -> Vec<u8> {
    let mut buf = Vec::new();
    Synthesizer::<'_, Sps, _>::synthesize(sps, &mut buf, true).unwrap();
    buf
}

fn synth_pps(pps: &Pps) -> Vec<u8> {
    let mut buf = Vec::new();
    Synthesizer::<'_, Pps, _>::synthesize(pps, &mut buf, true).unwrap();
    buf
}

fn next_nalu(buf: &[u8], expect: NaluType) -> Nalu<'_, NaluHeader> {
    let mut cursor = Cursor::new(buf);
    let nalu = Nalu::<NaluHeader>::next(&mut cursor).unwrap();
    assert_eq!(nalu.header.type_, expect);
    assert_eq!(nalu.header.nuh_layer_id, 0);
    assert_eq!(nalu.header.nuh_temporal_id_plus1, 1);
    nalu
}

// ─────────────────────────────────────────────────────────────────────
// Packed-header decision: either all three header types are packed or none are.
// ─────────────────────────────────────────────────────────────────────

#[cfg(feature = "vaapi")]
#[test]
fn packed_headers_ihd_all_three() {
    let all = libva::VA_ENC_PACKED_HEADER_SEQUENCE
        | libva::VA_ENC_PACKED_HEADER_PICTURE
        | libva::VA_ENC_PACKED_HEADER_SLICE;
    // Advertising all three, possibly with extra bits, enables all three.
    assert_eq!(decide_packed_headers(all), all);
    assert_eq!(decide_packed_headers(all | libva::VA_ENC_PACKED_HEADER_MISC), all);
}

#[cfg(feature = "vaapi")]
#[test]
fn packed_headers_mesa_none() {
    // An unsupported attribute means the driver self-generates the headers.
    assert_eq!(decide_packed_headers(libva::VA_ATTRIB_NOT_SUPPORTED), libva::VA_ENC_PACKED_HEADER_NONE);
    // A bare NONE value likewise.
    assert_eq!(decide_packed_headers(libva::VA_ENC_PACKED_HEADER_NONE), libva::VA_ENC_PACKED_HEADER_NONE);
}

#[cfg(feature = "vaapi")]
#[test]
fn packed_headers_partial_is_none() {
    // The all-three-or-none rule: SEQUENCE|PICTURE without SLICE → pack nothing.
    let partial = libva::VA_ENC_PACKED_HEADER_SEQUENCE | libva::VA_ENC_PACKED_HEADER_PICTURE;
    assert_eq!(decide_packed_headers(partial), libva::VA_ENC_PACKED_HEADER_NONE);
    assert_eq!(decide_packed_headers(libva::VA_ENC_PACKED_HEADER_SLICE), libva::VA_ENC_PACKED_HEADER_NONE);
}

// ─────────────────────────────────────────────────────────────────────
// Predictor VPS / SPS / PPS field selection → synthesizer round-trip.
// ─────────────────────────────────────────────────────────────────────

#[test]
fn predictor_vps_round_trips() {
    let (vps, _sps, _pps) = build_parameter_sets(&config(1920, 1080, 60), &Tunings::default(), 60);

    let buf1 = synth_vps(&vps);
    let nalu = next_nalu(&buf1, NaluType::VpsNut);
    let mut parser = Parser::default();
    let parsed = (*parser.parse_vps(&nalu).unwrap()).clone();

    assert_eq!(parsed.video_parameter_set_id, 0);
    assert_eq!(parsed.max_sub_layers_minus1, 0);
    assert_eq!(parsed.profile_tier_level.general_profile_idc, 1);
    assert_eq!(parsed.profile_tier_level.general_level_idc, Level::L4);
    assert_eq!(parsed.max_dec_pic_buffering_minus1[0], 1);
    assert!(!parsed.timing_info_present_flag);

    assert_eq!(buf1, synth_vps(&parsed), "VPS byte-idempotence");
}

#[test]
fn predictor_sps_round_trips_main_420_8bit() {
    let (_vps, sps, _pps) = build_parameter_sets(&config(1920, 1080, 60), &Tunings::default(), 60);

    let buf1 = synth_sps(&sps);
    let nalu = next_nalu(&buf1, NaluType::SpsNut);
    let mut parser = Parser::default();
    let parsed = (*parser.parse_sps(&nalu).unwrap()).clone();

    assert_eq!(parsed.profile_tier_level.general_profile_idc, 1, "Main");
    assert_eq!(parsed.profile_tier_level.general_level_idc, Level::L4);
    assert_eq!(parsed.chroma_format_idc, 1, "4:2:0");
    assert_eq!(parsed.bit_depth_luma_minus8, 0, "8-bit");
    assert_eq!(parsed.bit_depth_chroma_minus8, 0);
    assert_eq!(parsed.pic_width_in_luma_samples, 1920);
    assert_eq!(parsed.pic_height_in_luma_samples, 1080);
    // 1920x1080 are both multiples of MinCbSizeY (8) → no conformance window.
    assert!(!parsed.conformance_window_flag);
    assert_eq!(parsed.num_short_term_ref_pic_sets, 0, "RPS lives in the slice header");
    assert!(!parsed.sample_adaptive_offset_enabled_flag, "SAO off");
    assert!(!parsed.temporal_mvp_enabled_flag, "temporal MVP off");
    assert!(parsed.amp_enabled_flag, "AMP on");
    assert_eq!(parsed.max_dec_pic_buffering_minus1[0], 1);
    assert_eq!(parsed.max_num_reorder_pics[0], 0, "LowDelay — no reordering");
    // MinCbSizeY 8, CtbSizeY 32.
    assert_eq!(parsed.log2_min_luma_coding_block_size_minus3, 0);
    assert_eq!(parsed.log2_diff_max_min_luma_coding_block_size, 2);

    assert_eq!(buf1, synth_sps(&parsed), "SPS byte-idempotence");
}

#[test]
fn predictor_sps_conformance_window_for_non_8_multiple() {
    // 1922x1080: width is even but not a multiple of MinCbSizeY (8). The coded
    // width pads up to 1928; the conformance window crops the 6 luma columns
    // (3 chroma samples at SubWidthC = 2) back to the displayed 1922.
    let (_vps, sps, _pps) = build_parameter_sets(&config(1922, 1080, 60), &Tunings::default(), 60);

    let buf1 = synth_sps(&sps);
    let nalu = next_nalu(&buf1, NaluType::SpsNut);
    let mut parser = Parser::default();
    let parsed = (*parser.parse_sps(&nalu).unwrap()).clone();

    assert_eq!(parsed.pic_width_in_luma_samples, 1928, "padded up to MinCbSizeY");
    assert_eq!(parsed.pic_height_in_luma_samples, 1080);
    assert!(parsed.conformance_window_flag);
    assert_eq!(parsed.conf_win_right_offset, 3, "(1928 - 1922) / SubWidthC");
    assert_eq!(parsed.conf_win_bottom_offset, 0);

    assert_eq!(buf1, synth_sps(&parsed), "conformance-window SPS byte-idempotence");
}

#[test]
fn block_sizes_from_caps_picks_16x16_min_cu_from_ctb_32_up() {
    // (advertised CTB, min TB, max TB) -> (CtbSizeY, MinCbSizeY, min TB, max TB).
    // 16x16 min CU from CTB 32 up; a 16-sample CTB keeps the 8x8 min CU because
    // MinCbLog2SizeY may not exceed CtbLog2SizeY.
    for (caps, want) in [
        ((32, 4, 32), (32, 16, 4, 32)),
        ((64, 4, 32), (64, 16, 4, 32)),
        ((16, 4, 16), (16, 8, 4, 16)),
        // A CTB smaller than the largest transform clamps the transform down:
        // MaxTbLog2SizeY <= Min(CtbLog2SizeY, 5).
        ((16, 4, 32), (16, 8, 4, 16)),
        // Only large transforms advertised: the min transform follows the max.
        ((32, 16, 32), (32, 16, 8, 32)),
    ] {
        let (ctb, min_tb, max_tb) = caps;
        let bs = BlockSizes::from_caps(ctb, min_tb, max_tb);
        assert_eq!(
            (bs.ctb_size(), bs.min_cb_size(), bs.min_tb_size(), bs.max_tb_size()),
            want,
            "from_caps{caps:?}"
        );
        // Every geometry the constructor produces satisfies 7.4.3.2.1.
        assert!(bs.min_tb_size() < bs.min_cb_size(), "MinTbLog2SizeY < MinCbLog2SizeY");
        assert!(bs.min_cb_size() <= bs.ctb_size(), "MinCbLog2SizeY <= CtbLog2SizeY");
        assert!(bs.max_tb_log2() <= bs.ctb_log2().min(5), "MaxTbLog2SizeY <= Min(CtbLog2SizeY, 5)");
        assert!(bs.max_tb_size() >= bs.min_tb_size());
        // ...and its whole transform hierarchy, which the predictor states, takes a
        // CTB-sized coding unit's transform tree down to the smallest transform.
        assert_eq!(
            bs.ctb_size() >> bs.max_transform_hierarchy_depth(),
            bs.min_tb_size(),
            "{caps:?}: the full hierarchy reaches the min TB from the CTB"
        );
    }
}

#[test]
fn block_sizes_from_caps_rounds_unadvertised_sizes_down() {
    // A driver that advertises nothing lands on the smallest legal geometry
    // rather than an SPS no decoder accepts; non-power-of-two and oversized
    // values round down into the legal set.
    assert_eq!(BlockSizes::from_caps(0, 0, 0), BlockSizes::from_caps(16, 4, 4));
    let bs = BlockSizes::from_caps(0, 0, 0);
    assert_eq!(
        (bs.ctb_size(), bs.min_cb_size(), bs.min_tb_size(), bs.max_tb_size()),
        (16, 8, 4, 4)
    );
    let bs = BlockSizes::from_caps(48, 5, 128);
    assert_eq!(
        (bs.ctb_size(), bs.min_cb_size(), bs.min_tb_size(), bs.max_tb_size()),
        (32, 16, 4, 32)
    );
    // The documented conservative geometry is what a 32-CTB / 4..=32-TB device
    // would get, except for the 8x8 min CU it keeps.
    let c = BlockSizes::CONSERVATIVE;
    assert_eq!((c.ctb_size(), c.min_cb_size(), c.min_tb_size(), c.max_tb_size()), (32, 8, 4, 32));
    assert_eq!(BlockSizes::default(), BlockSizes::CONSERVATIVE);
}

#[test]
fn predictor_sps_codes_the_backend_block_sizes() {
    // A backend that advertises CTB 32 with 4..=32 transforms: MinCbSizeY 16, so
    // 1080 (not a multiple of 16) pads to 1088 and the conformance window crops
    // the 8 luma rows (4 chroma samples at SubHeightC = 2) back.
    let cfg = config_blocks(1920, 1080, 60, BlockSizes::from_caps(32, 4, 32));
    let (_vps, sps, _pps) = build_parameter_sets(&cfg, &Tunings::default(), 60);

    let buf1 = synth_sps(&sps);
    let nalu = next_nalu(&buf1, NaluType::SpsNut);
    let mut parser = Parser::default();
    let parsed = (*parser.parse_sps(&nalu).unwrap()).clone();

    assert_eq!(parsed.log2_min_luma_coding_block_size_minus3, 1, "MinCbSizeY 16");
    assert_eq!(parsed.log2_diff_max_min_luma_coding_block_size, 1, "CtbSizeY 32");
    assert_eq!(parsed.min_cb_log2_size_y, 4);
    assert_eq!(parsed.ctb_size_y, 32);
    assert_eq!(parsed.log2_min_luma_transform_block_size_minus2, 0, "min TB 4");
    assert_eq!(parsed.log2_diff_max_min_luma_transform_block_size, 3, "max TB 32");
    assert_eq!(parsed.max_tb_log2_size_y, 5);
    // The whole hierarchy the geometry admits: CtbLog2SizeY 5 - MinTbLog2SizeY 2.
    assert_eq!(parsed.max_transform_hierarchy_depth_inter, 3, "the full inter transform hierarchy");
    assert_eq!(parsed.max_transform_hierarchy_depth_intra, 3, "the full intra transform hierarchy");

    assert_eq!(parsed.pic_width_in_luma_samples, 1920);
    assert_eq!(parsed.pic_height_in_luma_samples, 1088, "padded up to MinCbSizeY 16");
    assert!(parsed.conformance_window_flag);
    assert_eq!(parsed.conf_win_right_offset, 0);
    assert_eq!(parsed.conf_win_bottom_offset, 4, "(1088 - 1080) / SubHeightC(2)");
    assert_eq!(parsed.pic_width_in_ctbs_y, 60);
    assert_eq!(parsed.pic_height_in_ctbs_y, 34, "1088 / 32");

    assert_eq!(buf1, synth_sps(&parsed), "capability-derived SPS byte-idempotence");
}

#[test]
fn predictor_sps_ctb_64_round_trips() {
    let cfg = config_blocks(1920, 1080, 60, BlockSizes::from_caps(64, 4, 32));
    let (_vps, sps, _pps) = build_parameter_sets(&cfg, &Tunings::default(), 60);

    let buf1 = synth_sps(&sps);
    let nalu = next_nalu(&buf1, NaluType::SpsNut);
    let mut parser = Parser::default();
    let parsed = (*parser.parse_sps(&nalu).unwrap()).clone();

    assert_eq!(parsed.log2_min_luma_coding_block_size_minus3, 1, "MinCbSizeY 16");
    assert_eq!(parsed.log2_diff_max_min_luma_coding_block_size, 2, "CtbSizeY 64");
    assert_eq!(parsed.ctb_size_y, 64);
    // CtbLog2SizeY 6 - MinTbLog2SizeY 2.
    assert_eq!(parsed.max_transform_hierarchy_depth_inter, 4, "the full inter transform hierarchy");
    assert_eq!(parsed.max_transform_hierarchy_depth_intra, 4, "the full intra transform hierarchy");
    // The coded dimensions still pad to MinCbSizeY (16), not to the CTB.
    assert_eq!(parsed.pic_height_in_luma_samples, 1088);
    assert_eq!(parsed.pic_width_in_ctbs_y, 30, "1920 / 64");
    assert_eq!(parsed.pic_height_in_ctbs_y, 17, "1088 / 64, rounded up");

    assert_eq!(buf1, synth_sps(&parsed), "CTB-64 SPS byte-idempotence");
}

#[test]
fn predictor_sps_ctb_16_keeps_the_8x8_min_cu() {
    // A 16-sample CTB cannot carry a 16-sample min CU, so the geometry stays at
    // 8x8 — and 1080p then pads to the 8-sample grid it always did.
    let cfg = config_blocks(1920, 1080, 60, BlockSizes::from_caps(16, 4, 32));
    let (_vps, sps, _pps) = build_parameter_sets(&cfg, &Tunings::default(), 60);

    let buf1 = synth_sps(&sps);
    let nalu = next_nalu(&buf1, NaluType::SpsNut);
    let mut parser = Parser::default();
    let parsed = (*parser.parse_sps(&nalu).unwrap()).clone();

    assert_eq!(parsed.log2_min_luma_coding_block_size_minus3, 0, "MinCbSizeY 8");
    assert_eq!(parsed.log2_diff_max_min_luma_coding_block_size, 1, "CtbSizeY 16");
    assert_eq!(parsed.log2_diff_max_min_luma_transform_block_size, 2, "max TB clamped to the CTB");
    assert_eq!(parsed.max_tb_log2_size_y, 4);
    // CtbLog2SizeY 4 - MinTbLog2SizeY 2.
    assert_eq!(parsed.max_transform_hierarchy_depth_inter, 2, "the full inter transform hierarchy");
    assert_eq!(parsed.max_transform_hierarchy_depth_intra, 2, "the full intra transform hierarchy");
    assert_eq!(parsed.pic_height_in_luma_samples, 1080);
    assert!(!parsed.conformance_window_flag);

    assert_eq!(buf1, synth_sps(&parsed), "CTB-16 SPS byte-idempotence");
}

#[test]
fn predictor_pps_round_trips() {
    // ConstantQuality QP 27 → pic_init_qp 27 → init_qp_minus26 == 1.
    let tunings = Tunings { rate_control: RateControl::ConstantQuality(27), ..Default::default() };
    let (_vps, sps, pps) = build_parameter_sets(&config(1920, 1080, 60), &tunings, 60);

    // Register the SPS first (the parser resolves the PPS's SPS reference).
    let sps_buf = synth_sps(&sps);
    let pps_buf = synth_pps(&pps);
    let mut parser = Parser::default();
    parser.parse_sps(&next_nalu(&sps_buf, NaluType::SpsNut)).unwrap();
    let parsed = (*parser.parse_pps(&next_nalu(&pps_buf, NaluType::PpsNut)).unwrap()).clone();

    assert_eq!(parsed.pic_parameter_set_id, 0);
    assert_eq!(parsed.seq_parameter_set_id, 0);
    assert!(parsed.cu_qp_delta_enabled_flag, "CU-QP-delta on for CBR RC");
    assert_eq!(parsed.init_qp_minus26, 1, "pic_init_qp 27 - 26");
    assert!(!parsed.weighted_pred_flag);
    assert!(!parsed.tiles_enabled_flag);
    assert!(!parsed.transform_skip_enabled_flag);

    assert_eq!(pps_buf, synth_pps(&parsed), "PPS byte-idempotence");
}

// ─────────────────────────────────────────────────────────────────────
// Main10 (10-bit 4:2:0) and Main 4:2:2 10 SPS field selection and
// VUI CICP colour — all round-tripped through the synthesizer/parser.
// ─────────────────────────────────────────────────────────────────────

#[test]
fn predictor_sps_main10_420_10bit() {
    let cfg = config_profile(1920, 1080, 60, Profile::Main10, None);
    let (_vps, sps, _pps) = build_parameter_sets(&cfg, &Tunings::default(), 60);

    let buf1 = synth_sps(&sps);
    let nalu = next_nalu(&buf1, NaluType::SpsNut);
    let mut parser = Parser::default();
    let parsed = (*parser.parse_sps(&nalu).unwrap()).clone();

    assert_eq!(parsed.profile_tier_level.general_profile_idc, 2, "Main10");
    assert!(parsed.profile_tier_level.general_profile_compatibility_flag[2]);
    assert_eq!(parsed.chroma_format_idc, 1, "4:2:0");
    assert_eq!(parsed.bit_depth_luma_minus8, 2, "10-bit luma");
    assert_eq!(parsed.bit_depth_chroma_minus8, 2, "10-bit chroma");
    assert_eq!(parsed.chroma_array_type, 1);
    assert!(!parsed.vui_parameters_present_flag, "no colour requested");

    assert_eq!(buf1, synth_sps(&parsed), "Main10 SPS byte-idempotence");
}

#[test]
fn predictor_sps_main422_10_422_10bit() {
    // Main 4:2:2 10 is signalled as RExt (general_profile_idc == 4) with the
    // Constraint flags for chroma_format_idc == 2 at 10-bit depth.
    let cfg = config_profile(1920, 1080, 60, Profile::RangeExtensions, None);
    let (_vps, sps, _pps) = build_parameter_sets(&cfg, &Tunings::default(), 60);

    let buf1 = synth_sps(&sps);
    let nalu = next_nalu(&buf1, NaluType::SpsNut);
    let mut parser = Parser::default();
    let parsed = (*parser.parse_sps(&nalu).unwrap()).clone();

    let ptl = &parsed.profile_tier_level;
    assert_eq!(ptl.general_profile_idc, 4, "RExt");
    assert!(ptl.general_max_12bit_constraint_flag);
    assert!(ptl.general_max_10bit_constraint_flag);
    assert!(!ptl.general_max_8bit_constraint_flag);
    assert!(ptl.general_max_422chroma_constraint_flag);
    assert!(!ptl.general_max_420chroma_constraint_flag);
    assert!(ptl.general_lower_bit_rate_constraint_flag);
    assert_eq!(parsed.chroma_format_idc, 2, "4:2:2");
    assert_eq!(parsed.chroma_array_type, 2);
    assert_eq!(parsed.bit_depth_luma_minus8, 2, "10-bit luma");
    assert_eq!(parsed.bit_depth_chroma_minus8, 2, "10-bit chroma");

    assert_eq!(buf1, synth_sps(&parsed), "Main422_10 SPS byte-idempotence");
}

#[test]
fn predictor_sps_main422_10_conformance_window_uses_422_subsampling() {
    // 1920x1082: height not a multiple of MinCbSizeY (8) → pads to 1088. In
    // 4:2:2 SubHeightC is 1, so the bottom conformance offset is the full
    // (1088 - 1082) = 6 luma rows (not /2 as it would be in 4:2:0).
    let cfg = config_profile(1920, 1082, 60, Profile::RangeExtensions, None);
    let (_vps, sps, _pps) = build_parameter_sets(&cfg, &Tunings::default(), 60);

    let buf1 = synth_sps(&sps);
    let nalu = next_nalu(&buf1, NaluType::SpsNut);
    let mut parser = Parser::default();
    let parsed = (*parser.parse_sps(&nalu).unwrap()).clone();

    assert_eq!(parsed.pic_height_in_luma_samples, 1088);
    assert!(parsed.conformance_window_flag);
    assert_eq!(parsed.conf_win_bottom_offset, 6, "(1088 - 1082) / SubHeightC(1)");

    assert_eq!(buf1, synth_sps(&parsed), "422 conformance-window SPS byte-idempotence");
}

#[test]
fn predictor_sps_vui_cicp_colour_survives() {
    // BT.2020 non-constant-luminance, PQ transfer, limited range — the typical
    // HDR10 CICP (9 / 16 / 9), signalled in the Main10 VUI.
    let color = EncoderColorInfo { primaries: 9, transfer: 16, matrix: 9, full_range: false };
    let cfg = config_profile(1920, 1080, 60, Profile::Main10, Some(color));
    let (_vps, sps, _pps) = build_parameter_sets(&cfg, &Tunings::default(), 60);

    let buf1 = synth_sps(&sps);
    let nalu = next_nalu(&buf1, NaluType::SpsNut);
    let mut parser = Parser::default();
    let parsed = (*parser.parse_sps(&nalu).unwrap()).clone();

    assert!(parsed.vui_parameters_present_flag);
    let vui = &parsed.vui_parameters;
    assert!(vui.video_signal_type_present_flag);
    assert!(!vui.video_full_range_flag, "limited range");
    assert!(vui.colour_description_present_flag);
    assert_eq!(vui.colour_primaries, 9, "BT.2020");
    assert_eq!(vui.transfer_characteristics, 16, "SMPTE ST 2084 (PQ)");
    assert_eq!(vui.matrix_coeffs, 9, "BT.2020 NCL");

    assert_eq!(buf1, synth_sps(&parsed), "VUI SPS byte-idempotence");
}

#[test]
fn predictor_sps_full_range_flag_survives() {
    let color = EncoderColorInfo { primaries: 1, transfer: 1, matrix: 1, full_range: true };
    let cfg = config_profile(1280, 720, 60, Profile::Main, Some(color));
    let (_vps, sps, _pps) = build_parameter_sets(&cfg, &Tunings::default(), 60);

    let buf1 = synth_sps(&sps);
    let nalu = next_nalu(&buf1, NaluType::SpsNut);
    let mut parser = Parser::default();
    let parsed = (*parser.parse_sps(&nalu).unwrap()).clone();

    let vui = &parsed.vui_parameters;
    assert!(vui.video_full_range_flag, "full range");
    assert_eq!(vui.colour_primaries, 1, "BT.709");
    assert_eq!(parsed.bit_depth_luma_minus8, 0, "Main is still 8-bit with colour");

    assert_eq!(buf1, synth_sps(&parsed), "full-range SPS byte-idempotence");
}

// ─────────────────────────────────────────────────────────────────────
// P slice header with the trivial LowDelay in-header RPS.
// ─────────────────────────────────────────────────────────────────────

#[test]
fn predictor_p_slice_header_round_trips_trivial_rps() {
    let (_vps, sps, pps) = build_parameter_sets(&config(1920, 1080, 60), &Tunings::default(), 60);

    // Register SPS + PPS so the parser can decode the (SPS/PPS-gated) slice header.
    let sps_buf = synth_sps(&sps);
    let pps_buf = synth_pps(&pps);
    let mut parser = Parser::default();
    parser.parse_sps(&next_nalu(&sps_buf, NaluType::SpsNut)).unwrap();
    parser.parse_pps(&next_nalu(&pps_buf, NaluType::PpsNut)).unwrap();
    let sps_rc: Rc<Sps> = parser.get_sps(0).unwrap().clone();
    let pps_rc: Rc<Pps> = parser.get_pps(0).unwrap().clone();

    // A P frame at POC 5 referencing POC 4: trivial RPS delta_poc_s0 == -1.
    let hdr = SliceHeader {
        first_slice_segment_in_pic_flag: true,
        pic_parameter_set_id: 0,
        type_: SliceType::P,
        pic_output_flag: true,
        pic_order_cnt_lsb: 5,
        short_term_ref_pic_set_sps_flag: false,
        short_term_ref_pic_set: low_delay_rps(5, 4),
        num_ref_idx_active_override_flag: false,
        five_minus_max_num_merge_cand: 0,
        loop_filter_across_slices_enabled_flag: true,
        qp_delta: 0,
        ..Default::default()
    };

    let mut buf1 = Vec::new();
    Synthesizer::<'_, SliceHeader, _>::synthesize(NaluType::TrailR, &hdr, &sps_rc, &pps_rc, &mut buf1, true).unwrap();

    let mut cursor = Cursor::new(&buf1[..]);
    let nalu = Nalu::<NaluHeader>::next(&mut cursor).unwrap();
    assert_eq!(nalu.header.type_, NaluType::TrailR);
    let parsed = parser.parse_slice_header(nalu).unwrap().header;

    assert_eq!(parsed.type_, SliceType::P);
    assert_eq!(parsed.pic_order_cnt_lsb, 5);
    assert!(!parsed.short_term_ref_pic_set_sps_flag);
    assert_eq!(parsed.short_term_ref_pic_set.num_negative_pics, 1);
    assert_eq!(parsed.short_term_ref_pic_set.num_positive_pics, 0);
    assert_eq!(parsed.short_term_ref_pic_set.delta_poc_s0[0], -1);
    assert!(parsed.short_term_ref_pic_set.used_by_curr_pic_s0[0]);
    // NumPicTotalCurr == 1 (one used reference).
    assert_eq!(parsed.num_pic_total_curr, 1);

    let mut buf2 = Vec::new();
    Synthesizer::<'_, SliceHeader, _>::synthesize(NaluType::TrailR, &parsed, &sps_rc, &pps_rc, &mut buf2, true).unwrap();
    assert_eq!(buf1, buf2, "P slice byte-idempotence");
}

// ─────────────────────────────────────────────────────────────────────
// Forced mid-GOP keyframe (Finding 1): a true IDR with the POC reset, and
// mutually consistent NAL type / slice type / coding_type / is_idr / ref list.
// ─────────────────────────────────────────────────────────────────────

#[cfg(feature = "vaapi")]
#[test]
fn forced_mid_gop_keyframe_is_a_consistent_true_idr() {
    const LIMIT: u16 = 30;
    let mut pred: LowDelayH265<(), ()> = LowDelayH265::new(config(1920, 1080, LIMIT), LIMIT);

    // The generic `LowDelay::next_request` calls `request_keyframe(_, _, counter
    // == 0)` and, after each request, advances `counter = (counter + 1) % limit`.
    // We drive the delegate directly and mirror that counter bookkeeping.

    // Frame 0 — the natural GOP IDR (counter 0 → idr = true).
    let idr = pred.request_keyframe((), frame_meta(0, false), true).unwrap();
    assert!(idr.is_idr);
    assert_eq!(idr.nalu_type, NaluType::IdrWRadl);
    assert_eq!(idr.header.type_, SliceType::I);
    assert_eq!(idr.dpb_meta.poc, 0);
    assert!(idr.ref_list_0.is_empty(), "IDR has no references");
    assert_eq!(coding_type_for_slice(idr.header.type_), 1, "I slice → CODING_TYPE_I");
    pred.counter = 1;

    // Frames 1..5 — ordinary P frames; POC counts up 1, 2, 3, 4.
    for c in 1..5u32 {
        pred.references.clear();
        pred.references.push_back(recon_ref((c - 1) as i32));
        let p = pred.request_interframe((), frame_meta(c as u64, false)).unwrap();
        assert!(!p.is_idr);
        assert_eq!(p.nalu_type, NaluType::TrailR);
        assert_eq!(p.header.type_, SliceType::P);
        assert_eq!(p.dpb_meta.poc, c as i32, "POC counts up within the CVS");
        assert_eq!(p.header.short_term_ref_pic_set.delta_poc_s0[0], -1);
        assert_eq!(coding_type_for_slice(p.header.type_), 2, "P slice → CODING_TYPE_P");
        pred.counter = (c + 1) as usize;
    }

    // Frame 5 — a `force_keyframe` mid-GOP. The generic layer requests it with
    // `idr == false` (counter != 0). It MUST still be coded as a true IDR whose
    // POC is reset to 0 (an IDR resets the decoder's POC to 0).
    pred.references.clear();
    let forced = pred.request_keyframe((), frame_meta(5, true), false).unwrap();
    assert!(forced.is_idr, "a forced mid-GOP keyframe is a true IDR, not a P");
    assert_eq!(forced.nalu_type, NaluType::IdrWRadl, "IDR NAL 19 → seek point + stss");
    assert_eq!(forced.header.type_, SliceType::I, "intra slice");
    assert_eq!(forced.dpb_meta.poc, 0, "POC reset to 0 for the new CVS");
    assert_eq!(forced.header.pic_order_cnt_lsb, 0);
    assert!(forced.ref_list_0.is_empty(), "IDR has an empty ref list");
    // The exact contradiction from Finding 1 (coding_type P for an IDR/I frame)
    // cannot recur: coding_type tracks the slice type.
    assert_eq!(coding_type_for_slice(forced.header.type_), 1, "I slice → CODING_TYPE_I");
    pred.counter = 6;

    // Frame 6 — the P frame after the forced IDR must count from the reset base
    // (POC 1) and reference the IDR (delta_poc == -1 → POC 0), which still
    // resolves in the decoder's DPB.
    pred.references.clear();
    pred.references.push_back(recon_ref(0));
    let after = pred.request_interframe((), frame_meta(6, false)).unwrap();
    assert!(!after.is_idr);
    assert_eq!(after.header.type_, SliceType::P);
    assert_eq!(after.dpb_meta.poc, 1, "POC counts from the reset IDR base, not the raw counter");
    assert_eq!(after.header.pic_order_cnt_lsb, 1);
    assert_eq!(after.header.short_term_ref_pic_set.delta_poc_s0[0], -1);
    assert_eq!(coding_type_for_slice(after.header.type_), 2, "P slice → CODING_TYPE_P");
}
