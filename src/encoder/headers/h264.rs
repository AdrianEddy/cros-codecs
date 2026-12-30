// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! Clean-room H.264 SPS and PPS builder from explicit values (ITU-T H.264 7.3.2.1.1, 7.3.2.2,
//! E.1.1).

use std::io::Cursor;
use std::rc::Rc;

use crate::codec::h264::parser as h264;
use crate::codec::h264::synthesizer::Synthesizer;
use crate::encoder::headers::gcd_u64;
use crate::encoder::headers::level::h264_max_dpb_frames;
use crate::encoder::headers::level::h264_max_fs;
use crate::encoder::headers::map_sar;
use crate::encoder::headers::validate_matrix_for_chroma;
use crate::encoder::headers::ChromaFormat;
use crate::encoder::headers::HeaderError;
use crate::encoder::headers::Vui;

/// Explicit inputs for building H.264 8-bit 4:2:0 parameter sets (SPS + PPS).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct H264HeaderValues {
    /// `true` for High profile (`profile_idc = 100`), `false` for Main (`profile_idc = 77`).
    pub high: bool,
    pub level: h264::Level,
    /// Coded frame dimensions `(width, height)` in pixels, each a positive multiple of 16.
    pub coded: (u32, u32),
    /// Right and bottom crop `(crop_right_px, crop_bottom_px)`, each an even number strictly
    /// smaller than the corresponding coded dimension.
    pub crop: (u32, u32),
    /// Maximum reference frames (1..=16). Sets `max_num_ref_frames`,
    /// `num_ref_idx_l0_default_active_minus1`, and `max_dec_frame_buffering`.
    pub refs: u8,
    /// Bit width of `frame_num` (4..=16; `log2_max_frame_num_minus4 = frame_num_bits - 4`).
    pub frame_num_bits: u8,
    /// `transform_8x8_mode_flag` (High profile only).
    pub transform_8x8: bool,
    /// VUI parameters; `Some(vui)` sets `vui_parameters_present_flag = 1`, `None` omits VUI.
    pub vui: Option<Vui>,
}

/// Built H.264 SPS, PPS, and their Annex B byte representation (4-byte start codes).
#[derive(Clone, Debug)]
pub struct H264Sets {
    pub sps: Rc<h264::Sps>,
    pub pps: Rc<h264::Pps>,
    pub annexb: Vec<u8>,
}

/// Builds H.264 SPS (POC type 2) and PPS from explicit values, synthesizes them with 4-byte
/// Annex B start codes and emulation prevention, and reads them back with [`h264::Parser`] to
/// verify exact field-for-field agreement.
pub fn h264_parameter_sets(v: &H264HeaderValues) -> Result<H264Sets, HeaderError> {
    if v.level == h264::Level::L1B {
        return Err(HeaderError::InvalidValue {
            field: "level",
            reason: "level 1b is not supported",
        });
    }
    let (cw, ch) = v.coded;
    if cw == 0 || ch == 0 || cw % 16 != 0 || ch % 16 != 0 {
        return Err(HeaderError::InvalidValue {
            field: "coded",
            reason: "coded dimensions must be positive multiples of 16",
        });
    }
    let mb_w = cw / 16;
    let mb_h = ch / 16;
    let mb_w_minus1 = u16::try_from(mb_w - 1).map_err(|_| HeaderError::InvalidValue {
        field: "coded",
        reason: "width in macroblocks exceeds u16",
    })?;
    let mb_h_minus1 = u16::try_from(mb_h - 1).map_err(|_| HeaderError::InvalidValue {
        field: "coded",
        reason: "height in macroblocks exceeds u16",
    })?;

    let (crop_r, crop_b) = v.crop;
    if crop_r % 2 != 0 || crop_b % 2 != 0 || crop_r >= cw || crop_b >= ch {
        return Err(HeaderError::InvalidValue {
            field: "crop",
            reason: "crop must be even and strictly smaller than coded dimensions",
        });
    }
    if !(1..=16).contains(&v.refs) {
        return Err(HeaderError::InvalidValue {
            field: "refs",
            reason: "refs must be in 1..=16",
        });
    }

    // ITU-T H.264 Annex A.3.1/A.3.2: declared level must hold the frame size and DPB capacity.
    let max_fs = u128::from(h264_max_fs(v.level).ok_or(HeaderError::InvalidValue {
        field: "level",
        reason: "unsupported H.264 level",
    })?);
    let w_mb_128 = u128::from(mb_w);
    let h_mb_128 = u128::from(mb_h);
    if w_mb_128 * h_mb_128 > max_fs
        || w_mb_128 * w_mb_128 > 8 * max_fs
        || h_mb_128 * h_mb_128 > 8 * max_fs
    {
        return Err(HeaderError::InvalidValue {
            field: "level",
            reason: "coded dimensions exceed MaxFS for the declared H.264 level",
        });
    }
    let max_dpb_frames = h264_max_dpb_frames(v.level, mb_w, mb_h).ok_or(
        HeaderError::InvalidValue {
            field: "level",
            reason: "unsupported H.264 level",
        },
    )?;
    if u32::from(v.refs) > max_dpb_frames {
        return Err(HeaderError::InvalidValue {
            field: "refs",
            reason: "refs exceeds MaxDpbFrames for the declared H.264 level and picture size",
        });
    }
    if !(4..=16).contains(&v.frame_num_bits) {
        return Err(HeaderError::InvalidValue {
            field: "frame_num_bits",
            reason: "frame_num_bits must be in 4..=16",
        });
    }
    if !v.high && v.transform_8x8 {
        return Err(HeaderError::InvalidValue {
            field: "transform_8x8",
            reason: "8x8 transform requires High profile",
        });
    }

    let (vui_present, vui_parameters) = match v.vui {
        None => (false, h264::VuiParams::default()),
        Some(vui) => {
            validate_matrix_for_chroma(vui.color.matrix, ChromaFormat::Yuv420)?;
            if let Some(loc) = vui.chroma_loc {
                if loc > 5 {
                    return Err(HeaderError::InvalidValue {
                        field: "chroma_loc",
                        reason: "chroma sample location must be in 0..=5",
                    });
                }
            }
            let (timing_present, num_units_in_tick, time_scale) = match vui.frame_rate {
                None => (false, 0, 0),
                Some((num, den)) => {
                    if num == 0 || den == 0 {
                        return Err(HeaderError::InvalidValue {
                            field: "frame_rate",
                            reason: "frame_rate numerator and denominator must be non-zero",
                        });
                    }
                    // H.264 E.2.1: a tick is half a frame, so time_scale / num_units_in_tick =
                    // 2 * num / den. Preserve the caller's exact timebase when 2 * num fits u32;
                    // only reduce via GCD when 2 * num overflows u32.
                    if let Some(ts) = num.checked_mul(2) {
                        (true, den, ts)
                    } else {
                        let ts64 = 2u64 * u64::from(num);
                        let den64 = u64::from(den);
                        let g = gcd_u64(ts64, den64);
                        let reduced_ts =
                            u32::try_from(ts64 / g).map_err(|_| HeaderError::InvalidValue {
                                field: "frame_rate",
                                reason: "2 * frame_rate numerator overflows u32 even after reduction",
                            })?;
                        (true, (den64 / g) as u32, reduced_ts)
                    }
                }
            };
            let (ar_present, ar_idc, sar_w, sar_h) = match vui.sar.and_then(map_sar) {
                Some((idc, sw, sh)) => (true, idc, sw, sh),
                None => (false, 0, 0, 0),
            };
            let params = h264::VuiParams {
                aspect_ratio_info_present_flag: ar_present,
                aspect_ratio_idc: ar_idc,
                sar_width: sar_w,
                sar_height: sar_h,
                overscan_info_present_flag: false,
                overscan_appropriate_flag: false,
                video_signal_type_present_flag: true,
                video_format: 5,
                video_full_range_flag: vui.color.full_range,
                colour_description_present_flag: true,
                colour_primaries: vui.color.primaries,
                transfer_characteristics: vui.color.transfer,
                matrix_coefficients: vui.color.matrix,
                chroma_loc_info_present_flag: vui.chroma_loc.is_some(),
                chroma_sample_loc_type_top_field: vui.chroma_loc.unwrap_or(0),
                chroma_sample_loc_type_bottom_field: vui.chroma_loc.unwrap_or(0),
                timing_info_present_flag: timing_present,
                num_units_in_tick,
                time_scale,
                fixed_frame_rate_flag: false,
                nal_hrd_parameters_present_flag: false,
                nal_hrd_parameters: Default::default(),
                vcl_hrd_parameters_present_flag: false,
                vcl_hrd_parameters: Default::default(),
                low_delay_hrd_flag: false,
                pic_struct_present_flag: false,
                bitstream_restriction_flag: true,
                motion_vectors_over_pic_boundaries_flag: true,
                max_bytes_per_pic_denom: 0,
                max_bits_per_mb_denom: 0,
                log2_max_mv_length_horizontal: 15,
                log2_max_mv_length_vertical: 15,
                max_num_reorder_frames: 0,
                max_dec_frame_buffering: u32::from(v.refs),
            };
            (true, params)
        }
    };

    // Match the flat 16x16 scaling lists that h264::Parser fills when scaling matrices are absent.
    let sps = Rc::new(h264::Sps {
        seq_parameter_set_id: 0,
        profile_idc: if v.high { 100 } else { 77 },
        constraint_set0_flag: false,
        constraint_set1_flag: false,
        constraint_set2_flag: false,
        constraint_set3_flag: false,
        constraint_set4_flag: false,
        constraint_set5_flag: false,
        level_idc: v.level,
        chroma_format_idc: 1,
        separate_colour_plane_flag: false,
        bit_depth_luma_minus8: 0,
        bit_depth_chroma_minus8: 0,
        qpprime_y_zero_transform_bypass_flag: false,
        seq_scaling_matrix_present_flag: false,
        scaling_lists_4x4: [[16; 16]; 6],
        scaling_lists_8x8: [[16; 64]; 6],
        log2_max_frame_num_minus4: v.frame_num_bits - 4,
        pic_order_cnt_type: 2,
        log2_max_pic_order_cnt_lsb_minus4: 0,
        delta_pic_order_always_zero_flag: false,
        offset_for_non_ref_pic: 0,
        offset_for_top_to_bottom_field: 0,
        num_ref_frames_in_pic_order_cnt_cycle: 0,
        offset_for_ref_frame: [0; 255],
        max_num_ref_frames: v.refs,
        gaps_in_frame_num_value_allowed_flag: false,
        pic_width_in_mbs_minus1: mb_w_minus1,
        pic_height_in_map_units_minus1: mb_h_minus1,
        frame_mbs_only_flag: true,
        mb_adaptive_frame_field_flag: false,
        direct_8x8_inference_flag: true,
        frame_cropping_flag: crop_r > 0 || crop_b > 0,
        frame_crop_left_offset: 0,
        frame_crop_right_offset: crop_r / 2,
        frame_crop_top_offset: 0,
        frame_crop_bottom_offset: crop_b / 2,
        expected_delta_per_pic_order_cnt_cycle: 0,
        vui_parameters_present_flag: vui_present,
        vui_parameters,
    });

    let pps = h264::Pps {
        pic_parameter_set_id: 0,
        seq_parameter_set_id: 0,
        entropy_coding_mode_flag: true,
        bottom_field_pic_order_in_frame_present_flag: false,
        num_slice_groups_minus1: 0,
        num_ref_idx_l0_default_active_minus1: v.refs - 1,
        num_ref_idx_l1_default_active_minus1: 0,
        weighted_pred_flag: false,
        weighted_bipred_idc: 0,
        pic_init_qp_minus26: 0,
        pic_init_qs_minus26: 0,
        chroma_qp_index_offset: 0,
        deblocking_filter_control_present_flag: true,
        constrained_intra_pred_flag: false,
        redundant_pic_cnt_present_flag: false,
        transform_8x8_mode_flag: v.transform_8x8,
        pic_scaling_matrix_present_flag: false,
        scaling_lists_4x4: sps.scaling_lists_4x4,
        scaling_lists_8x8: sps.scaling_lists_8x8,
        second_chroma_qp_index_offset: 0,
        sps: Rc::clone(&sps),
    };

    let mut annexb = Vec::with_capacity(64);
    Synthesizer::<h264::Sps, _>::synthesize(3, &sps, &mut annexb, true)?;
    Synthesizer::<h264::Pps, _>::synthesize(3, &pps, &mut annexb, true)?;

    // Self-check: parse back and confirm every field matches.
    let mut parser = h264::Parser::default();
    let mut cursor = Cursor::new(annexb.as_slice());
    let sps_nalu = h264::Nalu::next(&mut cursor).map_err(HeaderError::ParseBack)?;
    let parsed_sps = parser.parse_sps(&sps_nalu).map_err(HeaderError::ParseBack)?;
    if **parsed_sps != *sps {
        return Err(HeaderError::RoundTripMismatch { what: "H.264 SPS" });
    }
    let pps_nalu = h264::Nalu::next(&mut cursor).map_err(HeaderError::ParseBack)?;
    let parsed_pps = parser.parse_pps(&pps_nalu).map_err(HeaderError::ParseBack)?;
    if *parsed_pps != pps {
        return Err(HeaderError::RoundTripMismatch { what: "H.264 PPS" });
    }
    if h264::Nalu::next(&mut cursor).is_ok() {
        return Err(HeaderError::RoundTripMismatch { what: "H.264 trailing NALU" });
    }

    let sps = Rc::clone(parser.get_sps(0).expect("just parsed SPS id 0"));
    let pps = Rc::clone(parser.get_pps(0).expect("just parsed PPS id 0"));
    Ok(H264Sets { sps, pps, annexb })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoder::EncoderColorInfo;

    fn split_nalus(annexb: &[u8]) -> Vec<Vec<u8>> {
        let mut cursor = Cursor::new(annexb);
        let mut out = Vec::new();
        while let Ok(nalu) = h264::Nalu::next(&mut cursor) {
            out.push(nalu.as_ref().to_vec());
        }
        out
    }

    #[test]
    fn golden_recorded_vectors_poc_type_2() {
        let sets = h264_parameter_sets(&H264HeaderValues {
            high: true,
            level: h264::Level::L5_1,
            coded: (1920, 1088),
            crop: (0, 8),
            refs: 1,
            frame_num_bits: 8,
            transform_8x8: true,
            vui: None,
        })
        .unwrap();

        let nalus = split_nalus(&sets.annexb);
        assert_eq!(nalus.len(), 2);
        assert_eq!(
            nalus[0],
            [0x67, 0x64, 0x00, 0x33, 0xAC, 0x2B, 0x40, 0x3C, 0x01, 0x13, 0xF2, 0xA0]
        );
        assert_eq!(nalus[1], [0x68, 0xEE, 0x3C, 0xB0]);
    }

    #[test]
    fn golden_computed_vui_vectors() {
        // Vector 1: H.264 High SPS, 1920x1080, level 4, VUI: BT.709, limited, left, 30000/1001.
        let s1 = h264_parameter_sets(&H264HeaderValues {
            high: true,
            level: h264::Level::L4,
            coded: (1920, 1088),
            crop: (0, 8),
            refs: 1,
            frame_num_bits: 8,
            transform_8x8: true,
            vui: Some(Vui {
                sar: None,
                color: EncoderColorInfo {
                    primaries: 1,
                    transfer: 1,
                    matrix: 1,
                    full_range: false,
                },
                chroma_loc: Some(0),
                frame_rate: Some((30_000, 1_001)),
            }),
        })
        .unwrap();
        let n1 = split_nalus(&s1.annexb);
        assert_eq!(
            n1[0],
            [
                0x67, 0x64, 0x00, 0x28, 0xAC, 0x2B, 0x40, 0x3C, 0x01, 0x13, 0xF2, 0xCD, 0x40,
                0x40, 0x40, 0x7C, 0x00, 0x00, 0x0F, 0xA4, 0x00, 0x03, 0xA9, 0x80, 0x3C, 0x20,
                0x10, 0xA8,
            ]
        );

        // Vector 2: H.264 High SPS, 1366x768, level 4.2, VUI: square pixels, BT.709, left, 60/1.
        let s2 = h264_parameter_sets(&H264HeaderValues {
            high: true,
            level: h264::Level::L4_2,
            coded: (1376, 768),
            crop: (10, 0),
            refs: 1,
            frame_num_bits: 8,
            transform_8x8: true,
            vui: Some(Vui {
                sar: Some((1, 1)),
                color: EncoderColorInfo {
                    primaries: 1,
                    transfer: 1,
                    matrix: 1,
                    full_range: false,
                },
                chroma_loc: Some(0),
                frame_rate: Some((60, 1)),
            }),
        })
        .unwrap();
        let n2 = split_nalus(&s2.annexb);
        assert_eq!(
            n2[0],
            [
                0x67, 0x64, 0x00, 0x2A, 0xAC, 0x2B, 0x40, 0x2B, 0x03, 0x0F, 0x37, 0x80, 0xB5,
                0x01, 0x01, 0x01, 0xF0, 0x00, 0x00, 0x03, 0x00, 0x10, 0x00, 0x00, 0x07, 0x80,
                0xF0, 0x80, 0x42, 0xA0,
            ]
        );
    }

    #[test]
    fn main_profile_and_validation_errors() {
        let main = h264_parameter_sets(&H264HeaderValues {
            high: false,
            level: h264::Level::L4,
            coded: (1280, 720),
            crop: (0, 0),
            refs: 1,
            frame_num_bits: 8,
            transform_8x8: false,
            vui: Some(Vui {
                sar: Some((16, 9)),
                color: EncoderColorInfo {
                    primaries: 1,
                    transfer: 1,
                    matrix: 1,
                    full_range: true,
                },
                chroma_loc: None,
                frame_rate: None,
            }),
        })
        .unwrap();
        assert_eq!(main.sps.profile_idc, 77);
        assert!(!main.pps.transform_8x8_mode_flag);
        assert!(Rc::ptr_eq(&main.sps, &main.pps.sps));

        let base = H264HeaderValues {
            high: true,
            level: h264::Level::L4,
            coded: (1920, 1088),
            crop: (0, 8),
            refs: 1,
            frame_num_bits: 8,
            transform_8x8: true,
            vui: None,
        };
        assert!(h264_parameter_sets(&H264HeaderValues { level: h264::Level::L1B, ..base.clone() })
            .is_err());
        assert!(h264_parameter_sets(&H264HeaderValues { coded: (1920, 1080), ..base.clone() })
            .is_err());
        assert!(h264_parameter_sets(&H264HeaderValues { crop: (1, 0), ..base.clone() }).is_err());
        assert!(h264_parameter_sets(&H264HeaderValues { refs: 0, ..base.clone() }).is_err());
        assert!(h264_parameter_sets(&H264HeaderValues { refs: 17, ..base.clone() }).is_err());
        // 1920x1088 at L4 allows MaxDpbFrames = 4 -> 5 refs must be rejected; L5 allows 13 -> ok.
        assert!(h264_parameter_sets(&H264HeaderValues { refs: 5, ..base.clone() }).is_err());
        assert!(h264_parameter_sets(&H264HeaderValues {
            level: h264::Level::L5,
            refs: 5,
            ..base.clone()
        })
        .is_ok());
        assert!(h264_parameter_sets(&H264HeaderValues { frame_num_bits: 3, ..base.clone() })
            .is_err());
        assert!(h264_parameter_sets(&H264HeaderValues { frame_num_bits: 17, ..base.clone() })
            .is_err());
        assert!(h264_parameter_sets(&H264HeaderValues { high: false, transform_8x8: true, ..base.clone() })
            .is_err());
        for bad_matrix in [0u8, 16, 17] {
            assert!(h264_parameter_sets(&H264HeaderValues {
                vui: Some(Vui {
                    sar: None,
                    color: EncoderColorInfo {
                        primaries: 2,
                        transfer: 2,
                        matrix: bad_matrix,
                        full_range: false,
                    },
                    chroma_loc: None,
                    frame_rate: None,
                }),
                ..base.clone()
            })
            .is_err());
        }
        assert!(h264_parameter_sets(&H264HeaderValues {
            vui: Some(Vui {
                sar: None,
                color: EncoderColorInfo {
                    primaries: 1,
                    transfer: 1,
                    matrix: 1,
                    full_range: false,
                },
                chroma_loc: Some(6),
                frame_rate: None,
            }),
            ..base.clone()
        })
        .is_err());
        // Reducible frame_rate whose 2 * num overflows u32 reduces cleanly via GCD.
        let reduced = h264_parameter_sets(&H264HeaderValues {
            vui: Some(Vui {
                sar: None,
                color: EncoderColorInfo {
                    primaries: 1,
                    transfer: 1,
                    matrix: 1,
                    full_range: false,
                },
                chroma_loc: None,
                frame_rate: Some((2_400_000_000, 80_000_000)),
            }),
            ..base.clone()
        })
        .unwrap();
        assert_eq!(reduced.sps.vui_parameters.num_units_in_tick, 1);
        assert_eq!(reduced.sps.vui_parameters.time_scale, 60);
        assert!(Rc::ptr_eq(&reduced.sps, &reduced.pps.sps));

        // Irreducible overflow still fails.
        assert!(h264_parameter_sets(&H264HeaderValues {
            vui: Some(Vui {
                sar: None,
                color: EncoderColorInfo {
                    primaries: 1,
                    transfer: 1,
                    matrix: 1,
                    full_range: false,
                },
                chroma_loc: None,
                frame_rate: Some((u32::MAX, 1)),
            }),
            ..base
        })
        .is_err());
    }

    #[test]
    fn recorded_slice_heads_and_alignment_ok() {
        let mut p2 = h264::Parser::default();
        let sets_poc2 = h264_parameter_sets(&H264HeaderValues {
            high: true,
            level: h264::Level::L5_1,
            coded: (1920, 1088),
            crop: (0, 8),
            refs: 1,
            frame_num_bits: 8,
            transform_8x8: true,
            vui: None,
        })
        .unwrap();
        let mut cur = Cursor::new(sets_poc2.annexb.as_slice());
        while let Ok(nalu) = h264::Nalu::next(&mut cur) {
            match nalu.header.type_ {
                h264::NaluType::Sps => {
                    p2.parse_sps(&nalu).unwrap();
                }
                h264::NaluType::Pps => {
                    p2.parse_pps(&nalu).unwrap();
                }
                _ => {}
            }
        }

        let parse_head = |parser: &mut h264::Parser, raw: &[u8]| -> h264::SliceHeader {
            let mut framed = Vec::with_capacity(4 + raw.len());
            framed.extend_from_slice(&[0, 0, 0, 1]);
            framed.extend_from_slice(raw);
            let mut c = Cursor::new(framed.as_slice());
            let nalu = h264::Nalu::next(&mut c).unwrap();
            parser.parse_slice_header(nalu).unwrap().header
        };

        // POC type 2: RTX & Arc (IDR + P)
        let rtx_idr = parse_head(
            &mut p2,
            &[0x65, 0xB8, 0x04, 0xFF, 0xD4, 0xD4, 0x46, 0x33, 0xD7, 0x57],
        );
        assert!(rtx_idr.alignment_ok);
        assert_eq!(rtx_idr.frame_num, 0);
        assert_eq!(rtx_idr.idr_pic_id, 0);
        assert_eq!(26 + rtx_idr.slice_qp_delta, 26);

        let rtx_p = parse_head(
            &mut p2,
            &[0x61, 0xE0, 0x22, 0x4F, 0xB7, 0xE7, 0x12, 0x77, 0x73, 0xB2],
        );
        assert!(rtx_p.alignment_ok);
        assert_eq!(rtx_p.frame_num, 1);
        assert_eq!(26 + rtx_p.slice_qp_delta, 28);

        let arc_idr = parse_head(
            &mut p2,
            &[0x25, 0x88, 0x80, 0x4F, 0xD4, 0xCA, 0xD4, 0x55, 0x49, 0x27],
        );
        assert!(arc_idr.alignment_ok);
        assert_eq!(arc_idr.frame_num, 0);
        assert_eq!(26 + arc_idr.slice_qp_delta, 26);

        let arc_p = parse_head(
            &mut p2,
            &[0x21, 0x9A, 0x02, 0x24, 0xFF, 0xB7, 0xE7, 0x12, 0x77, 0x73],
        );
        assert!(arc_p.alignment_ok);
        assert_eq!(arc_p.frame_num, 1);
        assert_eq!(26 + arc_p.slice_qp_delta, 28);

        // Negative alignment test: flip a cabac_alignment_one_bit in RTX POC-2 IDR (byte 3 = 0xFF).
        // `header_bit_size` includes the 1-byte NAL header, so byte `header_bit_size / 8` holds
        // the `cabac_alignment_one_bit` bits at bit positions `(header_bit_size % 8)..8`.
        assert!(rtx_idr.header_bit_size % 8 != 0);
        let mut bad_rtx_idr = [0x65, 0xB8, 0x04, 0xFF, 0xD4, 0xD4, 0x46, 0x33, 0xD7, 0x57];
        let align_byte = rtx_idr.header_bit_size / 8;
        let align_bit_in_byte = rtx_idr.header_bit_size % 8;
        bad_rtx_idr[align_byte] ^= 1 << (7 - align_bit_in_byte);
        let bad_hdr = parse_head(&mut p2, &bad_rtx_idr);
        assert!(!bad_hdr.alignment_ok);

        // POC type 0 recorded sets & slice heads (RTX, Arc, Radeon).
        let mut p0 = h264::Parser::default();
        let sps_poc0: &[u8] = &[
            0, 0, 0, 1, 0x67, 0x64, 0x00, 0x33, 0xAC, 0x2C, 0xA8, 0x07, 0x80, 0x22, 0x7E, 0x54,
            0, 0, 0, 1, 0x68, 0xEE, 0x3C, 0xB0,
        ];
        let mut c0 = Cursor::new(sps_poc0);
        p0.parse_sps(&h264::Nalu::next(&mut c0).unwrap()).unwrap();
        p0.parse_pps(&h264::Nalu::next(&mut c0).unwrap()).unwrap();

        let poc0_cases: &[(&[u8], &[u8], u16)] = &[
            // RTX: POC 2 in P slice
            (
                &[0x65, 0xB8, 0x04, 0x00, 0xFF, 0xD4, 0xD4, 0x46, 0x33, 0xD7],
                &[0x61, 0xE0, 0x20, 0x42, 0x4F, 0xB7, 0xE7, 0x12, 0x77, 0x73],
                2,
            ),
            // Arc: POC 0 in P slice (driver quirk)
            (
                &[0x25, 0x88, 0x80, 0x40, 0x0F, 0xD4, 0xCA, 0xD4, 0x55, 0x49],
                &[0x21, 0x9A, 0x02, 0x00, 0x24, 0xFF, 0xB7, 0xE7, 0x12, 0x77],
                0,
            ),
            // Radeon: POC 2 in P slice
            (
                &[0x65, 0x88, 0x80, 0x40, 0x0F, 0x9D, 0x7B, 0xEB, 0x0F, 0x26],
                &[0x41, 0x9A, 0x02, 0x04, 0x24, 0xFF, 0xB7, 0xCF, 0xA4, 0xBC],
                2,
            ),
        ];
        for &(idr, p, expected_poc_lsb) in poc0_cases {
            let h_idr = parse_head(&mut p0, idr);
            assert!(h_idr.alignment_ok);
            assert_eq!(h_idr.frame_num, 0);
            assert_eq!(h_idr.pic_order_cnt_lsb, 0);

            let h_p = parse_head(&mut p0, p);
            assert!(h_p.alignment_ok);
            assert_eq!(h_p.frame_num, 1);
            assert_eq!(h_p.pic_order_cnt_lsb, expected_poc_lsb);
        }
    }
}
