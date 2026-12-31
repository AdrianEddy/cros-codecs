// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! Clean-room HEVC (H.265) VPS, SPS, and PPS builder from explicit values
//! (ITU-T H.265 7.3.2.1, 7.3.2.2.1, 7.3.2.3.1, 7.3.3, A.3.5, E.2.1).

use std::io::Cursor;
use std::rc::Rc;

use crate::codec::h265::parser as h265;
use crate::codec::h265::synthesizer::Synthesizer;
use crate::encoder::headers::level::h265_max_dpb_size;
use crate::encoder::headers::level::h265_max_luma_ps;
use crate::encoder::headers::map_sar;
use crate::encoder::headers::validate_matrix_for_chroma;
use crate::encoder::headers::ChromaFormat;
use crate::encoder::headers::HeaderError;
use crate::encoder::headers::Vui;

/// Explicit inputs for building HEVC VPS, SPS, and PPS parameter sets.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct H265HeaderValues {
    pub profile: h265::Profile,
    pub chroma: ChromaFormat,
    /// Bit depth per sample (8 or 10).
    pub bit_depth: u8,
    pub level: h265::Level,
    pub high_tier: bool,
    /// Coded picture dimensions `(width, height)` in luma samples, multiples of `1 << cb`.
    pub coded: (u32, u32),
    /// Right and bottom conformance window crop in luma samples.
    pub crop: (u32, u32),
    /// Maximum reference pictures (1..=15).
    pub refs: u8,
    /// Bit width of `slice_pic_order_cnt_lsb` (4..=16).
    pub poc_lsb_bits: u8,
    /// `log2(min_luma_coding_block_size)` (3..=6, i.e. 8..=64).
    pub cb: u8,
    /// `log2(ctb_size)` (4..=6, i.e. 16..=64; must be >= 5 from level 5 on).
    pub ctb: u8,
    /// `log2(min_luma_transform_block_size)` (2..=5, must be < `cb`).
    pub tb_min: u8,
    /// `log2(max_luma_transform_block_size)` (2..=5, must be <= `ctb`).
    pub tb_max: u8,
    /// `(max_transform_hierarchy_depth_inter, max_transform_hierarchy_depth_intra)`.
    pub depth: (u8, u8),
    pub amp: bool,
    pub sao: bool,
    /// VUI parameters; `Some(vui)` sets `vui_parameters_present_flag = 1`, `None` omits VUI.
    pub vui: Option<Vui>,
}

/// Built HEVC VPS, SPS, PPS, and their Annex B byte representation (4-byte start codes).
#[derive(Clone, Debug)]
pub struct H265Sets {
    pub vps: Rc<h265::Vps>,
    pub sps: Rc<h265::Sps>,
    pub pps: Rc<h265::Pps>,
    pub annexb: Vec<u8>,
}

/// Builds HEVC VPS, SPS, and PPS from explicit values, synthesizes them with 4-byte Annex B start
/// codes and emulation prevention, and reads them back with [`h265::Parser`] to verify agreement.
pub fn h265_parameter_sets(v: &H265HeaderValues) -> Result<H265Sets, HeaderError> {
    if v.high_tier && v.level < h265::Level::L4 {
        return Err(HeaderError::InvalidValue {
            field: "high_tier",
            reason: "High tier is only defined from level 4 on",
        });
    }
    if !(3..=6).contains(&v.cb) || !(4..=6).contains(&v.ctb) || v.cb > v.ctb {
        return Err(HeaderError::InvalidValue {
            field: "cb/ctb",
            reason: "coding block log2 sizes out of range",
        });
    }
    if v.level >= h265::Level::L5 && v.ctb < 5 {
        return Err(HeaderError::InvalidValue {
            field: "ctb",
            reason: "CTB size must be at least 32 (log2 >= 5) from level 5 on",
        });
    }
    if !(2..=5).contains(&v.tb_min)
        || !(2..=5).contains(&v.tb_max)
        || v.tb_min > v.tb_max
        || v.tb_min >= v.cb
        || v.tb_max > v.ctb
    {
        return Err(HeaderError::InvalidValue {
            field: "tb_min/tb_max",
            reason: "transform block log2 sizes violate H.265 7.4.3.2.1 bounds",
        });
    }
    let max_depth = v.ctb - v.tb_min;
    if v.depth.0 > max_depth || v.depth.1 > max_depth {
        return Err(HeaderError::InvalidValue {
            field: "depth",
            reason: "transform hierarchy depth exceeds ctb - tb_min",
        });
    }

    let (cw, ch) = v.coded;
    let min_cb = 1u32 << v.cb;
    if cw == 0 || ch == 0 || cw % min_cb != 0 || ch % min_cb != 0 {
        return Err(HeaderError::InvalidValue {
            field: "coded",
            reason: "coded dimensions must be positive multiples of min coding block size",
        });
    }
    if cw > h265::MAX_PIC_DIMENSION || ch > h265::MAX_PIC_DIMENSION {
        return Err(HeaderError::InvalidValue {
            field: "coded",
            reason: "coded dimension exceeds HEVC parser MAX_PIC_DIMENSION",
        });
    }
    let cw_u16 = u16::try_from(cw).map_err(|_| HeaderError::InvalidValue {
        field: "coded",
        reason: "coded width exceeds u16",
    })?;
    let ch_u16 = u16::try_from(ch).map_err(|_| HeaderError::InvalidValue {
        field: "coded",
        reason: "coded height exceeds u16",
    })?;

    let (sub_w, sub_h) = v.chroma.sub_width_height();
    let (crop_r, crop_b) = v.crop;
    if crop_r % sub_w != 0 || crop_b % sub_h != 0 || crop_r >= cw || crop_b >= ch {
        return Err(HeaderError::InvalidValue {
            field: "crop",
            reason: "crop must be a multiple of (SubWidthC, SubHeightC) and smaller than coded size",
        });
    }
    if !(1..=15).contains(&v.refs) {
        return Err(HeaderError::InvalidValue {
            field: "refs",
            reason: "refs must be in 1..=15",
        });
    }
    // ITU-T H.265 Annex A.4.1 & A.4.2 (Equation A-2): declared level must hold the picture size
    // and DPB capacity (refs + 1 current picture).
    let ps = u64::from(cw) * u64::from(ch);
    if let Some(max_ps) = h265_max_luma_ps(v.level) {
        let w = u128::from(cw);
        let h = u128::from(ch);
        let max_ps_128 = u128::from(max_ps);
        if u128::from(ps) > max_ps_128 || w * w > 8 * max_ps_128 || h * h > 8 * max_ps_128 {
            return Err(HeaderError::InvalidValue {
                field: "level",
                reason: "coded dimensions exceed MaxLumaPs for the declared HEVC level",
            });
        }
    }
    if usize::from(v.refs) + 1 > h265_max_dpb_size(v.level, v.profile, ps) {
        return Err(HeaderError::InvalidValue {
            field: "refs",
            reason: "refs + 1 exceeds MaxDpbSize for the declared HEVC level and picture size",
        });
    }
    if !(4..=16).contains(&v.poc_lsb_bits) {
        return Err(HeaderError::InvalidValue {
            field: "poc_lsb_bits",
            reason: "poc_lsb_bits must be in 4..=16",
        });
    }

    // Build profile_tier_level (H.265 7.3.3 and A.3.5 Table A.1 / A.2).
    let mut ptl = h265::ProfileTierLevel {
        general_profile_space: 0,
        general_tier_flag: v.high_tier,
        general_profile_idc: v.profile as u8,
        general_progressive_source_flag: true,
        general_interlaced_source_flag: false,
        general_non_packed_constraint_flag: true,
        general_frame_only_constraint_flag: true,
        general_inbld_flag: false,
        general_level_idc: v.level,
        ..Default::default()
    };

    match (v.profile, v.chroma, v.bit_depth) {
        (h265::Profile::Main, ChromaFormat::Yuv420, 8) => {
            // H.265 A.3.2 / A.3.3: Main is also compatible with Main 10.
            ptl.general_profile_compatibility_flag[1] = true;
            ptl.general_profile_compatibility_flag[2] = true;
        }
        (h265::Profile::Main10, ChromaFormat::Yuv420, 10) => {
            ptl.general_profile_compatibility_flag[2] = true;
        }
        (h265::Profile::RangeExtensions, ChromaFormat::Yuv422, 8 | 10) => {
            // Main 4:2:2 10 (covers 8-bit and 10-bit 4:2:2): 1 1 0 1 0 0 0 0 1.
            ptl.general_profile_compatibility_flag[4] = true;
            ptl.general_max_12bit_constraint_flag = true;
            ptl.general_max_10bit_constraint_flag = true;
            ptl.general_max_422chroma_constraint_flag = true;
            ptl.general_lower_bit_rate_constraint_flag = true;
        }
        (h265::Profile::RangeExtensions, ChromaFormat::Yuv444, 8) => {
            // Main 4:4:4: 1 1 1 0 0 0 0 0 1.
            ptl.general_profile_compatibility_flag[4] = true;
            ptl.general_max_12bit_constraint_flag = true;
            ptl.general_max_10bit_constraint_flag = true;
            ptl.general_max_8bit_constraint_flag = true;
            ptl.general_lower_bit_rate_constraint_flag = true;
        }
        (h265::Profile::RangeExtensions, ChromaFormat::Yuv444, 10) => {
            // Main 4:4:4 10: 1 1 0 0 0 0 0 0 1.
            ptl.general_profile_compatibility_flag[4] = true;
            ptl.general_max_12bit_constraint_flag = true;
            ptl.general_max_10bit_constraint_flag = true;
            ptl.general_lower_bit_rate_constraint_flag = true;
        }
        _ => {
            return Err(HeaderError::InvalidValue {
                field: "profile/chroma/bit_depth",
                reason: "unsupported HEVC profile, chroma format, and bit depth combination",
            });
        }
    }

    let (vui_present, vui_parameters) = match v.vui {
        None => (false, h265::VuiParams::default()),
        Some(vui) => {
            validate_matrix_for_chroma(vui.color.matrix, v.chroma)?;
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
                    // H.265 E.3.1: 1 tick = 1 picture (time_scale = 1 * num).
                    (true, den, num)
                }
            };
            let (ar_present, ar_idc, sar_w, sar_h) = match vui.sar.and_then(map_sar) {
                Some((idc, sw, sh)) => (true, u32::from(idc), u32::from(sw), u32::from(sh)),
                None => (false, 0, 0, 0),
            };
            // Chroma sample location is coded only for 4:2:0 (H.265 E.2.1).
            let chroma_loc_present = v.chroma == ChromaFormat::Yuv420 && vui.chroma_loc.is_some();
            let chroma_loc_val =
                if chroma_loc_present { u32::from(vui.chroma_loc.unwrap_or(0)) } else { 0 };

            let params = h265::VuiParams {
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
                colour_primaries: u32::from(vui.color.primaries),
                transfer_characteristics: u32::from(vui.color.transfer),
                matrix_coeffs: u32::from(vui.color.matrix),
                chroma_loc_info_present_flag: chroma_loc_present,
                chroma_sample_loc_type_top_field: chroma_loc_val,
                chroma_sample_loc_type_bottom_field: chroma_loc_val,
                neutral_chroma_indication_flag: false,
                field_seq_flag: false,
                frame_field_info_present_flag: false,
                default_display_window_flag: false,
                timing_info_present_flag: timing_present,
                num_units_in_tick,
                time_scale,
                poc_proportional_to_timing_flag: false,
                hrd_parameters_present_flag: false,
                bitstream_restriction_flag: false,
                ..Default::default()
            };
            (true, params)
        }
    };

    let mut vps_max_dec_pic_buffering_minus1 = [0u32; 7];
    vps_max_dec_pic_buffering_minus1[0] = u32::from(v.refs);
    let mut vps_max_latency_increase_plus1 = [0u32; 7];
    vps_max_latency_increase_plus1[0] = 1;

    let mut sps_max_dec_pic_buffering_minus1 = [0u8; 7];
    sps_max_dec_pic_buffering_minus1[0] = v.refs;
    let mut sps_max_latency_increase_plus1 = [0u32; 7];
    sps_max_latency_increase_plus1[0] = 1;

    let vps = Rc::new(h265::Vps {
        video_parameter_set_id: 0,
        base_layer_internal_flag: true,
        base_layer_available_flag: true,
        max_layers_minus1: 0,
        max_sub_layers_minus1: 0,
        temporal_id_nesting_flag: true,
        profile_tier_level: ptl.clone(),
        sub_layer_ordering_info_present_flag: false,
        max_dec_pic_buffering_minus1: vps_max_dec_pic_buffering_minus1,
        max_num_reorder_pics: [0; 7],
        max_latency_increase_plus1: vps_max_latency_increase_plus1,
        max_layer_id: 0,
        num_layer_sets_minus1: 0,
        timing_info_present_flag: false,
        extension_flag: false,
        ..Default::default()
    });

    let ctb_size_y = 1u32 << v.ctb;
    let pic_width_in_ctbs_y = cw.div_ceil(ctb_size_y);
    let pic_height_in_ctbs_y = ch.div_ceil(ctb_size_y);

    let sps = Rc::new(h265::Sps {
        video_parameter_set_id: 0,
        max_sub_layers_minus1: 0,
        temporal_id_nesting_flag: true,
        profile_tier_level: ptl,
        seq_parameter_set_id: 0,
        chroma_format_idc: v.chroma.idc(),
        separate_colour_plane_flag: false,
        pic_width_in_luma_samples: cw_u16,
        pic_height_in_luma_samples: ch_u16,
        conformance_window_flag: crop_r > 0 || crop_b > 0,
        conf_win_left_offset: 0,
        conf_win_right_offset: crop_r / sub_w,
        conf_win_top_offset: 0,
        conf_win_bottom_offset: crop_b / sub_h,
        bit_depth_luma_minus8: v.bit_depth - 8,
        bit_depth_chroma_minus8: v.bit_depth - 8,
        log2_max_pic_order_cnt_lsb_minus4: v.poc_lsb_bits - 4,
        sub_layer_ordering_info_present_flag: false,
        max_dec_pic_buffering_minus1: sps_max_dec_pic_buffering_minus1,
        max_num_reorder_pics: [0; 7],
        max_latency_increase_plus1: sps_max_latency_increase_plus1,
        log2_min_luma_coding_block_size_minus3: v.cb - 3,
        log2_diff_max_min_luma_coding_block_size: v.ctb - v.cb,
        log2_min_luma_transform_block_size_minus2: v.tb_min - 2,
        log2_diff_max_min_luma_transform_block_size: v.tb_max - v.tb_min,
        max_transform_hierarchy_depth_inter: v.depth.0,
        max_transform_hierarchy_depth_intra: v.depth.1,
        scaling_list_enabled_flag: false,
        amp_enabled_flag: v.amp,
        sample_adaptive_offset_enabled_flag: v.sao,
        pcm_enabled_flag: false,
        num_short_term_ref_pic_sets: 0,
        long_term_ref_pics_present_flag: false,
        temporal_mvp_enabled_flag: false,
        strong_intra_smoothing_enabled_flag: false,
        vui_parameters_present_flag: vui_present,
        vui_parameters,
        extension_present_flag: false,
        chroma_array_type: v.chroma.idc(),
        min_cb_log2_size_y: u32::from(v.cb),
        ctb_log2_size_y: u32::from(v.ctb),
        ctb_size_y,
        pic_width_in_ctbs_y,
        pic_height_in_ctbs_y,
        pic_size_in_samples_y: cw * ch,
        pic_size_in_ctbs_y: pic_width_in_ctbs_y * pic_height_in_ctbs_y,
        max_tb_log2_size_y: u32::from(v.tb_max),
        wp_offset_half_range_y: 128,
        wp_offset_half_range_c: 128,
        vps: Some(Rc::clone(&vps)),
        ..Default::default()
    });

    let pps = h265::Pps {
        pic_parameter_set_id: 0,
        seq_parameter_set_id: 0,
        dependent_slice_segments_enabled_flag: false,
        output_flag_present_flag: false,
        num_extra_slice_header_bits: 0,
        sign_data_hiding_enabled_flag: false,
        cabac_init_present_flag: true,
        num_ref_idx_l0_default_active_minus1: v.refs - 1,
        num_ref_idx_l1_default_active_minus1: 0,
        init_qp_minus26: 0,
        constrained_intra_pred_flag: false,
        transform_skip_enabled_flag: false,
        cu_qp_delta_enabled_flag: true,
        diff_cu_qp_delta_depth: 0,
        cb_qp_offset: 0,
        cr_qp_offset: 0,
        slice_chroma_qp_offsets_present_flag: true,
        weighted_pred_flag: false,
        weighted_bipred_flag: false,
        transquant_bypass_enabled_flag: false,
        tiles_enabled_flag: false,
        entropy_coding_sync_enabled_flag: false,
        num_tile_columns_minus1: 0,
        num_tile_rows_minus1: 0,
        uniform_spacing_flag: true,
        column_width_minus1: [0; 19],
        row_height_minus1: [0; 21],
        loop_filter_across_tiles_enabled_flag: true,
        loop_filter_across_slices_enabled_flag: true,
        deblocking_filter_control_present_flag: true,
        deblocking_filter_override_enabled_flag: false,
        deblocking_filter_disabled_flag: false,
        beta_offset_div2: 0,
        tc_offset_div2: 0,
        scaling_list_data_present_flag: false,
        // Match the Table 7-5 / 7-6 default scaling lists filled by h265::Parser::parse_pps.
        scaling_list: h265::ScalingLists::spec_default(),
        lists_modification_present_flag: false,
        log2_parallel_merge_level_minus2: 0,
        slice_segment_header_extension_present_flag: false,
        extension_present_flag: false,
        range_extension_flag: false,
        range_extension: Default::default(),
        qp_bd_offset_y: 6 * u32::from(v.bit_depth - 8),
        scc_extension: Default::default(),
        scc_extension_flag: false,
        sps: Rc::clone(&sps),
    };

    let mut annexb = Vec::with_capacity(128);
    Synthesizer::<h265::Vps, _>::synthesize(&vps, &mut annexb, true)?;
    Synthesizer::<h265::Sps, _>::synthesize(&sps, &mut annexb, true)?;
    Synthesizer::<h265::Pps, _>::synthesize(&pps, &mut annexb, true)?;

    // Self-check: parse back and confirm every field matches in place without cloning.
    let mut parser = h265::Parser::default();
    let mut cursor = Cursor::new(annexb.as_slice());

    let vps_nalu = h265::Nalu::next(&mut cursor).map_err(HeaderError::ParseBack)?;
    let parsed_vps = parser.parse_vps(&vps_nalu).map_err(HeaderError::ParseBack)?;
    if *parsed_vps != *vps {
        return Err(HeaderError::RoundTripMismatch { what: "H.265 VPS" });
    }

    let sps_nalu = h265::Nalu::next(&mut cursor).map_err(HeaderError::ParseBack)?;
    let parsed_sps = parser.parse_sps(&sps_nalu).map_err(HeaderError::ParseBack)?;
    if *parsed_sps != *sps {
        return Err(HeaderError::RoundTripMismatch { what: "H.265 SPS" });
    }

    let pps_nalu = h265::Nalu::next(&mut cursor).map_err(HeaderError::ParseBack)?;
    let parsed_pps = parser.parse_pps(&pps_nalu).map_err(HeaderError::ParseBack)?;
    if *parsed_pps != pps {
        return Err(HeaderError::RoundTripMismatch { what: "H.265 PPS" });
    }

    if h265::Nalu::next(&mut cursor).is_ok() {
        return Err(HeaderError::RoundTripMismatch { what: "H.265 trailing NALU" });
    }

    let vps = Rc::clone(parser.get_vps(0).expect("just parsed VPS id 0"));
    let sps = Rc::clone(parser.get_sps(0).expect("just parsed SPS id 0"));
    let pps = Rc::clone(parser.get_pps(0).expect("just parsed PPS id 0"));
    Ok(H265Sets { vps, sps, pps, annexb })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoder::EncoderColorInfo;

    fn split_nalus(annexb: &[u8]) -> Vec<Vec<u8>> {
        let mut cursor = Cursor::new(annexb);
        let mut out = Vec::new();
        while let Ok(nalu) = h265::Nalu::next(&mut cursor) {
            out.push(nalu.as_ref().to_vec());
        }
        out
    }

    #[test]
    fn golden_recorded_vectors_all_three_gpus() {
        const VPS_MAIN: &[u8] = &[
            0x40, 0x01, 0x0C, 0x01, 0xFF, 0xFF, 0x01, 0x60, 0x00, 0x00, 0x03, 0x00, 0xB0, 0x00,
            0x00, 0x03, 0x00, 0x00, 0x03, 0x00, 0x99, 0x2A, 0x02, 0x40,
        ];
        const VPS_MAIN10: &[u8] = &[
            0x40, 0x01, 0x0C, 0x01, 0xFF, 0xFF, 0x02, 0x20, 0x00, 0x00, 0x03, 0x00, 0xB0, 0x00,
            0x00, 0x03, 0x00, 0x00, 0x03, 0x00, 0x99, 0x2A, 0x02, 0x40,
        ];
        const PPS: &[u8] = &[0x44, 0x01, 0xC0, 0xF3, 0xE0, 0xCC, 0x90];

        // RTX Main: 8 to 32, depth 3, AMP
        let rtx_main = h265_parameter_sets(&H265HeaderValues {
            profile: h265::Profile::Main,
            chroma: ChromaFormat::Yuv420,
            bit_depth: 8,
            level: h265::Level::L5_1,
            high_tier: false,
            coded: (1920, 1088),
            crop: (0, 8),
            refs: 1,
            poc_lsb_bits: 8,
            cb: 3,
            ctb: 5,
            tb_min: 2,
            tb_max: 5,
            depth: (3, 3),
            amp: true,
            sao: false,
            vui: None,
        })
        .unwrap();
        let n = split_nalus(&rtx_main.annexb);
        assert_eq!(n[0], VPS_MAIN);
        assert_eq!(
            n[1],
            [
                0x42, 0x01, 0x01, 0x01, 0x60, 0x00, 0x00, 0x03, 0x00, 0xB0, 0x00, 0x00, 0x03,
                0x00, 0x00, 0x03, 0x00, 0x99, 0xA0, 0x03, 0xC0, 0x80, 0x11, 0x07, 0xCB, 0x94,
                0xAA, 0xE4, 0x21, 0x12, 0x08,
            ]
        );
        assert_eq!(n[2], PPS);

        // Arc Main: 8 to 64, depth 2, AMP
        let arc_main = h265_parameter_sets(&H265HeaderValues {
            profile: h265::Profile::Main,
            chroma: ChromaFormat::Yuv420,
            bit_depth: 8,
            level: h265::Level::L5_1,
            high_tier: false,
            coded: (1920, 1088),
            crop: (0, 8),
            refs: 1,
            poc_lsb_bits: 8,
            cb: 3,
            ctb: 6,
            tb_min: 2,
            tb_max: 5,
            depth: (2, 2),
            amp: true,
            sao: false,
            vui: None,
        })
        .unwrap();
        let n = split_nalus(&arc_main.annexb);
        assert_eq!(n[0], VPS_MAIN);
        assert_eq!(
            n[1],
            [
                0x42, 0x01, 0x01, 0x01, 0x60, 0x00, 0x00, 0x03, 0x00, 0xB0, 0x00, 0x00, 0x03,
                0x00, 0x00, 0x03, 0x00, 0x99, 0xA0, 0x03, 0xC0, 0x80, 0x11, 0x07, 0xCB, 0x94,
                0xAA, 0x49, 0x1B, 0x48, 0x20,
            ]
        );
        assert_eq!(n[2], PPS);

        // Radeon Main: 8 to 64, depth 4, no AMP
        let rad_main = h265_parameter_sets(&H265HeaderValues {
            profile: h265::Profile::Main,
            chroma: ChromaFormat::Yuv420,
            bit_depth: 8,
            level: h265::Level::L5_1,
            high_tier: false,
            coded: (1920, 1088),
            crop: (0, 8),
            refs: 1,
            poc_lsb_bits: 8,
            cb: 3,
            ctb: 6,
            tb_min: 2,
            tb_max: 5,
            depth: (4, 4),
            amp: false,
            sao: false,
            vui: None,
        })
        .unwrap();
        let n = split_nalus(&rad_main.annexb);
        assert_eq!(n[0], VPS_MAIN);
        assert_eq!(
            n[1],
            [
                0x42, 0x01, 0x01, 0x01, 0x60, 0x00, 0x00, 0x03, 0x00, 0xB0, 0x00, 0x00, 0x03,
                0x00, 0x00, 0x03, 0x00, 0x99, 0xA0, 0x03, 0xC0, 0x80, 0x11, 0x07, 0xCB, 0x94,
                0xAA, 0x49, 0x0A, 0x50, 0x82,
            ]
        );
        assert_eq!(n[2], PPS);

        // RTX Main10
        let rtx_10 = h265_parameter_sets(&H265HeaderValues {
            profile: h265::Profile::Main10,
            chroma: ChromaFormat::Yuv420,
            bit_depth: 10,
            level: h265::Level::L5_1,
            high_tier: false,
            coded: (1920, 1088),
            crop: (0, 8),
            refs: 1,
            poc_lsb_bits: 8,
            cb: 3,
            ctb: 5,
            tb_min: 2,
            tb_max: 5,
            depth: (3, 3),
            amp: true,
            sao: false,
            vui: None,
        })
        .unwrap();
        let n = split_nalus(&rtx_10.annexb);
        assert_eq!(n[0], VPS_MAIN10);
        assert_eq!(
            n[1],
            [
                0x42, 0x01, 0x01, 0x02, 0x20, 0x00, 0x00, 0x03, 0x00, 0xB0, 0x00, 0x00, 0x03,
                0x00, 0x00, 0x03, 0x00, 0x99, 0xA0, 0x03, 0xC0, 0x80, 0x11, 0x07, 0xCA, 0xD9,
                0x4A, 0xAE, 0x42, 0x11, 0x20, 0x80,
            ]
        );
        assert_eq!(n[2], PPS);

        // Arc Main10
        let arc_10 = h265_parameter_sets(&H265HeaderValues {
            profile: h265::Profile::Main10,
            chroma: ChromaFormat::Yuv420,
            bit_depth: 10,
            level: h265::Level::L5_1,
            high_tier: false,
            coded: (1920, 1088),
            crop: (0, 8),
            refs: 1,
            poc_lsb_bits: 8,
            cb: 3,
            ctb: 6,
            tb_min: 2,
            tb_max: 5,
            depth: (2, 2),
            amp: true,
            sao: false,
            vui: None,
        })
        .unwrap();
        let n = split_nalus(&arc_10.annexb);
        assert_eq!(n[0], VPS_MAIN10);
        assert_eq!(
            n[1],
            [
                0x42, 0x01, 0x01, 0x02, 0x20, 0x00, 0x00, 0x03, 0x00, 0xB0, 0x00, 0x00, 0x03,
                0x00, 0x00, 0x03, 0x00, 0x99, 0xA0, 0x03, 0xC0, 0x80, 0x11, 0x07, 0xCA, 0xD9,
                0x4A, 0xA4, 0x91, 0xB4, 0x82,
            ]
        );
        assert_eq!(n[2], PPS);
    }

    #[test]
    fn golden_computed_vectors() {
        // Computed 3: HEVC Main10 SPS, 3840x2160, RTX tools, block 32, level 5.1 Main,
        // VUI: BT.2020, PQ, 2020 NCL, top left, 60000/1001.
        let c3 = h265_parameter_sets(&H265HeaderValues {
            profile: h265::Profile::Main10,
            chroma: ChromaFormat::Yuv420,
            bit_depth: 10,
            level: h265::Level::L5_1,
            high_tier: false,
            coded: (3840, 2176),
            crop: (0, 16),
            refs: 1,
            poc_lsb_bits: 8,
            cb: 3,
            ctb: 5,
            tb_min: 2,
            tb_max: 5,
            depth: (3, 3),
            amp: true,
            sao: false,
            vui: Some(Vui {
                sar: None,
                color: EncoderColorInfo {
                    primaries: 9,
                    transfer: 16,
                    matrix: 9,
                    full_range: false,
                },
                chroma_loc: Some(2),
                frame_rate: Some((60_000, 1_001)),
            }),
        })
        .unwrap();
        let n3 = split_nalus(&c3.annexb);
        assert_eq!(
            n3[1],
            [
                0x42, 0x01, 0x01, 0x02, 0x20, 0x00, 0x00, 0x03, 0x00, 0xB0, 0x00, 0x00, 0x03,
                0x00, 0x00, 0x03, 0x00, 0x99, 0xA0, 0x01, 0xE0, 0x20, 0x02, 0x20, 0x7C, 0x4B,
                0x65, 0x2A, 0xB9, 0x08, 0x44, 0x89, 0xA8, 0x48, 0x80, 0x4D, 0xB0, 0x80, 0x00,
                0x01, 0xF4, 0x80, 0x00, 0x75, 0x30, 0x04,
            ]
        );

        // Computed 4: HEVC Main SPS, 1366x768, Arc tools, block 64, level 4 Main,
        // VUI: BT.709, left, 60/1.
        let c4 = h265_parameter_sets(&H265HeaderValues {
            profile: h265::Profile::Main,
            chroma: ChromaFormat::Yuv420,
            bit_depth: 8,
            level: h265::Level::L4,
            high_tier: false,
            coded: (1408, 768),
            crop: (42, 0),
            refs: 1,
            poc_lsb_bits: 8,
            cb: 3,
            ctb: 6,
            tb_min: 2,
            tb_max: 5,
            depth: (2, 2),
            amp: true,
            sao: false,
            vui: Some(Vui {
                sar: None,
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
        let n4 = split_nalus(&c4.annexb);
        assert_eq!(
            n4[1],
            [
                0x42, 0x01, 0x01, 0x01, 0x60, 0x00, 0x00, 0x03, 0x00, 0xB0, 0x00, 0x00, 0x03,
                0x00, 0x00, 0x03, 0x00, 0x78, 0xA0, 0x02, 0xC0, 0x80, 0x30, 0x1C, 0x2D, 0xE5,
                0x2A, 0x92, 0x46, 0xD2, 0x26, 0xA0, 0x20, 0x20, 0x3C, 0x20, 0x00, 0x00, 0x03,
                0x00, 0x20, 0x00, 0x00, 0x07, 0x81,
            ]
        );

        // Computed 5: HEVC Main 4:2:2 10 VPS, level 5.1.
        let c5 = h265_parameter_sets(&H265HeaderValues {
            profile: h265::Profile::RangeExtensions,
            chroma: ChromaFormat::Yuv422,
            bit_depth: 10,
            level: h265::Level::L5_1,
            high_tier: false,
            coded: (1920, 1088),
            crop: (0, 8),
            refs: 1,
            poc_lsb_bits: 8,
            cb: 3,
            ctb: 5,
            tb_min: 2,
            tb_max: 5,
            depth: (3, 3),
            amp: true,
            sao: false,
            vui: None,
        })
        .unwrap();
        let n5 = split_nalus(&c5.annexb);
        assert_eq!(
            n5[0],
            [
                0x40, 0x01, 0x0C, 0x01, 0xFF, 0xFF, 0x04, 0x08, 0x00, 0x00, 0x03, 0x00, 0xBD,
                0x08, 0x00, 0x00, 0x03, 0x00, 0x00, 0x99, 0x2A, 0x02, 0x40,
            ]
        );
    }

    #[test]
    fn range_extension_444_and_validation_errors() {
        let y444 = h265_parameter_sets(&H265HeaderValues {
            profile: h265::Profile::RangeExtensions,
            chroma: ChromaFormat::Yuv444,
            bit_depth: 8,
            level: h265::Level::L4_1,
            high_tier: true,
            coded: (1920, 1088),
            crop: (0, 8),
            refs: 1,
            poc_lsb_bits: 8,
            cb: 3,
            ctb: 5,
            tb_min: 2,
            tb_max: 5,
            depth: (3, 3),
            amp: true,
            sao: true,
            vui: Some(Vui {
                sar: Some((1, 1)),
                color: EncoderColorInfo {
                    primaries: 1,
                    transfer: 1,
                    matrix: 0, // Identity allowed for 4:4:4
                    full_range: true,
                },
                chroma_loc: None,
                frame_rate: Some((60, 1)),
            }),
        })
        .unwrap();
        assert_eq!(y444.sps.chroma_format_idc, 3);
        assert!(y444.sps.profile_tier_level.general_tier_flag);
        assert!(y444.sps.sample_adaptive_offset_enabled_flag);
        assert!(Rc::ptr_eq(&y444.vps, y444.sps.vps.as_ref().unwrap()));
        assert!(Rc::ptr_eq(&y444.sps, &y444.pps.sps));

        // 4:2:2 must refuse matrices 0 (Identity/GBR), 16 (YCgCo-Re), and 17 (YCgCo-Ro).
        for bad_matrix in [0u8, 16, 17] {
            let err = h265_parameter_sets(&H265HeaderValues {
                profile: h265::Profile::RangeExtensions,
                chroma: ChromaFormat::Yuv422,
                bit_depth: 10,
                level: h265::Level::L4,
                high_tier: false,
                coded: (1920, 1088),
                crop: (0, 8),
                refs: 1,
                poc_lsb_bits: 8,
                cb: 3,
                ctb: 5,
                tb_min: 2,
                tb_max: 5,
                depth: (3, 3),
                amp: true,
                sao: false,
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
            })
            .unwrap_err();
            assert!(matches!(
                err,
                HeaderError::InvalidValue { field: "matrix_coefficients", .. }
            ));
        }

        // Dimensions exceeding parser MAX_PIC_DIMENSION fail upfront with InvalidValue (not ParseBack).
        let over_dim = h265_parameter_sets(&H265HeaderValues {
            profile: h265::Profile::Main,
            chroma: ChromaFormat::Yuv420,
            bit_depth: 8,
            level: h265::Level::L8_5,
            high_tier: false,
            coded: (h265::MAX_PIC_DIMENSION + 8, 64),
            crop: (0, 0),
            refs: 1,
            poc_lsb_bits: 8,
            cb: 3,
            ctb: 5,
            tb_min: 2,
            tb_max: 5,
            depth: (3, 3),
            amp: true,
            sao: false,
            vui: None,
        })
        .unwrap_err();
        assert!(matches!(over_dim, HeaderError::InvalidValue { field: "coded", .. }));

        // HEVC Main 1920x1080 at L4 has MaxDpbSize = 6 (max 5 refs) -> 6 refs (7 DPB) rejected; L5 ok.
        let hevc_dpb_base = H265HeaderValues {
            profile: h265::Profile::Main,
            chroma: ChromaFormat::Yuv420,
            bit_depth: 8,
            level: h265::Level::L4,
            high_tier: false,
            coded: (1920, 1080),
            crop: (0, 0),
            refs: 6,
            poc_lsb_bits: 8,
            cb: 3,
            ctb: 5,
            tb_min: 2,
            tb_max: 5,
            depth: (3, 3),
            amp: true,
            sao: false,
            vui: None,
        };
        assert!(matches!(
            h265_parameter_sets(&hevc_dpb_base).unwrap_err(),
            HeaderError::InvalidValue { field: "refs", .. }
        ));
        assert!(h265_parameter_sets(&H265HeaderValues {
            level: h265::Level::L5,
            ..hevc_dpb_base
        })
        .is_ok());

        // High tier below level 4 must fail.
        assert!(h265_parameter_sets(&H265HeaderValues {
            profile: h265::Profile::Main,
            chroma: ChromaFormat::Yuv420,
            bit_depth: 8,
            level: h265::Level::L3_1,
            high_tier: true,
            coded: (1280, 720),
            crop: (0, 0),
            refs: 1,
            poc_lsb_bits: 8,
            cb: 3,
            ctb: 5,
            tb_min: 2,
            tb_max: 5,
            depth: (3, 3),
            amp: true,
            sao: false,
            vui: None,
        })
        .is_err());

        // CTB 16 at level 5 must fail.
        assert!(h265_parameter_sets(&H265HeaderValues {
            profile: h265::Profile::Main,
            chroma: ChromaFormat::Yuv420,
            bit_depth: 8,
            level: h265::Level::L5,
            high_tier: false,
            coded: (3840, 2160),
            crop: (0, 0),
            refs: 1,
            poc_lsb_bits: 8,
            cb: 3,
            ctb: 4,
            tb_min: 2,
            tb_max: 4,
            depth: (2, 2),
            amp: false,
            sao: false,
            vui: None,
        })
        .is_err());
    }

    #[test]
    fn recorded_slice_heads_alignment_ok_and_mutations() {
        fn parser_from_annexb(annexb: &[u8]) -> h265::Parser {
            let mut parser = h265::Parser::default();
            let mut cur = Cursor::new(annexb);
            while let Ok(nalu) = h265::Nalu::next(&mut cur) {
                match nalu.header.type_ {
                    h265::NaluType::VpsNut => {
                        parser.parse_vps(&nalu).unwrap();
                    }
                    h265::NaluType::SpsNut => {
                        parser.parse_sps(&nalu).unwrap();
                    }
                    h265::NaluType::PpsNut => {
                        parser.parse_pps(&nalu).unwrap();
                    }
                    _ => {}
                }
            }
            parser
        }

        fn try_parse_slice(parser: &mut h265::Parser, raw: &[u8]) -> Result<h265::SliceHeader, String> {
            let mut framed = Vec::with_capacity(4 + raw.len());
            framed.extend_from_slice(&[0, 0, 0, 1]);
            framed.extend_from_slice(raw);
            let mut c = Cursor::new(framed.as_slice());
            let nalu = h265::Nalu::next(&mut c).map_err(|e| format!("{e:?}"))?;
            parser.parse_slice_header(nalu).map(|s| s.header)
        }

        let rtx_main_vals = H265HeaderValues {
            profile: h265::Profile::Main,
            chroma: ChromaFormat::Yuv420,
            bit_depth: 8,
            level: h265::Level::L5_1,
            high_tier: false,
            coded: (1920, 1088),
            crop: (0, 8),
            refs: 1,
            poc_lsb_bits: 8,
            cb: 3,
            ctb: 5,
            tb_min: 2,
            tb_max: 5,
            depth: (3, 3),
            amp: true,
            sao: false,
            vui: None,
        };
        let arc_main_vals = H265HeaderValues { ctb: 6, depth: (2, 2), ..rtx_main_vals.clone() };
        let rad_main_vals = H265HeaderValues {
            ctb: 6,
            depth: (4, 4),
            amp: false,
            ..rtx_main_vals.clone()
        };
        let rtx_10_vals =
            H265HeaderValues { profile: h265::Profile::Main10, bit_depth: 10, ..rtx_main_vals.clone() };
        let arc_10_vals =
            H265HeaderValues { profile: h265::Profile::Main10, bit_depth: 10, ..arc_main_vals.clone() };
        let rad_10_vals =
            H265HeaderValues { profile: h265::Profile::Main10, bit_depth: 10, ..rad_main_vals.clone() };

        struct Case<'a> {
            vals: H265HeaderValues,
            idr: &'a [u8],
            p: &'a [u8],
            idr_qp: i32,
            p_qp: i32,
            p_is_b: bool,
        }

        let cases = [
            Case {
                vals: rtx_main_vals.clone(),
                idr: &[0x26, 0x01, 0xAF, 0xE0, 0xAD, 0x27, 0x91, 0xC7, 0xF6, 0xBB],
                p: &[0x02, 0x01, 0xD0, 0x09, 0x72, 0x4F, 0xD6, 0x55, 0xFC, 0x5E],
                idr_qp: 26,
                p_qp: 28,
                p_is_b: false,
            },
            Case {
                vals: arc_main_vals.clone(),
                idr: &[0x26, 0x01, 0xAF, 0xE0, 0x91, 0xC2, 0xA7, 0xDB, 0xDF, 0xE0],
                p: &[0x02, 0x01, 0xE0, 0x25, 0xF9, 0x27, 0x80, 0xF6, 0x23, 0xE1],
                idr_qp: 26,
                p_qp: 28,
                p_is_b: true,
            },
            Case {
                vals: rad_main_vals.clone(),
                idr: &[0x28, 0x01, 0xAF, 0xE0, 0x9C, 0x96, 0x35, 0x3A, 0x3F, 0xB5],
                p: &[0x02, 0x01, 0xD0, 0x09, 0x72, 0x4F, 0xD6, 0x57, 0xF6, 0x05],
                idr_qp: 26,
                p_qp: 28,
                p_is_b: false,
            },
            Case {
                vals: rtx_10_vals,
                idr: &[0x26, 0x01, 0xAC, 0x33, 0xE0, 0x30, 0xFC, 0x93, 0x57, 0x03],
                p: &[0x02, 0x01, 0xD0, 0x09, 0x72, 0x15, 0xF0, 0x62, 0x0D, 0xCC],
                idr_qp: 14,
                p_qp: 16,
                p_is_b: false,
            },
            Case {
                vals: arc_10_vals,
                idr: &[0x26, 0x01, 0xAF, 0xE0, 0x89, 0x7A, 0x4F, 0xED, 0x5B, 0x83],
                p: &[0x02, 0x01, 0xE0, 0x25, 0xF9, 0x27, 0x80, 0xD4, 0xE7, 0x17],
                idr_qp: 26,
                p_qp: 28,
                p_is_b: true,
            },
            Case {
                vals: rad_10_vals,
                idr: &[0x28, 0x01, 0xAF, 0xE0, 0x9B, 0xB7, 0xBE, 0x71, 0xFD, 0xAB],
                p: &[0x02, 0x01, 0xD0, 0x09, 0x72, 0x4F, 0xD3, 0x43, 0xFF, 0xFF],
                idr_qp: 26,
                p_qp: 28,
                p_is_b: false,
            },
        ];

        for c in &cases {
            let sets = h265_parameter_sets(&c.vals).unwrap();
            let mut parser = parser_from_annexb(&sets.annexb);

            let h_idr = try_parse_slice(&mut parser, c.idr).unwrap();
            assert!(h_idr.alignment_ok);
            assert!(h_idr.type_.is_i());
            assert_eq!(26 + i32::from(h_idr.qp_delta), c.idr_qp);

            let h_p = try_parse_slice(&mut parser, c.p).unwrap();
            assert!(h_p.alignment_ok);
            if c.p_is_b {
                assert!(h_p.type_.is_b());
            } else {
                assert!(h_p.type_.is_p());
            }
            assert_eq!(26 + i32::from(h_p.qp_delta), c.p_qp);
        }

        // Negative alignment checks on RTX Main IDR:
        // `header_bit_size` includes the 2-byte NAL header and `byte_alignment()`, so the byte at
        // `(header_bit_size / 8) - 1` ends with `alignment_bit_equal_to_one` followed by zero bits.
        let rtx_sets = h265_parameter_sets(&rtx_main_vals).unwrap();
        let mut parser = parser_from_annexb(&rtx_sets.annexb);
        let idr_raw = [0x26u8, 0x01, 0xAF, 0xE0, 0xAD, 0x27, 0x91, 0xC7, 0xF6, 0xBB];
        let good = try_parse_slice(&mut parser, &idr_raw).unwrap();
        assert!(good.alignment_ok);
        assert_eq!(good.header_bit_size % 8, 0);
        let align_byte_idx = (good.header_bit_size as usize / 8) - 1;
        let align_byte = idr_raw[align_byte_idx];
        let align_one_mask = 1u8 << align_byte.trailing_zeros(); // lowest set bit = alignment_bit_equal_to_one
        assert!(align_one_mask > 1, "need at least one trailing zero bit in byte_alignment");

        // 1. Flip alignment_bit_equal_to_one to 0.
        let mut bad_one = idr_raw;
        bad_one[align_byte_idx] ^= align_one_mask;
        assert!(!try_parse_slice(&mut parser, &bad_one).unwrap().alignment_ok);

        // 2. Flip a trailing alignment_bit_equal_to_zero to 1.
        let mut bad_zero = idr_raw;
        bad_zero[align_byte_idx] ^= 1;
        assert!(!try_parse_slice(&mut parser, &bad_zero).unwrap().alignment_ok);

        // Mutated-header self-check: every "yes" row of 08-encode-headers.md §2 must be caught
        // (either parse error or !alignment_ok) on either the IDR or P slice for RTX, Arc, Radeon.
        let check_caught = |sps: &h265::Sps, pps: &h265::Pps, vps: &h265::Vps, idr: &[u8], p: &[u8]| {
            let mut annexb = Vec::new();
            Synthesizer::<h265::Vps, _>::synthesize(vps, &mut annexb, true).unwrap();
            Synthesizer::<h265::Sps, _>::synthesize(sps, &mut annexb, true).unwrap();
            Synthesizer::<h265::Pps, _>::synthesize(pps, &mut annexb, true).unwrap();
            let mut mp = parser_from_annexb(&annexb);
            let idr_ok = try_parse_slice(&mut mp, idr).is_ok_and(|h| h.alignment_ok);
            let p_ok = try_parse_slice(&mut mp, p).is_ok_and(|h| h.alignment_ok);
            assert!(
                !(idr_ok && p_ok),
                "mutated parameter set went undetected on both IDR and P slice"
            );
        };

        for c in &cases[..3] {
            let sets = h265_parameter_sets(&c.vals).unwrap();
            // 1. SAO flipped on
            let mut sps_sao = (*sets.sps).clone();
            sps_sao.sample_adaptive_offset_enabled_flag = true;
            check_caught(&sps_sao, &sets.pps, &sets.vps, c.idr, c.p);

            // 2. sps_temporal_mvp_enabled_flag = 1
            let mut sps_tmvp = (*sets.sps).clone();
            sps_tmvp.temporal_mvp_enabled_flag = true;
            check_caught(&sps_tmvp, &sets.pps, &sets.vps, c.idr, c.p);

            // 3. cabac_init_present_flag = 0
            let mut pps_cabac = (*sets.pps).clone();
            pps_cabac.cabac_init_present_flag = false;
            check_caught(&sets.sps, &pps_cabac, &sets.vps, c.idr, c.p);

            // 4. pps_slice_chroma_qp_offsets_present_flag = 0
            let mut pps_chroma = (*sets.pps).clone();
            pps_chroma.slice_chroma_qp_offsets_present_flag = false;
            check_caught(&sets.sps, &pps_chroma, &sets.vps, c.idr, c.p);

            // 5. pps_loop_filter_across_slices_enabled_flag = 0
            let mut pps_lf = (*sets.pps).clone();
            pps_lf.loop_filter_across_slices_enabled_flag = false;
            check_caught(&sets.sps, &pps_lf, &sets.vps, c.idr, c.p);
        }
    }
}
