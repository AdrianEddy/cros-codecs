// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! SPS and PPS extensions. Their flags and `*_extension_4bits` come before the
//! extensions they announce (7.3.2.2.1, 7.3.2.3.1), where the parser read each
//! extension right after its own flag and the synthesizer wrote it there. A
//! PPS's SAO offset scales are bounded by each component's bit depth, where an
//! 8-bit stream's bound underflowed. An SPS palette of size 0 states no
//! predictor initializers, where their bound underflowed, and a PPS keeps
//! predictor initializers wider than 8 bits, which it refused. A multilayer
//! extension (F.7.3.2.2.4, F.7.3.2.3.4), which the base layer of an MV-HEVC
//! stream may carry, states nothing its decoding uses and is stepped over,
//! where the parameter set was refused.

use std::io::Cursor;

use super::Nalu;
use super::NaluType;
use super::Parser;
use super::Pps;
use super::Sps;
use super::SpsRangeExtension;
use crate::codec::h264::nalu_writer::NaluWriter;
use crate::codec::h265::synthesizer::Synthesizer;

/// A syntax element of a test parameter set.
#[derive(Clone, Copy)]
enum E {
    /// `u(n)`, `f(n)`.
    U(usize, u32),
    /// `ue(v)`.
    Ue(u32),
    /// `se(v)`.
    Se(i32),
}

/// The NAL unit of type `nalu_type` whose RBSP is `elements` and its trailing
/// bits.
fn unit(nalu_type: NaluType, elements: &[E]) -> Vec<u8> {
    let mut unit = Vec::new();
    let mut w = NaluWriter::new(&mut unit, true);
    w.write_header_hevc(nalu_type as u8, 0, 1).unwrap();
    for &element in elements {
        match element {
            E::U(bits, value) => {
                w.write_u(bits, value).unwrap();
            }
            E::Ue(value) => w.write_ue(value).unwrap(),
            E::Se(value) => w.write_se(value).unwrap(),
        }
    }
    w.write_u(1, 1u32).unwrap(); // rbsp_stop_one_bit
    w.flush_padded().unwrap();
    drop(w);
    unit
}

/// The extensions of a test parameter set: the syntax of its range, multilayer
/// and screen content coding extensions, `None` for one it lacks.
#[derive(Default)]
struct Extensions<'a> {
    range: Option<&'a [E]>,
    multilayer: Option<&'a [E]>,
    scc: Option<&'a [E]>,
}

/// `*_extension_present_flag` and what follows it, for `extensions`.
fn extension_syntax(extensions: Option<&Extensions>) -> Vec<E> {
    let Some(extensions) = extensions else {
        return vec![E::U(1, 0)];
    };
    let mut syntax = vec![
        E::U(1, 1),                                      // *_extension_present_flag
        E::U(1, extensions.range.is_some().into()),      // *_range_extension_flag
        E::U(1, extensions.multilayer.is_some().into()), // *_multilayer_extension_flag
        E::U(1, 0),                                      // *_3d_extension_flag
        E::U(1, extensions.scc.is_some().into()),        // *_scc_extension_flag
        E::U(4, 0),                                      // *_extension_4bits
    ];
    syntax.extend_from_slice(extensions.range.unwrap_or_default());
    syntax.extend_from_slice(extensions.multilayer.unwrap_or_default());
    syntax.extend_from_slice(extensions.scc.unwrap_or_default());
    syntax
}

/// SPS 0 for a 64 x 64 4:4:4 picture (CTB 16) at the luma and chroma bit
/// depths `8 + bit_depth_minus8`, Main 4:4:4 profile, level 3.1.
fn sps_unit(bit_depth_minus8: (u32, u32), extensions: Option<&Extensions>) -> Vec<u8> {
    let mut syntax = vec![
        E::U(4, 0),                // sps_video_parameter_set_id
        E::U(3, 0),                // sps_max_sub_layers_minus1
        E::U(1, 1),                // sps_temporal_id_nesting_flag
        E::U(2, 0),                // general_profile_space
        E::U(1, 0),                // general_tier_flag
        E::U(5, 4),                // general_profile_idc
        E::U(32, 1 << 27),         // general_profile_compatibility_flag[ 4 ]
        E::U(1, 1),                // general_progressive_source_flag
        E::U(1, 0),                // general_interlaced_source_flag
        E::U(1, 0),                // general_non_packed_constraint_flag
        E::U(1, 1),                // general_frame_only_constraint_flag
        E::U(32, 0),               // general_max_12bit_constraint_flag ...
        E::U(11, 0),               // ... general_reserved_zero_34bits
        E::U(1, 0),                // general_inbld_flag
        E::U(8, 93),               // general_level_idc
        E::Ue(0),                  // sps_seq_parameter_set_id
        E::Ue(3),                  // chroma_format_idc
        E::U(1, 0),                // separate_colour_plane_flag
        E::Ue(64),                 // pic_width_in_luma_samples
        E::Ue(64),                 // pic_height_in_luma_samples
        E::U(1, 0),                // conformance_window_flag
        E::Ue(bit_depth_minus8.0), // bit_depth_luma_minus8
        E::Ue(bit_depth_minus8.1), // bit_depth_chroma_minus8
        E::Ue(4),                  // log2_max_pic_order_cnt_lsb_minus4
        E::U(1, 1),                // sps_sub_layer_ordering_info_present_flag
        E::Ue(4),                  // sps_max_dec_pic_buffering_minus1[ 0 ]
        E::Ue(0),                  // sps_max_num_reorder_pics[ 0 ]
        E::Ue(0),                  // sps_max_latency_increase_plus1[ 0 ]
        E::Ue(0),                  // log2_min_luma_coding_block_size_minus3
        E::Ue(1),                  // log2_diff_max_min_luma_coding_block_size
        E::Ue(0),                  // log2_min_luma_transform_block_size_minus2
        E::Ue(2),                  // log2_diff_max_min_luma_transform_block_size
        E::Ue(0),                  // max_transform_hierarchy_depth_inter
        E::Ue(0),                  // max_transform_hierarchy_depth_intra
        E::U(1, 0),                // scaling_list_enabled_flag
        E::U(1, 0),                // amp_enabled_flag
        E::U(1, 0),                // sample_adaptive_offset_enabled_flag
        E::U(1, 0),                // pcm_enabled_flag
        E::Ue(0),                  // num_short_term_ref_pic_sets
        E::U(1, 0),                // long_term_ref_pics_present_flag
        E::U(1, 0),                // sps_temporal_mvp_enabled_flag
        E::U(1, 0),                // strong_intra_smoothing_enabled_flag
        E::U(1, 0),                // vui_parameters_present_flag
    ];
    syntax.extend(extension_syntax(extensions));
    unit(NaluType::SpsNut, &syntax)
}

/// PPS 0 of SPS 0, with no tiles and no transform skip.
fn pps_unit(extensions: Option<&Extensions>) -> Vec<u8> {
    let mut syntax = vec![
        E::Ue(0),   // pps_pic_parameter_set_id
        E::Ue(0),   // pps_seq_parameter_set_id
        E::U(1, 0), // dependent_slice_segments_enabled_flag
        E::U(1, 0), // output_flag_present_flag
        E::U(3, 0), // num_extra_slice_header_bits
        E::U(1, 0), // sign_data_hiding_enabled_flag
        E::U(1, 0), // cabac_init_present_flag
        E::Ue(0),   // num_ref_idx_l0_default_active_minus1
        E::Ue(0),   // num_ref_idx_l1_default_active_minus1
        E::Se(0),   // init_qp_minus26
        E::U(1, 0), // constrained_intra_pred_flag
        E::U(1, 0), // transform_skip_enabled_flag
        E::U(1, 0), // cu_qp_delta_enabled_flag
        E::Se(0),   // pps_cb_qp_offset
        E::Se(0),   // pps_cr_qp_offset
        E::U(1, 0), // pps_slice_chroma_qp_offsets_present_flag
        E::U(1, 0), // weighted_pred_flag
        E::U(1, 0), // weighted_bipred_flag
        E::U(1, 0), // transquant_bypass_enabled_flag
        E::U(1, 0), // tiles_enabled_flag
        E::U(1, 0), // entropy_coding_sync_enabled_flag
        E::U(1, 0), // pps_loop_filter_across_slices_enabled_flag
        E::U(1, 0), // deblocking_filter_control_present_flag
        E::U(1, 0), // pps_scaling_list_data_present_flag
        E::U(1, 0), // lists_modification_present_flag
        E::Ue(0),   // log2_parallel_merge_level_minus2
        E::U(1, 0), // slice_segment_header_extension_present_flag
    ];
    syntax.extend(extension_syntax(extensions));
    unit(NaluType::PpsNut, &syntax)
}

fn parse_sps(sps_unit: &[u8]) -> Result<Sps, String> {
    let mut parser = Parser::default();
    let nalu = Nalu::next(&mut Cursor::new(sps_unit)).expect("the SPS");
    parser.parse_sps(&nalu).cloned()
}

fn parse_pps(sps_unit: &[u8], pps_unit: &[u8]) -> Result<Pps, String> {
    let mut parser = Parser::default();
    let sps = Nalu::next(&mut Cursor::new(sps_unit)).expect("the SPS");
    parser.parse_sps(&sps).expect("the SPS parses");
    let pps = Nalu::next(&mut Cursor::new(pps_unit)).expect("the PPS");
    parser.parse_pps(&pps).cloned()
}

/// The syntax of an SPS screen content coding extension with palette mode.
fn sps_palette_syntax(
    palette_max_size: u32,
    delta_palette_max_predictor_size: u32,
    initializers: Option<(u32, &[E])>,
) -> Vec<E> {
    let mut syntax = vec![
        E::U(1, 0),                              // sps_curr_pic_ref_enabled_flag
        E::U(1, 1),                              // palette_mode_enabled_flag
        E::Ue(palette_max_size),                 // palette_max_size
        E::Ue(delta_palette_max_predictor_size), // delta_palette_max_predictor_size
        E::U(1, initializers.is_some().into()),  // sps_palette_predictor_initializers_present_flag
    ];
    if let Some((num_minus1, entries)) = initializers {
        syntax.push(E::Ue(num_minus1)); // sps_num_palette_predictor_initializers_minus1
        syntax.extend_from_slice(entries); // sps_palette_predictor_initializer[ comp ][ i ]
    }
    syntax.extend([
        E::U(2, 0), // motion_vector_resolution_control_idc
        E::U(1, 0), // intra_boundary_filtering_disabled_flag
    ]);
    syntax
}

/// The SPS range extension follows sps_extension_4bits: the parser read it
/// from the flags after sps_range_extension_flag and refused this SPS as
/// multilayer, and the synthesizer wrote it before them.
#[test]
fn the_sps_range_extension_follows_the_extension_flags() {
    let range = [
        E::U(1, 1), // transform_skip_rotation_enabled_flag
        E::U(1, 0), // transform_skip_context_enabled_flag
        E::U(1, 1), // implicit_rdpcm_enabled_flag
        E::U(1, 0), // explicit_rdpcm_enabled_flag
        E::U(1, 0), // extended_precision_processing_flag
        E::U(1, 0), // intra_smoothing_disabled_flag
        E::U(1, 0), // high_precision_offsets_enabled_flag
        E::U(1, 1), // persistent_rice_adaptation_enabled_flag
        E::U(1, 1), // cabac_bypass_alignment_enabled_flag
    ];
    let unit = sps_unit((0, 0), Some(&Extensions { range: Some(&range), ..Default::default() }));
    let sps = parse_sps(&unit).expect("the SPS parses");
    assert!(sps.extension_present_flag && sps.range_extension_flag && !sps.scc_extension_flag);
    assert_eq!(
        sps.range_extension,
        SpsRangeExtension {
            transform_skip_rotation_enabled_flag: true,
            implicit_rdpcm_enabled_flag: true,
            persistent_rice_adaptation_enabled_flag: true,
            cabac_bypass_alignment_enabled_flag: true,
            ..Default::default()
        }
    );

    let mut written = Vec::new();
    Synthesizer::<'_, Sps, _>::synthesize(&sps, &mut written, true).expect("the SPS is written");
    assert_eq!(written, unit);
}

/// The PPS range extension follows pps_extension_4bits: the parser read it
/// from the flags after pps_range_extension_flag, and the synthesizer wrote it
/// before them.
#[test]
fn the_pps_range_extension_follows_the_extension_flags() {
    let range = [
        E::U(1, 1), // cross_component_prediction_enabled_flag
        E::U(1, 1), // chroma_qp_offset_list_enabled_flag
        E::Ue(1),   // diff_cu_chroma_qp_offset_depth
        E::Ue(1),   // chroma_qp_offset_list_len_minus1
        E::Se(-3),  // cb_qp_offset_list[ 0 ]
        E::Se(4),   // cr_qp_offset_list[ 0 ]
        E::Se(5),   // cb_qp_offset_list[ 1 ]
        E::Se(-6),  // cr_qp_offset_list[ 1 ]
        E::Ue(2),   // log2_sao_offset_scale_luma
        E::Ue(1),   // log2_sao_offset_scale_chroma
    ];
    let sps_unit = sps_unit((4, 4), None);
    let unit = pps_unit(Some(&Extensions { range: Some(&range), ..Default::default() }));
    let pps = parse_pps(&sps_unit, &unit).expect("the PPS parses");
    assert!(pps.extension_present_flag && pps.range_extension_flag && !pps.scc_extension_flag);
    let rext = &pps.range_extension;
    assert!(rext.cross_component_prediction_enabled_flag);
    assert!(rext.chroma_qp_offset_list_enabled_flag);
    assert_eq!(rext.diff_cu_chroma_qp_offset_depth, 1);
    assert_eq!(rext.chroma_qp_offset_list_len_minus1, 1);
    assert_eq!(rext.cb_qp_offset_list[..2], [-3, 5]);
    assert_eq!(rext.cr_qp_offset_list[..2], [4, -6]);
    assert_eq!((rext.log2_sao_offset_scale_luma, rext.log2_sao_offset_scale_chroma), (2, 1));

    let mut written = Vec::new();
    Synthesizer::<'_, Pps, _>::synthesize(&pps, &mut written, true).expect("the PPS is written");
    assert_eq!(written, unit);
}

/// An SPS multilayer extension is one flag, between the range extension and the
/// screen content coding extension, both of which are read as without it.
#[test]
fn the_sps_multilayer_extension_is_stepped_over() {
    let range = [E::U(9, 0b1_0000_0001)]; // the first and last of its nine flags
    let scc = sps_palette_syntax(31, 17, None);
    let sps = |multilayer: Option<&[E]>| {
        let extensions = Extensions { range: Some(&range), multilayer, scc: Some(&scc) };
        parse_sps(&sps_unit((0, 0), Some(&extensions))).expect("the SPS parses")
    };
    let without = sps(None);
    assert!(without.range_extension.cabac_bypass_alignment_enabled_flag);
    assert_eq!(without.scc_extension.palette_max_size, 31);
    for inter_view_mv_vert_constraint_flag in [0, 1] {
        assert_eq!(sps(Some(&[E::U(1, inter_view_mv_vert_constraint_flag)])), without);
    }
}

/// A PPS multilayer extension leaves the PPS as without it, its range extension
/// read before it. Its length isn't known without its colour mapping table's,
/// so a PPS with a screen content coding extension after it, which no
/// multilayer profile allows, is refused.
#[test]
fn the_pps_multilayer_extension_is_stepped_over() {
    let range = [
        E::U(1, 1), // cross_component_prediction_enabled_flag
        E::U(1, 0), // chroma_qp_offset_list_enabled_flag
        E::Ue(0),   // log2_sao_offset_scale_luma
        E::Ue(0),   // log2_sao_offset_scale_chroma
    ];
    let multilayer = [
        E::U(1, 1), // poc_reset_info_present_flag
        E::U(1, 0), // pps_infer_scaling_list_flag
        E::Ue(1),   // num_ref_loc_offsets
        E::U(6, 1), // ref_loc_offset_layer_id[ 0 ]
        E::U(1, 1), // scaled_ref_layer_offset_present_flag[ 0 ]
        E::Se(-8),  // scaled_ref_layer_left_offset[ 1 ]
        E::Se(8),   // scaled_ref_layer_top_offset[ 1 ]
        E::Se(-8),  // scaled_ref_layer_right_offset[ 1 ]
        E::Se(8),   // scaled_ref_layer_bottom_offset[ 1 ]
        E::U(1, 0), // ref_region_offset_present_flag[ 0 ]
        E::U(1, 0), // resample_phase_set_present_flag[ 0 ]
        E::U(1, 0), // colour_mapping_enabled_flag
    ];
    let scc = [
        E::U(1, 0), // pps_curr_pic_ref_enabled_flag
        E::U(1, 0), // residual_adaptive_colour_transform_enabled_flag
        E::U(1, 0), // pps_palette_predictor_initializers_present_flag
    ];
    let sps_unit = sps_unit((0, 0), None);
    let pps = |multilayer, scc| {
        let extensions = Extensions { range: Some(&range), multilayer, scc };
        parse_pps(&sps_unit, &pps_unit(Some(&extensions)))
    };
    let without = pps(None, None).expect("the PPS without it");
    assert!(without.range_extension.cross_component_prediction_enabled_flag);
    assert_eq!(pps(Some(&multilayer), None), Ok(without));

    assert!(pps(None, Some(&scc)).is_ok());
    assert!(pps(Some(&multilayer), Some(&scc)).is_err());
}

/// log2_sao_offset_scale_luma and log2_sao_offset_scale_chroma are at most
/// Max(0, BitDepthY - 10) and Max(0, BitDepthC - 10) (7.4.3.3.2): the parser's
/// bound underflowed for an 8-bit stream and took the luma bound for chroma.
#[test]
fn pps_sao_offset_scales_are_bounded_by_their_component_s_bit_depth() {
    let pps = |log2_sao_offset_scale_luma, log2_sao_offset_scale_chroma| {
        let range = [
            E::U(1, 0),                          // cross_component_prediction_enabled_flag
            E::U(1, 0),                          // chroma_qp_offset_list_enabled_flag
            E::Ue(log2_sao_offset_scale_luma),   // log2_sao_offset_scale_luma
            E::Ue(log2_sao_offset_scale_chroma), // log2_sao_offset_scale_chroma
        ];
        pps_unit(Some(&Extensions { range: Some(&range), ..Default::default() }))
    };

    let eight_bit = sps_unit((0, 0), None);
    assert!(parse_pps(&eight_bit, &pps(0, 0)).is_ok());
    assert!(parse_pps(&eight_bit, &pps(1, 0)).is_err());
    assert!(parse_pps(&eight_bit, &pps(0, 1)).is_err());

    // 12-bit luma, 8-bit chroma.
    let mixed = sps_unit((4, 0), None);
    assert!(parse_pps(&mixed, &pps(2, 0)).is_ok());
    assert!(parse_pps(&mixed, &pps(3, 0)).is_err());
    assert!(parse_pps(&mixed, &pps(2, 1)).is_err());
}

/// An SPS palette of size 0 states no predictor initializers: their count's
/// bound, PaletteMaxPredictorSize - 1, underflowed, and in a release build
/// indexed entries past the 128 the SPS holds.
#[test]
fn an_sps_palette_of_size_0_states_no_predictor_initializers() {
    let entries = [E::U(8, 7); 3];
    let scc = sps_palette_syntax(0, 0, Some((0, &entries)));
    let unit = sps_unit((0, 0), Some(&Extensions { scc: Some(&scc), ..Default::default() }));
    assert!(parse_sps(&unit).is_err());

    let scc = sps_palette_syntax(0, 0, None);
    let unit = sps_unit((0, 0), Some(&Extensions { scc: Some(&scc), ..Default::default() }));
    let sps = parse_sps(&unit).expect("a palette of size 0 without initializers parses");
    assert!(sps.scc_extension.palette_mode_enabled_flag);
    assert!(!sps.scc_extension.palette_predictor_initializers_present_flag);
}

/// An SPS states at most PaletteMaxPredictorSize predictor initializers, at
/// most 128.
#[test]
fn sps_palette_predictor_initializers_number_at_most_palette_max_predictor_size() {
    let sps = |palette_max_size, delta_palette_max_predictor_size, num_minus1: u32| {
        let entries: Vec<E> = (0..3 * (num_minus1 + 1)).map(|i| E::U(8, i % 256)).collect();
        let scc = sps_palette_syntax(
            palette_max_size,
            delta_palette_max_predictor_size,
            Some((num_minus1, &entries)),
        );
        parse_sps(&sps_unit((0, 0), Some(&Extensions { scc: Some(&scc), ..Default::default() })))
    };

    let parsed = sps(64, 64, 127).expect("128 initializers for a predictor of 128");
    let scc = &parsed.scc_extension;
    assert_eq!(scc.num_palette_predictor_initializer_minus1, 127);
    assert_eq!(scc.palette_predictor_initializer[0][127], 127);
    assert_eq!(scc.palette_predictor_initializer[1][0], 128);
    assert_eq!(scc.palette_predictor_initializer[2][127], 383 % 256);
    assert!(sps(64, 64, 128).is_err());
    assert!(sps(4, 2, 5).is_ok());
    assert!(sps(4, 2, 6).is_err());
}

/// A PPS's predictor initializers are as wide as the SPS's bit depths, here 10
/// and 14 bits: the parser kept them in 8 bits and refused any larger value.
#[test]
fn pps_palette_predictor_initializers_keep_entries_wider_than_8_bits() {
    for bit_depth_minus8 in [2u32, 6] {
        let max = (1u32 << (bit_depth_minus8 + 8)) - 1;
        let values = [[max, 512, 3], [max - 1, 0, 777], [256, 255, 1]];

        let sps_scc = sps_palette_syntax(4, 4, None);
        let sps_unit = sps_unit(
            (bit_depth_minus8, bit_depth_minus8),
            Some(&Extensions { scc: Some(&sps_scc), ..Default::default() }),
        );

        let mut pps_scc = vec![
            E::U(1, 0),              // pps_curr_pic_ref_enabled_flag
            E::U(1, 0),              // residual_adaptive_colour_transform_enabled_flag
            E::U(1, 1),              // pps_palette_predictor_initializers_present_flag
            E::Ue(3),                // pps_num_palette_predictor_initializers
            E::U(1, 0),              // monochrome_palette_flag
            E::Ue(bit_depth_minus8), // luma_bit_depth_entry_minus8
            E::Ue(bit_depth_minus8), // chroma_bit_depth_entry_minus8
        ];
        for component in values {
            for value in component {
                // pps_palette_predictor_initializer[ comp ][ i ]
                pps_scc.push(E::U(bit_depth_minus8 as usize + 8, value));
            }
        }
        let pps_unit = pps_unit(Some(&Extensions { scc: Some(&pps_scc), ..Default::default() }));

        let pps = parse_pps(&sps_unit, &pps_unit).expect("the PPS parses");
        let scc = &pps.scc_extension;
        assert_eq!(scc.num_palette_predictor_initializers, 3);
        for (comp, component) in values.iter().enumerate() {
            let parsed: Vec<u32> =
                scc.palette_predictor_initializer[comp][..3].iter().map(|&v| v.into()).collect();
            assert_eq!(parsed, component, "component {comp} at {} bits", bit_depth_minus8 + 8);
        }
    }
}
