// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! A PPS's tiles: 20 tile columns and 22 tile rows, the most Table A.8 allows
//! (level 6 and up), parse with explicit and with uniform spacing, where the
//! parser indexed past its arrays; more are refused, as are tile sizes that
//! leave a later tile no CTB, which underflowed. The last tile's size is
//! implied, not stored, and the synthesizer writes what the parser takes.

use std::io::Cursor;

use super::Level;
use super::Nalu;
use super::NaluType;
use super::Parser;
use super::Pps;
use super::ProfileTierLevel;
use super::Sps;
use crate::codec::h264::nalu_writer::NaluWriter;
use crate::codec::h265::synthesizer::Synthesizer;

/// The picture's size in 16 x 16 CTBs: room for more than 20 tile columns and
/// 22 tile rows.
const WIDTH_IN_CTBS: u32 = 24;
const HEIGHT_IN_CTBS: u32 = 26;

/// The tile syntax of a test PPS.
struct Tiles<'a> {
    num_tile_columns_minus1: u32,
    num_tile_rows_minus1: u32,
    /// `column_width_minus1` and `row_height_minus1`, or `None` for uniform
    /// spacing.
    explicit: Option<(&'a [u32], &'a [u32])>,
}

/// A Main SPS at level 6 for a 384 x 416 picture (4:2:0, 8-bit, CTB 16),
/// written by the synthesizer.
fn sps_unit() -> Vec<u8> {
    let mut compat = [false; 32];
    compat[1] = true;
    let mut max_dec_pic_buffering_minus1 = [0u8; 7];
    max_dec_pic_buffering_minus1[0] = 4;
    let sps = Sps {
        profile_tier_level: ProfileTierLevel {
            general_profile_idc: 1,
            general_profile_compatibility_flag: compat,
            general_progressive_source_flag: true,
            general_frame_only_constraint_flag: true,
            general_level_idc: Level::L6,
            ..Default::default()
        },
        chroma_format_idc: 1,
        pic_width_in_luma_samples: (WIDTH_IN_CTBS * 16) as u16,
        pic_height_in_luma_samples: (HEIGHT_IN_CTBS * 16) as u16,
        log2_max_pic_order_cnt_lsb_minus4: 4,
        sub_layer_ordering_info_present_flag: true,
        max_dec_pic_buffering_minus1,
        log2_diff_max_min_luma_coding_block_size: 1,
        log2_diff_max_min_luma_transform_block_size: 2,
        ..Default::default()
    };
    let mut unit = Vec::new();
    Synthesizer::<'_, Sps, _>::synthesize(&sps, &mut unit, true).expect("the SPS is written");
    unit
}

/// PPS 0 of SPS 0 with `tiles`, written bit by bit: the synthesizer writes no
/// more tiles than the parser takes.
fn pps_unit(tiles: &Tiles) -> Vec<u8> {
    let mut unit = Vec::new();
    let mut w = NaluWriter::new(&mut unit, true);
    w.write_header_hevc(NaluType::PpsNut as u8, 0, 1).unwrap();
    w.write_ue(0u32).unwrap(); // pps_pic_parameter_set_id
    w.write_ue(0u32).unwrap(); // pps_seq_parameter_set_id
    w.write_u(1, 0u32).unwrap(); // dependent_slice_segments_enabled_flag
    w.write_u(1, 0u32).unwrap(); // output_flag_present_flag
    w.write_u(3, 0u32).unwrap(); // num_extra_slice_header_bits
    w.write_u(1, 0u32).unwrap(); // sign_data_hiding_enabled_flag
    w.write_u(1, 0u32).unwrap(); // cabac_init_present_flag
    w.write_ue(0u32).unwrap(); // num_ref_idx_l0_default_active_minus1
    w.write_ue(0u32).unwrap(); // num_ref_idx_l1_default_active_minus1
    w.write_se(0).unwrap(); // init_qp_minus26
    w.write_u(1, 0u32).unwrap(); // constrained_intra_pred_flag
    w.write_u(1, 0u32).unwrap(); // transform_skip_enabled_flag
    w.write_u(1, 0u32).unwrap(); // cu_qp_delta_enabled_flag
    w.write_se(0).unwrap(); // pps_cb_qp_offset
    w.write_se(0).unwrap(); // pps_cr_qp_offset
    w.write_u(1, 0u32).unwrap(); // pps_slice_chroma_qp_offsets_present_flag
    w.write_u(1, 0u32).unwrap(); // weighted_pred_flag
    w.write_u(1, 0u32).unwrap(); // weighted_bipred_flag
    w.write_u(1, 0u32).unwrap(); // transquant_bypass_enabled_flag
    w.write_u(1, 1u32).unwrap(); // tiles_enabled_flag
    w.write_u(1, 0u32).unwrap(); // entropy_coding_sync_enabled_flag
    w.write_ue(tiles.num_tile_columns_minus1).unwrap();
    w.write_ue(tiles.num_tile_rows_minus1).unwrap();
    w.write_u(1, tiles.explicit.is_none()).unwrap(); // uniform_spacing_flag
    if let Some((column_width_minus1, row_height_minus1)) = tiles.explicit {
        for &width_minus1 in column_width_minus1 {
            w.write_ue(width_minus1).unwrap();
        }
        for &height_minus1 in row_height_minus1 {
            w.write_ue(height_minus1).unwrap();
        }
    }
    w.write_u(1, 1u32).unwrap(); // loop_filter_across_tiles_enabled_flag
    w.write_u(1, 0u32).unwrap(); // pps_loop_filter_across_slices_enabled_flag
    w.write_u(1, 0u32).unwrap(); // deblocking_filter_control_present_flag
    w.write_u(1, 0u32).unwrap(); // pps_scaling_list_data_present_flag
    w.write_u(1, 0u32).unwrap(); // lists_modification_present_flag
    w.write_ue(0u32).unwrap(); // log2_parallel_merge_level_minus2
    w.write_u(1, 0u32).unwrap(); // slice_segment_header_extension_present_flag
    w.write_u(1, 0u32).unwrap(); // pps_extension_present_flag
    w.write_u(1, 1u32).unwrap(); // rbsp_stop_one_bit
    w.flush_padded().unwrap();
    drop(w);
    unit
}

/// Parses `pps_unit` against the test SPS.
fn parse_pps(pps_unit: &[u8]) -> Result<Pps, String> {
    let mut parser = Parser::default();
    let sps_unit = sps_unit();
    let sps = Nalu::next(&mut Cursor::new(sps_unit.as_slice())).expect("the SPS");
    let sps = parser.parse_sps(&sps).expect("the SPS parses");
    assert_eq!(
        (sps.pic_width_in_ctbs_y, sps.pic_height_in_ctbs_y),
        (WIDTH_IN_CTBS, HEIGHT_IN_CTBS)
    );
    let pps = Nalu::next(&mut Cursor::new(pps_unit)).expect("the PPS");
    parser.parse_pps(&pps).cloned()
}

/// Writes `pps` with the synthesizer and parses it back.
fn round_trip(pps: &Pps) -> Pps {
    let mut unit = Vec::new();
    Synthesizer::<'_, Pps, _>::synthesize(pps, &mut unit, true).expect("the PPS is written");
    parse_pps(&unit).expect("the written PPS parses")
}

/// One CTB per tile but the last: every column and row stated, the last
/// implied.
#[test]
fn twenty_tile_columns_and_twenty_two_tile_rows_parse_with_explicit_sizes() {
    let pps = parse_pps(&pps_unit(&Tiles {
        num_tile_columns_minus1: 19,
        num_tile_rows_minus1: 21,
        explicit: Some((&[0; 19], &[0; 21])),
    }))
    .expect("a 20 x 22 tile grid parses");
    assert_eq!((pps.num_tile_columns_minus1, pps.num_tile_rows_minus1), (19, 21));
    assert!(!pps.uniform_spacing_flag);
    assert_eq!(pps.column_width_minus1, [0; 19]);
    assert_eq!(pps.row_height_minus1, [0; 21]);
    assert_eq!(round_trip(&pps), pps);
}

#[test]
fn twenty_tile_columns_and_twenty_two_tile_rows_parse_uniformly_spaced() {
    let pps = parse_pps(&pps_unit(&Tiles {
        num_tile_columns_minus1: 19,
        num_tile_rows_minus1: 21,
        explicit: None,
    }))
    .expect("a 20 x 22 tile grid parses");
    assert_eq!((pps.num_tile_columns_minus1, pps.num_tile_rows_minus1), (19, 21));
    assert!(pps.uniform_spacing_flag);
    // 24 CTBs in 20 columns: the 5th, 10th, 15th and last 2 wide. 26 CTBs in
    // 22 rows: the 6th, 11th, 17th and last 2 tall.
    let column_width_minus1: [u32; 19] =
        std::array::from_fn(|i| u32::from([4, 9, 14].contains(&i)));
    let row_height_minus1: [u32; 21] = std::array::from_fn(|i| u32::from([5, 10, 16].contains(&i)));
    assert_eq!(pps.column_width_minus1, column_width_minus1);
    assert_eq!(pps.row_height_minus1, row_height_minus1);
    assert_eq!(round_trip(&pps), pps);
}

/// Uniform spacing derives the sizes of the tiles before the last (6-3, 6-4);
/// the last one's is the rest of the picture, and is not stored.
#[test]
fn uniform_spacing_derives_every_tile_size_but_the_last() {
    let pps = parse_pps(&pps_unit(&Tiles {
        num_tile_columns_minus1: 4,
        num_tile_rows_minus1: 2,
        explicit: None,
    }))
    .expect("a 5 x 3 tile grid parses");
    // 24 CTBs in 5 columns: 4, 5, 5, 5, 5. 26 CTBs in 3 rows: 8, 9, 9.
    let mut column_width_minus1 = [0; 19];
    column_width_minus1[..4].copy_from_slice(&[3, 4, 4, 4]);
    let mut row_height_minus1 = [0; 21];
    row_height_minus1[..2].copy_from_slice(&[7, 8]);
    assert_eq!(pps.column_width_minus1, column_width_minus1);
    assert_eq!(pps.row_height_minus1, row_height_minus1);
}

#[test]
fn more_than_twenty_tile_columns_or_twenty_two_tile_rows_are_refused() {
    let (widths_minus1, heights_minus1) = ([0; 20], [0; 22]);
    for (num_tile_columns_minus1, num_tile_rows_minus1) in [(20, 0), (0, 22), (20, 21), (19, 22)] {
        for explicit in [false, true] {
            let explicit = explicit.then(|| {
                (
                    &widths_minus1[..num_tile_columns_minus1 as usize],
                    &heights_minus1[..num_tile_rows_minus1 as usize],
                )
            });
            let unit = pps_unit(&Tiles { num_tile_columns_minus1, num_tile_rows_minus1, explicit });
            assert!(
                parse_pps(&unit).is_err(),
                "{} x {} tiles, explicit: {}",
                num_tile_columns_minus1 + 1,
                num_tile_rows_minus1 + 1,
                explicit.is_some()
            );
        }
    }
}

/// Each tile, the last included, is at least one CTB wide and tall: sizes
/// that use every CTB a later tile needs are refused, the largest that leave
/// one each parse.
#[test]
fn tile_sizes_that_leave_a_later_tile_no_ctb_are_refused() {
    let parse = |column_width_minus1: &[u32], row_height_minus1: &[u32]| {
        parse_pps(&pps_unit(&Tiles {
            num_tile_columns_minus1: column_width_minus1.len() as u32,
            num_tile_rows_minus1: row_height_minus1.len() as u32,
            explicit: Some((column_width_minus1, row_height_minus1)),
        }))
    };

    // 24 CTBs in 3 columns, 26 in 3 rows.
    let pps = parse(&[21, 0], &[23, 0]).expect("one CTB left for each later tile");
    assert_eq!(pps.column_width_minus1[..3], [21, 0, 0]);
    assert_eq!(pps.row_height_minus1[..3], [23, 0, 0]);
    assert_eq!(round_trip(&pps), pps);

    // The first tile leaves the second one CTB and the last none; the second
    // then has none to take.
    assert!(parse(&[22, 0], &[0, 0]).is_err());
    assert!(parse(&[0, 0], &[24, 0]).is_err());
    // The tiles before the last take the picture's size between them.
    assert!(parse(&[11, 11], &[0, 0]).is_err());
    assert!(parse(&[0, 0], &[12, 12]).is_err());
    // Larger than the picture.
    assert!(parse(&[40, 0], &[0, 0]).is_err());
}

/// The synthesizer refuses the tile grids the parser refuses, where it indexed
/// past its arrays for explicit sizes.
#[test]
fn the_synthesizer_writes_no_more_tiles_than_the_parser_takes() {
    let mut pps = parse_pps(&pps_unit(&Tiles {
        num_tile_columns_minus1: 19,
        num_tile_rows_minus1: 21,
        explicit: Some((&[0; 19], &[0; 21])),
    }))
    .expect("a 20 x 22 tile grid parses");
    for (num_tile_columns_minus1, num_tile_rows_minus1) in [(20, 21), (19, 22)] {
        pps.num_tile_columns_minus1 = num_tile_columns_minus1;
        pps.num_tile_rows_minus1 = num_tile_rows_minus1;
        for uniform_spacing_flag in [false, true] {
            pps.uniform_spacing_flag = uniform_spacing_flag;
            let mut unit = Vec::new();
            assert!(Synthesizer::<'_, Pps, _>::synthesize(&pps, &mut unit, true).is_err());
        }
    }
}
