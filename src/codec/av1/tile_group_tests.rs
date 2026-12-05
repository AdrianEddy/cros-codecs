// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! A tile group's tiles: tg_start and tg_end stay within the frame's tiles and
//! continue the tile group before them, where `tile_bits` bits could state a
//! tile past the frame's and index MiRowStarts past its end; tile sizes stay
//! within the tile group, where they overflowed and underflowed; a tile's
//! column bounds are its column's, where they were read from MiRowStarts.
//! Tile info with more than 64 tile columns or rows is refused, where explicit
//! sizes indexed past the parser's arrays.

use std::borrow::Cow;
use std::rc::Rc;

use super::Obu;
use super::ObuHeader;
use super::ObuType;
use super::Parser;
use super::SequenceHeaderObu;
use super::TileInfo;
use crate::bitstream_utils::BitWriter;
use crate::codec::av1::reader::Reader;

/// `fields`, each `(bits, value)`, MSB first, the last byte completed with
/// zero bits.
fn bits(fields: &[(usize, u32)]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut w = BitWriter::new(&mut out);
    for &(bits, value) in fields {
        w.write_f(bits, value).unwrap();
    }
    w.flush().unwrap();
    drop(w);
    out
}

/// A parser with a sequence header of 64 x 64 superblocks, for a frame of
/// `mi_cols` x `mi_rows` mode info units.
fn parser_for_frame(mi_cols: u32, mi_rows: u32) -> Parser {
    Parser {
        sequence_header: Some(Rc::new(SequenceHeaderObu::default())),
        mi_cols,
        mi_rows,
        ..Default::default()
    }
}

/// A parser in the frame header of a `mi_cols` x `mi_rows` frame, whose
/// `tile_info()` is `tile_info`.
fn parser_in_frame(mi_cols: u32, mi_rows: u32, tile_info: &[u8]) -> Parser {
    let mut parser = parser_for_frame(mi_cols, mi_rows);
    parser
        .parse_tile_info(&mut Reader::new(tile_info), &mut TileInfo::default())
        .expect("the tile info parses");
    parser.seen_frame_header = true;
    parser
}

/// 3 x 33 uniformly spaced tiles of a 192 x 4160 frame (3 x 65 superblocks),
/// stated in 8 bits, with 1-byte tile sizes.
fn parser_in_3_by_33_tiles() -> Parser {
    let tile_info = bits(&[
        (1, 1), // uniform_tile_spacing_flag
        (1, 1), // increment_tile_cols_log2
        (1, 1), // increment_tile_cols_log2, TileColsLog2 2
        (1, 1), // increment_tile_rows_log2
        (1, 1),
        (1, 1),
        (1, 1),
        (1, 1),
        (1, 1), // increment_tile_rows_log2, TileRowsLog2 6
        (8, 0), // context_update_tile_id
        (2, 0), // tile_size_bytes_minus_1
    ]);
    let parser = parser_in_frame(48, 1040, &tile_info);
    assert_eq!((parser.tile_cols, parser.tile_rows), (3, 33));
    assert_eq!((parser.tile_cols_log2, parser.tile_rows_log2), (2, 6));
    parser
}

/// 2 x 2 uniformly spaced tiles of a 192 x 128 frame (3 x 2 superblocks),
/// stated in 2 bits, with `tile_size_bytes`-byte tile sizes: the columns 32
/// and 16 mode info units wide, the rows 16 tall.
fn parser_in_2_by_2_tiles(tile_size_bytes: u32) -> Parser {
    let tile_info = bits(&[
        (1, 1),                   // uniform_tile_spacing_flag
        (1, 1),                   // increment_tile_cols_log2
        (1, 0),                   // increment_tile_cols_log2, TileColsLog2 1
        (1, 1),                   // increment_tile_rows_log2, TileRowsLog2 1
        (2, 0),                   // context_update_tile_id
        (2, tile_size_bytes - 1), // tile_size_bytes_minus_1
    ]);
    let parser = parser_in_frame(48, 32, &tile_info);
    assert_eq!((parser.tile_cols, parser.tile_rows), (2, 2));
    assert_eq!(parser.tile_size_bytes, tile_size_bytes);
    parser
}

/// A tile group OBU stating its tiles, `tg_start` to `tg_end` in `tile_bits`
/// bits, followed by `tiles`.
fn tile_group(tile_bits: usize, tg_start: u32, tg_end: u32, tiles: &[u8]) -> Obu<'static> {
    let mut data = bits(&[
        (1, 1), // tile_start_and_end_present_flag
        (tile_bits, tg_start),
        (tile_bits, tg_end),
    ]);
    data.extend_from_slice(tiles);
    Obu {
        header: ObuHeader { obu_type: ObuType::TileGroup, ..Default::default() },
        bytes_used: data.len(),
        data: Cow::Owned(data),
    }
}

/// `count` one-byte tiles, each but the last after its 1-byte
/// `tile_size_minus_1`.
fn one_byte_tiles(count: usize) -> Vec<u8> {
    let mut tiles = [0x00, 0xa5].repeat(count - 1);
    tiles.push(0xa5);
    tiles
}

/// The frame has 99 tiles, and 8 bits state as many as 256: a 100th tile is
/// refused, as is the 256th, whose row is past MiRowStarts.
#[test]
fn a_tile_group_past_the_frame_s_tiles_is_refused() {
    let tg = parser_in_3_by_33_tiles()
        .parse_tile_group_obu(tile_group(8, 0, 98, &one_byte_tiles(99)))
        .expect("the frame's 99 tiles");
    assert_eq!(tg.tiles.len(), 99);
    let last = tg.tiles.last().unwrap();
    assert_eq!((last.tile_row, last.tile_col), (32, 2));
    assert_eq!((last.mi_row_start, last.mi_row_end), (1024, 1040));
    assert_eq!((last.mi_col_start, last.mi_col_end), (32, 48));

    for tg_end in [99, 255] {
        let tiles = one_byte_tiles(tg_end as usize + 1);
        let refused =
            parser_in_3_by_33_tiles().parse_tile_group_obu(tile_group(8, 0, tg_end, &tiles));
        assert!(refused.is_err(), "tiles 0 to {tg_end}");
    }
}

/// Each tile group starts at the tile after the one before it ended, and
/// after the frame's last tile, a tile group waits for the next frame header.
#[test]
fn tile_groups_continue_the_frame_s_tiles_in_order() {
    let mut parser = parser_in_2_by_2_tiles(1);
    let tg =
        parser.parse_tile_group_obu(tile_group(2, 0, 1, &one_byte_tiles(2))).expect("tiles 0, 1");
    assert_eq!(tg.tiles.len(), 2);

    for (tg_start, tg_end, num_tiles, what) in [
        (1, 3, 3, "tile 1 again"),
        (3, 3, 1, "tile 2 skipped"),
        (2, 1, 1, "tg_end before tg_start"),
    ] {
        let tiles = one_byte_tiles(num_tiles);
        let refused = parser.clone().parse_tile_group_obu(tile_group(2, tg_start, tg_end, &tiles));
        assert!(refused.is_err(), "{what}");
    }

    let tg =
        parser.parse_tile_group_obu(tile_group(2, 2, 3, &one_byte_tiles(2))).expect("tiles 2, 3");
    let tiles: Vec<_> = tg.tiles.iter().map(|t| (t.tile_row, t.tile_col)).collect();
    assert_eq!(tiles, [(1, 0), (1, 1)]);
    let refused = parser.parse_tile_group_obu(tile_group(2, 0, 3, &one_byte_tiles(4)));
    assert!(refused.is_err(), "a tile group after the frame's last tile");
}

/// A tile's mode info columns are MiColStarts' for its column, as its rows are
/// MiRowStarts' for its row.
#[test]
fn a_tile_s_bounds_are_its_row_s_and_its_column_s() {
    let tg = parser_in_2_by_2_tiles(1)
        .parse_tile_group_obu(tile_group(2, 0, 3, &one_byte_tiles(4)))
        .expect("the frame's 4 tiles");
    let bounds: Vec<_> = tg
        .tiles
        .iter()
        .map(|t| (t.mi_row_start, t.mi_row_end, t.mi_col_start, t.mi_col_end))
        .collect();
    assert_eq!(bounds, [(0, 16, 0, 32), (0, 16, 32, 48), (16, 32, 0, 32), (16, 32, 32, 48)]);
}

/// A tile and its size field are within the bytes left: a size one past them
/// is refused, where the bytes left underflowed, as is a tile_size_minus_1 of
/// 2^32 - 1, whose tile size overflowed.
#[test]
fn tile_sizes_past_the_tile_group_are_refused() {
    // Tile 0 after its 4-byte size, then the last tile: 3 bytes for both.
    let group = |tile_size_minus_1: u32| {
        let mut tiles = tile_size_minus_1.to_le_bytes().to_vec();
        tiles.extend_from_slice(&[0xa5; 3]);
        tile_group(2, 0, 1, &tiles)
    };

    let tg = parser_in_2_by_2_tiles(4).parse_tile_group_obu(group(1)).expect("2 bytes, then 1");
    let tiles: Vec<_> = tg.tiles.iter().map(|t| (t.tile_offset, t.tile_size)).collect();
    assert_eq!(tiles, [(5, 2), (7, 1)]);

    for tile_size_minus_1 in [3, u32::MAX] {
        let refused = parser_in_2_by_2_tiles(4).parse_tile_group_obu(group(tile_size_minus_1));
        assert!(refused.is_err(), "tile_size_minus_1 {tile_size_minus_1}");
    }
}

/// A frame has at most 64 tile columns and 64 tile rows (MAX_TILE_COLS,
/// MAX_TILE_ROWS): explicit sizes of one superblock each state 65 on a frame
/// 65 superblocks wide or tall, and are refused.
#[test]
fn tile_info_with_more_than_64_tile_columns_or_rows_is_refused() {
    // uniform_tile_spacing_flag 0, every width_in_sbs_minus_1 and
    // height_in_sbs_minus_1 0, context_update_tile_id 0,
    // tile_size_bytes_minus_1 0.
    let tile_info = [0u8; 256];
    let parse = |mi_cols, mi_rows| {
        let mut parser = parser_for_frame(mi_cols, mi_rows);
        parser
            .parse_tile_info(&mut Reader::new(&tile_info), &mut TileInfo::default())
            .map(|()| parser)
    };

    let parser = parse(64 * 16, 16).expect("64 tile columns");
    assert_eq!((parser.tile_cols, parser.tile_rows), (64, 1));
    let parser = parse(16, 64 * 16).expect("64 tile rows");
    assert_eq!((parser.tile_cols, parser.tile_rows), (1, 64));

    assert!(parse(65 * 16, 16).is_err(), "65 tile columns");
    assert!(parse(16, 65 * 16).is_err(), "65 tile rows");
}
