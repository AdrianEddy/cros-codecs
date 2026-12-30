// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! Clean-room Annex A level selection tables for H.264, H.265 (HEVC), and AV1.
//!
//! Derived directly from:
//! - ITU-T H.264 (06/2026), Annex A, Table A-1, Table A-2, clauses A.3.1 and A.3.2
//! - ITU-T H.265 (01/2026), Annex A, Tables A.8–A.10, clauses A.4.1 and A.4.2
//! - AOM AV1 Bitstream & Decoding Process Specification v1.0.0 with Errata 1, Annex A.3
//!
//! Always call these functions qualified through this module (`level::h264_level(..)`,
//! `level::h265_level(..)`, `level::av1_level(..)`).

use crate::codec::av1::parser as av1;
use crate::codec::h264::parser as h264;
use crate::codec::h265::parser as h265;
use crate::encoder::headers::ChromaFormat;
use crate::encoder::headers::HeaderError;

/// Inputs for level selection across H.264, HEVC, and AV1.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct LevelInput {
    /// Coded picture size `(width, height)` for H.264 / HEVC, or frame size for AV1.
    pub coded: (u32, u32),
    /// Exact frame rate `(num, den)`.
    pub frame_rate: (u32, u32),
    /// Peak bit rate in bits per second, or `None` for constant QP / CRF (size and frame rate
    /// decide the level alone, in Main tier).
    pub peak_bit_rate: Option<u64>,
    /// Maximum reference pictures (H.264: 1..=16, HEVC: 1..=15). Ignored for AV1.
    pub refs: u8,
    /// AV1 tile grid `(columns, rows)`. Ignored for H.264 and HEVC.
    pub tiles: (u32, u32),
}

/// Result of selecting the lowest conformant level and tier.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct LevelChoice<L> {
    pub level: L,
    pub high_tier: bool,
    /// Maximum bit rate (bits/s) of the chosen level and tier.
    pub max_bit_rate: u64,
    /// Coded picture buffer size (bits) of the chosen level and tier.
    pub max_buffer_bits: u64,
    /// Maximum bit rate (bits/s) of this level in High tier, or `None` if this level has no High
    /// tier.
    pub high_tier_bit_rate: Option<u64>,
}

// ============================================================================
// ITU-T H.264 Annex A (Table A-1, Table A-2, clauses A.3.1 & A.3.2)
// ============================================================================

struct H264LevelRow {
    level: h264::Level,
    max_mbps: u64,
    max_fs: u64,
    max_dpb_mbs: u64,
    max_br: u64,
    max_cpb: u64,
    max_fps: u64,
}

/// ITU-T H.264 Table A-1 (level 1b omitted: coded differently in Main vs High).
const H264_LEVELS: &[H264LevelRow] = &[
    H264LevelRow { level: h264::Level::L1,   max_mbps: 1_485,      max_fs: 99,      max_dpb_mbs: 396,     max_br: 64,      max_cpb: 175,     max_fps: 172 },
    H264LevelRow { level: h264::Level::L1_1, max_mbps: 3_000,      max_fs: 396,     max_dpb_mbs: 900,     max_br: 192,     max_cpb: 500,     max_fps: 172 },
    H264LevelRow { level: h264::Level::L1_2, max_mbps: 6_000,      max_fs: 396,     max_dpb_mbs: 2_376,   max_br: 384,     max_cpb: 1_000,   max_fps: 172 },
    H264LevelRow { level: h264::Level::L1_3, max_mbps: 11_880,     max_fs: 396,     max_dpb_mbs: 2_376,   max_br: 768,     max_cpb: 2_000,   max_fps: 172 },
    H264LevelRow { level: h264::Level::L2_0, max_mbps: 11_880,     max_fs: 396,     max_dpb_mbs: 2_376,   max_br: 2_000,   max_cpb: 2_000,   max_fps: 172 },
    H264LevelRow { level: h264::Level::L2_1, max_mbps: 19_800,     max_fs: 792,     max_dpb_mbs: 4_752,   max_br: 4_000,   max_cpb: 4_000,   max_fps: 172 },
    H264LevelRow { level: h264::Level::L2_2, max_mbps: 20_250,     max_fs: 1_620,   max_dpb_mbs: 8_100,   max_br: 4_000,   max_cpb: 4_000,   max_fps: 172 },
    H264LevelRow { level: h264::Level::L3,   max_mbps: 40_500,     max_fs: 1_620,   max_dpb_mbs: 8_100,   max_br: 10_000,  max_cpb: 10_000,  max_fps: 172 },
    H264LevelRow { level: h264::Level::L3_1, max_mbps: 108_000,    max_fs: 3_600,   max_dpb_mbs: 18_000,  max_br: 14_000,  max_cpb: 14_000,  max_fps: 172 },
    H264LevelRow { level: h264::Level::L3_2, max_mbps: 216_000,    max_fs: 5_120,   max_dpb_mbs: 20_480,  max_br: 20_000,  max_cpb: 20_000,  max_fps: 172 },
    H264LevelRow { level: h264::Level::L4,   max_mbps: 245_760,    max_fs: 8_192,   max_dpb_mbs: 32_768,  max_br: 20_000,  max_cpb: 25_000,  max_fps: 172 },
    H264LevelRow { level: h264::Level::L4_1, max_mbps: 245_760,    max_fs: 8_192,   max_dpb_mbs: 32_768,  max_br: 50_000,  max_cpb: 62_500,  max_fps: 172 },
    H264LevelRow { level: h264::Level::L4_2, max_mbps: 522_240,    max_fs: 8_704,   max_dpb_mbs: 34_816,  max_br: 50_000,  max_cpb: 62_500,  max_fps: 172 },
    H264LevelRow { level: h264::Level::L5,   max_mbps: 589_824,    max_fs: 22_080,  max_dpb_mbs: 110_400, max_br: 135_000, max_cpb: 135_000, max_fps: 172 },
    H264LevelRow { level: h264::Level::L5_1, max_mbps: 983_040,    max_fs: 36_864,  max_dpb_mbs: 184_320, max_br: 240_000, max_cpb: 240_000, max_fps: 172 },
    H264LevelRow { level: h264::Level::L5_2, max_mbps: 2_073_600,  max_fs: 36_864,  max_dpb_mbs: 184_320, max_br: 240_000, max_cpb: 240_000, max_fps: 172 },
    H264LevelRow { level: h264::Level::L6,   max_mbps: 4_177_920,  max_fs: 139_264, max_dpb_mbs: 696_320, max_br: 240_000, max_cpb: 240_000, max_fps: 300 },
    H264LevelRow { level: h264::Level::L6_1, max_mbps: 8_355_840,  max_fs: 139_264, max_dpb_mbs: 696_320, max_br: 480_000, max_cpb: 480_000, max_fps: 300 },
    H264LevelRow { level: h264::Level::L6_2, max_mbps: 16_711_680, max_fs: 139_264, max_dpb_mbs: 696_320, max_br: 800_000, max_cpb: 800_000, max_fps: 300 },
];

/// Returns ITU-T H.264 Table A-1 `MaxFS` for `level` (or `None` for unsupported level 1b).
pub(crate) fn h264_max_fs(level: h264::Level) -> Option<u64> {
    H264_LEVELS.iter().find(|r| r.level == level).map(|r| r.max_fs)
}

/// Returns ITU-T H.264 Annex A `MaxDpbFrames = min(MaxDpbMbs / (mb_w * mb_h), 16)` for `level`
/// and coded macroblock dimensions `(mb_w, mb_h)` (or `None` for level 1b or zero dimensions).
pub(crate) fn h264_max_dpb_frames(level: h264::Level, mb_w: u32, mb_h: u32) -> Option<u32> {
    let row = H264_LEVELS.iter().find(|r| r.level == level)?;
    let fs = u64::from(mb_w).checked_mul(u64::from(mb_h))?;
    if fs == 0 {
        return None;
    }
    Some((row.max_dpb_mbs / fs).min(16) as u32)
}

/// Selects the lowest conformant H.264 level from ITU-T H.264 Annex A Table A-1.
pub fn h264_level(i: &LevelInput, high_profile: bool) -> Option<LevelChoice<h264::Level>> {
    let (cw, ch) = i.coded;
    let (fps_num, fps_den) = i.frame_rate;
    if cw == 0 || ch == 0 || fps_num == 0 || fps_den == 0 {
        return None;
    }

    let w_mb = u128::from(cw.div_ceil(16));
    let h_mb = u128::from(ch.div_ceil(16));
    let fs = w_mb * h_mb;
    let w_sq = w_mb * w_mb;
    let h_sq = h_mb * h_mb;
    let num = u128::from(fps_num);
    let den = u128::from(fps_den);

    // Table A-2 cpbBrVclFactor: 1000 for Main, 1250 for High.
    let factor: u64 = if high_profile { 1_250 } else { 1_000 };

    for row in H264_LEVELS {
        let max_fs = u128::from(row.max_fs);
        if fs > max_fs || w_sq > 8 * max_fs || h_sq > 8 * max_fs {
            continue;
        }
        let max_dpb_frames = (u128::from(row.max_dpb_mbs) / fs).min(16);
        if u128::from(i.refs) > max_dpb_frames {
            continue;
        }
        if fs * num > u128::from(row.max_mbps) * den {
            continue;
        }
        if num > u128::from(row.max_fps) * den {
            continue;
        }
        let max_bit_rate = row.max_br * factor;
        if let Some(peak) = i.peak_bit_rate {
            if peak > max_bit_rate {
                continue;
            }
        }
        return Some(LevelChoice {
            level: row.level,
            high_tier: false,
            max_bit_rate,
            max_buffer_bits: row.max_cpb * factor,
            high_tier_bit_rate: None,
        });
    }

    None
}

// ============================================================================
// ITU-T H.265 (HEVC) Annex A (Tables A.8–A.10, clauses A.4.1 & A.4.2)
// ============================================================================

struct H265LevelRow {
    level: h265::Level,
    max_luma_ps: u64,
    max_luma_sr: u64,
    max_br_main: u64,
    max_br_high: Option<u64>,
    max_cpb_main: u64,
    max_cpb_high: Option<u64>,
}

/// ITU-T H.265 Tables A.8 and A.9 (levels 1 through 6.2).
const H265_LEVELS: &[H265LevelRow] = &[
    H265LevelRow { level: h265::Level::L1,   max_luma_ps: 36_864,     max_luma_sr: 552_960,       max_br_main: 128,     max_br_high: None,          max_cpb_main: 350,     max_cpb_high: None },
    H265LevelRow { level: h265::Level::L2,   max_luma_ps: 122_880,    max_luma_sr: 3_686_400,     max_br_main: 1_500,   max_br_high: None,          max_cpb_main: 1_500,   max_cpb_high: None },
    H265LevelRow { level: h265::Level::L2_1, max_luma_ps: 245_760,    max_luma_sr: 7_372_800,     max_br_main: 3_000,   max_br_high: None,          max_cpb_main: 3_000,   max_cpb_high: None },
    H265LevelRow { level: h265::Level::L3,   max_luma_ps: 552_960,    max_luma_sr: 16_588_800,    max_br_main: 6_000,   max_br_high: None,          max_cpb_main: 6_000,   max_cpb_high: None },
    H265LevelRow { level: h265::Level::L3_1, max_luma_ps: 983_040,    max_luma_sr: 33_177_600,    max_br_main: 10_000,  max_br_high: None,          max_cpb_main: 10_000,  max_cpb_high: None },
    H265LevelRow { level: h265::Level::L4,   max_luma_ps: 2_228_224,  max_luma_sr: 66_846_720,    max_br_main: 12_000,  max_br_high: Some(30_000),  max_cpb_main: 12_000,  max_cpb_high: Some(30_000) },
    H265LevelRow { level: h265::Level::L4_1, max_luma_ps: 2_228_224,  max_luma_sr: 133_693_440,   max_br_main: 20_000,  max_br_high: Some(50_000),  max_cpb_main: 20_000,  max_cpb_high: Some(50_000) },
    H265LevelRow { level: h265::Level::L5,   max_luma_ps: 8_912_896,  max_luma_sr: 267_386_880,   max_br_main: 25_000,  max_br_high: Some(100_000), max_cpb_main: 25_000,  max_cpb_high: Some(100_000) },
    H265LevelRow { level: h265::Level::L5_1, max_luma_ps: 8_912_896,  max_luma_sr: 534_773_760,   max_br_main: 40_000,  max_br_high: Some(160_000), max_cpb_main: 40_000,  max_cpb_high: Some(160_000) },
    H265LevelRow { level: h265::Level::L5_2, max_luma_ps: 8_912_896,  max_luma_sr: 1_069_547_520, max_br_main: 60_000,  max_br_high: Some(240_000), max_cpb_main: 60_000,  max_cpb_high: Some(240_000) },
    H265LevelRow { level: h265::Level::L6,   max_luma_ps: 35_651_584, max_luma_sr: 1_069_547_520, max_br_main: 60_000,  max_br_high: Some(240_000), max_cpb_main: 60_000,  max_cpb_high: Some(240_000) },
    H265LevelRow { level: h265::Level::L6_1, max_luma_ps: 35_651_584, max_luma_sr: 2_139_095_040, max_br_main: 120_000, max_br_high: Some(480_000), max_cpb_main: 120_000, max_cpb_high: Some(480_000) },
    H265LevelRow { level: h265::Level::L6_2, max_luma_ps: 35_651_584, max_luma_sr: 4_278_190_080, max_br_main: 240_000, max_br_high: Some(800_000), max_cpb_main: 240_000, max_cpb_high: Some(800_000) },
];

/// Returns ITU-T H.265 Table A.8 `MaxLumaPs` for `level`, or `None` for level 8.5.
pub(crate) fn h265_max_luma_ps(level: h265::Level) -> Option<u64> {
    Some(match level {
        h265::Level::L1 => 36_864,
        h265::Level::L2 => 122_880,
        h265::Level::L2_1 => 245_760,
        h265::Level::L3 => 552_960,
        h265::Level::L3_1 => 983_040,
        h265::Level::L4 | h265::Level::L4_1 => 2_228_224,
        h265::Level::L5 | h265::Level::L5_1 | h265::Level::L5_2 => 8_912_896,
        h265::Level::L6 | h265::Level::L6_1 | h265::Level::L6_2 => 35_651_584,
        h265::Level::L6_3 => 80_216_064,
        h265::Level::L7 | h265::Level::L7_1 | h265::Level::L7_2 => 142_606_336,
        h265::Level::L8_5 => return None,
    })
}

/// Returns ITU-T H.265 Annex A.4.2 Equation A-2 `MaxDpbSize` in pictures.
pub(crate) fn h265_max_dpb_size(
    level: h265::Level,
    profile: h265::Profile,
    pic_size_in_samples_y: u64,
) -> usize {
    let Some(max_luma_ps) = h265_max_luma_ps(level) else {
        return 16;
    };
    let profile_idc = profile as u8;
    let max_dpb_pic_buf: u64 = if (1..=5).contains(&profile_idc) { 6 } else { 7 };

    // Equation A-2.
    let max = if pic_size_in_samples_y <= (max_luma_ps >> 2) {
        (4 * max_dpb_pic_buf).min(16)
    } else if pic_size_in_samples_y <= (max_luma_ps >> 1) {
        (2 * max_dpb_pic_buf).min(16)
    } else if pic_size_in_samples_y <= ((3 * max_luma_ps) >> 2) {
        ((4 * max_dpb_pic_buf) / 3).min(16)
    } else {
        max_dpb_pic_buf
    };
    max as usize
}

/// Selects the lowest conformant HEVC level and tier (Main before High within a level) from
/// ITU-T H.265 Annex A Tables A.8–A.10.
pub fn h265_level(
    i: &LevelInput,
    profile: h265::Profile,
    chroma: ChromaFormat,
    bit_depth: u8,
    ctb_log2: u8,
) -> Option<LevelChoice<h265::Level>> {
    let (cw, ch) = i.coded;
    let (fps_num, fps_den) = i.frame_rate;
    if cw == 0 || ch == 0 || fps_num == 0 || fps_den == 0 {
        return None;
    }
    if !(4..=6).contains(&ctb_log2) {
        return None;
    }

    // Table A.10 CpbVclFactor * HbrFactor (HbrFactor = 1 when lower_bit_rate_constraint_flag = 1).
    let factor: u64 = match (profile, chroma, bit_depth) {
        (h265::Profile::Main, ChromaFormat::Yuv420, 8) => 1_000,
        (h265::Profile::Main10, ChromaFormat::Yuv420, 10) => 1_000,
        (h265::Profile::RangeExtensions, ChromaFormat::Yuv422, 8 | 10) => 1_667,
        (h265::Profile::RangeExtensions, ChromaFormat::Yuv444, 8) => 2_000,
        (h265::Profile::RangeExtensions, ChromaFormat::Yuv444, 10) => 2_500,
        _ => return None,
    };

    let w = u128::from(cw);
    let h = u128::from(ch);
    let ps = w * h;
    let w_sq = w * w;
    let h_sq = h * h;
    let num = u128::from(fps_num);
    let den = u128::from(fps_den);

    // Clause A.4.1: max picture rate is 300 fps at every level.
    if num > 300 * den {
        return None;
    }

    for row in H265_LEVELS {
        // Clause A.4.1: CTB size must be 32 or 64 from level 5 on.
        if row.level >= h265::Level::L5 && ctb_log2 < 5 {
            continue;
        }
        let max_ps = u128::from(row.max_luma_ps);
        if ps > max_ps || w_sq > 8 * max_ps || h_sq > 8 * max_ps {
            continue;
        }
        // Clause A.4.2 Eq. A-2: DPB holds refs + 1 current picture.
        if usize::from(i.refs) + 1 > h265_max_dpb_size(row.level, profile, ps as u64) {
            continue;
        }
        if ps * num > u128::from(row.max_luma_sr) * den {
            continue;
        }

        let main_br = row.max_br_main * factor;
        let main_cpb = row.max_cpb_main * factor;
        let high_br = row.max_br_high.map(|b| b * factor);
        let high_cpb = row.max_cpb_high.map(|c| c * factor);

        // Main tier before High within a level.
        if i.peak_bit_rate.is_none_or(|peak| peak <= main_br) {
            return Some(LevelChoice {
                level: row.level,
                high_tier: false,
                max_bit_rate: main_br,
                max_buffer_bits: main_cpb,
                high_tier_bit_rate: high_br,
            });
        }
        if let (Some(hb), Some(hc)) = (high_br, high_cpb) {
            if i.peak_bit_rate.is_none_or(|peak| peak <= hb) {
                return Some(LevelChoice {
                    level: row.level,
                    high_tier: true,
                    max_bit_rate: hb,
                    max_buffer_bits: hc,
                    high_tier_bit_rate: Some(hb),
                });
            }
        }
    }

    None
}

// ============================================================================
// AOM AV1 Annex A.3
// ============================================================================

struct Av1LevelRow {
    idx: u8,
    max_pic_size: u64,
    max_h_size: u32,
    max_v_size: u32,
    max_display_rate: u64,
    max_decode_rate: u64,
    max_header_rate: u64,
    /// Main tier max bit rate in units of 100 kbit/s (so 1.5 Mbit/s = 15).
    main_100kbps: u64,
    /// High tier max bit rate in units of 1 Mbit/s, if defined.
    high_mbps: Option<u64>,
    max_tiles: u32,
    max_tile_cols: u32,
}

/// AV1 Annex A.3 level table (indices 2, 3, 6, 7, 10, 11, 20..=23, 31 have no limits and are
/// never chosen).
const AV1_LEVELS: &[Av1LevelRow] = &[
    Av1LevelRow { idx: 0,  max_pic_size: 147_456,    max_h_size: 2_048,  max_v_size: 1_152, max_display_rate: 4_423_680,     max_decode_rate: 5_529_600,     max_header_rate: 150, main_100kbps: 15,    high_mbps: None,      max_tiles: 8,   max_tile_cols: 4 },
    Av1LevelRow { idx: 1,  max_pic_size: 278_784,    max_h_size: 2_816,  max_v_size: 1_584, max_display_rate: 8_363_520,     max_decode_rate: 10_454_400,    max_header_rate: 150, main_100kbps: 30,    high_mbps: None,      max_tiles: 8,   max_tile_cols: 4 },
    Av1LevelRow { idx: 4,  max_pic_size: 665_856,    max_h_size: 4_352,  max_v_size: 2_448, max_display_rate: 19_975_680,    max_decode_rate: 24_969_600,    max_header_rate: 150, main_100kbps: 60,    high_mbps: None,      max_tiles: 16,  max_tile_cols: 6 },
    Av1LevelRow { idx: 5,  max_pic_size: 1_065_024,  max_h_size: 5_504,  max_v_size: 3_096, max_display_rate: 31_950_720,    max_decode_rate: 39_938_400,    max_header_rate: 150, main_100kbps: 100,   high_mbps: None,      max_tiles: 16,  max_tile_cols: 6 },
    Av1LevelRow { idx: 8,  max_pic_size: 2_359_296,  max_h_size: 6_144,  max_v_size: 3_456, max_display_rate: 70_778_880,    max_decode_rate: 77_856_768,    max_header_rate: 300, main_100kbps: 120,   high_mbps: Some(30),  max_tiles: 32,  max_tile_cols: 8 },
    Av1LevelRow { idx: 9,  max_pic_size: 2_359_296,  max_h_size: 6_144,  max_v_size: 3_456, max_display_rate: 141_557_760,   max_decode_rate: 155_713_536,   max_header_rate: 300, main_100kbps: 200,   high_mbps: Some(50),  max_tiles: 32,  max_tile_cols: 8 },
    Av1LevelRow { idx: 12, max_pic_size: 8_912_896,  max_h_size: 8_192,  max_v_size: 4_352, max_display_rate: 267_386_880,   max_decode_rate: 273_715_200,   max_header_rate: 300, main_100kbps: 300,   high_mbps: Some(100), max_tiles: 64,  max_tile_cols: 8 },
    Av1LevelRow { idx: 13, max_pic_size: 8_912_896,  max_h_size: 8_192,  max_v_size: 4_352, max_display_rate: 534_773_760,   max_decode_rate: 547_430_400,   max_header_rate: 300, main_100kbps: 400,   high_mbps: Some(160), max_tiles: 64,  max_tile_cols: 8 },
    Av1LevelRow { idx: 14, max_pic_size: 8_912_896,  max_h_size: 8_192,  max_v_size: 4_352, max_display_rate: 1_069_547_520, max_decode_rate: 1_094_860_800, max_header_rate: 300, main_100kbps: 600,   high_mbps: Some(240), max_tiles: 64,  max_tile_cols: 8 },
    Av1LevelRow { idx: 15, max_pic_size: 8_912_896,  max_h_size: 8_192,  max_v_size: 4_352, max_display_rate: 1_069_547_520, max_decode_rate: 1_176_502_272, max_header_rate: 300, main_100kbps: 600,   high_mbps: Some(240), max_tiles: 64,  max_tile_cols: 8 },
    Av1LevelRow { idx: 16, max_pic_size: 35_651_584, max_h_size: 16_384, max_v_size: 8_704, max_display_rate: 1_069_547_520, max_decode_rate: 1_176_502_272, max_header_rate: 300, main_100kbps: 600,   high_mbps: Some(240), max_tiles: 128, max_tile_cols: 16 },
    Av1LevelRow { idx: 17, max_pic_size: 35_651_584, max_h_size: 16_384, max_v_size: 8_704, max_display_rate: 2_139_095_040, max_decode_rate: 2_189_721_600, max_header_rate: 300, main_100kbps: 1_000, high_mbps: Some(480), max_tiles: 128, max_tile_cols: 16 },
    Av1LevelRow { idx: 18, max_pic_size: 35_651_584, max_h_size: 16_384, max_v_size: 8_704, max_display_rate: 4_278_190_080, max_decode_rate: 4_379_443_200, max_header_rate: 300, main_100kbps: 1_600, high_mbps: Some(800), max_tiles: 128, max_tile_cols: 16 },
    Av1LevelRow { idx: 19, max_pic_size: 35_651_584, max_h_size: 16_384, max_v_size: 8_704, max_display_rate: 4_278_190_080, max_decode_rate: 4_706_009_088, max_header_rate: 300, main_100kbps: 1_600, high_mbps: Some(800), max_tiles: 128, max_tile_cols: 16 },
];

/// Maximum single-tile luma decode rate across all AV1 levels (Annex A.3).
const AV1_MAX_TILE_SAMPLE_RATE: u128 = 588_251_136;
const AV1_MAX_TILE_WIDTH: u32 = 4_096;
const AV1_MAX_TILE_AREA: u64 = 4_096 * 2_304;
/// Minimum cropped tile width and height in luma samples (AV1 Annex A.3).
const AV1_MIN_CROPPED_TILE_EXTENT: u32 = 8;

/// Smallest `k` such that `(blk_size << k) >= target` (AV1 5.9.15).
fn av1_tile_log2(blk_size: u32, target: u32) -> u32 {
    let mut k = 0u32;
    while (u64::from(blk_size) << k) < u64::from(target) {
        k += 1;
    }
    k
}

/// Validated AV1 uniform tile grid geometry (AV1 5.9.15 & Annex A.3).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Av1UniformTileGeometry {
    pub sb_cols: u32,
    pub sb_rows: u32,
    pub tile_cols_log2: u32,
    pub tile_rows_log2: u32,
    pub tile_w_sb: u32,
    pub tile_h_sb: u32,
}

/// Validates an AV1 uniform tile grid `(cols, rows)` for frame dimensions `(width, height)` per
/// AV1 5.9.15 (`tile_info`) and Annex A.3 (unclamped superblock width/area limits and minimum
/// 8-luma-sample cropped tile extent).
pub(crate) fn validate_av1_uniform_tiles(
    width: u32,
    height: u32,
    cols: u32,
    rows: u32,
    use_128x128_sb: bool,
) -> Result<Av1UniformTileGeometry, HeaderError> {
    if !(16..=65_536).contains(&width) || !(16..=65_536).contains(&height) {
        return Err(HeaderError::InvalidValue {
            field: "coded",
            reason: "AV1 frame dimensions must be in 16..=65536",
        });
    }

    let sb_size_log2 = if use_128x128_sb { 7u32 } else { 6u32 };
    let sb_size = 1u32 << sb_size_log2;
    let sb_cols = width.div_ceil(sb_size);
    let sb_rows = height.div_ceil(sb_size);
    let max_tile_cols = av1::MAX_TILE_COLS as u32;
    let max_tile_rows = av1::MAX_TILE_ROWS as u32;

    if cols < 1 || cols > sb_cols || cols > max_tile_cols {
        return Err(HeaderError::InvalidValue {
            field: "tiles",
            reason: "AV1 tile columns must be in 1..=min(sb_cols, 64)",
        });
    }
    if rows < 1 || rows > sb_rows || rows > max_tile_rows {
        return Err(HeaderError::InvalidValue {
            field: "tiles",
            reason: "AV1 tile rows must be in 1..=min(sb_rows, 64)",
        });
    }

    let max_tile_width_sb = AV1_MAX_TILE_WIDTH >> sb_size_log2;
    let max_tile_area_sb = (AV1_MAX_TILE_AREA >> (2 * sb_size_log2)) as u32;

    let min_cols_log2 = av1_tile_log2(max_tile_width_sb, sb_cols);
    let max_cols_log2 = av1_tile_log2(1, sb_cols.min(max_tile_cols));
    let max_rows_log2 = av1_tile_log2(1, sb_rows.min(max_tile_rows));
    let min_tiles_log2 = min_cols_log2.max(av1_tile_log2(max_tile_area_sb, sb_cols * sb_rows));

    let tile_cols_log2 = av1_tile_log2(1, cols);
    if tile_cols_log2 < min_cols_log2 || tile_cols_log2 > max_cols_log2 {
        return Err(HeaderError::InvalidValue {
            field: "tile_cols_log2",
            reason: "tile_cols_log2 outside AV1 uniform grid limits",
        });
    }
    let tile_w_sb = sb_cols.div_ceil(1u32 << tile_cols_log2);
    if sb_cols.div_ceil(tile_w_sb) != cols {
        return Err(HeaderError::InvalidValue {
            field: "tiles",
            reason: "tile column count is not achievable with AV1 uniform tile spacing",
        });
    }

    let min_rows_log2 = min_tiles_log2.saturating_sub(tile_cols_log2);
    let tile_rows_log2 = av1_tile_log2(1, rows);
    if tile_rows_log2 < min_rows_log2 || tile_rows_log2 > max_rows_log2 {
        return Err(HeaderError::InvalidValue {
            field: "tile_rows_log2",
            reason: "tile_rows_log2 outside AV1 uniform grid limits",
        });
    }
    let tile_h_sb = sb_rows.div_ceil(1u32 << tile_rows_log2);
    if sb_rows.div_ceil(tile_h_sb) != rows {
        return Err(HeaderError::InvalidValue {
            field: "tiles",
            reason: "tile row count is not achievable with AV1 uniform tile spacing",
        });
    }

    // AV1 5.9.15 / Annex A.3: enforce unclamped SB width and area limits.
    if tile_w_sb > max_tile_width_sb
        || u64::from(tile_w_sb) * u64::from(tile_h_sb) > u64::from(max_tile_area_sb)
    {
        return Err(HeaderError::InvalidValue {
            field: "tiles",
            reason: "uniform tile exceeds AV1 max tile width or area in superblocks",
        });
    }

    // AV1 Annex A.3: every tile must have CroppedTileWidth >= 8 and CroppedTileHeight >= 8.
    let last_col_start = (cols - 1) * tile_w_sb * sb_size;
    let last_row_start = (rows - 1) * tile_h_sb * sb_size;
    if width.saturating_sub(last_col_start) < AV1_MIN_CROPPED_TILE_EXTENT
        || height.saturating_sub(last_row_start) < AV1_MIN_CROPPED_TILE_EXTENT
    {
        return Err(HeaderError::InvalidValue {
            field: "tiles",
            reason: "cropped rightmost or bottommost tile extent must be at least 8 luma samples",
        });
    }

    Ok(Av1UniformTileGeometry {
        sb_cols,
        sb_rows,
        tile_cols_log2,
        tile_rows_log2,
        tile_w_sb,
        tile_h_sb,
    })
}

/// Selects the lowest conformant AV1 `seq_level_idx` and tier (Main before High within a level)
/// from AV1 Annex A.3 (Main profile).
pub fn av1_level(i: &LevelInput) -> Option<LevelChoice<u8>> {
    let (w, h) = i.coded;
    let (fps_num, fps_den) = i.frame_rate;
    let (cols, rows) = i.tiles;
    if fps_num == 0 || fps_den == 0 {
        return None;
    }

    let geom = validate_av1_uniform_tiles(w, h, cols, rows, false).ok()?;
    let total_tiles = cols.checked_mul(rows)?;
    let num = u128::from(fps_num);
    let den = u128::from(fps_den);

    // AV1 Annex A.3: TileWidth/TileHeight are measured on the 8-sample (2 * MI_SIZE) aligned grid.
    let tile_w_luma = geom.tile_w_sb.checked_mul(64)?.min(w.checked_next_multiple_of(8)?);
    let tile_h_luma = geom.tile_h_sb.checked_mul(64)?.min(h.checked_next_multiple_of(8)?);
    let tile_area_luma = u128::from(tile_w_luma) * u128::from(tile_h_luma);
    if tile_area_luma * num > AV1_MAX_TILE_SAMPLE_RATE * den {
        return None;
    }

    let pic_size = u128::from(w) * u128::from(h);
    let sample_rate_num = pic_size * num;

    for row in AV1_LEVELS {
        if pic_size > u128::from(row.max_pic_size) || w > row.max_h_size || h > row.max_v_size {
            continue;
        }
        if sample_rate_num > u128::from(row.max_display_rate) * den
            || sample_rate_num > u128::from(row.max_decode_rate) * den
        {
            continue;
        }
        if num > u128::from(row.max_header_rate) * den {
            continue;
        }
        if total_tiles > row.max_tiles || cols > row.max_tile_cols {
            continue;
        }
        // AV1 Annex A.3: tile decode rate <= MaxTiles * 120 tiles/s.
        if u128::from(total_tiles) * num > u128::from(row.max_tiles) * 120 * den {
            continue;
        }

        let main_br = row.main_100kbps * 100_000;
        let high_br = row.high_mbps.map(|m| m * 1_000_000);

        // Main tier before High within a level; buffer is 1 second at the level limit.
        if i.peak_bit_rate.is_none_or(|peak| peak <= main_br) {
            return Some(LevelChoice {
                level: row.idx,
                high_tier: false,
                max_bit_rate: main_br,
                max_buffer_bits: main_br,
                high_tier_bit_rate: high_br,
            });
        }
        if let Some(hb) = high_br {
            if i.peak_bit_rate.is_none_or(|peak| peak <= hb) {
                return Some(LevelChoice {
                    level: row.idx,
                    high_tier: true,
                    max_bit_rate: hb,
                    max_buffer_bits: hb,
                    high_tier_bit_rate: Some(hb),
                });
            }
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn round_up(v: u32, step: u32) -> u32 {
        v.div_ceil(step) * step
    }

    #[test]
    fn spec_test_vectors() {
        // Every vector from 08-encode-headers.md section 5.3.
        struct Case {
            vis: (u32, u32),
            fps: (u32, u32),
            peak_mbps: Option<u64>,
            h264: h264::Level,
            hevc_block: u32,
            hevc: (h265::Level, bool),
            av1_grid: (u32, u32),
            av1: (u8, bool),
        }

        let cases = [
            Case { vis: (1280, 720),  fps: (30, 1),       peak_mbps: Some(5),   h264: h264::Level::L3_1, hevc_block: 32, hevc: (h265::Level::L3_1, false), av1_grid: (1, 1), av1: (5, false) },
            Case { vis: (1366, 768),  fps: (60, 1),       peak_mbps: Some(8),   h264: h264::Level::L4_2, hevc_block: 32, hevc: (h265::Level::L4, false),   av1_grid: (1, 1), av1: (8, false) },
            Case { vis: (1920, 1080), fps: (30000, 1001), peak_mbps: Some(12),  h264: h264::Level::L4,   hevc_block: 32, hevc: (h265::Level::L4, false),   av1_grid: (1, 1), av1: (8, false) },
            Case { vis: (1920, 1080), fps: (60, 1),       peak_mbps: None,      h264: h264::Level::L4_2, hevc_block: 64, hevc: (h265::Level::L4_1, false), av1_grid: (1, 1), av1: (9, false) },
            Case { vis: (1920, 1080), fps: (60, 1),       peak_mbps: Some(30),  h264: h264::Level::L4_2, hevc_block: 64, hevc: (h265::Level::L4_1, true),  av1_grid: (1, 1), av1: (9, true) },
            Case { vis: (1920, 1080), fps: (60, 1),       peak_mbps: Some(80),  h264: h264::Level::L5,   hevc_block: 64, hevc: (h265::Level::L5, true),    av1_grid: (1, 1), av1: (12, true) },
            Case { vis: (1920, 1080), fps: (240, 1),      peak_mbps: Some(60),  h264: h264::Level::L6,   hevc_block: 64, hevc: (h265::Level::L5_1, true),  av1_grid: (1, 1), av1: (13, true) },
            Case { vis: (2560, 1440), fps: (60, 1),       peak_mbps: Some(40),  h264: h264::Level::L5_1, hevc_block: 64, hevc: (h265::Level::L5, true),    av1_grid: (1, 1), av1: (12, true) },
            Case { vis: (3840, 2160), fps: (30, 1),       peak_mbps: Some(50),  h264: h264::Level::L5_1, hevc_block: 32, hevc: (h265::Level::L5, true),    av1_grid: (1, 1), av1: (12, true) },
            Case { vis: (3840, 2160), fps: (60000, 1001), peak_mbps: Some(35),  h264: h264::Level::L5_2, hevc_block: 32, hevc: (h265::Level::L5_1, false), av1_grid: (1, 1), av1: (13, false) },
            Case { vis: (3840, 2160), fps: (60, 1),       peak_mbps: Some(75),  h264: h264::Level::L5_2, hevc_block: 32, hevc: (h265::Level::L5_1, true),  av1_grid: (1, 1), av1: (13, true) },
            Case { vis: (3840, 2160), fps: (120, 1),      peak_mbps: Some(120), h264: h264::Level::L6,   hevc_block: 32, hevc: (h265::Level::L5_2, true),  av1_grid: (2, 1), av1: (14, true) },
            Case { vis: (4096, 2160), fps: (60, 1),       peak_mbps: Some(75),  h264: h264::Level::L5_2, hevc_block: 64, hevc: (h265::Level::L5_1, true),  av1_grid: (1, 1), av1: (13, true) },
            Case { vis: (5120, 2880), fps: (60, 1),       peak_mbps: Some(100), h264: h264::Level::L6,   hevc_block: 64, hevc: (h265::Level::L6, true),    av1_grid: (2, 1), av1: (16, true) },
            Case { vis: (7680, 4320), fps: (60, 1),       peak_mbps: Some(200), h264: h264::Level::L6_1, hevc_block: 64, hevc: (h265::Level::L6_1, true),  av1_grid: (2, 2), av1: (17, true) },
        ];

        for c in cases {
            let peak = c.peak_mbps.map(|m| m * 1_000_000);

            let h264_in = LevelInput {
                coded: (round_up(c.vis.0, 16), round_up(c.vis.1, 16)),
                frame_rate: c.fps,
                peak_bit_rate: peak,
                refs: 1,
                tiles: (1, 1),
            };
            let h264_res = h264_level(&h264_in, true).expect("h264 should fit");
            assert_eq!(h264_res.level, c.h264, "H.264 mismatch for {:?}", c.vis);
            assert!(!h264_res.high_tier);

            let hevc_in = LevelInput {
                coded: (round_up(c.vis.0, c.hevc_block), round_up(c.vis.1, c.hevc_block)),
                frame_rate: c.fps,
                peak_bit_rate: peak,
                refs: 1,
                tiles: (1, 1),
            };
            let ctb_log2 = if c.hevc_block == 64 { 6 } else { 5 };
            let hevc_res = h265_level(&hevc_in, h265::Profile::Main, ChromaFormat::Yuv420, 8, ctb_log2)
                .expect("hevc should fit");
            assert_eq!(
                (hevc_res.level, hevc_res.high_tier),
                c.hevc,
                "HEVC mismatch for {:?}",
                c.vis
            );

            let av1_in = LevelInput {
                coded: c.vis,
                frame_rate: c.fps,
                peak_bit_rate: peak,
                refs: 1,
                tiles: c.av1_grid,
            };
            let av1_res = av1_level(&av1_in).expect("av1 should fit");
            assert_eq!(
                (av1_res.level, av1_res.high_tier),
                c.av1,
                "AV1 mismatch for {:?}",
                c.vis
            );
        }
    }

    #[test]
    fn crf_requery_with_high_tier_cap_preserves_level() {
        // 1080p60 without rate -> Main tier; re-query with high_tier_bit_rate -> same level, High.
        let base = LevelInput {
            coded: (1920, 1088),
            frame_rate: (60, 1),
            peak_bit_rate: None,
            refs: 1,
            tiles: (1, 1),
        };
        let hevc_cqp =
            h265_level(&base, h265::Profile::Main, ChromaFormat::Yuv420, 8, 6).unwrap();
        assert_eq!(hevc_cqp.level, h265::Level::L4_1);
        assert!(!hevc_cqp.high_tier);
        let cap = hevc_cqp.high_tier_bit_rate.unwrap();
        let hevc_cap = h265_level(
            &LevelInput { peak_bit_rate: Some(cap), ..base },
            h265::Profile::Main,
            ChromaFormat::Yuv420,
            8,
            6,
        )
        .unwrap();
        assert_eq!(hevc_cap.level, hevc_cqp.level);
        assert!(hevc_cap.high_tier);
        assert_eq!(hevc_cap.max_bit_rate, cap);

        // AV1 1080p60 likewise.
        let av1_base = LevelInput {
            coded: (1920, 1080),
            frame_rate: (60, 1),
            peak_bit_rate: None,
            refs: 1,
            tiles: (1, 1),
        };
        let av1_cqp = av1_level(&av1_base).unwrap();
        assert_eq!(av1_cqp.level, 9);
        assert!(!av1_cqp.high_tier);
        let av1_cap_rate = av1_cqp.high_tier_bit_rate.unwrap();
        let av1_cap = av1_level(&LevelInput { peak_bit_rate: Some(av1_cap_rate), ..av1_base }).unwrap();
        assert_eq!(av1_cap.level, av1_cqp.level);
        assert!(av1_cap.high_tier);

        // 720p30 has no High tier -> re-querying with max_bit_rate stays Main tier, same level.
        let low = LevelInput {
            coded: (1280, 720),
            frame_rate: (30, 1),
            peak_bit_rate: None,
            refs: 1,
            tiles: (1, 1),
        };
        let hevc_low =
            h265_level(&low, h265::Profile::Main, ChromaFormat::Yuv420, 8, 5).unwrap();
        assert!(hevc_low.high_tier_bit_rate.is_none());
        let hevc_low2 = h265_level(
            &LevelInput { peak_bit_rate: Some(hevc_low.max_bit_rate), ..low },
            h265::Profile::Main,
            ChromaFormat::Yuv420,
            8,
            5,
        )
        .unwrap();
        assert_eq!(hevc_low2.level, hevc_low.level);
        assert!(!hevc_low2.high_tier);
    }

    #[test]
    fn exact_boundary_and_one_above_every_h264_level() {
        for (idx, row) in H264_LEVELS.iter().enumerate() {
            // Bitrate exact boundary on a tiny 16x16 @ 1fps picture.
            let exact = LevelInput {
                coded: (16, 16),
                frame_rate: (1, 1),
                peak_bit_rate: Some(row.max_br * 1_250),
                refs: 1,
                tiles: (1, 1),
            };
            let got = h264_level(&exact, true).unwrap();
            assert!(
                got.level <= row.level,
                "exact BR of {:?} exceeded level (got {:?})",
                row.level,
                got.level
            );
            // One bit/s above must move to a higher level (if any has a strictly higher BR) or None.
            let over = LevelInput { peak_bit_rate: Some(row.max_br * 1_250 + 1), ..exact };
            let got_over = h264_level(&over, true);
            if idx + 1 == H264_LEVELS.len() {
                assert!(got_over.is_none());
            } else {
                let next = got_over.unwrap();
                assert!(next.max_bit_rate > row.max_br * 1_250);
            }
        }
        // Main vs High factor (1000 vs 1250) at level 4.
        let at_main_max = LevelInput {
            coded: (1920, 1088),
            frame_rate: (30, 1),
            peak_bit_rate: Some(20_000_000),
            refs: 1,
            tiles: (1, 1),
        };
        assert_eq!(h264_level(&at_main_max, false).unwrap().level, h264::Level::L4);
        let above_main = LevelInput { peak_bit_rate: Some(20_000_001), ..at_main_max };
        assert_eq!(h264_level(&above_main, false).unwrap().level, h264::Level::L4_1);
        assert_eq!(h264_level(&above_main, true).unwrap().level, h264::Level::L4);
    }

    #[test]
    fn exact_boundary_and_one_above_every_hevc_level() {
        for (idx, row) in H265_LEVELS.iter().enumerate() {
            let exact_main = LevelInput {
                coded: (64, 64),
                frame_rate: (1, 1),
                peak_bit_rate: Some(row.max_br_main * 1_000),
                refs: 1,
                tiles: (1, 1),
            };
            let got = h265_level(&exact_main, h265::Profile::Main, ChromaFormat::Yuv420, 8, 6)
                .unwrap();
            assert!(got.level <= row.level);
            assert!(got.max_bit_rate >= row.max_br_main * 1_000);

            if let Some(hb) = row.max_br_high {
                let over_high = LevelInput { peak_bit_rate: Some(hb * 1_000 + 1), ..exact_main };
                let got_over =
                    h265_level(&over_high, h265::Profile::Main, ChromaFormat::Yuv420, 8, 6);
                if idx + 1 == H265_LEVELS.len() {
                    assert!(got_over.is_none());
                } else {
                    assert!(got_over.unwrap().max_bit_rate > hb * 1_000);
                }
            }
        }
        // CTB 16 (ctb_log2 = 4) is refused at level 5+.
        let uhd = LevelInput {
            coded: (3840, 2160),
            frame_rate: (30, 1),
            peak_bit_rate: None,
            refs: 1,
            tiles: (1, 1),
        };
        assert!(h265_level(&uhd, h265::Profile::Main, ChromaFormat::Yuv420, 8, 4).is_none());
        assert_eq!(
            h265_level(&uhd, h265::Profile::Main, ChromaFormat::Yuv420, 8, 5).unwrap().level,
            h265::Level::L5
        );
        // Range extension bitrate factors (Table A.10).
        let fhd = LevelInput {
            coded: (1920, 1088),
            frame_rate: (30, 1),
            peak_bit_rate: None,
            refs: 1,
            tiles: (1, 1),
        };
        assert_eq!(
            h265_level(&fhd, h265::Profile::RangeExtensions, ChromaFormat::Yuv422, 10, 5)
                .unwrap()
                .max_bit_rate,
            12_000 * 1_667
        );
        assert_eq!(
            h265_level(&fhd, h265::Profile::RangeExtensions, ChromaFormat::Yuv444, 8, 5)
                .unwrap()
                .max_bit_rate,
            12_000 * 2_000
        );
        assert_eq!(
            h265_level(&fhd, h265::Profile::RangeExtensions, ChromaFormat::Yuv444, 10, 5)
                .unwrap()
                .max_bit_rate,
            12_000 * 2_500
        );
    }

    #[test]
    fn exact_boundary_and_one_above_every_av1_level() {
        for (idx, row) in AV1_LEVELS.iter().enumerate() {
            let main_br = row.main_100kbps * 100_000;
            let exact = LevelInput {
                coded: (64, 64),
                frame_rate: (1, 1),
                peak_bit_rate: Some(main_br),
                refs: 1,
                tiles: (1, 1),
            };
            let got = av1_level(&exact).unwrap();
            assert!(got.level <= row.idx);

            if let Some(hb) = row.high_mbps {
                let over_high =
                    LevelInput { peak_bit_rate: Some(hb * 1_000_000 + 1), ..exact };
                let got_over = av1_level(&over_high);
                let has_higher =
                    AV1_LEVELS[idx + 1..].iter().any(|r| r.high_mbps.unwrap_or(0) > hb);
                if !has_higher {
                    assert!(got_over.is_none());
                } else {
                    assert!(got_over.unwrap().max_bit_rate > hb * 1_000_000);
                }
            }
        }
        // Single-tile 3840x2160 holds at 70 fps, fails at 71 fps, passes at 120 fps with 2x1.
        assert!(av1_level(&LevelInput {
            coded: (3840, 2160),
            frame_rate: (70, 1),
            peak_bit_rate: None,
            refs: 1,
            tiles: (1, 1),
        })
        .is_some());
        assert!(av1_level(&LevelInput {
            coded: (3840, 2160),
            frame_rate: (71, 1),
            peak_bit_rate: None,
            refs: 1,
            tiles: (1, 1),
        })
        .is_none());
        assert_eq!(
            av1_level(&LevelInput {
                coded: (3840, 2160),
                frame_rate: (120, 1),
                peak_bit_rate: None,
                refs: 1,
                tiles: (2, 1),
            })
            .unwrap()
            .level,
            14
        );
        // Minimum side 16x16.
        assert!(av1_level(&LevelInput {
            coded: (15, 16),
            frame_rate: (30, 1),
            peak_bit_rate: None,
            refs: 1,
            tiles: (1, 1),
        })
        .is_none());
    }

    #[test]
    fn av1_tile_geometry_and_annex_a3_regressions() {
        // 256x128 @ 150fps with 4x2 (8 tiles): tile rate is 8 * 150 = 1200 tiles/s.
        // Level 2.1 (idx 1) allows MaxTiles = 8 -> 8 * 120 = 960 < 1200, so min index is 4 (3.0, MaxTiles = 16).
        let tile_rate = av1_level(&LevelInput {
            coded: (256, 128),
            frame_rate: (150, 1),
            peak_bit_rate: None,
            refs: 1,
            tiles: (4, 2),
        })
        .unwrap();
        assert_eq!(tile_rate.level, 4);

        // 66x64 with 2 columns has a 2-pixel rightmost cropped tile (< 8) -> rejected.
        assert!(validate_av1_uniform_tiles(66, 64, 2, 1, false).is_err());
        assert!(av1_level(&LevelInput {
            coded: (66, 64),
            frame_rate: (30, 1),
            peak_bit_rate: None,
            refs: 1,
            tiles: (2, 1),
        })
        .is_none());
        // Symmetric bottommost cropped tile < 8 -> rejected; >= 8 (72x64, 2 cols) -> accepted.
        assert!(validate_av1_uniform_tiles(64, 66, 1, 2, false).is_err());
        assert!(validate_av1_uniform_tiles(72, 64, 2, 1, false).is_ok());

        // 3840x1276 @ 120fps 1 tile: 8-sample aligned height is 1280;
        // 3840 * 1280 * 120 = 589_824_000 > AV1_MAX_TILE_SAMPLE_RATE (588_251_136) -> rejected.
        assert!(av1_level(&LevelInput {
            coded: (3840, 1276),
            frame_rate: (120, 1),
            peak_bit_rate: None,
            refs: 1,
            tiles: (1, 1),
        })
        .is_none());

        // 4033x2305 @ 30fps 1x1: sb_cols = 64, sb_rows = 37, area = 2368 SBs > 2304 -> rejected.
        assert!(validate_av1_uniform_tiles(4033, 2305, 1, 1, false).is_err());
        assert!(av1_level(&LevelInput {
            coded: (4033, 2305),
            frame_rate: (30, 1),
            peak_bit_rate: None,
            refs: 1,
            tiles: (1, 1),
        })
        .is_none());

        // Unachievable uniform tile count (sb_cols = 5 -> achievable counts are 1, 2, 3, 5; not 4).
        assert!(validate_av1_uniform_tiles(320, 64, 4, 1, false).is_err());
        assert!(validate_av1_uniform_tiles(320, 64, 3, 1, false).is_ok());

        // Unclamped SB tile area overflow that still passes min_log2 bounds:
        // 4032x4672 -> sb_cols = 63, sb_rows = 73, 1x2 gives tile_w_sb * tile_h_sb = 63 * 37 = 2331 > 2304.
        assert!(validate_av1_uniform_tiles(4032, 4672, 1, 2, false).is_err());
    }

    #[test]
    fn h264_and_hevc_dpb_level_selection_regressions() {
        // H.264 1920x1088 (8160 MBs): L4/L4.1/L4.2 allow MaxDpbFrames = 4; 5 refs requires L5.
        let h264_4refs = h264_level(
            &LevelInput {
                coded: (1920, 1088),
                frame_rate: (30, 1),
                peak_bit_rate: None,
                refs: 4,
                tiles: (1, 1),
            },
            true,
        )
        .unwrap();
        assert_eq!(h264_4refs.level, h264::Level::L4);

        let h264_5refs = h264_level(
            &LevelInput {
                coded: (1920, 1088),
                frame_rate: (30, 1),
                peak_bit_rate: None,
                refs: 5,
                tiles: (1, 1),
            },
            true,
        )
        .unwrap();
        assert_eq!(h264_5refs.level, h264::Level::L5);

        // HEVC Main 1920x1080: L4/L4.1 allow MaxDpbSize = 6 (max 5 refs); 6 refs (7 DPB) requires L5.
        let hevc_5refs = h265_level(
            &LevelInput {
                coded: (1920, 1080),
                frame_rate: (30, 1),
                peak_bit_rate: None,
                refs: 5,
                tiles: (1, 1),
            },
            h265::Profile::Main,
            ChromaFormat::Yuv420,
            8,
            5,
        )
        .unwrap();
        assert_eq!(hevc_5refs.level, h265::Level::L4);

        let hevc_6refs = h265_level(
            &LevelInput {
                coded: (1920, 1080),
                frame_rate: (30, 1),
                peak_bit_rate: None,
                refs: 6,
                tiles: (1, 1),
            },
            h265::Profile::Main,
            ChromaFormat::Yuv420,
            8,
            5,
        )
        .unwrap();
        assert_eq!(hevc_6refs.level, h265::Level::L5);
    }
}
