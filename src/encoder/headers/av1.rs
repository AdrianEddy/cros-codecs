// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! Clean-room AV1 sequence header builder and post-encode `OBU_FRAME` + tile-group assembler
//! (AV1 5.5.1, 5.5.2, 5.9.2, 5.10, 5.11.1).

use std::rc::Rc;

use arrayvec::ArrayVec;

use crate::codec::av1::parser as av1;
use crate::codec::av1::synthesizer::LoopFilterDeltaUpdateMasks;
use crate::codec::av1::synthesizer::Synthesizer;
use crate::codec::av1::synthesizer::SynthesizerError;
use crate::codec::av1::writer::ObuWriter;
use crate::encoder::headers::level::validate_av1_uniform_tiles;
use crate::encoder::headers::validate_matrix_for_chroma;
use crate::encoder::headers::ChromaFormat;
use crate::encoder::headers::HeaderError;
use crate::encoder::EncoderColorInfo;

/// Explicit inputs for building an AV1 Main-profile (4:2:0, 8- or 10-bit) sequence header OBU.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Av1SequenceValues {
    /// Frame dimensions `(width, height)` in luma samples (AV1 has no crop).
    pub coded: (u32, u32),
    /// 8 or 10 bits per sample.
    pub bit_depth: u8,
    /// `seq_level_idx[0]` (0..=19, excluding undefined indices).
    pub level_idx: u8,
    /// `seq_tier[0]`; only valid when `level_idx > 7`.
    pub high_tier: bool,
    /// `OrderHintBits` (1..=8; 8 in the first version -> `order_hint_bits_minus_1 = 7`).
    pub order_hint_bits: u8,
    pub enable_cdef: bool,
    pub enable_restoration: bool,
    /// `Some(color)` sets `color_description_present_flag = 1`, CICP primaries/transfer/matrix,
    /// and `color_range = color.full_range`. `None` sets `color_description_present_flag = 0`
    /// and `color_range = false`.
    pub color: Option<EncoderColorInfo>,
    /// Chroma sample location in H.264/H.265/H.273 numbering: `Some(0)` -> `Vertical` (1),
    /// `Some(2)` -> `Colocated` (2), anything else -> `Unknown` (0).
    pub chroma_loc: Option<u8>,
}

/// Built AV1 sequence header OBU and its serialized bytes (with OBU header and leb128 size).
#[derive(Clone, Debug)]
pub struct Av1Sequence {
    obu: Rc<av1::SequenceHeaderObu>,
    bytes: Vec<u8>,
}

impl Av1Sequence {
    /// Parsed and verified sequence header OBU.
    pub fn obu(&self) -> &av1::SequenceHeaderObu {
        &self.obu
    }

    /// Serialized sequence header OBU bytes (with OBU header and leb128 `obu_size`).
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}

/// Builds an AV1 sequence header OBU from explicit values, synthesizes it, and reads it back with
/// [`av1::Parser`] to verify exact field-for-field agreement.
pub fn av1_sequence_header(v: &Av1SequenceValues) -> Result<Av1Sequence, HeaderError> {
    let (w, h) = v.coded;
    if w < 16 || h < 16 || w > 65_536 || h > 65_536 {
        return Err(HeaderError::InvalidValue {
            field: "coded",
            reason: "AV1 frame dimensions must be in 16..=65536",
        });
    }
    let (high_bitdepth, bit_depth) = match v.bit_depth {
        8 => (false, av1::BitDepth::Depth8),
        10 => (true, av1::BitDepth::Depth10),
        _ => {
            return Err(HeaderError::InvalidValue {
                field: "bit_depth",
                reason: "AV1 Main profile supports 8 or 10 bits",
            });
        }
    };
    if v.level_idx > 31 || matches!(v.level_idx, 2 | 3 | 6 | 7 | 10 | 11 | 20..=31) {
        return Err(HeaderError::InvalidValue {
            field: "level_idx",
            reason: "undefined or unsupported seq_level_idx",
        });
    }
    if v.high_tier && v.level_idx <= 7 {
        return Err(HeaderError::InvalidValue {
            field: "high_tier",
            reason: "AV1 High tier is only defined for seq_level_idx > 7",
        });
    }
    if !(1..=8).contains(&v.order_hint_bits) {
        return Err(HeaderError::InvalidValue {
            field: "order_hint_bits",
            reason: "order_hint_bits must be in 1..=8",
        });
    }

    let (color_desc_present, primaries, transfer, matrix, color_range) = match v.color {
        None => (
            false,
            av1::ColorPrimaries::Unspecified,
            av1::TransferCharacteristics::Unspecified,
            av1::MatrixCoefficients::Unspecified,
            false,
        ),
        Some(c) => {
            validate_matrix_for_chroma(c.matrix, ChromaFormat::Yuv420)?;
            let p = av1::ColorPrimaries::try_from(u32::from(c.primaries)).map_err(|_| {
                HeaderError::InvalidValue {
                    field: "color_primaries",
                    reason: "invalid AV1 color_primaries code point",
                }
            })?;
            let t =
                av1::TransferCharacteristics::try_from(u32::from(c.transfer)).map_err(|_| {
                    HeaderError::InvalidValue {
                        field: "transfer_characteristics",
                        reason: "invalid AV1 transfer_characteristics code point",
                    }
                })?;
            if matches!(
                t,
                av1::TransferCharacteristics::Reserved0 | av1::TransferCharacteristics::Reserved3
            ) {
                return Err(HeaderError::InvalidValue {
                    field: "transfer_characteristics",
                    reason: "reserved AV1 transfer_characteristics code point (0 or 3)",
                });
            }
            let m = av1::MatrixCoefficients::try_from(u32::from(c.matrix)).map_err(|_| {
                HeaderError::InvalidValue {
                    field: "matrix_coefficients",
                    reason: "invalid AV1 matrix_coefficients code point",
                }
            })?;
            if matches!(m, av1::MatrixCoefficients::Reserved3) {
                return Err(HeaderError::InvalidValue {
                    field: "matrix_coefficients",
                    reason: "reserved AV1 matrix_coefficients code point (3)",
                });
            }
            (true, p, t, m, c.full_range)
        }
    };

    // AV1 6.4.2: left (0) -> Vertical (1), top-left (2) -> Colocated (2), else Unknown (0).
    let chroma_sample_position = match v.chroma_loc {
        Some(0) => av1::ChromaSamplePosition::Vertical,
        Some(2) => av1::ChromaSamplePosition::Colocated,
        _ => av1::ChromaSamplePosition::Unknown,
    };

    let mut operating_points = std::array::from_fn(|_| av1::OperatingPoint::default());
    operating_points[0] = av1::OperatingPoint {
        seq_level_idx: v.level_idx,
        seq_tier: u8::from(v.high_tier),
        idc: 0,
        ..Default::default()
    };

    let seq = av1::SequenceHeaderObu {
        obu_header: av1::ObuHeader {
            obu_type: av1::ObuType::SequenceHeader,
            extension_flag: false,
            has_size_field: true,
            temporal_id: 0,
            spatial_id: 0,
        },
        seq_profile: av1::Profile::Profile0,
        still_picture: false,
        reduced_still_picture_header: false,
        frame_width_bits_minus_1: 15,
        frame_height_bits_minus_1: 15,
        max_frame_width_minus_1: (w - 1) as u16,
        max_frame_height_minus_1: (h - 1) as u16,
        frame_id_numbers_present_flag: false,
        use_128x128_superblock: false,
        enable_filter_intra: false,
        enable_intra_edge_filter: false,
        enable_interintra_compound: false,
        enable_masked_compound: false,
        enable_warped_motion: false,
        enable_order_hint: true,
        enable_dual_filter: false,
        enable_jnt_comp: false,
        enable_ref_frame_mvs: false,
        seq_choose_screen_content_tools: false,
        seq_force_screen_content_tools: 0,
        seq_choose_integer_mv: false,
        seq_force_integer_mv: av1::SELECT_INTEGER_MV as u32,
        order_hint_bits_minus_1: i32::from(v.order_hint_bits) - 1,
        order_hint_bits: i32::from(v.order_hint_bits),
        enable_superres: false,
        enable_cdef: v.enable_cdef,
        enable_restoration: v.enable_restoration,
        film_grain_params_present: false,
        operating_points_cnt_minus_1: 0,
        operating_points,
        decoder_model_info_present_flag: false,
        initial_display_delay_present_flag: false,
        timing_info_present_flag: false,
        color_config: av1::ColorConfig {
            high_bitdepth,
            twelve_bit: false,
            mono_chrome: false,
            color_description_present_flag: color_desc_present,
            color_primaries: primaries,
            transfer_characteristics: transfer,
            matrix_coefficients: matrix,
            color_range,
            subsampling_x: true,
            subsampling_y: true,
            chroma_sample_position,
            separate_uv_delta_q: true,
        },
        bit_depth,
        num_planes: 3,
        ..Default::default()
    };

    let mut bytes = Vec::with_capacity(24);
    Synthesizer::<av1::SequenceHeaderObu, _>::synthesize(&seq, &mut bytes)?;

    // Self-check: parse back and confirm every field matches.
    let mut parser = av1::Parser::default();
    let obu = match parser.read_obu(&bytes).map_err(HeaderError::ParseBack)? {
        av1::ObuAction::Process(o) => o,
        av1::ObuAction::Drop(_) => {
            return Err(HeaderError::ParseBack("sequence header OBU was dropped".into()));
        }
    };
    if obu.bytes_used != bytes.len() {
        return Err(HeaderError::RoundTripMismatch { what: "AV1 sequence header length" });
    }
    let parsed = match parser.parse_obu(obu).map_err(HeaderError::ParseBack)? {
        av1::ParsedObu::SequenceHeader(s) => s,
        _ => return Err(HeaderError::RoundTripMismatch { what: "AV1 sequence header OBU type" }),
    };
    if *parsed != seq {
        return Err(HeaderError::RoundTripMismatch { what: "AV1 sequence header" });
    }

    Ok(Av1Sequence { obu: parsed, bytes })
}

/// Segmentation parameters returned by the driver for one AV1 frame.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Av1Segmentation {
    /// 0 disables segmentation (`segmentation_enabled = 0`); 1..=8 enables it.
    pub num_segments: u8,
    pub update_map: bool,
    pub temporal_update: bool,
    pub update_data: bool,
    /// Per-segment, per-feature enabled flags (already mapped from D3D12 bit `j + 1`).
    pub feature_enabled: [[bool; av1::SEG_LVL_MAX]; av1::MAX_SEGMENTS],
    /// Per-segment, per-feature values.
    pub feature_data: [[i16; av1::SEG_LVL_MAX]; av1::MAX_SEGMENTS],
    /// Active `SEG_LVL_ALT_Q` `(enabled, value)` inherited from `primary_ref_frame`, used when
    /// `num_segments > 0 && !update_data` to determine `CodedLossless` (AV1 5.9.12/5.9.14).
    pub inherited_alt_q: [(bool, i16); av1::MAX_SEGMENTS],
}

/// Explicit post-encode inputs for assembling an AV1 frame header and `OBU_FRAME`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Av1FrameValues {
    pub is_key: bool,
    pub order_hint: u8,
    /// Key frame: must be 7 (`PRIMARY_REF_NONE`); inter frame: 0..=7.
    pub primary_ref_frame: u8,
    /// Reference slot indices `0..=7` (inter frames only).
    pub ref_frame_idx: [u8; av1::REFS_PER_FRAME],
    /// Refresh mask (must be `0xFF` on shown key frames).
    pub refresh_frame_flags: u8,
    /// `CompoundPredictionType != 0`; refused in the first version (single reference only).
    pub compound_prediction: bool,

    // Uniform tile grid (64x64 superblocks).
    pub tile_cols_log2: u8,
    pub tile_rows_log2: u8,
    pub context_update_tile_id: u32,
    /// Number of bytes for each non-last tile size prefix (1..=4, e.g. 4 for `TileSizeBytesMinus1 = 3`).
    pub tile_size_bytes: u8,

    // Quantization.
    pub base_q_idx: u8,
    pub delta_q_y_dc: i8,
    pub delta_q_u_dc: i8,
    pub delta_q_u_ac: i8,
    pub delta_q_v_dc: i8,
    pub delta_q_v_ac: i8,
    pub using_qmatrix: bool,
    pub qm_y: u8,
    pub qm_u: u8,
    pub qm_v: u8,
    pub delta_q_present: bool,
    pub delta_q_res: u8,

    // Loop filter.
    pub loop_filter_level: [u8; 4],
    pub loop_filter_sharpness: u8,
    pub loop_filter_delta_enabled: bool,
    /// Bitmask of reference deltas to update (bits 0..8).
    pub update_ref_delta_mask: u8,
    pub ref_deltas: [i8; av1::TOTAL_REFS_PER_FRAME],
    /// Bitmask of mode deltas to update (bits 0..2; must be < 4).
    pub update_mode_delta_mask: u8,
    pub mode_deltas: [i8; 2],
    pub delta_lf_present: bool,
    pub delta_lf_res: u8,
    pub delta_lf_multi: bool,

    // CDEF.
    pub cdef_damping_minus_3: u8,
    pub cdef_bits: u8,
    pub cdef_y_pri_strength: [u8; av1::CDEF_MAX],
    /// Decoded AV1 luma secondary strengths in `{0, 1, 2, 4}` (`4` is coded as `3` on the wire
    /// per AV1 5.9.19; `3` is rejected as ambiguous — call [`normalize_cdef_sec_strength`] when
    /// normalizing raw D3D12 coded values).
    pub cdef_y_sec_strength: [u8; av1::CDEF_MAX],
    pub cdef_uv_pri_strength: [u8; av1::CDEF_MAX],
    /// Decoded AV1 chroma secondary strengths in `{0, 1, 2, 4}` (`4` is coded as `3` on the wire
    /// per AV1 5.9.19; `3` is rejected as ambiguous — call [`normalize_cdef_sec_strength`] when
    /// normalizing raw D3D12 coded values).
    pub cdef_uv_sec_strength: [u8; av1::CDEF_MAX],

    // Segmentation.
    pub segmentation: Av1Segmentation,
}

impl Default for Av1FrameValues {
    fn default() -> Self {
        Self {
            is_key: true,
            order_hint: 0,
            primary_ref_frame: av1::PRIMARY_REF_NONE as u8,
            ref_frame_idx: [0; av1::REFS_PER_FRAME],
            refresh_frame_flags: 0xff,
            compound_prediction: false,
            tile_cols_log2: 0,
            tile_rows_log2: 0,
            context_update_tile_id: 0,
            tile_size_bytes: 4,
            base_q_idx: 100,
            delta_q_y_dc: 0,
            delta_q_u_dc: 0,
            delta_q_u_ac: 0,
            delta_q_v_dc: 0,
            delta_q_v_ac: 0,
            using_qmatrix: false,
            qm_y: 0,
            qm_u: 0,
            qm_v: 0,
            delta_q_present: false,
            delta_q_res: 0,
            loop_filter_level: [0; 4],
            loop_filter_sharpness: 0,
            loop_filter_delta_enabled: false,
            update_ref_delta_mask: 0,
            ref_deltas: [0; av1::TOTAL_REFS_PER_FRAME],
            update_mode_delta_mask: 0,
            mode_deltas: [0; 2],
            delta_lf_present: false,
            delta_lf_res: 0,
            delta_lf_multi: false,
            cdef_damping_minus_3: 0,
            cdef_bits: 0,
            cdef_y_pri_strength: [0; av1::CDEF_MAX],
            cdef_y_sec_strength: [0; av1::CDEF_MAX],
            cdef_uv_pri_strength: [0; av1::CDEF_MAX],
            cdef_uv_sec_strength: [0; av1::CDEF_MAX],
            segmentation: Av1Segmentation::default(),
        }
    }
}

/// Converts a raw D3D12 / wire-coded AV1 CDEF secondary strength (`0..=4`) into the canonical
/// AV1 decoded value (`0 | 1 | 2 | 4`), mapping coded `3` to `4` per AV1 5.9.19.
///
/// Returns `None` for values `> 4`.
pub const fn normalize_cdef_sec_strength(raw: u8) -> Option<u8> {
    match raw {
        0..=2 => Some(raw),
        3 | 4 => Some(4),
        _ => None,
    }
}

/// One subregion descriptor from D3D12 resolved metadata (`bSize`, `bStartOffset`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileRegion {
    /// Total bytes of this tile in the driver bitstream buffer (`bSize`).
    pub size: usize,
    /// Leading bytes before this tile's data in the driver bitstream buffer (`bStartOffset`).
    pub start_offset: usize,
}

/// How non-last tile `tile_size_minus_1` prefixes are laid out in a [`Tiles::Subregions`] buffer.
///
/// Selected explicitly by the caller from driver/API semantics — [`av1_frame`] never sniffs
/// compressed tile payload bytes to guess prefix presence.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TilePrefixMode {
    /// Driver wrote raw tile payload bytes without `tile_size_minus_1` prefixes.
    ///
    /// Every tile's payload is `&slice[r.start_offset..]`, and [`av1_frame`] unconditionally
    /// prepends the `tile_size_bytes`-byte little-endian `tile_size_minus_1` prefix for every
    /// non-last tile.
    Raw,
    /// Driver reserved space for the `tile_size_minus_1` prefix at the start of every non-last
    /// tile via `r.start_offset >= tile_size_bytes` (D3D12 AV1 reserved-prefix layout).
    ///
    /// In multi-tile frames every non-last tile must have `r.start_offset >= tile_size_bytes`.
    /// [`av1_frame`] strips `r.start_offset` from every tile (including the last tile) and writes
    /// the `tile_size_bytes`-byte little-endian `tile_size_minus_1` prefix for non-last tiles.
    ReservedSpace,
    /// Driver already wrote the `tile_size_bytes`-byte little-endian `tile_size_minus_1` prefix
    /// at the start of every non-last tile's active span (`[r.start_offset..]`).
    ///
    /// In multi-tile frames [`av1_frame`] validates that every non-last tile's declared prefix
    /// matches `r.size - r.start_offset - tile_size_bytes - 1` (rejecting mismatches with
    /// [`HeaderError::InvalidValue`]). The last tile (and single-tile frames) carries no prefix
    /// and slices `&slice[r.start_offset..]`.
    DriverWritten,
}

/// Tile data input for [`av1_frame`].
#[derive(Clone, Copy, Debug)]
pub enum Tiles<'a> {
    /// Pre-extracted raw tile payloads (one slice per tile, no size prefixes).
    Raw(&'a [&'a [u8]]),
    /// Contiguous driver bitstream buffer and per-tile `(bSize, bStartOffset)` descriptors with an
    /// explicit [`TilePrefixMode`].
    Subregions { data: &'a [u8], regions: &'a [TileRegion], prefix_mode: TilePrefixMode },
}

fn validate_and_build_frame_header(
    seq: &av1::SequenceHeaderObu,
    f: &Av1FrameValues,
) -> Result<(av1::FrameHeaderObu, Option<LoopFilterDeltaUpdateMasks>), HeaderError> {
    if seq.num_planes != 1 && seq.num_planes != 3 {
        return Err(HeaderError::InvalidValue {
            field: "num_planes",
            reason: "sequence num_planes must be 1 or 3",
        });
    }
    if f.compound_prediction {
        return Err(HeaderError::InvalidValue {
            field: "compound_prediction",
            reason: "only single-reference prediction (0) is supported",
        });
    }
    if f.is_key {
        if f.primary_ref_frame != av1::PRIMARY_REF_NONE as u8 {
            return Err(HeaderError::InvalidValue {
                field: "primary_ref_frame",
                reason: "key frame requires primary_ref_frame == 7",
            });
        }
        if f.refresh_frame_flags != 0xff {
            return Err(HeaderError::InvalidValue {
                field: "refresh_frame_flags",
                reason: "shown key frame requires refresh_frame_flags == 0xFF",
            });
        }
    } else {
        if f.primary_ref_frame > 7 {
            return Err(HeaderError::InvalidValue {
                field: "primary_ref_frame",
                reason: "primary_ref_frame must be in 0..=7",
            });
        }
        if f.ref_frame_idx.iter().any(|&idx| idx > 7) {
            return Err(HeaderError::InvalidValue {
                field: "ref_frame_idx",
                reason: "reference index must be in 0..=7",
            });
        }
    }
    if seq.order_hint_bits < 8 && u32::from(f.order_hint) >= (1u32 << seq.order_hint_bits) {
        return Err(HeaderError::InvalidValue {
            field: "order_hint",
            reason: "order_hint exceeds sequence order_hint_bits",
        });
    }

    // Quantization ranges (AV1 5.9.12 / 5.9.13).
    for &(name, val) in &[
        ("delta_q_y_dc", f.delta_q_y_dc),
        ("delta_q_u_dc", f.delta_q_u_dc),
        ("delta_q_u_ac", f.delta_q_u_ac),
        ("delta_q_v_dc", f.delta_q_v_dc),
        ("delta_q_v_ac", f.delta_q_v_ac),
    ] {
        if !(-64..=63).contains(&val) {
            return Err(HeaderError::InvalidValue {
                field: name,
                reason: "delta_q must be in -64..=63",
            });
        }
    }
    if seq.num_planes == 1 {
        if f.delta_q_u_dc != 0 || f.delta_q_u_ac != 0 || f.delta_q_v_dc != 0 || f.delta_q_v_ac != 0
        {
            return Err(HeaderError::InvalidValue {
                field: "delta_q_uv",
                reason: "monochrome sequence requires zero chroma delta_q values",
            });
        }
    } else if !seq.color_config.separate_uv_delta_q
        && (f.delta_q_u_dc != f.delta_q_v_dc || f.delta_q_u_ac != f.delta_q_v_ac)
    {
        return Err(HeaderError::InvalidValue {
            field: "delta_q_v",
            reason: "V delta_q must match U delta_q when separate_uv_delta_q is false",
        });
    }
    if f.using_qmatrix {
        if f.qm_y > 15 || f.qm_u > 15 || f.qm_v > 15 {
            return Err(HeaderError::InvalidValue {
                field: "qm",
                reason: "quantizer matrix levels must be in 0..=15",
            });
        }
        if !seq.color_config.separate_uv_delta_q && f.qm_v != f.qm_u {
            return Err(HeaderError::InvalidValue {
                field: "qm_v",
                reason: "qm_v must match qm_u when separate_uv_delta_q is false",
            });
        }
    }
    if f.delta_q_present && f.delta_q_res > 3 {
        return Err(HeaderError::InvalidValue {
            field: "delta_q_res",
            reason: "delta_q_res must be in 0..=3",
        });
    }

    // Segmentation validation (AV1 5.9.14).
    let seg = &f.segmentation;
    if seg.num_segments > 8 {
        return Err(HeaderError::InvalidValue {
            field: "num_segments",
            reason: "num_segments must be in 0..=8",
        });
    }
    let seg_enabled = seg.num_segments > 0;
    if seg_enabled {
        if f.primary_ref_frame == av1::PRIMARY_REF_NONE as u8 {
            if !seg.update_map || seg.temporal_update || !seg.update_data {
                return Err(HeaderError::InvalidValue {
                    field: "segmentation",
                    reason: "primary_ref_frame == 7 with segmentation requires update_map=1, temporal_update=0, update_data=1",
                });
            }
        } else if !seg.update_map && seg.temporal_update {
            return Err(HeaderError::InvalidValue {
                field: "segmentation_temporal_update",
                reason: "temporal_update requires update_map",
            });
        }
        if seg.update_data {
            let active_segments = usize::from(seg.num_segments);
            for s in 0..av1::MAX_SEGMENTS {
                for feat in 0..av1::SEG_LVL_MAX {
                    if seg.feature_enabled[s][feat] {
                        if s >= active_segments {
                            return Err(HeaderError::InvalidValue {
                                field: "num_segments",
                                reason: "segment feature enabled at index >= num_segments",
                            });
                        }
                        let val = i32::from(seg.feature_data[s][feat]);
                        let limit = av1::FEATURE_MAX[feat];
                        if av1::FEATURE_SIGNED[feat] {
                            if val < -limit || val > limit {
                                return Err(HeaderError::InvalidValue {
                                    field: "feature_data",
                                    reason: "signed segmentation feature value out of range",
                                });
                            }
                        } else if val < 0 || val > limit {
                            return Err(HeaderError::InvalidValue {
                                field: "feature_data",
                                reason: "unsigned segmentation feature value out of range",
                            });
                        }
                    }
                }
            }
        }
    }

    // CodedLossless per AV1 5.9.12/5.9.14: evaluate every segment 0..8 against active ALT_Q.
    let deltas_zero = if seq.num_planes > 1 {
        f.delta_q_y_dc == 0
            && f.delta_q_u_dc == 0
            && f.delta_q_u_ac == 0
            && f.delta_q_v_dc == 0
            && f.delta_q_v_ac == 0
    } else {
        f.delta_q_y_dc == 0
    };
    let mut lossless_array = [false; av1::MAX_SEGMENTS];
    for s in 0..av1::MAX_SEGMENTS {
        let (alt_en, alt_val) = if !seg_enabled {
            (false, 0)
        } else if seg.update_data {
            (seg.feature_enabled[s][av1::SEG_LVL_ALT_Q], seg.feature_data[s][av1::SEG_LVL_ALT_Q])
        } else {
            seg.inherited_alt_q[s]
        };
        let qindex = if alt_en {
            (i32::from(f.base_q_idx) + i32::from(alt_val)).clamp(0, 255)
        } else {
            i32::from(f.base_q_idx)
        };
        lossless_array[s] = qindex == 0 && deltas_zero;
    }
    let coded_lossless = lossless_array.iter().all(|&x| x);

    // AV1 6.8.15: delta_q_present must be 0 when base_q_idx == 0 or CodedLossless == 1.
    if f.delta_q_present && (f.base_q_idx == 0 || coded_lossless) {
        return Err(HeaderError::InvalidValue {
            field: "delta_q_present",
            reason: "delta_q_present cannot be 1 when base_q_idx == 0 or frame is coded lossless",
        });
    }
    if f.delta_lf_present {
        if !f.delta_q_present {
            return Err(HeaderError::InvalidValue {
                field: "delta_lf_present",
                reason: "delta_lf_present requires delta_q_present",
            });
        }
        if f.delta_lf_res > 3 {
            return Err(HeaderError::InvalidValue {
                field: "delta_lf_res",
                reason: "delta_lf_res must be in 0..=3",
            });
        }
    }

    // Loop filter validation (when coded).
    if f.loop_filter_level.iter().any(|&l| l > 63) {
        return Err(HeaderError::InvalidValue {
            field: "loop_filter_level",
            reason: "loop_filter_level must be in 0..=63",
        });
    }
    if !coded_lossless
        && (seq.num_planes == 1 || (f.loop_filter_level[0] == 0 && f.loop_filter_level[1] == 0))
        && (f.loop_filter_level[2] != 0 || f.loop_filter_level[3] != 0)
    {
        return Err(HeaderError::InvalidValue {
            field: "loop_filter_level",
            reason: "chroma loop_filter_level must be 0 when luma levels are 0 or stream is monochrome",
        });
    }
    if f.loop_filter_sharpness > 7 {
        return Err(HeaderError::InvalidValue {
            field: "loop_filter_sharpness",
            reason: "loop_filter_sharpness must be in 0..=7",
        });
    }
    if f.update_mode_delta_mask >= 4 {
        return Err(HeaderError::InvalidValue {
            field: "update_mode_delta_mask",
            reason: "update_mode_delta_mask must be < 4",
        });
    }
    if f.ref_deltas.iter().any(|&d| !(-64..=63).contains(&d)) {
        return Err(HeaderError::InvalidValue {
            field: "ref_deltas",
            reason: "loop filter ref_deltas must be in -64..=63",
        });
    }
    if f.mode_deltas.iter().any(|&d| !(-64..=63).contains(&d)) {
        return Err(HeaderError::InvalidValue {
            field: "mode_deltas",
            reason: "loop filter mode_deltas must be in -64..=63",
        });
    }

    // CDEF validation (AV1 5.9.19).
    if f.cdef_damping_minus_3 > 3 {
        return Err(HeaderError::InvalidValue {
            field: "cdef_damping_minus_3",
            reason: "cdef_damping_minus_3 must be in 0..=3",
        });
    }
    if f.cdef_bits > 3 {
        return Err(HeaderError::InvalidValue {
            field: "cdef_bits",
            reason: "cdef_bits must be in 0..=3",
        });
    }
    let cdef_count = 1usize << f.cdef_bits;
    for i in 0..cdef_count {
        if f.cdef_y_pri_strength[i] > 15 {
            return Err(HeaderError::InvalidValue {
                field: "cdef_pri_strength",
                reason: "CDEF primary strength must be in 0..=15",
            });
        }
        if !matches!(f.cdef_y_sec_strength[i], 0 | 1 | 2 | 4) {
            return Err(HeaderError::InvalidValue {
                field: "cdef_sec_strength",
                reason: "CDEF secondary strength must be 0, 1, 2, or 4",
            });
        }
        if seq.num_planes > 1 {
            if f.cdef_uv_pri_strength[i] > 15 {
                return Err(HeaderError::InvalidValue {
                    field: "cdef_pri_strength",
                    reason: "CDEF primary strength must be in 0..=15",
                });
            }
            if !matches!(f.cdef_uv_sec_strength[i], 0 | 1 | 2 | 4) {
                return Err(HeaderError::InvalidValue {
                    field: "cdef_sec_strength",
                    reason: "CDEF secondary strength must be 0, 1, 2, or 4",
                });
            }
        } else if f.cdef_uv_pri_strength[i] != 0 || f.cdef_uv_sec_strength[i] != 0 {
            return Err(HeaderError::InvalidValue {
                field: "cdef_uv_strength",
                reason: "monochrome sequence requires zero chroma CDEF strengths",
            });
        }
    }

    // Tile grid validation (AV1 5.9.15 & Annex A.3 via shared uniform-tile validator).
    let frame_w = u32::from(seq.max_frame_width_minus_1) + 1;
    let frame_h = u32::from(seq.max_frame_height_minus_1) + 1;
    let sb_size = if seq.use_128x128_superblock { 128u32 } else { 64u32 };
    let sb_cols = frame_w.div_ceil(sb_size);
    let sb_rows = frame_h.div_ceil(sb_size);
    let max_cols_log2 = sb_cols.min(av1::MAX_TILE_COLS as u32).next_power_of_two().trailing_zeros();
    let max_rows_log2 = sb_rows.min(av1::MAX_TILE_ROWS as u32).next_power_of_two().trailing_zeros();

    let cols_log2 = u32::from(f.tile_cols_log2);
    let rows_log2 = u32::from(f.tile_rows_log2);
    if cols_log2 > max_cols_log2 {
        return Err(HeaderError::InvalidValue {
            field: "tile_cols_log2",
            reason: "tile_cols_log2 outside AV1 uniform grid limits",
        });
    }
    if rows_log2 > max_rows_log2 {
        return Err(HeaderError::InvalidValue {
            field: "tile_rows_log2",
            reason: "tile_rows_log2 outside AV1 uniform grid limits",
        });
    }
    let tile_width_sb = sb_cols.div_ceil(1u32 << cols_log2);
    let tile_cols = sb_cols.div_ceil(tile_width_sb);
    let tile_height_sb = sb_rows.div_ceil(1u32 << rows_log2);
    let tile_rows = sb_rows.div_ceil(tile_height_sb);
    let geom =
        validate_av1_uniform_tiles(frame_w, frame_h, tile_cols, tile_rows, seq.use_128x128_superblock)?;
    if geom.tile_cols_log2 != cols_log2 {
        return Err(HeaderError::InvalidValue {
            field: "tile_cols_log2",
            reason: "tile_cols_log2 outside AV1 uniform grid limits",
        });
    }
    if geom.tile_rows_log2 != rows_log2 {
        return Err(HeaderError::InvalidValue {
            field: "tile_rows_log2",
            reason: "tile_rows_log2 outside AV1 uniform grid limits",
        });
    }
    let num_tiles = tile_cols * tile_rows;
    if cols_log2 > 0 || rows_log2 > 0 {
        if f.context_update_tile_id >= num_tiles {
            return Err(HeaderError::InvalidValue {
                field: "context_update_tile_id",
                reason: "context_update_tile_id must be < tile_cols * tile_rows",
            });
        }
        if !(1..=4).contains(&f.tile_size_bytes) {
            return Err(HeaderError::InvalidValue {
                field: "tile_size_bytes",
                reason: "tile_size_bytes must be in 1..=4",
            });
        }
    } else if f.context_update_tile_id != 0 {
        return Err(HeaderError::InvalidValue {
            field: "context_update_tile_id",
            reason: "single-tile frame requires context_update_tile_id == 0",
        });
    }

    let diff_uv_delta = seq.num_planes > 1
        && seq.color_config.separate_uv_delta_q
        && (f.delta_q_u_dc != f.delta_q_v_dc || f.delta_q_u_ac != f.delta_q_v_ac);

    let lf_delta_update =
        f.loop_filter_delta_enabled && (f.update_ref_delta_mask != 0 || f.update_mode_delta_mask != 0);
    let lf_masks = if !coded_lossless && lf_delta_update {
        Some(LoopFilterDeltaUpdateMasks {
            ref_deltas: f.update_ref_delta_mask,
            mode_deltas: f.update_mode_delta_mask,
        })
    } else {
        None
    };

    let loop_filter_params = if coded_lossless {
        av1::LoopFilterParams {
            loop_filter_level: [0; 4],
            loop_filter_sharpness: 0,
            loop_filter_delta_enabled: true,
            loop_filter_delta_update: false,
            loop_filter_ref_deltas: [1, 0, 0, 0, -1, 0, -1, -1],
            loop_filter_mode_deltas: [0, 0],
            delta_lf_present: false,
            delta_lf_res: 0,
            delta_lf_multi: false,
        }
    } else {
        av1::LoopFilterParams {
            loop_filter_level: f.loop_filter_level,
            loop_filter_sharpness: f.loop_filter_sharpness,
            loop_filter_delta_enabled: f.loop_filter_delta_enabled,
            loop_filter_delta_update: lf_delta_update,
            loop_filter_ref_deltas: f.ref_deltas,
            loop_filter_mode_deltas: f.mode_deltas,
            delta_lf_present: f.delta_lf_present,
            delta_lf_res: if f.delta_lf_present { f.delta_lf_res } else { 0 },
            delta_lf_multi: if f.delta_lf_present { f.delta_lf_multi } else { false },
        }
    };

    let cdef_params = if coded_lossless || !seq.enable_cdef {
        av1::CdefParams { cdef_damping: 3, ..Default::default() }
    } else {
        let mut yp = [0u32; av1::CDEF_MAX];
        let mut ys = [0u32; av1::CDEF_MAX];
        let mut uvp = [0u32; av1::CDEF_MAX];
        let mut uvs = [0u32; av1::CDEF_MAX];
        for i in 0..cdef_count {
            yp[i] = u32::from(f.cdef_y_pri_strength[i]);
            ys[i] = u32::from(f.cdef_y_sec_strength[i]);
            uvp[i] = u32::from(f.cdef_uv_pri_strength[i]);
            uvs[i] = u32::from(f.cdef_uv_sec_strength[i]);
        }
        av1::CdefParams {
            cdef_damping: u32::from(f.cdef_damping_minus_3) + 3,
            cdef_bits: u32::from(f.cdef_bits),
            cdef_y_pri_strength: yp,
            cdef_y_sec_strength: ys,
            cdef_uv_pri_strength: uvp,
            cdef_uv_sec_strength: uvs,
        }
    };

    let segmentation_params = if seg_enabled {
        av1::SegmentationParams {
            segmentation_enabled: true,
            segmentation_update_map: seg.update_map,
            segmentation_temporal_update: seg.temporal_update,
            segmentation_update_data: seg.update_data,
            feature_enabled: seg.feature_enabled,
            feature_data: seg.feature_data,
            ..Default::default()
        }
    } else {
        av1::SegmentationParams::default()
    };

    let frame_obu = av1::FrameHeaderObu {
        obu_header: av1::ObuHeader {
            obu_type: av1::ObuType::Frame,
            extension_flag: false,
            has_size_field: true,
            temporal_id: 0,
            spatial_id: 0,
        },
        show_existing_frame: false,
        frame_type: if f.is_key { av1::FrameType::KeyFrame } else { av1::FrameType::InterFrame },
        frame_is_intra: f.is_key,
        show_frame: true,
        showable_frame: !f.is_key,
        error_resilient_mode: f.is_key,
        disable_cdf_update: false,
        allow_screen_content_tools: 0,
        force_integer_mv: u32::from(f.is_key),
        frame_size_override_flag: false,
        order_hint: u32::from(f.order_hint),
        primary_ref_frame: u32::from(f.primary_ref_frame),
        refresh_frame_flags: u32::from(f.refresh_frame_flags),
        frame_refs_short_signaling: false,
        ref_frame_idx: if f.is_key { [0; av1::REFS_PER_FRAME] } else { f.ref_frame_idx },
        allow_high_precision_mv: false,
        is_filter_switchable: !f.is_key,
        interpolation_filter: if f.is_key {
            av1::InterpolationFilter::EightTap
        } else {
            av1::InterpolationFilter::Switchable
        },
        is_motion_mode_switchable: false,
        use_ref_frame_mvs: false,
        disable_frame_end_update_cdf: false,
        render_and_frame_size_different: false,
        use_superres: false,
        superres_denom: av1::SUPERRES_NUM as u32,
        upscaled_width: frame_w,
        frame_width: frame_w,
        frame_height: frame_h,
        render_width: frame_w,
        render_height: frame_h,
        tile_info: av1::TileInfo {
            uniform_tile_spacing_flag: true,
            tile_cols_log2: cols_log2,
            tile_cols,
            tile_rows_log2: rows_log2,
            tile_rows,
            context_update_tile_id: f.context_update_tile_id,
            tile_size_bytes: if cols_log2 > 0 || rows_log2 > 0 {
                u32::from(f.tile_size_bytes)
            } else {
                0
            },
            ..Default::default()
        },
        quantization_params: av1::QuantizationParams {
            base_q_idx: u32::from(f.base_q_idx),
            diff_uv_delta,
            delta_q_y_dc: i32::from(f.delta_q_y_dc),
            delta_q_u_dc: i32::from(f.delta_q_u_dc),
            delta_q_u_ac: i32::from(f.delta_q_u_ac),
            delta_q_v_dc: i32::from(f.delta_q_v_dc),
            delta_q_v_ac: i32::from(f.delta_q_v_ac),
            using_qmatrix: f.using_qmatrix,
            qm_y: if f.using_qmatrix { u32::from(f.qm_y) } else { 0 },
            qm_u: if f.using_qmatrix { u32::from(f.qm_u) } else { 0 },
            qm_v: if f.using_qmatrix { u32::from(f.qm_v) } else { 0 },
            delta_q_present: f.delta_q_present,
            delta_q_res: if f.delta_q_present { u32::from(f.delta_q_res) } else { 0 },
        },
        segmentation_params,
        coded_lossless,
        all_lossless: coded_lossless,
        lossless_array,
        loop_filter_params,
        cdef_params,
        loop_restoration_params: av1::LoopRestorationParams::default(),
        tx_mode_select: u32::from(!coded_lossless),
        tx_mode: if coded_lossless { av1::TxMode::Only4x4 } else { av1::TxMode::Select },
        reference_select: false,
        skip_mode_present: false,
        allow_warped_motion: false,
        reduced_tx_set: false,
        ..Default::default()
    };

    Ok((frame_obu, lf_masks))
}

fn synthesize_aligned_header(
    seq: &av1::SequenceHeaderObu,
    frame_obu: &av1::FrameHeaderObu,
    lf_masks: Option<LoopFilterDeltaUpdateMasks>,
) -> Result<ArrayVec<u8, 256>, HeaderError> {
    let mut out = ArrayVec::<u8, 256>::new();
    Synthesizer::<av1::FrameHeaderObu, _>::synthesize_frame_header_aligned(
        frame_obu,
        seq,
        lf_masks,
        &mut out,
    )?;
    Ok(out)
}

/// Serializes the byte-aligned uncompressed frame header (without OBU header, size, or
/// `tile_start_and_end_present_flag`) directly into a stack buffer.
pub fn av1_frame_header_bytes(
    seq: &Av1Sequence,
    frame: &Av1FrameValues,
) -> Result<ArrayVec<u8, 256>, HeaderError> {
    let (frame_obu, lf_masks) = validate_and_build_frame_header(&seq.obu, frame)?;
    synthesize_aligned_header(&seq.obu, &frame_obu, lf_masks)
}

fn read_le_u32(bytes: &[u8]) -> Result<u32, HeaderError> {
    if bytes.is_empty() || bytes.len() > 4 {
        return Err(HeaderError::InvalidValue {
            field: "tile_size_bytes",
            reason: "tile_size_bytes must be in 1..=4",
        });
    }
    let mut v = 0u32;
    for (i, &b) in bytes.iter().enumerate() {
        v |= u32::from(b) << (8 * i);
    }
    Ok(v)
}

fn validate_raw_tiles(
    raw_tiles: &[&[u8]],
    num_tiles: usize,
    tsb: usize,
) -> Result<usize, HeaderError> {
    if raw_tiles.len() != num_tiles || num_tiles == 0 {
        return Err(HeaderError::InvalidValue {
            field: "tiles",
            reason: "tile count does not match planned tile grid",
        });
    }
    let max_tile_size_minus_1: u64 = if tsb > 0 { (1u64 << (8 * tsb)) - 1 } else { 0 };
    let mut tile_group_len: usize = if num_tiles > 1 { 1 } else { 0 };
    for (idx, t) in raw_tiles.iter().enumerate() {
        if t.is_empty() {
            return Err(HeaderError::InvalidValue {
                field: "tiles",
                reason: "empty tile payload",
            });
        }
        if idx + 1 < num_tiles {
            if ((t.len() - 1) as u64) > max_tile_size_minus_1 {
                return Err(HeaderError::InvalidValue {
                    field: "tiles",
                    reason: "tile size does not fit in tile_size_bytes",
                });
            }
            tile_group_len = tile_group_len.checked_add(tsb).ok_or(HeaderError::InvalidValue {
                field: "tiles",
                reason: "tile group length overflow",
            })?;
        }
        tile_group_len = tile_group_len.checked_add(t.len()).ok_or(HeaderError::InvalidValue {
            field: "tiles",
            reason: "tile group length overflow",
        })?;
    }
    Ok(tile_group_len)
}

/// Validates driver subregion descriptors against `data` and explicit `prefix_mode` without heap
/// allocation, returning the exact assembled tile-group byte length.
fn validate_subregions(
    data: &[u8],
    regions: &[TileRegion],
    num_tiles: usize,
    tsb: usize,
    prefix_mode: TilePrefixMode,
) -> Result<usize, HeaderError> {
    if regions.len() != num_tiles || num_tiles == 0 {
        return Err(HeaderError::InvalidValue {
            field: "tiles",
            reason: "subregion count does not match planned tile count",
        });
    }
    if num_tiles > 1 && !(1..=4).contains(&tsb) {
        return Err(HeaderError::InvalidValue {
            field: "tile_size_bytes",
            reason: "tile_size_bytes must be in 1..=4",
        });
    }

    let max_tile_size_minus_1: u64 = if num_tiles > 1 { (1u64 << (8 * tsb)) - 1 } else { 0 };
    let mut tile_group_len: usize = if num_tiles > 1 { 1 } else { 0 };
    let mut offset = 0usize;

    for (idx, r) in regions.iter().enumerate() {
        if r.size == 0 || r.start_offset >= r.size {
            return Err(HeaderError::InvalidValue {
                field: "tiles",
                reason: "tile subregion is empty or start_offset >= size",
            });
        }
        let end = offset.checked_add(r.size).ok_or(HeaderError::InvalidValue {
            field: "tiles",
            reason: "tile sizes overflow",
        })?;
        if end > data.len() {
            return Err(HeaderError::InvalidValue {
                field: "tiles",
                reason: "tile subregions extend past driver bitstream buffer",
            });
        }

        let active_len = r.size - r.start_offset;
        let is_last = idx + 1 == num_tiles;
        let payload_len = if is_last {
            active_len
        } else {
            let payload_len = match prefix_mode {
                TilePrefixMode::Raw => active_len,
                TilePrefixMode::ReservedSpace => {
                    if r.start_offset < tsb {
                        return Err(HeaderError::InvalidValue {
                            field: "tiles",
                            reason: "reserved tile prefix requires start_offset >= tile_size_bytes",
                        });
                    }
                    active_len
                }
                TilePrefixMode::DriverWritten => {
                    if active_len <= tsb {
                        return Err(HeaderError::InvalidValue {
                            field: "tiles",
                            reason: "driver-written tile subregion too small for prefix and payload",
                        });
                    }
                    let payload_len = active_len - tsb;
                    let prefix_start = offset + r.start_offset;
                    let declared = read_le_u32(&data[prefix_start..prefix_start + tsb])?;
                    if u64::from(declared) != (payload_len - 1) as u64 {
                        return Err(HeaderError::InvalidValue {
                            field: "tiles",
                            reason: "driver-written tile size prefix does not match tile payload length",
                        });
                    }
                    payload_len
                }
            };
            if ((payload_len - 1) as u64) > max_tile_size_minus_1 {
                return Err(HeaderError::InvalidValue {
                    field: "tiles",
                    reason: "tile size does not fit in tile_size_bytes",
                });
            }
            tile_group_len = tile_group_len.checked_add(tsb).ok_or(HeaderError::InvalidValue {
                field: "tiles",
                reason: "tile group length overflow",
            })?;
            payload_len
        };

        tile_group_len =
            tile_group_len.checked_add(payload_len).ok_or(HeaderError::InvalidValue {
                field: "tiles",
                reason: "tile group length overflow",
            })?;
        offset = end;
    }

    Ok(tile_group_len)
}

fn write_temporal_unit<'a, I>(
    seq_obu: Option<&[u8]>,
    hdr: &[u8],
    num_tiles: usize,
    tsb: usize,
    tile_group_len: usize,
    payloads: I,
    out: &mut Vec<u8>,
) -> Result<(), HeaderError>
where
    I: Iterator<Item = &'a [u8]>,
{
    let obu_size = u32::try_from(hdr.len().checked_add(tile_group_len).ok_or(
        HeaderError::InvalidValue { field: "obu_size", reason: "OBU size overflow" },
    )?)
    .map_err(|_| HeaderError::InvalidValue {
        field: "obu_size",
        reason: "OBU size exceeds u32",
    })?;

    // Reserve exact space so out grows at most once.
    let seq_len = seq_obu.map_or(0, <[u8]>::len);
    let prefix_len = 2usize
        .checked_add(seq_len)
        .and_then(|v| v.checked_add(1 + 5))
        .ok_or(HeaderError::InvalidValue {
            field: "obu_size",
            reason: "temporal unit length overflow",
        })?;
    let reserve_len = prefix_len.checked_add(obu_size as usize).ok_or(
        HeaderError::InvalidValue {
            field: "obu_size",
            reason: "temporal unit length overflow",
        },
    )?;
    out.reserve(reserve_len);

    // 1. Temporal delimiter OBU.
    out.extend_from_slice(&[0x12, 0x00]);
    // 2. Sequence header OBU on key frames.
    if let Some(seq_bytes) = seq_obu {
        out.extend_from_slice(seq_bytes);
    }
    // 3. OBU_FRAME (type 6, has_size_field = 1 -> 0x32).
    out.push(0x32);
    ObuWriter::new(&mut *out)
        .write_leb128(obu_size, 0)
        .map_err(SynthesizerError::from)?;
    out.extend_from_slice(hdr);
    if num_tiles > 1 {
        out.push(0x00);
    }
    for (idx, payload) in payloads.enumerate() {
        if idx + 1 < num_tiles {
            let le = ((payload.len() - 1) as u32).to_le_bytes();
            out.extend_from_slice(&le[..tsb]);
        }
        out.extend_from_slice(payload);
    }

    Ok(())
}

/// Assembles one complete AV1 temporal unit into `out` in a single pass with zero internal heap
/// allocations:
/// 1. Temporal delimiter OBU (`12 00`).
/// 2. Sequence header OBU (key frames only).
/// 3. `OBU_FRAME` (`32`, minimal leb128 `obu_size`, byte-aligned uncompressed frame header,
///    and tile group).
pub fn av1_frame(
    seq: &Av1Sequence,
    frame: &Av1FrameValues,
    tiles: Tiles<'_>,
    out: &mut Vec<u8>,
) -> Result<(), HeaderError> {
    let (frame_obu, lf_masks) = validate_and_build_frame_header(&seq.obu, frame)?;
    let num_tiles = usize::try_from(frame_obu.tile_info.tile_cols)
        .ok()
        .and_then(|c| {
            usize::try_from(frame_obu.tile_info.tile_rows)
                .ok()
                .and_then(|r| c.checked_mul(r))
        })
        .ok_or(HeaderError::InvalidValue {
            field: "tiles",
            reason: "tile count overflow",
        })?;
    let tsb = if num_tiles > 1 { frame_obu.tile_info.tile_size_bytes as usize } else { 0 };
    let hdr = synthesize_aligned_header(&seq.obu, &frame_obu, lf_masks)?;
    let seq_obu = frame.is_key.then_some(seq.bytes.as_slice());

    match tiles {
        Tiles::Raw(raw_tiles) => {
            let tile_group_len = validate_raw_tiles(raw_tiles, num_tiles, tsb)?;
            write_temporal_unit(
                seq_obu,
                &hdr,
                num_tiles,
                tsb,
                tile_group_len,
                raw_tiles.iter().copied(),
                out,
            )
        }
        Tiles::Subregions { data, regions, prefix_mode } => {
            let tile_group_len = validate_subregions(data, regions, num_tiles, tsb, prefix_mode)?;
            let payloads = regions.iter().enumerate().scan(0usize, |offset, (idx, r)| {
                let slice = &data[*offset..*offset + r.size];
                *offset += r.size;
                let payload = if idx + 1 < num_tiles
                    && prefix_mode == TilePrefixMode::DriverWritten
                {
                    &slice[r.start_offset + tsb..]
                } else {
                    &slice[r.start_offset..]
                };
                Some(payload)
            });
            write_temporal_unit(
                seq_obu,
                &hdr,
                num_tiles,
                tsb,
                tile_group_len,
                payloads,
                out,
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rtx_seq(bit_depth: u8, enable_restoration: bool) -> Av1Sequence {
        av1_sequence_header(&Av1SequenceValues {
            coded: (1920, 1080),
            bit_depth,
            level_idx: 13,
            high_tier: false,
            order_hint_bits: 8,
            enable_cdef: true,
            enable_restoration,
            color: None,
            chroma_loc: None,
        })
        .unwrap()
    }

    #[test]
    fn golden_sequence_vectors_recorded_and_computed() {
        // Recorded: RTX 8-bit (CDEF + restoration)
        let seq_rtx8 = rtx_seq(8, true);
        assert_eq!(seq_rtx8.obu().max_frame_width_minus_1, 1919);
        assert_eq!(seq_rtx8.obu().max_frame_height_minus_1, 1079);
        assert_eq!(
            seq_rtx8.bytes(),
            [
                0x0A, 0x0D, 0x00, 0x00, 0x00, 0x6B, 0xFC, 0x1D, 0xFC, 0x10, 0xDC, 0x02, 0x1D,
                0x81, 0x40,
            ]
        );
        // Recorded: RTX 10-bit
        assert_eq!(
            rtx_seq(10, true).bytes(),
            [
                0x0A, 0x0D, 0x00, 0x00, 0x00, 0x6B, 0xFC, 0x1D, 0xFC, 0x10, 0xDC, 0x02, 0x1D,
                0xC1, 0x40,
            ]
        );
        // Recorded: Arc 8-bit (CDEF only)
        assert_eq!(
            rtx_seq(8, false).bytes(),
            [
                0x0A, 0x0D, 0x00, 0x00, 0x00, 0x6B, 0xFC, 0x1D, 0xFC, 0x10, 0xDC, 0x02, 0x1D,
                0x01, 0x40,
            ]
        );

        // Computed 6: 3840x2160, 10-bit, level 5.1 High, CDEF + restoration, BT.2020, PQ, 2020 NCL, top-left.
        let uhd = av1_sequence_header(&Av1SequenceValues {
            coded: (3840, 2160),
            bit_depth: 10,
            level_idx: 13,
            high_tier: true,
            order_hint_bits: 8,
            enable_cdef: true,
            enable_restoration: true,
            color: Some(EncoderColorInfo {
                primaries: 9,
                transfer: 16,
                matrix: 9,
                full_range: false,
            }),
            chroma_loc: Some(2),
        })
        .unwrap();
        assert_eq!(
            uhd.bytes(),
            [
                0x0A, 0x10, 0x00, 0x00, 0x00, 0x6F, 0xFC, 0x3B, 0xFC, 0x21, 0xBC, 0x02, 0x1D,
                0xD0, 0x91, 0x00, 0x95, 0x40,
            ]
        );
    }

    #[test]
    fn golden_recorded_frame_header_vectors() {
        let seq_rtx = rtx_seq(8, true);
        let seq_arc = rtx_seq(8, false);

        // RTX key: index 100, no filter, damping 4
        let h1 = av1_frame_header_bytes(
            &seq_rtx,
            &Av1FrameValues {
                is_key: true,
                base_q_idx: 100,
                cdef_damping_minus_3: 1,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(h1.as_slice(), &[0x10, 0x00, 0x8C, 0x80, 0x00, 0x00, 0x10, 0x00, 0x00, 0x80]);

        // RTX inter: order hint 1, index 110, no filter, damping 4
        let h2 = av1_frame_header_bytes(
            &seq_rtx,
            &Av1FrameValues {
                is_key: false,
                order_hint: 1,
                primary_ref_frame: 0,
                base_q_idx: 110,
                cdef_damping_minus_3: 1,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            h2.as_slice(),
            &[
                0x30, 0x02, 0x3F, 0xC0, 0x00, 0x00, 0x24, 0x6E, 0x00, 0x00, 0x00, 0x80, 0x00,
                0x04, 0x00,
            ]
        );

        // RTX key: index 100, levels 12, CDEF bits 1, damping 4, luma primary [0, 4]
        let mut yp = [0u8; av1::CDEF_MAX];
        yp[1] = 4;
        let h3 = av1_frame_header_bytes(
            &seq_rtx,
            &Av1FrameValues {
                is_key: true,
                base_q_idx: 100,
                loop_filter_level: [12, 12, 12, 12],
                cdef_damping_minus_3: 1,
                cdef_bits: 1,
                cdef_y_pri_strength: yp,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            h3.as_slice(),
            &[0x10, 0x00, 0x8C, 0x80, 0x0C, 0x30, 0xC3, 0x01, 0x40, 0x01, 0x00, 0x00, 0x80]
        );

        // RTX inter CBR: hint 1, index 104, delta Q (res 0), levels 13, damping 4
        let h4 = av1_frame_header_bytes(
            &seq_rtx,
            &Av1FrameValues {
                is_key: false,
                order_hint: 1,
                primary_ref_frame: 0,
                base_q_idx: 104,
                delta_q_present: true,
                delta_q_res: 0,
                loop_filter_level: [13, 13, 13, 13],
                cdef_damping_minus_3: 1,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            h4.as_slice(),
            &[
                0x30, 0x02, 0x3F, 0xC0, 0x00, 0x00, 0x24, 0x68, 0x02, 0x0D, 0x34, 0xD3, 0x41,
                0x00, 0x00, 0x08, 0x00,
            ]
        );

        // Arc key: index 100, levels 12, one CDEF entry (Y pri 4, UV pri 2), damping 5
        let mut arc_yp = [0u8; av1::CDEF_MAX];
        let mut arc_uvp = [0u8; av1::CDEF_MAX];
        arc_yp[0] = 4;
        arc_uvp[0] = 2;
        let h5 = av1_frame_header_bytes(
            &seq_arc,
            &Av1FrameValues {
                is_key: true,
                base_q_idx: 100,
                loop_filter_level: [12, 12, 12, 12],
                cdef_damping_minus_3: 2,
                cdef_bits: 0,
                cdef_y_pri_strength: arc_yp,
                cdef_uv_pri_strength: arc_uvp,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(h5.as_slice(), &[0x10, 0x00, 0x8C, 0x80, 0x0C, 0x30, 0xC3, 0x02, 0x10, 0x22]);

        // Arc inter: hint 1, index 110, same filter & CDEF
        let h6 = av1_frame_header_bytes(
            &seq_arc,
            &Av1FrameValues {
                is_key: false,
                order_hint: 1,
                primary_ref_frame: 0,
                base_q_idx: 110,
                loop_filter_level: [12, 12, 12, 12],
                cdef_damping_minus_3: 2,
                cdef_bits: 0,
                cdef_y_pri_strength: arc_yp,
                cdef_uv_pri_strength: arc_uvp,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            h6.as_slice(),
            &[
                0x30, 0x02, 0x3F, 0xC0, 0x00, 0x00, 0x24, 0x6E, 0x00, 0x61, 0x86, 0x18, 0x10,
                0x81, 0x10, 0x00,
            ]
        );
    }

    #[test]
    fn golden_computed_tile_frame_header_vectors() {
        // Computed 7: 7680x4320, 2x2 tiles, id 0, index 100, levels 12, CDEF 1 entry of 0 damping 4, restoration announced
        let seq_8k = av1_sequence_header(&Av1SequenceValues {
            coded: (7680, 4320),
            bit_depth: 8,
            level_idx: 17,
            high_tier: true,
            order_hint_bits: 8,
            enable_cdef: true,
            enable_restoration: true,
            color: None,
            chroma_loc: None,
        })
        .unwrap();
        let h7 = av1_frame_header_bytes(
            &seq_8k,
            &Av1FrameValues {
                is_key: true,
                tile_cols_log2: 1,
                tile_rows_log2: 1,
                context_update_tile_id: 0,
                tile_size_bytes: 4,
                base_q_idx: 100,
                loop_filter_level: [12, 12, 12, 12],
                cdef_damping_minus_3: 1,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            h7.as_slice(),
            &[0x10, 0x00, 0x86, 0xC8, 0x00, 0xC3, 0x0C, 0x30, 0x10, 0x00, 0x00, 0x80]
        );

        // Computed 8: 3840x2160, 2x1 tiles, same otherwise
        let seq_4k = av1_sequence_header(&Av1SequenceValues {
            coded: (3840, 2160),
            bit_depth: 8,
            level_idx: 14,
            high_tier: true,
            order_hint_bits: 8,
            enable_cdef: true,
            enable_restoration: true,
            color: None,
            chroma_loc: None,
        })
        .unwrap();
        let h8 = av1_frame_header_bytes(
            &seq_4k,
            &Av1FrameValues {
                is_key: true,
                tile_cols_log2: 1,
                tile_rows_log2: 0,
                context_update_tile_id: 0,
                tile_size_bytes: 4,
                base_q_idx: 100,
                loop_filter_level: [12, 12, 12, 12],
                cdef_damping_minus_3: 1,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            h8.as_slice(),
            &[0x10, 0x00, 0xC6, 0xC8, 0x00, 0xC3, 0x0C, 0x30, 0x10, 0x00, 0x00, 0x80]
        );

        // Computed 9: 64x64, one tile, same otherwise
        let seq_64 = av1_sequence_header(&Av1SequenceValues {
            coded: (64, 64),
            bit_depth: 8,
            level_idx: 0,
            high_tier: false,
            order_hint_bits: 8,
            enable_cdef: true,
            enable_restoration: true,
            color: None,
            chroma_loc: None,
        })
        .unwrap();
        let h9 = av1_frame_header_bytes(
            &seq_64,
            &Av1FrameValues {
                is_key: true,
                base_q_idx: 100,
                loop_filter_level: [12, 12, 12, 12],
                cdef_damping_minus_3: 1,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            h9.as_slice(),
            &[0x10, 0x00, 0xB2, 0x00, 0x30, 0xC3, 0x0C, 0x04, 0x00, 0x00, 0x20]
        );
    }

    #[test]
    fn frame_obu_assembly_and_subregion_styles() {
        let seq_4k = av1_sequence_header(&Av1SequenceValues {
            coded: (3840, 2160),
            bit_depth: 8,
            level_idx: 14,
            high_tier: true,
            order_hint_bits: 8,
            enable_cdef: true,
            enable_restoration: true,
            color: None,
            chroma_loc: None,
        })
        .unwrap();
        let frame = Av1FrameValues {
            is_key: true,
            tile_cols_log2: 1,
            tile_rows_log2: 0,
            context_update_tile_id: 1,
            tile_size_bytes: 2,
            base_q_idx: 100,
            loop_filter_level: [10, 10, 8, 8],
            cdef_damping_minus_3: 2,
            ..Default::default()
        };

        let t0 = [0xAAu8, 0xBB, 0xCC, 0xDD, 0xEE];
        let t1 = [0x11u8, 0x22, 0x33];

        // 1. Raw tiles
        let mut out_raw = Vec::new();
        av1_frame(&seq_4k, &frame, Tiles::Raw(&[&t0, &t1]), &mut out_raw).unwrap();

        // 2. Reserved prefix style (start_offset = 2 on first tile, 0 on last)
        let mut buf_reserved = Vec::new();
        buf_reserved.extend_from_slice(&[0x00, 0x00]); // reserved 2 bytes
        buf_reserved.extend_from_slice(&t0);
        buf_reserved.extend_from_slice(&t1);
        let mut out_reserved = Vec::new();
        av1_frame(
            &seq_4k,
            &frame,
            Tiles::Subregions {
                data: &buf_reserved,
                regions: &[
                    TileRegion { size: 2 + t0.len(), start_offset: 2 },
                    TileRegion { size: t1.len(), start_offset: 0 },
                ],
                prefix_mode: TilePrefixMode::ReservedSpace,
            },
            &mut out_reserved,
        )
        .unwrap();
        assert_eq!(out_raw, out_reserved);

        // 3. Driver-written prefix style (start_offset = 0, LE prefix = t0.len() - 1)
        let mut buf_written = Vec::new();
        buf_written.extend_from_slice(&((t0.len() - 1) as u16).to_le_bytes());
        buf_written.extend_from_slice(&t0);
        buf_written.extend_from_slice(&t1);
        let mut out_written = Vec::new();
        av1_frame(
            &seq_4k,
            &frame,
            Tiles::Subregions {
                data: &buf_written,
                regions: &[
                    TileRegion { size: 2 + t0.len(), start_offset: 0 },
                    TileRegion { size: t1.len(), start_offset: 0 },
                ],
                prefix_mode: TilePrefixMode::DriverWritten,
            },
            &mut out_written,
        )
        .unwrap();
        assert_eq!(out_raw, out_written);

        // 4. Raw prefix style (start_offset = 0, raw tile data back-to-back)
        let mut buf_absent = Vec::new();
        buf_absent.extend_from_slice(&t0);
        buf_absent.extend_from_slice(&t1);
        let mut out_absent = Vec::new();
        av1_frame(
            &seq_4k,
            &frame,
            Tiles::Subregions {
                data: &buf_absent,
                regions: &[
                    TileRegion { size: t0.len(), start_offset: 0 },
                    TileRegion { size: t1.len(), start_offset: 0 },
                ],
                prefix_mode: TilePrefixMode::Raw,
            },
            &mut out_absent,
        )
        .unwrap();
        assert_eq!(out_raw, out_absent);

        // Parse the assembled temporal unit back through cros-codecs' AV1 parser.
        let mut parser = av1::Parser::default();
        let mut off = 0usize;
        let mut saw_td = false;
        let mut saw_seq = false;
        let mut saw_frame = false;
        while off < out_raw.len() {
            let av1::ObuAction::Process(obu) = parser.read_obu(&out_raw[off..]).unwrap() else {
                panic!("unexpected drop");
            };
            off += obu.bytes_used;
            match parser.parse_obu(obu).unwrap() {
                av1::ParsedObu::TemporalDelimiter => saw_td = true,
                av1::ParsedObu::SequenceHeader(_) => saw_seq = true,
                av1::ParsedObu::Frame(f) => {
                    saw_frame = true;
                    assert_eq!(f.header.tile_info.tile_cols, 2);
                    assert_eq!(f.header.tile_info.tile_rows, 1);
                    assert_eq!(f.header.tile_info.context_update_tile_id, 1);
                    assert_eq!(f.header.tile_info.tile_size_bytes, 2);
                    assert_eq!(f.tile_group.tiles.len(), 2);
                    let tg_data = f.tile_group.obu.as_ref();
                    let tile0 = &tg_data[f.tile_group.tiles[0].tile_offset as usize
                        ..f.tile_group.tiles[0].tile_offset as usize
                            + f.tile_group.tiles[0].tile_size as usize];
                    let tile1 = &tg_data[f.tile_group.tiles[1].tile_offset as usize
                        ..f.tile_group.tiles[1].tile_offset as usize
                            + f.tile_group.tiles[1].tile_size as usize];
                    assert_eq!(tile0, &t0);
                    assert_eq!(tile1, &t1);
                }
                _ => panic!("unexpected OBU"),
            }
        }
        assert!(saw_td && saw_seq && saw_frame);
    }

    #[test]
    fn lossless_segmentation_and_invalid_combinations() {
        let seq = rtx_seq(8, true);

        // base_q_idx > 0 with all 8 segments having ALT_Q = -base_q_idx -> coded lossless!
        let mut seg_all_zero = Av1Segmentation {
            num_segments: 8,
            update_map: true,
            temporal_update: false,
            update_data: true,
            ..Default::default()
        };
        for s in 0..8 {
            seg_all_zero.feature_enabled[s][0] = true;
            seg_all_zero.feature_data[s][0] = -40;
        }
        let mut out = Vec::new();
        let lossless_frame = Av1FrameValues {
            is_key: true,
            base_q_idx: 40,
            segmentation: seg_all_zero.clone(),
            ..Default::default()
        };
        av1_frame(&seq, &lossless_frame, Tiles::Raw(&[&[0x42]]), &mut out).unwrap();
        let mut parser = av1::Parser::default();
        let mut off = 0;
        while off < out.len() {
            let av1::ObuAction::Process(obu) = parser.read_obu(&out[off..]).unwrap() else {
                panic!();
            };
            off += obu.bytes_used;
            if let av1::ParsedObu::Frame(f) = parser.parse_obu(obu).unwrap() {
                assert!(f.header.coded_lossless);
                assert_eq!(f.header.tx_mode, av1::TxMode::Only4x4);
                parser.ref_frame_update(&f.header).unwrap();
            }
        }

        // DeltaQPresent = 1 in that coded-lossless frame must fail.
        assert!(av1_frame_header_bytes(
            &seq,
            &Av1FrameValues { delta_q_present: true, ..lossless_frame.clone() },
        )
        .is_err());

        // Inter frame inheriting those -40 ALT_Q adjustments (update_data = false) with
        // base_q_idx = 40 is also coded_lossless.
        let inherited_q = [(true, -40i16); 8];
        let inter_inherited = Av1FrameValues {
            is_key: false,
            order_hint: 1,
            primary_ref_frame: 0,
            base_q_idx: 40,
            segmentation: Av1Segmentation {
                num_segments: 8,
                update_map: false,
                temporal_update: false,
                update_data: false,
                inherited_alt_q: inherited_q,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut inter_out = Vec::new();
        av1_frame(&seq, &inter_inherited, Tiles::Raw(&[&[0x99]]), &mut inter_out).unwrap();
        let mut off = 0;
        while off < inter_out.len() {
            let av1::ObuAction::Process(obu) = parser.read_obu(&inter_out[off..]).unwrap() else {
                panic!();
            };
            off += obu.bytes_used;
            if let av1::ParsedObu::Frame(f) = parser.parse_obu(obu).unwrap() {
                assert!(f.header.coded_lossless);
            }
        }

        // base_q_idx = 0 with one segment having ALT_Q > 0 -> NOT coded lossless!
        let mut seg_one_nonzero = Av1Segmentation {
            num_segments: 2,
            update_map: true,
            temporal_update: false,
            update_data: true,
            ..Default::default()
        };
        seg_one_nonzero.feature_enabled[1][0] = true;
        seg_one_nonzero.feature_data[1][0] = 20;
        let mut out2 = Vec::new();
        av1_frame(
            &seq,
            &Av1FrameValues {
                is_key: true,
                base_q_idx: 0,
                loop_filter_level: [5, 5, 5, 5],
                segmentation: seg_one_nonzero,
                ..Default::default()
            },
            Tiles::Raw(&[&[0x55]]),
            &mut out2,
        )
        .unwrap();
        let mut parser2 = av1::Parser::default();
        let mut off = 0;
        while off < out2.len() {
            let av1::ObuAction::Process(obu) = parser2.read_obu(&out2[off..]).unwrap() else {
                panic!();
            };
            off += obu.bytes_used;
            if let av1::ParsedObu::Frame(f) = parser2.parse_obu(obu).unwrap() {
                assert!(!f.header.coded_lossless);
                assert_eq!(f.header.loop_filter_params.loop_filter_level, [5, 5, 5, 5]);
            }
        }

        // Invalid combinations that must return Err.
        assert!(av1_frame_header_bytes(
            &seq,
            &Av1FrameValues { base_q_idx: 0, delta_q_present: true, ..Default::default() }
        )
        .is_err());
        assert!(av1_frame_header_bytes(
            &seq,
            &Av1FrameValues {
                delta_q_present: false,
                delta_lf_present: true,
                ..Default::default()
            }
        )
        .is_err());
        assert!(av1_frame_header_bytes(
            &seq,
            &Av1FrameValues {
                is_key: true,
                segmentation: Av1Segmentation {
                    num_segments: 2,
                    update_map: true,
                    temporal_update: true, // forbidden when primary_ref_frame == 7
                    update_data: true,
                    ..Default::default()
                },
                ..Default::default()
            }
        )
        .is_err());
        assert!(av1_frame_header_bytes(
            &seq,
            &Av1FrameValues {
                is_key: true,
                segmentation: Av1Segmentation {
                    num_segments: 2,
                    update_map: false, // forbidden when primary_ref_frame == 7
                    temporal_update: false,
                    update_data: true,
                    ..Default::default()
                },
                ..Default::default()
            }
        )
        .is_err());
        assert!(av1_frame_header_bytes(
            &seq,
            &Av1FrameValues {
                is_key: true,
                segmentation: Av1Segmentation {
                    num_segments: 2,
                    update_map: true,
                    temporal_update: false,
                    update_data: false, // forbidden when primary_ref_frame == 7
                    ..Default::default()
                },
                ..Default::default()
            }
        )
        .is_err());

        // Empty tile or oversized tile must fail.
        let mut out_err = Vec::new();
        assert!(av1_frame(&seq, &Av1FrameValues::default(), Tiles::Raw(&[&[]]), &mut out_err)
            .is_err());
        assert!(av1_frame(
            &seq,
            &Av1FrameValues::default(),
            Tiles::Subregions {
                data: &[1, 2, 3],
                regions: &[TileRegion { size: 4, start_offset: 0 }],
                prefix_mode: TilePrefixMode::Raw,
            },
            &mut out_err
        )
        .is_err());
    }

    #[test]
    fn recorded_rtx_and_arc_post_encode_frames_and_limits() {
        // Recorded post-encode values from data/measured/raw/av1-run-rtx5090.json and
        // av1-run-arc.json (frames 0, 1, 31 across cqp, filter 12, filter 12 cdef, cbr, 8/10 bit).
        let rtx8 = rtx_seq(8, true);
        let rtx10 = rtx_seq(10, true);
        let arc8 = rtx_seq(8, false);
        let arc10 = rtx_seq(10, false);

        struct RecordedCase<'a> {
            seq: &'a Av1Sequence,
            frame: Av1FrameValues,
            expected_hdr: Option<&'a [u8]>,
        }

        let cases = [
            // RTX av1x8 cqp frames 0, 1, 31
            RecordedCase {
                seq: &rtx8,
                frame: Av1FrameValues {
                    is_key: true,
                    base_q_idx: 100,
                    cdef_damping_minus_3: 1,
                    ..Default::default()
                },
                expected_hdr: Some(&[0x10, 0x00, 0x8C, 0x80, 0x00, 0x00, 0x10, 0x00, 0x00, 0x80]),
            },
            RecordedCase {
                seq: &rtx8,
                frame: Av1FrameValues {
                    is_key: false,
                    order_hint: 1,
                    primary_ref_frame: 0,
                    base_q_idx: 110,
                    cdef_damping_minus_3: 1,
                    ..Default::default()
                },
                expected_hdr: Some(&[
                    0x30, 0x02, 0x3F, 0xC0, 0x00, 0x00, 0x24, 0x6E, 0x00, 0x00, 0x00, 0x80, 0x00,
                    0x04, 0x00,
                ]),
            },
            // RTX av1x8 cqp filter 12 cdef frame 0 & frame 31 (order_hint 1 after key frame 30)
            RecordedCase {
                seq: &rtx8,
                frame: Av1FrameValues {
                    is_key: true,
                    base_q_idx: 100,
                    loop_filter_level: [12, 12, 12, 12],
                    cdef_bits: 1,
                    cdef_damping_minus_3: 1,
                    cdef_y_pri_strength: [0, 4, 0, 0, 0, 0, 0, 0],
                    ..Default::default()
                },
                expected_hdr: Some(&[
                    0x10, 0x00, 0x8C, 0x80, 0x0C, 0x30, 0xC3, 0x01, 0x40, 0x01, 0x00, 0x00, 0x80,
                ]),
            },
            // RTX av1x8 cbr frames 0 (base_q_idx=27, lf=2, dq=1, damp=0) & 1 (104, lf=13, dq=1, damp=1)
            RecordedCase {
                seq: &rtx8,
                frame: Av1FrameValues {
                    is_key: true,
                    base_q_idx: 27,
                    delta_q_present: true,
                    loop_filter_level: [2, 2, 2, 2],
                    cdef_damping_minus_3: 0,
                    ..Default::default()
                },
                expected_hdr: None,
            },
            RecordedCase {
                seq: &rtx8,
                frame: Av1FrameValues {
                    is_key: false,
                    order_hint: 1,
                    primary_ref_frame: 0,
                    base_q_idx: 104,
                    delta_q_present: true,
                    loop_filter_level: [13, 13, 13, 13],
                    cdef_damping_minus_3: 1,
                    ..Default::default()
                },
                expected_hdr: Some(&[
                    0x30, 0x02, 0x3F, 0xC0, 0x00, 0x00, 0x24, 0x68, 0x02, 0x0D, 0x34, 0xD3, 0x41,
                    0x00, 0x00, 0x08, 0x00,
                ]),
            },
            // RTX av1x10 cbr frames 0 (base_q_idx=35, lf=2), 1 (94, lf=12), & 31 (108, lf=14)
            RecordedCase {
                seq: &rtx10,
                frame: Av1FrameValues {
                    is_key: true,
                    base_q_idx: 35,
                    delta_q_present: true,
                    loop_filter_level: [2, 2, 2, 2],
                    cdef_damping_minus_3: 0,
                    ..Default::default()
                },
                expected_hdr: None,
            },
            RecordedCase {
                seq: &rtx10,
                frame: Av1FrameValues {
                    is_key: false,
                    order_hint: 1,
                    primary_ref_frame: 0,
                    base_q_idx: 94,
                    delta_q_present: true,
                    loop_filter_level: [12, 12, 12, 12],
                    cdef_damping_minus_3: 1,
                    ..Default::default()
                },
                expected_hdr: None,
            },
            RecordedCase {
                seq: &rtx10,
                frame: Av1FrameValues {
                    is_key: false,
                    order_hint: 31,
                    primary_ref_frame: 0,
                    base_q_idx: 108,
                    delta_q_present: true,
                    loop_filter_level: [14, 14, 14, 14],
                    cdef_damping_minus_3: 1,
                    ..Default::default()
                },
                expected_hdr: None,
            },
            // Arc av1x8 cqp filter 12 cdef frames 0 & 1
            RecordedCase {
                seq: &arc8,
                frame: Av1FrameValues {
                    is_key: true,
                    base_q_idx: 100,
                    loop_filter_level: [12, 12, 12, 12],
                    cdef_damping_minus_3: 2,
                    cdef_y_pri_strength: [4, 0, 0, 0, 0, 0, 0, 0],
                    cdef_uv_pri_strength: [2, 0, 0, 0, 0, 0, 0, 0],
                    ..Default::default()
                },
                expected_hdr: Some(&[0x10, 0x00, 0x8C, 0x80, 0x0C, 0x30, 0xC3, 0x02, 0x10, 0x22]),
            },
            RecordedCase {
                seq: &arc8,
                frame: Av1FrameValues {
                    is_key: false,
                    order_hint: 1,
                    primary_ref_frame: 0,
                    base_q_idx: 110,
                    loop_filter_level: [12, 12, 12, 12],
                    cdef_damping_minus_3: 2,
                    cdef_y_pri_strength: [4, 0, 0, 0, 0, 0, 0, 0],
                    cdef_uv_pri_strength: [2, 0, 0, 0, 0, 0, 0, 0],
                    ..Default::default()
                },
                expected_hdr: Some(&[
                    0x30, 0x02, 0x3F, 0xC0, 0x00, 0x00, 0x24, 0x6E, 0x00, 0x61, 0x86, 0x18, 0x10,
                    0x81, 0x10, 0x00,
                ]),
            },
            // Arc av1x8 cbr frames 0 (41, lf=0), 1 (49, lf=0), & 31 (119, luma 12, chroma 7)
            RecordedCase {
                seq: &arc8,
                frame: Av1FrameValues {
                    is_key: true,
                    base_q_idx: 41,
                    loop_filter_level: [0, 0, 0, 0],
                    cdef_damping_minus_3: 0,
                    ..Default::default()
                },
                expected_hdr: None,
            },
            RecordedCase {
                seq: &arc8,
                frame: Av1FrameValues {
                    is_key: false,
                    order_hint: 1,
                    primary_ref_frame: 0,
                    base_q_idx: 49,
                    loop_filter_level: [0, 0, 0, 0],
                    cdef_damping_minus_3: 0,
                    ..Default::default()
                },
                expected_hdr: None,
            },
            RecordedCase {
                seq: &arc8,
                frame: Av1FrameValues {
                    is_key: false,
                    order_hint: 31,
                    primary_ref_frame: 0,
                    base_q_idx: 119,
                    loop_filter_level: [12, 12, 7, 7],
                    cdef_damping_minus_3: 0,
                    ..Default::default()
                },
                expected_hdr: None,
            },
            // Arc av1x10 cbr frames 0 (43, lf=0), 1 (51, lf=0), & 31 (109, luma 10, chroma 6)
            RecordedCase {
                seq: &arc10,
                frame: Av1FrameValues {
                    is_key: true,
                    base_q_idx: 43,
                    loop_filter_level: [0, 0, 0, 0],
                    cdef_damping_minus_3: 0,
                    ..Default::default()
                },
                expected_hdr: None,
            },
            RecordedCase {
                seq: &arc10,
                frame: Av1FrameValues {
                    is_key: false,
                    order_hint: 1,
                    primary_ref_frame: 0,
                    base_q_idx: 51,
                    loop_filter_level: [0, 0, 0, 0],
                    cdef_damping_minus_3: 0,
                    ..Default::default()
                },
                expected_hdr: None,
            },
            RecordedCase {
                seq: &arc10,
                frame: Av1FrameValues {
                    is_key: false,
                    order_hint: 31,
                    primary_ref_frame: 0,
                    base_q_idx: 109,
                    loop_filter_level: [10, 10, 6, 6],
                    cdef_damping_minus_3: 0,
                    ..Default::default()
                },
                expected_hdr: None,
            },
        ];

        for c in &cases {
            let hdr = av1_frame_header_bytes(c.seq, &c.frame).unwrap();
            if let Some(exp) = c.expected_hdr {
                assert_eq!(hdr.as_slice(), exp);
            }
            // Assemble a full temporal unit (prepending a key frame if this case is inter) and
            // parse back through cros-codecs' AV1 parser.
            let mut parser = av1::Parser::default();
            if !c.frame.is_key {
                let mut key_buf = Vec::new();
                av1_frame(
                    c.seq,
                    &Av1FrameValues { is_key: true, base_q_idx: 100, ..Default::default() },
                    Tiles::Raw(&[&[0xAA]]),
                    &mut key_buf,
                )
                .unwrap();
                let mut off = 0;
                while off < key_buf.len() {
                    let av1::ObuAction::Process(obu) = parser.read_obu(&key_buf[off..]).unwrap()
                    else {
                        panic!();
                    };
                    off += obu.bytes_used;
                    if let av1::ParsedObu::Frame(f) = parser.parse_obu(obu).unwrap() {
                        parser.ref_frame_update(&f.header).unwrap();
                    }
                }
            }
            let mut out = Vec::new();
            av1_frame(c.seq, &c.frame, Tiles::Raw(&[&[0xBB, 0xCC]]), &mut out).unwrap();
            let mut off = 0;
            let mut saw_frame = false;
            while off < out.len() {
                let av1::ObuAction::Process(obu) = parser.read_obu(&out[off..]).unwrap() else {
                    panic!();
                };
                off += obu.bytes_used;
                if let av1::ParsedObu::Frame(f) = parser.parse_obu(obu).unwrap() {
                    saw_frame = true;
                    assert_eq!(f.header.quantization_params.base_q_idx, u32::from(c.frame.base_q_idx));
                    assert_eq!(f.header.loop_filter_params.loop_filter_level, c.frame.loop_filter_level);
                    assert_eq!(
                        f.header.cdef_params.cdef_damping,
                        u32::from(c.frame.cdef_damping_minus_3) + 3
                    );
                    assert_eq!(f.header.cdef_params.cdef_bits, u32::from(c.frame.cdef_bits));
                    assert_eq!(f.header.quantization_params.delta_q_present, c.frame.delta_q_present);
                }
            }
            assert!(saw_frame);
        }

        // Exercise non-zero PrimaryRefFrame, non-zero ReferenceIndices, and every field at its
        // extreme limits (delta Q, QM, delta LF, loop filter ref/mode delta masks, CDEF 8 entries
        // including secondary strength 4 coded as 3).
        let mut parser = av1::Parser::default();
        let mut key_buf = Vec::new();
        av1_frame(
            &rtx8,
            &Av1FrameValues {
                is_key: true,
                base_q_idx: 255,
                delta_q_y_dc: -64,
                delta_q_u_dc: 63,
                delta_q_u_ac: -64,
                delta_q_v_dc: 63,
                delta_q_v_ac: -64,
                using_qmatrix: true,
                qm_y: 15,
                qm_u: 14,
                qm_v: 13,
                delta_q_present: true,
                delta_q_res: 3,
                delta_lf_present: true,
                delta_lf_res: 3,
                delta_lf_multi: true,
                loop_filter_level: [63, 62, 61, 60],
                loop_filter_sharpness: 7,
                loop_filter_delta_enabled: true,
                update_ref_delta_mask: 0xFF,
                update_mode_delta_mask: 0x03,
                ref_deltas: [-64, 63, -32, 31, -16, 15, -1, 0],
                mode_deltas: [-64, 63],
                cdef_bits: 3,
                cdef_damping_minus_3: 3,
                cdef_y_pri_strength: [15, 14, 13, 12, 11, 10, 9, 8],
                cdef_y_sec_strength: [4, 2, 1, 0, 4, 2, 1, 0],
                cdef_uv_pri_strength: [7, 6, 5, 4, 3, 2, 1, 0],
                cdef_uv_sec_strength: [0, 1, 2, 4, 0, 1, 2, 4],
                ..Default::default()
            },
            Tiles::Raw(&[&[0x11]]),
            &mut key_buf,
        )
        .unwrap();
        let mut off = 0;
        while off < key_buf.len() {
            let av1::ObuAction::Process(obu) = parser.read_obu(&key_buf[off..]).unwrap() else {
                panic!();
            };
            off += obu.bytes_used;
            if let av1::ParsedObu::Frame(f) = parser.parse_obu(obu).unwrap() {
                assert_eq!(f.header.quantization_params.base_q_idx, 255);
                assert_eq!(f.header.quantization_params.delta_q_y_dc, -64);
                assert_eq!(f.header.quantization_params.delta_q_u_dc, 63);
                assert_eq!(f.header.quantization_params.delta_q_v_ac, -64);
                assert!(f.header.quantization_params.using_qmatrix);
                assert_eq!(f.header.quantization_params.qm_y, 15);
                assert!(f.header.loop_filter_params.delta_lf_multi);
                assert_eq!(
                    f.header.loop_filter_params.loop_filter_ref_deltas,
                    [-64, 63, -32, 31, -16, 15, -1, 0]
                );
                assert_eq!(f.header.loop_filter_params.loop_filter_mode_deltas, [-64, 63]);
                // CDEF secondary strength 4 is coded as 3 on wire and decoded back as 4 by AV1 spec.
                assert_eq!(f.header.cdef_params.cdef_y_sec_strength[0], 4);
                assert_eq!(f.header.cdef_params.cdef_uv_sec_strength[3], 4);
                parser.ref_frame_update(&f.header).unwrap();
            }
        }

        // Inter frame with non-zero PrimaryRefFrame = 3 and non-zero ReferenceIndices = [1..=7].
        let mut inter_buf = Vec::new();
        av1_frame(
            &rtx8,
            &Av1FrameValues {
                is_key: false,
                order_hint: 255,
                primary_ref_frame: 3,
                refresh_frame_flags: 0x08,
                ref_frame_idx: [1, 2, 3, 4, 5, 6, 7],
                base_q_idx: 128,
                ..Default::default()
            },
            Tiles::Raw(&[&[0x22]]),
            &mut inter_buf,
        )
        .unwrap();
        let mut off = 0;
        let mut saw_inter = false;
        while off < inter_buf.len() {
            let av1::ObuAction::Process(obu) = parser.read_obu(&inter_buf[off..]).unwrap() else {
                panic!();
            };
            off += obu.bytes_used;
            if let av1::ParsedObu::Frame(f) = parser.parse_obu(obu).unwrap() {
                saw_inter = true;
                assert_eq!(f.header.order_hint, 255);
                assert_eq!(f.header.primary_ref_frame, 3);
                assert_eq!(f.header.refresh_frame_flags, 0x08);
                assert_eq!(f.header.ref_frame_idx, [1, 2, 3, 4, 5, 6, 7]);
            }
        }
        assert!(saw_inter);
    }

    #[test]
    fn subregion_prefix_collision_and_last_tile_start_offset() {
        let seq_4k = av1_sequence_header(&Av1SequenceValues {
            coded: (3840, 2160),
            bit_depth: 8,
            level_idx: 14,
            high_tier: true,
            order_hint_bits: 8,
            enable_cdef: true,
            enable_restoration: true,
            color: None,
            chroma_loc: None,
        })
        .unwrap();
        let frame = Av1FrameValues {
            is_key: true,
            tile_cols_log2: 1,
            tile_rows_log2: 0,
            context_update_tile_id: 0,
            tile_size_bytes: 1,
            base_q_idx: 100,
            ..Default::default()
        };

        // Regression test (a): exact 2-tile tsb = 1 collision where raw first tile starts with
        // 0x02 (= 4 - 1 - 1), which a content-sniffing heuristic would wrongly mistake for a
        // 1-byte driver-written prefix and silently discard!
        let colliding_t0 = [0x02u8, 0xaa, 0xbb, 0xcc];
        let t1 = [0x11u8, 0x22];
        let mut buf = Vec::new();
        buf.extend_from_slice(&colliding_t0);
        buf.extend_from_slice(&t1);
        let regions = [
            TileRegion { size: colliding_t0.len(), start_offset: 0 },
            TileRegion { size: t1.len(), start_offset: 0 },
        ];

        // TilePrefixMode::Raw must NEVER sniff: emits [0x00, 0x03, 0x02, 0xaa, 0xbb, 0xcc, 0x11, 0x22].
        let mut out_raw_mode = Vec::new();
        av1_frame(
            &seq_4k,
            &frame,
            Tiles::Subregions { data: &buf, regions: &regions, prefix_mode: TilePrefixMode::Raw },
            &mut out_raw_mode,
        )
        .unwrap();
        let expected_raw_tail = [0x00u8, 0x03, 0x02, 0xaa, 0xbb, 0xcc, 0x11, 0x22];
        assert!(out_raw_mode.ends_with(&expected_raw_tail));

        let mut out_tiles_raw = Vec::new();
        av1_frame(&seq_4k, &frame, Tiles::Raw(&[&colliding_t0, &t1]), &mut out_tiles_raw).unwrap();
        assert_eq!(out_raw_mode, out_tiles_raw);

        // TilePrefixMode::DriverWritten interprets 0x02 as the prefix and validates length 3.
        let mut out_driver_mode = Vec::new();
        av1_frame(
            &seq_4k,
            &frame,
            Tiles::Subregions {
                data: &buf,
                regions: &regions,
                prefix_mode: TilePrefixMode::DriverWritten,
            },
            &mut out_driver_mode,
        )
        .unwrap();
        let expected_driver_tail = [0x00u8, 0x02, 0xaa, 0xbb, 0xcc, 0x11, 0x22];
        assert!(out_driver_mode.ends_with(&expected_driver_tail));

        // TilePrefixMode::DriverWritten rejects a mismatched prefix with InvalidValue.
        let bad_prefix_buf = [0x05u8, 0xaa, 0xbb, 0xcc, 0x11, 0x22];
        let mut out_err = Vec::new();
        assert!(matches!(
            av1_frame(
                &seq_4k,
                &frame,
                Tiles::Subregions {
                    data: &bad_prefix_buf,
                    regions: &regions,
                    prefix_mode: TilePrefixMode::DriverWritten,
                },
                &mut out_err,
            ),
            Err(HeaderError::InvalidValue { field: "tiles", .. })
        ));

        // TilePrefixMode::ReservedSpace rejects start_offset < tsb on non-last tile.
        assert!(matches!(
            av1_frame(
                &seq_4k,
                &frame,
                Tiles::Subregions {
                    data: &buf,
                    regions: &regions,
                    prefix_mode: TilePrefixMode::ReservedSpace,
                },
                &mut out_err,
            ),
            Err(HeaderError::InvalidValue { field: "tiles", .. })
        ));

        // Regression test (b): multi-tile with last.start_offset > 0 succeeds and strips cleanly
        // across all three TilePrefixMode variants.
        // Raw mode with DMA alignment on both tiles (3 bytes on tile 0, 4 bytes on last tile).
        let mut buf_aligned_raw = Vec::new();
        buf_aligned_raw.extend_from_slice(&[0xDE, 0xAD, 0xBE]);
        buf_aligned_raw.extend_from_slice(&colliding_t0);
        buf_aligned_raw.extend_from_slice(&[0xFE, 0xED, 0xFA, 0xCE]);
        buf_aligned_raw.extend_from_slice(&t1);
        let mut out_aligned_raw = Vec::new();
        av1_frame(
            &seq_4k,
            &frame,
            Tiles::Subregions {
                data: &buf_aligned_raw,
                regions: &[
                    TileRegion { size: 3 + colliding_t0.len(), start_offset: 3 },
                    TileRegion { size: 4 + t1.len(), start_offset: 4 },
                ],
                prefix_mode: TilePrefixMode::Raw,
            },
            &mut out_aligned_raw,
        )
        .unwrap();
        assert_eq!(out_aligned_raw, out_tiles_raw);

        // ReservedSpace mode with extra leading space on non-last tile and non-zero start_offset on last.
        let mut out_aligned_reserved = Vec::new();
        av1_frame(
            &seq_4k,
            &frame,
            Tiles::Subregions {
                data: &buf_aligned_raw,
                regions: &[
                    TileRegion { size: 3 + colliding_t0.len(), start_offset: 3 },
                    TileRegion { size: 4 + t1.len(), start_offset: 4 },
                ],
                prefix_mode: TilePrefixMode::ReservedSpace,
            },
            &mut out_aligned_reserved,
        )
        .unwrap();
        assert_eq!(out_aligned_reserved, out_tiles_raw);

        // DriverWritten mode with leading DMA alignment on last tile.
        let mut buf_aligned_written = Vec::new();
        buf_aligned_written.push((colliding_t0.len() - 1) as u8);
        buf_aligned_written.extend_from_slice(&colliding_t0);
        buf_aligned_written.extend_from_slice(&[0x00, 0x00, 0x00]); // 3-byte alignment on last tile
        buf_aligned_written.extend_from_slice(&t1);
        let mut out_aligned_written = Vec::new();
        av1_frame(
            &seq_4k,
            &frame,
            Tiles::Subregions {
                data: &buf_aligned_written,
                regions: &[
                    TileRegion { size: 1 + colliding_t0.len(), start_offset: 0 },
                    TileRegion { size: 3 + t1.len(), start_offset: 3 },
                ],
                prefix_mode: TilePrefixMode::DriverWritten,
            },
            &mut out_aligned_written,
        )
        .unwrap();
        assert_eq!(out_aligned_written, out_tiles_raw);
    }

    #[test]
    fn segmentation_num_segments_and_reserved_cicp_and_filter_strictness() {
        let seq = rtx_seq(8, true);

        // 1. Av1Segmentation: when seg_enabled && update_data, reject feature_enabled at s >= num_segments.
        let mut seg_oob = Av1Segmentation {
            num_segments: 2,
            update_map: true,
            temporal_update: false,
            update_data: true,
            ..Default::default()
        };
        seg_oob.feature_enabled[2][0] = true; // index 2 >= num_segments (2)
        seg_oob.feature_data[2][0] = 10;
        assert!(matches!(
            av1_frame_header_bytes(
                &seq,
                &Av1FrameValues { is_key: true, segmentation: seg_oob, ..Default::default() },
            ),
            Err(HeaderError::InvalidValue { field: "num_segments", .. })
        ));

        // When !update_data, inherited_alt_q is still evaluated across all 0..8 even if num_segments < 8.
        let mut inherited = [(true, -40i16); 8];
        // Make segment 7 non-zero while num_segments == 2 -> NOT coded_lossless!
        inherited[7] = (true, 10);
        let hdr_inherited = av1_frame_header_bytes(
            &seq,
            &Av1FrameValues {
                is_key: false,
                order_hint: 1,
                primary_ref_frame: 0,
                base_q_idx: 40,
                loop_filter_level: [6, 6, 6, 6],
                segmentation: Av1Segmentation {
                    num_segments: 2,
                    update_map: false,
                    temporal_update: false,
                    update_data: false,
                    inherited_alt_q: inherited,
                    ..Default::default()
                },
                ..Default::default()
            },
        );
        assert!(hdr_inherited.is_ok());

        // 2. Reserved CICP code points rejected in av1_sequence_header.
        for &(primaries, transfer, matrix, expected_field) in &[
            (0u8, 1u8, 1u8, "color_primaries"),
            (3u8, 1u8, 1u8, "color_primaries"),
            (1u8, 0u8, 1u8, "transfer_characteristics"),
            (1u8, 3u8, 1u8, "transfer_characteristics"),
            (1u8, 1u8, 3u8, "matrix_coefficients"),
        ] {
            let err = av1_sequence_header(&Av1SequenceValues {
                coded: (1920, 1080),
                bit_depth: 8,
                level_idx: 13,
                high_tier: false,
                order_hint_bits: 8,
                enable_cdef: true,
                enable_restoration: false,
                color: Some(EncoderColorInfo { primaries, transfer, matrix, full_range: false }),
                chroma_loc: None,
            })
            .unwrap_err();
            assert!(
                matches!(err, HeaderError::InvalidValue { field, .. } if field == expected_field),
                "expected InvalidValue({expected_field}) for ({primaries}, {transfer}, {matrix}), got {err:?}"
            );
        }

        // 3. CDEF secondary strength: strict {0, 1, 2, 4} (3 is rejected) + normalize helper.
        assert_eq!(normalize_cdef_sec_strength(0), Some(0));
        assert_eq!(normalize_cdef_sec_strength(1), Some(1));
        assert_eq!(normalize_cdef_sec_strength(2), Some(2));
        assert_eq!(normalize_cdef_sec_strength(3), Some(4));
        assert_eq!(normalize_cdef_sec_strength(4), Some(4));
        assert_eq!(normalize_cdef_sec_strength(5), None);

        assert!(matches!(
            av1_frame_header_bytes(
                &seq,
                &Av1FrameValues {
                    is_key: true,
                    cdef_y_sec_strength: [3, 0, 0, 0, 0, 0, 0, 0],
                    ..Default::default()
                },
            ),
            Err(HeaderError::InvalidValue { field: "cdef_sec_strength", .. })
        ));
        assert!(matches!(
            av1_frame_header_bytes(
                &seq,
                &Av1FrameValues {
                    is_key: true,
                    cdef_uv_sec_strength: [3, 0, 0, 0, 0, 0, 0, 0],
                    ..Default::default()
                },
            ),
            Err(HeaderError::InvalidValue { field: "cdef_sec_strength", .. })
        ));

        // 4. Loop filter chroma levels rejected when luma levels are both 0 (non-lossless).
        for bad_lf in [[0, 0, 1, 0], [0, 0, 0, 7], [0, 0, 8, 8]] {
            assert!(matches!(
                av1_frame_header_bytes(
                    &seq,
                    &Av1FrameValues { is_key: true, loop_filter_level: bad_lf, ..Default::default() },
                ),
                Err(HeaderError::InvalidValue { field: "loop_filter_level", .. })
            ));
        }
        // Non-zero chroma with at least one non-zero luma level is valid.
        assert!(av1_frame_header_bytes(
            &seq,
            &Av1FrameValues {
                is_key: true,
                loop_filter_level: [12, 0, 7, 7],
                ..Default::default()
            },
        )
        .is_ok());

        // 5. Defensive checks on sequence fields (separate_uv_delta_q = false, monochrome, 128x128 SB).
        let mut seq_no_sep_uv = (*seq.obu()).clone();
        seq_no_sep_uv.color_config.separate_uv_delta_q = false;
        assert!(validate_and_build_frame_header(
            &seq_no_sep_uv,
            &Av1FrameValues {
                is_key: true,
                delta_q_u_dc: 1,
                delta_q_v_dc: 2,
                ..Default::default()
            },
        )
        .is_err());
        assert!(validate_and_build_frame_header(
            &seq_no_sep_uv,
            &Av1FrameValues {
                is_key: true,
                using_qmatrix: true,
                qm_u: 3,
                qm_v: 4,
                ..Default::default()
            },
        )
        .is_err());

        let mut seq_mono = (*seq.obu()).clone();
        seq_mono.color_config.mono_chrome = true;
        seq_mono.color_config.separate_uv_delta_q = false;
        seq_mono.num_planes = 1;
        assert!(validate_and_build_frame_header(
            &seq_mono,
            &Av1FrameValues { is_key: true, loop_filter_level: [10, 10, 5, 5], ..Default::default() },
        )
        .is_err());
        assert!(validate_and_build_frame_header(
            &seq_mono,
            &Av1FrameValues {
                is_key: true,
                cdef_uv_pri_strength: [2, 0, 0, 0, 0, 0, 0, 0],
                ..Default::default()
            },
        )
        .is_err());
        assert!(validate_and_build_frame_header(
            &seq_mono,
            &Av1FrameValues { is_key: true, loop_filter_level: [10, 10, 0, 0], ..Default::default() },
        )
        .is_ok());

        let mut seq_128 = (*seq.obu()).clone();
        seq_128.use_128x128_superblock = true;
        // 1920x1080 with 128x128 SB: sb_cols = 15, max_cols_log2 = 4 (vs 5 for 64x64 SB).
        assert!(validate_and_build_frame_header(
            &seq_128,
            &Av1FrameValues { is_key: true, tile_cols_log2: 5, ..Default::default() },
        )
        .is_err());
        assert!(validate_and_build_frame_header(
            &seq_128,
            &Av1FrameValues { is_key: true, tile_cols_log2: 1, ..Default::default() },
        )
        .is_ok());
    }
}
