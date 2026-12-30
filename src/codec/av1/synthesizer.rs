// Copyright 2024 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

use std::fmt;
use std::io::Cursor;
use std::io::Write;
use std::num::TryFromIntError;

use crate::codec::av1::helpers;
use crate::codec::av1::parser::BitDepth;
use crate::codec::av1::parser::ChromaSamplePosition;
use crate::codec::av1::parser::ColorPrimaries;
use crate::codec::av1::parser::FrameHeaderObu;
use crate::codec::av1::parser::FrameRestorationType;
use crate::codec::av1::parser::FrameType;
use crate::codec::av1::parser::InterpolationFilter;
use crate::codec::av1::parser::MatrixCoefficients;
use crate::codec::av1::parser::ObuHeader;
use crate::codec::av1::parser::ObuType;
use crate::codec::av1::parser::Profile;
use crate::codec::av1::parser::ReferenceFrameType;
use crate::codec::av1::parser::SequenceHeaderObu;
use crate::codec::av1::parser::TemporalDelimiterObu;
use crate::codec::av1::parser::TransferCharacteristics;
use crate::codec::av1::parser::TxMode;
use crate::codec::av1::parser::WarpModelType;
use crate::codec::av1::parser::FEATURE_BITS;
use crate::codec::av1::parser::FEATURE_MAX;
use crate::codec::av1::parser::FEATURE_SIGNED;
use crate::codec::av1::parser::MAX_NUM_OPERATING_POINTS;
use crate::codec::av1::parser::MAX_NUM_PLANES;
use crate::codec::av1::parser::MAX_SEGMENTS;
use crate::codec::av1::parser::MAX_TILE_AREA;
use crate::codec::av1::parser::MAX_TILE_COLS;
use crate::codec::av1::parser::MAX_TILE_ROWS;
use crate::codec::av1::parser::MAX_TILE_WIDTH;
use crate::codec::av1::parser::NUM_REF_FRAMES;
use crate::codec::av1::parser::PRIMARY_REF_NONE;
use crate::codec::av1::parser::REFS_PER_FRAME;
use crate::codec::av1::parser::SEG_LVL_MAX;
use crate::codec::av1::parser::SELECT_INTEGER_MV;
use crate::codec::av1::parser::SELECT_SCREEN_CONTENT_TOOLS;
use crate::codec::av1::parser::SUPERRES_DENOM_BITS;
use crate::codec::av1::parser::SUPERRES_DENOM_MIN;
use crate::codec::av1::parser::SUPERRES_NUM;
use crate::codec::av1::parser::TOTAL_REFS_PER_FRAME;
use crate::codec::av1::writer::ObuWriter;
use crate::codec::av1::writer::ObuWriterError;

mod private {
    pub trait ObuStruct {}
}

impl private::ObuStruct for SequenceHeaderObu {}

impl private::ObuStruct for TemporalDelimiterObu {}

impl private::ObuStruct for FrameHeaderObu {}

#[derive(Debug)]
pub enum SynthesizerError {
    Unsupported,
    InvalidSyntaxElementValue(&'static str),
    ConversionError(TryFromIntError),
    ObuWriter(ObuWriterError),
    Io(std::io::Error),
}

impl fmt::Display for SynthesizerError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            SynthesizerError::Unsupported => write!(f, "tried to synthesize unsupported settings"),
            SynthesizerError::InvalidSyntaxElementValue(x) => {
                write!(f, "invalid syntax element for value {}", x)
            }
            SynthesizerError::ConversionError(_) => write!(f, "integer conversion"),
            SynthesizerError::ObuWriter(_) => write!(f, "OBU writer"),
            SynthesizerError::Io(_) => write!(f, "io"),
        }
    }
}

impl std::error::Error for SynthesizerError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            SynthesizerError::Unsupported | SynthesizerError::InvalidSyntaxElementValue(_) => None,
            SynthesizerError::ConversionError(x) => Some(x),
            SynthesizerError::ObuWriter(x) => Some(x),
            SynthesizerError::Io(x) => Some(x),
        }
    }
}

impl From<TryFromIntError> for SynthesizerError {
    fn from(err: TryFromIntError) -> Self {
        SynthesizerError::ConversionError(err)
    }
}

impl From<ObuWriterError> for SynthesizerError {
    fn from(err: ObuWriterError) -> Self {
        SynthesizerError::ObuWriter(err)
    }
}

impl From<std::io::Error> for SynthesizerError {
    fn from(err: std::io::Error) -> Self {
        SynthesizerError::Io(err)
    }
}

pub type SynthesizerResult<T> = Result<T, SynthesizerError>;

/// Where a frame header OBU states the syntax a VA-API driver's rate control rewrites in a
/// packed frame header (`VAEncPictureParameterBufferAV1`'s `bit_offset_qindex`,
/// `bit_offset_loopfilter_params`, `bit_offset_cdef_params`, `size_in_bits_cdef_params`,
/// `byte_offset_frame_hdr_obu_size` and `size_in_bits_frame_hdr_obu`). Bit positions count
/// from the OBU's first bit, its `obu_header()`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FrameHeaderLayout {
    /// The first bit of `base_q_idx`.
    pub base_q_idx: u32,
    /// The first bit of `loop_filter_params()`; 0 where the header has none (a coded lossless
    /// frame, or one that allows intra block copy).
    pub loop_filter_params: u32,
    /// The first bit of `cdef_params()`; 0 where the header has none (CDEF off in the
    /// sequence, as for no loop filter).
    pub cdef_params: u32,
    /// The length of `cdef_params()` in bits; 0 where the header has none.
    pub cdef_params_size: u32,
    /// The byte `obu_size` starts at.
    pub obu_size_byte: u32,
    /// The whole OBU in bits, its trailing bits included.
    pub size_in_bits: u32,
}

impl FrameHeaderLayout {
    /// The layout of a payload that starts `start` bits into its OBU: the syntax it has moved
    /// by `start`, the syntax it lacks left at 0.
    fn located(self, start: u32) -> Self {
        let at = |bit: u32| if bit == 0 { 0 } else { bit + start };
        Self {
            base_q_idx: at(self.base_q_idx),
            loop_filter_params: at(self.loop_filter_params),
            cdef_params: at(self.cdef_params),
            ..self
        }
    }
}

/// Explicit per-delta update bitmasks for `loop_filter_params()` (AV1 5.9.11).
///
/// Bit `i` of `ref_deltas` (bits 0..8) sets `update_ref_delta` for reference `i`;
/// bit `i` of `mode_deltas` (bits 0..2) sets `update_mode_delta` for mode `i`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoopFilterDeltaUpdateMasks {
    pub ref_deltas: u8,
    pub mode_deltas: u8,
}

pub struct Synthesizer<'o, O: private::ObuStruct, W: Write> {
    writer: ObuWriter<W>,
    obu: &'o O,
    /// Where the frame header's synthesis put the syntax [`FrameHeaderLayout`] names, counted
    /// from the payload's first bit. Unused for the other OBUs.
    layout: FrameHeaderLayout,
    /// Optional explicit update masks for `loop_filter_params()` deltas.
    lf_delta_masks: Option<LoopFilterDeltaUpdateMasks>,
}

impl<'o, O, W> Synthesizer<'o, O, W>
where
    O: private::ObuStruct,
    W: Write,
{
    fn new(writer: W, obu: &'o O) -> Self {
        Self {
            writer: ObuWriter::new(writer),
            obu,
            layout: FrameHeaderLayout::default(),
            lf_delta_masks: None,
        }
    }

    /// Where the next bit goes, counted from the synthesizer's first.
    fn position(&self) -> SynthesizerResult<u32> {
        Ok(u32::try_from(self.writer.position())?)
    }

    fn f<T: Into<u32>>(&mut self, bits: usize, value: T) -> SynthesizerResult<()> {
        let value: u32 = value.into();
        if bits > 32 || (bits < 32 && value >= (1u32 << bits)) {
            return Err(SynthesizerError::InvalidSyntaxElementValue("f(n) overflow"));
        }
        self.writer.write_f(bits, value)?;
        Ok(())
    }

    fn leb128<T: Into<u32>>(&mut self, value: T) -> SynthesizerResult<()> {
        let value: u32 = value.into();
        self.writer.write_leb128(value, 0)?;
        Ok(())
    }

    fn uvlc<T: Into<u32>>(&mut self, value: T) -> SynthesizerResult<()> {
        self.writer.write_uvlc(value)?;
        Ok(())
    }

    fn su<T: Into<i32>>(&mut self, bits: usize, value: T) -> SynthesizerResult<()> {
        let value: i32 = value.into();
        if bits == 0 || bits > 31 {
            return Err(SynthesizerError::InvalidSyntaxElementValue("su(n) width"));
        }
        let half = 1i32 << (bits - 1);
        if value < -half || value >= half {
            return Err(SynthesizerError::InvalidSyntaxElementValue("su(n) overflow"));
        }
        self.writer.write_su(bits, value)?;
        Ok(())
    }

    fn invalid_element_value(&mut self, element: &'static str) -> SynthesizerResult<()> {
        Err(SynthesizerError::InvalidSyntaxElementValue(element))
    }

    /// Writes 5.3.2. OBU header syntax
    fn obu_header(&mut self, obu: &ObuHeader) -> SynthesizerResult<()> {
        self.f(1, /* obu_forbidden_bit */ 0u32)?;
        self.f(4, obu.obu_type as u32)?;
        self.f(1, obu.extension_flag)?;
        self.f(1, obu.has_size_field)?;
        self.f(1, /* obu_reserved_1bit */ 0u32)?;

        if obu.extension_flag {
            self.obu_extension_header(obu)?;
        }

        Ok(())
    }

    /// Writes AV1 5.3.3. OBU extension header syntax
    fn obu_extension_header(&mut self, obu: &ObuHeader) -> SynthesizerResult<()> {
        // AV1 5.3.3
        self.f(3, obu.temporal_id)?;
        self.f(2, obu.spatial_id)?;
        self.f(3, /* extension_header_reserved_3bits */ 0u32)?;

        Ok(())
    }

    fn obu_size(&mut self, size: u32) -> SynthesizerResult<()> {
        self.leb128(size)
    }

    /// Writes AV1 5.3.4. Trailing bits syntax
    fn trailing_bits(&mut self) -> SynthesizerResult<()> {
        self.f(1, /* trailing_one_bit */ 1u32)?;
        while !self.writer.aligned() {
            self.f(1, /* trailing_zero_bit */ 0u32)?;
        }

        Ok(())
    }

    /// Writes AV1 5.3.5. Byte alignment syntax (zero bits up to the next byte boundary).
    fn byte_alignment(&mut self) -> SynthesizerResult<()> {
        while !self.writer.aligned() {
            self.f(1, /* zero_bit */ 0u32)?;
        }

        Ok(())
    }
}

impl<'o, W> Synthesizer<'o, TemporalDelimiterObu, W>
where
    W: Write,
{
    pub fn synthesize(obu: &'o TemporalDelimiterObu, writer: W) -> SynthesizerResult<()> {
        let mut s = Self::new(writer, obu);

        if obu.obu_header.obu_type != ObuType::TemporalDelimiter {
            s.invalid_element_value("obu_type")?;
        }

        s.obu_header(&obu.obu_header)?;

        if obu.obu_header.has_size_field {
            s.obu_size(0u32)?;
        }

        Ok(())
    }
}

impl<'o, W> Synthesizer<'o, SequenceHeaderObu, W>
where
    W: Write,
{
    pub fn synthesize(obu: &'o SequenceHeaderObu, mut writer: W) -> SynthesizerResult<()> {
        let mut s = Synthesizer::new(&mut writer, obu);

        if obu.obu_header.obu_type != ObuType::SequenceHeader {
            s.invalid_element_value("obu_type")?;
        }

        s.obu_header(&obu.obu_header)?;

        if !obu.obu_header.has_size_field {
            s.sequence_header_obu()?;
            s.trailing_bits()?;
            return Ok(());
        }

        let mut buf = Vec::<u8>::new();
        let mut buffered = Synthesizer::new(&mut buf, obu);
        buffered.sequence_header_obu()?;
        buffered.trailing_bits()?;
        drop(buffered);

        s.obu_size(buf.len() as u32)?;
        drop(s);

        writer.write_all(&buf)?;

        Ok(())
    }

    /// Writes AV1 5.5.1. General sequence header OBU syntax
    fn sequence_header_obu(&mut self) -> SynthesizerResult<()> {
        self.f(3, self.obu.seq_profile as u32)?;
        self.f(1, self.obu.still_picture)?;
        self.f(1, self.obu.reduced_still_picture_header)?;

        if self.obu.reduced_still_picture_header {
            if !self.obu.still_picture {
                self.invalid_element_value("still_picture")?;
            }
            if self.obu.timing_info_present_flag {
                self.invalid_element_value("timing_info_present_flag")?;
            }
            if self.obu.decoder_model_info_present_flag {
                self.invalid_element_value("decoder_model_info_present_flag")?;
            }
            if self.obu.initial_display_delay_present_flag {
                self.invalid_element_value("initial_display_delay_present_flag")?
            }
            if self.obu.operating_points_cnt_minus_1 != 0 {
                self.invalid_element_value("operating_points_cnt_minus_1")?
            }
            if self.obu.operating_points[0].idc != 0 {
                self.invalid_element_value("operating_point_idc")?
            }

            self.f(5, self.obu.operating_points[0].seq_level_idx)?;

            if self.obu.operating_points[0].decoder_model_present_for_this_op {
                self.invalid_element_value("decoder_model_present_for_this_op")?
            }
            if self.obu.operating_points[0].initial_display_delay_present_for_this_op {
                self.invalid_element_value("initial_display_delay_present_for_this_op")?
            }
        } else {
            self.f(1, self.obu.timing_info_present_flag)?;
            if self.obu.timing_info_present_flag {
                self.timing_info()?;
                self.f(1, self.obu.decoder_model_info_present_flag)?;
                if self.obu.decoder_model_info_present_flag {
                    self.decoder_model_info()?;
                }
            } else if self.obu.decoder_model_info_present_flag {
                self.invalid_element_value("decoder_model_info_present_flag")?;
            }

            self.f(1, self.obu.initial_display_delay_present_flag)?;

            if self.obu.operating_points_cnt_minus_1 as usize >= MAX_NUM_OPERATING_POINTS {
                self.invalid_element_value("operating_points_cnt_minus_1")?;
            }
            self.f(5, self.obu.operating_points_cnt_minus_1)?;
            for i in 0..=self.obu.operating_points_cnt_minus_1 {
                let op = &self.obu.operating_points[i as usize];

                self.f(12, op.idc)?;
                self.f(5, op.seq_level_idx)?;
                if op.seq_level_idx > 7 {
                    self.f(1, op.seq_tier)?;
                } else if op.seq_tier != 0 {
                    self.invalid_element_value("seq_tier")?;
                }

                if self.obu.decoder_model_info_present_flag {
                    self.f(1, op.decoder_model_present_for_this_op)?;
                    if op.decoder_model_present_for_this_op {
                        self.operating_parameters_info(i as usize)?;
                    }
                } else if op.decoder_model_present_for_this_op {
                    self.invalid_element_value("decoder_model_present_for_this_op")?;
                }

                if self.obu.initial_display_delay_present_flag {
                    self.f(1, op.initial_display_delay_present_for_this_op)?;
                    if op.initial_display_delay_present_for_this_op {
                        self.f(4, op.initial_display_delay_minus_1)?;
                    }
                }
            }
        }

        let bits = u16::BITS - self.obu.max_frame_width_minus_1.leading_zeros();
        if self.obu.frame_width_bits_minus_1 as u32 + 1 < bits {
            self.invalid_element_value("frame_width_bits_minus_1")?;
        }

        let bits = u16::BITS - self.obu.max_frame_height_minus_1.leading_zeros();
        if self.obu.frame_height_bits_minus_1 as u32 + 1 < bits {
            self.invalid_element_value("frame_height_bits_minus_1")?;
        }

        self.f(4, self.obu.frame_width_bits_minus_1)?;
        self.f(4, self.obu.frame_height_bits_minus_1)?;

        let n = self.obu.frame_width_bits_minus_1 as usize + 1;
        if (n as u32) < u16::BITS - self.obu.max_frame_width_minus_1.leading_zeros() {
            self.invalid_element_value("max_frame_width_minus_1")?;
        }
        self.f(n, self.obu.max_frame_width_minus_1)?;

        let n = self.obu.frame_height_bits_minus_1 as usize + 1;
        if (n as u32) < u16::BITS - self.obu.max_frame_height_minus_1.leading_zeros() {
            self.invalid_element_value("max_frame_height_minus_1")?;
        }
        self.f(n, self.obu.max_frame_height_minus_1)?;

        if self.obu.reduced_still_picture_header {
            if self.obu.frame_id_numbers_present_flag {
                self.invalid_element_value("frame_id_numbers_present_flag")?;
            }
        } else {
            self.f(1, self.obu.frame_id_numbers_present_flag)?;
        }

        if self.obu.frame_id_numbers_present_flag {
            self.f(4, self.obu.delta_frame_id_length_minus_2)?;
            self.f(3, self.obu.additional_frame_id_length_minus_1)?;
            let id_len = self
                .obu
                .additional_frame_id_length_minus_1
                .checked_add(self.obu.delta_frame_id_length_minus_2)
                .and_then(|v| v.checked_add(3));
            if !matches!(id_len, Some(len) if len <= 16) {
                self.invalid_element_value("frame_id_length")?;
            }
        }

        self.f(1, self.obu.use_128x128_superblock)?;
        self.f(1, self.obu.enable_filter_intra)?;
        self.f(1, self.obu.enable_intra_edge_filter)?;

        if self.obu.reduced_still_picture_header {
            if self.obu.enable_interintra_compound {
                self.invalid_element_value("enable_interintra_compound")?;
            }
            if self.obu.enable_masked_compound {
                self.invalid_element_value("enable_masked_compound")?;
            }
            if self.obu.enable_warped_motion {
                self.invalid_element_value("enable_warped_motion")?;
            }
            if self.obu.enable_dual_filter {
                self.invalid_element_value("enable_dual_filter")?;
            }
            if self.obu.enable_order_hint {
                self.invalid_element_value("enable_order_hint")?;
            }
            if self.obu.enable_jnt_comp {
                self.invalid_element_value("enable_jnt_comp")?;
            }
            if self.obu.enable_ref_frame_mvs {
                self.invalid_element_value("enable_ref_frame_mvs")?;
            }
            if self.obu.seq_force_screen_content_tools != SELECT_SCREEN_CONTENT_TOOLS as u32 {
                self.invalid_element_value("seq_force_screen_content_tools")?;
            }
            if self.obu.seq_force_integer_mv != SELECT_INTEGER_MV as u32 {
                self.invalid_element_value("seq_force_integer_mv")?;
            }
            if self.obu.order_hint_bits != 0 {
                self.invalid_element_value("OrderHintBits")?;
            }
        } else {
            self.f(1, self.obu.enable_interintra_compound)?;
            self.f(1, self.obu.enable_masked_compound)?;
            self.f(1, self.obu.enable_warped_motion)?;
            self.f(1, self.obu.enable_dual_filter)?;
            self.f(1, self.obu.enable_order_hint)?;

            if self.obu.enable_order_hint {
                self.f(1, self.obu.enable_jnt_comp)?;
                self.f(1, self.obu.enable_ref_frame_mvs)?;
            } else {
                if self.obu.enable_jnt_comp {
                    self.invalid_element_value("enable_jnt_comp")?;
                }
                if self.obu.enable_ref_frame_mvs {
                    self.invalid_element_value("enable_ref_frame_mvs")?;
                }
            }

            self.f(1, self.obu.seq_choose_screen_content_tools)?;
            if self.obu.seq_choose_screen_content_tools {
                if self.obu.seq_force_screen_content_tools != SELECT_SCREEN_CONTENT_TOOLS as u32 {
                    self.invalid_element_value("seq_force_screen_content_tools")?;
                }
            } else {
                self.f(1, self.obu.seq_force_screen_content_tools)?;
            }

            if self.obu.seq_force_screen_content_tools > 0 {
                self.f(1, self.obu.seq_choose_integer_mv)?;
                if self.obu.seq_choose_integer_mv {
                    if self.obu.seq_force_integer_mv != SELECT_INTEGER_MV as u32 {
                        self.invalid_element_value("seq_force_integer_mv")?;
                    }
                } else {
                    self.f(1, self.obu.seq_force_integer_mv)?;
                }
            } else if self.obu.seq_force_integer_mv != SELECT_INTEGER_MV as u32 {
                self.invalid_element_value("seq_force_integer_mv")?;
            }

            if self.obu.enable_order_hint {
                self.f(3, self.obu.order_hint_bits_minus_1 as u32)?;
                if self.obu.order_hint_bits != self.obu.order_hint_bits_minus_1 + 1 {
                    self.invalid_element_value("OrderHintBits")?;
                }
            } else if self.obu.order_hint_bits != 0 {
                self.invalid_element_value("OrderHintBits")?;
            }
        }

        self.f(1, self.obu.enable_superres)?;
        self.f(1, self.obu.enable_cdef)?;
        self.f(1, self.obu.enable_restoration)?;
        self.color_config()?;
        self.f(1, self.obu.film_grain_params_present)?;

        Ok(())
    }

    /// Writes AV1 5.5.2. Color config syntax
    fn color_config(&mut self) -> SynthesizerResult<()> {
        let cc = &self.obu.color_config;

        self.f(1, cc.high_bitdepth)?;
        if matches!(self.obu.seq_profile, Profile::Profile2) && cc.high_bitdepth {
            self.f(1, cc.twelve_bit)?;

            if (cc.twelve_bit && self.obu.bit_depth != BitDepth::Depth12)
                || (!cc.twelve_bit && self.obu.bit_depth != BitDepth::Depth10)
            {
                self.invalid_element_value("BitDepth")?;
            }
        } else if self.obu.seq_profile <= Profile::Profile2
            && ((cc.high_bitdepth && self.obu.bit_depth != BitDepth::Depth10)
                || (!cc.high_bitdepth && self.obu.bit_depth != BitDepth::Depth8))
        {
            self.invalid_element_value("BitDepth")?;
        }

        if matches!(self.obu.seq_profile, Profile::Profile1) {
            if cc.mono_chrome {
                self.invalid_element_value("mono_chrome")?;
            }
        } else {
            self.f(1, cc.mono_chrome)?;
        }

        if (cc.mono_chrome && self.obu.num_planes != 1)
            || (!cc.mono_chrome && self.obu.num_planes != 3)
        {
            self.invalid_element_value("NumPlanes")?;
        }

        self.f(1, cc.color_description_present_flag)?;
        if cc.color_description_present_flag {
            self.f(8, cc.color_primaries as u32)?;
            self.f(8, cc.transfer_characteristics as u32)?;
            self.f(8, cc.matrix_coefficients as u32)?;
        } else {
            if !matches!(cc.color_primaries, ColorPrimaries::Unspecified) {
                self.invalid_element_value("color_primaries")?;
            }
            if !matches!(cc.transfer_characteristics, TransferCharacteristics::Unspecified) {
                self.invalid_element_value("transfer_characteristics")?;
            }
            if !matches!(cc.matrix_coefficients, MatrixCoefficients::Unspecified) {
                self.invalid_element_value("matrix_coefficients")?;
            }
        }

        if cc.mono_chrome {
            self.f(1, cc.color_range)?;

            if !cc.subsampling_x {
                self.invalid_element_value("subsampling_x")?;
            }
            if !cc.subsampling_y {
                self.invalid_element_value("subsampling_y")?;
            }
            if !matches!(cc.chroma_sample_position, ChromaSamplePosition::Unknown) {
                self.invalid_element_value("chroma_sample_position")?;
            }
            if !matches!(cc.chroma_sample_position, ChromaSamplePosition::Unknown) {
                self.invalid_element_value("chroma_sample_position")?;
            }
            if cc.separate_uv_delta_q {
                self.invalid_element_value("separate_uv_delta_q")?;
            }

            return Ok(());
        } else if matches!(cc.color_primaries, ColorPrimaries::Bt709)
            && matches!(cc.transfer_characteristics, TransferCharacteristics::Srgb)
            && matches!(cc.matrix_coefficients, MatrixCoefficients::Identity)
        {
            if !cc.color_range {
                self.invalid_element_value("color_range")?;
            }
            if cc.subsampling_x {
                self.invalid_element_value("subsampling_x")?;
            }
            if cc.subsampling_y {
                self.invalid_element_value("subsampling_y")?;
            }
        } else {
            self.f(1, cc.color_range)?;

            match self.obu.seq_profile {
                Profile::Profile0 => {
                    if !cc.subsampling_x {
                        self.invalid_element_value("subsampling_x")?;
                    }
                    if !cc.subsampling_y {
                        self.invalid_element_value("subsampling_y")?;
                    }
                }
                Profile::Profile1 => {
                    if cc.subsampling_x {
                        self.invalid_element_value("subsampling_x")?;
                    }
                    if cc.subsampling_y {
                        self.invalid_element_value("subsampling_y")?;
                    }
                }
                _ => {
                    if matches!(self.obu.bit_depth, BitDepth::Depth12) {
                        self.f(1, cc.subsampling_x)?;
                        if cc.subsampling_x {
                            self.f(1, cc.subsampling_y)?;
                        } else if cc.subsampling_y {
                            self.invalid_element_value("subsampling_y")?;
                        }
                    } else {
                        if !cc.subsampling_x {
                            self.invalid_element_value("subsampling_x")?;
                        }
                        if cc.subsampling_y {
                            self.invalid_element_value("subsampling_y")?;
                        }
                    }
                }
            }

            if cc.subsampling_x && cc.subsampling_y {
                self.f(2, cc.chroma_sample_position as u32)?;
            }
        }

        self.f(1, cc.separate_uv_delta_q)?;

        Ok(())
    }

    /// Writes AV1 5.5.3. Timing info syntax
    fn timing_info(&mut self) -> SynthesizerResult<()> {
        // AV1 5.5.3
        let ti = &self.obu.timing_info;

        self.f(32, ti.num_units_in_display_tick)?;
        self.f(32, ti.time_scale)?;
        self.f(1, ti.equal_picture_interval)?;
        if ti.equal_picture_interval {
            self.uvlc(ti.num_ticks_per_picture_minus_1)?;
        }

        Ok(())
    }

    /// Writes AV1 5.5.4. Decoder model info syntax
    fn decoder_model_info(&mut self) -> SynthesizerResult<()> {
        let dm = &self.obu.decoder_model_info;

        self.f(5, dm.buffer_delay_length_minus_1)?;
        self.f(32, dm.num_units_in_decoding_tick)?;
        self.f(5, dm.buffer_removal_time_length_minus_1)?;
        self.f(5, dm.frame_presentation_time_length_minus_1)?;

        Ok(())
    }

    /// Writes AV1 5.5.5. Operating parameters info syntax
    fn operating_parameters_info(&mut self, i: usize) -> SynthesizerResult<()> {
        let op = &self.obu.operating_points[i];

        let n = usize::from(self.obu.decoder_model_info.buffer_delay_length_minus_1) + 1;
        self.f(n, op.decoder_buffer_delay)?;
        self.f(n, op.encoder_buffer_delay)?;
        self.f(1, op.low_delay_mode_flag)?;

        Ok(())
    }
}

impl<'o, W> Synthesizer<'o, FrameHeaderObu, W>
where
    W: Write,
{
    pub fn synthesize(
        obu: &'o FrameHeaderObu,
        sequence: &'o SequenceHeaderObu,
        writer: W,
    ) -> SynthesizerResult<()> {
        Self::synthesize_with_layout(obu, sequence, 0, writer).map(|_| ())
    }

    /// [`Self::synthesize`], with `obu_size` (where the OBU has one) coded in exactly
    /// `obu_size_bytes` bytes where that is not 0, and the [`FrameHeaderLayout`] of what it
    /// wrote. A VA-API driver that rewrites a packed frame header's quantizer and filters
    /// (`VAConfigAttribEncAV1Ext2::obu_size_bytes_minus1`) has the OBU's size field take a fixed
    /// length, so the rewrite moves nothing ahead of it.
    pub fn synthesize_with_layout(
        obu: &'o FrameHeaderObu,
        sequence: &'o SequenceHeaderObu,
        obu_size_bytes: usize,
        mut writer: W,
    ) -> SynthesizerResult<FrameHeaderLayout> {
        let mut s = Synthesizer::new(&mut writer, obu);

        if obu.obu_header.obu_type != ObuType::FrameHeader {
            s.invalid_element_value("obu_type")?;
        }

        s.obu_header(&obu.obu_header)?;
        let obu_size_byte = s.position()? / 8;

        if !obu.obu_header.has_size_field {
            s.frame_header_obu(sequence)?;
            s.trailing_bits()?;
            let mut layout = s.layout.located(0);
            layout.obu_size_byte = 0;
            layout.size_in_bits = s.position()?;
            return Ok(layout);
        }

        let mut buf = [0u8; 512];
        let (payload, size) = {
            let mut cursor = Cursor::new(&mut buf[..]);
            let mut buffered = Synthesizer::new(&mut cursor, obu);
            buffered.frame_header_obu(sequence)?;
            buffered.trailing_bits()?;
            let payload = buffered.layout;
            drop(buffered);
            let len = usize::try_from(cursor.position())
                .map_err(|_| SynthesizerError::InvalidSyntaxElementValue("obu_size"))?;
            (payload, u32::try_from(len)?)
        };
        if obu_size_bytes == 0 {
            s.obu_size(size)?;
        } else {
            // A `leb128()` takes at most 8 bytes of 7 bits each (4.10.5).
            if obu_size_bytes > 8 || u64::from(size) >> (7 * obu_size_bytes) != 0 {
                return Err(SynthesizerError::InvalidSyntaxElementValue("obu_size"));
            }
            s.writer.write_leb128(size, obu_size_bytes)?;
        }
        let payload_start = s.position()?;
        drop(s);

        writer.write_all(&buf[..size as usize])?;

        let mut layout = payload.located(payload_start);
        layout.obu_size_byte = obu_size_byte;
        layout.size_in_bits = payload_start + size * 8;
        Ok(layout)
    }

    /// Writes the byte-aligned uncompressed frame header payload (without OBU header, size, or
    /// trailing 1-bit) into `writer`, as carried at the start of an `OBU_FRAME` (AV1 5.10).
    pub fn synthesize_frame_header_aligned(
        obu: &'o FrameHeaderObu,
        sequence: &'o SequenceHeaderObu,
        lf_delta_masks: Option<LoopFilterDeltaUpdateMasks>,
        writer: W,
    ) -> SynthesizerResult<usize> {
        // AV1 6.8.1: if obu_type is OBU_FRAME, show_existing_frame must be 0.
        if obu.show_existing_frame {
            return Err(SynthesizerError::InvalidSyntaxElementValue("show_existing_frame"));
        }
        let mut s = Synthesizer::new(writer, obu);
        s.lf_delta_masks = lf_delta_masks;
        s.frame_header_obu(sequence)?;
        s.byte_alignment()?;
        let bits = s.position()?;
        Ok((bits / 8) as usize)
    }

    /// Synthesizes a complete `OBU_FRAME` (AV1 5.10 + 5.11.1): OBU header, optional `obu_size`,
    /// uncompressed frame header, zero byte alignment, and tile group, all into `writer` with
    /// zero heap allocations.
    pub fn synthesize_frame(
        obu: &'o FrameHeaderObu,
        sequence: &'o SequenceHeaderObu,
        tiles: &[&[u8]],
        writer: W,
    ) -> SynthesizerResult<()> {
        Self::synthesize_frame_with_masks(obu, sequence, None, tiles, writer)
    }

    /// [`Self::synthesize_frame`] with explicit `update_ref_delta` / `update_mode_delta` bitmasks
    /// for `loop_filter_params()`.
    pub fn synthesize_frame_with_masks(
        obu: &'o FrameHeaderObu,
        sequence: &'o SequenceHeaderObu,
        lf_delta_masks: Option<LoopFilterDeltaUpdateMasks>,
        tiles: &[&[u8]],
        mut writer: W,
    ) -> SynthesizerResult<()> {
        if obu.obu_header.obu_type != ObuType::Frame {
            return Err(SynthesizerError::InvalidSyntaxElementValue("obu_type"));
        }
        // AV1 6.8.1: if obu_type is OBU_FRAME, show_existing_frame must be 0.
        if obu.show_existing_frame {
            return Err(SynthesizerError::InvalidSyntaxElementValue("show_existing_frame"));
        }

        let mut hdr_buf = [0u8; 512];
        let hdr_len = {
            let mut cursor = Cursor::new(&mut hdr_buf[..]);
            Synthesizer::<FrameHeaderObu, _>::synthesize_frame_header_aligned(
                obu,
                sequence,
                lf_delta_masks,
                &mut cursor,
            )?
        };

        let num_tiles = usize::try_from(obu.tile_info.tile_cols)
            .ok()
            .and_then(|c| usize::try_from(obu.tile_info.tile_rows).ok().and_then(|r| c.checked_mul(r)))
            .ok_or(SynthesizerError::InvalidSyntaxElementValue("tile_count"))?;
        if num_tiles == 0 || tiles.len() != num_tiles {
            return Err(SynthesizerError::InvalidSyntaxElementValue("tile_count"));
        }

        let tsb = if num_tiles > 1 {
            let tsb = obu.tile_info.tile_size_bytes as usize;
            if !(1..=4).contains(&tsb) {
                return Err(SynthesizerError::InvalidSyntaxElementValue("tile_size_bytes"));
            }
            tsb
        } else {
            0
        };
        let max_tile_size_minus_1: u64 = if tsb > 0 { (1u64 << (8 * tsb)) - 1 } else { 0 };

        let mut tile_group_len: usize = if num_tiles > 1 { 1 } else { 0 };
        for (idx, tile) in tiles.iter().enumerate() {
            if tile.is_empty() {
                return Err(SynthesizerError::InvalidSyntaxElementValue("tile_size"));
            }
            if idx + 1 < num_tiles {
                if ((tile.len() - 1) as u64) > max_tile_size_minus_1 {
                    return Err(SynthesizerError::InvalidSyntaxElementValue("tile_size"));
                }
                tile_group_len = tile_group_len
                    .checked_add(tsb)
                    .ok_or(SynthesizerError::InvalidSyntaxElementValue("obu_size"))?;
            }
            tile_group_len = tile_group_len
                .checked_add(tile.len())
                .ok_or(SynthesizerError::InvalidSyntaxElementValue("obu_size"))?;
        }

        let total_payload = hdr_len
            .checked_add(tile_group_len)
            .ok_or(SynthesizerError::InvalidSyntaxElementValue("obu_size"))?;
        let obu_size = u32::try_from(total_payload)?;

        {
            let mut s = Synthesizer::new(&mut writer, obu);
            s.obu_header(&obu.obu_header)?;
            if obu.obu_header.has_size_field {
                s.obu_size(obu_size)?;
            }
        }

        writer.write_all(&hdr_buf[..hdr_len])?;

        if num_tiles > 1 {
            // AV1 5.11.1 / 6.10.1: `tile_start_and_end_present_flag` must be 0 in OBU_FRAME,
            // followed by 7 alignment zero bits -> one 0x00 byte.
            writer.write_all(&[0u8])?;
        }
        for (idx, tile) in tiles.iter().enumerate() {
            if idx + 1 < num_tiles {
                let le = ((tile.len() - 1) as u32).to_le_bytes();
                writer.write_all(&le[..tsb])?;
            }
            writer.write_all(tile)?;
        }

        Ok(())
    }

    /// Writes AV1 5.9.1. General frame header OBU syntax
    fn frame_header_obu(&mut self, sequence: &'o SequenceHeaderObu) -> SynthesizerResult<()> {
        self.uncompressed_header(sequence)
    }

    /// Writes AV1 5.9.2. Uncompressed header syntax
    fn uncompressed_header(&mut self, sequence: &'o SequenceHeaderObu) -> SynthesizerResult<()> {
        const ALL_FRAMES: u32 = (1 << NUM_REF_FRAMES) - 1;

        if sequence.num_planes != 1 && sequence.num_planes != 3 {
            self.invalid_element_value("NumPlanes")?;
        }

        if sequence.enable_order_hint {
            if !(1..=8).contains(&sequence.order_hint_bits) {
                self.invalid_element_value("OrderHintBits")?;
            }
            if sequence.order_hint_bits != sequence.order_hint_bits_minus_1 + 1 {
                self.invalid_element_value("order_hint_bits_minus_1")?;
            }
        } else if sequence.order_hint_bits != 0 {
            self.invalid_element_value("OrderHintBits")?;
        }

        // idLen (AV1 5.5.1 / 6.4.1: <= 16 when frame_id_numbers_present_flag is 1).
        let id_len = if sequence.frame_id_numbers_present_flag {
            let len = sequence
                .additional_frame_id_length_minus_1
                .checked_add(sequence.delta_frame_id_length_minus_2)
                .and_then(|v| v.checked_add(3))
                .ok_or(SynthesizerError::InvalidSyntaxElementValue("frame_id_length"))?;
            if len > 16 {
                self.invalid_element_value("frame_id_length")?;
            }
            usize::try_from(len)?
        } else {
            0
        };

        if sequence.reduced_still_picture_header {
            if self.obu.show_existing_frame {
                self.invalid_element_value("show_existing_frame")?;
            }
            if !matches!(self.obu.frame_type, FrameType::KeyFrame) {
                self.invalid_element_value("frame_type")?;
            }
            if !self.obu.show_frame {
                self.invalid_element_value("show_frame")?;
            }
            if self.obu.showable_frame {
                self.invalid_element_value("showable_frame")?;
            }
            if !self.obu.frame_is_intra {
                self.invalid_element_value("FrameIsIntra")?;
            }
        } else {
            self.f(1, self.obu.show_existing_frame)?;
            if self.obu.show_existing_frame {
                self.f(3, self.obu.frame_to_show_map_idx)?;

                if sequence.decoder_model_info_present_flag
                    && !sequence.timing_info.equal_picture_interval
                {
                    self.temporal_point_info(sequence)?;
                }

                if sequence.frame_id_numbers_present_flag {
                    self.f(id_len, self.obu.display_frame_id)?;
                }
                return Ok(());
            }

            self.f(2, self.obu.frame_type as u32)?;
            if self.obu.frame_is_intra
                ^ matches!(self.obu.frame_type, FrameType::IntraOnlyFrame | FrameType::KeyFrame)
            {
                self.invalid_element_value("FrameIsIntra")?;
            }

            self.f(1, self.obu.show_frame)?;
            if self.obu.show_frame
                && sequence.decoder_model_info_present_flag
                && !sequence.timing_info.equal_picture_interval
            {
                self.temporal_point_info(sequence)?;
            }

            if self.obu.show_frame {
                if self.obu.showable_frame ^ !matches!(self.obu.frame_type, FrameType::KeyFrame) {
                    self.invalid_element_value("showable_frame")?;
                }
            } else {
                self.f(1, self.obu.showable_frame)?;
            }

            if matches!(self.obu.frame_type, FrameType::SwitchFrame)
                || (matches!(self.obu.frame_type, FrameType::KeyFrame) && self.obu.show_frame)
            {
                if !self.obu.error_resilient_mode {
                    self.invalid_element_value("error_resilient_mode")?;
                }
            } else {
                self.f(1, self.obu.error_resilient_mode)?;
            }
        }

        self.f(1, self.obu.disable_cdf_update)?;
        if sequence.seq_force_screen_content_tools == SELECT_SCREEN_CONTENT_TOOLS as u32 {
            self.f(1, self.obu.allow_screen_content_tools)?;
        } else if self.obu.allow_screen_content_tools != sequence.seq_force_screen_content_tools {
            self.invalid_element_value("allow_screen_content_tools")?;
        }

        if self.obu.allow_screen_content_tools != 0 {
            if sequence.seq_force_integer_mv == SELECT_INTEGER_MV as u32 {
                self.f(1, self.obu.force_integer_mv)?;
            } else if self.obu.force_integer_mv != sequence.seq_force_integer_mv {
                self.invalid_element_value("force_integer_mv")?;
            }
        } else if self.obu.force_integer_mv != 0
            && !(self.obu.frame_is_intra && self.obu.force_integer_mv == 1)
        {
            self.invalid_element_value("force_integer_mv")?;
        }

        if sequence.frame_id_numbers_present_flag {
            self.f(id_len, self.obu.current_frame_id)?;
        } else if self.obu.current_frame_id != 0 {
            self.invalid_element_value("current_frame_id")?;
        }

        if matches!(self.obu.frame_type, FrameType::SwitchFrame) {
            if !self.obu.frame_size_override_flag {
                self.invalid_element_value("frame_size_override_flag")?;
            }
        } else if sequence.reduced_still_picture_header {
            if self.obu.frame_size_override_flag {
                self.invalid_element_value("frame_size_override_flag")?;
            }
        } else {
            self.f(1, self.obu.frame_size_override_flag)?;
        }

        if sequence.enable_order_hint {
            self.f(sequence.order_hint_bits as usize, self.obu.order_hint)?;
        } else if self.obu.order_hint != 0 {
            self.invalid_element_value("order_hint")?;
        }

        if self.obu.frame_is_intra || self.obu.error_resilient_mode {
            if self.obu.primary_ref_frame != PRIMARY_REF_NONE {
                self.invalid_element_value("primary_ref_frame")?;
            }
        } else {
            self.f(3, self.obu.primary_ref_frame)?;
        }

        if sequence.decoder_model_info_present_flag {
            self.f(1, self.obu.buffer_removal_time_present_flag)?;

            if self.obu.buffer_removal_time_present_flag {
                if sequence.operating_points_cnt_minus_1 as usize >= MAX_NUM_OPERATING_POINTS {
                    self.invalid_element_value("operating_points_cnt_minus_1")?;
                }
                if sequence.decoder_model_info.buffer_removal_time_length_minus_1 >= 32 {
                    self.invalid_element_value("buffer_removal_time_length_minus_1")?;
                }
                if self.obu.obu_header.temporal_id >= 8 || self.obu.obu_header.spatial_id >= 4 {
                    self.invalid_element_value("obu_extension_header")?;
                }
                let n =
                    usize::from(sequence.decoder_model_info.buffer_removal_time_length_minus_1) + 1;

                for op_num in 0..=sequence.operating_points_cnt_minus_1 as usize {
                    let op = &sequence.operating_points[op_num];
                    if op.decoder_model_present_for_this_op {
                        let in_temporal_layer =
                            (op.idc >> self.obu.obu_header.temporal_id) & 1 != 0;
                        let in_spatial_layer =
                            (op.idc >> (self.obu.obu_header.spatial_id + 8)) & 1 != 0;

                        if op.idc == 0 || (in_temporal_layer && in_spatial_layer) {
                            self.f(n, self.obu.buffer_removal_time[op_num])?;
                        }
                    }
                }
            }
        } else if self.obu.buffer_removal_time_present_flag {
            self.invalid_element_value("buffer_removal_time_present_flag")?;
        }

        if matches!(self.obu.frame_type, FrameType::SwitchFrame)
            || (matches!(self.obu.frame_type, FrameType::KeyFrame) && self.obu.show_frame)
        {
            if self.obu.refresh_frame_flags != ALL_FRAMES {
                self.invalid_element_value("refresh_frame_flags")?;
            }
        } else {
            self.f(8, self.obu.refresh_frame_flags)?;
        }

        if (!self.obu.frame_is_intra || self.obu.refresh_frame_flags != ALL_FRAMES)
            && self.obu.error_resilient_mode
            && sequence.enable_order_hint
        {
            for i in 0..NUM_REF_FRAMES {
                self.f(sequence.order_hint_bits as usize, self.obu.ref_order_hint[i])?;
            }
        }

        if self.obu.frame_is_intra {
            self.frame_size(sequence)?;
            self.render_size()?;

            if self.obu.allow_screen_content_tools != 0
                && self.obu.upscaled_width == self.obu.frame_width
            {
                self.f(1, self.obu.allow_intrabc)?;
            } else if self.obu.allow_intrabc {
                self.invalid_element_value("allow_intrabc")?;
            }
        } else {
            if self.obu.allow_intrabc {
                self.invalid_element_value("allow_intrabc")?;
            }
            if sequence.frame_id_numbers_present_flag {
                // FrameHeaderObu does not carry per-reference frame IDs or delta_frame_id_minus_1
                // values required to synthesize inter-frame delta_frame_id_minus_1 (AV1 5.9.2).
                return Err(SynthesizerError::Unsupported);
            }

            if !sequence.enable_order_hint {
                if self.obu.frame_refs_short_signaling {
                    self.invalid_element_value("frame_refs_short_signaling")?;
                }
            } else {
                self.f(1, self.obu.frame_refs_short_signaling)?;
                if self.obu.frame_refs_short_signaling {
                    self.f(3, self.obu.last_frame_idx)?;
                    self.f(3, self.obu.gold_frame_idx)?;
                }
            }

            for i in 0..REFS_PER_FRAME {
                let ref_frame_idx = self.obu.ref_frame_idx[i] as u32;
                if !self.obu.frame_refs_short_signaling {
                    self.f(3, ref_frame_idx)?;
                }
            }

            if self.obu.frame_size_override_flag && !self.obu.error_resilient_mode {
                self.frame_size_with_refs()?;
            } else {
                self.frame_size(sequence)?;
                self.render_size()?;
            }

            if self.obu.force_integer_mv != 0 {
                if self.obu.allow_high_precision_mv {
                    self.invalid_element_value("allow_high_precision_mv")?;
                }
            } else {
                self.f(1, self.obu.allow_high_precision_mv)?;
            }

            self.read_interpolation_filter()?;
            self.f(1, self.obu.is_motion_mode_switchable)?;

            if self.obu.error_resilient_mode || !sequence.enable_ref_frame_mvs {
                if self.obu.use_ref_frame_mvs {
                    self.invalid_element_value("use_ref_frame_mvs")?;
                }
            } else {
                self.f(1, self.obu.use_ref_frame_mvs)?;
            }
        }

        if sequence.reduced_still_picture_header || self.obu.disable_cdf_update {
            if !self.obu.disable_frame_end_update_cdf {
                self.invalid_element_value("disable_frame_end_update_cdf")?
            }
        } else {
            self.f(1, self.obu.disable_frame_end_update_cdf)?;
        }

        self.tile_info(sequence)?;
        self.quantization_params(sequence)?;
        self.segmentation_params()?;

        self.delta_q_params()?;
        self.delta_lf_params()?;

        if self.obu.coded_lossless && self.obu.lossless_array != [true; MAX_SEGMENTS] {
            self.invalid_element_value("CodedLossless")?;
        }

        if self.obu.all_lossless
            ^ (self.obu.coded_lossless && self.obu.frame_width == self.obu.upscaled_width)
        {
            self.invalid_element_value("AllLossless")?;
        }

        self.loop_filter_params(sequence)?;
        self.cdef_params(sequence)?;
        self.lr_params(sequence)?;
        self.read_tx_mode()?;
        self.frame_reference_mode()?;
        self.skip_mode_params(sequence)?;

        if self.obu.frame_is_intra
            || self.obu.error_resilient_mode
            || !sequence.enable_warped_motion
        {
            if self.obu.allow_warped_motion {
                self.invalid_element_value("allow_warped_motion")?;
            }
        } else {
            self.f(1, self.obu.allow_warped_motion)?;
        }

        self.f(1, self.obu.reduced_tx_set)?;

        self.global_motion_params()?;
        self.film_grain_params(sequence)?;

        Ok(())
    }

    /// Writes AV1 5.9.31. Temporal point info syntax
    fn temporal_point_info(&mut self, sequence: &'o SequenceHeaderObu) -> SynthesizerResult<()> {
        let len_minus_1 = sequence.decoder_model_info.frame_presentation_time_length_minus_1;
        if len_minus_1 >= 32 {
            self.invalid_element_value("frame_presentation_time_length_minus_1")?;
        }
        let n = usize::try_from(len_minus_1 + 1)?;

        self.f(n, self.obu.frame_presentation_time)?;

        Ok(())
    }

    /// Writes AV1 5.9.5. Frame size syntax
    fn frame_size(&mut self, sequence: &'o SequenceHeaderObu) -> SynthesizerResult<()> {
        if self.obu.upscaled_width == 0 || self.obu.frame_width == 0 {
            self.invalid_element_value("FrameWidth")?;
        }
        if self.obu.frame_height == 0 {
            self.invalid_element_value("FrameHeight")?;
        }
        let max_width = u32::from(sequence.max_frame_width_minus_1) + 1;
        let max_height = u32::from(sequence.max_frame_height_minus_1) + 1;

        if self.obu.frame_size_override_flag {
            // AV1 6.8.4: frame_width_minus_1 <= max_frame_width_minus_1 and
            // frame_height_minus_1 <= max_frame_height_minus_1.
            // AV1 5.9.5 / 5.9.8: the width signaled before superres_params() is UpscaledWidth.
            if self.obu.upscaled_width > max_width {
                self.invalid_element_value("UpscaledWidth")?;
            }
            if self.obu.frame_height > max_height {
                self.invalid_element_value("FrameHeight")?;
            }
            if sequence.frame_width_bits_minus_1 > 15 {
                self.invalid_element_value("frame_width_bits_minus_1")?;
            }
            if sequence.frame_height_bits_minus_1 > 15 {
                self.invalid_element_value("frame_height_bits_minus_1")?;
            }
            let n = usize::from(sequence.frame_width_bits_minus_1) + 1;
            self.f(n, self.obu.upscaled_width - 1)?;
            let n = usize::from(sequence.frame_height_bits_minus_1) + 1;
            self.f(n, self.obu.frame_height - 1)?;
        } else {
            if self.obu.upscaled_width != max_width {
                self.invalid_element_value("UpscaledWidth")?;
            }
            if self.obu.frame_height != max_height {
                self.invalid_element_value("FrameHeight")?;
            }
        }

        self.superres_params(sequence)?;

        Ok(())
    }

    /// Writes AV1 5.9.6. Render size syntax
    fn render_size(&mut self) -> SynthesizerResult<()> {
        self.f(1, self.obu.render_and_frame_size_different)?;

        if self.obu.render_and_frame_size_different {
            if self.obu.render_width == 0 {
                self.invalid_element_value("RenderWidth")?;
            }
            if self.obu.render_height == 0 {
                self.invalid_element_value("RenderHeight")?;
            }
            self.f(16, self.obu.render_width - 1)?;
            self.f(16, self.obu.render_height - 1)?;
        } else {
            if self.obu.render_width != self.obu.upscaled_width {
                self.invalid_element_value("RenderWidth")?;
            }
            if self.obu.render_height != self.obu.frame_height {
                self.invalid_element_value("RenderHeight")?;
            }
        }

        Ok(())
    }

    /// Writes AV1 5.9.7. Frame size with refs syntax
    fn frame_size_with_refs(&mut self) -> SynthesizerResult<()> {
        log::error!("Syntax element frame_size_with_refs is unsupported");
        Err(SynthesizerError::Unsupported)
    }

    /// Writes AV1 5.9.8. Superres params syntax
    fn superres_params(&mut self, sequence: &'o SequenceHeaderObu) -> SynthesizerResult<()> {
        if sequence.enable_superres {
            self.f(1, self.obu.use_superres)?;
        } else if self.obu.use_superres {
            self.invalid_element_value("use_superres")?;
        }

        if self.obu.use_superres {
            const SUPERRES_DENOM_MAX: u32 =
                SUPERRES_DENOM_MIN as u32 + ((1u32 << SUPERRES_DENOM_BITS) - 1);
            if !(SUPERRES_DENOM_MIN as u32..=SUPERRES_DENOM_MAX).contains(&self.obu.superres_denom)
            {
                self.invalid_element_value("superres_denom")?;
            }
            let coded_denom = self.obu.superres_denom - SUPERRES_DENOM_MIN as u32;

            self.f(SUPERRES_DENOM_BITS, coded_denom)?;
        } else if self.obu.superres_denom != SUPERRES_NUM as u32 {
            self.invalid_element_value("superres_denom")?;
        }

        // AV1 5.9.8: FrameWidth = (UpscaledWidth * SUPERRES_NUM + (SuperresDenom / 2)) / SuperresDenom.
        let expected_frame_width = (u64::from(self.obu.upscaled_width) * SUPERRES_NUM as u64
            + u64::from(self.obu.superres_denom / 2))
            / u64::from(self.obu.superres_denom);
        if u64::from(self.obu.frame_width) != expected_frame_width {
            self.invalid_element_value("FrameWidth")?;
        }

        Ok(())
    }

    /// Writes AV1 5.9.10. Interpolation filter syntax
    fn read_interpolation_filter(&mut self) -> SynthesizerResult<()> {
        self.f(1, self.obu.is_filter_switchable)?;
        if self.obu.is_filter_switchable {
            if !matches!(self.obu.interpolation_filter, InterpolationFilter::Switchable) {
                self.invalid_element_value("interpolation_filter")?;
            }
        } else {
            self.f(2, self.obu.interpolation_filter as u32)?;
        }

        Ok(())
    }

    /// Writes AV1 5.9.11. Loop filter params syntax
    fn loop_filter_params(&mut self, sequence: &'o SequenceHeaderObu) -> SynthesizerResult<()> {
        let lf = &self.obu.loop_filter_params;
        if let Some(masks) = self.lf_delta_masks {
            if masks.mode_deltas >= 4 {
                self.invalid_element_value("update_mode_delta")?;
            }
            let deltas_coded = !self.obu.coded_lossless
                && !self.obu.allow_intrabc
                && lf.loop_filter_delta_enabled
                && lf.loop_filter_delta_update;
            if !deltas_coded && (masks.ref_deltas != 0 || masks.mode_deltas != 0) {
                self.invalid_element_value("loop_filter_delta_update")?;
            }
        }

        if !lf.loop_filter_delta_enabled && lf.loop_filter_delta_update {
            self.invalid_element_value("loop_filter_delta_update")?;
        }

        if self.obu.coded_lossless || self.obu.allow_intrabc {
            if lf.loop_filter_level != [0, 0, 0, 0] {
                self.invalid_element_value("loop_filter_level")?;
            }
            // The deltas `setup_past_independence` leaves (7.20): INTRA_FRAME 1, GOLDEN_FRAME
            // and the ALTREFs -1.
            if lf.loop_filter_ref_deltas != [1, 0, 0, 0, -1, 0, -1, -1] {
                self.invalid_element_value("loop_filter_ref_deltas")?;
            }
            if lf.loop_filter_mode_deltas != [0, 0] {
                self.invalid_element_value("loop_filter_mode_deltas")?;
            }
            return Ok(());
        }

        self.layout.loop_filter_params = self.position()?;
        self.f(6, lf.loop_filter_level[0])?;
        self.f(6, lf.loop_filter_level[1])?;
        // The chroma levels follow where either luma level is non-zero and chroma planes exist.
        if sequence.num_planes > 1
            && (lf.loop_filter_level[0] != 0 || lf.loop_filter_level[1] != 0)
        {
            self.f(6, lf.loop_filter_level[2])?;
            self.f(6, lf.loop_filter_level[3])?;
        } else if lf.loop_filter_level[2] != 0 || lf.loop_filter_level[3] != 0 {
            self.invalid_element_value("loop_filter_level")?;
        }

        self.f(3, lf.loop_filter_sharpness)?;
        self.f(1, lf.loop_filter_delta_enabled)?;
        if lf.loop_filter_delta_enabled {
            self.f(1, lf.loop_filter_delta_update)?;
            if lf.loop_filter_delta_update {
                const DEFAULT_REF_DELTAS: [i8; TOTAL_REFS_PER_FRAME] =
                    [1, 0, 0, 0, -1, 0, -1, -1];
                const DEFAULT_MODE_DELTAS: [i8; 2] = [0, 0];

                let (ref_mask, mode_mask) = match self.lf_delta_masks {
                    Some(masks) => (masks.ref_deltas, masks.mode_deltas),
                    None if self.obu.primary_ref_frame == PRIMARY_REF_NONE => {
                        let mut rm = 0u8;
                        for i in 0..TOTAL_REFS_PER_FRAME {
                            if lf.loop_filter_ref_deltas[i] != DEFAULT_REF_DELTAS[i] {
                                rm |= 1 << i;
                            }
                        }
                        let mut mm = 0u8;
                        for i in 0..2 {
                            if lf.loop_filter_mode_deltas[i] != DEFAULT_MODE_DELTAS[i] {
                                mm |= 1 << i;
                            }
                        }
                        (rm, mm)
                    }
                    None => (0xff, 0x03),
                };

                // AV1 5.9.11: `update_ref_delta` bit precedes each delta.
                for i in 0..TOTAL_REFS_PER_FRAME {
                    let update_ref_delta = (ref_mask >> i) & 1 != 0;
                    self.f(1, update_ref_delta)?;
                    if update_ref_delta {
                        self.su(1 + 6, lf.loop_filter_ref_deltas[i])?;
                    }
                }

                // AV1 5.9.11: `update_mode_delta` bit precedes each delta.
                for i in 0..2 {
                    let update_mode_delta = (mode_mask >> i) & 1 != 0;
                    self.f(1, update_mode_delta)?;
                    if update_mode_delta {
                        self.su(1 + 6, lf.loop_filter_mode_deltas[i])?;
                    }
                }
            }
        }

        Ok(())
    }

    /// Writes AV1 5.9.12. Quantization params syntax
    fn quantization_params(&mut self, sequence: &'o SequenceHeaderObu) -> SynthesizerResult<()> {
        self.layout.base_q_idx = self.position()?;
        self.f(8, self.obu.quantization_params.base_q_idx)?;
        self.read_delta_q(self.obu.quantization_params.delta_q_y_dc)?;
        if sequence.num_planes > 1 {
            if sequence.color_config.separate_uv_delta_q {
                self.f(1, self.obu.quantization_params.diff_uv_delta)?;
            } else if self.obu.quantization_params.diff_uv_delta {
                self.invalid_element_value("diff_uv_delta")?;
            };

            self.read_delta_q(self.obu.quantization_params.delta_q_u_dc)?;
            self.read_delta_q(self.obu.quantization_params.delta_q_u_ac)?;

            if self.obu.quantization_params.diff_uv_delta {
                self.read_delta_q(self.obu.quantization_params.delta_q_v_dc)?;
                self.read_delta_q(self.obu.quantization_params.delta_q_v_ac)?;
            } else {
                // AV1 5.9.12: when `diff_uv_delta` is 0, V deltas inherit U deltas.
                if self.obu.quantization_params.delta_q_v_dc
                    != self.obu.quantization_params.delta_q_u_dc
                {
                    self.invalid_element_value("delta_q_v_dc")?;
                }
                if self.obu.quantization_params.delta_q_v_ac
                    != self.obu.quantization_params.delta_q_u_ac
                {
                    self.invalid_element_value("delta_q_v_ac")?;
                }
            }
        } else {
            if self.obu.quantization_params.delta_q_u_dc != 0 {
                self.invalid_element_value("delta_q_u_dc")?;
            }
            if self.obu.quantization_params.delta_q_u_ac != 0 {
                self.invalid_element_value("delta_q_u_ac")?;
            }
            if self.obu.quantization_params.delta_q_v_dc != 0 {
                self.invalid_element_value("delta_q_v_dc")?;
            }
            if self.obu.quantization_params.delta_q_v_ac != 0 {
                self.invalid_element_value("delta_q_v_ac")?;
            }
        }

        self.f(1, self.obu.quantization_params.using_qmatrix)?;
        if self.obu.quantization_params.using_qmatrix {
            self.f(4, self.obu.quantization_params.qm_y)?;
            self.f(4, self.obu.quantization_params.qm_u)?;

            if !sequence.color_config.separate_uv_delta_q {
                if self.obu.quantization_params.qm_v != self.obu.quantization_params.qm_u {
                    self.invalid_element_value("qm_v")?;
                }
            } else {
                self.f(4, self.obu.quantization_params.qm_v)?;
            }
        }

        Ok(())
    }

    /// Writes AV1 5.9.13. Delta quantizer syntax
    fn read_delta_q(&mut self, delta_q: i32) -> SynthesizerResult<()> {
        self.f(1, delta_q != 0)?;
        if delta_q != 0 {
            self.su(1 + 6, delta_q)?;
        }
        Ok(())
    }

    /// Writes AV1 5.9.14. Segmentation params syntax
    fn segmentation_params(&mut self) -> SynthesizerResult<()> {
        self.f(1, self.obu.segmentation_params.segmentation_enabled)?;
        if self.obu.segmentation_params.segmentation_enabled {
            if self.obu.primary_ref_frame == PRIMARY_REF_NONE {
                if !self.obu.segmentation_params.segmentation_update_map {
                    self.invalid_element_value("segmentation_update_map")?;
                }

                if self.obu.segmentation_params.segmentation_temporal_update {
                    self.invalid_element_value("segmentation_temporal_update")?;
                }

                if !self.obu.segmentation_params.segmentation_update_data {
                    self.invalid_element_value("segmentation_update_data")?;
                }
            } else {
                self.f(1, self.obu.segmentation_params.segmentation_update_map)?;
                if self.obu.segmentation_params.segmentation_update_map {
                    self.f(1, self.obu.segmentation_params.segmentation_temporal_update)?;
                } else if self.obu.segmentation_params.segmentation_temporal_update {
                    self.invalid_element_value("segmentation_temporal_update")?;
                }
                self.f(1, self.obu.segmentation_params.segmentation_update_data)?;
            }

            if self.obu.segmentation_params.segmentation_update_data {
                for i in 0..MAX_SEGMENTS {
                    for j in 0..SEG_LVL_MAX {
                        let feature_enabled = self.obu.segmentation_params.feature_enabled[i][j];
                        self.f(1, feature_enabled)?;

                        if feature_enabled {
                            let bits_to_read = FEATURE_BITS[j] as usize;
                            let limit = FEATURE_MAX[j];
                            let signed = FEATURE_SIGNED[j];

                            let value = i32::from(self.obu.segmentation_params.feature_data[i][j]);
                            if signed {
                                if value < -limit || value > limit {
                                    self.invalid_element_value("feature_data")?;
                                }
                                self.su(bits_to_read + 1, value)?;
                            } else {
                                if value < 0 || value > limit {
                                    self.invalid_element_value("feature_data")?;
                                }
                                if bits_to_read > 0 {
                                    self.f(bits_to_read, u32::try_from(value)?)?;
                                }
                            }
                        }
                    }
                }
            }
        }

        Ok(())
    }

    /// Writes AV1 5.9.15. Tile info syntax
    fn tile_info(&mut self, sequence: &'o SequenceHeaderObu) -> SynthesizerResult<()> {
        let ti = &self.obu.tile_info;
        if !ti.uniform_tile_spacing_flag {
            return Err(SynthesizerError::Unsupported);
        }

        let mi_cols = 2 * ((self.obu.frame_width + 7) >> 3);
        let mi_rows = 2 * ((self.obu.frame_height + 7) >> 3);
        let sb_cols = if sequence.use_128x128_superblock {
            (mi_cols + 31) >> 5
        } else {
            (mi_cols + 15) >> 4
        };
        let sb_rows = if sequence.use_128x128_superblock {
            (mi_rows + 31) >> 5
        } else {
            (mi_rows + 15) >> 4
        };
        let sb_shift = if sequence.use_128x128_superblock { 5 } else { 4 };
        let sb_size = sb_shift + 2;

        let max_tile_width_sb = MAX_TILE_WIDTH >> sb_size;
        let max_tile_area_sb = MAX_TILE_AREA >> (2 * sb_size);

        let min_log2_tile_cols = helpers::tile_log2(max_tile_width_sb, sb_cols);
        let max_log2_tile_cols =
            helpers::tile_log2(1, std::cmp::min(sb_cols, MAX_TILE_COLS as u32));
        let max_log2_tile_rows =
            helpers::tile_log2(1, std::cmp::min(sb_rows, MAX_TILE_ROWS as u32));
        let min_log2_tiles = std::cmp::max(
            min_log2_tile_cols,
            helpers::tile_log2(max_tile_area_sb, sb_rows * sb_cols),
        );

        let cols_log2 = ti.tile_cols_log2;
        if cols_log2 < min_log2_tile_cols || cols_log2 > max_log2_tile_cols {
            self.invalid_element_value("tile_cols_log2")?;
        }
        let tile_width_sb = (sb_cols + (1 << cols_log2) - 1) >> cols_log2;
        let expected_tile_cols = sb_cols.div_ceil(tile_width_sb);
        if ti.tile_cols != expected_tile_cols {
            self.invalid_element_value("tile_cols")?;
        }

        let min_log2_tile_rows = min_log2_tiles.saturating_sub(cols_log2);
        let rows_log2 = ti.tile_rows_log2;
        if rows_log2 < min_log2_tile_rows || rows_log2 > max_log2_tile_rows {
            self.invalid_element_value("tile_rows_log2")?;
        }
        let tile_height_sb = (sb_rows + (1 << rows_log2) - 1) >> rows_log2;
        let expected_tile_rows = sb_rows.div_ceil(tile_height_sb);
        if ti.tile_rows != expected_tile_rows {
            self.invalid_element_value("tile_rows")?;
        }

        self.f(1, /* uniform_tile_spacing_flag */ true)?;

        for _ in min_log2_tile_cols..cols_log2 {
            self.f(1, true)?;
        }
        if cols_log2 < max_log2_tile_cols {
            self.f(1, false)?;
        }

        for _ in min_log2_tile_rows..rows_log2 {
            self.f(1, true)?;
        }
        if rows_log2 < max_log2_tile_rows {
            self.f(1, false)?;
        }

        if cols_log2 > 0 || rows_log2 > 0 {
            let num_tiles = ti.tile_cols * ti.tile_rows;
            if ti.context_update_tile_id >= num_tiles {
                self.invalid_element_value("context_update_tile_id")?;
            }
            if !(1..=4).contains(&ti.tile_size_bytes) {
                self.invalid_element_value("tile_size_bytes")?;
            }
            self.f((cols_log2 + rows_log2) as usize, ti.context_update_tile_id)?;
            self.f(2, ti.tile_size_bytes - 1)?;
        } else if ti.context_update_tile_id != 0 {
            self.invalid_element_value("context_update_tile_id")?;
        }

        Ok(())
    }

    /// Writes AV1 5.9.17. Quantizer index delta parameters syntax
    fn delta_q_params(&mut self) -> SynthesizerResult<()> {
        if self.obu.quantization_params.base_q_idx > 0 {
            if self.obu.coded_lossless && self.obu.quantization_params.delta_q_present {
                self.invalid_element_value("delta_q_present")?;
            }
            self.f(1, self.obu.quantization_params.delta_q_present)?;

            if self.obu.quantization_params.delta_q_present {
                self.f(2, self.obu.quantization_params.delta_q_res)?;
            }
        } else if self.obu.quantization_params.delta_q_present {
            self.invalid_element_value("delta_q_present")?;
        }

        Ok(())
    }

    /// Writes AV1 5.9.18. Loop filter delta parameters syntax
    fn delta_lf_params(&mut self) -> SynthesizerResult<()> {
        if self.obu.quantization_params.delta_q_present {
            if !self.obu.allow_intrabc {
                self.f(1, self.obu.loop_filter_params.delta_lf_present)?;

                if self.obu.loop_filter_params.delta_lf_present {
                    self.f(2, self.obu.loop_filter_params.delta_lf_res)?;
                    self.f(1, self.obu.loop_filter_params.delta_lf_multi)?;
                }
            } else if self.obu.loop_filter_params.delta_lf_present {
                self.invalid_element_value("delta_lf_present")?;
            }
        } else if self.obu.loop_filter_params.delta_lf_present {
            self.invalid_element_value("delta_lf_present")?;
        }

        Ok(())
    }

    /// Writes AV1 5.9.19. CDEF params syntax
    fn cdef_params(&mut self, sequence: &'o SequenceHeaderObu) -> SynthesizerResult<()> {
        if self.obu.coded_lossless || self.obu.allow_intrabc || !sequence.enable_cdef {
            if self.obu.cdef_params.cdef_bits != 0 {
                self.invalid_element_value("cdef_bits")?;
            }

            if self.obu.cdef_params.cdef_y_pri_strength[0] != 0 {
                self.invalid_element_value("cdef_y_pri_strength")?;
            }

            if self.obu.cdef_params.cdef_y_sec_strength[0] != 0 {
                self.invalid_element_value("cdef_y_sec_strength")?;
            }

            if self.obu.cdef_params.cdef_uv_pri_strength[0] != 0 {
                self.invalid_element_value("cdef_uv_pri_strength")?;
            }

            if self.obu.cdef_params.cdef_uv_sec_strength[0] != 0 {
                self.invalid_element_value("cdef_uv_sec_strength")?;
            }

            if self.obu.cdef_params.cdef_damping != 3 {
                self.invalid_element_value("cdef_damping")?;
            }

            return Ok(());
        }

        if !(3..=6).contains(&self.obu.cdef_params.cdef_damping) {
            self.invalid_element_value("cdef_damping")?;
        }
        if self.obu.cdef_params.cdef_bits > 3 {
            self.invalid_element_value("cdef_bits")?;
        }

        let start = self.position()?;
        self.f(2, self.obu.cdef_params.cdef_damping - 3)?;
        self.f(2, self.obu.cdef_params.cdef_bits)?;

        for i in 0..(1 << self.obu.cdef_params.cdef_bits) {
            self.f(4, self.obu.cdef_params.cdef_y_pri_strength[i])?;

            // AV1 5.9.19: decoded secondary strengths are strictly {0, 1, 2, 4} (wire 3 -> 4).
            let cdef_y_sec_strength = match self.obu.cdef_params.cdef_y_sec_strength[i] {
                v @ (0 | 1 | 2) => v,
                4 => 3,
                _ => {
                    return Err(SynthesizerError::InvalidSyntaxElementValue("cdef_y_sec_strength"));
                }
            };
            self.f(2, cdef_y_sec_strength)?;

            if sequence.num_planes > 1 {
                self.f(4, self.obu.cdef_params.cdef_uv_pri_strength[i])?;

                let cdef_uv_sec_strength = match self.obu.cdef_params.cdef_uv_sec_strength[i] {
                    v @ (0 | 1 | 2) => v,
                    4 => 3,
                    _ => {
                        return Err(SynthesizerError::InvalidSyntaxElementValue(
                            "cdef_uv_sec_strength",
                        ));
                    }
                };
                self.f(2, cdef_uv_sec_strength)?;
            }
        }

        self.layout.cdef_params = start;
        self.layout.cdef_params_size = self.position()? - start;
        Ok(())
    }

    /// Writes AV1 5.9.20. Loop restoration params syntax
    fn lr_params(&mut self, sequence: &'o SequenceHeaderObu) -> SynthesizerResult<()> {
        if sequence.num_planes != 1 && sequence.num_planes != 3 {
            self.invalid_element_value("NumPlanes")?;
        }

        if self.obu.all_lossless || self.obu.allow_intrabc || !sequence.enable_restoration {
            if self.obu.loop_restoration_params.frame_restoration_type
                != [FrameRestorationType::None; MAX_NUM_PLANES]
            {
                self.invalid_element_value("frame_restoration_type")?;
            }

            if self.obu.loop_restoration_params.uses_lr {
                self.invalid_element_value("uses_lr")?;
            }

            return Ok(());
        }

        let mut uses_lr = false;
        let mut uses_chroma_lr = false;
        for i in 0..sequence.num_planes as usize {
            let lr_type = self.obu.loop_restoration_params.frame_restoration_type[i];
            // AV1 5.9.20: Remap_Lr_Type = [NONE, SWITCHABLE, WIENER, SGRPROJ].
            let wire_lr_type: u32 = match lr_type {
                FrameRestorationType::None => 0,
                FrameRestorationType::Switchable => 1,
                FrameRestorationType::Wiener => 2,
                FrameRestorationType::Sgrproj => 3,
            };
            self.f(2, wire_lr_type)?;

            if lr_type != FrameRestorationType::None {
                uses_lr = true;

                if i > 0 {
                    uses_chroma_lr = true;
                }
            }
        }

        if uses_lr ^ self.obu.loop_restoration_params.uses_lr {
            self.invalid_element_value("uses_lr")?;
        }
        if uses_chroma_lr ^ self.obu.loop_restoration_params.uses_chroma_lr {
            self.invalid_element_value("uses_chroma_lr")?;
        }

        if uses_lr {
            if self.obu.loop_restoration_params.lr_unit_shift > 2 {
                self.invalid_element_value("lr_unit_shift")?;
            }
            if sequence.use_128x128_superblock {
                if self.obu.loop_restoration_params.lr_unit_shift == 0 {
                    self.invalid_element_value("lr_unit_shift")?;
                }

                self.f(1, self.obu.loop_restoration_params.lr_unit_shift - 1)?;
            } else {
                self.f(1, self.obu.loop_restoration_params.lr_unit_shift > 0)?;
                if self.obu.loop_restoration_params.lr_unit_shift > 0 {
                    self.f(1, self.obu.loop_restoration_params.lr_unit_shift > 1)?;
                }
            }

            if sequence.color_config.subsampling_x
                && sequence.color_config.subsampling_y
                && uses_chroma_lr
            {
                self.f(1, self.obu.loop_restoration_params.lr_uv_shift)?;
            } else if self.obu.loop_restoration_params.lr_uv_shift != 0 {
                self.invalid_element_value("lr_uv_shift")?;
            }
        }

        Ok(())
    }

    /// Writes AV1 5.9.21. TX mode syntax
    fn read_tx_mode(&mut self) -> SynthesizerResult<()> {
        if self.obu.coded_lossless {
            if self.obu.tx_mode != TxMode::Only4x4 {
                self.invalid_element_value("TxMode")?;
            }
        } else {
            self.f(1, self.obu.tx_mode_select)?;

            if (self.obu.tx_mode_select != 0 && self.obu.tx_mode != TxMode::Select)
                || (self.obu.tx_mode_select == 0 && self.obu.tx_mode != TxMode::Largest)
            {
                self.invalid_element_value("TxMode")?;
            }
        }

        Ok(())
    }

    /// Writes AV1 5.9.22. Skip mode params syntax.
    ///
    /// Precondition: for inter frames with `reference_select` and `sequence.enable_order_hint`
    /// enabled, the caller must populate `obu.order_hints[1..=7]` (`Last..=AltRef`) with each
    /// referenced frame's order hint (`RefOrderHint[ref_frame_idx[i]]`), matching AV1 5.9.2's
    /// `OrderHints[]` table. When `error_resilient_mode` is also set and
    /// `!frame_refs_short_signaling`, `order_hints[1..=7]` is cross-checked against the signaled
    /// `ref_order_hint[ref_frame_idx[i]]` so the synthesizer and decoder cannot desync by 1 bit.
    fn skip_mode_params(&mut self, sequence: &'o SequenceHeaderObu) -> SynthesizerResult<()> {
        if !self.obu.frame_is_intra
            && self.obu.reference_select
            && self.obu.error_resilient_mode
            && sequence.enable_order_hint
            && !self.obu.frame_refs_short_signaling
        {
            for i in 0..REFS_PER_FRAME {
                let slot = usize::from(self.obu.ref_frame_idx[i]);
                if slot >= NUM_REF_FRAMES {
                    self.invalid_element_value("ref_frame_idx")?;
                }
                if self.obu.order_hints[ReferenceFrameType::Last as usize + i]
                    != self.obu.ref_order_hint[slot]
                {
                    self.invalid_element_value("order_hints")?;
                }
            }
        }

        let skip_mode_allowed = if self.obu.frame_is_intra
            || !self.obu.reference_select
            || !sequence.enable_order_hint
        {
            false
        } else {
            let order_hint_limit = 1u32 << sequence.order_hint_bits;
            let mut forward_idx: i32 = -1;
            let mut backward_idx: i32 = -1;
            let mut forward_hint: i32 = 0;
            let mut backward_hint: i32 = 0;
            let cur_hint = i32::try_from(self.obu.order_hint)?;

            for i in 0..REFS_PER_FRAME {
                let raw_hint = self.obu.order_hints[ReferenceFrameType::Last as usize + i];
                if raw_hint >= order_hint_limit {
                    self.invalid_element_value("order_hints")?;
                }
                let ref_hint = i32::try_from(raw_hint)?;
                let dist = helpers::get_relative_dist(
                    sequence.enable_order_hint,
                    sequence.order_hint_bits,
                    ref_hint,
                    cur_hint,
                );
                if dist < 0
                    && (forward_idx < 0
                        || helpers::get_relative_dist(
                            sequence.enable_order_hint,
                            sequence.order_hint_bits,
                            ref_hint,
                            forward_hint,
                        ) > 0)
                {
                    forward_idx = i as i32;
                    forward_hint = ref_hint;
                } else if dist > 0
                    && (backward_idx < 0
                        || helpers::get_relative_dist(
                            sequence.enable_order_hint,
                            sequence.order_hint_bits,
                            ref_hint,
                            backward_hint,
                        ) < 0)
                {
                    backward_idx = i as i32;
                    backward_hint = ref_hint;
                }
            }

            if forward_idx < 0 {
                false
            } else if backward_idx >= 0 {
                true
            } else {
                let mut second_forward_idx: i32 = -1;
                let mut second_forward_hint: i32 = 0;
                for i in 0..REFS_PER_FRAME {
                    let ref_hint =
                        i32::try_from(self.obu.order_hints[ReferenceFrameType::Last as usize + i])?;
                    if helpers::get_relative_dist(
                        sequence.enable_order_hint,
                        sequence.order_hint_bits,
                        ref_hint,
                        forward_hint,
                    ) < 0
                        && (second_forward_idx < 0
                            || helpers::get_relative_dist(
                                sequence.enable_order_hint,
                                sequence.order_hint_bits,
                                ref_hint,
                                second_forward_hint,
                            ) > 0)
                    {
                        second_forward_idx = i as i32;
                        second_forward_hint = ref_hint;
                    }
                }
                second_forward_idx >= 0
            }
        };

        if skip_mode_allowed {
            self.f(1, self.obu.skip_mode_present)?;
        } else if self.obu.skip_mode_present {
            self.invalid_element_value("skip_mode_present")?;
        }

        Ok(())
    }

    /// Writes AV1 5.9.23. Frame reference mode syntax
    fn frame_reference_mode(&mut self) -> SynthesizerResult<()> {
        if self.obu.frame_is_intra {
            if self.obu.reference_select {
                self.invalid_element_value("reference_select")?;
            }
        } else {
            self.f(1, self.obu.reference_select)?;
        }

        Ok(())
    }

    /// Writes AV1 5.9.23. Frame reference mode syntax
    fn global_motion_params(&mut self) -> SynthesizerResult<()> {
        if self.obu.frame_is_intra {
            return Ok(());
        }

        for ref_ in ReferenceFrameType::Last as usize..=ReferenceFrameType::AltRef as usize {
            let is_global = self.obu.global_motion_params.is_global[ref_];
            let is_rot_zoom = self.obu.global_motion_params.is_rot_zoom[ref_];
            let is_translation = self.obu.global_motion_params.is_translation[ref_];
            let gm_type = self.obu.global_motion_params.gm_type[ref_];

            let expected_type = match (is_global, is_rot_zoom, is_translation) {
                (false, _, _) => WarpModelType::Identity,
                (true, true, _) => WarpModelType::RotZoom,
                (true, false, true) => WarpModelType::Translation,
                (true, false, false) => WarpModelType::Affine,
            };

            if expected_type != gm_type {
                self.invalid_element_value("GmType")?;
            }

            self.f(1, is_global)?;
            if is_global {
                self.f(1, is_rot_zoom)?;
                if is_rot_zoom {
                } else {
                    self.f(1, is_translation)?;
                }
            }

            if gm_type >= WarpModelType::RotZoom {
                self.read_global_param(gm_type, ref_, 2)?;
                self.read_global_param(gm_type, ref_, 3)?;
                if gm_type == WarpModelType::Affine {
                    self.read_global_param(gm_type, ref_, 4)?;
                    self.read_global_param(gm_type, ref_, 5)?;
                }
            }

            if gm_type >= WarpModelType::Translation {
                self.read_global_param(gm_type, ref_, 0)?;
                self.read_global_param(gm_type, ref_, 1)?;
            }
        }

        Ok(())
    }

    /// Writes AV1 5.9.25. Global param syntax
    fn read_global_param(
        &mut self,
        _gm_type: WarpModelType,
        _ref_: usize,
        _idx: u32,
    ) -> SynthesizerResult<()> {
        // TODO
        log::warn!(
            "Syntax element read_global_param() is not currently supported. Use GmType=IDENTITY"
        );
        Err(SynthesizerError::Unsupported)
    }

    /// Writes AV1 5.9.30. Film grain params syntax
    fn film_grain_params(&mut self, sequence: &'o SequenceHeaderObu) -> SynthesizerResult<()> {
        if !sequence.film_grain_params_present || (!self.obu.show_frame && !self.obu.showable_frame)
        {
            return Ok(());
        }

        self.f(1, self.obu.film_grain_params.apply_grain)?;
        if !self.obu.film_grain_params.apply_grain {
            return Ok(());
        }

        Err(SynthesizerError::Unsupported)
    }
}

#[cfg(test)]
mod tests {

    use super::*;
    use crate::codec::av1::parser::CdefParams;
    use crate::codec::av1::parser::ChromaSamplePosition;
    use crate::codec::av1::parser::ColorConfig;
    use crate::codec::av1::parser::QuantizationParams;
    use crate::codec::av1::parser::TileInfo;
    use crate::codec::av1::parser::MAX_TILE_COLS;
    use crate::codec::av1::parser::MAX_TILE_ROWS;

    #[test]
    fn sequence_header_obu_test25fps() {
        // Extraced from ./src/codec/av1/test_data/test-25fps.ivf.av1
        const SEQ_HDR_RAW: [u8; 13] =
            [0x0a, 0x0b, 0x00, 0x00, 0x00, 0x04, 0x3c, 0xff, 0xbd, 0xff, 0xf9, 0x80, 0x40];

        let seq_hdr = SequenceHeaderObu {
            obu_header: ObuHeader {
                obu_type: ObuType::SequenceHeader,
                extension_flag: false,
                has_size_field: true,
                temporal_id: 0,
                spatial_id: 0,
            },

            seq_profile: Profile::Profile0,
            num_planes: 3,
            still_picture: false,
            reduced_still_picture_header: false,
            timing_info_present_flag: false,
            initial_display_delay_present_flag: false,
            operating_points_cnt_minus_1: 0,
            frame_width_bits_minus_1: 8,
            frame_height_bits_minus_1: 7,
            max_frame_width_minus_1: 319,
            max_frame_height_minus_1: 239,
            frame_id_numbers_present_flag: false,
            use_128x128_superblock: true,
            enable_filter_intra: true,
            enable_intra_edge_filter: true,
            enable_interintra_compound: true,
            enable_masked_compound: true,
            enable_warped_motion: true,
            enable_dual_filter: true,
            enable_order_hint: true,
            enable_jnt_comp: true,
            enable_ref_frame_mvs: true,
            seq_choose_screen_content_tools: true,
            seq_force_screen_content_tools: SELECT_SCREEN_CONTENT_TOOLS as u32,
            seq_choose_integer_mv: true,
            seq_force_integer_mv: SELECT_INTEGER_MV as u32,
            order_hint_bits_minus_1: 6,
            order_hint_bits: 7,
            enable_superres: false,
            enable_cdef: true,
            enable_restoration: true,
            color_config: ColorConfig {
                high_bitdepth: false,
                mono_chrome: false,
                color_description_present_flag: false,
                color_range: false,
                subsampling_x: true,
                subsampling_y: true,
                chroma_sample_position: ChromaSamplePosition::Unknown,
                separate_uv_delta_q: false,
                ..Default::default()
            },
            film_grain_params_present: false,

            ..Default::default()
        };

        let mut buf = Vec::<u8>::new();
        Synthesizer::<'_, SequenceHeaderObu, _>::synthesize(&seq_hdr, &mut buf).unwrap();
        assert_eq!(buf, SEQ_HDR_RAW);
    }

    #[test]
    fn sequence_header_obu_av1_annexb() {
        // Extraced from: ./src/codec/av1/test_data/av1-annexb.ivf.av1
        const SEQ_HDR_RAW: [u8; 12] =
            [0x0a, 0x0a, 0x00, 0x00, 0x00, 0x02, 0xaf, 0xff, 0xbf, 0xff, 0x30, 0x08];

        let seq_hdr = SequenceHeaderObu {
            obu_header: ObuHeader {
                obu_type: ObuType::SequenceHeader,
                extension_flag: false,
                has_size_field: true,
                temporal_id: 0,
                spatial_id: 0,
            },

            seq_profile: Profile::Profile0,
            num_planes: 3,
            still_picture: false,
            reduced_still_picture_header: false,
            timing_info_present_flag: false,
            initial_display_delay_present_flag: false,
            operating_points_cnt_minus_1: 0,
            frame_width_bits_minus_1: 5,
            frame_height_bits_minus_1: 5,
            max_frame_width_minus_1: 63,
            max_frame_height_minus_1: 63,
            frame_id_numbers_present_flag: false,
            use_128x128_superblock: true,
            enable_filter_intra: true,
            enable_intra_edge_filter: true,
            enable_interintra_compound: true,
            enable_masked_compound: true,
            enable_warped_motion: true,
            enable_dual_filter: true,
            enable_order_hint: true,
            enable_jnt_comp: true,
            enable_ref_frame_mvs: true,
            seq_choose_screen_content_tools: true,
            seq_force_screen_content_tools: SELECT_SCREEN_CONTENT_TOOLS as u32,
            seq_choose_integer_mv: true,
            seq_force_integer_mv: SELECT_INTEGER_MV as u32,
            order_hint_bits_minus_1: 6,
            order_hint_bits: 7,
            enable_superres: false,
            enable_cdef: true,
            enable_restoration: true,
            color_config: ColorConfig {
                high_bitdepth: false,
                mono_chrome: false,
                color_description_present_flag: false,
                color_range: false,
                subsampling_x: true,
                subsampling_y: true,
                chroma_sample_position: ChromaSamplePosition::Unknown,
                separate_uv_delta_q: false,
                ..Default::default()
            },
            film_grain_params_present: false,

            ..Default::default()
        };

        let mut buf = Vec::<u8>::new();
        Synthesizer::<'_, SequenceHeaderObu, _>::synthesize(&seq_hdr, &mut buf).unwrap();
        assert_eq!(buf, SEQ_HDR_RAW);
    }

    #[test]
    fn temporal_delim_obu() {
        const TD_RAW: [u8; 2] = [0x12, 0x00];

        let td = TemporalDelimiterObu {
            obu_header: ObuHeader {
                obu_type: ObuType::TemporalDelimiter,
                extension_flag: false,
                has_size_field: true,
                temporal_id: 0,
                spatial_id: 0,
            },
        };

        let mut buf = Vec::<u8>::new();
        Synthesizer::<'_, TemporalDelimiterObu, _>::synthesize(&td, &mut buf).unwrap();

        assert_eq!(buf, TD_RAW);
    }

    #[test]
    fn frame_header_obu() {
        let _ = env_logger::try_init();

        const WIDTH: u32 = 512;
        const HEIGHT: u32 = 512;

        let seq = SequenceHeaderObu {
            obu_header: ObuHeader {
                obu_type: ObuType::SequenceHeader,
                extension_flag: false,
                has_size_field: true,
                temporal_id: 0,
                spatial_id: 0,
            },

            seq_profile: Profile::Profile0,

            frame_width_bits_minus_1: 16 - 1,
            frame_height_bits_minus_1: 16 - 1,
            max_frame_width_minus_1: (WIDTH - 1) as u16,
            max_frame_height_minus_1: (HEIGHT - 1) as u16,

            seq_force_integer_mv: SELECT_INTEGER_MV as u32,

            enable_order_hint: true,
            order_hint_bits: 8,
            order_hint_bits_minus_1: 7,
            num_planes: 3,

            color_config: ColorConfig {
                subsampling_x: true,
                subsampling_y: true,
                ..Default::default()
            },

            ..Default::default()
        };

        let frame = FrameHeaderObu {
            obu_header: ObuHeader {
                obu_type: ObuType::FrameHeader,
                extension_flag: false,
                has_size_field: true,
                temporal_id: 0,
                spatial_id: 0,
            },

            frame_type: FrameType::KeyFrame,
            frame_is_intra: true,
            primary_ref_frame: PRIMARY_REF_NONE,
            refresh_frame_flags: 0xff,
            error_resilient_mode: true,

            reduced_tx_set: true,
            tx_mode_select: 1,
            tx_mode: TxMode::Select,

            tile_info: TileInfo {
                uniform_tile_spacing_flag: true,
                tile_cols: 1,
                tile_rows: 1,
                tile_cols_log2: 0,
                tile_rows_log2: 0,
                width_in_sbs_minus_1: {
                    let mut value = [0u32; MAX_TILE_COLS];
                    value[0] = WIDTH / 64 - 1;
                    value
                },
                height_in_sbs_minus_1: {
                    let mut value = [0u32; MAX_TILE_ROWS];
                    value[0] = HEIGHT / 64 - 1;
                    value
                },
                ..Default::default()
            },

            cdef_params: CdefParams { cdef_damping: 3, ..Default::default() },

            superres_denom: SUPERRES_NUM as u32,
            upscaled_width: WIDTH,
            frame_width: WIDTH,
            frame_height: HEIGHT,
            render_width: WIDTH,
            render_height: HEIGHT,

            ..Default::default()
        };

        let mut buf = Vec::<u8>::new();
        Synthesizer::<'_, SequenceHeaderObu, _>::synthesize(&seq, &mut buf).unwrap();

        Synthesizer::<'_, FrameHeaderObu, _>::synthesize(&frame, &seq, &mut buf).unwrap();

        // TODO actual test

        let write_to_file = std::option_env!("CROS_CODECS_TEST_WRITE_TO_FILE") == Some("true");
        if write_to_file {
            let mut out = std::fs::File::create("frame_header_obu.av1").unwrap();
            out.write_all(&buf).unwrap();
            out.flush().unwrap();
        }
    }

    fn base_seq(w: u32, h: u32) -> SequenceHeaderObu {
        SequenceHeaderObu {
            obu_header: ObuHeader {
                obu_type: ObuType::SequenceHeader,
                extension_flag: false,
                has_size_field: true,
                temporal_id: 0,
                spatial_id: 0,
            },
            seq_profile: Profile::Profile0,
            frame_width_bits_minus_1: 15,
            frame_height_bits_minus_1: 15,
            max_frame_width_minus_1: (w - 1) as u16,
            max_frame_height_minus_1: (h - 1) as u16,
            seq_force_integer_mv: SELECT_INTEGER_MV as u32,
            enable_order_hint: true,
            order_hint_bits: 8,
            order_hint_bits_minus_1: 7,
            enable_cdef: true,
            enable_restoration: true,
            num_planes: 3,
            color_config: ColorConfig {
                subsampling_x: true,
                subsampling_y: true,
                separate_uv_delta_q: true,
                ..Default::default()
            },
            ..Default::default()
        }
    }

    fn base_key_frame(w: u32, h: u32, obu_type: ObuType) -> FrameHeaderObu {
        FrameHeaderObu {
            obu_header: ObuHeader {
                obu_type,
                extension_flag: false,
                has_size_field: true,
                temporal_id: 0,
                spatial_id: 0,
            },
            frame_type: FrameType::KeyFrame,
            frame_is_intra: true,
            show_frame: true,
            showable_frame: false,
            error_resilient_mode: true,
            force_integer_mv: 1,
            primary_ref_frame: PRIMARY_REF_NONE,
            refresh_frame_flags: 0xff,
            tx_mode_select: 1,
            tx_mode: TxMode::Select,
            tile_info: TileInfo {
                uniform_tile_spacing_flag: true,
                tile_cols: 1,
                tile_rows: 1,
                tile_cols_log2: 0,
                tile_rows_log2: 0,
                ..Default::default()
            },
            quantization_params: QuantizationParams {
                base_q_idx: 100,
                ..Default::default()
            },
            cdef_params: CdefParams { cdef_damping: 3, ..Default::default() },
            superres_denom: SUPERRES_NUM as u32,
            upscaled_width: w,
            frame_width: w,
            frame_height: h,
            render_width: w,
            render_height: h,
            ..Default::default()
        }
    }

    fn parse_seq_and_frame_hdr(
        seq: &SequenceHeaderObu,
        frame: &FrameHeaderObu,
    ) -> FrameHeaderObu {
        use crate::codec::av1::parser::ObuAction;
        use crate::codec::av1::parser::ParsedObu;
        use crate::codec::av1::parser::Parser;

        let mut seq_bytes = Vec::new();
        Synthesizer::<SequenceHeaderObu, _>::synthesize(seq, &mut seq_bytes).unwrap();
        let mut frame_bytes = Vec::new();
        Synthesizer::<FrameHeaderObu, _>::synthesize(frame, seq, &mut frame_bytes).unwrap();

        let mut parser = Parser::default();
        let ObuAction::Process(sobu) = parser.read_obu(&seq_bytes).unwrap() else { panic!() };
        parser.parse_obu(sobu).unwrap();
        let ObuAction::Process(fobu) = parser.read_obu(&frame_bytes).unwrap() else { panic!() };
        assert_eq!(fobu.bytes_used, frame_bytes.len());
        match parser.parse_obu(fobu).unwrap() {
            ParsedObu::FrameHeader(fh) => fh,
            _ => panic!("expected FrameHeader"),
        }
    }

    #[test]
    fn f9_overflow_and_invalid_values_always_return_err() {
        let seq = base_seq(512, 512);
        let mut frame = base_key_frame(512, 512, ObuType::FrameHeader);
        frame.loop_filter_params.loop_filter_level[0] = 64; // > 6 bits
        let mut buf = Vec::new();
        assert!(Synthesizer::<FrameHeaderObu, _>::synthesize(&frame, &seq, &mut buf).is_err());

        let mut frame2 = base_key_frame(512, 512, ObuType::FrameHeader);
        frame2.quantization_params.delta_q_y_dc = 64; // > su(7) max (63)
        buf.clear();
        assert!(Synthesizer::<FrameHeaderObu, _>::synthesize(&frame2, &seq, &mut buf).is_err());

        let mut frame3 = base_key_frame(512, 512, ObuType::FrameHeader);
        frame3.cdef_params.cdef_damping = 2; // < 3
        buf.clear();
        assert!(Synthesizer::<FrameHeaderObu, _>::synthesize(&frame3, &seq, &mut buf).is_err());
    }

    #[test]
    fn f9_obu_frame_and_uniform_tile_grids() {
        use crate::codec::av1::parser::ObuAction;
        use crate::codec::av1::parser::ParsedObu;
        use crate::codec::av1::parser::Parser;

        // Test 64x64 (1x1 no increment bits), 3840x2160 (2x1), 4096x4096 (1x2),
        // 7680x4320 (2x2), and 8192x8192 (2x4 mandatory 8K grid).
        let grids: &[(u32, u32, u32, u32, u32, u32, u32)] = &[
            (64, 64, 0, 0, 1, 1, 0),
            (1920, 1080, 0, 0, 1, 1, 0),
            (3840, 2160, 1, 0, 2, 1, 1),
            (4096, 4096, 0, 1, 1, 2, 1),
            (7680, 4320, 1, 1, 2, 2, 3),
            (8192, 8192, 1, 2, 2, 4, 5),
        ];

        for &(w, h, cols_log2, rows_log2, cols, rows, ctx_id) in grids {
            let seq = base_seq(w, h);
            let mut frame = base_key_frame(w, h, ObuType::Frame);
            frame.tile_info = TileInfo {
                uniform_tile_spacing_flag: true,
                tile_cols_log2: cols_log2,
                tile_rows_log2: rows_log2,
                tile_cols: cols,
                tile_rows: rows,
                context_update_tile_id: ctx_id,
                tile_size_bytes: if cols_log2 > 0 || rows_log2 > 0 { 4 } else { 0 },
                ..Default::default()
            };

            let num_tiles = (cols * rows) as usize;
            let payloads: Vec<Vec<u8>> =
                (0..num_tiles).map(|i| vec![0xA0 + i as u8; 4 + i]).collect();
            let tile_refs: Vec<&[u8]> = payloads.iter().map(|v| v.as_slice()).collect();

            let mut seq_bytes = Vec::new();
            Synthesizer::<SequenceHeaderObu, _>::synthesize(&seq, &mut seq_bytes).unwrap();
            let mut frame_bytes = Vec::new();
            Synthesizer::<FrameHeaderObu, _>::synthesize_frame(
                &frame,
                &seq,
                &tile_refs,
                &mut frame_bytes,
            )
            .unwrap();

            let mut parser = Parser::default();
            let ObuAction::Process(sobu) = parser.read_obu(&seq_bytes).unwrap() else { panic!() };
            parser.parse_obu(sobu).unwrap();
            let ObuAction::Process(fobu) = parser.read_obu(&frame_bytes).unwrap() else { panic!() };
            assert_eq!(fobu.bytes_used, frame_bytes.len());
            let ParsedObu::Frame(parsed) = parser.parse_obu(fobu).unwrap() else { panic!() };
            assert_eq!(parsed.header.tile_info.tile_cols, cols);
            assert_eq!(parsed.header.tile_info.tile_rows, rows);
            assert_eq!(parsed.header.tile_info.tile_cols_log2, cols_log2);
            assert_eq!(parsed.header.tile_info.tile_rows_log2, rows_log2);
            assert_eq!(parsed.header.tile_info.context_update_tile_id, ctx_id);
            assert_eq!(parsed.tile_group.tiles.len(), num_tiles);
            let tg = parsed.tile_group.obu.as_ref();
            for (i, t) in parsed.tile_group.tiles.iter().enumerate() {
                let start = t.tile_offset as usize;
                let end = start + t.tile_size as usize;
                assert_eq!(&tg[start..end], payloads[i].as_slice());
            }
        }

        // Guard rejects mismatched N x 1 grid where tile_cols != expected.
        let seq = base_seq(1920, 1080);
        let mut bad = base_key_frame(1920, 1080, ObuType::FrameHeader);
        bad.tile_info = TileInfo {
            uniform_tile_spacing_flag: true,
            tile_cols_log2: 1,
            tile_rows_log2: 0,
            tile_cols: 1, // wrong: log2=1 gives 2 cols
            tile_rows: 1,
            tile_size_bytes: 4,
            ..Default::default()
        };
        let mut buf = Vec::new();
        assert!(Synthesizer::<FrameHeaderObu, _>::synthesize(&bad, &seq, &mut buf).is_err());
    }

    #[test]
    fn f9_loop_filter_delta_update_bits() {
        let seq = base_seq(512, 512);
        let mut frame = base_key_frame(512, 512, ObuType::FrameHeader);
        frame.loop_filter_params.loop_filter_level = [10, 12, 8, 8];
        frame.loop_filter_params.loop_filter_delta_enabled = true;
        frame.loop_filter_params.loop_filter_delta_update = true;
        frame.loop_filter_params.loop_filter_ref_deltas = [2, 0, -3, 0, -1, 4, -1, -1];
        frame.loop_filter_params.loop_filter_mode_deltas = [0, -2];

        let parsed = parse_seq_and_frame_hdr(&seq, &frame);
        assert_eq!(
            parsed.loop_filter_params.loop_filter_ref_deltas,
            [2, 0, -3, 0, -1, 4, -1, -1]
        );
        assert_eq!(parsed.loop_filter_params.loop_filter_mode_deltas, [0, -2]);
    }

    #[test]
    fn f9_diff_uv_delta_zero_accepts_equal_nonzero_and_rejects_different() {
        let seq = base_seq(512, 512);
        let mut frame = base_key_frame(512, 512, ObuType::FrameHeader);
        frame.quantization_params.base_q_idx = 100;
        frame.quantization_params.diff_uv_delta = false;
        frame.quantization_params.delta_q_u_dc = -4;
        frame.quantization_params.delta_q_u_ac = 5;
        frame.quantization_params.delta_q_v_dc = -4;
        frame.quantization_params.delta_q_v_ac = 5;

        let parsed = parse_seq_and_frame_hdr(&seq, &frame);
        assert!(!parsed.quantization_params.diff_uv_delta);
        assert_eq!(parsed.quantization_params.delta_q_u_dc, -4);
        assert_eq!(parsed.quantization_params.delta_q_u_ac, 5);
        assert_eq!(parsed.quantization_params.delta_q_v_dc, -4);
        assert_eq!(parsed.quantization_params.delta_q_v_ac, 5);

        // Differing V delta with diff_uv_delta == false must be refused.
        frame.quantization_params.delta_q_v_ac = 6;
        let mut buf = Vec::new();
        assert!(Synthesizer::<FrameHeaderObu, _>::synthesize(&frame, &seq, &mut buf).is_err());
    }

    #[test]
    fn f9_segmentation_update_data_on_inter_frame() {
        use crate::codec::av1::parser::ObuAction;
        use crate::codec::av1::parser::ParsedObu;
        use crate::codec::av1::parser::Parser;

        let seq = base_seq(512, 512);
        let key = base_key_frame(512, 512, ObuType::Frame);

        let mut inter = base_key_frame(512, 512, ObuType::Frame);
        inter.frame_type = FrameType::InterFrame;
        inter.frame_is_intra = false;
        inter.showable_frame = true;
        inter.error_resilient_mode = false;
        inter.force_integer_mv = 0;
        inter.primary_ref_frame = 0;
        inter.is_filter_switchable = true;
        inter.interpolation_filter = InterpolationFilter::Switchable;
        inter.order_hint = 1;
        inter.quantization_params.base_q_idx = 100;
        // update_map = true, temporal_update = false, update_data = true:
        // before the fix, the synthesizer wrote temporal_update (0) where update_data (1) belonged.
        inter.segmentation_params.segmentation_enabled = true;
        inter.segmentation_params.segmentation_update_map = true;
        inter.segmentation_params.segmentation_temporal_update = false;
        inter.segmentation_params.segmentation_update_data = true;
        inter.segmentation_params.feature_enabled[0][0] = true;
        inter.segmentation_params.feature_data[0][0] = -15;
        inter.segmentation_params.feature_enabled[1][1] = true;
        inter.segmentation_params.feature_data[1][1] = 7;

        let mut seq_b = Vec::new();
        Synthesizer::<SequenceHeaderObu, _>::synthesize(&seq, &mut seq_b).unwrap();
        let mut key_b = Vec::new();
        Synthesizer::<FrameHeaderObu, _>::synthesize_frame(&key, &seq, &[&[0x11]], &mut key_b)
            .unwrap();
        let mut inter_b = Vec::new();
        Synthesizer::<FrameHeaderObu, _>::synthesize_frame(&inter, &seq, &[&[0x22]], &mut inter_b)
            .unwrap();

        let mut parser = Parser::default();
        let ObuAction::Process(o) = parser.read_obu(&seq_b).unwrap() else { panic!() };
        parser.parse_obu(o).unwrap();
        let ObuAction::Process(o) = parser.read_obu(&key_b).unwrap() else { panic!() };
        let ParsedObu::Frame(kf) = parser.parse_obu(o).unwrap() else { panic!() };
        parser.ref_frame_update(&kf.header).unwrap();

        let ObuAction::Process(o) = parser.read_obu(&inter_b).unwrap() else { panic!() };
        let ParsedObu::Frame(pf) = parser.parse_obu(o).unwrap() else { panic!() };
        assert!(pf.header.segmentation_params.segmentation_enabled);
        assert!(pf.header.segmentation_params.segmentation_update_map);
        assert!(!pf.header.segmentation_params.segmentation_temporal_update);
        assert!(pf.header.segmentation_params.segmentation_update_data);
        assert_eq!(pf.header.segmentation_params.feature_data[0][0], -15);
        assert_eq!(pf.header.segmentation_params.feature_data[1][1], 7);
    }

    #[test]
    fn f9_delta_lf_params_condition() {
        let seq = base_seq(512, 512);
        let mut frame = base_key_frame(512, 512, ObuType::FrameHeader);
        frame.quantization_params.base_q_idx = 100;
        frame.quantization_params.delta_q_present = true;
        frame.quantization_params.delta_q_res = 2;
        frame.loop_filter_params.delta_lf_present = true;
        frame.loop_filter_params.delta_lf_res = 3;
        frame.loop_filter_params.delta_lf_multi = true;
        frame.allow_intrabc = false;

        let parsed = parse_seq_and_frame_hdr(&seq, &frame);
        assert!(parsed.quantization_params.delta_q_present);
        assert_eq!(parsed.quantization_params.delta_q_res, 2);
        assert!(parsed.loop_filter_params.delta_lf_present);
        assert_eq!(parsed.loop_filter_params.delta_lf_res, 3);
        assert!(parsed.loop_filter_params.delta_lf_multi);

        // delta_lf_present without delta_q_present must be refused.
        frame.quantization_params.delta_q_present = false;
        let mut buf = Vec::new();
        assert!(Synthesizer::<FrameHeaderObu, _>::synthesize(&frame, &seq, &mut buf).is_err());
    }

    #[test]
    fn f9_loop_restoration_wire_order_and_unit_shift() {
        let seq = base_seq(512, 512);
        for &(types, shift, uv_shift) in &[
            (
                [
                    FrameRestorationType::Wiener,
                    FrameRestorationType::Sgrproj,
                    FrameRestorationType::Switchable,
                ],
                0u8,
                0u8,
            ),
            (
                [
                    FrameRestorationType::Sgrproj,
                    FrameRestorationType::Wiener,
                    FrameRestorationType::None,
                ],
                1u8,
                1u8,
            ),
            (
                [
                    FrameRestorationType::Switchable,
                    FrameRestorationType::None,
                    FrameRestorationType::None,
                ],
                2u8,
                0u8,
            ),
        ] {
            let mut frame = base_key_frame(512, 512, ObuType::FrameHeader);
            frame.quantization_params.base_q_idx = 100;
            frame.loop_restoration_params.frame_restoration_type = types;
            frame.loop_restoration_params.uses_lr = true;
            frame.loop_restoration_params.uses_chroma_lr =
                types[1] != FrameRestorationType::None || types[2] != FrameRestorationType::None;
            frame.loop_restoration_params.lr_unit_shift = shift;
            frame.loop_restoration_params.lr_uv_shift = uv_shift;

            let parsed = parse_seq_and_frame_hdr(&seq, &frame);
            assert_eq!(parsed.loop_restoration_params.frame_restoration_type, types);
            assert_eq!(parsed.loop_restoration_params.lr_unit_shift, shift);
            assert_eq!(parsed.loop_restoration_params.lr_uv_shift, uv_shift);
        }
    }

    #[test]
    fn f9_skip_mode_params() {
        use crate::codec::av1::parser::ObuAction;
        use crate::codec::av1::parser::ParsedObu;
        use crate::codec::av1::parser::Parser;

        let seq = base_seq(512, 512);
        // Key frame with order_hint 0 into slot 0, inter frame with order_hint 1 into slot 1,
        // then compound inter frame with order_hint 2 referencing slots 0 and 1 -> skip mode allowed!
        let mut f0 = base_key_frame(512, 512, ObuType::Frame);
        f0.order_hint = 0;
        f0.quantization_params.base_q_idx = 100;

        let mut f1 = base_key_frame(512, 512, ObuType::Frame);
        f1.frame_type = FrameType::InterFrame;
        f1.frame_is_intra = false;
        f1.showable_frame = true;
        f1.error_resilient_mode = false;
        f1.force_integer_mv = 0;
        f1.primary_ref_frame = 0;
        f1.refresh_frame_flags = 1 << 1;
        f1.order_hint = 1;
        f1.is_filter_switchable = true;
        f1.interpolation_filter = InterpolationFilter::Switchable;
        f1.quantization_params.base_q_idx = 100;

        let mut f2 = f1.clone();
        f2.order_hint = 2;
        f2.refresh_frame_flags = 1 << 2;
        f2.ref_frame_idx = [1, 0, 0, 0, 0, 0, 0];
        f2.order_hints[ReferenceFrameType::Last as usize] = 1;
        f2.order_hints[ReferenceFrameType::Last2 as usize] = 0;
        f2.reference_select = true;
        f2.skip_mode_present = true;

        let mut seq_b = Vec::new();
        Synthesizer::<SequenceHeaderObu, _>::synthesize(&seq, &mut seq_b).unwrap();
        let mut b0 = Vec::new();
        Synthesizer::<FrameHeaderObu, _>::synthesize_frame(&f0, &seq, &[&[1]], &mut b0).unwrap();
        let mut b1 = Vec::new();
        Synthesizer::<FrameHeaderObu, _>::synthesize_frame(&f1, &seq, &[&[2]], &mut b1).unwrap();
        let mut b2 = Vec::new();
        Synthesizer::<FrameHeaderObu, _>::synthesize_frame(&f2, &seq, &[&[3]], &mut b2).unwrap();

        let mut parser = Parser::default();
        let ObuAction::Process(o) = parser.read_obu(&seq_b).unwrap() else { panic!() };
        parser.parse_obu(o).unwrap();
        for bytes in [&b0, &b1] {
            let ObuAction::Process(o) = parser.read_obu(bytes).unwrap() else { panic!() };
            let ParsedObu::Frame(pf) = parser.parse_obu(o).unwrap() else { panic!() };
            parser.ref_frame_update(&pf.header).unwrap();
        }
        let ObuAction::Process(o) = parser.read_obu(&b2).unwrap() else { panic!() };
        let ParsedObu::Frame(pf2) = parser.parse_obu(o).unwrap() else { panic!() };
        assert!(pf2.header.reference_select);
        assert!(pf2.header.skip_mode_present);

        // When skip mode is disallowed (reference_select == false), skip_mode_present == true fails.
        f2.reference_select = false;
        let mut bad = Vec::new();
        assert!(Synthesizer::<FrameHeaderObu, _>::synthesize_frame(&f2, &seq, &[&[3]], &mut bad)
            .is_err());
    }

    #[test]
    fn write_su_31_bit_negative_does_not_overflow() {
        use crate::codec::av1::reader::Reader;

        for &(val, expected) in &[
            (-1i32, 0x7fff_ffffu32),
            (-(1i32 << 30), 0x4000_0000u32),
            (-123456789i32, (-123456789i32 as u32) & 0x7fff_ffffu32),
            ((1i32 << 30) - 1, 0x3fff_ffffu32),
        ] {
            let mut buf = Vec::new();
            let written = ObuWriter::new(&mut buf).write_su(31, val).unwrap();
            assert_eq!(written, 31);
            let raw = Reader::new(&buf).0.read_bits::<u32>(31).unwrap();
            assert_eq!(raw, expected, "31-bit su encoding mismatch for {val}");
        }
    }

    #[test]
    fn obu_frame_rejects_show_existing_frame() {
        use crate::codec::av1::parser::ObuAction;
        use crate::codec::av1::parser::ParsedObu;
        use crate::codec::av1::parser::Parser;

        let seq = base_seq(512, 512);
        let mut show_existing = base_key_frame(512, 512, ObuType::Frame);
        show_existing.show_existing_frame = true;
        show_existing.frame_to_show_map_idx = 0;

        let mut buf = Vec::new();
        assert!(matches!(
            Synthesizer::<FrameHeaderObu, _>::synthesize_frame(
                &show_existing,
                &seq,
                &[&[0x01]],
                &mut buf
            ),
            Err(SynthesizerError::InvalidSyntaxElementValue("show_existing_frame"))
        ));
        assert!(matches!(
            Synthesizer::<FrameHeaderObu, _>::synthesize_frame_with_masks(
                &show_existing,
                &seq,
                None,
                &[&[0x01]],
                &mut buf
            ),
            Err(SynthesizerError::InvalidSyntaxElementValue("show_existing_frame"))
        ));
        assert!(matches!(
            Synthesizer::<FrameHeaderObu, _>::synthesize_frame_header_aligned(
                &show_existing,
                &seq,
                None,
                &mut buf
            ),
            Err(SynthesizerError::InvalidSyntaxElementValue("show_existing_frame"))
        ));

        // Standalone OBU_FRAME_HEADER with show_existing_frame == true remains valid and
        // round-trips through Parser after a showable reference frame is decoded.
        let mut hidden_key = base_key_frame(512, 512, ObuType::Frame);
        hidden_key.show_frame = false;
        hidden_key.showable_frame = true;
        hidden_key.error_resilient_mode = false;

        let mut show_hdr = FrameHeaderObu {
            obu_header: ObuHeader {
                obu_type: ObuType::FrameHeader,
                extension_flag: false,
                has_size_field: true,
                temporal_id: 0,
                spatial_id: 0,
            },
            show_existing_frame: true,
            frame_to_show_map_idx: 0,
            ..Default::default()
        };
        let mut seq_b = Vec::new();
        Synthesizer::<SequenceHeaderObu, _>::synthesize(&seq, &mut seq_b).unwrap();
        let mut hidden_b = Vec::new();
        Synthesizer::<FrameHeaderObu, _>::synthesize_frame(
            &hidden_key,
            &seq,
            &[&[0x11]],
            &mut hidden_b,
        )
        .unwrap();
        let mut show_b = Vec::new();
        Synthesizer::<FrameHeaderObu, _>::synthesize(&show_hdr, &seq, &mut show_b).unwrap();

        let mut parser = Parser::default();
        let ObuAction::Process(o) = parser.read_obu(&seq_b).unwrap() else { panic!() };
        parser.parse_obu(o).unwrap();
        let ObuAction::Process(o) = parser.read_obu(&hidden_b).unwrap() else { panic!() };
        let ParsedObu::Frame(hf) = parser.parse_obu(o).unwrap() else { panic!() };
        parser.ref_frame_update(&hf.header).unwrap();

        let ObuAction::Process(o) = parser.read_obu(&show_b).unwrap() else { panic!() };
        let ParsedObu::FrameHeader(parsed) = parser.parse_obu(o).unwrap() else { panic!() };
        assert!(parsed.show_existing_frame);
        assert_eq!(parsed.frame_to_show_map_idx, 0);

        show_hdr.frame_to_show_map_idx = 8; // > 3 bits
        show_b.clear();
        assert!(Synthesizer::<FrameHeaderObu, _>::synthesize(&show_hdr, &seq, &mut show_b).is_err());
    }

    #[test]
    fn cdef_params_secondary_strength_strict_set() {
        let seq = base_seq(512, 512);
        let mut frame = base_key_frame(512, 512, ObuType::FrameHeader);
        frame.cdef_params.cdef_damping = 4;
        frame.cdef_params.cdef_bits = 2;
        frame.cdef_params.cdef_y_pri_strength[..4].copy_from_slice(&[0, 5, 10, 15]);
        frame.cdef_params.cdef_y_sec_strength[..4].copy_from_slice(&[0, 1, 2, 4]);
        frame.cdef_params.cdef_uv_pri_strength[..4].copy_from_slice(&[1, 6, 11, 14]);
        frame.cdef_params.cdef_uv_sec_strength[..4].copy_from_slice(&[4, 2, 1, 0]);

        let parsed = parse_seq_and_frame_hdr(&seq, &frame);
        assert_eq!(parsed.cdef_params.cdef_y_sec_strength[..4], [0, 1, 2, 4]);
        assert_eq!(parsed.cdef_params.cdef_uv_sec_strength[..4], [4, 2, 1, 0]);

        // Value 3 is not in AV1 5.9.19's decoded set {0, 1, 2, 4} and must be rejected.
        for bad_val in [3u32, 5u32] {
            let mut bad_y = frame.clone();
            bad_y.cdef_params.cdef_y_sec_strength[1] = bad_val;
            let mut buf = Vec::new();
            assert!(matches!(
                Synthesizer::<FrameHeaderObu, _>::synthesize(&bad_y, &seq, &mut buf),
                Err(SynthesizerError::InvalidSyntaxElementValue("cdef_y_sec_strength"))
            ));

            let mut bad_uv = frame.clone();
            bad_uv.cdef_params.cdef_uv_sec_strength[2] = bad_val;
            buf.clear();
            assert!(matches!(
                Synthesizer::<FrameHeaderObu, _>::synthesize(&bad_uv, &seq, &mut buf),
                Err(SynthesizerError::InvalidSyntaxElementValue("cdef_uv_sec_strength"))
            ));
        }
    }

    #[test]
    fn lr_params_and_header_num_planes_validation() {
        let mut seq = base_seq(512, 512);
        let mut frame = base_key_frame(512, 512, ObuType::FrameHeader);
        frame.loop_restoration_params.frame_restoration_type = [
            FrameRestorationType::Wiener,
            FrameRestorationType::None,
            FrameRestorationType::None,
        ];
        frame.loop_restoration_params.uses_lr = true;
        frame.loop_restoration_params.uses_chroma_lr = false;
        frame.loop_restoration_params.lr_unit_shift = 1;

        // Invalid num_planes (0, 2, 4) must return Err without OOB panic or 0-bit emission.
        for bad_planes in [0u32, 2, 4, 99] {
            seq.num_planes = bad_planes;
            let mut buf = Vec::new();
            assert!(matches!(
                Synthesizer::<FrameHeaderObu, _>::synthesize(&frame, &seq, &mut buf),
                Err(SynthesizerError::InvalidSyntaxElementValue("NumPlanes"))
            ));
        }

        // Valid monochrome (num_planes == 1) round-trips cleanly.
        seq.num_planes = 1;
        seq.color_config.mono_chrome = true;
        seq.color_config.separate_uv_delta_q = false;
        let parsed = parse_seq_and_frame_hdr(&seq, &frame);
        assert_eq!(parsed.loop_restoration_params.frame_restoration_type[0], FrameRestorationType::Wiener);
        assert!(parsed.loop_restoration_params.uses_lr);
        assert!(!parsed.loop_restoration_params.uses_chroma_lr);
    }

    #[test]
    fn order_hint_bits_validation_rejects_zero_and_mismatch() {
        let mut seq = base_seq(512, 512);
        let mut inter = base_key_frame(512, 512, ObuType::FrameHeader);
        inter.frame_type = FrameType::InterFrame;
        inter.frame_is_intra = false;
        inter.showable_frame = true;
        inter.error_resilient_mode = false;
        inter.force_integer_mv = 0;
        inter.primary_ref_frame = 0;
        inter.reference_select = true;
        inter.is_filter_switchable = true;
        inter.interpolation_filter = InterpolationFilter::Switchable;

        // enable_order_hint == true with order_hint_bits == 0 previously panicked on 1 << (0 - 1)
        // in get_relative_dist inside skip_mode_params.
        for (bits, bits_minus_1) in [(0, -1), (0, 0), (-1, -2), (9, 8)] {
            seq.enable_order_hint = true;
            seq.order_hint_bits = bits;
            seq.order_hint_bits_minus_1 = bits_minus_1;
            let mut buf = Vec::new();
            assert!(matches!(
                Synthesizer::<FrameHeaderObu, _>::synthesize(&inter, &seq, &mut buf),
                Err(SynthesizerError::InvalidSyntaxElementValue("OrderHintBits"))
            ));
        }

        // Mismatch between order_hint_bits and order_hint_bits_minus_1 + 1.
        seq.enable_order_hint = true;
        seq.order_hint_bits = 8;
        seq.order_hint_bits_minus_1 = 6;
        let mut buf = Vec::new();
        assert!(matches!(
            Synthesizer::<FrameHeaderObu, _>::synthesize(&inter, &seq, &mut buf),
            Err(SynthesizerError::InvalidSyntaxElementValue("order_hint_bits_minus_1"))
        ));

        // enable_order_hint == false with non-zero order_hint_bits.
        seq.enable_order_hint = false;
        seq.order_hint_bits = 8;
        seq.order_hint_bits_minus_1 = 7;
        buf.clear();
        assert!(matches!(
            Synthesizer::<FrameHeaderObu, _>::synthesize(&inter, &seq, &mut buf),
            Err(SynthesizerError::InvalidSyntaxElementValue("OrderHintBits"))
        ));
    }

    #[test]
    fn skip_mode_params_rejects_order_hints_mismatch_with_ref_order_hint() {
        use crate::codec::av1::parser::ObuAction;
        use crate::codec::av1::parser::ParsedObu;
        use crate::codec::av1::parser::Parser;

        let seq = base_seq(512, 512);
        let mut f0 = base_key_frame(512, 512, ObuType::Frame);
        f0.order_hint = 0;

        let mut f1 = base_key_frame(512, 512, ObuType::Frame);
        f1.frame_type = FrameType::InterFrame;
        f1.frame_is_intra = false;
        f1.showable_frame = true;
        f1.error_resilient_mode = false;
        f1.force_integer_mv = 0;
        f1.primary_ref_frame = 0;
        f1.refresh_frame_flags = 1 << 1;
        f1.order_hint = 1;
        f1.is_filter_switchable = true;
        f1.interpolation_filter = InterpolationFilter::Switchable;

        // Error-resilient compound inter frame signaling ref_order_hint explicitly.
        let mut f2 = f1.clone();
        f2.error_resilient_mode = true;
        f2.primary_ref_frame = PRIMARY_REF_NONE;
        f2.order_hint = 2;
        f2.refresh_frame_flags = 1 << 2;
        f2.ref_frame_idx = [1, 0, 0, 0, 0, 0, 0];
        f2.ref_order_hint = [0, 1, 0, 0, 0, 0, 0, 0];
        f2.reference_select = true;
        f2.skip_mode_present = true;

        // With mismatched order_hints (left at 0 for Last while ref_order_hint[1] == 1),
        // synthesizer must reject rather than silently desyncing by 1 bit.
        let mut bad_buf = Vec::new();
        assert!(matches!(
            Synthesizer::<FrameHeaderObu, _>::synthesize_frame(&f2, &seq, &[&[3]], &mut bad_buf),
            Err(SynthesizerError::InvalidSyntaxElementValue("order_hints"))
        ));

        // Once order_hints[1..=7] agrees with ref_order_hint[ref_frame_idx[i]], round-trip passes.
        f2.order_hints[ReferenceFrameType::Last as usize] = 1;
        let mut seq_b = Vec::new();
        Synthesizer::<SequenceHeaderObu, _>::synthesize(&seq, &mut seq_b).unwrap();
        let mut b0 = Vec::new();
        Synthesizer::<FrameHeaderObu, _>::synthesize_frame(&f0, &seq, &[&[1]], &mut b0).unwrap();
        let mut b1 = Vec::new();
        Synthesizer::<FrameHeaderObu, _>::synthesize_frame(&f1, &seq, &[&[2]], &mut b1).unwrap();
        let mut b2 = Vec::new();
        Synthesizer::<FrameHeaderObu, _>::synthesize_frame(&f2, &seq, &[&[3]], &mut b2).unwrap();

        let mut parser = Parser::default();
        let ObuAction::Process(o) = parser.read_obu(&seq_b).unwrap() else { panic!() };
        parser.parse_obu(o).unwrap();
        for bytes in [&b0, &b1] {
            let ObuAction::Process(o) = parser.read_obu(bytes).unwrap() else { panic!() };
            let ParsedObu::Frame(pf) = parser.parse_obu(o).unwrap() else { panic!() };
            parser.ref_frame_update(&pf.header).unwrap();
        }
        let ObuAction::Process(o) = parser.read_obu(&b2).unwrap() else { panic!() };
        let ParsedObu::Frame(pf2) = parser.parse_obu(o).unwrap() else { panic!() };
        assert!(pf2.header.skip_mode_present);

        // When `reference_select` is false (single-reference LowDelay inter frame), skip mode is
        // unconditionally disallowed and `order_hints` is never read; leaving `order_hints`
        // default-zeroed while `ref_order_hint[0] != 0` must still synthesize cleanly.
        let mut f_single = f2;
        f_single.reference_select = false;
        f_single.skip_mode_present = false;
        f_single.ref_frame_idx = [0; REFS_PER_FRAME];
        f_single.ref_order_hint = [1, 0, 0, 0, 0, 0, 0, 0];
        f_single.order_hints = [0; 8];
        let mut single_buf = Vec::new();
        Synthesizer::<FrameHeaderObu, _>::synthesize_frame(
            &f_single,
            &seq,
            &[&[3]],
            &mut single_buf,
        )
        .unwrap();
    }

    #[test]
    fn loop_filter_params_strict_validation() {
        let seq = base_seq(512, 512);
        let mut buf = Vec::new();

        // 1. mode_deltas >= 4 must be rejected upfront even when deltas are not coded.
        let base_frame = base_key_frame(512, 512, ObuType::Frame);
        assert!(matches!(
            Synthesizer::<FrameHeaderObu, _>::synthesize_frame_with_masks(
                &base_frame,
                &seq,
                Some(LoopFilterDeltaUpdateMasks { ref_deltas: 0, mode_deltas: 4 }),
                &[&[0x01]],
                &mut buf,
            ),
            Err(SynthesizerError::InvalidSyntaxElementValue("update_mode_delta"))
        ));

        // 2. Non-zero masks rejected when !loop_filter_delta_enabled.
        assert!(matches!(
            Synthesizer::<FrameHeaderObu, _>::synthesize_frame_with_masks(
                &base_frame,
                &seq,
                Some(LoopFilterDeltaUpdateMasks { ref_deltas: 1, mode_deltas: 0 }),
                &[&[0x01]],
                &mut buf,
            ),
            Err(SynthesizerError::InvalidSyntaxElementValue("loop_filter_delta_update"))
        ));

        // 3. Non-zero masks rejected when loop_filter_delta_enabled && !loop_filter_delta_update.
        let mut no_update = base_frame.clone();
        no_update.loop_filter_params.loop_filter_delta_enabled = true;
        no_update.loop_filter_params.loop_filter_delta_update = false;
        assert!(matches!(
            Synthesizer::<FrameHeaderObu, _>::synthesize_frame_with_masks(
                &no_update,
                &seq,
                Some(LoopFilterDeltaUpdateMasks { ref_deltas: 0, mode_deltas: 1 }),
                &[&[0x01]],
                &mut buf,
            ),
            Err(SynthesizerError::InvalidSyntaxElementValue("loop_filter_delta_update"))
        ));
        // Zero masks are accepted when deltas are not coded.
        buf.clear();
        Synthesizer::<FrameHeaderObu, _>::synthesize_frame_with_masks(
            &no_update,
            &seq,
            Some(LoopFilterDeltaUpdateMasks { ref_deltas: 0, mode_deltas: 0 }),
            &[&[0x01]],
            &mut buf,
        )
        .unwrap();

        // 4. Non-zero masks rejected when coded_lossless or allow_intrabc.
        let mut lossless = base_frame.clone();
        lossless.quantization_params.base_q_idx = 0;
        lossless.coded_lossless = true;
        lossless.all_lossless = true;
        lossless.lossless_array = [true; MAX_SEGMENTS];
        lossless.tx_mode = TxMode::Only4x4;
        lossless.tx_mode_select = 0;
        lossless.loop_filter_params.loop_filter_delta_enabled = true;
        lossless.loop_filter_params.loop_filter_delta_update = true;
        lossless.loop_filter_params.loop_filter_ref_deltas = [1, 0, 0, 0, -1, 0, -1, -1];
        lossless.loop_filter_params.loop_filter_mode_deltas = [0, 0];
        assert!(matches!(
            Synthesizer::<FrameHeaderObu, _>::synthesize_frame_with_masks(
                &lossless,
                &seq,
                Some(LoopFilterDeltaUpdateMasks { ref_deltas: 1, mode_deltas: 0 }),
                &[&[0x01]],
                &mut buf,
            ),
            Err(SynthesizerError::InvalidSyntaxElementValue("loop_filter_delta_update"))
        ));

        let mut seq_ibc = seq.clone();
        seq_ibc.seq_choose_screen_content_tools = true;
        seq_ibc.seq_force_screen_content_tools = SELECT_SCREEN_CONTENT_TOOLS as u32;
        seq_ibc.seq_choose_integer_mv = true;
        seq_ibc.seq_force_integer_mv = SELECT_INTEGER_MV as u32;
        let mut intrabc = base_frame.clone();
        intrabc.allow_screen_content_tools = 1;
        intrabc.allow_intrabc = true;
        intrabc.loop_filter_params.loop_filter_delta_enabled = true;
        intrabc.loop_filter_params.loop_filter_delta_update = true;
        intrabc.loop_filter_params.loop_filter_ref_deltas = [1, 0, 0, 0, -1, 0, -1, -1];
        intrabc.loop_filter_params.loop_filter_mode_deltas = [0, 0];
        assert!(matches!(
            Synthesizer::<FrameHeaderObu, _>::synthesize_frame_with_masks(
                &intrabc,
                &seq_ibc,
                Some(LoopFilterDeltaUpdateMasks { ref_deltas: 0, mode_deltas: 1 }),
                &[&[0x01]],
                &mut buf,
            ),
            Err(SynthesizerError::InvalidSyntaxElementValue("loop_filter_delta_update"))
        ));
        // Zero masks on allow_intrabc pass cleanly through loop_filter_params.
        buf.clear();
        Synthesizer::<FrameHeaderObu, _>::synthesize_frame_with_masks(
            &intrabc,
            &seq_ibc,
            Some(LoopFilterDeltaUpdateMasks { ref_deltas: 0, mode_deltas: 0 }),
            &[&[0x01]],
            &mut buf,
        )
        .unwrap();

        // 5. !loop_filter_delta_enabled && loop_filter_delta_update rejected.
        let mut bad_update_flag = base_key_frame(512, 512, ObuType::FrameHeader);
        bad_update_flag.loop_filter_params.loop_filter_delta_enabled = false;
        bad_update_flag.loop_filter_params.loop_filter_delta_update = true;
        buf.clear();
        assert!(matches!(
            Synthesizer::<FrameHeaderObu, _>::synthesize(&bad_update_flag, &seq, &mut buf),
            Err(SynthesizerError::InvalidSyntaxElementValue("loop_filter_delta_update"))
        ));

        // 6. Non-zero uncoded chroma filter levels rejected when luma levels are both 0.
        let mut bad_chroma_zero_luma = base_key_frame(512, 512, ObuType::FrameHeader);
        bad_chroma_zero_luma.loop_filter_params.loop_filter_level = [0, 0, 4, 0];
        buf.clear();
        assert!(matches!(
            Synthesizer::<FrameHeaderObu, _>::synthesize(&bad_chroma_zero_luma, &seq, &mut buf),
            Err(SynthesizerError::InvalidSyntaxElementValue("loop_filter_level"))
        ));
        bad_chroma_zero_luma.loop_filter_params.loop_filter_level = [0, 0, 0, 7];
        buf.clear();
        assert!(matches!(
            Synthesizer::<FrameHeaderObu, _>::synthesize(&bad_chroma_zero_luma, &seq, &mut buf),
            Err(SynthesizerError::InvalidSyntaxElementValue("loop_filter_level"))
        ));

        // 7. Non-zero uncoded chroma filter levels rejected when monochrome (num_planes == 1).
        let mut mono_seq = base_seq(512, 512);
        mono_seq.num_planes = 1;
        mono_seq.color_config.mono_chrome = true;
        mono_seq.color_config.separate_uv_delta_q = false;
        let mut bad_chroma_mono = base_key_frame(512, 512, ObuType::FrameHeader);
        bad_chroma_mono.loop_filter_params.loop_filter_level = [10, 10, 5, 0];
        buf.clear();
        assert!(matches!(
            Synthesizer::<FrameHeaderObu, _>::synthesize(&bad_chroma_mono, &mono_seq, &mut buf),
            Err(SynthesizerError::InvalidSyntaxElementValue("loop_filter_level"))
        ));
    }

    #[test]
    fn buffer_removal_time_gating_and_per_frame_values() {
        let mut seq = base_seq(512, 512);
        seq.timing_info_present_flag = true;
        seq.timing_info.num_units_in_display_tick = 1;
        seq.timing_info.time_scale = 30;
        seq.timing_info.equal_picture_interval = true;
        seq.decoder_model_info_present_flag = true;
        seq.decoder_model_info.buffer_delay_length_minus_1 = 9;
        seq.decoder_model_info.num_units_in_decoding_tick = 1;
        seq.decoder_model_info.buffer_removal_time_length_minus_1 = 11; // 12 bits
        seq.decoder_model_info.frame_presentation_time_length_minus_1 = 9;
        seq.operating_points_cnt_minus_1 = 1;
        seq.operating_points[0].idc = 0;
        seq.operating_points[0].decoder_model_present_for_this_op = true;
        seq.operating_points[0].decoder_buffer_delay = 555;
        seq.operating_points[0].encoder_buffer_delay = 111;
        seq.operating_points[1].idc = 0x0101; // spatial 0, temporal 0
        seq.operating_points[1].decoder_model_present_for_this_op = true;
        seq.operating_points[1].decoder_buffer_delay = 777;
        seq.operating_points[1].encoder_buffer_delay = 222;

        // When buffer_removal_time_present_flag == false, NO removal times may be emitted.
        let mut frame_absent = base_key_frame(512, 512, ObuType::FrameHeader);
        frame_absent.buffer_removal_time_present_flag = false;
        let parsed_absent = parse_seq_and_frame_hdr(&seq, &frame_absent);
        assert!(!parsed_absent.buffer_removal_time_present_flag);
        assert_eq!(parsed_absent.buffer_removal_time[0], 0);
        assert_eq!(parsed_absent.buffer_removal_time[1], 0);

        // When buffer_removal_time_present_flag == true, emit per-frame buffer_removal_time[op],
        // NOT sequence decoder_buffer_delay!
        let mut frame_present = base_key_frame(512, 512, ObuType::FrameHeader);
        frame_present.buffer_removal_time_present_flag = true;
        frame_present.buffer_removal_time[0] = 1234;
        frame_present.buffer_removal_time[1] = 2345;
        let parsed_present = parse_seq_and_frame_hdr(&seq, &frame_present);
        assert!(parsed_present.buffer_removal_time_present_flag);
        assert_eq!(parsed_present.buffer_removal_time[0], 1234);
        assert_eq!(parsed_present.buffer_removal_time[1], 2345);

        // Out-of-bounds operating_points_cnt_minus_1 and buffer_removal_time_length_minus_1 rejected.
        let mut bad_seq = seq.clone();
        bad_seq.operating_points_cnt_minus_1 = MAX_NUM_OPERATING_POINTS as u32;
        let mut buf = Vec::new();
        assert!(matches!(
            Synthesizer::<FrameHeaderObu, _>::synthesize(&frame_present, &bad_seq, &mut buf),
            Err(SynthesizerError::InvalidSyntaxElementValue("operating_points_cnt_minus_1"))
        ));

        let mut bad_len_seq = seq.clone();
        bad_len_seq.decoder_model_info.buffer_removal_time_length_minus_1 = 32;
        buf.clear();
        assert!(matches!(
            Synthesizer::<FrameHeaderObu, _>::synthesize(&frame_present, &bad_len_seq, &mut buf),
            Err(SynthesizerError::InvalidSyntaxElementValue("buffer_removal_time_length_minus_1"))
        ));

        // buffer_removal_time_present_flag == true without decoder_model_info_present_flag rejected.
        let plain_seq = base_seq(512, 512);
        buf.clear();
        assert!(matches!(
            Synthesizer::<FrameHeaderObu, _>::synthesize(&frame_present, &plain_seq, &mut buf),
            Err(SynthesizerError::InvalidSyntaxElementValue("buffer_removal_time_present_flag"))
        ));
    }

    #[test]
    fn frame_id_numbers_inter_returns_unsupported_and_intra_roundtrips() {
        let mut seq = base_seq(512, 512);
        seq.frame_id_numbers_present_flag = true;
        seq.delta_frame_id_length_minus_2 = 5; // 7 bits
        seq.additional_frame_id_length_minus_1 = 2; // idLen = 5 + 2 + 3 = 10 bits

        // Intra key frame with frame_id_numbers_present_flag == true round-trips cleanly.
        let mut key = base_key_frame(512, 512, ObuType::FrameHeader);
        key.current_frame_id = 42;
        let parsed = parse_seq_and_frame_hdr(&seq, &key);
        assert_eq!(parsed.current_frame_id, 42);

        // Inter frame with frame_id_numbers_present_flag == true must return Unsupported cleanly
        // (even when current_frame_id == 0 < ref_frame_idx[0], which previously underflowed).
        let mut inter = base_key_frame(512, 512, ObuType::FrameHeader);
        inter.frame_type = FrameType::InterFrame;
        inter.frame_is_intra = false;
        inter.showable_frame = true;
        inter.error_resilient_mode = false;
        inter.force_integer_mv = 0;
        inter.primary_ref_frame = 0;
        inter.current_frame_id = 0;
        inter.ref_frame_idx = [3, 2, 1, 0, 0, 0, 0];
        let mut buf = Vec::new();
        assert!(matches!(
            Synthesizer::<FrameHeaderObu, _>::synthesize(&inter, &seq, &mut buf),
            Err(SynthesizerError::Unsupported)
        ));
    }

    #[test]
    fn implied_flags_reduced_still_and_force_integer_mv() {
        use crate::codec::av1::parser::ObuAction;
        use crate::codec::av1::parser::ParsedObu;
        use crate::codec::av1::parser::Parser;

        // 1 & 2: reduced_still_picture_header implies show_existing_frame == false and
        // showable_frame == false.
        let mut still_seq = base_seq(512, 512);
        still_seq.still_picture = true;
        still_seq.reduced_still_picture_header = true;
        still_seq.enable_order_hint = false;
        still_seq.order_hint_bits = 0;
        still_seq.order_hint_bits_minus_1 = -1;
        still_seq.seq_choose_screen_content_tools = true;
        still_seq.seq_force_screen_content_tools = SELECT_SCREEN_CONTENT_TOOLS as u32;
        still_seq.seq_choose_integer_mv = true;
        still_seq.seq_force_integer_mv = SELECT_INTEGER_MV as u32;

        let mut still_frame = base_key_frame(512, 512, ObuType::FrameHeader);
        still_frame.show_existing_frame = false;
        still_frame.show_frame = true;
        still_frame.showable_frame = false;
        still_frame.disable_frame_end_update_cdf = true;

        let parsed_still = parse_seq_and_frame_hdr(&still_seq, &still_frame);
        assert!(!parsed_still.show_existing_frame);
        assert!(parsed_still.show_frame);
        assert!(!parsed_still.showable_frame);

        let mut bad_existing = still_frame.clone();
        bad_existing.show_existing_frame = true;
        let mut buf = Vec::new();
        assert!(matches!(
            Synthesizer::<FrameHeaderObu, _>::synthesize(&bad_existing, &still_seq, &mut buf),
            Err(SynthesizerError::InvalidSyntaxElementValue("show_existing_frame"))
        ));

        let mut bad_showable = still_frame.clone();
        bad_showable.showable_frame = true;
        buf.clear();
        assert!(matches!(
            Synthesizer::<FrameHeaderObu, _>::synthesize(&bad_showable, &still_seq, &mut buf),
            Err(SynthesizerError::InvalidSyntaxElementValue("showable_frame"))
        ));

        // 3: Inter frame with force_integer_mv != 0 implies allow_high_precision_mv == false.
        let mut seq = base_seq(512, 512);
        seq.seq_choose_screen_content_tools = true;
        seq.seq_force_screen_content_tools = SELECT_SCREEN_CONTENT_TOOLS as u32;
        seq.seq_choose_integer_mv = true;
        seq.seq_force_integer_mv = SELECT_INTEGER_MV as u32;

        let key = base_key_frame(512, 512, ObuType::Frame);
        let mut inter = base_key_frame(512, 512, ObuType::Frame);
        inter.frame_type = FrameType::InterFrame;
        inter.frame_is_intra = false;
        inter.showable_frame = true;
        inter.error_resilient_mode = false;
        inter.allow_screen_content_tools = 1;
        inter.force_integer_mv = 1;
        inter.allow_high_precision_mv = false;
        inter.primary_ref_frame = 0;
        inter.order_hint = 1;
        inter.is_filter_switchable = true;
        inter.interpolation_filter = InterpolationFilter::Switchable;

        let mut seq_b = Vec::new();
        Synthesizer::<SequenceHeaderObu, _>::synthesize(&seq, &mut seq_b).unwrap();
        let mut key_b = Vec::new();
        Synthesizer::<FrameHeaderObu, _>::synthesize_frame(&key, &seq, &[&[1]], &mut key_b)
            .unwrap();
        let mut inter_b = Vec::new();
        Synthesizer::<FrameHeaderObu, _>::synthesize_frame(&inter, &seq, &[&[2]], &mut inter_b)
            .unwrap();

        let mut parser = Parser::default();
        let ObuAction::Process(o) = parser.read_obu(&seq_b).unwrap() else { panic!() };
        parser.parse_obu(o).unwrap();
        let ObuAction::Process(o) = parser.read_obu(&key_b).unwrap() else { panic!() };
        let ParsedObu::Frame(kf) = parser.parse_obu(o).unwrap() else { panic!() };
        parser.ref_frame_update(&kf.header).unwrap();
        let ObuAction::Process(o) = parser.read_obu(&inter_b).unwrap() else { panic!() };
        let ParsedObu::Frame(pf) = parser.parse_obu(o).unwrap() else { panic!() };
        assert_eq!(pf.header.force_integer_mv, 1);
        assert!(!pf.header.allow_high_precision_mv);

        // allow_high_precision_mv == true with force_integer_mv != 0 must be rejected.
        inter.allow_high_precision_mv = true;
        inter_b.clear();
        assert!(matches!(
            Synthesizer::<FrameHeaderObu, _>::synthesize_frame(&inter, &seq, &[&[2]], &mut inter_b),
            Err(SynthesizerError::InvalidSyntaxElementValue("allow_high_precision_mv"))
        ));
    }

    #[test]
    fn superres_frame_size_and_render_size_roundtrip_and_validation() {
        let mut seq = base_seq(1920, 1080);
        seq.enable_superres = true;

        // Round-trip superres 1920 -> denom 12 -> 1280 for both frame_size_override_flag values.
        for override_flag in [false, true] {
            let mut frame = base_key_frame(1920, 1080, ObuType::FrameHeader);
            frame.frame_size_override_flag = override_flag;
            frame.use_superres = true;
            frame.superres_denom = 12;
            frame.upscaled_width = 1920;
            frame.frame_width = 1280;
            frame.frame_height = 1080;
            frame.render_width = 1920;
            frame.render_height = 1080;

            let parsed = parse_seq_and_frame_hdr(&seq, &frame);
            assert!(parsed.use_superres);
            assert_eq!(parsed.superres_denom, 12);
            assert_eq!(parsed.upscaled_width, 1920);
            assert_eq!(parsed.frame_width, 1280);
            assert_eq!(parsed.frame_height, 1080);
            assert_eq!(parsed.render_width, 1920);
            assert_eq!(parsed.render_height, 1080);
        }

        // frame_size_override_flag with upscaled_width or frame_height > max must be rejected.
        let mut over_w = base_key_frame(1920, 1080, ObuType::FrameHeader);
        over_w.frame_size_override_flag = true;
        over_w.upscaled_width = 1921;
        over_w.frame_width = 1921;
        over_w.render_width = 1921;
        let mut buf = Vec::new();
        assert!(matches!(
            Synthesizer::<FrameHeaderObu, _>::synthesize(&over_w, &seq, &mut buf),
            Err(SynthesizerError::InvalidSyntaxElementValue("UpscaledWidth"))
        ));

        let mut over_h = base_key_frame(1920, 1080, ObuType::FrameHeader);
        over_h.frame_size_override_flag = true;
        over_h.frame_height = 1081;
        over_h.render_height = 1081;
        buf.clear();
        assert!(matches!(
            Synthesizer::<FrameHeaderObu, _>::synthesize(&over_h, &seq, &mut buf),
            Err(SynthesizerError::InvalidSyntaxElementValue("FrameHeight"))
        ));

        // Mismatched coded frame_width for superres must be rejected.
        let mut bad_coded_w = base_key_frame(1920, 1080, ObuType::FrameHeader);
        bad_coded_w.use_superres = true;
        bad_coded_w.superres_denom = 12;
        bad_coded_w.upscaled_width = 1920;
        bad_coded_w.frame_width = 1920; // should be 1280
        buf.clear();
        assert!(matches!(
            Synthesizer::<FrameHeaderObu, _>::synthesize(&bad_coded_w, &seq, &mut buf),
            Err(SynthesizerError::InvalidSyntaxElementValue("FrameWidth"))
        ));

        // superres_denom outside 9..=16 must be rejected without underflow.
        for bad_denom in [0u32, 8, 17] {
            let mut bad_denom_frame = base_key_frame(1920, 1080, ObuType::FrameHeader);
            bad_denom_frame.use_superres = true;
            bad_denom_frame.superres_denom = bad_denom;
            buf.clear();
            assert!(matches!(
                Synthesizer::<FrameHeaderObu, _>::synthesize(&bad_denom_frame, &seq, &mut buf),
                Err(SynthesizerError::InvalidSyntaxElementValue("superres_denom"))
            ));
        }

        // render_width == 0 or render_height == 0 must be rejected without underflow.
        let mut bad_rw = base_key_frame(1920, 1080, ObuType::FrameHeader);
        bad_rw.render_and_frame_size_different = true;
        bad_rw.render_width = 0;
        bad_rw.render_height = 1080;
        buf.clear();
        assert!(matches!(
            Synthesizer::<FrameHeaderObu, _>::synthesize(&bad_rw, &seq, &mut buf),
            Err(SynthesizerError::InvalidSyntaxElementValue("RenderWidth"))
        ));

        let mut bad_rh = base_key_frame(1920, 1080, ObuType::FrameHeader);
        bad_rh.render_and_frame_size_different = true;
        bad_rh.render_width = 1920;
        bad_rh.render_height = 0;
        buf.clear();
        assert!(matches!(
            Synthesizer::<FrameHeaderObu, _>::synthesize(&bad_rh, &seq, &mut buf),
            Err(SynthesizerError::InvalidSyntaxElementValue("RenderHeight"))
        ));
    }
}
