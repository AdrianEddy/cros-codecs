// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! Clean-room bitstream header builders, level selection tables, and AV1 filter proposals for
//! stateless hardware encoders.
//!
//! Every builder takes explicit values, validates that every value fits its syntax element
//! (returning [`HeaderError`] in both debug and release builds — never silently clamping or
//! truncating), synthesizes the bitstream, and reads it back with this crate's parsers to verify
//! field-for-field agreement.

pub mod av1;
pub mod av1_filter;
pub mod h264;
pub mod h265;
pub mod level;

pub use crate::encoder::EncoderColorInfo;

/// Chroma subsampling format for encoded streams.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ChromaFormat {
    Yuv420,
    Yuv422,
    Yuv444,
}

impl ChromaFormat {
    /// `chroma_format_idc` per ITU-T H.264 / H.265 Table 6-1.
    pub const fn idc(self) -> u8 {
        match self {
            ChromaFormat::Yuv420 => 1,
            ChromaFormat::Yuv422 => 2,
            ChromaFormat::Yuv444 => 3,
        }
    }

    /// `(SubWidthC, SubHeightC)` per ITU-T H.264 / H.265 Table 6-1.
    pub const fn sub_width_height(self) -> (u32, u32) {
        match self {
            ChromaFormat::Yuv420 => (2, 2),
            ChromaFormat::Yuv422 => (2, 1),
            ChromaFormat::Yuv444 => (1, 1),
        }
    }
}

/// Video Usability Information (VUI) inputs shared by H.264 and HEVC parameter-set builders.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Vui {
    /// Sample aspect ratio `(width, height)`. `None` or a zero component means unknown.
    pub sar: Option<(u16, u16)>,
    /// Sequence CICP colour description and range.
    pub color: EncoderColorInfo,
    /// Chroma sample location type (0 = left, 1 = centre, 2 = top-left, 3 = top,
    /// 4 = bottom-left, 5 = bottom), coded for 4:2:0 streams when present.
    pub chroma_loc: Option<u8>,
    /// Exact frame rate `(num, den)` when stated by the application; `None` omits timing info.
    pub frame_rate: Option<(u32, u32)>,
}

/// Error returned by the header builders when an input violates specification limits or fails
/// synthesis / read-back verification.
#[derive(Debug, thiserror::Error)]
pub enum HeaderError {
    #[error("invalid header value for {field}: {reason}")]
    InvalidValue { field: &'static str, reason: &'static str },
    #[error("H.264 synthesis failed: {0}")]
    H264Synthesizer(#[from] crate::codec::h264::synthesizer::SynthesizerError),
    #[error("H.265 synthesis failed: {0}")]
    H265Synthesizer(#[from] crate::codec::h265::synthesizer::SynthesizerError),
    #[error("AV1 synthesis failed: {0}")]
    Av1Synthesizer(#[from] crate::codec::av1::synthesizer::SynthesizerError),
    #[error("self-check parse failed: {0}")]
    ParseBack(String),
    #[error("self-check mismatch: parsed {what} differs from built struct")]
    RoundTripMismatch { what: &'static str },
}

pub(crate) fn gcd_u16(mut a: u16, mut b: u16) -> u16 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

pub(crate) fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Reduces a positive sample aspect ratio and maps it to H.264 / H.265 Table E-1
/// `(aspect_ratio_idc, sar_width, sar_height)`.
pub(crate) fn map_sar(sar: (u16, u16)) -> Option<(u8, u16, u16)> {
    let (w, h) = sar;
    if w == 0 || h == 0 {
        return None;
    }
    let g = gcd_u16(w, h);
    let (rw, rh) = (w / g, h / g);
    let idc = match (rw, rh) {
        (1, 1) => 1,
        (12, 11) => 2,
        (10, 11) => 3,
        (16, 11) => 4,
        (40, 33) => 5,
        (24, 11) => 6,
        (20, 11) => 7,
        (32, 11) => 8,
        (80, 33) => 9,
        (18, 11) => 10,
        (15, 11) => 11,
        (64, 33) => 12,
        (160, 99) => 13,
        (4, 3) => 14,
        (3, 2) => 15,
        (2, 1) => 16,
        _ => 255,
    };
    if idc == 255 {
        Some((255, rw, rh))
    } else {
        Some((idc, 0, 0))
    }
}

/// Refuses CICP matrix coefficients that require 4:4:4 chroma (0 = Identity/GBR, 16 = YCgCo-Re,
/// 17 = YCgCo-Ro; ITU-T H.264 E.2.1, H.265 E.3.1, AV1 6.4.2).
pub(crate) fn validate_matrix_for_chroma(
    matrix: u8,
    chroma: ChromaFormat,
) -> Result<(), HeaderError> {
    if chroma != ChromaFormat::Yuv444 && matches!(matrix, 0 | 16 | 17) {
        return Err(HeaderError::InvalidValue {
            field: "matrix_coefficients",
            reason: "matrix 0, 16, or 17 requires 4:4:4 chroma",
        });
    }
    Ok(())
}
