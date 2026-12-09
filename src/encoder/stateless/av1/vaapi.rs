// Copyright 2024 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! VA-API stateless AV1 encoder backend.
//!
//! ## Packed headers
//!
//! Where the driver takes packed sequence and frame headers (`VAConfigAttribEncPackedHeaders`
//! holds `SEQUENCE` and `PICTURE`: iHD, radeonsi), every key frame packs its sequence header and
//! every frame its frame header, as FFmpeg's `vaapi_encode_av1.c` does, and the coded buffer
//! holds the temporal unit from the sequence header on: iHD writes the packed headers ahead of
//! the tile group, radeonsi writes its own frame header from the one it parsed. The backend
//! writes the temporal delimiter ahead of it.
//!
//! Under a rate controller (CBR, VBR) the driver picks each frame's quantizer, and with it the
//! deblocking and CDEF parameters, so the frame header must state them after the encode: the
//! picture parameters say where the packed frame header holds `base_q_idx`,
//! `loop_filter_params()` and `cdef_params()` and the driver writes its values there
//! (`bit_offset_qindex` and the others, `va_enc_av1.h`; the header's `obu_size` takes the fixed
//! length `VAConfigAttribEncAV1Ext2` asks for, so the rewrite moves nothing ahead of it). Under
//! constant quality the driver filters with the picture parameters' values, the ones the frame
//! header states.
//!
//! A driver that takes no packed headers codes the tile group alone, behind the predictor's
//! temporal delimiter, sequence and frame headers. Its frame header can only state what the
//! driver codes under constant quality, so such a driver encodes constant quality only.

use std::convert::Infallible;
use std::num::TryFromIntError;
use std::rc::Rc;

use libva::AV1EncLoopFilterFlags;
use libva::AV1EncLoopRestorationFlags;
use libva::AV1EncModeControlFlags;
use libva::AV1EncPictureFlags;
use libva::AV1EncQMatrixFlags;
use libva::AV1EncSeqFields;
use libva::AV1EncTileGroupObuHdrInfo;
use libva::Display;
use libva::EncCodedBuffer;
use libva::EncPackedHeaderType;
use libva::EncPictureParameterBufferAV1;
use libva::EncSegParamAV1;
use libva::EncSegParamFlagsAV1;
use libva::EncSequenceParameterBufferAV1;
use libva::EncTileGroupBufferAV1;
use libva::Picture;
use libva::RefFrameCtrlAV1;
use libva::Surface;
use libva::SurfaceMemoryDescriptor;
use libva::VAEntrypoint::VAEntrypointEncSlice;
use libva::VAEntrypoint::VAEntrypointEncSliceLP;
use libva::VAProfile;
use libva::VAProfile::VAProfileAV1Profile0;
use libva::VAProfile::VAProfileAV1Profile1;
use libva::VaError;
use libva::VA_INVALID_ID;

use crate::backend::vaapi::encoder::rate_control_to_va_rc;
use crate::backend::vaapi::encoder::tunings_to_libva_rc;
use crate::backend::vaapi::encoder::CodedOutputPromise;
use crate::backend::vaapi::encoder::Reconstructed;
use crate::backend::vaapi::encoder::VaapiBackend;
use crate::codec::av1::parser::FrameHeaderObu;
use crate::codec::av1::parser::FrameType;
use crate::codec::av1::parser::ObuHeader;
use crate::codec::av1::parser::ObuType;
use crate::codec::av1::parser::Profile;
use crate::codec::av1::parser::ReferenceFrameType;
use crate::codec::av1::parser::SequenceHeaderObu;
use crate::codec::av1::parser::TemporalDelimiterObu;
use crate::codec::av1::parser::CDEF_MAX;
use crate::codec::av1::parser::MAX_SEGMENTS;
use crate::codec::av1::parser::MAX_TILE_COLS;
use crate::codec::av1::parser::MAX_TILE_ROWS;
use crate::codec::av1::parser::REFS_PER_FRAME;
use crate::codec::av1::parser::SEG_LVL_MAX;
use crate::codec::av1::synthesizer::FrameHeaderLayout;
use crate::codec::av1::synthesizer::Synthesizer;
use crate::codec::av1::synthesizer::SynthesizerError;
use crate::encoder::av1::EncoderConfig;
use crate::encoder::av1::AV1;
use crate::encoder::stateless::av1::predictor::MAX_BASE_QINDEX;
use crate::encoder::stateless::av1::predictor::MIN_BASE_QINDEX;
use crate::encoder::stateless::av1::BackendRequest;
use crate::encoder::stateless::av1::StatelessAV1EncoderBackend;
use crate::encoder::stateless::ReadyPromise;
use crate::encoder::stateless::StatelessBackendError;
use crate::encoder::stateless::StatelessBackendResult;
use crate::encoder::stateless::StatelessEncoder;
use crate::encoder::stateless::StatelessEncoderBackendImport;
use crate::encoder::stateless::StatelessVideoEncoderBackend;
use crate::encoder::EncodeResult;
use crate::encoder::RateControl;
use crate::video_frame::VideoFrame;
use crate::BlockingMode;
use crate::Fourcc;
use crate::Resolution;

type Request<H> = BackendRequest<H, Reconstructed>;

#[derive(thiserror::Error, Debug)]
pub enum BackendError {
    #[error(transparent)]
    ConversionError(#[from] TryFromIntError),

    #[error("vaBeginPicture failed: {0}")]
    BeginPictureError(VaError),
    #[error("vaRenderPicture failed: {0}")]
    RenderPictureError(VaError),
    #[error("vaRenderPicture failed: {0}")]
    EndPictureError(VaError),
}

impl From<BackendError> for StatelessBackendError {
    fn from(value: BackendError) -> Self {
        StatelessBackendError::Other(anyhow::anyhow!(value))
    }
}

type Result<T> = std::result::Result<T, BackendError>;

/// The packed headers the backend gives a driver whose `VAConfigAttribEncPackedHeaders` is
/// `attrib_value`: the sequence and the frame header where it takes both, else none (the
/// module doc). Pure, unit tested without a driver.
pub(crate) fn decide_packed_headers(attrib_value: u32) -> u32 {
    const NEED: u32 = libva::VA_ENC_PACKED_HEADER_SEQUENCE | libva::VA_ENC_PACKED_HEADER_PICTURE;
    if attrib_value != libva::VA_ATTRIB_NOT_SUPPORTED && attrib_value & NEED == NEED {
        NEED
    } else {
        libva::VA_ENC_PACKED_HEADER_NONE
    }
}

/// How many bytes a packed frame header's `obu_size` takes for a driver whose
/// `VAConfigAttribEncAV1Ext2` is `attrib_value`: its `obu_size_bytes_minus1` (bits 2 and 3) plus
/// one, or the 4 bytes `va_enc_av1.h` describes the packed frame header with
/// (`size_in_bits_frame_hdr_obu`) where the driver does not say. Pure, unit tested without a
/// driver.
pub(crate) fn obu_size_bytes(attrib_value: u32) -> usize {
    if attrib_value == libva::VA_ATTRIB_NOT_SUPPORTED {
        4
    } else {
        ((attrib_value >> 2) & 0x3) as usize + 1
    }
}

/// VA-API's CDEF strengths (`cdef_y_strengths`, `cdef_uv_strengths`): each entry's primary
/// strength above its secondary strength's 2-bit code, `(pri << 2) | sec`, as the decode side
/// packs them. This crate stores a secondary strength as AV1 reads it, the code 3 as 4 (5.9.19),
/// so a stored 4 packs as 3.
pub(crate) fn va_cdef_strengths(
    pri: &[u32; CDEF_MAX],
    sec: &[u32; CDEF_MAX],
) -> Result<[u8; CDEF_MAX]> {
    let mut strengths = [0u8; CDEF_MAX];
    for (i, strength) in strengths.iter_mut().enumerate() {
        let sec = if sec[i] == 4 { 3 } else { sec[i] };
        *strength = u8::try_from(((pri[i] & 0xf) << 2) | (sec & 0x3))?;
    }
    Ok(strengths)
}

/// Query the driver's packed-header support for `profile`/`entrypoint` and apply
/// [`decide_packed_headers`]; a failed query counts as none.
fn query_packed_headers(
    display: &Display,
    profile: VAProfile::Type,
    entrypoint: libva::VAEntrypoint::Type,
) -> u32 {
    let mut attrs = [libva::VAConfigAttrib {
        type_: libva::VAConfigAttribType::VAConfigAttribEncPackedHeaders,
        value: 0,
    }];
    match display.get_config_attributes(profile, entrypoint, &mut attrs) {
        Ok(()) => decide_packed_headers(attrs[0].value),
        Err(_) => libva::VA_ENC_PACKED_HEADER_NONE,
    }
}

/// Query the driver's `VAConfigAttribEncAV1Ext2` for `profile`/`entrypoint` and apply
/// [`obu_size_bytes`]; a failed query counts as one the driver does not answer.
fn query_obu_size_bytes(
    display: &Display,
    profile: VAProfile::Type,
    entrypoint: libva::VAEntrypoint::Type,
) -> usize {
    let mut attrs = [libva::VAConfigAttrib {
        type_: libva::VAConfigAttribType::VAConfigAttribEncAV1Ext2,
        value: 0,
    }];
    match display.get_config_attributes(profile, entrypoint, &mut attrs) {
        Ok(()) => obu_size_bytes(attrs[0].value),
        Err(_) => obu_size_bytes(libva::VA_ATTRIB_NOT_SUPPORTED),
    }
}

/// Where the packed headers of a frame put what a rate controller rewrites: the frame header's
/// [`FrameHeaderLayout`] and the bytes of the sequence header packed ahead of it (none on an
/// inter frame). FFmpeg counts `byte_offset_frame_hdr_obu_size` from the first packed header,
/// the sequence header where the frame packs one.
struct PackedLayout {
    frame_header: FrameHeaderLayout,
    sequence_header_bytes: u32,
}

impl<M, Handle> StatelessVideoEncoderBackend<AV1> for VaapiBackend<M, Handle>
where
    M: SurfaceMemoryDescriptor,
    Handle: std::borrow::Borrow<Surface<M>>,
{
    type Picture = Handle;
    type Reconstructed = Reconstructed;
    type CodedPromise = CodedOutputPromise<M, Handle>;
    type ReconPromise = ReadyPromise<Self::Reconstructed>;
}

impl<M, H> VaapiBackend<M, H>
where
    M: SurfaceMemoryDescriptor,
    H: std::borrow::Borrow<Surface<M>> + 'static,
{
    fn build_seq_param(request: &Request<H>) -> Result<EncSequenceParameterBufferAV1> {
        assert!(
            request.sequence.operating_points_cnt_minus_1 == 0,
            "Only a single operating point is supported for now"
        );
        const OPERATING_POINT: usize = 0;

        let seq_profile = request.sequence.seq_profile as u8;
        let seq_level_idx = request.sequence.operating_points[OPERATING_POINT].seq_level_idx;
        let seq_tier = request.sequence.operating_points[OPERATING_POINT].seq_tier;
        let hierarchical_flag = 0;

        // CBR bitrate target for the sequence header (0 ⇒ the driver ignores
        // it, e.g. under CQP). This matches the VP9/H.264 encoders.
        let bits_per_second = request.tunings.rate_control.bitrate_target().unwrap_or(0) as u32;

        // AV1 5.5.2
        let bit_depth_minus8 = if request.sequence.seq_profile == Profile::Profile2
            && request.sequence.color_config.high_bitdepth
        {
            if request.sequence.color_config.twelve_bit {
                12
            } else {
                10
            }
        } else if request.sequence.color_config.high_bitdepth {
            10
        } else {
            8
        };

        let order_hint_bits_minus_1 = u8::try_from(request.sequence.order_hint_bits_minus_1)?;

        Ok(EncSequenceParameterBufferAV1::new(
            seq_profile,
            seq_level_idx,
            seq_tier,
            hierarchical_flag,
            request.intra_period,
            request.ip_period,
            bits_per_second,
            &AV1EncSeqFields::new(
                request.sequence.still_picture,
                request.sequence.use_128x128_superblock,
                request.sequence.enable_filter_intra,
                request.sequence.enable_intra_edge_filter,
                request.sequence.enable_interintra_compound,
                request.sequence.enable_masked_compound,
                request.sequence.enable_warped_motion,
                request.sequence.enable_dual_filter,
                request.sequence.enable_order_hint,
                request.sequence.enable_jnt_comp,
                request.sequence.enable_ref_frame_mvs,
                request.sequence.enable_superres,
                request.sequence.enable_cdef,
                request.sequence.enable_restoration,
                bit_depth_minus8,
                request.sequence.color_config.subsampling_x,
                request.sequence.color_config.subsampling_y,
                request.sequence.color_config.mono_chrome,
            ),
            order_hint_bits_minus_1,
        ))
    }

    fn build_ref_ctrl(
        refs: &[Option<Rc<Reconstructed>>; REFS_PER_FRAME],
        ctrl: &[ReferenceFrameType; REFS_PER_FRAME],
    ) -> RefFrameCtrlAV1 {
        let ctrl = ctrl.map(|type_| {
            if type_ == ReferenceFrameType::Intra {
                return 0;
            }

            let idx = type_ as u32 - ReferenceFrameType::Last as u32;
            if refs[idx as usize].is_none() {
                return 0;
            }

            type_ as u32
        });

        RefFrameCtrlAV1::new(ctrl[0], ctrl[1], ctrl[2], ctrl[3], ctrl[4], ctrl[5], ctrl[6])
    }

    /// The picture parameters of `request`, with `rate_control` the packed headers' layout
    /// where a rate controller rewrites them (the module doc), `None` under constant quality or
    /// without packed headers.
    fn build_pic_param(
        request: &Request<H>,
        recon: &Reconstructed,
        coded: &EncCodedBuffer,
        rate_control: Option<&PackedLayout>,
    ) -> Result<EncPictureParameterBufferAV1> {
        let coded_buf = coded.id();
        let reconstructed_frame = recon.surface_id();

        let mut reference_frames = [VA_INVALID_ID; 8];

        for (i, frame) in reference_frames.iter_mut().enumerate().take(REFS_PER_FRAME) {
            let Some(ref_frame) = &request.references[i] else {
                continue;
            };

            *frame = ref_frame.surface_id();
        }

        let mut ref_frame_idx = [0; 7];
        for (i, idx) in ref_frame_idx.iter_mut().enumerate() {
            *idx = request.frame.ref_frame_idx[i];
        }

        let frame_width_minus_1 = u16::try_from(request.frame.frame_width - 1)?;
        let frame_height_minus_1 = u16::try_from(request.frame.frame_height - 1)?;

        // Single temporal layer is used.
        const HIERARCHICAL_LEVEL_PLUS1: u8 = 0;

        let primary_ref_frame = u8::try_from(request.frame.primary_ref_frame)?;
        let order_hint = u8::try_from(request.frame.order_hint)?;
        let refresh_frame_flags = u8::try_from(request.frame.refresh_frame_flags)?;

        let ref_frame_ctrl_l0 =
            Self::build_ref_ctrl(&request.references, &request.ref_frame_ctrl_l0);
        let ref_frame_ctrl_l1 =
            Self::build_ref_ctrl(&request.references, &request.ref_frame_ctrl_l1);

        let frame_type = request.frame.frame_type as u32;

        // Export Frame Obu rather then TileGroup Obu
        const ENABLE_FRAME_OBU: bool = false;

        // We don't use long term reference frames for now.
        const LONG_TERM_REFERENCE: bool = false;

        // Current we always expect the reconstructed frame.
        const DISABLE_FRAME_RECON: bool = false;

        // Palette mode is not used. This also implies force_integer_mv and
        // allow_screen_content_tools should be false.
        const PALETTE_MODE_ENABLE: bool = false;
        const FORCE_INTEGER_MV: bool = false;
        const ALLOW_SCREEN_CONTENT_TOOLS: bool = false;

        // Use 16x16 block size for now.
        // TODO: Use maximum available
        const SEG_ID_BLOCK_SIZE: u8 = 0;

        // Use single tile group;
        const NUM_TILE_GROUPS_MINUS1: u8 = 0;

        let filter_level = [
            request.frame.loop_filter_params.loop_filter_level[0],
            request.frame.loop_filter_params.loop_filter_level[1],
        ];

        let filter_level_u = request.frame.loop_filter_params.loop_filter_level[2];
        let filter_level_v = request.frame.loop_filter_params.loop_filter_level[3];

        let superres_scale_denominator = u8::try_from(request.frame.superres_denom)?;

        let interpolation_filter = request.frame.interpolation_filter as u8;

        let mut loop_filter_ref_deltas = [0; 8];
        for (i, delta) in loop_filter_ref_deltas.iter_mut().enumerate() {
            *delta = request.frame.loop_filter_params.loop_filter_ref_deltas[i];
        }

        let base_qindex = u8::try_from(request.frame.quantization_params.base_q_idx)?;
        let y_dc_delta_q = i8::try_from(request.frame.quantization_params.delta_q_y_dc)?;
        let u_dc_delta_q = i8::try_from(request.frame.quantization_params.delta_q_u_dc)?;
        let u_ac_delta_q = i8::try_from(request.frame.quantization_params.delta_q_u_ac)?;
        let v_dc_delta_q = i8::try_from(request.frame.quantization_params.delta_q_v_dc)?;
        let v_ac_delta_q = i8::try_from(request.frame.quantization_params.delta_q_v_ac)?;

        // Clamp tunings's quaility range to correct range
        let min_base_qindex = request.tunings.min_quality.max(MIN_BASE_QINDEX);
        let min_base_qindex = u8::try_from(min_base_qindex)?;
        let max_base_qindex = request.tunings.max_quality.min(MAX_BASE_QINDEX);
        let max_base_qindex = u8::try_from(max_base_qindex)?;

        let qm_y = u16::try_from(request.frame.quantization_params.qm_y)?;
        let qm_u = u16::try_from(request.frame.quantization_params.qm_u)?;
        let qm_v = u16::try_from(request.frame.quantization_params.qm_v)?;

        let tx_mode = request.frame.tx_mode as u32;

        // Make driver make decision use single reference or compound reference.
        const REFERENCE_MODE: u32 = 0 /* REFERENCE_MODE_SELECT */;

        let segmentation_temporal_update =
            request.frame.segmentation_params.segmentation_temporal_update;

        const SEGMENT_NUMBER: u8 = 0;
        assert!(
            !request.frame.segmentation_params.segmentation_enabled,
            "Unsupported segmentation_enabled=1"
        );

        // Segementation feature mask
        let mut feature_mask = [0u8; MAX_SEGMENTS];
        for (seg, mask) in feature_mask.iter_mut().enumerate() {
            for lvl in 0..u8::try_from(SEG_LVL_MAX)? {
                if request.frame.segmentation_params.feature_enabled[seg][lvl as usize] {
                    *mask |= 1u8 << lvl;
                }
            }
        }

        assert!(
            request.frame.tile_info.tile_cols == 1
                && request.frame.tile_info.tile_cols_log2 == 0
                && request.frame.tile_info.tile_rows == 1
                && request.frame.tile_info.tile_rows_log2 == 0,
            "Single tile is only supported for now"
        );
        let tile_cols = u8::try_from(request.frame.tile_info.tile_cols)?;
        let tile_rows = u8::try_from(request.frame.tile_info.tile_rows)?;

        let mut width_in_sbs_minus_1 = [0u16; MAX_TILE_COLS - 1];
        for (i, width) in width_in_sbs_minus_1.iter_mut().enumerate() {
            *width = u16::try_from(request.frame.tile_info.width_in_sbs_minus_1[i])?;
        }

        let mut height_in_sbs_minus_1 = [0u16; MAX_TILE_ROWS - 1];
        for (i, height) in height_in_sbs_minus_1.iter_mut().enumerate() {
            *height = u16::try_from(request.frame.tile_info.height_in_sbs_minus_1[i])?;
        }

        let context_update_tile_id = u16::try_from(request.frame.tile_info.context_update_tile_id)?;

        let cdef_damping_minus_3 = u8::try_from(request.frame.cdef_params.cdef_damping - 3)?;

        let cdef = &request.frame.cdef_params;
        let cdef_bits = u8::try_from(cdef.cdef_bits)?;
        let cdef_y_strengths =
            va_cdef_strengths(&cdef.cdef_y_pri_strength, &cdef.cdef_y_sec_strength)?;
        let cdef_uv_strengths =
            va_cdef_strengths(&cdef.cdef_uv_pri_strength, &cdef.cdef_uv_sec_strength)?;

        let yframe_restoration_type =
            request.frame.loop_restoration_params.frame_restoration_type[0] as u16;
        let cbframe_restoration_type =
            request.frame.loop_restoration_params.frame_restoration_type[1] as u16;
        let crframe_restoration_type =
            request.frame.loop_restoration_params.frame_restoration_type[2] as u16;

        let lr_unit_shift = u16::from(request.frame.loop_restoration_params.lr_unit_shift);
        let lr_uv_shift = request.frame.loop_restoration_params.lr_uv_shift != 0;

        // Warped motion params
        let wm = [Default::default(); REFS_PER_FRAME];

        // Where the driver's rate control writes the frame's quantizer and filters into the
        // packed frame header, and the header's size it updates; 0 under constant quality, where
        // `va_enc_av1.h` has the driver ignore them. Segmentation is off, so it writes none.
        const BIT_OFFSET_SEGMENTATION: u32 = 0;
        let (
            bit_offset_qindex,
            bit_offset_loopfilter_params,
            bit_offset_cdef_params,
            size_in_bits_cdef_params,
            byte_offset_frame_hdr_obu_size,
            size_in_bits_frame_hdr_obu,
        ) = match rate_control {
            Some(packed) => {
                let fh = &packed.frame_header;
                (
                    fh.base_q_idx,
                    fh.loop_filter_params,
                    fh.cdef_params,
                    fh.cdef_params_size,
                    packed.sequence_header_bytes + fh.obu_size_byte,
                    fh.size_in_bits,
                )
            }
            None => (0, 0, 0, 0, 0, 0),
        };

        let temporal_id = u8::try_from(request.frame.obu_header.temporal_id)?;
        let spatial_id = u8::try_from(request.frame.obu_header.spatial_id)?;

        const NUMBER_SKIP_FRAMES: u8 = 0;
        const SKIP_FRAMES_REDUCED_SIZE: i32 = 0;

        Ok(EncPictureParameterBufferAV1::new(
            frame_width_minus_1,
            frame_height_minus_1,
            reconstructed_frame,
            coded_buf,
            reference_frames,
            ref_frame_idx,
            HIERARCHICAL_LEVEL_PLUS1,
            primary_ref_frame,
            order_hint,
            refresh_frame_flags,
            &ref_frame_ctrl_l0,
            &ref_frame_ctrl_l1,
            &AV1EncPictureFlags::new(
                frame_type,
                request.frame.error_resilient_mode,
                request.frame.disable_cdf_update,
                request.frame.use_superres,
                request.frame.allow_high_precision_mv,
                request.frame.use_ref_frame_mvs,
                request.frame.disable_frame_end_update_cdf,
                request.frame.reduced_tx_set,
                ENABLE_FRAME_OBU,
                LONG_TERM_REFERENCE,
                DISABLE_FRAME_RECON,
                request.frame.allow_intrabc,
                PALETTE_MODE_ENABLE,
                ALLOW_SCREEN_CONTENT_TOOLS,
                FORCE_INTEGER_MV,
            ),
            SEG_ID_BLOCK_SIZE,
            NUM_TILE_GROUPS_MINUS1,
            temporal_id,
            filter_level,
            filter_level_u,
            filter_level_v,
            &AV1EncLoopFilterFlags::new(
                request.frame.loop_filter_params.loop_filter_sharpness,
                request.frame.loop_filter_params.loop_filter_delta_enabled,
                request.frame.loop_filter_params.loop_filter_delta_update,
            ),
            superres_scale_denominator,
            interpolation_filter,
            loop_filter_ref_deltas,
            request.frame.loop_filter_params.loop_filter_mode_deltas,
            base_qindex,
            y_dc_delta_q,
            u_dc_delta_q,
            u_ac_delta_q,
            v_dc_delta_q,
            v_ac_delta_q,
            min_base_qindex,
            max_base_qindex,
            &AV1EncQMatrixFlags::new(
                request.frame.quantization_params.using_qmatrix,
                qm_y,
                qm_u,
                qm_v,
            ),
            &AV1EncModeControlFlags::new(
                request.frame.quantization_params.delta_q_present,
                request.frame.quantization_params.delta_q_res,
                request.frame.loop_filter_params.delta_lf_present,
                request.frame.loop_filter_params.delta_lf_res as u32,
                request.frame.loop_filter_params.delta_lf_multi,
                tx_mode,
                REFERENCE_MODE,
                request.frame.skip_mode_present,
            ),
            &EncSegParamAV1::new(
                &EncSegParamFlagsAV1::new(
                    request.frame.segmentation_params.segmentation_enabled,
                    request.frame.segmentation_params.segmentation_update_map,
                    segmentation_temporal_update,
                ),
                SEGMENT_NUMBER,
                request.frame.segmentation_params.feature_data,
                feature_mask,
            ),
            tile_cols,
            tile_rows,
            width_in_sbs_minus_1,
            height_in_sbs_minus_1,
            context_update_tile_id,
            cdef_damping_minus_3,
            cdef_bits,
            cdef_y_strengths,
            cdef_uv_strengths,
            &AV1EncLoopRestorationFlags::new(
                yframe_restoration_type,
                cbframe_restoration_type,
                crframe_restoration_type,
                lr_unit_shift,
                lr_uv_shift,
            ),
            wm,
            bit_offset_qindex,
            BIT_OFFSET_SEGMENTATION,
            bit_offset_loopfilter_params,
            bit_offset_cdef_params,
            size_in_bits_cdef_params,
            byte_offset_frame_hdr_obu_size,
            size_in_bits_frame_hdr_obu,
            &AV1EncTileGroupObuHdrInfo::new(
                request.frame.obu_header.extension_flag,
                request.frame.obu_header.has_size_field,
                temporal_id,
                spatial_id,
            ),
            NUMBER_SKIP_FRAMES,
            SKIP_FRAMES_REDUCED_SIZE,
        ))
    }

    fn build_tile_group_param() -> EncTileGroupBufferAV1 {
        // Single tile is only supported for now.
        EncTileGroupBufferAV1::new(0, 0)
    }
}

impl<M, H> StatelessAV1EncoderBackend for VaapiBackend<M, H>
where
    M: SurfaceMemoryDescriptor,
    H: std::borrow::Borrow<Surface<M>> + 'static,
{
    fn encode_tile_group(
        &mut self,
        mut request: BackendRequest<Self::Picture, Self::Reconstructed>,
    ) -> StatelessBackendResult<(Self::ReconPromise, Self::CodedPromise)> {
        let coded_buf = self.new_coded_buffer(&request.tunings.rate_control)?;
        let recon = self.new_scratch_picture()?;

        // With packed headers the driver writes the temporal unit from the sequence header on
        // (the module doc): the key frame's sequence header and the frame header are packed, the
        // backend writes the temporal delimiter ahead. Without them the predictor's temporal
        // delimiter, sequence and frame headers go ahead of the driver's tile group.
        let packed = self.packed_headers() != libva::VA_ENC_PACKED_HEADER_NONE;
        let mut sequence_header = Vec::new();
        let mut frame_header = Vec::new();
        let mut coded_output = std::mem::take(&mut request.coded_output);
        let mut layout = None;
        if packed {
            let keyframe = request.frame.frame_type == FrameType::KeyFrame;
            if keyframe {
                Synthesizer::<'_, SequenceHeaderObu, _>::synthesize(
                    &request.sequence,
                    &mut sequence_header,
                )
                .map_err(synthesis_error)?;
            }
            let frame_header_layout = Synthesizer::<'_, FrameHeaderObu, _>::synthesize_with_layout(
                &request.frame,
                &request.sequence,
                self.obu_size_bytes(),
                &mut frame_header,
            )
            .map_err(synthesis_error)?;
            layout = Some(PackedLayout {
                frame_header: frame_header_layout,
                sequence_header_bytes: u32::try_from(sequence_header.len())
                    .map_err(BackendError::from)?,
            });

            coded_output.clear();
            Synthesizer::<'_, TemporalDelimiterObu, _>::synthesize(
                &TemporalDelimiterObu { obu_header: temporal_delimiter_header() },
                &mut coded_output,
            )
            .map_err(synthesis_error)?;
        }
        let rate_control = match request.tunings.rate_control {
            RateControl::ConstantQuality(_) => None,
            _ => layout.as_ref(),
        };

        let seq_param = Self::build_seq_param(&request)?;
        let seq_param =
            libva::BufferType::EncSequenceParameter(libva::EncSequenceParameter::AV1(seq_param));

        let pic_param = Self::build_pic_param(&request, &recon, &coded_buf, rate_control)?;
        let pic_param =
            libva::BufferType::EncPictureParameter(libva::EncPictureParameter::AV1(pic_param));

        let tg_param = Self::build_tile_group_param();
        let tg_param =
            libva::BufferType::EncSliceParameter(libva::EncSliceParameter::AV1(tg_param));

        // Rate-control and framerate miscellaneous parameters. Required for CBR (they
        // carry the bitrate target + QP clamps and let the driver's rate
        // controller size per-frame budgets); benign under CQP (bits_per_second
        // is 0 and the driver drives QP from the picture param's base_q_idx) —
        // exactly how the VP9/H.264 encoders submit them unconditionally.
        let rc_param =
            tunings_to_libva_rc::<{ MIN_BASE_QINDEX }, { MAX_BASE_QINDEX }>(&request.tunings)?;
        let rc_param =
            libva::BufferType::EncMiscParameter(libva::EncMiscParameter::RateControl(rc_param));
        let framerate_param =
            libva::BufferType::EncMiscParameter(libva::EncMiscParameter::FrameRate(
                libva::EncMiscParameterFrameRate::new(request.tunings.framerate, 0),
            ));

        let mut references = Vec::new();

        for ref_frame in &request.references {
            let Some(ref_frame) = ref_frame else {
                continue;
            };

            references.push(ref_frame.clone() as Rc<dyn std::any::Any>);
        }

        let mut picture =
            Picture::new(request.input_meta.timestamp, Rc::clone(self.context()), request.input);

        // FFmpeg's order (`vaapi_encode.c`): the sequence and picture parameters, the rate
        // control, the packed sequence and frame headers, then the tile group's parameters. A
        // driver that parses the packed frame header (radeonsi) reads it over the picture
        // parameters.
        picture.add_buffer(self.context().create_buffer(seq_param)?);
        picture.add_buffer(self.context().create_buffer(pic_param)?);
        picture.add_buffer(self.context().create_buffer(rc_param)?);
        picture.add_buffer(self.context().create_buffer(framerate_param)?);
        if packed {
            if !sequence_header.is_empty() {
                self.add_packed_header(&mut picture, EncPackedHeaderType::Sequence, |w| {
                    w.extend_from_slice(&sequence_header);
                    Ok::<u8, Infallible>(0)
                })?;
            }
            self.add_packed_header(&mut picture, EncPackedHeaderType::Picture, |w| {
                w.extend_from_slice(&frame_header);
                Ok::<u8, Infallible>(0)
            })?;
        }
        picture.add_buffer(self.context().create_buffer(tg_param)?);

        // Start processing the picture encoding
        let picture = picture.begin().map_err(BackendError::BeginPictureError)?;
        let picture = picture.render().map_err(BackendError::RenderPictureError)?;
        let picture = picture.end().map_err(BackendError::EndPictureError)?;

        // libva will handle the synchronization of reconstructed surface with implicit fences.
        // Therefore return the reconstructed frame immediately.
        let reference_promise = ReadyPromise::from(recon);

        let bitstream_promise =
            CodedOutputPromise::new(picture, references, coded_buf, coded_output);

        Ok((reference_promise, bitstream_promise))
    }
}

/// A packed AV1 header the synthesizer could not write: a `packed AV1 header`
/// context over the synthesizer's error, kept typed as its source.
fn synthesis_error(e: SynthesizerError) -> StatelessBackendError {
    StatelessBackendError::Other(anyhow::Error::new(e).context("packed AV1 header"))
}

/// The OBU header of a temporal delimiter, as the predictor writes it.
fn temporal_delimiter_header() -> ObuHeader {
    ObuHeader {
        obu_type: ObuType::TemporalDelimiter,
        extension_flag: false,
        has_size_field: true,
        temporal_id: 0,
        spatial_id: 0,
    }
}

impl<V: VideoFrame>
    StatelessEncoder<AV1, V, VaapiBackend<V::MemDescriptor, Surface<V::MemDescriptor>>>
{
    /// An encoder of `V` frames, each imported as a surface of `display` for its encode
    /// ([`VideoFrame::to_native_handle`]): [`Self::new_vaapi_generic`] over `V`.
    pub fn new_vaapi(
        display: Rc<libva::Display>,
        config: EncoderConfig,
        fourcc: Fourcc,
        coded_size: Resolution,
        low_power: bool,
        blocking_mode: BlockingMode,
    ) -> EncodeResult<Self> {
        Self::new_vaapi_generic(display, config, fourcc, coded_size, low_power, blocking_mode)
    }
}

impl<Handle, M, H> StatelessEncoder<AV1, Handle, VaapiBackend<M, H>>
where
    M: SurfaceMemoryDescriptor,
    H: std::borrow::Borrow<Surface<M>> + 'static,
    VaapiBackend<M, H>: StatelessEncoderBackendImport<Handle, H>,
{
    /// An encoder over VA-API on `display` whose inputs are `Handle`s its backend imports
    /// ([`StatelessEncoderBackendImport`]). With `Handle` the backend's own picture type `H`, a
    /// surface of `display` that borrows as one (`Rc<Surface<M>>`, a pooled surface), the
    /// import passes the handle through as it is: a caller that writes its frames into
    /// surfaces of the encoder's display encodes from them with no export and re-import, as
    /// FFmpeg's `vaapi_encode` and GStreamer's `va` encoders encode from their pools'
    /// surfaces.
    pub fn new_vaapi_generic(
        display: Rc<libva::Display>,
        config: EncoderConfig,
        fourcc: Fourcc,
        coded_size: Resolution,
        low_power: bool,
        blocking_mode: BlockingMode,
    ) -> EncodeResult<Self> {
        let va_profile = match config.profile {
            Profile::Profile0 => VAProfileAV1Profile0,
            Profile::Profile1 => VAProfileAV1Profile1,
            _ => return Err(StatelessBackendError::UnsupportedProfile.into()),
        };

        // Map the rate-control mode to libva RC. CQP, CBR, and VBR are wired
        // through the shared `rate_control_to_va_rc` map;
        // the drivers support them, only this ctor once gated them out by
        // returning `Unsupported` and hardcoding `VA_RC_CQP`. The per-frame RC +
        // framerate misc params are submitted in `encode_tile_group`.
        let bitrate_control = rate_control_to_va_rc(&config.initial_tunings.rate_control)?;

        let entrypoint = if low_power { VAEntrypointEncSliceLP } else { VAEntrypointEncSlice };
        let packed_headers = query_packed_headers(&display, va_profile, entrypoint);
        // A rate controller's quantizer and filters reach the frame header only through a
        // packed one the driver rewrites (the module doc).
        if packed_headers == libva::VA_ENC_PACKED_HEADER_NONE && bitrate_control != libva::VA_RC_CQP
        {
            return Err(StatelessBackendError::Other(anyhow::anyhow!(
                "the driver takes no packed AV1 sequence and frame headers, so the frame header \
                 cannot state the quantizer and filters its rate controller picks: it encodes \
                 AV1 at constant quality only"
            ))
            .into());
        }
        let obu_size_bytes = query_obu_size_bytes(&display, va_profile, entrypoint);

        let mut backend = VaapiBackend::new_with_packed_headers(
            display,
            va_profile,
            fourcc,
            coded_size,
            bitrate_control,
            low_power,
            packed_headers,
        )?;
        backend.set_obu_size_bytes(obu_size_bytes);

        Self::new_av1(backend, config, blocking_mode)
    }
}

#[cfg(test)]
#[path = "vaapi_packing_tests.rs"]
mod packing_tests;

#[cfg(test)]
mod tests {
    use libva::Display;
    use libva::UsageHint;
    use libva::VAEntrypoint::VAEntrypointEncSliceLP;
    use libva::VAProfile::VAProfileAV1Profile0;
    use libva::VA_RT_FORMAT_YUV420;
    use libva::VA_RT_FORMAT_YUV420_10;

    use super::*;
    use crate::backend::vaapi::encoder::tests::upload_test_frame_nv12;
    use crate::backend::vaapi::encoder::tests::TestFrameGenerator;
    use crate::backend::vaapi::surface_pool::PooledVaSurface;
    use crate::backend::vaapi::surface_pool::VaSurfacePool;
    use crate::bitstream_utils::IvfFileHeader;
    use crate::bitstream_utils::IvfFrameHeader;
    use crate::codec::av1::parser::BitDepth;
    use crate::codec::av1::parser::CdefParams;
    use crate::codec::av1::parser::ColorConfig;
    use crate::codec::av1::parser::FrameHeaderObu;
    use crate::codec::av1::parser::FrameType;
    use crate::codec::av1::parser::ObuHeader;
    use crate::codec::av1::parser::ObuType;
    use crate::codec::av1::parser::OperatingPoint;
    use crate::codec::av1::parser::QuantizationParams;
    use crate::codec::av1::parser::SequenceHeaderObu;
    use crate::codec::av1::parser::TemporalDelimiterObu;
    use crate::codec::av1::parser::TileInfo;
    use crate::codec::av1::parser::TxMode;
    use crate::codec::av1::parser::MAX_NUM_OPERATING_POINTS;
    use crate::codec::av1::parser::PRIMARY_REF_NONE;
    use crate::codec::av1::parser::SELECT_INTEGER_MV;
    use crate::codec::av1::parser::SUPERRES_NUM;
    use crate::codec::av1::synthesizer::Synthesizer;
    use crate::decoder::FramePool;
    use crate::encoder::simple_encode_loop;
    use crate::encoder::stateless::BackendPromise;
    use crate::encoder::stateless::StatelessEncoderBackendImport;
    use crate::encoder::FrameMetadata;
    use crate::encoder::RateControl;
    use crate::encoder::Tunings;
    use crate::FrameLayout;
    use crate::PlaneLayout;
    use crate::Resolution;

    #[test]
    // Ignore this test by default as it requires libva-compatible hardware.
    #[ignore]
    fn test_single_frame() {
        let _ = env_logger::try_init();

        type Descriptor = ();
        type Surface = libva::Surface<Descriptor>;
        const WIDTH: u32 = 512;
        const HEIGHT: u32 = 512;
        let fourcc = b"NV12".into();

        let frame_layout = FrameLayout {
            format: (fourcc, 0),
            size: Resolution { width: WIDTH, height: HEIGHT },
            planes: vec![
                PlaneLayout { buffer_index: 0, offset: 0, stride: WIDTH as usize },
                PlaneLayout {
                    buffer_index: 0,
                    offset: (WIDTH * HEIGHT) as usize,
                    stride: WIDTH as usize,
                },
            ],
        };

        let display = Display::open().unwrap();
        let entrypoints = display.query_config_entrypoints(VAProfileAV1Profile0).unwrap();
        let low_power = entrypoints.contains(&VAEntrypointEncSliceLP);

        let mut backend = VaapiBackend::<Descriptor, Surface>::new(
            Rc::clone(&display),
            VAProfileAV1Profile0,
            fourcc,
            Resolution { width: WIDTH, height: HEIGHT },
            libva::VA_RC_CQP,
            low_power,
        )
        .unwrap();

        let mut surfaces = display
            .create_surfaces(
                VA_RT_FORMAT_YUV420,
                Some(frame_layout.format.0 .0),
                WIDTH,
                HEIGHT,
                Some(UsageHint::USAGE_HINT_ENCODER),
                vec![()],
            )
            .unwrap();

        let surface = surfaces.pop().unwrap();

        upload_test_frame_nv12(&display, &surface, 0.0);

        let input_meta =
            FrameMetadata { layout: frame_layout, force_keyframe: false, timestamp: 0 };

        let input = backend.import_picture(&input_meta, surface).unwrap();

        let seq = SequenceHeaderObu {
            obu_header: ObuHeader {
                obu_type: ObuType::SequenceHeader,
                extension_flag: false,
                has_size_field: true,
                temporal_id: 0,
                spatial_id: 0,
            },

            seq_profile: Profile::Profile0,
            num_planes: 3,

            frame_width_bits_minus_1: 16 - 1,
            frame_height_bits_minus_1: 16 - 1,
            max_frame_width_minus_1: (WIDTH - 1) as u16,
            max_frame_height_minus_1: (HEIGHT - 1) as u16,

            enable_order_hint: true,
            order_hint_bits: 8,
            order_hint_bits_minus_1: 7,
            seq_force_integer_mv: SELECT_INTEGER_MV as u32,

            operating_points: {
                let mut ops: [OperatingPoint; MAX_NUM_OPERATING_POINTS] = Default::default();
                ops[0].seq_level_idx = 7;
                ops
            },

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

            quantization_params: QuantizationParams { base_q_idx: 128, ..Default::default() },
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

        let request = Request {
            sequence: seq.clone(),
            frame: frame.clone(),
            input,
            input_meta,
            references: [None, None, None, None, None, None, None],
            ref_frame_ctrl_l0: [ReferenceFrameType::Intra; REFS_PER_FRAME],
            ref_frame_ctrl_l1: [ReferenceFrameType::Intra; REFS_PER_FRAME],
            intra_period: 4,
            ip_period: 1,
            tunings: Default::default(),
            coded_output: Vec::new(),
        };

        let (_, output) = backend.encode_tile_group(request).unwrap();
        let output = output.sync().unwrap();

        let write_to_file = std::option_env!("CROS_CODECS_TEST_WRITE_TO_FILE") == Some("true");
        if write_to_file {
            use std::io::Write;

            let mut out = std::fs::File::create("test_single_frame.av1.ivf").unwrap();

            let td = TemporalDelimiterObu {
                obu_header: ObuHeader {
                    obu_type: ObuType::TemporalDelimiter,
                    extension_flag: false,
                    has_size_field: true,
                    temporal_id: 0,
                    spatial_id: 0,
                },
            };

            let file_header =
                IvfFileHeader::new(IvfFileHeader::CODEC_AV1, WIDTH as u16, HEIGHT as u16, 30, 10);

            file_header.writo_into(&mut out).unwrap();

            {
                let mut hdr_buf = Vec::new();

                Synthesizer::<'_, TemporalDelimiterObu, _>::synthesize(&td, &mut hdr_buf).unwrap();
                Synthesizer::<'_, SequenceHeaderObu, _>::synthesize(&seq, &mut hdr_buf).unwrap();
                Synthesizer::<'_, FrameHeaderObu, _>::synthesize(&frame, &seq, &mut hdr_buf)
                    .unwrap();

                let frame_header = IvfFrameHeader {
                    frame_size: hdr_buf.len() as u32 + output.len() as u32,
                    timestamp: 0,
                };

                frame_header.writo_into(&mut out).unwrap();
                out.write_all(&hdr_buf).unwrap();
                out.write_all(&output).unwrap();
            }

            out.flush().unwrap();
        }
    }

    #[test]
    // Ignore this test by default as it requires libva-compatible hardware.
    #[ignore]
    fn test_vaapi_encoder() {
        type VaapiAv1Encoder<'l> =
            StatelessEncoder<AV1, PooledVaSurface<()>, VaapiBackend<(), PooledVaSurface<()>>>;

        const WIDTH: usize = 512;
        const HEIGHT: usize = 512;
        const FRAME_COUNT: u64 = 100;

        let _ = env_logger::try_init();

        let display = libva::Display::open().unwrap();
        let entrypoints = display.query_config_entrypoints(VAProfileAV1Profile0).unwrap();
        let low_power = entrypoints.contains(&VAEntrypointEncSliceLP);

        let config = EncoderConfig {
            profile: Profile::Profile0,
            resolution: Resolution { width: WIDTH as u32, height: HEIGHT as u32 },
            initial_tunings: Tunings {
                rate_control: RateControl::ConstantQuality(128),
                framerate: 30,
                ..Default::default()
            },
            ..Default::default()
        };

        let frame_layout = FrameLayout {
            format: (b"NV12".into(), 0),
            size: Resolution { width: WIDTH as u32, height: HEIGHT as u32 },
            planes: vec![
                PlaneLayout { buffer_index: 0, offset: 0, stride: WIDTH },
                PlaneLayout { buffer_index: 0, offset: WIDTH * HEIGHT, stride: WIDTH },
            ],
        };

        let backend = VaapiBackend::<(), PooledVaSurface<()>>::new(
            Rc::clone(&display),
            VAProfileAV1Profile0,
            frame_layout.format.0,
            frame_layout.size,
            libva::VA_RC_CQP,
            low_power,
        )
        .unwrap();
        let mut encoder =
            VaapiAv1Encoder::new_av1(backend, config, BlockingMode::Blocking).unwrap();

        let mut pool = VaSurfacePool::new(
            Rc::clone(&display),
            VA_RT_FORMAT_YUV420,
            Some(UsageHint::USAGE_HINT_ENCODER),
            Resolution { width: WIDTH as u32, height: HEIGHT as u32 },
        );

        pool.add_frames(vec![(); 16]).unwrap();

        let mut frame_producer = TestFrameGenerator::new(FRAME_COUNT, display, pool, frame_layout);

        let mut bitstream = Vec::new();

        let file_header = IvfFileHeader::new(
            IvfFileHeader::CODEC_AV1,
            WIDTH as u16,
            HEIGHT as u16,
            30,
            FRAME_COUNT as u32,
        );

        file_header.writo_into(&mut bitstream).unwrap();

        simple_encode_loop(&mut encoder, &mut frame_producer, |coded| {
            let header = IvfFrameHeader {
                timestamp: coded.metadata.timestamp,
                frame_size: coded.bitstream.len() as u32,
            };

            header.writo_into(&mut bitstream).unwrap();
            bitstream.extend(coded.bitstream);
        })
        .unwrap();

        let write_to_file = std::option_env!("CROS_CODECS_TEST_WRITE_TO_FILE") == Some("true");
        if write_to_file {
            use std::io::Write;
            let mut out = std::fs::File::create("test_vaapi_encoder.av1.ivf").unwrap();
            out.write_all(&bitstream).unwrap();
            out.flush().unwrap();
        }
    }

    #[ignore]
    // Ignore this test by default as it requires libva-compatible hardware.
    #[test]
    fn test_vaapi_encoder_p010() {
        type VaapiAv1Encoder<'l> =
            StatelessEncoder<AV1, PooledVaSurface<()>, VaapiBackend<(), PooledVaSurface<()>>>;

        const WIDTH: usize = 512;
        const HEIGHT: usize = 512;
        const FRAME_COUNT: u64 = 100;

        let _ = env_logger::try_init();

        let display = libva::Display::open().unwrap();
        let entrypoints = display.query_config_entrypoints(VAProfileAV1Profile0).unwrap();
        let low_power = entrypoints.contains(&VAEntrypointEncSliceLP);

        let config = EncoderConfig {
            profile: Profile::Profile0,
            resolution: Resolution { width: WIDTH as u32, height: HEIGHT as u32 },
            bit_depth: BitDepth::Depth10,
            initial_tunings: Tunings {
                rate_control: RateControl::ConstantQuality(128),
                framerate: 30,
                ..Default::default()
            },
            ..Default::default()
        };

        let frame_layout = FrameLayout {
            format: (b"P010".into(), 0),
            size: Resolution { width: WIDTH as u32, height: HEIGHT as u32 },
            planes: vec![
                PlaneLayout { buffer_index: 0, offset: 0, stride: WIDTH },
                PlaneLayout { buffer_index: 0, offset: WIDTH * HEIGHT, stride: WIDTH },
            ],
        };

        let backend = VaapiBackend::<(), PooledVaSurface<()>>::new(
            Rc::clone(&display),
            VAProfileAV1Profile0,
            frame_layout.format.0,
            frame_layout.size,
            libva::VA_RC_CQP,
            low_power,
        )
        .unwrap();
        let mut encoder =
            VaapiAv1Encoder::new_av1(backend, config, BlockingMode::Blocking).unwrap();

        let mut pool = VaSurfacePool::new(
            Rc::clone(&display),
            VA_RT_FORMAT_YUV420_10,
            Some(UsageHint::USAGE_HINT_ENCODER),
            Resolution { width: WIDTH as u32, height: HEIGHT as u32 },
        );

        pool.add_frames(vec![(); 16]).unwrap();

        let mut frame_producer = TestFrameGenerator::new(FRAME_COUNT, display, pool, frame_layout);

        let mut bitstream = Vec::new();

        let file_header = IvfFileHeader::new(
            IvfFileHeader::CODEC_AV1,
            WIDTH as u16,
            HEIGHT as u16,
            30,
            FRAME_COUNT as u32,
        );

        file_header.writo_into(&mut bitstream).unwrap();

        simple_encode_loop(&mut encoder, &mut frame_producer, |coded| {
            let header = IvfFrameHeader {
                timestamp: coded.metadata.timestamp,
                frame_size: coded.bitstream.len() as u32,
            };

            header.writo_into(&mut bitstream).unwrap();
            bitstream.extend(coded.bitstream);
        })
        .unwrap();

        let write_to_file = std::option_env!("CROS_CODECS_TEST_WRITE_TO_FILE") == Some("true");
        if write_to_file {
            use std::io::Write;
            let mut out = std::fs::File::create("test_vaapi_encoder_p010.av1.ivf").unwrap();
            out.write_all(&bitstream).unwrap();
            out.flush().unwrap();
        }
    }
}
