// Copyright 2023 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#[cfg(test)]
mod coded_fields;
#[cfg(test)]
mod drc_flush_tests;
#[cfg(test)]
mod field_reference_tests;
#[cfg(test)]
mod frame_num_gap_tests;
#[cfg(test)]
mod leading_picture_tests;
#[cfg(test)]
pub(super) mod list_command_tests;
#[cfg(test)]
mod mvc_tests;
#[cfg(test)]
mod negotiation_tests;
#[cfg(test)]
mod pic_order_cnt_tests;
#[cfg(test)]
mod pic_order_cnt_type_0_tests;
#[cfg(test)]
mod pic_order_cnt_type_2_tests;
#[cfg(test)]
mod recovery_edge_case_tests;
#[cfg(test)]
mod restart_order_count_tests;
#[cfg(feature = "v4l2")]
mod v4l2;
#[cfg(feature = "vaapi")]
mod vaapi;

use std::collections::btree_map::Entry;
use std::io::Cursor;
#[cfg(any(target_os = "linux", target_os = "android"))]
use std::os::fd::AsFd;
#[cfg(any(target_os = "linux", target_os = "android"))]
use std::os::fd::BorrowedFd;
use std::rc::Rc;

use anyhow::anyhow;
use anyhow::Context;
use arrayvec::ArrayVec;
use log::debug;
use thiserror::Error;

use crate::codec::h264::dpb::Dpb;
use crate::codec::h264::dpb::DpbEntry;
use crate::codec::h264::dpb::MmcoError;
use crate::codec::h264::dpb::ReferencePicLists;
use crate::codec::h264::parser::MaxLongTermFrameIdx;
use crate::codec::h264::parser::Nalu;
use crate::codec::h264::parser::NaluType;
use crate::codec::h264::parser::Parser;
use crate::codec::h264::parser::Pps;
use crate::codec::h264::parser::RefPicListModification;
use crate::codec::h264::parser::Slice;
use crate::codec::h264::parser::SliceHeader;
use crate::codec::h264::parser::SliceType;
use crate::codec::h264::parser::Sps;
use crate::codec::h264::picture::Field;
use crate::codec::h264::picture::FieldRank;
use crate::codec::h264::picture::IsIdr;
use crate::codec::h264::picture::PictureData;
use crate::codec::h264::picture::RcPictureData;
use crate::codec::h264::picture::Reference;
use crate::codec::output_order::OutputOrder;
use crate::decoder::stateless::DecodeError;
use crate::decoder::stateless::DecodingState;
use crate::decoder::stateless::NewPictureResult;
use crate::decoder::stateless::StatelessBackendResult;
use crate::decoder::stateless::StatelessCodec;
use crate::decoder::stateless::StatelessDecoder;
use crate::decoder::stateless::StatelessDecoderBackend;
use crate::decoder::stateless::StatelessDecoderBackendPicture;
use crate::decoder::stateless::StatelessVideoDecoder;
use crate::decoder::BlockingMode;
use crate::decoder::DecodedHandle;
use crate::decoder::DecoderEvent;
use crate::decoder::StreamInfo;
use crate::Resolution;

pub fn get_raster_from_zigzag_8x8(src: [u8; 64], dst: &mut [u8; 64]) {
    const ZIGZAG_8X8: [usize; 64] = [
        0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27,
        20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
        58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
    ];

    for i in 0..64 {
        dst[ZIGZAG_8X8[i]] = src[i];
    }
}

pub fn get_raster_from_zigzag_4x4(src: [u8; 16], dst: &mut [u8; 16]) {
    const ZIGZAG_4X4: [usize; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];

    for i in 0..16 {
        dst[ZIGZAG_4X4[i]] = src[i];
    }
}

/// Which reference is missing. The first two have the number by which the picture's own commands
/// name it (H.264 8.2.4.1): in a frame `FrameNumWrap` and `LongTermFrameIdx`, in a field twice
/// that, plus 1 for a field of the same parity.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MissingRef {
    ShortTerm { pic_num: i32 },
    LongTerm { long_term_pic_num: u32 },
    Inferred { frame_num: u32 },
}

/// Stateless backend methods specific to H.264.
pub trait StatelessH264DecoderBackend:
    StatelessDecoderBackend + StatelessDecoderBackendPicture<H264>
{
    /// Called when a new SPS is parsed.
    fn new_sequence(&mut self, sps: &Rc<Sps>) -> StatelessBackendResult<()>;

    /// Called when the decoder determines that a frame or field was found.
    fn new_picture(
        &mut self,
        timestamp: u64,
        alloc_cb: &mut dyn FnMut() -> Option<
            <<Self as StatelessDecoderBackend>::Handle as DecodedHandle>::Frame,
        >,
    ) -> NewPictureResult<Self::Picture>;

    /// Called when the decoder determines that a second field was found.
    /// Indicates that the underlying BackendHandle is to be shared between the
    /// two pictures. This is so both fields decode to the same underlying
    /// resource and can thus be presented together as a single frame.
    fn new_field_picture(
        &mut self,
        timestamp: u64,
        first_field: &Self::Handle,
    ) -> NewPictureResult<Self::Picture>;

    /// Called by the decoder when starting a new frame or field.
    fn start_picture(
        &mut self,
        picture: &mut Self::Picture,
        picture_data: &PictureData,
        sps: &Sps,
        pps: &Pps,
        dpb: &Dpb<Self::Handle>,
        hdr: &SliceHeader,
    ) -> StatelessBackendResult<()>;

    /// Called to dispatch a decode operation to the backend.
    #[allow(clippy::too_many_arguments)]
    fn decode_slice(
        &mut self,
        picture: &mut Self::Picture,
        slice: &Slice,
        sps: &Sps,
        pps: &Pps,
        ref_pic_list0: &[&DpbEntry<Self::Handle>],
        ref_pic_list1: &[&DpbEntry<Self::Handle>],
    ) -> StatelessBackendResult<()>;

    /// Called when the decoder wants the backend to finish the decoding
    /// operations for `picture`. At this point, `decode_slice` has been called
    /// for all slices.
    ///
    /// This call will assign the ownership of the BackendHandle to the Picture
    /// and then assign the ownership of the Picture to the Handle.
    fn submit_picture(&mut self, picture: Self::Picture) -> StatelessBackendResult<Self::Handle>;

    /// A part of the picture can't be read. Nothing of it will be submitted; `submit_picture`
    /// still follows and returns a failed handle.
    fn fail_picture(&mut self, _picture: &mut Self::Picture, _why: &str) {}

    /// A list of the picture names a reference that isn't there, or holds a frame inferred for a
    /// gap that has turned out to be a lost picture. One call for each, before the `decode_slice`
    /// of the slice whose list it is. Several slices may repeat one; the caller keeps each once.
    fn missing_reference(&mut self, _picture: &mut Self::Picture, _which: MissingRef) {}
}

/// Keeps track of the last values seen for negotiation purposes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct NegotiationInfo {
    /// The current coded resolution
    coded_resolution: Resolution,
    /// Same meaning as the specification.
    profile_idc: u8,
    /// Same meaning as the specification.
    bit_depth_luma_minus8: u8,
    /// Same meaning as the specification.
    bit_depth_chroma_minus8: u8,
    /// Same meaning as the specification.
    chroma_format_idc: u8,
    /// Same meaning as the specification: the colour planes of a 4:4:4
    /// sequence are coded as pictures of their own (`ChromaArrayType` 0), at
    /// the same `chroma_format_idc`.
    separate_colour_plane_flag: bool,
    /// The maximum size of the dpb in frames.
    max_dpb_frames: usize,
    /// Same meaning as the specification: the most reference frames the
    /// sequence holds, which a backend sizes its reference storage by. It
    /// changes apart from `max_dpb_frames`, which is the level's bound when the
    /// VUI states no `max_dec_frame_buffering`.
    max_num_ref_frames: u8,
    /// Whether this is an interlaced stream
    interlaced: bool,
}

impl From<&Sps> for NegotiationInfo {
    fn from(sps: &Sps) -> Self {
        NegotiationInfo {
            coded_resolution: Resolution::from((sps.width(), sps.height())),
            profile_idc: sps.profile_idc,
            bit_depth_luma_minus8: sps.bit_depth_luma_minus8,
            bit_depth_chroma_minus8: sps.bit_depth_chroma_minus8,
            chroma_format_idc: sps.chroma_format_idc,
            separate_colour_plane_flag: sps.separate_colour_plane_flag,
            max_dpb_frames: sps.max_dpb_frames(),
            max_num_ref_frames: sps.max_num_ref_frames,
            interlaced: !sps.frame_mbs_only_flag,
        }
    }
}

#[derive(Copy, Clone, Debug)]
enum RefPicList {
    RefPicList0,
    RefPicList1,
}

pub struct PrevReferencePicInfo {
    frame_num: u32,
    has_mmco_5: bool,
    top_field_order_cnt: i32,
    pic_order_cnt_msb: i32,
    pic_order_cnt_lsb: i32,
    field: Field,
}

impl Default for PrevReferencePicInfo {
    fn default() -> Self {
        Self {
            frame_num: Default::default(),
            has_mmco_5: Default::default(),
            top_field_order_cnt: Default::default(),
            pic_order_cnt_msb: Default::default(),
            pic_order_cnt_lsb: Default::default(),
            field: Field::Frame,
        }
    }
}

impl PrevReferencePicInfo {
    /// Decoding restarts after this picture. Where it does so at a picture that is not an IDR
    /// picture, only the low bits of that picture's order count are known: count it past every
    /// picture before the restart.
    ///
    /// Decoding needs the differences between the counts alone, so any base serves. But a driver
    /// may know the pictures from before the restart still, by their counts: AMD's firmware
    /// predicted from an IDR picture of count 0 where a picture after the restart had come to count
    /// 0 too.
    fn restart_order_count(&mut self) {
        // More than any picture's distance from the ones around it, and a multiple of
        // `MaxPicOrderCntLsb`, at most 1 << 16.
        const STEP: i32 = 1 << 17;
        self.has_mmco_5 = false;
        self.pic_order_cnt_msb =
            if self.pic_order_cnt_msb < 1 << 30 { self.pic_order_cnt_msb + STEP } else { 0 };
    }

    /// Store some variables related to the previous reference picture. These
    /// will be used in the decoding of future pictures.
    fn fill(&mut self, pic: &PictureData) {
        self.has_mmco_5 = pic.has_mmco_5;
        self.top_field_order_cnt = pic.top_field_order_cnt;
        self.pic_order_cnt_msb = pic.pic_order_cnt_msb;
        self.pic_order_cnt_lsb = pic.pic_order_cnt_lsb;
        self.field = pic.field;
        self.frame_num = pic.frame_num;
    }
}

#[derive(Default)]
pub struct PrevPicInfo {
    frame_num: u32,
    frame_num_offset: u32,
    has_mmco_5: bool,
}

impl PrevPicInfo {
    /// Decoding restarts after this picture: as [`PrevReferencePicInfo::restart_order_count`], for
    /// the order counts of type 1 and 2, which `FrameNumOffset` is the base of.
    fn restart_order_count(&mut self) {
        // The most `MaxFrameNum` can be, so a multiple of any (D.2.8 allows no other base).
        const STEP: u32 = 1 << 16;
        self.has_mmco_5 = false;
        // Type 1 may count far for each frame: start over long before that leaves 32 bits, but
        // after more restarts than a driver holds pictures.
        self.frame_num_offset =
            if self.frame_num_offset < STEP << 5 { self.frame_num_offset + STEP } else { 0 };
    }

    /// Store some variables related to the previous picture. These will be used
    /// in the decoding of future pictures.
    fn fill(&mut self, pic: &PictureData) {
        self.frame_num = pic.frame_num;
        self.has_mmco_5 = pic.has_mmco_5;
        self.frame_num_offset = pic.frame_num_offset;
    }
}

/// Used to track that first_mb_in_slice increases monotonically.
enum CurrentMacroblockTracking {
    SeparateColorPlane(std::collections::BTreeMap<u8, u32>),
    NonSeparateColorPlane(u32),
}

/// State of the picture being currently decoded.
///
/// Stored between calls to [`StatelessDecoder::handle_slice`] that belong to the same picture.
struct CurrentPicState<P> {
    /// Data for the current picture as extracted from the stream.
    pic: PictureData,
    /// PPS at the time of the current picture.
    pps: Rc<Pps>,
    /// Backend-specific data for that picture.
    backend_pic: P,
    /// List of reference pictures, used once per slice.
    ref_pic_lists: ReferencePicLists,
    /// The current macroblock we are processing
    current_macroblock: CurrentMacroblockTracking,
}

/// State of the H.264 decoder.
///
/// `B` is the backend used for this decoder.
pub struct H264DecoderState<H: DecodedHandle, P> {
    /// H.264 bitstream parser.
    parser: Parser,
    /// Keeps track of the last stream parameters seen for negotiation purposes.
    negotiation_info: NegotiationInfo,

    /// The decoded picture buffer.
    dpb: Dpb<H>,

    /// Cached variables from the previous reference picture.
    prev_ref_pic_info: PrevReferencePicInfo,
    /// Cached variables from the previous picture.
    prev_pic_info: PrevPicInfo,
    /// Maximum index of the long-term frame.
    max_long_term_frame_idx: MaxLongTermFrameIdx,

    /// The picture currently being decoded. We need to preserve it between calls to `decode`
    /// because multiple slices will be processed in different calls to `decode`.
    current_pic: Option<CurrentPicState<P>>,

    /// The `seq_parameter_set_id` of every subset SPS seen, as bit `id`: the
    /// sequences of the views (or layers) beside the base one, which name the
    /// PPSs of those views apart from the base view's.
    subset_spses: u32,

    /// The order count of the picture decoding started at, where that is no IDR picture. The ones
    /// before it in output order that follow it in decoding order are its leading pictures, which
    /// may refer to pictures from before the start ([`Self::is_leading`]).
    entry_pic_order_cnt: Option<i32>,

    /// A reference picture was refused or failed to decode since the last IDR picture or flush:
    /// the pictures after it cannot be decoded.
    reference_failed: bool,
    /// The slices up to the next one that starts a picture are of a picture that is not decoded.
    skip_slices: bool,
    /// The fault that ended the picture before the one a slice starts, until that slice has been
    /// taken ([`StatelessDecoder::process_nalu`]).
    finish_fault: Option<DecodeError>,
}

impl<H, P> Default for H264DecoderState<H, P>
where
    H: DecodedHandle,
{
    fn default() -> Self {
        H264DecoderState {
            parser: Default::default(),
            negotiation_info: Default::default(),
            dpb: Default::default(),
            prev_ref_pic_info: Default::default(),
            prev_pic_info: Default::default(),
            max_long_term_frame_idx: Default::default(),
            current_pic: None,
            subset_spses: 0,
            entry_pic_order_cnt: None,
            reference_failed: false,
            skip_slices: false,
            finish_fault: None,
        }
    }
}

/// [`StatelessCodec`] structure to use in order to create a H.264 stateless decoder.
///
/// # Accepted input
///
/// A decoder using this codec processes exactly one NAL unit of input per call to
/// [`StatelessDecoder::decode`], and returns the number of bytes until the end of this NAL unit.
/// This makes it possible to call [`Decode`](StatelessDecoder::decode) repeatedly on some unsplit
/// Annex B stream and shrinking it by the number of bytes processed after each call, until the
/// stream ends up being empty.
pub struct H264;

impl StatelessCodec for H264 {
    type FormatInfo = Rc<Sps>;
    type DecoderState<H: DecodedHandle, P> = H264DecoderState<H, P>;
}

#[derive(Debug, Error)]
enum FindFirstFieldError {
    #[error("expected complementary field {0:?}, got {1:?}")]
    ExpectedComplementaryField(Field, Field),
    #[error("the previous field's frame_num value {0} differs from the current one's {1}")]
    FrameNumDiffers(u32, u32),
}

/// A field order count, which 8.2.1 bounds to 32 bits. The sums on the way to it have no such
/// bound: they are taken in a wider type.
fn field_order_cnt(order_cnt: impl Into<i128>) -> anyhow::Result<i32> {
    let order_cnt = order_cnt.into();
    i32::try_from(order_cnt).map_err(|_| anyhow!("field order count {order_cnt} is out of range"))
}

impl<H, P> H264DecoderState<H, P>
where
    H: DecodedHandle + Clone,
{
    fn compute_pic_order_count(&mut self, pic: &mut PictureData, sps: &Sps) -> anyhow::Result<()> {
        match pic.pic_order_cnt_type {
            // Spec 8.2.1.1
            0 => {
                let prev_pic_order_cnt_msb;
                let prev_pic_order_cnt_lsb;

                if matches!(pic.is_idr, IsIdr::Yes { .. }) {
                    prev_pic_order_cnt_lsb = 0;
                    prev_pic_order_cnt_msb = 0;
                } else if self.prev_ref_pic_info.has_mmco_5 {
                    if !matches!(self.prev_ref_pic_info.field, Field::Bottom) {
                        prev_pic_order_cnt_msb = 0;
                        prev_pic_order_cnt_lsb = self.prev_ref_pic_info.top_field_order_cnt;
                    } else {
                        prev_pic_order_cnt_msb = 0;
                        prev_pic_order_cnt_lsb = 0;
                    }
                } else {
                    prev_pic_order_cnt_msb = self.prev_ref_pic_info.pic_order_cnt_msb;
                    prev_pic_order_cnt_lsb = self.prev_ref_pic_info.pic_order_cnt_lsb;
                }

                let prev_pic_order_cnt_msb = i64::from(prev_pic_order_cnt_msb);
                let prev_pic_order_cnt_lsb = i64::from(prev_pic_order_cnt_lsb);
                let pic_order_cnt_lsb = i64::from(pic.pic_order_cnt_lsb);
                let max_pic_order_cnt_lsb = 1i64 << (sps.log2_max_pic_order_cnt_lsb_minus4 + 4);

                // (8-3) in the spec.
                let pic_order_cnt_msb = if (pic_order_cnt_lsb < prev_pic_order_cnt_lsb)
                    && (prev_pic_order_cnt_lsb - pic_order_cnt_lsb >= max_pic_order_cnt_lsb / 2)
                {
                    prev_pic_order_cnt_msb + max_pic_order_cnt_lsb
                } else if (pic_order_cnt_lsb > prev_pic_order_cnt_lsb)
                    && (pic_order_cnt_lsb - prev_pic_order_cnt_lsb > max_pic_order_cnt_lsb / 2)
                {
                    prev_pic_order_cnt_msb - max_pic_order_cnt_lsb
                } else {
                    prev_pic_order_cnt_msb
                };
                pic.pic_order_cnt_msb = i32::try_from(pic_order_cnt_msb)
                    .map_err(|_| anyhow!("PicOrderCntMsb {pic_order_cnt_msb} is out of range"))?;

                let order_cnt = pic_order_cnt_msb + pic_order_cnt_lsb;

                match pic.field {
                    Field::Frame => {
                        pic.top_field_order_cnt = field_order_cnt(order_cnt)?;
                        pic.bottom_field_order_cnt =
                            field_order_cnt(order_cnt + i64::from(pic.delta_pic_order_cnt_bottom))?;
                    }
                    Field::Top => pic.top_field_order_cnt = field_order_cnt(order_cnt)?,
                    Field::Bottom => pic.bottom_field_order_cnt = field_order_cnt(order_cnt)?,
                }
            }

            // Spec 8.2.1.2
            1 => {
                if self.prev_pic_info.has_mmco_5 {
                    self.prev_pic_info.frame_num_offset = 0;
                }

                if matches!(pic.is_idr, IsIdr::Yes { .. }) {
                    pic.frame_num_offset = 0;
                } else if self.prev_pic_info.frame_num > pic.frame_num {
                    pic.frame_num_offset = self
                        .prev_pic_info
                        .frame_num_offset
                        .checked_add(sps.max_frame_num())
                        .ok_or_else(|| anyhow!("FrameNumOffset is out of range"))?;
                } else {
                    pic.frame_num_offset = self.prev_pic_info.frame_num_offset;
                }

                let num_ref_frames_in_cycle = u64::from(sps.num_ref_frames_in_pic_order_cnt_cycle);
                let mut abs_frame_num = if num_ref_frames_in_cycle != 0 {
                    u64::from(pic.frame_num_offset) + u64::from(pic.frame_num)
                } else {
                    0
                };

                if pic.nal_ref_idc == 0 && abs_frame_num > 0 {
                    abs_frame_num -= 1;
                }

                // 8.2.1 bounds the field order counts to 32 bits, not the sums on the way to
                // them: `i128` holds those for any values of the syntax elements.
                let mut expected_pic_order_cnt = 0i128;

                if abs_frame_num > 0 {
                    let pic_order_cnt_cycle_cnt = (abs_frame_num - 1) / num_ref_frames_in_cycle;
                    let frame_num_in_pic_order_cnt_cycle =
                        ((abs_frame_num - 1) % num_ref_frames_in_cycle) as usize;

                    expected_pic_order_cnt = i128::from(pic_order_cnt_cycle_cnt)
                        * i128::from(sps.expected_delta_per_pic_order_cnt_cycle);
                    for offset in &sps.offset_for_ref_frame[..=frame_num_in_pic_order_cnt_cycle] {
                        expected_pic_order_cnt += i128::from(*offset);
                    }
                }

                if pic.nal_ref_idc == 0 {
                    expected_pic_order_cnt += i128::from(sps.offset_for_non_ref_pic);
                }

                let first_order_cnt = expected_pic_order_cnt + i128::from(pic.delta_pic_order_cnt0);
                let offset_for_bottom_field = i128::from(sps.offset_for_top_to_bottom_field);

                match pic.field {
                    Field::Frame => {
                        pic.top_field_order_cnt = field_order_cnt(first_order_cnt)?;
                        pic.bottom_field_order_cnt = field_order_cnt(
                            first_order_cnt
                                + offset_for_bottom_field
                                + i128::from(pic.delta_pic_order_cnt1),
                        )?;
                    }
                    Field::Top => pic.top_field_order_cnt = field_order_cnt(first_order_cnt)?,
                    Field::Bottom => {
                        pic.bottom_field_order_cnt =
                            field_order_cnt(first_order_cnt + offset_for_bottom_field)?;
                    }
                }
            }

            2 => {
                // Spec 8.2.1.3
                if self.prev_pic_info.has_mmco_5 {
                    self.prev_pic_info.frame_num_offset = 0;
                }

                if matches!(pic.is_idr, IsIdr::Yes { .. }) {
                    pic.frame_num_offset = 0;
                } else if self.prev_pic_info.frame_num > pic.frame_num {
                    pic.frame_num_offset = self
                        .prev_pic_info
                        .frame_num_offset
                        .checked_add(sps.max_frame_num())
                        .ok_or_else(|| anyhow!("FrameNumOffset is out of range"))?;
                } else {
                    pic.frame_num_offset = self.prev_pic_info.frame_num_offset;
                }

                let abs_frame_num = i64::from(pic.frame_num_offset) + i64::from(pic.frame_num);
                let pic_order_cnt = field_order_cnt(if matches!(pic.is_idr, IsIdr::Yes { .. }) {
                    0
                } else if pic.nal_ref_idc == 0 {
                    2 * abs_frame_num - 1
                } else {
                    2 * abs_frame_num
                })?;

                if matches!(pic.field, Field::Frame | Field::Top) {
                    pic.top_field_order_cnt = pic_order_cnt;
                }
                if matches!(pic.field, Field::Frame | Field::Bottom) {
                    pic.bottom_field_order_cnt = pic_order_cnt;
                }
            }

            _ => return Err(anyhow!("Invalid pic_order_cnt_type: {}", sps.pic_order_cnt_type)),
        }

        match pic.field {
            Field::Frame => {
                pic.pic_order_cnt =
                    std::cmp::min(pic.top_field_order_cnt, pic.bottom_field_order_cnt);
            }
            Field::Top => {
                pic.pic_order_cnt = pic.top_field_order_cnt;
            }
            Field::Bottom => {
                pic.pic_order_cnt = pic.bottom_field_order_cnt;
            }
        }

        Ok(())
    }

    /// Find the first field for the picture started by `slice`, if any.
    fn find_first_field(
        &self,
        hdr: &SliceHeader,
    ) -> Result<Option<(RcPictureData, H)>, FindFirstFieldError> {
        let mut prev_field = None;

        if self.dpb.interlaced() {
            if let Some(last_dpb_entry) = self.dpb.entries().last() {
                // Use the last entry in the DPB
                let last_pic = last_dpb_entry.pic.borrow();

                // If the picture is interlaced but doesn't have its other field set yet,
                // then it must be the first field.
                if !matches!(last_pic.field, Field::Frame)
                    && matches!(last_pic.field_rank(), FieldRank::Single)
                {
                    if let Some(handle) = &last_dpb_entry.reference {
                        // Still waiting for the second field
                        prev_field = Some((last_dpb_entry.pic.clone(), handle.clone()));
                    }
                }
            }
        }

        let prev_field = match prev_field {
            None => return Ok(None),
            Some(prev_field) => prev_field,
        };

        let prev_field_pic = prev_field.0.borrow();

        if prev_field_pic.frame_num != u32::from(hdr.frame_num) {
            return Err(FindFirstFieldError::FrameNumDiffers(
                prev_field_pic.frame_num,
                hdr.frame_num as u32,
            ));
        }

        let cur_field = if hdr.bottom_field_flag { Field::Bottom } else { Field::Top };

        if !hdr.field_pic_flag || cur_field == prev_field_pic.field {
            let field = prev_field_pic.field;

            return Err(FindFirstFieldError::ExpectedComplementaryField(field.opposite(), field));
        }

        drop(prev_field_pic);
        Ok(Some(prev_field))
    }

    // 8.2.4.3.1 Modification process of reference picture lists for short-term
    // reference pictures
    fn push_missing(missing: &mut Vec<MissingRef>, which: MissingRef) {
        if !missing.contains(&which) {
            missing.push(which);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn short_term_pic_list_modification(
        cur_pic: &PictureData,
        dpb: &mut Dpb<H>,
        ref_pic_list_x: &mut ArrayVec<usize, 33>,
        num_ref_idx_lx_active_minus1: u8,
        max_pic_num: i32,
        rplm: &RefPicListModification,
        pic_num_lx_pred: &mut i32,
        ref_idx_lx: &mut usize,
        keeps_failed_pictures: bool,
        missing: &mut Vec<MissingRef>,
    ) -> anyhow::Result<()> {
        let pic_num_lx_no_wrap;
        let abs_diff_pic_num = rplm.abs_diff_pic_num_minus1 as i32 + 1;
        let modification_of_pic_nums_idc = rplm.modification_of_pic_nums_idc;

        if modification_of_pic_nums_idc == 0 {
            if *pic_num_lx_pred - abs_diff_pic_num < 0 {
                pic_num_lx_no_wrap = *pic_num_lx_pred - abs_diff_pic_num + max_pic_num;
            } else {
                pic_num_lx_no_wrap = *pic_num_lx_pred - abs_diff_pic_num;
            }
        } else if modification_of_pic_nums_idc == 1 {
            if *pic_num_lx_pred + abs_diff_pic_num >= max_pic_num {
                pic_num_lx_no_wrap = *pic_num_lx_pred + abs_diff_pic_num - max_pic_num;
            } else {
                pic_num_lx_no_wrap = *pic_num_lx_pred + abs_diff_pic_num;
            }
        } else {
            anyhow::bail!(
                "unexpected value for modification_of_pic_nums_idc {:?}",
                rplm.modification_of_pic_nums_idc
            );
        }

        *pic_num_lx_pred = pic_num_lx_no_wrap;

        let pic_num_lx = if pic_num_lx_no_wrap > cur_pic.pic_num {
            pic_num_lx_no_wrap - max_pic_num
        } else {
            pic_num_lx_no_wrap
        };

        let max_len = usize::from(num_ref_idx_lx_active_minus1) + 1;
        let found = dpb.find_short_term_with_pic_num_pos(pic_num_lx);

        let entry_pos = match found {
            Some(pos) if !dpb.entries()[pos].pic.borrow().nonexisting => Some(pos),
            Some(pos) if keeps_failed_pictures => {
                // Sign 1: a list modification command names an inferred frame.
                dpb.mark_lost(pos);
                Some(pos)
            }
            None if keeps_failed_pictures => {
                Self::push_missing(missing, MissingRef::ShortTerm { pic_num: pic_num_lx });
                dpb.find_nearest_poc_live_pos(cur_pic)
            }
            _ => {
                anyhow::bail!("No ShortTerm reference found with pic_num {}", pic_num_lx);
            }
        };

        let Some(entry_pos) = entry_pos else {
            // No live active reference exists in the DPB to substitute, so nothing is inserted
            // and `*ref_idx_lx` is intentionally left unchanged for any subsequent command.
            return Ok(());
        };

        if keeps_failed_pictures {
            if *ref_idx_lx >= max_len || *ref_idx_lx > ref_pic_list_x.len() {
                anyhow::bail!("invalid ref_idx_lx index");
            }
        } else if *ref_idx_lx >= ref_pic_list_x.len() {
            anyhow::bail!("invalid ref_idx_lx index");
        }

        ref_pic_list_x.insert(*ref_idx_lx, entry_pos);
        *ref_idx_lx += 1;

        let mut nidx = *ref_idx_lx;

        for cidx in *ref_idx_lx..=max_len {
            if cidx == ref_pic_list_x.len() {
                break;
            }

            let target = &dpb.entries()[ref_pic_list_x[cidx]].pic;

            if target.borrow().pic_num_f(max_pic_num) != pic_num_lx {
                ref_pic_list_x[nidx] = ref_pic_list_x[cidx];
                nidx += 1;
            }
        }

        if keeps_failed_pictures {
            ref_pic_list_x.truncate(nidx.min(max_len));
        } else {
            while ref_pic_list_x.len() > max_len {
                ref_pic_list_x.pop();
            }
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn long_term_pic_list_modification(
        cur_pic: &PictureData,
        dpb: &mut Dpb<H>,
        ref_pic_list_x: &mut ArrayVec<usize, 33>,
        num_ref_idx_lx_active_minus1: u8,
        max_long_term_frame_idx: MaxLongTermFrameIdx,
        rplm: &RefPicListModification,
        ref_idx_lx: &mut usize,
        keeps_failed_pictures: bool,
        missing: &mut Vec<MissingRef>,
    ) -> anyhow::Result<()> {
        let long_term_pic_num = rplm.long_term_pic_num;
        let max_len = usize::from(num_ref_idx_lx_active_minus1) + 1;
        let found = dpb.find_long_term_with_long_term_pic_num_pos(long_term_pic_num);

        let entry_pos = match found {
            Some(pos) if !dpb.entries()[pos].pic.borrow().nonexisting => Some(pos),
            Some(pos) if keeps_failed_pictures => {
                // Sign 1: a list modification command names an inferred frame (now long-term).
                dpb.mark_lost(pos);
                Some(pos)
            }
            None if keeps_failed_pictures => {
                Self::push_missing(missing, MissingRef::LongTerm { long_term_pic_num });
                dpb.find_nearest_poc_live_pos(cur_pic)
            }
            _ => {
                anyhow::bail!(
                    "No LongTerm reference found with long_term_pic_num {}",
                    long_term_pic_num
                );
            }
        };

        let Some(entry_pos) = entry_pos else {
            // No live active reference exists in the DPB to substitute, so nothing is inserted
            // and `*ref_idx_lx` is intentionally left unchanged for any subsequent command.
            return Ok(());
        };

        if keeps_failed_pictures {
            if *ref_idx_lx >= max_len || *ref_idx_lx > ref_pic_list_x.len() {
                anyhow::bail!("invalid ref_idx_lx index");
            }
        } else if *ref_idx_lx >= ref_pic_list_x.len() {
            anyhow::bail!("invalid ref_idx_lx index");
        }

        ref_pic_list_x.insert(*ref_idx_lx, entry_pos);
        *ref_idx_lx += 1;

        let mut nidx = *ref_idx_lx;

        for cidx in *ref_idx_lx..=max_len {
            if cidx == ref_pic_list_x.len() {
                break;
            }

            let target = &dpb.entries()[ref_pic_list_x[cidx]].pic;

            if target.borrow().long_term_pic_num_f(max_long_term_frame_idx) != long_term_pic_num {
                ref_pic_list_x[nidx] = ref_pic_list_x[cidx];
                nidx += 1;
            }
        }

        if keeps_failed_pictures {
            ref_pic_list_x.truncate(nidx.min(max_len));
        } else {
            while ref_pic_list_x.len() > max_len {
                ref_pic_list_x.pop();
            }
        }

        Ok(())
    }

    fn modify_ref_pic_list(
        &mut self,
        cur_pic: &PictureData,
        hdr: &SliceHeader,
        ref_pic_list_type: RefPicList,
        ref_pic_list_indices: &[usize],
        keeps_failed_pictures: bool,
        missing: &mut Vec<MissingRef>,
    ) -> anyhow::Result<ArrayVec<usize, 33>> {
        let (ref_pic_list_modification_flag_lx, num_ref_idx_lx_active_minus1, rplm) =
            match ref_pic_list_type {
                RefPicList::RefPicList0 => (
                    hdr.ref_pic_list_modification_flag_l0,
                    hdr.num_ref_idx_l0_active_minus1,
                    &hdr.ref_pic_list_modification_l0,
                ),
                RefPicList::RefPicList1 => (
                    hdr.ref_pic_list_modification_flag_l1,
                    hdr.num_ref_idx_l1_active_minus1,
                    &hdr.ref_pic_list_modification_l1,
                ),
            };

        let max_len = usize::from(num_ref_idx_lx_active_minus1) + 1;
        if max_len > 32 {
            anyhow::bail!(
                "num_ref_idx_lx_active_minus1 out of range: {}",
                num_ref_idx_lx_active_minus1
            );
        }

        let mut ref_pic_list: ArrayVec<usize, 33> =
            ref_pic_list_indices.iter().copied().take(max_len).collect();

        if !ref_pic_list_modification_flag_lx {
            return Ok(ref_pic_list);
        }

        let mut pic_num_lx_pred = cur_pic.pic_num;
        let mut ref_idx_lx = 0;
        let is_leading = self.is_leading(cur_pic);

        for modification in rplm {
            let idc = modification.modification_of_pic_nums_idc;

            let modified = match idc {
                0 | 1 => Self::short_term_pic_list_modification(
                    cur_pic,
                    &mut self.dpb,
                    &mut ref_pic_list,
                    num_ref_idx_lx_active_minus1,
                    hdr.max_pic_num as i32,
                    modification,
                    &mut pic_num_lx_pred,
                    &mut ref_idx_lx,
                    keeps_failed_pictures,
                    missing,
                ),
                2 => Self::long_term_pic_list_modification(
                    cur_pic,
                    &mut self.dpb,
                    &mut ref_pic_list,
                    num_ref_idx_lx_active_minus1,
                    self.max_long_term_frame_idx,
                    modification,
                    &mut ref_idx_lx,
                    keeps_failed_pictures,
                    missing,
                ),
                3 => break,
                _ => anyhow::bail!("unexpected modification_of_pic_nums_idc {:?}", idc),
            };
            match modified {
                Err(why) if !keeps_failed_pictures && is_leading => {
                    debug!("Leaving out a reference of a leading picture: {why:#}");
                }
                modified => modified?,
            }
        }

        Ok(ref_pic_list)
    }

    fn create_ref_pic_lists(
        &mut self,
        cur_pic: &PictureData,
        hdr: &SliceHeader,
        ref_pic_lists: &ReferencePicLists,
        keeps_failed_pictures: bool,
    ) -> anyhow::Result<(ArrayVec<usize, 33>, ArrayVec<usize, 33>, Vec<MissingRef>)> {
        let mut missing = Vec::new();
        let ref_pic_list0 = match hdr.slice_type {
            SliceType::P | SliceType::Sp => self.modify_ref_pic_list(
                cur_pic,
                hdr,
                RefPicList::RefPicList0,
                &ref_pic_lists.ref_pic_list_p0,
                keeps_failed_pictures,
                &mut missing,
            )?,
            SliceType::B => self.modify_ref_pic_list(
                cur_pic,
                hdr,
                RefPicList::RefPicList0,
                &ref_pic_lists.ref_pic_list_b0,
                keeps_failed_pictures,
                &mut missing,
            )?,
            _ => ArrayVec::new(),
        };

        let ref_pic_list1 = match hdr.slice_type {
            SliceType::B => self.modify_ref_pic_list(
                cur_pic,
                hdr,
                RefPicList::RefPicList1,
                &ref_pic_lists.ref_pic_list_b1,
                keeps_failed_pictures,
                &mut missing,
            )?,
            _ => ArrayVec::new(),
        };

        Ok((ref_pic_list0, ref_pic_list1, missing))
    }

    /// 8.2.5.4: apply the picture's memory management control operations.
    ///
    /// An operation on a picture the DPB does not hold is skipped with a
    /// warning, not an error. Decoding that starts at a non-IDR random access
    /// point (an I picture a recovery point SEI marks, which containers list as a
    /// sync sample) meets exactly that: the pictures after it in decode order
    /// still mark pictures of the GOP before it, which were never decoded. The
    /// marking they ask for is already the DPB's state, so nothing is lost.
    /// libavcodec (`ff_h264_execute_ref_pic_marking`) and GStreamer
    /// (`gst_h264_decoder_reference_picture_marking`) skip it the same way.
    fn handle_memory_management_ops(
        &mut self,
        pic: &mut PictureData,
        keeps_failed_pictures: bool,
    ) -> Result<(), MmcoError> {
        let markings = pic.ref_pic_marking.clone();

        for marking in &markings.inner {
            let applied = match marking.memory_management_control_operation {
                0 => break,
                1 => self.dpb.mmco_op_1(pic, marking),
                2 => self.dpb.mmco_op_2(pic, marking),
                3 => {
                    if keeps_failed_pictures {
                        self.dpb.mmco_op_3_allow_missing(pic, marking)
                    } else {
                        self.dpb.mmco_op_3(pic, marking)
                    }
                }
                4 => {
                    self.max_long_term_frame_idx = self.dpb.mmco_op_4(marking);
                    Ok(())
                }
                5 => {
                    self.max_long_term_frame_idx = self.dpb.mmco_op_5(pic)?;
                    Ok(())
                }
                6 => {
                    self.dpb.mmco_op_6(pic, marking);
                    Ok(())
                }
                other => return Err(MmcoError::UnknownMmco(other)),
            };
            if let Err(e) = applied {
                log::warn!(
                    "MMCO {} skipped: {e} (decoding started at a non-IDR random access point, or a \
                     picture was lost)",
                    marking.memory_management_control_operation
                );
            }
        }

        Ok(())
    }

    fn reference_pic_marking(
        &mut self,
        pic: &mut PictureData,
        sps: &Sps,
        keeps_failed_pictures: bool,
    ) -> anyhow::Result<()> {
        /* 8.2.5.1 */
        if matches!(pic.is_idr, IsIdr::Yes { .. }) {
            self.dpb.mark_all_as_unused_for_ref();

            if pic.ref_pic_marking.long_term_reference_flag {
                pic.set_reference(Reference::LongTerm, false);
                pic.long_term_frame_idx = 0;
                self.max_long_term_frame_idx = MaxLongTermFrameIdx::Idx(0);
            } else {
                pic.set_reference(Reference::ShortTerm, false);
                self.max_long_term_frame_idx = MaxLongTermFrameIdx::NoLongTermFrameIndices;
            }

            return Ok(());
        }

        if pic.ref_pic_marking.adaptive_ref_pic_marking_mode_flag {
            self.handle_memory_management_ops(pic, keeps_failed_pictures)?;
        } else {
            self.dpb.sliding_window_marking(pic, sps);
        }

        Ok(())
    }

    /// Whether `pic` is a leading picture of the one decoding started at. Where it refers to a
    /// picture the DPB does not hold, that one came before the start, and was not lost: D.2.8 has
    /// a decoder infer it. What a leading picture shows is not right then, and is the client's to
    /// drop, but the pictures from the start on in output order need nothing of it.
    fn is_leading(&self, pic: &PictureData) -> bool {
        self.entry_pic_order_cnt.is_some_and(|entry| pic.pic_order_cnt < entry)
    }

    /// The picture of a slice of `nal_ref_idc` is not decoded, a slice of it having been refused
    /// or failed: the rest of its slices are skipped, and what refers to it is lost.
    fn lose_picture(&mut self, nal_ref_idc: u8) {
        self.skip_slices = true;
        self.reference_failed |= nal_ref_idc != 0;
    }

    // Apply the parameters of `sps` to the decoding state.
    fn apply_sps(&mut self, sps: &Sps) {
        self.negotiation_info = NegotiationInfo::from(sps);

        self.dpb.set_limits(sps.max_dpb_frames(), sps.max_num_reorder_frames());
        self.dpb.set_reordering(sps);
        self.dpb.set_interlaced(!sps.frame_mbs_only_flag);
    }
}

impl<B> StatelessDecoder<H264, B>
where
    B: StatelessH264DecoderBackend,
    B::Handle: Clone,
{
    fn negotiation_possible(sps: &Sps, old_negotiation_info: &NegotiationInfo) -> bool {
        let negotiation_info = NegotiationInfo::from(sps);
        *old_negotiation_info != negotiation_info
    }

    fn renegotiate_if_needed(&mut self, sps: &Rc<Sps>) -> Result<(), DecodeError> {
        if Self::negotiation_possible(sps, &self.codec.negotiation_info) {
            // Make sure all the frames we decoded so far are in the ready queue.
            self.drain()?;
            self.backend.new_sequence(sps)?;
            self.await_format_change(sps.clone());
        }

        Ok(())
    }

    // Apply the parameters of `sps` to the decoder.
    fn apply_sps(&mut self, sps: &Sps) {
        self.codec.apply_sps(sps);

        self.coded_resolution = Resolution::from((sps.width(), sps.height()));
    }

    /// All that was decoded comes out, also where the picture in progress fails.
    fn drain(&mut self) -> Result<(), DecodeError> {
        // Finish the current picture if there is one pending.
        let current_pic = self.codec.current_pic.take();
        let finished = current_pic.map_or(Ok(()), |cur_pic| self.finish_picture(cur_pic));

        self.codec.dpb.drain(&mut self.ready_queue);

        finished
    }

    /// Adds picture to the ready queue if it could not be added to the DPB.
    fn add_to_ready_queue(&mut self, pic: PictureData, handle: B::Handle) {
        if matches!(pic.field, Field::Frame) || pic.is_second_field() {
            self.codec.dpb.rule.output(pic.pic_order_cnt);
            self.ready_queue.push(handle);
        }
    }

    fn finish_picture(&mut self, pic: CurrentPicState<B::Picture>) -> Result<(), DecodeError> {
        debug!("Finishing picture POC {:?}", pic.pic.pic_order_cnt);

        // Submit the picture to the backend.
        let CurrentPicState { mut pic, pps, backend_pic, .. } = pic;
        let handle = self.submit_picture(backend_pic).inspect_err(|_| {
            self.codec.reference_failed |= pic.nal_ref_idc != 0;
        })?;

        if matches!(pic.reference(), Reference::ShortTerm | Reference::LongTerm) {
            let keeps_failed = self.backend.keeps_failed_pictures();
            self.codec.reference_pic_marking(&mut pic, &pps.sps, keeps_failed)?;
            self.codec.prev_ref_pic_info.fill(&pic);
        }

        self.codec.prev_pic_info.fill(&pic);

        if pic.has_mmco_5 {
            // The order counts start over, and nothing after this picture refers to one before it.
            self.codec.entry_pic_order_cnt = None;

            // C.4.5.3 "Bumping process"
            // The bumping process is invoked in the following cases:
            // Clause 3:
            // The current picture has memory_management_control_operation equal
            // to 5, as specified in clause C.4.4.
            self.drain()?;
        }

        // Bump the DPB as per C.4.5.3 to cover clauses 1, 4, 5 and 6.
        self.codec.dpb.note_decoded(&pic);
        self.codec.dpb.bump_as_needed(&pic, &mut self.ready_queue);

        // C.4.5.1, C.4.5.2
        // If the current decoded picture is the second field of a complementary
        // reference field pair, add to DPB.
        // C.4.5.1
        // For a reference decoded picture, the "bumping" process is invoked
        // repeatedly until there is an empty frame buffer, by which point it is
        // added to the DPB. Notice that Dpb::needs_bumping already accounts for
        // this.
        // C.4.5.2
        // For a non-reference decoded picture, if there is empty frame buffer
        // after bumping the smaller POC, add to DPB. Otherwise, add it to the
        // ready queue.
        if pic.is_second_field_of_complementary_ref_pair()
            || pic.is_ref()
            || self.codec.dpb.has_empty_frame_buffer()
        {
            if self.codec.dpb.interlaced() && matches!(pic.field, Field::Frame) {
                // Split the Frame into two complementary fields so reference
                // marking is easier. This is inspired by the GStreamer implementation.
                let (first_field, second_field) = PictureData::split_frame(pic);

                self.store_picture(first_field, Some(handle.clone()))?;
                self.store_picture(second_field, Some(handle))?;
            } else {
                self.store_picture(pic.into_rc(), Some(handle))?;
            }
        } else {
            self.add_to_ready_queue(pic, handle);
        }
        self.codec.dpb.output_ready(&mut self.ready_queue);

        Ok(())
    }

    /// Store `picture` in the DPB. A DPB with no room holds pictures the stream removed from its
    /// own, in the marking commands of a picture that was lost.
    fn store_picture(
        &mut self,
        picture: RcPictureData,
        handle: Option<B::Handle>,
    ) -> Result<(), DecodeError> {
        self.codec
            .dpb
            .store_picture(picture, handle)
            .map_err(|e| DecodeError::LostReferences(e.into()))
    }

    fn handle_frame_num_gap(
        &mut self,
        sps: &Sps,
        frame_num: u32,
        timestamp: u64,
    ) -> Result<(), DecodeError> {
        if self.codec.dpb.is_empty() {
            return Ok(());
        }

        debug!("frame_num gap detected.");

        if !sps.gaps_in_frame_num_value_allowed_flag {
            return Err(DecodeError::LostReferences(anyhow!(
                "Invalid frame_num: {}. Assuming unintentional loss of pictures",
                frame_num
            )));
        }

        let mut unused_short_term_frame_num =
            (self.codec.prev_ref_pic_info.frame_num + 1) % sps.max_frame_num();
        while unused_short_term_frame_num != frame_num {
            let max_frame_num = sps.max_frame_num();

            let mut pic = PictureData::new_non_existing(unused_short_term_frame_num, timestamp);
            pic.pic_order_cnt_type = sps.pic_order_cnt_type;
            self.codec.compute_pic_order_count(&mut pic, sps)?;

            self.codec.dpb.update_pic_nums(unused_short_term_frame_num, max_frame_num, &pic);

            self.codec.dpb.sliding_window_marking(&mut pic, sps);

            self.codec.dpb.bump_as_needed(&pic, &mut self.ready_queue);

            if self.codec.dpb.interlaced() {
                let (first_field, second_field) = PictureData::split_frame(pic);

                self.store_picture(first_field, None)?;
                self.store_picture(second_field, None)?;
            } else {
                self.store_picture(pic.into_rc(), None)?;
            }

            // 7.4.3: PrevRefFrameNum of the pictures after this one, up to a reference picture.
            self.codec.prev_ref_pic_info.frame_num = unused_short_term_frame_num;

            unused_short_term_frame_num += 1;
            unused_short_term_frame_num %= max_frame_num;
        }

        Ok(())
    }

    /// Init the current picture being decoded.
    fn init_current_pic(
        &mut self,
        slice: &Slice,
        sps: &Sps,
        first_field: Option<&RcPictureData>,
        timestamp: u64,
    ) -> Result<PictureData, DecodeError> {
        let mut pic = PictureData::new_from_slice(slice, sps, timestamp, first_field);
        self.codec.compute_pic_order_count(&mut pic, sps)?;

        if matches!(pic.is_idr, IsIdr::Yes { .. }) {
            self.codec.entry_pic_order_cnt = None;
            // C.4.5.3 "Bumping process"
            // The bumping process is invoked in the following cases:
            // Clause 2:
            // The current picture is an IDR picture and
            // no_output_of_prior_pics_flag is not equal to 1 and is not
            // inferred to be equal to 1, as specified in clause C.4.4.
            if !pic.ref_pic_marking.no_output_of_prior_pics_flag {
                self.drain()?;
            } else {
                // C.4.4 When no_output_of_prior_pics_flag is equal to 1 or is
                // inferred to be equal to 1, all frame buffers in the DPB are
                // emptied without output of the pictures they contain, and DPB
                // fullness is set to 0.
                //
                // Those that came out before this picture was seen stay out, and
                // the client's order can let them go sooner than the stream
                // does: with an index, all that it lists before this one are out
                // by now.
                self.codec.dpb.clear();
            }
        } else if self.codec.dpb.is_empty() {
            self.codec.entry_pic_order_cnt = Some(pic.pic_order_cnt);
        }

        self.codec.dpb.update_pic_nums(
            u32::from(slice.header.frame_num),
            sps.max_frame_num(),
            &pic,
        );

        Ok(pic)
    }

    /// Called once per picture to start it.
    fn begin_picture(
        &mut self,
        timestamp: u64,
        slice: &Slice,
        alloc_cb: &mut dyn FnMut() -> Option<
            <<B as StatelessDecoderBackend>::Handle as DecodedHandle>::Frame,
        >,
    ) -> Result<CurrentPicState<B::Picture>, DecodeError> {
        let hdr = &slice.header;
        let pps = Rc::clone(
            self.codec
                .parser
                .get_pps(hdr.pic_parameter_set_id)
                .context("Invalid PPS in handle_picture")?,
        );

        // A picture's SPS may require negociation.
        self.renegotiate_if_needed(&pps.sps)?;
        if let DecodingState::AwaitingFormat(_) = &self.decoding_state {
            return Err(DecodeError::CheckEvents);
        }
        self.codec.dpb.set_reordering(&pps.sps);

        if slice.nalu.header.idr_pic_flag {
            self.codec.reference_failed = false;
        } else if self.codec.reference_failed {
            return Err(DecodeError::LostReferences(anyhow!(
                "a reference picture before this one failed to decode"
            )));
        }

        // Start by securing the backend picture before modifying our state.
        let first_field = self.codec.find_first_field(&slice.header).map_err(|e| {
            DecodeError::LostReferences(
                anyhow::Error::new(e).context("while looking for first field"),
            )
        })?;
        let mut backend_pic = if let Some(first_field) = &first_field {
            self.backend.new_field_picture(timestamp, &first_field.1)
        } else {
            self.backend.new_picture(timestamp, alloc_cb)
        }?;

        let nalu_hdr = &slice.nalu.header;

        if nalu_hdr.idr_pic_flag {
            self.codec.prev_ref_pic_info.frame_num = 0;
        }

        let frame_num = u32::from(hdr.frame_num);

        let current_macroblock = match pps.sps.separate_colour_plane_flag {
            true => CurrentMacroblockTracking::SeparateColorPlane(Default::default()),
            false => CurrentMacroblockTracking::NonSeparateColorPlane(0),
        };

        if frame_num != self.codec.prev_ref_pic_info.frame_num
            && frame_num != (self.codec.prev_ref_pic_info.frame_num + 1) % pps.sps.max_frame_num()
        {
            self.handle_frame_num_gap(&pps.sps, frame_num, timestamp)?;
        }

        let pic =
            self.init_current_pic(slice, &pps.sps, first_field.as_ref().map(|f| &f.0), timestamp)?;
        let ref_pic_lists = if self.backend.keeps_failed_pictures() {
            self.codec.dpb.build_ref_pic_lists_with_nonexisting(&pic)
        } else {
            self.codec.dpb.build_ref_pic_lists(&pic)
        };

        debug!("Decode picture POC {:?}", pic.pic_order_cnt);

        self.backend.start_picture(
            &mut backend_pic,
            &pic,
            pps.sps.as_ref(),
            pps.as_ref(),
            &self.codec.dpb,
            &slice.header,
        )?;

        Ok(CurrentPicState { pic, pps, backend_pic, ref_pic_lists, current_macroblock })
    }

    // Check whether first_mb_in_slice increases monotonically for the current
    // picture as required by the specification.
    fn check_first_mb_in_slice(
        &mut self,
        current_macroblock: &mut CurrentMacroblockTracking,
        slice: &Slice,
    ) {
        match current_macroblock {
            CurrentMacroblockTracking::SeparateColorPlane(current_macroblock) => {
                match current_macroblock.entry(slice.header.colour_plane_id) {
                    Entry::Vacant(current_macroblock) => {
                        current_macroblock.insert(slice.header.first_mb_in_slice);
                    }
                    Entry::Occupied(mut current_macroblock) => {
                        let current_macroblock = current_macroblock.get_mut();
                        if slice.header.first_mb_in_slice >= *current_macroblock {
                            log::trace!("first_mb_in_slice does not increase monotically, expect corrupted output");
                        }
                        *current_macroblock = slice.header.first_mb_in_slice;
                    }
                }
            }
            CurrentMacroblockTracking::NonSeparateColorPlane(current_macroblock) => {
                if slice.header.first_mb_in_slice >= *current_macroblock {
                    log::trace!(
                        "first_mb_in_slice does not increase monotically, expect corrupted output"
                    );
                }
                *current_macroblock = slice.header.first_mb_in_slice;
            }
        }
    }

    /// Handle a slice. Called once per slice NALU.
    fn handle_slice(
        &mut self,
        cur_pic: &mut CurrentPicState<B::Picture>,
        slice: &Slice,
    ) -> Result<(), DecodeError> {
        self.check_first_mb_in_slice(&mut cur_pic.current_macroblock, slice);

        // A slice can technically refer to another PPS.
        let pps =
            self.codec.parser.get_pps(slice.header.pic_parameter_set_id).context("Invalid PPS")?;

        // Make sure that no negotiation is possible mid-picture. How could it?
        // We'd lose the context with the previous slices on it.
        if Self::negotiation_possible(&pps.sps, &self.codec.negotiation_info) {
            return Err(anyhow!("invalid stream: inter-frame renegotiation requested").into());
        }
        cur_pic.pps = Rc::clone(pps);

        let keeps_failed = self.backend.keeps_failed_pictures();
        let is_leading = self.codec.is_leading(&cur_pic.pic);

        let (list0_indices, list1_indices, mut missing_refs) = self
            .codec
            .create_ref_pic_lists(
                &cur_pic.pic,
                &slice.header,
                &cur_pic.ref_pic_lists,
                keeps_failed,
            )
            .map_err(DecodeError::LostReferences)?;

        if !is_leading
            && matches!(slice.header.slice_type, SliceType::P | SliceType::Sp | SliceType::B)
            && self.codec.dpb.entries().iter().any(|entry| {
                let pic = entry.pic.borrow();
                pic.is_ref() && pic.nonexisting
            })
        {
            if !keeps_failed {
                let list0_all_nonexisting = list0_indices
                    .iter()
                    .all(|&i| self.codec.dpb.entries()[i].pic.borrow().nonexisting);
                if list0_all_nonexisting {
                    return Err(DecodeError::LostReferences(anyhow!(
                        "the pictures a gap in frame_num left out are the only references"
                    )));
                }
            } else {
                let all_nonexisting = list0_indices
                    .iter()
                    .chain(&list1_indices)
                    .all(|&i| self.codec.dpb.entries()[i].pic.borrow().nonexisting);
                if all_nonexisting {
                    // Sign 3: lists of a P or B slice (not a leading picture) hold nothing but
                    // inferred frames.
                    let mut marked_any = false;
                    for &i in list0_indices.iter().chain(&list1_indices) {
                        if self.codec.dpb.entries()[i].pic.borrow().nonexisting {
                            self.codec.dpb.mark_lost(i);
                            marked_any = true;
                        }
                    }
                    if !marked_any {
                        // Lists stayed empty (e.g., B slice in POC type 0 when every short-term
                        // reference in the DPB is inferred): mark every inferred reference in the
                        // DPB as lost and report it.
                        let mut inferred_positions = ArrayVec::<usize, 32>::new();
                        for (i, entry) in self.codec.dpb.entries().iter().enumerate() {
                            let pic = entry.pic.borrow();
                            if pic.is_ref() && pic.nonexisting {
                                let _ = inferred_positions.try_push(i);
                            }
                        }
                        for pos in inferred_positions {
                            self.codec.dpb.mark_lost(pos);
                            let frame_num = self.codec.dpb.entries()[pos].pic.borrow().frame_num;
                            H264DecoderState::<B::Handle, B::Picture>::push_missing(
                                &mut missing_refs,
                                MissingRef::Inferred { frame_num },
                            );
                        }
                    }
                }
            }
        }

        if keeps_failed {
            for &i in list0_indices.iter().chain(&list1_indices) {
                let entry = &self.codec.dpb.entries()[i];
                if entry.lost {
                    let frame_num = entry.pic.borrow().frame_num;
                    H264DecoderState::<B::Handle, B::Picture>::push_missing(
                        &mut missing_refs,
                        MissingRef::Inferred { frame_num },
                    );
                }
            }
            if cur_pic.pic.pic_order_cnt_type == 0
                && matches!(slice.header.slice_type, SliceType::B)
            {
                for entry in self.codec.dpb.entries() {
                    if entry.lost {
                        let pic = entry.pic.borrow();
                        if matches!(pic.reference(), Reference::ShortTerm) {
                            H264DecoderState::<B::Handle, B::Picture>::push_missing(
                                &mut missing_refs,
                                MissingRef::Inferred { frame_num: pic.frame_num },
                            );
                        }
                    }
                }
            }
            for which in missing_refs {
                self.backend.missing_reference(&mut cur_pic.backend_pic, which);
            }
        }

        let entries = self.codec.dpb.entries();
        let ref_pic_list0: ArrayVec<_, 32> = list0_indices.iter().map(|&i| &entries[i]).collect();
        let ref_pic_list1: ArrayVec<_, 32> = list1_indices.iter().map(|&i| &entries[i]).collect();

        self.backend.decode_slice(
            &mut cur_pic.backend_pic,
            slice,
            cur_pic.pps.sps.as_ref(),
            cur_pic.pps.as_ref(),
            &ref_pic_list0,
            &ref_pic_list1,
        )?;

        Ok(())
    }

    /// Submits the picture to the accelerator.
    fn submit_picture(&mut self, backend_pic: B::Picture) -> Result<B::Handle, DecodeError> {
        let handle = self.backend.submit_picture(backend_pic)?;

        if self.blocking_mode == BlockingMode::Blocking {
            handle.sync()?;
        }

        Ok(handle)
    }

    /// Decode a slice: start its picture, finishing the one before it, or go on with the current one.
    fn process_slice(
        &mut self,
        timestamp: u64,
        slice: &Slice,
        alloc_cb: &mut dyn FnMut() -> Option<
            <<B as StatelessDecoderBackend>::Handle as DecodedHandle>::Frame,
        >,
    ) -> Result<(), DecodeError> {
        let mut cur_pic = match self.codec.current_pic.take() {
            // No current picture, start a new one.
            None => self.begin_picture(timestamp, slice, alloc_cb)?,
            // We have a current picture but are starting a new field, or first_mb_in_slice
            // indicates that a new picture is starting: finish the current picture and
            // start a new one.
            Some(cur_pic)
                if (self.codec.dpb.interlaced()
                    && matches!(cur_pic.pic.field, Field::Frame)
                    && !cur_pic.pic.is_second_field()
                    && cur_pic.pic.field != slice.header.field())
                    || (slice.header.first_mb_in_slice == 0) =>
            {
                match self.finish_picture(cur_pic) {
                    Ok(()) => (),
                    Err(e @ DecodeError::LostReferences(_)) => return Err(e),
                    // That picture's fault, not this slice's: it is reported once the
                    // slice has started its own picture, which the caller would lose
                    // with it otherwise.
                    Err(fault) => self.codec.finish_fault = Some(fault),
                }
                self.begin_picture(timestamp, slice, alloc_cb)?
            }
            // This slice is part of the current picture.
            Some(cur_pic) => cur_pic,
        };

        match self.handle_slice(&mut cur_pic, slice) {
            Ok(()) => {}
            Err(e @ DecodeError::BackendError(_)) => return Err(e),
            Err(err) if self.backend.keeps_failed_pictures() => {
                self.backend.fail_picture(&mut cur_pic.backend_pic, &err.to_string());
                self.codec.skip_slices = true;
                self.codec.current_pic = Some(cur_pic);
                return Ok(());
            }
            Err(err) => return Err(err),
        }
        self.codec.current_pic = Some(cur_pic);

        Ok(())
    }

    fn process_nalu(
        &mut self,
        timestamp: u64,
        nalu: Nalu,
        alloc_cb: &mut dyn FnMut() -> Option<
            <<B as StatelessDecoderBackend>::Handle as DecodedHandle>::Frame,
        >,
    ) -> Result<(), DecodeError> {
        match nalu.header.type_ {
            NaluType::Sps => {
                self.codec
                    .parser
                    .parse_sps(&nalu)
                    .map_err(|err| DecodeError::ParseFrameError(err))?;
            }
            NaluType::Pps => {
                let sps_id = Parser::pps_sps_id(&nalu).map_err(DecodeError::ParseFrameError)?;
                if self.codec.parser.get_sps(sps_id).is_none()
                    && self.codec.subset_spses & (1 << sps_id) != 0
                {
                    // A PPS of a view other than the base one: it names a subset
                    // SPS, and no SPS of that id has come.
                    debug!("Skipping the PPS of a non-base view (subset SPS {})", sps_id);
                } else {
                    self.codec.parser.parse_pps(&nalu).map_err(DecodeError::ParseFrameError)?;
                }
            }
            NaluType::SubsetSps => {
                let sps_id = Parser::subset_sps_id(&nalu).map_err(DecodeError::ParseFrameError)?;
                self.codec.subset_spses |= 1 << sps_id;
            }
            // A slice extension (type 20) codes a view other than the base one:
            // the decoder decodes the base view and skips it, with the prefix
            // NAL units (14) of the base view's slices, below, as FFmpeg's H.264
            // decoder skips all three. Its slices are those of types 1 to 5.
            NaluType::Slice
            | NaluType::SliceDpa
            | NaluType::SliceDpb
            | NaluType::SliceDpc
            | NaluType::SliceIdr => {
                let nal_ref_idc = nalu.header.ref_idc;
                // `first_mb_in_slice`, first in a slice's header, is 0 where its first bit is set.
                let continues_picture = nalu.as_ref().get(1).is_some_and(|byte| byte & 0x80 == 0);
                let slice = match self.codec.parser.parse_slice_header(nalu) {
                    Ok(slice) => slice,
                    Err(err) => {
                        if self.backend.keeps_failed_pictures() {
                            if continues_picture && !self.codec.skip_slices {
                                if let Some(cur_pic) = self.codec.current_pic.as_mut() {
                                    self.backend.fail_picture(&mut cur_pic.backend_pic, &err);
                                    self.codec.skip_slices = true;
                                    return Ok(());
                                }
                            }
                            if continues_picture && self.codec.skip_slices {
                                return Ok(());
                            }
                            self.codec.lose_picture(nal_ref_idc);
                            return Err(DecodeError::LostReferences(anyhow!(err)));
                        }
                        if continues_picture && !self.codec.skip_slices {
                            self.codec.current_pic = None;
                        }
                        self.codec.lose_picture(nal_ref_idc);
                        return Err(DecodeError::ParseFrameError(err));
                    }
                };
                if slice.header.first_mb_in_slice == 0 {
                    self.codec.skip_slices = false;
                } else if self.codec.skip_slices {
                    debug!("Skipping a slice of a picture that is not decoded");
                    return Ok(());
                } else if self.codec.current_pic.is_none() {
                    debug!(
                        "Skipping a continuation slice (first_mb_in_slice={}) with no picture in progress",
                        slice.header.first_mb_in_slice
                    );
                    self.codec.lose_picture(nal_ref_idc);
                    return Err(DecodeError::LostReferences(anyhow!(
                        "slice with first_mb_in_slice {} has no picture in progress",
                        slice.header.first_mb_in_slice
                    )));
                }
                self.process_slice(timestamp, &slice, alloc_cb).inspect_err(|e| {
                    // Short of buffers or events, the slice comes again.
                    if !matches!(
                        e,
                        DecodeError::NotEnoughOutputBuffers(_) | DecodeError::CheckEvents
                    ) {
                        self.codec.lose_picture(nal_ref_idc);
                    }
                })?;
            }
            other => {
                debug!("Unsupported NAL unit type {:?}", other,);
            }
        }

        Ok(())
    }
}

impl<B> StatelessVideoDecoder for StatelessDecoder<H264, B>
where
    B: StatelessH264DecoderBackend,
    B::Handle: Clone + 'static,
{
    type Handle = B::Handle;

    fn decode(
        &mut self,
        timestamp: u64,
        bitstream: &[u8],
        alloc_cb: &mut dyn FnMut() -> Option<
            <<B as StatelessDecoderBackend>::Handle as DecodedHandle>::Frame,
        >,
    ) -> Result<usize, DecodeError> {
        self.wait_for_drc_flush()?;

        let mut cursor = Cursor::new(bitstream);
        let nalu = Nalu::next(&mut cursor).map_err(|err| DecodeError::ParseFrameError(err))?;

        if nalu.header.type_ == NaluType::Sps {
            let sps = self
                .codec
                .parser
                .parse_sps(&nalu)
                .map_err(|err| DecodeError::ParseFrameError(err))?
                .clone();

            if Self::negotiation_possible(&sps, &self.codec.negotiation_info)
                && matches!(self.decoding_state, DecodingState::Decoding)
            {
                // DRC occurs when an SPS packet is received that indicates an IDR,
                // the format is different, and the decoder is already decoding frames.
                self.flush()?;
                self.decoding_state = DecodingState::FlushingForDRC;
                // Start signaling the awaiting format event to process a format change.
                self.awaiting_format_event.write(1).unwrap();
                return Err(DecodeError::CheckEvents);
            }

            if matches!(self.decoding_state, DecodingState::AwaitingStreamInfo) {
                // If more SPS come along we will renegotiate in begin_picture().
                self.renegotiate_if_needed(&sps)?;
            } else if matches!(self.decoding_state, DecodingState::Reset) {
                // We can resume decoding since the decoding parameters have not changed.
                self.decoding_state = DecodingState::Decoding;
            }
        } else if matches!(self.decoding_state, DecodingState::Reset) {
            let mut cursor = Cursor::new(bitstream);

            while let Ok(nalu) = Nalu::next(&mut cursor) {
                // In the Reset state we can resume decoding from any key frame.
                if matches!(nalu.header.type_, NaluType::SliceIdr) {
                    self.decoding_state = DecodingState::Decoding;
                    break;
                }
            }
        }

        let nalu_len = nalu.offset + nalu.size;

        match &mut self.decoding_state {
            // Process parameter sets, but skip input until we get information
            // from the stream.
            DecodingState::AwaitingStreamInfo | DecodingState::Reset => {
                if matches!(nalu.header.type_, NaluType::Pps | NaluType::SubsetSps) {
                    self.process_nalu(timestamp, nalu, alloc_cb)?;
                }
            }
            // Ask the client to confirm the format before we can process this.
            DecodingState::FlushingForDRC | DecodingState::AwaitingFormat(_) => {
                return Err(DecodeError::CheckEvents)
            }
            DecodingState::Decoding => {
                let processed = self.process_nalu(timestamp, nalu, alloc_cb);
                match (processed, self.codec.finish_fault.take()) {
                    (processed, None) => processed?,
                    // The slice comes again, and the fault is reported then.
                    (
                        Err(
                            e @ (DecodeError::NotEnoughOutputBuffers(_) | DecodeError::CheckEvents),
                        ),
                        fault,
                    ) => {
                        self.codec.finish_fault = fault;
                        return Err(e);
                    }
                    (processed, Some(fault)) => {
                        if let Err(e) = processed {
                            debug!("the picture after a failed one fails too: {e:#}");
                        }
                        return Err(fault);
                    }
                }
            }
        }

        Ok(nalu_len)
    }

    fn flush(&mut self) -> Result<(), DecodeError> {
        let drained = self.drain();
        self.codec.reference_failed = false;
        self.codec.skip_slices = false;
        self.codec.finish_fault = None;
        self.codec.prev_ref_pic_info.restart_order_count();
        self.codec.prev_pic_info.restart_order_count();
        self.codec.entry_pic_order_cnt = None;
        self.codec.dpb.rule.restart();
        self.decoding_state = DecodingState::Reset;

        drained
    }

    fn finish_access_unit(&mut self) -> Result<(), DecodeError> {
        if !matches!(self.decoding_state, DecodingState::Decoding) {
            return Ok(());
        }
        self.codec.skip_slices = false;
        if let Some(cur_pic) = self.codec.current_pic.take() {
            self.finish_picture(cur_pic)?;
        }
        // What the client said since the last picture was finished can be enough for others.
        self.codec.dpb.output_ready(&mut self.ready_queue);

        Ok(())
    }

    fn set_output_order(&mut self, order: OutputOrder) {
        self.codec.dpb.set_output_order(order);
    }

    fn keep_parameter_set(&mut self, unit: &[u8]) -> Result<(), DecodeError> {
        let nalu = Nalu::next(&mut Cursor::new(unit)).map_err(DecodeError::ParseFrameError)?;
        if matches!(nalu.header.type_, NaluType::Sps | NaluType::Pps | NaluType::SubsetSps) {
            self.process_nalu(0, nalu, &mut || None)?;
        }
        Ok(())
    }

    fn begin_at_next_unit(&mut self) {
        if matches!(self.decoding_state, DecodingState::AwaitingStreamInfo | DecodingState::Reset) {
            self.decoding_state = DecodingState::Decoding;
        }
    }

    fn next_event(&mut self) -> Option<DecoderEvent<B::Handle>> {
        let event = self.query_next_event(|decoder, sps| {
            // Apply the SPS settings to the decoder so we don't enter the AwaitingFormat state
            // on the next decode() call.
            decoder.apply_sps(sps);
        });
        if matches!(event, Some(DecoderEvent::FormatChanged)) {
            // The unit that changed the format comes again. Where it is a slice, its picture is
            // the one decoding starts at, IDR picture or not.
            self.decoding_state = DecodingState::Decoding;
        }
        event
    }

    fn stream_info(&self) -> Option<&StreamInfo> {
        self.backend.stream_info()
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn poll_fd(&self) -> BorrowedFd {
        self.epoll_fd.0.as_fd()
    }
}
