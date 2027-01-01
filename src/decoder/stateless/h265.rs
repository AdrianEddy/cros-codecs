// Copyright 2023 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#[cfg(test)]
mod empty_ref_pic_set_tests;
#[cfg(test)]
mod faults_at_an_entry_tests;
#[cfg(test)]
pub(super) mod forget_stream_tests;
#[cfg(test)]
mod format_change_tests;
#[cfg(test)]
mod layer_tests;
#[cfg(test)]
mod negotiation_tests;
#[cfg(test)]
mod pic_order_cnt_tests;
#[cfg(test)]
mod pps_parse_error_tests;
#[cfg(test)]
mod rasl_allocation_tests;
#[cfg(test)]
mod ref_pic_list_tests;
#[cfg(test)]
mod ref_pic_set_tests;
#[cfg(test)]
mod released_picture_tests;
#[cfg(feature = "vaapi")]
mod vaapi;

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::io::Cursor;
#[cfg(any(target_os = "linux", target_os = "android"))]
use std::os::fd::AsFd;
#[cfg(any(target_os = "linux", target_os = "android"))]
use std::os::fd::BorrowedFd;
use std::rc::Rc;

use anyhow::anyhow;
use anyhow::Context;

use crate::codec::h265::dpb::Dpb;
use crate::codec::h265::dpb::DpbEntry;
use crate::codec::h265::parser::Nalu;
use crate::codec::h265::parser::NaluType;
use crate::codec::h265::parser::Parser;
use crate::codec::h265::parser::Pps;
use crate::codec::h265::parser::ShortTermRefPicSet;
use crate::codec::h265::parser::Slice;
use crate::codec::h265::parser::SliceHeader;
use crate::codec::h265::parser::Sps;
use crate::codec::h265::parser::MAX_PPS_COUNT;
use crate::codec::h265::picture::PictureData;
use crate::codec::h265::picture::Reference;
use crate::codec::output_order::OutputOrder;
use crate::decoder::stateless::DecodeError;
use crate::decoder::stateless::DecodingState;
use crate::decoder::stateless::Faults;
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

const MAX_DPB_SIZE: usize = 16;
/// The most references NumPicTotalCurr may count for one picture (A.4.1 e)). Level 8.5 sets no
/// limit, and is held to that of the others.
const MAX_NUM_PIC_TOTAL_CURR: u32 = 8;

/// Stateless backend methods specific to H.265.
pub trait StatelessH265DecoderBackend:
    StatelessDecoderBackend + StatelessDecoderBackendPicture<H265>
{
    /// Called when a new SPS is parsed.
    fn new_sequence(&mut self, sps: &Sps) -> StatelessBackendResult<()>;

    /// Called when the decoder determines that a frame or field was found.
    fn new_picture(
        &mut self,
        timestamp: u64,
        alloc_cb: &mut dyn FnMut() -> Option<
            <<Self as StatelessDecoderBackend>::Handle as DecodedHandle>::Frame,
        >,
    ) -> NewPictureResult<Self::Picture>;

    /// Called by the decoder for every frame or field found.
    #[allow(clippy::too_many_arguments)]
    fn begin_picture(
        &mut self,
        picture: &mut Self::Picture,
        picture_data: &PictureData,
        sps: &Sps,
        pps: &Pps,
        dpb: &Dpb<Self::Handle>,
        rps: &RefPicSet<Self::Handle>,
        slice: &Slice,
    ) -> StatelessBackendResult<()>;

    /// Called to dispatch a decode operation to the backend.
    #[allow(clippy::too_many_arguments)]
    fn decode_slice(
        &mut self,
        picture: &mut Self::Picture,
        slice: &Slice,
        sps: &Sps,
        pps: &Pps,
        ref_pic_list0: &[Option<RefPicListEntry<Self::Handle>>; 16],
        ref_pic_list1: &[Option<RefPicListEntry<Self::Handle>>; 16],
    ) -> StatelessBackendResult<()>;

    /// Called when the decoder wants the backend to finish the decoding
    /// operations for `picture`. At this point, `decode_slice` has been called
    /// for all slices.
    fn submit_picture(&mut self, picture: Self::Picture) -> StatelessBackendResult<Self::Handle>;

    /// A part of the picture can't be read. Nothing of it will be submitted; `submit_picture`
    /// still follows and returns a failed handle.
    fn fail_picture(&mut self, _picture: &mut Self::Picture, _why: &str) {}
}

/// An entry in the Reference Picture Lists. Unlike H.264, H.265 can use the
/// current picture itself as a reference.
#[derive(Clone)]
pub enum RefPicListEntry<T> {
    CurrentPicture(PictureData),
    DpbEntry(DpbEntry<T>),
}

enum RenegotiationType<'a> {
    CurrentSps,
    NewSps(&'a Sps),
}

/// Keeps track of the last values seen for negotiation purposes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct NegotiationInfo {
    /// The current coded resolution
    coded_resolution: Resolution,
    general_profile_idc: u8,
    bit_depth_luma_minus8: u8,
    bit_depth_chroma_minus8: u8,
    chroma_format_idc: u8,
    /// The colour planes of a 4:4:4 sequence are coded apart
    /// (`ChromaArrayType` 0), at the same `chroma_format_idc`.
    separate_colour_plane_flag: bool,
    /// `sps_max_dec_pic_buffering_minus1[HighestTid]`: the decoded picture
    /// buffer the sequence needs, the current picture included, which a backend
    /// sizes its reference storage by. It changes apart from the level's
    /// `MaxDpbSize`, which sizes this decoder's own DPB.
    max_dec_pic_buffering_minus1: u8,
}

impl From<&Sps> for NegotiationInfo {
    fn from(sps: &Sps) -> Self {
        NegotiationInfo {
            coded_resolution: Resolution { width: sps.width().into(), height: sps.height().into() },
            general_profile_idc: sps.profile_tier_level.general_profile_idc,
            bit_depth_luma_minus8: sps.bit_depth_luma_minus8,
            bit_depth_chroma_minus8: sps.bit_depth_chroma_minus8,
            chroma_format_idc: sps.chroma_format_idc,
            separate_colour_plane_flag: sps.separate_colour_plane_flag,
            // The highest sub-layer's entry is coded whatever
            // `sps_sub_layer_ordering_info_present_flag` says.
            max_dec_pic_buffering_minus1: sps.max_dec_pic_buffering_minus1
                [usize::from(sps.max_sub_layers_minus1)],
        }
    }
}

/// The RefPicSet data, derived once per picture.
#[derive(Clone, Debug)]
pub struct RefPicSet<T> {
    curr_delta_poc_msb_present_flag: [bool; MAX_DPB_SIZE],
    foll_delta_poc_msb_present_flag: [bool; MAX_DPB_SIZE],

    num_poc_st_curr_before: usize,
    num_poc_st_curr_after: usize,
    num_poc_st_foll: usize,
    num_poc_lt_curr: usize,
    num_poc_lt_foll: usize,

    poc_st_curr_before: [i32; MAX_DPB_SIZE],
    poc_st_curr_after: [i32; MAX_DPB_SIZE],
    poc_st_foll: [i32; MAX_DPB_SIZE],
    poc_lt_curr: [i32; MAX_DPB_SIZE],
    poc_lt_foll: [i32; MAX_DPB_SIZE],

    ref_pic_set_lt_curr: [Option<DpbEntry<T>>; MAX_DPB_SIZE],
    ref_pic_set_st_curr_after: [Option<DpbEntry<T>>; MAX_DPB_SIZE],
    ref_pic_set_st_curr_before: [Option<DpbEntry<T>>; MAX_DPB_SIZE],
    ref_pic_set_st_foll: [Option<DpbEntry<T>>; MAX_DPB_SIZE],
    ref_pic_set_lt_foll: [Option<DpbEntry<T>>; MAX_DPB_SIZE],
}

/// Public, read-only accessors over the derived RefPicSet state.
///
/// The RefPicSet is fully derived by the decoder core per spec clause 8.3.2
/// (`curr_delta_poc_msb_present_flag`, the `NumPoc*` counts, the `poc_*`
/// arrays, and the materialized `ref_pic_set_*` DPB-entry arrays). A stateless
/// backend that is NOT a child module of this file (e.g. an out-of-tree Vulkan
/// Video backend) needs these values to fill the Khronos StdVideo H.265
/// picture-info reference index arrays (`RefPicSetStCurrBefore[8]`,
/// `RefPicSetStCurrAfter[8]`, `RefPicSetLtCurr[8]`) with DPB **slot indices**,
/// and the LT MSB-present flags. Re-deriving 8.3.2 backend-side would duplicate
/// ~100 lines of verified spec logic, so the derived state is exposed directly.
///
/// Slices are length `MAX_DPB_SIZE`; only the first `num_poc_*` entries of each
/// array are meaningful (the remainder are `Default`/`None`). Within
/// `0..num_poc_*`, a `ref_pic_set_*` slot may still be `None` when the
/// referenced picture is missing from the DPB ("no reference picture" per
/// clause 8.3.2); in that case the matching `poc_*[i]` entry — and for
/// long-term lists, `curr_delta_poc_msb_present_flag[i]` /
/// `foll_delta_poc_msb_present_flag[i]` — identifies the missing reference.
/// `DpbEntry`'s second tuple field is the backend handle, from which a backend
/// recovers its own DPB slot index.
impl<T> RefPicSet<T> {
    /// `NumPocStCurrBefore` — count of valid `ref_pic_set_st_curr_before` /
    /// `poc_st_curr_before` entries.
    pub fn num_poc_st_curr_before(&self) -> usize {
        self.num_poc_st_curr_before
    }
    /// `NumPocStCurrAfter` — count of valid `ref_pic_set_st_curr_after` /
    /// `poc_st_curr_after` entries.
    pub fn num_poc_st_curr_after(&self) -> usize {
        self.num_poc_st_curr_after
    }
    /// `NumPocStFoll` — count of valid `ref_pic_set_st_foll` / `poc_st_foll`
    /// entries.
    pub fn num_poc_st_foll(&self) -> usize {
        self.num_poc_st_foll
    }
    /// `NumPocLtCurr` — count of valid `ref_pic_set_lt_curr` / `poc_lt_curr`
    /// entries.
    pub fn num_poc_lt_curr(&self) -> usize {
        self.num_poc_lt_curr
    }
    /// `NumPocLtFoll` — count of valid `ref_pic_set_lt_foll` / `poc_lt_foll`
    /// entries.
    pub fn num_poc_lt_foll(&self) -> usize {
        self.num_poc_lt_foll
    }

    /// `PocStCurrBefore` — `PicOrderCnt` values; first `num_poc_st_curr_before`
    /// valid.
    pub fn poc_st_curr_before(&self) -> &[i32] {
        &self.poc_st_curr_before
    }
    /// `PocStCurrAfter` — `PicOrderCnt` values; first `num_poc_st_curr_after`
    /// valid.
    pub fn poc_st_curr_after(&self) -> &[i32] {
        &self.poc_st_curr_after
    }
    /// `PocStFoll` — `PicOrderCnt` values; first `num_poc_st_foll` valid.
    pub fn poc_st_foll(&self) -> &[i32] {
        &self.poc_st_foll
    }
    /// `PocLtCurr` — `PicOrderCnt` values; first `num_poc_lt_curr` valid.
    pub fn poc_lt_curr(&self) -> &[i32] {
        &self.poc_lt_curr
    }
    /// `PocLtFoll` — `PicOrderCnt` values; first `num_poc_lt_foll` valid.
    pub fn poc_lt_foll(&self) -> &[i32] {
        &self.poc_lt_foll
    }

    /// `RefPicSetStCurrBefore` — DPB entries for the first
    /// `num_poc_st_curr_before` positions; an entry is `None` when that
    /// reference is missing from the DPB, in which case `poc_st_curr_before[i]`
    /// identifies the missing POC.
    pub fn ref_pic_set_st_curr_before(&self) -> &[Option<DpbEntry<T>>] {
        &self.ref_pic_set_st_curr_before
    }
    /// `RefPicSetStCurrAfter` — DPB entries for the first
    /// `num_poc_st_curr_after` positions; an entry is `None` when that
    /// reference is missing from the DPB, in which case `poc_st_curr_after[i]`
    /// identifies the missing POC.
    pub fn ref_pic_set_st_curr_after(&self) -> &[Option<DpbEntry<T>>] {
        &self.ref_pic_set_st_curr_after
    }
    /// `RefPicSetStFoll` — DPB entries for the first `num_poc_st_foll`
    /// positions; an entry is `None` when that reference is missing from the
    /// DPB, in which case `poc_st_foll[i]` identifies the missing POC.
    pub fn ref_pic_set_st_foll(&self) -> &[Option<DpbEntry<T>>] {
        &self.ref_pic_set_st_foll
    }
    /// `RefPicSetLtCurr` — DPB entries for the first `num_poc_lt_curr`
    /// positions; an entry is `None` when that reference is missing from the
    /// DPB, in which case `poc_lt_curr[i]` and
    /// `curr_delta_poc_msb_present_flag[i]` identify the missing reference.
    pub fn ref_pic_set_lt_curr(&self) -> &[Option<DpbEntry<T>>] {
        &self.ref_pic_set_lt_curr
    }
    /// `RefPicSetLtFoll` — DPB entries for the first `num_poc_lt_foll`
    /// positions; an entry is `None` when that reference is missing from the
    /// DPB, in which case `poc_lt_foll[i]` and
    /// `foll_delta_poc_msb_present_flag[i]` identify the missing reference.
    pub fn ref_pic_set_lt_foll(&self) -> &[Option<DpbEntry<T>>] {
        &self.ref_pic_set_lt_foll
    }

    /// `CurrDeltaPocMsbPresentFlag` — per long-term reference of the **current**
    /// picture, whether `delta_poc_msb_cycle_lt` was present (StdVideo H.265
    /// `delta_poc_msb_present_flag`). Indexed like the LT reference lists.
    pub fn curr_delta_poc_msb_present_flag(&self) -> &[bool] {
        &self.curr_delta_poc_msb_present_flag
    }
    /// `FollDeltaPocMsbPresentFlag` — the follow-set twin of
    /// [`Self::curr_delta_poc_msb_present_flag`].
    pub fn foll_delta_poc_msb_present_flag(&self) -> &[bool] {
        &self.foll_delta_poc_msb_present_flag
    }
}

impl<T> RefPicSet<T>
where
    T: Clone,
{
    // See 8.3.4.
    // Builds the reference picture list for `hdr` for P and B slices.
    fn build_ref_pic_lists(
        &self,
        hdr: &SliceHeader,
        pps: &Pps,
        cur_pic: &PictureData,
    ) -> anyhow::Result<ReferencePicLists<T>> {
        let mut ref_pic_lists = ReferencePicLists::default();

        // I slices do not use inter prediction.
        if !hdr.type_.is_p() && !hdr.type_.is_b() {
            return Ok(ref_pic_lists);
        }

        // 8.3.2 forbids NumPicTotalCurr 0 for a P or B slice. Equations 8-8 and
        // 8-10 go over these references until the lists are full, so with none
        // of them neither loop below would end.
        if self.num_poc_st_curr_before == 0
            && self.num_poc_st_curr_after == 0
            && self.num_poc_lt_curr == 0
            && !pps.scc_extension.curr_pic_ref_enabled_flag
        {
            anyhow::bail!("invalid stream: {:?} slice with no current reference picture", hdr.type_);
        }

        // With at most 15 active entries, this also bounds the temporary lists
        // below: the current picture, the one entry equations 8-8 and 8-10 may
        // write past NumRpsCurrTempList0/1, is then at index 15 at most.
        if hdr.num_pic_total_curr > MAX_NUM_PIC_TOTAL_CURR {
            anyhow::bail!(
                "invalid stream: NumPicTotalCurr {} is over {MAX_NUM_PIC_TOTAL_CURR}",
                hdr.num_pic_total_curr
            );
        }

        let rplm = &hdr.ref_pic_list_modification;

        let num_rps_curr_temp_list0 =
            std::cmp::max(u32::from(hdr.num_ref_idx_l0_active_minus1) + 1, hdr.num_pic_total_curr);

        // This could be simplified using a Vec, but lets not change the
        // algorithm from the spec too much.
        let mut ref_pic_list_temp0: [Option<RefPicListEntry<T>>; MAX_DPB_SIZE] = Default::default();

        // Equation 8-8
        let mut r_idx = 0;
        while r_idx < num_rps_curr_temp_list0 {
            let mut i = 0;
            while i < self.num_poc_st_curr_before && r_idx < num_rps_curr_temp_list0 {
                ref_pic_list_temp0[r_idx as usize] =
                    self.ref_pic_set_st_curr_before[i].clone().map(RefPicListEntry::DpbEntry);

                i += 1;
                r_idx += 1;
            }

            let mut i = 0;
            while i < self.num_poc_st_curr_after && r_idx < num_rps_curr_temp_list0 {
                ref_pic_list_temp0[r_idx as usize] =
                    self.ref_pic_set_st_curr_after[i].clone().map(RefPicListEntry::DpbEntry);

                i += 1;
                r_idx += 1;
            }

            let mut i = 0;
            while i < self.num_poc_lt_curr && r_idx < num_rps_curr_temp_list0 {
                ref_pic_list_temp0[r_idx as usize] =
                    self.ref_pic_set_lt_curr[i].clone().map(RefPicListEntry::DpbEntry);

                i += 1;
                r_idx += 1;
            }

            if pps.scc_extension.curr_pic_ref_enabled_flag {
                ref_pic_list_temp0[r_idx as usize] =
                    Some(RefPicListEntry::CurrentPicture(cur_pic.clone()));

                r_idx += 1;
            }
        }

        // Equation 8-9
        for r_idx in 0..=usize::from(hdr.num_ref_idx_l0_active_minus1) {
            let entry = if rplm.ref_pic_list_modification_flag_l0 {
                let idx = rplm.list_entry_l0[r_idx];
                ref_pic_list_temp0[idx as usize].clone()
            } else {
                ref_pic_list_temp0[r_idx].clone()
            };

            ref_pic_lists.ref_pic_list0[r_idx] = entry;
        }

        if pps.scc_extension.curr_pic_ref_enabled_flag
            && !rplm.ref_pic_list_modification_flag_l0
            && num_rps_curr_temp_list0 > (u32::from(hdr.num_ref_idx_l0_active_minus1) + 1)
        {
            ref_pic_lists.ref_pic_list0[usize::from(hdr.num_ref_idx_l0_active_minus1)] =
                Some(RefPicListEntry::CurrentPicture(cur_pic.clone()));
        }

        if hdr.type_.is_b() {
            let mut ref_pic_list_temp1: [Option<RefPicListEntry<T>>; MAX_DPB_SIZE] =
                Default::default();

            let num_rps_curr_temp_list1 = std::cmp::max(
                u32::from(hdr.num_ref_idx_l1_active_minus1) + 1,
                hdr.num_pic_total_curr,
            );

            // Equation 8-10
            let mut r_idx = 0;
            while r_idx < num_rps_curr_temp_list1 {
                let mut i = 0;
                while i < self.num_poc_st_curr_after && r_idx < num_rps_curr_temp_list1 {
                    ref_pic_list_temp1[r_idx as usize] =
                        self.ref_pic_set_st_curr_after[i].clone().map(RefPicListEntry::DpbEntry);
                    i += 1;
                    r_idx += 1;
                }

                let mut i = 0;
                while i < self.num_poc_st_curr_before && r_idx < num_rps_curr_temp_list1 {
                    ref_pic_list_temp1[r_idx as usize] =
                        self.ref_pic_set_st_curr_before[i].clone().map(RefPicListEntry::DpbEntry);
                    i += 1;
                    r_idx += 1;
                }

                let mut i = 0;
                while i < self.num_poc_lt_curr && r_idx < num_rps_curr_temp_list1 {
                    ref_pic_list_temp1[r_idx as usize] =
                        self.ref_pic_set_lt_curr[i].clone().map(RefPicListEntry::DpbEntry);
                    i += 1;
                    r_idx += 1;
                }

                if pps.scc_extension.curr_pic_ref_enabled_flag {
                    ref_pic_list_temp1[r_idx as usize] =
                        Some(RefPicListEntry::CurrentPicture(cur_pic.clone()));

                    r_idx += 1;
                }
            }

            // Equation 8-11
            for r_idx in 0..=usize::from(hdr.num_ref_idx_l1_active_minus1) {
                let entry = if rplm.ref_pic_list_modification_flag_l1 {
                    let idx = rplm.list_entry_l1[r_idx];
                    ref_pic_list_temp1[idx as usize].clone()
                } else {
                    ref_pic_list_temp1[r_idx].clone()
                };

                ref_pic_lists.ref_pic_list1[r_idx] = entry;
            }
        }

        Ok(ref_pic_lists)
    }
}

impl<T: Clone> Default for RefPicSet<T> {
    fn default() -> Self {
        Self {
            curr_delta_poc_msb_present_flag: Default::default(),
            foll_delta_poc_msb_present_flag: Default::default(),
            num_poc_st_curr_before: Default::default(),
            num_poc_st_curr_after: Default::default(),
            num_poc_st_foll: Default::default(),
            num_poc_lt_curr: Default::default(),
            num_poc_lt_foll: Default::default(),
            poc_st_curr_before: Default::default(),
            poc_st_curr_after: Default::default(),
            poc_st_foll: Default::default(),
            poc_lt_curr: Default::default(),
            poc_lt_foll: Default::default(),
            ref_pic_set_lt_curr: Default::default(),
            ref_pic_set_st_curr_after: Default::default(),
            ref_pic_set_st_curr_before: Default::default(),
            ref_pic_set_st_foll: Default::default(),
            ref_pic_set_lt_foll: Default::default(),
        }
    }
}

/// State of the picture being currently decoded.
///
/// Stored between calls to [`StatelessDecoder::handle_slice`] that belong to the same picture.
struct CurrentPicState<H: DecodedHandle, P> {
    /// Data for the current picture as extracted from the stream.
    pic: PictureData,
    /// Backend-specific data for that picture.
    backend_pic: P,
    /// List of reference pictures, used once per slice.
    ref_pic_lists: ReferencePicLists<H>,
}

/// All the reference picture lists used to decode a stream.
struct ReferencePicLists<T> {
    /// Reference picture list 0 for P and B slices. Retains the same meaning as
    /// in the specification. Points into the pictures stored in the DPB.
    /// Derived once per slice.
    ref_pic_list0: [Option<RefPicListEntry<T>>; MAX_DPB_SIZE],
    /// Reference picture list 1 for B slices. Retains the same meaning as in
    /// the specification. Points into the pictures stored in the DPB. Derived
    /// once per slice.
    ref_pic_list1: [Option<RefPicListEntry<T>>; MAX_DPB_SIZE],
}

impl<T> Default for ReferencePicLists<T> {
    fn default() -> Self {
        Self { ref_pic_list0: Default::default(), ref_pic_list1: Default::default() }
    }
}

/// Maximum total bytes retained across all deferred PPS NAL units awaiting their SPS.
const MAX_PENDING_PPS_BYTES: usize = 64 * 1024;

/// Bounded 64-slot table of deferred PPS NAL units keyed by `pic_parameter_set_id`.
#[derive(Default)]
struct PendingPpsTable {
    entries: BTreeMap<u8, (u8, Nalu<'static>)>,
    total_bytes: usize,
}

impl PendingPpsTable {
    fn insert(&mut self, pps_id: u8, sps_id: u8, nalu: Nalu<'_>) -> Result<(), String> {
        if usize::from(pps_id) >= MAX_PPS_COUNT {
            return Err(format!("Invalid pic_parameter_set_id {pps_id}"));
        }
        let new_bytes = nalu.data.len();
        let existing_bytes = self.entries.get(&pps_id).map_or(0, |(_, existing)| existing.data.len());
        let next_total =
            self.total_bytes.saturating_sub(existing_bytes).checked_add(new_bytes);
        if next_total.is_none_or(|total| total > MAX_PENDING_PPS_BYTES) {
            self.remove(pps_id);
            return Err(format!(
                "Deferred PPS buffer budget ({MAX_PENDING_PPS_BYTES} bytes) exceeded"
            ));
        }
        self.entries.insert(pps_id, (sps_id, nalu.into_owned()));
        self.total_bytes = next_total.unwrap();
        Ok(())
    }

    fn remove(&mut self, pps_id: u8) {
        if let Some((_, removed)) = self.entries.remove(&pps_id) {
            self.total_bytes = self.total_bytes.saturating_sub(removed.data.len());
        }
    }

    fn take_for_sps(&mut self, sps_id: u8) -> Vec<Nalu<'static>> {
        if self.entries.is_empty() {
            return Vec::new();
        }
        let matching_ids: Vec<u8> = self
            .entries
            .iter()
            .filter_map(|(&pps_id, (entry_sps_id, _))| (*entry_sps_id == sps_id).then_some(pps_id))
            .collect();
        let mut taken = Vec::with_capacity(matching_ids.len());
        for pps_id in matching_ids {
            if let Some((_, nalu)) = self.entries.remove(&pps_id) {
                self.total_bytes = self.total_bytes.saturating_sub(nalu.data.len());
                taken.push(nalu);
            }
        }
        taken
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.total_bytes = 0;
    }
}

pub struct H265DecoderState<H: DecodedHandle, P> {
    /// A parser to extract bitstream metadata
    parser: Parser,

    /// Keeps track of the last values seen for negotiation purposes.
    negotiation_info: NegotiationInfo,
    /// The set of reference pictures.
    rps: RefPicSet<H>,

    /// The decoded picture buffer
    dpb: Dpb<H>,

    /// The current active SPS id.
    cur_sps_id: u8,
    /// The SPS of the last picture begun. The parser can hold another one under its id by the time
    /// that picture is finished.
    active_sps: Option<Rc<Sps>>,

    /// Used to identify first picture in decoding order or first picture that
    /// follows an EOS NALU.
    first_picture_after_eos: bool,

    /// Whether this is the first picture in the bitstream in decoding order.
    first_picture_in_bitstream: bool,
    // Same as PrevTid0Pic in the specification.
    prev_tid_0_pic: Option<PictureData>,

    /// A H.265 syntax element.
    max_pic_order_cnt_lsb: i32,
    /// The value of NoRaslOutputFlag for the last IRAP picture.
    irap_no_rasl_output_flag: bool,

    /// We keep track of the last independent header so we can copy that into
    /// dependent slices.
    last_independent_slice_header: Option<SliceHeader>,

    /// The picture currently being decoded. We need to preserve it between
    /// calls to `decode` because multiple slices will be processed in different
    /// calls to `decode`.
    current_pic: Option<CurrentPicState<H, P>>,

    /// Skip trailing slice segments (`first_slice_segment_in_pic_flag == 0`) until the next
    /// picture begins (after a dropped RASL picture, a failed slice, or a stray continuation).
    skip_slices: bool,

    faults: Faults,

    pending_pps: PendingPpsTable,
}

impl<H, P> Default for H265DecoderState<H, P>
where
    H: DecodedHandle + Clone,
{
    fn default() -> Self {
        H265DecoderState {
            parser: Default::default(),
            negotiation_info: Default::default(),
            rps: Default::default(),
            dpb: Default::default(),
            cur_sps_id: Default::default(),
            active_sps: None,
            first_picture_after_eos: true,
            first_picture_in_bitstream: true,
            prev_tid_0_pic: Default::default(),
            max_pic_order_cnt_lsb: Default::default(),
            irap_no_rasl_output_flag: Default::default(),
            last_independent_slice_header: Default::default(),
            current_pic: Default::default(),
            skip_slices: false,
            faults: Default::default(),
            pending_pps: Default::default(),
        }
    }
}

/// [`StatelessCodec`] structure to use in order to create a H.265 stateless decoder.
///
/// # Accepted input
///
/// A decoder using this codec processes exactly one NAL unit of input per call to
/// [`StatelessDecoder::decode`], and returns the number of bytes until the end of this NAL unit.
/// This makes it possible to call [`Decode`](StatelessDecoder::decode) repeatedly on some unsplit
/// Annex B stream and shrinking it by the number of bytes processed after each call, until the
/// stream ends up being empty.
///
/// Only the base layer is decoded: the NAL units of the other layers of a multilayer stream
/// (MV-HEVC's other views, an alpha layer) are processed by dropping them.
///
/// A call returns one error. If there is another one, the next call returns it, but none is left after
/// a flush.
pub struct H265;

impl StatelessCodec for H265 {
    type FormatInfo = Sps;
    type DecoderState<H: DecodedHandle, P> = H265DecoderState<H, P>;
}

impl<B> StatelessDecoder<H265, B>
where
    B: StatelessH265DecoderBackend,
    B::Handle: Clone,
{
    /// Whether the stream parameters have changed, indicating that a negotiation window has opened.
    fn negotiation_possible(
        sps: &Sps,
        dpb: &Dpb<B::Handle>,
        old_negotiation_info: &NegotiationInfo,
    ) -> bool {
        let negotiation_info = NegotiationInfo::from(sps);
        let max_dpb_size = std::cmp::min(sps.max_dpb_size(), 16);
        let prev_max_dpb_size = dpb.max_num_pics();

        *old_negotiation_info != negotiation_info || prev_max_dpb_size != max_dpb_size
    }

    /// Apply the parameters of `sps` to the decoder.
    fn apply_sps(&mut self, sps: &Sps) -> anyhow::Result<()> {
        self.drain();
        self.codec.negotiation_info = NegotiationInfo::from(sps);

        let max_dpb_size = std::cmp::min(sps.max_dpb_size(), 16);
        self.codec.dpb.set_max_num_pics(max_dpb_size);
        self.coded_resolution =
            Resolution { width: u32::from(sps.width()), height: u32::from(sps.height()) };
        Ok(())
    }

    // See 8.3.2, Note 2.
    fn st_ref_pic_set<'a>(hdr: &'a SliceHeader, sps: &'a Sps) -> &'a ShortTermRefPicSet {
        if hdr.curr_rps_idx == sps.num_short_term_ref_pic_sets {
            &hdr.short_term_ref_pic_set
        } else {
            &sps.short_term_ref_pic_set[usize::from(hdr.curr_rps_idx)]
        }
    }

    // See 8.3.2.
    fn decode_rps(
        &mut self,
        slice: &Slice,
        sps: &Sps,
        cur_pic: &PictureData,
    ) -> anyhow::Result<()> {
        let hdr = &slice.header;

        if cur_pic.nalu_type.is_irap() && cur_pic.no_rasl_output_flag {
            self.codec.dpb.mark_all_as_unused_for_ref();
        }

        if slice.nalu.header.type_.is_idr() {
            self.codec.rps.poc_st_curr_before = Default::default();
            self.codec.rps.poc_st_curr_after = Default::default();
            self.codec.rps.poc_st_foll = Default::default();
            self.codec.rps.poc_lt_curr = Default::default();
            self.codec.rps.poc_lt_foll = Default::default();

            self.codec.rps.num_poc_st_curr_before = 0;
            self.codec.rps.num_poc_st_curr_after = 0;
            self.codec.rps.num_poc_st_foll = 0;
            self.codec.rps.num_poc_lt_curr = 0;
            self.codec.rps.num_poc_lt_foll = 0;
        } else {
            // Equation 8-5, in a type wider than the 32 bits its results have.
            let pic_order_cnt_val = i64::from(cur_pic.pic_order_cnt_val);
            let short_term_poc = |delta_poc: i32| {
                let poc = pic_order_cnt_val + i64::from(delta_poc);
                i32::try_from(poc).map_err(|_| {
                    anyhow!("invalid stream: short-term reference POC {poc} is out of range")
                })
            };

            let curr_st_rps = Self::st_ref_pic_set(hdr, sps);
            let mut j = 0;
            let mut k = 0;
            for i in 0..usize::from(curr_st_rps.num_negative_pics) {
                let poc = short_term_poc(curr_st_rps.delta_poc_s0[i])?;

                if curr_st_rps.used_by_curr_pic_s0[i] {
                    self.codec.rps.poc_st_curr_before[j] = poc;
                    j += 1;
                } else {
                    self.codec.rps.poc_st_foll[k] = poc;
                    k += 1;
                }
            }

            self.codec.rps.num_poc_st_curr_before = j as _;

            let mut j = 0;
            for i in 0..usize::from(curr_st_rps.num_positive_pics) {
                let poc = short_term_poc(curr_st_rps.delta_poc_s1[i])?;

                if curr_st_rps.used_by_curr_pic_s1[i] {
                    self.codec.rps.poc_st_curr_after[j] = poc;
                    j += 1;
                } else {
                    self.codec.rps.poc_st_foll[k] = poc;
                    k += 1;
                }
            }

            self.codec.rps.num_poc_st_curr_after = j as _;
            self.codec.rps.num_poc_st_foll = k as _;

            let mut j = 0;
            let mut k = 0;
            for i in 0..usize::from(hdr.num_long_term_sps + hdr.num_long_term_pics) {
                // Equation 8-5, in a type wider than the 32 bits its result has.
                let mut poc_lt = i64::from(hdr.poc_lsb_lt[i]);
                if hdr.delta_poc_msb_present_flag[i] {
                    let pic_order_cnt_val = i64::from(cur_pic.pic_order_cnt_val);
                    let max_pic_order_cnt_lsb = i64::from(self.codec.max_pic_order_cnt_lsb);

                    poc_lt += pic_order_cnt_val
                        - i64::from(hdr.delta_poc_msb_cycle_lt[i]) * max_pic_order_cnt_lsb
                        - (pic_order_cnt_val & (max_pic_order_cnt_lsb - 1));
                }
                let poc_lt = i32::try_from(poc_lt).map_err(|_| {
                    anyhow!("invalid stream: long-term reference POC {poc_lt} is out of range")
                })?;

                if hdr.used_by_curr_pic_lt[i] {
                    self.codec.rps.poc_lt_curr[j] = poc_lt;
                    self.codec.rps.curr_delta_poc_msb_present_flag[j] =
                        hdr.delta_poc_msb_present_flag[i];
                    j += 1;
                } else {
                    self.codec.rps.poc_lt_foll[k] = poc_lt;
                    self.codec.rps.foll_delta_poc_msb_present_flag[k] =
                        hdr.delta_poc_msb_present_flag[i];
                    k += 1;
                }
            }

            self.codec.rps.num_poc_lt_curr = j as _;
            self.codec.rps.num_poc_lt_foll = k as _;
        }

        self.derive_and_mark_rps()?;
        Ok(())
    }

    // See the derivation process in the second half of 8.3.2.
    fn derive_and_mark_rps(&mut self) -> anyhow::Result<()> {
        let max_pic_order_cnt_lsb = self.codec.max_pic_order_cnt_lsb;

        // Equation 8-6
        for i in 0..self.codec.rps.num_poc_lt_curr {
            if !self.codec.rps.curr_delta_poc_msb_present_flag[i] {
                let poc = self.codec.rps.poc_lt_curr[i];
                let mask = max_pic_order_cnt_lsb - 1;
                let reference = self.codec.dpb.find_ref_by_poc_masked(poc, mask);

                if reference.is_none() {
                    log::warn!("No reference found for poc {} and mask {}", poc, mask);
                }

                self.codec.rps.ref_pic_set_lt_curr[i] = reference;
            } else {
                let poc = self.codec.rps.poc_lt_curr[i];
                let reference = self.codec.dpb.find_ref_by_poc(poc);

                if reference.is_none() {
                    log::warn!("No reference found for poc {}", poc);
                }

                self.codec.rps.ref_pic_set_lt_curr[i] = reference;
            }
        }

        for i in 0..self.codec.rps.num_poc_lt_foll {
            if !self.codec.rps.foll_delta_poc_msb_present_flag[i] {
                let poc = self.codec.rps.poc_lt_foll[i];
                let mask = max_pic_order_cnt_lsb - 1;
                let reference = self.codec.dpb.find_ref_by_poc_masked(poc, mask);

                if reference.is_none() {
                    log::warn!("No reference found for poc {} and mask {}", poc, mask);
                }

                self.codec.rps.ref_pic_set_lt_foll[i] = reference;
            } else {
                let poc = self.codec.rps.poc_lt_foll[i];
                let reference = self.codec.dpb.find_ref_by_poc(poc);

                if reference.is_none() {
                    log::warn!("No reference found for poc {}", poc);
                }

                self.codec.rps.ref_pic_set_lt_foll[i] = reference;
            }
        }

        for pic in self.codec.rps.ref_pic_set_lt_curr.iter().flatten() {
            pic.0.borrow_mut().set_reference(Reference::LongTerm);
        }

        for pic in self.codec.rps.ref_pic_set_lt_foll.iter().flatten() {
            pic.0.borrow_mut().set_reference(Reference::LongTerm);
        }

        // Equation 8-7
        for i in 0..self.codec.rps.num_poc_st_curr_before {
            let poc = self.codec.rps.poc_st_curr_before[i];
            let reference = self.codec.dpb.find_short_term_ref_by_poc(poc);

            if reference.is_none() {
                log::warn!("No reference found for poc {}", poc);
            }

            self.codec.rps.ref_pic_set_st_curr_before[i] = reference;
        }

        for i in 0..self.codec.rps.num_poc_st_curr_after {
            let poc = self.codec.rps.poc_st_curr_after[i];
            let reference = self.codec.dpb.find_short_term_ref_by_poc(poc);

            if reference.is_none() {
                log::warn!("No reference found for poc {}", poc);
            }

            self.codec.rps.ref_pic_set_st_curr_after[i] = reference;
        }

        for i in 0..self.codec.rps.num_poc_st_foll {
            let poc = self.codec.rps.poc_st_foll[i];
            let reference = self.codec.dpb.find_short_term_ref_by_poc(poc);

            if reference.is_none() {
                log::warn!("No reference found for poc {}", poc);
            }

            self.codec.rps.ref_pic_set_st_foll[i] = reference;
        }

        // 4. All reference pictures in the DPB that are not included in
        // RefPicSetLtCurr, RefPicSetLtFoll, RefPicSetStCurrBefore,
        // RefPicSetStCurrAfter, or RefPicSetStFoll and have nuh_layer_id equal
        // to currPicLayerId are marked as "unused for reference"
        for dpb_pic in self.codec.dpb.entries() {
            let find_predicate = |p: &Option<DpbEntry<B::Handle>>| match p {
                Some(p) => p.0.borrow().pic_order_cnt_val == dpb_pic.0.borrow().pic_order_cnt_val,
                None => false,
            };

            if !self.codec.rps.ref_pic_set_lt_curr[0..self.codec.rps.num_poc_lt_curr]
                .iter()
                .any(find_predicate)
                && !self.codec.rps.ref_pic_set_lt_foll[0..self.codec.rps.num_poc_lt_foll]
                    .iter()
                    .any(find_predicate)
                && !self.codec.rps.ref_pic_set_st_curr_after
                    [0..self.codec.rps.num_poc_st_curr_after]
                    .iter()
                    .any(find_predicate)
                && !self.codec.rps.ref_pic_set_st_curr_before
                    [0..self.codec.rps.num_poc_st_curr_before]
                    .iter()
                    .any(find_predicate)
                && !self.codec.rps.ref_pic_set_st_foll[0..self.codec.rps.num_poc_st_foll]
                    .iter()
                    .any(find_predicate)
            {
                dpb_pic.0.borrow_mut().set_reference(Reference::None);
            }
        }

        // 8.3.2 NOTE 5: the five RefPicSet lists are disjoint, so no picture may
        // appear in more than one of them. Check that directly, by looking for a
        // repeated POC across the lists.
        //
        // This deliberately does NOT compare the RPS total against
        // `dpb.entries().len()`. Those two are not equal in general and were never
        // meant to be: `entries()` also holds pictures that are only awaiting
        // output — C.5.2.2 retains every `needed_for_output` picture until it is
        // bumped, and step 4 just above marks this AU's retired references as
        // unused while leaving them in place for `remove_unused` (which runs later,
        // in `update_dpb_before_decoding`). The old comparison therefore fired on
        // essentially every picture of every stream with any output delay, and its
        // "in more than one RPS list" message named a condition that would make the
        // total *larger* than the DPB, not smaller as observed.
        let rps = &self.codec.rps;
        let lists: [(&[Option<DpbEntry<B::Handle>>], usize); 5] = [
            (&rps.ref_pic_set_lt_curr, rps.num_poc_lt_curr),
            (&rps.ref_pic_set_lt_foll, rps.num_poc_lt_foll),
            (&rps.ref_pic_set_st_curr_after, rps.num_poc_st_curr_after),
            (&rps.ref_pic_set_st_curr_before, rps.num_poc_st_curr_before),
            (&rps.ref_pic_set_st_foll, rps.num_poc_st_foll),
        ];
        // Flattened POCs of every resolved entry, in list order. At most
        // `5 * MAX_DPB_SIZE` items, so the quadratic scan below needs no storage.
        let pocs = || {
            lists
                .iter()
                .flat_map(|(list, n)| list[..*n].iter().flatten())
                .map(|e| e.0.borrow().pic_order_cnt_val)
        };
        let duplicates = pocs().enumerate().filter(|(i, poc)| pocs().take(*i).any(|p| p == *poc)).count();
        if duplicates != 0 {
            log::warn!(
                "{} reference picture(s) appear in more than one RefPicSet list. \
                 This is against the specification. See 8.3.2. NOTE 5",
                duplicates
            );
        }

        // According to Chromium, unavailable reference pictures are handled by
        // the accelerators internally.
        Ok(())
    }

    /// Drain the decoder, processing all pending frames. If the picture in progress fails, that is one
    /// more fault to report.
    fn drain(&mut self) {
        log::debug!("Draining the decoder");

        self.finish_current_picture();
        self.codec.dpb.drain(&mut self.ready_queue);
    }

    fn finish_current_picture(&mut self) {
        if let Some(cur_pic) = self.codec.current_pic.take() {
            if let Err(fault) = self.finish_picture(cur_pic) {
                self.codec.faults.note(fault.into());
            }
        }
    }

    fn clear_ref_lists(&mut self) {
        if let Some(pic) = self.codec.current_pic.as_mut() {
            pic.ref_pic_lists = Default::default();
        }

        self.codec.rps.ref_pic_set_lt_curr = Default::default();
        self.codec.rps.ref_pic_set_lt_foll = Default::default();
        self.codec.rps.ref_pic_set_st_curr_after = Default::default();
        self.codec.rps.ref_pic_set_st_curr_before = Default::default();
        self.codec.rps.ref_pic_set_st_foll = Default::default();

        self.codec.rps.num_poc_lt_curr = Default::default();
        self.codec.rps.num_poc_lt_foll = Default::default();
        self.codec.rps.num_poc_st_curr_after = Default::default();
        self.codec.rps.num_poc_st_curr_before = Default::default();
        self.codec.rps.num_poc_st_foll = Default::default();
    }

    // See C.5.2.2
    fn update_dpb_before_decoding(
        &mut self,
        cur_pic: &PictureData,
        sps: &Sps,
    ) -> anyhow::Result<()> {
        if cur_pic.nalu_type.is_irap() && cur_pic.no_rasl_output_flag {
            // Empty by now where the picture has them discarded (`begin_picture`).
            self.drain();
        } else {
            self.codec.dpb.output_before_decoding(sps, &mut self.ready_queue);
        }

        Ok(())
    }

    /// Called once per picture to start it.
    #[allow(clippy::type_complexity)]
    fn begin_picture(
        &mut self,
        timestamp: u64,
        slice: &Slice,
        alloc_cb: &mut dyn FnMut() -> Option<<B::Handle as DecodedHandle>::Frame>,
    ) -> Result<Option<CurrentPicState<B::Handle, B::Picture>>, DecodeError> {
        self.update_current_set_ids(slice.header.pic_parameter_set_id)?;

        let pic = PictureData::new_from_slice(
            timestamp,
            slice,
            self.codec.first_picture_in_bitstream,
            self.codec.first_picture_after_eos,
            self.codec.prev_tid_0_pic.as_ref(),
            self.codec.max_pic_order_cnt_lsb,
        )
        .map_err(|err| anyhow!("invalid stream: {err}"))?;

        // C.5.2.2: the pictures waiting for output are discarded. Before renegotiating, which
        // outputs all that the DPB holds. Those that came out before this picture was seen stay out,
        // and the client's order can let them go sooner than the stream does: with an index, all that
        // it lists before this one are out by now.
        if pic.no_output_of_prior_pics_flag {
            self.codec.dpb.clear();
        }

        self.renegotiate_if_needed(RenegotiationType::CurrentSps)?;
        // We renegotiated and must return the NALU and wait.
        if matches!(self.decoding_state, DecodingState::AwaitingFormat(_)) {
            // Only an IRAP picture with NoRaslOutputFlag equal to 1 activates another SPS
            // (7.4.2.4.2), so the picture is one even where no end of sequence NAL unit came
            // before it (a spliced stream): a CRA's RASL pictures are dropped, as the pictures
            // they reference are gone.
            self.codec.first_picture_after_eos = true;
            return Err(DecodeError::CheckEvents);
        }

        if pic.nalu_type.is_rasl() && self.codec.irap_no_rasl_output_flag {
            self.codec.first_picture_after_eos = false;
            self.codec.first_picture_in_bitstream = false;
            log::debug!(
                "Dropping POC {}, as it may not be decodable according to the specification",
                pic.pic_order_cnt_val
            );
            return Ok(None);
        }

        let mut backend_pic = self.backend.new_picture(timestamp, alloc_cb)?;

        self.codec.first_picture_after_eos = false;
        self.codec.first_picture_in_bitstream = false;

        if pic.nalu_type.is_irap() {
            self.codec.irap_no_rasl_output_flag = pic.no_rasl_output_flag;
        }

        log::debug!("Decode picture POC {}", pic.pic_order_cnt_val);

        let pps = self
            .codec
            .parser
            .get_pps(slice.header.pic_parameter_set_id)
            .context("invalid PPS ID")?
            .clone();

        self.decode_rps(slice, &pps.sps, &pic)?;
        self.update_dpb_before_decoding(&pic, &pps.sps)?;
        self.codec.active_sps = Some(Rc::clone(&pps.sps));

        self.backend.begin_picture(
            &mut backend_pic,
            &pic,
            pps.sps.as_ref(),
            &pps,
            &self.codec.dpb,
            &self.codec.rps,
            slice,
        )?;

        Ok(Some(CurrentPicState { pic, backend_pic, ref_pic_lists: Default::default() }))
    }

    fn update_current_set_ids(&mut self, pps_id: u8) -> anyhow::Result<()> {
        let pps = self.codec.parser.get_pps(pps_id).context("Invalid PPS")?;

        self.codec.cur_sps_id = pps.seq_parameter_set_id;
        self.codec.max_pic_order_cnt_lsb = 1 << (pps.sps.log2_max_pic_order_cnt_lsb_minus4 + 4);
        Ok(())
    }

    /// Handle a slice. Called once per slice NALU.
    fn handle_slice(
        &mut self,
        pic: &mut CurrentPicState<B::Handle, B::Picture>,
        slice: &Slice,
    ) -> Result<(), DecodeError> {
        let pps = self
            .codec
            .parser
            .get_pps(slice.header.pic_parameter_set_id)
            .context("invalid PPS ID")?;
        let sps = pps.sps.as_ref();

        // Make sure that no negotiation is possible mid-picture. How could it?
        // We'd lose the context with the previous slices on it.
        if Self::negotiation_possible(sps, &self.codec.dpb, &self.codec.negotiation_info) {
            return Err(anyhow!("invalid stream: mid-frame format negotiation requested").into());
        }

        let ref_pic_lists = self.codec.rps.build_ref_pic_lists(&slice.header, pps, &pic.pic)?;

        self.backend.decode_slice(
            &mut pic.backend_pic,
            slice,
            sps,
            pps,
            &ref_pic_lists.ref_pic_list0,
            &ref_pic_lists.ref_pic_list1,
        )?;

        pic.ref_pic_lists = ref_pic_lists;
        // A dependent slice may refer to a previous SPS which
        // is not the one currently in use.
        self.update_current_set_ids(slice.header.pic_parameter_set_id)?;

        Ok(())
    }

    fn finish_picture(
        &mut self,
        pic: CurrentPicState<B::Handle, B::Picture>,
    ) -> anyhow::Result<()> {
        log::debug!("Finishing picture POC {:?}", pic.pic.pic_order_cnt_val);

        // Submit the picture to the backend.
        let handle = self.submit_picture(pic.backend_pic)?;
        let pic = pic.pic;

        // 8.3.1
        if pic.valid_for_prev_tid0_pic {
            self.codec.prev_tid_0_pic = Some(pic.clone());
        }

        self.clear_ref_lists();

        // First store the current picture in the DPB, only then we should
        // decide whether to bump.
        let sps = self.codec.active_sps.as_ref().context("no picture was begun")?;
        self.codec
            .dpb
            .store_picture(Rc::new(RefCell::new(pic)), handle, sps)
            .map_err(|err| anyhow!(err))?;
        self.codec.dpb.output_ready(sps, &mut self.ready_queue);

        Ok(())
    }

    fn renegotiate_if_needed(
        &mut self,
        renegotiation_type: RenegotiationType,
    ) -> anyhow::Result<()> {
        let sps = match renegotiation_type {
            RenegotiationType::CurrentSps => {
                self.codec.parser.get_sps(self.codec.cur_sps_id).context("Invalid SPS")?
            }
            RenegotiationType::NewSps(sps) => sps,
        };

        if Self::negotiation_possible(sps, &self.codec.dpb, &self.codec.negotiation_info) {
            // Make sure all the frames we decoded so far are in the ready queue.
            self.drain();
            let sps = match renegotiation_type {
                RenegotiationType::CurrentSps => {
                    self.codec.parser.get_sps(self.codec.cur_sps_id).context("Invalid SPS")?
                }
                RenegotiationType::NewSps(sps) => sps,
            };
            self.backend.new_sequence(sps)?;
            self.await_format_change(sps.clone());
        }

        Ok(())
    }

    fn activate_pending_pps(&mut self, sps_id: u8) -> Result<(), DecodeError> {
        let pending_pps = self.codec.pending_pps.take_for_sps(sps_id);
        let mut first_err = None;
        for pps in pending_pps {
            if let Err(err) = self.codec.parser.parse_pps(&pps) {
                if first_err.is_none() {
                    first_err = Some(err);
                }
            }
        }
        if let Some(err) = first_err {
            return Err(DecodeError::ParseFrameError(err));
        }
        Ok(())
    }

    fn process_nalu(
        &mut self,
        timestamp: u64,
        nalu: Nalu,
        alloc_cb: &mut dyn FnMut() -> Option<<B::Handle as DecodedHandle>::Frame>,
    ) -> Result<(), DecodeError> {
        log::debug!("Processing NALU {:?}, length is {}", nalu.header.type_, nalu.size);

        match nalu.header.type_ {
            NaluType::VpsNut => {
                self.codec
                    .parser
                    .parse_vps(&nalu)
                    .map_err(|err| DecodeError::ParseFrameError(err))?;
            }
            NaluType::SpsNut => {
                let sps_id = self
                    .codec
                    .parser
                    .parse_sps(&nalu)
                    .map_err(DecodeError::ParseFrameError)?
                    .seq_parameter_set_id;
                self.activate_pending_pps(sps_id)?;
            }

            NaluType::PpsNut => {
                let (pps_id, sps_id) =
                    Parser::pps_ids(&nalu).map_err(DecodeError::ParseFrameError)?;
                if self.codec.parser.get_sps(sps_id).is_none() {
                    self.codec
                        .pending_pps
                        .insert(pps_id, sps_id, nalu)
                        .map_err(DecodeError::ParseFrameError)?;
                } else {
                    self.codec.pending_pps.remove(pps_id);
                    self.codec
                        .parser
                        .parse_pps(&nalu)
                        .map_err(DecodeError::ParseFrameError)?;
                }
            }

            NaluType::BlaWLp
            | NaluType::BlaWRadl
            | NaluType::BlaNLp
            | NaluType::IdrWRadl
            | NaluType::IdrNLp
            | NaluType::TrailN
            | NaluType::TrailR
            | NaluType::TsaN
            | NaluType::TsaR
            | NaluType::StsaN
            | NaluType::StsaR
            | NaluType::RadlN
            | NaluType::RadlR
            | NaluType::RaslN
            | NaluType::RaslR
            | NaluType::CraNut => {
                let continues_picture = nalu.as_ref().get(2).is_some_and(|byte| byte & 0x80 == 0);
                let mut slice = match self.codec.parser.parse_slice_header(nalu) {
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
                            self.codec.skip_slices = true;
                            return Err(DecodeError::LostReferences(anyhow!(err)));
                        }
                        if continues_picture && !self.codec.skip_slices {
                            self.codec.current_pic = None;
                        }
                        self.codec.skip_slices = true;
                        return Err(DecodeError::ParseFrameError(err));
                    }
                };

                let first_slice_segment_in_pic_flag = slice.header.first_slice_segment_in_pic_flag;

                if first_slice_segment_in_pic_flag {
                    self.codec.skip_slices = false;
                } else if self.codec.skip_slices {
                    log::debug!("Skipping a slice segment of a picture that is not decoded");
                    return Ok(());
                } else if self.codec.current_pic.is_none() {
                    log::debug!(
                        "Skipping a continuation slice segment with no picture in progress"
                    );
                    self.codec.skip_slices = true;
                    return Err(DecodeError::LostReferences(anyhow!(
                        "slice segment with first_slice_segment_in_pic_flag == 0 has no picture in progress"
                    )));
                }

                if slice.header.dependent_slice_segment_flag {
                    let replaced = self
                        .codec
                        .last_independent_slice_header
                        .as_ref()
                        .ok_or_else(|| {
                            "Cannot process an dependent slice without first processing and independent one".to_string()
                        })
                        .cloned()
                        .and_then(|prev| slice.replace_header(prev));
                    if let Err(err) = replaced {
                        if self.backend.keeps_failed_pictures() {
                            if let Some(cur_pic) = self.codec.current_pic.as_mut() {
                                self.backend.fail_picture(&mut cur_pic.backend_pic, &err);
                                self.codec.skip_slices = true;
                                return Ok(());
                            }
                            self.codec.skip_slices = true;
                            return Err(DecodeError::LostReferences(anyhow!(err)));
                        }
                        return Err(DecodeError::ParseFrameError(err));
                    }
                } else {
                    self.codec.last_independent_slice_header = Some(slice.header.clone());
                }

                if first_slice_segment_in_pic_flag {
                    // If that picture fails, it isn't this slice's fault: it is reported once the
                    // slice has started its own picture, which the caller would lose with it
                    // otherwise.
                    self.finish_current_picture();
                }
                let cur_pic = match self.codec.current_pic.take() {
                    // No current picture, start a new one.
                    None => self.begin_picture(timestamp, &slice, alloc_cb),
                    Some(cur_pic) => Ok(Some(cur_pic)),
                }
                .inspect_err(|e| {
                    if !matches!(
                        e,
                        DecodeError::NotEnoughOutputBuffers(_) | DecodeError::CheckEvents
                    ) {
                        self.codec.skip_slices = true;
                    }
                })?;

                // Picture may have been dropped during begin_picture()
                match cur_pic {
                    Some(mut cur_pic) => {
                        if let Err(err) = self.handle_slice(&mut cur_pic, &slice) {
                            self.codec.skip_slices = true;
                            if matches!(err, DecodeError::BackendError(_)) {
                                return Err(err);
                            }
                            if self.backend.keeps_failed_pictures() {
                                self.backend
                                    .fail_picture(&mut cur_pic.backend_pic, &err.to_string());
                                self.codec.current_pic = Some(cur_pic);
                                return Ok(());
                            }
                            return Err(err);
                        }
                        self.codec.current_pic = Some(cur_pic);
                    }
                    None => {
                        self.codec.skip_slices = true;
                    }
                }
            }

            NaluType::EosNut => {
                self.codec.first_picture_after_eos = true;
            }

            NaluType::EobNut => {
                self.codec.first_picture_in_bitstream = true;
            }

            other => {
                log::debug!("Unsupported NAL unit type {:?}", other,);
            }
        }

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
}

impl<B> StatelessVideoDecoder for StatelessDecoder<H265, B>
where
    B: StatelessH265DecoderBackend,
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
        let mut cursor = Cursor::new(bitstream);
        let nalu = Nalu::next(&mut cursor).map_err(|err| DecodeError::ParseFrameError(err))?;
        let nalu_len = nalu.offset + nalu.size;

        // Only the base layer is decoded: 7.4.2.2 has a decoder of the Annex A
        // profiles discard the NAL units of every other layer. Their parameter
        // sets share the base layer's identifiers.
        if nalu.header.nuh_layer_id != 0 {
            return Ok(nalu_len);
        }

        let mut parsed_sps_id = None;
        if nalu.header.type_ == NaluType::SpsNut {
            if matches!(self.decoding_state, DecodingState::AwaitingStreamInfo) {
                let sps = self
                    .codec
                    .parser
                    .parse_sps(&nalu)
                    .map_err(DecodeError::ParseFrameError)?
                    .clone();
                parsed_sps_id = Some(sps.seq_parameter_set_id);
                // If more SPS come along we will renegotiate in begin_picture().
                self.renegotiate_if_needed(RenegotiationType::NewSps(&sps))?;
            } else if matches!(self.decoding_state, DecodingState::Reset) {
                // We can resume decoding since the decoding parameters have not changed.
                parsed_sps_id = Some(
                    self.codec
                        .parser
                        .parse_sps(&nalu)
                        .map_err(DecodeError::ParseFrameError)?
                        .seq_parameter_set_id,
                );
                self.decoding_state = DecodingState::Decoding;
            }
        } else if matches!(self.decoding_state, DecodingState::Reset) {
            let mut cursor = Cursor::new(bitstream);

            while let Ok(nalu) = Nalu::next(&mut cursor) {
                // In the Reset state we can resume decoding from any key frame.
                if nalu.header.nuh_layer_id == 0 && nalu.header.type_.is_idr() {
                    self.decoding_state = DecodingState::Decoding;
                    break;
                }
            }
        }

        match &mut self.decoding_state {
            // Process parameter sets, but skip input until we get information
            // from the stream.
            DecodingState::AwaitingStreamInfo | DecodingState::Reset => {
                if let Some(sps_id) = parsed_sps_id {
                    self.activate_pending_pps(sps_id)?;
                } else if matches!(
                    nalu.header.type_,
                    NaluType::VpsNut | NaluType::SpsNut | NaluType::PpsNut
                ) {
                    self.process_nalu(timestamp, nalu, alloc_cb)?;
                }
            }
            // Ask the client to confirm the format before we can process this.
            DecodingState::FlushingForDRC | DecodingState::AwaitingFormat(_) => {
                // Start signaling the awaiting format event to process a format change.
                self.awaiting_format_event.write(1).unwrap();
                return Err(DecodeError::CheckEvents);
            }
            DecodingState::Decoding => {
                if let Some(sps_id) = parsed_sps_id {
                    self.activate_pending_pps(sps_id)?;
                } else {
                    if let Err(e) = self.process_nalu(timestamp, nalu, alloc_cb) {
                        // The slice comes again, and what waits is reported then.
                        if matches!(
                            e,
                            DecodeError::NotEnoughOutputBuffers(_) | DecodeError::CheckEvents
                        ) {
                            return Err(e);
                        }
                        self.codec.faults.note(e);
                    }
                    self.codec.faults.report()?;
                }
            }
        }

        Ok(nalu_len)
    }

    fn flush(&mut self) -> Result<(), DecodeError> {
        self.drain();
        self.decoding_state = DecodingState::Reset;
        // A flush ends the coded video sequence as an end of sequence NAL unit
        // does: whatever is decoded next starts from random access (a seek),
        // so an IRAP picture there has NoRaslOutputFlag equal to 1. Its POC
        // then owes nothing to the pictures before the flush, and a CRA's RASL
        // pictures, which reference pictures this decoder never saw, are
        // dropped instead of decoded against missing references. FFmpeg's
        // `hevc_decode_flush` sets its `eos` for the same reason.
        self.codec.first_picture_after_eos = true;
        self.codec.irap_no_rasl_output_flag = false;
        self.codec.skip_slices = false;
        self.codec.last_independent_slice_header = None;
        self.codec.pending_pps.clear();
        self.codec.dpb.rule.restart();

        // What is left is of the stream that ends.
        std::mem::take(&mut self.codec.faults).report()
    }

    fn finish_access_unit(&mut self) -> Result<(), DecodeError> {
        if !matches!(self.decoding_state, DecodingState::Decoding) {
            return Ok(());
        }
        self.codec.skip_slices = false;
        self.codec.last_independent_slice_header = None;
        self.finish_current_picture();
        // What the client said since the last picture was finished can be enough for others.
        if let Some(sps) = &self.codec.active_sps {
            self.codec.dpb.output_ready(sps, &mut self.ready_queue);
        }

        self.codec.faults.report()
    }

    fn set_output_order(&mut self, order: OutputOrder) {
        self.codec.dpb.set_output_order(order);
    }

    fn keep_parameter_set(&mut self, unit: &[u8]) -> Result<(), DecodeError> {
        let nalu = Nalu::next(&mut Cursor::new(unit)).map_err(DecodeError::ParseFrameError)?;
        if nalu.header.nuh_layer_id == 0
            && matches!(nalu.header.type_, NaluType::VpsNut | NaluType::SpsNut | NaluType::PpsNut)
        {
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
            // TODO: unwrap this for now, but ideally change this closure to return Result
            decoder.apply_sps(sps).unwrap();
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::h265::picture::PictureData;

    /// A DPB entry carrying `handle` in its backend-handle slot (`.1`). The
    /// `PictureData` payload is irrelevant to accessor mapping, so a `Default`
    /// one suffices.
    fn entry(handle: u32) -> DpbEntry<u32> {
        DpbEntry(Rc::new(RefCell::new(PictureData::default())), handle)
    }

    /// Every public `RefPicSet` accessor returns the exact derived field it
    /// names. Distinct sentinels per field catch any copy-paste mis-mapping
    /// between an accessor and the wrong array/count.
    #[test]
    fn ref_pic_set_accessors_map_to_derived_fields() {
        let mut rps = RefPicSet::<u32>::default();

        rps.num_poc_st_curr_before = 1;
        rps.num_poc_st_curr_after = 2;
        rps.num_poc_st_foll = 3;
        rps.num_poc_lt_curr = 4;
        rps.num_poc_lt_foll = 5;

        rps.poc_st_curr_before[0] = -11;
        rps.poc_st_curr_after[0] = -22;
        rps.poc_st_foll[0] = -33;
        rps.poc_lt_curr[0] = -44;
        rps.poc_lt_foll[0] = -55;

        rps.ref_pic_set_st_curr_before[0] = Some(entry(100));
        rps.ref_pic_set_st_curr_after[0] = Some(entry(200));
        rps.ref_pic_set_st_foll[0] = Some(entry(300));
        rps.ref_pic_set_lt_curr[0] = Some(entry(400));
        rps.ref_pic_set_lt_foll[0] = Some(entry(500));

        rps.curr_delta_poc_msb_present_flag[0] = true;
        rps.curr_delta_poc_msb_present_flag[1] = false;
        rps.foll_delta_poc_msb_present_flag[0] = false;
        rps.foll_delta_poc_msb_present_flag[1] = true;

        // Counts.
        assert_eq!(rps.num_poc_st_curr_before(), 1);
        assert_eq!(rps.num_poc_st_curr_after(), 2);
        assert_eq!(rps.num_poc_st_foll(), 3);
        assert_eq!(rps.num_poc_lt_curr(), 4);
        assert_eq!(rps.num_poc_lt_foll(), 5);

        // Every array is exposed at the full derivation width.
        for len in [
            rps.poc_st_curr_before().len(),
            rps.poc_st_curr_after().len(),
            rps.poc_st_foll().len(),
            rps.poc_lt_curr().len(),
            rps.poc_lt_foll().len(),
            rps.ref_pic_set_st_curr_before().len(),
            rps.ref_pic_set_st_curr_after().len(),
            rps.ref_pic_set_st_foll().len(),
            rps.ref_pic_set_lt_curr().len(),
            rps.ref_pic_set_lt_foll().len(),
            rps.curr_delta_poc_msb_present_flag().len(),
            rps.foll_delta_poc_msb_present_flag().len(),
        ] {
            assert_eq!(len, MAX_DPB_SIZE);
        }

        // POC field mapping.
        assert_eq!(rps.poc_st_curr_before()[0], -11);
        assert_eq!(rps.poc_st_curr_after()[0], -22);
        assert_eq!(rps.poc_st_foll()[0], -33);
        assert_eq!(rps.poc_lt_curr()[0], -44);
        assert_eq!(rps.poc_lt_foll()[0], -55);

        // DPB-entry field mapping (`.1` is the backend handle a Vulkan backend
        // reads its slot index out of).
        assert_eq!(rps.ref_pic_set_st_curr_before()[0].as_ref().unwrap().1, 100);
        assert_eq!(rps.ref_pic_set_st_curr_after()[0].as_ref().unwrap().1, 200);
        assert_eq!(rps.ref_pic_set_st_foll()[0].as_ref().unwrap().1, 300);
        assert_eq!(rps.ref_pic_set_lt_curr()[0].as_ref().unwrap().1, 400);
        assert_eq!(rps.ref_pic_set_lt_foll()[0].as_ref().unwrap().1, 500);

        // MSB-present flags.
        assert!(rps.curr_delta_poc_msb_present_flag()[0]);
        assert!(!rps.curr_delta_poc_msb_present_flag()[1]);
        assert!(!rps.foll_delta_poc_msb_present_flag()[0]);
        assert!(rps.foll_delta_poc_msb_present_flag()[1]);
    }

    /// A freshly-derived (empty) RefPicSet exposes zero counts, all-`None`
    /// entries, and all-`false` MSB flags through the accessors.
    #[test]
    fn default_ref_pic_set_reads_empty() {
        let rps = RefPicSet::<u32>::default();
        assert_eq!(rps.num_poc_st_curr_before(), 0);
        assert_eq!(rps.num_poc_st_curr_after(), 0);
        assert_eq!(rps.num_poc_st_foll(), 0);
        assert_eq!(rps.num_poc_lt_curr(), 0);
        assert_eq!(rps.num_poc_lt_foll(), 0);
        assert!(rps.ref_pic_set_st_curr_before().iter().all(Option::is_none));
        assert!(rps.ref_pic_set_lt_curr().iter().all(Option::is_none));
        assert!(rps.poc_st_curr_before().iter().all(|&p| p == 0));
        assert!(rps.curr_delta_poc_msb_present_flag().iter().all(|&f| !f));
        assert!(rps.foll_delta_poc_msb_present_flag().iter().all(|&f| !f));
    }
}
