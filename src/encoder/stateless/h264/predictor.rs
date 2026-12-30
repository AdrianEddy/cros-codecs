// Copyright 2024 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

use std::rc::Rc;

use log::trace;

use crate::codec::h264::parser::Level;
use crate::codec::h264::parser::Pps;
use crate::codec::h264::parser::PpsBuilder;
use crate::codec::h264::parser::Profile;
use crate::codec::h264::parser::SliceHeaderBuilder;
use crate::codec::h264::parser::SliceType;
use crate::codec::h264::parser::Sps;
use crate::codec::h264::parser::SpsBuilder;
use crate::codec::h264::synthesizer::Synthesizer;
use crate::encoder::stateless::h264::BackendRequest;
use crate::encoder::stateless::h264::DpbEntry;
use crate::encoder::stateless::h264::DpbEntryMeta;
use crate::encoder::stateless::h264::EncoderConfig;
use crate::encoder::stateless::h264::IsReference;
use crate::encoder::stateless::h264::ParameterSets;
use crate::encoder::stateless::predictor::LowDelay;
use crate::encoder::stateless::predictor::LowDelayDelegate;
use crate::encoder::stateless::FrameMetadata;
use crate::encoder::EncodeError;
use crate::encoder::EncodeResult;
use crate::encoder::RateControl;
use crate::encoder::Tunings;

pub(crate) const MIN_QP: u8 = 1;
pub(crate) const MAX_QP: u8 = 51;

pub(crate) struct LowDelayH264Delegate {
    /// The active SPS, the coded video sequence's: its IDR builds it, and it holds to the next.
    sps: Option<Rc<Sps>>,
    /// The active PPS.
    pps: Option<Rc<Pps>>,

    /// The PPS changed since an access unit last stated it, so the next one restates it.
    pps_changed: bool,

    /// The `idr_pic_id` of the next IDR. Two IDR access units in a row must differ in it
    /// (H.264 7.4.3), so it steps on at every IDR.
    next_idr_pic_id: u16,

    /// Whether SPS/PPS are synthesized into `coded_output` at all. When
    /// `false` (backend owns the parameter sets — e.g. Vulkan Video),
    /// `in_band_parameter_sets` writes nothing and `coded_output` stays empty
    /// of parameter sets. Mirrored from [`EncoderConfig::emit_parameter_sets`].
    emit_parameter_sets: bool,

    /// Encoder config
    config: EncoderConfig,

    #[cfg(test)]
    pub(crate) fail_in_band_synthesis: bool,
}

pub(crate) type LowDelayH264<Picture, Reference> = LowDelay<
    Picture,
    DpbEntry<Reference>,
    LowDelayH264Delegate,
    BackendRequest<Picture, Reference>,
>;

impl<Picture, Reference> LowDelayH264<Picture, Reference> {
    pub(crate) fn new(config: EncoderConfig, limit: u16) -> Self {
        let tunings = config.initial_tunings.clone();
        LowDelay::with_delegate(
            LowDelayH264Delegate {
                emit_parameter_sets: config.emit_parameter_sets,
                config,
                pps_changed: false,
                next_idr_pic_id: 0,
                sps: None,
                pps: None,
                #[cfg(test)]
                fail_in_band_synthesis: false,
            },
            limit,
            tunings,
        )
    }

    /// Builds a candidate SPS and PPS for a new coded video sequence from the current tunings
    /// without mutating delegate state yet.
    fn build_sequence(&self) -> (Rc<Sps>, Rc<Pps>) {
        let sps = build_sps(&self.delegate.config, self.limit, &self.tunings);
        let pps = build_pps(&self.delegate.config, &sps, &self.tunings);
        (sps, pps)
    }

    /// DPB metadata for `count` frames since the IDR. Every frame is a short-term reference.
    /// `frame_num` counts the frames since the IDR, modulo `MaxFrameNum` (H.264 7.4.3); the POC
    /// counts their fields, two a frame, from 0 at the IDR (8.2.1.1).
    fn dpb_meta_for_count(sps: &Sps, count: usize) -> DpbEntryMeta {
        // Below the GOP length, a `u16`, so the POC fits as well.
        let count = count as u32;
        DpbEntryMeta {
            poc: (count * 2) as i32,
            frame_num: count & (sps.max_frame_num() - 1),
            is_reference: IsReference::ShortTerm,
        }
    }

    /// The parameter sets the next access unit opens with: both on an IDR, else the PPS when it
    /// changed since an access unit last stated it. Does not clear `pps_changed` until the caller
    /// commits after synthesis succeeds.
    fn peek_parameter_sets(&self, idr: bool) -> ParameterSets {
        if idr {
            ParameterSets::SpsAndPps
        } else if self.delegate.pps_changed {
            ParameterSets::Pps
        } else {
            ParameterSets::None
        }
    }

    /// `parameter_sets` written in band, the start of the request's `coded_output`, where the
    /// predictor writes them (`emit_parameter_sets`); nothing where the backend states them.
    fn in_band_parameter_sets(
        &self,
        parameter_sets: ParameterSets,
        sps: &Sps,
        pps: &Pps,
    ) -> EncodeResult<Vec<u8>> {
        #[cfg(test)]
        if self.delegate.fail_in_band_synthesis {
            return Err(EncodeError::InvalidInternalState);
        }
        let mut out = Vec::new();
        if self.delegate.emit_parameter_sets {
            if parameter_sets.sps() {
                Synthesizer::<Sps, &mut Vec<u8>>::synthesize(3, sps, &mut out, true)?;
            }
            if parameter_sets.pps() {
                Synthesizer::<Pps, &mut Vec<u8>>::synthesize(3, pps, &mut out, true)?;
            }
        }
        Ok(out)
    }
}

/// The SPS of a coded video sequence of `limit`-frame GOPs at `tunings`.
fn build_sps(config: &EncoderConfig, limit: u16, tunings: &Tunings) -> Rc<Sps> {
    let mut sps = SpsBuilder::new().seq_parameter_set_id(0).profile_idc(config.profile);

    // H.264 Table 6-1
    sps = match config.profile {
        // 4:2:2 subsampling
        Profile::High422P => sps.chroma_format_idc(2),
        // 4:2:0 subsampling
        _ => sps.chroma_format_idc(1),
    };

    let mut sps = sps
        .level_idc(config.level)
        .max_frame_num(limit as u32)
        .pic_order_cnt_type(0)
        .max_pic_order_cnt_lsb(limit as u32 * 2)
        .max_num_ref_frames(1)
        .frame_mbs_only_flag(true)
        // H264 spec Table A-4
        .direct_8x8_inference_flag(config.level >= Level::L3)
        .resolution(config.resolution.width, config.resolution.height)
        .bit_depth_luma(8)
        .bit_depth_chroma(8)
        .aspect_ratio(1, 1)
        .timing_info(1, tunings.framerate * 2, false);

    // Thread the caller's optional CICP colour description into the VUI.
    // When absent, the VUI carries no `video_signal_type` block.
    if let Some(c) = config.color {
        sps = sps.video_signal_type(c.full_range, c.primaries, c.transfer, c.matrix);
    }

    sps.build()
}

/// Whether `profile` codes CABAC: every profile but Baseline (the Constrained Baseline the VA-API
/// backend maps it to included) and Extended (H.264 A.2.1, A.2.3).
fn profile_has_cabac(profile: Profile) -> bool {
    !matches!(profile, Profile::Baseline | Profile::Extended)
}

/// Whether `profile` has the 8x8 transform: the High profiles. Baseline, Main and Extended PPSs
/// carry no `transform_8x8_mode_flag` (A.2.1 to A.2.3).
fn profile_has_transform_8x8(profile: Profile) -> bool {
    matches!(profile, Profile::High | Profile::High10 | Profile::High422P)
}

/// The PPS over `sps` at `tunings`. Its initial QP is the constant QP, or the middle of the
/// quality bounds, within `MIN_QP..=MAX_QP`. It codes CABAC and takes the 8x8 transform where
/// `config` asks for them and its profile has them.
fn build_pps(config: &EncoderConfig, sps: &Rc<Sps>, tunings: &Tunings) -> Rc<Pps> {
    let min_qp = tunings.min_quality.clamp(MIN_QP as u32, MAX_QP as u32);
    let max_qp = tunings.max_quality.clamp(min_qp, MAX_QP as u32);

    let init_qp = if let RateControl::ConstantQuality(init_qp) = tunings.rate_control {
        init_qp.clamp(min_qp, max_qp) as u8
    } else {
        ((min_qp + max_qp) / 2) as u8
    };

    PpsBuilder::new(Rc::clone(sps))
        .pic_parameter_set_id(0)
        .entropy_coding_mode_flag(config.cabac && profile_has_cabac(config.profile))
        .transform_8x8_mode_flag(config.transform_8x8 && profile_has_transform_8x8(config.profile))
        .pic_init_qp(init_qp)
        .deblocking_filter_control_present_flag(true)
        .num_ref_idx_l0_default_active(1)
        // Unused, P frame relies only on list0
        .num_ref_idx_l1_default_active_minus1(0)
        .build()
}

impl<Picture, Reference>
    LowDelayDelegate<Picture, DpbEntry<Reference>, BackendRequest<Picture, Reference>>
    for LowDelayH264<Picture, Reference>
{
    fn request_keyframe(
        &mut self,
        input: Picture,
        input_meta: FrameMetadata,
        idr: bool,
    ) -> EncodeResult<BackendRequest<Picture, Reference>> {
        // A user `force_keyframe` (the FrameMetadata flag) is promoted to a true
        // IDR with a GOP reset — a seekable sync sample (fresh sequence, NAL 5,
        // frame_num/poc = 0), not a mid-stream non-IDR I-frame.
        let idr = idr || input_meta.force_keyframe;

        // Build candidate parameter sets and synthesize any in-band NALUs BEFORE mutating
        // `self.counter`, `next_idr_pic_id`, `pps_changed`, or `sps`/`pps` so failure leaves
        // predictor state untouched.
        let (sps, pps) = if idr {
            self.build_sequence()
        } else {
            let sps = self.delegate.sps.clone().ok_or(EncodeError::InvalidInternalState)?;
            let pps = self.delegate.pps.clone().ok_or(EncodeError::InvalidInternalState)?;
            (sps, pps)
        };

        let dpb_meta = Self::dpb_meta_for_count(&sps, if idr { 0 } else { self.counter });
        let mut header = SliceHeaderBuilder::new(&pps)
            .slice_type(SliceType::I)
            .first_mb_in_slice(0)
            .pic_order_cnt_lsb(pic_order_cnt_lsb(&sps, &dpb_meta))
            .build();
        header.frame_num = dpb_meta.frame_num as u16;
        if idr {
            header.idr_pic_id = self.delegate.next_idr_pic_id;
        }

        let parameter_sets = self.peek_parameter_sets(idr);
        let coded_output = self.in_band_parameter_sets(parameter_sets, &sps, &pps)?;

        // All fallible steps succeeded; commit sequence, counter, and IDR ID mutations atomically.
        if idr {
            trace!("beginning new sequence");
            self.delegate.sps = Some(Rc::clone(&sps));
            self.delegate.pps = Some(Rc::clone(&pps));
            // GOP reset: an IDR must carry frame_num = 0 / poc = 0. Rewind the
            // predictor's GOP counter so this frame is frame 0 of the new sequence
            // (the shared predictor increments it back to 1 after this request), so
            // the next natural IDR is a full `limit` frames away.
            self.counter = 0;
            self.delegate.next_idr_pic_id = self.delegate.next_idr_pic_id.wrapping_add(1);
        }
        self.delegate.pps_changed = false;

        let num_macroblocks = (sps.pic_width_in_mbs_minus1 as usize + 1)
            * (sps.pic_height_in_map_units_minus1 as usize + 1);

        let request = BackendRequest {
            sps,
            pps,
            header,
            input,
            input_meta,
            dpb_meta,
            // This frame is IDR, therefore it has no references
            ref_list_0: vec![],
            ref_list_1: vec![],

            // I frame is every `self.limit` is requested
            intra_period: self.limit as u32,
            // There is no B frames between I and P frames
            ip_period: 0,

            num_macroblocks,

            is_idr: idr,
            parameter_sets,
            tunings: self.tunings.clone(),

            coded_output,
        };

        Ok(request)
    }

    fn request_interframe(
        &mut self,
        input: Picture,
        input_meta: FrameMetadata,
    ) -> EncodeResult<BackendRequest<Picture, Reference>> {
        let ref_list_0 = self.planned_refs_all();

        let sps = self.delegate.sps.clone().ok_or(EncodeError::InvalidInternalState)?;
        let pps = self.delegate.pps.clone().ok_or(EncodeError::InvalidInternalState)?;

        let dpb_meta = Self::dpb_meta_for_count(&sps, self.counter);
        let mut header = SliceHeaderBuilder::new(&pps)
            .slice_type(SliceType::P)
            .first_mb_in_slice(0)
            .pic_order_cnt_lsb(pic_order_cnt_lsb(&sps, &dpb_meta))
            .build();
        header.frame_num = dpb_meta.frame_num as u16;

        let parameter_sets = self.peek_parameter_sets(false);
        let coded_output = self.in_band_parameter_sets(parameter_sets, &sps, &pps)?;

        self.delegate.pps_changed = false;

        let num_macroblocks = (sps.pic_width_in_mbs_minus1 as usize + 1)
            * (sps.pic_height_in_map_units_minus1 as usize + 1);

        let request = BackendRequest {
            sps,
            pps,
            header,
            input,
            input_meta,
            dpb_meta,
            ref_list_0,
            ref_list_1: vec![], // No future references

            // I frame is every `self.limit` is requested
            intra_period: self.limit as u32,
            // There is no B frames between I and P frames
            ip_period: 0,

            num_macroblocks,

            is_idr: false,
            parameter_sets,
            tunings: self.tunings.clone(),

            coded_output,
        };

        Ok(request)
    }

    fn try_tunings(&self, _tunings: &Tunings) -> EncodeResult<()> {
        Ok(())
    }

    /// `tunings` govern the frames from the next one on; the shared predictor makes them current
    /// once this returns, so the parameter sets follow them rather than the ones they replace.
    ///
    /// The SPS holds for the coded video sequence (H.264 7.4.1.2.1), so the frame rate its VUI
    /// timing states takes effect at the next IDR, which builds the SPS from the tunings then
    /// current. Chromium's VA-API encoder (`UpdateRates`) likewise sends a rate change's SPS
    /// with the next I(DR) frame and forces none. The encoder takes the new rate at once, from
    /// the tunings every request carries.
    ///
    /// The PPS may change between pictures. Its initial QP follows the new quality bounds, or
    /// constant QP, from the next frame on, which restates it; a tune that leaves it as it is
    /// (a new bit rate) resends nothing.
    fn apply_tunings(&mut self, tunings: &Tunings) -> EncodeResult<()> {
        // Before the first IDR there is no sequence yet: that IDR builds both from `tunings`.
        let Some(sps) = self.delegate.sps.as_ref() else {
            return Ok(());
        };
        let pps = build_pps(&self.delegate.config, sps, tunings);
        if self.delegate.pps.as_ref() != Some(&pps) {
            self.delegate.pps = Some(pps);
            self.delegate.pps_changed = true;
        }
        Ok(())
    }
}

/// The POC as the slice header states it, modulo `MaxPicOrderCntLsb` (H.264 7.4.3).
fn pic_order_cnt_lsb(sps: &Sps, dpb_meta: &DpbEntryMeta) -> u16 {
    (dpb_meta.poc as u32 & (sps.max_pic_order_cnt_lsb() - 1)) as u16
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoder::stateless::Predictor;
    use crate::encoder::PredictionStructure;
    use crate::Fourcc;
    use crate::FrameLayout;
    use crate::Resolution;

    fn test_meta(timestamp: u64, force_keyframe: bool) -> FrameMetadata {
        FrameMetadata {
            timestamp,
            layout: FrameLayout {
                format: (Fourcc::from(b"NV12"), 0),
                size: Resolution { width: 1280, height: 720 },
                planes: vec![],
            },
            force_keyframe,
        }
    }

    #[test]
    fn failed_request_keyframe_preserves_h264_state_and_references() {
        let cfg = EncoderConfig {
            resolution: Resolution { width: 1280, height: 720 },
            profile: Profile::High,
            level: Level::L4,
            pred_structure: PredictionStructure::LowDelay { limit: 30 },
            initial_tunings: Tunings::default(),
            color: None,
            emit_parameter_sets: true,
            cabac: true,
            transform_8x8: true,
        };
        let mut pred: LowDelayH264<u64, u64> = LowDelayH264::new(cfg, 30);

        // Emit and reconstruct initial IDR (frame 0).
        let r0 = pred.new_frame(0, test_meta(0, false)).unwrap();
        assert_eq!(r0.len(), 1);
        assert!(pred
            .reconstructed(DpbEntry { recon_pic: 100, meta: r0[0].dpb_meta.clone() })
            .unwrap()
            .is_empty());

        // Apply a quality-bounds tune so `pps_changed` becomes true before the failed keyframe.
        let tuned = Tunings { min_quality: 15, max_quality: 35, ..Default::default() };
        pred.apply_tunings(&tuned).unwrap();
        pred.tunings = tuned;
        assert!(pred.delegate.pps_changed);

        let orig_sps = Rc::clone(pred.delegate.sps.as_ref().unwrap());
        let orig_pps = Rc::clone(pred.delegate.pps.as_ref().unwrap());
        assert_eq!(pred.counter, 1);
        assert_eq!(pred.frame_ordinal, 1);
        assert_eq!(pred.delegate.next_idr_pic_id, 1);
        assert_eq!(pred.slot_refs[0].as_ref().map(|r| r.recon_pic), Some(100));

        // Fail `in_band_parameter_sets` during a forced IDR: every piece of H.264 delegate state
        // and LowDelay state must remain untouched.
        pred.delegate.fail_in_band_synthesis = true;
        let err = match pred.new_frame(1, test_meta(1, true)) {
            Err(err) => err,
            Ok(_) => panic!("expected forced IDR synthesis to fail"),
        };
        assert!(matches!(err, EncodeError::InvalidInternalState));

        assert_eq!(pred.counter, 1, "counter must not be reset to 0 on failed IDR");
        assert_eq!(pred.frame_ordinal, 1, "frame_ordinal must not advance on failed IDR");
        assert_eq!(pred.delegate.next_idr_pic_id, 1, "next_idr_pic_id must not advance");
        assert!(pred.delegate.pps_changed, "pps_changed must not be cleared");
        assert!(Rc::ptr_eq(pred.delegate.sps.as_ref().unwrap(), &orig_sps));
        assert!(Rc::ptr_eq(pred.delegate.pps.as_ref().unwrap(), &orig_pps));
        assert_eq!(pred.slot_refs[0].as_ref().map(|r| r.recon_pic), Some(100));
        assert_eq!(pred.references.len(), 1);
        assert!(pred.pending_store_slots.is_empty());

        // Clear fault and submit a normal P-frame: must encode cleanly off frame 0 with the
        // preserved counter, PPS-changed flag, SPS, and reference.
        pred.delegate.fail_in_band_synthesis = false;
        let r2 = pred.new_frame(2, test_meta(2, false)).unwrap();
        assert_eq!(r2.len(), 1);
        assert!(!r2[0].is_idr);
        assert_eq!(r2[0].dpb_meta.frame_num, 1);
        assert_eq!(r2[0].dpb_meta.poc, 2);
        assert_eq!(r2[0].parameter_sets, ParameterSets::Pps);
        assert_eq!(r2[0].ref_list_0.len(), 1);
        assert_eq!(r2[0].ref_list_0[0].recon_pic, 100);
        assert!(Rc::ptr_eq(&r2[0].sps, &orig_sps));
        assert!(Rc::ptr_eq(&r2[0].pps, &orig_pps));
    }
}
