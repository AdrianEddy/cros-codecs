// Copyright 2024 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

use crate::codec::h264::parser::Level;
use crate::codec::h264::parser::Profile;
use crate::encoder::EncoderColorInfo;
use crate::encoder::PredictionStructure;
use crate::encoder::Tunings;
use crate::Resolution;

pub struct H264;

#[derive(Clone)]
pub struct EncoderConfig {
    pub resolution: Resolution,
    pub profile: Profile,
    pub level: Level,
    pub pred_structure: PredictionStructure,
    /// Initial tunings values
    pub initial_tunings: Tunings,
    /// Optional CICP colour description threaded into the SPS VUI
    /// (`colour_description` + `video_full_range_flag`). `None` ⇒ no colour is
    /// signalled.
    pub color: Option<EncoderColorInfo>,
    /// Whether the predictor synthesizes SPS/PPS NAL units into
    /// `coded_output`. Default `true` (the historical behaviour — the backend
    /// owns nothing and the parameter sets appear in-band on IDR / on change).
    /// A backend whose driver retrieves compliant parameter-set bytes itself
    /// (e.g. Vulkan Video via `vkGetEncodedVideoSessionParametersKHR`) sets
    /// this `false` so the predictor never duplicates them: `coded_output` then
    /// carries only the slice data the backend appends, and the backend prepends
    /// the driver-authoritative headers where the request's `parameter_sets`
    /// names them (an IDR, or the first frame after the PPS changed). The VA-API
    /// backend decides it itself (`StatelessEncoder::new_vaapi`): `false` where the driver takes
    /// packed headers (the driver writes the SPS and PPS the backend packs),
    /// `true` where it does not.
    pub emit_parameter_sets: bool,
    /// Whether the stream codes CABAC (`entropy_coding_mode_flag`) where its profile has it:
    /// Main and every High profile. Baseline and Extended code CAVLC whatever this says (H.264
    /// A.2.1, A.2.3). Default `true`, as FFmpeg's hardware encoders code Main and above.
    pub cabac: bool,
    /// Whether the stream may take the 8x8 transform (`transform_8x8_mode_flag`) where its
    /// profile has it: the High profiles. Below High the PPS has no such syntax (A.2.2). Default
    /// `true`. A backend whose driver may not code it clears it: the VA-API backend where the
    /// driver writes no PPS of its own (`StatelessEncoder::new_vaapi`).
    pub transform_8x8: bool,
}

impl Default for EncoderConfig {
    fn default() -> Self {
        // Artificially encoder configuration with intent to be widely supported.
        Self {
            resolution: Resolution { width: 320, height: 240 },
            profile: Profile::Baseline,
            level: Level::L4,
            pred_structure: PredictionStructure::LowDelay { limit: 2048 },
            initial_tunings: Default::default(),
            color: None,
            emit_parameter_sets: true,
            cabac: true,
            transform_8x8: true,
        }
    }
}
