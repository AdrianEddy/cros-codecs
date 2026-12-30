// Copyright 2023 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#[cfg(any(target_os = "linux", target_os = "android"))]
use std::os::fd::AsFd;
#[cfg(any(target_os = "linux", target_os = "android"))]
use std::os::fd::BorrowedFd;

use anyhow::anyhow;

use crate::codec::av1::parser::FrameHeaderObu;
use crate::codec::av1::parser::FrameObu;
use crate::codec::av1::parser::FrameType;
use crate::codec::av1::parser::Obu;
use crate::codec::av1::parser::ObuAction;
use crate::codec::av1::parser::ObuType;
use crate::codec::av1::parser::ParsedObu;
use crate::codec::av1::parser::Parser;
use crate::codec::av1::parser::StreamInfo;
use crate::codec::av1::parser::TileGroupObu;
use crate::codec::av1::parser::NUM_REF_FRAMES;
use crate::decoder::stateless::DecodeError;
use crate::decoder::stateless::DecodingState;
use crate::decoder::stateless::NewPictureError;
use crate::decoder::stateless::NewPictureResult;
use crate::decoder::stateless::StatelessBackendResult;
use crate::decoder::stateless::StatelessCodec;
use crate::decoder::stateless::StatelessDecoder;
use crate::decoder::stateless::StatelessDecoderBackend;
use crate::decoder::stateless::StatelessDecoderBackendPicture;
use crate::decoder::stateless::StatelessVideoDecoder;
use crate::decoder::BlockingMode;
use crate::decoder::DecodedHandle;
use crate::Resolution;

#[cfg(test)]
mod frame_end_tests;
#[cfg(test)]
mod frame_size_tests;
#[cfg(test)]
mod repeated_sequence_tests;
#[cfg(test)]
mod retry_tests;
#[cfg(test)]
mod spatial_layer_tests;
#[cfg(feature = "v4l2")]
mod v4l2;
#[cfg(feature = "vaapi")]
mod vaapi;

/// Stateless backend methods specific to AV1.
pub trait StatelessAV1DecoderBackend:
    StatelessDecoderBackend + StatelessDecoderBackendPicture<Av1>
{
    /// Called when a new Sequence Header OBU is parsed, and only then: a frame may be smaller than
    /// the largest of its sequence, and its header, which
    /// [`new_picture`](StatelessAV1DecoderBackend::new_picture) is given, says so. The
    /// `highest_spatial_layer` argument refers to the maximum layer selected by
    /// the client through `set_operating_point()` and the scalability
    /// information present in the stream, if any.
    fn change_stream_info(&mut self, stream_info: &StreamInfo) -> StatelessBackendResult<()>;

    /// Called when the decoder determines that a new picture was found. The backend allocates all
    /// the resources it needs to process that picture.
    fn new_picture(
        &mut self,
        hdr: &FrameHeaderObu,
        timestamp: u64,
        alloc_cb: &mut dyn FnMut() -> Option<
            <<Self as StatelessDecoderBackend>::Handle as DecodedHandle>::Frame,
        >,
    ) -> NewPictureResult<Self::Picture>;

    /// Called to set the global parameters of a picture.
    fn begin_picture(
        &mut self,
        picture: &mut Self::Picture,
        stream_info: &StreamInfo,
        hdr: &FrameHeaderObu,
        reference_frames: &[Option<Self::Handle>; NUM_REF_FRAMES],
    ) -> StatelessBackendResult<()>;

    /// Called to dispatch a decode operation to the backend.
    #[allow(clippy::too_many_arguments)]
    fn decode_tile_group(
        &mut self,
        picture: &mut Self::Picture,
        tile_group: TileGroupObu,
    ) -> StatelessBackendResult<()>;

    /// Called when the decoder wants the backend to finish the decoding
    /// operations for `picture`. At this point, `decode_tile` has been called
    /// for all tiles.
    fn submit_picture(&mut self, picture: Self::Picture) -> StatelessBackendResult<Self::Handle>;

    /// A part of the picture can't be read. Nothing of it will be submitted; `submit_picture`
    /// still follows and returns a failed handle.
    fn fail_picture(&mut self, _picture: &mut Self::Picture, _why: &str) {}

    /// Called when a `show_existing_frame` triggers a reference-frame-store refresh
    /// — its shown frame is a `KEY_FRAME`, so `refresh_frame_flags == allFrames` and
    /// [`submit_frame`](StatelessDecoder::submit_frame) rotates every
    /// `reference_frames[i]` to the shown handle. A `show_existing_frame` never
    /// reaches [`new_picture`](StatelessAV1DecoderBackend::new_picture) /
    /// [`begin_picture`](StatelessAV1DecoderBackend::begin_picture) /
    /// [`submit_picture`](StatelessAV1DecoderBackend::submit_picture), so a backend
    /// that mirrors per-reference metadata alongside the DPB uses this hook to keep
    /// that mirror in lock-step with the reference-store rotation. No-op by default.
    fn show_existing_frame_refresh(&mut self, _hdr: &FrameHeaderObu) {}
}

/// State of the picture being currently decoded.
///
/// Stored between calls to [`StatelessDecoder::decode_tile_group`] that belong to the same
/// picture.
enum CurrentPicState<H: DecodedHandle, P> {
    /// A regular frame
    RegularFrame {
        /// Data for the current picture as extracted from the stream.
        header: FrameHeaderObu,
        /// Backend-specific data for that picture.
        backend_picture: P,
    },

    /// A frame that has 'show_existing_frame' set.
    ShowExistingFrame {
        /// Data for the current picture as extracted from the stream.
        header: FrameHeaderObu,
        /// The reference picture this frame points to, as a handle that shows it at
        /// the timestamp of the temporal unit holding this frame
        /// ([`StatelessDecoderBackend::duplicate_handle`]).
        handle: H,
    },
}

pub struct AV1DecoderState<H: DecodedHandle, P> {
    /// AV1 bitstream parser.
    parser: Parser,

    /// The reference frames in use.
    reference_frames: [Option<H>; NUM_REF_FRAMES],

    /// The reference slots a frame that was not decoded would have refreshed, bit `i` for slot
    /// `i`: each still holds the frame before it, which no frame after it means.
    lost_references: u32,

    /// Keeps track of the last values seen for negotiation purposes.
    stream_info: Option<StreamInfo>,

    /// The picture currently being decoded. We need to preserve it between
    /// calls to `decode` because multiple tiles will be processed in different
    /// calls to `decode`.
    current_pic: Option<CurrentPicState<H, P>>,

    /// Keep track of the number of frames we've processed for logging purposes.
    frame_count: u32,

    /// For SVC streams, we only want to output the highest layer possible given
    /// the choice of operating point.
    highest_spatial_layer: Option<u32>,

    /// The picture of the highest layer so far in a temporal unit that has not had
    /// `highest_spatial_layer` yet: the one to output if the unit ends without it.
    lower_layer: Option<H>,

    /// Set once a tile group of the picture in progress failed (when `keeps_failed_pictures()` is
    /// `true`), so remaining tile groups of that picture are skipped.
    skip_tiles: bool,
}

#[cfg(test)]
impl<H: DecodedHandle, P> AV1DecoderState<H, P> {
    pub(super) fn clear_reference_frames(&mut self) {
        self.reference_frames = Default::default();
    }

    pub(super) fn reference_frames(&self) -> &[Option<H>; NUM_REF_FRAMES] {
        &self.reference_frames
    }
}

impl<H, P> Default for AV1DecoderState<H, P>
where
    H: DecodedHandle,
{
    fn default() -> Self {
        Self {
            parser: Default::default(),
            reference_frames: Default::default(),
            lost_references: 0,
            stream_info: Default::default(),
            current_pic: Default::default(),
            frame_count: Default::default(),
            highest_spatial_layer: Default::default(),
            lower_layer: Default::default(),
            skip_tiles: false,
        }
    }
}

/// Every reference slot, as a bit each.
const ALL_REFERENCES: u32 = (1 << NUM_REF_FRAMES) - 1;

impl<H, P> AV1DecoderState<H, P>
where
    H: DecodedHandle,
{
    /// The frame of `header` is not decoded: the slots it refreshes are lost, and what the parser
    /// keeps of the frames in them moves on, as the headers after it are coded against it.
    fn lose_frame(&mut self, header: &FrameHeaderObu) {
        self.lost_references |= header.refresh_frame_flags;
        if self.parser.ref_frame_update(header).is_err() {
            self.lost_references = ALL_REFERENCES;
        }
    }

    /// A fault ends the unit being decoded: the caller cannot tell where in it to go on, and drops
    /// the rest. Unless the frame at fault was the last of it, with its header read (`frame_known`:
    /// that frame is accounted for, or is the current one), which slots were lost is unknown: any.
    fn drop_unit(&mut self, frame_known: bool) {
        if let Some(CurrentPicState::RegularFrame { header, .. }) = self.current_pic.take() {
            self.lose_frame(&header);
        }
        if !frame_known {
            self.lost_references = ALL_REFERENCES;
        }
        self.skip_tiles = false;
        self.parser.abandon_frame();
    }

    /// The error for a unit the parser refused with `why`. A header after a lost frame is read
    /// against what the parser keeps of the frame before that one, and may be refused for it.
    /// When `report_as_lost` is `true`, the refusal is reported directly as `LostReferences`.
    fn refused(&self, why: String, report_as_lost: bool) -> DecodeError {
        if report_as_lost || self.lost_references != 0 {
            DecodeError::LostReferences(anyhow!(why))
        } else {
            DecodeError::ParseFrameError(why)
        }
    }

    /// Refuse the frame of `header` if it shows or refers to a lost one, or to none at all: a new
    /// sequence that does not start with a key frame leaves the decoder without any.
    fn check_references(
        &self,
        header: &FrameHeaderObu,
        keeps_failed_pictures: bool,
    ) -> Result<(), DecodeError> {
        let used = if header.show_existing_frame {
            1 << header.frame_to_show_map_idx
        } else if header.frame_is_intra {
            return Ok(());
        } else {
            header.ref_frame_idx.iter().fold(0u32, |used, slot| used | 1 << slot)
        };
        let lost = used & self.lost_references;
        if lost != 0 {
            return Err(DecodeError::LostReferences(anyhow!(
                "the frame uses reference slots {lost:#010b}, whose frames were not decoded"
            )));
        }
        if !keeps_failed_pictures {
            let mut held =
                self.reference_frames.iter().enumerate().filter(|(_, held)| held.is_some());
            if !held.any(|(slot, _)| used & 1 << slot != 0) {
                return Err(DecodeError::LostReferences(anyhow!(
                    "the frame uses reference slots {used:#010b}, which hold no frame"
                )));
            }
        }
        Ok(())
    }
}

/// [`StatelessCodec`] structure to use in order to create a AV1 stateless decoder.
///
/// # Accepted input
///
/// the VP9 specification requires the last byte of the chunk to contain the superframe marker.
/// Thus, a decoder using this codec processes exactly one encoded chunk per call to
/// [`StatelessDecoder::decode`], and always returns the size of the passed input if successful.
pub struct Av1;

impl StatelessCodec for Av1 {
    type FormatInfo = StreamInfo;
    type DecoderState<H: DecodedHandle, P> = AV1DecoderState<H, P>;
}

impl<B> StatelessDecoder<Av1, B>
where
    B: StatelessAV1DecoderBackend,
    B::Handle: Clone,
{
    fn decode_frame_header(
        &mut self,
        frame_header: FrameHeaderObu,
        timestamp: u64,
        alloc_cb: &mut dyn FnMut() -> Option<
            <<B as StatelessDecoderBackend>::Handle as DecodedHandle>::Frame,
        >,
    ) -> Result<(), DecodeError> {
        log::debug!("Processing frame {} with timestamp {}", self.codec.frame_count, timestamp);

        let keeps_failed = self.backend.keeps_failed_pictures();
        self.codec
            .check_references(&frame_header, keeps_failed)
            .inspect_err(|_| self.codec.lose_frame(&frame_header))?;

        if frame_header.show_existing_frame {
            let Some(ref_frame) =
                self.codec.reference_frames[frame_header.frame_to_show_map_idx as usize].as_ref()
            else {
                if keeps_failed {
                    // Empty slot: no error, no picture, no slot changes.
                    return Ok(());
                }
                return Err(anyhow!("Broken stream: no reference picture to display").into());
            };
            // The picture comes out under this temporal unit's timestamp, not under
            // the one of the unit that decoded it.
            self.codec.current_pic = Some(CurrentPicState::ShowExistingFrame {
                header: frame_header,
                handle: self.backend.duplicate_handle(ref_frame, timestamp),
            });
        } else if let Some(stream_info) = &self.codec.stream_info {
            let mut backend_picture =
                match self.backend.new_picture(&frame_header, timestamp, alloc_cb) {
                    Ok(picture) => picture,
                    Err(e) => {
                        if matches!(e, NewPictureError::BackendError(_)) {
                            self.codec.lose_frame(&frame_header);
                        }
                        return Err(e.into());
                    }
                };

            let begun = self.backend.begin_picture(
                &mut backend_picture,
                stream_info,
                &frame_header,
                &self.codec.reference_frames,
            );
            begun.inspect_err(|_| self.codec.lose_frame(&frame_header))?;

            self.codec.current_pic = Some(CurrentPicState::RegularFrame {
                header: frame_header.clone(),
                backend_picture,
            });
        } else {
            log::warn!("invalid stream: frame header received while no valid sequence ongoing");
        }

        Ok(())
    }

    fn decode_tile_group(&mut self, tile_group: TileGroupObu) -> Result<(), DecodeError> {
        let picture = match self.codec.current_pic.as_mut() {
            Some(CurrentPicState::RegularFrame { backend_picture, .. }) => backend_picture,
            Some(CurrentPicState::ShowExistingFrame { .. }) => {
                return Err(DecodeError::DecoderError(anyhow!(
                    "Broken stream: cannot decode a tile group for a frame with show_existing_frame set"
                )));
            }
            None => {
                return Err(DecodeError::DecoderError(anyhow!(
                    "Broken stream: cannot decode a tile group without first decoding a frame header"
                )));
            }
        };

        if let Err(err) = self.backend.decode_tile_group(picture, tile_group) {
            if let Some(CurrentPicState::RegularFrame { header, .. }) =
                self.codec.current_pic.take()
            {
                self.codec.lose_frame(&header);
            }
            return Err(err.into());
        }
        Ok(())
    }

    fn decode_frame(
        &mut self,
        frame: FrameObu,
        timestamp: u64,
        alloc_cb: &mut dyn FnMut() -> Option<
            <<B as StatelessDecoderBackend>::Handle as DecodedHandle>::Frame,
        >,
    ) -> Result<(), DecodeError> {
        let FrameObu { header, tile_group } = frame;
        self.decode_frame_header(header, timestamp, alloc_cb)?;
        self.decode_tile_group(tile_group)?;
        Ok(())
    }

    fn submit_frame(&mut self, timestamp: u64) -> Result<(), DecodeError> {
        log::debug!("Finishing frame {} with timestamp: {}", self.codec.frame_count, timestamp);

        let picture = self.codec.current_pic.take();

        let (handle, header) = match picture {
            Some(CurrentPicState::RegularFrame { header, backend_picture }) => {
                let submitted = self.backend.submit_picture(backend_picture);
                let handle = submitted.inspect_err(|_| self.codec.lose_frame(&header))?;

                if self.blocking_mode == BlockingMode::Blocking {
                    handle.sync().inspect_err(|_| self.codec.lose_frame(&header))?;
                }
                (handle, header)
            }
            Some(CurrentPicState::ShowExistingFrame { header, handle }) => (handle, header),
            None => return Err(anyhow!("Broken stream: no picture to submit").into()),
        };

        let update_refs = if header.show_existing_frame {
            header.frame_type == FrameType::KeyFrame
        } else {
            true
        };

        if update_refs {
            if header.show_existing_frame {
                // A show_existing_frame bypasses submit_picture (the backend never
                // sees it), yet still refreshes the reference-frame store below; let
                // the backend mirror that refresh before the rotation runs.
                self.backend.show_existing_frame_refresh(&header);
            }

            let mut refresh_frame_flags = header.refresh_frame_flags;

            #[allow(clippy::needless_range_loop)]
            for i in 0..NUM_REF_FRAMES {
                if (refresh_frame_flags & 1) == 1 {
                    log::debug!(
                        "Replacing reference frame {} to new timestamp {} on frame count: {}",
                        i,
                        timestamp,
                        self.codec.frame_count
                    );
                    self.codec.reference_frames[i] = Some(handle.clone());
                    self.codec.lost_references &= !(1 << i);
                }

                refresh_frame_flags >>= 1;
            }
        }

        let show_existing_frame = header.show_existing_frame;
        if header.show_frame || show_existing_frame {
            match self.codec.highest_spatial_layer {
                None => self.ready_queue.push(handle),
                Some(highest_spatial_layer) => {
                    if header.obu_header.spatial_id >= highest_spatial_layer {
                        self.codec.lower_layer = None;
                        self.ready_queue.push(handle);
                    } else {
                        self.codec.lower_layer = Some(handle);
                    }
                }
            }
        }

        self.codec.parser.ref_frame_update(&header).map_err(|err| anyhow!(err))?;
        self.codec.frame_count += 1;
        Ok(())
    }

    /// Fail the picture in progress immediately, skip remaining tiles of the frame, and submit
    /// the failed picture so its handle enters refreshed slots.
    fn fail_and_submit_current_pic(&mut self, timestamp: u64, why: &str) -> Result<(), DecodeError> {
        if let Some(CurrentPicState::RegularFrame { backend_picture, .. }) =
            self.codec.current_pic.as_mut()
        {
            self.backend.fail_picture(backend_picture, why);
        }
        self.codec.skip_tiles = true;
        self.codec.parser.finish_frame();
        if self.codec.current_pic.is_some() {
            self.submit_frame(timestamp)?;
        }
        Ok(())
    }

    /// Handle an incomplete picture in progress whose remaining tiles never arrived:
    /// - under `keeps_failed`, fail and submit a failed handle once;
    /// - otherwise, drop the incomplete picture and mark its refreshed slots lost.
    fn fail_incomplete_current_pic(
        &mut self,
        timestamp: u64,
        keeps_failed: bool,
        why: &str,
    ) -> Result<(), DecodeError> {
        if keeps_failed {
            self.fail_and_submit_current_pic(timestamp, why)?;
        } else {
            self.codec.drop_unit(true);
        }
        Ok(())
    }

    /// Submit a complete picture once its last tile has arrived, or fail/drop an incomplete
    /// picture if the temporal unit ended before its last tile.
    fn finish_or_submit_pic(
        &mut self,
        timestamp: u64,
        last_of_unit: bool,
        keeps_failed: bool,
    ) -> Result<(), DecodeError> {
        if self.codec.current_pic.is_none() {
            return Ok(());
        }
        if !self.codec.parser.is_in_frame() {
            self.submit_frame(timestamp)?;
        } else if last_of_unit {
            self.fail_incomplete_current_pic(
                timestamp,
                keeps_failed,
                "Broken stream: temporal unit ended before the frame's last tile",
            )?;
        }
        Ok(())
    }

    /// The temporal unit is over: output the highest layer it had, if that is not the highest of
    /// the operating point, which was output when it came (7.18.1).
    fn end_temporal_unit(&mut self) {
        self.codec.skip_tiles = false;
        if let Some(handle) = self.codec.lower_layer.take() {
            self.ready_queue.push(handle);
        }
    }

    /// Process one OBU of a temporal unit, `last_of_unit` when nothing of the unit follows it.
    fn process_obu(
        &mut self,
        timestamp: u64,
        obu: Obu,
        last_of_unit: bool,
        alloc_cb: &mut dyn FnMut() -> Option<
            <<B as StatelessDecoderBackend>::Handle as DecodedHandle>::Frame,
        >,
    ) -> Result<(), DecodeError> {
        let is_decode_op = matches!(
            obu.header.obu_type,
            ObuType::Frame | ObuType::FrameHeader | ObuType::TileGroup
        );

        if is_decode_op {
            match self.decoding_state {
                /* we want to be here */
                DecodingState::Decoding => (),

                /* otherwise... */
                DecodingState::AwaitingStreamInfo => {
                    /* Skip input until we get information from the stream. */
                    return Ok(());
                }
                /* Ask the client to confirm the format before we can process this. */
                DecodingState::FlushingForDRC | DecodingState::AwaitingFormat(_) => {
                    // Start signaling the awaiting format event to process a format change.
                    self.awaiting_format_event.write(1).unwrap();
                    return Err(DecodeError::CheckEvents);
                }

                DecodingState::Reset => {
                    if self
                        .codec
                        .parser
                        .show_existing_frame_slot(&obu)
                        .map_err(DecodeError::ParseFrameError)?
                        .is_some()
                    {
                        return Ok(());
                    }

                    let mut parser = self.codec.parser.clone();

                    let is_key_frame = match obu.header.obu_type {
                        ObuType::Frame | ObuType::FrameHeader => {
                            let fh = parser
                                .parse_frame_header_obu(&obu)
                                .map_err(DecodeError::ParseFrameError)?;
                            !fh.show_existing_frame && fh.frame_type == FrameType::KeyFrame
                        }
                        _ => false,
                    };

                    /* we can only resume from key frames */
                    if !is_key_frame {
                        return Ok(());
                    } else {
                        self.decoding_state = DecodingState::Decoding;
                    }
                }
            }
        }

        /* We are in `Decoding` state if we reached here */

        if obu.header.obu_type == ObuType::TileGroup && self.codec.skip_tiles {
            return Ok(());
        }

        let keeps_failed = self.backend.keeps_failed_pictures();

        if keeps_failed {
            if let Some(slot) = self
                .codec
                .parser
                .show_existing_frame_slot(&obu)
                .map_err(DecodeError::ParseFrameError)?
            {
                if self.codec.reference_frames[slot].is_none()
                    && (self.codec.lost_references & (1 << slot)) == 0
                {
                    self.codec.skip_tiles = false;
                    // Empty slot: no error, no picture, no slot changes.
                    return Ok(());
                }
            }
        }

        if keeps_failed && obu.header.obu_type == ObuType::Frame {
            self.codec.skip_tiles = false;
            if self.codec.parser.is_in_frame() {
                return Err(DecodeError::ParseFrameError(
                    "Broken stream: a frame OBU before the last tile of the frame before".into(),
                ));
            }
            let frame_header = self
                .codec
                .parser
                .parse_frame_header_obu(&obu)
                .map_err(DecodeError::ParseFrameError)?;
            let header_bytes = frame_header.header_bytes;
            self.decode_frame_header(frame_header, timestamp, alloc_cb)?;
            match self.codec.parser.parse_tile_group_after_header(obu, header_bytes) {
                Ok(tile_group) => {
                    if let Err(err) = self.decode_tile_group(tile_group) {
                        if matches!(err, DecodeError::BackendError(_)) {
                            return Err(err);
                        }
                        self.fail_and_submit_current_pic(timestamp, &err.to_string())?;
                        return Ok(());
                    }
                }
                Err(why) => {
                    self.fail_and_submit_current_pic(timestamp, &why)?;
                    return Ok(());
                }
            }
            return self.finish_or_submit_pic(timestamp, last_of_unit, keeps_failed);
        }

        if keeps_failed && obu.header.obu_type == ObuType::TileGroup {
            match self.codec.parser.parse_obu(obu) {
                Ok(ParsedObu::TileGroup(tile_group)) => {
                    if let Err(err) = self.decode_tile_group(tile_group) {
                        if matches!(err, DecodeError::BackendError(_)) {
                            return Err(err);
                        }
                        self.fail_and_submit_current_pic(timestamp, &err.to_string())?;
                        return Ok(());
                    }
                    return self.finish_or_submit_pic(timestamp, last_of_unit, keeps_failed);
                }
                Err(why)
                    if matches!(self.codec.current_pic, Some(CurrentPicState::RegularFrame { .. })) =>
                {
                    self.fail_and_submit_current_pic(timestamp, &why)?;
                    return Ok(());
                }
                Err(why) => {
                    return Err(DecodeError::ParseFrameError(why));
                }
                _ => unreachable!("parse_obu on TileGroup returns TileGroup"),
            }
        }

        let was_in_frame = self.codec.parser.is_in_frame();
        let parsed = self.codec.parser.parse_obu(obu).map_err(DecodeError::ParseFrameError)?;

        match parsed {
            ParsedObu::SequenceHeader(sequence) => {
                // The sequence in force is the one awaiting the client's confirmation, if any.
                let stream_info = match &self.decoding_state {
                    DecodingState::AwaitingFormat(awaited) => Some(awaited),
                    _ => self.codec.stream_info.as_ref(),
                };
                let sequence_differs = match stream_info {
                    Some(old_stream_info) => !old_stream_info.seq_header.is_repeated_by(&sequence),
                    None => true,
                };

                if matches!(self.decoding_state, DecodingState::AwaitingStreamInfo)
                    || sequence_differs
                {
                    if self.codec.current_pic.is_some() {
                        return Err(DecodeError::DecoderError(anyhow!(
                                "broken stream: a picture is being decoded while a new sequence header is encountered"
                            )));
                    }

                    /* make sure we sync *before* we clear any state in the backend */
                    for f in &mut self.ready_queue.queue {
                        /* TODO: this fixes av1-1-b8-03-sizeup on Intel
                         * gen12, but we apparently do not do the same in
                         * VP9. How is it that we do not get similar crashes there?
                         *
                         * TODO: syncing before calling new_sequence() in VP9 may fix some tests
                         */
                        f.sync()?;
                    }

                    log::debug!(
                        "found new sequence, resolution: {:?}, profile: {:?}, bit depth: {:?}",
                        Resolution::from((
                            sequence.max_frame_width_minus_1 as u32 + 1,
                            sequence.max_frame_height_minus_1 as u32 + 1
                        )),
                        sequence.seq_profile,
                        sequence.bit_depth
                    );
                    // No frame refers to the sequence before: this one starts at a shown key
                    // frame. A backend that mapped those pictures would look for them in the
                    // decode context it creates for this one.
                    self.codec.reference_frames = Default::default();
                    /* there is nothing to drain, much like vp8 and vp9 */
                    self.codec.highest_spatial_layer = self.codec.parser.highest_operating_point();

                    let stream_info = StreamInfo { seq_header: sequence };
                    self.backend.change_stream_info(&stream_info)?;
                    self.await_format_change(stream_info);
                }
            }
            ParsedObu::FrameHeader(frame_header) => {
                self.codec.skip_tiles = false;
                if !(was_in_frame && self.codec.current_pic.is_some()) {
                    self.decode_frame_header(frame_header, timestamp, alloc_cb)?;
                }
            }
            ParsedObu::TileGroup(tile_group) => {
                self.decode_tile_group(tile_group)?;
            }
            ParsedObu::Frame(frame) => {
                self.decode_frame(frame, timestamp, alloc_cb)?;
            }
            ParsedObu::TemporalDelimiter => {
                self.codec.skip_tiles = false;
                if self.codec.current_pic.is_some() {
                    self.fail_incomplete_current_pic(
                        timestamp,
                        keeps_failed,
                        "Broken stream: temporal delimiter before the frame's last tile",
                    )?;
                }
                self.end_temporal_unit();
            }
            ParsedObu::TileList => {
                return Err(DecodeError::DecoderError(anyhow!(
                    "large tile scale mode is not supported"
                )));
            }
            other => {
                log::debug!("skipping OBU of type {:?}", other.obu_type());
            }
        }

        /* Submit a frame with its last tile, as we need to update the DPB and the reference info
         * state *before* parsing the next frame's header. One whose last tiles do not come is
         * failed or dropped at the end of its temporal unit, never committed as valid. */
        self.finish_or_submit_pic(timestamp, last_of_unit, keeps_failed)
    }
}

impl<B> StatelessVideoDecoder for StatelessDecoder<Av1, B>
where
    B: StatelessAV1DecoderBackend,
    B::Handle: Clone + 'static,
{
    type Handle = B::Handle;

    /// Decode an AV1 stream.
    ///
    /// `bitstream` should initially be submitted as a whole temporal unit, however a call to this
    /// method will only consume a single OBU. The caller must be careful to check the return value
    /// and resubmit the remainder if the whole bitstream has not been consumed.
    fn decode(
        &mut self,
        timestamp: u64,
        bitstream: &[u8],
        alloc_cb: &mut dyn FnMut() -> Option<
            <<B as StatelessDecoderBackend>::Handle as DecodedHandle>::Frame,
        >,
    ) -> Result<usize, DecodeError> {
        let keeps_failed = self.backend.keeps_failed_pictures();
        let position = self.codec.parser.position();
        let (obu_length, obu) = match self.codec.parser.read_obu(bitstream) {
            Ok(ObuAction::Process(obu)) => (obu.bytes_used, Some(obu)),
            // This OBU should be dropped.
            Ok(ObuAction::Drop(length)) => (length as usize, None),
            Err(why) => {
                let refused = self.codec.refused(why, keeps_failed);
                self.codec.drop_unit(false);
                self.end_temporal_unit();
                return Err(refused);
            }
        };
        let last_of_unit = bitstream.len() == obu_length;
        let obu_type = obu.as_ref().map(|o| o.header.obu_type);

        let processed = match obu {
            Some(obu) => self.process_obu(timestamp, obu, last_of_unit, alloc_cb),
            None => self.finish_or_submit_pic(timestamp, last_of_unit, keeps_failed),
        };
        match processed {
            Ok(()) => {
                if last_of_unit {
                    self.end_temporal_unit();
                }
                Ok(obu_length)
            }
            // The OBU comes again.
            Err(e @ (DecodeError::NotEnoughOutputBuffers(_) | DecodeError::CheckEvents)) => {
                self.codec.parser.rewind(position);
                Err(e)
            }
            Err(DecodeError::ParseFrameError(why)) => {
                let is_seq_hdr = matches!(obu_type, Some(ObuType::SequenceHeader));
                let refused = self.codec.refused(why, keeps_failed && !is_seq_hdr);
                self.codec.drop_unit(false);
                self.end_temporal_unit();
                Err(refused)
            }
            Err(e) => {
                self.codec.drop_unit(last_of_unit);
                self.end_temporal_unit();
                Err(e)
            }
        }
    }

    fn flush(&mut self) -> Result<(), super::DecodeError> {
        // Note: all the other submitted frames are already in the ready queue.
        self.end_temporal_unit();
        self.codec.reference_frames = Default::default();
        self.codec.lost_references = 0;
        self.codec.current_pic = None;
        self.codec.skip_tiles = false;
        self.codec.parser.abandon_frame();
        self.decoding_state = DecodingState::Reset;

        Ok(())
    }

    fn stream_info(&self) -> Option<&crate::decoder::StreamInfo> {
        self.backend.stream_info()
    }

    fn next_event(&mut self) -> Option<crate::decoder::DecoderEvent<B::Handle>> {
        self.query_next_event(|decoder, stream_info| {
            decoder.codec.stream_info = Some(stream_info.clone());
        })
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn poll_fd(&self) -> BorrowedFd {
        self.epoll_fd.0.as_fd()
    }
}
