// Copyright 2022 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#[cfg(test)]
mod size_change_tests;
#[cfg(feature = "v4l2")]
mod v4l2;
#[cfg(feature = "vaapi")]
mod vaapi;

#[cfg(any(target_os = "linux", target_os = "android"))]
use std::os::fd::AsFd;
#[cfg(any(target_os = "linux", target_os = "android"))]
use std::os::fd::BorrowedFd;

use log::debug;

use crate::codec::vp9::parser::BitDepth;
use crate::codec::vp9::parser::Frame;
use crate::codec::vp9::parser::FrameType;
use crate::codec::vp9::parser::Header;
use crate::codec::vp9::parser::Parser;
use crate::codec::vp9::parser::Profile;
use crate::codec::vp9::parser::Segmentation;
use crate::codec::vp9::parser::MAX_SEGMENTS;
use crate::codec::vp9::parser::NUM_REF_FRAMES;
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
use crate::decoder::DecoderEvent;
use crate::decoder::StreamInfo;
use crate::Resolution;

/// Stateless backend methods specific to VP9.
pub trait StatelessVp9DecoderBackend:
    StatelessDecoderBackend + StatelessDecoderBackendPicture<Vp9>
{
    /// Called when new stream parameters are found.
    fn new_sequence(&mut self, header: &Header) -> StatelessBackendResult<()>;

    /// Allocate all resources required to process a new picture.
    fn new_picture(
        &mut self,
        timestamp: u64,
        alloc_cb: &mut dyn FnMut() -> Option<
            <<Self as StatelessDecoderBackend>::Handle as DecodedHandle>::Frame,
        >,
    ) -> NewPictureResult<Self::Picture>;

    /// Called when the decoder wants the backend to finish the decoding
    /// operations for `picture`.
    ///
    /// This call will assign the ownership of the BackendHandle to the Picture
    /// and then assign the ownership of the Picture to the Handle.
    fn submit_picture(
        &mut self,
        picture: Self::Picture,
        hdr: &Header,
        reference_frames: &[Option<Self::Handle>; NUM_REF_FRAMES],
        bitstream: &[u8],
        segmentation: &[Segmentation; MAX_SEGMENTS],
    ) -> StatelessBackendResult<Self::Handle>;
}

pub struct Vp9DecoderState<H: DecodedHandle> {
    /// VP9 bitstream parser.
    parser: Parser,

    /// The reference frames in use.
    reference_frames: [Option<H>; NUM_REF_FRAMES],

    /// The reference slots a frame that was not decoded would have refreshed, bit `i` for slot
    /// `i`: each still holds the frame before it, which no frame after it means.
    lost_references: u8,

    /// Per-segment data.
    segmentation: [Segmentation; MAX_SEGMENTS],

    /// Keeps track of the last values seen for negotiation purposes.
    negotiation_info: NegotiationInfo,
}

#[cfg(test)]
impl<H: DecodedHandle> Vp9DecoderState<H> {
    pub(super) fn double_negotiated_width(&mut self) {
        self.negotiation_info.coded_resolution.width *= 2;
    }

    pub(super) fn clear_reference_frames(&mut self) {
        self.reference_frames = Default::default();
    }

    pub(super) fn reference_frames(&self) -> &[Option<H>; NUM_REF_FRAMES] {
        &self.reference_frames
    }
}

impl<H> Default for Vp9DecoderState<H>
where
    H: DecodedHandle,
{
    fn default() -> Self {
        Self {
            parser: Default::default(),
            reference_frames: Default::default(),
            lost_references: 0,
            segmentation: Default::default(),
            negotiation_info: Default::default(),
        }
    }
}

impl<H> Vp9DecoderState<H>
where
    H: DecodedHandle,
{
    /// Refuse the frame of `header` if it shows or refers to a lost one, or to none at all: the
    /// decoder holds no frame at first and after a flush, which a frame of another size makes too,
    /// though it may be no key frame and predict from the frames before it.
    fn check_references(
        &self,
        header: &Header,
        keeps_failed_pictures: bool,
    ) -> Result<(), DecodeError> {
        let used = if header.show_existing_frame {
            1 << header.frame_to_show_map_idx
        } else if header.frame_type == FrameType::KeyFrame || header.intra_only {
            return Ok(());
        } else {
            header.ref_frame_idx.iter().fold(0u8, |used, slot| used | 1 << slot)
        };
        let lost = used & self.lost_references;
        if lost != 0 {
            return Err(DecodeError::LostReferences(anyhow::anyhow!(
                "the frame uses reference slots {lost:#010b}, whose frames were not decoded"
            )));
        }
        if !keeps_failed_pictures {
            let mut held =
                self.reference_frames.iter().enumerate().filter(|(_, held)| held.is_some());
            if !held.any(|(slot, _)| used & 1 << slot != 0) {
                return Err(DecodeError::LostReferences(anyhow::anyhow!(
                    "the frame uses reference slots {used:#010b}, which hold no frame"
                )));
            }
        }
        Ok(())
    }
}

/// Keeps track of the last values seen for negotiation purposes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct NegotiationInfo {
    /// The current coded resolution
    coded_resolution: Resolution,
    /// Cached value for bit depth
    bit_depth: BitDepth,
    /// Cached value for profile
    profile: Profile,
}

impl From<&Header> for NegotiationInfo {
    fn from(hdr: &Header) -> Self {
        NegotiationInfo {
            coded_resolution: Resolution { width: hdr.width, height: hdr.height },
            bit_depth: hdr.bit_depth,
            profile: hdr.profile,
        }
    }
}

/// [`StatelessCodec`] structure to use in order to create a VP9 stateless decoder.
///
/// # Accepted input
///
/// the VP9 specification requires the last byte of the chunk to contain the superframe marker.
/// Thus, a decoder using this codec processes exactly one encoded chunk per call to
/// [`StatelessDecoder::decode`], and always returns the size of the passed input if successful.
pub struct Vp9;

impl StatelessCodec for Vp9 {
    type FormatInfo = Header;
    type DecoderState<H: DecodedHandle, P> = Vp9DecoderState<H>;
}

impl<B> StatelessDecoder<Vp9, B>
where
    B: StatelessVp9DecoderBackend,
    B::Handle: Clone,
{
    fn update_references(
        reference_frames: &mut [Option<B::Handle>; NUM_REF_FRAMES],
        picture: &B::Handle,
        mut refresh_frame_flags: u8,
    ) -> anyhow::Result<()> {
        #[allow(clippy::needless_range_loop)]
        for i in 0..NUM_REF_FRAMES {
            if (refresh_frame_flags & 1) == 1 {
                debug!("Replacing reference frame {}", i);
                reference_frames[i] = Some(picture.clone());
            }

            refresh_frame_flags >>= 1;
        }

        Ok(())
    }

    /// Handle a frame which `show_existing_frame` flag is `true`: output the reference
    /// picture it names under `timestamp`, the timestamp of the chunk that shows it.
    fn handle_show_existing_frame(
        &mut self,
        frame_to_show_map_idx: u8,
        timestamp: u64,
        keeps_failed: bool,
    ) -> Result<(), DecodeError> {
        // Frame to be shown. Because the spec mandates that frame_to_show_map_idx references a
        // valid entry in the DPB, an non-existing index means that the stream is invalid.
        let idx = usize::from(frame_to_show_map_idx);
        let slot = self
            .codec
            .reference_frames
            .get(idx)
            .ok_or_else(|| anyhow::anyhow!("invalid reference frame index in header"))?;
        let Some(ref_frame) = slot.as_ref() else {
            if keeps_failed {
                // Empty slot: no error, no picture, no slot changes.
                return Ok(());
            }
            return Err(anyhow::anyhow!("empty reference frame referenced in frame header").into());
        };

        // We are done, no further processing needed.
        let decoded_handle = self.backend.duplicate_handle(ref_frame, timestamp);

        self.ready_queue.push(decoded_handle);

        Ok(())
    }

    /// Decode a single frame.
    fn handle_frame(&mut self, frame: &Frame, picture: B::Picture) -> Result<(), DecodeError> {
        let refresh_frame_flags = frame.header.refresh_frame_flags;

        Segmentation::update_segmentation(&mut self.codec.segmentation, &frame.header);

        let decoded_handle = self.backend.submit_picture(
            picture,
            &frame.header,
            &self.codec.reference_frames,
            frame.as_ref(),
            &self.codec.segmentation,
        )?;

        if self.blocking_mode == BlockingMode::Blocking {
            decoded_handle.sync()?;
        }

        // Do DPB management
        Self::update_references(
            &mut self.codec.reference_frames,
            &decoded_handle,
            refresh_frame_flags,
        )?;
        self.codec.lost_references &= !refresh_frame_flags;

        if frame.header.show_frame {
            self.ready_queue.push(decoded_handle);
        }

        Ok(())
    }

    fn negotiation_possible(&self, hdr: &Header, old_negotiation_info: &NegotiationInfo) -> bool {
        let negotiation_info = NegotiationInfo::from(hdr);

        if negotiation_info.coded_resolution.width == 0
            || negotiation_info.coded_resolution.height == 0
        {
            false
        } else {
            *old_negotiation_info != negotiation_info
        }
    }
}

impl<B> StatelessVideoDecoder for StatelessDecoder<Vp9, B>
where
    B: StatelessVp9DecoderBackend,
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
        let keeps_failed = self.backend.keeps_failed_pictures();
        let frames = self.codec.parser.parse_chunk(bitstream).map_err(|why| {
            // Which slots the chunk's frames refresh is not known: any. A header after a lost frame
            // is read against what the parser keeps of the frame before that one, and may be
            // refused for it.
            let prev_lost = std::mem::replace(&mut self.codec.lost_references, u8::MAX);
            if keeps_failed || prev_lost != 0 {
                DecodeError::LostReferences(anyhow::anyhow!(why))
            } else {
                DecodeError::ParseFrameError(why)
            }
        })?;

        self.wait_for_drc_flush()?;

        // With SVC, the first frame will usually be a key-frame, with
        // inter-frames carrying the other layers.
        //
        // We do not want each of those to be considered as a separate DRC
        // event. Not only that, allowing them to be will cause an infinite
        // loop.
        //
        // Instead, negotiate based on the largest spatial layer. That will be
        // enough to house the other layers in between.
        let largest_in_superframe = frames.iter().max_by(|&a, &b| {
            let a_res = Resolution::from((a.header.width, a.header.height));
            let b_res = Resolution::from((b.header.width, b.header.height));
            if a_res == b_res {
                std::cmp::Ordering::Equal
            } else if a_res.can_contain(b_res) {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Less
            }
        });

        if let Some(frame) = largest_in_superframe {
            if self.negotiation_possible(&frame.header, &self.codec.negotiation_info) {
                if matches!(self.decoding_state, DecodingState::Decoding) {
                    // DRC occurs when a key frame is seen, the format is different,
                    // and the decoder is already decoding frames.
                    self.flush()?;
                    self.decoding_state = DecodingState::FlushingForDRC;
                    // Start signaling the awaiting format event to process a format change.
                    self.awaiting_format_event.write(1).unwrap();
                    return Err(DecodeError::CheckEvents);
                }
                self.backend.new_sequence(&frame.header)?;
                self.await_format_change(frame.header.clone());
            } else if matches!(self.decoding_state, DecodingState::Reset) {
                // We can resume decoding since the decoding parameters have not changed.
                self.decoding_state = DecodingState::Decoding;
            }
        }

        match &mut self.decoding_state {
            // Skip input until we get information from the stream.
            DecodingState::AwaitingStreamInfo | DecodingState::Reset => (),
            // Ask the client to confirm the format before we can process this.
            DecodingState::FlushingForDRC | DecodingState::AwaitingFormat(_) => {
                // Start signaling the awaiting format event to process a format change.
                self.awaiting_format_event.write(1).unwrap();
                return Err(DecodeError::CheckEvents);
            }
            DecodingState::Decoding => {
                // First allocate all the pictures we need for this superframe. Short of
                // output buffers, ask for the ones not allocated yet: a show-existing
                // frame takes none.
                let num_required_pictures =
                    frames.iter().filter(|f| !f.header.show_existing_frame).count();
                let mut num_allocated_pictures = 0;
                let frames_with_pictures = frames
                    .into_iter()
                    .map(|frame| {
                        if frame.header.show_existing_frame {
                            Ok((frame, None))
                        } else {
                            self.backend
                                .new_picture(timestamp, alloc_cb)
                                .map_err(|e| match e {
                                    NewPictureError::OutOfOutputBuffers => {
                                        DecodeError::NotEnoughOutputBuffers(
                                            num_required_pictures - num_allocated_pictures,
                                        )
                                    }
                                    e => {
                                        // The chunk goes undecoded, whatever slots it refreshes.
                                        self.codec.lost_references = u8::MAX;
                                        DecodeError::from(e)
                                    }
                                })
                                .map(|picture| {
                                    num_allocated_pictures += 1;
                                    (frame, Some(picture))
                                })
                        }
                    })
                    .collect::<Result<Vec<_>, _>>()?;

                // Then process each frame.
                let mut frames = frames_with_pictures.into_iter();
                while let Some((frame, picture)) = frames.next() {
                    let handled = self
                        .codec
                        .check_references(&frame.header, keeps_failed)
                        .and_then(|()| match picture {
                            None => self.handle_show_existing_frame(
                                frame.header.frame_to_show_map_idx,
                                timestamp,
                                keeps_failed,
                            ),
                            Some(picture) => self.handle_frame(&frame, picture),
                        });
                    if let Err(e) = handled {
                        // The frames after it in the chunk go undecoded with it.
                        for frame in std::iter::once(&frame)
                            .chain(frames.as_slice().iter().map(|(frame, _)| frame))
                            .filter(|frame| !frame.header.show_existing_frame)
                        {
                            self.codec.lost_references |= frame.header.refresh_frame_flags;
                        }
                        return Err(e);
                    }
                }
            }
        }

        Ok(bitstream.len())
    }

    fn flush(&mut self) -> Result<(), DecodeError> {
        // Note: all the submitted frames are already in the ready queue.
        self.codec.reference_frames = Default::default();
        self.codec.lost_references = 0;
        self.decoding_state = DecodingState::Reset;

        Ok(())
    }

    fn next_event(&mut self) -> Option<DecoderEvent<B::Handle>> {
        self.query_next_event(|decoder, hdr| {
            decoder.codec.negotiation_info = hdr.into();
        })
    }

    fn stream_info(&self) -> Option<&StreamInfo> {
        self.backend.stream_info()
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn poll_fd(&self) -> BorrowedFd {
        self.epoll_fd.0.as_fd()
    }
}
