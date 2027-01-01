// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! A host-only decoder backend for the stateless decoders' tests: it decodes
//! nothing, numbers the pictures it is asked to decode, records the timestamp
//! each was decoded under, and hands out handles that say which picture they
//! show. Each codec's backend trait is implemented beside the tests that drive
//! it (`show_existing_frame_tests` for AV1 and VP9, `h264::mvc_tests`,
//! `h265::forget_stream_tests`). Asked to, it fails one submit
//! ([`HostBackend::fail_next_submit`]).

use std::cell::Cell;
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

use crate::codec::h264::picture::Field;
use crate::decoder::stateless::h264::MissingRef;
use crate::decoder::stateless::DecodeError;
use crate::decoder::stateless::NewPictureError;
use crate::decoder::stateless::NewPictureResult;
use crate::decoder::stateless::StatelessBackendError;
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
use crate::video_frame::ReadMapping;
use crate::video_frame::VideoFrame;
use crate::video_frame::WriteMapping;
use crate::DecodedFormat;
use crate::Fourcc;
use crate::Resolution;

/// A frame with no memory: the backend decodes nothing into it.
#[derive(Debug)]
pub(super) struct HostFrame;

impl VideoFrame for HostFrame {
    #[cfg(feature = "v4l2")]
    type NativeHandle = v4l2r::memory::MmapHandle;

    #[cfg(feature = "vaapi")]
    type MemDescriptor = ();
    #[cfg(feature = "vaapi")]
    type NativeHandle = libva::Surface<()>;

    fn fourcc(&self) -> Fourcc {
        Fourcc::from(b"NV12")
    }

    fn resolution(&self) -> Resolution {
        Resolution { width: 0, height: 0 }
    }

    fn get_plane_size(&self) -> Vec<usize> {
        unreachable!("the host backend maps no frame")
    }

    fn get_plane_pitch(&self) -> Vec<usize> {
        unreachable!("the host backend maps no frame")
    }

    fn map<'a>(&'a self) -> Result<Box<dyn ReadMapping<'a> + 'a>, String> {
        unreachable!("the host backend maps no frame")
    }

    fn map_mut<'a>(&'a mut self) -> Result<Box<dyn WriteMapping<'a> + 'a>, String> {
        unreachable!("the host backend maps no frame")
    }

    #[cfg(feature = "v4l2")]
    fn fill_v4l2_plane(&self, _index: usize, _plane: &mut v4l2r::bindings::v4l2_plane) {
        unreachable!("the host backend queues no V4L2 buffer")
    }

    #[cfg(feature = "v4l2")]
    fn process_dqbuf(
        &mut self,
        _device: Arc<v4l2r::device::Device>,
        _format: &v4l2r::Format,
        _buf: &v4l2r::ioctl::V4l2Buffer,
    ) {
        unreachable!("the host backend queues no V4L2 buffer")
    }

    #[cfg(feature = "vaapi")]
    fn to_native_handle(
        &self,
        _display: &Rc<libva::Display>,
    ) -> Result<Self::NativeHandle, String> {
        unreachable!("the host backend creates no VA surface")
    }
}

/// A picture the host backend was asked to decode: its decode order, the
/// timestamp it was decoded under, and the pictures it names as references
/// (`None` where the decoder holds no picture).
#[derive(Debug)]
pub(super) struct HostPicture {
    pub(super) index: usize,
    pub(super) decoded_at: u64,
    pub(super) references: Vec<Option<Rc<HostPicture>>>,
    pub(super) failed: bool,
    pub(super) fail_reason: Option<String>,
    pub(super) missing_refs: Vec<MissingRef>,
    pub(super) hevc_present_pocs: Vec<i32>,
    pub(super) hevc_missing_pocs: Vec<(i32, bool)>,
    pub(super) only_field: Cell<Option<Field>>,
    frame: Arc<HostFrame>,
}

#[derive(Clone, Debug)]
pub(super) struct HostHandle {
    pub(super) picture: Rc<HostPicture>,
    pub(super) timestamp: u64,
}

impl DecodedHandle for HostHandle {
    type Frame = HostFrame;

    fn video_frame(&self) -> Arc<HostFrame> {
        Arc::clone(&self.picture.frame)
    }

    fn only_field(&self) -> Option<Field> {
        self.picture.only_field.get()
    }

    fn timestamp(&self) -> u64 {
        self.timestamp
    }

    fn coded_resolution(&self) -> Resolution {
        Resolution { width: 0, height: 0 }
    }

    fn display_resolution(&self) -> Resolution {
        Resolution { width: 0, height: 0 }
    }

    fn is_ready(&self) -> bool {
        true
    }

    fn sync(&self) -> anyhow::Result<()> {
        Ok(())
    }
}

/// The picture being decoded: its timestamp, the frame `alloc_cb` gave it, and the references
/// named for it so far ([`Self::name_references`]).
pub(super) struct PendingPicture {
    timestamp: u64,
    frame: HostFrame,
    references: Vec<Option<Rc<HostPicture>>>,
    failed: bool,
    fail_reason: Option<String>,
    missing_refs: Vec<MissingRef>,
    hevc_present_pocs: Vec<i32>,
    hevc_missing_pocs: Vec<(i32, bool)>,
    /// The first field, where this is the second one of a frame.
    first_field: Option<Rc<HostPicture>>,
}

impl PendingPicture {
    pub(super) fn timestamp(&self) -> u64 {
        self.timestamp
    }

    /// Record the pictures the picture being decoded names as references.
    pub(super) fn name_references<'a>(
        &mut self,
        references: impl IntoIterator<Item = Option<&'a HostHandle>>,
    ) {
        self.references
            .extend(references.into_iter().map(|r| r.map(|handle| Rc::clone(&handle.picture))));
    }

    pub(super) fn mark_failed(&mut self, why: &str) {
        self.failed = true;
        self.fail_reason = Some(why.to_string());
    }

    pub(super) fn add_missing_ref(&mut self, which: MissingRef) {
        self.missing_refs.push(which);
    }

    pub(super) fn record_hevc_rps(&mut self, present_pocs: Vec<i32>, missing_pocs: Vec<(i32, bool)>) {
        self.hevc_present_pocs = present_pocs;
        self.hevc_missing_pocs = missing_pocs;
    }
}

/// What a codec says of a picture's place in output order.
pub(super) struct Place {
    /// Whether it begins a coded video sequence, whose order counts start over.
    pub(super) begins_sequence: bool,
    pub(super) order_count: i32,
    /// Whether it is to be shown at all.
    pub(super) shown: bool,
    /// Whether it has those waiting before it discarded (`no_output_of_prior_pics_flag`).
    pub(super) discards_prior: bool,
}

/// A frame that the host backend was given to decode.
#[derive(Clone, Debug)]
pub(super) struct PlacedFrame {
    pub(super) decoded_at: u64,
    pub(super) second_field_at: Option<u64>,
    /// Its coded video sequence, by number, and its order count.
    pub(super) order: (u32, i32),
    pub(super) shown: bool,
    pub(super) discards_prior: bool,
}

#[derive(Default)]
pub(super) struct HostBackend {
    stream_info: Option<StreamInfo>,
    /// The size of every sequence published ([`Self::negotiate`]), in order.
    negotiated: Vec<Resolution>,
    decoded: Cell<usize>,
    /// How many times `new_picture` succeeded in allocating a surface.
    allocated: Cell<usize>,
    /// Whether the next submit fails ([`Self::fail_next_submit`]).
    fail_next_submit: Cell<bool>,
    /// Every frame it was given, in decoding order ([`Self::place`]).
    pub(super) placed: RefCell<Vec<PlacedFrame>>,
    /// Opt-in F11b mode: keeps failed pictures and reports missing references.
    keeps_failed_pictures: bool,
    /// Of every H.264 slice, the time of its picture and the fields it named as references, each
    /// by the time of the surface it lies in.
    pub(super) slices: RefCell<Vec<(u64, Vec<(usize, Field)>)>>,
    /// Every missing H.264 reference it was told of, with the time of the picture.
    pub(super) missing: RefCell<Vec<(u64, MissingRef)>>,
}

impl HostBackend {
    pub(super) fn with_failed_pictures() -> Self {
        Self { keeps_failed_pictures: true, ..Default::default() }
    }

    /// Publish a sequence of `width` x `height` pictures that holds
    /// `min_num_frames` of them.
    pub(super) fn negotiate(&mut self, width: u32, height: u32, min_num_frames: usize) {
        let resolution = Resolution { width, height };
        self.negotiated.push(resolution);
        self.stream_info = Some(StreamInfo {
            format: DecodedFormat::NV12,
            coded_resolution: resolution,
            display_resolution: resolution,
            min_num_frames,
        });
    }

    pub(super) fn pending_picture(
        &self,
        timestamp: u64,
        alloc_cb: &mut dyn FnMut() -> Option<HostFrame>,
    ) -> NewPictureResult<PendingPicture> {
        let frame = alloc_cb().ok_or(NewPictureError::OutOfOutputBuffers)?;
        self.allocated.set(self.allocated.get() + 1);
        Ok(PendingPicture {
            timestamp,
            frame,
            references: Vec::new(),
            failed: false,
            fail_reason: None,
            missing_refs: Vec::new(),
            hevc_present_pocs: Vec::new(),
            hevc_missing_pocs: Vec::new(),
            first_field: None,
        })
    }

    /// The second field of the frame that `first_field` shows, decoded into the same surface.
    pub(super) fn second_field(&self, timestamp: u64, first_field: &HostHandle) -> PendingPicture {
        PendingPicture {
            timestamp,
            frame: HostFrame,
            references: Vec::new(),
            failed: false,
            fail_reason: None,
            missing_refs: Vec::new(),
            hevc_present_pocs: Vec::new(),
            hevc_missing_pocs: Vec::new(),
            first_field: Some(Rc::clone(&first_field.picture)),
        }
    }

    /// Note where `picture` stands in output order.
    pub(super) fn place(&self, picture: &PendingPicture, place: Place) {
        let mut placed = self.placed.borrow_mut();
        let sequence = placed.last().map_or(0, |last| last.order.0) + u32::from(place.begins_sequence);
        let order = (sequence, place.order_count);
        match &picture.first_field {
            Some(first_field) => {
                let frame = &mut placed[first_field.index];
                // The lower count is the frame's, in the sequence of the second field.
                frame.order = if frame.order.0 == order.0 { frame.order.min(order) } else { order };
                frame.second_field_at = Some(picture.timestamp);
            }
            None => placed.push(PlacedFrame {
                decoded_at: picture.timestamp,
                second_field_at: None,
                order,
                shown: place.shown,
                discards_prior: place.discards_prior,
            }),
        }
    }

    /// Number the picture and hand out its handle, unless this submit was asked
    /// to fail ([`Self::fail_next_submit`]): when `keeps_failed_pictures` is false,
    /// the picture is dropped and the submit answers an error; when true, it
    /// returns a failed handle.
    pub(super) fn submit(&self, mut picture: PendingPicture) -> StatelessBackendResult<HostHandle> {
        if self.fail_next_submit.replace(false) {
            if !self.keeps_failed_pictures {
                return Err(StatelessBackendError::Other(anyhow::anyhow!(
                    "the host backend failed this submit, as asked"
                )));
            }
            picture.mark_failed("the host backend failed this submit, as asked");
        }
        if let Some(first_field) = picture.first_field {
            return Ok(HostHandle { picture: first_field, timestamp: picture.timestamp });
        }
        let index = self.decoded.get();
        self.decoded.set(index + 1);
        Ok(HostHandle {
            picture: Rc::new(HostPicture {
                index,
                decoded_at: picture.timestamp,
                references: picture.references,
                failed: picture.failed,
                fail_reason: picture.fail_reason,
                missing_refs: picture.missing_refs,
                hevc_present_pocs: picture.hevc_present_pocs,
                hevc_missing_pocs: picture.hevc_missing_pocs,
                only_field: Cell::new(None),
                frame: Arc::new(picture.frame),
            }),
            timestamp: picture.timestamp,
        })
    }

    /// Fail the next submit, once.
    pub(super) fn fail_next_submit(&self) {
        self.fail_next_submit.set(true);
    }

    /// The size of every sequence the backend was told of, in order. A hardware backend creates a
    /// decode context for each, which knows none of the pictures decoded in the one before it.
    pub(super) fn negotiated(&self) -> &[Resolution] {
        &self.negotiated
    }

    /// How many pictures the backend decoded: its submits that went through.
    pub(super) fn submitted(&self) -> usize {
        self.decoded.get()
    }

    /// How many surfaces were allocated via `new_picture`.
    pub(super) fn allocated(&self) -> usize {
        self.allocated.get()
    }
}

impl StatelessDecoderBackend for HostBackend {
    type Handle = HostHandle;

    fn stream_info(&self) -> Option<&StreamInfo> {
        self.stream_info.as_ref()
    }

    fn reset_backend(&mut self) -> anyhow::Result<()> {
        Ok(())
    }

    fn duplicate_handle(&self, handle: &HostHandle, timestamp: u64) -> HostHandle {
        HostHandle { picture: Rc::clone(&handle.picture), timestamp }
    }

    fn keeps_failed_pictures(&self) -> bool {
        self.keeps_failed_pictures
    }
}

/// Decode `units` in order, unit `i` under timestamp `i`, and return every output
/// in output order.
pub(super) fn decode_units<C>(units: &[Vec<u8>]) -> Vec<HostHandle>
where
    C: StatelessCodec,
    C::DecoderState<HostHandle, PendingPicture>: Default,
    HostBackend: StatelessDecoderBackendPicture<C, Picture = PendingPicture>,
    StatelessDecoder<C, HostBackend>: StatelessVideoDecoder<Handle = HostHandle>,
{
    let mut decoder =
        StatelessDecoder::<C, HostBackend>::new(HostBackend::default(), BlockingMode::Blocking)
            .expect("a decoder on the host backend");
    let mut outputs = Vec::new();
    let mut drain = |decoder: &mut StatelessDecoder<C, HostBackend>| {
        while let Some(event) = decoder.next_event() {
            match event {
                DecoderEvent::FrameReady(handle) => outputs.push(handle),
                DecoderEvent::FormatChanged => (),
            }
        }
    };
    for (timestamp, unit) in units.iter().enumerate() {
        let mut consumed = 0;
        while consumed < unit.len() {
            match decoder.decode(timestamp as u64, &unit[consumed..], &mut || Some(HostFrame)) {
                Ok(n) => consumed += n,
                Err(DecodeError::CheckEvents) => (),
                Err(e) => panic!("unit {timestamp}: {e}"),
            }
            drain(&mut decoder);
        }
    }
    decoder.flush().expect("flush");
    drain(&mut decoder);
    outputs
}
