// Copyright 2023 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

use std::cell::Ref;
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

use anyhow::anyhow;
use anyhow::Context as AnyhowContext;
use libva::{
    Buffer, Context, Display, Picture, PictureEnd, PictureNew, PictureSync, Surface,
    SurfaceMemoryDescriptor, VaError,
};

use crate::codec::h264::picture::Field;
use crate::decoder::stateless::StatelessBackendError;
use crate::decoder::stateless::StatelessBackendResult;
use crate::decoder::stateless::StatelessCodec;
use crate::decoder::stateless::StatelessDecoderBackend;
use crate::decoder::stateless::StatelessDecoderBackendPicture;
use crate::decoder::DecodedHandle as DecodedHandleTrait;
use crate::decoder::StreamInfo;
use crate::video_frame::VideoFrame;
use crate::DecodedFormat;
use crate::Rect;
use crate::Resolution;

/// The VA-API [`StatelessDecoderBackend::Handle`]: [`VaapiDecodedHandle`].
pub(crate) type DecodedHandle<V> = VaapiDecodedHandle<V>;

/// Gets the VASurfaceID for the given `picture`.
pub(crate) fn va_surface_id<V: VideoFrame>(
    handle: &Option<DecodedHandle<V>>,
) -> libva::VASurfaceID {
    match handle {
        None => libva::VA_INVALID_SURFACE,
        Some(handle) => handle.picture().surface().id(),
    }
}

impl<V: VideoFrame> DecodedHandleTrait for VaapiDecodedHandle<V> {
    type Frame = V;

    fn video_frame(&self) -> Arc<Self::Frame> {
        self.picture.borrow().backing_frame.clone()
    }

    fn only_field(&self) -> Option<Field> {
        self.picture.borrow().only_field
    }

    /// The grain-applied display frame when this handle carries one (AV1 film
    /// grain, [`VaapiDisplayTarget`]), otherwise the reconstruct — which is what
    /// [`Self::video_frame`] (and thus the DPB references) return. Overrides the
    /// trait default so output ≠ DPB reference for grain frames.
    fn display_frame(&self) -> Arc<Self::Frame> {
        let picture = self.picture.borrow();
        match &picture.display {
            Some(display) => display.frame.clone(),
            None => picture.backing_frame.clone(),
        }
    }

    fn coded_resolution(&self) -> Resolution {
        self.picture.borrow().surface().size().into()
    }

    fn display_resolution(&self) -> Resolution {
        Resolution::from(self.picture.borrow().visible)
    }

    fn visible_rect(&self) -> Rect {
        self.picture.borrow().visible
    }

    fn timestamp(&self) -> u64 {
        self.timestamp
    }

    fn is_ready(&self) -> bool {
        self.picture.borrow().state.is_ready().unwrap_or(true)
    }

    fn sync(&self) -> anyhow::Result<()> {
        self.picture.borrow_mut().sync().context("while syncing picture")?;

        Ok(())
    }
}

/// A trait for providing the basic information needed to setup libva for decoding.
pub(crate) trait VaStreamInfo {
    /// Returns the VA profile of the stream.
    fn va_profile(&self) -> anyhow::Result<i32>;
    /// Returns the RT format of the stream.
    fn rt_format(&self) -> anyhow::Result<u32>;
    /// Returns the minimum number of surfaces required to decode the stream.
    fn min_num_surfaces(&self) -> usize;
    /// Returns the coded size of the surfaces required to decode the stream.
    fn coded_size(&self) -> Resolution;
    /// Returns the visible rectangle within the coded size for the stream.
    fn visible_rect(&self) -> Rect;
}

/// Rendering state of a VA picture.
enum PictureState<M: SurfaceMemoryDescriptor> {
    Ready(Picture<PictureSync, Surface<M>>),
    Pending(Picture<PictureEnd, Surface<M>>),
    // Only set in sync when we take ownership of the VA picture.
    Invalid,
}

impl<M: SurfaceMemoryDescriptor> PictureState<M> {
    /// Make sure that all pending operations on the picture have completed.
    fn sync(&mut self) -> Result<(), VaError> {
        let res;

        (*self, res) = match std::mem::replace(self, PictureState::Invalid) {
            state @ PictureState::Ready(_) => (state, Ok(())),
            PictureState::Pending(picture) => match picture.sync() {
                Ok(picture) => (PictureState::Ready(picture), Ok(())),
                Err((e, picture)) => (PictureState::Pending(picture), Err(e)),
            },
            PictureState::Invalid => unreachable!(),
        };

        res
    }

    fn surface(&self) -> &Surface<M> {
        match self {
            PictureState::Ready(picture) => picture.surface(),
            PictureState::Pending(picture) => picture.surface(),
            PictureState::Invalid => unreachable!(),
        }
    }

    fn timestamp(&self) -> u64 {
        match self {
            PictureState::Ready(picture) => picture.timestamp(),
            PictureState::Pending(picture) => picture.timestamp(),
            PictureState::Invalid => unreachable!(),
        }
    }

    fn is_ready(&self) -> Result<bool, VaError> {
        match self {
            PictureState::Ready(_) => Ok(true),
            PictureState::Pending(picture) => picture
                .surface()
                .query_status()
                .map(|s| s == libva::VASurfaceStatus::VASurfaceReady),
            PictureState::Invalid => unreachable!(),
        }
    }

    fn new_from_same_surface(&self, timestamp: u64) -> Picture<PictureNew, Surface<M>> {
        match &self {
            PictureState::Ready(picture) => Picture::new_from_same_surface(timestamp, picture),
            PictureState::Pending(picture) => Picture::new_from_same_surface(timestamp, picture),
            PictureState::Invalid => unreachable!(),
        }
    }
}

/// The grain-applied display target of an AV1 film-grain frame.
///
/// AV1 film grain is applied outside the coding loop, so the frame kept as a DPB
/// reference must stay grain-free while the presented frame carries the grain.
/// When a picture applies grain, the decode renders the grain-free reconstruct
/// into the [`VaapiPicture`]/[`VaapiDecodedPicture`] `backing_frame` surface (the
/// DPB reference) and the driver writes the grain-applied output into this
/// separate surface (`current_display_picture` in the AV1 picture parameter).
/// Both come from the same caller pool (a second `alloc_cb`). `frame` is what
/// [`DecodedHandle::display_frame`](DecodedHandleTrait::display_frame) returns;
/// `surface` is synced alongside the reconstruct. `None` for every non-grain
/// frame (all other codecs, and grain-free AV1 frames — output == reconstruct).
struct VaapiDisplayTarget<V: VideoFrame> {
    frame: Arc<V>,
    surface: Surface<<V as VideoFrame>::MemDescriptor>,
}

/// VA-API backend handle: a decoded picture, and the timestamp this handle shows it at.
///
/// The picture is shared by every handle that shows it: the one its decode returned,
/// and each one [`StatelessDecoderBackend::duplicate_handle`] makes when a later unit
/// shows it again (an AV1 or VP9 `show_existing_frame`), under that unit's timestamp.
pub struct VaapiDecodedHandle<V: VideoFrame> {
    picture: Rc<RefCell<VaapiDecodedPicture<V>>>,
    timestamp: u64,
}

impl<V: VideoFrame> Clone for VaapiDecodedHandle<V> {
    fn clone(&self) -> Self {
        Self { picture: Rc::clone(&self.picture), timestamp: self.timestamp }
    }
}

impl<V: VideoFrame> VaapiDecodedHandle<V> {
    /// The decoded picture this handle shows.
    pub(crate) fn picture(&self) -> Ref<'_, VaapiDecodedPicture<V>> {
        self.picture.borrow()
    }

    /// The second field of this picture, of which `field` was decoded, will not come.
    pub(crate) fn keep_only_field(&self, field: Field) {
        self.picture.borrow_mut().only_field = Some(field);
    }

    /// Where the visible rectangle of [`display_resolution`] starts in the decoded surface
    /// (`(x, y)`, in luma samples): the stream's cropping offset, H.264's frame cropping or
    /// H.265's conformance window, as the sequence the picture was decoded under states it (its
    /// codec's `visible_rect`). A consumer that reads the surface reads the picture from there.
    /// `(0, 0)` for VP8, VP9 and AV1, whose pictures are visible from the corner.
    ///
    /// [`display_resolution`]: DecodedHandleTrait::display_resolution
    pub fn display_origin(&self) -> (u32, u32) {
        let visible = self.picture.borrow().visible;
        (visible.x, visible.y)
    }
}

/// A decoded VA picture.
///
/// This includes the VA picture which can be pending rendering or complete, as well as useful
/// meta-information.
pub(crate) struct VaapiDecodedPicture<V: VideoFrame> {
    backing_frame: Arc<V>,
    state: PictureState<<V as VideoFrame>::MemDescriptor>,
    /// The visible rectangle in the decoded buffer: where it starts and its size.
    visible: Rect,
    /// The grain-applied display target when this picture applies AV1 film grain;
    /// `None` when output == reconstruct (the common case).
    display: Option<VaapiDisplayTarget<V>>,
    /// The field it has, where its other one never came.
    only_field: Option<Field>,
}

impl<V: VideoFrame> VaapiDecodedPicture<V> {
    /// Creates a new pending picture on `surface_id`, whose visible rectangle is `visible`.
    fn new(picture: VaapiPicture<V>, visible: Rect) -> anyhow::Result<Self> {
        let backing_frame = picture.backing_frame;
        let display = picture.display;
        let picture = picture.picture.begin()?.render()?.end()?;
        Ok(Self {
            backing_frame: backing_frame,
            state: PictureState::Pending(picture),
            visible,
            display,
            only_field: None,
        })
    }

    fn sync(&mut self) -> Result<(), VaError> {
        self.state.sync()?;
        // The grain-applied display surface is written by the same decode
        // operation but is a distinct surface, so it must be synced too before
        // the display frame is read/exported.
        if let Some(display) = &self.display {
            display.surface.sync()?;
        }
        Ok(())
    }

    /// Creates a new picture from the surface backing the current one. Useful for interlaced
    /// decoding. TODO: Do we need this for other purposes? We don't intend to support interlaced.
    pub(crate) fn new_picture_from_same_surface(&self, timestamp: u64) -> VaapiPicture<V> {
        VaapiPicture {
            picture: self.state.new_from_same_surface(timestamp),
            backing_frame: self.backing_frame.clone(),
            display: None,
            visible: None,
        }
    }

    pub(crate) fn surface(&self) -> &Surface<<V as VideoFrame>::MemDescriptor> {
        self.state.surface()
    }
}

/// What [`VaapiBackend::new_sequence`] negotiated for the current coded sequence: its
/// stream info, its visible rectangle and the decode context created for it at its coded size.
pub(crate) struct NegotiatedSequence {
    pub(crate) stream_info: StreamInfo,
    /// The visible rectangle in the coded size: its size is `stream_info`'s
    /// `display_resolution`, and every picture of the sequence that has none of its own
    /// ([`VaapiPicture::set_visible_rect`]) carries it.
    pub(crate) visible: Rect,
    profile: i32,
    rt_format: u32,
    pub(crate) context: Rc<Context>,
}

/// What [`VaapiBackend::on_submit`] calls.
type OnSubmit<V> = Box<dyn Fn(&VaapiDecodedHandle<V>)>;

/// What [`VaapiBackend::renew_context_when`] asks.
type RenewContext = Box<dyn Fn() -> bool>;

pub struct VaapiBackend<V: VideoFrame> {
    pub display: Rc<Display>,
    /// `None` until the first sequence header is negotiated. No VA config or context
    /// exists before then: a context is created at the coded size the stream states,
    /// as FFmpeg, GStreamer and Chromium do, never at a placeholder size the driver
    /// may refuse (Mesa's radeonsi decodes nothing below 64x64).
    sequence: Option<NegotiatedSequence>,
    // TODO: We should try to support context reuse
    _supports_context_reuse: bool,
    on_submit: Option<OnSubmit<V>>,
    renew_context: Option<RenewContext>,
    /// A new context was asked for, and isn't made yet.
    context_is_due: bool,
}

/// Maps a stream `RT_FORMAT` to the [`DecodedFormat`] of the native
/// surfaces we export for zero-copy DMA output. Only the three formats that have
/// output wiring are supported:
/// - `YUV420`    → [`DecodedFormat::NV12`] (8-bit 4:2:0)
/// - `YUV420_10` → [`DecodedFormat::P010`] (10-bit 4:2:0, 2-plane semi-planar,
///   MSB-justified)
/// - `YUV422_10` → [`DecodedFormat::Y210`] (10-bit 4:2:2, single packed plane,
///   MSB-justified)
///
/// The reported format describes the actual surface layout — the planar,
/// LSB-justified [`DecodedFormat::I010`]/[`DecodedFormat::I210`] would be a lie
/// for these surfaces and mislead `StreamInfo` consumers and CPU readback.
///
/// 12-bit (P012/Y212) and 4:4:4 (Y410/Y412) have no output wiring yet and are
/// rejected with an explicit error, so profiles such as HEVC Main12/Main444
/// still fail cleanly here instead of
/// decoding into a wrong-layout surface.
fn output_decoded_format(rt_format: u32) -> anyhow::Result<DecodedFormat> {
    match rt_format {
        libva::VA_RT_FORMAT_YUV420 => Ok(DecodedFormat::NV12),
        libva::VA_RT_FORMAT_YUV420_10 => Ok(DecodedFormat::P010),
        libva::VA_RT_FORMAT_YUV422_10 => Ok(DecodedFormat::Y210),
        other => Err(anyhow!(
            "Unsupported decode output RT format {:#x}: only 8-bit 4:2:0 (NV12), \
             10-bit 4:2:0 (P010) and 10-bit 4:2:2 (Y210) are wired for output",
            other
        )),
    }
}

impl<V: VideoFrame> VaapiBackend<V> {
    /// A backend on `display` that has created nothing yet: its VA config and context
    /// are created by [`Self::new_sequence`], once a sequence header states the profile,
    /// RT format and coded size they must have.
    pub fn new(display: Rc<libva::Display>, supports_context_reuse: bool) -> Self {
        Self {
            display,
            sequence: None,
            _supports_context_reuse: supports_context_reuse,
            on_submit: None,
            renew_context: None,
            context_is_due: false,
        }
    }

    /// Have `seen` called with the handle of each picture as it is submitted.
    ///
    /// The decoder drops a picture when nothing refers to it any more, which can be before its
    /// decode is done, and it doesn't tell its client of one that is never output: a hidden AV1 or
    /// VP9 frame, or a reference that a flush leaves behind. The frame then goes back to where it
    /// came from while the GPU still writes it. A client that reuses its frames keeps a clone of
    /// each handle until [`is_ready`](DecodedHandleTrait::is_ready) says that the decode is done.
    pub fn on_submit(mut self, seen: impl Fn(&VaapiDecodedHandle<V>) + 'static) -> Self {
        self.on_submit = Some(Box::new(seen));
        self
    }

    /// Ask `is_due` before each new frame, a pair of fields being one, whether it is decoded in a new
    /// decode context. That is for a driver which holds on to something from before a restart. It is
    /// only right for a frame that refers to none before it, as the first one after a flush.
    pub fn renew_context_when(mut self, is_due: impl Fn() -> bool + 'static) -> Self {
        self.renew_context = Some(Box::new(is_due));
        self
    }

    /// The decode context for a new frame. Where a new one is due and can't be made, that is an error
    /// for this frame and the next ones, until there is one.
    pub(crate) fn context_of_new_frame(&mut self) -> anyhow::Result<Rc<Context>> {
        self.context_is_due |= self.renew_context.as_ref().is_some_and(|is_due| is_due());
        if self.context_is_due {
            let sequence = self.negotiated()?;
            let size = sequence.stream_info.coded_resolution;
            let context = self.create_context(sequence.profile, sequence.rt_format, size)?;
            self.sequence.as_mut().expect("negotiated").context = context;
            self.context_is_due = false;
        }
        Ok(Rc::clone(self.context()?))
    }

    /// The decode context of the current sequence.
    pub(crate) fn context(&self) -> anyhow::Result<&Rc<Context>> {
        Ok(&self.negotiated()?.context)
    }

    /// The current sequence: its stream info and its decode context.
    pub(crate) fn negotiated(&self) -> anyhow::Result<&NegotiatedSequence> {
        self.sequence
            .as_ref()
            .ok_or_else(|| anyhow!("no VA decode context: no sequence header has been negotiated"))
    }

    /// Creates the VA config and decode context `stream_params` needs, at its coded
    /// size. Every failure is a [`StatelessBackendError::SequenceNegotiation`]; a
    /// refusal by the driver keeps the [`VaError`] in its chain, so the caller can
    /// read and report the VA status. On failure the previous sequence, if any, is
    /// kept.
    pub(crate) fn new_sequence<StreamData>(
        &mut self,
        stream_params: &StreamData,
    ) -> StatelessBackendResult<()>
    where
        for<'a> &'a StreamData: VaStreamInfo,
    {
        let sequence =
            self.negotiate(stream_params).map_err(StatelessBackendError::SequenceNegotiation)?;
        self.sequence = Some(sequence);
        self.context_is_due = false;
        Ok(())
    }

    /// The sequence `stream_params` states, with its VA config and decode context.
    fn negotiate<StreamData>(
        &self,
        stream_params: &StreamData,
    ) -> anyhow::Result<NegotiatedSequence>
    where
        for<'a> &'a StreamData: VaStreamInfo,
    {
        // Derive the RT format and the output `DecodedFormat` from the
        // stream's bit depth and chroma subsampling instead of hardcoding 8-bit
        // 4:2:0. Only the three formats with zero-copy DMA output wiring are
        // accepted (see `output_decoded_format`); any other (12-bit, 4:4:4, …)
        // is an explicit error rather than a silent mis-decode into a
        // wrong-layout surface.
        let rt_format =
            stream_params.rt_format().context("deriving the VA RT format of the sequence")?;
        let format = output_decoded_format(rt_format)?;
        let profile =
            stream_params.va_profile().context("deriving the VA profile of the sequence")?;
        let visible = stream_params.visible_rect();
        let stream_info = StreamInfo {
            format,
            coded_resolution: stream_params.coded_size(),
            display_resolution: Resolution::from(visible),
            min_num_frames: stream_params.min_num_surfaces(),
        };
        // TODO: Handle context re-use
        let context = self.create_context(profile, rt_format, stream_info.coded_resolution)?;
        Ok(NegotiatedSequence { stream_info, visible, profile, rt_format, context })
    }

    fn create_context(
        &self,
        profile: i32,
        rt_format: u32,
        Resolution { width, height }: Resolution,
    ) -> anyhow::Result<Rc<Context>> {
        let config = self
            .display
            .create_config(
                vec![libva::VAConfigAttrib {
                    type_: libva::VAConfigAttribType::VAConfigAttribRTFormat,
                    value: rt_format,
                }],
                profile,
                libva::VAEntrypoint::VAEntrypointVLD,
            )
            .with_context(|| {
                format!(
                    "creating the VA decode config (VAProfile {profile}, RT format {rt_format:#x})"
                )
            })?;
        self.display
            .create_context::<<V as VideoFrame>::MemDescriptor>(&config, width, height, None, true)
            .with_context(|| {
                format!("creating the {width}x{height} VA decode context (VAProfile {profile})")
            })
    }

    pub(crate) fn process_picture<Codec: StatelessCodec>(
        &mut self,
        picture: VaapiPicture<V>,
    ) -> StatelessBackendResult<<Self as StatelessDecoderBackend>::Handle>
    where
        Self: StatelessDecoderBackendPicture<Codec>,
        for<'a> &'a Codec::FormatInfo: VaStreamInfo,
    {
        let visible = match picture.visible {
            Some(visible) => visible,
            None => self.negotiated()?.visible,
        };
        let picture = VaapiDecodedPicture::new(picture, visible)?;
        // The unit that decoded the picture shows it, unless the picture is hidden
        // and a later unit shows it (`duplicate_handle`).
        let timestamp = picture.state.timestamp();
        let handle = VaapiDecodedHandle { picture: Rc::new(RefCell::new(picture)), timestamp };
        if let Some(seen) = &self.on_submit {
            seen(&handle);
        }
        Ok(handle)
    }
}

/// Shortcut for pictures used for the VAAPI backend.
pub struct VaapiPicture<V: VideoFrame> {
    picture: Picture<PictureNew, Surface<V::MemDescriptor>>,
    backing_frame: Arc<V>,
    /// The grain-applied display target for AV1 film grain; `None` when
    /// output == reconstruct. Threaded onto the [`VaapiDecodedPicture`] at submit.
    display: Option<VaapiDisplayTarget<V>>,
    /// The visible rectangle of a picture that states its own
    /// ([`Self::set_visible_rect`]); `None` when it is the sequence's.
    visible: Option<Rect>,
}

impl<V: VideoFrame> VaapiPicture<V> {
    // The PRIME_2 decode-target re-import
    // (`to_native_handle`) returns a `Result` instead of `.expect()`-panicking,
    // so a driver that rejects the imported dmabuf (e.g. an unsupported modifier)
    // surfaces an error the caller classifies rather than aborting the process.
    pub fn new(timestamp: u64, context: Rc<Context>, backing_frame: V) -> anyhow::Result<Self> {
        let display = context.display();
        let surface = backing_frame.to_native_handle(display).map_err(|e| anyhow!(e))?.into();
        Ok(Self {
            backing_frame: Arc::new(backing_frame),
            picture: Picture::new(timestamp, context, surface),
            display: None,
            visible: None,
        })
    }

    /// Creates a picture with a distinct grain-applied display target for AV1
    /// film grain. The decode renders the grain-free reconstruct into
    /// `backing_frame`'s surface (the DPB reference / `current_frame`), and the
    /// driver writes the grain-applied output into `display_frame`'s surface
    /// (`current_display_picture`). Both frames come from the same caller pool.
    pub fn new_with_display(
        timestamp: u64,
        context: Rc<Context>,
        backing_frame: V,
        display_frame: V,
    ) -> anyhow::Result<Self> {
        let display = context.display();
        let surface = backing_frame.to_native_handle(display).map_err(|e| anyhow!(e))?.into();
        let display_surface = display_frame.to_native_handle(display).map_err(|e| anyhow!(e))?.into();
        Ok(Self {
            backing_frame: Arc::new(backing_frame),
            picture: Picture::new(timestamp, context, surface),
            display: Some(VaapiDisplayTarget {
                frame: Arc::new(display_frame),
                surface: display_surface,
            }),
            visible: None,
        })
    }

    /// Give the picture a visible rectangle of its own, where its codec states one per frame.
    pub(crate) fn set_visible_rect(&mut self, visible: Rect) {
        self.visible = Some(visible);
    }

    pub fn surface(&self) -> &Surface<V::MemDescriptor> {
        self.picture.surface()
    }

    /// The VA surface id of the grain-applied display target, or
    /// [`libva::VA_INVALID_SURFACE`] when there is none — the value the AV1
    /// picture parameter's `current_display_picture` field expects (grain-free
    /// frames leave it invalid so the driver applies no grain).
    pub fn display_surface_id(&self) -> libva::VASurfaceID {
        self.display.as_ref().map_or(libva::VA_INVALID_SURFACE, |d| d.surface.id())
    }

    pub fn add_buffer(&mut self, buffer: Buffer) {
        self.picture.add_buffer(buffer)
    }
}

impl<V: VideoFrame> StatelessDecoderBackend for VaapiBackend<V> {
    type Handle = DecodedHandle<V>;

    fn stream_info(&self) -> Option<&StreamInfo> {
        self.sequence.as_ref().map(|sequence| &sequence.stream_info)
    }

    fn reset_backend(&mut self) -> anyhow::Result<()> {
        //TODO(bchoobineh): Implement VAAPI DRC
        Ok(())
    }

    fn duplicate_handle(&self, handle: &Self::Handle, timestamp: u64) -> Self::Handle {
        VaapiDecodedHandle { timestamp, ..handle.clone() }
    }
}
