// Copyright 2023 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! Stateless decoders.
//!
//! Stateless here refers to the backend API targeted by these decoders. The decoders themselves do
//! hold the decoding state so the backend doesn't need to.
//!
//! The [`StatelessDecoder`] struct is the basis of all stateless decoders. It is created by
//! combining a codec codec to a [backend](crate::backend), after which bitstream units can be
//! submitted through the [`StatelessDecoder::decode`] method.

pub mod av1;
pub mod h264;
pub mod h265;
pub mod vp8;
pub mod vp9;

use std::collections::VecDeque;
#[cfg(any(target_os = "linux", target_os = "android"))]
use std::os::fd::AsFd;
#[cfg(any(target_os = "linux", target_os = "android"))]
use std::os::fd::AsRawFd;
#[cfg(any(target_os = "linux", target_os = "android"))]
use std::os::fd::BorrowedFd;
#[cfg(any(target_os = "linux", target_os = "android"))]
use std::time::Duration;

#[cfg(any(target_os = "linux", target_os = "android"))]
use nix::errno::Errno;
#[cfg(any(target_os = "linux", target_os = "android"))]
use nix::sys::epoll::Epoll;
#[cfg(any(target_os = "linux", target_os = "android"))]
use nix::sys::epoll::EpollCreateFlags;
#[cfg(any(target_os = "linux", target_os = "android"))]
use nix::sys::epoll::EpollEvent;
#[cfg(any(target_os = "linux", target_os = "android"))]
use nix::sys::epoll::EpollFlags;
#[cfg(any(target_os = "linux", target_os = "android"))]
use nix::sys::eventfd::EfdFlags;
#[cfg(any(target_os = "linux", target_os = "android"))]
use nix::sys::eventfd::EventFd;
#[cfg(not(any(target_os = "linux", target_os = "android")))]
use crate::decoder::event_signal_stub::{Errno, EventFd};
use thiserror::Error;

use crate::codec::output_order::OutputOrder;
use crate::decoder::BlockingMode;
use crate::decoder::DecodedHandle;
use crate::decoder::DecoderEvent;
use crate::decoder::DynDecodedHandle;
use crate::decoder::ReadyFramesQueue;
use crate::decoder::StreamInfo;
use crate::Resolution;

/// Error returned by `new_picture` methods of the backend, usually to indicate which kind of
/// resource is needed before the picture can be successfully created.
#[derive(Error, Debug)]
pub enum NewPictureError {
    /// Indicates that the backend needs one output buffer to be returned to the pool before it can
    /// proceed.
    #[error("need one output buffer to be returned before operation can proceed")]
    OutOfOutputBuffers,
    /// An unrecoverable backend error has occured.
    #[error(transparent)]
    BackendError(#[from] anyhow::Error),
}

pub type NewPictureResult<T> = Result<T, NewPictureError>;

/// Error returned by stateless backend methods.
#[derive(Error, Debug)]
pub enum StatelessBackendError {
    /// The backend could not set itself up for a new sequence: the stream's profile
    /// or format is one it cannot decode, or the device refused what the sequence
    /// needs (the VA backend's config or decode context, the V4L2 backend's queues).
    /// Both return it for every `new_sequence` / `change_stream_info` failure. Unlike a
    /// fault on one picture, no later picture can decode until a sequence is set up,
    /// so a caller must not skip it and carry on. The error it holds names the cause
    /// and keeps the device's own error (the VA backend's `VaError`) in its chain.
    #[error(transparent)]
    SequenceNegotiation(anyhow::Error),
    #[error(transparent)]
    Other(#[from] anyhow::Error),
}

/// Result type returned by stateless backend methods.
pub type StatelessBackendResult<T> = Result<T, StatelessBackendError>;

/// Decoder implementations can use this struct to represent their decoding state.
///
/// `F` is a type containing the parsed stream format, that the decoder will use for format
/// negotiation with the client.
#[derive(Clone, Default)]
enum DecodingState<F> {
    /// Decoder will ignore all input until format and resolution information passes by.
    #[default]
    AwaitingStreamInfo,
    /// Decoder is stopped until the client has confirmed the output format.
    AwaitingFormat(F),
    /// Decoder is currently decoding input.
    Decoding,
    /// Decoder has been reset after a flush, and can resume with the current parameters after
    /// seeing a key frame.
    Reset,
    // Decoder has recently seen a DRC frame and is flushing and waiting for all frames to be
    // output before performing the DRC operation.
    FlushingForDRC,
}

/// Error returned by the [`StatelessVideoDecoder::decode`] method.
#[derive(Debug, Error)]
pub enum DecodeError {
    #[error("not enough output buffers available to continue, need {0} more")]
    NotEnoughOutputBuffers(usize),
    #[error("cannot accept more input until pending events are processed")]
    CheckEvents,
    #[error("error while parsing frame: {0}")]
    ParseFrameError(String),
    /// The picture refers to pictures the decoder does not hold, or holds more of them than the
    /// stream does: one before it never arrived, was refused, or failed to decode. What follows
    /// would decode against the wrong references, so the decoder decodes none of it. It decodes
    /// right again from the next key frame on, once the client has flushed the decoder and given
    /// it the stream's parameter sets, as a seek to that key frame does. An H.264 key frame that is
    /// no IDR picture may have leading pictures, decoded after it and output before it, that refer
    /// to pictures from before it: those are no loss, but are not decoded right either, and are the
    /// client's to drop, after a seek too.
    ///
    /// One loss is only likely: an H.264 reference field whose second field never came. Every
    /// picture after it that refers to others is reported, up to an IDR picture or memory management
    /// control operation 5, and all are decoded all the same. A stream that leaves such fields out by
    /// intent, which the standard allows, is reported wrongly, and right if the client goes on.
    #[error("reference pictures were lost: {0:#}")]
    LostReferences(anyhow::Error),
    #[error(transparent)]
    DecoderError(#[from] anyhow::Error),
    #[error(transparent)]
    BackendError(#[from] StatelessBackendError),
}

/// The faults that the client wasn't told of yet, the oldest first. A call reports one, so that each
/// keeps its kind, and the next call reports the next one.
#[derive(Default)]
struct Faults(VecDeque<DecodeError>);

impl Faults {
    /// The client hears of `fault` in its turn. Losses that wait together are one: they ask the same of
    /// the client, and the flush that follows a report of one has nothing left to report.
    fn note(&mut self, fault: DecodeError) {
        match (self.0.back_mut(), fault) {
            (Some(DecodeError::LostReferences(waiting)), DecodeError::LostReferences(why)) => {
                *waiting = anyhow::anyhow!("{waiting:#}; {why:#}");
            }
            (_, fault) => self.0.push_back(fault),
        }
    }

    fn report(&mut self) -> Result<(), DecodeError> {
        self.0.pop_front().map_or(Ok(()), Err)
    }
}

/// Convenience conversion for codecs that process a single frame per decode call.
impl From<NewPictureError> for DecodeError {
    fn from(err: NewPictureError) -> Self {
        match err {
            NewPictureError::OutOfOutputBuffers => DecodeError::NotEnoughOutputBuffers(1),
            NewPictureError::BackendError(e) => {
                DecodeError::BackendError(StatelessBackendError::Other(e))
            }
        }
    }
}

/// Error returned by the [`StatelessVideoDecoder::wait_for_next_event`] method.
#[cfg(any(target_os = "linux", target_os = "android"))]
#[derive(Debug, Error)]
pub enum WaitNextEventError {
    #[error("timed out while waiting for next decoder event")]
    TimedOut,
}

/// Specifies the type of picture that a backend will create for a given codec.
///
/// The picture type is state that is preserved from the start of a given frame to its submission
/// to the backend. Some codecs don't need it, in this case they can just set `Picture` to `()`.
pub trait StatelessDecoderBackendPicture<Codec: StatelessCodec> {
    /// Backend-specific type representing a frame being decoded. Useful for decoders that need
    /// to render a frame in several steps and to preserve its state in between.
    ///
    /// Backends that don't use this can simply set it to `()`.
    type Picture;
}

/// Common trait shared by all stateless video decoder backends, providing codec-independent
/// methods.
pub trait StatelessDecoderBackend {
    /// The type that the backend returns as a result of a decode operation.
    /// This will usually be some backend-specific type with a resource and a
    /// resource pool so that said buffer can be reused for another decode
    /// operation when it goes out of scope.
    type Handle: DecodedHandle;

    /// Returns the current decoding parameters, as parsed from the stream.
    fn stream_info(&self) -> Option<&StreamInfo>;

    // Resets the backend decoder to accommodate for a format change event.
    fn reset_backend(&mut self) -> anyhow::Result<()>;

    /// The handle that shows `handle`'s picture again, at `timestamp`.
    ///
    /// An AV1 or VP9 `show_existing_frame` outputs a picture an earlier unit decoded,
    /// and that output belongs to the unit that shows it: it carries the showing
    /// unit's timestamp, as libavcodec (the packet's pts) and Chromium (a duplicate
    /// picture under the current bitstream id) output it. Otherwise a hidden picture
    /// would come out under the timestamp of the unit that decoded it, beside that
    /// unit's own shown picture, and the showing unit's timestamp would never come
    /// out at all.
    ///
    /// The returned handle shares everything else with `handle`: the decoded
    /// picture's memory and decode state, and whatever the backend identifies a
    /// reference picture by. Only its [`DecodedHandle::timestamp`] differs, so the
    /// decoder may keep it as a reference in `handle`'s place (an AV1 key frame shown
    /// again refreshes every reference slot with it). Both handles may be held at
    /// once; the picture's memory is released when the last one goes.
    fn duplicate_handle(&self, handle: &Self::Handle, timestamp: u64) -> Self::Handle;

    /// `true`: this backend returns handles for pictures that failed, and wants missing
    /// references reported instead of refused.
    fn keeps_failed_pictures(&self) -> bool {
        false
    }
}

/// Stateless video decoder interface.
///
/// A stateless decoder differs from a stateful one in that its input and output queues are not
/// operating independently: a new decode unit can only be processed if there is already an output
/// resource available to receive its decoded content.
///
/// Therefore [`decode`] can refuse work if there is no output resource
/// available at the time of calling, in which case the caller is responsible for calling
/// [`decode`] again with the same parameters after processing at least one
/// pending output frame and returning it to the decoder.
///
/// The `M` generic parameter is the type of the memory descriptor backing the output frames.
///
/// [`decode`]: StatelessVideoDecoder::decode
pub trait StatelessVideoDecoder {
    /// Type of the [`DecodedHandle`]s that decoded frames are returned into.
    type Handle: DecodedHandle;

    /// Attempts to decode `bitstream` if the current conditions allow it.
    ///
    /// This method will return [`DecodeError::CheckEvents`] if processing cannot take place until
    /// pending events are handled. This could either be because a change of output format has
    /// been detected that the client should acknowledge, or because there are no available output
    /// resources and dequeueing and returning pending frames will fix that. After the cause has
    /// been addressed, the client is responsible for calling this method again with the same data.
    ///
    /// The return value is the number of bytes in `bitstream` that have been processed. Usually
    /// this will be equal to the length of `bitstream`, but some codecs may only do partial
    /// processing if e.g. several units are sent at the same time. It is the responsibility of the
    /// caller to check that all submitted input has been processed, and to resubmit the
    /// unprocessed part if it hasn't. Each codec defines its own expectations.
    fn decode(
        &mut self,
        timestamp: u64,
        bitstream: &[u8],
        alloc_cb: &mut dyn FnMut() -> Option<<Self::Handle as DecodedHandle>::Frame>,
    ) -> Result<usize, DecodeError>;

    /// Flush the decoder i.e. finish processing all pending decode requests and make sure the
    /// resulting frames are ready to be retrieved via [`next_event`].
    ///
    /// Note that after flushing, a key frame must be submitted before decoding can resume.
    ///
    /// [`next_event`]: StatelessVideoDecoder::next_event
    fn flush(&mut self) -> Result<(), DecodeError>;

    /// Submit the picture of the access unit whose every unit has been passed to [`decode`], which
    /// otherwise sees that it is whole at the first unit of the next one. The pictures whose turn
    /// has come then are output.
    ///
    /// Only for a client that is told where access units end: a slice that continues the picture
    /// after this call is refused as a loss. A field is submitted too; its frame comes out with the
    /// second one, in this access unit or the next.
    ///
    /// Does nothing for a codec whose units hold whole frames.
    ///
    /// [`decode`]: StatelessVideoDecoder::decode
    fn finish_access_unit(&mut self) -> Result<(), DecodeError> {
        Ok(())
    }

    /// Take in `unit`, one NAL unit, if it is a parameter set, and ignore it if not.
    ///
    /// For a client that passes over an access unit, while it waits for an entry point: the
    /// parameter sets in it are in force from there on all the same. They are only stored. A
    /// format they change is negotiated when a picture refers to them.
    fn keep_parameter_set(&mut self, _unit: &[u8]) -> Result<(), DecodeError> {
        Ok(())
    }

    /// Decoding begins at the next unit, with the parameter sets stored by then.
    ///
    /// By itself a new or flushed H.264 or H.265 decoder ignores the pictures until an SPS, or an
    /// IDR picture after a flush. A client that knows the entry points needs neither: one can be a
    /// recovery point or a CRA picture whose parameter sets came before.
    fn begin_at_next_unit(&mut self) {}

    /// Say what the client knows of the output order from now on. A flush keeps it, and forgets
    /// what the pictures before it disproved.
    ///
    /// A picture that came out isn't taken back. So one that the stream discards with
    /// `no_output_of_prior_pics_flag` can be output all the same, if its turn came before the
    /// picture with the flag did.
    ///
    /// Does nothing for a codec whose pictures never wait.
    fn set_output_order(&mut self, _order: OutputOrder) {}

    fn stream_info(&self) -> Option<&StreamInfo>;

    /// Returns the next event, if there is any pending.
    fn next_event(&mut self) -> Option<DecoderEvent<Self::Handle>>;

    /// Blocks until [`StatelessVideoDecoder::next_event`] is expected to return `Some` or
    /// `timeout` has elapsed.
    ///
    /// Wait for the next event and return it, or return `None` if `timeout` has been reached while
    /// waiting.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn wait_for_next_event(&mut self, timeout: Duration) -> Result<(), WaitNextEventError> {
        // Wait until the next event is available.
        let mut fd = nix::libc::pollfd {
            fd: self.poll_fd().as_raw_fd(),
            events: nix::libc::POLLIN,
            revents: 0,
        };
        // SAFETY: `fd` is a valid reference to a properly-filled `pollfd`.
        match unsafe { nix::libc::poll(&mut fd, 1, timeout.as_millis() as i32) } {
            0 => Err(WaitNextEventError::TimedOut),
            _ => Ok(()),
        }
    }

    /// Returns a file descriptor that signals `POLLIN` whenever an event is pending on this
    /// decoder.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn poll_fd(&self) -> BorrowedFd;

    /// Transforms the decoder into a [`StatelessVideoDecoder`] trait object.
    ///
    /// All decoders going through this method present the same virtual interface when they return.
    /// This is useful in order avoid monomorphization of application code that can control
    /// decoders using various codecs or backends.
    fn into_trait_object(self) -> DynStatelessVideoDecoder<<Self::Handle as DecodedHandle>::Frame>
    where
        Self: Sized + 'static,
        Self::Handle: 'static,
    {
        Box::new(DynStatelessVideoDecoderWrapper(self))
    }
}

/// Wrapper type for a `StatelessVideoDecoder` that can be turned into a trait object with a common
/// interface.
struct DynStatelessVideoDecoderWrapper<D: StatelessVideoDecoder>(D);

impl<D> StatelessVideoDecoder for DynStatelessVideoDecoderWrapper<D>
where
    D: StatelessVideoDecoder,
    <D as StatelessVideoDecoder>::Handle: 'static,
{
    type Handle = DynDecodedHandle<<D::Handle as DecodedHandle>::Frame>;

    fn decode(
        &mut self,
        timestamp: u64,
        bitstream: &[u8],
        alloc_cb: &mut dyn FnMut() -> Option<<Self::Handle as DecodedHandle>::Frame>,
    ) -> Result<usize, DecodeError> {
        self.0.decode(timestamp, bitstream, alloc_cb)
    }

    fn flush(&mut self) -> Result<(), DecodeError> {
        self.0.flush()
    }

    fn finish_access_unit(&mut self) -> Result<(), DecodeError> {
        self.0.finish_access_unit()
    }

    fn set_output_order(&mut self, order: OutputOrder) {
        self.0.set_output_order(order)
    }

    fn keep_parameter_set(&mut self, unit: &[u8]) -> Result<(), DecodeError> {
        self.0.keep_parameter_set(unit)
    }

    fn begin_at_next_unit(&mut self) {
        self.0.begin_at_next_unit()
    }

    fn stream_info(&self) -> Option<&StreamInfo> {
        self.0.stream_info()
    }

    fn next_event(&mut self) -> Option<DecoderEvent<Self::Handle>> {
        self.0.next_event().map(|e| match e {
            DecoderEvent::FrameReady(h) => {
                DecoderEvent::FrameReady(Box::new(h) as DynDecodedHandle<_>)
            }
            DecoderEvent::FormatChanged => DecoderEvent::FormatChanged,
        })
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn poll_fd(&self) -> BorrowedFd {
        self.0.poll_fd()
    }
}

pub type DynStatelessVideoDecoder<D> = Box<dyn StatelessVideoDecoder<Handle = DynDecodedHandle<D>>>;

pub trait StatelessCodec {
    /// Type providing current format information for the codec: resolution, color format, etc.
    ///
    /// For H.264 this would be the Sps, for VP8 or VP9 the frame header.
    type FormatInfo;
    /// State that needs to be kept during a decoding operation, typed by backend.
    type DecoderState<H: DecodedHandle, P>;
}

/// A struct that serves as a basis to implement a stateless decoder.
///
/// A stateless decoder is defined by three generic parameters:
///
/// * A codec, represented by a type that implements [`StatelessCodec`]. This type defines the
/// codec-specific decoder state and other codec properties.
/// * A backend, i.e. an interface to talk to the hardware that accelerates decoding. An example is
/// the VAAPI backend that uses VAAPI for acceleration. The backend will typically itself be typed
/// against a memory decriptor, defining how memory is provided for decoded frames.
///
/// So for instance, a decoder for the H264 codec, using VAAPI for acceleration with self-managed
/// memory, will have the following type:
///
/// ```text
/// let decoder: StatelessDecoder<H264, VaapiBackend<()>>;
/// ```
///
/// This struct just manages the high-level decoder state as well as the queue of decoded frames.
/// All the rest is left to codec-specific code.
pub struct StatelessDecoder<C, B>
where
    C: StatelessCodec,
    B: StatelessDecoderBackend + StatelessDecoderBackendPicture<C>,
{
    /// The current coded resolution
    coded_resolution: Resolution,

    /// Whether the decoder should block on decode operations.
    blocking_mode: BlockingMode,

    ready_queue: ReadyFramesQueue<B::Handle>,

    decoding_state: DecodingState<C::FormatInfo>,

    /// The backend used for hardware acceleration.
    backend: B,

    /// Codec-specific state.
    codec: C::DecoderState<B::Handle, B::Picture>,

    /// Signaled whenever the decoder is in `AwaitingFormat` state.
    awaiting_format_event: EventFd,

    /// Union of `awaiting_format_event` and `ready_queue` to signal whenever there is an event
    /// (frame ready or format change) pending.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    epoll_fd: Epoll,
}

#[derive(Debug, Error)]
pub enum NewStatelessDecoderError {
    #[error("failed to create EventFd for ready frames queue: {0}")]
    ReadyFramesQueue(Errno),
    #[error("failed to create EventFd for awaiting format event: {0}")]
    AwaitingFormatEventFd(Errno),
    #[error("failed to create Epoll for decoder: {0}")]
    Epoll(Errno),
    #[error("failed to add poll FDs to decoder Epoll: {0}")]
    EpollAdd(Errno),
    #[error("failed to initialize the driver")]
    DriverInitialization,
}

impl<C, B> StatelessDecoder<C, B>
where
    C: StatelessCodec,
    B: StatelessDecoderBackend + StatelessDecoderBackendPicture<C>,
    C::DecoderState<B::Handle, B::Picture>: Default,
{
    pub fn new(backend: B, blocking_mode: BlockingMode) -> Result<Self, NewStatelessDecoderError> {
        let ready_queue =
            ReadyFramesQueue::new().map_err(NewStatelessDecoderError::ReadyFramesQueue)?;
        // Non-blocking: each `decode` that answers `CheckEvents` while a format change waits
        // clears it, and from the second such `decode` on it is already clear.
        #[cfg(any(target_os = "linux", target_os = "android"))]
        let awaiting_format_event = EventFd::from_flags(EfdFlags::EFD_NONBLOCK);
        #[cfg(not(any(target_os = "linux", target_os = "android")))]
        let awaiting_format_event = EventFd::new();
        let awaiting_format_event =
            awaiting_format_event.map_err(NewStatelessDecoderError::AwaitingFormatEventFd)?;
        #[cfg(any(target_os = "linux", target_os = "android"))]
        let epoll_fd = {
            let epoll_fd =
                Epoll::new(EpollCreateFlags::empty()).map_err(NewStatelessDecoderError::Epoll)?;
            epoll_fd
                .add(ready_queue.poll_fd(), EpollEvent::new(EpollFlags::EPOLLIN, 1))
                .map_err(NewStatelessDecoderError::EpollAdd)?;
            epoll_fd
                .add(awaiting_format_event.as_fd(), EpollEvent::new(EpollFlags::EPOLLIN, 2))
                .map_err(NewStatelessDecoderError::EpollAdd)?;
            epoll_fd
        };

        Ok(Self {
            backend,
            blocking_mode,
            coded_resolution: Default::default(),
            decoding_state: Default::default(),
            ready_queue,
            codec: Default::default(),
            awaiting_format_event,
            #[cfg(any(target_os = "linux", target_os = "android"))]
            epoll_fd,
        })
    }

    /// Forget the stream decoded so far, as a decoder new on this backend knows none: the codec's
    /// state goes (an H.264 or H.265 decoder's parameter sets with it), and the decoder awaits the
    /// next stream's format, which it negotiates at that stream's first sequence header. The
    /// backend stays, with what it built for the stream before, and so do the pictures the ready
    /// queue holds.
    ///
    /// A flush ([`StatelessVideoDecoder::flush`]) keeps the codec's state, so that decoding resumes
    /// under the stream's parameter sets at its next key frame, as a seek within the stream does.
    /// A client that decodes independent bitstreams one after another on one backend (the coded
    /// images of a still-image file, each one with parameter sets of its own) flushes each and then
    /// forgets it. The next one then decodes under its own parameter sets alone (a slice that names
    /// a parameter set it never brought fails, as on a new decoder, instead of decoding under the
    /// one before it), and its format is negotiated at its own sequence header, as a new decoder's
    /// is.
    ///
    /// Call it once the decoder is flushed: a picture still in progress would be dropped with the
    /// codec's state.
    pub fn forget_stream(&mut self) {
        self.codec = Default::default();
        self.decoding_state = DecodingState::AwaitingStreamInfo;
        self.coded_resolution = Default::default();
    }

    /// Switch the decoder into `AwaitingFormat` state, making it refuse any input until the
    /// `FormatChanged` event is processed.
    fn await_format_change(&mut self, format_info: C::FormatInfo) {
        self.decoding_state = DecodingState::AwaitingFormat(format_info);
        self.awaiting_format_event.write(1).unwrap();
    }

    // If the decoder is in a flushing state, the decoder will wait until the ready_queue is
    // empty. Once the ready_queue is empty, the decoder will reset the backend.
    fn wait_for_drc_flush(&mut self) -> Result<(), DecodeError> {
        if matches!(self.decoding_state, DecodingState::FlushingForDRC) {
            if self.ready_queue.queue.is_empty() {
                // We can start the DRC operation since the ready queue is empty.
                self.backend.reset_backend()?;
                self.decoding_state = DecodingState::Reset;
            } else {
                // Since the ready queue is not empty yet, we can't start the DRC.
                // Clear the awaiting format event as we cannot process this yet.
                clear_awaiting_format_event(&self.awaiting_format_event);
                return Err(DecodeError::CheckEvents);
            }
        }
        Ok(())
    }

    /// Returns the next pending event, if any, using `on_format_changed` as the format change
    /// callback of the [`StatelessDecoderFormatNegotiator`] if there is a resolution change event
    /// pending.
    fn query_next_event<F>(&mut self, on_format_changed: F) -> Option<DecoderEvent<B::Handle>>
    where
        Self: StatelessVideoDecoder<Handle = B::Handle>,
        C::FormatInfo: Clone,
        F: Fn(&mut Self, &C::FormatInfo) + 'static,
    {
        // The next event is either the next frame, or, if we are awaiting negotiation, the format
        // change event that will allow us to keep going.
        self.ready_queue.next().map(DecoderEvent::FrameReady).or_else(|| {
            if let DecodingState::AwaitingFormat(format_info) = self.decoding_state.clone() {
                on_format_changed(self, &format_info);
                self.decoding_state = DecodingState::Reset;
                clear_awaiting_format_event(&self.awaiting_format_event);
                Some(DecoderEvent::FormatChanged)
            } else {
                None
            }
        })
    }
}

/// Clear the awaiting format event, which an earlier clear may have cleared already: its read then
/// finds the counter at zero (`EAGAIN`) instead of blocking until the next format change.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn clear_awaiting_format_event(event: &EventFd) {
    match event.read() {
        Ok(_) | Err(Errno::EAGAIN) => (),
        Err(e) => panic!("failed to clear the awaiting format event: {e}"),
    }
}

/// Clear the awaiting format event: the stub's holds nothing to clear.
#[cfg(not(any(target_os = "linux", target_os = "android")))]
fn clear_awaiting_format_event(event: &EventFd) {
    event.read().unwrap();
}

#[cfg(test)]
mod failed_pictures_tests;
#[cfg(test)]
mod failed_submit_flush_tests;

#[cfg(test)]
mod finish_access_unit_tests;

#[cfg(test)]
mod host_backend;

#[cfg(test)]
mod lost_reference_tests;

#[cfg(test)]
mod output_order_tests;

#[cfg(test)]
mod refused_unit_tests;

#[cfg(test)]
mod restart_format_tests;

#[cfg(test)]
mod show_existing_frame_tests;

#[cfg(all(test, any(feature = "vaapi", feature = "v4l2")))]
mod visible_rect_tests;
