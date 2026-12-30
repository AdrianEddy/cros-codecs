// Copyright 2024 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

use std::collections::VecDeque;

use thiserror::Error;

use crate::encoder::CodedBitstreamBuffer;
use crate::encoder::EncodeError;
use crate::encoder::EncodeResult;
use crate::encoder::FrameMetadata;
use crate::encoder::Tunings;
use crate::encoder::VideoEncoder;
use crate::BlockingMode;

// The per-codec modules are accelerator-neutral (predictor, BackendRequest,
// blanket StatelessCodec/StatelessEncoderExecute impls) — only their `vaapi`
// submodules are VA-API-specific, and those carry their own cfg gates. Keep
// this layer available to plain-`backend` builds so external encoder
// backends can be implemented against it.
pub mod av1;
pub mod h264;
pub mod h265;
pub(crate) mod predictor;
pub mod vp9;

#[cfg(test)]
mod import_tests;
#[cfg(test)]
mod predictor_trace_tests;
#[cfg(test)]
mod sync_fault_tests;

#[derive(Error, Debug)]
pub enum StatelessBackendError {
    #[error("unsupported profile")]
    UnsupportedProfile,
    #[error("unsupported format")]
    UnsupportedFormat,
    #[error("not enough resources to proceed with the operation now")]
    OutOfResources,
    /// The driver coded no byte for a frame: its output came back empty, with no error of the
    /// driver's, behind the `backend_bytes` bytes the backend writes ahead of the driver's output
    /// (an AV1 frame's temporal delimiter and headers, H.264's in-band parameter sets without
    /// packed headers). No frame codes nothing (frame skipping is off for every codec), so the
    /// encode failed in the driver or the engine: radeonsi reports a VCN job that left no
    /// bitstream only this way. The frame is lost, and with it the reference the frames coded
    /// after it predict from.
    #[error(
        "the driver coded no bytes for this frame (an empty coded buffer with no error of the \
         driver's, behind {backend_bytes} bytes of the backend's own): the encode failed in the \
         driver or the engine"
    )]
    NoCodedBytes { backend_bytes: usize },
    #[error(transparent)]
    Other(#[from] anyhow::Error),
}

pub type StatelessBackendResult<T> = Result<T, StatelessBackendError>;

/// Trait for representing pending encoder output.
pub trait BackendPromise {
    type Output;

    /// Return coded result of the processing. Blocks if processing is not finished yet.
    fn sync(self) -> StatelessBackendResult<Self::Output>;

    /// Return true whenever the underlaying processing is done
    fn is_ready(&self) -> bool;
}

pub struct ReadyPromise<T>(T);

impl<T> From<T> for ReadyPromise<T> {
    fn from(value: T) -> Self {
        ReadyPromise(value)
    }
}

impl<T> BackendPromise for ReadyPromise<T> {
    type Output = T;

    fn sync(self) -> StatelessBackendResult<Self::Output> {
        Ok(self.0)
    }

    fn is_ready(&self) -> bool {
        true
    }
}

/// Wrapper type for [`BackendPromise<Output = Vec<u8>>`], with additional
/// metadata.
pub struct BitstreamPromise<P>
where
    P: BackendPromise<Output = Vec<u8>>,
{
    /// Slice data and reconstructed surface promise
    bitstream: P,

    /// Input frame metadata, for [`CodedBitstreamBuffer`]
    meta: FrameMetadata,
}

impl<P> BackendPromise for BitstreamPromise<P>
where
    P: BackendPromise<Output = Vec<u8>>,
{
    type Output = CodedBitstreamBuffer;

    fn is_ready(&self) -> bool {
        self.bitstream.is_ready()
    }

    fn sync(self) -> StatelessBackendResult<Self::Output> {
        let coded_data = self.bitstream.sync()?;

        log::trace!("synced bitstream size={}", coded_data.len());

        Ok(CodedBitstreamBuffer::new(self.meta, coded_data))
    }
}

/// Internal structure representing all current processing represented using promises and allowing
/// polling for finished promises.
pub(crate) struct OutputQueue<O>
where
    O: BackendPromise,
{
    /// True if the every single polling call shall be blocking
    blocking: BlockingMode,

    /// Queue of currently pending [`BackendPromise`]
    promises: VecDeque<O>,
}

impl<O> OutputQueue<O>
where
    O: BackendPromise,
{
    #[allow(dead_code)]
    pub(crate) fn new(blocking: BlockingMode) -> Self {
        Self { blocking, promises: Default::default() }
    }

    /// Add new pending job to the queue. Which will be returned to client if it is done.
    #[allow(dead_code)]
    pub(crate) fn add_promise(&mut self, pending: O) {
        self.promises.push_back(pending);
    }

    /// Returns the result of an oldest [`BackendPromise`] if it is done processing. If `force_block`
    /// is true, then the function will block till processing of the oldest [`BackendPromise`] is
    /// finished and return it's result.
    pub(crate) fn poll(&mut self, mode: BlockingMode) -> StatelessBackendResult<Option<O::Output>> {
        let block = self.blocking == BlockingMode::Blocking || mode == BlockingMode::Blocking;

        match self.promises.pop_front() {
            Some(o) if block || o.is_ready() => Ok(Some(o.sync()?)),
            Some(o) => {
                self.promises.push_front(o);
                Ok(None)
            }
            None => Ok(None),
        }
    }

    /// Returns true if queue is empty ie. no [`BackendPromise`] is pending.
    pub(crate) fn is_empty(&self) -> bool {
        self.promises.is_empty()
    }

    /// Returns the number of pending [`BackendPromise`]s.
    pub(crate) fn len(&self) -> usize {
        self.promises.len()
    }
}

/// Predictor is responsible for yielding stream parameter sets and creating requests to backend.
/// It accepts the frames and reconstructed frames and returns [`Request`]s for execution. For
/// example [`Predictor`] may hold frames from processing until enough is supplied to create a
/// specific prediction structure. [`Predictor::drain`] may be called to force predictor to
/// yield requests.
pub(super) trait Predictor<Picture, Reference, Request> {
    /// Called by encoder when there is new frame to encode. The predictor may return empty vector
    /// to postpone processing or a set of requests to process frames (it does not have to be a frame
    /// specified in parameters)
    fn new_frame(
        &mut self,
        backend_pic: Picture,
        meta: FrameMetadata,
    ) -> EncodeResult<Vec<Request>>;

    /// This function is called by the encoder, with reconstructed frame when backend finished
    /// processing the frame. the [`Predictor`] may choose to return [`Request`]s to submit to
    /// backend, if reconstructed was required for creating that request.
    fn reconstructed(&mut self, recon: Reference) -> EncodeResult<Vec<Request>>;

    /// Requests the change of dynamic parameters (aka [`Tunings`]) for the stream. The predictor
    /// may choose to delay the change until entire or some part of the structure had been encoded.
    /// However in such case the predictor is responsible for ensuring the change will be
    /// successful.
    fn tune(&mut self, tunings: Tunings) -> EncodeResult<()>;

    /// Force [`Predictor`] to pop at least one frame from internal queue and return a [`Request`]s
    fn drain(&mut self) -> EncodeResult<Vec<Request>>;

    /// Notifies the predictor that `count` most-recently emitted requests were not submitted to
    /// the backend (e.g. submission failed before pushing a `ReconPromise` onto `recon_queue`),
    /// so their trailing pending-reconstruction slots must be popped to preserve FIFO alignment
    /// with `recon_queue`.
    fn cancel_pending_recons(&mut self, _count: usize) {}
}

/// Generic trait for stateless encoder backends
pub trait StatelessVideoEncoderBackend<Codec>: Sized
where
    Codec: StatelessCodec<Self>,
{
    /// Backend's specific representation of the input frame, transformed with [`import_picture`].
    /// Might be a wrapper of the input handle with additional backend specific data or a copy of
    /// an input frame in internal backend's representation.
    ///
    /// [`import_picture`]: StatelessEncoderBackendImport::import_picture
    type Picture: 'static;

    /// Backend's reconstructed frame handle.
    type Reconstructed: 'static;

    /// Backend's specific [`BackendPromise`] for bitstream, a result of
    /// [`StatelessCodec::Request`] submission.
    type CodedPromise: BackendPromise<Output = Vec<u8>>;

    /// Backend's specific [`BackendPromise`] for [`StatelessVideoEncoderBackend::Reconstructed`],
    /// a result of [`StatelessCodec::Request`] submission.
    type ReconPromise: BackendPromise<Output = Self::Reconstructed>;
}

pub trait StatelessEncoderBackendImport<Handle, Picture> {
    /// Imports the input `handle` from client and transforms into `Picture`
    fn import_picture(
        &mut self,
        metadata: &FrameMetadata,
        handle: Handle,
    ) -> StatelessBackendResult<Picture>;
}

/// Trait helping contain all codec specific and backend specific types
pub trait StatelessCodec<Backend>: Sized
where
    Backend: StatelessVideoEncoderBackend<Self>,
{
    /// Codec specific representation of frame reference wrapping a backend reference type
    /// containing a codec specific frame metadata
    type Reference;

    /// A request type that will be delivered to codec specific stateless encoder backend
    type Request;

    /// Codec specific [`BackendPromise`] for [`CodedBitstreamBuffer`] wrapping a backend specific
    /// [`StatelessVideoEncoderBackend::CodedPromise`]
    type CodedPromise: BackendPromise<Output = CodedBitstreamBuffer>;

    /// Codec specific [`BackendPromise`] for [`StatelessCodec::Reference`] wrapping a
    /// backend speficic [`StatelessVideoEncoderBackend::ReconPromise`]
    type ReferencePromise: BackendPromise<Output = Self::Reference>;
}

/// Helper aliases for codec and backend specific types
type Picture<C, B> = <B as StatelessVideoEncoderBackend<C>>::Picture;

type Reference<C, B> = <C as StatelessCodec<B>>::Reference;

type Request<C, B> = <C as StatelessCodec<B>>::Request;

type CodedPromise<C, B> = <C as StatelessCodec<B>>::CodedPromise;

type ReferencePromise<C, B> = <C as StatelessCodec<B>>::ReferencePromise;

type BoxPredictor<C, B> = Box<dyn Predictor<Picture<C, B>, Reference<C, B>, Request<C, B>>>;

/// Where a [`StatelessEncoder`] stands with the first fault it meets outside
/// [`VideoEncoder::encode`]: a coded output whose sync fails, or a frame it cannot reconstruct,
/// predict or submit. The fault ends the encoder, as the frames after it predict from what it
/// lost, and is answered in output order: the outputs submitted before it, then the fault, once,
/// then [`EncodeError::Ended`]. No output submitted after it is synced or answered.
enum Run {
    /// No fault met.
    Running,
    /// A fault met, answered once the `owed` oldest outputs still queued, those submitted before
    /// it, are: none for a failed sync (the outputs ahead of it are synced already, and those after
    /// it were coded from the frame it lost), every queued one for a failure to reconstruct,
    /// predict or submit a frame.
    Ending { fault: EncodeError, owed: usize },
    /// The fault was answered.
    Ended,
}

pub struct StatelessEncoder<Codec, Handle, Backend>
where
    Backend: StatelessVideoEncoderBackend<Codec>,
    Codec: StatelessCodec<Backend>,
{
    /// Pending frame output promise queue
    output_queue: OutputQueue<CodedPromise<Codec, Backend>>,

    /// Pending reconstructed pictures promise queue
    recon_queue: OutputQueue<ReferencePromise<Codec, Backend>>,

    /// [`Predictor`] instance responsible for the encoder decision making
    predictor: BoxPredictor<Codec, Backend>,

    // predictor: Box<dyn Predictor<B::Picture, B::Reference>>,
    coded_queue: VecDeque<CodedBitstreamBuffer>,

    /// Whether the encoder runs, or ends at a fault ([`Run`])
    run: Run,

    /// Number of the currently held frames by the predictor
    predictor_frame_count: usize,

    /// [`StatelessVideoEncoderBackend`] instance to delegate work to
    backend: Backend,

    _phantom: std::marker::PhantomData<Handle>,
}

/// A bridge trait between [`StatelessEncoder`] and codec specific backend trait (eg.
/// [`h264::StatelessH264EncoderBackend`] or [`vp9::StatelessVP9EncoderBackend`]). Accepts
/// `Request` and is responsible for adding resutling [`BackendPromise`] to [`StatelessEncoder`]
/// internal queues and  decrementing the internal predictor frame counter if the backend moved the
/// frame outside predictor ownership.
pub trait StatelessEncoderExecute<Codec, Handle, Backend>
where
    Backend: StatelessVideoEncoderBackend<Codec>,
    Codec: StatelessCodec<Backend>,
{
    fn execute(&mut self, request: Request<Codec, Backend>) -> EncodeResult<()>;
}

impl<Codec, Handle, Backend> StatelessEncoder<Codec, Handle, Backend>
where
    Codec: StatelessCodec<Backend>,
    Backend: StatelessVideoEncoderBackend<Codec>,
    Self: StatelessEncoderExecute<Codec, Handle, Backend>,
{
    #[allow(dead_code)]
    fn new(
        backend: Backend,
        mode: BlockingMode,
        predictor: BoxPredictor<Codec, Backend>,
    ) -> EncodeResult<Self> {
        Ok(Self {
            backend,
            predictor,
            predictor_frame_count: 0,
            coded_queue: Default::default(),
            run: Run::Running,
            output_queue: OutputQueue::new(mode),
            recon_queue: OutputQueue::new(mode),
            _phantom: Default::default(),
        })
    }

    /// The number of the oldest queued outputs that are synced and answered: every one while the
    /// encoder runs, those submitted before the fault once one ends it.
    fn owed(&self) -> usize {
        match self.run {
            Run::Running => self.output_queue.len(),
            Run::Ending { owed, .. } => owed,
            Run::Ended => 0,
        }
    }

    /// Syncs up to `limit` of the outputs owed ([`Self::owed`]) into `coded_queue`, oldest first:
    /// those ready, or each in turn where `mode` blocks. A sync that fails is the fault, ahead of
    /// any met after the output it lost.
    fn sync_outputs(&mut self, mode: BlockingMode, limit: usize) {
        for _ in 0..self.owed().min(limit) {
            match self.output_queue.poll(mode) {
                Ok(Some(coded)) => {
                    self.coded_queue.push_back(coded);
                    if let Run::Ending { owed, .. } = &mut self.run {
                        *owed -= 1;
                    }
                }
                Ok(None) => break,
                Err(e) => {
                    self.run = Run::Ending { fault: e.into(), owed: 0 };
                    break;
                }
            }
        }
    }

    /// Syncs the outputs owed, then, while no fault has ended the encoder, hands the predictor the
    /// reconstructed frames and submits the requests it makes for them.
    fn poll_pending(&mut self, mode: BlockingMode) {
        // Poll the output queue once and then continue polling while new promise is submitted
        self.sync_outputs(mode, usize::MAX);

        if let Run::Running = self.run {
            if let Err(fault) = self.reconstruct(mode) {
                // Answered after every output submitted before it.
                self.run = Run::Ending { fault, owed: self.output_queue.len() };
            }
        }
    }

    /// Submits every request in `requests` to the backend in order. If submission fails partway
    /// through, cancels the failed and any remaining unexecuted requests' pending-reconstruction
    /// entries in the predictor (and adjusts `predictor_frame_count` for unexecuted requests) so
    /// the predictor stays in 1-to-1 FIFO alignment with `recon_queue`.
    fn execute_requests(&mut self, requests: Vec<Request<Codec, Backend>>) -> EncodeResult<()> {
        let mut iter = requests.into_iter();
        while let Some(request) = iter.next() {
            if let Err(err) = self.execute(request) {
                let remaining = iter.len();
                // `execute` already decremented `predictor_frame_count` for the failed request.
                self.predictor_frame_count = self.predictor_frame_count.saturating_sub(remaining);
                self.predictor.cancel_pending_recons(1 + remaining);
                return Err(err);
            }
        }
        Ok(())
    }

    /// Hands the predictor the reconstructed frames, those ready or each in turn where `mode`
    /// blocks, and submits the requests it makes for them.
    fn reconstruct(&mut self, mode: BlockingMode) -> EncodeResult<()> {
        while let Some(recon) = self.recon_queue.poll(mode)? {
            let requests = self.predictor.reconstructed(recon)?;
            if requests.is_empty() {
                // No promise was submitted, therefore break
                break;
            }

            self.execute_requests(requests)?;
        }

        Ok(())
    }

    /// The next answer in output order: an output synced, then, once every output owed ahead of
    /// it is answered, the fault that ended the encoder, then [`EncodeError::Ended`].
    fn next_coded(&mut self) -> EncodeResult<Option<CodedBitstreamBuffer>> {
        if let Some(coded) = self.coded_queue.pop_front() {
            return Ok(Some(coded));
        }
        match std::mem::replace(&mut self.run, Run::Ended) {
            Run::Ending { fault, owed: 0 } => Err(fault),
            Run::Ended => Err(EncodeError::Ended),
            run => {
                self.run = run;
                Ok(None)
            }
        }
    }

    /// Forces the predictor to yield the frames it holds, submitting its requests and syncing
    /// what is submitted, until it holds none or a fault ends the encoder.
    fn drain_predictor(&mut self) -> EncodeResult<()> {
        while matches!(self.run, Run::Running)
            && (self.predictor_frame_count > 0 || !self.recon_queue.is_empty())
        {
            if self.output_queue.is_empty() && self.recon_queue.is_empty() {
                // The OutputQueue is empty and predictor holds frames, force it to yield a request
                // to empty it's internal queue.
                let requests = self.predictor.drain()?;
                if requests.is_empty() {
                    log::error!("failed to drain predictor, no request was returned");
                    return Err(EncodeError::InvalidInternalState);
                }

                self.execute_requests(requests)?;
            }

            self.poll_pending(BlockingMode::Blocking);
        }

        Ok(())
    }

    /// Return the oldest already-submitted coded output, **blocking** on exactly
    /// that one frame if it is still in flight, then surfacing any other now-ready
    /// outputs (and feeding reconstructed frames so the predictor keeps advancing)
    /// without blocking. Returns `None` only when nothing has been submitted to the
    /// backend yet (e.g. the predictor is still holding the frame).
    ///
    /// Unlike [`Self::drain`] (which blocking-drains the *entire* in-flight tail)
    /// this advances the pipeline by exactly one frame, so a caller can cap the
    /// number of in-flight frames — ensuring each backend's per-frame transient
    /// resources (bitstream segment / feedback query) are read before they recycle
    /// — while still keeping several frames overlapped on the timeline.
    ///
    /// A fault is answered in output order, as [`VideoEncoder::poll`] answers it.
    pub fn poll_blocking(&mut self) -> EncodeResult<Option<CodedBitstreamBuffer>> {
        if self.coded_queue.is_empty() {
            // Blocking-sync exactly the front (oldest) submitted promise.
            self.sync_outputs(BlockingMode::Blocking, 1);
            // Surface any further already-ready outputs + feed recons (non-blocking).
            self.poll_pending(BlockingMode::NonBlocking);
        }
        self.next_coded()
    }
}

impl<Codec, Handle, Backend> VideoEncoder<Handle> for StatelessEncoder<Codec, Handle, Backend>
where
    Codec: StatelessCodec<Backend>,
    Backend: StatelessVideoEncoderBackend<Codec>,
    Backend: StatelessEncoderBackendImport<Handle, Backend::Picture>,
    Self: StatelessEncoderExecute<Codec, Handle, Backend>,
{
    fn tune(&mut self, tunings: Tunings) -> EncodeResult<()> {
        self.predictor.tune(tunings)
    }

    fn encode(&mut self, metadata: FrameMetadata, handle: Handle) -> EncodeResult<()> {
        log::trace!("encode: timestamp={} layout={:?}", metadata.timestamp, metadata.layout);

        // Import `handle` to backends representation. A refusal is the import's,
        // apart from a refusal of the frame's coding below: the predictor has not
        // seen the frame, so nothing it holds has changed.
        let backend_pic =
            self.backend.import_picture(&metadata, handle).map_err(EncodeError::ImportFailed)?;

        // Increase the number of frames that predictor holds, before handing one to it
        self.predictor_frame_count += 1;

        // Ask predictor to decide on the next move and execute it
        let requests = self.predictor.new_frame(backend_pic, metadata)?;
        self.execute_requests(requests)?;

        Ok(())
    }

    /// Syncs every output submitted, blocking. A fault met on the way is not answered here but by
    /// [`Self::poll`], after the outputs submitted before it, which the drain syncs.
    fn drain(&mut self) -> EncodeResult<()> {
        log::trace!("currently predictor holds {}", self.predictor_frame_count);

        // Drain the predictor
        if let Err(fault) = self.drain_predictor() {
            // Answered after every output submitted before it.
            self.run = Run::Ending { fault, owed: self.output_queue.len() };
        }

        // There are still some requests being processed. Continue on polling them.
        while self.owed() > 0 {
            self.poll_pending(BlockingMode::Blocking);
        }

        Ok(())
    }

    /// Answers in output order. After a fault, which ends the encoder: the outputs submitted
    /// before it, then the fault, once, then [`EncodeError::Ended`]; no output submitted after it
    /// is synced or answered.
    fn poll(&mut self) -> EncodeResult<Option<CodedBitstreamBuffer>> {
        // Poll on output queue without blocking and try to dueue from coded queue
        self.poll_pending(BlockingMode::NonBlocking);
        self.next_coded()
    }
}
