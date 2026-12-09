// Copyright 2024 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

use std::any::Any;
use std::marker::PhantomData;
use std::rc::Rc;

use anyhow::anyhow;
use libva::BorrowedBufferType;
use libva::BufferType;
use libva::Config;
use libva::Context;
use libva::Display;
use libva::EncCodedBuffer;
use libva::EncPackedHeaderParameter;
use libva::EncPackedHeaderType;
use libva::MappedCodedBuffer;
use libva::Picture;
use libva::PictureEnd;
use libva::PictureNew;
use libva::Surface;
use libva::SurfaceMemoryDescriptor;
use libva::UsageHint;
use libva::VAEntrypoint::VAEntrypointEncSlice;
use libva::VAEntrypoint::VAEntrypointEncSliceLP;
use libva::VAProfile;
use libva::VASurfaceStatus;

use crate::backend::vaapi::surface_pool::PooledVaSurface;
use crate::backend::vaapi::surface_pool::VaSurfacePool;
use crate::backend::vaapi::FORMAT_MAP;
use crate::decoder::FramePool;
use crate::encoder::stateless::BackendPromise;
use crate::encoder::stateless::StatelessBackendError;
use crate::encoder::stateless::StatelessBackendResult;
use crate::encoder::stateless::StatelessEncoderBackendImport;
use crate::encoder::FrameMetadata;
use crate::encoder::InvalidRateControlError;
use crate::encoder::RateControl;
use crate::encoder::Tunings;
use crate::video_frame::VideoFrame;
use crate::Fourcc;
use crate::Resolution;

/// The number of frames that encoder backend should initialize scratch pool with.
const INITIAL_SCRATCH_POOL_SIZE: usize = 16;
/// The maximum size of scratch pool size, after which the backend will refure to allocate more
/// scratch frames.
const MAX_SCRATCH_POOL_SIZE: usize = INITIAL_SCRATCH_POOL_SIZE * 4;

impl From<libva::VaError> for StatelessBackendError {
    fn from(value: libva::VaError) -> Self {
        Self::Other(value.into())
    }
}

/// Upper bound (in bytes) for a single **CQP** (constant-quality; no bitrate
/// target) coded frame at `coded_size`: `3 * width * height + 64 KiB`. This is
/// twice the uncompressed 8-bit 4:2:0 frame
/// (1.5 B/px) plus header slack. It over-estimates the largest possible
/// compressed frame (a near-lossless all-I_PCM IDR is ~the uncompressed size),
/// so a realistic low-QP 4K/8K IDR fits. Replaces the former fixed 1.5 MB
/// default, which such an IDR would silently overflow (truncating the access
/// unit).
pub fn cqp_coded_buffer_size(coded_size: Resolution) -> usize {
    let (w, h) = (coded_size.width as usize, coded_size.height as usize);
    w.saturating_mul(h).saturating_mul(3).saturating_add(1 << 16)
}

/// Map a [`RateControl`] variant to the libva `VA_RC_*` bitmask the encode
/// config advertises through `VAConfigAttribRateControl`. CBR / CQP are
/// unchanged; VBR selects `VA_RC_VBR` (peak carried in
/// `bits_per_second`, average expressed via `target_percentage`).
///
/// Every VA encoder constructor resolves its RC mode through this map, so the
/// documented parameter invariants (VBR: `max_bitrate >= avg_bitrate > 0`) are
/// enforced here — the construction boundary — before a VA config is created.
pub(crate) fn rate_control_to_va_rc(
    rate_control: &RateControl,
) -> Result<u32, InvalidRateControlError> {
    rate_control.validate()?;
    Ok(match rate_control {
        RateControl::ConstantBitrate(_) => libva::VA_RC_CBR,
        RateControl::VariableBitrate { .. } => libva::VA_RC_VBR,
        RateControl::ConstantQuality(_) => libva::VA_RC_CQP,
    })
}

/// VBR average/peak ratio as a VA `target_percentage` in `1..=100`. The VA
/// rate-control misc param carries the **peak** in `bits_per_second`; VA then
/// derives the average as `bits_per_second * target_percentage / 100`
/// (`VAEncMiscParameterRateControl`), so the average/peak ratio is
/// `avg * 100 / max`. The result is integer-truncated and clamped: a degenerate
/// `avg == max` is CBR-like at the 100% ceiling, a
/// tiny average floors at 1%, and `max == 0` guards the division (→ 100).
pub(crate) fn vbr_target_percentage(avg_bitrate: u64, max_bitrate: u64) -> u32 {
    if max_bitrate == 0 {
        return 100;
    }
    (avg_bitrate.saturating_mul(100) / max_bitrate).clamp(1, 100) as u32
}

/// The all-three-or-none packed-header decision. Given the queried
/// `VAConfigAttribEncPackedHeaders` value, returns the mask of headers the
/// application must supply: the full `SEQUENCE | PICTURE | SLICE` set when the
/// driver advertises all three, or `0` (`VA_ENC_PACKED_HEADER_NONE`) when
/// the attribute is unsupported or only partially advertised. Both the H.264
/// and the HEVC backend take it, as Chromium's VA-API encoders do: a driver
/// that parses a packed slice header reads the parameter sets it needs for that
/// from the packed ones (radeonsi takes H.264's `entropy_coding_mode_flag` from
/// the packed PPS alone), so a slice header packed beside driver-written
/// parameter sets is a combination nothing pins. Pure — unit tested without a
/// driver.
pub(crate) fn decide_packed_headers(attrib_value: u32) -> u32 {
    const NEED: u32 = libva::VA_ENC_PACKED_HEADER_SEQUENCE
        | libva::VA_ENC_PACKED_HEADER_PICTURE
        | libva::VA_ENC_PACKED_HEADER_SLICE;
    if attrib_value == libva::VA_ATTRIB_NOT_SUPPORTED {
        return libva::VA_ENC_PACKED_HEADER_NONE;
    }
    if attrib_value & NEED == NEED {
        NEED
    } else {
        libva::VA_ENC_PACKED_HEADER_NONE
    }
}

/// Query the driver's packed-header support for `profile`/`entrypoint` and apply
/// [`decide_packed_headers`]. A query failure is treated as "self-generating"
/// (`0`) for drivers that generate the headers themselves.
pub(crate) fn query_packed_headers(
    display: &Display,
    profile: VAProfile::Type,
    entrypoint: libva::VAEntrypoint::Type,
) -> u32 {
    let mut attrs = [libva::VAConfigAttrib {
        type_: libva::VAConfigAttribType::VAConfigAttribEncPackedHeaders,
        value: 0,
    }];
    match display.get_config_attributes(profile, entrypoint, &mut attrs) {
        Ok(()) => decide_packed_headers(attrs[0].value),
        Err(_) => libva::VA_ENC_PACKED_HEADER_NONE,
    }
}

pub(crate) fn tunings_to_libva_rc<const CLAMP_MIN_QP: u32, const CLAMP_MAX_QP: u32>(
    tunings: &Tunings,
) -> StatelessBackendResult<libva::EncMiscParameterRateControl> {
    // Enforce the documented rate-control invariants (VBR:
    // `max_bitrate >= avg_bitrate > 0`) before deriving any VA parameter.
    tunings.rate_control.validate().map_err(|e| anyhow::anyhow!(e))?;

    let bits_per_second = tunings.rate_control.bitrate_target().unwrap_or(0);
    let bits_per_second = u32::try_from(bits_per_second).map_err(|e| anyhow::anyhow!(e))?;

    // Target/peak ratio. VBR carries the peak in `bits_per_second` (via
    // `bitrate_target`) and expresses the average through `target_percentage`
    // (`avg = bits_per_second * pct / 100`); CBR / CQP keep the full 100%
    // (single rate target / no rate target).
    let target_percentage = match tunings.rate_control {
        RateControl::VariableBitrate { avg_bitrate, max_bitrate } => {
            vbr_target_percentage(avg_bitrate, max_bitrate)
        }
        _ => 100,
    };

    // Window size in ms that the RC should apply to
    const WINDOW_SIZE: u32 = 1_500;

    // Clamp minium QP
    let min_qp = tunings.min_quality.clamp(CLAMP_MIN_QP, CLAMP_MAX_QP);

    let basic_unit_size = 0;

    // Don't reset the rate controller
    const RESET: u32 = 0;

    // Don't skip frames
    const DISABLE_FRAME_SKIP: u32 = 1;

    // Allow bit stuffing
    const DISABLE_BIT_STUFFING: u32 = 0;

    // Use default
    const MB_RATE_CONTROL: u32 = 0;

    // SVC encoding is not supported for now
    const TEMPORAL_ID: u32 = 0;

    // Don't ensure intraframe size
    const CFS_I_FRAMES: u32 = 0;

    // We don't use hierarchical B frames currently
    const ENABLE_PARALLEL_BRC: u32 = 0;

    // Disable dynamic scaling
    const ENABLE_DYNAMIC_SCALING: u32 = 0;

    // Use default tolerance mode
    const FRAME_TOLERANCE_MODE: u32 = 0;

    // ICQ mode is not used
    const ICQ_QUALITY_FACTOR: u32 = 0;

    // Clamp maximum QP
    let max_qp = tunings.max_quality.clamp(CLAMP_MIN_QP, CLAMP_MAX_QP);

    // Unsed
    const QUALITY_FACTOR: u32 = 0;

    // No limits
    const TARGET_FRAME_SIZE: u32 = 0;

    // If ConstantQuality is used then set to it's value, otherwise use middle
    let initial_qp = match tunings.rate_control {
        RateControl::ConstantQuality(qp) => qp.clamp(min_qp, max_qp),
        _ => (min_qp + max_qp) / 2,
    };

    Ok(libva::EncMiscParameterRateControl::new(
        bits_per_second,
        target_percentage,
        WINDOW_SIZE,
        initial_qp,
        min_qp,
        basic_unit_size,
        libva::RcFlags::new(
            RESET,
            DISABLE_FRAME_SKIP,
            DISABLE_BIT_STUFFING,
            MB_RATE_CONTROL,
            TEMPORAL_ID,
            CFS_I_FRAMES,
            ENABLE_PARALLEL_BRC,
            ENABLE_DYNAMIC_SCALING,
            FRAME_TOLERANCE_MODE,
        ),
        ICQ_QUALITY_FACTOR,
        max_qp,
        QUALITY_FACTOR,
        TARGET_FRAME_SIZE,
    ))
}

pub struct Reconstructed(PooledVaSurface<()>);

impl Reconstructed {
    pub(crate) fn surface(&self) -> &Surface<()> {
        use std::borrow::Borrow;
        Borrow::<Surface<()>>::borrow(&self.0)
    }

    pub(crate) fn surface_id(&self) -> u32 {
        self.surface().id()
    }
}

pub struct VaapiBackend<M, H>
where
    M: SurfaceMemoryDescriptor,
    H: std::borrow::Borrow<Surface<M>> + 'static,
{
    /// VA config.
    #[allow(dead_code)]
    va_config: Config,

    /// VA context used for encoding.
    context: Rc<Context>,

    _va_profile: VAProfile::Type,
    /// Coded (aligned) resolution — used to size the CQP coded output buffer
    /// from resolution (see [`Self::new_coded_buffer`]).
    coded_size: Resolution,
    /// The mask of application-packed header types the driver expects
    /// (`VA_ENC_PACKED_HEADER_*`). `0` (`VA_ENC_PACKED_HEADER_NONE`) means the
    /// driver self-generates them; a non-zero value means the codec backend must submit the packed
    /// parameter sets (and slice header). See [`crate::encoder::stateless::h264::vaapi`],
    /// [`crate::encoder::stateless::h265::vaapi`] and [`crate::encoder::stateless::av1::vaapi`].
    packed_headers: u32,
    /// Where [`Self::add_packed_header`] synthesizes each packed header. `vaCreateBuffer` copies
    /// it, so one buffer serves every header and steady-state encoding allocates none for them.
    packed_header: Vec<u8>,
    /// AV1: how many bytes the `obu_size` of a packed frame header takes
    /// (`VAConfigAttribEncAV1Ext2::obu_size_bytes_minus1 + 1`), a fixed length so the driver
    /// rewrites the header's quantizer and filters in place. 0 for the other codecs. See
    /// [`crate::encoder::stateless::av1::vaapi`].
    obu_size_bytes: usize,
    scratch_pool: VaSurfacePool<()>,
    _phantom: PhantomData<(M, H)>,
}

impl<M, H> VaapiBackend<M, H>
where
    M: SurfaceMemoryDescriptor,
    H: std::borrow::Borrow<Surface<M>>,
{
    pub fn new(
        display: Rc<Display>,
        va_profile: VAProfile::Type,
        fourcc: Fourcc,
        coded_size: Resolution,
        bitrate_control: u32,
        low_power: bool,
    ) -> StatelessBackendResult<Self> {
        // Drivers that self-generate the parameter sets need no packed-header
        // attribute.
        Self::new_with_packed_headers(
            display,
            va_profile,
            fourcc,
            coded_size,
            bitrate_control,
            low_power,
            libva::VA_ENC_PACKED_HEADER_NONE,
        )
    }

    /// [`Self::new`] plus the `VAConfigAttribEncPackedHeaders` value the codec
    /// needs. When `packed_headers != 0` the config advertises it so the driver
    /// accepts the application-packed parameter sets (and slice header);
    /// `0` leaves the attribute off (the driver self-generates).
    ///
    /// With packed headers the driver writes the whole access unit, parameter sets
    /// included, so an H.264 encoder over this backend clears
    /// [`EncoderConfig::emit_parameter_sets`](crate::encoder::h264::EncoderConfig::emit_parameter_sets),
    /// as `StatelessEncoder::new_vaapi` does.
    pub fn new_with_packed_headers(
        display: Rc<Display>,
        va_profile: VAProfile::Type,
        fourcc: Fourcc,
        coded_size: Resolution,
        bitrate_control: u32,
        low_power: bool,
        packed_headers: u32,
    ) -> StatelessBackendResult<Self> {
        let format_map = FORMAT_MAP
            .iter()
            .find(|&map| map.va_fourcc == fourcc.0)
            .ok_or_else(|| StatelessBackendError::UnsupportedFormat)?;

        let rt_format = format_map.rt_format;

        let mut attrs = vec![
            libva::VAConfigAttrib {
                type_: libva::VAConfigAttribType::VAConfigAttribRTFormat,
                value: rt_format,
            },
            libva::VAConfigAttrib {
                type_: libva::VAConfigAttribType::VAConfigAttribRateControl,
                value: bitrate_control,
            },
        ];
        if packed_headers != libva::VA_ENC_PACKED_HEADER_NONE {
            attrs.push(libva::VAConfigAttrib {
                type_: libva::VAConfigAttribType::VAConfigAttribEncPackedHeaders,
                value: packed_headers,
            });
        }

        let va_config = display.create_config(
            attrs,
            va_profile,
            if low_power { VAEntrypointEncSliceLP } else { VAEntrypointEncSlice },
        )?;

        let context = display.create_context::<M>(
            &va_config,
            coded_size.width,
            coded_size.height,
            None,
            true,
        )?;

        let mut scratch_pool = VaSurfacePool::new(
            Rc::clone(&display),
            rt_format,
            Some(UsageHint::USAGE_HINT_ENCODER),
            coded_size,
        );

        // TODO: Allow initial size to be changed
        scratch_pool.add_frames(vec![(); INITIAL_SCRATCH_POOL_SIZE])?;

        Ok(Self {
            va_config,
            context,
            scratch_pool,
            coded_size,
            packed_headers,
            packed_header: Vec::new(),
            obu_size_bytes: 0,
            _va_profile: va_profile,
            _phantom: Default::default(),
        })
    }

    /// The mask of application-packed header types the driver expects (see the
    /// [`Self::packed_headers`] field). The H.264, HEVC and AV1 backends read it to
    /// decide which packed headers to synthesise.
    pub(crate) fn packed_headers(&self) -> u32 {
        self.packed_headers
    }

    /// The length of a packed AV1 frame header's `obu_size` (the [`Self::obu_size_bytes`]
    /// field).
    pub(crate) fn obu_size_bytes(&self) -> usize {
        self.obu_size_bytes
    }

    /// Sets the length of a packed AV1 frame header's `obu_size`, the driver's
    /// `VAConfigAttribEncAV1Ext2` choice the AV1 backend queried.
    pub(crate) fn set_obu_size_bytes(&mut self, obu_size_bytes: usize) {
        self.obu_size_bytes = obu_size_bytes;
    }

    pub(crate) fn context(&self) -> &Rc<Context> {
        &self.context
    }

    /// Synthesize an application-packed header and queue it on `picture`: the
    /// `VAEncPackedHeaderParameterBuffer` + `VAEncPackedHeaderDataBuffer` pair.
    /// `synthesize` writes one complete Annex-B NAL unit (start code included)
    /// with its emulation-prevention bytes in (`has_emulation_bytes`), or one AV1
    /// OBU, and returns the zero bits that complete its last byte: none for a NAL
    /// unit or OBU that ends byte-aligned, some for one that ends mid-byte (an H.264
    /// slice header, which the driver continues with the slice data from the last
    /// bit stated). It writes into the backend's [`Self::packed_header`] buffer,
    /// which `vaCreateBuffer` copies. A synthesis that fails is a `packed header`
    /// context over the synthesizer's error, kept typed as its source.
    pub(crate) fn add_packed_header<P, E: std::error::Error + Send + Sync + 'static>(
        &mut self,
        picture: &mut Picture<PictureNew, P>,
        header_type: EncPackedHeaderType,
        synthesize: impl FnOnce(&mut Vec<u8>) -> Result<u8, E>,
    ) -> StatelessBackendResult<()> {
        let data = &mut self.packed_header;
        data.clear();
        let padding = synthesize(data).map_err(|e| {
            StatelessBackendError::Other(anyhow::Error::new(e).context("packed header"))
        })?;
        let bit_length = (data.len() * 8) as u32 - u32::from(padding);
        let param = BufferType::EncPackedHeaderParameter(EncPackedHeaderParameter::new(
            header_type,
            bit_length,
            /* has_emulation */ true,
        ));
        picture.add_buffer(self.context.create_buffer(param)?);
        let payload = BorrowedBufferType::EncPackedHeaderData(data.as_slice());
        picture.add_buffer(self.context.create_buffer_borrowed(payload)?);
        Ok(())
    }

    pub(crate) fn new_coded_buffer(
        &self,
        rate_control: &RateControl,
    ) -> StatelessBackendResult<EncCodedBuffer> {
        // Coded buffer size multiplier. It's inteded to give head room for the encoder.
        const CODED_SIZE_MUL: usize = 2;

        let coded_size = rate_control
            .bitrate_target()
            // CBR: 2× the target bitrate (bytes) — unchanged, generously provisioned.
            .map(|e| e as usize * CODED_SIZE_MUL)
            // CQP (ConstantQuality): no bitrate target, so bound the buffer from the
            // coded resolution instead of a fixed default that a low-QP 4K/8K IDR
            // would silently overflow.
            .unwrap_or_else(|| cqp_coded_buffer_size(self.coded_size));

        Ok(self.context().create_enc_coded(coded_size)?)
    }

    // Creates an empty surface that will be filled with reconstructed picture during encoding
    // which will be later used as frame reference
    pub(crate) fn new_scratch_picture(&mut self) -> StatelessBackendResult<Reconstructed> {
        if self.scratch_pool.num_free_frames() == 0 {
            if self.scratch_pool.num_managed_frames() >= MAX_SCRATCH_POOL_SIZE {
                log::error!("Scratch pool is exhausted and hit the size limit");
                return Err(StatelessBackendError::OutOfResources);
            }

            log::debug!(
                "Scratch pool empty, allocating one more surface. (previous pool size: {})",
                self.scratch_pool.num_managed_frames()
            );
            self.scratch_pool.add_frames(vec![()])?;
        }

        let surface =
            self.scratch_pool.get_surface().ok_or(StatelessBackendError::OutOfResources)?;

        Ok(Reconstructed(surface))
    }
}

impl<M, Handle> StatelessEncoderBackendImport<Handle, Handle> for VaapiBackend<M, Handle>
where
    M: SurfaceMemoryDescriptor,
    Handle: std::borrow::Borrow<Surface<M>>,
{
    fn import_picture(
        &mut self,
        _metadata: &FrameMetadata,
        handle: Handle,
    ) -> StatelessBackendResult<Handle> {
        Ok(handle)
    }
}

impl<V: VideoFrame> StatelessEncoderBackendImport<V, Surface<V::MemDescriptor>>
    for VaapiBackend<V::MemDescriptor, Surface<V::MemDescriptor>>
{
    fn import_picture(
        &mut self,
        _metadata: &FrameMetadata,
        handle: V,
    ) -> StatelessBackendResult<Surface<V::MemDescriptor>> {
        Ok(handle.to_native_handle(self.context.display()).map_err(|err| anyhow!(err))?.into())
    }
}

/// Vaapi's implementation of [`crate::encoder::stateless::BackendPromise`]
pub struct CodedOutputPromise<M, P>
where
    M: SurfaceMemoryDescriptor,
    P: std::borrow::Borrow<Surface<M>>,
{
    /// Currently processed picture/surface.
    handle: Picture<PictureEnd, P>,

    /// Hold reference frames/object from being dropped while `handle` is processed.
    references: Vec<Rc<dyn Any>>,

    // VaBuffer where the coded output will be present after processing
    // is finished.
    coded_buf: EncCodedBuffer,

    /// Container for the request output. Moved from
    /// [`crate::encoder::stateless::StatelessVideoEncoderBackend`] request. The output will be
    /// appended to it.
    coded_output: Vec<u8>,

    _phantom: PhantomData<M>,
}

impl<M, P> CodedOutputPromise<M, P>
where
    M: SurfaceMemoryDescriptor,
    P: std::borrow::Borrow<Surface<M>>,
{
    pub fn new(
        handle: Picture<PictureEnd, P>,
        references: Vec<Rc<dyn Any>>,
        coded_buf: EncCodedBuffer,
        coded_output: Vec<u8>,
    ) -> Self {
        Self { handle, references, coded_buf, coded_output, _phantom: Default::default() }
    }
}

/// One segment of a mapped coded buffer, as [`append_coded_segments`] reads it.
pub(crate) struct CodedSegment<'a> {
    pub(crate) status: u32,
    pub(crate) bit_offset: u32,
    pub(crate) buf: &'a [u8],
}

/// The driver's segment statuses that mean the coded buffer does not hold the
/// whole frame.
const OVERFLOW_MASK: u32 = libva::VA_CODED_BUF_STATUS_SLICE_OVERFLOW_MASK
    | libva::VA_CODED_BUF_STATUS_FRAME_SIZE_OVERFLOW
    | libva::VA_CODED_BUF_STATUS_BAD_BITSTREAM;

/// The frame's bitstream: `bitstream` (what the backend wrote ahead of the
/// driver's output: an AV1 frame's temporal delimiter, sequence and frame
/// headers, an H.264 frame's in-band parameter sets without packed headers),
/// then every segment the driver wrote.
///
/// A driver-reported overflow/corruption in a segment's status means the output
/// does not hold the whole frame: a real error instead of a truncated,
/// undecodable access unit. `new_coded_buffer` sizes the buffer so this is
/// effectively unreachable for realistic content; this is the
/// belt-and-suspenders guard on the sharp edge (a low-QP high-resolution IDR).
///
/// A driver that wrote no byte for the frame failed it too
/// ([`StatelessBackendError::NoCodedBytes`]). Every frame codes at least its
/// slice or tile data, and none is skipped (`DISABLE_FRAME_SKIP`,
/// [`tunings_to_libva_rc`], for every codec), but a driver can report a frame
/// its engine failed only as an empty coded buffer, with no segment status and
/// no VA error: radeonsi does so for a VCN job that left no bitstream
/// (`radeon_enc_get_feedback`). Passed on, that frame would be an empty sample,
/// or the backend's own headers alone, and every frame after it would predict
/// from a reference the engine never wrote. The count is of the driver's bytes:
/// the backend's own bytes ahead of them are no coded picture. The failure is
/// typed so that a client tells a frame the engine lost from a call that
/// failed.
pub(crate) fn append_coded_segments<'a>(
    mut bitstream: Vec<u8>,
    segments: impl IntoIterator<Item = CodedSegment<'a>>,
) -> StatelessBackendResult<Vec<u8>> {
    let mut driver_bytes = 0usize;
    for segment in segments {
        if segment.status & OVERFLOW_MASK != 0 {
            return Err(StatelessBackendError::Other(anyhow!(
                "vaapi encode: coded buffer overflow/corruption (VACodedBufferSegment status \
                 {:#x}) — the encoded frame did not fit the coded output buffer or is corrupt",
                segment.status
            )));
        }
        // TODO: Handle flags?
        // NOTE: on flags: 0-7 bits are average QP value
        if segment.bit_offset > 0 {
            log::warn!("unsupported bit_offset != 0 (yet)");
        }
        driver_bytes += segment.buf.len();
        bitstream.extend_from_slice(segment.buf);
    }
    if driver_bytes == 0 {
        return Err(StatelessBackendError::NoCodedBytes { backend_bytes: bitstream.len() });
    }
    Ok(bitstream)
}

impl<M, H> BackendPromise for CodedOutputPromise<M, H>
where
    M: SurfaceMemoryDescriptor,
    H: std::borrow::Borrow<Surface<M>>,
{
    type Output = Vec<u8>;

    fn sync(mut self) -> StatelessBackendResult<Self::Output> {
        if let Err((err, _)) = self.handle.sync() {
            // TODO consider going back to PictureEnd
            return Err(err.into());
        }

        // Drop all references as processing is finished
        self.references.clear();

        // Map coded buffer and collect bitstream
        let coded = MappedCodedBuffer::new(&self.coded_buf)?;
        append_coded_segments(
            self.coded_output,
            coded.segments().iter().map(|segment| CodedSegment {
                status: segment.status,
                bit_offset: segment.bit_offset,
                buf: segment.buf,
            }),
        )
    }

    fn is_ready(&self) -> bool {
        match self.handle.surface().query_status() {
            Ok(status) => status == VASurfaceStatus::VASurfaceReady,
            Err(_) => {
                // An error occurred while processing or checking the status of the underlying
                // processing, in both cases consider it is done. In either cases it will be
                // returned with [`sync`].
                true
            }
        }
    }
}

#[cfg(test)]
#[path = "encoder_coded_segments_tests.rs"]
mod coded_segments_tests;

#[cfg(test)]
pub(crate) mod tests {
    use std::borrow::Borrow;

    use libva::VA_FOURCC_NV12;
    use libva::VA_FOURCC_P010;

    use super::*;
    use crate::encoder::tests::fill_test_frame_nv12;
    use crate::encoder::tests::fill_test_frame_p010;
    use crate::encoder::tests::get_test_frame_t;
    use crate::encoder::FrameMetadata;
    use crate::FrameLayout;

    /// VBR rate-control mapping. Pure host test (no VA display):
    /// `VariableBitrate` selects `VA_RC_VBR`, the peak (`max_bitrate`) rides
    /// `bits_per_second` via `bitrate_target`, and the average is expressed as
    /// `target_percentage = avg*100/max`. CBR / CQP are unchanged.
    #[test]
    fn vbr_maps_to_va_rc_vbr_with_peak_and_target_percentage() {
        // avg 4 Mbit/s under an 8 Mbit/s peak → VA_RC_VBR at 50%.
        let vbr = RateControl::VariableBitrate { avg_bitrate: 4_000_000, max_bitrate: 8_000_000 };
        assert_eq!(rate_control_to_va_rc(&vbr), Ok(libva::VA_RC_VBR));
        // `bits_per_second` carries the peak (max); VA derives the average from
        // `target_percentage`.
        assert_eq!(vbr.bitrate_target(), Some(8_000_000));
        assert_eq!(vbr_target_percentage(4_000_000, 8_000_000), 50);

        // target_percentage math: 75%, integer truncation (87.5 → 87), and a
        // degenerate avg == max at the 100% ceiling.
        assert_eq!(vbr_target_percentage(6_000_000, 8_000_000), 75);
        assert_eq!(vbr_target_percentage(7_000_000, 8_000_000), 87);
        assert_eq!(vbr_target_percentage(8_000_000, 8_000_000), 100);
        // Clamp guards: a tiny average floors at 1%; an over-peak average (which
        // the caller rejects) still caps at 100%; max == 0 guards the division.
        assert_eq!(vbr_target_percentage(1, 1_000_000), 1);
        assert_eq!(vbr_target_percentage(9_000_000, 8_000_000), 100);
        assert_eq!(vbr_target_percentage(1_000_000, 0), 100);

        // Invariant-violating VBR parameters are rejected at the construction
        // boundary instead of programming a bogus rate controller.
        assert!(rate_control_to_va_rc(&RateControl::VariableBitrate {
            avg_bitrate: 0,
            max_bitrate: 8_000_000
        })
        .is_err());
        assert!(rate_control_to_va_rc(&RateControl::VariableBitrate {
            avg_bitrate: 8_000_000,
            max_bitrate: 4_000_000
        })
        .is_err());

        // CBR / CQP mappings are untouched.
        assert_eq!(
            rate_control_to_va_rc(&RateControl::ConstantBitrate(5_000_000)),
            Ok(libva::VA_RC_CBR)
        );
        assert_eq!(rate_control_to_va_rc(&RateControl::ConstantQuality(26)), Ok(libva::VA_RC_CQP));
        assert_eq!(RateControl::ConstantBitrate(5_000_000).bitrate_target(), Some(5_000_000));
        assert_eq!(RateControl::ConstantQuality(26).bitrate_target(), None);
    }

    fn map_surface<'a, M: SurfaceMemoryDescriptor>(
        display: &Rc<Display>,
        surface: &'a Surface<M>,
        fourcc: u32,
    ) -> libva::Image<'a> {
        let image_fmts = display.query_image_formats().unwrap();
        let image_fmt = image_fmts.into_iter().find(|f| f.fourcc == fourcc).unwrap();

        libva::Image::create_from(surface, image_fmt, surface.size(), surface.size()).unwrap()
    }

    fn map_surface_nv12<'a, M: SurfaceMemoryDescriptor>(
        display: &Rc<Display>,
        surface: &'a Surface<M>,
    ) -> libva::Image<'a> {
        map_surface(display, surface, VA_FOURCC_NV12)
    }

    fn map_surface_p010<'a, M: SurfaceMemoryDescriptor>(
        display: &Rc<Display>,
        surface: &'a Surface<M>,
    ) -> libva::Image<'a> {
        map_surface(display, surface, VA_FOURCC_P010)
    }

    /// Uploads raw NV12 to Surface
    pub fn upload_nv12_img<M: SurfaceMemoryDescriptor>(
        display: &Rc<Display>,
        surface: &Surface<M>,
        width: u32,
        height: u32,
        data: &[u8],
    ) {
        let mut image = map_surface_nv12(display, surface);

        let va_image = *image.image();
        let dest = image.as_mut();
        let width = width as usize;
        let height = height as usize;

        let mut src: &[u8] = data;
        let mut dst = &mut dest[va_image.offsets[0] as usize..];

        // Copy luma
        for _ in 0..height {
            dst[..width].copy_from_slice(&src[..width]);
            dst = &mut dst[va_image.pitches[0] as usize..];
            src = &src[width..];
        }

        // Advance to the offset of the chroma plane
        let mut src = &data[width * height..];
        let mut dst = &mut dest[va_image.offsets[1] as usize..];

        let height = height / 2;

        // Copy chroma
        for _ in 0..height {
            dst[..width].copy_from_slice(&src[..width]);
            dst = &mut dst[va_image.pitches[1] as usize..];
            src = &src[width..];
        }

        surface.sync().unwrap();
        drop(image);
    }

    /// Helper struct. [`Iterator`] to fetch frames from [`SurfacePool`].
    pub struct PooledFrameIterator {
        counter: u64,
        display: Rc<Display>,
        pool: VaSurfacePool<()>,
        frame_layout: FrameLayout,
    }

    impl PooledFrameIterator {
        pub fn new(
            display: Rc<Display>,
            pool: VaSurfacePool<()>,
            frame_layout: FrameLayout,
        ) -> Self {
            Self { counter: 0, display, pool, frame_layout }
        }
    }

    impl Iterator for PooledFrameIterator {
        type Item = (FrameMetadata, PooledVaSurface<()>);

        fn next(&mut self) -> Option<Self::Item> {
            let handle = self.pool.get_surface().unwrap();

            let meta = FrameMetadata {
                layout: self.frame_layout.clone(),
                force_keyframe: false,
                timestamp: self.counter,
            };

            self.counter += 1;

            Some((meta, handle))
        }
    }

    /// Helper struct. Uses [`Iterator`] with raw chunks and uploads to pooled surface from
    /// [`SurfacePool`] to produce frames.
    pub struct NV12FrameProducer<'l, I>
    where
        I: Iterator<Item = &'l [u8]>,
    {
        raw_iterator: I,
        pool_iter: PooledFrameIterator,
    }

    impl<'l, I> NV12FrameProducer<'l, I>
    where
        I: Iterator<Item = &'l [u8]>,
    {
        #[allow(dead_code)]
        pub fn new(
            raw_iterator: I,
            display: Rc<Display>,
            pool: VaSurfacePool<()>,
            frame_layout: FrameLayout,
        ) -> Self {
            Self { raw_iterator, pool_iter: PooledFrameIterator::new(display, pool, frame_layout) }
        }
    }

    impl<'l, I> Iterator for NV12FrameProducer<'l, I>
    where
        I: Iterator<Item = &'l [u8]>,
    {
        type Item = (FrameMetadata, PooledVaSurface<()>);

        fn next(&mut self) -> Option<Self::Item> {
            let raw = match self.raw_iterator.next() {
                Some(raw) => raw,
                None => return None,
            };

            let (meta, handle) = self.pool_iter.next().unwrap();

            let width = meta.layout.size.width;
            let height = meta.layout.size.height;
            debug_assert_eq!((width * height + width * height / 2) as usize, raw.len());

            upload_nv12_img(&self.pool_iter.display, handle.borrow(), width, height, raw);

            Some((meta, handle))
        }
    }

    pub fn upload_test_frame_nv12<M: SurfaceMemoryDescriptor>(
        display: &Rc<Display>,
        surface: &Surface<M>,
        t: f32,
    ) {
        let mut image = map_surface_nv12(display, surface);

        let (width, height) = image.display_resolution();

        let offsets = image.image().offsets;
        let pitches = image.image().pitches;

        fill_test_frame_nv12(
            width as usize,
            height as usize,
            [pitches[0] as usize, pitches[1] as usize],
            [offsets[0] as usize, offsets[1] as usize],
            t,
            image.as_mut(),
        );

        drop(image);
        surface.sync().unwrap();
    }

    pub fn upload_test_frame_p010<M: SurfaceMemoryDescriptor>(
        display: &Rc<Display>,
        surface: &Surface<M>,
        t: f32,
    ) {
        let mut image = map_surface_p010(display, surface);

        let (width, height) = image.display_resolution();

        let offsets = image.image().offsets;
        let pitches = image.image().pitches;

        fill_test_frame_p010(
            width as usize,
            height as usize,
            [pitches[0] as usize, pitches[1] as usize],
            [offsets[0] as usize, offsets[1] as usize],
            t,
            image.as_mut(),
        );

        drop(image);
        surface.sync().unwrap();
    }

    /// Helper struct. Procedurally generate NV12 frames for test purposes.
    pub struct TestFrameGenerator {
        counter: u64,
        max_count: u64,
        pool_iter: PooledFrameIterator,
        display: Rc<Display>,
        fourcc: Fourcc,
    }

    impl TestFrameGenerator {
        pub fn new(
            max_count: u64,
            display: Rc<Display>,
            pool: VaSurfacePool<()>,
            frame_layout: FrameLayout,
        ) -> Self {
            Self {
                counter: 0,
                max_count,
                fourcc: frame_layout.format.0,
                pool_iter: PooledFrameIterator::new(display.clone(), pool, frame_layout),
                display,
            }
        }
    }

    impl Iterator for TestFrameGenerator {
        type Item = (FrameMetadata, PooledVaSurface<()>);

        fn next(&mut self) -> Option<Self::Item> {
            if self.counter > self.max_count {
                return None;
            }

            self.counter += 1;

            let (meta, handle) = self.pool_iter.next().unwrap();

            let surface: &Surface<()> = handle.borrow();

            let t = get_test_frame_t(meta.timestamp, self.max_count);
            match self.fourcc.0 {
                VA_FOURCC_NV12 => upload_test_frame_nv12(&self.display, surface, t),
                VA_FOURCC_P010 => upload_test_frame_p010(&self.display, surface, t),
                _ => unreachable!(),
            }

            Some((meta, handle))
        }
    }
}
