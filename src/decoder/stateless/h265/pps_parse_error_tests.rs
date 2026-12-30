// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! HEVC PPS parse-error handling: only a PPS that arrives before its referenced SPS is deferred;
//! any other PPS parse failure, and any parse failure once its SPS has arrived, returns
//! [`DecodeError::ParseFrameError`] instead of being silently swallowed.

use std::cell::Cell;
use std::io::Cursor;
use std::rc::Rc;

use anyhow::anyhow;

use crate::codec::h265::dpb::Dpb;
use crate::codec::h265::parser::Nalu;
use crate::codec::h265::parser::NaluType;
use crate::codec::h265::parser::Parser;
use crate::codec::h265::parser::Pps;
use crate::codec::h265::parser::Slice;
use crate::codec::h265::parser::SliceHeader;
use crate::codec::h265::parser::SliceType;
use crate::codec::h265::parser::Sps;
use crate::codec::h265::picture::PictureData;
use crate::codec::h265::synthesizer::Synthesizer;
use crate::decoder::stateless::h265::forget_stream_tests::picture;
use crate::decoder::stateless::h265::forget_stream_tests::VIDEO;
use crate::decoder::stateless::h265::RefPicListEntry;
use crate::decoder::stateless::h265::RefPicSet;
use crate::decoder::stateless::h265::StatelessH265DecoderBackend;
use crate::decoder::stateless::h265::H265;
use crate::decoder::stateless::host_backend::HostBackend;
use crate::decoder::stateless::host_backend::HostFrame;
use crate::decoder::stateless::host_backend::HostHandle;
use crate::decoder::stateless::host_backend::PendingPicture;
use crate::decoder::stateless::DecodeError;
use crate::decoder::stateless::NewPictureResult;
use crate::decoder::stateless::StatelessBackendError;
use crate::decoder::stateless::StatelessBackendResult;
use crate::decoder::stateless::StatelessDecoder;
use crate::decoder::stateless::StatelessDecoderBackend;
use crate::decoder::stateless::StatelessDecoderBackendPicture;
use crate::decoder::stateless::StatelessVideoDecoder;
use crate::decoder::BlockingMode;
use crate::decoder::DecoderEvent;
use crate::decoder::StreamInfo;

type Decoder = StatelessDecoder<H265, HostBackend>;

fn base_units() -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let mut parser = Parser::default();
    let mut vps = Vec::new();
    for unit in picture(VIDEO, 0, &[]) {
        let nalu = Nalu::next(&mut Cursor::new(&unit[..])).expect("NAL unit");
        match nalu.header.type_ {
            NaluType::VpsNut => vps = unit,
            NaluType::SpsNut => drop(parser.parse_sps(&nalu).expect("SPS")),
            NaluType::PpsNut => drop(parser.parse_pps(&nalu).expect("PPS")),
            _ => (),
        }
    }
    let pps = Pps::clone(parser.get_pps(0).expect("PPS 0"));
    let mut sps_unit = Vec::new();
    let mut pps_unit = Vec::new();
    let mut idr_unit = Vec::new();
    Synthesizer::<'_, Sps, _>::synthesize(&pps.sps, &mut sps_unit, true).expect("SPS");
    Synthesizer::<'_, Pps, _>::synthesize(&pps, &mut pps_unit, true).expect("PPS");
    Synthesizer::<'_, SliceHeader, _>::synthesize(
        NaluType::IdrNLp,
        &SliceHeader {
            first_slice_segment_in_pic_flag: true,
            type_: SliceType::I,
            pic_order_cnt_lsb: 0,
            ..Default::default()
        },
        &pps.sps,
        &pps,
        &mut idr_unit,
        true,
    )
    .expect("IDR");
    assert!(!vps.is_empty());
    (sps_unit, pps_unit, idr_unit)
}

/// Build a PPS NAL unit with valid `pic_parameter_set_id = 0` and `seq_parameter_set_id = 0`,
/// followed by a spoiled payload that fails `parse_pps` once SPS 0 is present (truncated right
/// after the two ue(v) IDs: `0b1100_0000` encodes ue(0)=`1`, ue(0)=`1`, leaving only 6 bits).
fn spoiled_pps_for_sps_0() -> Vec<u8> {
    vec![0, 0, 0, 1, (NaluType::PpsNut as u8) << 1, 1, 0b1100_0000]
}

fn feed_one(decoder: &mut Decoder, unit: &[u8]) -> Result<Vec<u64>, DecodeError> {
    let mut out = Vec::new();
    let mut consumed = 0;
    while consumed < unit.len() {
        let res = decoder.decode(1, &unit[consumed..], &mut || Some(HostFrame));
        while let Some(ev) = decoder.next_event() {
            if let DecoderEvent::FrameReady(h) = ev {
                out.push(h.timestamp);
            }
        }
        match res {
            Ok(n) => consumed += n,
            Err(DecodeError::CheckEvents) => (),
            Err(e) => return Err(e),
        }
    }
    Ok(out)
}

/// A spoiled HEVC PPS arriving after its SPS returns `DecodeError::ParseFrameError` for both
/// standard and `keeps_failed_pictures()` backends.
#[test]
fn spoiled_pps_after_sps_returns_parse_frame_error() {
    let (sps, _, _) = base_units();
    let bad_pps = spoiled_pps_for_sps_0();

    for keeps_failed in [false, true] {
        let backend =
            if keeps_failed { HostBackend::with_failed_pictures() } else { HostBackend::default() };
        let mut decoder =
            Decoder::new(backend, BlockingMode::Blocking).expect("host H.265 decoder");
        feed_one(&mut decoder, &sps).expect("SPS");
        let err = feed_one(&mut decoder, &bad_pps).expect_err("spoiled PPS after SPS must fail");
        assert!(
            matches!(err, DecodeError::ParseFrameError(_)),
            "keeps_failed={keeps_failed}: {err:?}"
        );
    }
}

/// A valid early PPS arriving before its SPS is deferred and becomes active once the SPS arrives.
#[test]
fn valid_early_pps_before_sps_is_deferred_and_active_after_sps() {
    let (sps, pps, idr) = base_units();
    let mut decoder =
        Decoder::new(HostBackend::default(), BlockingMode::Blocking).expect("host H.265 decoder");

    // PPS arrives before SPS -> deferred cleanly.
    feed_one(&mut decoder, &pps).expect("early PPS before SPS is deferred");
    // SPS arrives -> negotiates and activates the deferred PPS.
    feed_one(&mut decoder, &sps).expect("SPS activates deferred PPS");
    // IDR slice referencing PPS 0 decodes and outputs cleanly.
    let mut out = feed_one(&mut decoder, &idr).expect("IDR using activated deferred PPS");
    decoder.flush().expect("flush");
    while let Some(ev) = decoder.next_event() {
        if let DecoderEvent::FrameReady(h) = ev {
            out.push(h.timestamp);
        }
    }
    assert_eq!(out, vec![1]);
}

/// A spoiled PPS arriving before its SPS is deferred (since its SPS is missing), and returns
/// `DecodeError::ParseFrameError` once its SPS arrives — and is NOT re-deferred.
#[test]
fn spoiled_early_pps_errors_once_sps_arrives() {
    let (sps, _, _) = base_units();
    let bad_pps = spoiled_pps_for_sps_0();
    let mut decoder =
        Decoder::new(HostBackend::default(), BlockingMode::Blocking).expect("host H.265 decoder");

    // Before its SPS, only the IDs are inspected; SPS 0 is missing so it is deferred.
    feed_one(&mut decoder, &bad_pps).expect("early PPS before its SPS is deferred");

    // Once SPS 0 arrives, retrying the deferred PPS fails with ParseFrameError.
    let err = feed_one(&mut decoder, &sps)
        .expect_err("spoiled deferred PPS must fail once its SPS arrives");
    assert!(matches!(err, DecodeError::ParseFrameError(_)), "{err:?}");

    // It was NOT re-queued: feeding SPS 0 again succeeds cleanly.
    feed_one(&mut decoder, &sps).expect("spoiled PPS was dropped, not re-deferred");
}

/// A PPS NAL unit so truncated that even `pic_parameter_set_id` / `seq_parameter_set_id` cannot
/// be read returns `ParseFrameError` immediately even before any SPS has arrived.
#[test]
fn early_pps_with_unreadable_ids_returns_parse_frame_error_immediately() {
    let truncated_pps = vec![0, 0, 0, 1, (NaluType::PpsNut as u8) << 1, 1];
    let mut decoder =
        Decoder::new(HostBackend::default(), BlockingMode::Blocking).expect("host H.265 decoder");
    let err = feed_one(&mut decoder, &truncated_pps)
        .expect_err("PPS without readable IDs must fail immediately");
    assert!(matches!(err, DecodeError::ParseFrameError(_)), "{err:?}");
}

/// A short untrusted NAL unit whose trailing zero byte is stripped by `Nalu::next` (leaving
/// `data.len() < header.len()`, e.g. `[0, 0, 0, 1, 0x44, 0x00]`) must return an error instead of
/// panicking in `Parser::pps_ids` or any `parse_*` entrypoint.
#[test]
fn short_nalus_with_trailing_zero_do_not_panic() {
    let short_pps = vec![0, 0, 0, 1, 0x44, 0x00];
    let mut decoder =
        Decoder::new(HostBackend::default(), BlockingMode::Blocking).expect("host H.265 decoder");
    let err = feed_one(&mut decoder, &short_pps)
        .expect_err("short PPS with trailing zero must fail without panicking");
    assert!(matches!(err, DecodeError::ParseFrameError(_)), "{err:?}");

    let mut parser = Parser::default();
    let short_vps = [0u8, 0, 0, 1, (NaluType::VpsNut as u8) << 1, 0x00];
    let short_sps = [0u8, 0, 0, 1, (NaluType::SpsNut as u8) << 1, 0x00];
    let short_idr = [0u8, 0, 0, 1, (NaluType::IdrNLp as u8) << 1, 0x00];

    let pps_nalu = Nalu::next(&mut Cursor::new(&short_pps[..])).expect("PPS NALU");
    assert!(Parser::pps_ids(&pps_nalu).is_err());
    assert!(parser.parse_pps(&pps_nalu).is_err());

    let vps_nalu = Nalu::next(&mut Cursor::new(&short_vps[..])).expect("VPS NALU");
    assert!(parser.parse_vps(&vps_nalu).is_err());

    let sps_nalu = Nalu::next(&mut Cursor::new(&short_sps[..])).expect("SPS NALU");
    assert!(parser.parse_sps(&sps_nalu).is_err());

    let idr_nalu = Nalu::next(&mut Cursor::new(&short_idr[..])).expect("IDR NALU");
    assert!(parser.parse_slice_header(idr_nalu).is_err());
}

fn parsed_base_pps() -> Pps {
    let mut parser = Parser::default();
    for unit in picture(VIDEO, 0, &[]) {
        let nalu = Nalu::next(&mut Cursor::new(&unit[..])).expect("NAL unit");
        match nalu.header.type_ {
            NaluType::SpsNut => drop(parser.parse_sps(&nalu).expect("SPS")),
            NaluType::PpsNut => drop(parser.parse_pps(&nalu).expect("PPS")),
            _ => (),
        }
    }
    Pps::clone(parser.get_pps(0).expect("PPS 0"))
}

fn synth_sps(sps: &Sps) -> Vec<u8> {
    let mut buf = Vec::new();
    Synthesizer::<'_, Sps, _>::synthesize(sps, &mut buf, true).expect("SPS");
    buf
}

fn synth_pps(pps: &Pps) -> Vec<u8> {
    let mut buf = Vec::new();
    Synthesizer::<'_, Pps, _>::synthesize(pps, &mut buf, true).expect("PPS");
    buf
}

fn synth_idr(pps: &Pps) -> Vec<u8> {
    let mut buf = Vec::new();
    Synthesizer::<'_, SliceHeader, _>::synthesize(
        NaluType::IdrNLp,
        &SliceHeader {
            first_slice_segment_in_pic_flag: true,
            pic_parameter_set_id: pps.pic_parameter_set_id,
            type_: SliceType::I,
            pic_order_cnt_lsb: 0,
            ..Default::default()
        },
        &pps.sps,
        pps,
        &mut buf,
        true,
    )
    .expect("IDR");
    buf
}

/// An older deferred PPS 3 referencing absent SPS 1 is evicted when a newer PPS 3 referencing
/// already-present SPS 0 arrives, so when SPS 1 later arrives it must NOT overwrite active PPS 3.
#[test]
fn newer_pps_evicts_older_deferred_pps_for_same_id() {
    let base = parsed_base_pps();
    let sps0 = Sps::clone(&base.sps);

    let mut sps1 = Sps::clone(&sps0);
    sps1.seq_parameter_set_id = 1;
    sps1.pic_width_in_luma_samples = 64;
    sps1.pic_height_in_luma_samples = 64;
    sps1.conformance_window_flag = false;
    let sps1_rc = Rc::new(sps1.clone());

    let mut pps3_for_sps1 = base.clone();
    pps3_for_sps1.pic_parameter_set_id = 3;
    pps3_for_sps1.seq_parameter_set_id = 1;
    pps3_for_sps1.sps = Rc::clone(&sps1_rc);

    let mut pps3_for_sps0 = base.clone();
    pps3_for_sps0.pic_parameter_set_id = 3;
    pps3_for_sps0.seq_parameter_set_id = 0;

    let sps0_unit = synth_sps(&sps0);
    let sps1_unit = synth_sps(&sps1);
    let pps3_sps1_unit = synth_pps(&pps3_for_sps1);
    let pps3_sps0_unit = synth_pps(&pps3_for_sps0);
    let idr_pps3 = synth_idr(&pps3_for_sps0);

    let mut decoder =
        Decoder::new(HostBackend::default(), BlockingMode::Blocking).expect("host H.265 decoder");

    // 1. Activate SPS 0 (320x240).
    feed_one(&mut decoder, &sps0_unit).expect("SPS 0");
    assert_eq!(decoder.backend.negotiated().len(), 1);
    let initial_res = decoder.backend.negotiated()[0];

    // 2. Defer PPS 3 referencing absent SPS 1 (64x64).
    feed_one(&mut decoder, &pps3_sps1_unit).expect("deferred PPS 3 for SPS 1");

    // 3. Newer PPS 3 referencing present SPS 0 supersedes and evicts the deferred PPS 3.
    feed_one(&mut decoder, &pps3_sps0_unit).expect("newer PPS 3 for SPS 0");

    // 4. SPS 1 arrives later: must NOT revive the evicted deferred PPS 3.
    feed_one(&mut decoder, &sps1_unit).expect("SPS 1");

    // 5. Decoding an IDR referencing PPS 3 uses SPS 0 (initial_res) with no renegotiation.
    let mut out = feed_one(&mut decoder, &idr_pps3).expect("IDR using PPS 3 -> SPS 0");
    decoder.flush().expect("flush");
    while let Some(ev) = decoder.next_event() {
        if let DecoderEvent::FrameReady(h) = ev {
            out.push(h.timestamp);
        }
    }
    assert_eq!(out, vec![1]);
    assert_eq!(
        decoder.backend.negotiated(),
        &[initial_res],
        "PPS 3 must still reference SPS 0, not the superseded deferred PPS 3 for SPS 1"
    );
}

/// Replacing an already-existing valid PPS ID when all 64 PPS IDs (0..=63) are populated, or
/// replacing an existing SPS ID when all 16 SPS IDs (0..=15) are populated, must succeed.
#[test]
fn replacing_existing_pps_or_sps_when_table_is_full_succeeds() {
    let base = parsed_base_pps();
    let mut parser = Parser::default();

    // Populate all 16 valid SPS IDs (0..=15).
    for sps_id in 0..16u8 {
        let mut sps = Sps::clone(&base.sps);
        sps.seq_parameter_set_id = sps_id;
        let unit = synth_sps(&sps);
        let nalu = Nalu::next(&mut Cursor::new(&unit[..])).expect("SPS NALU");
        parser.parse_sps(&nalu).unwrap_or_else(|e| panic!("SPS {sps_id}: {e}"));
    }

    // Replacing an existing SPS ID when all 16 slots are full must succeed.
    let mut updated_sps = Sps::clone(&base.sps);
    updated_sps.seq_parameter_set_id = 0;
    updated_sps.pic_width_in_luma_samples = 128;
    let updated_sps_unit = synth_sps(&updated_sps);
    let updated_sps_nalu = Nalu::next(&mut Cursor::new(&updated_sps_unit[..])).expect("SPS NALU");
    let parsed_sps = parser
        .parse_sps(&updated_sps_nalu)
        .expect("replacing existing SPS when all 16 IDs are populated must succeed");
    assert_eq!(parsed_sps.pic_width_in_luma_samples, 128);

    // Populate all 64 valid PPS IDs (0..=63).
    for pps_id in 0..64u8 {
        let mut pps = base.clone();
        pps.pic_parameter_set_id = pps_id;
        pps.seq_parameter_set_id = 0;
        let unit = synth_pps(&pps);
        let nalu = Nalu::next(&mut Cursor::new(&unit[..])).expect("PPS NALU");
        parser.parse_pps(&nalu).unwrap_or_else(|e| panic!("PPS {pps_id}: {e}"));
    }

    // Replacing an existing PPS ID when all 64 slots are full must succeed.
    let mut updated_pps = base.clone();
    updated_pps.pic_parameter_set_id = 63;
    updated_pps.seq_parameter_set_id = 0;
    updated_pps.init_qp_minus26 = 5;
    let updated_pps_unit = synth_pps(&updated_pps);
    let updated_pps_nalu = Nalu::next(&mut Cursor::new(&updated_pps_unit[..])).expect("PPS NALU");
    let parsed_pps = parser
        .parse_pps(&updated_pps_nalu)
        .expect("replacing existing PPS when all 64 IDs are populated must succeed");
    assert_eq!(parsed_pps.init_qp_minus26, 5);
}

/// `flush()` clears deferred pending PPS NAL units so they cannot fail or activate when an SPS
/// arrives in a later sequence.
#[test]
fn flush_clears_pending_pps_entries() {
    let base = parsed_base_pps();
    let sps0 = Sps::clone(&base.sps);

    let mut sps1 = Sps::clone(&sps0);
    sps1.seq_parameter_set_id = 1;
    let sps1_rc = Rc::new(sps1.clone());

    let mut pps5 = base.clone();
    pps5.pic_parameter_set_id = 5;
    pps5.seq_parameter_set_id = 1;
    pps5.sps = Rc::clone(&sps1_rc);

    let sps0_unit = synth_sps(&sps0);
    let sps1_unit = synth_sps(&sps1);
    let pps5_unit = synth_pps(&pps5);
    let idr_pps5 = synth_idr(&pps5);

    let mut decoder =
        Decoder::new(HostBackend::default(), BlockingMode::Blocking).expect("host H.265 decoder");

    // Queue a deferred valid PPS 5 (for absent SPS 1) and a deferred spoiled PPS 0 (for absent SPS 0).
    let spoiled_pps0 = spoiled_pps_for_sps_0();
    feed_one(&mut decoder, &pps5_unit).expect("defer PPS 5 for SPS 1");
    feed_one(&mut decoder, &spoiled_pps0).expect("defer spoiled PPS 0 for SPS 0");

    // Flush must clear all pending PPS entries.
    decoder.flush().expect("flush");

    // SPS 0 arriving after flush must NOT trigger the cleared spoiled PPS 0.
    feed_one(&mut decoder, &sps0_unit).expect("SPS 0 after flush succeeds");
    // SPS 1 arriving after flush must NOT activate the cleared PPS 5.
    feed_one(&mut decoder, &sps1_unit).expect("SPS 1 after flush succeeds");

    let err = feed_one(&mut decoder, &idr_pps5)
        .expect_err("PPS 5 was cleared by flush and must not be active");
    assert!(matches!(err, DecodeError::ParseFrameError(_)), "{err:?}");
}

/// Deferred PPS storage enforces a retained byte budget so untrusted bitstreams cannot allocate
/// unbounded memory.
#[test]
fn deferred_pps_exceeding_byte_budget_is_rejected() {
    let mut huge_pps = spoiled_pps_for_sps_0();
    huge_pps.resize(65 * 1024, 0x55);

    let mut decoder =
        Decoder::new(HostBackend::default(), BlockingMode::Blocking).expect("host H.265 decoder");
    let err = feed_one(&mut decoder, &huge_pps)
        .expect_err("oversized deferred PPS must be rejected by byte budget");
    assert!(matches!(err, DecodeError::ParseFrameError(_)), "{err:?}");
}

struct FailingSliceBackend {
    inner: HostBackend,
    fail_picture_calls: Cell<usize>,
}

impl FailingSliceBackend {
    fn new() -> Self {
        Self { inner: HostBackend::with_failed_pictures(), fail_picture_calls: Cell::new(0) }
    }
}

impl StatelessDecoderBackend for FailingSliceBackend {
    type Handle = HostHandle;

    fn stream_info(&self) -> Option<&StreamInfo> {
        self.inner.stream_info()
    }

    fn reset_backend(&mut self) -> anyhow::Result<()> {
        self.inner.reset_backend()
    }

    fn duplicate_handle(&self, handle: &HostHandle, timestamp: u64) -> HostHandle {
        self.inner.duplicate_handle(handle, timestamp)
    }

    fn keeps_failed_pictures(&self) -> bool {
        true
    }
}

impl StatelessDecoderBackendPicture<H265> for FailingSliceBackend {
    type Picture = PendingPicture;
}

impl StatelessH265DecoderBackend for FailingSliceBackend {
    fn new_sequence(&mut self, sps: &Sps) -> StatelessBackendResult<()> {
        self.inner.new_sequence(sps)
    }

    fn new_picture(
        &mut self,
        timestamp: u64,
        alloc_cb: &mut dyn FnMut() -> Option<HostFrame>,
    ) -> NewPictureResult<PendingPicture> {
        self.inner.new_picture(timestamp, alloc_cb)
    }

    fn begin_picture(
        &mut self,
        picture: &mut PendingPicture,
        picture_data: &PictureData,
        sps: &Sps,
        pps: &Pps,
        dpb: &Dpb<HostHandle>,
        rps: &RefPicSet<HostHandle>,
        slice: &Slice,
    ) -> StatelessBackendResult<()> {
        self.inner.begin_picture(picture, picture_data, sps, pps, dpb, rps, slice)
    }

    fn decode_slice(
        &mut self,
        _picture: &mut PendingPicture,
        _slice: &Slice,
        _sps: &Sps,
        _pps: &Pps,
        _ref_pic_list0: &[Option<RefPicListEntry<HostHandle>>; 16],
        _ref_pic_list1: &[Option<RefPicListEntry<HostHandle>>; 16],
    ) -> StatelessBackendResult<()> {
        Err(StatelessBackendError::Other(anyhow!("simulated fatal decode_slice backend error")))
    }

    fn submit_picture(&mut self, picture: PendingPicture) -> StatelessBackendResult<HostHandle> {
        self.inner.submit_picture(picture)
    }

    fn fail_picture(&mut self, picture: &mut PendingPicture, why: &str) {
        self.fail_picture_calls.set(self.fail_picture_calls.get() + 1);
        self.inner.fail_picture(picture, why);
    }
}

/// A fatal `DecodeError::BackendError` returned from `decode_slice` must propagate as
/// `DecodeError::BackendError` even when `keeps_failed_pictures() == true`, rather than being
/// downgraded to `fail_picture` + `Ok(())` or flattened to `DecodeError::DecoderError`.
#[test]
fn backend_error_in_decode_slice_propagates_under_keeps_failed_pictures() {
    let (sps, pps, idr) = base_units();
    let mut decoder =
        StatelessDecoder::<H265, FailingSliceBackend>::new(
            FailingSliceBackend::new(),
            BlockingMode::Blocking,
        )
        .expect("failing-slice H.265 decoder");

    for unit in [&sps, &pps] {
        let mut consumed = 0;
        while consumed < unit.len() {
            let res = decoder.decode(1, &unit[consumed..], &mut || Some(HostFrame));
            while decoder.next_event().is_some() {}
            match res {
                Ok(n) => consumed += n,
                Err(DecodeError::CheckEvents) => (),
                Err(e) => panic!("unexpected error while feeding parameter set: {e:?}"),
            }
        }
    }

    let err = decoder
        .decode(1, &idr, &mut || Some(HostFrame))
        .expect_err("fatal decode_slice BackendError must propagate");
    assert!(matches!(err, DecodeError::BackendError(_)), "expected BackendError, got {err:?}");
    assert_eq!(
        decoder.backend.fail_picture_calls.get(),
        0,
        "fatal BackendError must not take the fail_picture recovery branch"
    );
}

/// A failed mid-frame continuation slice (requesting format renegotiation via a different SPS)
/// must NOT poison `cur_sps_id` or `max_pic_order_cnt_lsb` when `keeps_failed_pictures() == true`.
#[test]
fn failed_mid_frame_slice_does_not_poison_current_set_ids() {
    let base = parsed_base_pps();
    let sps0 = Sps::clone(&base.sps);
    let expected_max_poc_lsb = 1 << (sps0.log2_max_pic_order_cnt_lsb_minus4 + 4);

    let mut sps1 = Sps::clone(&sps0);
    sps1.seq_parameter_set_id = 1;
    sps1.pic_width_in_luma_samples = 64;
    sps1.pic_height_in_luma_samples = 64;
    sps1.conformance_window_flag = false;
    sps1.log2_max_pic_order_cnt_lsb_minus4 = 8;

    let mut pps1 = base.clone();
    pps1.pic_parameter_set_id = 1;
    pps1.seq_parameter_set_id = 1;
    pps1.sps = Rc::new(sps1.clone());

    let sps0_unit = synth_sps(&sps0);
    let pps0_unit = synth_pps(&base);
    let sps1_unit = synth_sps(&sps1);
    let pps1_unit = synth_pps(&pps1);

    let slice0_hdr = SliceHeader {
        first_slice_segment_in_pic_flag: true,
        pic_parameter_set_id: 0,
        type_: SliceType::I,
        pic_order_cnt_lsb: 0,
        ..Default::default()
    };
    let mut slice0 = Vec::new();
    Synthesizer::<'_, SliceHeader, _>::synthesize(
        NaluType::IdrNLp,
        &slice0_hdr,
        &sps0,
        &base,
        &mut slice0,
        true,
    )
    .expect("slice 0");

    let slice1_hdr = SliceHeader {
        first_slice_segment_in_pic_flag: false,
        segment_address: 1,
        pic_parameter_set_id: 1,
        type_: SliceType::I,
        pic_order_cnt_lsb: 0,
        ..Default::default()
    };
    let mut slice1 = Vec::new();
    Synthesizer::<'_, SliceHeader, _>::synthesize(
        NaluType::IdrNLp,
        &slice1_hdr,
        &sps1,
        &pps1,
        &mut slice1,
        true,
    )
    .expect("slice 1");

    let mut decoder = Decoder::new(HostBackend::with_failed_pictures(), BlockingMode::Blocking)
        .expect("host H.265 decoder");
    feed_one(&mut decoder, &sps0_unit).expect("SPS 0");
    feed_one(&mut decoder, &pps0_unit).expect("PPS 0");
    feed_one(&mut decoder, &sps1_unit).expect("SPS 1");
    feed_one(&mut decoder, &pps1_unit).expect("PPS 1");

    feed_one(&mut decoder, &slice0).expect("slice 0");
    // Continuation slice referencing PPS 1 (SPS 1) fails mid-frame format negotiation and marks
    // the picture failed under keeps_failed_pictures().
    feed_one(&mut decoder, &slice1).expect("failed mid-frame slice recovered under keeps_failed");

    assert_eq!(decoder.codec.cur_sps_id, 0, "cur_sps_id must not be poisoned by failed slice");
    assert_eq!(
        decoder.codec.max_pic_order_cnt_lsb, expected_max_poc_lsb,
        "max_pic_order_cnt_lsb must not be poisoned by failed slice"
    );

    decoder.flush().expect("flush");
    let mut failed_handles = Vec::new();
    while let Some(ev) = decoder.next_event() {
        if let DecoderEvent::FrameReady(h) = ev {
            failed_handles.push(h);
        }
    }
    assert_eq!(failed_handles.len(), 1);
    assert!(failed_handles[0].picture.failed);
}
