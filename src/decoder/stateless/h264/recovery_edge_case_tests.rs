// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! Targeted unit tests for H.264 DPB active-ref filtering, interlaced `nonexisting` list
//! retention, POC type 0 B-slice lost inferred reference reporting, mid-frame renegotiation
//! ordering, and fatal `DecodeError::BackendError` propagation under `keeps_failed_pictures()`.

use std::cell::Cell;
use std::io::Cursor;
use std::rc::Rc;

use anyhow::anyhow;

use crate::codec::h264::dpb::Dpb;
use crate::codec::h264::dpb::DpbEntry;
use crate::codec::h264::parser::Nalu;
use crate::codec::h264::parser::NaluType;
use crate::codec::h264::parser::Pps;
use crate::codec::h264::parser::RefPicMarkingInner;
use crate::codec::h264::parser::Slice;
use crate::codec::h264::parser::SliceHeader;
use crate::codec::h264::parser::Sps;
use crate::codec::h264::picture::Field;
use crate::codec::h264::picture::PictureData;
use crate::codec::h264::picture::Reference;
use crate::codec::h264::synthesizer::Synthesizer;
use crate::decoder::stateless::h264::list_command_tests::name_references;
use crate::decoder::stateless::h264::list_command_tests::SliceReferences;
use crate::decoder::stateless::h264::MissingRef;
use crate::decoder::stateless::h264::StatelessH264DecoderBackend;
use crate::decoder::stateless::h264::H264;
use crate::decoder::stateless::host_backend::HostBackend;
use crate::decoder::stateless::host_backend::HostFrame;
use crate::decoder::stateless::host_backend::HostHandle;
use crate::decoder::stateless::host_backend::PendingPicture;
use crate::decoder::stateless::lost_reference_tests::h264_allow_gaps;
use crate::decoder::stateless::lost_reference_tests::h264_stream;
use crate::decoder::stateless::lost_reference_tests::AccessUnit;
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

#[test]
fn find_nearest_poc_live_pos_skips_non_reference_output_pictures() {
    let mut dpb = Dpb::<u32>::default();
    dpb.set_limits(4, 0);

    // Entry 0: active short-term ref at POC 0 (distance 6 from POC 6).
    let mut st = PictureData::default();
    st.pic_order_cnt = 0;
    st.set_reference(Reference::ShortTerm, false);
    dpb.store_picture(st.into_rc(), Some(10)).unwrap();

    // Entry 1: non-reference picture awaiting output at POC 6 (distance 0, must be skipped!).
    let mut non_ref = PictureData::default();
    non_ref.pic_order_cnt = 6;
    non_ref.set_reference(Reference::None, false);
    dpb.store_picture(non_ref.into_rc(), Some(20)).unwrap();

    // Entry 2: active long-term ref at POC 10 (distance 4 from POC 6 — nearest active ref).
    let mut lt = PictureData::default();
    lt.pic_order_cnt = 10;
    lt.set_reference(Reference::LongTerm, false);
    dpb.store_picture(lt.into_rc(), Some(30)).unwrap();

    // Entry 3: non-existing inferred short-term ref at POC 6 (no live handle, must be skipped).
    let mut gap = PictureData::new_non_existing(1, 0);
    gap.pic_order_cnt = 6;
    dpb.store_picture(gap.into_rc(), None).unwrap();

    let mut cur = PictureData::default();
    cur.field = Field::Frame;
    cur.pic_order_cnt = 6;

    assert_eq!(dpb.find_nearest_poc_live_pos(&cur), Some(2));

    // When only Reference::None entries exist, no active reference is available.
    let mut non_ref_only = Dpb::<u32>::default();
    non_ref_only.set_limits(2, 0);
    let mut p = PictureData::default();
    p.pic_order_cnt = 6;
    p.set_reference(Reference::None, false);
    non_ref_only.store_picture(p.into_rc(), Some(99)).unwrap();
    assert_eq!(non_ref_only.find_nearest_poc_live_pos(&cur), None);
}

#[test]
fn build_ref_pic_lists_with_nonexisting_retains_inferred_fields() {
    let mut dpb = Dpb::<u32>::default();
    dpb.set_limits(4, 0);
    dpb.set_interlaced(true);

    let mut gap = PictureData::new_non_existing(1, 0);
    gap.pic_order_cnt_type = 2;
    gap.top_field_order_cnt = 2;
    gap.bottom_field_order_cnt = 3;
    gap.pic_order_cnt = 2;
    let (first, second) = PictureData::split_frame(gap);
    dpb.store_picture(first, None).unwrap();
    dpb.store_picture(second, None).unwrap();

    let mut cur = PictureData::default();
    cur.field = Field::Top;
    cur.pic_order_cnt_type = 2;
    cur.pic_order_cnt = 4;
    dpb.update_pic_nums(2, 16, &cur);

    // Standard build_ref_pic_lists excludes non-existing entries.
    let normal = dpb.build_ref_pic_lists(&cur);
    assert!(normal.ref_pic_list_p0.is_empty());
    assert!(normal.ref_pic_list_b0.is_empty());
    assert!(normal.ref_pic_list_b1.is_empty());

    // build_ref_pic_lists_with_nonexisting retains both inferred short-term fields.
    let with_gap = dpb.build_ref_pic_lists_with_nonexisting(&cur);
    assert_eq!(with_gap.ref_pic_list_p0.len(), 2);
    assert_eq!(with_gap.ref_pic_list_b0.len(), 2);
    assert_eq!(with_gap.ref_pic_list_b1.len(), 2);

    // Mark the inferred field pair as LongTerm via mmco_op_3_allow_missing and verify B-field
    // list also retains non-existing long-term entries.
    let mut frame_cur = PictureData::default();
    frame_cur.field = Field::Frame;
    frame_cur.pic_num = 2;
    dpb.update_pic_nums(2, 16, &frame_cur);
    let marking = RefPicMarkingInner {
        memory_management_control_operation: 3,
        difference_of_pic_nums_minus1: 0,
        long_term_frame_idx: 0,
        ..Default::default()
    };
    dpb.mmco_op_3_allow_missing(&frame_cur, &marking).unwrap();
    dpb.update_pic_nums(2, 16, &cur);

    let with_lt_gap = dpb.build_ref_pic_lists_with_nonexisting(&cur);
    assert_eq!(with_lt_gap.ref_pic_list_p0.len(), 2);
    assert_eq!(with_lt_gap.ref_pic_list_b0.len(), 2);
}

fn is_reference(unit: &AccessUnit) -> bool {
    unit.parts.iter().any(|part| part[4] & 0x60 != 0 && matches!(part[4] & 0x1f, 1 | 5))
}

#[test]
fn poc_type_0_b_slice_reports_lost_inferred_short_term_reference() {
    let mut stream = h264_stream(include_bytes!("../../../codec/h264/test_data/test-25fps.h264"));
    stream.units.truncate(20);
    h264_allow_gaps(&mut stream, 4);

    // Drop the 4th reference picture (`lost`), which is followed by a non-ref B (`lost + 1`),
    // a reference P (`lost + 2`), and another non-ref B (`lost + 3`).
    let (lost, _) = stream.units.iter().enumerate().filter(|(_, u)| is_reference(u)).nth(4).unwrap();
    assert!(!is_reference(&stream.units[lost + 1]));
    assert!(is_reference(&stream.units[lost + 2]));
    assert!(!is_reference(&stream.units[lost + 3]));

    // Rewrite `lost + 2` (the P picture after the gap) to explicitly name `lost` (list0[0])
    // alongside a live reference (list0[1]) via RPLM so sign 2 marks the inferred DPB entry
    // `lost = true` while keeping live short-term references in the DPB.
    let lost_frame_num = Cell::new(None);
    name_references(&mut stream, |slice: &SliceReferences| {
        if slice.unit == lost + 2 {
            lost_frame_num.set(Some(slice.list0[0].pic.borrow().frame_num));
            Some(vec![slice.list0[0], slice.list0[1]])
        } else {
            None
        }
    });
    let lost_frame_num = lost_frame_num.get().expect("lost picture frame_num");

    let mut decoder = StatelessDecoder::<H264, HostBackend>::new(
        HostBackend::with_failed_pictures(),
        BlockingMode::Blocking,
    )
    .expect("decoder with keeps_failed_pictures");
    let mut outputs = Vec::new();
    let mut drain_events = |decoder: &mut StatelessDecoder<H264, HostBackend>| {
        while let Some(event) = decoder.next_event() {
            if let DecoderEvent::FrameReady(handle) = event {
                outputs.push(handle);
            }
        }
    };

    for (at, unit) in stream.units.iter().enumerate().take(lost + 5) {
        if at == lost {
            continue;
        }
        for part in &unit.parts {
            while let Err(e) = decoder.decode(at as u64, part, &mut || Some(HostFrame)) {
                assert!(matches!(e, DecodeError::CheckEvents), "unit {at}: {e}");
                drain_events(&mut decoder);
            }
            drain_events(&mut decoder);
        }
    }
    decoder.flush().expect("flush");
    drain_events(&mut decoder);

    // Confirm the stream is POC type 0.
    assert_eq!(decoder.codec.parser.get_sps(0).unwrap().pic_order_cnt_type, 0);

    // The B picture at `lost + 3` has live references in its POC-sorted B lists (non-existing
    // short-term entries are excluded for POC type 0), yet it MUST still report the lost
    // inferred short-term reference from the DPB.
    let b_handle = outputs
        .iter()
        .find(|h| h.timestamp == (lost + 3) as u64)
        .expect("B picture at lost + 3 came out");
    assert!(
        b_handle.picture.missing_refs.contains(&MissingRef::Inferred { frame_num: lost_frame_num }),
        "expected MissingRef::Inferred {{ frame_num: {lost_frame_num} }} on POC-type-0 B slice, got {:?}",
        b_handle.picture.missing_refs
    );
}

struct FailingDecodeSliceBackend {
    inner: HostBackend,
    fail_next_decode_slice: Cell<bool>,
    fail_picture_calls: Cell<usize>,
}

impl FailingDecodeSliceBackend {
    fn new() -> Self {
        Self {
            inner: HostBackend::with_failed_pictures(),
            fail_next_decode_slice: Cell::new(false),
            fail_picture_calls: Cell::new(0),
        }
    }
}

impl StatelessDecoderBackend for FailingDecodeSliceBackend {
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

impl StatelessDecoderBackendPicture<H264> for FailingDecodeSliceBackend {
    type Picture = PendingPicture;
}

impl StatelessH264DecoderBackend for FailingDecodeSliceBackend {
    fn new_sequence(&mut self, sps: &Rc<Sps>) -> StatelessBackendResult<()> {
        self.inner.new_sequence(sps)
    }

    fn new_picture(
        &mut self,
        timestamp: u64,
        alloc_cb: &mut dyn FnMut() -> Option<HostFrame>,
    ) -> NewPictureResult<PendingPicture> {
        self.inner.new_picture(timestamp, alloc_cb)
    }

    fn new_field_picture(
        &mut self,
        timestamp: u64,
        first_field: &HostHandle,
    ) -> NewPictureResult<PendingPicture> {
        self.inner.new_field_picture(timestamp, first_field)
    }

    fn start_picture(
        &mut self,
        picture: &mut PendingPicture,
        picture_data: &PictureData,
        sps: &Sps,
        pps: &Pps,
        dpb: &Dpb<HostHandle>,
        hdr: &SliceHeader,
    ) -> StatelessBackendResult<()> {
        self.inner.start_picture(picture, picture_data, sps, pps, dpb, hdr)
    }

    fn decode_slice(
        &mut self,
        picture: &mut PendingPicture,
        slice: &Slice,
        sps: &Sps,
        pps: &Pps,
        ref_pic_list0: &[&DpbEntry<HostHandle>],
        ref_pic_list1: &[&DpbEntry<HostHandle>],
    ) -> StatelessBackendResult<()> {
        if self.fail_next_decode_slice.replace(false) {
            return Err(StatelessBackendError::Other(anyhow!("simulated fatal GPU device lost")));
        }
        self.inner.decode_slice(picture, slice, sps, pps, ref_pic_list0, ref_pic_list1)
    }

    fn submit_picture(&mut self, picture: PendingPicture) -> StatelessBackendResult<HostHandle> {
        self.inner.submit_picture(picture)
    }

    fn fail_picture(&mut self, picture: &mut PendingPicture, why: &str) {
        self.fail_picture_calls.set(self.fail_picture_calls.get() + 1);
        self.inner.fail_picture(picture, why);
    }

    fn missing_reference(&mut self, picture: &mut PendingPicture, which: MissingRef) {
        self.inner.missing_reference(picture, which);
    }
}

#[test]
fn backend_error_in_decode_slice_propagates_with_keeps_failed_pictures() {
    let stream = h264_stream(include_bytes!("../../../codec/h264/test_data/64x64-I-P-B-P.h264"));
    let mut decoder = StatelessDecoder::<H264, FailingDecodeSliceBackend>::new(
        FailingDecodeSliceBackend::new(),
        BlockingMode::Blocking,
    )
    .expect("decoder");

    // Feed SPS and PPS of the first access unit, draining the FormatChanged event.
    let mut slice_part = None;
    for part in &stream.units[0].parts {
        let nalu = Nalu::next(&mut Cursor::new(&part[..])).expect("NALU");
        if matches!(nalu.header.type_, NaluType::Slice | NaluType::SliceIdr) {
            slice_part = Some(part);
            break;
        }
        while let Err(e) = decoder.decode(0, part, &mut || Some(HostFrame)) {
            assert!(matches!(e, DecodeError::CheckEvents), "unexpected error: {e}");
            while decoder.next_event().is_some() {}
        }
        while decoder.next_event().is_some() {}
    }

    let slice_part = slice_part.expect("IDR slice in unit 0");
    decoder.backend.fail_next_decode_slice.set(true);

    let err = decoder
        .decode(0, slice_part, &mut || Some(HostFrame))
        .expect_err("fatal BackendError must not be swallowed under keeps_failed_pictures");
    assert!(matches!(err, DecodeError::BackendError(_)), "expected BackendError, got {err:?}");
    assert_eq!(
        decoder.backend.fail_picture_calls.get(),
        0,
        "fatal BackendError must not invoke fail_picture"
    );
}

#[test]
fn mid_frame_renegotiation_error_does_not_poison_cur_pic_pps() {
    let stream = h264_stream(include_bytes!("../../../codec/h264/test_data/test-25fps.h264"));
    // Unit 0 has SPS, PPS, and two IDR slices.
    let idr_slices: Vec<&Vec<u8>> = stream.units[0]
        .parts
        .iter()
        .filter(|part| (part[4] & 0x1f) == 5)
        .collect();
    assert!(idr_slices.len() >= 2, "test-25fps.h264 has multiple slices per picture");

    let mut decoder = StatelessDecoder::<H264, HostBackend>::new(
        HostBackend::with_failed_pictures(),
        BlockingMode::Blocking,
    )
    .expect("decoder");

    // Decode SPS, PPS, and the first slice of the IDR picture.
    let mut first_slice_done = false;
    for part in &stream.units[0].parts {
        let is_slice = (part[4] & 0x1f) == 5;
        if is_slice && first_slice_done {
            break;
        }
        while let Err(e) = decoder.decode(0, part, &mut || Some(HostFrame)) {
            assert!(matches!(e, DecodeError::CheckEvents), "unexpected error: {e}");
            while decoder.next_event().is_some() {}
        }
        while decoder.next_event().is_some() {}
        if is_slice {
            first_slice_done = true;
        }
    }

    let orig_pps_id = decoder.codec.current_pic.as_ref().expect("in-progress pic").pps.pic_parameter_set_id;

    // Register a second SPS (id=1) with incompatible max_num_ref_frames and PPS (id=1) pointing
    // to it directly in the parser, then rewrite the second slice of the same picture to reference
    // PPS 1.
    let sps0_part = stream.units[0].parts.iter().find(|p| (p[4] & 0x1f) == 7).unwrap();
    let pps0_part = stream.units[0].parts.iter().find(|p| (p[4] & 0x1f) == 8).unwrap();

    let mut scratch_parser = crate::codec::h264::parser::Parser::default();
    let sps_rc = Rc::clone(
        scratch_parser.parse_sps(&Nalu::next(&mut Cursor::new(&sps0_part[..])).unwrap()).unwrap(),
    );
    scratch_parser.parse_pps(&Nalu::next(&mut Cursor::new(&pps0_part[..])).unwrap()).unwrap();
    let pps_rc = Rc::clone(scratch_parser.get_pps(0).unwrap());
    drop(scratch_parser);
    let mut pps1 = Rc::into_inner(pps_rc).unwrap();
    pps1.sps = Rc::new(Sps::default());
    let mut sps1 = Rc::into_inner(sps_rc).unwrap();

    sps1.seq_parameter_set_id = 1;
    sps1.max_num_ref_frames = if sps1.max_num_ref_frames == 1 { 2 } else { 1 };
    let mut sps1_bytes = Vec::new();
    Synthesizer::<Sps, _>::synthesize(3, &sps1, &mut sps1_bytes, true).unwrap();
    let sps1_nalu = Nalu::next(&mut Cursor::new(&sps1_bytes[..])).unwrap();
    decoder.codec.parser.parse_sps(&sps1_nalu).unwrap();

    pps1.pic_parameter_set_id = 1;
    pps1.seq_parameter_set_id = 1;
    pps1.sps = Rc::clone(decoder.codec.parser.get_sps(1).unwrap());
    let mut pps1_bytes = Vec::new();
    Synthesizer::<Pps, _>::synthesize(3, &pps1, &mut pps1_bytes, true).unwrap();
    let pps1_nalu = Nalu::next(&mut Cursor::new(&pps1_bytes[..])).unwrap();
    decoder.codec.parser.parse_pps(&pps1_nalu).unwrap();

    let second_nalu = Nalu::next(&mut Cursor::new(&idr_slices[1][..])).unwrap();
    let mut second_hdr = decoder.codec.parser.parse_slice_header(second_nalu).unwrap().header;
    second_hdr.pic_parameter_set_id = 1;
    let mut rewritten_second = Vec::new();
    Synthesizer::<SliceHeader, _>::synthesize(
        3,
        NaluType::SliceIdr,
        &second_hdr,
        &sps1,
        &pps1,
        &mut rewritten_second,
        true,
    )
    .unwrap();
    rewritten_second.push(0x80);

    // Decoding the continuation slice triggers inter-frame renegotiation error, which under
    // keeps_failed_pictures() marks the picture failed while keeping `current_pic.pps` intact.
    decoder
        .decode(0, &rewritten_second, &mut || Some(HostFrame))
        .expect("keeps_failed_pictures turns stream error into failed picture");
    assert_eq!(
        decoder.codec.current_pic.as_ref().expect("in-progress pic").pps.pic_parameter_set_id,
        orig_pps_id,
        "failed mid-frame renegotiation must not overwrite cur_pic.pps"
    );
}
