// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! An MVC stream (H.264 Annex H, a 3D Blu-ray's video) decodes as its base
//! view: the decoder skips its other views' NAL units, the slice extensions
//! (type 20), the prefix NAL units (14) before the base view's slices, the
//! subset SPSs (15) and the PPSs that name one, as FFmpeg's H.264 decoder does.
//! It failed on the first slice extension, which the NAL unit header parse
//! refused.
//!
//! The decoder runs on the host-only backend (`host_backend`), which decodes
//! nothing and numbers the pictures it is asked for, over a stream and its MVC
//! twin: `64x64-I-P-B-P.h264` (an IDR, P and B pictures, a reorder) with a
//! second view's NAL units added as an MVC encoder writes them.

use std::io::Cursor;
use std::rc::Rc;

use crate::codec::h264::dpb::Dpb;
use crate::codec::h264::dpb::DpbEntry;
use crate::codec::h264::parser::Nalu;
use crate::codec::h264::parser::NaluType;
use crate::codec::h264::parser::Pps;
use crate::codec::h264::parser::Slice;
use crate::codec::h264::parser::SliceHeader;
use crate::codec::h264::parser::Sps;
use crate::codec::h264::picture::Field;
use crate::codec::h264::picture::IsIdr;
use crate::codec::h264::picture::PictureData;
use crate::decoder::stateless::h264::MissingRef;
use crate::decoder::stateless::h264::StatelessH264DecoderBackend;
use crate::decoder::stateless::h264::H264;
use crate::decoder::stateless::host_backend::decode_units;
use crate::decoder::stateless::host_backend::HostBackend;
use crate::decoder::stateless::host_backend::HostFrame;
use crate::decoder::stateless::host_backend::HostHandle;
use crate::decoder::stateless::host_backend::PendingPicture;
use crate::decoder::stateless::host_backend::Place;
use crate::decoder::stateless::NewPictureResult;
use crate::decoder::stateless::StatelessBackendResult;
use crate::decoder::stateless::StatelessDecoderBackendPicture;

impl StatelessDecoderBackendPicture<H264> for HostBackend {
    type Picture = PendingPicture;
}

impl StatelessH264DecoderBackend for HostBackend {
    fn new_sequence(&mut self, sps: &Rc<Sps>) -> StatelessBackendResult<()> {
        let width = (u32::from(sps.pic_width_in_mbs_minus1) + 1) * 16;
        let height = (u32::from(sps.pic_height_in_map_units_minus1) + 1) * 16;
        self.negotiate(width, height, sps.max_dpb_frames() + 1);
        Ok(())
    }

    fn new_picture(
        &mut self,
        timestamp: u64,
        alloc_cb: &mut dyn FnMut() -> Option<HostFrame>,
    ) -> NewPictureResult<PendingPicture> {
        self.pending_picture(timestamp, alloc_cb)
    }

    fn new_field_picture(
        &mut self,
        timestamp: u64,
        first_field: &HostHandle,
    ) -> NewPictureResult<PendingPicture> {
        Ok(self.second_field(timestamp, first_field))
    }

    fn start_picture(
        &mut self,
        picture: &mut PendingPicture,
        picture_data: &PictureData,
        _sps: &Sps,
        _pps: &Pps,
        _dpb: &Dpb<HostHandle>,
        _hdr: &SliceHeader,
    ) -> StatelessBackendResult<()> {
        // 8.2.1: the order counts start over at an IDR picture, and at one with operation 5, which
        // is at 0 from then on.
        let resets = picture_data
            .ref_pic_marking
            .inner
            .iter()
            .any(|marking| marking.memory_management_control_operation == 5);
        let idr =
            matches!(picture_data.is_idr, IsIdr::Yes { .. }) && !picture_data.is_second_field();
        let place = Place {
            begins_sequence: idr || resets,
            order_count: if resets { 0 } else { picture_data.pic_order_cnt },
            shown: true,
            discards_prior: idr && picture_data.ref_pic_marking.no_output_of_prior_pics_flag,
        };
        self.place(picture, place);
        Ok(())
    }

    fn decode_slice(
        &mut self,
        picture: &mut PendingPicture,
        _slice: &Slice,
        _sps: &Sps,
        _pps: &Pps,
        ref_pic_list0: &[&DpbEntry<HostHandle>],
        ref_pic_list1: &[&DpbEntry<HostHandle>],
    ) -> StatelessBackendResult<()> {
        let named = ref_pic_list0.iter().chain(ref_pic_list1).filter_map(|entry| {
            let time = entry.reference.as_ref()?.picture.decoded_at as usize;
            Some((time, entry.pic.borrow().field))
        });
        self.slices.borrow_mut().push((picture.timestamp(), named.collect()));
        picture.name_references(
            ref_pic_list0.iter().chain(ref_pic_list1).map(|entry| entry.reference.as_ref()),
        );
        Ok(())
    }

    fn field_stays_alone(&mut self, first_field: &HostHandle, field: Field) {
        first_field.picture.only_field.set(Some(field));
    }

    fn submit_picture(&mut self, picture: PendingPicture) -> StatelessBackendResult<HostHandle> {
        self.submit(picture)
    }

    fn fail_picture(&mut self, picture: &mut PendingPicture, why: &str) {
        picture.mark_failed(why);
    }

    fn missing_reference(&mut self, picture: &mut PendingPicture, which: MissingRef) {
        self.missing.borrow_mut().push((picture.timestamp(), which));
        picture.add_missing_ref(which);
    }
}

/// A NAL unit behind a four-byte start code.
fn unit(nal: &[u8]) -> Vec<u8> {
    [&[0, 0, 0, 1][..], nal].concat()
}

/// The three bytes of `nal_unit_header_mvc_extension()` (H.7.3.1.1), behind its
/// `svc_extension_flag` 0: `non_idr_flag`, `priority_id` 1, `view_id`,
/// `temporal_id` 0, `anchor_pic_flag` (an IDR's view is an anchor),
/// `inter_view_flag` 1 and `reserved_one_bit`.
fn mvc_extension(idr: bool, view_id: u32) -> [u8; 3] {
    let bits: u32 =
        (u32::from(!idr) << 22) | (1 << 16) | (view_id << 6) | (u32::from(idr) << 2) | (1 << 1) | 1;
    let [_, b0, b1, b2] = bits.to_be_bytes();
    [b0, b1, b2]
}

/// The units of `stream` as an MVC encoder writes them with a second view: a
/// subset SPS (`seq_parameter_set_id` 1) after the SPS, that view's PPS
/// (`pic_parameter_set_id` 1, naming the subset SPS) after the base view's
/// PPS, and around each base-view slice a prefix NAL unit before and the
/// second view's slice extension after it (its payload the base slice's, read
/// by nothing). Each unit with the index of the base-view unit it is or goes
/// with.
fn with_a_second_view(stream: &[u8]) -> Vec<(Vec<u8>, usize)> {
    let mut cursor = Cursor::new(stream);
    let mut units = Vec::new();
    let mut base = 0;
    while let Ok(nalu) = Nalu::next(&mut cursor) {
        let nal = nalu.as_ref();
        let ref_idc = nal[0] & 0x60;
        match nalu.header.type_ {
            NaluType::Slice | NaluType::SliceIdr => {
                let idr = nalu.header.type_ == NaluType::SliceIdr;
                let prefix = [&[ref_idc | 14][..], &mvc_extension(idr, 0)].concat();
                units.push((unit(&prefix), base));
                units.push((unit(nal), base));
                let extension = [&[ref_idc | 20][..], &mvc_extension(idr, 1), &nal[1..]].concat();
                units.push((unit(&extension), base));
            }
            NaluType::Sps => {
                units.push((unit(nal), base));
                // `seq_parameter_set_data()` of Stereo High (profile_idc 128),
                // level 3, `seq_parameter_set_id` 1 (ue `010`); read no further.
                units.push((unit(&[0x6f, 128, 0x00, 30, 0b0101_0000]), base));
            }
            NaluType::Pps => {
                units.push((unit(nal), base));
                // `pic_parameter_set_id` 1, `seq_parameter_set_id` 1 (ue `010`
                // twice), its other fields not read.
                units.push((unit(&[0x68, 0b0100_1010, 0b1000_0000]), base));
            }
            _ => units.push((unit(nal), base)),
        }
        base += 1;
    }
    units
}

#[test]
fn an_mvc_stream_decodes_as_its_base_view() {
    let stream = include_bytes!("../../../codec/h264/test_data/64x64-I-P-B-P.h264");
    let mut cursor = Cursor::new(&stream[..]);
    let mut plain = Vec::new();
    while let Ok(nalu) = Nalu::next(&mut cursor) {
        plain.push(unit(nalu.as_ref()));
    }
    let mvc = with_a_second_view(stream);
    assert!(mvc.len() > plain.len(), "a second view was added");

    // The pictures each decodes, in output order, by the base-view unit that
    // started them: the same pictures in the same order.
    let base_view: Vec<usize> =
        decode_units::<H264>(&plain).iter().map(|h| h.picture.decoded_at as usize).collect();
    let units: Vec<Vec<u8>> = mvc.iter().map(|(u, _)| u.clone()).collect();
    let both_views: Vec<usize> =
        decode_units::<H264>(&units).iter().map(|h| mvc[h.picture.decoded_at as usize].1).collect();
    assert!(!base_view.is_empty(), "the stream decodes");
    assert_eq!(
        both_views, base_view,
        "the second view's units change nothing the base view decodes"
    );
}
