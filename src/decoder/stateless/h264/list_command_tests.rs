// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! Not tests: rewrites the slices of an H.264 stream so that they name their references by list
//! modification commands (8.2.4.3), for the tests of what the decoder does where it does not hold
//! a picture so named.

use std::io::Cursor;

use crate::codec::h264::dpb::DpbEntry;
use crate::codec::h264::parser::NaluType;
use crate::codec::h264::parser::RefPicListModification;
use crate::codec::h264::parser::SliceHeader;
use crate::codec::h264::synthesizer::Synthesizer;
use crate::decoder::stateless::h264::Nalu;
use crate::decoder::stateless::h264::H264;
use crate::decoder::stateless::host_backend::HostBackend;
use crate::decoder::stateless::host_backend::HostFrame;
use crate::decoder::stateless::host_backend::HostHandle;
use crate::decoder::stateless::lost_reference_tests::Stream;
use crate::decoder::stateless::DecodeError;
use crate::decoder::stateless::StatelessDecoder;
use crate::decoder::stateless::StatelessVideoDecoder;
use crate::decoder::BlockingMode;

/// What [`name_references`] asks about a slice.
pub(super) struct SliceReferences<'a> {
    /// The unit of the stream the slice is in.
    pub(super) unit: usize,
    /// The list 0 it has with no command, all of it.
    pub(super) list0: Vec<&'a DpbEntry<HostHandle>>,
    /// How many entries of it the slice uses.
    pub(super) active: usize,
}

/// `stream` with each P and B slice's list 0 stated by commands: the pictures `names` answers, in
/// that order and no others, or as the slice is for `None`. With the pictures of `list0` the slice
/// uses, in their order, a decode of the whole stream is the same as before.
///
/// The slices keep their headers alone, for the host backend, which reads no slice data.
pub(super) fn name_references(
    stream: &mut Stream,
    names: impl for<'a> Fn(&SliceReferences<'a>) -> Option<Vec<&'a DpbEntry<HostHandle>>>,
) {
    let mut decoder =
        StatelessDecoder::<H264, HostBackend>::new(HostBackend::default(), BlockingMode::Blocking)
            .expect("a decoder on the host backend");
    for (at, unit) in stream.units.iter_mut().enumerate() {
        for part in &mut unit.parts {
            while let Err(e) = decoder.decode(at as u64, part, &mut || Some(HostFrame)) {
                assert!(matches!(e, DecodeError::CheckEvents), "unit {at}: {e}");
                while decoder.next_event().is_some() {}
            }
            while decoder.next_event().is_some() {}
            let nalu = Nalu::next(&mut Cursor::new(&part[..])).expect("a NAL unit");
            if nalu.header.type_ != NaluType::Slice {
                continue;
            }
            let ref_idc = nalu.header.ref_idc;
            let mut header = decoder.codec.parser.parse_slice_header(nalu).expect("a slice").header;
            let current = decoder.codec.current_pic.as_ref().expect("the slice's picture");
            let lists = &current.ref_pic_lists;
            let list0 = match () {
                () if header.slice_type.is_p() => &lists.ref_pic_list_p0,
                () if header.slice_type.is_b() => &lists.ref_pic_list_b0,
                () => continue,
            };
            let entries = decoder.codec.dpb.entries();
            let active = usize::from(header.num_ref_idx_l0_active_minus1) + 1;
            let list0 = list0.iter().map(|&i| &entries[i]).collect();
            let slice = SliceReferences { unit: at, list0, active };
            let Some(named) = names(&slice) else { continue };

            // Equations 8-34 and 8-35: each command states the distance from the picture the one
            // before it named, the first from the current picture.
            let mut predicted = current.pic.pic_num;
            // List 1 keeps its count, which the parser took from the PPS if the slice had none.
            header.num_ref_idx_active_override_flag = true;
            header.num_ref_idx_l0_active_minus1 = named.len() as u8 - 1;
            header.ref_pic_list_modification_flag_l0 = true;
            header.ref_pic_list_modification_l0.clear();
            for entry in named {
                let pic_num = entry.pic.borrow().pic_num;
                let distance = pic_num - predicted;
                assert_ne!(distance, 0, "a list names a picture once");
                header.ref_pic_list_modification_l0.push(RefPicListModification {
                    modification_of_pic_nums_idc: u8::from(distance > 0),
                    abs_diff_pic_num_minus1: distance.unsigned_abs() - 1,
                    ..Default::default()
                });
                predicted = pic_num;
            }
            let mut rewritten = Vec::new();
            Synthesizer::<SliceHeader, _>::synthesize(
                ref_idc,
                NaluType::Slice,
                &header,
                &current.pps.sps,
                &current.pps,
                &mut rewritten,
                true,
            )
            .expect("a slice header");
            // In place of the slice data.
            rewritten.push(0x80);
            *part = rewritten;
        }
    }
}
