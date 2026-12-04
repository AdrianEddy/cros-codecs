// Copyright 2024 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! The bitstream a coded buffer's segments make ([`append_coded_segments`]):
//! the backend's own bytes, then the driver's; an overflow is an error, and so is
//! a frame the driver wrote no byte for (radeonsi's report of a VCN job that left
//! no bitstream: an empty coded buffer, no segment status, no VA error), a typed
//! one ([`StatelessBackendError::NoCodedBytes`]). Host tests: no VA display.

use super::append_coded_segments;
use super::CodedSegment;
use crate::encoder::stateless::StatelessBackendError;

fn segment(status: u32, buf: &[u8]) -> CodedSegment<'_> {
    CodedSegment { status, bit_offset: 0, buf }
}

#[test]
fn the_drivers_segments_follow_the_backends_bytes() {
    let header = vec![0x12, 0x00];
    let out =
        append_coded_segments(header, [segment(0, &[0x22, 0x01]), segment(0, &[0xAA])]).unwrap();
    assert_eq!(out, [0x12, 0x00, 0x22, 0x01, 0xAA]);
}

#[test]
fn a_frame_the_driver_wrote_no_byte_for_is_a_typed_failure() {
    let no_bytes = |bitstream: Vec<u8>, segments: &[CodedSegment<'_>]| match append_coded_segments(
        bitstream,
        segments.iter().map(|s| segment(s.status, s.buf)),
    ) {
        Err(StatelessBackendError::NoCodedBytes { backend_bytes }) => backend_bytes,
        other => panic!("not the typed failure: {other:?}"),
    };
    // Packed headers (H.264 on radeonsi, HEVC, VP9): nothing at all.
    assert_eq!(no_bytes(Vec::new(), &[segment(0, &[])]), 0);
    // No segment at all.
    assert_eq!(no_bytes(Vec::new(), &[]), 0);
    // The backend's own bytes are no coded picture: an AV1 frame's temporal
    // delimiter and frame header, H.264's in-band SPS, PPS and zero byte.
    assert_eq!(no_bytes(vec![0x12, 0x00, 0x1A, 0x01, 0x00], &[segment(0, &[])]), 5);
    let err =
        append_coded_segments(vec![0x12, 0x00, 0x1A, 0x01, 0x00], [segment(0, &[])]).unwrap_err();
    assert!(err.to_string().contains("the driver coded no bytes"), "{err}");
    assert!(err.to_string().contains("behind 5 bytes of the backend's own"), "{err}");
}

#[test]
fn an_overflow_is_an_error() {
    let status = libva::VA_CODED_BUF_STATUS_FRAME_SIZE_OVERFLOW;
    let err = append_coded_segments(Vec::new(), [segment(status, &[0x22, 0x01])]).unwrap_err();
    assert!(err.to_string().contains("overflow"), "{err}");
}
