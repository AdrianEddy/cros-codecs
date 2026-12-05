// Copyright 2024 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! `leb128()` (AV1 4.10.5) as the OBU writer codes it: in the fewest bytes, 7 bits of the value
//! each, or padded to a fixed length with continuation bytes, and `le(n)` (4.10.4) a byte at a
//! time.

use crate::codec::av1::reader::Reader;
use crate::codec::av1::writer::ObuWriter;

fn leb128(value: u32, min_bytes: usize) -> Vec<u8> {
    let mut buf = Vec::new();
    let written = ObuWriter::new(&mut buf).write_leb128(value, min_bytes).unwrap();
    assert_eq!(written, buf.len());
    buf
}

/// A byte holds 7 bits of the value: 0x7f takes one, 0x80 two.
#[test]
fn leb128_takes_the_fewest_bytes() {
    assert_eq!(leb128(0, 0), [0x00]);
    assert_eq!(leb128(0x7f, 0), [0x7f]);
    assert_eq!(leb128(0x80, 0), [0x80, 0x01]);
    assert_eq!(leb128(0x3fff, 0), [0xff, 0x7f]);
    assert_eq!(leb128(0x4000, 0), [0x80, 0x80, 0x01]);
}

/// Padded to a fixed length, a value parses back as itself.
#[test]
fn leb128_pads_to_a_fixed_length() {
    for (value, bytes) in [(0, 4), (0x7f, 2), (0x7f, 4), (300, 4), (0x3fff, 2)] {
        let buf = leb128(value, bytes);
        assert_eq!(buf.len(), bytes, "{value:#x} in {bytes}");
        assert_eq!(Reader::new(&buf).read_leb128().unwrap(), value);
    }
    assert_eq!(leb128(0x7f, 2), [0xff, 0x00]);
}

/// `le(n)` writes n whole bytes, least significant first.
#[test]
fn le_writes_whole_bytes() {
    let mut buf = Vec::new();
    ObuWriter::new(&mut buf).write_le(3, 0x0a0b0cu32).unwrap();
    assert_eq!(buf, [0x0c, 0x0b, 0x0a]);
}
