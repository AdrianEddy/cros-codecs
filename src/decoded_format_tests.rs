// Copyright 2025 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! [`DecodedFormat`]'s `TryFrom<Fourcc>`: each fourcc a decoded format stands for converts to
//! it, and any other is refused, typed ([`UnsupportedFourcc`]), where `From` reached a
//! `todo!()`.

use crate::DecodedFormat;
use crate::Fourcc;
use crate::UnsupportedFourcc;

#[test]
fn a_fourcc_no_decoded_format_stands_for_is_refused_typed() {
    for (name, format) in [
        (b"I420", DecodedFormat::I420),
        (b"NV12", DecodedFormat::NV12),
        (b"NM12", DecodedFormat::NV12),
        (b"MM21", DecodedFormat::MM21),
        (b"P010", DecodedFormat::P010),
        (b"Y210", DecodedFormat::Y210),
    ] {
        assert_eq!(DecodedFormat::try_from(Fourcc::from(name)), Ok(format));
    }
    // Packed 4:2:2, RGB, a compressed format, no fourcc at all.
    for name in [b"YUYV", b"AR24", b"H264", b"\0\0\0\0"] {
        let fourcc = Fourcc::from(name);
        assert_eq!(DecodedFormat::try_from(fourcc), Err(UnsupportedFourcc(fourcc)));
    }
    assert_eq!(
        UnsupportedFourcc(Fourcc::from(b"YUYV")).to_string(),
        "fourcc YUYV is no decoded format (I420, NV12, NM12, MM21, P010, Y210)"
    );
}
