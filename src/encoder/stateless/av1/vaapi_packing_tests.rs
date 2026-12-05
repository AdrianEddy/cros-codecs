// Copyright 2024 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! Driver-free unit tests for what the VA-API AV1 backend hands the driver: the CDEF strengths
//! packed as `va_enc_av1.h` reads them, the packed headers it gives each driver, and the fixed
//! length of a packed frame header's `obu_size`.

use crate::codec::av1::parser::CDEF_MAX;
use crate::encoder::stateless::av1::predictor::in_loop_filters;
use crate::encoder::stateless::av1::vaapi::decide_packed_headers;
use crate::encoder::stateless::av1::vaapi::obu_size_bytes;
use crate::encoder::stateless::av1::vaapi::va_cdef_strengths;

/// Each strength is the primary strength above the secondary's 2-bit code: the predictor's
/// candidates at q 128 (`{4, 1}`, off, `{2, 1}`, `{8, 2}`) pack as `4 << 2 | 1` and so on, the
/// same for luma and chroma. Packing the primary strength alone (as the backend once did) loses
/// the secondary filter and misreads the primary one.
#[test]
fn cdef_strengths_pack_primary_above_secondary() {
    let (_, cdef) = in_loop_filters(128);
    let y = va_cdef_strengths(&cdef.cdef_y_pri_strength, &cdef.cdef_y_sec_strength).unwrap();
    let uv = va_cdef_strengths(&cdef.cdef_uv_pri_strength, &cdef.cdef_uv_sec_strength).unwrap();
    assert_eq!(y, [17, 0, 9, 34, 0, 0, 0, 0]);
    assert_eq!(uv, y);
}

/// The crate stores a secondary strength code 3 as the strength 4 it means (AV1 5.9.19); it packs
/// as its code, and the largest values fill the byte's six bits.
#[test]
fn cdef_secondary_strength_4_packs_as_its_code() {
    let mut pri = [0u32; CDEF_MAX];
    let mut sec = [0u32; CDEF_MAX];
    (pri[0], sec[0]) = (5, 4);
    (pri[1], sec[1]) = (15, 4);
    (pri[2], sec[2]) = (15, 2);
    let packed = va_cdef_strengths(&pri, &sec).unwrap();
    assert_eq!(packed[..3], [5 << 2 | 3, 63, 15 << 2 | 2]);
}

/// The sequence and the frame header are packed where the driver takes both (iHD; radeonsi
/// advertises SEQUENCE, PICTURE, MISC and RAW_DATA), else none.
#[test]
fn packed_headers_need_sequence_and_picture() {
    let seq_pic = libva::VA_ENC_PACKED_HEADER_SEQUENCE | libva::VA_ENC_PACKED_HEADER_PICTURE;
    let radeonsi =
        seq_pic | libva::VA_ENC_PACKED_HEADER_MISC | libva::VA_ENC_PACKED_HEADER_RAW_DATA;
    assert_eq!(decide_packed_headers(radeonsi), seq_pic);
    assert_eq!(decide_packed_headers(radeonsi | libva::VA_ENC_PACKED_HEADER_SLICE), seq_pic);
    assert_eq!(
        decide_packed_headers(libva::VA_ENC_PACKED_HEADER_SEQUENCE),
        libva::VA_ENC_PACKED_HEADER_NONE
    );
    assert_eq!(
        decide_packed_headers(libva::VA_ENC_PACKED_HEADER_PICTURE),
        libva::VA_ENC_PACKED_HEADER_NONE
    );
    assert_eq!(
        decide_packed_headers(libva::VA_ATTRIB_NOT_SUPPORTED),
        libva::VA_ENC_PACKED_HEADER_NONE
    );
}

/// `obu_size_bytes_minus1` is bits 2 and 3 of `VAConfigAttribValEncAV1Ext2` (behind
/// `tile_size_bytes_minus1`, ahead of `tx_mode_support`); radeonsi sets it to 1. A driver that
/// does not answer gets the 4 bytes `va_enc_av1.h` describes.
#[test]
fn obu_size_bytes_from_ext2() {
    assert_eq!(obu_size_bytes(1 << 2), 2, "radeonsi");
    assert_eq!(obu_size_bytes(3 << 2), 4);
    assert_eq!(obu_size_bytes(0), 1);
    // tile_size_bytes_minus1 3, tx_mode_support 7, max_tile_num_minus1 set: ignored.
    assert_eq!(obu_size_bytes(0x3 | 0x7 << 4 | 0x1ff << 7 | 1 << 2), 2);
    assert_eq!(obu_size_bytes(libva::VA_ATTRIB_NOT_SUPPORTED), 4);
}
