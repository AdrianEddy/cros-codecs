// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! Signed Exp-Golomb codes (H.264 9.1.1) at the ends of their range: `codeNum`
//! goes up to 2^32 - 2, so the values go from -(2^31 - 1) to 2^31 - 1.

use super::BitReader;

/// The bits of `codeNum` (9.1): as many zeros as `codeNum + 1` has bits after
/// its first one, then `codeNum + 1`.
fn exp_golomb(code_num: u32) -> Vec<u8> {
    let value = u64::from(code_num) + 1;
    let zeros = value.ilog2();
    // At most 63 bits, from the top of the eight bytes.
    (value << (63 - 2 * zeros)).to_be_bytes().to_vec()
}

fn read_se(code_num: u32) -> i32 {
    BitReader::new(&exp_golomb(code_num), false).read_se().expect("a signed code")
}

#[test]
fn small_codes_alternate_in_sign() {
    // Table 9-3.
    assert_eq!([0, 1, 2, 3, 4, 5, 6].map(read_se), [0, 1, -1, 2, -2, 3, -3]);
}

#[test]
fn codes_past_31_bits_keep_their_value() {
    const HALF: u32 = 1 << 31;
    assert_eq!(read_se(HALF - 2), 1 - (1 << 30));
    assert_eq!(read_se(HALF - 1), 1 << 30);
    assert_eq!(read_se(HALF), -(1 << 30));
    assert_eq!(read_se(HALF + 1), (1 << 30) + 1);
    // The largest codes there are.
    assert_eq!(read_se(u32::MAX - 2), i32::MAX);
    assert_eq!(read_se(u32::MAX - 1), -i32::MAX);
}

/// The value is what is checked against bounds and narrower types.
#[test]
fn a_large_code_is_out_of_narrow_bounds() {
    let read = |code_num| exp_golomb(code_num);
    assert!(BitReader::new(&read(u32::MAX - 2), false).read_se::<i8>().is_err());
    assert!(BitReader::new(&read(u32::MAX - 2), false).read_se_bounded::<i32>(-26, 25).is_err());
    assert!(BitReader::new(&read(u32::MAX - 1), false).read_se_bounded::<i32>(-26, 25).is_err());
}
