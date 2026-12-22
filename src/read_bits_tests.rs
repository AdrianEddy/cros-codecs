// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! f(n) of up to 32 bits, the longest a codec's header has (AV1's num_units_in_display_tick),
//! wherever in a byte it starts.

use super::BitReader;

#[test]
fn a_32_bit_value_is_read_at_every_bit_offset() {
    let value = 0x9234_567du32;
    for offset in 0..8 {
        // Ones around the value, which are no part of it.
        let ones = u64::MAX << 32 | u64::from(u32::MAX);
        let shift = 32 - offset;
        let stream = (ones & !(u64::from(u32::MAX) << shift)) | u64::from(value) << shift;
        let stream = stream.to_be_bytes();
        let mut reader = BitReader::new(&stream, false);
        assert_eq!(reader.read_bits::<u32>(offset), Ok((1 << offset) - 1));
        assert_eq!(reader.read_bits::<u32>(32), Ok(value), "at bit {offset}");
        assert_eq!(reader.position(), offset as u64 + 32);
        assert_eq!(reader.num_bits_left(), shift);
    }
}

#[test]
fn a_33_bit_value_and_one_past_the_end_are_refused() {
    assert!(BitReader::new(&[0; 8], false).read_bits::<u32>(33).is_err());
    assert!(BitReader::new(&[0; 3], false).read_bits::<u32>(32).is_err());
}
