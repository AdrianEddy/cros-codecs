// Copyright 2024 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

use std::fmt;
use std::io::Write;

use crate::bitstream_utils::BitWriter;
use crate::bitstream_utils::BitWriterError;

#[derive(Debug)]
pub enum ObuWriterError {
    BitWriterError(BitWriterError),
    UnalignedLeb128,
}

impl fmt::Display for ObuWriterError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            ObuWriterError::BitWriterError(_) => write!(f, "bit writer"),
            ObuWriterError::UnalignedLeb128 => {
                write!(f, "attempted to write leb128 on unaligned position")
            }
        }
    }
}

impl std::error::Error for ObuWriterError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            ObuWriterError::BitWriterError(x) => Some(x),
            ObuWriterError::UnalignedLeb128 => None,
        }
    }
}

impl From<BitWriterError> for ObuWriterError {
    fn from(err: BitWriterError) -> Self {
        ObuWriterError::BitWriterError(err)
    }
}

pub type ObuWriterResult<T> = std::result::Result<T, ObuWriterError>;

pub struct ObuWriter<W: Write> {
    writer: BitWriter<W>,
    /// The bits written so far.
    position: usize,
}

impl<W: Write> ObuWriter<W> {
    pub fn new(writer: W) -> Self {
        Self { writer: BitWriter::new(writer), position: 0 }
    }

    /// Writes fixed bit size integer. Corresponds to `f(n)` in AV1 spec defined in 4.10.2.
    pub fn write_f<T: Into<u32>>(&mut self, bits: usize, value: T) -> ObuWriterResult<usize> {
        let written = self.writer.write_f(bits, value).map_err(ObuWriterError::BitWriterError)?;
        self.position += written;
        Ok(written)
    }

    /// The bits written so far: where the next one goes, counted from the writer's first.
    pub fn position(&self) -> usize {
        self.position
    }

    /// Writes variable length unsigned n-bit number. Corresponds to `uvlc()` in AV1 spec
    /// defined in 4.10.3.
    pub fn write_uvlc<T: Into<u32>>(&mut self, value: T) -> ObuWriterResult<usize> {
        let value: u32 = value.into();
        if value == u32::MAX {
            return self.write_f(32, 0u32);
        }

        let value = value + 1;
        let leading_zeros = (32 - value.leading_zeros()) as usize;

        Ok(self.write_f(leading_zeros - 1, 0u32)? + self.write_f(leading_zeros, value)?)
    }

    /// Writes unsigned little-endian n-byte integer. Corresponds to `le(n)` in AV1 spec
    /// defined in 4.10.4.
    pub fn write_le<T: Into<u32>>(&mut self, n: usize, value: T) -> ObuWriterResult<usize> {
        let value: u32 = value.into();
        let mut value = value.to_le();

        for _ in 0..n {
            self.write_f(8, value & 0xff)?;
            value >>= 8;
        }

        Ok(n)
    }

    /// Writes unsigned integer represented by a variable number of little-endian bytes.
    /// Corresponds to `leb128()` in AV1 spec defined in 4.10.4.
    ///
    /// Note: Despite the name, the AV1 4.10.4 limits the value to [`u32::MAX`] = (1 << 32) - 1.
    ///
    /// It writes at least `min_bytes` bytes, padding a shorter value with continuation bytes
    /// (a `leb128()` value may take more bytes than it needs).
    pub fn write_leb128<T: Into<u32>>(
        &mut self,
        value: T,
        min_bytes: usize,
    ) -> ObuWriterResult<usize> {
        if !self.aligned() {
            return Err(ObuWriterError::UnalignedLeb128);
        }

        let value: u32 = value.into();
        let mut value: u32 = value.to_le();
        let mut bytes = 0;

        for _ in 0..8 {
            bytes += 1;

            // A byte holds 7 bits of the value: one above 0x7f needs another.
            if value > 0x7f || bytes < min_bytes {
                self.write_f(8, 0x80 | (value & 0x7f))?;
                value >>= 7;
            } else {
                self.write_f(8, value & 0x7f)?;
                break;
            }
        }

        assert!(value <= 0x7f);

        Ok(bytes)
    }

    /// Writes signed integer converted from an n-bit unsigned integer (two's complement).
    /// Corresponds to `su(n)` in AV1 spec defined in 4.10.6.
    pub fn write_su<T: Into<i32>>(&mut self, bits: usize, value: T) -> ObuWriterResult<usize> {
        if bits == 0 || bits > 32 {
            return Err(ObuWriterError::BitWriterError(BitWriterError::InvalidBitCount));
        }

        let value: i32 = value.into();
        let mask = u32::MAX >> (32 - bits);
        self.write_f(bits, (value as u32) & mask)
    }

    pub fn aligned(&self) -> bool {
        !self.writer.has_data_pending()
    }
}

#[cfg(test)]
#[path = "writer_leb128_tests.rs"]
mod leb128_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::av1::reader::Reader;

    const TEST_VECTOR: &[u32] = &[
        // some random test values
        u32::MAX,
        1,
        2,
        3,
        4,
        10,
        20,
        7312,
        8832,
        10123,
        47457,
        21390213,
        u32::MIN,
        u32::MAX - 1,
    ];

    #[test]
    fn test_uvlc() {
        for &value in TEST_VECTOR {
            let mut buf = Vec::<u8>::new();

            ObuWriter::new(&mut buf).write_uvlc(value).unwrap();

            if value == u32::MAX {
                // force stop uvlc
                buf.push(0x80);
            }

            let read = Reader::new(&buf).read_uvlc().unwrap();

            assert_eq!(read, value, "failed testing {}", value);
        }
    }

    #[test]
    fn test_leb128() {
        for &value in TEST_VECTOR {
            let mut buf = Vec::<u8>::new();

            ObuWriter::new(&mut buf).write_leb128(value, 0).unwrap();
            let read = Reader::new(&buf).read_leb128().unwrap();

            assert_eq!(read, value, "failed testing {}", value);
        }
    }

    #[test]
    fn test_su() {
        let vector =
            TEST_VECTOR.iter().map(|e| *e as i32).chain(TEST_VECTOR.iter().map(|e| -(*e as i32)));

        for value in vector {
            let bits = 32 - value.abs().leading_zeros() as usize + 1; // For sign
            if bits >= 32 {
                // Skip too big nubmers
                continue;
            }

            let mut buf = Vec::<u8>::new();

            ObuWriter::new(&mut buf).write_su(bits, value).unwrap();

            let read = Reader::new(&buf).read_su(bits as usize).unwrap();

            assert_eq!(read, value, "failed testing {}", value);
        }
    }

    #[test]
    fn test_su_edge_widths() {
        // Invalid bit counts must return InvalidBitCount.
        let mut buf = Vec::<u8>::new();
        assert!(matches!(
            ObuWriter::new(&mut buf).write_su(0, 0),
            Err(ObuWriterError::BitWriterError(BitWriterError::InvalidBitCount))
        ));
        assert!(matches!(
            ObuWriter::new(&mut buf).write_su(33, 0),
            Err(ObuWriterError::BitWriterError(BitWriterError::InvalidBitCount))
        ));

        // bits == 31 with negative values must not overflow 1i32 << 31.
        for &(val, expected_bits) in &[
            (-1i32, 0x7fff_ffffu32),
            (-(1i32 << 30), 0x4000_0000u32),
            ((1i32 << 30) - 1, 0x3fff_ffffu32),
            (0i32, 0u32),
        ] {
            let mut buf = Vec::<u8>::new();
            assert_eq!(ObuWriter::new(&mut buf).write_su(31, val).unwrap(), 31);
            let raw = Reader::new(&buf).0.read_bits::<u32>(31).unwrap();
            assert_eq!(raw, expected_bits, "failed 31-bit su for {val}");
        }

        // bits == 32 full two's complement range.
        for &(val, expected_bits) in &[(i32::MIN, 0x8000_0000u32), (-1i32, 0xffff_ffffu32)] {
            let mut buf = Vec::<u8>::new();
            assert_eq!(ObuWriter::new(&mut buf).write_su(32, val).unwrap(), 32);
            let raw = Reader::new(&buf).0.read_bits::<u32>(32).unwrap();
            assert_eq!(raw, expected_bits, "failed 32-bit su for {val}");
        }
    }
}
