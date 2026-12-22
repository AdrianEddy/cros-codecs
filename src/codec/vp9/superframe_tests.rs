// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! A chunk's superframe index (Annex B) against the chunk: an index longer than the chunk is none,
//! so the chunk is one frame, and frames that end past the chunk are refused, as an empty chunk is.
//! Each of these made the parser panic.

use super::Parser;

/// A frame header that shows reference slot `slot` again.
fn show_existing_frame(slot: u8) -> u8 {
    0b1000_1000 | slot
}

/// `data` and an index of `sizes`, each in `size_bytes` bytes.
fn superframe(data: &[u8], size_bytes: usize, sizes: &[u32]) -> Vec<u8> {
    let marker = 0b1100_0000 | ((size_bytes - 1) << 3 | (sizes.len() - 1)) as u8;
    let mut chunk = data.to_vec();
    chunk.push(marker);
    for size in sizes {
        chunk.extend_from_slice(&size.to_le_bytes()[..size_bytes]);
    }
    chunk.push(marker);
    chunk
}

/// Each frame's shown slot and bytes, or the error.
fn parse(chunk: &[u8]) -> Result<Vec<(u8, Vec<u8>)>, String> {
    let frames = Parser::default().parse_chunk(chunk)?;
    Ok(frames.iter().map(|f| (f.header.frame_to_show_map_idx, f.as_ref().to_vec())).collect())
}

#[test]
fn an_empty_chunk_is_refused() {
    assert!(parse(&[]).is_err());
}

#[test]
fn an_index_longer_than_the_chunk_is_none() {
    // The last byte marks an index of 2 + 8 * 4 bytes, then one of 3 bytes, one more than there are.
    for marker in [0b1101_1111, 0b1100_0000] {
        let chunk = [show_existing_frame(5), marker];
        assert_eq!(parse(&chunk), Ok(vec![(5, chunk.to_vec())]), "marker {marker:#010b}");
    }
    // A lone marker is no frame either.
    assert!(parse(&[0b1100_0000]).is_err());
}

#[test]
fn a_frame_that_ends_past_the_chunk_is_refused() {
    let data = [show_existing_frame(1), 0, show_existing_frame(2)];
    assert_eq!(
        parse(&superframe(&data, 1, &[2, 1])),
        Ok(vec![(1, data[..2].to_vec()), (2, data[2..].to_vec())])
    );

    // The chunk is 3 + 2 + 2 * size_bytes bytes.
    for (size_bytes, sizes) in [
        (1, [2, 6]),               // the second frame ends a byte past the chunk
        (1, [200, 1]),             // the second starts past it
        (4, [u32::MAX, 1]),        // the sum of the sizes takes 33 bits
        (4, [u32::MAX, u32::MAX]), // the largest sizes
        (4, [2, u32::MAX]),
    ] {
        assert!(parse(&superframe(&data, size_bytes, &sizes)).is_err(), "sizes {sizes:?}");
    }
}

/// A frame's header is in the frame: one that ends before its header does is refused, where the
/// header went on in the bytes of the next frame.
#[test]
fn a_frame_shorter_than_its_header_is_refused() {
    let data = [show_existing_frame(1), show_existing_frame(2)];
    assert!(parse(&superframe(&data, 1, &[0, 2])).is_err());
}
