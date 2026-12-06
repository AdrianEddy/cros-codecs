// Copyright 2025 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! [`GenericDmaVideoFrame::try_clone`], and the `Clone` impl over it: the copy owns
//! duplicates of the frame's descriptors, each close-on-exec. [`GenericDmaVideoFrame::new`]
//! reads each descriptor's size once, refusing typed a descriptor whose size it cannot read,
//! and the VA-API import's descriptor states those sizes. Host tests: a plain file stands in
//! for the DMA-BUF.

use std::fs::File;
use std::os::fd::AsRawFd;
use std::os::unix::fs::MetadataExt;

use nix::libc;

use super::GenericDmaVideoFrame;
use super::GenericDmaVideoFrameError;
use crate::Fourcc;
use crate::FrameLayout;
use crate::PlaneLayout;
use crate::Resolution;

/// A file of `len` bytes named after `name` in the temporary directory (unlinked once open).
fn buffer(name: &str, len: u64) -> File {
    let path = std::env::temp_dir().join(format!("cros-codecs-{name}-{}", std::process::id()));
    let file = File::options().read(true).write(true).create_new(true).open(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    file.set_len(len).unwrap();
    file
}

/// A 64x64 NV12 layout, its planes in buffers `luma` and `chroma`.
fn nv12_layout(luma: usize, chroma: usize) -> FrameLayout {
    let chroma_offset = if chroma == luma { 64 * 64 } else { 0 };
    FrameLayout {
        format: (Fourcc::from(b"NV12"), 0),
        size: Resolution { width: 64, height: 64 },
        planes: vec![
            PlaneLayout { buffer_index: luma, offset: 0, stride: 64 },
            PlaneLayout { buffer_index: chroma, offset: chroma_offset, stride: 64 },
        ],
    }
}

/// A 64x64 NV12 frame over one file of `name` in the temporary directory, holding
/// both planes.
fn nv12_frame(name: &str) -> GenericDmaVideoFrame {
    GenericDmaVideoFrame::new(vec![buffer(name, 64 * 64 * 3 / 2)], nv12_layout(0, 0)).unwrap()
}

/// A frame whose second descriptor's size cannot be read (its `fstat` fails, here with
/// `ENOMEM`, a kernel out of memory) is refused, naming that descriptor and keeping the
/// call's error, where reading the size panicked.
#[test]
fn a_descriptor_whose_size_cannot_be_read_is_refused() {
    let files = vec![buffer("stat-luma", 64 * 64), buffer("stat-chroma", 64 * 32)];
    let mut asked = 0;
    let refused = GenericDmaVideoFrame::with_sizes_from(files, nv12_layout(0, 1), |file| {
        asked += 1;
        if asked == 2 {
            Err(std::io::Error::from_raw_os_error(libc::ENOMEM))
        } else {
            file.metadata().map(|m| m.len())
        }
    });
    match refused {
        Err(GenericDmaVideoFrameError::Stat { index, source }) => {
            assert_eq!(index, 1, "the descriptor whose size could not be read");
            assert_eq!(source.raw_os_error(), Some(libc::ENOMEM), "the call's own error");
        }
        Err(other) => panic!("a refusal of its own, got {other}"),
        Ok(_) => panic!("a frame whose descriptor's size cannot be read is refused"),
    }
    let layout = GenericDmaVideoFrame::new(vec![buffer("short", 64 * 64)], nv12_layout(0, 0));
    assert!(
        matches!(layout, Err(GenericDmaVideoFrameError::Layout(_))),
        "a buffer too small for its layout is the layout's refusal"
    );
}

/// The VA-API import's descriptor states each buffer's size as the frame read it.
#[cfg(feature = "vaapi")]
#[test]
fn the_va_import_states_each_buffer_s_size() {
    use libva::ExternalBufferDescriptor;

    let files = vec![buffer("va-luma", 64 * 64 + 7), buffer("va-chroma", 64 * 32 + 9)];
    let mut frame = GenericDmaVideoFrame::new(files, nv12_layout(0, 1)).unwrap();
    let descriptor = frame.va_surface_attribute();
    assert_eq!(descriptor.num_objects, 2);
    assert_eq!(descriptor.objects[0].size, 64 * 64 + 7);
    assert_eq!(descriptor.objects[1].size, 64 * 32 + 9);
}

/// Whether `file`'s descriptor is closed on exec.
fn close_on_exec(file: &File) -> bool {
    // SAFETY: F_GETFD reads the flags of a descriptor `file` holds open.
    let flags = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GETFD) };
    assert!(flags >= 0, "F_GETFD: {}", std::io::Error::last_os_error());
    flags & libc::FD_CLOEXEC != 0
}

#[test]
fn a_copy_owns_close_on_exec_duplicates_of_the_frames_descriptors() {
    let frame = nv12_frame("try-clone");
    let copies = [
        (
            "try_clone",
            frame.try_clone().expect("a process with descriptors to spare duplicates them"),
        ),
        ("clone", frame.clone()),
    ];
    for (how, copy) in &copies {
        assert_eq!(copy.layout, frame.layout, "{how}: the layout");
        assert_eq!(
            copy.dma_handles.len(),
            frame.dma_handles.len(),
            "{how}: one duplicate a handle"
        );
        for (dup, original) in copy.dma_handles.iter().zip(&frame.dma_handles) {
            assert_ne!(dup.as_raw_fd(), original.as_raw_fd(), "{how}: a descriptor of its own");
            assert_eq!(
                dup.metadata().unwrap().ino(),
                original.metadata().unwrap().ino(),
                "{how}: of the same buffer"
            );
            assert!(close_on_exec(dup), "{how}: a duplicate is closed on exec");
        }
    }
    // Each copy keeps its buffer once the frame it came from is gone.
    drop(frame);
    for (how, copy) in &copies {
        assert_eq!(copy.dma_handles[0].metadata().unwrap().len(), 64 * 64 * 3 / 2, "{how}");
    }
}
