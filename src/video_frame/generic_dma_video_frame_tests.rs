// Copyright 2025 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! [`GenericDmaVideoFrame::try_clone`], and the `Clone` impl over it: the copy owns
//! duplicates of the frame's descriptors, each close-on-exec. Host tests: a plain file
//! stands in for the DMA-BUF.

use std::fs::File;
use std::os::fd::AsRawFd;
use std::os::unix::fs::MetadataExt;

use nix::libc;

use super::GenericDmaVideoFrame;
use crate::Fourcc;
use crate::FrameLayout;
use crate::PlaneLayout;
use crate::Resolution;

/// A 64x64 NV12 frame over one file of `name` in the temporary directory, holding
/// both planes (unlinked once open).
fn nv12_frame(name: &str) -> GenericDmaVideoFrame {
    let path = std::env::temp_dir().join(format!("cros-codecs-{name}-{}", std::process::id()));
    let file = File::options().read(true).write(true).create_new(true).open(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    file.set_len(64 * 64 * 3 / 2).unwrap();
    let layout = FrameLayout {
        format: (Fourcc::from(b"NV12"), 0),
        size: Resolution { width: 64, height: 64 },
        planes: vec![
            PlaneLayout { buffer_index: 0, offset: 0, stride: 64 },
            PlaneLayout { buffer_index: 0, offset: 64 * 64, stride: 64 },
        ],
    };
    GenericDmaVideoFrame::new(vec![file], layout).unwrap()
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
