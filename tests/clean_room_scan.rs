// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! Clean-room name scan for the fork's clean encoder modules (`01-clean-room.md` section 7,
//! `10-fork-changes.md` section 5.1).
//!
//! Scans every Rust source file in `src/encoder/plan.rs` and `src/encoder/headers/` (comments and
//! tests included) and fails on the excluded identifiers:
//! - `in_loop_filters` anywhere;
//! - `h264_level` and `h265_level` anywhere unless immediately followed by `(` (the clean
//!   `level::h264_level(..)` / `level::h265_level(..)` functions).

use std::fs;
use std::path::Path;
use std::path::PathBuf;

const FORBIDDEN_UNCONDITIONAL: &[&str] = &["in_loop_filters"];
const FORBIDDEN_UNLESS_CALL: &[&str] = &["h264_level", "h265_level"];

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn scan_text(path: &str, text: &str) -> Vec<String> {
    let mut violations = Vec::new();

    for (line_idx, line) in text.lines().enumerate() {
        let bytes = line.as_bytes();

        for &word in FORBIDDEN_UNCONDITIONAL {
            let mut start = 0;
            while let Some(pos) = line[start..].find(word) {
                let abs = start + pos;
                let before_ok = abs == 0 || !is_ident_byte(bytes[abs - 1]);
                let after = abs + word.len();
                let after_ok = after == bytes.len() || !is_ident_byte(bytes[after]);
                if before_ok && after_ok {
                    violations.push(format!("{path}:{}: forbidden token `{word}`", line_idx + 1));
                }
                start = abs + word.len();
            }
        }

        for &word in FORBIDDEN_UNLESS_CALL {
            let mut start = 0;
            while let Some(pos) = line[start..].find(word) {
                let abs = start + pos;
                let before_ok = abs == 0 || !is_ident_byte(bytes[abs - 1]);
                let after = abs + word.len();
                let after_ok = after == bytes.len() || !is_ident_byte(bytes[after]);
                if before_ok && after_ok {
                    let followed_by_paren = bytes.get(after) == Some(&b'(');
                    if !followed_by_paren {
                        violations.push(format!(
                            "{path}:{}: forbidden token `{word}` not followed by `(`",
                            line_idx + 1
                        ));
                    }
                }
                start = abs + word.len();
            }
        }
    }

    violations
}

fn collect_rs_files(path: &Path, out: &mut Vec<PathBuf>) {
    assert!(path.exists(), "listed clean-room scan path does not exist: {}", path.display());
    if path.is_file() {
        out.push(path.to_path_buf());
        return;
    }
    let mut entries: Vec<PathBuf> = fs::read_dir(path)
        .unwrap_or_else(|e| panic!("failed to read directory {}: {e}", path.display()))
        .map(|entry| entry.unwrap().path())
        .collect();
    entries.sort();
    for entry in entries {
        if entry.is_dir() {
            collect_rs_files(&entry, out);
        } else if entry.extension().and_then(|s| s.to_str()) == Some("rs") {
            out.push(entry);
        }
    }
}

#[test]
fn clean_room_name_scan_fork_encoder_modules() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let listed_paths = [
        manifest_dir.join("src/encoder/plan.rs"),
        manifest_dir.join("src/encoder/headers"),
    ];

    let mut files = Vec::new();
    for path in &listed_paths {
        collect_rs_files(path, &mut files);
    }
    assert!(
        files.len() >= 6,
        "expected plan.rs and encoder/headers/*.rs to be scanned, found {}",
        files.len()
    );

    let mut all_violations = Vec::new();
    for file in &files {
        let content = fs::read_to_string(file)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", file.display()));
        let rel = file.strip_prefix(manifest_dir).unwrap_or(file).display().to_string();
        all_violations.extend(scan_text(&rel, &content));
    }

    assert!(
        all_violations.is_empty(),
        "clean-room name scan failed:\n{}",
        all_violations.join("\n")
    );
}

#[test]
fn scanner_catches_excluded_forms_and_allows_function_calls() {
    assert!(!scan_text("t.rs", "use super::h264_level;").is_empty());
    assert!(!scan_text("t.rs", "use crate::encoder::h265_level;").is_empty());
    assert!(!scan_text("t.rs", "// see h264_level").is_empty());
    assert!(!scan_text("t.rs", "let x = in_loop_filters(10);").is_empty());
    assert!(!scan_text("t.rs", "// mentions in_loop_filters").is_empty());

    assert!(scan_text("t.rs", "let c = level::h264_level(&input, true);").is_empty());
    assert!(scan_text("t.rs", "pub fn h265_level(i: &LevelInput) {}").is_empty());
    assert!(scan_text("t.rs", "// calls h264_level(..) and h265_level(..)").is_empty());
}
