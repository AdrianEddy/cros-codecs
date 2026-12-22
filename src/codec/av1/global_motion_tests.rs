// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! Global motion parameters (5.9.24 to 5.9.28): each is coded as its difference from that of the
//! frame named by primary_ref_frame, or without one from the identity, for every reference and
//! every parameter (setup_past_independence(), 6.8.2).

use super::GlobalMotionParams;
use super::ObuAction;
use super::ParsedObu;
use super::Parser;
use super::ReferenceFrameType;
use super::WarpModelType;
use crate::codec::av1::test_streams::low_overhead;
use crate::codec::av1::test_streams::Fields;
use crate::codec::av1::test_streams::Frame;
use crate::codec::av1::test_streams::Sequence;
use crate::codec::av1::test_streams::TestObu;

const IDENTITY: [i32; 6] = [0, 0, 1 << 16, 0, 0, 1 << 16];

/// is_global, is_rot_zoom
const ROTZOOM: [(usize, u32); 2] = [(1, 1), (1, 1)];
/// is_global, is_rot_zoom, is_translation
const AFFINE: [(usize, u32); 3] = [(1, 1), (1, 0), (1, 0)];

/// A parameter that is the one before: subexp_more_bits 0, subexp_bits 0.
const UNCHANGED: [(usize, u32); 2] = [(1, 0), (3, 0)];

fn decode(parser: &mut Parser, obu: TestObu) -> Option<GlobalMotionParams> {
    let data = low_overhead(&[obu]);
    let Ok(ObuAction::Process(obu)) = parser.read_obu(&data) else {
        panic!("an OBU of the operating point");
    };
    let ParsedObu::Frame(frame) = parser.parse_obu(obu).expect("a valid OBU") else {
        return None;
    };
    parser.ref_frame_update(&frame.header).expect("the reference update");
    Some(frame.header.global_motion_params)
}

/// What the header of an inter frame after a key frame says with `global_motion`.
fn global_motion(global_motion: Fields) -> GlobalMotionParams {
    let sequence = Sequence::default();
    let mut parser = Parser::default();
    decode(&mut parser, sequence.header());
    decode(&mut parser, sequence.frame(&Frame::shown_key()));
    let frame = Frame { global_motion, ..Frame::shown_inter() };
    decode(&mut parser, sequence.frame(&frame)).expect("the inter frame")
}

#[test]
fn every_reference_starts_from_the_identity() {
    // Every reference in turn, with parameters that differ from the identity by nothing.
    for reference in ReferenceFrameType::Last as usize..=ReferenceFrameType::AltRef as usize {
        for (model, gm_type) in
            [(&ROTZOOM[..], WarpModelType::RotZoom), (&AFFINE, WarpModelType::Affine)]
        {
            let coded = if gm_type == WarpModelType::RotZoom { 4 } else { 6 };
            let mut fields = vec![(1, 0); reference - 1];
            fields.extend(model);
            fields.extend(UNCHANGED.repeat(coded));
            fields.extend(vec![(1, 0); 7 - reference]);
            let motion = global_motion(fields);
            assert_eq!(motion.gm_type[reference], gm_type);
            assert_eq!(motion.gm_params[1..], [IDENTITY; 7], "{gm_type:?} for {reference}");
        }
    }
}

/// The largest differences end in subexp_final_bits, which count from mk: with 12-bit parameters,
/// of 8193 values, after ten subexp_more_bits and from 4096.
#[test]
fn the_largest_differences_count_from_the_ones_before_them() {
    // ns(4097) in 12 bits, up to 4094
    for (final_bits, alpha) in [(0, 2048), (1, -2049), (2, 2049), (4093, -4095), (4094, 4095)] {
        let mut fields = ROTZOOM.to_vec();
        fields.extend([(1, 1); 10]);
        fields.push((12, final_bits));
        fields.extend(UNCHANGED.repeat(3));
        fields.extend([(1, 0); 6]);
        let motion = global_motion(fields);
        // Parameter 2 has 15 fractional bits of 16, and parameter 5 is the same.
        let zoom = (alpha << 1) + (1 << 16);
        assert_eq!(motion.gm_params[1], [0, 0, zoom, 0, 0, zoom], "final bits {final_bits}");
        assert_eq!(motion.gm_params[2], IDENTITY);
    }
}
