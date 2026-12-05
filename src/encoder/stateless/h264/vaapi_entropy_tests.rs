// Copyright 2024 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! CABAC and the 8x8 transform on VA-API: which the backend asks a driver for, by whether it
//! writes the PPS it codes with (driver-free), and a hardware test, ignored by default as the
//! crate's other VA-API tests are, that a High profile stream the driver writes codes CABAC
//! and that every slice of it parses under the PPS it states.

use std::io::Cursor;
use std::rc::Rc;

use libva::Display;
use libva::UsageHint;
use libva::VAEntrypoint::VAEntrypointEncSlice;
use libva::VAEntrypoint::VAEntrypointEncSliceLP;
use libva::VAProfile::VAProfileH264High;
use libva::VA_RT_FORMAT_YUV420;

use crate::backend::vaapi::encoder::query_packed_headers;
use crate::backend::vaapi::encoder::tests::TestFrameGenerator;
use crate::backend::vaapi::encoder::VaapiBackend;
use crate::backend::vaapi::surface_pool::PooledVaSurface;
use crate::backend::vaapi::surface_pool::VaSurfacePool;
use crate::codec::h264::parser::Nalu;
use crate::codec::h264::parser::NaluType;
use crate::codec::h264::parser::Parser;
use crate::codec::h264::parser::Profile;
use crate::decoder::FramePool;
use crate::encoder::h264::EncoderConfig;
use crate::encoder::simple_encode_loop;
use crate::encoder::stateless::h264::vaapi::vaapi_encoder_config;
use crate::encoder::stateless::h264::StatelessEncoder;
use crate::encoder::PredictionStructure;
use crate::encoder::RateControl;
use crate::encoder::Tunings;
use crate::BlockingMode;
use crate::FrameLayout;
use crate::PlaneLayout;
use crate::Resolution;

/// With packed headers the driver writes the PPS it codes with, so the 8x8 transform is asked
/// for; without, the predictor's in-band PPS would state it whether the driver coded it or not,
/// so it is not. CABAC is asked for either way.
#[test]
fn the_8x8_transform_needs_a_driver_written_pps() {
    let config = EncoderConfig { profile: Profile::High, ..Default::default() };
    let all = libva::VA_ENC_PACKED_HEADER_SEQUENCE
        | libva::VA_ENC_PACKED_HEADER_PICTURE
        | libva::VA_ENC_PACKED_HEADER_SLICE;

    let packed = vaapi_encoder_config(config.clone(), all);
    assert!(!packed.emit_parameter_sets);
    assert!(packed.cabac);
    assert!(packed.transform_8x8);

    let in_band = vaapi_encoder_config(config.clone(), libva::VA_ENC_PACKED_HEADER_NONE);
    assert!(in_band.emit_parameter_sets);
    assert!(in_band.cabac);
    assert!(!in_band.transform_8x8);

    // A caller's CAVLC stays CAVLC.
    let cavlc = vaapi_encoder_config(EncoderConfig { cabac: false, ..config }, all);
    assert!(!cavlc.cabac);
}

const WIDTH: usize = 320;
const HEIGHT: usize = 240;
const FRAMES: usize = 20;

/// A High profile stream at constant quality: the PPS the driver writes codes CABAC, and states
/// the 8x8 transform where the driver coded it (radeonsi on VCN 5, iHD); each of the frame's I
/// and P slices parses under it. With `CROS_CODECS_ENTROPY_TEST_OUT` set, the stream is written
/// there for a decoder to check.
#[test]
#[ignore]
fn a_high_profile_stream_codes_cabac() {
    let display = Display::open().expect("no VA display");
    let entrypoints = display.query_config_entrypoints(VAProfileH264High).unwrap();
    let low_power = !entrypoints.contains(&VAEntrypointEncSlice);
    let entrypoint = if low_power { VAEntrypointEncSliceLP } else { VAEntrypointEncSlice };
    let packed = query_packed_headers(&display, VAProfileH264High, entrypoint);

    let config = vaapi_encoder_config(
        EncoderConfig {
            profile: Profile::High,
            resolution: Resolution { width: WIDTH as u32, height: HEIGHT as u32 },
            pred_structure: PredictionStructure::LowDelay { limit: 1024 },
            initial_tunings: Tunings {
                rate_control: RateControl::ConstantQuality(26),
                framerate: 30,
                ..Default::default()
            },
            ..Default::default()
        },
        packed,
    );
    let frame_layout = FrameLayout {
        format: (b"NV12".into(), 0),
        size: config.resolution,
        planes: vec![
            PlaneLayout { buffer_index: 0, offset: 0, stride: WIDTH },
            PlaneLayout { buffer_index: 0, offset: WIDTH * HEIGHT, stride: WIDTH },
        ],
    };
    let backend = VaapiBackend::<(), PooledVaSurface<()>>::new_with_packed_headers(
        Rc::clone(&display),
        VAProfileH264High,
        frame_layout.format.0,
        frame_layout.size,
        libva::VA_RC_CQP,
        low_power,
        packed,
    )
    .unwrap();
    let mut encoder = StatelessEncoder::<PooledVaSurface<()>, _>::new_h264(
        backend,
        config,
        BlockingMode::Blocking,
    )
    .unwrap();

    let mut pool = VaSurfacePool::new(
        Rc::clone(&display),
        VA_RT_FORMAT_YUV420,
        Some(UsageHint::USAGE_HINT_ENCODER),
        frame_layout.size,
    );
    pool.add_frames(vec![(); 16]).unwrap();
    let mut frames =
        TestFrameGenerator::new(FRAMES as u64, display, pool, frame_layout).take(FRAMES);
    let mut bitstream = Vec::new();
    simple_encode_loop(&mut encoder, &mut frames, |coded| bitstream.extend(coded.bitstream))
        .unwrap();

    if let Some(path) = std::env::var_os("CROS_CODECS_ENTROPY_TEST_OUT") {
        std::fs::write(path, &bitstream).unwrap();
    }

    let mut parser = Parser::default();
    let mut cursor = Cursor::new(&bitstream[..]);
    let (mut ppses, mut slices) = (Vec::new(), 0usize);
    while let Ok(nalu) = Nalu::next(&mut cursor) {
        match nalu.header.type_ {
            NaluType::Sps => {
                parser.parse_sps(&nalu).unwrap();
            }
            NaluType::Pps => {
                let pps = parser.parse_pps(&nalu).unwrap();
                ppses.push((pps.entropy_coding_mode_flag, pps.transform_8x8_mode_flag));
            }
            NaluType::Slice | NaluType::SliceIdr => {
                parser.parse_slice_header(nalu).unwrap();
                slices += 1;
            }
            _ => {}
        }
    }
    eprintln!(
        "[entropy] packed headers {packed:#x}, low power {low_power}: PPS (cabac, 8x8) {ppses:?}, \
         {slices} slices"
    );
    assert!(!ppses.is_empty(), "the stream states no PPS");
    assert!(ppses.iter().all(|&(cabac, _)| cabac), "every PPS codes CABAC");
    assert_eq!(slices, FRAMES, "one coded slice per frame");
}
