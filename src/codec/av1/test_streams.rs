// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! AV1 streams for the tests, written bit by bit after the syntax tables of section 5 of the
//! specification, not through the crate's synthesizer: frames of 64 x 64 a tile that use no coding
//! tool, whose tiles hold bytes nobody decodes.

use crate::bitstream_utils::BitWriter;

/// Syntax elements in order, each `(bits, value)`.
pub(crate) type Fields = Vec<(usize, u32)>;

pub(crate) const KEY_FRAME: u32 = 0;
pub(crate) const INTER_FRAME: u32 = 1;
pub(crate) const INTRA_ONLY_FRAME: u32 = 2;

pub(crate) const PRIMARY_REF_NONE: u32 = 7;

/// How long a sequence with a decoder model says its times are: the longest f(n) there is.
pub(crate) const TIME_BITS: usize = 32;

/// `fields` MSB first, the last byte completed with zero bits.
fn bits(fields: &[(usize, u32)]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut w = BitWriter::new(&mut out);
    for &(bits, value) in fields {
        w.write_f(bits, value).unwrap();
    }
    w.flush().unwrap();
    drop(w);
    out
}

fn leb128(mut value: usize) -> Vec<u8> {
    let mut out = Vec::new();
    while value >= 0x80 {
        out.push(value as u8 | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
    out
}

#[derive(Clone)]
pub(crate) struct TestObu {
    obu_type: u8,
    /// temporal_id and spatial_id
    layer: Option<(u8, u8)>,
    /// Whether obu_reserved_1bit and extension_header_reserved_3bits are set.
    reserved_bits: bool,
    payload: Vec<u8>,
}

impl TestObu {
    fn new(obu_type: u8, payload: Vec<u8>) -> Self {
        Self { obu_type, layer: None, reserved_bits: false, payload }
    }

    pub(crate) fn temporal_delimiter() -> Self {
        Self::new(2, vec![])
    }

    pub(crate) fn padding(len: usize) -> Self {
        let mut payload = vec![0x55; len - 1];
        payload.push(0x80);
        Self::new(15, payload)
    }

    pub(crate) fn in_layer(self, temporal_id: u8, spatial_id: u8) -> Self {
        Self { layer: Some((temporal_id, spatial_id)), ..self }
    }

    pub(crate) fn with_reserved_bits(self) -> Self {
        Self { reserved_bits: true, ..self }
    }

    fn header(&self, has_size_field: bool) -> Vec<u8> {
        let (reserved_1bit, reserved_3bits) = if self.reserved_bits { (1, 7) } else { (0, 0) };
        let first = self.obu_type << 3 | u8::from(self.layer.is_some()) << 2;
        let mut header = vec![first | u8::from(has_size_field) << 1 | reserved_1bit];
        header.extend(
            self.layer.map(|(temporal_id, spatial_id)| {
                temporal_id << 5 | spatial_id << 3 | reserved_3bits
            }),
        );
        header
    }

    /// open_bitstream_unit() with its size (5.3.1).
    pub(crate) fn sized(&self) -> Vec<u8> {
        [self.header(true), leb128(self.payload.len()), self.payload.clone()].concat()
    }

    /// obu_length and open_bitstream_unit() without a size (Annex B).
    fn length_delimited(&self) -> Vec<u8> {
        let obu = [self.header(false), self.payload.clone()].concat();
        [leb128(obu.len()), obu].concat()
    }
}

/// `obus` in the low-overhead format (5.2).
pub(crate) fn low_overhead(obus: &[TestObu]) -> Vec<u8> {
    obus.iter().flat_map(TestObu::sized).collect()
}

/// A temporal unit of `frame_units` in the length-delimited format (Annex B), with its size.
pub(crate) fn length_delimited(frame_units: &[&[TestObu]]) -> Vec<u8> {
    let units: Vec<u8> = frame_units
        .iter()
        .flat_map(|obus| {
            let obus: Vec<u8> = obus.iter().flat_map(TestObu::length_delimited).collect();
            [leb128(obus.len()), obus].concat()
        })
        .collect();
    [leb128(units.len()), units].concat()
}

#[derive(Clone, Default)]
pub(crate) struct Sequence {
    /// timing_info(), by equal_picture_interval, with a decoder model whose times take
    /// [`TIME_BITS`] each.
    pub timing: Option<bool>,
    /// The low_delay_mode_flag of operating_parameters_info(), which a decoder model brings.
    pub low_delay: bool,
    /// operating_point_idc of each operating point. Empty: the one of a stream without layers.
    pub operating_points: Vec<u32>,
    /// delta_frame_id_length_minus_2 and additional_frame_id_length_minus_1
    pub frame_ids: Option<(usize, usize)>,
    pub order_hint_bits: usize,
    /// Two tiles side by side, where a frame has one otherwise.
    pub two_tiles: bool,
    /// color_primaries, transfer_characteristics and matrix_coefficients
    pub color_description: Option<[u32; 3]>,
}

/// What a frame header says. The default is a hidden key frame that refreshes no slot.
#[derive(Clone, Default)]
pub(crate) struct Frame {
    pub frame_type: u32,
    pub show_frame: bool,
    /// Its width and height, by frame_size_override_flag. None: the largest of the sequence.
    pub size: Option<(u32, u32)>,
    /// render_width and render_height. None: the frame's size.
    pub render_size: Option<(u32, u32)>,
    pub frame_presentation_time: u32,
    pub id: u32,
    pub order_hint: u32,
    pub primary_ref_frame: u32,
    /// Of each operating point the frame is in.
    pub buffer_removal_times: Vec<u32>,
    /// Not of a shown key frame, which refreshes every slot.
    pub refresh_frame_flags: u32,
    /// The slot each reference is in.
    pub ref_frame_idx: [u32; 7],
    /// The id of the frame in each of those.
    pub ref_ids: [u32; 7],
    /// From the first is_global on. Empty: every reference's is the identity.
    pub global_motion: Fields,
}

impl Frame {
    pub(crate) fn shown_key() -> Self {
        Self { show_frame: true, ..Default::default() }
    }

    /// A shown frame predicted from slot 0 that depends on no other header.
    pub(crate) fn shown_inter() -> Self {
        Self {
            frame_type: INTER_FRAME,
            show_frame: true,
            primary_ref_frame: PRIMARY_REF_NONE,
            ..Default::default()
        }
    }
}

impl Sequence {
    fn id_bits(&self) -> usize {
        self.frame_ids.map_or(0, |(delta, additional)| delta + additional + 3)
    }

    /// Whether temporal_point_info() is in the headers of the frames shown.
    fn has_presentation_times(&self) -> bool {
        self.timing == Some(false)
    }

    pub(crate) fn header(&self) -> TestObu {
        let mut f: Fields = vec![
            (3, 0), // seq_profile
            (1, 0), // still_picture
            (1, 0), // reduced_still_picture_header
            (1, self.timing.is_some().into()),
        ];
        if let Some(equal_picture_interval) = self.timing {
            f.extend([
                (32, 0x8000_0001), // num_units_in_display_tick
                (32, 0xffff_fffe), // time_scale
                (1, equal_picture_interval.into()),
            ]);
            if equal_picture_interval {
                f.push((1, 1)); // num_ticks_per_picture_minus_1: uvlc() of 0
            }
            f.extend([
                (1, 1),                    // decoder_model_info_present_flag
                (5, TIME_BITS as u32 - 1), // buffer_delay_length_minus_1
                (32, 0x9abc_def0),         // num_units_in_decoding_tick
                (5, TIME_BITS as u32 - 1), // buffer_removal_time_length_minus_1
                (5, TIME_BITS as u32 - 1), // frame_presentation_time_length_minus_1
            ]);
        }
        let operating_points =
            if self.operating_points.is_empty() { &[0][..] } else { &self.operating_points };
        f.push((1, 0)); // initial_display_delay_present_flag
        f.push((5, operating_points.len() as u32 - 1));
        for &idc in operating_points {
            f.extend([(12, idc), (5, 0)]); // operating_point_idc, seq_level_idx
            if self.timing.is_some() {
                f.extend([
                    (1, 1),                     // decoder_model_present_for_this_op
                    (TIME_BITS, 0xdead_beef),   // decoder_buffer_delay
                    (TIME_BITS, 0xfeed_f00d),   // encoder_buffer_delay
                    (1, self.low_delay.into()), // low_delay_mode_flag
                ]);
            }
        }
        f.extend([
            (4, 15), // frame_width_bits_minus_1
            (4, 15), // frame_height_bits_minus_1
            (16, if self.two_tiles { 127 } else { 63 }),
            (16, 63),
            (1, self.frame_ids.is_some().into()),
        ]);
        if let Some((delta, additional)) = self.frame_ids {
            f.extend([(4, delta as u32), (3, additional as u32)]);
        }
        f.extend([
            (3, 0), // use_128x128_superblock, enable_filter_intra, enable_intra_edge_filter
            (4, 0), // enable_{interintra_compound,masked_compound,warped_motion,dual_filter}
            (1, (self.order_hint_bits > 0).into()),
        ]);
        if self.order_hint_bits > 0 {
            f.push((2, 0)); // enable_jnt_comp, enable_ref_frame_mvs
        }
        f.push((2, 0)); // seq_choose_screen_content_tools, seq_force_screen_content_tools
        if self.order_hint_bits > 0 {
            f.push((3, self.order_hint_bits as u32 - 1));
        }
        f.extend([
            (3, 0), // enable_superres, enable_cdef, enable_restoration
            (2, 0), // high_bitdepth, mono_chrome
            (1, self.color_description.is_some().into()),
        ]);
        f.extend(self.color_description.iter().flatten().map(|&code| (8, code)));
        f.extend([
            (1, 0), // color_range
            (2, 0), // chroma_sample_position
            (2, 0), // separate_uv_delta_q, film_grain_params_present
            (1, 1), // trailing_one_bit
        ]);
        TestObu::new(1, bits(&f))
    }

    /// uncompressed_header() (5.9.2) of a frame that is decoded.
    fn uncompressed_header(&self, frame: &Frame) -> Fields {
        let intra = matches!(frame.frame_type, KEY_FRAME | INTRA_ONLY_FRAME);
        let shown_key = frame.frame_type == KEY_FRAME && frame.show_frame;
        let mut f: Fields = vec![
            (1, 0), // show_existing_frame
            (2, frame.frame_type),
            (1, frame.show_frame.into()),
        ];
        if frame.show_frame && self.has_presentation_times() {
            f.push((TIME_BITS, frame.frame_presentation_time));
        }
        if !frame.show_frame {
            f.push((1, 1)); // showable_frame
        }
        if !shown_key {
            f.push((1, 0)); // error_resilient_mode
        }
        f.push((1, 1)); // disable_cdf_update
        if self.frame_ids.is_some() {
            f.push((self.id_bits(), frame.id));
        }
        f.push((1, frame.size.is_some().into())); // frame_size_override_flag
        f.push((self.order_hint_bits, frame.order_hint));
        if !intra {
            f.push((3, frame.primary_ref_frame));
        }
        if self.timing.is_some() {
            f.push((1, (!frame.buffer_removal_times.is_empty()).into()));
            f.extend(frame.buffer_removal_times.iter().map(|&time| (TIME_BITS, time)));
        }
        if !shown_key {
            f.push((8, frame.refresh_frame_flags));
        }
        // frame_size() and render_size()
        let mut size: Fields = vec![];
        if let Some((width, height)) = frame.size {
            size.extend([(16, width - 1), (16, height - 1)]);
        }
        size.push((1, frame.render_size.is_some().into())); // render_and_frame_size_different
        if let Some((width, height)) = frame.render_size {
            size.extend([(16, width - 1), (16, height - 1)]);
        }
        if intra {
            f.extend(size);
        } else {
            if self.order_hint_bits > 0 {
                f.push((1, 0)); // frame_refs_short_signaling
            }
            for (&slot, &ref_id) in frame.ref_frame_idx.iter().zip(&frame.ref_ids) {
                f.push((3, slot));
                if let Some((delta, _)) = self.frame_ids {
                    let ids = 1 << self.id_bits();
                    f.push((delta + 2, (frame.id + ids - ref_id - 1) % ids));
                }
            }
            if frame.size.is_some() {
                f.push((7, 0)); // found_ref
            }
            f.extend(size);
            f.extend([
                (1, 0), // allow_high_precision_mv
                (1, 1), // is_filter_switchable
                (1, 0), // is_motion_mode_switchable
            ]);
        }
        f.push((1, 1)); // uniform_tile_spacing_flag
        if self.two_tiles {
            f.extend([
                (1, 1), // increment_tile_cols_log2
                (1, 0), // context_update_tile_id
                (2, 0), // tile_size_bytes_minus_1
            ]);
        }
        f.extend([
            (8, 100), // base_q_idx
            (3, 0),   // no delta: DeltaQYDc, DeltaQUDc, DeltaQUAc
            (1, 0),   // using_qmatrix
            (1, 0),   // segmentation_enabled
            (1, 0),   // delta_q_present
            (12, 0),  // loop_filter_level
            (3, 0),   // loop_filter_sharpness
            (1, 0),   // loop_filter_delta_enabled
            (1, 0),   // tx_mode_select
        ]);
        if !intra {
            f.push((1, 0)); // reference_select
        }
        f.push((1, 0)); // reduced_tx_set
        if !intra {
            match frame.global_motion.is_empty() {
                true => f.push((7, 0)), // is_global
                false => f.extend(&frame.global_motion),
            }
        }
        f
    }

    /// A frame OBU: the frame's header and its tiles, or, of two tiles, those `tiles` names.
    pub(crate) fn frame_of(&self, frame: &Frame, tiles: std::ops::RangeInclusive<u32>) -> TestObu {
        let mut payload = bits(&self.uncompressed_header(frame));
        payload.extend(self.tile_group_of(tiles).payload);
        TestObu::new(6, payload)
    }

    pub(crate) fn frame(&self, frame: &Frame) -> TestObu {
        self.frame_of(frame, 0..=self.two_tiles.into())
    }

    /// A frame header OBU, whose tiles come in OBUs of their own.
    pub(crate) fn frame_header(&self, frame: &Frame) -> TestObu {
        let mut f = self.uncompressed_header(frame);
        f.push((1, 1)); // trailing_one_bit
        TestObu::new(3, bits(&f))
    }

    pub(crate) fn tile_group_of(&self, tiles: std::ops::RangeInclusive<u32>) -> TestObu {
        const TILE: [u8; 5] = [0xa5; 5];
        let mut payload = match self.two_tiles {
            // tile_start_and_end_present_flag, tg_start, tg_end
            true => bits(&[(1, 1), (1, *tiles.start()), (1, *tiles.end())]),
            false => vec![],
        };
        for tile in tiles.clone() {
            if tile != *tiles.end() {
                payload.push(TILE.len() as u8 - 1); // tile_size_minus_1
            }
            payload.extend(TILE);
        }
        TestObu::new(4, payload)
    }

    /// A frame header OBU that shows the frame in `slot`, whose id is `display_frame_id`.
    pub(crate) fn show_existing_frame(
        &self,
        slot: u32,
        display_frame_id: u32,
        frame_presentation_time: u32,
    ) -> TestObu {
        let mut f: Fields = vec![(1, 1), (3, slot)];
        if self.has_presentation_times() {
            f.push((TIME_BITS, frame_presentation_time));
        }
        f.push((self.id_bits(), display_frame_id));
        f.push((1, 1)); // trailing_one_bit
        TestObu::new(3, bits(&f))
    }
}
