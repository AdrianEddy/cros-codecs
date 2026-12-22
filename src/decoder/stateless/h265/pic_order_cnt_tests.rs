// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! Picture order counts (H.265 8.3.1) and the short-term references counted from them (8.3.2),
//! through the decoder: one that leaves 32 bits refuses its picture, where the sum overflowed, and
//! the IDR picture after the refused one decodes. The most significant bits follow the wraps of
//! `slice_pic_order_cnt_lsb` at the `MaxPicOrderCntLsb` of the SPS the picture is coded under.
//!
//! The expected counts are worked out by hand from equations 8-1, 8-2 and 8-5. The slices are
//! headers alone, under the parameter sets of `test-25fps.h265` with the size of
//! `slice_pic_order_cnt_lsb` changed; the host-only backend decodes nothing.

use std::io::Cursor;
use std::rc::Rc;

use crate::codec::h265::parser::Nalu;
use crate::codec::h265::parser::NaluType;
use crate::codec::h265::parser::Parser;
use crate::codec::h265::parser::Pps;
use crate::codec::h265::parser::ShortTermRefPicSet;
use crate::codec::h265::parser::SliceHeader;
use crate::codec::h265::parser::SliceType;
use crate::codec::h265::parser::Sps;
use crate::codec::h265::synthesizer::Synthesizer;
use crate::decoder::stateless::h265::forget_stream_tests::new_decoder;
use crate::decoder::stateless::h265::forget_stream_tests::picture;
use crate::decoder::stateless::h265::forget_stream_tests::Decoder;
use crate::decoder::stateless::h265::forget_stream_tests::VIDEO;
use crate::decoder::stateless::host_backend::HostFrame;
use crate::decoder::stateless::DecodeError;
use crate::decoder::stateless::StatelessVideoDecoder;
use crate::decoder::DecodedHandle;
use crate::decoder::DecoderEvent;

/// The first and last `PicOrderCntMsb` of 32 bits, where `slice_pic_order_cnt_lsb` has 8.
const FIRST_MSB: i32 = i32::MIN;
const LAST_MSB: i32 = i32::MAX - 255;

/// The stream's SPS and PPS as number `id`, `slice_pic_order_cnt_lsb` having `lsb_bits` bits.
fn parameter_sets(id: u8, lsb_bits: u8) -> Rc<Pps> {
    let mut parser = Parser::default();
    for unit in picture(VIDEO, 0, &[]) {
        let nalu = Nalu::next(&mut Cursor::new(&unit[..])).expect("a NAL unit");
        match nalu.header.type_ {
            NaluType::SpsNut => drop(parser.parse_sps(&nalu).expect("the SPS")),
            NaluType::PpsNut => drop(parser.parse_pps(&nalu).expect("the PPS")),
            _ => (),
        }
    }
    let mut pps = Pps::clone(parser.get_pps(0).expect("PPS 0"));
    let mut sps = Sps::clone(&pps.sps);
    sps.seq_parameter_set_id = id;
    sps.log2_max_pic_order_cnt_lsb_minus4 = lsb_bits - 4;
    pps.pic_parameter_set_id = id;
    pps.seq_parameter_set_id = id;
    pps.sps = Rc::new(sps);
    Rc::new(pps)
}

/// A slice header of `slice_pic_order_cnt_lsb` `lsb` that states no reference.
fn header(lsb: u16) -> SliceHeader {
    SliceHeader {
        first_slice_segment_in_pic_flag: true,
        type_: SliceType::I,
        pic_order_cnt_lsb: lsb,
        ..Default::default()
    }
}

/// A decoder and the timestamps of the pictures it has output.
struct Stream {
    decoder: Decoder,
    pictures: Vec<u64>,
}

impl Stream {
    /// A decoder that was sent `parameter_sets`, in order.
    fn new(parameter_sets: &[&Rc<Pps>]) -> Self {
        let mut stream = Self { decoder: new_decoder(), pictures: Vec::new() };
        for pps in parameter_sets {
            let (mut sps_unit, mut pps_unit) = (Vec::new(), Vec::new());
            Synthesizer::<'_, Sps, _>::synthesize(&pps.sps, &mut sps_unit, true).expect("an SPS");
            Synthesizer::<'_, Pps, _>::synthesize(pps, &mut pps_unit, true).expect("a PPS");
            stream.feed(0, &sps_unit).expect("the SPS");
            stream.feed(0, &pps_unit).expect("the PPS");
        }
        stream
    }

    /// Decode one NAL unit, taking the events it waits for.
    fn feed(&mut self, timestamp: u64, unit: &[u8]) -> Result<(), DecodeError> {
        loop {
            let decoded = self.decoder.decode(timestamp, unit, &mut || Some(HostFrame));
            while let Some(event) = self.decoder.next_event() {
                if let DecoderEvent::FrameReady(handle) = event {
                    self.pictures.push(handle.timestamp());
                }
            }
            match decoded {
                Err(DecodeError::CheckEvents) => (),
                decoded => return decoded.map(drop),
            }
        }
    }

    /// Decode the picture of the slice `header` under `pps`: its picture order count, or why it
    /// was refused.
    fn decode(
        &mut self,
        timestamp: u64,
        type_: NaluType,
        header: &SliceHeader,
        pps: &Pps,
    ) -> Result<i32, String> {
        let header =
            SliceHeader { pic_parameter_set_id: pps.pic_parameter_set_id, ..header.clone() };
        let mut unit = Vec::new();
        Synthesizer::<'_, SliceHeader, _>::synthesize(
            type_, &header, &pps.sps, pps, &mut unit, true,
        )
        .expect("a slice header");
        self.feed(timestamp, &unit).map_err(|e| e.to_string())?;
        let current = self.decoder.codec.current_pic.as_ref().expect("a current picture");
        Ok(current.pic.pic_order_cnt_val)
    }
}

/// The picture order count of the TRAIL_R picture of the slice `header`, or why it was refused.
/// The picture before it has the `PicOrderCntMsb` and `slice_pic_order_cnt_lsb` of `previous`;
/// both decode, and the IDR picture after, unless refused, does too.
fn count_after(previous: (i32, i32), header: &SliceHeader) -> Result<i32, String> {
    let pps = parameter_sets(0, 8);
    let mut stream = Stream::new(&[&pps]);
    let idr = self::header(0);
    stream.decode(0, NaluType::IdrWRadl, &idr, &pps).expect("the IDR picture");
    // A stream takes 2^31 / 128 pictures to count here.
    let current = &mut stream.decoder.codec.current_pic.as_mut().expect("the IDR picture").pic;
    current.pic_order_cnt_msb = previous.0;
    current.slice_pic_order_cnt_lsb = previous.1;
    current.pic_order_cnt_val = previous.0 + previous.1;

    let count = stream.decode(1, NaluType::TrailR, header, &pps);
    stream.decode(2, NaluType::IdrWRadl, &idr, &pps).expect("the IDR picture after it");
    stream.decoder.flush().expect("the flush");
    while let Some(event) = stream.decoder.next_event() {
        if let DecoderEvent::FrameReady(handle) = event {
            stream.pictures.push(handle.timestamp());
        }
    }
    stream.pictures.sort();
    assert_eq!(stream.pictures, if count.is_ok() { vec![0, 1, 2] } else { vec![0, 2] });
    count
}

fn assert_refused(count: Result<i32, String>, why: &str) {
    let refusal = count.expect_err("a refusal");
    assert!(refusal.contains(why) && refusal.contains("out of range"), "{refusal}");
}

/// Equation 8-1 adds `MaxPicOrderCntLsb` where the low bits wrap.
#[test]
fn a_count_that_wraps_above_32_bits_is_refused() {
    // The last counts that fit.
    assert_eq!(count_after((LAST_MSB - 256, 255), &header(0)), Ok(LAST_MSB));
    assert_eq!(count_after((LAST_MSB, 200), &header(255)), Ok(i32::MAX));
    assert_refused(count_after((LAST_MSB, 255), &header(0)), "PicOrderCntMsb 2147483648 ");
}

/// Equation 8-1 subtracts `MaxPicOrderCntLsb` where the low bits wrap back.
#[test]
fn a_count_that_wraps_below_32_bits_is_refused() {
    // The first counts that fit.
    assert_eq!(count_after((FIRST_MSB + 256, 0), &header(255)), Ok(FIRST_MSB + 255));
    assert_eq!(count_after((FIRST_MSB, 5), &header(0)), Ok(i32::MIN));
    assert_refused(count_after((FIRST_MSB, 0), &header(255)), "PicOrderCntMsb -2147483904 ");
}

/// Equation 8-2 leaves 32 bits by itself where `PicOrderCntMsb` is no multiple of
/// `MaxPicOrderCntLsb`: a malformed stream that goes from one SPS to another between IRAP
/// pictures counted it in smaller steps.
#[test]
fn low_bits_that_take_a_count_above_32_bits_are_refused() {
    let msb = i32::MAX - 15;
    assert_eq!(count_after((msb, 10), &header(15)), Ok(i32::MAX));
    assert_refused(count_after((msb, 10), &header(16)), "PicOrderCntVal 2147483648 ");
}

/// Equation 8-5 adds each `DeltaPocS0` and `DeltaPocS1` to `PicOrderCntVal`, whether the current
/// picture uses the reference or only the pictures after it do.
#[test]
fn a_short_term_reference_out_of_range_is_refused() {
    let with_reference = |lsb: u16, delta: i32, used: bool| {
        let mut rps = ShortTermRefPicSet::default();
        if delta < 0 {
            rps.num_negative_pics = 1;
            rps.delta_poc_s0[0] = delta;
            rps.used_by_curr_pic_s0[0] = used;
        } else {
            rps.num_positive_pics = 1;
            rps.delta_poc_s1[0] = delta;
            rps.used_by_curr_pic_s1[0] = used;
        }
        SliceHeader { short_term_ref_pic_set: rps, ..header(lsb) }
    };
    for used in [true, false] {
        // The picture counts one less than the last count, then one more than the first.
        let before_last = |delta| count_after((LAST_MSB, 200), &with_reference(254, delta, used));
        assert_eq!(before_last(1), Ok(i32::MAX - 1));
        assert_refused(before_last(2), "short-term reference POC 2147483648 ");
        assert_refused(before_last(1 << 15), "short-term reference POC ");

        let after_first = |delta| count_after((FIRST_MSB, 0), &with_reference(1, delta, used));
        assert_eq!(after_first(-1), Ok(i32::MIN + 1));
        assert_refused(after_first(-2), "short-term reference POC -2147483649 ");
        assert_refused(after_first(-(1 << 15)), "short-term reference POC ");
    }
}

/// `MaxPicOrderCntLsb` is that of the SPS a picture is coded under, not of the last SPS received.
#[test]
fn a_count_wraps_at_the_size_its_own_sps_states() {
    let (own, other) = (parameter_sets(0, 8), parameter_sets(1, 4));
    let mut stream = Stream::new(&[&own, &other]);
    assert_eq!(stream.decode(0, NaluType::IdrWRadl, &header(0), &own), Ok(0));
    for (lsb, count) in [(100, 100), (200, 200), (10, 266), (255, 255), (0, 256)] {
        assert_eq!(stream.decode(1, NaluType::TrailR, &header(lsb), &own), Ok(count));
    }
}
