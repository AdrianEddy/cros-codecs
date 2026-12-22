// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! A picture that was output and that no reference picture set keeps any more is released: the
//! decoder holds no handle to it, so its frame can go back to the client's pool. A picture that a
//! set kept for the pictures after the current one (RefPicSetStFoll and RefPicSetLtFoll, 8.3.2)
//! was held until a later set overwrote its entry. Where few did, the pool ran empty for good:
//! RPS_E_qualcomm_5 stopped after 28 of its 300 pictures.
//!
//! The pictures are slice headers alone, behind the IDR picture `test-25fps.h265` starts with; the
//! host-only backend decodes nothing.

use std::rc::Rc;
use std::rc::Weak;

use crate::codec::h265::parser::NaluType;
use crate::codec::h265::parser::ShortTermRefPicSet;
use crate::codec::h265::parser::SliceHeader;
use crate::codec::h265::parser::SliceType;
use crate::codec::h265::synthesizer::Synthesizer;
use crate::decoder::stateless::h265::forget_stream_tests::new_decoder;
use crate::decoder::stateless::h265::ref_pic_set_tests::idr_picture;
use crate::decoder::stateless::h265::ref_pic_set_tests::parameter_sets;
use crate::decoder::stateless::host_backend::HostFrame;
use crate::decoder::stateless::host_backend::HostPicture;
use crate::decoder::stateless::DecodeError;
use crate::decoder::stateless::StatelessVideoDecoder;
use crate::decoder::DecodedHandle;
use crate::decoder::DecoderEvent;

/// What a picture's reference picture set keeps, all of it for the pictures after it.
#[derive(Clone, Copy)]
enum Keeps {
    Nothing,
    /// This many pictures right before it, as short-term references.
    ShortTerm(u8),
    /// This many pictures from the IDR picture on, as long-term references.
    LongTerm(u8),
}

/// The I slice, with no slice data, of the picture of order count `poc`.
fn slice(poc: u16, keeps: Keeps) -> Vec<u8> {
    let mut header = SliceHeader {
        first_slice_segment_in_pic_flag: true,
        type_: SliceType::I,
        pic_order_cnt_lsb: poc,
        ..Default::default()
    };
    match keeps {
        Keeps::Nothing => (),
        Keeps::ShortTerm(count) => {
            let mut rps = ShortTermRefPicSet { num_negative_pics: count, ..Default::default() };
            for i in 0..usize::from(count) {
                rps.delta_poc_s0[i] = -1 - i as i32;
            }
            header.short_term_ref_pic_set = rps;
        }
        Keeps::LongTerm(count) => {
            header.num_long_term_pics = count;
            for i in 0..usize::from(count) {
                header.poc_lsb_lt[i] = i as u32;
            }
        }
    }
    let pps = parameter_sets();
    let mut unit = Vec::new();
    let nalu = NaluType::TrailR;
    Synthesizer::<'_, SliceHeader, _>::synthesize(nalu, &header, &pps.sps, &pps, &mut unit, true)
        .expect("a slice header");
    unit
}

/// Decode the IDR picture, then a picture per entry of `kept`, each under its order count. The
/// pictures output, in order, and those of them the decoder still holds.
fn decode(kept: &[Keeps]) -> (Vec<u64>, Vec<u64>) {
    let pictures = kept.iter().enumerate().map(|(i, keeps)| vec![slice(i as u16 + 1, *keeps)]);
    let mut decoder = new_decoder();
    let mut output: Vec<(u64, Weak<HostPicture>)> = Vec::new();
    for (poc, units) in std::iter::once(idr_picture()).chain(pictures).enumerate() {
        for unit in units {
            let mut consumed = 0;
            while consumed < unit.len() {
                match decoder.decode(poc as u64, &unit[consumed..], &mut || Some(HostFrame)) {
                    Ok(n) => consumed += n,
                    Err(DecodeError::CheckEvents) => (),
                    Err(e) => panic!("picture {poc}: {e}"),
                }
                while let Some(event) = decoder.next_event() {
                    if let DecoderEvent::FrameReady(handle) = event {
                        output.push((handle.timestamp(), Rc::downgrade(&handle.picture)));
                    }
                }
            }
        }
    }
    let held = output.iter().filter(|(_, picture)| picture.strong_count() > 0);
    (output.iter().map(|(poc, _)| *poc).collect(), held.map(|(poc, _)| *poc).collect())
}

/// Pictures 0 to 2 are kept by `last`, picture 3's set, and by no set after it. Once the pictures
/// after them have them output, the decoder holds none of them.
fn assert_released(last: Keeps) {
    let mut kept = vec![Keeps::ShortTerm(1), Keeps::ShortTerm(2), last];
    // While a set keeps them, they are held: the ones it lists are found.
    let (_, held) = decode(&[&kept[..], &[last]].concat());
    assert!(held.contains(&1), "picture 1 is still a reference: {held:?}");

    kept.extend([Keeps::Nothing; 8]);
    let (output, held) = decode(&kept);
    assert!(output.starts_with(&[0, 1, 2]), "{output:?}");
    assert_eq!(held, [0; 0], "held after they were output, of {output:?}");
}

#[test]
fn a_short_term_reference_kept_for_later_pictures_is_released() {
    assert_released(Keeps::ShortTerm(3));
}

#[test]
fn a_long_term_reference_kept_for_later_pictures_is_released() {
    assert_released(Keeps::LongTerm(3));
}
