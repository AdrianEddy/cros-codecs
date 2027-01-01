// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! H.264 streams of frames and fields for the tests, written bit by bit: headers as the standard
//! has them, and no macroblocks worth decoding.

use crate::codec::h264::picture::Field;
use crate::codec::output_order::OutputOrder;
use crate::decoder::stateless::h264::H264;
use crate::decoder::stateless::host_backend::HostBackend;
use crate::decoder::stateless::host_backend::HostFrame;
use crate::decoder::stateless::DecodeError;
use crate::decoder::stateless::StatelessDecoder;
use crate::decoder::stateless::StatelessVideoDecoder;
use crate::decoder::BlockingMode;
use crate::decoder::DecodedHandle;
use crate::decoder::DecoderEvent;

#[derive(Default)]
pub(super) struct Bits(Vec<bool>);

impl Bits {
    pub(super) fn u(mut self, bits: u32, value: u32) -> Self {
        self.0.extend((0..bits).rev().map(|i| value >> i & 1 == 1));
        self
    }

    pub(super) fn ue(self, value: u32) -> Self {
        let bits = (value + 1).ilog2();
        self.u(bits, 0).u(bits + 1, value + 1)
    }

    /// The NAL unit of this header byte, its payload closed by the stop bit.
    pub(super) fn nal(mut self, header: u8) -> Vec<u8> {
        self.0.push(true);
        let mut nal = vec![0, 0, 0, 1, header];
        let mut zeros = 0;
        for bits in self.0.chunks(8) {
            let bits = bits.iter().enumerate();
            let byte = bits.fold(0, |byte, (i, &bit)| byte | u8::from(bit) << (7 - i));
            if zeros == 2 && byte <= 3 {
                nal.push(3);
                zeros = 0;
            }
            nal.push(byte);
            zeros = if byte == 0 { zeros + 1 } else { 0 };
        }
        nal
    }
}

/// `MaxFrameNum`.
pub(super) const MAX_FRAME_NUM: u32 = 256;

/// An SPS of Main profile for fields and frames, and its PPS. pic_order_cnt_lsb has 16 bits.
pub(super) fn parameter_sets(refs: u32, reorder: u32, buffering: u32, gaps: bool) -> Vec<u8> {
    let sps = Bits::default().u(8, 77).u(8, 0).u(8, 30).ue(0).ue(4).ue(0).ue(12).ue(refs);
    // 64x64, frame_mbs_only_flag 0, direct_8x8_inference_flag 1, a VUI of nothing but the
    // bitstream restrictions.
    let sps = sps.u(1, gaps.into()).ue(3).ue(1).u(1, 0).u(1, 0).u(1, 1).u(1, 0).u(1, 1).u(8, 0);
    let sps = sps.u(1, 1).u(1, 1).ue(0).ue(0).ue(10).ue(10).ue(reorder).ue(buffering);
    let pps = Bits::default().ue(0).ue(0).u(2, 0).ue(0).ue(0).ue(0).u(3, 0).ue(0).ue(0).ue(0);
    [sps.nal(0x67), pps.u(3, 0).nal(0x68)].concat()
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Shape {
    Frame,
    Top,
    Bottom,
}

impl Shape {
    pub(super) fn opposite(self) -> Self {
        match self {
            Self::Frame => Self::Frame,
            Self::Top => Self::Bottom,
            Self::Bottom => Self::Top,
        }
    }
}

/// Of what type the slice is, and how many references its lists have.
#[derive(Clone, Copy, Debug)]
pub(super) enum Slice {
    I,
    P(u32),
    B(u32, u32),
}

#[derive(Clone, Debug)]
pub(super) struct Coded {
    pub(super) shape: Shape,
    pub(super) reference: bool,
    pub(super) idr: bool,
    /// `long_term_reference_flag` of an IDR picture.
    pub(super) long_term: bool,
    /// Memory management control operation 5.
    pub(super) resets: bool,
    /// `no_output_of_prior_pics_flag`.
    pub(super) discards: bool,
    pub(super) frame_num: u32,
    /// How many values of frame_num were left out before it.
    pub(super) gap: u32,
    pub(super) lsb: u32,
    /// Its order count after its decoding, which is `lsb` but for operation 5.
    pub(super) count: i32,
    /// Whether it completes the pair of the field before it.
    pub(super) second: bool,
    pub(super) slice: Slice,
    /// A command that modifies list 0: `modification_of_pic_nums_idc` and its operand.
    pub(super) command: Option<[u32; 2]>,
    /// The other memory management control operations, each with its operands.
    pub(super) operations: Vec<Vec<u32>>,
}

impl Coded {
    pub(super) fn new(shape: Shape, reference: bool, frame_num: u32, lsb: u32) -> Self {
        Self {
            shape,
            reference,
            idr: false,
            long_term: false,
            resets: false,
            discards: false,
            frame_num,
            gap: 0,
            lsb,
            count: lsb as i32,
            second: false,
            slice: Slice::I,
            command: None,
            operations: Vec::new(),
        }
    }

    pub(super) fn idr(shape: Shape) -> Self {
        Self { idr: true, ..Self::new(shape, true, 0, 0) }
    }

    pub(super) fn with(self, slice: Slice) -> Self {
        Self { slice, ..self }
    }

    pub(super) fn unit(&self) -> Vec<u8> {
        let slice_type = match self.slice {
            Slice::P(_) => 5,
            Slice::B(..) => 6,
            Slice::I => 7,
        };
        let mut bits = Bits::default().ue(0).ue(slice_type).ue(0);
        bits = bits.u(MAX_FRAME_NUM.ilog2(), self.frame_num);
        bits = match self.shape {
            Shape::Frame => bits.u(1, 0),
            field => bits.u(1, 1).u(1, u32::from(field == Shape::Bottom)),
        };
        if self.idr {
            bits = bits.ue(0);
        }
        bits = bits.u(16, self.lsb);
        bits = match self.slice {
            Slice::I => bits,
            Slice::P(active) => bits.u(1, 1).ue(active - 1),
            Slice::B(l0, l1) => bits.u(1, 1).u(1, 1).ue(l0 - 1).ue(l1 - 1),
        };
        bits = match (self.slice, self.command) {
            (Slice::I, _) => bits,
            (_, Some([idc, operand])) => bits.u(1, 1).ue(idc).ue(operand).ue(3),
            (_, None) => bits.u(1, 0),
        };
        if let Slice::B(..) = self.slice {
            bits = bits.u(1, 0);
        }
        if self.idr {
            bits = bits.u(1, self.discards.into()).u(1, self.long_term.into());
        } else if self.reference {
            let mut operations = self.operations.concat();
            operations.extend(self.resets.then_some(5));
            bits = bits.u(1, u32::from(!operations.is_empty()));
            if !operations.is_empty() {
                bits = operations.into_iter().chain([0]).fold(bits, Bits::ue);
            }
        }
        let header = if self.idr { 0x65 } else { u8::from(self.reference) << 6 | 1 };
        bits.ue(0).u(16, 0xa5a5).nal(header)
    }
}

/// A decoder that is given pictures one by one. A picture's time is its number in the stream.
pub(super) struct Player {
    pub(super) decoder: StatelessDecoder<H264, HostBackend>,
    /// The pictures that came out, by the time of their first field, each with its only field
    /// where it has one only.
    pub(super) shown: Vec<(usize, Option<Field>)>,
}

impl Player {
    pub(super) fn new(backend: HostBackend, sets: &[u8]) -> Self {
        let decoder = StatelessDecoder::new(backend, BlockingMode::Blocking).unwrap();
        let mut player = Self { decoder, shown: Vec::new() };
        player.feed(0, sets).unwrap();
        player
    }

    fn take(&mut self) {
        while let Some(event) = self.decoder.next_event() {
            if let DecoderEvent::FrameReady(handle) = event {
                self.shown.push((handle.picture.decoded_at as usize, handle.only_field()));
            }
        }
    }

    /// Decode `units`, and answer the first error. The unit that has one is passed over.
    pub(super) fn feed(&mut self, time: usize, units: &[u8]) -> Result<(), DecodeError> {
        let mut result = Ok(());
        for unit in split(units) {
            loop {
                let decoded = self.decoder.decode(time as u64, unit, &mut || Some(HostFrame));
                self.take();
                match decoded {
                    Err(DecodeError::CheckEvents) => continue,
                    Err(e) => result = result.and(Err(e)),
                    Ok(_) => (),
                }
                break;
            }
        }
        result
    }

    /// Decode the picture and end its access unit.
    pub(super) fn decode(&mut self, time: usize, pic: &Coded) -> Result<(), DecodeError> {
        let decoded = self.feed(time, &pic.unit());
        let finished = self.decoder.finish_access_unit();
        self.take();
        decoded.and(finished)
    }

    pub(super) fn set_order(&mut self, order: OutputOrder) {
        self.decoder.set_output_order(order);
    }

    pub(super) fn flush(&mut self) {
        self.decoder.flush().unwrap();
        self.take();
    }

    /// The fields that the slices of the picture at `time` named as references, each by the time
    /// of the surface it lies in and its parity.
    pub(super) fn references(&self, time: usize) -> Option<Vec<(usize, Field)>> {
        let slices = self.decoder.backend.slices.borrow();
        slices.iter().find(|slice| slice.0 == time as u64).map(|slice| slice.1.clone())
    }
}

/// The NAL units of `units`, each with its start code.
pub(super) fn split(units: &[u8]) -> Vec<&[u8]> {
    let starts: Vec<_> =
        (0..units.len()).filter(|&i| units[i..].starts_with(&[0, 0, 0, 1])).collect();
    let ends = starts.iter().skip(1).copied().chain([units.len()]);
    starts.iter().zip(ends).map(|(&start, end)| &units[start..end]).collect()
}

pub(super) struct Random(pub(super) u64);

impl Random {
    pub(super) fn of(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15))
    }

    pub(super) fn below(&mut self, limit: u32) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 32) as u32) % limit
    }

    pub(super) fn one_in(&mut self, n: u32) -> bool {
        self.below(n) == 0
    }

    pub(super) fn pick<'a, T>(&mut self, of: &'a [T]) -> Option<&'a T> {
        (!of.is_empty()).then(|| &of[self.below(of.len() as u32) as usize])
    }
}

/// Run `check` for the seeds 1 to `seeds` on several threads, and add up what it answers.
pub(super) fn for_each_seed<const N: usize>(
    seeds: u64,
    check: impl Fn(u64) -> [usize; N] + Sync,
) -> [usize; N] {
    const WORKERS: u64 = 8;
    std::thread::scope(|scope| {
        let check = &check;
        let workers: Vec<_> = (1..=WORKERS)
            .map(|first| {
                let seeds = (first..=seeds).step_by(WORKERS as usize);
                scope.spawn(move || {
                    seeds.map(check).fold([0; N], |sum, n| std::array::from_fn(|i| sum[i] + n[i]))
                })
            })
            .collect();
        let sums = workers.into_iter().map(|worker| match worker.join() {
            Ok(sum) => sum,
            Err(panic) => std::panic::resume_unwind(panic),
        });
        sums.fold([0; N], |sum, n| std::array::from_fn(|i| sum[i] + n[i]))
    })
}
