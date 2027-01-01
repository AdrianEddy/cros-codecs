// Copyright 2022 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

use std::cell::Ref;
use std::cell::RefMut;
use std::fmt;
use std::rc::Rc;

use log::debug;

use crate::codec::h264::parser::MaxLongTermFrameIdx;
use crate::codec::h264::parser::RefPicMarkingInner;
use crate::codec::h264::parser::Sps;
use crate::codec::h264::picture::Field;
use crate::codec::h264::picture::FieldRank;
use crate::codec::h264::picture::IsIdr;
use crate::codec::h264::picture::PictureData;
use crate::codec::h264::picture::RcPictureData;
use crate::codec::h264::picture::Reference;
use crate::codec::output_order::OutputOrder;
use crate::codec::output_order::OutputRule;

pub type DpbPicRefList<'a, H> = Vec<&'a DpbEntry<H>>;

/// All the reference picture lists used to decode a picture.
#[derive(Default)]
pub struct ReferencePicLists {
    /// Reference picture list for P slices. Retains the same meaning as in the
    /// specification. Points into the pictures stored in the DPB. Derived once
    /// per picture.
    pub ref_pic_list_p0: Vec<usize>,
    /// Reference picture list 0 for B slices. Retains the same meaning as in
    /// the specification. Points into the pictures stored in the DPB. Derived
    /// once per picture.
    pub ref_pic_list_b0: Vec<usize>,
    /// Reference picture list 1 for B slices. Retains the same meaning as in
    /// the specification. Points into the pictures stored in the DPB. Derived
    /// once per picture.
    pub ref_pic_list_b1: Vec<usize>,
}

/// A single entry in the DPB.
#[derive(Clone)]
pub struct DpbEntry<T> {
    /// `PictureData` of the frame in this entry.
    pub pic: RcPictureData,
    /// Reference to the decoded frame, ensuring that it doesn't get reused while in the DPB.
    pub reference: Option<T>,
    /// Decoded frame promise. It will be set when the frame enters the DPB, and taken during the
    /// bump process.
    pub decoded_frame: Option<T>,
    /// Whether the picture is still waiting to be bumped and displayed.
    needed_for_output: bool,
    /// Whether this is a field that the next picture can still complete to a pair.
    awaits_second_field: bool,
    /// Set once an inferred frame (`pic.nonexisting`) shows one of the three signs of being a
    /// lost picture; from then on any slice whose reference lists hold it reports
    /// `MissingRef::Inferred { frame_num }`.
    pub(crate) lost: bool,
}

impl<T> DpbEntry<T> {
    /// Whether this entry, standing for its whole frame, can be bumped: a frame, the first field of
    /// a pair, or a field that stays without a partner.
    fn is_bumpable(&self) -> bool {
        self.needed_for_output && !self.awaits_second_field && !self.pic.borrow().is_second_field()
    }

    /// Whether this is a reference of a frame (8.2.4.2.1, 8.2.4.2.3), by its first field: a frame
    /// or pair with both fields marked alike, never a field without a partner.
    fn is_frame_reference(&self) -> bool {
        let pic = self.pic.borrow();
        match pic.field_rank() {
            FieldRank::Single => matches!(pic.field, Field::Frame),
            FieldRank::First(_) => {
                pic.other_field().is_some_and(|other| other.borrow().reference() == pic.reference())
            }
            FieldRank::Second(_) => false,
        }
    }
}

pub struct Dpb<T> {
    /// List of `PictureData` and backend handles to decoded pictures.
    entries: Vec<DpbEntry<T>>,
    /// A non-reference first field that C.4.5.2 outputs without storing it, no frame buffer being
    /// empty. Its second field will go the same way, and the two come out as one picture.
    passing: Option<DpbEntry<T>>,
    /// The maximum number of pictures that can be stored.
    max_num_pics: usize,
    /// Indicates an upper bound for the number of frames buffers, in the
    /// decoded picture buffer (DPB), that are required for storing frames,
    /// complementary field pairs, and non-paired fields before output. It is a
    /// requirement of bitstream conformance that the maximum number of frames,
    /// complementary field pairs, or non-paired fields that precede any frame,
    /// complementary field pair, or non-paired field in the coded video
    /// sequence in decoding order and follow it in output order shall be less
    /// than or equal to max_num_reorder_frames.
    max_num_reorder_frames: usize,
    /// Whether we're decoding in interlaced mode. Interlaced support is
    /// inspired by the GStreamer implementation, in which frames are split if
    /// interlaced=1. This makes reference marking easier. We also decode both
    /// fields to the same frame, and this frame with both fields is outputted
    /// only once.
    interlaced: bool,
    /// Whether the stream itself states that it reorders.
    states_reordering: bool,
    /// When the first of the waiting pictures has its turn.
    pub(crate) rule: OutputRule,
}

#[derive(Debug)]
pub enum StorePictureError {
    DpbIsFull,
}

impl fmt::Display for StorePictureError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "DPB is full")
    }
}

impl std::error::Error for StorePictureError {}

#[derive(Debug)]
pub enum MmcoError {
    NoShortTermPic,
    NoLongTermPic,
    ExpectedMarked,
    ExpectedExisting,
    FieldOrderCntOutOfRange,
    UnknownMmco(u8),
}

impl fmt::Display for MmcoError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            MmcoError::NoShortTermPic => {
                write!(f, "could not find ShortTerm picture to mark in the DPB")
            }
            MmcoError::NoLongTermPic => {
                write!(f, "could not find LongTerm picture to unmark in the DPB")
            }
            MmcoError::ExpectedMarked => {
                write!(f, "a ShortTerm picture was expected to be marked for MMCO=3")
            }
            MmcoError::ExpectedExisting => {
                write!(f, "picture cannot be marked as nonexisting for MMCO=3")
            }
            MmcoError::FieldOrderCntOutOfRange => {
                write!(f, "a field order count is out of range after MMCO=5")
            }
            MmcoError::UnknownMmco(x) => write!(f, "unknown MMCO: {}", x),
        }
    }
}

impl std::error::Error for MmcoError {}

impl<T: Clone> Dpb<T> {
    /// Returns an iterator over the underlying H264 pictures stored in the
    /// DPB.
    fn pictures(&self) -> impl Iterator<Item = Ref<'_, PictureData>> {
        self.entries.iter().map(|h| h.pic.borrow())
    }

    /// Returns a mutable iterator over the underlying H264 pictures stored in
    /// the DPB.
    fn pictures_mut(&mut self) -> impl Iterator<Item = RefMut<'_, PictureData>> {
        self.entries.iter().map(|h| h.pic.borrow_mut())
    }

    /// Returns the length of the DPB.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Get a reference to the whole DPB entries.
    pub fn entries(&self) -> &Vec<DpbEntry<T>> {
        &self.entries
    }

    /// Set the DPB's limits in terms of maximum number or pictures.
    pub fn set_limits(&mut self, max_num_pics: usize, max_num_reorder_frames: usize) {
        self.max_num_pics = max_num_pics;
        self.max_num_reorder_frames = max_num_reorder_frames;
    }

    /// Get a reference to the dpb's max num pics.
    pub fn max_num_pics(&self) -> usize {
        self.max_num_pics
    }

    /// Take on what `sps` says of reordering, which a new SPS can change without a new format.
    pub fn set_reordering(&mut self, sps: &Sps) {
        self.max_num_reorder_frames = sps.max_num_reorder_frames();
        self.states_reordering = sps.states_reordering();
    }

    /// The number of reference frames: of a frame in two fields, one at least is marked (8.2.5.3).
    pub fn num_ref_frames(&self) -> usize {
        let counts_by_first = |p: &PictureData| {
            p.is_second_field() && p.other_field().is_some_and(|first| first.borrow().is_ref())
        };
        self.pictures().filter(|p| p.is_ref() && !counts_by_first(p)).count()
    }

    /// Get a reference to the dpb's interlaced mode.
    pub fn interlaced(&self) -> bool {
        self.interlaced
    }

    /// Set the dpb's interlaced mode.
    pub fn set_interlaced(&mut self, interlaced: bool) {
        self.interlaced = interlaced;
    }

    /// Find the short term reference picture with the lowest `frame_num_wrap`
    /// value.
    pub fn find_short_term_lowest_frame_num_wrap(&self) -> Option<&DpbEntry<T>> {
        let lowest = self
            .entries
            .iter()
            .filter(|h| {
                let p = h.pic.borrow();
                matches!(p.reference(), Reference::ShortTerm)
            })
            .min_by_key(|h| {
                let p = h.pic.borrow();
                p.frame_num_wrap
            });

        lowest
    }

    /// Mark all pictures in the DPB as unused for reference.
    pub fn mark_all_as_unused_for_ref(&mut self) {
        for mut picture in self.pictures_mut() {
            picture.set_reference(Reference::None, false);
        }
    }

    /// Remove unused pictures from the DPB. A picture is not going to be used
    /// anymore if it's a) not a reference and b) not needed for output. The fields
    /// of a frame leave together (C.4.5.3).
    fn remove_unused(&mut self) {
        self.entries.retain(|entry| {
            let pic = entry.pic.borrow();
            let other_is_ref = pic.other_field().is_some_and(|other| other.borrow().is_ref());
            let discard = !pic.is_ref() && !other_is_ref && !entry.needed_for_output;

            if discard {
                log::debug!("Removing unused picture {:#?}", pic);
            }

            !discard
        });
    }

    /// Where the reference is that a picture names by a number (8.2.4.1). A picture coded as a
    /// frame (`of_frame`) names frames and complementary pairs, never a field without a partner.
    fn find_reference(
        &self,
        of_frame: bool,
        is_named: impl Fn(&PictureData) -> bool,
    ) -> Option<usize> {
        self.entries
            .iter()
            .position(|e| is_named(&e.pic.borrow()) && (!of_frame || e.is_frame_reference()))
    }

    /// Find a short term reference picture with the given `pic_num` value.
    pub(crate) fn find_short_term_with_pic_num_pos(
        &self,
        pic_num: i32,
        of_frame: bool,
    ) -> Option<usize> {
        let position = self.find_reference(of_frame, |p| {
            matches!(p.reference(), Reference::ShortTerm) && p.pic_num == pic_num
        });

        log::debug!("find_short_term_with_pic_num: {}, found position {:?}", pic_num, position);

        position
    }

    /// Find a short term reference picture with the given `pic_num` value.
    pub fn find_short_term_with_pic_num(
        &self,
        pic_num: i32,
        of_frame: bool,
    ) -> Option<&DpbEntry<T>> {
        let position = self.find_short_term_with_pic_num_pos(pic_num, of_frame)?;
        Some(&self.entries[position])
    }

    /// Find a long term reference picture with the given `long_term_pic_num`
    /// value.
    pub(crate) fn find_long_term_with_long_term_pic_num_pos(
        &self,
        long_term_pic_num: u32,
        of_frame: bool,
    ) -> Option<usize> {
        let position = self.find_reference(of_frame, |p| {
            matches!(p.reference(), Reference::LongTerm) && p.long_term_pic_num == long_term_pic_num
        });

        log::debug!(
            "find_long_term_with_long_term_pic_num: {}, found position {:?}",
            long_term_pic_num,
            position
        );

        position
    }

    /// Find a long term reference picture with the given `long_term_pic_num`
    /// value.
    pub fn find_long_term_with_long_term_pic_num(
        &self,
        long_term_pic_num: u32,
        of_frame: bool,
    ) -> Option<&DpbEntry<T>> {
        let position =
            self.find_long_term_with_long_term_pic_num_pos(long_term_pic_num, of_frame)?;
        Some(&self.entries[position])
    }

    /// Store `picture` and its backend handle in the DPB.
    pub fn store_picture(
        &mut self,
        picture: RcPictureData,
        handle: Option<T>,
    ) -> Result<(), StorePictureError> {
        let pic = picture.borrow();

        // A second field goes into the frame buffer of its first one.
        if !pic.is_second_field() && !self.has_empty_frame_buffer() {
            return Err(StorePictureError::DpbIsFull);
        }

        // C.4.2. Decoding of gaps in frame_num and storage of "non-existing"
        // pictures
        let needed_for_output = !pic.nonexisting;
        let awaits_second_field =
            !matches!(pic.field, Field::Frame) && matches!(pic.field_rank(), FieldRank::Single);

        debug!(
            "Stored picture POC {:?}, field {:?}, the DPB length is {:?}",
            pic.pic_order_cnt,
            pic.field,
            self.entries.len()
        );
        if let FieldRank::Second(first) = pic.field_rank() {
            for entry in self.entries.iter_mut().filter(|entry| Rc::ptr_eq(&entry.pic, first)) {
                entry.awaits_second_field = false;
            }
        }
        drop(pic);

        self.entries.push(DpbEntry {
            pic: picture,
            reference: handle.clone(),
            decoded_frame: handle,
            needed_for_output,
            awaits_second_field,
            lost: false,
        });

        Ok(())
    }

    /// C.4.5.1 and C.4.5.2: store the decoded `pic`, or output it into `out`, after the frames
    /// that have to go before it. `handle` is `None` for a frame that a gap in frame_num left out.
    pub fn store_or_output(
        &mut self,
        pic: PictureData,
        handle: Option<T>,
        out: &mut impl Extend<T>,
    ) -> Result<(), StorePictureError> {
        if pic.is_second_field() {
            // C.4.4: what its marking released leaves the DPB.
            self.remove_unused();
            if self.passing.is_some() {
                // The frame is whole, and goes out by its first field.
                self.close_field(out);
                return Ok(());
            }
            return self.store_picture(pic.into_rc(), handle);
        }

        self.bump_as_needed(&pic, out);
        if !pic.nonexisting && !pic.is_ref() && !self.has_empty_frame_buffer() {
            // It precedes all that wait.
            if matches!(pic.field, Field::Frame) {
                self.rule.output(pic.pic_order_cnt);
                out.extend(handle);
            } else {
                self.passing = Some(DpbEntry {
                    pic: pic.into_rc(),
                    reference: handle.clone(),
                    decoded_frame: handle,
                    needed_for_output: true,
                    awaits_second_field: true,
                    lost: false,
                });
            }
            return Ok(());
        }
        if self.interlaced && matches!(pic.field, Field::Frame) {
            // Two complementary fields make reference marking easier. This is inspired by the
            // GStreamer implementation.
            let (first_field, second_field) = PictureData::split_frame(pic);
            self.store_picture(first_field, handle.clone())?;
            self.store_picture(second_field, handle)
        } else {
            self.store_picture(pic.into_rc(), handle)
        }
    }

    /// Whether the DPB has an empty slot for a new picture.
    pub fn has_empty_frame_buffer(&self) -> bool {
        self.pictures().filter(|pic| !pic.is_second_field()).count() < self.max_num_pics
    }

    /// Whether the DPB needs bumping, as described by clauses 1, 4, 5, 6 of
    /// C.4.5.3 "Bumping" process.
    pub fn needs_bumping(&self, to_insert: &PictureData) -> bool {
        // In C.4.5.3 we handle clauses 2 and 3 separately. All other clauses
        // check for an empty frame buffer first. Here we handle:
        //    - There is no empty frame buffer and a empty frame buffer is
        //    needed for storage of an inferred "non-existing" frame.
        //
        //    - There is no empty frame buffer and an empty frame buffer is
        //    needed for storage of a decoded (non-IDR) reference picture.
        //
        //    - There is no empty frame buffer and the current picture is a non-
        //    reference picture that is not the second field of a complementary
        //    non-reference field pair and there are pictures in the DPB that
        //    are marked as "needed for output" that precede the current
        //    non-reference picture in output order.
        //
        // A second field needs no buffer of its own and doesn't come here.
        //
        // Clauses 2 and 3 are handled by H264Codec::handle_picture and
        // H264Codec::finish_picture, respectively.
        if self.has_empty_frame_buffer() {
            return false;
        }

        if to_insert.nonexisting {
            return true;
        }

        let non_idr_ref = to_insert.is_ref() && matches!(to_insert.is_idr, IsIdr::No);
        if non_idr_ref {
            return true;
        }

        let lowest_poc = match self.first_waiting() {
            Some(first) => self.entries[first].pic.borrow().pic_order_cnt,
            None => return false,
        };

        to_insert.pic_order_cnt >= lowest_poc
    }

    /// How many whole frames wait for their output.
    pub fn num_waiting(&self) -> usize {
        self.entries.iter().filter(|entry| entry.is_bumpable()).count()
    }

    /// Say what is known of the output order ([`OutputOrder`]).
    pub fn set_output_order(&mut self, order: OutputOrder) {
        self.rule.set_order(order);
    }

    /// The waiting frame that comes first in output order. Of a frame in two fields it is the
    /// first one, never the second.
    fn first_waiting(&self) -> Option<usize> {
        let waiting = self.entries.iter().enumerate().filter(|(_, entry)| entry.is_bumpable());
        waiting.min_by_key(|(_, entry)| entry.pic.borrow().pic_order_cnt).map(|(i, _)| i)
    }

    /// Output the first of the waiting frames into `out`: the bumping process of C.4.5.3. `false`
    /// when none waits, so a caller that goes on while it answers `true` comes to an end.
    fn bump(&mut self, out: &mut impl Extend<T>) -> bool {
        let Some(first) = self.first_waiting() else { return false };
        let entry = &mut self.entries[first];
        entry.needed_for_output = false;
        out.extend(entry.decoded_frame.take());
        let pic = entry.pic.borrow();
        debug!("Bumping picture {:#?} from the dpb", pic);
        self.rule.output(pic.pic_order_cnt);
        // The frame comes out whole.
        let second_field = match pic.field_rank() {
            FieldRank::First(second_field) => second_field.upgrade(),
            _ => None,
        };
        drop(pic);
        if let Some(second_field) = second_field {
            for entry in self.entries.iter_mut().filter(|e| Rc::ptr_eq(&second_field, &e.pic)) {
                entry.needed_for_output = false;
            }
        }
        self.remove_unused();
        true
    }

    /// Output every waiting frame into `out`, and forget all the pictures: the coded video sequence
    /// ends, or decoding stops.
    pub fn drain(&mut self, out: &mut impl Extend<T>) {
        debug!("Draining the DPB.");

        self.close_field(out);
        while self.bump(out) {}
        self.clear();
    }

    /// Clears the DPB, dropping all the pictures.
    pub fn clear(&mut self) {
        debug!("Clearing the DPB");

        // The limits are the sequence's, not the pictures'.
        self.entries.clear();
        self.passing = None;
        self.rule.begin_sequence();
    }

    /// Returns an iterator of short term refs.
    pub fn short_term_refs_iter(&self) -> impl Iterator<Item = &DpbEntry<T>> {
        self.entries
            .iter()
            .filter(|&handle| matches!(handle.pic.borrow().reference(), Reference::ShortTerm))
    }

    /// Returns an iterator of long term refs.
    pub fn long_term_refs_iter(&self) -> impl Iterator<Item = &DpbEntry<T>> {
        self.entries
            .iter()
            .filter(|&handle| matches!(handle.pic.borrow().reference(), Reference::LongTerm))
    }

    pub fn update_pic_nums(
        &mut self,
        frame_num: u32,
        max_frame_num: u32,
        current_pic: &PictureData,
    ) {
        for mut pic in self.pictures_mut() {
            if !pic.is_ref() {
                continue;
            }

            if *pic.reference() == Reference::LongTerm {
                pic.derive_long_term_pic_num(current_pic.field);
            } else {
                pic.frame_num_wrap = if pic.frame_num > frame_num {
                    pic.frame_num as i32 - max_frame_num as i32
                } else {
                    pic.frame_num as i32
                };

                pic.pic_num = if current_pic.field == Field::Frame {
                    pic.frame_num_wrap
                } else if pic.field == current_pic.field {
                    2 * pic.frame_num_wrap + 1
                } else {
                    2 * pic.frame_num_wrap
                };
            }
        }
    }

    /// Note that `pic` was decoded, before room is made for it. One that comes too late for its
    /// place in the output order disproves what the order was taken from.
    pub fn note_decoded(&mut self, pic: &PictureData) {
        if !pic.nonexisting && !pic.is_second_field() {
            self.rule.decoded(pic.pic_order_cnt, self.states_reordering);
        }
    }

    /// Make room for `current_pic`, outputting frames into `out` where C.4.5.3 has it so.
    fn bump_as_needed(&mut self, current_pic: &PictureData, out: &mut impl Extend<T>) {
        // C.4.4: what the current picture's marking released leaves the DPB before it is measured.
        self.remove_unused();
        while self.needs_bumping(current_pic) && self.bump(out) {}
    }

    /// The field that the next picture can complete to a pair: only the one decoded last.
    pub fn open_field(&self) -> Option<&DpbEntry<T>> {
        self.passing.as_ref().or(self.entries.last()).filter(|entry| entry.awaits_second_field)
    }

    /// The [open field](Self::open_field), if there is one, gets no partner. It is a picture by
    /// itself, and comes out into `out` once its turn has come.
    pub fn close_field(&mut self, out: &mut impl Extend<T>) {
        if let Some(field) = self.passing.take() {
            self.rule.output(field.pic.borrow().pic_order_cnt);
            out.extend(field.decoded_frame);
        } else if let Some(field) = self.entries.last_mut().filter(|e| e.awaits_second_field) {
            field.awaits_second_field = false;
            self.output_ready(out);
        }
    }

    /// Output into `out` the frames whose turn has come, by what the client knows of the order or
    /// else by the stream's limit.
    ///
    /// E.2.1 bounds the frames that precede another in decoding order and follow it in output
    /// order by `max_num_reorder_frames`. So once more than that many wait, a frame still to come
    /// can't precede the first of them: it would precede them all. C.4.5.3 keeps them until the
    /// DPB is full, which is the same order, later.
    pub fn output_ready(&mut self, out: &mut impl Extend<T>) {
        while let Some(first) = self.first_waiting() {
            let pic = self.entries[first].pic.borrow();
            // A frame whose second field is still to come: nothing may overtake it.
            let open = self.open_field();
            if open.is_some_and(|field| field.pic.borrow().pic_order_cnt < pic.pic_order_cnt) {
                return;
            }
            let waiting = self.num_waiting() + usize::from(open.is_some());
            let over_limits = waiting > self.max_num_reorder_frames;
            if !self.rule.due(pic.timestamp, self.states_reordering, over_limits) {
                return;
            }
            drop(pic);
            self.bump(out);
        }
    }

    // 8.2.5.3
    pub fn sliding_window_marking(&mut self, pic: &mut PictureData, sps: &Sps) {
        // If the current picture is a coded field that is the second field in
        // decoding order of a complementary reference field pair, and the first
        // field has been marked as "used for short-term reference", the current
        // picture and the complementary reference field pair are also marked as
        // "used for short-term reference".
        if let FieldRank::Second(other_field) = pic.field_rank() {
            if matches!(other_field.borrow().reference(), Reference::ShortTerm) {
                pic.set_reference(Reference::ShortTerm, false);
                return;
            }
        }

        let mut num_ref_pics = self.num_ref_frames();
        let max_num_ref_frames = std::cmp::max(1, sps.max_num_ref_frames as usize);

        if num_ref_pics < max_num_ref_frames {
            return;
        }

        while num_ref_pics >= max_num_ref_frames {
            if let Some(to_unmark) = self.find_short_term_lowest_frame_num_wrap() {
                to_unmark.pic.borrow_mut().set_reference(Reference::None, true);
                num_ref_pics -= 1;
            } else {
                log::warn!("could not find a ShortTerm picture to unmark in the DPB");
                break;
            }
        }

        self.remove_unused();
    }

    pub fn mmco_op_1(
        &mut self,
        pic: &PictureData,
        marking: &RefPicMarkingInner,
    ) -> Result<(), MmcoError> {
        let pic_num_x = pic.pic_num - (marking.difference_of_pic_nums_minus1 as i32 + 1);

        log::debug!("MMCO op 1 for pic_num_x {}", pic_num_x);
        log::trace!("Dpb state before MMCO=1: {:#?}", self);

        let of_frame = matches!(pic.field, Field::Frame);
        // A frame names frames and pairs. Where a field of the pair was lost, what is left goes.
        let to_mark = self
            .find_short_term_with_pic_num(pic_num_x, of_frame)
            .or_else(|| self.find_short_term_with_pic_num(pic_num_x, false))
            .ok_or(MmcoError::NoShortTermPic)?;

        to_mark.pic.borrow_mut().set_reference(Reference::None, of_frame);

        Ok(())
    }

    pub fn mmco_op_2(
        &mut self,
        pic: &PictureData,
        marking: &RefPicMarkingInner,
    ) -> Result<(), MmcoError> {
        log::debug!("MMCO op 2 for long_term_pic_num {}", marking.long_term_pic_num);

        log::trace!("Dpb state before MMCO=2: {:#?}", self);

        let of_frame = matches!(pic.field, Field::Frame);
        let long_term_pic_num = marking.long_term_pic_num;
        // As for operation 1.
        let to_mark = self
            .find_long_term_with_long_term_pic_num(long_term_pic_num, of_frame)
            .or_else(|| self.find_long_term_with_long_term_pic_num(long_term_pic_num, false))
            .ok_or(MmcoError::NoLongTermPic)?;

        to_mark.pic.borrow_mut().set_reference(Reference::None, of_frame);

        Ok(())
    }

    fn mmco_op_3_inner(
        &mut self,
        pic: &PictureData,
        marking: &RefPicMarkingInner,
        allow_missing: bool,
    ) -> Result<(), MmcoError> {
        let pic_num_x = pic.pic_num - (marking.difference_of_pic_nums_minus1 as i32 + 1);
        let long_term_frame_idx = marking.long_term_frame_idx;

        log::debug!("MMCO op 3 (allow_missing={allow_missing}) for pic_num_x {}", pic_num_x);
        log::trace!("Dpb state before MMCO=3: {:#?}", self);

        let is_frame = matches!(pic.field, Field::Frame);
        let to_mark_as_long_pos = match self.find_short_term_with_pic_num_pos(pic_num_x, is_frame) {
            Some(pos) => {
                if !allow_missing {
                    let target = self.entries[pos].pic.borrow();
                    if !matches!(target.reference(), Reference::ShortTerm) {
                        return Err(MmcoError::ExpectedMarked);
                    }
                    if target.nonexisting {
                        return Err(MmcoError::ExpectedExisting);
                    }
                }
                Some(pos)
            }
            None if allow_missing => None,
            None => return Err(MmcoError::NoShortTermPic),
        };

        let (to_mark_as_long_ptr, to_mark_as_long_other_field_ptr) = match to_mark_as_long_pos {
            Some(pos) => {
                let target = &self.entries[pos].pic;
                (Some(target.as_ptr()), target.borrow().other_field().map(|f| f.as_ptr()))
            }
            None => (None, None),
        };

        for mut picture in self.pictures_mut() {
            let long_already_assigned = matches!(picture.reference(), Reference::LongTerm)
                && picture.long_term_frame_idx == long_term_frame_idx;

            if long_already_assigned {
                let is_frame = matches!(picture.field, Field::Frame);

                let is_complementary_field_pair = picture
                    .other_field()
                    .map(|f| {
                        let pic = f.borrow();
                        matches!(pic.reference(), Reference::LongTerm)
                            && pic.long_term_frame_idx == long_term_frame_idx
                    })
                    .unwrap_or(false);

                // When LongTermFrameIdx equal to
                // long_term_frame_idx is already assigned to a
                // long-term reference frame or a long-term
                // complementary reference field pair, that frame or
                // complementary field pair and both of its fields
                // are marked as "unused for reference"
                if is_frame || is_complementary_field_pair {
                    picture.set_reference(Reference::None, true);
                    break;
                }

                // When LongTermFrameIdx is already assigned to a
                // reference field, and that reference field is not
                // part of a complementary field pair that includes
                // the picture specified by picNumX, that field is
                // marked as "unused for reference".
                let reference_field_is_not_part_of_pic_x =
                    match (picture.other_field(), to_mark_as_long_ptr) {
                        (_, None) => true,
                        (None, Some(_)) => true,
                        (Some(other_field), Some(target_ptr)) => {
                            // Check that the fields do not reference one another.
                            !std::ptr::eq(other_field.as_ptr(), target_ptr)
                                && to_mark_as_long_other_field_ptr
                                    .map(|p| !std::ptr::eq(p, &(*picture)))
                                    .unwrap_or(true)
                        }
                    };

                if reference_field_is_not_part_of_pic_x {
                    picture.set_reference(Reference::None, false);
                    break;
                }
            }
        }

        let Some(to_mark_as_long_pos) = to_mark_as_long_pos else {
            return Ok(());
        };

        if allow_missing && self.entries[to_mark_as_long_pos].pic.borrow().nonexisting {
            self.mark_lost(to_mark_as_long_pos);
        }

        let to_mark_as_long = &self.entries[to_mark_as_long_pos].pic;
        to_mark_as_long.borrow_mut().set_reference(Reference::LongTerm, is_frame);
        to_mark_as_long.borrow_mut().long_term_frame_idx = long_term_frame_idx;
        // An operation 2 of this picture can name it already.
        to_mark_as_long.borrow_mut().derive_long_term_pic_num(pic.field);

        if let Some(other_field) = to_mark_as_long.borrow().other_field() {
            let mut other_field = other_field.borrow_mut();
            if matches!(other_field.reference(), Reference::LongTerm) {
                other_field.long_term_frame_idx = long_term_frame_idx;

                log::debug!(
                    "Assigned long_term_frame_idx {} to other_field {:#?}",
                    long_term_frame_idx,
                    &other_field
                );
            }
        }

        Ok(())
    }

    pub fn mmco_op_3(
        &mut self,
        pic: &PictureData,
        marking: &RefPicMarkingInner,
    ) -> Result<(), MmcoError> {
        self.mmco_op_3_inner(pic, marking, false)
    }

    /// Mark the DPB entry at `pos` (and its complementary field if part of a field pair) as a
    /// lost inferred frame.
    pub(crate) fn mark_lost(&mut self, pos: usize) {
        self.entries[pos].lost = true;
        let other = self.entries[pos].pic.borrow().other_field();
        if let Some(other) = other {
            if let Some(entry) = self.entries.iter_mut().find(|e| Rc::ptr_eq(&e.pic, &other)) {
                entry.lost = true;
            }
        }
    }

    /// Find the active reference DPB entry with a live handle whose POC is nearest to
    /// `cur_pic.pic_order_cnt`.
    pub(crate) fn find_nearest_poc_live_pos(&self, cur_pic: &PictureData) -> Option<usize> {
        let cur_poc = i64::from(cur_pic.pic_order_cnt);
        let prefer_frame = matches!(cur_pic.field, Field::Frame);
        let best = |of_frame: bool| {
            self.entries
                .iter()
                .enumerate()
                .filter(|(_, entry)| {
                    if entry.reference.is_none() {
                        return false;
                    }
                    let pic = entry.pic.borrow();
                    pic.is_ref() && (!of_frame || entry.is_frame_reference())
                })
                .min_by_key(|(_, entry)| i64::from(entry.pic.borrow().pic_order_cnt).abs_diff(cur_poc))
                .map(|(i, _)| i)
        };
        if prefer_frame {
            best(true).or_else(|| best(false))
        } else {
            best(false)
        }
    }

    /// MMCO operation 3 for backends that keep failed pictures:
    /// - Frees any frame or field pair currently occupying `long_term_frame_idx` (H.264 8.2.5.4.3)
    ///   even when `pic_num_x` is missing from the DPB, returning `Ok(())` so a later reference to
    ///   that index sees a missing long-term picture rather than the stale former occupant.
    /// - When `pic_num_x` names an inferred frame (`nonexisting`), marks it `lost` (sign 2) and
    ///   carries out the long-term assignment so it occupies `long_term_frame_idx`.
    pub(crate) fn mmco_op_3_allow_missing(
        &mut self,
        pic: &PictureData,
        marking: &RefPicMarkingInner,
    ) -> Result<(), MmcoError> {
        self.mmco_op_3_inner(pic, marking, true)
    }

    /// Returns the new `max_long_term_frame_idx`.
    pub fn mmco_op_4(&mut self, marking: &RefPicMarkingInner) -> MaxLongTermFrameIdx {
        log::debug!("MMCO op 4, max_long_term_frame_idx: {:?}", marking.max_long_term_frame_idx);

        log::trace!("Dpb state before MMCO=4: {:#?}", self);

        for mut dpb_pic in self
            .pictures_mut()
            .filter(|pic| matches!(pic.reference(), Reference::LongTerm))
            .filter(|pic| marking.max_long_term_frame_idx < pic.long_term_frame_idx)
        {
            dpb_pic.set_reference(Reference::None, false);
        }

        marking.max_long_term_frame_idx
    }

    /// Returns the new `max_long_term_frame_idx`, or an error, with the DPB as it was, if a field
    /// order count of `pic` leaves 32 bits.
    pub fn mmco_op_5(&mut self, pic: &mut PictureData) -> Result<MaxLongTermFrameIdx, MmcoError> {
        log::debug!("MMCO op 5, marking all pictures in the DPB as unused for reference");
        log::trace!("Dpb state before MMCO=5: {:#?}", self);

        pic.has_mmco_5 = true;

        // A picture including a memory_management_control_operation equal to 5
        // shall have frame_num constraints as described above and, after the
        // decoding of the current picture and the processing of the memory
        // management control operations, the picture shall be inferred to have
        // had frame_num equal to 0 for all subsequent use in the decoding
        // process, except as specified in clause 7.4.1.2.4.
        pic.frame_num = 0;

        // When the current picture includes a
        // memory_management_control_operation equal to 5, after the decoding of
        // the current picture, tempPicOrderCnt is set equal to PicOrderCnt(
        // CurrPic ), TopFieldOrderCnt of the current picture (if any) is set
        // equal to TopFieldOrderCnt − tempPicOrderCnt, and BottomFieldOrderCnt
        // of the current picture (if any) is set equal to BottomFieldOrderCnt −
        // tempPicOrderCnt
        match pic.field {
            Field::Top => {
                pic.top_field_order_cnt = 0;
                pic.pic_order_cnt = 0;
            }
            Field::Bottom => {
                pic.bottom_field_order_cnt = 0;
                pic.pic_order_cnt = 0;
            }
            Field::Frame => {
                let temp_pic_order_cnt = pic.pic_order_cnt;
                let less_temp = |order_cnt: i32| {
                    order_cnt
                        .checked_sub(temp_pic_order_cnt)
                        .ok_or(MmcoError::FieldOrderCntOutOfRange)
                };

                pic.top_field_order_cnt = less_temp(pic.top_field_order_cnt)?;
                pic.bottom_field_order_cnt = less_temp(pic.bottom_field_order_cnt)?;
                pic.pic_order_cnt =
                    std::cmp::min(pic.top_field_order_cnt, pic.bottom_field_order_cnt);
            }
        }

        self.mark_all_as_unused_for_ref();

        Ok(MaxLongTermFrameIdx::NoLongTermFrameIndices)
    }

    pub fn mmco_op_6(&mut self, pic: &mut PictureData, marking: &RefPicMarkingInner) {
        let long_term_frame_idx = marking.long_term_frame_idx;

        log::debug!("MMCO op 6, long_term_frame_idx: {}", long_term_frame_idx);
        log::trace!("Dpb state before MMCO=6: {:#?}", self);

        let own_first_field = match pic.field_rank() {
            FieldRank::Second(first) => Some(first),
            _ => None,
        };
        let others = self.entries.iter().map(|entry| &entry.pic);
        for dpb_pic in others.filter(|pic| !own_first_field.is_some_and(|f| Rc::ptr_eq(pic, f))) {
            let mut dpb_pic = dpb_pic.borrow_mut();
            // When a variable LongTermFrameIdx equal to long_term_frame_idx is
            // already assigned to a long-term reference frame or a long-term
            // complementary reference field pair, that frame or complementary
            // field pair and both of its fields are marked as "unused for
            // reference". When LongTermFrameIdx is already assigned to a
            // reference field, and that reference field is not part of a
            // complementary field pair that includes the current picture, that
            // field is marked as "unused for reference".
            if matches!(dpb_pic.reference(), Reference::LongTerm)
                && dpb_pic.long_term_frame_idx == long_term_frame_idx
            {
                let is_frame = matches!(dpb_pic.field, Field::Frame);

                let is_complementary_ref_field_pair = dpb_pic
                    .other_field()
                    .map(|f| {
                        let pic = f.borrow();
                        matches!(pic.reference(), Reference::LongTerm)
                            && pic.long_term_frame_idx == long_term_frame_idx
                    })
                    .unwrap_or(false);

                dpb_pic.set_reference(Reference::None, is_frame || is_complementary_ref_field_pair);

                break;
            }
        }

        let is_frame = matches!(pic.field, Field::Frame);

        let is_second_ref_field = match pic.field_rank() {
            FieldRank::Second(first_field)
                if *first_field.borrow().reference() == Reference::LongTerm =>
            {
                first_field.borrow_mut().long_term_frame_idx = long_term_frame_idx;
                true
            }
            _ => false,
        };

        pic.set_reference(Reference::LongTerm, is_frame || is_second_ref_field);
        pic.long_term_frame_idx = long_term_frame_idx;
    }

    #[cfg(debug_assertions)]
    fn debug_ref_list_p(ref_pic_list: &[&DpbEntry<T>], field_pic: bool) {
        debug!(
            "ref_list_p0: (ShortTerm|LongTerm, pic_num) {:?}",
            ref_pic_list
                .iter()
                .map(|h| {
                    let p = h.pic.borrow();
                    let reference = match p.reference() {
                        Reference::None => panic!("Not a reference."),
                        Reference::ShortTerm => "ShortTerm",
                        Reference::LongTerm => "LongTerm",
                    };

                    let field = if !p.is_second_field() { "First field" } else { "Second field" };

                    let field = format!("{}, {:?}", field, p.field);

                    let inner = match (field_pic, p.reference()) {
                        (false, _) => ("pic_num", p.pic_num, field),
                        (true, Reference::ShortTerm) => ("frame_num_wrap", p.frame_num_wrap, field),
                        (true, Reference::LongTerm) => {
                            ("long_term_frame_idx", p.long_term_frame_idx as i32, field)
                        }

                        _ => panic!("Not a reference."),
                    };
                    (reference, inner)
                })
                .collect::<Vec<_>>()
        );
    }

    #[cfg(debug_assertions)]
    fn debug_ref_list_b(ref_pic_list: &[&DpbEntry<T>], ref_pic_list_name: &str) {
        debug!(
            "{:?}: (ShortTerm|LongTerm, (POC|LongTermPicNum)) {:?}",
            ref_pic_list_name,
            ref_pic_list
                .iter()
                .map(|h| {
                    let p = h.pic.borrow();
                    let reference = match p.reference() {
                        Reference::None => panic!("Not a reference."),
                        Reference::ShortTerm => "ShortTerm",
                        Reference::LongTerm => "LongTerm",
                    };

                    let field = if !p.is_second_field() { "First field" } else { "Second field" };

                    let field = format!("{}, {:?}", field, p.field);

                    let inner = match p.reference() {
                        Reference::ShortTerm => ("POC", p.pic_order_cnt, field),
                        Reference::LongTerm => {
                            ("LongTermPicNum", p.long_term_pic_num as i32, field)
                        }
                        _ => panic!("Not a reference!"),
                    };
                    (reference, inner)
                })
                .collect::<Vec<_>>()
        );
    }

    fn sort_pic_num_descending(pics: &mut [&DpbEntry<T>]) {
        pics.sort_by_key(|h| std::cmp::Reverse(h.pic.borrow().pic_num));
    }

    fn sort_frame_num_wrap_descending(pics: &mut [&DpbEntry<T>]) {
        pics.sort_by_key(|h| std::cmp::Reverse(h.pic.borrow().frame_num_wrap));
    }

    fn sort_long_term_pic_num_ascending(pics: &mut [&DpbEntry<T>]) {
        pics.sort_by_key(|h| h.pic.borrow().long_term_pic_num);
    }

    fn sort_long_term_frame_idx_ascending(pics: &mut [&DpbEntry<T>]) {
        pics.sort_by_key(|h| h.pic.borrow().long_term_frame_idx);
    }

    fn sort_poc_descending(pics: &mut [&DpbEntry<T>]) {
        pics.sort_by_key(|h| std::cmp::Reverse(h.pic.borrow().pic_order_cnt));
    }

    fn sort_poc_ascending(pics: &mut [&DpbEntry<T>]) {
        pics.sort_by_key(|h| h.pic.borrow().pic_order_cnt);
    }

    // When the reference picture list RefPicList1 has more than one entry
    // and RefPicList1 is identical to the reference picture list
    // RefPicList0, the first two entries RefPicList1[0] and RefPicList1[1]
    // are switched.
    fn swap_b1_if_needed(b0: &DpbPicRefList<T>, b1: &mut DpbPicRefList<T>) {
        if b1.len() > 1 && b0.len() == b1.len() {
            let mut equals = true;
            for (x1, x2) in b0.iter().zip(b1.iter()) {
                if !Rc::ptr_eq(&x1.pic, &x2.pic) {
                    equals = false;
                    break;
                }
            }

            if equals {
                b1.swap(0, 1);
            }
        }
    }

    /// Copies from refFrameList(XShort|Long)Term into RefPicListX as per 8.2.4.2.5. Used when
    /// building the reference list for fields in interlaced decoding.
    fn init_ref_field_pic_list<'a>(
        mut field: Field,
        reference_type: Reference,
        include_nonexisting: bool,
        ref_frame_list: &mut DpbPicRefList<'a, T>,
        ref_pic_list: &mut DpbPicRefList<'a, T>,
    ) {
        // When one field of a reference frame was not decoded or is not marked as "used for
        // (short|long)-term reference", the missing field is ignored and instead the next
        // available stored reference field of the chosen parity from the ordered list of frames
        // refFrameListX(Short|Long)Term is inserted into RefPicListX.
        ref_frame_list.retain(|h| {
            let p = h.pic.borrow();
            let skip =
                (!include_nonexisting && p.nonexisting) || *p.reference() != reference_type;
            !skip
        });

        while let Some(position) = ref_frame_list.iter().position(|h| {
            let p = h.pic.borrow();
            let found = p.field == field;

            if found {
                field = field.opposite();
            }

            found
        }) {
            let pic = ref_frame_list.remove(position);
            ref_pic_list.push(pic);
        }

        ref_pic_list.append(ref_frame_list);
    }

    /// 8.2.4.2.1 Initialization process for the reference picture list for P
    /// and SP slices in frames
    fn build_ref_pic_list_p(&self) -> DpbPicRefList<'_, T> {
        let mut ref_pic_list_p0: Vec<_> =
            self.short_term_refs_iter().filter(|h| h.is_frame_reference()).collect();

        Self::sort_pic_num_descending(&mut ref_pic_list_p0);

        let num_short_term_refs = ref_pic_list_p0.len();

        ref_pic_list_p0.extend(self.long_term_refs_iter().filter(|h| h.is_frame_reference()));
        Self::sort_long_term_pic_num_ascending(&mut ref_pic_list_p0[num_short_term_refs..]);

        #[cfg(debug_assertions)]
        Self::debug_ref_list_p(&ref_pic_list_p0, false);

        ref_pic_list_p0
    }

    /// 8.2.4.2.2 Initialization process for the reference picture list for P
    /// and SP slices in fields
    fn build_ref_field_pic_list_p(
        &self,
        cur_pic: &PictureData,
        include_nonexisting: bool,
    ) -> DpbPicRefList<'_, T> {
        let mut ref_pic_list_p0 = vec![];

        let mut ref_frame_list_0_short_term: Vec<_> = self.short_term_refs_iter().collect();
        Self::sort_frame_num_wrap_descending(&mut ref_frame_list_0_short_term);

        let mut ref_frame_list_long_term: Vec<_> = self.long_term_refs_iter().collect();
        Self::sort_long_term_pic_num_ascending(&mut ref_frame_list_long_term);

        // 8.2.4.2.5
        Self::init_ref_field_pic_list(
            cur_pic.field,
            Reference::ShortTerm,
            include_nonexisting,
            &mut ref_frame_list_0_short_term,
            &mut ref_pic_list_p0,
        );
        Self::init_ref_field_pic_list(
            cur_pic.field,
            Reference::LongTerm,
            include_nonexisting,
            &mut ref_frame_list_long_term,
            &mut ref_pic_list_p0,
        );

        #[cfg(debug_assertions)]
        Self::debug_ref_list_p(&ref_pic_list_p0, true);

        ref_pic_list_p0
    }

    // 8.2.4.2.3 Initialization process for reference picture lists for B slices
    // in frames
    fn build_ref_pic_list_b(
        &self,
        cur_pic: &PictureData,
    ) -> (DpbPicRefList<'_, T>, DpbPicRefList<'_, T>) {
        let mut short_term_refs: Vec<_> =
            self.short_term_refs_iter().filter(|h| h.is_frame_reference()).collect();

        // When pic_order_cnt_type is equal to 0, reference pictures that are
        // marked as "non-existing" as specified in clause 8.2.5.2 are not
        // included in either RefPicList0 or RefPicList1.
        if cur_pic.pic_order_cnt_type == 0 {
            short_term_refs.retain(|h| !h.pic.borrow().nonexisting);
        }

        let mut ref_pic_list_b0 = vec![];
        let mut ref_pic_list_b1 = vec![];
        let mut remaining = vec![];
        // b0 contains three inner lists of pictures, i.e. [[0] [1] [2]]
        // [0]: short term pictures with POC < current, sorted by descending POC.
        // [1]: short term pictures with POC > current, sorted by ascending POC.
        // [2]: long term pictures sorted by ascending long_term_pic_num
        for &handle in &short_term_refs {
            let pic = handle.pic.borrow();

            if pic.pic_order_cnt < cur_pic.pic_order_cnt {
                ref_pic_list_b0.push(handle);
            } else {
                remaining.push(handle);
            }
        }

        Self::sort_poc_descending(&mut ref_pic_list_b0);
        Self::sort_poc_ascending(&mut remaining);
        ref_pic_list_b0.append(&mut remaining);

        let mut long_term_refs: Vec<_> =
            self.long_term_refs_iter().filter(|h| h.is_frame_reference()).collect();
        Self::sort_long_term_pic_num_ascending(&mut long_term_refs);

        ref_pic_list_b0.extend(long_term_refs.clone());

        // b1 contains three inner lists of pictures, i.e. [[0] [1] [2]]
        // [0]: short term pictures with POC > current, sorted by ascending POC.
        // [1]: short term pictures with POC < current, sorted by descending POC.
        // [2]: long term pictures sorted by ascending long_term_pic_num
        for &handle in &short_term_refs {
            let pic = handle.pic.borrow();

            if pic.pic_order_cnt > cur_pic.pic_order_cnt {
                ref_pic_list_b1.push(handle);
            } else {
                remaining.push(handle);
            }
        }

        Self::sort_poc_ascending(&mut ref_pic_list_b1);
        Self::sort_poc_descending(&mut remaining);

        ref_pic_list_b1.extend(remaining);
        ref_pic_list_b1.extend(long_term_refs);

        // When the reference picture list RefPicList1 has more than one entry
        // and RefPicList1 is identical to the reference picture list
        // RefPicList0, the first two entries RefPicList1[0] and RefPicList1[1]
        // are switched.
        Self::swap_b1_if_needed(&ref_pic_list_b0, &mut ref_pic_list_b1);

        #[cfg(debug_assertions)]
        Self::debug_ref_list_b(&ref_pic_list_b0, "ref_pic_list_b0");
        #[cfg(debug_assertions)]
        Self::debug_ref_list_b(&ref_pic_list_b1, "ref_pic_list_b1");

        (ref_pic_list_b0, ref_pic_list_b1)
    }

    /// 8.2.4.2.4 Initialization process for reference picture lists for B
    /// slices in fields
    fn build_ref_field_pic_list_b(
        &self,
        cur_pic: &PictureData,
        include_nonexisting: bool,
    ) -> (DpbPicRefList<'_, T>, DpbPicRefList<'_, T>) {
        let mut ref_pic_list_b0 = vec![];
        let mut ref_pic_list_b1 = vec![];
        let mut ref_frame_list_0_short_term = vec![];
        let mut ref_frame_list_1_short_term = vec![];

        let mut remaining = vec![];

        let mut short_term_refs: Vec<_> = self.short_term_refs_iter().collect();

        // When pic_order_cnt_type is equal to 0, reference pictures that are
        // marked as "non-existing" as specified in clause 8.2.5.2 are not
        // included in either RefPicList0 or RefPicList1.
        if cur_pic.pic_order_cnt_type == 0 {
            short_term_refs.retain(|h| !h.pic.borrow().nonexisting);
        }

        // refFrameList0ShortTerm is comprised of two inner lists, [[0] [1]]
        // [0]: short term pictures with POC <= current, sorted by descending POC
        // [1]: short term pictures with POC > current, sorted by ascending POC
        // NOTE 3 – When the current field follows in decoding order a coded
        // field fldPrev with which together it forms a complementary reference
        // field pair, fldPrev is included into the list refFrameList0ShortTerm
        // using PicOrderCnt( fldPrev ) and the ordering method described in the
        // previous sentence is applied.
        for &handle in &short_term_refs {
            let pic = handle.pic.borrow();

            if pic.pic_order_cnt <= cur_pic.pic_order_cnt {
                ref_frame_list_0_short_term.push(handle);
            } else {
                remaining.push(handle);
            }
        }

        Self::sort_poc_descending(&mut ref_frame_list_0_short_term);
        Self::sort_poc_ascending(&mut remaining);
        ref_frame_list_0_short_term.append(&mut remaining);

        // refFrameList1ShortTerm is comprised of two inner lists, [[0] [1]]
        // [0]: short term pictures with POC > current, sorted by ascending POC
        // [1]: short term pictures with POC <= current, sorted by descending POC
        // NOTE 4 – When the current field follows in decoding order a coded
        // field fldPrev with which together it forms a complementary reference
        // field pair, fldPrev is included into the list refFrameList1ShortTerm
        // using PicOrderCnt( fldPrev ) and the ordering method described in the
        // previous sentence is applied.

        for &handle in &short_term_refs {
            let pic = handle.pic.borrow();

            if pic.pic_order_cnt > cur_pic.pic_order_cnt {
                ref_frame_list_1_short_term.push(handle);
            } else {
                remaining.push(handle);
            }
        }

        Self::sort_poc_ascending(&mut ref_frame_list_1_short_term);
        Self::sort_poc_descending(&mut remaining);
        ref_frame_list_1_short_term.append(&mut remaining);

        // refFrameListLongTerm: long term pictures sorted by ascending
        // LongTermFrameIdx.
        // NOTE 5 – When the current picture is the second field of a
        // complementary field pair and the first field of the complementary
        // field pair is marked as "used for long-term reference", the first
        // field is included into the list refFrameListLongTerm. A reference
        // entry in which only one field is marked as "used for long-term
        // reference" is included into the list refFrameListLongTerm
        let mut ref_frame_list_long_term: Vec<_> = self
            .long_term_refs_iter()
            .filter(|h| include_nonexisting || !h.pic.borrow().nonexisting)
            .collect();

        Self::sort_long_term_frame_idx_ascending(&mut ref_frame_list_long_term);

        #[cfg(debug_assertions)]
        Self::debug_ref_list_b(&ref_frame_list_0_short_term, "ref_frame_list_0_short_term");
        #[cfg(debug_assertions)]
        Self::debug_ref_list_b(&ref_frame_list_1_short_term, "ref_frame_list_1_short_term");
        #[cfg(debug_assertions)]
        Self::debug_ref_list_b(&ref_frame_list_long_term, "ref_frame_list_long_term");

        // 8.2.4.2.5
        let field = cur_pic.field;
        Self::init_ref_field_pic_list(
            field,
            Reference::ShortTerm,
            include_nonexisting,
            &mut ref_frame_list_0_short_term,
            &mut ref_pic_list_b0,
        );
        Self::init_ref_field_pic_list(
            field,
            Reference::LongTerm,
            include_nonexisting,
            // It is emptied, and list 1 has the long-term fields too.
            &mut ref_frame_list_long_term.clone(),
            &mut ref_pic_list_b0,
        );

        Self::init_ref_field_pic_list(
            field,
            Reference::ShortTerm,
            include_nonexisting,
            &mut ref_frame_list_1_short_term,
            &mut ref_pic_list_b1,
        );
        Self::init_ref_field_pic_list(
            field,
            Reference::LongTerm,
            include_nonexisting,
            &mut ref_frame_list_long_term,
            &mut ref_pic_list_b1,
        );

        // When the reference picture list RefPicList1 has more than one entry
        // and RefPicList1 is identical to the reference picture list
        // RefPicList0, the first two entries RefPicList1[0] and RefPicList1[1]
        // are switched.
        Self::swap_b1_if_needed(&ref_pic_list_b0, &mut ref_pic_list_b1);

        #[cfg(debug_assertions)]
        Self::debug_ref_list_b(&ref_pic_list_b0, "ref_pic_list_b0");
        #[cfg(debug_assertions)]
        Self::debug_ref_list_b(&ref_pic_list_b1, "ref_pic_list_b1");

        (ref_pic_list_b0, ref_pic_list_b1)
    }

    fn build_ref_pic_lists_inner(
        &self,
        pic: &PictureData,
        include_nonexisting: bool,
    ) -> ReferencePicLists {
        // 8.2.4.2.1 ~ 8.2.4.2.4: When this process is invoked, there shall be
        // at least one reference frame or complementary reference field pair
        // that is currently marked as "used for reference" (i.e., as "used for
        // short-term reference" or "used for long-term reference") and is not
        // marked as "non-existing". When `include_nonexisting` is true, inferred
        // (non-existing) reference frames are allowed so callers that keep failed
        // pictures can still detect lost references.
        if !self.pictures().any(|p| p.is_ref() && (include_nonexisting || !p.nonexisting)) {
            return Default::default();
        }

        let (ref_pic_list_p0, (ref_pic_list_b0, ref_pic_list_b1)) =
            if matches!(pic.field, Field::Frame) {
                (self.build_ref_pic_list_p(), self.build_ref_pic_list_b(pic))
            } else {
                (
                    self.build_ref_field_pic_list_p(pic, include_nonexisting),
                    self.build_ref_field_pic_list_b(pic, include_nonexisting),
                )
            };

        let dpb_start = self.entries.as_ptr();
        let refs_to_index = |refs: Vec<_>| {
            refs.into_iter()
                .map(|r| r as *const DpbEntry<T>)
                .map(|r| unsafe { r.offset_from(dpb_start) })
                .map(|i| i as usize)
                .collect()
        };

        ReferencePicLists {
            ref_pic_list_p0: refs_to_index(ref_pic_list_p0),
            ref_pic_list_b0: refs_to_index(ref_pic_list_b0),
            ref_pic_list_b1: refs_to_index(ref_pic_list_b1),
        }
    }

    /// Returns the lists of reference pictures for `pic`.
    pub fn build_ref_pic_lists(&self, pic: &PictureData) -> ReferencePicLists {
        self.build_ref_pic_lists_inner(pic, false)
    }

    /// Build initial reference picture lists even when every reference in the DPB is an inferred
    /// (non-existing) frame, so backends with `keeps_failed_pictures()` can detect sign 3 and
    /// report `MissingRef::Inferred`.
    pub(crate) fn build_ref_pic_lists_with_nonexisting(
        &self,
        pic: &PictureData,
    ) -> ReferencePicLists {
        self.build_ref_pic_lists_inner(pic, true)
    }
}

impl<T> Default for Dpb<T> {
    fn default() -> Self {
        // See https://github.com/rust-lang/rust/issues/26925 on why this can't
        // be derived.
        Self {
            entries: Default::default(),
            passing: None,
            max_num_pics: Default::default(),
            max_num_reorder_frames: Default::default(),
            interlaced: Default::default(),
            states_reordering: Default::default(),
            rule: Default::default(),
        }
    }
}

impl<T> std::fmt::Debug for Dpb<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let pics = self.entries.iter().map(|h| &h.pic).enumerate().collect::<Vec<_>>();
        f.debug_struct("Dpb")
            .field("pictures", &pics)
            .field("max_num_pics", &self.max_num_pics)
            .field("interlaced", &self.interlaced)
            .finish()
    }
}

#[cfg(test)]
#[path = "mmco_5_tests.rs"]
mod mmco_5_tests;

#[cfg(test)]
#[path = "dpb_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "output_tests.rs"]
mod output_tests;
