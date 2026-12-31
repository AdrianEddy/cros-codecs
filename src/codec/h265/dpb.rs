// Copyright 2023 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

use std::cell::Ref;
use std::cell::RefCell;
use std::cell::RefMut;
use std::rc::Rc;

use crate::codec::h265::parser::Sps;
use crate::codec::h265::picture::PictureData;
use crate::codec::h265::picture::Reference;
use crate::codec::output_order::OutputOrder;
use crate::codec::output_order::OutputRule;

// Shortcut to refer to a DPB entry.
//
// The first member of the tuple is the `PictureData` for the frame.
//
// The second member is the backend handle of the frame.
#[derive(Clone, Debug)]
pub struct DpbEntry<T>(pub Rc<RefCell<PictureData>>, pub T);

pub struct Dpb<T> {
    /// List of `PictureData` and backend handles to decoded pictures.
    entries: Vec<DpbEntry<T>>,
    /// The maximum number of pictures that can be stored.
    max_num_pics: usize,
    /// When the first of the waiting pictures has its turn.
    pub(crate) rule: OutputRule,
}

impl<T: Clone> Dpb<T> {
    /// Returns an iterator over the underlying H265 pictures stored in the
    /// DPB.
    pub fn pictures(&self) -> impl Iterator<Item = Ref<'_, PictureData>> {
        self.entries.iter().map(|h| h.0.borrow())
    }

    /// Returns a mutable iterator over the underlying H265 pictures stored in
    /// the DPB.
    pub fn pictures_mut(&mut self) -> impl Iterator<Item = RefMut<'_, PictureData>> {
        self.entries.iter().map(|h| h.0.borrow_mut())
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

    /// Set the dpb's max num pics.
    pub fn set_max_num_pics(&mut self, max_num_pics: usize) {
        self.max_num_pics = max_num_pics;
    }

    /// Get a reference to the dpb's max num pics.
    pub fn max_num_pics(&self) -> usize {
        self.max_num_pics
    }

    /// Mark all pictures in the DPB as unused for reference.
    pub fn mark_all_as_unused_for_ref(&mut self) {
        for mut picture in self.pictures_mut() {
            picture.set_reference(Reference::None);
        }
    }

    /// Finds a reference picture in the DPB using `poc`.
    pub fn find_ref_by_poc(&self, poc: i32) -> Option<DpbEntry<T>> {
        let position = self.pictures().position(|p| p.is_ref() && p.pic_order_cnt_val == poc);

        log::debug!("find_ref_by_poc: {}, found position {:?}", poc, position);
        Some(self.entries[position?].clone())
    }

    /// Finds a reference picture in the DPB using `poc` and `mask`.
    pub fn find_ref_by_poc_masked(&self, poc: i32, mask: i32) -> Option<DpbEntry<T>> {
        let position =
            self.pictures().position(|p| p.is_ref() && p.pic_order_cnt_val & mask == poc);

        log::debug!("find_ref_by_poc: {}, found position {:?}", poc, position);
        Some(self.entries[position?].clone())
    }

    /// Finds a short term reference picture in the DPB using `poc`.
    pub fn find_short_term_ref_by_poc(&self, poc: i32) -> Option<DpbEntry<T>> {
        let position = self.pictures().position(|p| {
            matches!(p.reference(), Reference::ShortTerm) && p.pic_order_cnt_val == poc
        });

        log::debug!("find_short_term_ref_by_poc: {}, found position {:?}", poc, position);
        Some(self.entries[position?].clone())
    }

    /// Output every waiting picture into `out`, and forget them all: the coded video sequence ends,
    /// or decoding stops.
    pub fn drain(&mut self, out: &mut impl Extend<T>) {
        log::debug!("Draining the DPB.");

        // None stays, so none is output as a copy.
        self.mark_all_as_unused_for_ref();
        while self.bump(out) {}
        self.clear();
    }

    /// How many pictures wait for their output.
    pub fn num_waiting(&self) -> usize {
        self.pictures().filter(|pic| pic.needed_for_output).count()
    }

    /// Say what is known of the output order ([`OutputOrder`]).
    pub fn set_output_order(&mut self, order: OutputOrder) {
        self.rule.set_order(order);
    }

    /// The waiting picture that comes first in output order.
    fn first_waiting(&self) -> Option<usize> {
        let waiting =
            self.entries.iter().enumerate().filter(|(_, e)| e.0.borrow().needed_for_output);
        waiting.min_by_key(|(_, entry)| entry.0.borrow().pic_order_cnt_val).map(|(i, _)| i)
    }

    /// Output the first of the waiting pictures into `out`: the bumping process of C.5.2.4.
    /// `false` when none waits, so a caller that goes on while it answers `true` comes to an end.
    fn bump(&mut self, out: &mut impl Extend<T>) -> bool {
        let Some(first) = self.first_waiting() else { return false };
        let mut pic = self.entries[first].0.borrow_mut();
        pic.needed_for_output = false;
        log::debug!("Bumping POC {} from the dpb", pic.pic_order_cnt_val);
        self.rule.output(pic.pic_order_cnt_val);
        let stays = pic.is_ref();
        drop(pic);
        out.extend(Some(if stays {
            self.entries[first].1.clone()
        } else {
            self.entries.remove(first).1
        }));
        true
    }

    /// Whether more pictures wait for output, or one has waited for longer, than `sps` allows: the
    /// conditions that C.5.2.2 and C.5.2.3 share.
    fn over_limits(&self, sps: &Sps) -> bool {
        let highest_tid = usize::from(sps.max_sub_layers_minus1);
        let max_num_reorder_pics = u32::from(sps.max_num_reorder_pics[highest_tid]);
        // SpsMaxLatencyPictures (7-9); 0 states no limit.
        let max_latency_pictures = sps.max_latency_increase_plus1[highest_tid]
            .checked_sub(1)
            .map(|increase| max_num_reorder_pics.saturating_add(increase));

        self.num_waiting() > max_num_reorder_pics as usize
            || max_latency_pictures.is_some_and(|max| {
                self.pictures().any(|pic| pic.needed_for_output && pic.pic_latency_cnt >= max)
            })
    }

    /// Whether the first of the waiting pictures has its turn, by what the client knows of the
    /// order or else by the limits of `sps`.
    fn first_is_due(&self, sps: &Sps) -> bool {
        self.first_waiting().is_some_and(|first| {
            let timestamp = self.entries[first].0.borrow().timestamp;
            self.rule.due(timestamp, sps.states_reordering(), self.over_limits(sps))
        })
    }

    /// C.5.2.2: make room for a picture of `sps` that is about to be decoded, outputting into
    /// `out`.
    pub fn output_before_decoding(&mut self, sps: &Sps, out: &mut impl Extend<T>) {
        let highest_tid = usize::from(sps.max_sub_layers_minus1);
        let max_dec_pic_buffering = usize::from(sps.max_dec_pic_buffering_minus1[highest_tid]) + 1;

        self.remove_unused();
        while (self.entries.len() >= max_dec_pic_buffering || self.first_is_due(sps))
            && self.bump(out)
        {}
    }

    /// C.5.2.3: output into `out` the pictures whose turn has come.
    pub fn output_ready(&mut self, sps: &Sps, out: &mut impl Extend<T>) {
        while self.first_is_due(sps) && self.bump(out) {}
    }

    /// Clears the DPB, dropping all the pictures.
    pub fn clear(&mut self) {
        log::debug!("Clearing the DPB");

        self.entries.clear();
        self.rule.begin_sequence();
    }

    /// Removes all pictures which are marked as "not needed for output" and
    /// "unused for reference". See C.5.2.2
    pub fn remove_unused(&mut self) {
        log::debug!("Removing unused pictures from DPB.");
        self.entries.retain(|e| {
            let pic = e.0.borrow();
            let retain = pic.needed_for_output || pic.is_ref();
            log::debug!("Retaining pic POC: {}: {}", pic.pic_order_cnt_val, retain);
            retain
        })
    }

    /// Store a picture and its backend handle in the DPB.
    ///
    /// One that comes too late for its place in the output order of `sps`'s sequence disproves what
    /// the order was taken from.
    pub fn store_picture(
        &mut self,
        picture: Rc<RefCell<PictureData>>,
        handle: T,
        sps: &Sps,
    ) -> Result<(), String> {
        if self.entries.len() >= self.max_num_pics {
            return Err("Can't add a picture to the DPB: DPB is full.".into());
        }

        let mut pic = picture.borrow_mut();
        log::debug!(
            "Stored picture POC {:?}, the DPB length is {:?}",
            pic.pic_order_cnt_val,
            self.entries.len()
        );

        if pic.pic_output_flag {
            pic.needed_for_output = true;
            pic.pic_latency_cnt = 0;
        } else {
            pic.needed_for_output = false;
        }

        let (shown, order_count) = (pic.pic_output_flag, pic.pic_order_cnt_val);

        // C.3.4.
        // After all the slices of the current picture have been decoded, this
        // picture is marked as "used for short-term reference".
        pic.set_reference(Reference::ShortTerm);
        drop(pic);

        // C.5.2.3: the pictures shown before one that was decoded before them.
        if shown {
            self.rule.decoded(order_count, sps.states_reordering());
            for mut pic in self.pictures_mut() {
                if pic.needed_for_output && pic.pic_order_cnt_val > order_count {
                    pic.pic_latency_cnt += 1;
                }
            }
        }

        self.entries.push(DpbEntry(picture, handle));

        Ok(())
    }

    /// Returns all the references in the DPB.
    pub fn get_all_references(&self) -> Vec<DpbEntry<T>> {
        self.entries.iter().filter(|e| e.0.borrow().is_ref()).cloned().collect()
    }
}

impl<T: Clone> Default for Dpb<T> {
    fn default() -> Self {
        // See https://github.com/rust-lang/rust/issues/26925 on why this can't
        // be derived.
        Self {
            entries: Default::default(),
            max_num_pics: Default::default(),
            rule: Default::default(),
        }
    }
}

impl<T: Clone> std::fmt::Debug for Dpb<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let pics = self.entries.iter().map(|h| &h.0).enumerate().collect::<Vec<_>>();
        f.debug_struct("Dpb")
            .field("pictures", &pics)
            .field("max_num_pics", &self.max_num_pics)
            .finish()
    }
}

#[cfg(test)]
#[path = "output_tests.rs"]
mod output_tests;
