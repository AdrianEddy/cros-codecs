// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! How frames, field pairs and fields without a partner leave the decoder, beside a model that
//! is H.264 C.4 and 8.2.5 written out: every picture once, in output order, none later than C.4 has
//! it, no more frame buffers in use than C.4 uses, and the same fields marked as references.
//!
//! The one difference: C.4 outputs fields, the decoder pictures. A pair comes out with the second
//! of its fields, and a field that C.4 outputs without storing it waits until the next picture
//! shows whether it has a partner.

use crate::codec::h264::picture::Field;
use crate::codec::h264::picture::Reference;
use crate::codec::output_order::OutputOrder;
use crate::decoder::stateless::h264::coded_fields::for_each_seed;
use crate::decoder::stateless::h264::coded_fields::parameter_sets;
use crate::decoder::stateless::h264::coded_fields::Coded;
use crate::decoder::stateless::h264::coded_fields::Player;
use crate::decoder::stateless::h264::coded_fields::Random;
use crate::decoder::stateless::h264::coded_fields::Shape;
use crate::decoder::stateless::h264::coded_fields::MAX_FRAME_NUM;
use crate::decoder::stateless::host_backend::HostBackend;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Mark {
    Short,
    Long(u32),
}

/// A field in a frame buffer that is marked as a reference: the picture that it is of, and
/// whether it is the bottom field. A frame is two of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Marked {
    unit: usize,
    bottom: bool,
    mark: Mark,
}

/// A frame buffer.
#[derive(Clone, Debug, Default)]
struct Buffer {
    /// The pictures in it that are "needed for output": their number and order count.
    waiting: Vec<(usize, i32)>,
    marked: Vec<Marked>,
    frame_num: u32,
    /// Coded as a frame, or a complementary pair.
    whole: bool,
    nonexisting: bool,
}

impl Buffer {
    fn is_reference(&self) -> bool {
        !self.marked.is_empty()
    }

    /// Both fields are marked alike: a frame can refer to it.
    fn is_frame_reference(&self) -> bool {
        self.whole && self.marked.len() == 2 && self.marked[0].mark == self.marked[1].mark
    }
}

/// What a memory management control operation does (8.2.5.4), by what it names.
#[derive(Clone, Copy, Debug)]
pub(super) enum Effect {
    Unmark(Marked),
    Assign(Marked, u32),
    Limit(u32),
    Own(u32),
}

/// C.4, with the marking of 8.2.5.
#[derive(Clone, Debug)]
struct Model {
    size: usize,
    refs: usize,
    /// In decoding order.
    buffers: Vec<Buffer>,
    decoded: usize,
    /// Whether the stream leaves room for what it stores, so far.
    conforms: bool,
    /// How many frames were inferred for gaps.
    left_out: usize,
    /// `MaxLongTermFrameIdx` plus 1.
    long_term_limit: u32,
}

impl Model {
    fn new(refs: u32, buffering: u32) -> Self {
        let (size, refs) = (buffering.max(1) as usize, refs.max(1) as usize);
        Self {
            size,
            refs,
            buffers: Vec::new(),
            decoded: 0,
            conforms: true,
            left_out: 0,
            long_term_limit: 0,
        }
    }

    fn references(&self) -> usize {
        self.buffers.iter().filter(|b| b.is_reference()).count()
    }

    fn marked(&self) -> Vec<Marked> {
        let existing = self.buffers.iter().filter(|b| !b.nonexisting);
        let mut marked: Vec<_> = existing.flat_map(|b| b.marked.iter().copied()).collect();
        marked.sort();
        marked
    }

    /// 8.2.5.3. The smallest FrameNumWrap is that of the first decoded.
    fn slide(&mut self) {
        if self.references() == self.refs {
            let is_short = |b: &&mut Buffer| b.marked.iter().any(|m| m.mark == Mark::Short);
            match self.buffers.iter_mut().find(is_short) {
                Some(buffer) => buffer.marked.clear(),
                None => self.conforms = false,
            }
        }
    }

    /// 8.2.5.4, for `own`, the buffer of the current picture if its first field is there already.
    fn apply(&mut self, effects: &[Effect], own: Option<usize>) -> Mark {
        let mut mark = Mark::Short;
        for effect in effects {
            match *effect {
                Effect::Unmark(field) => {
                    self.buffers.iter_mut().for_each(|b| b.marked.retain(|m| *m != field));
                }
                Effect::Assign(field, index) => {
                    let of = self.buffers.iter().position(|b| b.marked.contains(&field));
                    self.free(index, of);
                    let fields = self.buffers[of.unwrap()].marked.iter_mut();
                    fields.filter(|m| **m == field).for_each(|m| m.mark = Mark::Long(index));
                }
                Effect::Limit(limit) => {
                    self.long_term_limit = limit;
                    let stays = |m: &Marked| !matches!(m.mark, Mark::Long(i) if i >= limit);
                    self.buffers.iter_mut().for_each(|b| b.marked.retain(stays));
                }
                Effect::Own(index) => {
                    self.free(index, own);
                    mark = Mark::Long(index);
                }
            }
        }
        mark
    }

    /// The long-term index goes to another frame than that in the buffer `but`.
    fn free(&mut self, index: u32, but: Option<usize>) {
        for (i, buffer) in self.buffers.iter_mut().enumerate() {
            if Some(i) != but {
                buffer.marked.retain(|m| m.mark != Mark::Long(index));
            }
        }
    }

    fn empty_unused(&mut self) {
        self.buffers.retain(|b| b.is_reference() || !b.waiting.is_empty());
    }

    fn first_waiting(&self) -> Option<i32> {
        self.buffers.iter().flat_map(|b| &b.waiting).map(|w| w.1).min()
    }

    /// C.4.5.3.
    fn bump(&mut self, out: &mut Vec<usize>) {
        let first = self.first_waiting().expect("a picture to output");
        for buffer in &mut self.buffers {
            if let Some(i) = buffer.waiting.iter().position(|w| w.1 == first) {
                out.push(buffer.waiting.remove(i).0);
                break;
            }
        }
        self.empty_unused();
    }

    fn bump_until_empty(&mut self, out: &mut Vec<usize>) {
        while self.buffers.len() == self.size {
            if self.first_waiting().is_none() {
                // References fill it.
                self.conforms = false;
                return;
            }
            self.bump(out);
        }
    }

    /// Decode `pic`, and answer what is output: the number of each access unit.
    fn decode(&mut self, pic: &Coded, effects: &[Effect]) -> Vec<usize> {
        let mut out = Vec::new();
        let unit = self.decoded;
        let waiting = (unit, pic.count);
        self.decoded += 1;
        // C.4.2.
        for before in (1..=pic.gap).rev() {
            self.slide();
            self.empty_unused();
            self.bump_until_empty(&mut out);
            let unit = usize::MAX - self.left_out;
            self.left_out += 1;
            let marked = [false, true].map(|bottom| Marked { unit, bottom, mark: Mark::Short });
            self.buffers.push(Buffer {
                marked: marked.into(),
                frame_num: (pic.frame_num + MAX_FRAME_NUM - before) % MAX_FRAME_NUM,
                whole: true,
                nonexisting: true,
                ..Default::default()
            });
        }
        // C.4.4.
        let first = pic.second.then(|| unit - 1);
        let holds_first = |b: &Buffer| b.waiting.iter().any(|w| Some(w.0) == first);
        let mut mark = Mark::Short;
        if pic.idr || pic.resets {
            self.long_term_limit = u32::from(pic.long_term);
            if pic.long_term {
                mark = Mark::Long(0);
            }
            self.buffers.iter_mut().for_each(|b| b.marked.clear());
            self.empty_unused();
            if pic.discards {
                self.buffers.clear();
            }
            while !self.buffers.is_empty() {
                self.bump(&mut out);
            }
        } else if !effects.is_empty() {
            let own = self.buffers.iter().position(holds_first);
            mark = self.apply(effects, own);
        } else if pic.reference && !pic.second {
            self.slide();
        }
        self.empty_unused();
        let fields: &[bool] = match pic.shape {
            Shape::Frame => &[false, true],
            Shape::Top => &[false],
            Shape::Bottom => &[true],
        };
        let marked = fields.iter().map(|&bottom| Marked { unit, bottom, mark });
        let marked: Vec<_> = marked.filter(|_| pic.reference).collect();
        // C.4.5.1 and C.4.5.2: a second field whose first one is still in the DPB.
        if let Some(buffer) = self.buffers.iter_mut().find(|b| holds_first(b)) {
            buffer.waiting.push(waiting);
            buffer.marked.extend(marked);
            buffer.whole = true;
            return out;
        }
        // C.4.5.1.
        if pic.reference {
            self.bump_until_empty(&mut out);
        }
        // C.4.5.2.
        while self.buffers.len() == self.size {
            if self.first_waiting().is_none_or(|first| pic.count < first) {
                out.push(unit);
                return out;
            }
            self.bump(&mut out);
        }
        self.buffers.push(Buffer {
            waiting: vec![waiting],
            marked,
            // 7.4.3: that of a picture with operation 5 is 0 from then on.
            frame_num: if pic.resets { 0 } else { pic.frame_num },
            whole: pic.shape == Shape::Frame,
            nonexisting: false,
        });
        out
    }
}

pub(super) type Picture = (Coded, Vec<Effect>);

/// The first field or frame of each picture that the decoder is to output, by the access unit
/// after which it does, with one more for the flush.
fn pictures(coded: &[Picture], output: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let paired = |i: usize| coded.get(i + 1).is_some_and(|next| next.0.second);
    let mut pictures = vec![Vec::new(); output.len()];
    for (i, units) in output.iter().enumerate() {
        for &unit in units {
            if coded[unit].0.second {
                pictures[i].push(unit - 1);
            } else if unit == i && coded[unit].0.shape != Shape::Frame && !paired(unit) {
                // Output without being stored. The decoder waits for a partner.
                pictures[i + 1].push(unit);
            } else if !paired(unit) {
                pictures[i].push(unit);
            }
        }
    }
    pictures
}

/// What is output after each picture and at the end, how many frame buffers are in use then, and
/// the fields that are marked.
type Run = (Vec<Vec<usize>>, Vec<usize>, Vec<Vec<Marked>>);

fn model(coded: &[Picture], refs: u32, buffering: u32) -> Run {
    let mut model = Model::new(refs, buffering);
    let (mut output, mut used, mut marked) = (Vec::new(), Vec::new(), Vec::new());
    for (pic, effects) in coded {
        output.push(model.decode(pic, effects));
        used.push(model.buffers.len());
        marked.push(model.marked());
    }
    let mut last = Vec::new();
    while model.first_waiting().is_some() {
        model.bump(&mut last);
    }
    output.push(last);
    (pictures(coded, &output), used, marked)
}

/// Decode `coded`, and answer as [`model`] does.
fn decoder(coded: &[Picture], sets: &[u8], order: OutputOrder, finishes: bool) -> Run {
    let mut player = Player::new(HostBackend::default(), sets);
    player.set_order(order);
    let (mut output, mut used, mut marked) = (Vec::new(), Vec::new(), Vec::new());
    let take = |player: &mut Player| player.shown.drain(..).map(|shown| shown.0).collect();
    for (i, (pic, _)) in coded.iter().enumerate() {
        let decoded = if finishes { player.decode(i, pic) } else { player.feed(i, &pic.unit()) };
        decoded.unwrap_or_else(|e| panic!("picture {i}: {e}"));
        output.push(take(&mut player));
        let entries = player.decoder.codec.dpb.entries();
        used.push(entries.iter().filter(|e| !e.pic.borrow().is_second_field()).count());
        let fields = entries.iter().filter_map(|entry| {
            let pic = entry.pic.borrow();
            let mark = match pic.reference() {
                Reference::None => return None,
                Reference::ShortTerm => Mark::Short,
                Reference::LongTerm => Mark::Long(pic.long_term_frame_idx),
            };
            let surface = entry.reference.as_ref()?.picture.decoded_at as usize;
            let bottom = pic.field == Field::Bottom;
            let whole = coded[surface].0.shape == Shape::Frame;
            let is_second = !whole && (coded[surface].0.shape == Shape::Bottom) != bottom;
            Some(Marked { unit: surface + usize::from(is_second), bottom, mark })
        });
        let mut fields: Vec<_> = fields.collect();
        fields.sort();
        marked.push(fields);
    }
    player.flush();
    output.push(take(&mut player));
    (output, used, marked)
}

/// The place of a picture in the output: its coded video sequence and order count.
fn places(coded: &[Picture]) -> Vec<(usize, i32)> {
    let mut sequence = 0;
    let place = |(pic, _): &Picture| {
        sequence += usize::from(pic.idr || pic.resets);
        (sequence, pic.count)
    };
    coded.iter().map(place).collect()
}

/// Whether C.4 outputs `coded` in output order, as it does for a stream that conforms.
fn conforms(coded: &[Picture], refs: u32, buffering: u32) -> bool {
    let places = places(coded);
    let mut model = Model::new(refs, buffering);
    let mut output = Vec::new();
    for (pic, effects) in coded {
        output.extend(model.decode(pic, effects));
        if !model.conforms || model.references() > model.refs {
            return false;
        }
    }
    while model.first_waiting().is_some() {
        model.bump(&mut output);
    }
    output.windows(2).all(|w| places[w[0]] < places[w[1]])
}

/// Random operations of `pic`, which comes after what `model` has decoded: what they do, and how
/// the stream says it (7.3.3.3), by the numbers of 8.2.4.1.
fn operations(random: &mut Random, model: &Model, pic: &Coded) -> (Vec<Effect>, Vec<Vec<u32>>) {
    let (mut effects, mut operations) = (Vec::new(), Vec::new());
    let mut model = model.clone();
    let is_frame = pic.shape == Shape::Frame;
    let own = pic.second.then(|| model.buffers.len() - 1);
    let number = |of_frame: i64, bottom: bool| match pic.shape {
        Shape::Frame => of_frame,
        shape => 2 * of_frame + i64::from((shape == Shape::Bottom) == bottom),
    };
    let wrap = |buffer: &Buffer| {
        let wraps = buffer.frame_num > pic.frame_num;
        i64::from(buffer.frame_num) - if wraps { i64::from(MAX_FRAME_NUM) } else { 0 }
    };
    let own_number =
        if is_frame { i64::from(pic.frame_num) } else { 2 * i64::from(pic.frame_num) + 1 };

    let mut say = |model: &mut Model, effect: Effect| {
        let of = |model: &Model, field: Marked| {
            let buffer = model.buffers.iter().find(|b| b.marked.contains(&field)).unwrap();
            number(wrap(buffer), field.bottom)
        };
        // For a frame both fields of a frame are named at once, here by its top field.
        let is_named = |field: &Marked| !is_frame || !field.bottom;
        let named = match effect {
            Effect::Unmark(field) => is_named(&field).then(|| match field.mark {
                Mark::Short => vec![1, (own_number - of(model, field) - 1) as u32],
                Mark::Long(index) => vec![2, number(index.into(), field.bottom) as u32],
            }),
            Effect::Assign(field, index) => {
                let less = (own_number - of(model, field) - 1) as u32;
                is_named(&field).then(|| vec![3, less, index])
            }
            Effect::Limit(limit) => Some(vec![4, limit]),
            Effect::Own(index) => Some(vec![6, index]),
        };
        operations.extend(named);
        model.apply(&[effect], own);
        effects.push(effect);
    };

    // What a frame can name are frames, what a field can name are fields. Not its own first field.
    let can_be_named = |model: &Model| -> Vec<Vec<Marked>> {
        let buffers = model.buffers.iter().enumerate().filter(|(i, b)| {
            Some(*i) != own
                && !b.nonexisting
                && if is_frame { b.is_frame_reference() } else { b.is_reference() }
        });
        buffers.map(|(_, b)| b.marked.clone()).collect()
    };
    if model.long_term_limit == 0 || random.one_in(8) {
        say(&mut model, Effect::Limit(random.below(3)));
    }
    for _ in 0..random.below(3) {
        let Some(fields) = random.pick(&can_be_named(&model)).cloned() else { break };
        let index = random.below(model.long_term_limit.max(1));
        let assigns = model.long_term_limit > 0 && fields.iter().all(|f| f.mark == Mark::Short);
        if assigns && random.one_in(2) {
            // 7.4.3.3: both fields of a frame get the same index.
            for field in fields {
                say(&mut model, Effect::Assign(field, index));
            }
        } else if is_frame || random.one_in(2) {
            for field in fields {
                say(&mut model, Effect::Unmark(field));
            }
        } else {
            say(&mut model, Effect::Unmark(*random.pick(&fields).unwrap()));
        }
    }
    // Room for the picture itself.
    while own.is_none() && model.references() >= model.refs {
        let Some(fields) = can_be_named(&model).into_iter().next() else { break };
        for field in fields {
            say(&mut model, Effect::Unmark(field));
        }
    }
    let of_first = own.and_then(|own| model.buffers[own].marked.first().map(|m| m.mark));
    match of_first {
        Some(Mark::Long(index)) => say(&mut model, Effect::Own(index)),
        None if model.long_term_limit > 0 && random.one_in(3) => {
            let index = random.below(model.long_term_limit);
            say(&mut model, Effect::Own(index));
        }
        _ => (),
    }
    (effects, operations)
}

/// Random pictures of a stream that conforms. One that is `usual` has no gap in frame_num and no
/// reference field without a partner, and no IDR picture discards what waits.
pub(super) fn stream(random: &mut Random, refs: u32, buffering: u32, usual: bool) -> Vec<Picture> {
    let mut coded: Vec<Picture> = Vec::new();
    // The frame_num of the reference before (7.4.3), and the places taken in this sequence.
    let (mut prev_ref, mut taken) = (0, Vec::new());
    for group in 0..30 {
        let before = coded.iter().fold(Model::new(refs, buffering), |mut model, (pic, effects)| {
            model.decode(pic, effects);
            model
        });
        // The sliding window can't make room among long-term references (7.4.3.3).
        let is_long = |b: &Buffer| b.marked.iter().all(|m| m.mark != Mark::Short);
        let all_long = before.buffers.iter().filter(|b| b.is_reference()).all(is_long);
        let needs_operations = before.references() == before.refs && all_long;
        let shape = [Shape::Frame, Shape::Top, Shape::Bottom][random.below(3) as usize];
        let begins = group == 0 || random.one_in(15);
        let reference = begins || random.one_in(2);
        let pair = shape != Shape::Frame && ((usual && reference) || !random.one_in(3));
        let mut first = Coded::new(shape, reference, 0, 0);
        let last = coded.last().map(|last| last.0.clone());
        let lone = last.filter(|last| last.shape != Shape::Frame && !last.second);
        if begins {
            let discards = group > 0 && random.one_in(2) && !usual;
            let long_term = refs > 0 && random.one_in(3);
            first = Coded { discards, long_term, ..Coded::idr(shape) };
            (prev_ref, taken) = (0, vec![0]);
        } else {
            first.gap = if random.one_in(10) && !needs_operations && !usual {
                1 + random.below(2)
            } else {
                0
            };
            first.resets = first.reference && random.one_in(10);
            first.frame_num = (prev_ref + first.gap + 1) % MAX_FRAME_NUM;
            match &lone {
                // 3.37: with operation 5 it is no second field, though it follows a first one.
                Some(lone) if first.resets && lone.reference && !lone.resets && pair => {
                    first.gap = 0;
                    first.frame_num = lone.frame_num;
                    first.shape = lone.shape.opposite();
                }
                // It would be the second field of a pair (3.36).
                Some(lone) if !lone.reference && !first.reference && first.gap == 0 => {
                    first.shape = if shape == Shape::Frame { shape } else { lone.shape };
                }
                _ => (),
            }
            prev_ref = match first.reference {
                true => first.frame_num,
                false => (prev_ref + first.gap) % MAX_FRAME_NUM,
            };
        }
        let highest = taken.iter().max().unwrap() + 1;
        for attempt in 0.. {
            let place = if attempt < 8 { random.below(highest + 2) } else { highest };
            // The second field can be the one with the lower count.
            let [count, other] = if random.one_in(3) && pair { [1, 0] } else { [0, 1] };
            let mut first = first.clone();
            if !first.idr {
                if taken.contains(&place) {
                    continue;
                }
                first.lsb = 4 * place + count;
                first.count = if first.resets { 0 } else { first.lsb as i32 };
            }
            let plain = first.idr || first.resets || first.gap > 0 || !first.reference;
            let mut effects = Vec::new();
            if !plain && (needs_operations || (attempt < 8 && refs > 0 && random.one_in(2))) {
                (effects, first.operations) = operations(random, &before, &first);
            }
            let mut group = vec![(first.clone(), effects)];
            if pair {
                let starts_over = first.idr || first.resets;
                let lsb = if starts_over { 1 } else { 4 * place + other };
                let frame_num = if first.resets { 0 } else { first.frame_num };
                let second = Coded::new(first.shape.opposite(), first.reference, frame_num, lsb);
                let mut second = Coded { second: true, ..second };
                let mut model = before.clone();
                model.decode(&first, &group[0].1);
                let first_is_long = model
                    .buffers
                    .last()
                    .is_some_and(|b| b.marked.iter().any(|m| m.mark != Mark::Short));
                let mut effects = Vec::new();
                if first.reference && (first_is_long || (refs > 0 && random.one_in(3))) {
                    (effects, second.operations) = operations(random, &model, &second);
                }
                group.push((second, effects));
            }
            let with = [&coded[..], &group].concat();
            if conforms(&with, refs, buffering) {
                coded = with;
                if first.resets {
                    (prev_ref, taken) = (0, vec![0]);
                } else if !first.idr {
                    taken.push(place);
                }
                break;
            }
            assert!(attempt < 200, "the last place of all is always right");
        }
    }
    coded
}

/// The most pictures that precede one in decoding order and follow it in output order.
fn reordering(coded: &[Picture]) -> u32 {
    let places = places(coded);
    let firsts: Vec<usize> = (0..coded.len()).filter(|&i| !coded[i].0.second).collect();
    let after = |&i: &usize| {
        let later = |&&j: &&usize| j < i && places[j].0 == places[i].0 && places[j] > places[i];
        firsts.iter().filter(later).count() as u32
    };
    firsts.iter().map(after).max().unwrap()
}

#[test]
fn pictures_leave_the_buffer_as_the_standard_has_it() {
    let counts = for_each_seed(4000, |seed| check_stream(seed));
    assert!(counts.iter().all(|&count| count > 1000), "{counts:?}");
}

/// Compare the decoder with the model for the stream of this seed. Answers how many fields C.4
/// outputs without storing them, how many have no partner, and how many operations there are.
fn check_stream(seed: u64) -> [usize; 3] {
    let mut random = Random::of(seed);
    // `max_dec_frame_buffering`, then `max_num_ref_frames`.
    let buffering = random.below(5);
    let refs = random.below(buffering + 1);
    let coded = stream(&mut random, refs, buffering, false);
    let expected = model(&coded, refs, buffering);
    let about = || {
        let pics: Vec<_> = coded.iter().enumerate().collect();
        format!("seed {seed}, {refs} references in {buffering}: {pics:#?}")
    };

    // A stream that states no reordering less than its buffer: C.4 to the letter.
    let exact = if buffering > 0 {
        let sets = parameter_sets(refs, buffering, buffering, true);
        let exact = decoder(&coded, &sets, OutputOrder::Stated, true);
        for i in 0..coded.len() {
            assert_eq!(exact.2[i], expected.2[i], "marked after {i}: {}", about());
        }
        assert_eq!(exact, expected, "{}", about());
        assert!(exact.1.iter().all(|&used| used <= buffering as usize), "{}", about());
        // A client that doesn't say where access units end gets the same pictures.
        let plain = decoder(&coded, &sets, OutputOrder::Stated, false).0;
        assert_eq!(plain.concat(), exact.0.concat(), "{}", about());
        exact.0
    } else {
        expected.0
    };

    // One that states its reordering: the same pictures in the same order, none later. Those
    // that an IDR picture would have discarded can be out before it.
    let places = places(&coded);
    let after = |output: &[Vec<usize>]| {
        let mut after = vec![None; coded.len()];
        for (i, pictures) in output.iter().enumerate() {
            for &picture in pictures {
                assert_eq!(after[picture].replace(i), None, "twice: {}", about());
            }
        }
        after
    };
    let exact = after(&exact);
    let sets = parameter_sets(refs, reordering(&coded), buffering, true);
    let early = decoder(&coded, &sets, OutputOrder::Stated, true).0;
    let in_order = early.concat().windows(2).all(|w| places[w[0]] < places[w[1]]);
    assert!(in_order, "{early:?}: {}", about());
    for (early, exact) in after(&early).into_iter().zip(&exact) {
        assert!(exact.is_none_or(|exact| early.is_some_and(|i| i <= exact)), "{}", about());
    }

    // A client that wants the decoding order has each picture once it is whole.
    let live = after(&decoder(&coded, &sets, OutputOrder::Decoding, true).0);
    let mut alone = 0;
    for (i, (pic, _)) in coded.iter().enumerate() {
        let paired = coded.get(i + 1).is_some_and(|next| next.0.second);
        let waits = pic.shape != Shape::Frame;
        let expected = (!pic.second).then_some(i + usize::from(waits));
        assert_eq!(live[i], expected, "picture {i}: {}", about());
        alone += usize::from(waits && !paired && !pic.second);
    }

    let mut model = Model::new(refs, buffering);
    let straight_out = coded.iter().enumerate().filter(|(i, (pic, effects))| {
        model.decode(pic, effects).contains(i) && pic.shape != Shape::Frame
    });
    let straight_out = straight_out.count();
    [straight_out, alone, coded.iter().map(|(_, effects)| effects.len()).sum()]
}

/// Two reference frames fill a buffer of two, and a non-reference pair goes between them in output
/// order. C.4.5.2 outputs both its fields without storing them.
#[test]
fn a_non_reference_pair_comes_out_of_a_full_buffer() {
    for (refs, reorder, buffering) in [(1, 0, 1), (1, 1, 1), (1, 1, 2), (2, 1, 2), (2, 2, 3)] {
        for first in [Shape::Top, Shape::Bottom] {
            let pair = |reference, frame_num, lsb| {
                let second = Coded::new(first.opposite(), reference, frame_num, lsb + 1);
                [Coded::new(first, reference, frame_num, lsb), second]
            };
            let [_, second] = pair(true, 0, 0);
            let mut coded = vec![Coded::idr(first), second];
            for group in 0..4 {
                // With no reordering the pair follows its reference in output order too.
                let [reference, other] = if reorder == 0 { [4, 8] } else { [8, 4] };
                coded.extend(pair(true, group + 1, 8 * group + reference));
                coded.extend(pair(false, group + 2, 8 * group + other));
            }
            let sets = parameter_sets(refs, reorder, buffering, false);
            let mut player = Player::new(HostBackend::default(), &sets);
            for (time, pic) in coded.iter().enumerate() {
                player.feed(time, &pic.unit()).unwrap();
            }
            player.flush();
            let expected: &[usize] = if reorder == 0 {
                &[0, 2, 4, 6, 8, 10, 12, 14, 16]
            } else {
                &[0, 4, 2, 8, 6, 12, 10, 16, 14]
            };
            let expected: Vec<_> = expected.iter().map(|&time| (time, None)).collect();
            assert_eq!(player.shown, expected, "{refs} {reorder} {buffering} {first:?}");
        }
    }
}
