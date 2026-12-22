// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! The reference picture lists of a P or B slice (8.3.4). Where list 0 has fewer active entries
//! than the picture has current references, a picture that references itself
//! (`pps_curr_pic_ref_enabled_flag`) is the last active entry (equation 8-9), where it was written
//! past them. More current references than the 8 of A.4.1 e) are refused, where more than the
//! temporary lists hold panicked. A dependent slice segment has the lists of the slice it belongs
//! to.
//!
//! A list reads as its entries in order: a DPB picture's number, `CUR` for the current picture, `-`
//! for an entry with no picture before one that has.

use std::cell::RefCell;
use std::io::Cursor;
use std::rc::Rc;

use crate::codec::h265::dpb::DpbEntry;
use crate::codec::h265::parser::Nalu;
use crate::codec::h265::parser::Pps;
use crate::codec::h265::parser::RefPicListModification;
use crate::codec::h265::parser::Slice;
use crate::codec::h265::parser::SliceHeader;
use crate::codec::h265::parser::SliceType;
use crate::codec::h265::picture::PictureData;
use crate::decoder::stateless::h265::ref_pic_set_tests::parameter_sets;
use crate::decoder::stateless::h265::RefPicListEntry;
use crate::decoder::stateless::h265::RefPicSet;

/// A slice header of type `type_` with `active` active entries in each of its lists, whose picture
/// has `num_pic_total_curr` current references.
fn header(type_: SliceType, active: u8, num_pic_total_curr: u32) -> SliceHeader {
    SliceHeader {
        type_,
        num_ref_idx_l0_active_minus1: active - 1,
        num_ref_idx_l1_active_minus1: active - 1,
        num_pic_total_curr,
        ..Default::default()
    }
}

/// Lists 0 and 1 of a slice of `header`, in a picture that references the DPB pictures `0..before`,
/// all before it in output order, and itself where `itself`.
fn lists(before: u32, itself: bool, header: &SliceHeader) -> Result<[String; 2], String> {
    let mut rps =
        RefPicSet::<u32> { num_poc_st_curr_before: before as usize, ..Default::default() };
    for (picture, entry) in (0..before).zip(&mut rps.ref_pic_set_st_curr_before) {
        *entry = Some(DpbEntry(Rc::new(RefCell::new(PictureData::default())), picture));
    }

    let mut pps = Pps::clone(&parameter_sets());
    pps.scc_extension_flag = itself;
    pps.scc_extension.curr_pic_ref_enabled_flag = itself;

    let lists = rps
        .build_ref_pic_lists(header, &pps, &PictureData::default())
        .map_err(|e| e.to_string())?;
    Ok([lists.ref_pic_list0, lists.ref_pic_list1].map(|list| {
        let entries = list.iter().map(|entry| match entry {
            Some(RefPicListEntry::DpbEntry(entry)) => entry.1.to_string(),
            Some(RefPicListEntry::CurrentPicture(_)) => "CUR".into(),
            None => "-".into(),
        });
        entries.collect::<Vec<_>>().join(" ").trim_end_matches([' ', '-']).into()
    }))
}

/// List 0 ends in the current picture where its active entries leave out some of the current
/// references, and is the round of equation 8-8 where they don't. List 1 has no such rule.
#[test]
fn a_picture_that_references_itself_is_the_last_entry_of_a_shorter_list_0() {
    for (before, active, list0, list1) in [
        (1, 1, "CUR", "0"),
        (3, 1, "CUR", "0"),
        (3, 2, "0 CUR", "0 1"),
        (3, 3, "0 1 CUR", "0 1 2"),
        (3, 4, "0 1 2 CUR", "0 1 2 CUR"),
        (3, 6, "0 1 2 CUR 0 1", "0 1 2 CUR 0 1"),
    ] {
        let case = format!("{before} pictures and itself, {active} active");
        let p = lists(before, true, &header(SliceType::P, active, before + 1));
        assert_eq!(p, Ok([list0.into(), String::new()]), "{case}");
        let b = lists(before, true, &header(SliceType::B, active, before + 1));
        assert_eq!(b, Ok([list0.into(), list1.into()]), "{case}");
    }
}

/// A list 0 stated entry by entry is taken as stated, and so is the list of a picture that doesn't
/// reference itself.
#[test]
fn no_other_shorter_list_0_ends_in_the_current_picture() {
    let stated = SliceHeader {
        ref_pic_list_modification: RefPicListModification {
            ref_pic_list_modification_flag_l0: true,
            list_entry_l0: vec![3, 1],
            ..Default::default()
        },
        ..header(SliceType::P, 2, 4)
    };
    assert_eq!(lists(3, true, &stated), Ok(["CUR 1".into(), String::new()]));
    let plain = header(SliceType::P, 2, 3);
    assert_eq!(lists(3, false, &plain), Ok(["0 1".into(), String::new()]));
}

/// The most active entries, over the most current references: the current picture's entry in the
/// temporary list is then the last that list holds.
#[test]
fn the_longest_lists_are_built() {
    let b = header(SliceType::B, 15, 8);
    let rounds = "0 1 2 3 4 5 6 7 0 1 2 3 4 5 6";
    assert_eq!(lists(8, false, &b), Ok([rounds.into(), rounds.into()]));
    let rounds = "0 1 2 3 4 5 6 CUR 0 1 2 3 4 5 6";
    assert_eq!(lists(7, true, &b), Ok([rounds.into(), rounds.into()]));
}

/// NumPicTotalCurr past 8 is refused, whether the temporary lists could hold as many or not.
#[test]
fn more_than_eight_current_references_are_refused() {
    for type_ in [SliceType::P, SliceType::B] {
        for count in [9, 16, 17, 33] {
            let refused = lists(8, false, &header(type_, 1, count)).expect_err("too many");
            let why = format!("NumPicTotalCurr {count} ");
            assert!(refused.contains(&why), "{type_:?}, {count}: {refused}");
        }
    }
}

/// A dependent slice segment's header states no references: they are those of the slice it belongs
/// to, whose lists it then has.
#[test]
fn a_dependent_slice_segment_has_the_lists_of_its_slice() {
    let stated = SliceHeader {
        ref_pic_list_modification: RefPicListModification {
            ref_pic_list_modification_flag_l0: true,
            list_entry_l0: vec![2],
            ..Default::default()
        },
        ..header(SliceType::P, 1, 3)
    };
    for (itself, independent, list0) in
        [(true, header(SliceType::P, 1, 3), "CUR"), (false, stated, "2")]
    {
        // A TRAIL_R NAL unit, for its type alone.
        let nalu = Nalu::next(&mut Cursor::new(&[0, 0, 0, 1, 2, 1, 0x80][..])).expect("a NAL unit");
        let header = SliceHeader { dependent_slice_segment_flag: true, ..Default::default() };
        let mut dependent = Slice { header, nalu };
        dependent.replace_header(independent.clone()).expect("a dependent slice segment");
        let before = 3 - u32::from(itself);
        let expected = Ok([list0.into(), String::new()]);
        assert_eq!(lists(before, itself, &independent), expected);
        assert_eq!(lists(before, itself, &dependent.header), expected);
    }
}
