// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! Which of the order's sources decides, and what disproves one.

use super::OutputOrder;
use super::OutputRule;

fn rule(order: OutputOrder) -> OutputRule {
    let mut rule = OutputRule::default();
    rule.set_order(order);
    rule
}

const fn index(to_come: i64, decoding_times: bool) -> OutputOrder {
    OutputOrder::Indexed { to_come, decoding_times }
}

#[test]
fn the_client_decides_before_the_limits() {
    let due = |order, over_limits| rule(order).due(7, true, over_limits);
    assert_eq!([false, true].map(|over| due(OutputOrder::Stated, over)), [false, true]);
    assert_eq!([false, true].map(|over| due(OutputOrder::Decoding, over)), [true, true]);
    // An index that has every earlier picture decoded, and one that names an earlier one.
    assert_eq!([false, true].map(|over| due(index(8, false), over)), [true, true]);
    assert_eq!([false, true].map(|over| due(index(7, false), over)), [false, false]);
    // Times before zero, as a client casts them.
    assert!(rule(index(0, false)).due(-1i64 as u64, true, false));
}

#[test]
fn an_index_of_decoding_times_is_not_used_for_a_stream_that_reorders() {
    let lost = rule(index(8, true));
    assert!(!lost.due(7, true, false), "the limits decide");
    assert!(lost.due(7, true, true));
    assert!(lost.due(7, false, false), "a stream that states no reordering");
}

#[test]
fn a_picture_that_comes_too_late_disproves_the_index_and_then_the_limits() {
    let mut rule = rule(index(100, true));
    rule.output(8);
    rule.decoded(8, false);
    assert!(rule.due(7, false, false), "an equal count is no later picture");
    rule.decoded(4, false);
    assert!(!rule.due(7, false, false), "the index is wrong");
    assert!(rule.due(7, false, true), "the limits decide");
    rule.set_order(index(200, true));
    assert!(!rule.due(7, false, false), "saying more of the same index doesn't mend it");

    rule.output(4);
    rule.decoded(6, false);
    assert!(!rule.due(7, false, true), "the limits are wrong too: only a full buffer outputs");

    rule.restart();
    assert!(rule.due(7, false, false), "elsewhere in the stream it is believed again");
}

#[test]
fn order_counts_are_compared_within_a_sequence() {
    let mut rule = rule(index(100, false));
    rule.output(80);
    rule.begin_sequence();
    rule.decoded(0, true);
    assert!(rule.due(7, true, false));
}

#[test]
fn a_live_stream_disproves_nothing() {
    let mut rule = rule(OutputOrder::Decoding);
    rule.output(8);
    rule.decoded(4, true);
    assert!(rule.due(7, true, false));
    rule.set_order(OutputOrder::Stated);
    assert!(rule.due(7, true, true));
}
