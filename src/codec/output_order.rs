// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! When a picture that waits in a decoded picture buffer has its turn, for the codecs that reorder.

/// What the client knows of the order its stream's pictures are shown in.
///
/// Whatever it says, pictures come out by their order counts; it only decides how soon. And a
/// buffer without room for the next picture outputs one in any case.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OutputOrder {
    /// Nothing. A picture comes out once the stream's own reorder limits say that no later one can
    /// precede it.
    #[default]
    Stated,
    /// It is the decoding order, as a live stream's is. Each picture comes out once it is whole.
    Decoding,
    /// The client has an index of the pictures, as a container does. A picture comes out once
    /// every one before it was decoded, and not before, even where the stream states a limit that
    /// is too low.
    Indexed {
        /// The earliest timestamp of those that are still to come, the one being decoded among
        /// them until its access unit is finished. Timestamps are compared as signed numbers.
        to_come: i64,
        /// Whether the timestamps are only the times the pictures are decoded at, the index stating
        /// no others. For a stream that states reordering it has lost the order then, and isn't
        /// used.
        decoding_times: bool,
    },
}

/// The rule by which one buffer outputs its pictures.
///
/// An index can be wrong, and so can the limits. Both show in a picture that is decoded after one
/// it should have preceded. Then the next rule takes over until [`Self::restart`]: the stream's
/// limits after the index, and after them a buffer that is full, which is C.4.5.3 of H.264 and the
/// last condition of C.5.2.2 of H.265.
#[derive(Clone, Debug, Default)]
pub(crate) struct OutputRule {
    order: OutputOrder,
    index_disproved: bool,
    limits_disproved: bool,
    /// The highest order count output in the current coded video sequence.
    last_output: Option<i32>,
}

impl OutputRule {
    pub(crate) fn set_order(&mut self, order: OutputOrder) {
        self.order = order;
    }

    #[cfg(test)]
    pub(crate) fn is_disproved(&self) -> bool {
        self.index_disproved || self.limits_disproved
    }

    /// The order counts start over.
    pub(crate) fn begin_sequence(&mut self) {
        self.last_output = None;
    }

    /// Decoding goes on elsewhere in the stream.
    pub(crate) fn restart(&mut self) {
        *self = Self { order: self.order, ..Default::default() };
    }

    /// The earliest timestamp still to come, where the index is to be believed for a stream that
    /// states `reorders`.
    fn index(&self, reorders: bool) -> Option<i64> {
        match self.order {
            OutputOrder::Indexed { to_come, decoding_times }
                if !self.index_disproved && !(decoding_times && reorders) =>
            {
                Some(to_come)
            }
            _ => None,
        }
    }

    /// A picture at `order_count`, to be shown, was decoded.
    pub(crate) fn decoded(&mut self, order_count: i32, reorders: bool) {
        if self.order == OutputOrder::Decoding
            || self.last_output.is_none_or(|last| order_count >= last)
        {
            return;
        }
        log::debug!("a picture at {order_count} was decoded after one it precedes was output");
        if self.index(reorders).is_some() {
            self.index_disproved = true;
        } else {
            self.limits_disproved = true;
        }
    }

    /// The picture at `order_count` was output.
    pub(crate) fn output(&mut self, order_count: i32) {
        self.last_output = self.last_output.max(Some(order_count));
    }

    /// Whether the first of the waiting pictures, decoded under `timestamp`, has its turn, the
    /// stream stating `reorders` and more waiting than its limits allow if `over_limits`.
    pub(crate) fn due(&self, timestamp: u64, reorders: bool, over_limits: bool) -> bool {
        match (self.order, self.index(reorders)) {
            (OutputOrder::Decoding, _) => true,
            (_, Some(to_come)) => (timestamp as i64) < to_come,
            (_, None) => over_limits && !self.limits_disproved,
        }
    }
}

#[cfg(test)]
#[path = "output_order_tests.rs"]
mod tests;
