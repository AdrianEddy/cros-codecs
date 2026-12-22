// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! The setup shear process (7.11.3.6) on the global motion parameters a header can code, whose
//! products take more than 32 bits: they overflowed, a panic with overflow checks and a wrong
//! warpValid without. The expected values are the specification's formulas computed with unbounded
//! integers.

use super::Parser;

#[test]
fn warp_valid_is_that_of_the_whole_products() {
    for (warp_params, warp_valid) in [
        // gamma + delta reach the limit of 1 << 14 only with gamma, which wrapped to 0.
        ([0, 0, 65536, 0, 8192, 73728], false),
        ([0, 0, 65536, 0, -8192, 73728], false),
        ([0, 0, 65536, 0, 8192, 73664], true),
        // A product of 41 bits: warpParams[ 3 ] * warpParams[ 4 ] * divFactor.
        ([0, 0, 65536, 8192, -8192, 65536], true),
        ([0, 0, 73728, 4096, -8192, 57344], true),
        ([0, 0, 57344, 8190, 8192, 57344], false),
        // A rotation and zoom, and a translation.
        ([-3, 7, 65636, 40, -40, 65636], true),
        ([1 << 13, -(1 << 13), 65536, 0, 0, 65536], true),
    ] {
        assert_eq!(Parser::setup_shear(&warp_params), Ok(warp_valid), "{warp_params:?}");
    }
}
