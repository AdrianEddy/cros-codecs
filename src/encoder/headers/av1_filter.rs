// Copyright 2026 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.
//
// ============================================================================
// Provenance and third-party notices for the AV1 filter proposal values below
// ============================================================================
//
// The loop-filter level fit and AC quantizer lookup tables (AV1 spec 7.12.2
// `Ac_Qlookup`) and the default CDEF strength table come from Chromium's
// `media/gpu/windows/d3d12_video_encode_av1_delegate.cc` (lines 40-45, 66-152)
// at commit `4c636de8cd2d8e455c569ea202405c49f04bc3b2` (BSD-3-Clause), whose
// comments attribute the loop-filter fit to libaom (BSD-2-Clause + AOM Patent
// License 1.0) and the CDEF strengths to intel/libva-utils (MIT).
//
// --- Chromium (BSD-3-Clause) ---
//
// Copyright 2015 The Chromium Authors
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are
// met:
//
//    * Redistributions of source code must retain the above copyright
// notice, this list of conditions and the following disclaimer.
//    * Redistributions in binary form must reproduce the above
// copyright notice, this list of conditions and the following disclaimer
// in the documentation and/or other materials provided with the
// distribution.
//    * Neither the name of Google LLC nor the names of its
// contributors may be used to endorse or promote products derived from
// this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
// "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
// LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
// A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
// OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
// SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
// LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
// DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
// THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
//
// --- libaom (BSD-2-Clause; also subject to AOM Patent License 1.0) ---
//
// Copyright (c) 2016, Alliance for Open Media. All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// 1. Redistributions of source code must retain the above copyright
//    notice, this list of conditions and the following disclaimer.
//
// 2. Redistributions in binary form must reproduce the above copyright
//    notice, this list of conditions and the following disclaimer in
//    the documentation and/or other materials provided with the
//    distribution.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
// "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
// LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
// A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
// COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
// INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
// BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
// LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
// CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
// LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
// ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.
//
// --- intel/libva-utils (MIT) ---
//
// Copyright (C) 2009-2016 Intel Corporation. All Rights Reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a
// copy of this software and associated documentation files (the
// "Software"), to deal in the Software without restriction, including
// without limitation the rights to use, copy, modify, merge, publish,
// distribute, sub license, and/or sell copies of the Software, and to
// permit persons to whom the Software is furnished to do so, subject to
// the following conditions:
//
// The above copyright notice and this permission notice (including the
// next paragraph) shall be included in all copies or substantial portions
// of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
// OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
// MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NON-INFRINGEMENT.
// IN NO EVENT SHALL PRECISION INSIGHT AND/OR ITS SUPPLIERS BE LIABLE FOR
// ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN CONTRACT, STRICT
// LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY
// WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

//! Clean-room AV1 loop-filter level and CDEF proposals derived from Chromium's
//! D3D12 AV1 encoder delegate (BSD-3-Clause), libaom (BSD-2-Clause), and
//! intel/libva-utils (MIT).

/// AV1 spec 7.12.2 `Ac_Qlookup[0]` (8-bit AC quantizer step per `base_q_idx`).
/// From Chromium `media/gpu/windows/d3d12_video_encode_av1_delegate.cc:66-89`
/// at `4c636de8cd2d8e455c569ea202405c49f04bc3b2` (BSD-3-Clause).
pub const AC_QLOOKUP_8BIT: [i16; 256] = [
    4,    8,    9,    10,   11,   12,   13,   14,   15,   16,   17,   18,
    19,   20,   21,   22,   23,   24,   25,   26,   27,   28,   29,   30,
    31,   32,   33,   34,   35,   36,   37,   38,   39,   40,   41,   42,
    43,   44,   45,   46,   47,   48,   49,   50,   51,   52,   53,   54,
    55,   56,   57,   58,   59,   60,   61,   62,   63,   64,   65,   66,
    67,   68,   69,   70,   71,   72,   73,   74,   75,   76,   77,   78,
    79,   80,   81,   82,   83,   84,   85,   86,   87,   88,   89,   90,
    91,   92,   93,   94,   95,   96,   97,   98,   99,   100,  101,  102,
    104,  106,  108,  110,  112,  114,  116,  118,  120,  122,  124,  126,
    128,  130,  132,  134,  136,  138,  140,  142,  144,  146,  148,  150,
    152,  155,  158,  161,  164,  167,  170,  173,  176,  179,  182,  185,
    188,  191,  194,  197,  200,  203,  207,  211,  215,  219,  223,  227,
    231,  235,  239,  243,  247,  251,  255,  260,  265,  270,  275,  280,
    285,  290,  295,  300,  305,  311,  317,  323,  329,  335,  341,  347,
    353,  359,  366,  373,  380,  387,  394,  401,  408,  416,  424,  432,
    440,  448,  456,  465,  474,  483,  492,  501,  510,  520,  530,  540,
    550,  560,  571,  582,  593,  604,  615,  627,  639,  651,  663,  676,
    689,  702,  715,  729,  743,  757,  771,  786,  801,  816,  832,  848,
    864,  881,  898,  915,  933,  951,  969,  988,  1007, 1026, 1046, 1066,
    1087, 1108, 1129, 1151, 1173, 1196, 1219, 1243, 1267, 1292, 1317, 1343,
    1369, 1396, 1423, 1451, 1479, 1508, 1537, 1567, 1597, 1628, 1660, 1692,
    1725, 1759, 1793, 1828,
];

/// AV1 spec 7.12.2 `Ac_Qlookup[1]` (10-bit AC quantizer step per `base_q_idx`).
/// From Chromium `media/gpu/windows/d3d12_video_encode_av1_delegate.cc:91-114`
/// at `4c636de8cd2d8e455c569ea202405c49f04bc3b2` (BSD-3-Clause).
pub const AC_QLOOKUP_10BIT: [i16; 256] = [
    4,    9,    11,   13,   16,   18,   21,   24,   27,   30,   33,   37,
    40,   44,   48,   51,   55,   59,   63,   67,   71,   75,   79,   83,
    88,   92,   96,   100,  105,  109,  114,  118,  122,  127,  131,  136,
    140,  145,  149,  154,  158,  163,  168,  172,  177,  181,  186,  190,
    195,  199,  204,  208,  213,  217,  222,  226,  231,  235,  240,  244,
    249,  253,  258,  262,  267,  271,  275,  280,  284,  289,  293,  297,
    302,  306,  311,  315,  319,  324,  328,  332,  337,  341,  345,  349,
    354,  358,  362,  367,  371,  375,  379,  384,  388,  392,  396,  401,
    409,  417,  425,  433,  441,  449,  458,  466,  474,  482,  490,  498,
    506,  514,  523,  531,  539,  547,  555,  563,  571,  579,  588,  596,
    604,  616,  628,  640,  652,  664,  676,  688,  700,  713,  725,  737,
    749,  761,  773,  785,  797,  809,  825,  841,  857,  873,  889,  905,
    922,  938,  954,  970,  986,  1002, 1018, 1038, 1058, 1078, 1098, 1118,
    1138, 1158, 1178, 1198, 1218, 1242, 1266, 1290, 1314, 1338, 1362, 1386,
    1411, 1435, 1463, 1491, 1519, 1547, 1575, 1603, 1631, 1663, 1695, 1727,
    1759, 1791, 1823, 1859, 1895, 1931, 1967, 2003, 2039, 2079, 2119, 2159,
    2199, 2239, 2283, 2327, 2371, 2415, 2459, 2507, 2555, 2603, 2651, 2703,
    2755, 2807, 2859, 2915, 2971, 3027, 3083, 3143, 3203, 3263, 3327, 3391,
    3455, 3523, 3591, 3659, 3731, 3803, 3876, 3952, 4028, 4104, 4184, 4264,
    4348, 4432, 4516, 4604, 4692, 4784, 4876, 4972, 5068, 5168, 5268, 5372,
    5476, 5584, 5692, 5804, 5916, 6032, 6148, 6268, 6388, 6512, 6640, 6768,
    6900, 7036, 7172, 7312,
];

/// Default CDEF damping (`damping = 5`, so `cdef_damping_minus_3 = 2`).
pub const CDEF_DAMPING_MINUS_3: u8 = 2;
/// Default `cdef_bits` (8 strength entries).
pub const CDEF_BITS: u8 = 3;
/// Default CDEF primary strengths for luma and chroma.
/// From Chromium `media/gpu/windows/d3d12_video_encode_av1_delegate.cc:40-45`
/// at `4c636de8cd2d8e455c569ea202405c49f04bc3b2` (BSD-3-Clause; originally intel/libva-utils, MIT).
pub const CDEF_PRI_STRENGTH: [u8; 8] = [9, 12, 0, 6, 2, 4, 1, 2];
/// Default CDEF secondary strengths for luma and chroma.
/// Same provenance as [`CDEF_PRI_STRENGTH`].
pub const CDEF_SEC_STRENGTH: [u8; 8] = [0, 2, 0, 0, 0, 1, 0, 1];

/// Constant proposal `base_q_idx` for rate-controlled key frames before driver post-encode override.
pub const RATE_CONTROL_KEY_Q_IDX: u8 = 100;
/// Constant proposal `base_q_idx` for rate-controlled inter frames before driver post-encode override.
pub const RATE_CONTROL_INTER_Q_IDX: u8 = 110;

/// Proposes an AV1 loop-filter level (0..=63) from `base_q_idx`, bit depth (8 or 10), frame kind,
/// and frame dimensions `(width, height)`.
///
/// From Chromium `media/gpu/windows/d3d12_video_encode_av1_delegate.cc:116-152`
/// at `4c636de8cd2d8e455c569ea202405c49f04bc3b2` (BSD-3-Clause; originally libaom, BSD-2-Clause).
pub const fn propose_loop_filter_level(
    bit_depth: u8,
    base_q_idx: u8,
    is_key: bool,
    size: (u32, u32),
) -> Option<u8> {
    let idx = base_q_idx as usize;
    let level: i32 = match bit_depth {
        8 => {
            let q = AC_QLOOKUP_8BIT[idx] as i32;
            if is_key {
                (q * 17_563 - 421_574 + (1 << 17)) >> 18
            } else {
                let mult = if (size.0 as u64) * (size.1 as u64) > 352 * 288 {
                    12_034
                } else {
                    6_017
                };
                (q * mult + 650_707 + (1 << 17)) >> 18
            }
        }
        10 => {
            let q = AC_QLOOKUP_10BIT[idx] as i32;
            (q * 20_723 + 4_060_632 + (1 << 19)) >> 20
        }
        _ => return None,
    };
    let clamped = if level < 0 {
        0
    } else if level > 63 {
        63
    } else {
        level as u8
    };
    Some(clamped)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loop_filter_proposal_vectors() {
        // Every cell of the 4x13 test-vector table in 08-encode-headers.md section 9.1.
        const Q: [u8; 13] = [1, 16, 37, 60, 81, 100, 110, 128, 150, 176, 200, 222, 255];
        const KEY_8: [u8; 13] = [0, 0, 1, 3, 4, 6, 7, 10, 15, 26, 41, 63, 63];
        const INTER_LARGE_8: [u8; 13] = [3, 4, 5, 6, 7, 8, 9, 11, 14, 21, 32, 47, 63];
        const INTER_SMALL_8: [u8; 13] = [3, 3, 3, 4, 5, 5, 6, 7, 8, 12, 17, 25, 44];
        const ALL_10: [u8; 13] = [4, 5, 7, 9, 11, 13, 14, 18, 24, 36, 54, 63, 63];

        for i in 0..Q.len() {
            assert_eq!(
                propose_loop_filter_level(8, Q[i], true, (1920, 1080)),
                Some(KEY_8[i]),
                "8-bit key q={}",
                Q[i]
            );
            assert_eq!(
                propose_loop_filter_level(8, Q[i], false, (1920, 1080)),
                Some(INTER_LARGE_8[i]),
                "8-bit inter large q={}",
                Q[i]
            );
            assert_eq!(
                propose_loop_filter_level(8, Q[i], false, (352, 288)),
                Some(INTER_SMALL_8[i]),
                "8-bit inter small q={}",
                Q[i]
            );
            assert_eq!(
                propose_loop_filter_level(10, Q[i], true, (1920, 1080)),
                Some(ALL_10[i]),
                "10-bit key q={}",
                Q[i]
            );
            assert_eq!(
                propose_loop_filter_level(10, Q[i], false, (352, 288)),
                Some(ALL_10[i]),
                "10-bit inter q={}",
                Q[i]
            );
        }
        assert!(propose_loop_filter_level(12, 128, true, (1920, 1080)).is_none());

        // Verify compile-time const evaluation.
        const KEY_8_128: Option<u8> = propose_loop_filter_level(8, 128, true, (1920, 1080));
        const ALL_10_128: Option<u8> = propose_loop_filter_level(10, 128, false, (1920, 1080));
        const INVALID_DEPTH: Option<u8> = propose_loop_filter_level(12, 128, true, (1920, 1080));
        assert_eq!(KEY_8_128, Some(10));
        assert_eq!(ALL_10_128, Some(18));
        assert_eq!(INVALID_DEPTH, None);
    }

    #[test]
    fn cdef_defaults_match_spec_table() {
        assert_eq!(CDEF_DAMPING_MINUS_3, 2);
        assert_eq!(CDEF_BITS, 3);
        assert_eq!(CDEF_PRI_STRENGTH, [9, 12, 0, 6, 2, 4, 1, 2]);
        assert_eq!(CDEF_SEC_STRENGTH, [0, 2, 0, 0, 0, 1, 0, 1]);
    }
}
