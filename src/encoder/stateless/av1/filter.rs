// Moved from predictor.rs, unread: see 01-clean-room.md.
use super::*;

/// The in-loop filters of a frame coded at `base_q_idx`: its deblocking filter
/// (`loop_filter_params()`, AV1 5.9.11) and its CDEF (`cdef_params()`, 5.9.19). FFmpeg's
/// derivation for its VA-API encoder (dad02dc2d7, which measured a 33 to 42% BD-rate gain on
/// iHD over coding neither):
///
/// - deblocking: luma level `min((q - 32)^2 * 7 >> 12, 63)` (0 up to `q` 32), as the
///   blocking to remove grows with the quantizer step, faster than linearly in `q`; chroma
///   half of it, rounded up; sharpness 0, no mode or reference deltas.
/// - CDEF: `cdef_bits` 2, damping `3 + q / 64`, and four candidates of primary strength
///   `p = q / 32` and secondary strength code: `{p, 1}`, off, `{p / 2, 1}` and `{2p, 2}`, from
///   which the encoder picks per 64x64 block. Luma and chroma take the same strengths: iHD
///   refuses unequal ones on DG2. Below `q` 32 (`p` 0) CDEF stays off: one all-zero strength.
///
/// The secondary strengths are stored as this crate's parser stores them, the coded value
/// with 3 read as 4; the candidates only use codes 1 and 2, which read as themselves.
pub(crate) fn in_loop_filters(base_q_idx: u32) -> (LoopFilterParams, CdefParams) {
    let q = base_q_idx.min(MAX_BASE_QINDEX);

    let level = if q > 32 { (((q - 32) * (q - 32) * 7) >> 12).min(63) as u8 } else { 0 };
    let chroma = (level + 1) >> 1;
    let loop_filter = LoopFilterParams {
        loop_filter_level: [level, level, chroma, chroma],
        loop_filter_ref_deltas: DEFAULT_LOOP_FILTER_REF_DELTAS,
        ..Default::default()
    };

    let mut cdef = CdefParams { cdef_damping: 3, ..Default::default() };
    let pri = q >> 5;
    if pri != 0 {
        const CANDIDATES: usize = 4;
        let candidates: [(u32, u32); CANDIDATES] = [(pri, 1), (0, 0), (pri >> 1, 1), (pri << 1, 2)];
        cdef.cdef_damping = 3 + (q >> 6);
        cdef.cdef_bits = CANDIDATES.ilog2();
        for (i, (pri, sec)) in candidates.into_iter().enumerate() {
            cdef.cdef_y_pri_strength[i] = pri;
            cdef.cdef_uv_pri_strength[i] = pri;
            cdef.cdef_y_sec_strength[i] = sec;
            cdef.cdef_uv_sec_strength[i] = sec;
        }
    }

    (loop_filter, cdef)
}
