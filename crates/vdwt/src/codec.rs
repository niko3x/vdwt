//! Frame layout shared by the encoder and the decoder: components, the band coding order,
//! context classes, steps and LL prediction.

use crate::bitstream::SequenceHeader;
use crate::dwt::{BlockMap, Geometry, OUT_LOG2, Orient, Subband};
use crate::entropy::trained::TRAINED;
use crate::entropy::{Contexts, FLAT_GUIDE_CLASS, Guide, RangeDecoder, RangeEncoder, Rect, SigPyramid};
use crate::error::{Error, Result};
use crate::quant::step_q12;
use crate::{Plane, spare};

/// One band, in coding order.
#[derive(Clone, Debug)]
pub(crate) struct BandSlot {
    pub comp: usize,
    pub sb: Subband,
    /// Index into the component's weight list ([`Geometry::subbands`] order).
    pub weight_index: usize,
    /// Intra context class: component group × band type. P-frames add [`FRAME_CLASSES`].
    pub class: usize,
    /// The same-orientation band one level coarser, as a slot index. It is always coded earlier.
    pub parent: Option<usize>,
}

impl BandSlot {
    pub fn rect(&self) -> Rect {
        Rect {
            x0: self.sb.x0,
            y0: self.sb.y0,
            w: self.sb.width,
            h: self.sb.height,
        }
    }

    /// Whether the band codes with transposed sign contexts (an HL band, see `entropy::band`).
    pub fn transposed(&self) -> bool {
        self.sb.orient == Orient::HL
    }

    pub fn is_ll(&self) -> bool {
        self.sb.orient == Orient::LL
    }

    /// The band in its own plane (its quantized values, or a predicted LL band's residuals):
    /// at the origin.
    pub fn local_rect(&self) -> Rect {
        Rect {
            x0: 0,
            y0: 0,
            w: self.sb.width,
            h: self.sb.height,
        }
    }

    /// Context class in an intra frame or a P-frame.
    pub fn coding_class(&self, inter: bool) -> usize {
        self.class + if inter { FRAME_CLASSES } else { 0 }
    }

    /// Quantization step in Q12 at quality `qp`.
    pub fn step_q12(&self, seq: &SequenceHeader, qp: u8) -> u64 {
        let weights = if self.comp == 0 {
            &seq.luma_weights
        } else {
            &seq.chroma_weights
        };
        step_q12(qp, weights[self.weight_index], seq.wavelet.frac_bits())
    }
}

pub(crate) fn component_size(seq: &SequenceHeader, comp: usize) -> (usize, usize) {
    if comp == 0 {
        (seq.width, seq.height)
    } else {
        seq.chroma_size()
    }
}

pub(crate) fn component_levels(seq: &SequenceHeader, comp: usize) -> usize {
    if comp == 0 {
        seq.luma_levels
    } else {
        seq.chroma_levels
    }
}

/// Band types with their own context set: LL, then (HL or LH, HH) at level 1, level 2 and deeper.
const BAND_CLASSES: usize = 7;
/// Luma and chroma have separate classes.
pub(crate) const FRAME_CLASSES: usize = 2 * BAND_CLASSES;
/// Intra classes, then the same set again for P-frame residuals.
pub(crate) const CLASSES: usize = 2 * FRAME_CLASSES;

fn class_of(comp: usize, sb: &Subband) -> usize {
    let band = match sb.orient {
        Orient::LL => 0,
        orient => 1 + 2 * (sb.level.min(3) - 1) + usize::from(orient == Orient::HH),
    };
    usize::from(comp > 0) * BAND_CLASSES + band
}

/// Starting contexts for every class: the trained tables (`entropy/trained.rs`) over
/// [`untrained_contexts`].
pub(crate) fn default_contexts() -> Vec<Contexts> {
    untrained_contexts()
        .into_iter()
        .zip(TRAINED)
        .take(CLASSES)
        .map(|(c, t)| c.with_trained(t))
        .collect()
}

/// The hand-set starting contexts of every context set (band classes, then the motion planes):
/// intra LL bands are dense; residual LL bands and everything else are not.
pub(crate) fn untrained_contexts() -> Vec<Contexts> {
    (0..crate::training::SETS)
        .map(|c| {
            let ctx = Contexts::new(c < FRAME_CLASSES && c % BAND_CLASSES == 0);
            if (FRAME_CLASSES..2 * FRAME_CLASSES).contains(&c) {
                ctx.for_residuals()
            } else {
                ctx
            }
        })
        .collect()
}

/// Every band of a frame in coding order. Resolutions go coarsest first, so a band's parent is
/// always available. Within a resolution the order is Y, U, V, and within a component HL, LH, HH.
/// With 4:2:0 and one fewer chroma level, each resolution pairs luma and chroma bands of the
/// same spatial frequency.
pub(crate) fn band_slots(seq: &SequenceHeader) -> Vec<BandSlot> {
    let subbands: Vec<Vec<Subband>> = (0..3)
        .map(|comp| {
            let (w, h) = component_size(seq, comp);
            Geometry::new(w, h, component_levels(seq, comp)).subbands()
        })
        .collect();
    let mut slots: Vec<BandSlot> = Vec::new();
    for res in 0..=seq.luma_levels.max(seq.chroma_levels) {
        for (comp, bands) in subbands.iter().enumerate() {
            let levels = component_levels(seq, comp);
            if res > levels {
                continue;
            }
            let indices = if res == 0 {
                0..1
            } else {
                1 + 3 * (res - 1)..1 + 3 * res
            };
            for i in indices {
                let sb = bands[i];
                let parent = (sb.orient != Orient::LL && sb.level < levels)
                    .then(|| {
                        slots.iter().position(|s| {
                            s.comp == comp && s.sb.level == sb.level + 1 && s.sb.orient == sb.orient
                        })
                    })
                    .flatten();
                slots.push(BandSlot {
                    comp,
                    sb,
                    weight_index: i,
                    class: class_of(comp, &sb),
                    parent,
                });
            }
        }
    }
    slots
}

/// One plane per band for its quantized values, in coding order.
pub(crate) fn band_planes(slots: &[BandSlot]) -> Vec<Plane<i32>> {
    slots
        .iter()
        .map(|s| Plane::new(s.sb.width.max(1), s.sb.height.max(1)))
        .collect()
}

/// Side of [`zero_isolated`]'s blocks.
const ISOLATED_BLOCK: usize = 4;

/// Encoder maps of a band made while quantizing it, row by row: its nonzero 2×2 blocks (the
/// first level of its [`SigPyramid`]) and its nonzero values per [`zero_isolated`] block.
#[derive(Default)]
pub(crate) struct BandMaps {
    /// 2×2 blocks per row, and 4×4 blocks per row.
    w1: usize,
    w4: usize,
    h1: usize,
    pub sig1: Vec<bool>,
    count: Vec<u8>,
}

impl Drop for BandMaps {
    fn drop(&mut self) {
        spare::give(std::mem::take(&mut self.sig1));
        spare::give(std::mem::take(&mut self.count));
    }
}

impl BandMaps {
    pub fn new(r: Rect) -> Self {
        let (w1, w4) = (r.w.div_ceil(2), r.w.div_ceil(ISOLATED_BLOCK));
        Self {
            w1,
            w4,
            h1: r.h.div_ceil(2),
            sig1: spare::take_zeroed(w1 * r.h.div_ceil(2)),
            count: spare::take_zeroed(w4 * r.h.div_ceil(ISOLATED_BLOCK)),
        }
    }

    /// [`Self::new`] in the buffers this one holds.
    pub fn reset(&mut self, r: Rect) {
        let (w1, w4) = (r.w.div_ceil(2), r.w.div_ceil(ISOLATED_BLOCK));
        (self.w1, self.w4, self.h1) = (w1, w4, r.h.div_ceil(2));
        self.sig1.clear();
        self.sig1.resize(w1 * r.h.div_ceil(2), false);
        self.count.clear();
        self.count.resize(w4 * r.h.div_ceil(ISOLATED_BLOCK), 0);
    }

    /// Adds row `y` of the band's values.
    #[inline]
    pub fn add_row(&mut self, y: usize, row: &[i32]) {
        let k = y / ISOLATED_BLOCK;
        let counts = &mut self.count[k * self.w4..][..self.w4];
        let sig = &mut self.sig1[(y / 2) * self.w1..][..self.w1];
        for (b, chunk) in row.chunks(ISOLATED_BLOCK).enumerate() {
            if chunk.iter().all(|&v| v == 0) {
                continue;
            }
            counts[b] += chunk.iter().filter(|&&v| v != 0).count() as u8;
            for (o, pair) in sig[2 * b..].iter_mut().zip(chunk.chunks(2)) {
                *o |= pair.iter().any(|&v| v != 0);
            }
        }
    }

    /// Zeroes isolated values ([`zero_isolated`]), keeping the 2×2 map current.
    pub fn zero_isolated(
        &mut self,
        values: &mut Plane<i32>,
        coeffs: &Plane<i16>,
        r: Rect,
        step_q12: u64,
        threshold: u64,
        strict: bool,
    ) -> u32 {
        let mut before = spare::take(self.count.len());
        before.copy_from_slice(&self.count);
        let zeroed = zero_isolated(
            values,
            coeffs,
            r,
            step_q12,
            threshold,
            &mut self.count,
            strict,
        );
        if zeroed > 0 {
            // A zeroed block is empty now: so are its 2×2 blocks.
            let b = ISOLATED_BLOCK / 2;
            for (k, _) in before
                .iter()
                .zip(&self.count)
                .enumerate()
                .filter(|(_, (b, a))| b != a)
            {
                let (bx, by) = (k % self.w4, k / self.w4);
                for y in by * b..((by + 1) * b).min(self.h1) {
                    for x in bx * b..((bx + 1) * b).min(self.w1) {
                        self.sig1[y * self.w1 + x] = false;
                    }
                }
            }
        }
        spare::give(before);
        zeroed
    }

    /// The band's significance pyramid.
    pub fn pyramid(&self, max_log2: u32) -> SigPyramid {
        let mut first = spare::take(self.sig1.len());
        first.copy_from_slice(&self.sig1);
        SigPyramid::from_level1(first, self.w1, max_log2)
    }
}

/// Encoder: zeroes every ±1 in band `values` that is alone in its 4×4 block, with the 8
/// surrounding blocks empty or the other three blocks of its 8×8 quadtree node empty, and whose
/// coefficient (at rectangle `r` of `coeffs`) is below `threshold` quantizer steps (both in
/// Q12). Coding such a value costs a dozen bits or more of block and node flags; when it barely
/// cleared the dead zone, the distortion it removes is worth less than that. A zeroed block
/// counts as empty for the blocks after it. `count` holds the nonzero values per block (from
/// [`BandMaps::add_row`]) and is kept current. Returns how many values it zeroed.
fn zero_isolated(
    values: &mut Plane<i32>,
    coeffs: &Plane<i16>,
    r: Rect,
    step_q12: u64,
    threshold: u64,
    count: &mut [u8],
    strict: bool,
) -> u32 {
    const B: usize = ISOLATED_BLOCK;
    let (bw, bh) = (r.w.div_ceil(B), r.h.div_ceil(B));
    let empty = |count: &[u8], bx: isize, by: isize| {
        bx < 0
            || by < 0
            || bx as usize >= bw
            || by as usize >= bh
            || count[by as usize * bw + bx as usize] == 0
    };
    let limit = threshold * step_q12;
    let mut zeroed = 0;
    for by in 0..bh {
        for bx in 0..bw {
            if count[by * bw + bx] != 1 {
                continue;
            }
            if strict {
                let (x, y) = (bx as isize, by as isize);
                let alone = (-1..=1)
                    .flat_map(|dy| (-1..=1).map(move |dx| (dx, dy)))
                    .filter(|&d| d != (0, 0))
                    .all(|(dx, dy)| empty(count, x + dx, y + dy));
                // Or alone in its 8×8 quadtree node: then its whole node goes too.
                let (gx, gy) = (x & !1, y & !1);
                let alone_in_node = [(0, 0), (1, 0), (0, 1), (1, 1)]
                    .iter()
                    .filter(|&&(dx, dy)| (gx + dx, gy + dy) != (x, y))
                    .all(|&(dx, dy)| empty(count, gx + dx, gy + dy));
                if !alone && !alone_in_node {
                    continue;
                }
            }
            let (x0, w) = (bx * B, B.min(r.w - bx * B));
            for yy in by * B..((by + 1) * B).min(r.h) {
                let row = values.row_span_mut(yy, x0, w);
                let src = coeffs.row_span(r.y0 + yy, r.x0 + x0, w);
                for (v, &c) in row.iter_mut().zip(src) {
                    if v.abs() == 1 && u64::from(c.unsigned_abs()) << 24 < limit {
                        *v = 0;
                        zeroed += 1;
                        count[by * bw + bx] = 0;
                    }
                }
            }
        }
    }
    zeroed
}

/// Bands that are some other band's parent.
pub(crate) fn has_child(slots: &[BandSlot]) -> Vec<bool> {
    let mut has = vec![false; slots.len()];
    for p in slots.iter().filter_map(|s| s.parent) {
        has[p] = true;
    }
    has
}

/// Band maps for one component, in [`Geometry::subbands`] order (indexed by
/// [`BandSlot::weight_index`]).
pub(crate) fn band_maps(seq: &SequenceHeader, comp: usize) -> Vec<BlockMap> {
    vec![BlockMap::default(); 1 + 3 * component_levels(seq, comp)]
}

/// P-frame residual: `cur − pred`, in the signed form the transform works on.
pub(crate) fn residual(cur: &Plane<u8>, pred: &Plane<u8>, out: &mut Plane<i16>) {
    for ((d, c), p) in out.rows_mut().zip(cur.rows()).zip(pred.rows()) {
        for ((d, &c), &p) in d.iter_mut().zip(c).zip(p) {
            *d = i16::from(c) - i16::from(p);
        }
    }
}

/// P-frame reconstruction: adds the decoded residual to the prediction in `recon`, clamping to
/// 8 bits, in the 8×8 blocks `map` marks. Elsewhere the residual is zero and the prediction
/// stands.
pub(crate) fn add_residual(res: &Plane<i16>, recon: &mut Plane<u8>, map: &BlockMap) {
    let (w, h) = (recon.width(), recon.height());
    debug_assert_eq!(map.log2(), OUT_LOG2);
    for by in 0..map.dims().1 {
        let blocks = map.row(by);
        let mut bx = 0;
        while bx < blocks.len() {
            if !blocks[bx] {
                bx += 1;
                continue;
            }
            let start = bx;
            while bx < blocks.len() && blocks[bx] {
                bx += 1;
            }
            let (x0, x1) = (start << OUT_LOG2, (bx << OUT_LOG2).min(w));
            for y in by << OUT_LOG2..((by + 1) << OUT_LOG2).min(h) {
                let d = res.row_span(y, x0, x1 - x0);
                for (r, &d) in recon.row_span_mut(y, x0, x1 - x0).iter_mut().zip(d) {
                    // Saturating: a corrupt stream can carry any residual.
                    *r = i16::from(*r).saturating_add(d).clamp(0, 255) as u8;
                }
            }
        }
    }
}

/// The LOCO-I median edge predictor.
fn med(a: i32, b: i32, c: i32) -> i32 {
    let (lo, hi) = (a.min(b), a.max(b));
    if c >= hi {
        lo
    } else if c <= lo {
        hi
    } else {
        a + b - c
    }
}

/// Prediction for LL sample `(x, y)` of the band at `r` in `q`, from samples before it in raster
/// order. It always lies between two neighbours, so residuals of `i16`-range values fit 17 bits.
fn ll_prediction(q: &Plane<i32>, r: Rect, x: usize, y: usize) -> i32 {
    let at = |x: usize, y: usize| q.get(r.x0 + x, r.y0 + y);
    match (x, y) {
        (0, 0) => 0,
        (_, 0) => at(x - 1, 0),
        (0, _) => at(0, y - 1),
        _ => med(at(x - 1, y), at(x, y - 1), at(x - 1, y - 1)),
    }
}

/// Nonzero count and summed bit lengths of the prediction residuals of a `w`-wide raster of
/// quantized LL values, for rate estimation.
pub(crate) fn ll_residual_stats(q: &[i32], w: usize) -> (u32, u64) {
    let (mut nonzero, mut bits) = (0u32, 0u64);
    for (i, &v) in q.iter().enumerate() {
        let (x, y) = (i % w, i / w);
        let pred = match (x, y) {
            (0, 0) => 0,
            (_, 0) => q[i - 1],
            (0, _) => q[i - w],
            _ => med(q[i - 1], q[i - w], q[i - w - 1]),
        };
        let m = (v - pred).unsigned_abs();
        nonzero += u32::from(m != 0);
        bits += u64::from(32 - m.leading_zeros());
    }
    (nonzero, bits)
}

/// Encoder: residuals of the LL band at `r` in `q`, written to the origin of `res`.
pub(crate) fn ll_residuals(q: &Plane<i32>, r: Rect, res: &mut Plane<i32>) {
    for y in 0..r.h {
        for x in 0..r.w {
            res.set(x, y, q.get(r.x0 + x, r.y0 + y) - ll_prediction(q, r, x, y));
        }
    }
}

/// Decoder: rebuilds the LL band at `r` in `q` from the residuals at the origin of `res`. The
/// clamp to the `i16` range is a no-op for valid streams and keeps corrupt ones bounded.
pub(crate) fn ll_reconstruct(res: &Plane<i32>, r: Rect, q: &mut Plane<i32>) {
    for y in 0..r.h {
        for x in 0..r.w {
            let v = res.get(x, y) + ll_prediction(q, r, x, y);
            q.set(
                r.x0 + x,
                r.y0 + y,
                v.clamp(-i32::from(i16::MAX), i32::from(i16::MAX)),
            );
        }
    }
}

/// Wavelet packets (§4.5). In a stream with the `packets` flag a frame may split each of its
/// finest luma detail bands (level 1: HL, LH, HH) once or twice more, in place, by a 2-D
/// integer Haar step. A residual is nearly white, and octave bands give it poor frequency
/// resolution exactly where most of its energy is. The split band is quantized and coded as
/// the band it replaces; the decoder undoes the split after dequantizing.
pub(crate) const PACKET_MAX_DEPTH: u8 = 2;

/// Slot indices of the bands a frame may split, in coding order: none without the stream's
/// `packets` flag.
pub(crate) fn packet_slots(seq: &SequenceHeader, slots: &[BandSlot]) -> Vec<usize> {
    if !seq.packets {
        return Vec::new();
    }
    slots
        .iter()
        .enumerate()
        .filter(|(_, s)| s.comp == 0 && !s.is_ll() && s.sb.level == 1)
        .map(|(i, _)| i)
        .collect()
}

/// The largest qp offset a frame may give its split bands.
pub(crate) const PACKET_MAX_QP_OFFSET: u8 = 3;

/// The quantizer step of a band at `qp` in a frame that split it `depth` times and gives its
/// split bands `qp_offset`: a split band's step is the band's at `qp + qp_offset`.
pub(crate) fn split_step(
    slot: &BandSlot,
    seq: &SequenceHeader,
    qp: u8,
    depth: u8,
    qp_offset: u8,
) -> u64 {
    slot.step_q12(seq, if depth > 0 { qp.saturating_add(qp_offset) } else { qp })
}

/// Every slot's split depth, from the depths of the splittable ones.
pub(crate) fn slot_depths(packet_slots: &[usize], depths: &[u8], out: &mut Vec<u8>, n: usize) {
    out.clear();
    out.resize(n, 0);
    for (&i, &d) in packet_slots.iter().zip(depths) {
        out[i] = d;
    }
}

/// Writes a frame's split choice at the start of its band section: one bit says whether any
/// band is split; if so, two bits of qp offset for the split bands and two bits of depth per
/// [`packet_slots`] band follow.
pub(crate) fn write_packet_choice(enc: &mut RangeEncoder, depths: &[u8], qp_offset: u8) {
    if depths.is_empty() {
        return;
    }
    let any = depths.iter().any(|&d| d != 0);
    enc.encode_bits(1, u32::from(any));
    if any {
        debug_assert!(qp_offset <= PACKET_MAX_QP_OFFSET);
        enc.encode_bits(2, u32::from(qp_offset));
        for &d in depths {
            debug_assert!(d <= PACKET_MAX_DEPTH);
            enc.encode_bits(2, u32::from(d));
        }
    }
}

/// Reads what [`write_packet_choice`] wrote: the depths into `depths`, and the qp offset (0
/// when no band is split).
pub(crate) fn read_packet_choice(dec: &mut RangeDecoder<'_>, depths: &mut [u8]) -> Result<u8> {
    depths.fill(0);
    if depths.is_empty() || dec.decode_bits(1) == 0 {
        return Ok(0);
    }
    let qp_offset = dec.decode_bits(2) as u8;
    for d in depths {
        *d = dec.decode_bits(2) as u8;
        if *d > PACKET_MAX_DEPTH {
            return Err(Error::InvalidData("packet depth"));
        }
    }
    Ok(qp_offset)
}

/// The four sub-bands of a split band at `r` (its quadrants: low-low, high-low, low-high,
/// high-high).
pub(crate) fn packet_quadrants(r: Rect) -> [Rect; 4] {
    let (w2, h2) = (r.w.div_ceil(2), r.h.div_ceil(2));
    let q = |x0, y0, w, h| Rect {
        x0: r.x0 + x0,
        y0: r.y0 + y0,
        w,
        h,
    };
    [
        q(0, 0, w2, h2),
        q(w2, 0, r.w - w2, h2),
        q(0, h2, w2, r.h - h2),
        q(w2, h2, r.w - w2, r.h - h2),
    ]
}

/// Every sub-band of a band at `r` split `depth` times.
pub(crate) fn packet_parts(r: Rect, depth: u8) -> Vec<Rect> {
    match depth {
        0 => vec![r],
        1 => packet_quadrants(r).to_vec(),
        _ => packet_quadrants(r)
            .into_iter()
            .flat_map(packet_quadrants)
            .collect(),
    }
}

fn sat(v: i32) -> i16 {
    v.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16
}

/// One 2-D Haar step on rectangle `r` of the row-major buffer `src` (`stride` values a row),
/// into the same rectangle of `dst`: 2×2 blocks of values become a mean, two differences and
/// a difference of differences, each in its quadrant (an odd last row or column passes
/// through that axis). The low-low quadrant is doubled and the high-high one halved: about
/// the roots of their synthesis gains, so the band's one quantizer step weighs every
/// sub-band's error alike in the picture.
fn haar_split(src: &[i16], dst: &mut [i16], stride: usize, r: Rect) {
    #[cfg(target_arch = "x86_64")]
    if crate::cpu::avx2_detected() {
        // SAFETY: the CPU has AVX2.
        return unsafe { haar_split_avx2(src, dst, stride, r) };
    }
    haar_split_portable(src, dst, stride, r);
}

/// The portable rule compiled for AVX2 (the same values).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn haar_split_avx2(src: &[i16], dst: &mut [i16], stride: usize, r: Rect) {
    haar_split_portable(src, dst, stride, r);
}

#[inline(always)]
fn haar_split_portable(src: &[i16], dst: &mut [i16], stride: usize, r: Rect) {
    let (w, h) = (r.w, r.h);
    let (w2, h2) = (w.div_ceil(2), h.div_ceil(2));
    let (wd, hd) = (w / 2, h / 2);
    let at = |x: usize, y: usize| (r.y0 + y) * stride + r.x0 + x;
    for i in 0..hd {
        let a = &src[at(0, 2 * i)..][..w];
        let b = &src[at(0, 2 * i + 1)..][..w];
        // The low row comes before the high one.
        let (head, tail) = dst.split_at_mut(at(0, h2 + i));
        let (ll, hl) = head[at(0, i)..][..w].split_at_mut(w2);
        let (lh, hh) = tail[..w].split_at_mut(w2);
        let pairs = a.chunks_exact(2).zip(b.chunks_exact(2));
        let outs = ll.iter_mut().zip(hl).zip(lh.iter_mut().zip(hh));
        for ((pa, pb), ((ll, hl), (lh, hh))) in pairs.zip(outs) {
            let (x00, x01) = (i32::from(pa[0]), i32::from(pa[1]));
            let (x10, x11) = (i32::from(pb[0]), i32::from(pb[1]));
            let d0 = x01 - x00;
            let s0 = x00 + (d0 >> 1);
            let d1 = x11 - x10;
            let s1 = x10 + (d1 >> 1);
            let ds = s1 - s0;
            let ss = s0 + (ds >> 1);
            let dd = d1 - d0;
            let sd = d0 + (dd >> 1);
            *ll = sat(2 * ss);
            *hl = sat(sd);
            *lh = sat(ds);
            *hh = sat(dd / 2);
        }
        if w % 2 == 1 {
            let (s0, s1) = (i32::from(a[w - 1]), i32::from(b[w - 1]));
            let ds = s1 - s0;
            ll[wd] = sat(2 * (s0 + (ds >> 1)));
            lh[wd] = sat(ds);
        }
    }
    if h % 2 == 1 {
        let a = &src[at(0, h - 1)..][..w];
        let (ll, hl) = dst[at(0, hd)..][..w].split_at_mut(w2);
        for ((pa, ll), hl) in a.chunks_exact(2).zip(ll.iter_mut()).zip(hl) {
            let (x00, x01) = (i32::from(pa[0]), i32::from(pa[1]));
            let d0 = x01 - x00;
            *ll = sat(2 * (x00 + (d0 >> 1)));
            *hl = sat(d0);
        }
        if w % 2 == 1 {
            ll[wd] = sat(2 * i32::from(a[w - 1]));
        }
    }
}

/// Undoes [`haar_split`] on dequantized values. `rows` says which of the rectangle's rows hold
/// values (the others are zero and are not read); on return it says the same of the joined
/// rows, and only those were written.
fn haar_join(src: &[i16], dst: &mut [i16], stride: usize, r: Rect, rows: &mut [bool]) {
    #[cfg(target_arch = "x86_64")]
    if crate::cpu::avx2_detected() {
        // SAFETY: the CPU has AVX2.
        return unsafe { haar_join_avx2(src, dst, stride, r, rows) };
    }
    haar_join_portable(src, dst, stride, r, rows);
}

/// The portable rule compiled for AVX2 (the same values).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn haar_join_avx2(src: &[i16], dst: &mut [i16], stride: usize, r: Rect, rows: &mut [bool]) {
    haar_join_portable(src, dst, stride, r, rows);
}

#[inline(always)]
fn haar_join_portable(src: &[i16], dst: &mut [i16], stride: usize, r: Rect, rows: &mut [bool]) {
    let (w, h) = (r.w, r.h);
    let (w2, h2) = (w.div_ceil(2), h.div_ceil(2));
    let (wd, hd) = (w / 2, h / 2);
    let at = |x: usize, y: usize| (r.y0 + y) * stride + r.x0 + x;
    let zeros = spare::take_zeroed::<i16>(w);
    let mut joined = spare::take_zeroed::<bool>(h);
    for i in 0..hd {
        let (low, high) = (rows[i], rows[h2 + i]);
        if !low && !high {
            continue;
        }
        let a = if low { &src[at(0, i)..][..w] } else { &zeros[..] };
        let b = if high {
            &src[at(0, h2 + i)..][..w]
        } else {
            &zeros[..]
        };
        let ((ll, hl), (lh, hh)) = (a.split_at(w2), b.split_at(w2));
        let (head, tail) = dst.split_at_mut(at(0, 2 * i + 1));
        let (top, bottom) = (&mut head[at(0, 2 * i)..][..w], &mut tail[..w]);
        let ins = ll.iter().zip(hl).zip(lh.iter().zip(hh));
        let outs = top.chunks_exact_mut(2).zip(bottom.chunks_exact_mut(2));
        for (((&ll, &hl), (&lh, &hh)), (top, bottom)) in ins.zip(outs) {
            let ss = (i32::from(ll) + 1) >> 1;
            let sd = i32::from(hl);
            let ds = i32::from(lh);
            let dd = 2 * i32::from(hh);
            let s0 = ss - (ds >> 1);
            let s1 = s0 + ds;
            let d0 = sd - (dd >> 1);
            let d1 = d0 + dd;
            let x00 = s0 - (d0 >> 1);
            let x10 = s1 - (d1 >> 1);
            top[0] = sat(x00);
            top[1] = sat(x00 + d0);
            bottom[0] = sat(x10);
            bottom[1] = sat(x10 + d1);
        }
        if w % 2 == 1 {
            let ss = (i32::from(ll[wd]) + 1) >> 1;
            let ds = i32::from(lh[wd]);
            let s0 = ss - (ds >> 1);
            top[w - 1] = sat(s0);
            bottom[w - 1] = sat(s0 + ds);
        }
        (joined[2 * i], joined[2 * i + 1]) = (true, true);
    }
    if h % 2 == 1 && rows[hd] {
        let (ll, hl) = src[at(0, hd)..][..w].split_at(w2);
        let top = &mut dst[at(0, h - 1)..][..w];
        for ((&ll, &hl), top) in ll.iter().zip(hl).zip(top.chunks_exact_mut(2)) {
            let s0 = (i32::from(ll) + 1) >> 1;
            let d0 = i32::from(hl);
            let x00 = s0 - (d0 >> 1);
            top[0] = sat(x00);
            top[1] = sat(x00 + d0);
        }
        if w % 2 == 1 {
            top[w - 1] = sat((i32::from(ll[wd]) + 1) >> 1);
        }
        joined[h - 1] = true;
    }
    rows.copy_from_slice(&joined);
    spare::give(zeros);
    spare::give(joined);
}

/// Of a row of values: the summed squares of those below `dead` in magnitude, and how many
/// are not below it.
fn dead_stats(row: &[i16], dead: u32) -> (u64, u32) {
    #[cfg(target_arch = "x86_64")]
    if crate::cpu::avx2_detected() {
        // SAFETY: the CPU has AVX2.
        return unsafe { dead_stats_avx2(row, dead) };
    }
    dead_stats_portable(row, dead)
}

/// The portable rule compiled for AVX2 (the same values).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn dead_stats_avx2(row: &[i16], dead: u32) -> (u64, u32) {
    dead_stats_portable(row, dead)
}

#[inline(always)]
fn dead_stats_portable(row: &[i16], dead: u32) -> (u64, u32) {
    let (mut squares, mut alive) = (0u64, 0u32);
    for &v in row {
        let a = u32::from(v.unsigned_abs());
        let below = a < dead;
        squares += u64::from(if below { a * a } else { 0 });
        alive += u32::from(!below);
    }
    (squares, alive)
}

/// A band out of its plane, for [`PacketBand`]'s buffers.
fn copy_band(plane: &Plane<i16>, r: Rect, out: &mut [i16]) {
    for (y, row) in out.chunks_exact_mut(r.w).enumerate() {
        row.copy_from_slice(plane.row_span(r.y0 + y, r.x0, r.w));
    }
}

/// The rectangle of a `w`×`h` buffer.
fn whole(w: usize, h: usize) -> Rect {
    Rect { x0: 0, y0: 0, w, h }
}

/// Joins the dequantized band at `r` of `plane`, which was split `depth` times
/// ([`PacketBand`]), back into the band the transform inverts. `rows` says which band
/// rows hold values (the others count as zero whatever they hold); on return it says the same
/// of the joined band, and only those rows were written.
pub(crate) fn packet_join(plane: &mut Plane<i16>, r: Rect, depth: u8, rows: &mut [bool]) {
    if depth == 0 || r.is_empty() || !rows.iter().any(|&v| v) {
        return;
    }
    let (w, h) = (r.w, r.h);
    let mut a = spare::take::<i16>(w * h);
    let mut b = spare::take::<i16>(w * h);
    for y in (0..h).filter(|&y| rows[y]) {
        a[y * w..][..w].copy_from_slice(plane.row_span(r.y0 + y, r.x0, w));
    }
    if depth >= 2 {
        // The two sub-bands of a half share its rows.
        let h2 = h.div_ceil(2);
        let [tl, tr, bl, br] = packet_quadrants(whole(w, h));
        let (top, bottom) = rows.split_at_mut(h2);
        for (left, right, rows) in [(tl, tr, top), (bl, br, bottom)] {
            let mut same = rows.to_vec();
            haar_join(&a, &mut b, w, left, rows);
            if !right.is_empty() {
                haar_join(&a, &mut b, w, right, &mut same);
            }
        }
        std::mem::swap(&mut a, &mut b);
    }
    haar_join(&a, &mut b, w, whole(w, h), rows);
    for y in (0..h).filter(|&y| rows[y]) {
        plane
            .row_span_mut(r.y0 + y, r.x0, w)
            .copy_from_slice(&b[y * w..][..w]);
    }
    spare::give(a);
    spare::give(b);
}

/// Encoder: one band at every split depth, for choosing among them.
pub(crate) struct PacketBand {
    w: usize,
    h: usize,
    /// The band unsplit, split once and split twice.
    stages: [Vec<i16>; 3],
}

impl Drop for PacketBand {
    fn drop(&mut self) {
        for stage in &mut self.stages {
            spare::give(std::mem::take(stage));
        }
    }
}

impl PacketBand {
    pub fn new(plane: &Plane<i16>, r: Rect) -> Self {
        let (w, h) = (r.w, r.h);
        let mut stages: [Vec<i16>; 3] = std::array::from_fn(|_| spare::take(w * h));
        copy_band(plane, r, &mut stages[0]);
        let [unsplit, once, twice] = &mut stages;
        haar_split(unsplit, once, w, whole(w, h));
        for part in packet_quadrants(whole(w, h)) {
            haar_split(once, twice, w, part);
        }
        Self { w, h, stages }
    }

    /// Writes the band split `depth` times to rectangle `r` of `plane`.
    pub fn write(&mut self, plane: &mut Plane<i16>, r: Rect, depth: u8) {
        debug_assert_eq!((r.w, r.h), (self.w, self.h));
        for (y, row) in self.stages[usize::from(depth)]
            .chunks_exact(self.w)
            .enumerate()
        {
            plane.row_span_mut(r.y0 + y, r.x0, r.w).copy_from_slice(row);
        }
    }

    /// An estimate of the band split `depth` times and quantized at `step_q12` with `rounding`:
    /// its squared quantization error in squared steps (the sub-bands are scaled so that it
    /// weighs alike in the picture) and the rate model's bits of its sub-bands (`beta`: the band
    /// class's fitted cost per nonzero value, which grows as they get sparser). Only for
    /// comparing depths of one band: a split changes the error at a given step as well as the
    /// bits.
    pub fn cost(
        &self,
        step_q12: u64,
        rounding: f64,
        depth: u8,
        beta: (f64, f64),
    ) -> (f64, f64) {
        let values = &self.stages[usize::from(depth)];
        let scale = 4096.0 / step_q12 as f64;
        // Values below this many units quantize to zero.
        let dead = ((1.0 - rounding) / scale).ceil().max(1.0) as u32;
        let mut total = (0.0, 0.0);
        for part in packet_parts(whole(self.w, self.h), depth) {
            let (mut nonzero, mut bits, mut zeroed, mut error) = (0u64, 0u64, 0u64, 0.0f64);
            for y in 0..part.h {
                let row = &values[(part.y0 + y) * self.w + part.x0..][..part.w];
                let (squares, alive) = dead_stats(row, dead);
                zeroed += squares;
                if alive == 0 {
                    continue;
                }
                for &v in row {
                    let a = u32::from(v.unsigned_abs());
                    if a < dead {
                        continue;
                    }
                    let u = f64::from(a) * scale;
                    let m = (u + rounding) as u32;
                    if m == 0 {
                        zeroed += u64::from(a * a);
                        continue;
                    }
                    nonzero += 1;
                    bits += u64::from(32 - m.leading_zeros());
                    let e = u - (f64::from(m) + 0.1);
                    error += e * e;
                }
            }
            error += zeroed as f64 * scale * scale;
            let n = nonzero as f64;
            let rate = if nonzero == 0 {
                0.0
            } else {
                let density = (n / (part.w * part.h).max(1) as f64).clamp(1e-6, 1.0);
                bits as f64 + (beta.0 - beta.1 * density.log2()) * n
            };
            total.0 += error;
            total.1 += rate;
        }
        total
    }
}

/// The guide of a P-frame band from the prediction's transform `pred_coeffs` (none for LL bands,
/// whose prediction coefficients say nothing about where residuals are), in a frame that split
/// the band `depth` times at `qp_offset` (§4.5).
pub(crate) fn band_guide(
    slot: &BandSlot,
    seq: &SequenceHeader,
    qp: u8,
    pred_coeffs: &Plane<i16>,
    (depth, qp_offset): (u8, u8),
) -> Option<Guide> {
    (!slot.is_ll()).then(|| {
        if seq.guide {
            Guide::build_split(
                pred_coeffs,
                slot.rect(),
                split_step(slot, seq, qp, depth, qp_offset),
                seq.block_log2,
                depth,
            )
        } else {
            Guide::flat(slot.rect(), seq.block_log2, FLAT_GUIDE_CLASS)
        }
    })
}

/// One level's bands of a component, for finding a coefficient row's band in constant time.
#[derive(Clone, Copy)]
pub(crate) struct LevelBands {
    /// The level's low rows (its high bands' first row).
    ns: usize,
    /// Slot indices of the LL (coarsest level only, else none), HL, LH and HH bands, or
    /// `usize::MAX`.
    slots: [usize; 4],
}

impl LevelBands {
    /// Indexed by level (entry 0 unused).
    pub(crate) fn of(slots: &[BandSlot], comp: usize) -> Vec<Self> {
        let levels = slots
            .iter()
            .filter(|s| s.comp == comp)
            .map(|s| s.sb.level)
            .max()
            .unwrap_or(0);
        (0..=levels)
            .map(|l| {
                let mut b = Self {
                    ns: usize::MAX,
                    slots: [usize::MAX; 4],
                };
                for (i, s) in slots.iter().enumerate() {
                    if s.comp != comp || s.sb.level != l {
                        continue;
                    }
                    let (high, right) = (s.sb.y0 > 0, s.sb.x0 > 0);
                    if high {
                        b.ns = s.sb.y0;
                    }
                    b.slots[usize::from(high) * 2 + usize::from(right)] = i;
                }
                b
            })
            .collect()
    }

    /// The band holding row `y` of the level's region in its left or right half, if any (the
    /// left half of a low row is a band only at the coarsest level, the LL).
    pub(crate) fn slot(&self, y: usize, right: bool) -> Option<usize> {
        let i = self.slots[usize::from(y >= self.ns) * 2 + usize::from(right)];
        (i != usize::MAX).then_some(i)
    }
}

/// The inverse 9/7's zero-row test ([`crate::dwt::d97::InverseJob::zero`]) of component
/// `comp`: a band row is zero unless `nonzero[band][row]`.
pub(crate) fn zero_rows<'a>(
    bands: &'a [LevelBands],
    slots: &'a [BandSlot],
    nonzero: &'a [Vec<bool>],
) -> impl Fn(usize, usize, bool) -> bool + Sync + 'a {
    move |l, y, right| {
        bands[l]
            .slot(y, right)
            .is_some_and(|i| !nonzero[i][y - slots[i].sb.y0])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seq() -> SequenceHeader {
        SequenceHeader {
            width: 1280,
            height: 720,
            fps_num: 60,
            fps_den: 1,
            luma_levels: 5,
            chroma_levels: 4,
            block_log2: 6,
            mesh_log2: 5,
            wavelet: crate::dwt::Wavelet::Lifted97,
            luma_weights: vec![4096; 16],
            chroma_weights: vec![4096; 13],
            guide: true,
            continuous_cdfs: false,
            layout_coding: true,
            band_contexts: false,
            temporal_mv: false,
            temporal_motion: false,
            joint_bands: false,
            packets: false,
        }
    }

    #[test]
    fn coding_order_puts_parents_first() {
        let slots = band_slots(&seq());
        assert_eq!(slots.len(), 16 + 13 + 13);
        assert!(slots[..3].iter().all(BandSlot::is_ll));
        for (i, s) in slots.iter().enumerate() {
            match s.parent {
                Some(p) => {
                    assert!(p < i);
                    let ps = &slots[p];
                    assert_eq!(
                        (ps.comp, ps.sb.orient, ps.sb.level),
                        (s.comp, s.sb.orient, s.sb.level + 1)
                    );
                }
                None => assert!(s.is_ll() || s.sb.level == component_levels(&seq(), s.comp)),
            }
        }
        // The last band is luma HH at level 1.
        let last = slots.last().unwrap();
        assert_eq!(
            (last.comp, last.sb.level, last.sb.orient),
            (0, 1, Orient::HH)
        );
    }

    #[test]
    fn every_trained_table_fits_its_context() {
        for (set, (contexts, trained)) in untrained_contexts().iter().zip(TRAINED).enumerate() {
            let sizes: Vec<usize> = contexts.cdfs().map(|c| c.symbols()).collect();
            for &(k, weights) in trained {
                let k = usize::from(k);
                assert!(k < sizes.len(), "set {set}: CDF {k}");
                assert_eq!(weights.len(), sizes[k], "set {set}: CDF {k}");
            }
        }
    }

    #[test]
    fn isolated_values_are_zeroed_only_when_alone_and_small() {
        let step = 10 * 4096; // Δ = 10
        let threshold = 3 * 4096 / 2; // 1.5 steps
        let r = Rect {
            x0: 0,
            y0: 0,
            w: 16,
            h: 16,
        };
        let mut coeffs = Plane::<i16>::new(16, 16);
        let mut values = Plane::<i32>::new(16, 16);
        // Alone and small: zeroed.
        coeffs.set(1, 1, 12);
        values.set(1, 1, 1);
        // Alone but large (16 > 15): kept.
        coeffs.set(13, 1, -16);
        values.set(13, 1, -1);
        // Small, but a neighbouring block holds a value: both kept.
        coeffs.set(1, 13, 11);
        values.set(1, 13, 1);
        coeffs.set(5, 13, 30);
        values.set(5, 13, 3);
        let mut maps = BandMaps::new(r);
        for y in 0..r.h {
            maps.add_row(y, values.row_span(y, 0, r.w));
        }
        assert_eq!(
            maps.zero_isolated(&mut values, &coeffs, r, step, threshold, true),
            1
        );
        assert_eq!(values.get(1, 1), 0);
        // The 2×2 map follows: the zeroed value's block is empty, the kept ones' are not.
        assert!(!maps.sig1[0] && maps.sig1[6]);
        let rebuilt = SigPyramid::build(&values, r, 4);
        assert_eq!(maps.pyramid(4), rebuilt);
        assert_eq!(values.get(13, 1), -1);
        assert_eq!((values.get(1, 13), values.get(5, 13)), (1, 3));
    }

    /// The split as its definition reads: every row into its low and high halves, then every
    /// column, then the scaling.
    fn split_by_lines(band: &[i16], w: usize, h: usize) -> Vec<i16> {
        fn line(x: &[i32]) -> Vec<i32> {
            let (ns, nd) = (x.len().div_ceil(2), x.len() / 2);
            let mut out = vec![0; x.len()];
            for i in 0..nd {
                let d = x[2 * i + 1] - x[2 * i];
                out[ns + i] = d;
                out[i] = x[2 * i] + (d >> 1);
            }
            if x.len() % 2 == 1 {
                out[ns - 1] = x[x.len() - 1];
            }
            out
        }
        let mut t: Vec<i32> = band.iter().map(|&v| i32::from(v)).collect();
        for y in 0..h {
            let row = line(&t[y * w..][..w]);
            t[y * w..][..w].copy_from_slice(&row);
        }
        for x in 0..w {
            let col: Vec<i32> = (0..h).map(|y| t[y * w + x]).collect();
            for (y, v) in line(&col).into_iter().enumerate() {
                t[y * w + x] = v;
            }
        }
        let (w2, h2) = (w.div_ceil(2), h.div_ceil(2));
        (0..w * h)
            .map(|k| {
                let c = t[k];
                sat(match (k % w < w2, k / w < h2) {
                    (true, true) => 2 * c,
                    (false, false) => c / 2,
                    _ => c,
                })
            })
            .collect()
    }

    fn random_band(rng: &mut crate::rng::SplitMix64, w: usize, h: usize, max: i32) -> Vec<i16> {
        (0..w * h)
            .map(|_| {
                if rng.below(3) == 0 {
                    rng.range_i32(-max, max) as i16
                } else {
                    0
                }
            })
            .collect()
    }

    #[test]
    fn the_packet_split_is_the_haar_step_by_lines_and_joins_back() {
        let mut rng = crate::rng::SplitMix64::new(11);
        for &(w, h) in &[(1, 1), (2, 1), (1, 2), (2, 2), (5, 3), (8, 8), (17, 9), (64, 40), (97, 61)] {
            for max in [3, 300, 30000] {
                let band = random_band(&mut rng, w, h, max);
                let mut split = vec![0i16; w * h];
                haar_split(&band, &mut split, w, whole(w, h));
                assert_eq!(split, split_by_lines(&band, w, h), "{w}x{h}");
                // Joined: the band again, but for the halved high-high values' last bit.
                let mut joined = vec![0i16; w * h];
                let mut rows = vec![true; h];
                haar_join(&split, &mut joined, w, whole(w, h), &mut rows);
                assert!(rows.iter().all(|&r| r));
                for (k, (&a, &b)) in band.iter().zip(&joined).enumerate() {
                    let limit = if max == 30000 { i32::from(i16::MAX) } else { 2 };
                    assert!((i32::from(a) - i32::from(b)).abs() <= limit, "{w}x{h} at {k}: {a} {b}");
                }
            }
        }
    }

    #[test]
    fn packets_split_and_join_in_place_at_every_depth() {
        let mut rng = crate::rng::SplitMix64::new(5);
        for &(w, h) in &[(1, 1), (3, 2), (7, 5), (32, 18), (33, 19), (80, 45)] {
            let r = Rect { x0: 3, y0: 2, w, h };
            for depth in 0..=PACKET_MAX_DEPTH {
                let band = random_band(&mut rng, w, h, 200);
                let mut plane = Plane::<i16>::new(w + 5, h + 4);
                plane.fill(77);
                for y in 0..h {
                    plane.row_span_mut(r.y0 + y, r.x0, w).copy_from_slice(&band[y * w..][..w]);
                }
                // Each stage is the Haar step of the one before, on the band or its quadrants.
                let mut staged = PacketBand::new(&plane, r);
                assert_eq!(staged.stages[0], band);
                assert_eq!(staged.stages[1], split_by_lines(&band, w, h));
                staged.write(&mut plane, r, depth);
                for y in 0..h {
                    assert_eq!(
                        plane.row_span(r.y0 + y, r.x0, w),
                        &staged.stages[usize::from(depth)][y * w..][..w]
                    );
                }
                let mut rows = vec![true; h];
                packet_join(&mut plane, r, depth, &mut rows);
                for y in 0..h {
                    for (x, (&a, &b)) in band[y * w..][..w]
                        .iter()
                        .zip(plane.row_span(r.y0 + y, r.x0, w))
                        .enumerate()
                    {
                        let limit = 2 * i16::from(depth) + 1;
                        assert!((a - b).abs() <= limit, "{w}x{h} depth {depth} at {x},{y}");
                    }
                }
                // Nothing outside the band moved.
                assert!(plane.row(0).iter().all(|&v| v == 77));
                assert_eq!(plane.get(r.x0 + w, r.y0), 77);
            }
        }
    }

    #[test]
    fn a_join_reads_only_the_rows_that_hold_values() {
        let mut rng = crate::rng::SplitMix64::new(3);
        for &(w, h) in &[(6, 6), (9, 7), (40, 26), (41, 27)] {
            let r = Rect { x0: 1, y0: 1, w, h };
            for depth in 1..=PACKET_MAX_DEPTH {
                let mut rows: Vec<bool> = (0..h).map(|_| rng.below(3) == 0).collect();
                let mut sparse = Plane::<i16>::new(w + 2, h + 2);
                let mut dense = Plane::<i16>::new(w + 2, h + 2);
                for y in 0..h {
                    let row = random_band(&mut rng, w, 1, 200);
                    // Rows without values hold stale ones in `sparse` and zeros in `dense`.
                    sparse.row_span_mut(r.y0 + y, r.x0, w).copy_from_slice(&row);
                    if rows[y] {
                        dense.row_span_mut(r.y0 + y, r.x0, w).copy_from_slice(&row);
                    }
                }
                let mut all = vec![true; h];
                packet_join(&mut dense, r, depth, &mut all);
                packet_join(&mut sparse, r, depth, &mut rows);
                for y in 0..h {
                    if rows[y] {
                        assert_eq!(
                            sparse.row_span(r.y0 + y, r.x0, w),
                            dense.row_span(r.y0 + y, r.x0, w),
                            "{w}x{h} depth {depth} row {y}"
                        );
                    } else {
                        assert!(dense.row_span(r.y0 + y, r.x0, w).iter().all(|&v| v == 0));
                    }
                }
            }
        }
    }

    #[test]
    fn the_packet_choice_round_trips_and_rejects_a_third_split() {
        for (depths, offset) in [
            (vec![], 0),
            (vec![0, 0, 0], 0),
            (vec![1, 0, 2], 1),
            (vec![2, 2, 2], 3),
            (vec![0, 0, 1], 0),
        ] {
            let mut enc = RangeEncoder::new();
            write_packet_choice(&mut enc, &depths, offset);
            enc.encode_bits(8, 0xA5);
            let bytes = enc.finish();
            let mut dec = RangeDecoder::new(&bytes);
            let mut back = vec![9; depths.len()];
            assert_eq!(read_packet_choice(&mut dec, &mut back).unwrap(), offset);
            assert_eq!(back, depths);
            assert_eq!(dec.decode_bits(8), 0xA5);
        }
        // A frame that splits nothing pays one bit and has no offset.
        let mut enc = RangeEncoder::new();
        write_packet_choice(&mut enc, &[0, 0, 0], 2);
        enc.encode_bits(8, 0x3C);
        let bytes = enc.finish();
        let mut dec = RangeDecoder::new(&bytes);
        assert_eq!(read_packet_choice(&mut dec, &mut [9u8; 3]).unwrap(), 0);
        assert_eq!(dec.decode_bits(8), 0x3C);
        // Depth 3 does not exist.
        let mut enc = RangeEncoder::new();
        enc.encode_bits(1, 1);
        enc.encode_bits(2, 1);
        enc.encode_bits(2, 3);
        enc.encode_bits(4, 0);
        let bytes = enc.finish();
        let mut depths = [0u8; 3];
        assert!(read_packet_choice(&mut RangeDecoder::new(&bytes), &mut depths).is_err());
    }

    #[test]
    fn a_split_band_takes_the_frames_qp_offset() {
        let with = SequenceHeader {
            packets: true,
            joint_bands: true,
            ..seq()
        };
        let slots = band_slots(&with);
        let i = packet_slots(&with, &slots)[0];
        let slot = &slots[i];
        assert_eq!(split_step(slot, &with, 40, 0, 2), slot.step_q12(&with, 40));
        assert_eq!(split_step(slot, &with, 40, 1, 2), slot.step_q12(&with, 42));
        assert_eq!(split_step(slot, &with, 40, 2, 0), slot.step_q12(&with, 40));
        assert_eq!(split_step(slot, &with, 255, 1, 3), slot.step_q12(&with, 255));
    }

    #[test]
    fn only_a_packet_stream_has_splittable_bands() {
        let slots = band_slots(&seq());
        assert!(packet_slots(&seq(), &slots).is_empty());
        let with = SequenceHeader {
            packets: true,
            joint_bands: true,
            ..seq()
        };
        let split = packet_slots(&with, &slots);
        assert_eq!(split.len(), 3);
        for (&i, orient) in split.iter().zip([Orient::HL, Orient::LH, Orient::HH]) {
            let s = &slots[i];
            assert_eq!((s.comp, s.sb.level, s.sb.orient), (0, 1, orient));
        }
    }

    #[test]
    fn ll_prediction_round_trips() {
        let r = Rect {
            x0: 3,
            y0: 2,
            w: 9,
            h: 7,
        };
        let mut q = Plane::new(16, 12);
        for y in 0..r.h {
            for x in 0..r.w {
                q.set(r.x0 + x, r.y0 + y, ((x * 37 + y * 101) % 600) as i32 - 300);
            }
        }
        let mut res = Plane::new(r.w, r.h);
        ll_residuals(&q, r, &mut res);
        let mut back = Plane::new(16, 12);
        ll_reconstruct(&res, r, &mut back);
        for y in 0..r.h {
            assert_eq!(
                back.row_span(r.y0 + y, r.x0, r.w),
                q.row_span(r.y0 + y, r.x0, r.w)
            );
        }
    }
}
