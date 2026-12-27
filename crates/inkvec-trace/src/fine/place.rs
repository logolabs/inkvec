//! Where in the pixel each ink lies.
//!
//! The shares say how much of an ink a pixel holds; the pixels around say on which side. An
//! ink's shares, enlarged like a picture, score every sub-square of a mixed pixel, and the
//! sub-squares are dealt out so that the total score is highest while **every ink gets as many
//! as it covers**. A thin gap that fills less than half of any sub-square would lose every one
//! of them to its surroundings; dealt out this way it keeps its place and its area.
//!
//! Inspired by: P. M. Atkinson, "Mapping sub-pixel boundaries from remotely sensed images"
//! (1997) and K. C. Mertens et al., "Using genetic algorithms in sub-pixel mapping",
//! International Journal of Remote Sensing 24(21), 2003, 4241–4247: classes are laid out
//! inside a pixel near the neighbours that hold them, their shares kept. The dealing here is
//! exact instead of a search: a transport problem with sixteen equal goods and at most three
//! takers.

use super::shares::{Mix, Reading, MOST};
use crate::symmetry::Mirror;
use rayon::prelude::*;
use std::collections::BTreeMap;

/// Sub-squares per pixel side.
pub(super) const U: usize = 4;
pub(super) const CELLS: usize = U * U;

/// What a pixel holds, sub-square by sub-square.
#[derive(Clone, Debug)]
pub(super) enum Inside {
    /// One ink.
    One(u16),
    /// Several.
    Shared(Box<Layout>),
}

/// The inks of a mixed pixel, sub-square by sub-square.
#[derive(Clone, Debug)]
pub(super) struct Layout {
    n: usize,
    ink: [u16; MOST],
    /// The scores, shifted so that the owner of a sub-square leads in it.
    score: [[f64; CELLS]; MOST],
    /// Which of the pixel's inks owns each sub-square.
    owner: [u8; CELLS],
}

impl Inside {
    /// The ink of a sub-square.
    pub(super) fn ink(&self, cell: usize) -> u16 {
        match self {
            Self::One(k) => *k,
            Self::Shared(l) => l.ink[l.owner[cell] as usize],
        }
    }

    /// How far ink `i` leads ink `j` in a sub-square: all the way in a pixel of one ink,
    /// `None` in one that does not hold both.
    pub(super) fn lead(&self, i: u16, j: u16, cell: usize) -> Option<f64> {
        let Self::Shared(l) = self else {
            return Some(1.0);
        };
        let at = |k: u16| (0..l.n).find(|&s| l.ink[s] == k);
        Some(l.score[at(i)?][cell] - l.score[at(j)?][cell])
    }

    /// The same seen in a mirror.
    fn image(&self, m: Mirror) -> Self {
        let Self::Shared(l) = self else {
            return self.clone();
        };
        let mut out = l.clone();
        for c in 0..CELLS {
            let d = image_of_cell(m, c);
            out.owner[c] = l.owner[d];
            for (to, from) in out.score.iter_mut().zip(&l.score) {
                to[c] = from[d];
            }
        }
        Self::Shared(out)
    }
}

/// Where a mirror takes a sub-square of a pixel, within the pixel's image.
fn image_of_cell(m: Mirror, c: usize) -> usize {
    let (x, y) = (c % U, c / U);
    match m {
        Mirror::V(_) => y * U + U - 1 - x,
        Mirror::H(_) => (U - 1 - y) * U + x,
        Mirror::Rot180(..) => CELLS - 1 - c,
    }
}

/// Make the layouts exact images of each other under every one of `mirrors`.
pub(super) fn mirror(inside: &mut [Inside], (w, h): (usize, usize), mirrors: &[Mirror]) {
    for &m in mirrors {
        for p in 0..w * h {
            let (x, y) = m.pixel((p % w) as i64, (p / w) as i64);
            let q = y as usize * w + x as usize;
            if q > p {
                inside[q] = inside[p].image(m);
            } else if let (true, Inside::Shared(l)) = (q == p, &mut inside[p]) {
                // A pixel on the axis is its own image: one half gives the other.
                for c in 0..CELLS {
                    let d = image_of_cell(m, c);
                    if d > c {
                        l.owner[d] = l.owner[c];
                        for s in &mut l.score {
                            s[d] = s[c];
                        }
                    }
                }
            }
        }
    }
}

/// Cubic interpolation (Catmull–Rom) at the centres of the sub-squares: the weights of the
/// five pixels around, from two before to two after.
const TAPS: [[f64; 5]; U] = taps();

const fn taps() -> [[f64; 5]; U] {
    let mut out = [[0.0; 5]; U];
    let mut s = 0;
    while s < U {
        let at = (s as f64 + 0.5) / U as f64 - 0.5;
        let mut i = 0;
        while i < 5 {
            let d = at - (i as f64 - 2.0);
            let d = if d < 0.0 { -d } else { d };
            out[s][i] = if d < 1.0 {
                (1.5 * d - 2.5) * d * d + 1.0
            } else if d < 2.0 {
                ((-0.5 * d + 2.5) * d - 4.0) * d + 2.0
            } else {
                0.0
            };
            i += 1;
        }
        s += 1;
    }
    out
}

/// Whether around pixel `p` its two main inks pass into each other slowly.
///
/// From one pixel to the next, an edge changes the share of an ink by half of its whole
/// change there or more, at any angle, and so does a line, however thin: a pixel averages
/// over one pixel. Smaller steps are no edge, they are a gradient that reads like a mixture
/// of two inks. Its shares are real, but they say nothing about where in a pixel an ink lies;
/// dealt out, they would make a comb.
fn slow(r: &Reading<'_>, p: usize, w: usize, h: usize) -> bool {
    /// The mean step, large steps counting more, as a part of the whole change.
    const STEP: f64 = 0.4;
    let m = &r.mix[p];
    let mut two = [0, 1, 2];
    two[..m.n].sort_by(|&a, &b| {
        m.share[b]
            .total_cmp(&m.share[a])
            .then(m.ink[a].cmp(&m.ink[b]))
    });
    let (i, j) = (m.ink[two[0]], m.ink[two[1]]);
    let (x, y) = (p % w, p / w);
    let (xs, ys) = (
        x.saturating_sub(2)..(x + 3).min(w),
        y.saturating_sub(2)..(y + 3).min(h),
    );
    // The share of one of them, where the pixel holds little else.
    let of = |x: usize, y: usize| {
        let m = &r.mix[y * w + x];
        let (a, b) = (m.of(i), m.of(j));
        (a + b > 0.9).then(|| b / (a + b))
    };
    let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut sum, mut squares) = (0.0, 0.0);
    for y in ys.clone() {
        for x in xs.clone() {
            let Some(s) = of(x, y) else { continue };
            (low, high) = (low.min(s), high.max(s));
            let right = (x + 1 < xs.end).then(|| of(x + 1, y)).flatten();
            let below = (y + 1 < ys.end).then(|| of(x, y + 1)).flatten();
            for t in right.into_iter().chain(below) {
                sum += (t - s).abs();
                squares += (t - s) * (t - s);
            }
        }
    }
    squares < STEP * sum * (high - low)
}

/// What every pixel holds; `subpixel` scores the sub-squares instead of the enlarged shares.
pub(super) fn layouts(
    r: &Reading<'_>,
    w: usize,
    h: usize,
    subpixel: Option<crate::Subpixel>,
) -> Vec<Inside> {
    let mut all = Pixels {
        r,
        w,
        h,
        given: BTreeMap::new(),
    };
    if let Some(f) = subpixel {
        all.ask(f);
    }
    let mut inside: Vec<Inside> = (0..w * h)
        .into_par_iter()
        .with_min_len(w)
        .map(|p| all.lay(p, &[]))
        .collect();
    let held = all.held_together(&inside);
    let again: Vec<(usize, Inside)> = (held.par_iter())
        .map(|(&p, held)| (p, all.lay(p, held)))
        .collect();
    for (p, l) in again {
        inside[p] = l;
    }
    inside
}

/// Sub-squares that an ink must have in a pixel: the ink and the sub-square.
type Held = Vec<(u16, usize)>;

/// The pixels to be laid out.
struct Pixels<'a> {
    r: &'a Reading<'a>,
    w: usize,
    h: usize,
    /// Scores from elsewhere, for the inks of the mixed pixels.
    given: BTreeMap<(usize, u16), [f32; CELLS]>,
}

impl Pixels<'_> {
    /// Have the inks of every mixed pixel scored by `f`.
    fn ask(&mut self, f: crate::Subpixel) {
        let r = self.r;
        let all = 0..self.w * self.h;
        let mut of = BTreeMap::<u16, Vec<usize>>::new();
        for p in all.clone().filter(|&p| r.mix[p].n > 1) {
            for &k in &r.mix[p].ink[..r.mix[p].n] {
                of.entry(k).or_default().push(p);
            }
        }
        for (k, at) in of {
            let share: Vec<f32> = all.clone().map(|p| r.mix[p].of(k) as f32).collect();
            let beside: Vec<[f32; 4]> = (all.clone().into_par_iter())
                .map(|p| {
                    let (a, b) = (r.pixel(p), r.colour(k, p));
                    std::array::from_fn(|i| ((a[i] - b[i]) / 255.0) as f32)
                })
                .collect();
            let scores = f((self.w, self.h), &share, &beside, &at);
            self.given.extend(at.iter().map(|&p| (p, k)).zip(scores));
        }
    }

    /// The score of an ink in every sub-square of a pixel: its shares around it, enlarged.
    fn score(&self, p: usize, ink: u16) -> [f64; CELLS] {
        let at = |v: usize, d: usize, n: usize| (v + d).saturating_sub(2).min(n - 1);
        let (x, y) = (p % self.w, p / self.w);
        let mut s = [0.0; CELLS];
        for dy in 0..5 {
            let line = at(y, dy, self.h) * self.w;
            let mut row = [0.0; U];
            for dx in 0..5 {
                let v = self.r.mix[line + at(x, dx, self.w)].of(ink);
                for (row, t) in row.iter_mut().zip(&TAPS) {
                    *row += v * t[dx];
                }
            }
            for (c, s) in s.iter_mut().enumerate() {
                *s += TAPS[c / U][dy] * row[c % U];
            }
        }
        s
    }

    /// Lay out one pixel.
    fn lay(&self, p: usize, held: &[(u16, usize)]) -> Inside {
        let mut m = self.r.mix[p];
        for &(k, _) in held {
            if m.n < MOST && !m.ink[..m.n].contains(&k) {
                (m.ink[m.n], m.share[m.n]) = (k, 0.0);
                m.n += 1;
            }
        }
        if m.n <= 1 {
            return Inside::One(m.ink[0]);
        }
        let mut score = [[0.0; CELLS]; MOST];
        for (s, &k) in score.iter_mut().zip(&m.ink[..m.n]) {
            *s = match self.given.get(&(p, k)) {
                Some(given) if held.is_empty() => given.map(f64::from),
                _ => self.score(p, k),
            };
        }
        Inside::Shared(Box::new(if slow(self.r, p, self.w, self.h) {
            compare(&m, score)
        } else {
            deal(&m, score, held)
        }))
    }

    /// Where a line thinner than a pixel would fall into dots: the sub-squares that keep it
    /// whole.
    ///
    /// A line 0.4 px thick has six of the sixteen sub-squares of every pixel it runs through.
    /// Nothing in the scores says that they have to touch the next pixel's six, and along a
    /// column of pixels two rows of three, or three of two, are as good as any. So where its
    /// parts in two neighbours do not hang together, both must give it the pair on their
    /// border that costs least.
    ///
    /// It is such a line if everything around one of the two is one other ink, and less than
    /// half of any pixel there is the line's. An edge has the full ink beside it; and between
    /// two *different* inks the slope often has the colour of a third, which is no line. Nor
    /// are two tips of a full area with a band between them: there the band must stay whole.
    fn held_together(&self, inside: &[Inside]) -> BTreeMap<usize, Held> {
        let (w, h, mix) = (self.w, self.h, &self.r.mix);
        let bare = |p: usize, k: u16| mix[p].of(k) == 0.0;
        let thin = |p: usize, k: u16| !bare(p, k) && mix[p].of(k) < 0.5;
        let lone = |p: usize, k: u16| {
            let ground = mix[p].ink[usize::from(mix[p].ink[0] == k)];
            let line = |q: usize| mix[q].of(k) < 0.5 && mix[q].of(k) + mix[q].of(ground) > 0.999;
            mix[p].n == 2 && self.r.around(p).all(line)
        };
        let mut held = BTreeMap::<usize, Held>::new();
        // Two pixels, the ink, and in which of four directions the second lies.
        let mut steps = Vec::new();
        for p in (0..w * h).filter(|&p| mix[p].n > 1) {
            let (right, below) = (p % w + 1 < w, p / w + 1 < h);
            let next = [
                right.then_some(p + 1),
                below.then_some(p + w),
                (right && below).then_some(p + w + 1),
                (!p.is_multiple_of(w) && below).then(|| p + w - 1),
            ];
            for &k in mix[p].ink[..mix[p].n].iter().filter(|&&k| thin(p, k)) {
                let alone = lone(p, k);
                for (way, q) in next.iter().enumerate() {
                    let runs_on = |&q: &usize| thin(q, k) && (alone || lone(q, k));
                    steps.extend(q.filter(runs_on).map(|q| (p, q, k, way)));
                }
            }
        }
        if steps.is_empty() {
            return held;
        }
        let top = sub_squares(inside, w, h);
        let (piece, of) = crate::split_components(&top, w * U, h * U);
        let cell = |p: usize, c: usize| (p / w * U + c / U) * w * U + p % w * U + c % U;
        let mut full = vec![false; of.len()];
        for (p, c) in (0..w * h).flat_map(|p| (0..CELLS).map(move |c| (p, c))) {
            full[piece[cell(p, c)] as usize] |= mix[p].of(top[cell(p, c)]) >= 0.5;
        }
        let pieces = |p: usize, k: u16| -> Vec<u16> {
            let own = (0..CELLS).map(|c| cell(p, c)).filter(|&c| top[c] == k);
            own.map(|c| piece[c]).collect()
        };
        // What an ink lacks to own a sub-square.
        let lacks = |p: usize, k: u16, c: usize| {
            let lead = inside[p].lead(inside[p].ink(c), k, c);
            lead.map_or(1.0, |l| l.max(0.0))
        };
        const LAST: usize = U - 1;
        for (p, q, k, way) in steps {
            let (a, b) = (pieces(p, k), pieces(q, k));
            let leads_to_full = |v: &[u16]| v.iter().any(|&i| full[i as usize]);
            if a.iter().any(|i| b.contains(i)) || leads_to_full(&a) && leads_to_full(&b) {
                continue;
            }
            let mut hold = |p: usize, c: usize| held.entry(p).or_default().push((k, c));
            if way < 2 {
                let pair = |i: usize| match way {
                    0 => (i * U + LAST, i * U),
                    _ => (LAST * U + i, i),
                };
                let cost = |i: usize| lacks(p, k, pair(i).0) + lacks(q, k, pair(i).1);
                let best = (0..U).min_by(|&a, &b| cost(a).total_cmp(&cost(b)));
                let (a, b) = pair(best.expect("a border has sub-squares"));
                hold(p, a);
                hold(q, b);
                continue;
            }
            // Corner to corner, past two pixels without the ink: the one with more of it
            // around lends it the sub-square between.
            let (beside, near, far) = if way == 2 {
                (p + 1, 0, LAST)
            } else {
                (p - 1, LAST, 0)
            };
            let below = p + w;
            if bare(beside, k) && bare(below, k) {
                hold(p, LAST * U + far);
                hold(q, near);
                let (a, b) = (LAST * U + near, far);
                if self.score(beside, k)[a] >= self.score(below, k)[b] {
                    hold(beside, a);
                } else {
                    hold(below, b);
                }
            }
        }
        held
    }
}

/// The ink of every sub-square of the picture, row by row.
pub(super) fn sub_squares(inside: &[Inside], w: usize, h: usize) -> Vec<u16> {
    let mut out = Vec::with_capacity(w * h * CELLS);
    for y in 0..h * U {
        for pixel in &inside[y / U * w..][..w] {
            out.extend((0..U).map(|x| pixel.ink(y % U * U + x)));
        }
    }
    out
}

/// Give each sub-square to the ink that is strongest there.
fn compare(m: &Mix, score: [[f64; CELLS]; MOST]) -> Layout {
    let strongest = |c: usize| {
        let more = |&a: &usize, &b: &usize| {
            score[a][c]
                .total_cmp(&score[b][c])
                .then(m.ink[b].cmp(&m.ink[a]))
        };
        (0..m.n).max_by(more).unwrap_or(0) as u8
    };
    Layout {
        n: m.n,
        ink: m.ink,
        owner: std::array::from_fn(strongest),
        score,
    }
}

/// The sub-squares that join `ends` to each other and to where ink `i` is strongest, the
/// cheapest found one end after the other.
fn joined(i: usize, n: usize, score: &[[f64; CELLS]; MOST], ends: &[usize]) -> [bool; CELLS] {
    /// The price of a sub-square that costs nothing, so that a way is no longer than it must.
    const STEP: f64 = 0.05;
    let others = |c: usize| {
        let rest = (0..n).filter(|&j| j != i).map(|j| score[j][c]);
        rest.fold(f64::NEG_INFINITY, f64::max)
    };
    let behind: [f64; CELLS] = std::array::from_fn(|c| others(c) - score[i][c]);
    let mut set = [false; CELLS];
    let start = (0..CELLS).min_by(|&a, &b| behind[a].total_cmp(&behind[b]));
    set[start.expect("a pixel has sub-squares")] = true;
    for &end in ends {
        // Dijkstra's shortest way from the set to this end, over sixteen places.
        let mut far = set.map(|s| if s { 0.0 } else { f64::INFINITY });
        let (mut from, mut done) = ([CELLS; CELLS], [false; CELLS]);
        while !done[end] {
            let near = (0..CELLS).filter(|&c| !done[c]);
            let Some(c) = near.min_by(|&a, &b| far[a].total_cmp(&far[b])) else {
                break;
            };
            done[c] = true;
            let (x, y) = (c % U, c / U);
            let next = [
                (x > 0).then(|| c - 1),
                (x + 1 < U).then(|| c + 1),
                (y > 0).then(|| c - U),
                (y + 1 < U).then(|| c + U),
            ];
            for d in next.into_iter().flatten() {
                let to = far[c] + behind[d].max(0.0) + STEP;
                if to < far[d] {
                    (far[d], from[d]) = (to, c);
                }
            }
        }
        let mut c = end;
        while c < CELLS && !set[c] {
            set[c] = true;
            c = from[c];
        }
    }
    set
}

/// Deal the sub-squares out: each ink as many as it covers, the total score the highest. An
/// ink with sub-squares it must have (`held`) gets those first, joined, and more than it
/// covers if it takes that.
fn deal(m: &Mix, mut score: [[f64; CELLS]; MOST], held: &[(u16, usize)]) -> Layout {
    /// How far an ink leads at least in a sub-square it must have.
    const LEAD: f64 = 0.25;
    let n = m.n;
    // How many each gets: rounded down, and what is left to the largest remainders.
    let mut room = [0usize; MOST];
    let mut rest = [0.0; MOST];
    for i in 0..n {
        let c = m.share[i] * CELLS as f64;
        room[i] = (c + 1e-6) as usize;
        rest[i] = c - room[i] as f64;
    }
    for _ in room.iter().sum::<usize>()..CELLS {
        let most = |&a: &usize, &b: &usize| rest[a].total_cmp(&rest[b]).then(b.cmp(&a));
        let i = (0..n).max_by(most).unwrap_or(0);
        room[i] += 1;
        rest[i] -= 1.0;
    }
    let mut must = [CELLS as u8; CELLS];
    for i in (0..n).filter(|&i| held.iter().any(|h| h.0 == m.ink[i])) {
        let ends: Vec<usize> = held
            .iter()
            .filter(|h| h.0 == m.ink[i])
            .map(|h| h.1)
            .collect();
        let set = joined(i, n, &score, &ends);
        for (owner, set) in must.iter_mut().zip(set) {
            if set && *owner == CELLS as u8 {
                *owner = i as u8;
            }
        }
        let needs = must.iter().filter(|&&o| o == i as u8).count();
        while room[i] < needs {
            let most = (0..n)
                .filter(|&j| j != i)
                .max_by_key(|&j| (room[j], std::cmp::Reverse(j)));
            room[most.expect("a mixed pixel has two inks")] -= 1;
            room[i] += 1;
        }
    }
    let own = score;
    for (c, &i) in must.iter().enumerate().filter(|m| usize::from(*m.1) < n) {
        // More than any way of dealing the others could win.
        score[usize::from(i)][c] += 1e3;
    }
    // One sub-square at a time goes to the ink that costs the total least; a full ink passes
    // one of its own on. With three inks that is a chain of at most two passes.
    let mut owner = [0u8; CELLS];
    let mut given = [0usize; MOST];
    for c in 0..CELLS {
        // The cheapest way for ink i to pass a sub-square on to ink j, and which.
        let mut pass = [[(f64::INFINITY, 0usize); MOST]; MOST];
        for (b, &o) in owner.iter().enumerate().take(c) {
            let i = o as usize;
            for j in (0..n).filter(|&j| j != i) {
                let loss = score[i][b] - score[j][b];
                if loss < pass[i][j].0 {
                    pass[i][j] = (loss, b);
                }
            }
        }
        let mut best = (f64::INFINITY, [0usize; MOST], 0usize);
        for a in 0..n {
            let first = -score[a][c];
            if given[a] < room[a] && first < best.0 {
                best = (first, [a, 0, 0], 1);
            }
            for b in (0..n).filter(|&b| b != a) {
                let second = first + pass[a][b].0;
                if given[b] < room[b] && second < best.0 {
                    best = (second, [a, b, 0], 2);
                }
                for d in (0..n).filter(|&d| d != a && d != b) {
                    let third = second + pass[b][d].0;
                    if given[d] < room[d] && third < best.0 {
                        best = (third, [a, b, d], 3);
                    }
                }
            }
        }
        let (_, way, len) = best;
        for s in (1..len).rev() {
            owner[pass[way[s - 1]][way[s]].1] = way[s] as u8;
        }
        owner[c] = way[0] as u8;
        given[way[len - 1]] += 1;
    }
    score = own;
    lead_where_owned(n, &mut score, &owner);
    for (c, &i) in must.iter().enumerate().filter(|m| usize::from(*m.1) < n) {
        let i = usize::from(i);
        let others = (0..n).filter(|&j| j != i).map(|j| score[j][c]);
        score[i][c] = score[i][c].max(others.fold(f64::NEG_INFINITY, f64::max) + LEAD);
    }
    Layout {
        n,
        ink: m.ink,
        score,
        owner,
    }
}

/// Shift each ink's scores by one amount so that it leads in the sub-squares it owns: half
/// way between the least that lets it keep them and the most that lets the others keep
/// theirs. The dealing is a best one, so such amounts exist.
fn lead_where_owned(n: usize, score: &mut [[f64; CELLS]; MOST], owner: &[u8; CELLS]) {
    let mut shift = [0.0f64; MOST];
    for _ in 0..12 {
        let old = shift;
        for k in 0..n {
            let (mut low, mut high) = (f64::NEG_INFINITY, f64::INFINITY);
            for (c, &o) in owner.iter().enumerate() {
                let o = o as usize;
                if o == k {
                    for j in (0..n).filter(|&j| j != k) {
                        low = low.max(score[j][c] + shift[j] - score[k][c]);
                    }
                } else {
                    high = high.min(score[o][c] + shift[o] - score[k][c]);
                }
            }
            shift[k] = match (low.is_finite(), high.is_finite()) {
                (true, true) => 0.5 * (low + high),
                (false, true) => shift[k].min(high - 1e-6),
                _ => shift[k],
            };
        }
        if (0..n).all(|k| (shift[k] - old[k]).abs() < 1e-6) {
            break;
        }
    }
    for (s, d) in score.iter_mut().zip(shift).take(n) {
        for v in s {
            *v += d;
        }
    }
}
