//! The teeth the solve cuts into a boundary, taken out again.
//!
//! Area coverage does not determine a boundary (see the module above), and in one place the
//! solve is pushed into teeth: a strip one or two pixels wide between two shapes, in a colour
//! between theirs. It has no ink of its own, so each of its pixels belongs to one neighbour or
//! the other, and asks to be covered by half. No straight boundary does that for a whole strip.
//! One that goes out and in again at every pixel does, so that is what comes back: the shaded
//! side of the oar in `noto-emoji/emoji_u1f6a3_1f3fb_200d_2640` turned back seventeen times in a
//! row at 128 px.
//!
//! Points lie about a pixel apart, so a boundary that turns back at point after point, left and
//! right in turn, alternates as fast as the points can show. Nothing that fine was measured:
//! teeth the other way round cover the pixels as well. What was measured is the line down
//! their middle, and `(a + 2p + b) / 4`, over a point `p` and its neighbours `a` and `b`, is that
//! line: it takes an alternation from point to point out entirely, and leaves a straight run
//! where it is. How far a point moves is what the solve did not know about it, so it is the
//! least its sigma can be, and the fit is free to draw the strip as one line.
//!
//! The staircase of a picture without anti-aliasing is such a boundary as well, and its line
//! down the middle is the edge that was drawn: a disc of 44 px comes back as four arcs.
//!
//! Not from the literature. The kernel is the binomial smoothing kernel of order two, whose
//! response is zero at half the sampling rate; that it is applied only where the boundary
//! alternates at that rate is this module's.
//!
//! # Measured
//!
//! At 128 px, 246 icons: 11 change, none has a false saw-tooth edge any more where 3 did, and the
//! three whose artist drew one (a brush's bristles, a thatched roof, a wavy mouth) keep it.
//! Smoothness is 2.7 % nearer the artist's, on 580 unseen icons 1.0 % (41 change); colour and
//! outlines are level. Other limits: at 45 degrees all of it is level, at 90, or with runs of 5,
//! smoothness is worse again, and with runs of 3 it gains a little and colour and outlines lose
//! a little. Raising the sigma of every uneven stretch after the solve instead
//! (`contour::inflate_for_curvature` once more) took the teeth out as well, and cost 161 icons
//! some of their real detail.

use super::Vars;
use crate::planar::PlanarMap;
use inkvec_core::{math::DetMath, Point};

/// A point turns back when the boundary changes direction by this much or more there, degrees.
/// Teeth turn by 95 to 135.
const TURN: f64 = 60.0;
/// Fewest neighbouring points that turn back, each the other way from the last: two teeth.
/// One may be a real notch.
const RUN: usize = 4;
/// A closed outline of fewer points is left alone: about eight pixels across, it may be a star.
const TINY_OUTLINE: usize = 32;

/// Take the teeth out of `pos`, the solved position of every unknown, and raise the sigma of the
/// points that move. Returns how many do.
pub(super) fn take_out(map: &mut PlanarMap, vars: &Vars, pos: &mut [Point]) -> usize {
    let mut moved = 0;
    for (e, ids) in map.edges.iter_mut().zip(&vars.var) {
        let line: Vec<Point> = ids.iter().map(|&v| pos[v as usize]).collect();
        // The points on the frame stay on it, as the solve kept them there.
        let free = |k: usize| vars.pin[ids[k] as usize] == 0;
        for k in teeth(&line, e.closed, free) {
            let (a, p, b) = around(&line, k);
            let mid = Point::new(
                0.25 * (a.x + b.x) + 0.5 * p.x,
                0.25 * (a.y + b.y) + 0.5 * p.y,
            );
            pos[ids[k] as usize] = mid;
            e.sigma[k] = e.sigma[k].max(p.dist(mid));
            moved += 1;
        }
    }
    moved
}

/// Point `k` of `line` with the points before and after it, the line taken as closed.
fn around(line: &[Point], k: usize) -> (Point, Point, Point) {
    let n = line.len();
    (line[(k + n - 1) % n], line[k], line[(k + 1) % n])
}

/// The points of every run of teeth in `line`, among those that are `free` to move. The ends of
/// an open line are shared with other boundaries, and never are.
///
/// Where the points lie a little closer together than the pixels, one of them falls on the
/// side of a tooth instead of its tip. So a run goes on over a single point that does not turn
/// back, which then belongs to it; but somewhere [`RUN`] points without one in between have to
/// show that it is one.
fn teeth(line: &[Point], closed: bool, free: impl Fn(usize) -> bool) -> Vec<usize> {
    let n = line.len();
    if n < RUN + 2 || (closed && n < TINY_OUTLINE) {
        return Vec::new();
    }
    // +1 or -1 where the line turns back, by the side it turns to, 0 elsewhere; None where it
    // cannot move.
    let (sin, cos) = TURN.to_radians().det_sin_cos();
    let turn = |k: usize| -> Option<i8> {
        if !closed && (k == 0 || k + 1 == n) || !free(k) {
            return None;
        }
        let (a, p, b) = around(line, k);
        let (ux, uy, vx, vy) = (p.x - a.x, p.y - a.y, b.x - p.x, b.y - p.y);
        let (cross, dot) = (ux * vy - uy * vx, ux * vx + uy * vy);
        // At an angle of TURN or more: past the ray at TURN, on either side.
        let back = cross.abs() * cos >= dot * sin && cross != 0.0;
        Some(if back { cross.signum() as i8 } else { 0 })
    };
    let turns: Vec<Option<i8>> = (0..n).map(turn).collect();
    let back = |k: usize| turns[k].is_some_and(|t| t != 0);
    // Start where no run can be under way, so that none is cut by the start of a closed line.
    let first = (0..n)
        .find(|&k| !back(k) && !back((k + n - 1) % n))
        .unwrap_or(0);
    let (mut out, mut run) = (Vec::new(), Run::default());
    for k in (0..n).map(|i| (first + i) % n) {
        match turns[k] {
            Some(0) if run.last != 0 && run.side.is_none() => run.side = Some(k),
            Some(t) if t != 0 => {
                if run.last != -t {
                    run.end(&mut out);
                }
                run.add(k, t);
            }
            _ => run.end(&mut out),
        }
    }
    run.end(&mut out);
    out
}

/// A run of teeth under way.
#[derive(Default)]
struct Run {
    points: Vec<usize>,
    /// The side its last point turns to; 0 before the first.
    last: i8,
    /// How many points up to the last have turned back one after the other, and the most that did.
    streak: usize,
    longest: usize,
    /// The point after the last, if it does not turn back.
    side: Option<usize>,
}

impl Run {
    fn add(&mut self, k: usize, turn: i8) {
        self.streak = if self.side.is_some() {
            1
        } else {
            self.streak + 1
        };
        self.longest = self.longest.max(self.streak);
        self.points.extend(self.side.take());
        self.points.push(k);
        self.last = turn;
    }

    /// The run is over: keep its points if they are teeth, and start anew.
    fn end(&mut self, out: &mut Vec<usize>) {
        if self.longest >= RUN {
            out.append(&mut self.points);
        }
        *self = Self::default();
    }
}

#[cfg(test)]
mod tests;
