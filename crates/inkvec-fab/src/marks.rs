//! What is cut besides the artwork, and where everything goes on the material: registration
//! crosses, the weeding border, the size-check square, and the rows of copies.

use crate::geom::{self, Region};
use crate::options::{Check, Level, Options};

/// Distance of the registration marks from the artwork's bounds.
const MARK_GAP_MM: f64 = 4.0;
/// Arm length of a registration cross.
const MARK_ARM_MM: f64 = 5.0;
/// Width of a registration cross's bars and of a weed border.
const MARK_BAR_MM: f64 = 0.8;
/// Gap between the design (with its marks and border) and the size-check square.
const SIZE_CHECK_GAP_MM: f64 = 3.0;
/// Gap between copies: room for scissors.
const COPY_GAP_MM: f64 = 5.0;

/// A cross at each of the four corners of `b`, its arms `arm` long end to end.
fn crosses(b: [f64; 4], arm: f64) -> Region {
    let (h, a) = (MARK_BAR_MM / 2.0, arm / 2.0);
    let bars: Vec<Region> = [[b[0], b[1]], [b[2], b[1]], [b[0], b[3]], [b[2], b[3]]]
        .iter()
        .flat_map(|c| {
            [
                geom::rect(c[0] - a, c[1] - h, c[0] + a, c[1] + h),
                geom::rect(c[0] - h, c[1] - a, c[0] + h, c[1] + a),
            ]
        })
        .collect();
    geom::union_all(bars.iter())
}

/// Registration crosses at the four corners outside `b`.
fn crosses_around(b: [f64; 4]) -> Region {
    let g = MARK_GAP_MM + MARK_ARM_MM / 2.0;
    crosses([b[0] - g, b[1] - g, b[2] + g, b[3] + g], MARK_ARM_MM)
}

/// Registration crosses in the corners of a frame `margin` wide around a design of `size`;
/// `None` when the frame is too narrow to hold one.
pub fn crosses_within(size: [f64; 2], margin: f64) -> Option<Region> {
    let arm = MARK_ARM_MM.min(0.6 * margin);
    let g = margin / 2.0;
    (arm > 2.0 * MARK_BAR_MM).then(|| crosses([-g, -g, size[0] + g, size[1] + g], arm))
}

/// A rectangular frame `gap` outside `b`, one bar wide, or nothing when `gap` is zero.
pub fn weed_border(b: [f64; 4], gap: f64) -> Region {
    if gap <= 0.0 {
        return Vec::new();
    }
    let at = |g: f64| geom::rect(b[0] - g, b[1] - g, b[2] + g, b[3] + g);
    geom::difference(&at(gap + MARK_BAR_MM), &at(gap))
}

/// The size-check square [`Options::size_check_mm`] asks for, below the lower left of `b`,
/// with the finding that says what it is for; nothing when it is not asked for.
fn size_check(b: [f64; 4], side: f64, checks: &mut Vec<Check>) -> Region {
    if side <= 0.0 {
        return Vec::new();
    }
    checks.push(Check::new(
        Level::Info,
        "sizeCheck",
        format!(
            "A {side:.1} mm square is cut below the design. Measure it once it is cut: if it is not {side:.1} mm, the cutter's program changed the size on import, and every part with it."
        ),
    ));
    let y = b[3] + SIZE_CHECK_GAP_MM;
    geom::rect(b[0], y, b[0] + side, y + side)
}

/// What every sheet shares around the bounds `b` of all the copies.
pub fn shared(b: [f64; 4], registration: bool, o: &Options, checks: &mut Vec<Check>) -> Region {
    let mut out = if registration {
        crosses_around(b)
    } else {
        Vec::new()
    };
    let around = geom::bounds(&out).map_or(b, |m| geom::join_bounds(b, m));
    out.extend(size_check(around, o.size_check_mm, checks));
    out
}

/// Width and height [`shared`] adds to the copies.
fn shared_size(registration: bool, o: &Options) -> [f64; 2] {
    let marks = if registration {
        2.0 * (MARK_GAP_MM + MARK_ARM_MM)
    } else {
        0.0
    };
    let square = if o.size_check_mm > 0.0 {
        o.size_check_mm + SIZE_CHECK_GAP_MM
    } else {
        0.0
    };
    [marks, marks + square]
}

/// Copies of one cell in rows, left to right and top to bottom.
#[derive(Clone, Debug)]
pub struct Layout {
    /// How many.
    copies: usize,
    /// How many to a row.
    columns: usize,
    /// From one copy to the next, across and down.
    pitch: [f64; 2],
    /// The material, turned the way the job fits it.
    pub mat_mm: Option<[f64; 2]>,
    /// The widest design that fits the material with this many copies.
    pub largest_mm: Option<f64>,
}

impl Layout {
    /// Lay [`Options::copies`] of a cell out on [`Options::mat_mm`], turned whichever way
    /// holds them all, or in about a square when no material is given. `cell` is one copy
    /// with its border, `design` the artwork in it. Warns when they do not fit.
    pub fn new(
        cell: [f64; 2],
        design: [f64; 2],
        registration: bool,
        o: &Options,
        checks: &mut Vec<Check>,
    ) -> Self {
        let copies = o.copies.clamp(1, MAX_COPIES) as usize;
        let pitch = [cell[0] + COPY_GAP_MM, cell[1] + COPY_GAP_MM];
        let extra = shared_size(registration, o);
        // Columns and rows there is room for on a mat.
        let room = |mat: [f64; 2]| {
            [0, 1].map(|i| {
                ((mat[i] - extra[i] + COPY_GAP_MM + 1e-6) / pitch[i])
                    .floor()
                    .max(0.0) as usize
            })
        };
        let Some(mat) = o.mat_mm.filter(|m| m[0] > 0.0 && m[1] > 0.0) else {
            let columns = (copies as f64 * pitch[1] / pitch[0]).sqrt().round() as usize;
            return Self {
                copies,
                columns: columns.clamp(1, copies),
                pitch,
                mat_mm: None,
                largest_mm: None,
            };
        };
        let ways = [mat, [mat[1], mat[0]]];
        let holds = |m: &[f64; 2]| room(*m)[0] * room(*m)[1];
        let turned = *ways.iter().find(|m| holds(m) >= copies).unwrap_or_else(|| {
            // Neither holds them all: the one that holds more, as given when equal.
            if holds(&ways[1]) > holds(&ways[0]) {
                &ways[1]
            } else {
                &ways[0]
            }
        });
        // What a copy is besides the artwork stays as it is when the artwork is resized.
        let trim = [cell[0] - design[0], cell[1] - design[1]];
        let largest = ways
            .iter()
            .flat_map(|m| (1..=copies).map(move |c| (*m, c)))
            .map(|(m, c)| {
                let n = [c as f64, copies.div_ceil(c) as f64];
                let each =
                    [0, 1].map(|i| (m[i] - extra[i] - (n[i] - 1.0) * COPY_GAP_MM) / n[i] - trim[i]);
                each[0].min(each[1] * design[0] / design[1])
            })
            .fold(0.0, f64::max);
        if holds(&turned) < copies {
            let what = if copies == 1 {
                "The job does not fit".to_string()
            } else {
                format!("{} of the {copies} copies fit", holds(&turned))
            };
            let hint = if largest > 1.0 {
                // Rounded down: what is rounded up does not fit.
                let largest = (largest * 10.0).floor() / 10.0;
                format!(" It fits with the design up to {largest:.1} mm wide.")
            } else {
                String::new()
            };
            checks.push(Check::new(
                Level::Error,
                "tooBig",
                format!(
                    "{what} on {:.1} mm by {:.1} mm of material.{hint}",
                    mat[0], mat[1]
                ),
            ));
        }
        Self {
            copies,
            columns: room(turned)[0].clamp(1, copies),
            pitch,
            mat_mm: Some(turned),
            largest_mm: (largest > 1.0).then_some(largest),
        }
    }

    /// Where each copy goes, relative to the first.
    pub fn places(&self) -> impl Iterator<Item = geom::Pt> + '_ {
        (0..self.copies).map(|i| {
            [
                (i % self.columns) as f64 * self.pitch[0],
                (i / self.columns) as f64 * self.pitch[1],
            ]
        })
    }

    /// How much every copy together adds to the size of one.
    pub fn spread(&self) -> [f64; 2] {
        self.places().fold([0.0, 0.0], |a, p| {
            [f64::max(a[0], p[0]), f64::max(a[1], p[1])]
        })
    }

    /// Every copy of `r`.
    pub fn tile(&self, r: &Region) -> Region {
        self.places()
            .flat_map(|[x, y]| geom::map(r, |p| [p[0] + x, p[1] + y], false))
            .collect()
    }
}

/// Most copies laid out at once: more is a typing mistake, not a job.
const MAX_COPIES: u32 = 500;

#[cfg(test)]
mod tests {
    use super::*;

    fn lay(copies: u32, mat: Option<[f64; 2]>, cell: [f64; 2]) -> (Layout, Vec<Check>) {
        let o = Options {
            copies,
            mat_mm: mat,
            ..Options::default()
        };
        let mut checks = Vec::new();
        let l = Layout::new(cell, cell, false, &o, &mut checks);
        (l, checks)
    }

    #[test]
    fn marks_and_border_sit_outside_the_artwork() {
        let b = [0.0, 0.0, 40.0, 30.0];
        let marks = crosses_around(b);
        assert_eq!(marks.len(), 4, "four crosses");
        let mb = geom::bounds(&marks).unwrap();
        assert!(mb[0] < -MARK_GAP_MM && mb[2] > 40.0 + MARK_GAP_MM);
        let border = weed_border(b, 3.0);
        assert!(geom::intersection(&border, &geom::rect(0.0, 0.0, 40.0, 30.0)).is_empty());
    }

    #[test]
    fn copies_fill_the_rows_of_a_mat() {
        // 50 mm cells on a 12 inch mat: five to a row (5·50 + 4·5 = 270 mm).
        let (l, checks) = lay(12, Some([304.8, 304.8]), [50.0, 50.0]);
        assert!(checks.is_empty());
        let b = geom::bounds(&l.tile(&geom::rect(0.0, 0.0, 50.0, 50.0))).unwrap();
        assert_eq!(b, [0.0, 0.0, 270.0, 160.0]);
        // As large as they could be: four rows of three, or three of four.
        assert!((l.largest_mm.unwrap() - (304.8 - 15.0) / 4.0).abs() < 1e-6);
    }

    #[test]
    fn a_long_job_turns_the_mat() {
        let (l, checks) = lay(1, Some([304.8, 609.6]), [500.0, 200.0]);
        assert!(checks.is_empty());
        assert_eq!(l.mat_mm, Some([609.6, 304.8]));
    }

    #[test]
    fn what_does_not_fit_is_said_with_the_size_that_would() {
        let (l, checks) = lay(1, Some([300.0, 200.0]), [400.0, 100.0]);
        assert_eq!(checks.len(), 1);
        assert_eq!(checks[0].code, "tooBig");
        assert!((l.largest_mm.unwrap() - 300.0).abs() < 1e-6);
        let (_, at_that) = lay(1, Some([300.0, 200.0]), [300.0, 75.0]);
        assert!(at_that.is_empty());
    }
}
