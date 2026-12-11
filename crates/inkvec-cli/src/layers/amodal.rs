//! Certified self-similar repeat completion (pure Rust) for [`super::simplified_rings`].
//!
//! Every candidate proposed here is passed through [`super::check::certify_completion`]
//! (`V ⊆ E ⊆ V ∪ U`) and the gate parameter count check before acceptance, so no visible
//! pixel can ever change.

use inkvec_core::Point;
use inkvec_fit::curves::{fit_cubics_with, Segment};

use super::region::Region;
use super::{shape, CycRing, Option3};

/// Splice a sequence of segments replacing run `a ..= b` (between `prev` and `next`) of `c`.
fn splice_segments(
    c: &CycRing,
    prev: usize,
    next: usize,
    replacement: &[Segment],
) -> Option<CycRing> {
    if replacement.is_empty() {
        return None;
    }
    let n = c.len();
    let mut verts = Vec::new();
    let mut segs = Vec::new();
    let mut covered = Vec::new();
    let mut i = next;
    loop {
        verts.push(c.verts[i]);
        segs.push(c.segs[i].clone());
        covered.push(c.covered[i]);
        if i == prev {
            break;
        }
        i = (i + 1) % n;
    }
    let mut cur = c.verts[(prev + 1) % n];
    for seg in replacement {
        verts.push(cur);
        segs.push(seg.clone());
        covered.push(false);
        cur = seg.end();
    }
    Some(CycRing {
        verts,
        segs,
        covered,
    })
}

/// Resample a closed ring `c` into `n_out` evenly-spaced points while tracking whether each
/// sample came from the covered run `a ..= b`.
fn sample_ring_uniform(
    c: &CycRing,
    a: usize,
    b: usize,
    n_out: usize,
) -> Option<(Vec<Point>, Vec<bool>, usize, usize)> {
    let n = c.len();
    let mut poly = Vec::new();
    let mut seg_cov = Vec::new();
    let in_run = |idx: usize| -> bool {
        if b >= a {
            idx >= a && idx <= b
        } else {
            idx >= a || idx <= b
        }
    };
    for i in 0..n {
        let mut pts = vec![c.verts[i]];
        shape::flatten_segment(c.verts[i], &c.seg(i), &mut pts);
        let cov = in_run(i);
        for w in pts.windows(2) {
            let d = w[0].dist(w[1]);
            if d > 1e-9 {
                poly.push(w[0]);
                seg_cov.push(cov);
            }
        }
    }
    let m = poly.len();
    if m < 8 {
        return None;
    }
    let mut cum = Vec::with_capacity(m + 1);
    cum.push(0.0f64);
    let mut total = 0.0f64;
    for i in 0..m {
        total += poly[i].dist(poly[(i + 1) % m]);
        cum.push(total);
    }
    if total < 4.0 {
        return None;
    }
    let step = total / n_out as f64;
    let mut pts = Vec::with_capacity(n_out);
    let mut hid = Vec::with_capacity(n_out);
    let mut idx = 0usize;
    for k in 0..n_out {
        let s = k as f64 * step;
        while idx + 1 < m && cum[idx + 1] < s {
            idx += 1;
        }
        let s0 = cum[idx];
        let s1 = cum[idx + 1];
        let t = if s1 > s0 + 1e-12 {
            ((s - s0) / (s1 - s0)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let p0 = poly[idx];
        let p1 = poly[(idx + 1) % m];
        pts.push(Point::new(p0.x + t * (p1.x - p0.x), p0.y + t * (p1.y - p0.y)));
        hid.push(seg_cov[idx]);
    }
    // Find the single contiguous hidden run in the uniform loop.
    let first_vis = hid.iter().position(|&h| !h)?;
    let mut run_start = None;
    let mut run_len = 0usize;
    for o in 1..=n_out {
        let i = (first_vis + o) % n_out;
        if hid[i] {
            run_start = Some(i);
            let mut j = i;
            while hid[j] && run_len < n_out {
                run_len += 1;
                j = (j + 1) % n_out;
            }
            break;
        }
    }
    let rs = run_start?;
    if run_len < 3 || run_len + 24 >= n_out {
        return None;
    }
    Some((pts, hid, rs, run_len))
}

/// Closed-form 2D Kabsch rigid alignment (rotation, optional mirror) mapping `src` onto `dst`.
/// Returns `(transform_fn_params: (cs, ct, r00, r01, r10, r11), rms)`.
fn kabsch_2d(src: &[Point], dst: &[Point], mirror: bool) -> (Point, Point, [f64; 4], f64) {
    let n = src.len() as f64;
    let cs = Point::new(
        src.iter().map(|p| p.x).sum::<f64>() / n,
        src.iter().map(|p| p.y).sum::<f64>() / n,
    );
    let ct = Point::new(
        dst.iter().map(|p| p.x).sum::<f64>() / n,
        dst.iter().map(|p| p.y).sum::<f64>() / n,
    );
    // H = sum (s - cs) (d - ct)^T
    let (mut h00, mut h01, mut h10, mut h11) = (0.0, 0.0, 0.0, 0.0);
    for (&s, &d) in src.iter().zip(dst) {
        let sx = s.x - cs.x;
        let sy = if mirror { -(s.y - cs.y) } else { s.y - cs.y };
        let dx = d.x - ct.x;
        let dy = d.y - ct.y;
        h00 += sx * dx;
        h01 += sx * dy;
        h10 += sy * dx;
        h11 += sy * dy;
    }
    let ang = (h01 - h10).atan2(h00 + h11);
    let (s, c) = ang.sin_cos();
    // Apply y-reflection first if `mirror`, then rotation by `ang`:
    // x' = c*sx - s*sy, y' = s*sx + c*sy where sy = -y if mirror.
    let m = if mirror {
        [c, s, s, -c]
    } else {
        [c, -s, s, c]
    };
    let mut err2 = 0.0;
    for (&p, &q) in src.iter().zip(dst) {
        let px = p.x - cs.x;
        let py = p.y - cs.y;
        let rx = m[0] * px + m[1] * py + ct.x;
        let ry = m[2] * px + m[3] * py + ct.y;
        let ex = rx - q.x;
        let ey = ry - q.y;
        err2 += ex * ex + ey * ey;
    }
    (cs, ct, m, (err2 / n).sqrt())
}

/// Pure-Rust Rule 2 (`outline_clean.py::symmetry_snap`): if the visible flanks entering and
/// leaving covered run `a ..= b` rigidly match (by rotation or mirror) the flanks of a visible
/// stretch elsewhere on the same ring, copy that stretch across the cover and fit cubics.
pub(crate) fn repeat_stretches(c: &CycRing, a: usize, b: usize, u: &Region) -> Vec<Option3> {
    let n = c.len();
    let run_len_seg = if b >= a { b - a + 1 } else { b + n - a + 1 };
    if run_len_seg < 2 || run_len_seg >= n {
        return Vec::new();
    }
    let run_cost: f64 = (0..run_len_seg).map(|o| c.seg((a + o) % n).params()).sum();
    // Only worth proposing when the covered run has enough complexity to beat.
    if run_cost < 8.0 {
        return Vec::new();
    }

    const SAMPLES: usize = 256;
    const WIN: usize = 10;
    const SKIP: usize = 2;
    let Some((pts, hid, rs, rlen)) = sample_ring_uniform(c, a, b, SAMPLES) else {
        return Vec::new();
    };
    let ia = (rs + SAMPLES - 1) % SAMPLES;
    let ib = (rs + rlen) % SAMPLES;

    // Collect target flanks (must be completely visible).
    let mut target = Vec::with_capacity(2 * WIN);
    for j in 0..WIN {
        let idx = (ia + SAMPLES - SKIP - WIN + 1 + j) % SAMPLES;
        if hid[idx] {
            return Vec::new();
        }
        target.push(pts[idx]);
    }
    for j in 0..WIN {
        let idx = (ib + SKIP + j) % SAMPLES;
        if hid[idx] {
            return Vec::new();
        }
        target.push(pts[idx]);
    }

    // Shape extent for scale-aware RMS tolerance.
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for (i, &p) in pts.iter().enumerate() {
        if !hid[i] {
            min_x = min_x.min(p.x);
            min_y = min_y.min(p.y);
            max_x = max_x.max(p.x);
            max_y = max_y.max(p.y);
        }
    }
    let size = (max_x - min_x).max(max_y - min_y).max(1.0);
    let max_rms = (0.015 * size).max(0.8);

    // Turning angles along a loop for fast pre-filtering.
    let bending = |arr: &[Point]| -> Vec<f64> {
        let m = arr.len();
        let mut ang = vec![0.0f64; m];
        for i in 0..m {
            let p0 = arr[(i + m - 1) % m];
            let p1 = arr[(i + 1) % m];
            ang[i] = (p1.y - p0.y).atan2(p1.x - p0.x);
        }
        let mut turn = vec![0.0f64; m];
        for i in 0..m {
            let mut d = ang[(i + 1) % m] - ang[(i + m - 1) % m];
            while d > std::f64::consts::PI {
                d -= std::f64::consts::TAU;
            }
            while d < -std::f64::consts::PI {
                d += std::f64::consts::TAU;
            }
            turn[i] = 0.5 * d;
        }
        turn
    };

    let want_bend = bending(&pts);
    let want_in: Vec<f64> = (0..WIN)
        .map(|j| want_bend[(ia + SAMPLES - SKIP - WIN + 1 + j) % SAMPLES])
        .collect();
    let want_out: Vec<f64> = (0..WIN)
        .map(|j| want_bend[(ib + SKIP + j) % SAMPLES])
        .collect();

    let mut best_fit: Option<(f64, Vec<Point>)> = None;

    for mirror in [false, true] {
        let mut loop_pts = pts.clone();
        let mut loop_hid = hid.clone();
        if mirror {
            loop_pts.reverse();
            loop_hid.reverse();
        }
        let sign = if mirror { -1.0 } else { 1.0 };
        let bnd: Vec<f64> = bending(&loop_pts).into_iter().map(|v| v * sign).collect();

        let mut in_scores: Vec<(f64, usize)> = Vec::new();
        let mut out_scores: Vec<(f64, usize)> = Vec::new();
        for k in 0..SAMPLES {
            let mut ok_in = true;
            let mut s_in = 0.0;
            for j in 0..WIN {
                let idx = (k + SAMPLES - SKIP - WIN + 1 + j) % SAMPLES;
                if loop_hid[idx] {
                    ok_in = false;
                    break;
                }
                let d = bnd[idx] - want_in[j];
                s_in += d * d;
            }
            if ok_in {
                in_scores.push((s_in, k));
            }
            let mut ok_out = true;
            let mut s_out = 0.0;
            for j in 0..WIN {
                let idx = (k + SKIP + j) % SAMPLES;
                if loop_hid[idx] {
                    ok_out = false;
                    break;
                }
                let d = bnd[idx] - want_out[j];
                s_out += d * d;
            }
            if ok_out {
                out_scores.push((s_out, k));
            }
        }
        in_scores.sort_by(|x, y| x.0.total_cmp(&y.0));
        out_scores.sort_by(|x, y| x.0.total_cmp(&y.0));
        in_scores.truncate(8);
        out_scores.truncate(8);

        let here_a = if mirror { SAMPLES - 1 - ia } else { ia };
        for &(_, st) in &in_scores {
            for &(_, en) in &out_scores {
                let len = (en + SAMPLES - st) % SAMPLES;
                if !(2..=SAMPLES / 2).contains(&len) {
                    continue;
                }
                if !mirror {
                    let dist = ((st as isize - here_a as isize + SAMPLES as isize / 2)
                        .rem_euclid(SAMPLES as isize)
                        - SAMPLES as isize / 2)
                        .unsigned_abs();
                    if dist < WIN / 2 {
                        continue;
                    }
                }
                let mut all_vis = true;
                for step in 1..len {
                    if loop_hid[(st + step) % SAMPLES] {
                        all_vis = false;
                        break;
                    }
                }
                if !all_vis {
                    continue;
                }
                let mut src = Vec::with_capacity(2 * WIN);
                for j in 0..WIN {
                    src.push(loop_pts[(st + SAMPLES - SKIP - WIN + 1 + j) % SAMPLES]);
                }
                for j in 0..WIN {
                    src.push(loop_pts[(en + SKIP + j) % SAMPLES]);
                }
                let (cs, ct, m, rms) = kabsch_2d(&src, &target, mirror);
                if rms <= max_rms && best_fit.as_ref().is_none_or(|b| rms < b.0) {
                    let mut copied = Vec::with_capacity(len + 1);
                    let va = c.verts[a];
                    let vb = c.verts[(b + 1) % n];
                    copied.push(va);
                    let mut under_cnt = 0usize;
                    for step in 1..len {
                        let p = loop_pts[(st + step) % SAMPLES];
                        let px = p.x - cs.x;
                        let py = p.y - cs.y;
                        let q = Point::new(
                            m[0] * px + m[1] * py + ct.x,
                            m[2] * px + m[3] * py + ct.y,
                        );
                        if u.contains(q) {
                            under_cnt += 1;
                        }
                        copied.push(q);
                    }
                    copied.push(vb);
                    if len <= 2 || (under_cnt as f64 / (len - 1) as f64) >= 0.65 {
                        best_fit = Some((rms, copied));
                    }
                }
            }
        }
    }

    let Some((_, copied)) = best_fit else {
        return Vec::new();
    };
    let prev = (a + n - 1) % n;
    let next = (b + 1) % n;
    let mut out = Vec::new();
    for tol in [0.5, 1.0, 2.0] {
        if let Some(segs) = fit_cubics_with(&copied, tol, false) {
            let cost: f64 = segs.iter().map(Segment::params).sum();
            if cost <= run_cost {
                if let Some(ring) = splice_segments(c, prev, next, &segs) {
                    out.push((ring, 0.0, "repeat"));
                }
            }
        }
    }
    out
}
