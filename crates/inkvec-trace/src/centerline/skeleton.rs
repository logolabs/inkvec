//! Morphological skeleton thinning (Zhang-Suen), branch tracing, spur pruning,
//! and junction pair collapse into geometric stroke chains.
//!
//! Works on one region's crop ([`RegionGrid`]), with pixel indices `y * w + x` into it.
//! `centerline::analyse_region` runs [`zhang_suen`], then [`prune_spurs`], then
//! [`geometric_chains`], whose chains are then moved onto the distance-field ridge and
//! measured. Positions are the crop pixels' image-space centres.

use inkvec_core::Point;

use super::{median, LevelSet, RegionGrid, CAP_FRACTION};

/// Zhang–Suen thinning to a one-pixel skeleton.
///
/// The classic two-subiteration algorithm. With the eight neighbours `p2..p9` clockwise
/// from north, `B` the number set and `A` the number of off-to-on transitions around the
/// ring, a set pixel is deleted when `2 <= B <= 6`, `A == 1`, and in the first
/// subiteration `p2·p4·p6 = 0` and `p4·p6·p8 = 0` (in the second `p2·p4·p8 = 0` and
/// `p2·p6·p8 = 0`). Deletions of a subiteration are applied together; repeats until
/// nothing changes. Border pixels are never deleted, and a mask under 3x3 is returned as
/// it is.
///
/// Whether a subiteration deletes a pixel depends on nothing but the pixel's own 3x3
/// neighbourhood. So a pixel it looked at and kept is kept by the same subiteration of
/// every later round until one of the eight neighbours goes, and only the pixels next to a
/// deletion are looked at again: each subiteration has a worklist, which starts as the
/// pixels with at least two neighbours off (`B <= 6`) and is refilled by the deletions. The
/// deletions of every subiteration are the ones the full rescan makes, so the skeleton is
/// too. Cost O(area) once plus O(1) per deleted pixel, instead of O(area) per round: a round
/// takes one pixel off each side of a stroke, so a 2048 px drawing with 160 px strokes
/// rescanned its four million pixels a hundred and sixty times.
///
/// Inspired by: L. Vincent (1991), "Efficient computation of various types of skeletons",
/// Proc. SPIE 1445, <https://doi.org/10.1117/12.45227>, which thins from a queue of the
/// pixels that can still change instead of rescanning the picture.
pub(crate) fn zhang_suen(mask: &[bool], w: usize, h: usize) -> Vec<bool> {
    let mut m = mask.to_vec();
    if w < 3 || h < 3 {
        return m;
    }
    // Off, or on the border: never deleted, so never queued.
    let inner = |p: usize| {
        let (x, y) = (p % w, p / w);
        x > 0 && x + 1 < w && y > 0 && y + 1 < h
    };
    let mut todo: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
    // Bit `k`: the pixel waits in `todo[k]`.
    let mut queued = vec![0u8; m.len()];
    for y in 1..h - 1 {
        for p in y * w + 1..y * w + w - 1 {
            if m[p] && ring(&m, w, p).iter().filter(|&&v| v).count() <= 6 {
                queued[p] = 3;
                todo[0].push(p);
            }
        }
    }
    todo[1] = todo[0].clone();
    let mut doomed: Vec<usize> = Vec::new();
    let mut looking: Vec<usize> = Vec::new();
    while !(todo[0].is_empty() && todo[1].is_empty()) {
        for pass in 0..2 {
            std::mem::swap(&mut looking, &mut todo[pass]);
            doomed.clear();
            for p in looking.drain(..) {
                queued[p] &= !(1 << pass);
                if m[p] && deletable(ring(&m, w, p), pass) {
                    doomed.push(p);
                }
            }
            for &p in &doomed {
                m[p] = false;
            }
            for &p in &doomed {
                for q in [
                    p - w - 1,
                    p - w,
                    p - w + 1,
                    p - 1,
                    p + 1,
                    p + w - 1,
                    p + w,
                    p + w + 1,
                ] {
                    if !m[q] || queued[q] == 3 || !inner(q) {
                        continue;
                    }
                    for (k, list) in todo.iter_mut().enumerate() {
                        if queued[q] & (1 << k) == 0 {
                            list.push(q);
                        }
                    }
                    queued[q] = 3;
                }
            }
        }
    }
    m
}

/// The eight neighbours `p2..p9` of pixel `p` (not on the border), clockwise from north.
#[inline]
fn ring(m: &[bool], w: usize, p: usize) -> [bool; 8] {
    [
        m[p - w],
        m[p - w + 1],
        m[p + 1],
        m[p + w + 1],
        m[p + w],
        m[p + w - 1],
        m[p - 1],
        m[p - w - 1],
    ]
}

/// Whether subiteration `pass` (0 or 1) of [`zhang_suen`] deletes a set pixel with
/// neighbours `n`.
#[inline]
fn deletable(n: [bool; 8], pass: usize) -> bool {
    let b = n.iter().filter(|&&v| v).count();
    if !(2..=6).contains(&b) {
        return false;
    }
    let mut a = 0;
    for k in 0..8 {
        if !n[k] && n[(k + 1) % 8] {
            a += 1;
        }
    }
    if a != 1 {
        return false;
    }
    let (p2, p4, p6, p8) = (n[0], n[2], n[4], n[6]);
    if pass == 0 {
        !(p2 && p4 && p6) && !(p4 && p6 && p8)
    } else {
        !(p2 && p4 && p8) && !(p2 && p6 && p8)
    }
}

/// The skeleton as a graph over its own pixels.
pub(crate) struct SkelGraph {
    /// Skeleton pixel indices into the region grid, raster order.
    pub(crate) pix: Vec<usize>,
    /// Adjacency in `pix` indices, with shadowed diagonals removed.
    pub(crate) adj: Vec<Vec<usize>>,
}

impl SkelGraph {
    /// Build the graph, dropping any diagonal link that an orthogonal pair already
    /// carries. Without that reduction a simple corner reads as degree 3 and every
    /// corner in the drawing becomes a spurious junction.
    pub(crate) fn build(skel: &[bool], w: usize, h: usize) -> SkelGraph {
        let mut id = vec![usize::MAX; skel.len()];
        let mut pix: Vec<usize> = Vec::new();
        for (p, &s) in skel.iter().enumerate() {
            if s {
                id[p] = pix.len();
                pix.push(p);
            }
        }
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); pix.len()];
        for (k, &p) in pix.iter().enumerate() {
            let (x, y) = ((p % w) as isize, (p / w) as isize);
            let get = |xx: isize, yy: isize| -> bool {
                xx >= 0
                    && yy >= 0
                    && xx < w as isize
                    && yy < h as isize
                    && skel[yy as usize * w + xx as usize]
            };
            for (dx, dy) in [
                (0isize, -1isize),
                (1, 0),
                (0, 1),
                (-1, 0),
                (1, -1),
                (1, 1),
                (-1, 1),
                (-1, -1),
            ] {
                let (nx, ny) = (x + dx, y + dy);
                if !get(nx, ny) {
                    continue;
                }
                if dx != 0 && dy != 0 && (get(x + dx, y) || get(x, y + dy)) {
                    continue; // shadowed diagonal
                }
                adj[k].push(id[ny as usize * w + nx as usize]);
            }
        }
        SkelGraph { pix, adj }
    }

    /// Number of neighbours of skeleton pixel `k` in the reduced graph.
    #[inline]
    pub(crate) fn degree(&self, k: usize) -> usize {
        self.adj[k].len()
    }
}

/// One traced branch of the skeleton graph.
pub(crate) struct Branch {
    /// `pix` indices along the branch, node to node inclusive.
    pub(crate) chain: Vec<usize>,
    /// First node (a `pix` index).
    pub(crate) a: usize,
    /// Last node; equal to `a` for a closed cycle.
    pub(crate) b: usize,
    /// A pure cycle with no node on it.
    pub(crate) closed: bool,
}

/// Split the skeleton graph into branches: node to node along degree-2 pixels.
///
/// Every pixel whose degree is not 2 is a node. From each node, each unused incident
/// step starts a branch that is followed until it reaches another node. Whatever is
/// left afterwards consists of pure cycles, each returned once as a closed branch
/// starting at its lowest-index pixel.
pub(crate) fn trace_branches(g: &SkelGraph) -> Vec<Branch> {
    let mut out: Vec<Branch> = Vec::new();
    let n = g.pix.len();
    let mut step_used: Vec<Vec<bool>> = g.adj.iter().map(|a| vec![false; a.len()]).collect();
    let mut on_branch = vec![false; n];

    let mark = |step_used: &mut Vec<Vec<bool>>, g: &SkelGraph, from: usize, to: usize| {
        if let Some(s) = g.adj[from].iter().position(|&v| v == to) {
            step_used[from][s] = true;
        }
        if let Some(s) = g.adj[to].iter().position(|&v| v == from) {
            step_used[to][s] = true;
        }
    };

    for start in 0..n {
        if g.degree(start) == 2 {
            continue;
        }
        on_branch[start] = true;
        for s in 0..g.adj[start].len() {
            if step_used[start][s] {
                continue;
            }
            let mut prev = start;
            let mut cur = g.adj[start][s];
            mark(&mut step_used, g, prev, cur);
            let mut chain = vec![start, cur];
            on_branch[cur] = true;
            while g.degree(cur) == 2 {
                let next = g.adj[cur].iter().copied().find(|&v| v != prev);
                let Some(next) = next else { break };
                mark(&mut step_used, g, cur, next);
                chain.push(next);
                on_branch[next] = true;
                prev = cur;
                cur = next;
            }
            out.push(Branch {
                a: start,
                b: cur,
                chain,
                closed: false,
            });
        }
    }

    // Whatever is left is a pure cycle: every pixel degree 2, no node anywhere on it.
    for start in 0..n {
        if on_branch[start] || g.degree(start) != 2 {
            continue;
        }
        let mut chain = vec![start];
        on_branch[start] = true;
        let mut prev = start;
        let mut cur = g.adj[start][0];
        while cur != start {
            on_branch[cur] = true;
            chain.push(cur);
            let Some(next) = g.adj[cur].iter().copied().find(|&v| v != prev) else {
                break;
            };
            prev = cur;
            cur = next;
        }
        out.push(Branch {
            a: start,
            b: start,
            chain,
            closed: true,
        });
    }
    out
}

/// Iteratively remove dead-end branches shorter than `spur_factor` local stroke widths,
/// or that end without a cap.
///
/// A spur is a branch with exactly one free end (degree 1) whose other end is a junction
/// (degree 3 or more); a branch free at both ends is a whole stroke and stays. With `d`
/// the distance to the boundary along the branch, the local width is `2·max(d)` and the
/// branch ends in a cap when `d_tip >= CAP_FRACTION · median(d)`. Repeats, up to 16
/// rounds, until a round removes nothing, since each removal changes the degrees around it.
pub(crate) fn prune_spurs(
    mut skel: Vec<bool>,
    g: &RegionGrid,
    ls: &LevelSet,
    w: usize,
    h: usize,
    spur_factor: f64,
) -> Vec<bool> {
    for _ in 0..16 {
        let graph = SkelGraph::build(&skel, w, h);
        if graph.pix.is_empty() {
            break;
        }
        let branches = trace_branches(&graph);
        let mut cut = false;
        for br in &branches {
            if br.closed {
                continue;
            }
            let (da, db) = (graph.degree(br.a), graph.degree(br.b));
            // A branch whose both ends are free is a whole stroke, not a spur.
            let (tip, root) = match (da == 1, db == 1) {
                (true, false) => (br.a, br.b),
                (false, true) => (br.b, br.a),
                _ => continue,
            };
            if graph.degree(root) < 3 {
                continue;
            }
            let len = chain_length(&graph, g, &br.chain, w);
            let d_tip = ls.nearest(pixel_point(g, graph.pix[tip], w)).0;
            let mut ds: Vec<f64> = br
                .chain
                .iter()
                .map(|&k| ls.nearest(pixel_point(g, graph.pix[k], w)).0)
                .collect();
            let d_med = median(&mut ds);
            let local_width = 2.0 * ds.iter().cloned().fold(0.0f64, f64::max);
            let short = len < spur_factor * local_width;
            let no_cap = d_med > 0.0 && d_tip < CAP_FRACTION * d_med;
            if short || no_cap {
                for &k in &br.chain {
                    if k != root {
                        skel[graph.pix[k]] = false;
                    }
                }
                cut = true;
            }
        }
        if !cut {
            break;
        }
    }
    skel
}

/// Image position of crop pixel index `p` (row width `w`).
#[inline]
pub(crate) fn pixel_point(g: &RegionGrid, p: usize, w: usize) -> Point {
    g.point_of(p % w, p / w)
}

/// Length of a chain of skeleton pixels, as the sum of centre-to-centre steps (1 or √2).
pub(crate) fn chain_length(graph: &SkelGraph, g: &RegionGrid, chain: &[usize], w: usize) -> f64 {
    chain
        .windows(2)
        .map(|s| pixel_point(g, graph.pix[s[0]], w).dist(pixel_point(g, graph.pix[s[1]], w)))
        .sum()
}

/// A branch as geometry, before sub-pixel refinement.
pub(crate) struct RawChain {
    /// Pixel centres along the branch, image coordinates; a closed chain does not repeat
    /// its first point.
    pub(crate) pts: Vec<Point>,
    pub(crate) closed: bool,
}

/// Turn the pruned skeleton into geometric chains, collapsing junction pairs that sit
/// closer together than the width can resolve.
///
/// A branch between two junctions no longer than twice the smaller boundary distance at
/// its ends is an artefact of thinning a thick crossing into two nearby junctions: it is
/// dropped, and both junctions move to its midpoint, so the branches that met there now
/// meet at one point.
pub(crate) fn geometric_chains(
    skel: &[bool],
    g: &RegionGrid,
    ls: &LevelSet,
    w: usize,
    h: usize,
) -> Vec<RawChain> {
    let graph = SkelGraph::build(skel, w, h);
    if graph.pix.is_empty() {
        return Vec::new();
    }
    let branches = trace_branches(&graph);

    // Which junction nodes get merged, and where to.
    let mut merged_to: Vec<Option<Point>> = vec![None; graph.pix.len()];
    let mut collapsed: Vec<bool> = vec![false; branches.len()];
    for (bi, br) in branches.iter().enumerate() {
        if br.closed || graph.degree(br.a) < 3 || graph.degree(br.b) < 3 || br.a == br.b {
            continue;
        }
        let pa = pixel_point(g, graph.pix[br.a], w);
        let pb = pixel_point(g, graph.pix[br.b], w);
        let len = chain_length(&graph, g, &br.chain, w);
        let local = 2.0 * ls.nearest(pa).0.min(ls.nearest(pb).0);
        if len <= local {
            let m = Point::new(0.5 * (pa.x + pb.x), 0.5 * (pa.y + pb.y));
            merged_to[br.a] = Some(m);
            merged_to[br.b] = Some(m);
            collapsed[bi] = true;
        }
    }

    let mut out = Vec::new();
    for (bi, br) in branches.iter().enumerate() {
        if collapsed[bi] || br.chain.len() < 2 {
            continue;
        }
        let mut pts: Vec<Point> = br
            .chain
            .iter()
            .map(|&k| pixel_point(g, graph.pix[k], w))
            .collect();
        if let Some(m) = merged_to[br.a] {
            pts[0] = m;
        }
        if let Some(m) = merged_to[br.b] {
            let last = pts.len() - 1;
            pts[last] = m;
        }
        if br.closed {
            // A cycle repeats its start pixel implicitly; Polyline does not.
            if pts.len() > 2 && pts[0].dist(pts[pts.len() - 1]) < 1e-9 {
                pts.pop();
            }
        }
        out.push(RawChain {
            pts,
            closed: br.closed,
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The thinning as it was: every subiteration rescans the whole picture.
    fn rescanned(mask: &[bool], w: usize, h: usize) -> Vec<bool> {
        let mut m = mask.to_vec();
        if w < 3 || h < 3 {
            return m;
        }
        let mut doomed: Vec<usize> = Vec::new();
        loop {
            let mut changed = false;
            for pass in 0..2 {
                doomed.clear();
                for y in 1..h - 1 {
                    for x in 1..w - 1 {
                        let p = y * w + x;
                        if !m[p] {
                            continue;
                        }
                        // p2..p9 clockwise from north.
                        let n = [
                            m[p - w],
                            m[p - w + 1],
                            m[p + 1],
                            m[p + w + 1],
                            m[p + w],
                            m[p + w - 1],
                            m[p - 1],
                            m[p - w - 1],
                        ];
                        let b = n.iter().filter(|&&v| v).count();
                        if !(2..=6).contains(&b) {
                            continue;
                        }
                        let mut a = 0;
                        for k in 0..8 {
                            if !n[k] && n[(k + 1) % 8] {
                                a += 1;
                            }
                        }
                        if a != 1 {
                            continue;
                        }
                        let (p2, p4, p6, p8) = (n[0], n[2], n[4], n[6]);
                        let ok = if pass == 0 {
                            !(p2 && p4 && p6) && !(p4 && p6 && p8)
                        } else {
                            !(p2 && p4 && p8) && !(p2 && p6 && p8)
                        };
                        if ok {
                            doomed.push(p);
                        }
                    }
                }
                for &p in &doomed {
                    m[p] = false;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        m
    }

    #[test]
    fn the_worklist_thins_to_the_rescanned_skeleton() {
        let mut state = 7u64;
        let mut rnd = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as usize
        };
        let mut thinned = 0usize;
        for case in 0..400 {
            let (w, h) = (1 + rnd() % 60, 1 + rnd() % 60);
            let mut mask = vec![false; w * h];
            if case % 4 == 0 {
                // Noise at every density.
                let density = rnd() % 100;
                mask.iter_mut().for_each(|m| *m = rnd() % 100 < density);
            } else {
                // Overlapping boxes and discs, some reaching the border, some cut out.
                for _ in 0..1 + rnd() % 8 {
                    let (cx, cy) = ((rnd() % w) as i64, (rnd() % h) as i64);
                    let (rx, ry) = ((rnd() % 20) as i64, (rnd() % 20) as i64);
                    let (disc, on) = (rnd() % 2 == 0, rnd() % 4 != 0);
                    for y in 0..h as i64 {
                        for x in 0..w as i64 {
                            let (dx, dy) = (x - cx, y - cy);
                            let inside = if disc {
                                dx * dx + dy * dy <= rx * rx
                            } else {
                                dx.abs() <= rx && dy.abs() <= ry
                            };
                            if inside {
                                mask[y as usize * w + x as usize] = on;
                            }
                        }
                    }
                }
            }
            let want = rescanned(&mask, w, h);
            assert_eq!(zhang_suen(&mask, w, h), want, "case {case}: {w}x{h}");
            thinned += usize::from(want != mask);
        }
        assert!(thinned > 200, "only {thinned} masks had anything to thin");
    }

    #[test]
    fn test_zhang_suen_horizontal_bar() {
        let w = 10;
        let h = 7;
        let mut mask = vec![false; w * h];
        // 3-pixel tall bar from y=2..=4, x=1..=8
        for y in 2..=4 {
            for x in 1..=8 {
                mask[y * w + x] = true;
            }
        }
        let thinned = zhang_suen(&mask, w, h);
        let spine_count = (1..=8).filter(|&x| thinned[3 * w + x]).count();
        assert!(
            (4..=8).contains(&spine_count),
            "thinned spine count was {}",
            spine_count
        );
        // Outer rows y=2 and y=4 should have been completely eroded
        let edge_count = (1..=8)
            .filter(|&x| thinned[2 * w + x] || thinned[4 * w + x])
            .count();
        assert_eq!(edge_count, 0, "outer rows were not eroded");
    }

    #[test]
    fn test_skel_graph_and_branches() {
        let w = 5;
        let h = 5;
        let mut skel = vec![false; w * h];
        // A 3-pixel horizontal line at y=2: (1, 2), (2, 2), (3, 2)
        skel[2 * w + 1] = true;
        skel[2 * w + 2] = true;
        skel[2 * w + 3] = true;
        let graph = SkelGraph::build(&skel, w, h);
        assert_eq!(graph.pix.len(), 3);
        let branches = trace_branches(&graph);
        assert_eq!(branches.len(), 1);
        assert_eq!(branches[0].chain.len(), 3);
        assert!(!branches[0].closed);
    }
}
