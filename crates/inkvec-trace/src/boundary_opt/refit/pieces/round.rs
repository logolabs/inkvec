//! One round of changes: each moved and judged on its own stretch, then all of them together.

use super::super::super::lbfgs::Active;
use super::*;
use params::Entry;

/// How far (px) around the chords that move their pixels are solved and judged.
const REACH: f64 = 2.0;
/// Most Levenberg–Marquardt steps for one stretch; four gave what twelve did.
const STEPS: usize = 4;
/// Two crossings closer than this, px, are the same one.
const SAME: f64 = 1.5;

/// A drawing as it will be written, against the image.
pub(super) struct View {
    /// Per pixel, its squared error in grey levels, summed over the channels; negative outside
    /// the band, where the drawing is one flat face and the error does not depend on it.
    pub error: Vec<f32>,
    /// Whether a boundary cuts the pixel.
    pub cut: Vec<bool>,
    /// Where boundaries cross.
    crossings: Vec<Point>,
}

impl View {
    pub(super) fn new(desk: &Desk, drawing: &Drawing) -> Option<View> {
        let (map, target) = (desk.map, desk.target);
        let written: Drawing = drawing
            .0
            .iter()
            .zip(&drawing.1)
            .map(|(f, p)| rounded(f, p.as_ref(), target.decimals))
            .unzip();
        let params = Params::new(map, &written.0, &written.1);
        let chains = chain_map(map, &params, &written.0, &written.1);
        let vars = build_vars(&chains);
        let mut prob = Problem::new(&chains, &vars, target.rgb, target.fills, target.alpha);
        if !band::setup_pixels(&mut prob) {
            return None;
        }
        let at = &vars.start;
        prob.bucket_band(at);
        let cells = map.width * map.height;
        let mut out = View {
            error: vec![-1.0; cells],
            cut: vec![false; cells],
            crossings: Vec::new(),
        };
        prob.visit_band(prob.band.as_ref()?, |cell, cut, e| {
            out.error[cell] = (e * 255.0 * 255.0) as f32;
            out.cut[cell] = cut;
        });
        let segments = folds::segments(&chains, &vars);
        let count = folds::FoldCounter::new(&chains, &vars, at, at);
        out.crossings.extend(count.crossings(at).iter().map(|c| {
            let (a, b) = segments[c.0 as usize];
            let (a, b) = (at[a as usize], at[b as usize]);
            Point::new(0.5 * (a.x + b.x), 0.5 * (a.y + b.y))
        }));
        Some(out)
    }

    /// The band's squared error, in units of the full range.
    pub(super) fn total(&self) -> f64 {
        let sum: f64 = self.error.iter().map(|&e| f64::from(e.max(0.0))).sum();
        sum / (255.0 * 255.0)
    }

    /// How many places boundaries cross in.
    #[cfg(test)]
    pub(super) fn crossings(&self) -> usize {
        self.crossings.len()
    }

    /// Half of what the squared error of pixel `c` fell by, from this drawing to one where it
    /// is `after`: nothing where neither boundary is near, and `-∞` where one cuts a pixel the
    /// other's band does not hold, so that nothing is known. That refuses the odd change that
    /// is right and goes far, one trial in a hundred.
    fn fall(&self, c: usize, after: f32, cut: bool) -> f64 {
        let before = self.error[c];
        if before >= 0.0 && after >= 0.0 {
            0.5 * f64::from(before - after)
        } else if (before >= 0.0 && self.cut[c]) || (after >= 0.0 && cut) {
            f64::NEG_INFINITY
        } else {
            0.0
        }
    }
}

/// What a round that gained did.
pub(super) struct Round {
    pub drawing: Drawing,
    pub view: View,
    pub made: usize,
    pub numbers: f64,
    /// The boundaries that changed.
    pub moved: Vec<bool>,
}

/// The drawing with every edit made, and where each edit's new pieces are.
fn splice(drawing: &Drawing, edits: &[Edit]) -> (Drawing, Vec<Range<usize>>) {
    let mut out = drawing.clone();
    let mut at = vec![0..0; edits.len()];
    let mut order: Vec<usize> = (0..edits.len()).collect();
    order.sort_by_key(|&i| (edits[i].edge, edits[i].was.start));
    let (mut edge, mut shift) = (usize::MAX, 0isize);
    for i in order {
        let e = &edits[i];
        if e.edge != edge {
            (edge, shift) = (e.edge, 0);
        }
        let from = e.was.start.saturating_add_signed(shift);
        let segments = &mut out.0[e.edge].segments;
        segments.splice(from..from + e.was.len(), e.new.iter().cloned());
        at[i] = from..from + e.new.len();
        shift += e.new.len() as isize - e.was.len() as isize;
    }
    (out, at)
}

/// The band's runs, and which chords can lie in each.
struct Near {
    /// Per row, where its runs start.
    row: Vec<u32>,
    runs: Vec<(u32, u32)>,
    /// Per run, where its chords start.
    first: Vec<u32>,
    chords: Vec<(u32, u32)>,
}

impl Near {
    fn new(prob: &Problem, vars: &Vars) -> Option<Near> {
        let band = prob.band.as_ref()?;
        let mut row = vec![0u32; prob.h + 1];
        for r in &band.runs {
            row[r.y as usize + 1] += 1;
        }
        for y in 0..prob.h {
            row[y + 1] += row[y];
        }
        let mut out = Near {
            row,
            runs: band.runs.iter().map(|r| (r.x0, r.x1)).collect(),
            first: vec![0; band.runs.len() + 1],
            chords: Vec::new(),
        };
        let mut pairs: Vec<(u32, (u32, u32))> = Vec::new();
        for (k, e) in prob.map.edges.iter().enumerate() {
            for i in 0..chords(vars, k, e.closed) {
                let (a, b) = ends(vars, k, i);
                out.along(a, b, 1.0, |r| pairs.push((r, (k as u32, i as u32))));
            }
        }
        // Stable, so each run's chords keep their order along the boundaries.
        pairs.sort_by_key(|p| p.0);
        for p in &pairs {
            out.first[p.0 as usize + 1] += 1;
        }
        for r in 0..out.runs.len() {
            out.first[r + 1] += out.first[r];
        }
        out.chords = pairs.into_iter().map(|p| p.1).collect();
        Some(out)
    }

    /// The runs within `reach` of the box around a chord.
    fn along(&self, a: Point, b: Point, reach: f64, mut f: impl FnMut(u32)) {
        let cell = |v: f64| (v + 0.5).floor().max(0.0);
        let (x0, x1) = (cell(a.x.min(b.x) - reach), cell(a.x.max(b.x) + reach));
        let (y0, y1) = (cell(a.y.min(b.y) - reach), cell(a.y.max(b.y) + reach));
        let rows = self.row.len() - 1;
        for y in y0 as usize..(y1 as usize + 1).min(rows) {
            for r in self.row[y]..self.row[y + 1] {
                let (p, q) = self.runs[r as usize];
                if f64::from(p) <= x1 && f64::from(q) >= x0 {
                    f(r);
                }
            }
        }
    }

    /// The chords that can lie in `runs`.
    fn within(&self, runs: &[u32]) -> Vec<(u32, u32)> {
        let of = |&r: &u32| self.first[r as usize] as usize..self.first[r as usize + 1] as usize;
        let mut out: Vec<_> = runs
            .iter()
            .flat_map(|r| &self.chords[of(r)])
            .copied()
            .collect();
        out.sort_unstable();
        out.dedup();
        out
    }
}

/// How many chords edge `k`'s chain has.
fn chords(vars: &Vars, k: usize, closed: bool) -> usize {
    match vars.var[k].len() {
        0 | 1 => 0,
        n if closed => n,
        n => n - 1,
    }
}

/// Chord `i` of edge `k` at the start.
fn ends(vars: &Vars, k: usize, i: usize) -> (Point, Point) {
    let ids = &vars.var[k];
    let next = if i + 1 == ids.len() { 0 } else { i + 1 };
    (vars.start[ids[i] as usize], vars.start[ids[next] as usize])
}

/// The drawing with a round's edits made, and the solves of their stretches.
struct Bench<'a, 'b> {
    desk: &'a Desk<'a>,
    params: &'a Params<'a>,
    prob: &'a mut Problem<'b>,
    near: Near,
    priced: Priced,
    /// Per unknown, the edges that hang on it.
    users: Vec<Vec<u32>>,
    /// Per edge, which unknowns its vertices hang on, once asked for.
    hangs: Vec<Option<(Vec<Entry>, Vec<u32>)>>,
    /// Per unknown, whether the stretch at hand moves it.
    free: Vec<bool>,
    /// Per pixel, the last stretch it was judged with.
    judged: Vec<u32>,
    work: Work,
    x: Vec<f64>,
}

impl<'a, 'b> Bench<'a, 'b> {
    fn new(desk: &'a Desk, params: &'a Params, prob: &'a mut Problem<'b>) -> Option<Self> {
        let edges = desk.map.edges.len();
        let mut users = vec![Vec::new(); params.start.len()];
        for (k, of) in params.of_edge.iter().enumerate() {
            of.iter().for_each(|&i| users[i as usize].push(k as u32));
        }
        Some(Bench {
            desk,
            params,
            near: Near::new(prob, prob.vars)?,
            priced: Priced::new(params, edges),
            users,
            hangs: vec![None; edges],
            free: vec![false; params.start.len()],
            judged: vec![0; desk.map.width * desk.map.height],
            work: Work::new(prob.vars, params.start.len()),
            x: params.start.clone(),
            prob,
        })
    }

    /// The part of the drawing that moves with pieces `at` of edge `k`: their unknowns and
    /// their neighbours' handles, the edges those are in, the pixels they can reach, and every
    /// chord in those pixels.
    fn stretch(&mut self, k: usize, at: &Range<usize>) -> Part {
        let unknowns = self.params.stretch(k, at.start, at.end);
        for &i in &unknowns {
            self.free[i as usize] = true;
        }
        let users = |&i: &u32| self.users[i as usize].iter().copied();
        let mut edges: Vec<u32> = unknowns.iter().flat_map(users).collect();
        edges.sort_unstable();
        edges.dedup();
        let mut runs = Vec::new();
        for &e in &edges {
            self.reach(e as usize, &mut runs);
        }
        runs.sort_unstable();
        runs.dedup();
        let (params, free) = (self.params, &self.free);
        let of = |e: &u32| *e as usize;
        let mut row = Vec::new();
        let joins = edges
            .iter()
            .flat_map(|e| self.priced.joins[of(e)].iter().copied());
        let joins = joins.filter(|&j| params.join_unknowns(j).iter().any(|i| free[*i as usize]));
        let joins = joins.collect();
        let legs = edges
            .iter()
            .flat_map(|e| self.priced.legs[of(e)].iter().copied());
        let legs = legs.filter(|&l| {
            params.leg_row(l, &self.x, &mut row);
            row.iter().any(|e| free[e.0 as usize])
        });
        let legs = legs.collect();
        for &i in &unknowns {
            self.free[i as usize] = false;
        }
        Part {
            joins,
            legs,
            active: Active {
                chords: Some(self.near.within(&runs)),
                edges,
                runs,
                vars: Vec::new(),
            },
            unknowns,
        }
    }

    /// The runs the free unknowns can move edge `e` in.
    fn reach(&mut self, e: usize, runs: &mut Vec<u32>) {
        let (rows, ends_at) = self.hangs[e].get_or_insert_with(|| {
            let (mut chain, mut rows, mut ends) = (Vec::new(), Vec::new(), Vec::new());
            let start = &self.params.start;
            self.params
                .linear(e, start, &mut chain, &mut rows, &mut ends);
            (rows, ends)
        });
        let mut from = 0;
        let moves: Vec<bool> = ends_at
            .iter()
            .map(|&to| {
                let of = &rows[from..to as usize];
                from = to as usize;
                of.iter().any(|r| self.free[r.0 as usize])
            })
            .collect();
        for i in 0..chords(self.prob.vars, e, self.desk.map.edges[e].closed) {
            let next = if i + 1 == moves.len() { 0 } else { i + 1 };
            if moves[i] || moves[next] {
                let (a, b) = ends(self.prob.vars, e, i);
                self.near.along(a, b, REACH, |r| runs.push(r));
            }
        }
    }

    /// Put a part's edges at `x`, rounded as they will be written or not.
    fn place(&mut self, part: &Part, written: bool) {
        for k in part.edges() {
            let (mut path, mut prim) = self.params.edge(k, &self.x);
            if written {
                (path, prim) = rounded(&path, prim.as_ref(), self.desk.target.decimals);
            }
            self.work.chain.clear();
            self.params
                .chain(k, &path, prim.as_ref(), &mut self.work.chain);
            solve::place(self.prob.vars, k, &mut self.work);
        }
    }

    /// Move edit number `i` of a round to the pixels. What moved, if that pays; everything as
    /// it was, if not.
    fn settle(
        &mut self,
        i: usize,
        part: Part,
        (e, at): (&Edit, &Range<usize>),
        was: (&Drawing, &View),
    ) -> Option<Part> {
        let before: Vec<f64> = part.unknowns.iter().map(|&i| self.x[i as usize]).collect();
        self.prob.active = Some(part.active.clone());
        solve::solve(
            self.prob,
            self.params,
            &part,
            &mut self.x,
            STEPS,
            &mut self.work,
        );
        self.place(&part, true);
        self.prob.bucket_band(&self.work.pos);
        let (old, new) = (&was.0 .0[e.edge], self.params.edge(e.edge, &self.x).0);
        // The pixels of the pieces and their neighbours, before and after.
        let stamp = i as u32 + 1;
        let judged = &mut self.judged;
        self.desk.around(old, &e.was, |c| judged[c] = stamp);
        self.desk.around(&new, at, |c| judged[c] = stamp);
        let mut gain = 0.0;
        self.prob.visit_band(self.prob.band.as_ref()?, |c, cut, v| {
            if self.judged[c] == stamp {
                gain += was.1.fall(c, (v * 255.0 * 255.0) as f32, cut);
            }
        });
        let bends = (bending(old, &e.was), bending(&new, at));
        if self.desk.pays(e.edge, gain, e.numbers, bends) {
            return Some(part);
        }
        for (&i, x) in part.unknowns.iter().zip(before) {
            self.x[i as usize] = x;
        }
        self.place(&part, false);
        None
    }
}

/// Pieces `was` of `p` put between `a` and `b`, the end handles moved with the ends. An edit
/// that is taken back leaves its ends where the edits around it, or across a junction, put
/// them: the edges that meet there have to go on meeting.
fn between(p: &FittedPath, was: &Range<usize>, a: Point, b: Point) -> Vec<Segment> {
    let by = (a - vertex(p, was.start), b - vertex(p, was.end));
    let moved = |c: Point, v: Vec2| Point::new(c.x + v.x, c.y + v.y);
    let mut out = p.segments[was.clone()].to_vec();
    if let Some(Segment::Cubic(c, ..)) = out.first_mut() {
        *c = moved(*c, by.0);
    }
    match out.last_mut() {
        Some(Segment::Cubic(_, c, end)) => (*c, *end) = (moved(*c, by.1), b),
        Some(Segment::Line(end) | Segment::Arc { end, .. }) => *end = b,
        None => {}
    }
    out
}

impl Desk<'_> {
    /// The pixels within one of a stretch and the pieces either side of it.
    fn around(&self, p: &FittedPath, pieces: &Range<usize>, mut f: impl FnMut(usize)) {
        let (w, h) = (self.map.width, self.map.height);
        along(p, widened(p, pieces), |q| {
            let Some((x, y)) = self.cell(q) else { return };
            for y in y.saturating_sub(1)..(y + 2).min(h) {
                (x.saturating_sub(1)..(x + 2).min(w)).for_each(|x| f(y * w + x));
            }
        });
    }

    /// Make the edits that pay. `None` when none does.
    pub(super) fn round(&self, cur: &Drawing, was: &View, edits: &[Edit]) -> Option<Round> {
        if edits.is_empty() {
            return None;
        }
        let (map, target) = (self.map, self.target);
        let (trial, at) = splice(cur, edits);
        let params = Params::new(map, &trial.0, &trial.1);
        let chains = chain_map(map, &params, &trial.0, &trial.1);
        let vars = build_vars(&chains);
        let mut prob = Problem::new(&chains, &vars, target.rgb, target.fills, target.alpha);
        if !band::setup_pixels(&mut prob) {
            return None;
        }
        let mut bench = Bench::new(self, &params, &mut prob)?;
        let stretches: Vec<Part> = edits
            .iter()
            .zip(&at)
            .map(|(e, at)| bench.stretch(e.edge, at))
            .collect();
        let runs = stretches.iter().flat_map(|p| p.active.runs.iter().copied());
        band::fill_prefix(bench.prob, runs);
        let mut parts: Vec<Option<Part>> = stretches
            .into_iter()
            .enumerate()
            .map(|(i, part)| bench.settle(i, part, (&edits[i], &at[i]), (cur, was)))
            .collect();
        let mut x = bench.x;
        // What each gained on its own it has to gain among the others; every time round one is
        // taken back, so this ends.
        while parts.iter().any(Option::is_some) {
            let (drawing, now_at, moved) = self.drawing(cur, edits, &at, (&params, &x), &parts);
            let view = View::new(self, &drawing)?;
            let back = self.objections(edits, (cur, was), (&drawing, &view), &now_at)?;
            if back.is_empty() {
                let numbers = |i: usize| parts[i].as_ref().map_or(0.0, |_| edits[i].numbers);
                let worth = |i: usize| numbers(i) * self.price(edits[i].edge);
                let gain: f64 = (0..was.error.len())
                    .map(|c| was.fall(c, view.error[c], view.cut[c]))
                    .sum();
                let all = 0..edits.len();
                return (gain > all.clone().map(worth).sum()).then(|| Round {
                    drawing,
                    view,
                    made: parts.iter().flatten().count(),
                    numbers: all.map(numbers).sum(),
                    moved,
                });
            }
            for i in back {
                for &u in parts[i].take().iter().flat_map(|p| &p.unknowns) {
                    x[u as usize] = params.start[u as usize];
                }
            }
        }
        None
    }

    /// The drawing at `x` with the edits that have a part made and the others not, where those
    /// edits' pieces are in it, and the boundaries that changed.
    fn drawing(
        &self,
        cur: &Drawing,
        edits: &[Edit],
        at: &[Range<usize>],
        (params, x): (&Params, &[f64]),
        parts: &[Option<Part>],
    ) -> (Drawing, Vec<Option<Range<usize>>>, Vec<bool>) {
        let mut moved = vec![false; cur.0.len()];
        for k in parts.iter().flatten().flat_map(Part::edges) {
            moved[k] = true;
        }
        let mut out = cur.clone();
        for k in (0..moved.len()).filter(|&k| moved[k]) {
            (out.0[k], out.1[k]) = params.edge(k, x);
        }
        let mut order: Vec<usize> = (0..edits.len()).filter(|&i| moved[edits[i].edge]).collect();
        order.sort_by_key(|&i| (edits[i].edge, edits[i].was.start));
        let mut now_at = vec![None; edits.len()];
        let (mut edge, mut shift) = (usize::MAX, 0isize);
        for i in order {
            let e = &edits[i];
            if e.edge != edge {
                (edge, shift) = (e.edge, 0);
            }
            let from = at[i].start.saturating_add_signed(shift);
            if parts[i].is_some() {
                now_at[i] = Some(from..from + at[i].len());
            } else {
                let (path, to) = (&mut out.0[edge], from + at[i].len());
                let old = between(&cur.0[edge], &e.was, vertex(path, from), vertex(path, to));
                path.segments.splice(from..to, old);
                shift += e.was.len() as isize - at[i].len() as isize;
            }
        }
        self.follow(&mut out.0, &mut moved, (params, x));
        (self.mirror)(&mut out.0, &mut out.1);
        (out, now_at, moved)
    }

    /// Put the ends of the boundaries that stayed as they were where those that moved now meet
    /// them. A line a hair off upright is upright to the unknowns, which shifts a junction at its
    /// end without any change to pay for it. Left apart, the two could not share an unknown again,
    /// and every later solve held the junction where it was.
    fn follow(&self, paths: &mut [FittedPath], moved: &mut [bool], (params, x): (&Params, &[f64])) {
        let edges = &self.map.edges;
        let mut met: HashSet<u32> = HashSet::new();
        for (e, _) in edges.iter().zip(&*moved).filter(|(e, m)| **m && !e.closed) {
            met.extend([e.start_node, e.end_node]);
        }
        for (k, e) in edges.iter().enumerate() {
            if moved[k] || e.closed || paths[k].segments.is_empty() {
                continue;
            }
            let (was, all) = (&paths[k], 0..paths[k].segments.len());
            let now = params.edge(k, x).0;
            let end =
                |node: u32, was: Point, now: Point| if met.contains(&node) { now } else { was };
            let a = end(e.start_node, was.start, now.start);
            let b = end(e.end_node, was.end(), now.end());
            if a != was.start || b != was.end() {
                (paths[k].segments, paths[k].start) = (between(was, &all, a, b), a);
                moved[k] = true;
            }
        }
    }

    /// The edits that do not pay in the drawing with all of them, or that a new crossing is
    /// near. `None` for a new crossing that is near none.
    fn objections(
        &self,
        edits: &[Edit],
        (cur, was): (&Drawing, &View),
        (new, now): (&Drawing, &View),
        now_at: &[Option<Range<usize>>],
    ) -> Option<Vec<usize>> {
        let known = |c: &&Point| !was.crossings.iter().any(|o| o.dist(**c) < SAME);
        let mut crossed: Vec<(Point, bool)> = now
            .crossings
            .iter()
            .filter(known)
            .map(|&c| (c, false))
            .collect();
        let mut back = Vec::new();
        for (i, (e, at)) in edits.iter().zip(now_at).enumerate() {
            let Some(at) = at else { continue };
            let (old, path) = (&cur.0[e.edge], &new.0[e.edge]);
            let mut cells = Vec::new();
            self.around(old, &e.was, |c| cells.push(c));
            self.around(path, at, |c| cells.push(c));
            cells.sort_unstable();
            cells.dedup();
            let fall = |&c: &usize| was.fall(c, now.error[c], now.cut[c]);
            let gain = cells.iter().map(fall).sum();
            let bends = (bending(old, &e.was), bending(path, at));
            let mut crosses = false;
            along(path, widened(path, at), |p| {
                for c in crossed.iter_mut().filter(|c| c.0.dist(p) < SAME) {
                    (crosses, c.1) = (true, true);
                }
            });
            if crosses || !self.pays(e.edge, gain, e.numbers, bends) {
                back.push(i);
            }
        }
        crossed.iter().all(|c| c.1).then_some(back)
    }
}
