use super::*;
use crate::arc::round;
use crate::tests::{line, measured, Normal, Shape};
use inkvec_core::math::DetMath;

/// Every piece there is, by the cut it starts at, its kind and how many cells it has.
fn pieces(cells: &Cells) -> Vec<[Vec<Option<Fit>>; 3]> {
    let all = (f64::INFINITY, f64::INFINITY);
    let from = |a: usize| {
        Kind::ALL.map(|kind| {
            let mut run = Live::new(cells, a);
            (a + 1..=cells.n)
                .map(|b| run.on(cells, kind, b, all, None))
                .collect()
        })
    };
    (0..cells.n).map(from).collect()
}

/// What the cheapest chain costs that goes on from cut `b`, if every one is followed to its end.
/// One way is kept to that cut, and none to any other.
fn tried(search: &mut Search, all: &[[Vec<Option<Fit>>; 3]], b: usize) -> f64 {
    let last = all.len();
    let here = std::mem::take(&mut search.at[b]);
    if b == last {
        return here[0].cost + search.closing(last, &here[0]).cost;
    }
    let mut best = f64::INFINITY;
    // The next piece starts at this cut, or after a joint in the next cell.
    for a in (b..last).take(2) {
        for (kind, fits) in Kind::ALL.into_iter().zip(&all[a]) {
            for (to, fit) in (a + 1..).zip(fits) {
                search.at[b].clone_from(&here);
                let next = fit.as_ref().and_then(|f| search.join(a, to, kind, f));
                search.at[b].clear();
                if let Some(x) = next {
                    search.at[to] = vec![x];
                    best = best.min(tried(search, all, to));
                }
            }
        }
    }
    best
}

/// A few lines and arcs one after the other, each some pixels long.
fn drawn_at_random(random: &mut Normal, count: usize) -> Vec<Shape> {
    let mut p = Point::new(3.0 + random.uniform(), 3.0 + random.uniform());
    let mut way = 6.0 * random.uniform();
    let mut out = Vec::new();
    for _ in 0..count {
        let far = 3.0 + 9.0 * random.uniform();
        let q = Point::new(p.x + far * way.det_cos(), p.y + far * way.det_sin());
        out.push(if random.uniform() < 0.5 {
            line(p, q)
        } else {
            (Kind::Round, false, false, round(p, q, 0.4 * random.next()))
        });
        p = q;
        way += 0.8 * random.next();
    }
    out
}

/// The search gives up nearly every way of drawing an outline before it has followed it to its
/// end; `Invert/Search.lean` says which it may. Here every one is followed, on outlines so short
/// that there is time for it: thousands of chains each.
#[test]
fn trying_everything_finds_nothing_cheaper() {
    let prices = Prices::default();
    let close = Close::Held(0.1);
    let mut random = Normal(11);
    let mut done = 0;
    for case in 0..1_600u64 {
        let truth = drawn_at_random(&mut random, 1 + (case % 3) as usize);
        let doubt = [0.005, 0.02][(case % 2) as usize];
        let cells = measured(&truth, false, (doubt, doubt), case).0;
        let cells = cells.only(&cells.merged());
        if !(3..=6).contains(&cells.n) {
            continue;
        }
        let found = cheapest(&cells, 0, cells.n, &prices, close).expect("a chain");
        let all = pieces(&cells);
        let mut search = Search::new(&cells, 0, cells.n, &prices, close);
        let mut least = f64::INFINITY;
        for (kind, fits) in Kind::ALL.into_iter().zip(&all[0]) {
            for (b, fit) in (1..).zip(fits) {
                if let Some(x) = fit.as_ref().and_then(|f| search.join(0, b, kind, f)) {
                    search.at[b] = vec![x];
                    least = least.min(tried(&mut search, &all, b));
                }
            }
        }
        assert!(
            found.cost < least + 0.2,
            "{case}: {} where {least} was to be had",
            found.cost
        );
        done += 1;
    }
    assert!(done > 400, "{done}");
}
