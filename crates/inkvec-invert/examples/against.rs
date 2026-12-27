//! What the drawings found cost against the artist's own, on outlines measured from pictures.
//!
//! `Invert/Zone.lean` proves that the cheapest drawing costs no more than the artist's. So every
//! outline where ours costs more is one where the search went wrong, whatever it looks like.
//!
//! The file holds, for each outline, `outline NAME CLOSED N`, then N lines `x y doubt`, then
//! `artist M` and M lines `line x0 y0 x1 y1 x2 y2 x3 y3`.
use inkvec_core::{Point, Vec2};
use inkvec_invert::arc::{round, MOST};
use inkvec_invert::cells::Cells;
use inkvec_invert::curve::Poly;
use inkvec_invert::hang::Lay;
use inkvec_invert::price::Kind;
use inkvec_invert::search::{along, cheapest, Close, Joint, Piece};
use inkvec_invert::solve::{self, Whole};
use inkvec_invert::{draw, Prices, Reading, Segment};

type Shape = (bool, [Point; 4]);

/// The turn between two pieces, degrees.
fn turn(p: &[Point; 4], q: &[Point; 4]) -> f64 {
    let end = |a: Vec2, b: Vec2| if a.norm() > 1e-3 { a } else { b };
    let (u, v) = (end(p[3] - p[2], p[3] - p[1]), end(q[1] - q[0], q[2] - q[0]));
    u.cross(v).atan2(u.dot(v)).to_degrees()
}

/// How far a direction is from the nearest axis, degrees.
fn aslant(v: Vec2) -> f64 {
    let a = v.y.atan2(v.x).to_degrees() / 90.0;
    90.0 * (a - a.round()).abs()
}

/// What a piece is: a cubic whose handles are those of an arc is one.
fn kind(line: bool, p: &[Point; 4]) -> Kind {
    if line {
        return Kind::Line;
    }
    let (h, g) = (p[1] - p[0], p[3] - p[2]);
    let half = 0.5 * h.cross(g).atan2(h.dot(g));
    let r = round(p[0], p[3], half);
    let off = p[1].dist(r[1]).max(p[2].dist(r[2]));
    if off < 0.02 * p[0].dist(p[3]) && 2.0 * half.abs() < MOST {
        Kind::Round
    } else {
        Kind::Cubic
    }
}

/// A drawing with one line where two run on in the same direction.
fn whole_lines(shapes: &[Shape]) -> Vec<Shape> {
    let mut s: Vec<Shape> = Vec::new();
    for &(line, p) in shapes {
        if let Some((true, q)) = s.last_mut() {
            if line && turn(q, &p).abs() < 0.3 {
                let (a, b) = (q[0], p[3]);
                let m = |u: f64| Point::new(a.x + (b.x - a.x) * u, a.y + (b.y - a.y) * u);
                *q = [a, m(1.0 / 3.0), m(2.0 / 3.0), b];
                continue;
            }
        }
        s.push((line, p));
    }
    s
}

/// What the search would pay for the artist's own pieces, joined in the cells where they are
/// joined.
fn chain(o: &Outline, sigma: &[f64], prices: &Prices) {
    let s = whole_lines(&o.artist);
    let n = s.len();
    let cells = Cells::new(&o.points, sigma, &o.readings, o.closed);
    for (what, cells) in [("merged", cells.only(&cells.merged())), ("all", cells)] {
        let at: Vec<usize> = s
            .iter()
            .map(|x| {
                let p = x.1[0];
                let round = |i: usize| {
                    let (a, b) = (cells.cuts[i].at, cells.cuts[i + 1].at);
                    a.dist(p) + b.dist(p) - a.dist(b)
                };
                (0..cells.n)
                    .min_by(|&a, &b| round(a).total_cmp(&round(b)))
                    .unwrap()
            })
            .collect();
        let first = at[0] + 1;
        let last = at[0] + cells.n;
        let mut parts = Vec::new();
        for k in 0..n {
            let mut a = at[k] + 1;
            let mut b = if k + 1 < n { at[k + 1] } else { last };
            while a < first {
                a += cells.n;
            }
            while b < a {
                b += cells.n;
            }
            parts.push((kind(s[k].0, &s[k].1), a, b));
        }
        let close = Close::Round(false);
        println!("{} {what}, {} cells", o.name, cells.n);
        match along(&cells, first, last, prices, close, &parts) {
            Some((rows, closing)) => {
                let mut sum = 0.0;
                for (p, r) in parts.iter().zip(&rows) {
                    println!(
                        "  {:?} {}..{} misfit {:.2}, price and joint {:.2}, so far {:.2}",
                        p.0,
                        p.1,
                        p.2,
                        r.0,
                        r.1 - sum - r.0,
                        r.1
                    );
                    sum = r.1;
                }
                println!("  closing {closing:.2}: {:.2}", sum + closing);
            }
            None => println!("  cannot be followed: {parts:?}"),
        }
        if let Some(c) = cheapest(&cells, first, last, prices, close) {
            println!(
                "  cheapest from there {:.2}, {} pieces",
                c.cost,
                c.pieces.len()
            );
        }
    }
}

/// The cost of a drawing given by its pieces: what they cost, and what they pay for the areas as
/// they are and with their numbers made the best.
fn cost(
    shapes: &[Shape],
    cells: &Cells,
    prices: &Prices,
    (smooth, axis, arcs): (f64, f64, bool),
) -> Option<(f64, f64, f64)> {
    let s = whole_lines(shapes);
    let n = s.len();
    let found: Vec<Piece> = (0..n)
        .map(|k| {
            let before = &s[(k + n - 1) % n];
            let (line, p) = s[k];
            let joint = if turn(&before.1, &p).abs() < smooth && !(before.0 && line) {
                Joint::Smooth
            } else {
                Joint::Corner
            };
            let kind = match kind(line, &p) {
                Kind::Round if !arcs => Kind::Cubic,
                k => k,
            };
            Piece {
                kind,
                joint,
                level: aslant(p[1] - p[0]) < axis && (line || !before.0 && joint == Joint::Smooth),
                axis: axis_of(p[1] - p[0]),
                paid: [0.0; 2],
                a: 0,
                b: 0,
                shape: p,
            }
        })
        .collect();
    let corner = found[0].joint == Joint::Corner;
    let near: Vec<(usize, f64, Point)> = s
        .iter()
        .enumerate()
        .flat_map(|(k, x)| {
            let poly = Poly::cubic(&x.1);
            let m = 64 + (12.0 * x.1[0].dist(x.1[3])) as usize;
            (0..=m).map(move |i| {
                let t = i as f64 / m as f64;
                (k, t, poly.at(t))
            })
        })
        .collect();
    let crossings: Vec<(usize, f64)> = (0..=cells.n)
        .map(|i| {
            let at = cells.cuts[i].at;
            let best = near
                .iter()
                .min_by(|a, b| a.2.dist(at).total_cmp(&b.2.dist(at)))
                .unwrap();
            (best.0, best.1)
        })
        .collect();
    let lay = Lay {
        first: 0,
        last: cells.n,
        closed: true,
        corner,
        ends: None,
    };
    let mut whole = Whole::new(&found, &cells, &lay);
    let own = solve::cost(&whole, cells, &lay, &crossings)?;
    let best = solve::settle(&mut whole, cells, &lay, &crossings)?;
    if std::env::var("NOISE").is_ok() {
        // How large the errors of the artist's own drawing are against the doubts claimed.
        let z: Vec<f64> = (0..cells.n)
            .map(|i| best.off[i] / (cells.doubt2[i + 1] - cells.doubt2[i]).sqrt())
            .collect();
        if std::env::var("NOISE").is_ok_and(|v| v == "2") {
            let t: Vec<String> = (0..cells.n)
                .map(|i| {
                    let d = (cells.doubt2[i + 1] - cells.doubt2[i]).sqrt();
                    let sharp = (0..5).any(|k| cells.sharp[(i + cells.n + k - 2) % cells.n]);
                    format!("{:.5},{d:.5},{}", best.off[i], u8::from(sharp))
                })
                .collect();
            println!("run {}", t.join(" "));
        }
        let far = |i: usize| (0..5).all(|k| !cells.sharp[(i + cells.n + k - 2) % cells.n]);
        let mut q: Vec<f64> = (0..cells.n)
            .filter(|&i| far(i))
            .map(|i| z[i].abs())
            .collect();
        if q.len() >= 20 {
            q.sort_by(f64::total_cmp);
            let d = (cells.doubt2[cells.n] / cells.n as f64).sqrt();
            println!(
                "noise {:.4} doubt {:.4} cells {} median {:.3} rms-of-80% {:.3}",
                q[q.len() / 2] / 0.6745 * d,
                d,
                q.len(),
                q[q.len() / 2],
                (q[..q.len() * 4 / 5].iter().map(|z| z * z).sum::<f64>()
                    / (q.len() * 4 / 5) as f64)
                    .sqrt()
            );
        }
    }
    Some((prices.of(&whole.shapes(), true), own.cost, best.cost))
}

struct Outline {
    name: String,
    closed: bool,
    points: Vec<Point>,
    sigma: Vec<f64>,
    readings: Vec<Reading>,
    artist: Vec<Shape>,
}

fn read(text: &str) -> Vec<Outline> {
    let num = |w: &str| w.parse::<f64>().expect("a number");
    let mut out = Vec::new();
    let mut lines = text.lines();
    while let Some(head) = lines.next() {
        let w: Vec<&str> = head.split(' ').collect();
        let (mut points, mut sigma) = (Vec::new(), Vec::new());
        for _ in 0..w[3].parse::<usize>().unwrap() {
            let r: Vec<f64> = lines.next().unwrap().split(' ').map(num).collect();
            points.push(Point::new(r[0], r[1]));
            sigma.push(r[2]);
        }
        let mut next = lines.next().unwrap();
        let mut readings = Vec::new();
        if let Some(n) = next.strip_prefix("readings ") {
            for _ in 0..n.parse::<usize>().unwrap() {
                let r: Vec<f64> = lines.next().unwrap().split(' ').map(num).collect();
                readings.push(Reading {
                    side: (r[0] as usize, r[1]),
                    pixel: (r[2] as i64, r[3] as i64),
                    area: r[4],
                    doubt: r[5],
                });
            }
            next = lines.next().unwrap();
        }
        let m: usize = next[7..].parse().unwrap();
        let artist = (0..m)
            .map(|_| {
                let r: Vec<f64> = lines.next().unwrap().split(' ').map(num).collect();
                let p = |i: usize| Point::new(r[i], r[i + 1]);
                (r[0] == 1.0, [p(1), p(3), p(5), p(7)])
            })
            .collect();
        out.push(Outline {
            name: w[1].to_owned(),
            closed: w[2] == "1",
            points,
            sigma,
            readings,
            artist,
        });
    }
    out
}

/// The axis nearest to a direction, radians.
fn axis_of(d: inkvec_core::Vec2) -> f64 {
    (d.y.atan2(d.x) / std::f64::consts::FRAC_PI_2).round() * std::f64::consts::FRAC_PI_2
}

fn main() {
    let arg: Vec<String> = std::env::args().collect();
    let scale: f64 = arg.get(2).map_or(1.0, |s| s.parse().unwrap());
    let floor: f64 = arg.get(3).map_or(0.0, |s| s.parse().unwrap());
    let show: usize = arg.get(4).map_or(20, |s| s.parse().unwrap());
    let all = read(&std::fs::read_to_string(&arg[1]).expect("readable"));
    let prices = Prices::at(
        std::env::var("SIDE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(128.0),
    );
    if let Ok(name) = std::env::var("CHAIN") {
        for o in all.iter().filter(|o| name.split(',').any(|n| n == o.name)) {
            let sigma: Vec<f64> = o.sigma.iter().map(|s| (s * scale).hypot(floor)).collect();
            chain(o, &sigma, &prices);
        }
        return;
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let rows = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(o) = all.get(i) else { break };
                let sigma: Vec<f64> = o
                    .sigma
                    .iter()
                    .map(|s| (s * scale).hypot(floor))
                    .collect();
                let t = std::time::Instant::now();
                let ours = draw(&inkvec_invert::Outline { points: &o.points, sigma: &sigma, readings: &o.readings, closed: o.closed, ends: [[0.0; 2]; 2] }, &prices).map(|d| d.drawing);
                let ms = t.elapsed().as_secs_f64() * 1e3;
                if o.artist.is_empty() {
                    rows.lock().unwrap().push((f64::NEG_INFINITY, ms, String::new(), 0));
                    continue;
                }
                let cells = Cells::new(&o.points, &sigma, &o.readings, o.closed);
                let ways = [1.0, 4.0]
                    .into_iter()
                    .flat_map(|a| [0.0, 0.1, 1.0].map(|b| (a, b)))
                    .flat_map(|(a, b)| [(a, b, true), (a, b, false)]);
                let theirs = ways
                    .filter_map(|w| cost(&o.artist, &cells, &prices, w))
                    .min_by(|a, b| (a.0 + a.2).total_cmp(&(b.0 + b.2)));
                let count = |k: Vec<Kind>| {
                    Kind::ALL.map(|a| k.iter().filter(|&&b| a == b).count())
                };
                let mine = |s: &[Segment]| {
                    count(
                        s.iter()
                            .map(|s| match s {
                                Segment::Line(_) => Kind::Line,
                                Segment::Arc(..) => Kind::Round,
                                Segment::Cubic(..) => Kind::Cubic,
                            })
                            .collect(),
                    )
                };
                let a = count(o.artist.iter().map(|a| kind(a.0, &a.1)).collect());
                let (row, worse, kind) = match (&ours, &theirs) {
                    (Some(d), Some(t)) => (
                        format!(
                            "ours {:8.1} {:?}  artist {:8.1} = {:.1} + {:.1}; as drawn + {:.1} {:?}",
                            d.cost,
                            mine(&d.segments),
                            t.0 + t.2,
                            t.0,
                            t.2,
                            t.1,
                            a,
                        ),
                        d.cost - t.0 - t.2,
                        if d.cost > t.0 + t.2 + 1.0 { 1 } else { 2 },
                    ),
                    (None, Some(t)) => (format!("no drawing; artist {:.1}", t.0 + t.2), 1e9, 3),
                    (Some(d), None) => (format!("ours {:.1}; the artist's not solved", d.cost), -1e9, 4),
                    (None, None) => ("neither".to_owned(), -1e8, 5),
                };
                rows.lock().unwrap().push((
                    worse,
                    ms,
                    format!(
                        "{:9} {:4} cells {:3} merged {ms:6.1} ms  {row}",
                        o.name,
                        cells.n,
                        cells.merged().len()
                    ),
                    kind,
                ));
            });
        }
    });
    let mut rows = rows.into_inner().unwrap();
    rows.sort_by(|a, b| b.0.total_cmp(&a.0));
    let count = |k: i32| rows.iter().filter(|r| r.3 == k).count();
    println!(
        "{} outlines with an artist: ours dearer on {}, no dearer on {}, no drawing {}, artist's not solved {}, neither {}; ours in all {:.0} ms",
        rows.iter().filter(|r| r.3 > 0).count(),
        count(1),
        count(2),
        count(3),
        count(4),
        count(5),
        rows.iter().map(|r| r.1).sum::<f64>()
    );
    for r in rows.iter().take(show) {
        println!("{:9.1} {}", r.0, r.2);
    }
}
