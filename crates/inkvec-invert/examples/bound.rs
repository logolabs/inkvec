//! Draw every outline of a folder of dumps and hold what each costs against the least any drawing
//! could: `bound DIR [doubt scale] [rows shown]`.
use inkvec_core::Point;
use inkvec_invert::{draw, Outline, Prices, Reading};
use std::path::PathBuf;

struct Dump {
    name: String,
    closed: bool,
    points: Vec<Point>,
    sigma: Vec<f64>,
    readings: Vec<Reading>,
    ends: [[f64; 2]; 2],
}

fn read(p: &PathBuf, scale: f64) -> Dump {
    let text = std::fs::read_to_string(p).expect("readable");
    let mut lines = text.lines();
    let nums = |l: &str| -> Vec<f64> { l.split(' ').filter_map(|w| w.parse().ok()).collect() };
    let head = nums(lines.next().expect("a head"));
    let mut d = Dump {
        name: format!(
            "{}/{}",
            p.parent()
                .and_then(|d| d.file_name())
                .unwrap_or_default()
                .to_string_lossy(),
            p.file_stem().unwrap_or_default().to_string_lossy()
        ),
        closed: head[0] == 1.0,
        points: Vec::new(),
        sigma: Vec::new(),
        readings: Vec::new(),
        ends: [[0.0; 2]; 2],
    };
    for l in lines {
        let v = nums(l);
        if l.starts_with("reading") {
            d.readings.push(Reading {
                side: (v[0] as usize, v[1]),
                pixel: (v[2] as i64, v[3] as i64),
                area: v[4],
                doubt: v[5] * scale,
            });
        } else if l.starts_with("ends") {
            d.ends = [[v[0], v[1]], [v[2], v[3]]];
        } else {
            d.points.push(Point::new(v[0], v[1]));
            d.sigma.push(v[2] * scale);
        }
    }
    d
}

fn main() {
    let arg = |i: usize| std::env::args().nth(i);
    let dir = PathBuf::from(arg(1).expect("a folder"));
    let scale: f64 = arg(2).map_or(1.0, |s| s.parse().expect("a number"));
    let rows: usize = arg(3).map_or(20, |s| s.parse().expect("a number"));
    let mut files: Vec<PathBuf> = Vec::new();
    let mut open = Vec::new();
    if dir.is_dir() {
        open.push(dir);
    } else {
        files.push(dir);
    }
    while let Some(d) = open.pop() {
        for e in std::fs::read_dir(d).expect("a folder") {
            let p = e.expect("an entry").path();
            if p.is_dir() {
                open.push(p);
            } else if p.extension().is_some_and(|x| x == "txt") {
                files.push(p);
            }
        }
    }
    files.sort();
    let prices = Prices::at(
        std::env::var("SIDE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(128.0),
    );
    if let Ok(parts) = std::env::var("PARTS") {
        // What an open outline costs as exactly these pieces, `L 4 297;R 298 300`.
        use inkvec_invert::cells::Cells;
        use inkvec_invert::price::Kind;
        use inkvec_invert::search::{along, cheapest, Close};
        let d = read(&files[0], scale);
        let cells = Cells::new(&d.points, &d.sigma, &d.readings, d.closed);
        let parts: Vec<(Kind, usize, usize)> = parts
            .split(';')
            .map(|p| {
                let w: Vec<&str> = p.split_whitespace().collect();
                let kind = match w[0] {
                    "L" => Kind::Line,
                    "R" => Kind::Round,
                    _ => Kind::Cubic,
                };
                (
                    kind,
                    w[1].parse().expect("a cut"),
                    w[2].parse().expect("a cut"),
                )
            })
            .collect();
        let kept = cells.merged();
        let every: Vec<usize> = (0..=cells.n).collect();
        for (name, kept) in [("all", every), ("merged", kept)] {
            let few = cells.only(&kept);
            let at = |c: usize| kept.iter().position(|&k| k >= c).unwrap_or(kept.len() - 1);
            let mut on: Vec<(Kind, usize, usize)> = Vec::new();
            for &(kind, a, b) in &parts {
                let mut a = at(a);
                if let Some(l) = on.last() {
                    a = a.max(l.2).min(l.2 + 1);
                }
                on.push((kind, a, at(b).max(a + 1)));
            }
            println!("{name}: {} cells, {on:?}", few.n);
            match along(&few, 0, few.n, &prices, Close::Held(0.1), &on) {
                Some((c, end)) => {
                    let mut last = 0.0;
                    for ((kind, a, b), (misfit, cost)) in on.iter().zip(&c) {
                        println!("  {kind:?} {a}..{b} misfit {misfit:.2}, price and joint {:.2}, so far {cost:.2}", cost - last - misfit);
                        last = *cost;
                    }
                    println!("  closing {end:.2}: {:.2}", last + end);
                }
                None => println!("  no such chain"),
            }
            if let Some(c) = cheapest(&few, 0, few.n, &prices, Close::Held(0.1)) {
                println!("  cheapest {:.2}, {} pieces", c.cost, c.pieces.len());
            }
        }
        return;
    }
    let threads = 4;
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut all: Vec<(String, Option<(f64, f64, usize)>, f64, usize)> = std::thread::scope(|s| {
        let hands: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(|| {
                    let mut out = Vec::new();
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(f) = files.get(i) else { break };
                        let d = read(f, scale);
                        let t = std::time::Instant::now();
                        let got = draw(
                            &Outline {
                                points: &d.points,
                                sigma: &d.sigma,
                                readings: &d.readings,
                                closed: d.closed,
                                ends: d.ends,
                            },
                            &prices,
                        );
                        let ms = t.elapsed().as_secs_f64() * 1e3;
                        let got = got.map(|g| (g.drawing.cost, g.bound, g.drawing.segments.len()));
                        out.push((d.name, got, ms, d.points.len()));
                    }
                    out
                })
            })
            .collect();
        hands
            .into_iter()
            .flat_map(|h| h.join().expect("no panic"))
            .collect()
    });
    let none = all.iter().filter(|r| r.1.is_none()).count();
    let gap = |r: &(String, Option<(f64, f64, usize)>, f64, usize)| r.1.map_or(0.0, |g| g.0 - g.1);
    let over = |x: f64| all.iter().filter(|r| gap(r) > x).count();
    let sum: f64 = all.iter().filter_map(|r| r.1).map(|g| g.0).sum();
    println!(
        "{} outlines; {none} without a drawing; above their bound by more than 1: {}, 3: {}, 10: {}, 30: {}, 100: {}; cost {sum:.0}; pieces {}; {:.0} ms",
        all.len(),
        over(1.0),
        over(3.0),
        over(10.0),
        over(30.0),
        over(100.0),
        all.iter().filter_map(|r| r.1).map(|g| g.2).sum::<usize>(),
        all.iter().map(|r| r.2).sum::<f64>()
    );
    all.sort_by(|a, b| gap(b).total_cmp(&gap(a)));
    for r in all.iter().take(rows) {
        println!("  {} ({} points): {:.1?} {:.1} ms", r.0, r.3, r.1, r.2);
    }
    for r in all
        .iter()
        .filter(|r| r.1.is_none())
        .take(if rows > 0 { usize::MAX } else { 0 })
    {
        println!("  none {} ({} points)", r.0, r.3);
    }
    all.sort_by(|a, b| b.2.total_cmp(&a.2));
    for r in all.iter().take(rows / 4) {
        println!("  slow {} ({} points): {:.1} ms", r.0, r.3, r.2);
    }
}
