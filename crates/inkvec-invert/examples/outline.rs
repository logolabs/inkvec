//! Draw outlines from a text file: for each, a line `closed n`, then `n` lines `x y sigma`. Prints
//! each drawing, what it costs, and what any drawing of the outline costs at least.
use inkvec_core::Point;
use inkvec_invert::{draw, Cells, Prices};

fn main() {
    let name = std::env::args().nth(1).expect("a file");
    let scale: f64 = std::env::args()
        .nth(2)
        .map_or(1.0, |s| s.parse().expect("a number"));
    let text = std::fs::read_to_string(name).expect("readable");
    let mut lines = text.lines();
    while let Some(head) = lines.next() {
        let head: Vec<usize> = head
            .split(' ')
            .map(|w| w.parse().expect("a number"))
            .collect();
        let (mut points, mut sigma) = (Vec::new(), Vec::new());
        for _ in 0..head[1] {
            let row: Vec<f64> = lines
                .next()
                .expect("a point")
                .split(' ')
                .map(|w| w.parse().expect("a number"))
                .collect();
            points.push(Point::new(row[0], row[1]));
            sigma.push(row[2] * scale);
        }
        let t = std::time::Instant::now();
        let cells = Cells::new(&points, &sigma, &[], head[0] == 1);
        let d = draw(cells, [[0.0; 2]; 2], &Prices::default());
        let ms = t.elapsed().as_secs_f64() * 1e3;
        match d {
            Some(d) => {
                let (least, d) = (d.bound, d.drawing);
                println!(
                    "{} points, {} pieces, cost {:.1} (least possible {least:.1}), {ms:.2} ms",
                    head[1],
                    d.segments.len(),
                    d.cost
                );
                println!("  {:?}", d.start);
                for s in d.segments {
                    println!("  {s:?}");
                }
            }
            None => println!("{} points: no drawing", head[1]),
        }
    }
}
