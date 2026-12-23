//! The piece layout against the linked lists it replaced.

use super::super::band::{
    self,
    tests::{band_problem, labelled, Lcg},
};
use super::super::{FillModel, Piece, Problem};
use inkvec_core::Point;

/// The pieces, `head` and `vhead` of `prob` at `pos` as they were built before they were laid
/// out by sorting: each piece pushed at the front of its pixel's list as the edges are walked,
/// then the lists written out, the rows left of the image first.
fn laid_out_by_lists(prob: &Problem, pos: &[Point]) -> (Vec<Piece>, Vec<i32>, Vec<i32>) {
    let (w, h) = (prob.w, prob.h);
    let (mut head, mut vhead) = (vec![-1i32; w * h], vec![-1i32; h]);
    let mut pieces: Vec<Piece> = Vec::new();
    let inb = prob.band.as_ref().map(|b| &b.inb[..]);
    let mut cr = Vec::new();
    let edges: Vec<usize> = match &prob.active {
        Some(a) => a.edges.iter().map(|&k| k as usize).collect(),
        None => (0..prob.map.edges.len()).collect(),
    };
    for k in edges {
        let (e, ids) = (&prob.map.edges[k], &prob.vars.var[k]);
        let n = ids.len();
        if n < 2 {
            continue;
        }
        for i in 0..if e.closed { n } else { n - 1 } {
            let (va, vb) = (ids[i], ids[(i + 1) % n]);
            super::cut_segment(
                pos,
                va,
                vb,
                &mut cr,
                |from, to, from_prov, to_prov, px, py| {
                    if py < 0.0 || py >= h as f64 || px >= w as f64 {
                        return;
                    }
                    let y = py as usize;
                    let slot = if px < 0.0 {
                        &mut vhead[y]
                    } else {
                        let x = px as usize;
                        let x = inb.map_or(x, |inb| super::nearest_in_band(inb, w, y, x));
                        &mut head[y * w + x]
                    };
                    pieces.push(Piece {
                        edge: k as u32,
                        l: e.left,
                        r: e.right,
                        from,
                        to,
                        from_prov,
                        to_prov,
                        next: *slot,
                    });
                    *slot = pieces.len() as i32 - 1;
                },
            );
        }
    }
    let mut out: Vec<Piece> = Vec::new();
    for slot in vhead.iter_mut().chain(&mut head) {
        let mut id = *slot;
        *slot = 0;
        if id >= 0 {
            *slot = out.len() as i32 + 1;
        }
        while id >= 0 {
            let mut pc = pieces[id as usize];
            id = pc.next;
            pc.next = if id >= 0 { out.len() as i32 + 1 } else { -1 };
            out.push(pc);
        }
    }
    (out, head, vhead)
}

/// Cut and laid out in shares, on any number of threads, the pieces and both tables are the
/// linked lists' ones: the whole map and one part of it, twice over so that the tables are
/// cleared, with pieces left of the image.
#[test]
fn pieces_laid_out_in_shares_equal_the_linked_lists() {
    let mut rng = Lcg(29);
    let (w, h) = (256usize, 190usize);
    let labels: Vec<u16> = (0..w * h)
        .map(|i| {
            let (x, y) = ((i % w) as f64, (i / w) as f64);
            let r = (x - 90.0).hypot(y - 95.0);
            let a = (y - 95.0).atan2(x - 90.0);
            u16::from(r < 60.0 + 25.0 * (9.0 * a).sin()) + u16::from(x > 200.0 && y % 24.0 < 12.0)
        })
        .collect();
    let (map, vars) = labelled(&labels, w, h, 3);
    let rgb: Vec<[f32; 3]> = labels.iter().map(|&l| [l as f32 / 2.0; 3]).collect();
    let face: Vec<FillModel> = (0..3)
        .map(|f| FillModel::Flat([f as f32 / 2.0; 3]))
        .collect();
    let moved = |rng: &mut Lcg, by: f64| -> Vec<Point> {
        let mut off = || (rng.next() - 0.5) * by;
        let at = vars.start.iter();
        at.map(|p| Point::new(p.x + off(), p.y + off())).collect()
    };
    let trials = [
        moved(&mut rng, 0.0),
        moved(&mut rng, 1.4),
        moved(&mut rng, 0.6),
    ];
    for threads in [1, 2, 16] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("a pool");
        let mut prob = band_problem(&map, &vars, &rgb, &face);
        prob.bucket_band(&vars.start);
        let mut parts = band::components(&prob);
        let largest = (0..parts.len()).max_by_key(|&i| parts[i].runs.len());
        let part = parts.swap_remove(largest.expect("a part"));
        for active in [None, Some(part)] {
            prob.active = active;
            for pos in &trials {
                pool.install(|| prob.bucket_band(pos));
                let (pieces, head, vhead) = laid_out_by_lists(&prob, pos);
                assert!(prob.active.is_some() || pieces.len() > super::PARALLEL_SEGMENTS);
                assert!(prob.pieces == pieces, "{threads} threads: the pieces");
                assert!(prob.head == head, "{threads} threads: the pixels' links");
                assert_eq!(prob.vhead, vhead, "{threads} threads");
                let held: Vec<usize> = (0..w * h).filter(|&c| head[c] != 0).collect();
                assert_eq!(prob.touched().collect::<Vec<_>>(), held);
            }
        }
    }
}
