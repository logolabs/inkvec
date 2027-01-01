use super::*;

/// A picture of one ink: bands of it at an angle, two pixels wide, on a ground of another
/// colour. Each pixel's share, its colour less the ink's, and its sixteen sub-squares.
fn bands(w: usize, h: usize) -> (Vec<f32>, Vec<[f32; 4]>, Vec<[bool; CELLS]>) {
    let cells: Vec<[bool; CELLS]> = (0..w * h)
        .map(|p| {
            std::array::from_fn(|c| {
                let x = (p % w) as f64 + (c % 4) as f64 / 4.0;
                let y = (p / w) as f64 + (c / 4) as f64 / 4.0;
                (0.8 * x + 0.6 * y).rem_euclid(5.0) < 2.0
            })
        })
        .collect();
    let of = |c: &[bool; CELLS]| c.iter().filter(|&&on| on).count() as f32 / 16.0;
    let share: Vec<f32> = cells.iter().map(of).collect();
    let less = share
        .iter()
        .map(|s| [0.5, -0.25, 0.75, 0.0].map(|v| v * (1.0 - s)));
    let beside = less.collect();
    (share, beside, cells)
}

/// Worked out tile by tile and only where it is needed, it is the plain network.
#[test]
fn the_short_way_is_the_long_way() {
    let (w, h) = (61, 53);
    let (share, beside, _) = bands(w, h);
    let near = |v: isize, n: usize| v.clamp(0, n as isize - 1) as usize;
    let net = network();
    let input = |x: isize, y: isize| -> [f32; INPUTS] {
        let p = near(y, h) * w + near(x, w);
        let (s, b) = (share[p], beside[p]);
        let is = |yes: bool| f32::from(u8::from(yes)) - 0.5;
        [s - 0.5, is(s <= 0.0), is(s >= 1.0), b[0], b[1], b[2], b[3]]
    };
    // Everything, with a margin that loses a pixel or two to every layer.
    let (wide, high) = (w + 2 * REACH, h + 2 * REACH);
    let place = |p: usize| ((p % wide) as isize, (p / wide) as isize);
    let margin = REACH as isize;
    let given: Vec<_> = (0..wide * high)
        .map(place)
        .map(|(x, y)| input(x - margin, y - margin))
        .collect();
    let inner = |p: &usize, r: usize| {
        (r..wide - r).contains(&(p % wide)) && (r..high - r).contains(&(p / wide))
    };
    let mut now = vec![[0.0; WIDTH]; wide * high];
    for p in (0..wide * high).filter(|p| inner(p, 2)) {
        now[p] = net.first.at(&given, wide, p, 2).map(|v| v.max(0.0));
    }
    for (i, layer) in net.middle.iter().enumerate() {
        let old = now.clone();
        for p in (0..wide * high).filter(|p| inner(p, i + 3)) {
            let more = layer.at(&old, wide, p, 1);
            now[p] = std::array::from_fn(|c| old[p][c] + more[c].max(0.0));
        }
    }
    let at: Vec<usize> = (0..w * h).filter(|p| p % 7 != 3 || p / w > 40).collect();
    let got = scores((w, h), &share, &beside, &at);
    for (&p, got) in at.iter().zip(got) {
        let q = (p / w + REACH) * wide + p % w + REACH;
        let raw = net.last.at(&now, wide, q, 0);
        for (raw, got) in raw.iter().zip(got) {
            let v = f64::from(*raw);
            let want = -(1.0 + (-(v / 16.0).det_tanh() * 16.0).det_exp()).det_ln();
            assert!((want - f64::from(got)).abs() < 1e-4, "{want} {got}");
        }
    }
}

/// What it is for: of a mixed pixel's sub-squares it puts the ink's own first.
#[test]
fn the_ink_is_where_it_was() {
    let (w, h) = (40, 40);
    let (share, beside, cells) = bands(w, h);
    let inside = |p: &usize| (8..32).contains(&(p % w)) && (8..32).contains(&(p / w));
    let mixed = |p: &usize| share[*p] > 0.0 && share[*p] < 1.0;
    let at: Vec<usize> = (0..w * h).filter(|p| inside(p) && mixed(p)).collect();
    let (mut right, mut all) = (0, 0);
    for (&p, s) in at.iter().zip(scores((w, h), &share, &beside, &at)) {
        let mut order: Vec<usize> = (0..CELLS).collect();
        order.sort_by(|&a, &b| s[b].total_cmp(&s[a]));
        let own = (share[p] * 16.0) as usize;
        right += order[..own].iter().filter(|&&c| cells[p][c]).count();
        all += own;
    }
    assert!(right * 100 > all * 95, "{right} of {all}");
}
