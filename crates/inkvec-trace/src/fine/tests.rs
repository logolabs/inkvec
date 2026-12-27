//! Small pictures whose shapes are known, against what the labels alone would leave of them.

use super::*;

type Rgb = [f32; 3];
const PAGE: Rgb = [1.0; 3];
const SKIN: Rgb = [0.96, 0.78, 0.35];
const RED: Rgb = [0.86, 0.16, 0.2];
const SIDE: usize = 24;

/// A picture `SIDE` px square as a renderer makes it, every pixel the mean of 16 × 16 places
/// in it, and its faces as the labels tell them: every pixel the nearest of `inks`.
fn picture(inks: &[Rgb], colour_at: impl Fn(f64, f64) -> Rgb) -> (Vec<Rgb>, Faces, Palette) {
    const N: usize = 16;
    let place = |i: usize, p: usize| p as f64 - 0.5 + (i as f64 + 0.5) / N as f64;
    let rgb: Vec<Rgb> = (0..SIDE * SIDE)
        .map(|p| {
            let mut sum = [0.0f64; 3];
            for i in 0..N * N {
                let c = colour_at(place(i % N, p % SIDE), place(i / N, p / SIDE));
                for (s, c) in sum.iter_mut().zip(c) {
                    *s += f64::from(c);
                }
            }
            sum.map(|s| (s / (N * N) as f64 * 255.0).round() as f32 / 255.0)
        })
        .collect();
    let pal = Palette {
        colors: inks.iter().map(|&c| rgb_to_oklab(c)).collect(),
        rgb: inks.to_vec(),
        weight: vec![0.0; inks.len()],
        alpha: vec![1.0; inks.len()],
    };
    let nearest = |&c: &Rgb| pal.nearest(rgb_to_oklab(c)).0 as u16;
    let of_ink: Vec<u16> = rgb.iter().map(nearest).collect();
    let (labels, color) = crate::split_components(&of_ink, SIDE, SIDE);
    let flat = |&k: &usize| FillFit {
        model: FillModel::Flat(inks[k]),
        chi2: 0.0,
        params: gradient::PARAMS_FLAT,
        cost: 0.0,
    };
    let faces = Faces {
        labels,
        fill: color.iter().map(flat).collect(),
        color,
        alpha: None,
        fade: Vec::new(),
    };
    (rgb, faces, pal)
}

/// The faces after the search, their map and its symmetry.
fn found(made: (Vec<Rgb>, Faces, Palette)) -> (PlanarMap, Symmetry, Faces, Palette) {
    found_from(CELLS, made)
}

/// As [`found`], with shapes of at least `least` sub-squares.
fn found_from(
    least: usize,
    (rgb, mut faces, mut pal): (Vec<Rgb>, Faces, Palette),
) -> (PlanarMap, Symmetry, Faces, Palette) {
    let (map, sym) = shapes(
        (SIDE, SIDE),
        (&rgb, None),
        &mut faces,
        &mut pal,
        (least, None),
    )
    .expect("something is missing");
    assert_eq!(map.n_labels, faces.color.len());
    (map, sym, faces, pal)
}

/// As [`found`], its points then moved to where the picture has them.
fn solved(made: (Vec<Rgb>, Faces, Palette)) -> (PlanarMap, Faces, Palette) {
    let rgb = made.0.clone();
    let (mut map, _, faces, pal) = found(made);
    let models: Vec<_> = faces.fill.iter().map(|f| f.model.clone()).collect();
    crate::boundary_opt::optimise(&mut map, &rgb, &models, None).expect("the solve gains");
    (map, faces, pal)
}

/// The face that a map has at a point.
fn face_at(map: &PlanarMap, x: f64, y: f64) -> usize {
    let around = |f: usize| {
        let mut odd = false;
        for e in &map.edges {
            if (usize::from(e.left) == f) == (usize::from(e.right) == f) {
                continue;
            }
            let n = e.points.len();
            for i in 0..n - usize::from(!e.closed) {
                let (a, b) = (e.points[i], e.points[(i + 1) % n]);
                let across = (a.y > y) != (b.y > y);
                odd ^= across && x < a.x + (y - a.y) / (b.y - a.y) * (b.x - a.x);
            }
        }
        odd
    };
    (0..map.n_labels)
        .find(|&f| around(f))
        .expect("every point has a face")
}

/// How much of the way from `a` to `b` has the ink `k`, px.
fn length(map: &PlanarMap, faces: &Faces, k: usize, a: Point, b: Point) -> f64 {
    const N: usize = 400;
    let has = |&i: &usize| {
        let t = (i as f64 + 0.5) / N as f64;
        faces.color[face_at(map, a.x + t * (b.x - a.x), a.y + t * (b.y - a.y))] == k
    };
    (0..N).filter(has).count() as f64 / N as f64 * a.dist(b)
}

/// Two fingers, 0.4 px apart down to row 15. No pixel is more page than skin there.
fn fingers(x: f64, y: f64) -> Rgb {
    let hand = (4.5..18.5).contains(&x) && (3.5..19.5).contains(&y);
    let gap = (11.55..11.95).contains(&x) && y < 14.5;
    if hand && !gap {
        SKIN
    } else {
        PAGE
    }
}

#[test]
fn a_gap_thinner_than_a_pixel_keeps_two_fingers_apart() {
    let made = picture(&[PAGE, SKIN], fingers);
    let label = |x: usize, y: usize| made.1.labels[y * SIDE + x];
    assert_eq!(label(12, 8), label(8, 8), "the labels tell of a mitten");
    let (map, faces, _) = solved(made);
    let gap = |y: f64| length(&map, &faces, 0, Point::new(9.0, y), Point::new(15.0, y));
    for y in 5..14 {
        let gap = gap(f64::from(y));
        assert!((gap - 0.4).abs() < 0.05, "row {y}: {gap}");
    }
    assert_eq!((gap(17.0), faces.color.len()), (0.0, 2));
}

#[test]
fn what_the_labels_tell_in_full_is_left_alone() {
    let whole = |x: f64, y: f64| {
        let hand = (x - 11.0).hypot(y - 12.0) < 7.3;
        if hand {
            SKIN
        } else {
            PAGE
        }
    };
    let (rgb, mut faces, mut pal) = picture(&[PAGE, SKIN], whole);
    let was = faces.labels.clone();
    assert!(shapes(
        (SIDE, SIDE),
        (&rgb, None),
        &mut faces,
        &mut pal,
        (CELLS, None)
    )
    .is_none());
    assert_eq!(
        (faces.labels, faces.color.len(), pal.rgb.len()),
        (was, 2, 2)
    );
}

/// A line a third of a pixel thick, of an ink that shows by itself only elsewhere. It is at a
/// slight slant: along a row of pixels a paler line as thick as the row would explain as much.
#[test]
fn a_thin_line_takes_the_ink_that_explains_it() {
    let made = picture(&[PAGE, SKIN, RED], |x, y| {
        let line = (6.5..17.5).contains(&x) && (9.45..9.8).contains(&(y - x / 20.0));
        let spot = (8.5..13.5).contains(&x) && (18.5..21.5).contains(&y);
        match (line || spot, (3.5..14.5).contains(&y)) {
            (true, _) => RED,
            (false, true) => SKIN,
            (false, false) => PAGE,
        }
    });
    let of = |x: usize, y: usize| made.1.color[usize::from(made.1.labels[y * SIDE + x])];
    assert_eq!((of(12, 10), of(10, 20)), (1, 2), "the labels have no line");
    let (map, faces, pal) = solved(made);
    assert_eq!(pal.rgb.len(), 3);
    for x in 8..17 {
        let x = f64::from(x);
        let thick = length(&map, &faces, 2, Point::new(x, 8.0), Point::new(x, 12.0));
        assert!((thick - 0.35).abs() < 0.05, "at {x}: {thick}");
    }
}

/// Where one ink passes into another slowly no pixel is a mixture, however far it is from its ink, and
/// the labels stay as they are. Read as shares and dealt out one by one they made a comb of the border.
#[test]
fn a_fade_is_no_mixture() {
    for (from, over) in [(6.0, 10.0), (2.0, 16.0), (0.0, 24.0)] {
        let (rgb, mut faces, mut pal) = picture(&[PAGE, SKIN], |x, _| {
            let t = ((x - from) / over).clamp(0.0, 1.0) as f32;
            std::array::from_fn(|c| SKIN[c] + t * (PAGE[c] - SKIN[c]))
        });
        let read = shapes(
            (SIDE, SIDE),
            (&rgb, None),
            &mut faces,
            &mut pal,
            (CELLS, None),
        );
        assert!(read.is_none(), "a fade over {over} px");
        assert_eq!(faces.color.len(), 2);
    }
}

/// Two gaps, each the other's mirror image. The map has to be symmetric to the last digit,
/// for every later stage builds on it.
#[test]
fn a_symmetric_drawing_stays_symmetric() {
    let made = picture(&[PAGE, SKIN], |x, y| {
        let x = (x - 11.5).abs();
        let gap = (2.55..2.95).contains(&x) && y < 14.5;
        if x < 7.3 && (3.5..19.5).contains(&y) && !gap {
            SKIN
        } else {
            PAGE
        }
    });
    let (map, sym, _, _) = found(made);
    let m = sym.mirrors.iter().find(|m| matches!(m, Mirror::V(_)));
    let m = *m.expect("the mirror is seen");
    let all: Vec<Point> = map
        .edges
        .iter()
        .flat_map(|e| e.points.iter().copied())
        .collect();
    for &p in &all {
        let off = all
            .iter()
            .map(|q| q.dist(m.point(p)))
            .fold(f64::INFINITY, f64::min);
        assert!(off < 1e-9, "{p:?} has no image: {off}");
    }
}

/// Every pixel on this slope is half one ink, half the other, and that is a third ink's
/// colour. The labels make a dot of each; they are no shapes.
#[test]
fn an_edge_is_not_dotted_with_a_third_ink() {
    let half: Rgb = std::array::from_fn(|c| 0.5 * (PAGE[c] + SKIN[c]));
    let made = picture(&[PAGE, SKIN, half], |x, y| {
        let patch = (0.5..4.5).contains(&x) && (0.5..4.5).contains(&y);
        // The gap makes the picture worth reading.
        let gap = (12.6..12.8).contains(&x) && y < 14.5;
        let hand = x > y && x < 20.5 && (3.5..19.5).contains(&y) && !gap;
        match (patch, hand) {
            (true, _) => half,
            (_, true) => SKIN,
            _ => PAGE,
        }
    });
    let of_half = |f: &Faces| f.color.iter().filter(|&&k| k == 2).count();
    assert!(of_half(&made.1) > 9, "the labels dot the slope");
    assert_eq!(of_half(&found(made).2), 1);
}

#[test]
fn faces_nobody_can_tell_apart_share_an_ink() {
    let level = |l: f32| [l / 255.0; 3];
    let inks = [level(200.0), level(201.0), level(208.0)];
    let faces = picture(&inks, |x, _| inks[(x / 8.0).max(0.0) as usize]).1;
    let ink_of = inks_of(&faces).0;
    assert_eq!(faces.color, [0, 1, 2]);
    assert!(
        ink_of[0] == ink_of[1] && ink_of[1] != ink_of[2],
        "{ink_of:?}"
    );
}

/// Mirrored loops are thinned walking in opposite directions, and have to stay mirrored.
#[test]
fn a_row_of_points_is_thinned_alike_both_ways() {
    let row: Vec<Point> = (0..23)
        .map(|i| Point::new(f64::from(i), f64::from(i * i % 7)))
        .collect();
    let back: Vec<Point> = row.iter().rev().copied().collect();
    for parts in [1, 5, 6, 23] {
        let (a, b) = (averages(&row, parts), averages(&back, parts));
        assert_eq!(a.len(), parts);
        for (p, q) in a.iter().zip(b.iter().rev()) {
            assert!(p.dist(*q) < 1e-12, "{p:?} {q:?}");
        }
    }
}

/// Whoever says where in a pixel an ink lies has no say in how much of it there is. The worst
/// adviser, one that scores every sub-square by chance, moves an outline within its pixels,
/// and the boundary solve still finds the ring's size and the gap in it.
#[test]
fn a_bad_adviser_changes_no_amounts() {
    fn chance(_: (usize, usize), _: &[f32], _: &[[f32; 4]], at: &[usize]) -> Vec<[f32; 16]> {
        let mix = |v: usize| (v.wrapping_mul(0x9E37_79B9) >> 7) % 1000;
        at.iter()
            .map(|&p| std::array::from_fn(|c| mix(p * 16 + c) as f32 / 250.0 - 4.0))
            .collect()
    }
    let (rgb, faces, _) = picture(&[PAGE, SKIN], |x, y| {
        if (x - 11.0).hypot(y - 12.0) < 7.3 && (x - 11.0).abs() > 0.2 {
            SKIN
        } else {
            PAGE
        }
    });
    let pixels: Vec<[f32; 4]> = (rgb.iter())
        .map(|&c| shares::over_white(c, 1.0).map(|v| v as f32))
        .collect();
    let (ink_of, faces_of) = inks_of(&faces);
    let own: Vec<u16> = (faces.labels.iter())
        .map(|&l| ink_of[l as usize] as u16)
        .collect();
    let inks = faces_of.iter().map(|f| ink(&faces, f[0])).collect();
    let read = Reading::new((SIDE, SIDE), &pixels, own, inks, &small(&faces)).expect("a gap");
    let (plain, bad) = (
        place::layouts(&read, SIDE, SIDE, None),
        place::layouts(&read, SIDE, SIDE, Some(chance)),
    );
    let mut moved = 0;
    for (p, (a, b)) in plain.iter().zip(&bad).enumerate() {
        let held = |of: &Inside| {
            (0..CELLS)
                .filter(|&c| of.ink(c) == read.mix[p].ink[0])
                .count()
        };
        let share = read.mix[p].of(read.mix[p].ink[0]) * CELLS as f64;
        assert!(
            (held(b) as f64 - share).abs() < 1.0 || held(b) == held(a),
            "pixel {p}"
        );
        moved += (0..CELLS).filter(|&c| a.ink(c) != b.ink(c)).count();
    }
    assert!(moved > 100, "it was asked: {moved}");
}

/// Where the pixels may carry marks of a filter, a crumb of a pixel's worth is not a shape: many of
/// them would only average to the right colour, as dithering does. A gap between two fingers is
/// one still.
#[test]
fn crumbs_are_no_shapes_where_the_pixels_may_be_filtered() {
    let drawn = |x: f64, y: f64| {
        let crumb = (x - 18.0).abs() < 0.56 && (y - 5.5).abs() < 0.56;
        let gap = (x - 10.5).abs() < 0.25 && y > 9.0 && y < 19.0;
        let hand = (4.0..16.0).contains(&x) && (9.0..19.0).contains(&y);
        if crumb || (hand && !gap) {
            SKIN
        } else {
            PAGE
        }
    };
    let faces = |exact: Exact| {
        let made = picture(&[PAGE, SKIN], drawn);
        found_from(speck(exact).expect("looked at"), made).2.color
    };
    let (yes, perhaps) = (faces(Exact::Yes), faces(Exact::Perhaps));
    let skins = |of: &[usize]| of.iter().filter(|&&k| k == 1).count();
    assert_eq!(skins(&yes), 3, "two fingers and the crumb: {yes:?}");
    assert_eq!(skins(&perhaps), 2, "two fingers: {perhaps:?}");
    assert!(speck(Exact::No).is_none());
}

/// A shading that the inks do not follow is no mixture of them. The hand is paler towards its
/// lower edge; read as skin with a little page in it, it came out dotted with page.
#[test]
fn a_shading_is_not_dithered() {
    let made = picture(&[PAGE, SKIN], |x, y| {
        let ink = fingers(x, y);
        let t = (0.1 * ((y - 14.5) / 4.0).clamp(0.0, 1.0)) as f32;
        std::array::from_fn(|c| {
            if ink == PAGE {
                PAGE[c]
            } else {
                SKIN[c] + t * (PAGE[c] - SKIN[c])
            }
        })
    });
    let (map, _, faces, _) = found(made);
    assert_eq!(faces.color.len(), 2, "a hand on a page");
    for y in 16..19 {
        let y = f64::from(y);
        let page = length(&map, &faces, 0, Point::new(5.0, y), Point::new(18.0, y));
        assert_eq!(page, 0.0, "row {y}");
    }
}

/// The least shape is as long beside a large picture as beside a small one.
#[test]
fn the_least_shape_grows_with_the_picture() {
    let of = |w, h| crumb(w, h);
    assert_eq!(
        (of(64, 64), of(128, 300), of(400, 400), of(512, 2000)),
        (2, 2, 6, 8)
    );
}
