//! Tests of the repair: its parts against their formulas and against a file another program
//! wrote, and the whole on a drawing that was really resized and really saved.

use super::*;
use inkvec_sr::detect::Drawing;
use std::cell::RefCell;

/// A drawing with what resizing and saving hurt most: thin bars, a sharp point, colours that
/// touch.
const DRAWING: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 96 96">
<rect width="96" height="96" fill="#fff"/>
<circle cx="40" cy="38" r="30" fill="#2f6fd0"/>
<circle cx="40" cy="38" r="17" fill="#f7c945"/>
<path d="M56 90 72 40 89 90Z" fill="#c2293f"/>
<path d="M7 77H50V80H7ZM7 86H50V89H7Z" fill="#222"/>
</svg>"##;
/// Its side, in pixels.
const SIDE: usize = 96;
/// The drawing at that size, saved by libjpeg (Pillow 13: quality 80, colour at half size).
const SAVED: &[u8] = include_bytes!("drawing.jpg");

/// `svg` at `side` pixels a side, premultiplied, 0 to 255.
fn drawn(svg: &str, side: usize) -> Vec<[f64; 4]> {
    let cells = Drawing::parse(svg)
        .unwrap()
        .window((side, side), (0, 0), (side, side));
    cells.unwrap().iter().map(|c| c.map(f64::from)).collect()
}

/// A picture of whole levels.
fn picture(side: usize, px: &[[f64; 4]]) -> Rgba {
    let straight = |p: &[f64; 4]| {
        let a = p[3].round().clamp(0.0, 255.0);
        let level = |v: f64| (v / a.max(1.0) * 255.0).round().clamp(0.0, 255.0) as f32 / 255.0;
        [level(p[0]), level(p[1]), level(p[2]), a as f32 / 255.0]
    };
    Rgba {
        width: side,
        height: side,
        data: px.iter().flat_map(straight).collect(),
    }
}

/// The linear filter.
fn linear(x: f64) -> f64 {
    (1.0 - x.abs()).max(0.0)
}

/// Keys's cubic with `a = -1/2`.
fn cubic(x: f64) -> f64 {
    match x.abs() {
        x if x < 1.0 => (1.5 * x - 2.5) * x * x + 1.0,
        x if x < 2.0 => ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0,
        _ => 0.0,
    }
}

/// Lanczos over three pixels.
fn lanczos(x: f64) -> f64 {
    let sinc = |x: f64| {
        if x == 0.0 {
            1.0
        } else {
            (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x)
        }
    };
    if x.abs() < 3.0 {
        sinc(x) * sinc(x / 3.0)
    } else {
        0.0
    }
}

/// `big`, `times` as large a side, brought down to `side` by `filter`: down the columns and
/// across the rows, the weights brought to one where the picture ends.
fn resized(big: &[[f64; 4]], times: usize, side: usize, filter: fn(f64) -> f64) -> Vec<[f64; 4]> {
    let n = side * times;
    let weights: Vec<Vec<f64>> = (0..side)
        .map(|x| {
            let at = |t: usize| filter((t as f64 + 0.5) / times as f64 - (x as f64 + 0.5));
            let all: f64 = (0..n).map(at).sum();
            (0..n).map(|t| at(t) / all).collect()
        })
        .collect();
    let mut half = vec![[0.0; 4]; side * n];
    for (y, w) in weights.iter().enumerate() {
        for (t, w) in w.iter().enumerate().filter(|(_, w)| **w != 0.0) {
            for x in 0..n {
                for k in 0..4 {
                    half[y * n + x][k] += w * big[t * n + x][k];
                }
            }
        }
    }
    let mut out = vec![[0.0; 4]; side * side];
    for (p, out) in out.iter_mut().enumerate() {
        for (t, w) in weights[p % side].iter().enumerate() {
            for k in 0..4 {
                out[k] += w * half[p / side * n + t][k];
            }
        }
    }
    out
}

/// The drawing as another program would bring it down from eight times the size.
fn shrunk(svg: &str, filter: fn(f64) -> f64) -> Rgba {
    picture(SIDE, &resized(&drawn(svg, 8 * SIDE), 8, SIDE, filter))
}

/// The mean difference of two pictures, in levels.
fn apart(a: &Rgba, b: &Rgba) -> f64 {
    let sum: f64 = a
        .data
        .iter()
        .zip(&b.data)
        .map(|(a, b)| f64::from((a - b).abs()))
        .sum();
    255.0 * sum / a.data.len() as f64
}

/// The mean difference between a trace and the drawing, drawn four times as large.
fn off(svg: &str) -> f64 {
    let (a, b) = (drawn(svg, 4 * SIDE), drawn(DRAWING, 4 * SIDE));
    let sum: f64 = a
        .iter()
        .flatten()
        .zip(b.iter().flatten())
        .map(|(a, b)| (a - b).abs())
        .sum();
    sum / (4 * a.len()) as f64
}

/// How many shapes a trace has.
fn shapes(svg: &str) -> usize {
    ["<path", "<rect", "<circle", "<ellipse"]
        .iter()
        .map(|t| svg.matches(t).count())
        .sum()
}

#[test]
fn the_weights_are_what_the_formulas_give() {
    for (half, filter) in render::HALVES.iter().zip([linear, cubic, lanczos]) {
        for (t, w) in half.iter().enumerate() {
            let want = filter((t as f64 + 0.5) / 4.0);
            assert!((f64::from(*w) - want).abs() < 1e-6, "{t}: {w} for {want}");
        }
    }
}

/// The sampler leaves out what it can and works strip by strip and run by run: the result is
/// the plain sum of every sub-square under every filter all the same. (Upright
/// edges: the renderer places others a little differently when it draws a strip of them.)
#[test]
fn a_sampled_drawing_is_the_plain_sum() {
    const UPRIGHT: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 96 96">
<path d="M0 0H96V9H0Z" fill="#123"/>
<path d="M20.3 20.6H70.1V41.2H35V71.7H20.3Z" fill="#c2293f"/>
<path d="M60.8 96V83H71V57.4H88.2V44H96V96Z" fill="#2f6fd0" fill-opacity=".6"/>
<path d="M4 61.5H14V67H4Z" fill="#f7c945"/>
</svg>"##;
    let cells = drawn(UPRIGHT, 4 * SIDE);
    let all = render::sample(UPRIGHT, SIDE, SIDE).unwrap();
    let mean = resized(&cells, 4, SIDE, |x| f64::from(x.abs() < 0.5));
    let filters: [fn(f64) -> f64; FILTERS] = [linear, cubic, lanczos];
    for (f, filter) in filters.into_iter().enumerate() {
        let mut got: Vec<[f64; 4]> = all.exact.iter().map(|p| p.map(f64::from)).collect();
        for n in &all.near {
            for k in 0..4 {
                got[n.at][k] += f64::from(n.change[f][k]);
            }
        }
        for (p, (got, want)) in got.iter().zip(resized(&cells, 4, SIDE, filter)).enumerate() {
            for k in 0..4 {
                assert!(
                    (got[k] - want[k]).abs() < 0.05,
                    "filter {f}, pixel {p}: {got:?} for {want:?}"
                );
            }
        }
    }
    for (got, want) in all.exact.iter().zip(&mean) {
        assert!((0..4).all(|k| (f64::from(got[k]) - want[k]).abs() < 0.05));
    }
    // And it does leave out the flat parts.
    assert!(
        all.near.len() < SIDE * SIDE * 3 / 4,
        "{} pixels",
        all.near.len()
    );
}

/// The codec does to a picture what libjpeg and the tracer's own reader did. (Two real
/// decoders agree less well: 87 % of this file's values are the same in Pillow and here.)
#[test]
fn the_codec_repeats_what_a_real_one_did() {
    let codec = Codec::read(SAVED).unwrap();
    assert_eq!(codec.size(), (SIDE, SIDE));
    let before: Vec<[f32; 3]> = drawn(DRAWING, SIDE)
        .iter()
        .map(|p| [p[0], p[1], p[2]].map(|v| v as f32))
        .collect();
    let opened = inkvec_trace::decode_image(SAVED).unwrap();
    let mut far = [0usize; 4];
    for (got, want) in codec.pass(&before).iter().zip(opened.data.chunks_exact(4)) {
        for k in 0..3 {
            far[((got[k] - 255.0 * want[k]).abs().round() as usize).min(3)] += 1;
        }
    }
    // None, one, two or more levels apart. More is a coefficient rounded the other way.
    let of = |n: usize| n as f64 / (3 * SIDE * SIDE) as f64;
    assert!(of(far[0]) > 0.9 && of(far[3]) < 0.01, "{far:?}");
    // What the file does not say, or says of another picture, is not guessed.
    // Saved at the quality that the limits for a codec's colours were measured at.
    assert_eq!(codec.colour_step(), 1.0);
    assert_eq!(Codec::read(&SAVED[..200]), None);
    assert_eq!(Codec::read(b"\x89PNG\r\n\x1a\n"), None);
}

/// The same codec is read off a JPEG's pixels as out of its file, and nothing is read off
/// pixels that no codec has rounded: not a clean drawing, not a resized one, not one whose
/// blocks have been moved, not one with transparency, not one colour all over.
#[test]
fn a_jpegs_pixels_tell_how_it_was_saved() {
    let saved = inkvec_trace::decode_image(SAVED).unwrap();
    assert_eq!(Codec::seen_in(&saved), Codec::read(SAVED));

    let moved = Rgba {
        data: (0..SIDE * (SIDE - 3))
            .flat_map(|i| {
                let p = 4 * (i / (SIDE - 3) * SIDE + i % (SIDE - 3) + 3);
                saved.data[p..p + 4].to_vec()
            })
            .collect(),
        width: SIDE - 3,
        height: SIDE,
    };
    let mut glass = saved.clone();
    glass.data[3] = 0.5;
    let flat = picture(SIDE, &vec![[0.3, 0.4, 0.5, 1.0]; SIDE * SIDE]);
    let clean = picture(SIDE, &drawn(DRAWING, SIDE));
    let others = [clean, shrunk(DRAWING, lanczos), moved, glass, flat];
    for (i, other) in others.iter().enumerate() {
        assert_eq!(Codec::seen_in(other), None, "picture {i}");
    }
}

/// With the drawing itself in place of a trace, every filter is found and taken out.
#[test]
fn a_resized_drawing_comes_back() {
    let exact = picture(SIDE, &drawn(DRAWING, SIDE));
    for (name, filter) in [
        ("linear", linear as fn(f64) -> f64),
        ("cubic", cubic),
        ("Lanczos", lanczos),
    ] {
        let img = shrunk(DRAWING, filter);
        let modes = RefCell::new(Vec::new());
        let trace = |_: Rgba, args: &Args| {
            modes.borrow_mut().push(args.mode);
            Ok::<_, ()>(DRAWING.to_string())
        };
        let out = undone(&img, &Args::default(), |_, a| a, trace, |s| s).unwrap();
        let Outcome::Repaired(back, args, _) = out else {
            panic!("{name}: not repaired");
        };
        assert_eq!(
            *modes.borrow(),
            [TraceMode::Fast, TraceMode::Quality],
            "{name}"
        );
        assert!(
            args.exact_pixels == Exact::Yes && !args.undone,
            "that is for a JPEG"
        );
        let (was, is) = (apart(&img, &exact), apart(&back, &exact));
        assert!(is < 0.25 * was && is < 0.3, "{name}: {was} to {is} levels");
    }
}

/// A picture as a renderer makes it is not even traced for this; and where its edges look
/// wide for another reason, or the drawing says nothing, it is still left as it came.
#[test]
fn what_was_not_done_is_not_undone() {
    let exact = picture(SIDE, &drawn(DRAWING, SIDE));
    let none = |_: Rgba, _: &Args| -> Result<String, ()> { panic!("traced") };
    let args = Args::default();
    let out = undone(&exact, &args, |_, a| a, none, |s| s);
    assert!(matches!(out, Ok(Outcome::AsItCame { exact: Exact::Yes })));
    assert!(matches!(look(&exact, DRAWING, None), Look::Exact));

    // A page without the drawing: every pixel of the picture disagrees with it.
    let page = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 96 96"><path fill="#fff" d="M0 0h96v96H0z"/></svg>"##;
    let img = shrunk(DRAWING, lanczos);
    assert!(matches!(look(&img, page, None), Look::Unclear));
    let blank = |_: Rgba, _: &Args| Ok::<_, ()>(page.to_string());
    let out = undone(&img, &args, |_, a| a, blank, |s| s).unwrap();
    let perhaps = Exact::Perhaps;
    assert!(
        matches!(out, Outcome::AsItCame { exact } if exact == perhaps),
        "a small picture is read once more, for shapes finer than a pixel"
    );
    let row = |r: &[[f32; 4]]| [r, r].concat();
    let rows: Vec<_> = (img.data.as_chunks::<4>().0.chunks(SIDE))
        .flat_map(row)
        .collect();
    let four = Rgba {
        width: 2 * SIDE,
        height: 2 * SIDE,
        data: [&rows[..], &rows[..]].concat().into_flattened(),
    };
    let out = undone(&four, &args, |_, a| a, blank, |s| s).unwrap();
    assert!(
        matches!(out, Outcome::Traced(_)),
        "a larger one is not: the full trace is used, not made again"
    );
}

/// Every edge is as wide as what was done to it. Pixels left out are not undone, for nothing
/// brings them back, but neither is such a picture taken for a render.
#[test]
fn edges_are_as_wide_as_the_filter() {
    let exact = Edges::of(&picture(SIDE, &drawn(DRAWING, SIDE)));
    let wide = [linear, cubic, lanczos].map(|f| Edges::of(&shrunk(DRAWING, f)).wide);
    assert!(
        exact.wide < 0.1 && wide.iter().all(|w| *w > 0.9),
        "{} {wide:?}",
        exact.wide
    );

    let big = drawn(DRAWING, 4 * SIDE);
    let some: Vec<[f64; 4]> = (0..SIDE * SIDE)
        .map(|p| big[(4 * (p / SIDE) + 2) * 4 * SIDE + 4 * (p % SIDE) + 2])
        .collect();
    let jagged = picture(SIDE, &some);
    let bare = Edges::of(&jagged).bare;
    assert!(
        exact.bare <= BARE && bare > 5.0 * BARE,
        "{} {bare}",
        exact.bare
    );
    let trace = |_: Rgba, _: &Args| Ok::<_, ()>(DRAWING.to_string());
    let out = undone(&jagged, &Args::default(), |_, a| a, trace, |s| s).unwrap();
    assert!(matches!(out, Outcome::AsItCame { exact: Exact::No }));
}

/// The solver of small systems finds the best point of the triangle: no point of a fine grid
/// is better.
#[test]
fn bounded_amounts_are_the_best_ones() {
    let mut seed = 7u64;
    let mut r = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 40) as f64 / (1u64 << 24) as f64 * 2.0 - 1.0
    };
    for _ in 0..200 {
        let rows: [[f64; FILTERS]; 4] = std::array::from_fn(|_| std::array::from_fn(|_| r()));
        let a: [[f64; FILTERS]; FILTERS] = std::array::from_fn(|i| {
            std::array::from_fn(|j| rows.iter().map(|x| x[i] * x[j]).sum())
        });
        let b: Amounts = std::array::from_fn(|_| 2.0 * r());
        let cost = |v: &Amounts| -> f64 {
            (0..FILTERS)
                .map(|i| {
                    0.5 * v[i] * (0..FILTERS).map(|j| a[i][j] * v[j]).sum::<f64>() - b[i] * v[i]
                })
                .sum()
        };
        let got = bounded(&a, &b);
        assert!(
            got.iter().all(|v| *v >= -1e-9) && got.iter().sum::<f64>() < 1.0 + 1e-6,
            "{got:?}"
        );
        for i in 0..=20 {
            for j in 0..=20 - i {
                for k in 0..=20 - i - j {
                    let v = [i, j, k].map(|v| f64::from(v) / 20.0);
                    assert!(cost(&got) <= cost(&v) + 1e-6, "{got:?} against {v:?}");
                }
            }
        }
    }
}

/// The real thing, and what it is for. Traced as they come, the resized drawing and the saved
/// one bring along what the filter and the codec left beside the edges: 8 shapes each
/// for the drawing's 5. Undone first, they trace like the drawing itself.
#[test]
fn a_resized_and_a_saved_drawing_trace_like_the_exact_one() {
    // Shapes, bytes, and how far from the drawing it is.
    let trace = |img: &Rgba, args: &Args| {
        let svg = crate::trace_image(img.clone(), args).unwrap().svg;
        (shapes(&svg), svg.len(), off(&svg))
    };
    let args = Args {
        quiet: true,
        ..Args::default()
    };
    let as_it_came = Args {
        no_undo: true,
        ..args.clone()
    };
    let exact = picture(SIDE, &drawn(DRAWING, SIDE));
    let (drawn, bytes, _) = trace(&exact, &args);
    assert_eq!(drawn, 5);

    let small = shrunk(DRAWING, lanczos);
    let (was, is) = (trace(&small, &as_it_came), trace(&small, &args));
    assert!(was.0 > drawn && was.1 > 2 * bytes, "{was:?}");
    assert!(
        is.0 == drawn && is.1 < bytes + bytes / 10 && is.2 < 0.1 * was.2,
        "{was:?} to {is:?}"
    );

    let saved = inkvec_trace::decode_image(SAVED).unwrap();
    let of = |args: &Args| crate::resolve_lossy(args, || Some(SAVED.to_vec()));
    let (was, is) = (trace(&saved, &of(&as_it_came)), trace(&saved, &of(&args)));
    // Its file need not say that it was a JPEG.
    assert_eq!(is, trace(&saved, &args));
    assert!(was.0 > drawn && was.1 > 3 * bytes, "{was:?}");
    assert!(
        is.0 <= drawn + 1 && is.1 < 2 * bytes && is.2 < 0.4 * was.2,
        "{was:?} to {is:?}"
    );
}

/// A hand whose fingers are 0.4 px apart: every pixel there is more hand than page, and by
/// their labels alone it is a mitten. Neither as a renderer draws it nor brought down from
/// eight times the size does the drawing lose the gap.
#[test]
fn two_fingers_stay_two() {
    const HAND: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 96 96">
<rect width="96" height="96" fill="#fff"/>
<path d="M20.3 14.2H47.6V62H48V14.2H75.4V81.7H20.3Z" fill="#f5c600"/>
</svg>"##;
    // The page between the fingers in a row, in pixels, from the blue that the hand lacks.
    let gap = |svg: &str, row: usize| {
        const K: usize = 8;
        let line = &drawn(svg, K * SIDE)[(K * row + K / 2) * K * SIDE..][44 * K..52 * K];
        line.iter().map(|c| c[2] / 255.0).sum::<f64>() / K as f64
    };
    let args = Args::default();
    for img in [picture(SIDE, &drawn(HAND, SIDE)), shrunk(HAND, cubic)] {
        let svg = crate::trace_image(img, &args).unwrap().svg;
        for row in [20, 40, 60] {
            assert!(
                (gap(&svg, row) - 0.4).abs() < 0.1,
                "row {row}: {} px\n{svg}",
                gap(&svg, row)
            );
        }
        assert!(gap(&svg, 64) < 0.01, "the palm is whole\n{svg}");
    }
}

/// A step the quick trace made up in a shading leaves no trace; an edge that is there keeps the
/// drawing's sharp side.
#[test]
fn a_step_that_the_picture_does_not_show_is_not_drawn_into_it() {
    let (w, h) = (40, 12);
    let grey = |v: f32| -> Px { [v, v, v, 255.0] };
    let row =
        |f: &dyn Fn(usize) -> f32| -> Vec<Px> { (0..w * h).map(|i| grey(f(i % w))).collect() };
    // A shading from 100 to 139, drawn as two halves with a step of 20 between them.
    let shading = row(&|x| 100.0 + x as f32);
    let halves = row(&|x| if x < 20 { 110.0 } else { 130.0 });
    let got = without_steps_unseen(&shading, &halves, (w, h));
    let step = |a: &[Px]| (1..w).map(|x| a[x][0] - a[x - 1][0]).fold(0.0, f32::max);
    assert!(step(&got) < 3.0, "a step of {} is left", step(&got));
    // The same step in the picture, blurred a little by the codec.
    let blurred = row(&|x| match x {
        0..19 => 110.0,
        19 => 114.0,
        20 => 126.0,
        _ => 130.0,
    });
    assert_eq!(without_steps_unseen(&blurred, &halves, (w, h)), halves);
}

/// Of 3 by 2 blocks, the last of each row cut short, one is off by two levels, one by half a level
/// and one in a single pixel.
#[test]
fn blocks_count_as_unlike_from_a_level_on() {
    let (w, h) = (20, 16);
    let a = vec![[100.0, 50.0, 25.0, 255.0]; w * h];
    let mut b = vec![[100.0f32, 50.0, 25.0]; w * h];
    for (i, c) in b.iter_mut().enumerate() {
        match (i % w / 8, i / w / 8) {
            (2, 1) => *c = c.map(|v| v + 2.0),
            (0, 0) => *c = c.map(|v| v - 0.5),
            _ => {}
        }
    }
    b[8] = [103.0, 50.0, 25.0];
    assert!((unlike(&a, &b, (w, h)) - 1.0 / 6.0).abs() < 1e-12);
}

/// A second repair is for a drawing with much shading, or many flat shapes.
#[test]
fn few_shapes_are_not_worth_a_second_repair() {
    let shapes = |n: usize| "<path d=\"M0 0\"/>".repeat(n);
    let shaded = |n: usize| "<linearGradient id=\"g\"/>".repeat(n) + &shapes(40);
    assert!(!worth_more(&shapes(SHAPES - 1)) && worth_more(&shapes(SHAPES)));
    assert!(!worth_more(&shaded(1)) && !worth_more(&shaded(SHADINGS - 1)));
    assert!(worth_more(&shaded(SHADINGS)));
}
