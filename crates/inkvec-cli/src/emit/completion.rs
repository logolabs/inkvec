//! Stage 7b of the emitter: faces completed behind what is painted over them
//! ([`crate::layers`]), with the writer's paint ranks and the gate's count of what each
//! face is written as now. Split from `emit.rs`, whose private types it reads.

use super::*;
use crate::layers::order::{settle, Tree};

/// The top-level faces, and per face those nested directly in it, each back to front.
pub(super) type PaintOrder = (Vec<usize>, Vec<Vec<usize>>);

/// What the stage did.
#[derive(Default)]
pub(super) struct Layered {
    /// The faces it completed.
    pub(super) completed: HashMap<usize, crate::layers::Completion>,
    /// The order to paint in, where it is not the one given.
    pub(super) order: Option<PaintOrder>,
}

/// Stage 7b: each face completed behind what is painted over it ([`crate::layers`]), and the
/// faces side by side in the order that makes the whole cheapest ([`crate::layers::order`]),
/// from the one the first writing pass recorded in `painted`.
///
/// What covers: every painted face that paints opaque everywhere (no opacity attribute, no
/// fade, no alpha ramp), and the strokes of [`crate::ribbons`], which go on top of
/// everything; a face written as strokes is not a face here. What may be completed: such a
/// face written from its own rings (not a harmonized consensus, a symbol or an annulus
/// stroke) with nothing punched out of it. What a face costs without a completion is the
/// gate's count of the element it is written as, its underlap included.
pub(super) fn complete_layers(
    doc: &ColorDoc,
    nest: &Nesting,
    stack: &Stacking,
    paint: &Paint,
    writer: &Writer,
    roots: &[usize],
    painted: &[(usize, usize)],
) -> Layered {
    let n = doc.order.len();
    let filled: Vec<bool> = {
        let mut out = vec![false; n];
        for &(f, _) in painted {
            if f < n && !doc.ribbons.elements.contains_key(&f) {
                out[f] = true;
            }
        }
        out
    };
    let covers: Vec<bool> = (0..n)
        .map(|i| {
            filled[i]
                && paint.opac[i].is_empty()
                && doc.fades.get(i).is_none_or(|f| f.is_none())
                && doc.alpha_ramps.get(i).is_none_or(|r| r.is_none())
        })
        .collect();
    let candidate: Vec<bool> = (0..n)
        .map(|i| {
            covers[i]
                && stack.holes[i].is_empty()
                && !writer.harmonized_d.contains_key(&i)
                && !writer.symbol_use.contains_key(&i)
                && !writer.strokes.contains_key(&i)
        })
        .collect();
    let written = |i: usize, lap: &seams::Overrides| -> f64 {
        match writer.face_element(i, lap) {
            Some((Element::Path(d), _)) => crate::layers::gate_count(&d),
            Some((Element::Ready(el), _)) => element_count(&el),
            None => 0.0,
        }
    };
    let strokes: Vec<crate::layers::StrokeShape> = doc.ribbons.shapes.values().cloned().collect();
    let stroke_faces: Vec<usize> = doc.ribbons.shapes.keys().copied().collect();
    let reach = seams::underlap_width();
    seam_faces(doc, nest, stack, paint, writer, painted, |faces| {
        let underlap = (reach > 0.0).then(|| seams::Underlap::new(faces, reach));
        let lap = |f: usize, above: &[usize]| -> seams::Overrides {
            let over = |u: usize| above.contains(&u) || doc.ribbons.elements.contains_key(&u);
            underlap
                .as_ref()
                .map_or_else(Default::default, |l| l.face(f, &over))
        };
        let inp = crate::layers::Input {
            order: doc.order,
            fitted: doc.fitted,
            prims: doc.prims,
            outer: &nest.outer,
            holes: &stack.holes,
            painted: &filled,
            covers: &covers,
            candidate: &candidate,
            written: &written,
            lap: &lap,
            strokes: &strokes,
            stroke_faces: &stroke_faces,
            canvas: Some((-0.5, -0.5, doc.w as f64 - 0.5, doc.h as f64 - 0.5)),
            decimals: writer.decimals,
        };
        let stage = crate::layers::Stage::new(&inp);
        let mut tree = Tree {
            lists: (writer.children.iter().map(Vec::as_slice))
                .chain([roots])
                .map(|list| writer.elements(list, &seams::Overrides::new()))
                .collect(),
            ground: (0..n).map(|f| stage.holds_a_corner(f)).collect(),
        };
        let cost = |f: usize, above: &[usize]| stage.drawn(f, above).cost;
        let moved = order_on() && settle(&mut tree, &stage.around, &cost);
        let (completed, tried) = crate::layers::complete_report(&stage, &tree.ranks());
        report(writer, &completed, &tried);
        let order = moved.then(|| {
            let mut lists: Vec<Vec<usize>> = tree.lists.iter().map(|l| l.concat()).collect();
            (lists.pop().unwrap_or_default(), lists)
        });
        Layered { completed, order }
    })
}

/// Whether the paint order is searched: on, unless `INKVEC_PAINT_ORDER=0` (the A/B switch).
fn order_on() -> bool {
    inkvec_core::env::switch("INKVEC_PAINT_ORDER", true)
}

/// What the stage did, on standard error (`INKVEC_COMPLETION_DEBUG`).
fn report(writer: &Writer, done: &HashMap<usize, crate::layers::Completion>, tried: &[usize]) {
    let debug = inkvec_core::env::number("INKVEC_COMPLETION_DEBUG").unwrap_or(0.0);
    if debug != 0.0 {
        let (b, a): (f64, f64) = done
            .values()
            .map(|c| (c.before, c.after))
            .fold((0.0, 0.0), |s, c| (s.0 + c.0, s.1 + c.1));
        eprintln!(
            "layers: {} face(s) completed of {} tried, {b:.0} -> {a:.0} parameters",
            done.len(),
            tried.len()
        );
    }
    // `3`: one tab-separated line per tried face, for `bench/theory/amodal_eval.py`: the face,
    // completed or refused, the winning candidate, the ink, and the element before and after.
    if debug >= 3.0 {
        let element = |el: Option<(Element, bool)>| -> String {
            match el {
                Some((Element::Path(d), _)) => format!("<path d=\"{d}\"/>"),
                Some((Element::Ready(el), _)) => el,
                None => String::new(),
            }
        };
        for &f in tried {
            let before = element(writer.face_element(f, &seams::Overrides::new()));
            let (status, kind, after) = match done.get(&f) {
                Some(c) => {
                    let after = match &c.shape {
                        crate::layers::Shape::Prim(k) => {
                            primitive_element(k, "#000000", "", writer.decimals).unwrap_or_default()
                        }
                        crate::layers::Shape::Path(d) => format!("<path d=\"{d}\"/>"),
                    };
                    ("completed", c.kind.as_str(), after)
                }
                None => ("refused", "-", String::new()),
            };
            eprintln!(
                "completion\t{f}\t{status}\t{kind}\t{}\t{before}\t{after}",
                writer.fills[f]
            );
        }
    }
}

/// The gate's count of one finished element: a primitive's own (circle 3, ellipse 4,
/// rectangle 6), else the path data's.
fn element_count(el: &str) -> f64 {
    let t = el.trim_start();
    if t.starts_with("<circle") {
        3.0
    } else if t.starts_with("<ellipse") {
        4.0
    } else if t.starts_with("<rect") {
        6.0
    } else if let Some(s) = t.find(" d=\"") {
        let rest = &t[s + 4..];
        crate::layers::gate_count(&rest[..rest.find('"').unwrap_or(rest.len())])
    } else {
        0.0
    }
}
