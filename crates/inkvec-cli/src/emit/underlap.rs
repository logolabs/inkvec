//! Stage 8 of the emitter: the document as [`crate::seams`] reads it. Split from `emit.rs`,
//! whose private types it reads.

use super::*;

/// The colour a face shows on average: the ground under a recovered layer, its flat fill,
/// the mean of a gradient's two end stops, or its palette ink. sRGB 0..1.
fn mean_ink(doc: &ColorDoc, base_of: &[Option<[f32; 3]>], i: usize) -> Option<[f32; 3]> {
    if let Some(b) = base_of.get(i).copied().flatten() {
        return Some(b);
    }
    match doc.fill_fits.get(i).map(|f| f.model.base()) {
        Some(gradient::FillModel::Flat(c)) => Some(*c),
        Some(gradient::FillModel::Linear { c0, c1, .. })
        | Some(gradient::FillModel::Radial { c0, c1, .. }) => Some([
            0.5 * (c0[0] + c1[0]),
            0.5 * (c0[1] + c1[1]),
            0.5 * (c0[2] + c1[2]),
        ]),
        // A base is never glazed.
        Some(gradient::FillModel::Glazed { .. }) => None,
        None => doc
            .face_color
            .get(i)
            .and_then(|&ci| doc.pal.rgb.get(ci))
            .copied(),
    }
}

/// Stage 8: the edges to move so side-by-side faces reach under each other, or `None`
/// when the underlap is switched off or nothing moves.
///
/// `painted` is the paint rank of every face the first writing pass wrote. A face may
/// reach under a neighbour (be the *lower* face) when its outline is written from its own
/// rings -- not a symbol or a stroke. It may be reached under (be
/// the *upper* face) only when it paints opaque everywhere: no opacity attribute, no fade,
/// no alpha ramp. A pair where one is already painted whole beneath the other (an
/// ancestor in the stack) cannot seam and is skipped.
///
/// The seam between faces `v` and `u` shows a quarter of the ground `g` under the pair in
/// place of their mix, so its strength is judged by the RGB distance
/// `|g - (c_v + c_u)/2|` (Euclidean, channels 0..1), where `g` is the mean ink of their
/// nearest common painted ancestor. Two faces with nothing painted under them seam against
/// the page, which may be anything, and count as full contrast (1.0).
pub(super) fn seam_overrides(
    doc: &ColorDoc,
    nest: &Nesting,
    stack: &Stacking,
    paint: &Paint,
    writer: &Writer,
    painted: &[(usize, usize)],
) -> Option<seams::Overrides> {
    let moved = seam_faces(doc, nest, stack, paint, writer, painted, |faces| {
        seams::underlap(faces, writer.underlap)
    });
    (!moved.is_empty()).then_some(moved)
}

/// The harmonized faces that keep the consensus: those with no neighbour to reach under. A
/// consensus is up to a tenth of a pixel off the outline a neighbour was drawn against, and reaches
/// under nothing. So of two people in one shirt each keeps the outline that meets the trousers, or
/// the page shows between the two (`twemoji/1f468-1f3fb-200d-1f91d-200d-1f468-1f3fd`).
pub(super) fn alone(
    doc: &ColorDoc,
    nest: &Nesting,
    stack: &Stacking,
    paint: &Paint,
    writer: &Writer,
    painted: &[(usize, usize)],
) -> HashMap<usize, String> {
    let mut alone = writer.harmonized_d.clone();
    if !alone.is_empty() {
        let moved = seam_overrides(doc, nest, stack, paint, writer, painted).unwrap_or_default();
        moved.keys().for_each(|(f, _)| drop(alone.remove(f)));
    }
    alone
}

/// The document as [`crate::seams`] reads it, handed to `use_it`: see [`seam_overrides`].
pub(super) fn seam_faces<R>(
    doc: &ColorDoc,
    nest: &Nesting,
    stack: &Stacking,
    paint: &Paint,
    writer: &Writer,
    painted: &[(usize, usize)],
    use_it: impl FnOnce(&seams::Faces) -> R,
) -> R {
    let n = doc.order.len();
    let (parent, dropped) = (&nest.parent, &stack.dropped);
    let surviving = |i: usize| surviving_parent(parent, dropped, i);
    let mut z = vec![None; n];
    for &(f, rank) in painted {
        z[f] = Some(rank);
    }
    let lower_ok: Vec<bool> = (0..n)
        .map(|i| {
            z[i].is_some()
                && !writer.symbol_use.contains_key(&i)
                && !writer.strokes.contains_key(&i)
                && !writer.completed.contains_key(&i)
                && !doc.ribbons.elements.contains_key(&i)
        })
        .collect();
    let upper_ok: Vec<bool> = (0..n)
        .map(|i| {
            z[i].is_some()
                && paint.opac[i].is_empty()
                && doc.fades.get(i).is_none_or(|f| f.is_none())
                && doc.alpha_ramps.get(i).is_none_or(|r| r.is_none())
        })
        .collect();
    // Already painted whole beneath: an ancestor in the stack.
    let under = |v: usize, u: usize| -> bool {
        let mut k = u;
        while let Some(p) = surviving(k) {
            if p == v {
                return true;
            }
            k = p;
        }
        false
    };
    let ink = |i: usize| mean_ink(doc, &paint.base_of, i);
    let contrast = |v: usize, u: usize| -> f32 {
        let mut up = Vec::new();
        let mut k = v;
        while let Some(p) = surviving(k) {
            up.push(p);
            k = p;
        }
        let mut k = u;
        let ground = loop {
            match surviving(k) {
                Some(p) if up.contains(&p) => break Some(p),
                Some(p) => k = p,
                None => break None,
            }
        };
        match (ground.and_then(ink), ink(v), ink(u)) {
            (Some(g), Some(a), Some(b)) => {
                let d: f32 = (0..3)
                    .map(|c| (g[c] - 0.5 * (a[c] + b[c])).powi(2))
                    .sum::<f32>()
                    .sqrt();
                d
            }
            _ => 1.0,
        }
    };
    use_it(&seams::Faces {
        order: doc.order,
        fitted: doc.fitted,
        pts: &nest.pts,
        drawn: &nest.outer,
        outer: &nest.outer,
        z: &z,
        lower_ok: &lower_ok,
        upper_ok: &upper_ok,
        holes: &stack.holes,
        middle: &|i| doc.ribbons.shapes.get(&i).map(|s| 0.5 * s.width),
        contrast: &contrast,
        under: &under,
    })
}
