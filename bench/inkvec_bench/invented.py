"""Invented outlines: edges of our shapes where the artist drew none.

A soft shading can be copied from the pixels with rings, shards and specks of flat colour. The
colours are then right and the picture close, but nobody would draw it so. The steps between such
patches are a few grey levels, which `looks` takes for invisible, and a patch more makes dE00
better: `noto-emoji/emoji_u1f6c0_1f3ff` came back with its soap bubbles in ragged rings, and every
measure of the picture had improved.

So this looks at the shapes, not at the picture. Every element of our file is drawn in a colour of
its own, and the outlines left to see are looked up among the artist's: the outlines of every
element of theirs, covered or not, and the sharp edges of their picture, which also show their clips
and masks. Where their picture only fades, however fast, there is no outline.

* `invented`    the length of our visible outlines that lie further than `NEAR` from all of these,
                in sides of the picture. 0 for the artist's own file.

A faint step counts as much as a strong one, down to `STEP` grey levels. Below that nothing is
there to see: two strokes of one colour that cross, or the rim of a glow that fades to nothing. Not
from the literature.
"""

from __future__ import annotations

import numpy as np

from inkvec_bench import design, render

#: The picture's side, in the unit lengths are in here, as in `looks`.
SIDE = 128
#: An outline of ours this close to one of the artist's is that one. As far as `looks` goes.
NEAR = 0.75
#: Size of the drawing in which the shapes are told apart, px.
PX = 1024
#: How far to either side of an outline its two colours are read, px of that drawing.
ACROSS = 3
#: The least change of colour across an outline, grey levels.
STEP = 3
#: The artist's picture has a sharp edge where it changes by more than `SHARP` grey levels over two
#: px, and by at least `WHOLE` of what it changes over `WIDE` px: a ramp spreads its change evenly.
SHARP, WHOLE, WIDE = 6, 0.6, 12


def _flat(sub: design.Sub) -> np.ndarray:
    """The outline as a polygon, with a point every two units or so of a curve."""
    pts = [sub.segs[0].p0]
    for s in sub.segs:
        p = np.asarray(s.pts, np.float64)
        n = 1 if s.kind == "L" else int(np.clip(np.hypot(*(p[1:] - p[:-1]).T).sum() * SIDE / 2, 4, 64))
        if s.kind == "A":
            _, _, rx, ry, _, start, sweep = s.arc
            n = int(np.clip(abs(sweep) * max(rx, ry) * SIDE / 2, 6, 128))
            pts += [design._arc_point(s.arc, start + sweep * i / n) for i in range(1, n + 1)]
            continue
        # De Casteljau, for a line, a quadratic and a cubic alike.
        t = np.linspace(1 / n, 1, n)[:, None]
        at = [np.broadcast_to(q, (n, 2)) for q in p]
        while len(at) > 1:
            at = [a + t * (b - a) for a, b in zip(at, at[1:])]
        pts += [tuple(q) for q in at[0]]
    return np.asarray(pts, dtype=np.float64)


def shapes(doc: design.Doc) -> np.ndarray:
    """Per pixel of a `PX` drawing of the file, which of its elements is on top: 0 for none."""
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1 1" width="{PX}" height="{PX}" '
           'shape-rendering="crispEdges">']
    for k, e in enumerate(doc.elements, 1):
        d = "".join("M" + "L".join(f"{x:.5f} {y:.5f}" for x, y in _flat(s))
                    + ("Z" if s.closed else "") for s in e.subs if s.segs)
        own = f"#{k:06x}"
        rule = ' fill-rule="evenodd"' if e.evenodd else ""
        out.append(f'<path d="{d}" fill="{own if e.filled else "none"}"{rule}'
                   + (f' stroke="{own}" stroke-width="{e.stroke_width:.6f}"' if e.stroked else "")
                   + "/>")
    rgba = render.pixels("".join(out) + "</svg>", PX, PX).astype(np.uint32)
    return rgba[..., 0] << 16 | rgba[..., 1] << 8 | rgba[..., 2]


def _borders(of: np.ndarray, picture: np.ndarray | None = None) -> np.ndarray:
    """The points between neighbouring pixels of different elements, (x, y). With `picture`, as
    many 8-bit RGB pixels, only those where its colour changes by `STEP` from `ACROSS` px on one
    side to the other."""
    y, x = np.nonzero(of[:, 1:] != of[:, :-1])
    v, u = np.nonzero(of[1:] != of[:-1])
    if picture is not None:
        def two(at):
            return np.maximum(at - ACROSS + 1, 0), np.minimum(at + ACROSS, PX - 1)
        (a, b), (c, d) = two(x), two(v)
        p = picture.astype(np.int16)
        seen = [np.abs(m - n).max(1) >= STEP for m, n in ((p[y, a], p[y, b]), (p[c, u], p[d, u]))]
        y, x, v, u = y[seen[0]], x[seen[0]], v[seen[1]], u[seen[1]]
    return np.concatenate([np.stack([x + 1.0, y + 0.5], 1), np.stack([u + 0.5, v + 1.0], 1)]) \
        * (SIDE / PX)


def _sharp(picture: np.ndarray) -> np.ndarray:
    """The points, (x, y), at which a `PX` picture, 8-bit RGB, has a sharp edge."""
    out = []
    for axis in (0, 1):
        a = np.moveaxis(picture.astype(np.int16), axis, 0)
        m = WIDE // 2
        near = np.abs(a[m + 1:PX - m + 1] - a[m - 1:PX - m - 1]).max(-1)
        far = np.abs(a[2 * m:] - a[:-2 * m]).max(-1)[:len(near)]
        i, j = np.nonzero((near > SHARP) & (near >= WHOLE * far))
        i, j = i + m + 0.5, j + 0.5
        out.append(np.stack([j, i] if axis == 0 else [i, j], 1))
    return np.concatenate(out) * (SIDE / PX)


def drawn(svg: str, picture: np.ndarray) -> np.ndarray:
    """Where the artist's file has an outline, as points: of any element of it, and the sharp edges
    of its `picture`, `PX` on a side and 8-bit RGB."""
    doc = design.parse(svg)
    at = [_sharp(picture), _borders(shapes(doc))]
    for e in doc.elements:
        for s in e.subs:
            if not s.segs:
                continue
            p = _flat(s) * SIDE
            long = np.hypot(*(p[1:] - p[:-1]).T)
            # Points a third of `NEAR` apart.
            n = np.minimum(np.ceil(long / (NEAR / 3)), 4 * SIDE).astype(int) + 1
            at += [a + (b - a) * np.linspace(0, 1, m)[:, None] for a, b, m in zip(p, p[1:], n)]
    return np.concatenate(at).astype(np.float32)


def invented(svg: str, ours8: np.ndarray, artist: np.ndarray) -> float:
    """`invented` (module documentation) of our file, `ours8` being its picture, `PX` on a side and
    8-bit RGB, and `artist` the artist's `drawn`."""
    from scipy.spatial import cKDTree
    at = _borders(shapes(design.parse(svg)), ours8)
    # The picture's own frame is no outline.
    at = at[((at > NEAR) & (at < SIDE - NEAR)).all(1)]
    if not len(at):
        return 0.0
    if len(artist):
        far = cKDTree(artist).query(at, distance_upper_bound=NEAR)[0]
        at = at[np.isinf(far)]
    # A line crosses rows and columns 4 / pi times its length, over all directions.
    return float(len(at)) * np.pi / 4 / PX
