"""Jagged outlines: ours turn back and forth where the artist's run smoothly.

A hand draws a line in one sweep. An outline that follows the pixels instead comes out in teeth,
each a pixel or two long: close to the artist's, of the right colour, and at once seen as wrong.
`direction` averages over all outlines and hardly notices the few that do it.

* `jagged`      the length of our visible outlines that turn back and forth by more than `TURN`
                degrees within about `WIDTH`, where the artist has no line that runs the same way,
                in sides of the picture. The artists' own files read 0, but for 9 of the
                gate's 246 with some tiny real teeth (0.0001 on average).

Turning to one side only is a corner or a curve, however tight, and does not count: what counts is the
turning that cancels. Teeth too fine to be seen are smoothed away first (`SEE`), and an outline
counts only where it can be seen: with its shape on top on one side and not on the other, and a change
of colour across it. Not from the literature.
"""

from __future__ import annotations

import numpy as np

from inkvec_bench import design
from inkvec_bench.invented import NEAR, PX, SIDE, _flat, shapes

#: Points along an outline are this far apart, in 1/128 of the picture like all lengths here.
APART = 0.1
#: Outlines are smoothed this much first: a tooth finer than that is not seen.
SEE = 0.25
#: The stretch, as the sigma of a Gaussian, over which turning may cancel, ...
WIDTH = 1.0
#: ... and how much must, in degrees.
TURN = 40
#: Our outline is the artist's if theirs runs within `invented.NEAR` and as many degrees of it.
ALONG = 20
#: How far to either side it is read which shape is on top, and the colour: px of the drawing.
BESIDE, ACROSS = 1.6, 3.0
#: The least change of colour across an outline, grey levels.
STEP = 6
#: Outlines shorter than this are dots.
DOT = 2.0


def lines(svg: str) -> np.ndarray:
    """Every outline of the artist's file, covered or not, as points (x, y, angle)."""
    out = [np.empty((0, 3))]
    for e in design.parse(svg).elements:
        for s in e.subs:
            if not s.segs:
                continue
            p = _flat(s) * SIDE
            p = np.vstack([p, p[:1]]) if s.closed else p
            step = p[1:] - p[:-1]
            long = np.hypot(*step.T)
            n = np.minimum(np.ceil(long / (NEAR / 5)), 900).astype(int) + 1
            for a, d, m in zip(p[:-1][long > 1e-6], step[long > 1e-6], n[long > 1e-6]):
                at = a + d * np.linspace(0, 1, m)[:, None]
                out.append(np.column_stack([at, np.full(m, np.arctan2(d[1], d[0]))]))
    return np.concatenate(out).astype(np.float32)


def _teeth(p: np.ndarray, closed: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Points `APART` along the polygon `p`, the unit direction there, and which are in teeth."""
    from scipy.ndimage import gaussian_filter1d
    p = np.vstack([p, p[:1]]) if closed else p
    at = np.r_[0, np.cumsum(np.hypot(*(p[1:] - p[:-1]).T))]
    if at[-1] < DOT:
        return None
    n = int(at[-1] / APART)
    apart, mode = at[-1] / n, "wrap" if closed else "nearest"
    u = np.linspace(0, at[-1], n, endpoint=not closed)
    q = np.stack([np.interp(u, at, p[:, k]) for k in (0, 1)], 1)
    q = gaussian_filter1d(q, SEE / apart, axis=0, mode=mode)
    to = np.roll(q, -1, 0) - q if closed else np.diff(q, axis=0, append=2 * q[-1:] - q[-2:-1])
    angle = np.arctan2(to[:, 1], to[:, 0])
    turn = np.diff(angle, append=angle[:1] if closed else angle[-1:])
    turn = (turn + np.pi) % (2 * np.pi) - np.pi

    def around(x):
        return gaussian_filter1d(x, WIDTH / apart, mode=mode)
    # What cancels, summed over the stretch.
    lost = (around(np.abs(turn)) - np.abs(around(turn))) * WIDTH * np.sqrt(2 * np.pi) / apart
    return q, to / np.maximum(np.hypot(*to.T), 1e-9)[:, None], lost > np.radians(TURN)


def jagged(svg: str, ours8: np.ndarray, artist: np.ndarray, edges: tuple) -> float:
    """`jagged` (module documentation) of our file, `ours8` being its picture, `PX` on a side and
    8-bit RGB, `artist` the artist's `lines` and `edges` their picture's (`looks.edges`)."""
    doc = design.parse(svg)
    found = []
    for k, e in enumerate(doc.elements, 1):
        for s in e.subs:
            t = _teeth(_flat(s) * SIDE, s.closed) if s.segs else None
            if t is not None and t[2].any():
                q, along, teeth = t
                found.append(np.column_stack([q, along, np.full(len(q), k)])[teeth])
    if not found:
        return 0.0
    at = np.concatenate(found)
    q, along, own = at[:, :2], at[:, 2:4], at[:, 4]
    side = np.stack([-along[:, 1], along[:, 0]], 1)

    def read(of, off):
        x, y = np.clip((q * (PX / SIDE) + side * off).astype(int), 0, PX - 1).T
        return of[y, x]
    top = shapes(doc)
    seen = (read(top, BESIDE) == own) != (read(top, -BESIDE) == own)
    picture = ours8.astype(np.int16)
    seen &= np.abs(read(picture, ACROSS) - read(picture, -ACROSS)).max(1) >= STEP
    q, along = q[seen], along[seen]
    if not len(q):
        return 0.0
    # An edge's angle is the way its colour changes, across the line.
    theirs = np.concatenate([artist, np.column_stack([edges[0], np.asarray(edges[1]) + np.pi / 2])])
    own = np.ones(len(q), bool)
    if len(theirs):
        from scipy.spatial import cKDTree
        near = cKDTree(theirs[:, :2]).query_ball_point(q, NEAR)
        angle = np.arctan2(along[:, 1], along[:, 0])
        for i, j in enumerate(near):
            if j:
                off = np.abs((theirs[j, 2] - angle[i] + np.pi / 2) % np.pi - np.pi / 2)
                own[i] = off.min() >= np.radians(ALONG)
    return float(own.sum()) * APART / SIDE
