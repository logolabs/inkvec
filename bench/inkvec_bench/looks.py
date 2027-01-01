"""Does it look like the same drawing? Visible flaws, read off the two pictures enlarged.

dE00 is an average over the picture. A finger that has melted into the next one, a crease that is
gone or a tip cut short changes a few dozen pixels by a few levels, and moves it by almost
nothing; a person sees it at once. This looks at the outlines instead. Both files are drawn large,
the edges of each picture are found, and each edge is looked up in the other picture.

* `flaws`       how many separate places look wrong: an outline of the artist's that ours lacks,
                one of ours the artist has not drawn, or one that runs `WRONG` degrees or more off
                the artist's direction. Edge points within `LINK` of each other are one place, and
                a place shorter than `LONG` is not counted.
* `direction`   the mean angle between an outline and the other picture's there, in degrees, over
                the length of both pictures' outlines. An outline that wobbles, or that is cut into
                straight pieces, runs in the wrong direction even where it is hardly out of place.

Lengths are in 1/128 of the picture's side, whatever the size of the traced raster: what a person
sees depends on how large a mistake is in the picture, not on how it was sampled. Both are 0 for
the artist's own file, and both are judged on the drawn picture, so a file built in another way
that looks the same scores the same.

Inspired by: J. Canny (1986), A computational approach to edge detection, IEEE PAMI 8(6):679-698,
doi:10.1109/TPAMI.1986.4767851 (edges at the maxima of a smoothed gradient, taken across it), and
S. Di Zenzo (1986), A note on the gradient of a multi-image, CVGIP 33(1):116-125,
doi:10.1016/0734-189X(86)90223-9 (one gradient for three channels). What is compared, and the
counting of places, are ours.
"""

from __future__ import annotations

import numpy as np

#: The picture's side, in the unit every length below is in.
SIDE = 128
#: The width of the smoothing before the gradient (at least one pixel of the halved picture).
SMOOTH = 0.35
#: The least change across an edge, grey levels.
SEEN = 12.0
#: An edge further than this from every edge of the other picture has lost its direction ...
REACH = 1.0
#: ... which then counts as this many degrees off.
LOST = 45.0
#: Of the other picture's edges, those this much further than the nearest also answer: at a corner,
#: and where two edges run side by side, the kindest of them counts.
NEAR = 0.35
#: An outline is missing where the other picture has no edge within this.
SAME = 0.75
#: An outline runs the wrong way from this many degrees on.
WRONG = 20.0
#: Edge points closer than this belong to one place.
LINK = 1.0
#: The shortest place that counts.
LONG = 1.5


def edges(rgb8: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The edge points of a square 8-bit RGB picture: where they are (x, y), the angle of the
    gradient in radians modulo pi, and the length of outline each stands for."""
    from scipy.ndimage import gaussian_filter1d
    a = rgb8.astype(np.float32)
    # Two by two: a quarter of the work, and nothing below reads finer than that.
    a = (a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2]) / 4
    n = a.shape[0]
    unit = n / SIDE
    sigma = max(1.0, SMOOTH * unit)
    for axis in (0, 1):
        a = gaussian_filter1d(a, sigma, axis=axis, mode="nearest", truncate=3)
    # The slope over two pixels alone would read a slanted outline up to 2 degrees off.
    gx, gy = np.zeros_like(a), np.zeros_like(a)
    gx[:, 2:-2] = (8 * (a[:, 3:-1] - a[:, 1:-3]) - (a[:, 4:] - a[:, :-4])) / 12
    gy[2:-2] = (8 * (a[3:-1] - a[1:-3]) - (a[4:] - a[:-4])) / 12
    xx, yy, xy = ((p * q).sum(-1) for p, q in ((gx, gx), (gy, gy), (gx, gy)))
    # A step of height h, smoothed, is steepest at h / (sigma * sqrt(2 pi)).
    least = SEEN / (sigma * 2.5066)
    y, x = np.nonzero(xx + yy > least * least)
    inside = (x > unit) & (x < n - 1 - unit) & (y > unit) & (y < n - 1 - unit)
    y, x = y[inside], x[inside]
    size = np.sqrt(xx + yy)
    angle = 0.5 * np.arctan2(2 * xy[y, x], xx[y, x] - yy[y, x])
    c, s = np.cos(angle), np.sin(angle)
    # One step along the gradient, to the next row or column. The points that pass below are those
    # within half a step of the outline, so there is one for every `far` pixels of it.
    far = np.maximum(np.abs(c), np.abs(s))
    dx, dy = c / far, s / far

    def at(px, py):
        x0, y0 = np.floor(px).astype(np.intp), np.floor(py).astype(np.intp)
        u, v = px - x0, py - y0
        x1, y1 = np.minimum(x0 + 1, n - 1), np.minimum(y0 + 1, n - 1)
        return ((size[y0, x0] * (1 - u) + size[y0, x1] * u) * (1 - v)
                + (size[y1, x0] * (1 - u) + size[y1, x1] * u) * v)

    here, ahead, behind = size[y, x], at(x + dx, y + dy), at(x - dx, y - dy)
    top = (here >= ahead) & (here > behind)
    # The outline itself is at the top of the parabola through the three.
    off = 0.5 * (ahead - behind)[top] / (2 * here - ahead - behind)[top]
    x, y = x[top] + off * dx[top], y[top] + off * dy[top]
    # Single precision, so that the artist's outlines read back from the gate's cache are the same.
    return tuple(p.astype(np.float32) for p in
                 (np.stack([x, y], 1) / unit, angle[top], far[top] / unit))


def _across(a, b) -> tuple[np.ndarray, np.ndarray]:
    """Per edge point of `a`: how far the nearest edge point of `b` is, and the angle between the
    two outlines there, in degrees."""
    from scipy.spatial import cKDTree
    if len(b[0]) == 0:
        return np.full(len(a[0]), np.inf), np.full(len(a[0]), LOST)
    dist, j = cKDTree(b[0]).query(a[0], k=16, distance_upper_bound=REACH + NEAR)
    turn = np.abs(b[1][np.minimum(j, len(b[0]) - 1)] - a[1][:, None]) % np.pi
    turn = np.degrees(np.minimum(turn, np.pi - turn))
    turn[~(dist <= dist[:, :1] + NEAR) | np.isinf(dist)] = np.inf
    return dist[:, 0], np.where(dist[:, 0] < REACH, turn.min(1), LOST)


def _places(at: np.ndarray, length: np.ndarray) -> list[tuple[float, float, float]]:
    """The separate places these edge points make, each as (length, x, y)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    n = len(at)
    if n == 0:
        return []
    i, j = cKDTree(at).query_pairs(LINK, output_type="ndarray").T
    _, place = connected_components(coo_matrix((np.ones(len(i), np.int8), (i, j)), (n, n)),
                                    directed=False)
    total = np.bincount(place, length)
    x, y = (np.bincount(place, length * at[:, k]) / total for k in (0, 1))
    return [(float(t), float(p), float(q)) for t, p, q in zip(total, x, y) if t >= LONG]


def places(ours, artist) -> dict[str, list[tuple[float, float, float]]]:
    """Every flaw by kind, `missing`, `wrong` and `added`, as (length, x, y), from the `edges` of
    the two pictures."""
    if not len(artist[0]) and not len(ours[0]):
        return {"missing": [], "wrong": [], "added": []}
    dist, turn = _across(artist, ours)
    gone = dist > SAME
    wrong = ~gone & (turn > WRONG)
    extra = _across(ours, artist)[0] > SAME
    return {"missing": _places(artist[0][gone], artist[2][gone]),
            "wrong": _places(artist[0][wrong], artist[2][wrong]),
            "added": _places(ours[0][extra], ours[2][extra])}


def looks(ours, artist) -> dict[str, float]:
    """`flaws` and `direction` (module documentation) from the `edges` of the two pictures."""
    turn = np.concatenate([_across(artist, ours)[1], _across(ours, artist)[1]])
    length = np.concatenate([artist[2], ours[2]])
    total = float(length.sum())
    return {"flaws": float(sum(len(p) for p in places(ours, artist).values())),
            "direction": float((turn * length).sum() / total) if total else 0.0}
