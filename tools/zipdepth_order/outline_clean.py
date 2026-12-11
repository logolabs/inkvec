"""The "coming out" side of the outline model: a redrawn hidden stretch as a few clean curves.

    python outline_clean.py <answers.npz> <queries.npz> <out.npz> [--tolerance 0.6] [--smooth 2.5]

The model answers with 1,024 points; the hidden ones wobble a little and do not land exactly
on the two junctions. What a person editing the layer wants is a short run of Bezier curves
that starts and ends exactly where the visible edge stops, with corners only where the shape
has corners. Per hidden stretch:

  1. pin      the stretch is made to start and end exactly on the two junctions, the last and
              the first point of the visible edge either side;
  2. smooth   a short running mean removes the point-to-point wobble, except across corners
              (turns of over `corner` degrees within a few points), which are kept;
  3. fit      least-squares cubic Beziers (Schneider's method, Graphics Gems 1990, "An algorithm
              for automatically fitting digitized curves") to `tolerance` pixels, split at the
              corners. A stretch that a straight line or one curve fits gets exactly that.

`clean` returns the stretch's curves; `outline_clean.py` writes the cleaned loops (the curves
sampled back at the hidden points, so every tool that reads answers reads these) and prints how
many curves a stretch needs. Coordinates are the picture's pixels.
"""

from __future__ import annotations

import argparse

import numpy as np


def runs_of(flag):
    """Index arrays of the hidden stretches of a closed loop, each in walking order."""
    flag = np.asarray(flag) > 0.5
    n = len(flag)
    if flag.all() or not flag.any():
        return []
    start = int(np.flatnonzero(~flag & np.roll(flag, 1))[0])
    order = (np.arange(n) + start) % n
    rolled = flag[order]
    edges = np.flatnonzero(np.diff(np.r_[0, rolled.astype(np.int8), 0]))
    return [order[a:b] for a, b in zip(edges[::2], edges[1::2])]


# ---------------------------------------------------------------- Schneider's curve fit
def bezier(c, t):
    t = np.asarray(t)[:, None]
    return ((1 - t) ** 3) * c[0] + 3 * ((1 - t) ** 2) * t * c[1] + 3 * (1 - t) * (t ** 2) * c[2] + (t ** 3) * c[3]


def chord_lengths(points):
    d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    return d / max(d[-1], 1e-12)


def unit(v):
    return v / max(float(np.linalg.norm(v)), 1e-12)


def fit_one(points, t, tan0, tan1):
    """Least-squares cubic through the two ends with given end tangents."""
    p0, p3 = points[0], points[-1]
    b1, b2 = 3 * (1 - t) ** 2 * t, 3 * (1 - t) * t ** 2
    a1, a2 = b1[:, None] * tan0, b2[:, None] * tan1
    rest = points - ((1 - t) ** 3 + b1)[:, None] * p0 - (b2 + t ** 3)[:, None] * p3
    c = np.array([[np.sum(a1 * a1), np.sum(a1 * a2)], [np.sum(a1 * a2), np.sum(a2 * a2)]])
    x = np.array([np.sum(a1 * rest), np.sum(a2 * rest)])
    det = c[0, 0] * c[1, 1] - c[0, 1] * c[1, 0]
    length = float(np.linalg.norm(p3 - p0))
    if abs(det) > 1e-12:
        l0 = (x[0] * c[1, 1] - x[1] * c[0, 1]) / det
        l1 = (c[0, 0] * x[1] - c[1, 0] * x[0]) / det
    else:
        l0 = l1 = length / 3
    if l0 < 1e-6 * length or l1 < 1e-6 * length or l0 > 3 * length + 1e-9 or l1 > 3 * length + 1e-9:
        l0 = l1 = length / 3                              # Schneider's fallback for a bad solve
    return np.array([p0, p0 + tan0 * l0, p3 + tan1 * l1, p3])


def fit_curves(points, tolerance, tan0=None, tan1=None, depth=0):
    """Cubics [k, 4, 2] through `points` [m, 2] to within `tolerance`."""
    if len(points) < 2:
        return np.zeros((0, 4, 2))
    span = min(3, len(points) - 1)
    tan0 = unit(points[span] - points[0]) if tan0 is None else tan0
    tan1 = unit(points[-1 - span] - points[-1]) if tan1 is None else tan1
    if len(points) <= 3:
        length = float(np.linalg.norm(points[-1] - points[0])) / 3
        return np.array([[points[0], points[0] + tan0 * length, points[-1] + tan1 * length, points[-1]]])
    t = chord_lengths(points)
    curve = fit_one(points, t, tan0, tan1)
    for _ in range(4):                                    # a few rounds of re-timing the points
        error = np.linalg.norm(bezier(curve, t) - points, axis=1)
        if error.max() <= tolerance:
            return curve[None]
        d1 = 3 * np.diff(curve, axis=0)
        d2 = 2 * np.diff(d1, axis=0)
        tt = t[:, None]
        q = bezier(curve, t) - points
        q1 = (1 - tt) ** 2 * d1[0] + 2 * (1 - tt) * tt * d1[1] + tt ** 2 * d1[2]
        q2 = (1 - tt) * d2[0] + tt * d2[1]
        below = np.sum(q1 * q1, axis=1) + np.sum(q * q2, axis=1)
        t = np.clip(t - np.sum(q * q1, axis=1) / np.where(np.abs(below) < 1e-12, 1e-12, below), 0, 1)
        t[0], t[-1] = 0.0, 1.0
        curve = fit_one(points, t, tan0, tan1)
    error = np.linalg.norm(bezier(curve, t) - points, axis=1)
    if error.max() <= tolerance or depth > 12:
        return curve[None]
    split = int(np.clip(error.argmax(), 2, len(points) - 3)) if len(points) > 5 else len(points) // 2
    centre = unit(points[max(split - 2, 0)] - points[min(split + 2, len(points) - 1)])
    return np.concatenate([fit_curves(points[:split + 1], tolerance, tan0, centre, depth + 1),
                           fit_curves(points[split:], tolerance, -centre, tan1, depth + 1)])


# ---------------------------------------------------------------- one hidden stretch
def corners_of(points, degrees, reach=4):
    """Indices where the path turns by over `degrees` within `reach` points either side."""
    if len(points) < 2 * reach + 1:
        return []
    before = points[reach:-reach] - points[:-2 * reach]
    after = points[2 * reach:] - points[reach:-reach]
    cos = np.sum(before * after, axis=1) / np.maximum(np.linalg.norm(before, axis=1) * np.linalg.norm(after, axis=1), 1e-12)
    turn = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    found, k = [], 0
    while k < len(turn):
        if turn[k] > degrees:
            stop = k
            while stop + 1 < len(turn) and turn[stop + 1] > degrees:
                stop += 1
            found.append(reach + k + int(turn[k:stop + 1].argmax()))
            k = stop + reach
        k += 1
    return found


def clean(before, hidden, after, tolerance=0.6, smooth=2.5, corner=40.0, corner_reach=4, flush=30.0):
    """Curves [k, 4, 2] for one hidden stretch. `before` and `after` are the visible edge's last
    and first few points either side (at least one each; the nearest to the stretch last/first)."""
    a, b = before[-1], after[0]
    path = np.vstack([a, hidden, b]).astype(np.float64)
    path[1:-1] = hidden                                           # 1. the ends are the junctions themselves
    n = len(path)
    if smooth > 0 and n > 8:
        corners = [0, *corners_of(path, corner, corner_reach), n - 1]
        radius = int(np.ceil(3 * smooth))
        weights = np.exp(-0.5 * (np.arange(-radius, radius + 1) / smooth) ** 2)
        out = path.copy()
        for left, right in zip(corners[:-1], corners[1:]):        # 2. smoothed between corners, ends kept
            piece = path[left:right + 1]
            if len(piece) < 5:
                continue
            if len(piece) <= radius + 1:
                continue
            padded = np.vstack([2 * piece[0] - piece[1:radius + 1][::-1], piece, 2 * piece[-1] - piece[-radius - 1:-1][::-1]])
            soft = np.stack([np.convolve(padded[:, k], weights / weights.sum(), mode="valid") for k in (0, 1)], 1)
            soft += (piece[0] - soft[0]) * (1 - chord_lengths(piece))[:, None] + (piece[-1] - soft[-1]) * chord_lengths(piece)[:, None]
            out[left:right + 1] = soft
        path = out
    else:
        corners = [0, n - 1]
    # The visible edge's direction at each junction, read a few points back from it (a trace is
    # rough right at a junction). Where the answer sets off within `flush` degrees of it, the
    # curve is made to leave exactly along it: a shape that continued smoothly under its cover
    # must not show a small kink where the cover was. A larger turn is taken as a real corner.
    def edge_direction(points, toward_end):
        if len(points) < 9:
            return None
        far, near = (points[-9], points[-3]) if toward_end else (points[2], points[8])
        return unit(near - far)

    def flush_with(direction, data_direction):
        if direction is None or flush <= 0:
            return None
        angle = np.degrees(np.arccos(np.clip(float(direction @ data_direction), -1, 1)))
        return direction if angle <= flush else None

    span = min(4, n - 1)
    leave = flush_with(edge_direction(before, True), unit(path[span] - path[0]))
    arrive = edge_direction(after, False)
    arrive = flush_with(None if arrive is None else -arrive, unit(path[-1 - span] - path[-1]))
    curves = []
    for left, right in zip(corners[:-1], corners[1:]):            # 3. curves between corners
        piece = path[left:right + 1]
        if len(piece) < 2:
            continue
        chord = piece[-1] - piece[0]
        off = np.abs(np.cross(piece - piece[0], unit(chord))) if np.linalg.norm(chord) > 1e-9 else np.linalg.norm(piece - piece[0], axis=1)
        tan0 = leave if left == 0 else None
        tan1 = arrive if right == n - 1 else None
        along = unit(chord)
        straight_ok = (tan0 is None or float(tan0 @ along) > 0.985) and (tan1 is None or float(tan1 @ along) < -0.985)
        if off.max() <= tolerance and straight_ok:                # a straight line is written as one
            curves.append(np.array([[piece[0], piece[0] + chord / 3, piece[0] + 2 * chord / 3, piece[-1]]]))
        else:
            curves.append(fit_curves(piece, tolerance, tan0, tan1))
    return np.concatenate(curves) if curves else np.zeros((0, 4, 2))


# ---------------------------------------------------------------- snapping to what the visible edge says
def line_of(points):
    """Direction (unit, pointing from the first point to the last) and RMS distance of the
    points from their best line."""
    centre = points.mean(0)
    _, sizes, axes = np.linalg.svd(points - centre, full_matrices=False)
    direction = axes[0] if np.dot(axes[0], points[-1] - points[0]) >= 0 else -axes[0]
    return direction, float(sizes[1] / np.sqrt(len(points)))


def distance_to_polyline(points, line):
    best = np.full(len(points), np.inf)
    for a, b in zip(line[:-1], line[1:]):
        along = b - a
        s = np.clip(((points - a) @ along) / max(float(along @ along), 1e-12), 0, 1)
        best = np.minimum(best, np.linalg.norm(points - (a + s[:, None] * along), axis=1))
    return best


def corner_snap(before, path, after, straight=0.3, agree=0.03):
    """Two straight visible edges that run into the cover and would meet under it: the hidden
    stretch is their continuation to the meeting point (good continuation, as in Kellman and
    Shipley's relatability, 1991), IF the model's own answer agrees with that to within
    `agree` of the stretch's length. Returns the corner's lines as curves, or None."""
    if len(before) < 24 or len(after) < 24:               # each edge must be seen straight for a fair length
        return None
    a, b = before[-1], after[0]
    forward, miss0 = line_of(before)
    backward, miss1 = line_of(after[::-1])                 # runs toward b, so past b it enters the gap
    if miss0 > straight or miss1 > straight:
        return None
    cross = forward[0] * backward[1] - forward[1] * backward[0]
    if abs(cross) < np.sin(np.radians(12)):                # the two edges are nearly parallel
        return None
    gap = b - a
    s = (gap[0] * backward[1] - gap[1] * backward[0]) / cross
    u = (gap[0] * forward[1] - gap[1] * forward[0]) / cross
    if s <= 1.0 or u <= 1.0:
        return None
    corner = a + s * forward
    line = np.array([a, corner, b])
    if distance_to_polyline(path, line).mean() > max(5.0 * straight, agree * (s + u)):
        return None
    third = lambda p, q: np.array([p, p + (q - p) / 3, p + 2 * (q - p) / 3, q])
    return np.array([third(a, corner), third(corner, b)])


def ellipse_of(points):
    """Best ellipse through the points by least squares on the conic
    a x^2 + b x y + c y^2 + d x + e y + f = 0 (centred, scaled frame for conditioning).
    Returns (centre, axes [2, 2] with the two half-axes as rows, RMS distance of the points) or
    None when the best conic is not an ellipse."""
    middle, size = points.mean(0), max(float(np.ptp(points, axis=0).max()), 1e-9)
    q = (points - middle) / size
    design = np.stack([q[:, 0] ** 2, q[:, 0] * q[:, 1], q[:, 1] ** 2, q[:, 0], q[:, 1], np.ones(len(q))], 1)
    a, b, c, d, e, f = np.linalg.svd(design, full_matrices=False)[2][-1]
    if b * b - 4 * a * c >= -1e-9:
        return None
    shape = np.array([[a, b / 2], [b / 2, c]])
    centre = -0.5 * np.linalg.solve(shape, np.array([d, e]))
    level = -(centre @ shape @ centre + np.array([d, e]) @ centre + f)
    sizes, turns = np.linalg.eigh(shape)
    if np.any(level / sizes <= 0):
        return None
    axes = (turns * np.sqrt(level / sizes)).T * size               # rows: the two half-axes, in pixels
    centre = centre * size + middle
    unit_circle = (points - centre) @ np.linalg.inv(axes)          # the ellipse is the unit circle here
    radius = np.linalg.norm(unit_circle, axis=1)
    miss = float(np.sqrt(np.mean(((radius - 1) * np.linalg.norm(axes, axis=1).min()) ** 2)))
    return centre, axes, miss


def ellipse_snap(own, a, b, path, count, fit=0.45, agree=0.04):
    """The whole visible edge lies on one ellipse (a circle included): the hidden stretch is
    the rest of that ellipse, from junction `a` to junction `b` through the part that does not
    show. Taken when over half of the ellipse shows, whatever the model says (a circle with
    its top under a bar is a circle); with less showing, only if the model's answer agrees to
    within `agree` of the shape's size. Returns `count` points on the arc, or None."""
    if len(own) < 40:
        return None
    found = ellipse_of(own)
    if found is None or found[2] > fit:
        return None
    centre, axes, _ = found
    inverse = np.linalg.inv(axes)
    angle = lambda p: np.arctan2(*((np.atleast_2d(p) - centre) @ inverse)[:, ::-1].T)
    seen = np.zeros(72, dtype=bool)
    seen[(np.floor((angle(own) + np.pi) / (2 * np.pi) * 72).astype(int)) % 72] = True
    start, stop = float(angle(a)[0]), float(angle(b)[0])
    sweep = (stop - start) % (2 * np.pi)                           # going round with the angle rising
    def arc(turn):
        angles = start + turn * (np.arange(1, count + 1) / (count + 1))
        return centre + np.stack([np.cos(angles), np.sin(angles)], 1) @ axes
    def showing(turn):                                             # how much of this way round already shows
        angles = start + turn * (np.arange(1, 37) / 37)
        return seen[(np.floor((angles + np.pi) / (2 * np.pi) * 72).astype(int)) % 72].mean()
    ways = [sweep, sweep - 2 * np.pi]
    turn = min(ways, key=showing)
    if showing(turn) > 0.25:                                       # neither way round is free: not one arc missing
        return None
    points = arc(turn)
    if seen.mean() < 0.5:
        step = max(len(path) // 64, 1)
        apart = np.linalg.norm(path[::step][:, None] - points[None, ::step], axis=2).min(1).mean()
        if apart > max(4.5 * fit, agree * float(np.ptp(own, axis=0).max())):
            return None
    return points


def bending(points):
    """Turn of a closed loop at each point (radians per point), lightly smoothed."""
    ahead = np.roll(points, -1, 0) - np.roll(points, 1, 0)
    angle = np.arctan2(ahead[:, 1], ahead[:, 0])
    turn = np.angle(np.exp(1j * (np.roll(angle, -1) - np.roll(angle, 1)))) / 2
    kernel = np.ones(5) / 5
    return np.convolve(np.r_[turn[-2:], turn, turn[:2]], kernel, mode="valid")


def rigid(source, target, mirror):
    """Rotation (with a mirror if asked), shift and RMS miss taking `source` onto `target`."""
    cs, ct = source.mean(0), target.mean(0)
    u, _, vt = np.linalg.svd((source - cs).T @ (target - ct))
    flip = np.diag([1.0, np.sign(np.linalg.det(u @ vt)) * (-1.0 if mirror else 1.0)])
    turn = u @ flip @ vt
    moved = (source - cs) @ turn + ct
    return turn, cs, ct, float(np.sqrt(np.mean(np.sum((moved - target) ** 2, axis=1))))


def symmetry_snap(xy, hidden, run, count, inside=None, window=40, skip=3, best=10, fit=0.012, floor=0.8):
    """A hidden stretch that repeats a stretch of the same outline which shows.

    Many drawn shapes repeat themselves: a star's tips, a cross's arms, a gear's teeth, the two
    halves of a heart. If the visible edge running INTO the cover and the visible edge coming
    OUT of it both look like the edge either side of some stretch elsewhere on the outline, the
    hidden stretch is that stretch, turned (or mirrored) into place. Matching is by the bending
    of the outline over `window` points either side (a signature that does not change when a
    shape is turned or moved; curve matching by such signatures goes back to Wolfson 1990), then
    confirmed by fitting one rigid motion to both sides at once; the copy is taken when that
    fit is within `fit` of the shape's size and, if `inside` is given, the copy lies under the
    cover. Returns `count` points, or None."""
    n = len(xy)
    size = float(np.ptp(xy[~hidden], axis=0).max())
    ia, ib = (run[0] - 1) % n, (run[-1] + 1) % n
    span = np.arange(window)
    lead = lambda at: (at - skip - window + 1 + span) % n          # the points running into `at`
    tail = lambda at: (at + skip + span) % n                        # the points running out of `at`
    if hidden[lead(ia)].any() or hidden[tail(ib)].any():
        return None
    target = np.vstack([xy[lead(ia)], xy[tail(ib)]])
    found = None
    for mirror in (False, True):
        # Mirrored: the loop is walked backwards, so "into" and "out of" swap places.
        points = xy[::-1] if mirror else xy
        seen = ~(hidden[::-1] if mirror else hidden)
        sign = -1.0 if mirror else 1.0
        bend = sign * bending(points)
        clear = np.convolve(np.r_[seen[-window - skip:], seen, seen[:window + skip]].astype(float),
                            np.ones(2 * (window + skip) + 1), mode="valid") > 2 * (window + skip) + 0.5
        want_in, want_out = bending(xy)[lead(ia)], bending(xy)[tail(ib)]
        all_at = np.arange(n)
        miss_in = np.array([np.sum((bend[lead(k)] - want_in) ** 2) if seen[lead(k)].all() else np.inf for k in all_at])
        miss_out = np.array([np.sum((bend[tail(k)] - want_out) ** 2) if seen[tail(k)].all() else np.inf for k in all_at])
        here_a = (n - 1 - ia) if mirror else ia
        here_b = (n - 1 - ib) if mirror else ib
        for start in np.argsort(miss_in)[:best]:
            if not np.isfinite(miss_in[start]):
                break
            for stop in np.argsort(miss_out)[:best]:
                if not np.isfinite(miss_out[stop]):
                    break
                length = (stop - start) % n
                if length < 2 or length > n // 2:
                    continue
                between = (start + np.arange(1, length)) % n
                if not seen[between].all():
                    continue
                if not mirror and (abs((start - here_a + n // 2) % n - n // 2) < window // 2):
                    continue                                        # the stretch itself, not a repeat of it
                source = np.vstack([points[lead(start)], points[tail(stop)]])
                turn, cs, ct, miss = rigid(source, target, mirror)
                if found is None or miss < found[0]:
                    found = (miss, (points[between] - cs) @ turn + ct)
    if found is None or found[0] > max(floor, fit * size):
        return None
    copy = found[1]
    if len(copy) < 2:
        return None
    along = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(copy, axis=0), axis=1))]
    where = (np.arange(1, count + 1) / (count + 1)) * along[-1]
    copy = np.stack([np.interp(where, along, copy[:, 0]), np.interp(where, along, copy[:, 1])], 1)
    if inside is not None and inside(copy).mean() < 0.7:
        return None
    return copy


def cover_test(xy, packed, grid=48):
    """A function telling which points lie under the cover, from the packed cover grid of a
    query (`outline1d.cover_grid`, whose window is twice the box of the query's points)."""
    cells = np.unpackbits(packed)[: grid * grid].reshape(grid, grid).astype(bool)
    low, high = xy.min(0), xy.max(0)
    centre, half = (low + high) / 2, max(float((high - low).max()), 1e-3)

    def inside(points):
        cell = np.floor(((points - centre) / half + 1) / 2 * grid).astype(int)
        ok = (cell >= 0).all(1) & (cell < grid).all(1)
        out = np.zeros(len(points), dtype=bool)
        out[ok] = cells[cell[ok, 1], cell[ok, 0]]
        return out

    return inside


def wiggles(curves, lobe=12.0):
    """How often a run of curves changes the side it bends to, counting only bends of over
    `lobe` degrees: 0 for an arc or a corner, 1 for an S, more for a zigzag."""
    if len(curves) == 0:
        return 0
    points = np.vstack([bezier(c, np.linspace(0, 1, 13)[:-1]) for c in curves] + [curves[-1][3][None]])
    step = np.diff(points, axis=0)
    step = step[np.linalg.norm(step, axis=1) > 1e-9]
    if len(step) < 3:
        return 0
    angle = np.arctan2(step[:, 1], step[:, 0])
    turn = np.degrees(np.angle(np.exp(1j * np.diff(angle))))
    lobes, total = [], 0.0
    for value in turn:                                   # runs of one sign, summed
        if total and np.sign(value) != np.sign(total) and abs(value) > 0.5:
            lobes.append(total)
            total = 0.0
        total += value
    lobes.append(total)
    big = [l for l in lobes if abs(l) > lobe]
    return max(len(big) - 1, 0)


def smooth_join(before, after, inside=None):
    """One curve from junction to junction that leaves along the visible edge's direction and
    arrives along it (a good-continuation join; Kellman and Shipley 1991 call two edges that
    such a curve can join without an inflection "relatable"). Its handles are shortened, down
    to a straight line, until it stays under the cover."""
    a, b = before[-1], after[0]
    leave = unit(before[-1] - before[max(len(before) - 6, 0)]) if len(before) > 1 else unit(b - a)
    arrive = unit(after[min(5, len(after) - 1)] - after[0]) if len(after) > 1 else unit(b - a)
    reach = float(np.linalg.norm(b - a))
    for share in (0.4, 0.25, 0.12, 0.0):
        curve = np.array([a, a + leave * reach * share, b - arrive * reach * share, b])
        if share == 0.0 or inside is None or inside(bezier(curve, np.linspace(0.05, 0.95, 24))).mean() >= 0.85:
            return curve[None]
    return curve[None]


def sample_curves(curves, count):
    """`count` points evenly spread in parameter over a run of curves (ends not repeated)."""
    if len(curves) == 0:
        return np.zeros((0, 2))
    where = (np.arange(1, count + 1) / (count + 1)) * len(curves)
    index = np.minimum(where.astype(int), len(curves) - 1)
    return np.stack([bezier(curves[k], [w - k])[0] for k, w in zip(index, where)])


def clean_loop(xy, flag, completed, snap=True, reach=40, kinds=None, most=6, cover=None, tidy=True, growth=0.0, **options):
    """A completed loop with every hidden stretch replaced by its clean curves; also the curves.
    With `snap`, a stretch is first tried as the rest of the visible edge's ellipse, then as the
    corner two straight visible edges run into; the model's own answer is kept where neither
    fits or the model disagrees. `kinds`, if a list, receives what each stretch became."""
    out, found = np.array(completed, dtype=np.float64), []
    n = len(xy)
    hidden = np.asarray(flag) > 0.5
    points = np.asarray(xy, dtype=np.float64)
    own = points[~hidden]
    inside = cover_test(points, cover) if cover is not None else None
    # Optional, OFF by default (`growth` 0): an answer that makes the loop more than `growth`
    # times the area it has with straight joins is replaced by the straight joins. Tried at 3.0
    # against thin logo bands that come back as blobs: logos 0.795 -> 0.790 and real validation
    # drawings 0.724 -> 0.698, so it does more harm than good in this form.
    if growth and hidden.any() and not hidden.all():
        straight = points.copy()
        for run in runs_of(flag):
            a, b = points[(run[0] - 1) % n], points[(run[-1] + 1) % n]
            straight[run] = a + (b - a) * (np.arange(1, len(run) + 1) / (len(run) + 1))[:, None]
        area = lambda loop: 0.5 * abs(float(np.sum(loop[:, 0] * np.roll(loop[:, 1], -1) - np.roll(loop[:, 0], -1) * loop[:, 1])))
        if area(np.asarray(completed, dtype=np.float64)) > growth * max(area(straight), 1e-9):
            completed, snap, tidy = straight, False, False
            options = dict(options, smooth=0.0)
            if kinds is not None:
                kinds.append("straight join")
                kinds = None
    # Every tolerance below was set on shapes about 220 px across; it is scaled with the shape,
    # so that an icon of 20 px and a poster of 2,000 px are treated alike.
    scale = float(np.clip(np.ptp(own, axis=0).max() / 220.0, 0.25, 6.0)) if len(own) else 1.0
    options = dict(options, tolerance=options.get("tolerance", 1.0) * scale)
    for run in runs_of(flag):
        back = [k for k in ((run[0] - j) % n for j in range(reach, 0, -1)) if not hidden[k]]
        ahead = [k for k in ((run[-1] + j) % n for j in range(1, reach + 1)) if not hidden[k]]
        before, after = points[back], points[ahead]
        path = np.asarray(completed, dtype=np.float64)[run]
        curves, kind = None, "model"
        if snap and len(before) >= 6 and len(after) >= 6:
            on_ellipse = ellipse_snap(own, before[-1], after[0], path, len(run), fit=0.45 * scale)
            if on_ellipse is not None:
                curves = fit_curves(np.vstack([before[-1], on_ellipse, after[0]]), min(options.get("tolerance", 0.6), 0.5))
                kind = "ellipse"
            else:
                repeat = symmetry_snap(points, hidden, run, len(run), inside, floor=0.8 * scale)
                if repeat is not None:
                    joined = np.vstack([before[-1], repeat, after[0]])
                    corners = [0, *corners_of(joined, options.get("corner", 40.0)), len(joined) - 1]
                    curves = np.concatenate([fit_curves(joined[left:right + 1], min(options.get("tolerance", 0.6), 0.5))
                                             for left, right in zip(corners[:-1], corners[1:]) if right > left])
                    kind = "repeat"
                else:
                    curves = corner_snap(before, path, after, straight=0.3 * scale)
                    kind = "corner" if curves is not None else "model"
        if curves is None:
            curves = clean(before, path, after, **options)
            # A stretch that still needs many curves is a jittery answer, usually where most of
            # the shape is hidden and the model is unsure. Nobody wants thirty nodes under a
            # cover: it is redrawn more loosely until a handful of curves carries it.
            for looser in (2.0, 4.0, 8.0):
                if len(curves) <= most and wiggles(curves) <= 2:
                    break
                wide = dict(options, smooth=options.get("smooth", 2.5) * looser, tolerance=options.get("tolerance", 0.6) * looser,
                            corner=options.get("corner", 40.0) + 10.0, corner_reach=int(4 * looser))
                curves = clean(before, path, after, **wide)
                kind = "model, loosened"
            # What is still untidy is not shown to anyone: a zigzag, or more curves than a hand
            # would draw, becomes one smooth join. This is mostly where so much is hidden that
            # the shape cannot be known, and a plain shape is the honest answer.
            if tidy and (len(curves) > most or wiggles(curves) > 2):
                # First the model's own answer drawn with one curve: it keeps how far the answer
                # reaches and which way it bows, and drops everything else.
                whole = np.vstack([before[-1], path, after[0]])
                width = max(8.0, len(whole) / 10)
                radius = int(3 * width)
                if len(whole) > 2 * radius + 2:
                    weights = np.exp(-0.5 * (np.arange(-radius, radius + 1) / width) ** 2)
                    padded = np.vstack([2 * whole[0] - whole[1:radius + 1][::-1], whole, 2 * whole[-1] - whole[-radius - 1:-1][::-1]])
                    soft = np.stack([np.convolve(padded[:, k], weights / weights.sum(), mode="valid") for k in (0, 1)], 1)
                    soft += (whole[0] - soft[0]) * (1 - chord_lengths(whole))[:, None] + (whole[-1] - soft[-1]) * chord_lengths(whole)[:, None]
                    one = fit_curves(soft, 1e9)
                else:
                    one = None
                if one is not None and len(one) == 1 and wiggles(one) <= 1:
                    curves, kind = one, "model, one curve"
                else:
                    curves, kind = smooth_join(before, after, inside), "smooth join"
        out[run] = sample_curves(curves, len(run))
        found.append(curves)
        if kinds is not None:
            kinds.append(kind)
    return out.astype(np.float32), found


def loop_path(xy, flag, curves, digits=1, simplify=0.25):
    """SVG path data of a completed loop: the shape's own edge as line segments (thinned by
    Douglas-Peucker to `simplify` pixels) and every hidden stretch as its Bezier curves. Also
    the path of the redrawn stretches alone. `curves` is what `clean_loop` returned."""
    xy = np.asarray(xy, dtype=np.float64)
    n, runs = len(xy), runs_of(flag)
    number = lambda v: f"{v:.{digits}f}"
    point = lambda p: f"{number(p[0])} {number(p[1])}"
    if not runs:
        return "M" + "L".join(point(p) for p in xy) + "Z", ""

    def thin(points):
        if len(points) < 3 or simplify <= 0:
            return points
        keep = np.zeros(len(points), dtype=bool)
        keep[[0, -1]] = True
        stack = [(0, len(points) - 1)]
        while stack:
            left, right = stack.pop()
            if right - left < 2:
                continue
            along = points[right] - points[left]
            length = max(float(np.linalg.norm(along)), 1e-12)
            away = np.abs((points[left + 1:right, 0] - points[left, 0]) * along[1] - (points[left + 1:right, 1] - points[left, 1]) * along[0]) / length
            worst = int(away.argmax())
            if away[worst] > simplify:
                keep[left + 1 + worst] = True
                stack += [(left, left + 1 + worst), (left + 1 + worst, right)]
        return points[keep]

    at = (runs[-1][-1] + 1) % n
    whole, new = ["M" + point(xy[at])], []
    for run, cubics in zip(runs, curves):
        own = thin(xy[[(at + k) % n for k in range(((run[0] - 1 - at) % n) + 1)]])
        whole.append("".join("L" + point(p) for p in own[1:]))
        text = "".join("C" + " ".join(point(c[k]) for k in (1, 2, 3)) for c in cubics)
        whole.append(text)
        if len(cubics):
            new.append("M" + point(cubics[0][0]) + text)
        at = (run[-1] + 1) % n
    return "".join(whole) + "Z", "".join(new)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("answers")
    parser.add_argument("queries")
    parser.add_argument("out")
    parser.add_argument("--tolerance", type=float, default=1.0, help="curve-fit tolerance in pixels for a shape about 220 px across")
    parser.add_argument("--smooth", type=float, default=5.0)
    parser.add_argument("--corner", type=float, default=40.0)
    args = parser.parse_args()
    answers, queries = dict(np.load(args.answers)), np.load(args.queries)
    assert list(answers["key"]) == list(queries["key"])
    completed = answers["completed"].copy()
    counts, lines, moved, kinds = [], 0, [], []
    for row in range(len(completed)):
        cleaned, curves = clean_loop(queries["xy"][row], queries["flag"][row], completed[row],
                                     tolerance=args.tolerance, smooth=args.smooth, corner=args.corner, kinds=kinds,
                                     cover=queries["cover"][row] if "cover" in queries else None)
        hidden = queries["flag"][row] > 0.5
        moved.append(float(np.linalg.norm(cleaned[hidden] - completed[row][hidden], axis=1).mean()) if hidden.any() else 0.0)
        completed[row] = cleaned
        for run in curves:
            counts.append(len(run))
            lines += int(len(run) == 1 and np.allclose(run[0, 1] - run[0, 0], (run[0, 3] - run[0, 0]) / 3))
    answers["completed"] = completed
    np.savez_compressed(args.out, **answers)
    counts = np.array(counts)
    print(f"[CLEAN] {len(completed)} outlines, {len(counts)} hidden stretches: curves per stretch median {np.median(counts):.0f}, "
          f"mean {counts.mean():.2f}, 90th percentile {np.percentile(counts, 90):.0f}; {lines / max(len(counts), 1):.0%} are straight lines; "
          f"over 6 curves: {np.mean(counts > 6):.0%}; became: "
          + ", ".join(f"{k} {kinds.count(k) / len(kinds):.0%}" for k in sorted(set(kinds))) + f" -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
