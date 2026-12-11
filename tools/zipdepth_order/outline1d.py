"""Outlines as 1D loops: data for the masked-view outline model (numpy and shapely only).

A full shape is its outer outline, resampled to `POINTS` points evenly spaced along it
(linear interpolation along the exact flattened curve, start at the ring's own start, counter
clockwise). For a shape that later shapes of the same drawing cover, the stretches of its
outline that lie under them are stored as intervals of the loop (fractions of its length), each
with the occluder's own edge between the two junctions when one boundary piece joins them.

`masked_view` turns a full loop into what would be seen: the stretches under the cover are
replaced by the occlusion edge (the real one, or a bowed line when none is stored), and the
visible loop is resampled to `POINTS` again. Every point carries: its position, whether it lies
on the shape's own edge or on an occlusion edge, how far along its occlusion stretch it is, the
straight line between the two junctions at that fraction (the starting guess), and the truth:
the point of the hidden outline at the same fraction. So a hidden stretch of any length is a
fixed set of slots: the model predicts positions, never a length.
"""

from __future__ import annotations

import numpy as np

POINTS = 1024
EDGE_POINTS = 64            # stored points of one occlusion edge
MAX_GAPS = 4
QUANT = 64.0               # stored coordinates are int16 in 1/64 of a frame pixel


def resample_open(points, n):
    """`n` points evenly spaced along an open polyline, both ends kept."""
    points = np.asarray(points, dtype=np.float64)
    step = np.linalg.norm(np.diff(points, axis=0), axis=1)
    along = np.concatenate([[0.0], np.cumsum(step)])
    if along[-1] <= 0:
        return np.repeat(points[:1], n, axis=0)
    at = np.linspace(0.0, along[-1], n)
    return np.stack([np.interp(at, along, points[:, 0]), np.interp(at, along, points[:, 1])], axis=1)


def resample_ring(points, n=POINTS):
    """`n` points evenly spaced along a closed ring (first point not repeated), start kept."""
    points = np.asarray(points, dtype=np.float64)
    closed = np.vstack([points, points[:1]])
    step = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    along = np.concatenate([[0.0], np.cumsum(step)])
    at = np.arange(n) / n * along[-1]
    return np.stack([np.interp(at, along, closed[:, 0]), np.interp(at, along, closed[:, 1])], axis=1)


FRAME = 384      # the frame, in pixels, every outline of a drawing is stored in
PICTURE = 96     # side of the drawing's picture kept beside its outlines (FRAME reduced four times)


def picture_of(shapes, paints, size=FRAME):
    """The drawing as a picture, RGBA uint8 [PICTURE, PICTURE, 4], painted from its own shapes
    in paint order (flat opaque fills, which is all `paint_shapes` admits) and reduced by
    averaging. Alpha is the painted coverage, so any background can be put behind it."""
    from PIL import Image, ImageDraw

    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    for shape, paint in zip(shapes, paints):
        mask = Image.new("1", (size, size), 0)
        draw = ImageDraw.Draw(mask)
        draw.polygon([tuple(p) for p in np.asarray(shape.exterior.coords)[:, :2]], fill=1)
        for hole in shape.interiors:
            draw.polygon([tuple(p) for p in np.asarray(hole.coords)[:, :2]], fill=0)
        canvas.paste(tuple(int(c) for c in paint[:3]) + (255,), mask=mask)
    return np.asarray(canvas.reduce(size // PICTURE), dtype=np.uint8)


GRID = 48        # cells per side of the cover grid kept with every outline that has a hidden stretch


def cover_window(points):
    """Centre and half-side of the square the cover grid spans: twice the outline's box."""
    low, high = points.min(0), points.max(0)
    return (low + high) / 2, max(float((high - low).max()), 1e-3)


def cover_grid(cover, points):
    """What lies over a shape, as GRID x GRID bits (packed) in the window of `cover_window`.
    This is the room the hidden part of the outline can be in."""
    import shapely
    from PIL import Image, ImageDraw

    centre, half = cover_window(points)
    window = shapely.box(*(centre - half), *(centre + half))
    image = Image.new("1", (GRID, GRID), 0)
    draw = ImageDraw.Draw(image)
    place = lambda coords: [tuple(p) for p in (np.asarray(coords)[:, :2] - (centre - half)) / (2 * half) * GRID]
    for part in shapely.get_parts(shapely.intersection(cover, window)):
        if part.geom_type != "Polygon" or part.is_empty:
            continue
        draw.polygon(place(part.exterior.coords), fill=1)
        for hole in part.interiors:
            draw.polygon(place(hole.coords), fill=0)
    return np.packbits(np.asarray(image, dtype=bool))


def shapes_of_svg(svg_text, size=FRAME):
    return drawing_of_svg(svg_text, size)[0]


def drawing_of_svg(svg_text, size=FRAME):
    """(shapes, picture). The picture is `picture_of`; it is None when no shape is usable.
    Per usable shape of a drawing: (ring int16 [POINTS, 2], intervals float32 [MAX_GAPS, 2],
    edges int16 [MAX_GAPS, EDGE_POINTS, 2], has_edge bool [MAX_GAPS], gaps). Frame: `size` px."""
    import shapely
    from lxml import etree
    from shapely.geometry import Point
    from shapely.geometry.polygon import orient

    from prepare_svgs import local_tag
    from render_labels import compute_letterbox_transform
    from svg_vector_graph import paint_shapes

    root = etree.fromstring(svg_text.encode("utf-8"), etree.XMLParser(resolve_entities=False, no_network=True))
    if local_tag(root.tag) != "svg":
        return [], None
    transform = compute_letterbox_transform(root, target_size=size)
    root.set("viewBox", f"{transform.vb_x} {transform.vb_y} {transform.vb_w} {transform.vb_h}")
    _, shapes, paints = paint_shapes(root, transform.content_w, transform.content_h, 0.05, 0.05 / 32)
    out = []
    for k, shape in enumerate(shapes):
        if shape.area < 48 or shape.exterior.length < 24:
            continue
        shape = orient(shape, 1.0)
        ring = shape.exterior
        length = ring.length
        loop = resample_ring(np.asarray(ring.coords)[:-1])
        intervals = np.zeros((MAX_GAPS, 2), dtype=np.float32)
        edges = np.zeros((MAX_GAPS, EDGE_POINTS, 2), dtype=np.int16)
        has_edge = np.zeros(MAX_GAPS, dtype=bool)
        grid = np.zeros(GRID * GRID // 8, dtype=np.uint8)
        gaps = 0
        later = shapes[k + 1:]
        if later:
            try:
                cover = shapely.union_all(later)
                if cover.intersects(shape):
                    hidden = shapely.line_merge(ring.intersection(cover))
                    found = []
                    for part in shapely.get_parts(hidden):
                        if part.geom_type != "LineString" or part.length < max(2.0, 0.01 * length):
                            continue
                        coords = np.asarray(part.coords)
                        a = ring.project(Point(coords[0])) / length
                        b = a + part.length / length          # the part runs along the ring
                        found.append((part.length, a, b, coords[0], coords[-1]))
                    # A stretch through the ring's start comes back as two parts: join them.
                    found.sort(key=lambda item: item[1])
                    if len(found) >= 2 and found[0][1] < 1e-4 and abs(found[-1][2] - 1.0) < 1e-4:
                        first, last = found[0], found[-1]
                        found = found[1:-1] + [(first[0] + last[0], last[1], last[2] + (first[2] - first[1]),
                                                last[3], first[4])]
                    if sum(item[0] for item in found) < 0.97 * length:
                        inner = shapely.get_parts(shapely.line_merge(cover.boundary.intersection(shape)))
                        inner = [line for line in inner if line.geom_type == "LineString" and line.length > 0]
                        for _, a, b, start, end in sorted(found, key=lambda item: -item[0])[:MAX_GAPS]:
                            intervals[gaps] = (a, b)
                            for line in inner:
                                ends = np.asarray(line.coords)[[0, -1]]
                                forward = np.abs(ends[0] - start).max() < 0.5 and np.abs(ends[1] - end).max() < 0.5
                                backward = np.abs(ends[1] - start).max() < 0.5 and np.abs(ends[0] - end).max() < 0.5
                                if forward or backward:
                                    coords = np.asarray(line.coords)
                                    edge = resample_open(coords if forward else coords[::-1], EDGE_POINTS)
                                    edges[gaps] = np.clip(np.round(edge * QUANT), -32768, 32767)
                                    has_edge[gaps] = True
                                    break
                            gaps += 1
                        if gaps:
                            grid = cover_grid(cover, loop)
            except Exception:
                gaps = 0
        out.append((np.clip(np.round(loop * QUANT), -32768, 32767).astype(np.int16), intervals, edges, has_edge, gaps,
                    grid))
    return out, (picture_of(shapes, paints, size) if out else None)


def _worker(svg_text):
    try:
        return drawing_of_svg(svg_text)
    except Exception:
        return [], None


class Builder:
    """Turns SVG texts into outline arrays, a slice at a time.

    The worker processes are started first, while this process holds nothing, so they stay
    small. Texts are then handed over in slices and dropped; only the outlines are kept. (The
    first whole-corpus runs read every SVG text into memory before starting the workers and
    were killed for it three times: at 100 GB twice and at 200 GB.) Exact repeats of an outline
    (the same emoji head a thousand times) are kept once."""

    def __init__(self, processes=48):
        import multiprocessing

        self.pool = multiprocessing.get_context("fork").Pool(processes, maxtasksperchild=4000)
        self.rings, self.intervals, self.edges, self.has_edge, self.gaps, self.cover = [], [], [], [], [], []
        self.owner, self.pictures = [], []                       # per outline: which picture; the pictures
        self.seen = set()
        self.drawings = self.usable = 0

    def add(self, texts, chunksize=32):
        for shapes, picture in self.pool.imap(_worker, texts, chunksize=chunksize):
            self.drawings += 1
            self.usable += bool(shapes)
            before = len(self.rings)
            for ring, interval, edge, has, count, grid in shapes:
                box = ring.astype(np.float32)
                box = (box - box.min(0)) / max(float(np.ptp(box, axis=0).max()), 1.0)
                key = np.round(box[::32] * 24).astype(np.int8).tobytes() + bytes([count])
                if key in self.seen:
                    continue
                self.seen.add(key)
                self.rings.append(ring)
                self.intervals.append(interval)
                self.edges.append(edge)
                self.has_edge.append(has)
                self.gaps.append(count)
                self.cover.append(grid)
                self.owner.append(len(self.pictures))
            if len(self.rings) > before:                         # a picture is kept only if an outline of it was
                self.pictures.append(picture)

    def finish(self):
        self.pool.close()
        self.pool.join()
        self.seen = None
        return {"rings": np.stack(self.rings), "intervals": np.stack(self.intervals), "edges": np.stack(self.edges),
                "has_edge": np.stack(self.has_edge), "gaps": np.array(self.gaps, dtype=np.int8),
                "cover": np.stack(self.cover), "drawing": np.array(self.owner, dtype=np.int32),
                "pictures": np.stack(self.pictures)}


def build_dataset(texts, processes=48, chunksize=32):
    """Outline arrays of a list of SVG texts that already fits in memory."""
    builder = Builder(processes)
    builder.add(texts, chunksize)
    return builder.finish()


def random_intervals(rng):
    """Made-up hidden stretches: 1 to 3 of them, 8 to 60 % of the loop in all, kept apart."""
    count = int(rng.choice([1, 2, 3], p=[0.7, 0.22, 0.08]))
    total = rng.uniform(0.08, 0.6)
    share = rng.dirichlet(np.ones(count) * 2.0) * total
    free = rng.dirichlet(np.ones(count) * 2.0) * (1.0 - total)
    free = np.maximum(free, 0.03)
    at = rng.uniform(0, 1)
    out = []
    for hidden, gap in zip(share, free):
        out.append((at, at + hidden))
        at += hidden + gap
    return out


def masked_view(loop, intervals, edges, rng, n=POINTS):
    """The visible loop of a full loop (float [P, 2]) hidden over `intervals` (fractions; an end
    may exceed 1). `edges[i]` is the occlusion edge of interval i ([EDGE_POINTS, 2], from its
    start junction to its end junction) or None for a made-up one.

    Returns float32 arrays over `n` points: xy [n, 2], flag [n] (1 on an occlusion edge),
    t [n] (fraction along its occlusion stretch), chord [n, 2], truth [n, 2]. On the shape's own
    edge chord and truth are the point itself."""
    count = len(loop)
    order = np.argsort([a % 1.0 for a, _ in intervals])
    intervals = [(intervals[i][0] % 1.0, intervals[i][0] % 1.0 + (intervals[i][1] - intervals[i][0])) for i in order]
    edges = [edges[i] for i in order]
    closed = np.vstack([loop, loop[:1]])

    def at_fraction(s):
        s = np.asarray(s, dtype=np.float64) % 1.0 * count
        return np.stack([np.interp(s, np.arange(count + 1), closed[:, 0]),
                         np.interp(s, np.arange(count + 1), closed[:, 1])], axis=1)

    xy, flag, t, chord, truth = [], [], [], [], []
    slots = np.linspace(0.0, 1.0, EDGE_POINTS)
    for index, (a, b) in enumerate(intervals):
        start, end = at_fraction([a])[0], at_fraction([b])[0]
        hidden = at_fraction(a + (b - a) * slots)                 # the true outline at each slot
        line = start + (end - start) * slots[:, None]
        if edges[index] is not None:
            edge = np.asarray(edges[index], dtype=np.float64)
            edge = edge + (start - edge[0]) * (1 - slots[:, None]) + (end - edge[-1]) * slots[:, None]
        else:                                                      # a bowed line between the junctions
            across = np.array([-(end - start)[1], (end - start)[0]])
            bow = rng.normal(0, 0.25) * 4 * slots * (1 - slots) + rng.normal(0, 0.06) * np.sin(2 * np.pi * slots)
            edge = line + bow[:, None] * across
        xy.append(edge)
        flag.append(np.ones(EDGE_POINTS))
        t.append(slots)
        chord.append(line)
        truth.append(hidden)
        # The shape's own edge from this stretch's end to the next stretch's start.
        following = intervals[(index + 1) % len(intervals)][0]
        if following <= b:
            following += 1.0
        own = at_fraction(np.linspace(b, following, max(2, int(round((following - b) * count)))))
        xy.append(own)
        flag.append(np.zeros(len(own)))
        t.append(np.zeros(len(own)))
        chord.append(own)
        truth.append(own)
    xy, chord, truth = (np.vstack(x) for x in (xy, chord, truth))
    flag, t = np.concatenate(flag), np.concatenate(t)
    step = np.linalg.norm(np.diff(np.vstack([xy, xy[:1]]), axis=0), axis=1)
    along = np.concatenate([[0.0], np.cumsum(step)])
    where = (np.arange(n) + rng.uniform(0, 1)) / n * along[-1]
    wrap = lambda values: np.concatenate([values, values[:1]])
    sample = lambda values: np.interp(where, along, wrap(values))
    pair = lambda values: np.stack([sample(values[:, 0]), sample(values[:, 1])], axis=1)
    flag_n = sample(flag)
    on_edge = flag_n > 0.5
    return (pair(xy).astype(np.float32), on_edge.astype(np.float32),
            np.where(on_edge, sample(t), 0.0).astype(np.float32),
            np.where(on_edge[:, None], pair(chord), pair(xy)).astype(np.float32),
            np.where(on_edge[:, None], pair(truth), pair(xy)).astype(np.float32))


def augment(loop, edges, rng):
    """One random view of a full loop and its occlusion edges: mirror, mild stretch and turn, a
    new starting point. Orientation stays counter clockwise."""
    loop = np.asarray(loop, dtype=np.float64)
    centre = loop.mean(0)
    angle = rng.normal(0, 0.06)
    stretch = np.exp(rng.normal(0, 0.06, 2))
    matrix = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]) * stretch
    mirror = rng.uniform() < 0.5
    if mirror:
        matrix = matrix @ np.diag([-1.0, 1.0])
    move = lambda points: (np.asarray(points, dtype=np.float64) - centre) @ matrix.T
    return move(loop), [None if e is None else move(e) for e in edges], mirror


class Views:
    """Masked and full views of the stored outlines, as batches (for a DataLoader worker)."""

    def __init__(self, data, real_share=0.6, seed=0):
        self.data = data
        self.real_share = real_share
        self.seed = seed

    def sample(self, index, rng):
        loop = self.data["rings"][index].astype(np.float64) / QUANT
        gaps = int(self.data["gaps"][index])
        intervals, edges = [], []
        if gaps and rng.uniform() < self.real_share:
            keep = [g for g in range(gaps) if rng.uniform() < 0.85] or [int(rng.integers(gaps))]
            for g in keep:
                a, b = self.data["intervals"][index, g]
                intervals.append((float(a), float(b)))
                edges.append(self.data["edges"][index, g].astype(np.float64) / QUANT
                             if self.data["has_edge"][index, g] else None)
        else:
            intervals = random_intervals(rng)
            edges = [None] * len(intervals)
        loop, edges, mirror = augment(loop, edges, rng)
        if mirror:                                               # keep the loop counter clockwise
            loop = loop[::-1]
            intervals = [(1.0 - b, 1.0 - a) for a, b in intervals]
            edges = [None if e is None else e[::-1] for e in edges]
        xy, flag, t, chord, truth = masked_view(loop, intervals, edges, rng)
        full = resample_ring(np.roll(loop, int(rng.integers(len(loop))), axis=0))
        return xy, flag, t, chord, truth, full.astype(np.float32)

    def batch(self, indices, rng):
        parts = [self.sample(int(i), rng) for i in indices]
        stack = lambda k, kind: np.stack([p[k] for p in parts]).astype(kind)
        return {"xy": stack(0, np.float32), "flag": stack(1, np.float32), "t": stack(2, np.float32),
                "chord": stack(3, np.float32), "truth": stack(4, np.float32), "full": stack(5, np.float32)}
