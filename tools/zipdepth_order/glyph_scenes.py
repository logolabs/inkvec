"""Lettering for the outline completer: small SVG scenes of glyphs under covers and over each other.

A logo is as often lettering as it is a mark, and the drawing corpus has little of it: on a
test of capital letters under plain covers the completer scores 0.91 where plain shapes score
0.99, and a T with its bar hidden does not come back at all. The font collection of the logo
project (12,800 open-licence designs, outlines as pen recordings; `font_vae/bundle/data`) is
turned here into drawings the ordinary outline builder reads:

  * one glyph with a cover over part of it (a bar at any angle, a disc, a box), and
  * two or three glyphs of one font set tight enough to overlap.

Every scene is a plain SVG of filled paths in paint order, 384 px square, so the hidden
stretches are real ones and are found exactly as in any other drawing. Families whose name
contains a word of `skip` are left out (the letters test uses DejaVu Sans Bold).
"""

from __future__ import annotations

import glob
import io
import json
import math
import random
import tarfile

CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789&"
SIZE = 384


def contours(recording):
    """A pen recording as contours of ("M" | "L" | "Q" | "C", points...) in font units."""
    out, current, start, last = [], [], None, None
    for step in recording:
        name, points = (step[0], step[1]) if isinstance(step, (list, tuple)) else (step["op"], step.get("pts", []))
        points = [tuple(p) if p is not None else None for p in points]
        if name == "moveTo":
            if current:
                out.append(current)
            start = last = points[0]
            current = [("M", start)]
        elif name == "lineTo":
            current.append(("L", points[0]))
            last = points[0]
        elif name == "curveTo":
            if len(points) == 3:
                current.append(("C", *points))
                last = points[2]
        elif name == "qCurveTo":
            if points and points[-1] is None:              # a contour of off-curve points only
                offs = points[:-1]
                first = ((offs[-1][0] + offs[0][0]) / 2, (offs[-1][1] + offs[0][1]) / 2)
                current = [("M", first)]
                last = first
                points = offs + [first]
            offs, end = points[:-1], points[-1]
            for k, control in enumerate(offs):
                to = end if k == len(offs) - 1 else ((control[0] + offs[k + 1][0]) / 2, (control[1] + offs[k + 1][1]) / 2)
                current.append(("Q", control, to))
                last = to
            if not offs:
                current.append(("L", end))
                last = end
        elif name in ("closePath", "endPath"):
            if current:
                out.append(current)
            current = []
    if current:
        out.append(current)
    return out


def path_of(recording, scale, turn, dx, dy):
    """SVG path data of a glyph: font units scaled, the y axis flipped, turned, moved."""
    cos, sin = math.cos(turn), math.sin(turn)

    def place(point):
        x, y = point[0] * scale, -point[1] * scale
        return f"{x * cos - y * sin + dx:.2f} {x * sin + y * cos + dy:.2f}"

    parts = []
    for contour in contours(recording):
        for command in contour:
            parts.append(command[0] + " ".join(place(p) for p in command[1:]))
        parts.append("Z")
    return "".join(parts)


def box_of(recording):
    xs, ys = [], []
    for contour in contours(recording):
        for command in contour:
            for x, y in command[1:]:
                xs.append(x)
                ys.append(y)
    return (min(xs), min(ys), max(xs), max(ys)) if xs else None


def colour(rng):
    return "#%02x%02x%02x" % tuple(rng.randrange(256) for _ in range(3))


def cover_path(rng, cx, cy, reach):
    """A plain cover somewhere over the glyph: a bar at any angle, a disc, or a box."""
    kind = rng.random()
    ox, oy = cx + rng.uniform(-0.45, 0.45) * reach, cy + rng.uniform(-0.45, 0.45) * reach
    if kind < 0.5:                                              # a bar right across
        angle, half = rng.uniform(0, math.pi), rng.uniform(0.06, 0.22) * reach
        ax, ay, nx, ny = math.cos(angle), math.sin(angle), -math.sin(angle), math.cos(angle)
        corners = [(ox + s * 600 * ax + t * half * nx, oy + s * 600 * ay + t * half * ny) for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        return "M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in corners) + "Z"
    if kind < 0.75:                                             # a disc
        r = rng.uniform(0.18, 0.45) * reach
        return f"M{ox - r:.1f} {oy:.1f}A{r:.1f} {r:.1f} 0 1 0 {ox + r:.1f} {oy:.1f}A{r:.1f} {r:.1f} 0 1 0 {ox - r:.1f} {oy:.1f}Z"
    w, h = rng.uniform(0.2, 0.6) * reach, rng.uniform(0.2, 0.6) * reach
    return f"M{ox - w:.1f} {oy - h:.1f}L{ox + w:.1f} {oy - h:.1f}L{ox + w:.1f} {oy + h:.1f}L{ox - w:.1f} {oy + h:.1f}Z"


def scene(outlines, rng):
    """One SVG scene from a font's {char: recording}, or None."""
    chars = [c for c in CHARS if c in outlines and outlines[c]]
    if len(chars) < 8:
        return None
    paths = []
    if rng.random() < 0.6:                                      # one glyph under a cover
        char = rng.choice(chars)
        box = box_of(outlines[char])
        if box is None or box[2] - box[0] < 1 or box[3] - box[1] < 1:
            return None
        reach = rng.uniform(170, 300)
        scale = reach / max(box[2] - box[0], box[3] - box[1])
        turn = rng.gauss(0, 0.12) if rng.random() < 0.3 else 0.0
        cx, cy = SIZE / 2 + rng.uniform(-25, 25), SIZE / 2 + rng.uniform(-25, 25)
        dx = cx - (box[0] + box[2]) / 2 * scale
        dy = cy + (box[1] + box[3]) / 2 * scale
        paths.append((path_of(outlines[char], scale, turn, dx, dy), colour(rng)))
        paths.append((cover_path(rng, cx, cy, reach), colour(rng)))
    else:                                                       # glyphs of one font, overlapping
        count = rng.choice((2, 2, 3))
        picked = [rng.choice(chars) for _ in range(count)]
        boxes = [box_of(outlines[c]) for c in picked]
        if any(b is None or b[3] - b[1] < 1 or b[2] - b[0] < 1 for b in boxes):
            return None
        height = max(b[3] - b[1] for b in boxes)
        scale = rng.uniform(150, 240) / height
        widths = [(b[2] - b[0]) * scale for b in boxes]
        overlap = rng.uniform(0.15, 0.55)
        total = sum(widths) - overlap * sum(min(a, b) for a, b in zip(widths[:-1], widths[1:]))
        x = SIZE / 2 - total / 2
        order = list(range(count))
        rng.shuffle(order)                                      # paint order need not be reading order
        placed = {}
        for k, (char, box, width) in enumerate(zip(picked, boxes, widths)):
            dx = x - box[0] * scale
            dy = SIZE / 2 + (box[1] + box[3]) / 2 * scale + rng.uniform(-18, 18)
            placed[k] = (path_of(outlines[char], scale, 0.0, dx, dy), colour(rng))
            if k + 1 < count:
                x += width - overlap * min(width, widths[k + 1])
        paths = [placed[k] for k in order]
    body = "".join(f'<path d="{d}" fill="{fill}"/>' for d, fill in paths)
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {SIZE} {SIZE}">{body}</svg>'


def scenes(directory, per_font=16, seed=0, skip=("dejavu",), limit=0):
    """SVG texts, `per_font` scenes from every training font of the collection."""
    import zstandard

    rng = random.Random(seed)
    unpack = zstandard.ZstdDecompressor()
    made = 0
    for shard in sorted(glob.glob(f"{directory}/shard-*.tar")):
        meta = {}
        with tarfile.open(shard, "r") as tar:
            for member in tar:
                stem, _, kind = member.name.rpartition(".")
                if kind == "json":
                    meta[stem] = json.loads(tar.extractfile(member).read())
                elif kind == "outlines":
                    info = meta.get(stem, {})
                    family = str(info.get("family", "")).lower()
                    if info.get("split") != "train" or any(word in family for word in skip):
                        continue
                    try:
                        outlines = json.loads(unpack.decompress(tar.extractfile(member).read()))
                    except Exception:
                        continue
                    for _ in range(per_font):
                        try:
                            text = scene(outlines, rng)
                        except Exception:
                            text = None
                        if text:
                            made += 1
                            yield text
                            if limit and made >= limit:
                                return


if __name__ == "__main__":
    import sys

    count = 0
    for count, text in enumerate(scenes(sys.argv[1], per_font=2, limit=int(sys.argv[2]) if len(sys.argv) > 2 else 6), 1):
        if count <= 2:
            print(text[:400])
    print("scenes", count)
