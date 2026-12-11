"""The customer's first test: plain shapes half hidden under plain covers.

    python outline_suite.py build <queries.npz>
    python outline_suite.py score <queries.npz> <answers.npz> [--clean] [--sheet out.png]

Someone who tries layer completion starts with the obvious: a circle behind a bar, a square with
a disc over one corner, a star behind a square. If a circle does not come back as a circle the
feature is not believed, whatever an average says. `build` makes those scenes (16 shapes x 6
covers, kept where 5 to 70 % of the shape is hidden and something of it shows) as queries of the
same kind as `outline1d_queries.py`, from exact geometry in a 384-pixel frame. `score` reports,
per shape and overall: the overlap of the completed shape with the true one, and how many curves
a hidden stretch needs once cleaned (`outline_clean.py`).

The completed shape is what the pipeline would keep: the visible part, plus the redrawn loop
where it lies under the cover.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import Point, Polygon, box

import outline1d as O
import outline1d_queries as Q

C = 192.0


def regular(sides, radius, turn=0.0):
    angles = turn + np.arange(sides) * 2 * np.pi / sides
    return Polygon(np.stack([C + radius * np.cos(angles), C + radius * np.sin(angles)], 1))


def star(points, outer, inner):
    angles = -np.pi / 2 + np.arange(2 * points) * np.pi / points
    radius = np.where(np.arange(2 * points) % 2 == 0, outer, inner)
    return Polygon(np.stack([C + radius * np.cos(angles), C + radius * np.sin(angles)], 1))


def heart(size):
    t = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    x = 16 * np.sin(t) ** 3
    y = -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))
    return Polygon(np.stack([C + x * size / 17, C + y * size / 17], 1))


def shapes():
    disc = Point(C, C).buffer(100, 128)
    return {
        "circle": disc,
        "ellipse": affinity.scale(disc, 1.25, 0.7),
        "tilted ellipse": affinity.rotate(affinity.scale(disc, 1.25, 0.65), 30),
        "square": box(C - 90, C - 90, C + 90, C + 90),
        "rectangle": box(C - 120, C - 65, C + 120, C + 65),
        "rounded rectangle": box(C - 85, C - 40, C + 85, C + 40).buffer(28, 32),
        "pill": box(C - 70, C - 0.01, C + 70, C + 0.01).buffer(55, 64),
        "triangle": regular(3, 115, -np.pi / 2),
        "diamond": regular(4, 110, 0.0),
        "pentagon": regular(5, 105, -np.pi / 2),
        "hexagon": regular(6, 105, 0.0),
        "star": star(5, 115, 50),
        "cross": box(C - 35, C - 105, C + 35, C + 105).union(box(C - 105, C - 35, C + 105, C + 35)),
        "heart": heart(105),
        "half disc": disc.intersection(box(0, C - 20, 400, 400)),
        "crescent": disc.difference(Point(C + 55, C - 35).buffer(85, 128)),
    }


def letters():
    """Capital letters as shapes (DejaVu Sans Bold through matplotlib), about 210 px tall: a
    logo is as often lettering as it is a mark. A letter's counters are kept as holes."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath

    out = {}
    for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        rings = [np.asarray(ring) for ring in TextPath((0, 0), letter, size=100, prop=FontProperties(family="DejaVu Sans", weight="bold")).to_polygons()]
        rings = [ring for ring in rings if len(ring) >= 4]
        solid = max(rings, key=lambda ring: Polygon(ring).area)
        holes = [ring for ring in rings if ring is not solid and Polygon(solid).contains(Polygon(ring).representative_point())]
        shape = Polygon(solid, holes).buffer(0)
        low_x, low_y, high_x, high_y = shape.bounds
        scale = 210 / max(high_x - low_x, high_y - low_y)
        shape = affinity.scale(shape, scale, -scale, origin=(0, 0))                 # font y runs up, pictures run down
        low_x, low_y, high_x, high_y = shape.bounds
        out[letter] = affinity.translate(shape, C - (low_x + high_x) / 2, C - (low_y + high_y) / 2)
    return out


SETS = {"plain": lambda: shapes(), "letters": lambda: letters()}


def covers():
    return {
        "bar across the middle": box(0, C - 22, 384, C + 22),
        "bar across the top": box(0, C - 110, 384, C - 45),
        "upright bar off centre": box(C + 30, 0, C + 75, 384),
        "disc on the right edge": Point(C + 100, C).buffer(60, 96),
        "disc on the lower left": Point(C - 75, C + 75).buffer(65, 96),
        "square on the upper right": box(C + 25, C - 130, C + 140, C - 15),
    }


def turned(geometries, degrees):
    """Every scene turned about the frame's centre: a drawing need not sit upright."""
    return {name: affinity.rotate(g, degrees, origin=(C, C)) for name, g in geometries.items()}


def build(args):
    keys, stores, grids, truths, hidden = [], ([], [], [], []), [], [], []
    for shape_name, shape in turned(SETS[args.set](), args.turn).items():
        for cover_name, cover in turned(covers(), args.turn).items():
            visible = shape.difference(cover)
            share = 1 - visible.area / shape.area
            if not 0.05 <= share <= 0.70 or visible.is_empty:
                continue
            parts = [p for p in getattr(visible, "geoms", [visible]) if p.area >= 20]
            if args.loops:
                found = [query for query, _ in Q.loops_of(parts, cover)]
            else:
                found = [Q.outline_query(parts[0], cover) if len(parts) == 1 else Q.chained_query(parts, cover)]
            if not found or found[0] is None:
                continue
            for number, query in enumerate(found):
                keys.append(f"{shape_name}|{cover_name}" + (f"#{number}" if number else ""))
                for store, value in zip(stores, query):
                    store.append(value)
                grids.append(O.cover_grid(cover, query[0]))
                truths.append(O.resample_ring(np.asarray(shape.exterior.coords)[:-1], 512).astype(np.float32))
                hidden.append(share)
    xy, flag, t, chord = (np.stack(s) for s in stores)
    np.savez_compressed(args.queries, key=np.array(keys), xy=xy, flag=flag, t=t, chord=chord, cover=np.stack(grids),
                        truth=np.stack(truths), hidden=np.array(hidden, dtype=np.float32), size=384, turn=args.turn, set=args.set)
    print(f"[SUITE] {len(keys)} scenes ({args.set}) under {len(covers())} covers; "
          f"hidden share median {np.median(hidden):.0%} -> {args.queries}")


def completed_shape(shape, cover, loop, more=()):
    """The visible part plus what the redrawn loops enclose under the cover. `more`: further
    loops of the same shape (counters and other outlines), combined by the even-odd rule."""
    visible = shape.difference(cover)
    redrawn = Polygon(loop).buffer(0)
    for other in more:
        redrawn = redrawn.symmetric_difference(Polygon(other).buffer(0))
    return visible.union(redrawn.intersection(cover)).buffer(0)


def score(args):
    import outline_clean as K

    queries, answers = np.load(args.queries), np.load(args.answers)
    assert list(queries["key"]) == list(answers["key"])
    completed = answers["completed"] if "completed" in answers else answers["one"]
    turn = float(queries["turn"]) if "turn" in queries else 0.0
    table, all_shapes, all_covers = {}, turned(SETS[str(queries["set"]) if "set" in queries else "plain"](), turn), turned(covers(), turn)
    rows, kinds = [], []
    all_keys = [str(k) for k in queries["key"]]
    for row, key in enumerate(queries["key"]):
        if "#" in str(key):
            continue                                        # a further loop of the scene before it
        shape_name, cover_name = str(key).split("|")
        extra = [r for r, k in enumerate(all_keys) if k.startswith(str(key) + "#")]
        shape, cover = all_shapes[shape_name], all_covers[cover_name]
        loop = completed[row]
        cleaned, curves = K.clean_loop(queries["xy"][row], queries["flag"][row], loop, tolerance=args.tolerance,
                                       smooth=args.smooth, snap=not args.no_snap, kinds=kinds, cover=queries["cover"][row])
        used = cleaned if args.clean else loop
        line = np.where(queries["flag"][row][:, None] > 0.5, queries["chord"][row], queries["xy"][row])
        iou = lambda poly: poly.intersection(shape).area / poly.union(shape).area
        rows.append(dict(shape=shape_name, cover=cover_name, hidden=float(queries["hidden"][row]),
                         none=iou(shape.difference(cover)), line=iou(completed_shape(shape, cover, line)),
                         model=iou(completed_shape(shape, cover, used, [completed[r] for r in extra])),
                         curves=float(np.mean([len(c) for c in curves])),
                         loop=used.tolist()))
    print(f"[SUITE] {len(rows)} scenes; overlap of the completed shape with the true one "
          f"({'cleaned' if args.clean else 'raw'} answers)")
    print(f"  {'shape':20s} scenes  no completion  straight line  model   curves per stretch")
    for name in all_shapes:
        mine = [r for r in rows if r["shape"] == name]
        if mine:
            print(f"  {name:20s} {len(mine):4d}      {np.mean([r['none'] for r in mine]):.3f}         "
                  f"{np.mean([r['line'] for r in mine]):.3f}       {np.mean([r['model'] for r in mine]):.3f}   {np.mean([r['curves'] for r in mine]):.1f}")
    mean = lambda k: float(np.mean([r[k] for r in rows]))
    print(f"  {'ALL':20s} {len(rows):4d}      {mean('none'):.3f}         {mean('line'):.3f}       {mean('model'):.3f}   {mean('curves'):.1f}")
    print(f"  scenes at 0.97 or better: {np.mean([r['model'] >= 0.97 for r in rows]):.0%}; below 0.90: "
          f"{np.mean([r['model'] < 0.90 for r in rows]):.0%}; worst: "
          + ", ".join(f"{r['shape']} / {r['cover']} {r['model']:.2f}" for r in sorted(rows, key=lambda r: r['model'])[:4]))
    print("  hidden stretches became: " + ", ".join(f"{k} {kinds.count(k)}" for k in sorted(set(kinds))))
    if args.json:
        json.dump(rows, open(args.json, "w"))
    if args.sheet:
        from PIL import Image, ImageDraw

        cell, per_row = 192, len(all_covers)
        names = list(all_shapes)
        sheet = Image.new("RGB", (per_row * cell, len(names) * cell), (255, 255, 255))
        draw = ImageDraw.Draw(sheet)
        for r in rows:
            ox, oy = list(all_covers).index(r["cover"]) * cell, names.index(r["shape"]) * cell
            place = lambda coords: [(ox + x / 2, oy + y / 2) for x, y in np.asarray(coords)[:, :2]]
            draw.polygon(place(all_shapes[r["shape"]].exterior.coords), fill=(225, 225, 225))
            cover = all_covers[r["cover"]]
            draw.polygon(place(cover.exterior.coords), outline=(120, 150, 220))
            draw.line(place(r["loop"]) + place(r["loop"][:1]), fill=(220, 60, 40), width=2)
            draw.text((ox + 4, oy + 2), f"{r['model']:.2f}", fill=(0, 0, 0))
        sheet.save(args.sheet)
        print(f"  sheet -> {args.sheet}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("build")
    one.add_argument("queries")
    one.add_argument("--turn", type=float, default=0.0, help="turn every scene by this many degrees")
    one.add_argument("--set", choices=("plain", "letters"), default="plain")
    one.add_argument("--loops", action="store_true", help="one loop per outline of the shape, counters included")
    two = commands.add_parser("score")
    two.add_argument("queries")
    two.add_argument("answers")
    two.add_argument("--clean", action="store_true")
    two.add_argument("--no_snap", action="store_true")
    two.add_argument("--tolerance", type=float, default=1.0)
    two.add_argument("--smooth", type=float, default=5.0)
    two.add_argument("--json", default="")
    two.add_argument("--sheet", default="")
    args = parser.parse_args()
    build(args) if args.command == "build" else score(args)


if __name__ == "__main__":
    main()
