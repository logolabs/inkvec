"""The raster completer (`amodal_completer.py`) on the real-logo test of `outline_logo_test.py`.

    python raster_logo_test.py build <logos.zip|folder> <logo_queries.npz> <out_prefix>
    python raster_logo_test.py score <out_prefix> <answers.npz> [--rows outline_rows.npy]

build: for every query of the logo test (key `name|k`: shape k of a logo), the logo painted
from its own shapes at 384 px, the shape's visible mask and the mask of everything painted
later: the exact form of a peel state taken from the SVG. Written as the two files
`amodal_completer.py predict` reads (<out_prefix>_queries.npz, <out_prefix>_export.npz), plus
the true full masks.

score: the completed mask (visible, plus the answer inside the cover) against the true full
mask, by share hidden; beside it the outline completer's per-shape scores if given (those are
overlaps of polygons, these of 384 px masks; "no completion" is printed both ways to show how
far the two measures differ).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import shapely

SIZE = 384


def mask_of(geometry):
    from PIL import Image, ImageDraw

    image = Image.new("1", (SIZE, SIZE), 0)
    draw = ImageDraw.Draw(image)
    for part in getattr(geometry, "geoms", [geometry]):
        if part.geom_type != "Polygon" or part.is_empty:
            continue
        draw.polygon([tuple(p) for p in np.asarray(part.exterior.coords)[:, :2]], fill=1)
        for hole in part.interiors:
            draw.polygon([tuple(p) for p in np.asarray(hole.coords)[:, :2]], fill=0)
    return np.asarray(image, dtype=bool)


def build(args):
    from lxml import etree

    import outline_logo_test as L
    from cleaner_real_test import painted
    from prepare_svgs import local_tag
    from render_labels import compute_letterbox_transform
    from svg_vector_graph import paint_shapes

    queries = np.load(args.queries)
    wanted = {}
    for row, key in enumerate(queries["key"]):
        name, k = str(key).rsplit("|", 1)
        wanted.setdefault(name, []).append((row, int(k)))
    count = len(queries["key"])
    pack = lambda mask: np.packbits(mask.reshape(-1))
    visible, cover, truth = [None] * count, [None] * count, [None] * count
    drawing, pictures = np.zeros(count, np.int32), {}
    for name, text in L.texts_of(args.source, 0):
        if name not in wanted:
            continue
        root = etree.fromstring(text.encode("utf-8"), etree.XMLParser(resolve_entities=False, no_network=True))
        transform = compute_letterbox_transform(root, target_size=SIZE)
        root.set("viewBox", f"{transform.vb_x} {transform.vb_y} {transform.vb_w} {transform.vb_h}")
        _, shapes, paints = paint_shapes(root, transform.content_w, transform.content_h, 0.05, 0.05 / 32)
        number = len(pictures)
        pictures[f"rgb_{number}"] = np.asarray(painted(shapes, paints, 0), dtype=np.uint8)
        for row, k in wanted[name]:
            later = shapes[k + 1:]
            above = shapely.union_all(later)
            visible[row] = pack(mask_of(shapes[k].difference(above)))
            cover[row] = pack(mask_of(above))
            truth[row] = pack(mask_of(shapes[k]))
            drawing[row] = number
    assert all(v is not None for v in visible)
    np.savez_compressed(f"{args.out}_queries.npz", key=queries["key"], drawing=drawing, visible=np.stack(visible), cover=np.stack(cover),
                        truth=np.stack(truth), hidden=queries["hidden"])
    np.savez_compressed(f"{args.out}_export.npz", size=SIZE, **pictures)
    print(f"[RASTER LOGOS] {count} queries in {len(pictures)} logos -> {args.out}_queries.npz, {args.out}_export.npz")


def score(args):
    queries, answers = np.load(f"{args.prefix}_queries.npz"), np.load(args.answers)
    assert list(queries["key"]) == list(answers["key"])
    unpack = lambda packed: np.unpackbits(packed, axis=1)[:, : SIZE * SIZE].astype(bool)
    visible, cover, truth = unpack(queries["visible"]), unpack(queries["cover"]), unpack(queries["truth"])
    prob = answers["prob"].reshape(len(visible), -1)
    done = visible | ((prob >= 128) & cover)
    overlap = lambda a: (a & truth).sum(1) / np.maximum((a | truth).sum(1), 1)
    none, raster = overlap(visible), overlap(done)
    inside = prob[cover.astype(bool)] if False else None
    unsure = np.array([np.mean((p[c] > 51) & (p[c] < 204)) if c.any() else 0.0 for p, c in zip(prob, cover)])
    hidden = queries["hidden"]
    rows = np.load(args.rows) if args.rows else None
    if rows is not None and len(rows) != len(none):
        rows = None
    print(f"[RASTER LOGOS] {len(none)} shapes; overlap of the completed mask with the true one")
    head = f"  {'share hidden':14s} shapes  nothing  raster completer  at 0.97+  worse than nothing"
    print(head + ("  | outline test: nothing  straight join  outline model" if rows is not None else ""))
    for low, high, label in ((0.05, 0.10, "5% to 10%"), (0.10, 0.25, "10% to 25%"), (0.25, 0.50, "25% to 50%"), (0.50, 0.71, "50% to 70%"), (0.0, 1.01, "ALL")):
        pick = (hidden >= low) & (hidden < high)
        line = (f"  {label:14s} {pick.sum():5d}   {none[pick].mean():.3f}      {raster[pick].mean():.3f}          {np.mean(raster[pick] >= 0.97):4.0%}      "
                f"{np.mean(raster[pick] < none[pick] - 0.02):4.0%}")
        if rows is not None:
            line += f"            |  {rows[pick, 1].mean():.3f}     {rows[pick, 2].mean():.3f}         {rows[pick, 3].mean():.3f}"
        print(line)
    if rows is not None:
        best = np.maximum(raster, rows[:, 3])
        print(f"  per shape: raster better than the outline model by over 0.02 on {np.mean(raster > rows[:, 3] + 0.02):.0%}, worse on "
              f"{np.mean(raster < rows[:, 3] - 0.02):.0%}; the better of the two {best.mean():.3f}")
    sure = unsure < 0.1
    print(f"  the completer is sure (under a tenth of the covered pixels between 20% and 80%) on {sure.mean():.0%} of shapes: "
          f"there {raster[sure].mean():.3f} (nothing {none[sure].mean():.3f}); unsure: {raster[~sure].mean():.3f} (nothing {none[~sure].mean():.3f})")
    np.save(f"{args.prefix}_raster_rows.npy", np.stack([hidden, none, raster, unsure], 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("build")
    one.add_argument("source")
    one.add_argument("queries")
    one.add_argument("out")
    two = sub.add_parser("score")
    two.add_argument("prefix")
    two.add_argument("answers")
    two.add_argument("--rows", default="")
    args = parser.parse_args()
    {"build": build, "score": score}[args.command](args)


if __name__ == "__main__":
    main()
