"""The completer on real logos: every covered shape of a folder (or zip) of logo SVGs.

    python outline_logo_test.py build <logos.zip | folder> <queries.npz> [--limit N]
    python outline_logo_test.py score <queries.npz> <answers.npz>

A logo file is read with the same reader as the training drawings (`svg_vector_graph.paint_shapes`,
384-pixel frame; files with gradients, transparency, clipping or text are skipped, and counted).
Every filled shape that later shapes cover by 5 to 70 % becomes one query, built from the exact
geometry as in `outline_suite.py`: this tests the completer on real logo shapes, with the true
regions and the true order, not the tracing or the order model. `score` reports the overlap of
the completed shape (visible part, plus the redrawn loop under the cover) with the true shape,
by how much is hidden. Logos are third-party marks: numbers only, nothing drawn.
"""

from __future__ import annotations

import argparse
import pickle
import zipfile
from pathlib import Path

import numpy as np
import shapely

import outline1d as O
import outline1d_queries as Q


def shapes_of(svg_text, size=O.FRAME):
    from lxml import etree

    from prepare_svgs import local_tag
    from render_labels import compute_letterbox_transform
    from svg_vector_graph import paint_shapes

    root = etree.fromstring(svg_text.encode("utf-8"), etree.XMLParser(resolve_entities=False, no_network=True))
    if local_tag(root.tag) != "svg":
        return []
    transform = compute_letterbox_transform(root, target_size=size)
    root.set("viewBox", f"{transform.vb_x} {transform.vb_y} {transform.vb_w} {transform.vb_h}")
    return paint_shapes(root, transform.content_w, transform.content_h, 0.05, 0.05 / 32)[1]


def texts_of(source, limit):
    source = Path(source)
    if source.suffix == ".zip":
        with zipfile.ZipFile(source) as archive:
            names = sorted(n for n in archive.namelist() if n.lower().endswith(".svg"))
            for name in names[: limit or None]:
                yield Path(name).stem, archive.read(name).decode("utf-8", "replace")
    else:
        for path in sorted(source.rglob("*.svg"))[: limit or None]:
            yield path.stem, path.read_text(encoding="utf-8", errors="replace")


def build(args):
    keys, stores, grids, truths, covers, hidden = [], ([], [], [], []), [], [], [], []
    files = unread = with_cover = 0
    for name, text in texts_of(args.source, args.limit):
        files += 1
        try:
            shapes = shapes_of(text)
        except Exception:
            unread += 1
            continue
        found = False
        for k, shape in enumerate(shapes):
            later = [s for s in shapes[k + 1:] if s.intersects(shape)]
            if shape.area < 150 or not later:
                continue
            try:
                cover = shapely.union_all(later)
                visible = shape.difference(cover)
            except Exception:
                continue
            share = 1 - visible.area / shape.area
            if not 0.05 <= share <= 0.70 or visible.is_empty:
                continue
            parts = [p for p in getattr(visible, "geoms", [visible]) if p.geom_type == "Polygon" and p.area >= 20]
            if not parts:
                continue
            try:
                query = Q.outline_query(parts[0], cover) if len(parts) == 1 else Q.chained_query(parts, cover)
            except Exception:
                query = None
            if query is None:
                continue
            keys.append(f"{name}|{k}")
            for store, value in zip(stores, query):
                store.append(value)
            grids.append(O.cover_grid(cover, query[0]))
            truths.append(shapely.to_wkb(shape))
            covers.append(shapely.to_wkb(cover))
            hidden.append(share)
            found = True
        with_cover += found
    xy, flag, t, chord = (np.stack(s) for s in stores)
    np.savez_compressed(args.queries, key=np.array(keys), xy=xy, flag=flag, t=t, chord=chord, cover=np.stack(grids),
                        hidden=np.array(hidden, dtype=np.float32), size=O.FRAME)
    Path(str(args.queries) + ".shapes.pkl").write_bytes(pickle.dumps((truths, covers)))
    print(f"[LOGOS] {files} files, {unread} not readable by the reader (gradients, transparency, clipping, text), "
          f"{with_cover} with a covered shape -> {len(keys)} covered shapes; hidden share median {np.median(hidden):.0%} -> {args.queries}")


def score(args):
    from shapely.geometry import Polygon

    queries, answers = np.load(args.queries), np.load(args.answers)
    assert list(queries["key"]) == list(answers["key"])
    truths, covers = pickle.loads(Path(str(args.queries) + ".shapes.pkl").read_bytes())
    completed = answers["completed"]
    rows = []
    for row in range(len(completed)):
        shape, cover = shapely.from_wkb(truths[row]), shapely.from_wkb(covers[row])
        visible = shape.difference(cover)

        def overlap(loop):
            try:
                done = visible.union(Polygon(loop).buffer(0).intersection(cover)).buffer(0)
                return done.intersection(shape).area / done.union(shape).area
            except Exception:
                return float("nan")

        line = np.where(queries["flag"][row][:, None] > 0.5, queries["chord"][row], queries["xy"][row])
        rows.append((float(queries["hidden"][row]), visible.area / shape.area, overlap(line), overlap(completed[row]),
                     len(getattr(visible, "geoms", [visible]))))
    rows = np.array(rows)
    rows = rows[np.isfinite(rows).all(1)]
    drawings = len({str(k).split("|")[0] for k in queries["key"]})
    if args.rows:                                          # per shape: hidden share, no completion, straight line, completer, pieces
        np.save(args.rows, np.asarray(rows, dtype=np.float64))
    print(f"[LOGOS] {len(rows)} covered shapes in {drawings} logos; overlap of the completed shape with the true one")
    print(f"  {'share hidden':16s} shapes  no completion  straight line  completer  at 0.97 or better")
    for low, high in ((0.05, 0.10), (0.10, 0.25), (0.25, 0.50), (0.50, 0.701), (0.05, 0.701)):
        pick = (rows[:, 0] >= low) & (rows[:, 0] < high)
        if pick.any():
            label = "ALL" if (low, high) == (0.05, 0.701) else f"{low:.0%} to {min(high, 0.70):.0%}"
            print(f"  {label:16s} {pick.sum():5d}      {rows[pick, 1].mean():.3f}         {rows[pick, 2].mean():.3f}       "
                  f"{rows[pick, 3].mean():.3f}       {np.mean(rows[pick, 3] >= 0.97):.0%}")
    one, more = rows[:, 4] == 1, rows[:, 4] > 1
    print(f"  seen as one piece: {one.sum()} shapes, completer {rows[one, 3].mean():.3f}; as several pieces: {more.sum()} shapes, "
          f"completer {rows[more, 3].mean() if more.any() else float('nan'):.3f}")
    print(f"  made worse than no completion by over 0.02: {np.mean(rows[:, 3] < rows[:, 1] - 0.02):.1%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("build")
    one.add_argument("source")
    one.add_argument("queries")
    one.add_argument("--limit", type=int, default=0)
    two = commands.add_parser("score")
    two.add_argument("queries")
    two.add_argument("answers")
    two.add_argument("--rows", default="", help="save the per-shape scores here (.npy)")
    args = parser.parse_args()
    build(args) if args.command == "build" else score(args)


if __name__ == "__main__":
    main()
