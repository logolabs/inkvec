"""The other shapes of the drawing for a set of test queries, as `outline_scene.py` reads them.

    python scene_queries.py logos <logos.zip|folder> <queries.npz> <out.npz>
    python scene_queries.py suite <queries.npz> <out.npz>

Per query: up to 8 neighbours, chosen as in training (the nearest by box distance among the 32
shapes round it in paint order, none further than half its size), each as its VISIBLE outline
(the shape minus everything painted later; its largest piece) at 64 points in the drawing's
frame, and whether it is painted later (above, +1) or earlier (below, -1). For the logo test the
order is the artist's paint order, so this is the best case for the order; `--flip` in the
answering script shows what a wrong order costs.

Saved: near float32 [Q, 8, 64, 2], above float32 [Q, 8], valid float32 [Q, 8].
"""

from __future__ import annotations

import argparse

import numpy as np
import shapely

import outline1d as O

NEAR, DOTS, WINDOW = 8, 64, 32


def seen_ring(shape, later):
    """The visible outline of a shape under the shapes painted later, DOTS points, or None."""
    try:
        visible = shape.difference(shapely.union_all(later)) if later else shape
    except Exception:
        return None
    parts = [p for p in getattr(visible, "geoms", [visible]) if p.geom_type == "Polygon" and p.area >= 20]
    if not parts:
        return None
    return O.resample_ring(np.asarray(max(parts, key=lambda p: p.area).exterior.coords)[:-1], DOTS)


def choose(xy, k, rings):
    """Neighbours of shape k among `rings` (paint order; None where a shape is not seen)."""
    near, above, valid = np.zeros((NEAR, DOTS, 2), np.float32), np.zeros(NEAR, np.float32), np.zeros(NEAR, np.float32)
    count = len(rings)
    low = max(0, min(k - WINDOW // 2, count - WINDOW))
    mine_low, mine_high = xy.min(0), xy.max(0)
    size = float((mine_high - mine_low).max())
    found = []
    for j in range(low, min(low + WINDOW, count)):
        if j == k or rings[j] is None:
            continue
        gap = np.maximum(np.maximum(mine_low - rings[j].max(0), rings[j].min(0) - mine_high), 0)
        apart = float(np.hypot(*gap))
        if apart < 0.5 * size:
            found.append((apart, j))
    for slot, (_, j) in enumerate(sorted(found)[:NEAR]):
        near[slot], above[slot], valid[slot] = rings[j], 1.0 if j > k else -1.0, 1.0
    return near, above, valid


def logos(args):
    import outline_logo_test as L

    queries = np.load(args.queries)
    wanted = {}
    for row, key in enumerate(queries["key"]):
        name, k = str(key).rsplit("|", 1)
        wanted.setdefault(name, []).append((row, int(k)))
    count = len(queries["key"])
    near, above, valid = np.zeros((count, NEAR, DOTS, 2), np.float32), np.zeros((count, NEAR), np.float32), np.zeros((count, NEAR), np.float32)
    for name, text in L.texts_of(args.source, 0):
        if name not in wanted:
            continue
        shapes = L.shapes_of(text)
        rings = [seen_ring(shape, [s for s in shapes[j + 1:] if s.intersects(shape)]) if shape.area >= 20 else None
                 for j, shape in enumerate(shapes)]
        for row, k in wanted[name]:
            near[row], above[row], valid[row] = choose(queries["xy"][row], k, rings)
    np.savez_compressed(args.out, key=queries["key"], near=near, above=above, valid=valid)
    print(f"[SCENE] {count} queries: with a neighbour {np.mean(valid.any(1)):.0%}, with one above {np.mean(((valid > 0) & (above > 0)).any(1)):.0%}, "
          f"neighbours a query {valid.sum(1).mean():.1f} -> {args.out}")


def suite(args):
    import outline_suite as S

    queries = np.load(args.queries)
    covers = S.turned(S.covers(), (float(queries["turn"]) if "turn" in queries else 0.0))
    count = len(queries["key"])
    near, above, valid = np.zeros((count, NEAR, DOTS, 2), np.float32), np.zeros((count, NEAR), np.float32), np.zeros((count, NEAR), np.float32)
    for row, key in enumerate(queries["key"]):
        cover = covers[str(key).split("|")[1].split("#")[0]]
        ring = O.resample_ring(np.asarray(cover.exterior.coords)[:-1], DOTS)
        near[row, 0], above[row, 0], valid[row, 0] = ring, 1.0, 1.0          # the one other shape of a suite scene is its cover
    np.savez_compressed(args.out, key=queries["key"], near=near, above=above, valid=valid)
    print(f"[SCENE] {count} suite queries, each with its cover -> {args.out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("logos")
    one.add_argument("source")
    one.add_argument("queries")
    one.add_argument("out")
    two = sub.add_parser("suite")
    two.add_argument("queries")
    two.add_argument("out")
    args = parser.parse_args()
    {"logos": logos, "suite": suite}[args.command](args)


if __name__ == "__main__":
    main()
