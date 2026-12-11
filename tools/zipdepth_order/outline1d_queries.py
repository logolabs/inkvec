"""Real queries for the outline model: half-hidden outlines taken from Inkvec's regions.

    python outline1d_queries.py <export.npz> <out.npz> --exe inkvec.exe --cache DIR [--gate 0.1]

For every unit of `amodal_queries.units_of` that is ONE Inkvec region (a shape seen as several
pieces needs chaining, which is not built), the region's outer outline becomes the model's
input: 1,024 points evenly spaced, each flagged as the shape's own edge or as an occlusion edge
(within 0.75 px of a region the order model puts above it), with the fraction along its
occlusion stretch and the straight line between the two junctions, exactly as the training
views carry them. Coordinates are the picture's own pixels. Keys are those of
`amodal_queries.py`, so the answers plug into the same harness.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

import amodal_inkvec as A
import outline1d as O
from amodal_candidates import traced
from amodal_queries import unit_key, units_of

DENSE = 2 * O.POINTS


def own_stretches(polygon, cover):
    """The stretches of a visible polygon's outline that are the shape's own edge (not within
    0.75 px of the cover), each as a polyline walked counter clockwise."""
    largest = max(getattr(polygon, "geoms", [polygon]), key=lambda part: part.area)
    ring = np.asarray(orient(largest, 1.0).exterior.coords)[:-1]
    if len(ring) < 3:
        return []
    count = max(64, int(largest.exterior.length * 2))
    dense = O.resample_ring(ring, count)
    hidden = shapely.distance(shapely.points(dense), cover) < 0.75
    if hidden.all():
        return []
    if not hidden.any():
        return [dense]
    first = int(np.flatnonzero(hidden & ~np.roll(hidden, 1))[0])            # start of a hidden run
    dense, hidden = np.roll(dense, -first, axis=0), np.roll(hidden, -first)
    edges = np.flatnonzero(np.diff(np.r_[1, hidden.astype(np.int8), 1]))   # own runs: hidden[start:stop] is False
    return [dense[start:stop] for start, stop in zip(edges[::2], edges[1::2]) if stop - start >= 3]


def chained_query(polygons, cover):
    """One loop for a shape seen as several pieces: every piece's own edge, joined in the order
    the outline runs. From the end of one stretch the loop jumps to the nearest start of a
    stretch not yet used; each jump is a gap with the straight line across it as starting guess,
    which is how the training views show a shape that a cover cuts in two."""
    stretches = [s for polygon in polygons for s in own_stretches(polygon, cover)]
    if len(stretches) < 2 or any(len(s) < 3 for s in stretches):
        return None
    order, left = [0], set(range(1, len(stretches)))
    while left:
        end = stretches[order[-1]][-1]
        nearest = min(left, key=lambda k: float(np.linalg.norm(stretches[k][0] - end)))
        order.append(nearest)
        left.discard(nearest)
    points, hidden = [], []
    for at, k in enumerate(order):
        own = stretches[k]
        following = stretches[order[(at + 1) % len(order)]][0]
        jump = float(np.linalg.norm(following - own[-1]))
        steps = max(4, int(jump * 2))
        fraction = (np.arange(1, steps + 1) / (steps + 1))[:, None]
        points += [own, own[-1] + (following - own[-1]) * fraction]
        hidden += [np.zeros(len(own), dtype=bool), np.ones(steps, dtype=bool)]
    return loop_query(np.vstack(points), np.concatenate(hidden))


def ring_stretches(ring, cover, touch=0.75):
    """The own stretches of one ring (walked as given), and whether the whole ring is own."""
    points = np.asarray(ring.coords)[:-1]
    if len(points) < 3:                                   # a triangle has three
        return [], False
    dense = O.resample_ring(points, max(64, int(ring.length * 2)))
    hidden = shapely.distance(shapely.points(dense), cover) < touch
    if hidden.all():
        return [], False
    if not hidden.any():
        return [], True
    first = int(np.flatnonzero(hidden & ~np.roll(hidden, 1))[0])
    dense, hidden = np.roll(dense, -first, axis=0), np.roll(hidden, -first)
    edges = np.flatnonzero(np.diff(np.r_[1, hidden.astype(np.int8), 1]))
    runs = list(zip(edges[::2], edges[1::2]))
    out = []
    for number, (start, stop) in enumerate(runs):
        # With each own stretch goes the cover's edge that follows it on this ring, up to the
        # next own stretch (the ring starts on a hidden run, which follows the last stretch).
        after = dense[stop:runs[number + 1][0]] if number + 1 < len(runs) else dense[:runs[0][0]]
        out.append((dense[start:stop], after))
    if any(len(own) < 3 for own, _ in out):
        # A stretch too short to carry a direction is dropped with the edge after it; its
        # neighbours are then no longer next to each other on the ring and get a straight join.
        return [(own, None) for own, _ in out if len(own) >= 3], False
    return out, False


def loops_of(polygons, cover):
    """The loops of a shape seen as one or more pieces, with or without counters:
    [(query, role)], role +1 for an outer loop and -1 for a counter, largest first.

    Every ring of every piece is walked with the shape on its left (outer rings counter
    clockwise, counters clockwise). Its stretches that are the shape's own edge end where the
    cover begins. Each end is then joined to the start it most plausibly continues into: near,
    and reachable without a sharp turn (the cost is the distance, raised by the turns at both
    ends; the best pairing overall is found as an assignment). Following the joins closes one
    loop per outline of the true shape: the outer outline, and each counter the cover crosses.
    A join is a hidden stretch with a straight line as its starting guess, as in training."""
    from scipy.optimize import linear_sum_assignment

    stretches, edge_after, next_on_ring = [], [], []
    for polygon in polygons:
        for part in getattr(polygon, "geoms", [polygon]):
            if part.is_empty or part.geom_type != "Polygon":
                continue
            part = orient(part, 1.0)
            for ring in [part.exterior, *part.interiors]:
                found = ring_stretches(ring, cover)[0]
                first = len(stretches)
                for number, (own, after) in enumerate(found):
                    stretches.append(own)
                    edge_after.append(after)
                    next_on_ring.append(first + (number + 1) % len(found))
    if not stretches:
        return []
    unit = lambda v: v / max(float(np.linalg.norm(v)), 1e-9)
    # Directions over about 12 px of edge (points are half a pixel apart): a traced edge is too
    # rough near a junction for a shorter reach to mean anything.
    ends = [(s[-1], unit(s[-1] - s[max(len(s) - 25, 0)])) for s in stretches]
    starts = [(s[0], unit(s[min(24, len(s) - 1)] - s[0])) for s in stretches]
    cost = np.zeros((len(stretches), len(stretches)))
    for i, (end, leaving) in enumerate(ends):
        for j, (start, arriving) in enumerate(starts):
            across = start - end
            reach = float(np.linalg.norm(across))
            way = unit(across) if reach > 1e-6 else leaving
            turn = np.arccos(np.clip(leaving @ way, -1, 1)) + np.arccos(np.clip(way @ arriving, -1, 1))
            cost[i, j] = reach * (1 + 3.0 * turn / np.pi) + 6.0 * turn       # a join that doubles back is dear
    _, follow = linear_sum_assignment(cost)
    loops, used = [], set()
    for first in range(len(stretches)):
        if first in used:
            continue
        chain, at = [], first
        while at not in used:
            used.add(at)
            chain.append(at)
            at = int(follow[at])
        points, hidden = [], []
        for position, k in enumerate(chain):
            own = stretches[k]
            target = chain[(position + 1) % len(chain)]
            following = stretches[target][0]
            if next_on_ring[k] == target and edge_after[k] is not None and len(edge_after[k]) >= 2:
                join = edge_after[k]                       # the cover's own edge between two neighbours on one ring
            else:
                jump = float(np.linalg.norm(following - own[-1]))
                steps = max(4, int(jump * 2))
                join = own[-1] + (following - own[-1]) * (np.arange(1, steps + 1) / (steps + 1))[:, None]
            points += [own, join]
            hidden += [np.zeros(len(own), dtype=bool), np.ones(len(join), dtype=bool)]
        points, hidden = np.vstack(points), np.concatenate(hidden)
        x, y = points[:, 0], points[:, 1]
        area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
        loops.append((points, hidden, area))
    outer = np.sign(max(loops, key=lambda item: abs(item[2]))[2]) or 1.0
    out = []
    for points, hidden, area in sorted(loops, key=lambda item: -abs(item[2])):
        role = 1 if np.sign(area) == outer else -1
        if role < 0:                                       # a counter is walked the other way: turn it round
            points, hidden = points[::-1], hidden[::-1]
        query = loop_query(points, hidden)
        if query is not None:
            out.append((query, role))
    return out


def outline_query(polygon, cover):
    """(xy, flag, t, chord) over POINTS points for one visible polygon and its cover, or None."""
    largest = max(getattr(polygon, "geoms", [polygon]), key=lambda part: part.area)
    ring = np.asarray(orient(largest, 1.0).exterior.coords)[:-1]
    if len(ring) < 4:
        return None
    dense = O.resample_ring(ring, DENSE)
    return loop_query(dense, shapely.distance(shapely.points(dense), cover) < 0.75)


def loop_query(loop, hidden):
    """The model's input from a closed loop of points and which of them lie in a gap."""
    step = np.linalg.norm(np.diff(np.vstack([loop, loop[:1]]), axis=0), axis=1)
    along = np.concatenate([[0.0], np.cumsum(step)])
    where = np.arange(DENSE) / DENSE * along[-1]
    index = np.clip(np.searchsorted(along, where, side="right") - 1, 0, len(loop) - 1)
    closed = np.vstack([loop, loop[:1]])
    dense = np.stack([np.interp(where, along, closed[:, 0]), np.interp(where, along, closed[:, 1])], axis=1)
    hidden = np.asarray(hidden, dtype=bool)[index]
    if hidden.all() or hidden.sum() < 4 or (~hidden).sum() < 8:
        return None
    first = int(np.flatnonzero(~hidden & np.roll(hidden, 1))[0])          # an own point right after a stretch
    dense, hidden = np.roll(dense, -first, axis=0), np.roll(hidden, -first)
    t = np.zeros(DENSE)
    chord = dense.copy()
    edges = np.flatnonzero(np.diff(np.r_[0, hidden.astype(np.int8), 0]))
    for start, stop in zip(edges[::2], edges[1::2]):                      # hidden[start:stop]
        a, b = dense[start - 1], dense[stop % DENSE]
        path = np.vstack([a, dense[start:stop], b])
        along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
        fraction = along[1:-1] / max(along[-1], 1e-9)
        t[start:stop] = fraction
        chord[start:stop] = a + (b - a) * fraction[:, None]
    keep = slice(None, None, DENSE // O.POINTS)
    return dense[keep].astype(np.float32), hidden[keep].astype(np.float32), t[keep].astype(np.float32), chord[keep].astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("export", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--gate", type=float, default=0.1)
    parser.add_argument("--loops", action="store_true",
                        help="one loop per outline of the shape (outer outline and counters), joined across the cover by "
                             "good continuation; extra loops get the key '<unit>#<n>'")
    parser.add_argument("--chain", action=argparse.BooleanOptionalAction, default=True,
                        help="chain a shape seen as several pieces into one loop")
    args = parser.parse_args()
    table = np.load(args.export)
    infos = json.loads(str(table["index"]))
    size = int(table["size"])
    keys, xy, flag, t, chord, grids, roles = [], [], [], [], [], [], []
    units = pieces = chained = 0
    for index, info in enumerate(infos):
        item = traced(table, index, args.exe, args.cache, size, "t")
        if "failed" in item:
            continue
        pred = table[f"pred_{index}"].astype(np.float32)
        owner = table[f"owner_{index}"].astype(np.int32)
        full = A.unpack(table, "full", index, (info["shapes"], size, size))
        for members, over in units_of(item, pred, owner, full, args.gate).items():
            units += 1
            cover = unary_union([item["polygons"][b] for b in over])
            if args.loops:
                found = loops_of([item["polygons"][m] for m in members], cover)
                pieces += len(members) != 1
                chained += len(members) != 1 and bool(found)
                for number, (query, role) in enumerate(found):
                    keys.append(unit_key(index, members) + (f"#{number}" if number else ""))
                    roles.append(role)
                    grids.append(O.cover_grid(cover, query[0]))
                    for store, value in zip((xy, flag, t, chord), query):
                        store.append(value)
                continue
            roles.append(1)
            if len(members) != 1:
                pieces += 1
                query = chained_query([item["polygons"][m] for m in members], cover) if args.chain else None
                chained += query is not None
            else:
                query = outline_query(item["polygons"][members[0]], cover)
            if query is None:
                continue
            keys.append(unit_key(index, members))
            grids.append(O.cover_grid(cover, query[0]))       # the room under the cover, in the query's own window
            for store, value in zip((xy, flag, t, chord), query):
                store.append(value)
    np.savez_compressed(args.out, key=np.array(keys), xy=np.stack(xy), flag=np.stack(flag), t=np.stack(t),
                        chord=np.stack(chord), cover=np.stack(grids), role=np.array(roles[: len(keys)], dtype=np.int8), size=size)
    share = float(np.mean([f.mean() for f in flag]))
    print(f"[OUTLINE QUERIES] {len(keys)} outlines from {units} units ({pieces} units are several pieces, of which "
          f"{chained} were chained into one loop); {share:.0%} of their points lie in a gap -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
