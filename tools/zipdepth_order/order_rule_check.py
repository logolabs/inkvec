"""Can a geometric rule say which of two touching regions is on top, without the order model?

    python order_rule_check.py <export.npz> --exe inkvec.exe --cache DIR

The rule is the oldest cue of occlusion, the T-junction (Guzman 1968; Kellman and Shipley 1991):
where the border between two regions ends, the region on top keeps its outline running
smoothly through that point, and the region underneath has a corner there, because its outline
was cut. Per pair of touching Inkvec regions:

  * at each end of their shared border, the turn of each region's own outline is measured over
    `reach` pixels either side; the region that turns less by `margin` degrees gets a vote;
  * a region whose whole outline is the shared border lies inside the other, and is on top.

Scored against the artist's file on pairs whose artist shapes overlap, beside the order model
(Depth Anything V2 Small fine-tune) on the same pairs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import Point

import amodal_inkvec as A
from amodal_candidates import traced


def turn_at(ring, point, reach):
    """Degrees the closed ring turns at `point`, measured `reach` along it either side."""
    length = ring.length
    if length < 4 * reach:
        return None
    s = ring.project(point)
    a, b, c = (np.asarray(ring.interpolate((s + d) % length).coords[0]) for d in (-reach, 0.0, reach))
    u, v = b - a, c - b
    cos = float(u @ v) / max(float(np.linalg.norm(u) * np.linalg.norm(v)), 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


def rule(a, b, reach=5.0, margin=20.0, touch=0.75):
    """> 0: b is on top of a; < 0: a on top; 0: no call. The size is the number of votes."""
    ring_a, ring_b = a.exterior, b.exterior
    shared = ring_a.intersection(b.buffer(touch))
    if shared.is_empty or shared.length < 6:
        return 0.0
    if shared.length >= 0.93 * ring_b.length:
        return 2.0
    if ring_b.intersection(a.buffer(touch)).length >= 0.93 * ring_a.length:
        return -2.0
    votes = 0.0
    for line in shapely.get_parts(shapely.line_merge(shared)):
        if line.geom_type != "LineString" or line.length < 3:
            continue
        for end in (line.coords[0], line.coords[-1]):
            point = Point(end)
            turn_a, turn_b = turn_at(ring_a, point, reach), turn_at(ring_b, point, reach)
            if turn_a is None or turn_b is None:
                continue
            if turn_a - turn_b > margin:
                votes += 1                                  # a has the corner: a is underneath
            elif turn_b - turn_a > margin:
                votes -= 1
    return votes


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("export", type=Path)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    table = np.load(args.export)
    infos = json.loads(str(table["index"]))
    size = int(table["size"])
    rows = []
    for index, info in enumerate(infos):
        item = traced(table, index, args.exe, args.cache, size, "t")
        if "failed" in item:
            continue
        polygons, labels, ground = item["polygons"], item["labels"], item["ground"]
        pred = table[f"pred_{index}"].astype(np.float32)
        owner = table[f"owner_{index}"].astype(np.int32)
        full = A.unpack(table, "full", index, (info["shapes"], size, size))
        heights, _ = A.heights_of(pred, labels, ground)
        twin = {}
        for region in range(len(polygons)):
            if region == ground or polygons[region].is_empty:
                continue
            inside = (labels == region) & (owner >= 0)
            if inside.sum() < 4:
                continue
            counts = np.bincount(owner[inside], minlength=len(full))
            if counts.max() >= 0.5 * (labels == region).sum():
                twin[region] = int(counts.argmax())
        regions = sorted(twin)
        solid = {r: max(getattr(polygons[r], "geoms", [polygons[r]]), key=lambda g: g.area) for r in regions}
        for i, a in enumerate(regions):
            for b in regions[i + 1:]:
                if twin[a] == twin[b] or (full[twin[a]] & full[twin[b]]).sum() < 4:
                    continue
                if solid[a].distance(solid[b]) > 0.75:
                    continue
                truth = 1.0 if twin[b] > twin[a] else -1.0             # later in the file is on top
                rows.append((truth, rule(solid[a], solid[b]), heights[b] - heights[a], info["domain"]))
    truth, votes, gap = (np.array([r[k] for r in rows], dtype=np.float64) for k in range(3))
    called = votes != 0
    print(f"{len(rows)} touching pairs with overlapping artist shapes in {len(infos)} drawings")
    print(f"  order model:      right on {np.mean(np.sign(gap) == truth):.3f} of all pairs")
    print(f"  T-junction rule:  calls {called.mean():.2f} of pairs, right on {np.mean(np.sign(votes[called]) == truth[called]):.3f} of those; "
          f"model on the same pairs {np.mean(np.sign(gap[called]) == truth[called]):.3f}")
    strong = np.abs(votes) >= 2
    print(f"  rule with two or more votes: calls {strong.mean():.2f}, right on {np.mean(np.sign(votes[strong]) == truth[strong]):.3f}")
    both = np.where(called, np.sign(votes), np.sign(gap))
    print(f"  rule where it calls, model elsewhere: {np.mean(both == truth):.3f}")
    agree = called & (np.sign(votes) == np.sign(gap))
    print(f"  where rule and model agree ({agree.mean():.2f} of pairs): right on {np.mean(np.sign(gap[agree]) == truth[agree]):.3f}")


if __name__ == "__main__":
    main()
