"""Which regions could be two visible parts of one shape that runs on behind another?

Where the outline of a shape runs into another shape and stops, three boundaries meet in a T:
the bar of the T is the outline of the shape in front, the stem is the outline that goes on
behind it. A person sees two stems as the two ends of one hidden outline when a smooth curve
that bends one way, by no more than a right angle, can join them: the two are "relatable"
(Kellman and Shipley, "A theory of visual interpolation in object perception", Cognitive
Psychology 23, 1991, pp. 141-221). The regions beside two relatable stems are then parts of
one shape. Joining T-junction stems behind the region in front is also how the 2.1-D sketch
recovers layers (Nitzberg and Mumford, "The 2.1-D Sketch", ICCV 1990, pp. 138-144).

Everything here reads a graph as `prepare_layer_graphs.graph_inputs` does, so it serves
graphs built from SVG paths and graphs built from an Inkvec trace alike.
"""

from __future__ import annotations

import math

import numpy as np

from prepare_layer_graphs import ENDS, end_direction

BAR_STRAIGHT = math.cos(math.radians(150))    # the bar of a T may bend by up to 30 degrees
RIGHT_ANGLE = math.pi / 2
S_BEND = math.radians(30)                     # two stems that lean opposite ways may differ this much


def stems(graph):
    """Every outline end that stops against a shape in front (the stem of a T-junction).

    Returns dicts with the junction's `point`, the `direction` in which the hidden outline
    would run on, the regions on the `left` and `right` of that direction, and the region in
    `front`. A junction of three boundaries is a T when two of them run on through it within
    30 degrees of straight; the third is the stem.
    """
    out = []
    for junction in graph["junctions"]:
        ends = []
        for index in junction["spans"]:
            span = graph["spans"][index]
            points = np.asarray(span["points"], dtype=np.float64)
            for key, at_end in ENDS:
                if span[key] == junction["id"]:
                    ends.append((index, at_end, end_direction(points, at_end),
                                 points[-1] if at_end else points[0]))
        if len(ends) != 3:
            continue
        straightness, i, j = min((float(ends[i][2] @ ends[j][2]), i, j)
                                 for i, j in ((0, 1), (0, 2), (1, 2)))
        if straightness > BAR_STRAIGHT:
            continue
        index, at_end, direction, point = ends[3 - i - j]
        span = graph["spans"][index]
        # Left and right of the stem as it is walked towards the junction and on behind it.
        left, right = (span["left"], span["right"]) if at_end else (span["right"], span["left"])
        sides = [{graph["spans"][ends[k][0]]["left"], graph["spans"][ends[k][0]]["right"]}
                 for k in (i, j)]
        front = (sides[0] & sides[1]) - {left, right}
        if len(front) != 1:
            continue
        out.append({"junction": junction["id"], "point": point, "direction": -direction,
                    "left": left, "right": right, "front": front.pop(), "span": index})
    return out


def relatability(a, b):
    """How well two stems fit as the two ends of one hidden outline: 0 (not at all) to 1
    (they face each other on one straight line).

    Each stem must head towards the other. If they lean to the same side of the line between
    them, one curve bending one way joins them, and the score falls with the total bend to
    zero at a right angle. If they lean to opposite sides the join would be an S, which is
    only tolerated as a small misfit.
    """
    gap = b["point"] - a["point"]
    distance = float(np.linalg.norm(gap))
    if distance < 1e-9:
        return 0.0
    along = gap / distance
    lean_a = math.atan2(float(along[0] * a["direction"][1] - along[1] * a["direction"][0]),
                        float(along @ a["direction"]))
    lean_b = math.atan2(float(-along[0] * b["direction"][1] + along[1] * b["direction"][0]),
                        float(-along @ b["direction"]))
    if abs(lean_a) >= RIGHT_ANGLE or abs(lean_b) >= RIGHT_ANGLE:
        return 0.0
    bend = abs(lean_a) + abs(lean_b)
    # Seen from a, a's lean is to the left when positive; b's, seen from b, is to the left
    # when positive, which is the right as seen from a. Opposite signs: the same side.
    limit = RIGHT_ANGLE if lean_a * lean_b <= 0 else S_BEND
    return max(0.0, math.cos(bend / limit * RIGHT_ANGLE))


def relatable_pairs(graph):
    """For every pair of regions, how strongly cut-off outlines speak for one shape.

    Returns two symmetric [regions, regions] arrays: the best relatability of any two stems
    that would join the pair behind one region in front, and the sum over all such stem
    pairs (a shape cut in two by a bar has two: one for each side of the hidden part).
    """
    count = len(graph["regions"])
    best, total = np.zeros((count, count), dtype=np.float32), np.zeros((count, count), dtype=np.float32)
    found = stems(graph)
    for first, a in enumerate(found):
        for b in found[first + 1:]:
            if a["front"] != b["front"] or a["junction"] == b["junction"]:
                continue
            score = relatability(a, b)
            if score <= 0:
                continue
            # The hidden outline leaves a and arrives at b against b's direction: what is on
            # a's left is on b's right.
            for one, other in ((a["left"], b["right"]), (a["right"], b["left"])):
                if one >= 0 and other >= 0 and one != other:
                    best[one, other] = best[other, one] = max(best[one, other], score)
                    total[one, other] += score
                    total[other, one] += score
    return best, total
