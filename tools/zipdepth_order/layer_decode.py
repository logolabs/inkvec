"""From the model's answers to objects and their front-to-back order, and how to score that.

The model answers two local questions: for each pair of regions, are they one object; and for
each boundary span, which side is in front, or do the two shapes only touch. A drawing needs
one consistent reading: every region in exactly one object, and one order of the objects that
agrees with as much of the boundary answers as it can.

1. Objects. The pair answers are log-odds, so the wanted partition maximises the sum of the
   log-odds inside objects (correlation clustering: Bansal, Blum and Chawla, "Correlation
   Clustering", Machine Learning 56, 2004). It is found by greedy additive edge contraction:
   start with every region alone and keep joining the two objects whose join gains the most,
   until no join gains (Keuper, Levinkov, Bonneel, Lavoue, Brox and Andres, "Efficient
   Decomposition of Image and Mesh Graphs by Lifted Multicuts", ICCV 2015).
2. Order. Every span between two objects votes, by its length, for "this one is in front",
   "that one is" or "they only touch". The votes of all spans between two objects are added,
   which gives an ordering graph between objects (as in Zhan, Pan, Dai, Liu, Lin and Loy,
   "Self-Supervised Scene De-occlusion", CVPR 2020). One order of all objects that goes
   against the least vote weight is a minimum feedback arc set problem; it is solved by the
   heuristic of Eades, Lin and Smyth ("A fast and effective heuristic for the feedback arc
   set problem", Information Processing Letters 47(6), 1993), then improved by moving single
   objects while that helps.

Everything here is numpy on one drawing: at most 160 regions and 512 spans.
"""

from __future__ import annotations

import numpy as np

LEFT_FRONT, RIGHT_FRONT, TOUCHING = 0, 1, 2


def group_regions(logit, usable, bar=0.0):
    """The object of every region: an index array, objects numbered from 0.

    `logit[i, j]` is the log-odds that regions i and j are one object and `usable` marks the
    regions that can belong to one (painted, not padding); the others stay alone. `bar` is
    taken off every pair's log-odds first, so a pair speaks for a join only above it: a
    higher bar joins less.
    """
    usable = np.asarray(usable, dtype=bool)
    count = len(usable)
    weight = np.asarray(logit, dtype=np.float64)[:count, :count]
    weight = (weight + weight.T) / 2 - bar
    label = np.arange(count)
    weight[~usable, :] = -np.inf
    weight[:, ~usable] = -np.inf
    np.fill_diagonal(weight, -np.inf)
    while count > 1:
        i, j = np.unravel_index(int(np.argmax(weight)), weight.shape)
        if not weight[i, j] > 0:
            break
        # Join j into i: the gain of joining i with any third object is the sum of both gains.
        weight[i, :] += weight[j, :]
        weight[:, i] += weight[:, j]
        weight[i, i] = -np.inf
        weight[j, :] = -np.inf
        weight[:, j] = -np.inf
        label[label == label[j]] = label[i]
    return np.unique(label, return_inverse=True)[1]


def pair_votes(objects, left, right, chance, length):
    """Length-weighted votes of the spans between every two objects.

    Returns `front[a, b]`, the vote weight for "a is in front of b", and `touch[a, b]`
    (symmetric), the weight for "a and b only touch". `left` and `right` are the regions on
    the two sides of each span (-1 for none), `chance[e]` the model's three probabilities
    (left in front, right in front, touching) and `length[e]` the span's length.
    """
    count = int(objects.max()) + 1 if len(objects) else 0
    front, touch = np.zeros((count, count)), np.zeros((count, count))
    for l, r, p, size in zip(left, right, chance, length):
        if l < 0 or r < 0 or l >= len(objects) or r >= len(objects):
            continue
        a, b = objects[l], objects[r]
        if a == b:
            continue
        front[a, b] += size * p[LEFT_FRONT]
        front[b, a] += size * p[RIGHT_FRONT]
        touch[a, b] += size * p[TOUCHING]
        touch[b, a] += size * p[TOUCHING]
    return front, touch


def against(order, net):
    """Vote weight an order (front first) goes against: net[a, b] > 0 says a is in front of b."""
    ranked = net[np.ix_(order, order)]
    return float(np.clip(-np.triu(ranked, k=1), 0, None).sum())


def order_objects(net):
    """All objects from the front to the back, going against as little of `net` as possible.

    `net[a, b]` is the weight for "a in front of b" minus that for "b in front of a" (so
    net is antisymmetric), zero where two objects have no say about each other.
    """
    count = len(net)
    remaining = list(range(count))
    head, tail = [], []
    out = np.clip(net, 0, None)                     # out[a, b]: a is in front of b
    while remaining:
        sub = out[np.ix_(remaining, remaining)]
        above, below = sub.sum(axis=0), sub.sum(axis=1)   # weight in front of / behind each
        if (below == 0).any():                      # nothing behind it: it goes to the back
            pick = int(np.flatnonzero(below == 0)[0])
            tail.append(remaining.pop(pick))
        elif (above == 0).any():                    # nothing in front of it: it goes first
            pick = int(np.flatnonzero(above == 0)[0])
            head.append(remaining.pop(pick))
        else:                                       # in a cycle: the one most clearly in front
            pick = int(np.argmax(below - above))
            head.append(remaining.pop(pick))
    order = head + tail[::-1]
    # Move single objects while that lowers the weight gone against. Only an object that is
    # in a pair the order goes against can gain from moving.
    best = against(order, net)
    for _ in range(8):
        if best <= 0:
            break
        ranked = net[np.ix_(order, order)]
        rows, columns = np.nonzero(np.triu(ranked, k=1) < 0)
        improved = False
        for item in {order[k] for k in np.r_[rows, columns]}:
            base = [other for other in order if other != item]
            for position in range(count):
                trial = base[:position] + [item] + base[position:]
                cost = against(trial, net)
                if cost < best - 1e-12:
                    best, order, improved = cost, trial, True
        if not improved:
            break
    return order


def decode(group_logit, relation_chance, usable, left, right, length, bar=0.0, objects=None):
    """One consistent reading of a drawing.

    Returns a dict with `object` (object index per region), `order` (the objects front to
    back), `layered` (list of (front object, back object) for pairs read as one covering the
    other), `touching` (list of pairs read as only touching) and `span` (the answer for each
    span after decoding: LEFT_FRONT, RIGHT_FRONT or TOUCHING; a span inside one object or at
    the page edge is TOUCHING, since nothing is cut there).

    Pass `objects` to skip the grouping and order a given partition.
    """
    if objects is None:
        objects = group_regions(group_logit, usable, bar)
    objects = np.asarray(objects)
    front, touch = pair_votes(objects, left, right, relation_chance, length)
    # Two objects are layered when the better of the two "in front" votes beats "touching".
    layered = np.maximum(front, front.T) > touch
    net = np.where(layered, front - front.T, 0.0)
    order = order_objects(net)
    rank = np.empty(len(order), dtype=np.int64)
    rank[order] = np.arange(len(order))
    span = np.full(len(left), TOUCHING, dtype=np.int64)
    for index, (l, r) in enumerate(zip(left, right)):
        if l < 0 or r < 0 or l >= len(objects) or r >= len(objects):
            continue
        a, b = objects[l], objects[r]
        if a != b and layered[a, b] and net[a, b] != 0:
            span[index] = LEFT_FRONT if rank[a] < rank[b] else RIGHT_FRONT
    pairs = np.argwhere(np.triu(layered & (net != 0), k=1))
    seen = np.argwhere(np.triu((front + front.T + touch) > 0, k=1))
    return {
        "object": objects, "order": order, "span": span,
        "layered": [(int(a), int(b)) if rank[a] < rank[b] else (int(b), int(a)) for a, b in pairs],
        "touching": [(int(a), int(b)) for a, b in seen if not (layered[a, b] and net[a, b] != 0)],
    }


def truth_objects(same):
    """The true object of every region from the pair labels (1 one object, 0 two, -1 unknown):
    an index per region, -1 for a region that has no label."""
    same = np.asarray(same)
    count = len(same)
    known = ((same >= 0) & ~np.eye(count, dtype=bool))
    known = known.any(axis=0) | known.any(axis=1)
    parent = list(range(count))

    def find(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for i, j in zip(*np.nonzero(same == 1)):
        if i != j:
            parent[find(int(i))] = find(int(j))
    roots = np.asarray([find(node) for node in range(count)])
    out = np.full(count, -1, dtype=np.int64)
    if known.any():
        out[known] = np.unique(roots[known], return_inverse=True)[1]
    return out


OBJECT_COUNTS = ("objects", "objects right", "split objects", "split objects right",
                 "objects wrongly joined", "drawings", "drawings with all objects right",
                 "drawings with a split object", "split-object drawings all right")


def score_objects(predicted, truth):
    """How a partition does against the true one, on the regions that have a true object.

    An object is right when its regions are together and nothing else is with them. A split
    object is one that shows as several regions: the case grouping exists for.
    """
    predicted, truth = np.asarray(predicted), np.asarray(truth)
    known = truth >= 0
    out = dict.fromkeys(OBJECT_COUNTS, 0)
    if not known.any():
        return out
    out["drawings"] = 1
    wrong = 0
    for index in np.unique(truth[known]):
        members = known & (truth == index)
        said = np.unique(predicted[members])
        together = len(said) == 1
        alone = together and not (known & ~members & (predicted == said[0])).any()
        split = int(members.sum()) > 1
        out["objects"] += 1
        out["objects right"] += together and alone
        out["split objects"] += split
        out["split objects right"] += split and together and alone
        out["objects wrongly joined"] += bool((known & ~members & np.isin(predicted, said)).any())
        wrong += not (together and alone)
    out["drawings with all objects right"] = int(wrong == 0)
    out["drawings with a split object"] = int(out["split objects"] > 0)
    out["split-object drawings all right"] = int(wrong == 0 and out["split objects"] > 0)
    return out


SPAN_COUNTS = ("occlusions", "occlusions right", "occlusions not cut", "touching",
               "touching cut", "drawings with spans", "drawings with all spans right")


def score_spans(said, truth):
    """How span answers do against the true ones (-1 unknown)."""
    said, truth = np.asarray(said), np.asarray(truth)
    occluded = (truth == LEFT_FRONT) | (truth == RIGHT_FRONT)
    known = truth >= 0
    return {
        "occlusions": int(occluded.sum()),
        "occlusions right": int((occluded & (said == truth)).sum()),
        "occlusions not cut": int((occluded & (said == TOUCHING)).sum()),
        "touching": int((truth == TOUCHING).sum()),
        "touching cut": int(((truth == TOUCHING) & (said != TOUCHING)).sum()),
        "drawings with spans": int(known.any()),
        "drawings with all spans right": int(known.any() and (said[known] == truth[known]).all()),
    }
