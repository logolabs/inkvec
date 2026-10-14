"""Where a file puts its nodes and how it draws them, judged against the artist's file.

The design battery (`design.py`) compares *distributions* of construction statistics. This
module asks a sharper question per node: could anyone tell our nodes from the artist's?

* **Node F1.** Every on-curve node of the trace is matched one-to-one to the artist's nodes
  within `R_PX` raster pixels (greedy by distance); precision is the share of ours matched,
  recall the share of the artist's, F1 their harmonic mean, family-macro. This is how
  boundary detectors are scored against human ground truth (Martin, Fowlkes & Malik,
  "Learning to detect natural image boundaries using local brightness, color, and texture
  cues", IEEE TPAMI 26(5), 2004). It rewards the artist's own placement only, so a
  placement an artist could have made but this one did not counts against it.
* **Critic AUC.** A classifier two-sample test (Lopez-Paz & Oquab, "Revisiting Classifier
  Two-Sample Tests", ICLR 2017): every node of the artist's files is a positive, every node
  of the traces a negative, each described by how its file draws it (`FEATURE_NAMES`): the
  segments on either side, the join, the handles, the same for two neighbours either way
  along the subpath, and its relations to the file's other nodes (a coordinate another node
  repeats, a node at its mirror image, the subpath's node count). A boosted tree classifier
  is trained and scored with grouped cross-validation, no icon in both halves, so 0.5 means
  the traces' nodes cannot be told from the artists' and 1.0 that every one can. Nothing is
  read from the raster: a node of either file is the end of a segment, so the file's own
  outline already says where it is; what is judged is how it is drawn.

Measured on the screen set at 512 px opaque with `--editability` (2026-10-14): F1 0.53 at
1.5 px, critic AUC 0.98. Reported, not gated (`ci_gate.py --nodes`).

Only filled, unstroked elements are read: a stroke's nodes sit on its centreline, which the
two files need not share. Dots (segments under `design.DOT`) are dropped as in the battery.
"""
from __future__ import annotations

import math

import numpy as np

from . import design

#: Matching radius for node F1, raster pixels.
R_PX = 1.5
#: Folds of the critic's grouped cross-validation.
FOLDS = 5

CONSTRUCTION = [
    "in_L", "in_C", "in_A", "out_L", "out_C", "out_A", "turn", "tan_axisdev", "tan_diagdev",
    "h_in_px", "h_out_px", "h_ratio", "h_in_axisdev", "h_out_axisdev", "h_in_chord",
    "h_out_chord", "len_in_px", "len_out_px", "len_ratio", "k_in", "k_out", "k_ratio",
    "sweep_in", "sweep_out", "r_in_px", "r_out_px"]
#: The construction numbers each node also reads from its two neighbours either side.
CONTEXT_FIELDS = ["turn", "h_ratio", "len_out_px", "sweep_out", "out_L", "out_A", "tan_axisdev",
                  "k_ratio"]
CONTEXT_COLS = [CONSTRUCTION.index(n) for n in CONTEXT_FIELDS]
CONTEXT = [f"{n}[{d:+d}]" for d in (-2, -1, 1, 2) for n in CONTEXT_FIELDS]
RELATIONS = ["tie_x", "tie_y", "mirror_v", "mirror_h", "gap_prev_px", "gap_next_px", "sub_nodes"]
FEATURE_NAMES = CONSTRUCTION + CONTEXT + RELATIONS


def _axis_dev(th: float) -> float:
    d = math.degrees(th) % 90.0
    return min(d, 90.0 - d)


def _kind(s):
    return None if s is None else ("C" if s.kind == "Q" else s.kind)


def _cubic(s):
    p0, p1 = s.pts[0], s.pts[-1]
    if s.kind == "Q":
        q = s.pts[1]
        return (p0, (p0[0] + 2 / 3 * (q[0] - p0[0]), p0[1] + 2 / 3 * (q[1] - p0[1])),
                (p1[0] + 2 / 3 * (q[0] - p1[0]), p1[1] + 2 / 3 * (q[1] - p1[1])), p1)
    return s.pts[0], s.pts[1], s.pts[2], s.pts[3]


def _handles(s, px):
    """(handle at the start, handle at the end) in px for a cubic or quadratic, else None."""
    if s is None or s.kind not in "CQ":
        return None
    p0, c1, c2, p1 = _cubic(s)
    return ((c1[0] - p0[0]) * px, (c1[1] - p0[1]) * px), ((p1[0] - c2[0]) * px, (p1[1] - c2[1]) * px)


def _curv(s, at_start: bool, px) -> float:
    """Unsigned curvature (1/px) of a segment at one end: 0 for a line."""
    if s is None:
        return math.nan
    if s.kind == "L":
        return 0.0
    if s.kind == "A":
        a = s.arc
        return 1.0 / (max(a[2], a[3]) * px)
    p0, c1, c2, p1 = _cubic(s)
    if not at_start:
        p0, c1, c2, p1 = p1, c2, c1, p0
    d1 = ((c1[0] - p0[0]) * 3 * px, (c1[1] - p0[1]) * 3 * px)
    d2 = ((c2[0] - 2 * c1[0] + p0[0]) * 6 * px, (c2[1] - 2 * c1[1] + p0[1]) * 6 * px)
    n = math.hypot(*d1)
    return abs(d1[0] * d2[1] - d1[1] * d2[0]) / n ** 3 if n > 1e-9 else math.nan


def _vdev(v) -> float:
    if v is None or math.hypot(*v) <= 1e-9:
        return math.nan
    return _axis_dev(math.atan2(v[1], v[0]))


def _lr(a: float, b: float) -> float:
    if not (a == a and b == b):
        return math.nan
    return abs(math.log(a / b)) if a > 1e-9 and b > 1e-9 else math.nan


def drawn_subpaths(doc):
    """The filled, unstroked elements' subpaths of a parsed file (a white page behind the
    drawing excluded, as the battery does), dots dropped."""
    els = doc.elements
    if els and design._is_page(els[0]):
        els = els[1:]
    for e in els:
        if e.stroked or not e.filled:
            continue
        for sub in e.subs:
            segs = [s for s in sub.segs if design._length(s) >= design.DOT]
            if segs:
                yield segs, sub.closed


def sub_nodes(segs, closed: bool, px: float) -> list[tuple]:
    """The nodes of one subpath (segments in canvas units), raster px: `(x, y, construction +
    context, gap to the previous node, gap to the next, the subpath's node count)`."""
    n = len(segs)
    if not n:
        return []
    ends = [(i, segs[i - 1] if (i > 0 or closed) else None, segs[i]) for i in range(n)]
    if not closed:
        ends.append((n, segs[-1], None))
    pts = [s.p0 for s in segs] + ([segs[-1].p1] if not closed else [])
    here = []
    for (i, sin, sout) in ends:
        x, y = (sout.p0 if sout is not None else sin.p1)
        ki, ko = _kind(sin), _kind(sout)
        ta = design._tangents(sin)[1] if sin is not None else None
        tb = design._tangents(sout)[0] if sout is not None else None
        turn = design._turn(ta, tb) if ta and tb else math.nan
        tdir = tb or ta
        tad = _axis_dev(math.atan2(tdir[1], tdir[0])) if tdir else math.nan
        hi, ho = _handles(sin, px), _handles(sout, px)
        hin = hi[1] if hi else None
        hout = ho[0] if ho else None
        lin = design._length(sin) * px if sin is not None else math.nan
        lout = design._length(sout) * px if sout is not None else math.nan
        cin = math.dist(sin.p0, sin.p1) * px if sin is not None else math.nan
        cout = math.dist(sout.p0, sout.p1) * px if sout is not None else math.nan
        hil = math.hypot(*hin) if hin else math.nan
        hol = math.hypot(*hout) if hout else math.nan
        kin, kout = _curv(sin, False, px), _curv(sout, True, px)
        f = [float(ki == "L"), float(ki == "C"), float(ki == "A"),
             float(ko == "L"), float(ko == "C"), float(ko == "A"),
             turn, tad, abs(tad - 45.0) if tdir else math.nan,
             hil, hol, _lr(hil, hol), _vdev(hin), _vdev(hout),
             hil / cin if hin and cin > 1e-9 else math.nan,
             hol / cout if hout and cout > 1e-9 else math.nan,
             lin, lout, _lr(lin, lout), kin, kout, _lr(kin, kout),
             design._sweep(sin) if sin is not None and sin.kind != "L" else math.nan,
             design._sweep(sout) if sout is not None and sout.kind != "L" else math.nan,
             max(sin.arc[2], sin.arc[3]) * px if sin is not None and sin.kind == "A" else math.nan,
             max(sout.arc[2], sout.arc[3]) * px if sout is not None and sout.kind == "A" else math.nan]
        prev = pts[i - 1] if i > 0 else (pts[-1] if closed and n > 1 else None)
        nxt = pts[i + 1] if i + 1 < len(pts) else (pts[0] if closed and n > 1 else None)
        gp = math.dist(prev, (x, y)) * px if prev else math.nan
        gn = math.dist(nxt, (x, y)) * px if nxt else math.nan
        here.append((x * px, y * px, f, gp, gn, float(len(pts))))
    out = []
    m_ = len(here)
    for i, o in enumerate(here):
        ctx = []
        for d in (-2, -1, 1, 2):
            j = i + d
            if closed and m_ > 1:
                j %= m_
            ok = 0 <= j < m_ and j != i
            ctx += [here[j][2][c] if ok else math.nan for c in CONTEXT_COLS]
        out.append((o[0], o[1], o[2] + ctx, o[3], o[4], o[5]))
    return out


def relations(own: list[tuple], xs: np.ndarray, ys: np.ndarray, centre, skip=None) -> list[tuple]:
    """`own`'s nodes with their relations to every node of the file at (`xs`, `ys`): the
    nearest other node's x and y (a shared coordinate reads log10(1e-4)), the nearest node to
    its mirror images across the file's `centre` lines, then the subpath numbers. `skip[j]` is
    the index of node j among (`xs`, `ys`), left out of its own nearest x and y."""
    from scipy.spatial import cKDTree
    tree = cKDTree(np.c_[xs, ys])
    cx, cy = centre
    many = len(xs) > 1
    res = []
    for j, o in enumerate(own):
        dx = np.abs(xs - o[0])
        dy = np.abs(ys - o[1])
        if skip is not None:
            dx[skip[j]] = dy[skip[j]] = np.inf
        mv = tree.query([2 * cx - o[0], o[1]])[0]
        mh = tree.query([o[0], 2 * cy - o[1]])[0]
        rel = [math.log10(dx.min() + 1e-4) if many else math.nan,
               math.log10(dy.min() + 1e-4) if many else math.nan,
               math.log10(mv + 1e-4), math.log10(mh + 1e-4), o[3], o[4], o[5]]
        res.append((o[0], o[1], o[2] + rel))
    return res


def nodes(svg: str, px: float) -> list[tuple[float, float, list[float]]]:
    """Every node of the file's filled, unstroked elements: `(x, y, FEATURE_NAMES values)`,
    raster px."""
    out = []
    for segs, closed in drawn_subpaths(design.parse(svg)):
        out += sub_nodes(segs, closed, px)
    if not out:
        return []
    xs = np.array([o[0] for o in out])
    ys = np.array([o[1] for o in out])
    centre = ((xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2)
    return relations(out, xs, ys, centre, skip=list(range(len(out))))


# --------------------------------------------------------------------------- the two scores

def matches(a: np.ndarray, b: np.ndarray, r: float = R_PX) -> int:
    """One-to-one matches between point sets `a` and `b` within `r`, greedy by distance."""
    if not len(a) or not len(b):
        return 0
    from scipy.spatial import cKDTree
    pairs = cKDTree(b).query_ball_point(a, r)
    cand = sorted((math.dist(a[i], b[j]), i, j) for i, js in enumerate(pairs) for j in js)
    ua, ub, k = set(), set(), 0
    for _, i, j in cand:
        if i not in ua and j not in ub:
            ua.add(i)
            ub.add(j)
            k += 1
    return k


def f1(per_icon: dict[str, tuple[np.ndarray, np.ndarray]], r: float = R_PX) -> dict[str, float]:
    """Node precision, recall and F1, family-macro, over `{family/stem: (trace xy, artist
    xy)}`; icons with no node on either side are left out."""
    fam: dict[str, list] = {}
    for k, (t, a) in per_icon.items():
        if not len(t) or not len(a):
            continue
        m = matches(t, a, r)
        fam.setdefault(k.split("/", 1)[0], []).append((m / len(t), m / len(a)))
    if not fam:
        return {"precision": math.nan, "recall": math.nan, "f1": math.nan}
    p = float(np.mean([np.mean([x[0] for x in v]) for v in fam.values()]))
    rc = float(np.mean([np.mean([x[1] for x in v]) for v in fam.values()]))
    return {"precision": p, "recall": rc, "f1": 2 * p * rc / (p + rc) if p + rc else 0.0}


def critic_auc(per_icon: dict[str, tuple[np.ndarray, np.ndarray]], seed: int = 0) -> float:
    """Held-out AUC of the classifier two-sample test over `{family/stem: (trace features,
    artist features)}`, grouped by icon. NaN with fewer than `FOLDS` icons."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    X, y, g = [], [], []
    for k, (t, a) in per_icon.items():
        for lab, rows in ((0, t), (1, a)):
            if len(rows):
                X.append(np.asarray(rows, dtype=np.float64).reshape(len(rows), -1))
                y += [lab] * len(rows)
                g += [k] * len(rows)
    if len(set(g)) < FOLDS or len(set(y)) < 2:
        return math.nan
    X, y, g = np.vstack(X), np.asarray(y), np.asarray(g)
    p = np.zeros(len(y))
    for trn, tst in GroupKFold(n_splits=FOLDS).split(X, y, g):
        if len(set(y[trn])) < 2:
            continue
        w = np.where(y[trn] == 1, 0.5 / y[trn].mean(), 0.5 / (1 - y[trn].mean()))
        clf = HistGradientBoostingClassifier(max_iter=600, learning_rate=0.05, max_leaf_nodes=31,
                                             l2_regularization=1.0, random_state=seed)
        clf.fit(X[trn], y[trn], sample_weight=w)
        p[tst] = clf.predict_proba(X[tst])[:, 1]
    return float(roc_auc_score(y, p))


def evaluate(pairs: dict[str, tuple[str, str]], px: float) -> dict[str, float]:
    """Both scores over `{family/stem: (trace svg, artist svg)}` at raster size `px`."""
    xy, feats = {}, {}
    for k, (trace, artist) in pairs.items():
        t, a = nodes(trace, px), nodes(artist, px)
        xy[k] = (np.array([n[:2] for n in t]).reshape(-1, 2), np.array([n[:2] for n in a]).reshape(-1, 2))
        feats[k] = ([n[2] for n in t], [n[2] for n in a])
    out = f1(xy)
    out["critic_auc"] = critic_auc(feats)
    out["nodes_per_artist"] = (sum(len(v[0]) for v in xy.values())
                               / max(1, sum(len(v[1]) for v in xy.values())))
    return out
