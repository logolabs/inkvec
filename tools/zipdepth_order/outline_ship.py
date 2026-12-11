"""The shipped form of the outline completer: numpy and ONNX Runtime only, no torch.

    python outline_ship.py <model.onnx> <queries.npz> <out.npz> [--raw]

This file is the reference for porting to Rust. Everything the model needs is built here from
plain arrays, in the order the port has to do it:

  1. `features`   the 15 numbers per outline point (see `outline_export_onnx.py` for the list);
  2. `room`       how far the cover reaches either side of the outline at each hidden point,
                  read off a 48 x 48 grid of the cover (`outline1d.cover_grid`);
  3. the model    one forward pass, about 2 ms on one CPU core;
  4. `outline_clean.clean_loop`  ellipse and corner snapping, de-jittering, Bezier fitting.

A query is one closed loop of 1,024 points (`outline1d_queries.py` makes them from regions):
`xy` positions in picture pixels, `flag` 1 on a hidden stretch, `t` the fraction along the
stretch, `chord` the straight line between the stretch's two junctions (equal to `xy` on the
shape's own edge), and `cover` the packed cover grid in the window of `outline1d.cover_window`.
"""

from __future__ import annotations

import argparse

import numpy as np

GRID, ROOM_STEPS, ROOM_STEP = 48, 16, 0.1


def frame(xy):
    """Centre and half-size of the visible loop's box: the model's unit of length."""
    low, high = xy.min(0), xy.max(0)
    return (low + high) / 2, max(float((high - low).max()) / 2, 1e-3)


def room(xy, flag, packed):
    """[N, 3]: run of cover cells from each hidden point along the outline's normal, one each
    way, in units of the frame's half-size; third column 1 where known (hidden points)."""
    grid = np.unpackbits(packed)[: GRID * GRID].reshape(GRID, GRID).astype(bool)
    centre, half = frame(xy)
    window = 2 * half                                         # the grid spans twice the loop's box
    ahead = np.roll(xy, -1, 0) - np.roll(xy, 1, 0)
    ahead = ahead / np.maximum(np.linalg.norm(ahead, axis=1, keepdims=True), 1e-6)
    normal = np.stack([ahead[:, 1], -ahead[:, 0]], 1)
    reach = (np.arange(1, ROOM_STEPS + 1) * ROOM_STEP * half)[None, :, None]
    out = np.zeros((len(xy), 3), dtype=np.float32)
    for column, sign in enumerate((1.0, -1.0)):
        spots = xy[:, None] + sign * normal[:, None] * reach              # [N, K, 2]
        cell = np.floor(((spots - centre) / window + 1) / 2 * GRID).astype(int)
        inside = (cell >= 0).all(2) & (cell < GRID).all(2)
        covered = np.zeros(inside.shape, dtype=bool)
        covered[inside] = grid[cell[..., 1][inside], cell[..., 0][inside]]
        out[:, column] = np.cumprod(covered, axis=1).sum(1) * ROOM_STEP
    hidden = flag > 0.5
    out[:, 2] = 1.0
    return out * hidden[:, None]


def features(xy, flag, t, chord, packed):
    """Model input [15, N] and the straight-line guess in the scaled frame."""
    centre, half = frame(xy)
    p = (xy - centre) / half
    ahead = np.roll(p, -1, 0) - np.roll(p, 1, 0)
    direction = ahead / np.maximum(np.linalg.norm(ahead, axis=1, keepdims=True), 1e-6)
    length = np.linalg.norm(np.roll(p, -1, 0) - p, axis=1).sum()
    guess = (chord - centre) / half
    columns = [p, direction, flag[:, None], t[:, None], guess - p, np.full((len(p), 1), np.log(length) / 3),
               room(xy, flag, packed), np.zeros((len(p), 3))]
    return np.concatenate(columns, axis=1).T.astype(np.float32), guess


def gate_features(xy, flag, chord, answer, packed):
    """What is known at use about one shape and the model's answer for it, for the gate:
    how much of the outline runs along the cover, how thin the visible part is, how much area
    the answer and the straight joins would add, how far the answer strays from the straight
    joins, how winding the cover's edge is, and how far the cover reaches."""
    hidden = flag > 0.5
    area = lambda loop: 0.5 * abs(float(np.sum(loop[:, 0] * np.roll(loop[:, 1], -1) - np.roll(loop[:, 0], -1) * loop[:, 1])))
    length = lambda loop: float(np.linalg.norm(np.roll(loop, -1, 0) - loop, axis=1).sum())
    line = np.where(hidden[:, None], chord, xy)
    shown, size = max(area(xy), 1e-6), max(float(np.ptp(xy, axis=0).max()), 1e-6)
    stray = float(np.linalg.norm(answer - line, axis=1)[hidden].mean()) / size if hidden.any() else 0.0
    edge = float(np.linalg.norm(np.roll(xy, -1, 0) - xy, axis=1)[hidden].sum())
    across = float(np.linalg.norm(np.roll(line, -1, 0) - line, axis=1)[hidden].sum())
    reach = room(xy, flag, packed)
    gaps = int(np.sum(hidden & ~np.roll(hidden, 1)))
    return [float(hidden.mean()), shown / length(xy) / size, np.log1p(area(answer) / shown), np.log1p(area(line) / shown),
            (area(answer) - area(line)) / shown, stray, np.log(max(edge, 1e-6) / max(across, 1e-6)), float(gaps),
            float(reach[hidden, 0].mean()) if hidden.any() else 0.0, float(reach[hidden, 1].mean()) if hidden.any() else 0.0,
            np.log(shown) / 10]


class Completer:
    def __init__(self, model, presmooth=0.0, gate=None):
        self.presmooth = presmooth
        # The gate (a small linear model, `outline_completer/gate.json`) says per shape whether
        # to keep the model's answer, to use straight joins, or to leave the shape as it shows.
        import json

        self.gate = json.load(open(gate)) if gate else None
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(model, sess_options=options, providers=["CPUExecutionProvider"])

    def redraw(self, xy, flag, t, chord, packed):
        """The loop with its hidden points redrawn by the model (picture pixels), unclean."""
        xy = np.asarray(xy, dtype=np.float64)
        seen = xy
        if self.presmooth > 0:
            # The cover's edge along a hidden stretch comes from a trace and is rougher than the
            # clean edges the model was trained on; it is only a hint of where the cover lies,
            # so it is smoothed before the model sees it. The shape's own edge is left alone.
            width = self.presmooth
            radius = int(3 * width)
            weights = np.exp(-0.5 * (np.arange(-radius, radius + 1) / width) ** 2)
            soft = np.stack([np.convolve(np.r_[xy[-radius:, k], xy[:, k], xy[:radius, k]], weights / weights.sum(), mode="valid") for k in (0, 1)], 1)
            seen = np.where(flag[:, None] > 0.5, soft, xy)
        x, guess = features(seen, flag, t, np.asarray(chord, dtype=np.float64), packed)
        offsets = self.session.run(None, {"points": x[None]})[0][0].T
        centre, half = frame(seen)
        return np.where(flag[:, None] > 0.5, (guess + offsets) * half + centre, xy)

    def complete(self, xy, flag, t, chord, packed, **options):
        """(clean loop [N, 2], curves per hidden stretch, what each stretch became)."""
        import outline_clean

        kinds = []
        answer = self.redraw(xy, flag, t, chord, packed)
        choice = self.choose(xy, flag, chord, answer, packed)
        if choice != "model":
            # Straight joins, or nothing: the loop keeps the cover's edge, written as curves.
            given = np.where(flag[:, None] > 0.5, chord, xy) if choice == "line" else np.asarray(xy, dtype=np.float64)
            loop, curves = outline_clean.clean_loop(xy, flag, given, kinds=kinds, cover=packed, snap=False, tidy=False, **options)
            return loop, curves, [choice] * len(curves)
        loop, curves = outline_clean.clean_loop(xy, flag, answer, kinds=kinds, cover=packed, **options)
        return loop, curves, kinds

    def choose(self, xy, flag, chord, answer, packed):
        if self.gate is None:
            return "model"
        row = np.asarray(gate_features(np.asarray(xy, dtype=np.float64), flag, np.asarray(chord, dtype=np.float64), answer, packed))
        z = np.r_[(row - np.asarray(self.gate["mean"])) / np.asarray(self.gate["spread"]), 1.0]
        return self.gate["choices"][int((z @ np.asarray(self.gate["weights"])).argmax())]


def main():
    import time

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model")
    parser.add_argument("queries")
    parser.add_argument("out")
    parser.add_argument("--raw", action="store_true", help="write the model's answer without cleaning")
    parser.add_argument("--gate", default="", help="gate file (outline_completer/gate.json): per shape, model answer, straight joins or nothing")
    parser.add_argument("--presmooth", type=float, default=0.0, help="smooth the cover's edge by this many points before the model sees it")
    args = parser.parse_args()
    completer = Completer(args.model, args.presmooth, args.gate or None)
    queries = np.load(args.queries)
    completed, counts, kinds_all = [], [], []
    spent_model = spent_clean = 0.0
    for row in range(len(queries["key"])):
        item = [queries[k][row] for k in ("xy", "flag", "t", "chord", "cover")]
        started = time.perf_counter()
        loop = completer.redraw(*item)
        spent_model += time.perf_counter() - started
        if not args.raw:
            import outline_clean

            started = time.perf_counter()
            kinds = []
            choice = completer.choose(item[0], item[1], item[3], loop, item[4])
            if choice == "line":
                loop = np.where(item[1][:, None] > 0.5, item[3], item[0])
            elif choice == "none":
                loop = np.asarray(item[0], dtype=np.float64)
            loop, curves = outline_clean.clean_loop(item[0], item[1], loop, kinds=kinds, cover=item[4],
                                                    **({} if choice == "model" else dict(snap=False, tidy=False)))
            if choice != "model":
                kinds = ["gate: " + choice] * len(curves)
            spent_clean += time.perf_counter() - started
            counts += [len(c) for c in curves]
            kinds_all += kinds
        completed.append(loop.astype(np.float32))
    keep = {k: queries[k] for k in ("key",)}
    np.savez_compressed(args.out, completed=np.stack(completed), one=np.stack(completed), **keep)
    n = len(completed)
    print(f"[SHIP] {n} outlines: model {spent_model / n * 1000:.1f} ms each on one core"
          + ("" if args.raw else f", cleaning {spent_clean / n * 1000:.1f} ms; curves per hidden stretch mean {np.mean(counts):.2f}, "
             f"over 6: {np.mean(np.array(counts) > 6):.0%}; " + ", ".join(f"{k} {kinds_all.count(k) / len(kinds_all):.0%}" for k in sorted(set(kinds_all))))
          + f" -> {args.out}")


if __name__ == "__main__":
    main()
