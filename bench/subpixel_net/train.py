#!/usr/bin/env python3
"""Train the network of crates/inkvec-subpixel and write its weights.

    python3 bench/subpixel_net/train.py --out crates/inkvec-subpixel/src/weights.bin

Needs jax, numpy, scipy, Pillow and the renderer of `bench/requirements.txt`; about four
minutes to render the drawings (once, 1.8 GB in --cache) and --minutes of training on four
cores. The network that ships was trained for eleven.

What it learns: the drawings of `bench/data/corpus_svg`, rendered at 1024 px and split into
their shapes, and 380 generated pictures of thin things (combs, fans, palms with fingers,
lettering). A sample is a piece of one around an edge, at 4 to 32 rendered pixels to a pixel,
where one of its colours is "the ink". The network is given what the tracer knows of every
pixel, the ink's share and how far its colour is from the ink's, and learns which of the
sixteen sub-squares are the ink's. A pixel's scores may be moved by any one amount, for only
their order within the pixel is used.

Left out: the icons of the regression gate and those of `held_out.txt`, which it is measured
on, with their relatives (the same emoji in another skin tone or sex); and OpenMoji, whose
licence (CC BY-SA) would extend to the weights.
"""

import argparse
import json
import re
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
DRAWINGS = HERE.parent / "data" / "corpus_svg"
SIDE = 1024  # rendered pixels
U = 4  # sub-squares to a side of a pixel
INPUTS, WIDTH, LAYERS = 7, 24, 6  # as in crates/inkvec-subpixel/src/lib.rs
PATCH, EDGE, BATCH = 28, 3, 48  # pixels to a side, how many at its rim do not count, samples
THIN, THIN_KEPT = 400, 20  # generated pictures, and how many of them are for checking


# ---- the drawings -------------------------------------------------------------------------


def render(svg):
    """The drawing at SIDE px: premultiplied red, green, blue and opacity, 0 to 255."""
    from inkvec_bench import render as r

    p = np.asarray(r.pixels(svg.read_text(encoding="utf-8"), SIDE, SIDE)).astype(np.float32)
    if p.shape[-1] == 3:
        p = np.concatenate([p, np.full(p.shape[:2] + (1,), 255, np.float32)], -1)
    p[..., :3] *= p[..., 3:] / 255
    return p


def shapes(svg):
    """Number the drawing's shapes: neighbouring pixels of slowly changing colour are one, and
    anti-aliased pixels go to the nearest. Returns the map and every shape's mean colour."""
    from scipy import ndimage
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    p = render(Path(svg))
    at = np.arange(SIDE * SIDE).reshape(SIDE, SIDE)
    right = np.abs(p[:, 1:] - p[:, :-1]).max(-1) <= 2.5
    below = np.abs(p[1:] - p[:-1]).max(-1) <= 2.5
    a = np.r_[at[:, :-1][right], at[:-1][below]]
    b = np.r_[at[:, 1:][right], at[1:][below]]
    links = coo_matrix((np.ones(len(a), bool), (a, b)), shape=(at.size, at.size))
    n, piece = connected_components(links, directed=False)
    size = np.bincount(piece)
    keep = np.argsort(-size)[:250]
    keep = keep[size[keep] >= 12]
    name = np.zeros(n, np.uint8)
    name[keep] = np.arange(1, len(keep) + 1)
    top = name[piece].reshape(SIDE, SIDE)
    if (top == 0).any():
        i = ndimage.distance_transform_edt(
            top == 0, return_distances=False, return_indices=True
        )
        top = top[i[0], i[1]]
    c = top[1:-1, 1:-1]
    inside = np.zeros_like(top, bool)
    inside[1:-1, 1:-1] = (
        (c == top[:-2, 1:-1]) & (c == top[2:, 1:-1]) & (c == top[1:-1, :-2]) & (c == top[1:-1, 2:])
    )
    w = np.where(inside, 1, 0.001).ravel()
    total = np.maximum(np.bincount(top.ravel(), w, 256), 1e-9)
    colour = [np.bincount(top.ravel(), w * p[..., k].ravel(), 256) / total for k in range(4)]
    return top, np.stack(colour, -1).round().astype(np.uint8)


def fonts():
    """The system's fonts that can be drawn with."""

    def usable(f):
        try:
            return bool(ImageFont.truetype(str(f), 40) and ImageFont.truetype(str(f), 177))
        except OSError:
            return False

    return [str(f) for f in sorted(Path("/usr/share/fonts/truetype").rglob("*.ttf")) if usable(f)]


def thin(job):
    """A generated map of thin things: strokes side by side, palms with fingers or slits, fans,
    lettering, rings."""
    seed, faces = job
    r = np.random.default_rng(seed)
    im = Image.new("L", (SIDE, SIDE), 1)
    d = ImageDraw.Draw(im)
    d.fontmode = "1"
    names = iter(int(i) % 249 + 2 for i in range(10_000))

    def stroke(points, w, name):
        points = [tuple(p) for p in points]
        d.line(points, fill=name, width=max(1, int(round(w))), joint="curve")
        if w >= 2:
            for x, y in (points[0], points[-1]):
                d.ellipse([x - w / 2, y - w / 2, x + w / 2, y + w / 2], fill=name)

    for _ in range(int(r.integers(40, 80))):
        kind, c, a = r.integers(5), r.uniform(0, SIDE, 2), r.uniform(0, 2 * np.pi)
        w = np.exp(r.uniform(np.log(2.5), np.log(16)))
        gap = np.exp(r.uniform(np.log(2), np.log(14)))
        m, length, name = int(r.integers(2, 8)), r.uniform(30, 220), next(names)
        u = np.array([np.cos(a), np.sin(a)])
        v = np.array([-u[1], u[0]])
        taper = r.uniform(-0.25, 0.25) if r.random() < 0.5 else 0
        bend = r.uniform(-0.6, 0.6) if r.random() < 0.6 else 0
        t = np.linspace(0, 1, 14)[:, None]

        def ray(start, angle, length, w, name):
            q = np.array([np.cos(angle), np.sin(angle)])
            z = np.array([-q[1], q[0]])
            stroke(start + t * length * q + (t - t * t) * bend * length * z, w, name)

        if kind == 0:
            for i in range(m):
                start = c + v * (w + gap) * (i - m / 2)
                ray(start, a + taper * (i - m / 2) / m, length * r.uniform(0.8, 1.1), w, name)
        elif kind == 1:
            wide = m * (w + gap)
            high = wide * r.uniform(0.6, 1.3)
            corners = [c - v * wide / 2, c + v * wide / 2]
            corners += [corners[1] - u * high, corners[0] - u * high]
            d.polygon([tuple(p) for p in corners], fill=name)
            slits = r.random() < 0.4
            other = next(names) if slits else name
            for i in range(m):
                start = c + v * (w + gap) * (i - (m - 1) / 2) - u * (high * 0.8 if slits else w)
                far = high * 0.7 if slits else length * r.uniform(0.3, 0.8) + w
                ray(start, a + taper * 2 * (i - m / 2) / m, far, gap if slits else w, other)
        elif kind == 2:
            for i in range(m):
                turn = 2 * np.pi * i / m * (1 if r.random() < 0.5 else 0.3)
                ray(c, a + turn, length * 0.7, w, name)
        elif kind == 3 and faces:
            size = int(np.exp(r.uniform(np.log(26), np.log(190))))
            font = ImageFont.truetype(faces[r.integers(len(faces))], size)
            signs = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789&@#%?!"
            text = "".join(r.choice(list(signs), int(r.integers(2, 9))))
            d.text(tuple(c - 60), text, fill=name, font=font)
        else:
            q = r.uniform(8, 90)
            turn = np.linspace(0, 2 * np.pi * r.uniform(0.3, 1), 40)[:, None] + a
            for i in range(int(r.integers(1, 4))):
                ring = np.concatenate([np.cos(turn), np.sin(turn)], 1)
                stroke(c + (q + i * (w + gap)) * ring, w, name)
    return np.rot90(np.asarray(im), r.integers(4)).copy()


def related(corpus, stem):
    """The name that the same emoji in another skin tone or sex shares."""
    if corpus not in ("noto-emoji", "twemoji"):
        return f"{corpus}/{stem.lower()}"
    drop = "1f3fb 1f3fc 1f3fd 1f3fe 1f3ff 200d fe0f 2640 2642".split()
    who = "1f468 1f469 1f9d1 1f466 1f467 1f474 1f475 1f9d3 1f476 1f9d2".split()
    parts = re.split(r"[-_]", stem.lower().replace("emoji_u", ""))
    parts = {p for p in parts if p not in drop}
    return f"{corpus}/" + "_".join(sorted(parts - set(who)) or sorted(parts)[:1])


def drawings():
    """Every drawing there is to learn from, and whether it is kept for checking."""
    import svgeval

    seen = {related(i["corpus"], i["stem"]) for i in svgeval.load_sets()["screen"]}
    for key in (HERE / "held_out.txt").read_text().split():
        seen.add(related(*key.split("/", 1)))
    out = []
    for f in sorted(DRAWINGS.glob("*/*.svg")):
        name = related(f.parent.name, f.stem)
        if f.parent.name != "openmoji" and name not in seen:
            out.append((str(f), zlib.crc32(name.encode()) % 12 == 0))
    return out


def prepare(cache):
    """Render everything into `cache`, once."""
    cache.mkdir(parents=True, exist_ok=True)
    if not (cache / "list.json").exists():
        files = drawings()
        new = lambda name, n: np.lib.format.open_memmap(  # noqa: E731
            cache / name, "w+", np.uint8, (n, SIDE, SIDE)
        )
        maps, colours, kept = new("maps.npy", len(files) + THIN), [], []
        with Pool() as pool:
            for (_, check), (top, colour) in zip(files, pool.imap(shapes, [f for f, _ in files])):
                if top.max() > 1:
                    maps[len(kept)] = top
                    colours.append(colour)
                    kept.append(check)
            faces = fonts()
            for i, top in enumerate(pool.imap(thin, [(s, faces) for s in range(THIN)])):
                maps[len(kept) + i] = top
        maps.flush()
        np.save(cache / "colours.npy", np.stack(colours))
        (cache / "list.json").write_text(json.dumps(kept))
    kept = np.array(json.loads((cache / "list.json").read_text()))
    return np.load(cache / "maps.npy", mmap_mode="r"), np.load(cache / "colours.npy"), kept


class Samples:
    """Pieces of the drawings, as the tracer would see them."""

    def __init__(self, cache):
        self.maps, self.colours, check = prepare(cache)
        self.drawn = len(check)
        self.learn, self.check = np.flatnonzero(~check), np.flatnonzero(check)
        self.edges = {}

    def edge(self, k, r):
        """A pixel at an edge of map `k`, or None if it has none."""
        if k not in self.edges:
            a = self.maps[k]
            at = np.argwhere(a[:-1, :-1] != a[1:, 1:]).astype(np.int16)
            few = np.random.default_rng(int(k)).permutation(len(at))[:3000]
            self.edges[k] = at[few]
        at = self.edges[k]
        return at[r.integers(len(at))] if len(at) else None

    def one(self, k, r, scale=None):
        while (at := self.edge(k, r)) is None:
            k = int(r.choice(self.learn))
        y, x = map(int, at)
        real = k < self.drawn
        if scale is None:
            of, how = ([4, 8, 12, 16, 24, 32], [0.08, 0.37, 0.2, 0.15, 0.12, 0.08])
            of, how = (of, how) if real else ([4, 8, 12], [0.2, 0.6, 0.2])
            scale = int(r.choice(of, p=how))
        a, n = self.maps[k], PATCH * scale
        ink, other = int(a[y, x]), int(a[y + 1, x + 1])
        if r.random() < 0.5:
            ink, other = other, ink
        c = self.paint(k, ink, other, r)
        if r.random() < 0.5:  # one colour of the drawing against everything else
            on = np.abs(c - c[ink]).max(-1) <= 2.5
            on[other] = False
        else:  # any half of its shapes, given one colour
            on = r.random(256) < 0.5
            on[ink], on[other] = True, False
        c = self.apart(c, on, ink, r)
        # The piece, turned and mirrored at random; outside the picture there is nothing.
        y0, x0 = (v - int(r.integers(n // 4, 3 * n // 4)) for v in (y, x))
        top = np.zeros((n, n), np.uint8)
        ya, xa, yb, xb = max(y0, 0), max(x0, 0), min(y0 + n, SIDE), min(x0 + n, SIDE)
        top[ya - y0 : yb - y0, xa - x0 : xb - x0] = a[ya:yb, xa:xb]
        top = np.rot90(top, r.integers(4))
        top = top[:, ::-1] if r.integers(2) else top
        c[0], on[0] = 0, False
        s = scale // U
        cells = on[top].reshape(PATCH * U, s, PATCH * U, s).mean((1, 3), dtype=np.float32)
        cells = cells.reshape(PATCH, U, PATCH, U).transpose(0, 2, 1, 3).reshape(PATCH, PATCH, -1)
        g = max(1, s // 2)
        beside = ((c - c[ink]) / 255)[top[g // 2 :: g, g // 2 :: g]]
        m = n // g // PATCH
        beside = beside.reshape(PATCH, m, PATCH, m, 4).mean((1, 3)).astype(np.float32)
        return np.round(cells.mean(-1) * 255) / 255, beside, cells

    def paint(self, k, ink, other, r):
        """The colours of map `k`'s shapes: the drawing's, or for a generated one a few."""
        if k < self.drawn:
            return self.colours[k].astype(np.float32)
        q = r.uniform(0, 255, (int(r.integers(2, 6)), 4))
        q[:, 3] = 255 if r.random() < 0.6 else r.choice([0, 255], len(q))
        q[:, :3] *= q[:, 3:] / 255
        c = q[r.integers(len(q), size=256)].astype(np.float32)
        c[ink], c[other] = q[0], q[1]
        return c

    @staticmethod
    def apart(c, on, ink, r):
        """Give the shapes `on` the ink's colour and keep every other one visibly off it."""
        ink = c[ink].copy()
        c[on] = ink
        near = ~on & (np.abs(c - ink).max(-1) < 20)
        c[near] = 255 - ink if ink[3] < 128 else np.r_[ink[3] - ink[:3], ink[3]]
        if (np.abs(c[near] - ink).max(-1) < 20).any():
            c[near] = np.r_[np.zeros(3), 255.0] if ink[:3].max() > 90 else np.full(4, 255.0)
        c = c[:, np.r_[r.permutation(3), 3]]
        if r.random() < 0.5:
            c[:, :3] = c[:, 3:] - c[:, :3]
        return c

    def batch(self, seed):
        r = np.random.default_rng(seed)
        made = self.drawn + THIN_KEPT + r.integers(THIN - THIN_KEPT, size=BATCH)
        which = np.where(r.random(BATCH) < 0.3, made, r.choice(self.learn, BATCH))
        return self.stack(which, r)

    def stack(self, which, r, scale=None):
        rows = [self.one(int(k), r, scale) for k in which]
        return [np.stack(v).astype(np.float32) for v in zip(*rows)]


# ---- the network --------------------------------------------------------------------------


def make():
    """The network, its loss and its training step."""
    import jax
    import jax.numpy as jnp

    def new(key):
        keys = iter(jax.random.split(key, LAYERS + 2))

        def layer(shape, gain=1.0):
            spread = gain * np.sqrt(2 / np.prod(shape[:-1]))
            return jax.random.normal(next(keys), shape) * spread, jnp.zeros(shape[-1])

        first = layer((5, 5, INPUTS, WIDTH))
        middle = [layer((3, 3, WIDTH, WIDTH), 0.5) for _ in range(LAYERS)]
        return first, middle, (jnp.zeros((1, 1, WIDTH, U * U)), jnp.zeros(U * U))

    def conv(x, layer):
        order = ("NHWC", "HWIO", "NHWC")
        y = jax.lax.conv_general_dilated(x, layer[0], (1, 1), "SAME", dimension_numbers=order)
        return y + layer[1]

    def scores(net, share, beside):
        first, middle, last = net
        plain = jnp.stack([share - 0.5, (share <= 0) - 0.5, (share >= 1) - 0.5], -1)
        h = jax.nn.relu(conv(jnp.concatenate([plain, beside], -1).astype(jnp.float32), first))
        for layer in middle:
            h = h + jax.nn.relu(conv(h, layer))
        return 16 * jnp.tanh(conv(h, last) / 16)

    def moved(s, share):
        """The scores moved, pixel by pixel, so that their sub-squares add up to its share."""
        share = jnp.clip(share, 1e-4, 1 - 1e-4)
        level = jnp.log(share / (1 - share))
        low, high = level - s.max(-1) - 0.01, level - s.min(-1) + 0.01
        for _ in range(13):
            b = 0.5 * (low + high)
            less = jax.nn.sigmoid(s + b[..., None]).mean(-1) < share
            low, high = jnp.where(less, b, low), jnp.where(less, high, b)
        b = 0.5 * (low + high)
        for _ in range(4):
            q = jax.nn.sigmoid(s + b[..., None])
            slope = jnp.maximum((q * (1 - q)).mean(-1), 1e-6)
            b = jnp.clip(b + (share - q.mean(-1)) / slope, low, high)
        return s + jax.lax.stop_gradient(b)[..., None]

    def mixed(share):
        w = ((share > 0) & (share < 1)).astype(jnp.float32)
        rim = jnp.zeros_like(w).at[:, EDGE:-EDGE, EDGE:-EDGE].set(1)
        return w * rim

    def loss(net, share, beside, cells):
        s = moved(scores(net, share, beside), share)
        e = jnp.maximum(s, 0) - s * cells + jnp.log1p(jnp.exp(-jnp.abs(s)))
        return (e.mean(-1) * mixed(share)).sum() / mixed(share).sum()

    @jax.jit
    def step(net, m, v, t, rate, *sample):
        e, g = jax.value_and_grad(loss)(net, *sample)
        size = jnp.sqrt(sum((a * a).sum() for a in jax.tree.leaves(g)))
        g = jax.tree.map(lambda a: a * jnp.minimum(1, 0.5 / (size + 1e-9)), g)
        m = jax.tree.map(lambda a, b: 0.9 * a + 0.1 * b, m, g)
        v = jax.tree.map(lambda a, b: 0.999 * a + 0.001 * b * b, v, g)

        def new(p, a, b):
            return p - rate * (a / (1 - 0.9**t)) / (jnp.sqrt(b / (1 - 0.999**t)) + 1e-8)

        return jax.tree.map(new, net, m, v), m, v, e

    @jax.jit
    def judge(net, share, beside, cells):
        """How far the sub-squares of mixed pixels are from the truth, 0 to 1: enlarged by a
        cubic, as without the network, and with it."""
        q = PATCH * U
        big = jax.image.resize(share, (len(share), q, q), "cubic")
        big = big.reshape(-1, PATCH, U, PATCH, U).transpose(0, 1, 3, 2, 4)
        ways = 16 * (big.reshape(cells.shape) - 0.5), scores(net, share, beside)
        off = [jnp.abs(jax.nn.sigmoid(moved(s, share)) - cells).mean(-1) for s in ways]
        return jnp.stack([(e * mixed(share)).sum() / mixed(share).sum() for e in off])

    return new(jax.random.PRNGKey(0)), step, judge, jax.tree.map


def train(samples, minutes):
    net, step, judge, each = make()
    m = v = each(np.zeros_like, net)
    mean = net
    r = np.random.default_rng(7)
    kept = {
        "drawings": [samples.stack(r.choice(samples.check, BATCH), r, 8) for _ in range(6)],
        "thin": [
            samples.stack(samples.drawn + r.integers(THIN_KEPT, size=BATCH), r, 8)
            for _ in range(3)
        ],
    }
    pool = ThreadPoolExecutor(3)
    queue = [pool.submit(samples.batch, 100 + i) for i in range(6)]
    begin = last = time.time()
    t = 0
    while (done := (time.time() - begin) / (60 * minutes)) < 1:
        t += 1
        queue.append(pool.submit(samples.batch, 1000 + t))
        rate = 2.5e-3 * min(1, t / 200) * (0.5 + 0.5 * np.cos(np.pi * done)) + 1e-5
        net, m, v, _ = step(net, m, v, t, rate, *queue.pop(0).result())
        keep = min(0.998, (t + 1) / (t + 20))
        mean = each(lambda a, b: keep * a + (1 - keep) * b, mean, net)  # noqa: B023
        if time.time() - last > 60:
            last = time.time()
            report(t, mean, judge, kept)
    report(t, mean, judge, kept)
    for f in queue:
        f.cancel()
    return mean


def report(t, net, judge, kept):
    off = {k: np.mean([judge(net, *s) for s in v], 0) for k, v in kept.items()}
    words = [f"{k}: enlarged {a:.4f}, network {b:.4f}" for k, (a, b) in off.items()]
    print(f"{t:5d} steps | {' | '.join(words)}", flush=True)


def pack(net):
    """Every layer: a scale and a bias per channel out, then a byte per weight."""
    first, middle, last = net
    out = b""
    for weights, bias in [first, *middle, last]:
        w = np.asarray(weights, np.float64)
        scale = np.abs(w).max((0, 1, 2)) / 127
        scale[scale == 0] = 1
        out += scale.astype("<f4").tobytes() + np.asarray(bias).astype("<f4").tobytes()
        out += np.round(w / scale).astype(np.int8).tobytes()
    return out


def main():
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--minutes", type=float, default=11)
    a.add_argument("--cache", type=Path, default=Path("/tmp/inkvec-subpixel"))
    a = a.parse_args()
    samples = Samples(a.cache)
    print(len(samples.learn), "drawings to learn from,", len(samples.check), "to check on")
    a.out.write_bytes(pack(train(samples, a.minutes)))


if __name__ == "__main__":
    main()
