"""False steps: sharp changes the trace shows where the artist's shading is smooth.

A gradient that comes back as a stack of strips, or as pieces with ragged borders, can look
wrong at a glance and still score well: each strip is within a few grey levels of the right
colour, so dE00 hardly moves, and `geom` compares the picture as a few flat colours, where a
faint step is not an edge at all. This measures the steps themselves.

Both files are rendered at the gate's size and compared by how fast the colour changes, not by
the colour: the change over `SPAN` render pixels, along x and along y. Where the artist's file
has no edge near, the two should change alike. What they differ by, beyond what rounding to
8 bits can explain, is added up over the picture.

* `steps`   the sum, as height times length: a false step `h` grey levels high (beyond the
            `FREE` first ones) straight across the picture reads `h`; at 45 degrees it reads
            about as much for the same length. 0 for the artist's own file.

It counts a sharp change the artist has not drawn, and a slope the artist has drawn and the
trace has not, alike: it is a distance to the artist's shading, not a smoothness score. A real
edge drawn less than an input pixel off is not counted; `geom` measures that.

Not from the literature: the total variation of the error image, restricted to where the truth
is smooth and with a dead zone for the rounding. See also: L. Rudin, S. Osher, E. Fatemi (1992),
Nonlinear total variation based noise removal algorithms, Physica D 60:259-268,
doi:10.1016/0167-2789(92)90242-F, for the total variation of an image.
"""

from __future__ import annotations

import numpy as np

#: The change is taken over this many render pixels: an anti-aliased step is one or two wide.
SPAN = 2
#: Grey levels of change that rounding can fake: four values, each off by up to a half.
FREE = 2
#: The artist's file has an edge where its own colour changes by more than this over `SPAN`.
EDGE = 6


def _changes(planes: list[np.ndarray], axis: int) -> np.ndarray:
    """The largest change over `SPAN` pixels along `axis`, of any of the channels `planes`."""
    most = None
    for a in planes:
        d = a[SPAN:] - a[:-SPAN] if axis == 0 else a[:, SPAN:] - a[:, :-SPAN]
        np.abs(d, out=d)
        most = d if most is None else np.maximum(most, d, out=most)
    return most


def _middle(axis: int, n: int) -> tuple[slice, slice]:
    """Where the changes along `axis` belong in the picture: at the middle of their span."""
    at = (slice(SPAN // 2, n - SPAN + SPAN // 2), slice(None))
    return at if axis == 0 else at[::-1]


def smooth(artist8: np.ndarray, raster_px: int) -> np.ndarray:
    """Per pixel, whether the artist's file has no edge within one pixel of the traced raster.
    It depends on nothing of the trace, so the gate keeps it (`svgeval.artist_page`)."""
    from scipy.ndimage import maximum_filter1d
    n = artist8.shape[0]
    planes = [artist8[..., k].astype(np.int16) for k in range(3)]
    edge = np.zeros((n, n), dtype=np.uint8)
    for axis in (0, 1):
        edge[_middle(axis, n)] |= _changes(planes, axis) > EDGE
    reach = int(np.ceil(n / raster_px)) + SPAN
    for axis in (0, 1):
        edge = maximum_filter1d(edge, 2 * reach + 1, axis=axis)
    return edge == 0


def steps(ours8: np.ndarray, artist8: np.ndarray, where: np.ndarray) -> float:
    """`steps` (module documentation) of a render of the trace against one of the artist's
    file: 8-bit RGB, square, of one size, `where` being the artist's `smooth`."""
    n = artist8.shape[0]
    # Two changes differ by the change of the difference.
    off = [ours8[..., k].astype(np.int16) - artist8[..., k] for k in range(3)]
    excess = np.zeros((n, n), dtype=np.int16)
    for axis in (0, 1):
        at = _middle(axis, n)
        np.maximum(excess[at], _changes(off, axis) - FREE, out=excess[at])
    return float(excess.sum(where=where, dtype=np.int64)) / (SPAN * n)
