"""Holes and stains: page showing through where the artist's file is solid, or paint where it
is empty.

Every other measure of the gate looks at both files on a white page, as most viewers do. There a
hole in a white shape does not show, nor does white paint on the empty page, nor a shape drawn
half see-through in a colour that comes out right over white. On any other page all three do. The
first run of this measure found the third: skin tones traced at 75 % opacity from solid pixels
(`noto-emoji/emoji_u1f468_1f3fb_200d_2764_200d_1f468_1f3fd` at 128 px).

* `holes`   the missing or extra coverage, in millionths of the picture, counted only farther
            than one pixel of the traced raster from any place where the artist's own coverage
            changes; `geom` measures the outlines themselves. 0 for the artist's own file. One
            pixel of a 512 px raster is 3.8.

A picture traced from an opaque raster holds a page of its own, which fills every gap between two
shapes. So that page is taken away first (`without_page`), and only what is missing counts: where
the artist's file is solid, in a colour that is not the page's, and not beside white they drew
themselves, whose soft edge our page may give (`inked`).
"""

from __future__ import annotations

import re

import numpy as np

#: A solid colour is taken for the page's when no channel is further from white than this
#: (8 bits): white eyes are not holes, and a JPEG's white is not quite white.
NEAR_WHITE = 24

_SHAPE = re.compile(r"<(?:path|rect)\b[^>]*/>")
_DEFS = re.compile(r"<defs\b.*?</defs>", re.S)


def _most(values: np.ndarray, raster_px: int) -> np.ndarray:
    """Per pixel, the largest of `values` one pixel of the traced raster all round."""
    from scipy.ndimage import maximum_filter1d
    reach = 2 * (int(np.ceil(values.shape[0] / raster_px)) + 1) + 1
    for axis in (0, 1):
        values = maximum_filter1d(values, reach, axis=axis)
    return values


def even(artist8: np.ndarray, raster_px: int) -> np.ndarray:
    """Per pixel, whether the artist's coverage is the same one pixel of the traced raster all
    round. It depends on nothing of the trace, so the gate keeps it (`svgeval.artist_page`)."""
    return _most(artist8, raster_px) == 255 - _most(255 - artist8, raster_px)


def inked(artist8: np.ndarray, picture8: np.ndarray, raster_px: int) -> np.ndarray:
    """Per pixel, whether a trace of an opaque raster must have paint there besides its page: one
    pixel of the raster all round, the artist's coverage `artist8` is full and their picture on
    a white page, `picture8`, is not near white."""
    lightest = _most(picture8.min(axis=-1), raster_px)
    return even(artist8, raster_px) & (artist8 == 255) & (lightest < 255 - NEAR_WHITE)


def without_page(svg: str) -> str:
    """`svg` without the first shape it draws, for a file whose first shape is its page
    (`design.profile`)."""
    m = _SHAPE.search(_DEFS.sub(lambda d: " " * len(d[0]), svg))
    return svg if m is None else svg[:m.start()] + svg[m.end():]


def holes(ours8: np.ndarray, artist8: np.ndarray, where: np.ndarray) -> float:
    """`holes` (module documentation) from the 8-bit coverage (alpha) of two square renders of
    one size, `where` being the artist's `even`, or `inked` for an opaque raster."""
    off = np.maximum(ours8, artist8) - np.minimum(ours8, artist8)
    return float(1e6 * off.sum(where=where, dtype=np.int64) / (255.0 * off.size))
