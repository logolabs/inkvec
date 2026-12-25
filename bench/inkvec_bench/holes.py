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

It says nothing of a picture traced from an opaque raster, whose page is part of the picture.
"""

from __future__ import annotations

import numpy as np


def even(artist8: np.ndarray, raster_px: int) -> np.ndarray:
    """Per pixel, whether the artist's coverage is the same one pixel of the traced raster all
    round. It depends on nothing of the trace, so the gate keeps it (`svgeval.artist_page`)."""
    from scipy.ndimage import maximum_filter1d, minimum_filter1d
    reach = 2 * (int(np.ceil(artist8.shape[0] / raster_px)) + 1) + 1
    least = most = artist8
    for axis in (0, 1):
        least = minimum_filter1d(least, reach, axis=axis)
        most = maximum_filter1d(most, reach, axis=axis)
    return least == most


def holes(ours8: np.ndarray, artist8: np.ndarray, where: np.ndarray) -> float:
    """`holes` (module documentation) from the 8-bit coverage (alpha) of two square renders of
    one size, `where` being the artist's `even`."""
    off = np.maximum(ours8, artist8) - np.minimum(ours8, artist8)
    return float(1e6 * off.sum(where=where, dtype=np.int64) / (255.0 * off.size))
