"""What the regression gate measures, and which of it can block a change.

`AXES` is the whole list. An axis with a `margin` blocks: a change must show that the set's number
did not rise by that much (`gate_stats.decide`). An axis without one is only shown, for reading a
change and for the history (`history.py`). Lower is better on every one, and on every axis that
blocks the artist's own file reads 0: the gate measures how far a trace is from what the artist
made, not how little it holds.

    de00          colour error against the artist's picture, on a white page (CIEDE2000)
    geom          mean distance between our edges and the artist's, in input pixels: the area
                  where the two files, drawn flat in the artist's colours, disagree, over the
                  length of the artist's edges (`inkvec_bench/geomatch.py`)
    ratio_gap     |ln(numbers we write / numbers the artist wrote)|: the coordinate count, so
                  that twice and half as many are equally far
    gradient_gap  the same of the gradients the file is painted with
    colour_gap    share of the two files' colours that only one of them has, gradient stops
                  included: colours we made up, and the artist's we did not find
                  (`design.palette_gap`)
    steps         false steps inside the artist's shading, in grey levels
                  (`inkvec_bench/steps.py`)
    holes         page showing through solid parts, and paint on the empty page, in millionths
                  of the picture (`inkvec_bench/holes.py`)
    flaws         places where a person would see that it is not the same drawing: an outline of
                  the artist's that is gone, one of ours that is not theirs, or one that runs the
                  wrong way (`inkvec_bench/looks.py`)
    direction     how far off the artist's our outlines run, in degrees (`inkvec_bench/looks.py`):
                  the gate's measure of smoothness, taken on the outlines that can be seen
    invented      outline of our shapes where the artist drew none, in sides of the picture: shading
                  copied with rings, shards and specks (`inkvec_bench/invented.py`)
    jagged        outline of ours that turns back and forth where the artist's does not, in sides of
                  the picture (`inkvec_bench/jagged.py`)
    time          the tracer's time against a reference build (`ci_gate`, "Trace time")

Shown only: `turning_gap`, |our outlines' turning - the artist's|, in radians per canvas side
(`inkvec_bench/turning.py`); `stop_gap`, `element_gap` and `byte_gap` (gradient stops, elements, file size, as
`ratio_gap`), which follow the axes above; the raw `turning` and `ratio`, where lower is not
better; `self_res` (the traced raster against the trace drawn at its size) and `geom_far`
(the part of `geom` more than a pixel from any artist edge: missing or invented features).

Turning and numbers blocked as raw values until 2026-10-10, lower counting as better; but the
artists' files turn more than the traces of lucide, material-icons and simple-icons do, and
noto-emoji on `web` writes fewer numbers than its artists, so a trace moving toward the artist
read as a regression. `steps`, `holes` and the counts joined on 2026-12-25, after gradients that
had come back as strips and halves of shapes that had gone see-through passed every axis there was.
`flaws` and `direction` joined on 2026-12-26: a hand that had come back as a mitten, and a round
collar as five straight lines, had passed them too. `turning_gap` blocked until 2026-12-28. It adds up
every outline in the file, also those under another shape, and grows with every detail found: of the
128 icons it called worse on one change, at 128 px, 106 had outlines that ran closer to the artist's.
`direction` asks the same of the outlines that can be seen. `invented` joined on 2026-12-29: soap
bubbles had come back in ragged rings of flat colour, with every measure of the picture better. So did
`jagged`: an average over all outlines hardly notices the few in teeth, and those are what one sees.
"""
from __future__ import annotations

import functools
import math
import re
from dataclasses import dataclass
from pathlib import Path

import svgeval
from inkvec_bench import design

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Axis:
    name: str
    #: How the icons' values make the set's number (`gate_stats.compare`).
    aggregate: str
    #: The relative rise that blocks a change; None for an axis that is only shown.
    margin: float | None
    #: What it says, for the reports.
    what: str
    #: A rise of the set's number smaller than this, in the axis's own unit, never blocks: a
    #: percentage of nearly nothing says nothing. Set to about what the margin was when the axis
    #: joined, so that a better trace is not held to a stricter rule.
    slack: float = 0.0


TIME_AXIS = "time"

AXES = (
    Axis("de00", "macro", 0.01, "colour error"),
    Axis("geom", "macro", 0.02, "distance between edges, px"),
    Axis("ratio_gap", "macro", 0.03, "coordinate count, from the artist's"),
    # One gradient on one icon whose artist has none is 0.004: that still blocks.
    Axis("gradient_gap", "macro", 0.05, "gradient count, from the artist's", slack=0.002),
    Axis("colour_gap", "macro", 0.05, "colours that are not the artist's, share", slack=0.003),
    Axis("steps", "macro", 0.05, "false steps in shading, grey levels", slack=0.02),
    Axis("holes", "macro", 0.05, "page showing through, millionths of the picture", slack=0.5),
    Axis("flaws", "macro", 0.05, "places that look wrong", slack=0.02),
    Axis("direction", "macro", 0.03, "smoothness of the visible outlines, degrees from the artist's"),
    Axis("invented", "macro", 0.05, "outline the artist did not draw, sides of the picture", slack=0.001),
    Axis("jagged", "macro", 0.05, "outline in teeth, sides of the picture", slack=0.001),
    Axis(TIME_AXIS, "geo", 0.25, "tracing time"),
    Axis("turning_gap", "macro", None, "turning of all outlines, from the artist's"),
    Axis("stop_gap", "macro", None, "gradient stops, from the artist's"),
    Axis("element_gap", "macro", None, "elements, from the artist's"),
    Axis("byte_gap", "macro", None, "file size, from the artist's"),
    Axis("turning", "micro", None, "turning, raw"),
    Axis("ratio", "macro", None, "coordinates over the artist's"),
    Axis("self_res", "micro", None, "error against the traced raster"),
    Axis("geom_far", "macro", None, "missing or invented features, px"),
)
BY_AXIS = {a.name: a for a in AXES}
#: The scores kept per icon, in the order of a baseline's rows; a row ends with the SVG's hash.
#: New ones go last: a row written before them is shorter, and lacks only those.
ROW_AXES = ("de00", "turning", "ratio", "self_res", "geom", "geom_far", "steps", "holes",
            "colour_gap", *design.GATE_COUNTS, "flaws", "direction", "invented", "jagged")
#: Which count of the file each distance is taken of (`with_gaps`).
GAP_OF = {"gradient_gap": "gradients", "stop_gap": "stops", "element_gap": "elements",
          "byte_gap": "bytes"}

#: Side of each committed raster tier, in px (every screen raster is square:
#: `tests/test_ci_gate.py` checks it). An opaque tier `<base>op` has its base tier's side.
TIER_PX = {"128ss": 128, "512ss": 512, "web": 400}


def side_of(tier: str) -> int:
    """The side of a tier's rasters, in px."""
    return TIER_PX[svgeval.base_tier(tier)]


def canvas_side(svg: str) -> float | None:
    """The longer side of an SVG's canvas, in its own user units: the viewBox's, else the
    root's width and height. The harness fits the longer side to the raster
    (`inkvec_bench.render.fit_viewbox`), so a turning per user unit times this side is a
    turning per raster side, the same in the artist's units and in the trace's px."""
    head = svg[:svg.find(">", svg.find("<svg")) + 1] if "<svg" in svg else ""
    m = re.search(r'viewBox\s*=\s*"\s*[-\d.eE+]+[\s,]+[-\d.eE+]+[\s,]+([\d.eE+]+)[\s,]+([\d.eE+]+)', head)
    if m:
        return max(float(m.group(1)), float(m.group(2))) or None
    dims = [re.search(rf'\s{a}\s*=\s*"\s*([\d.]+)', head) for a in ("width", "height")]
    vals = [float(d.group(1)) for d in dims if d]
    return max(vals) if vals and max(vals) > 0 else None


@functools.cache
def artist(key: str, px: int) -> dict:
    """What the artist's file of icon `family/stem` holds: its `turning` per canvas side (read
    as written: a scale in a `transform` is not applied, and none of the screen set's files
    scales a group) and its `design.GATE_COUNTS`. Zeros when the file is missing."""
    from inkvec_bench.turning import turning
    corpus, stem = key.split("/", 1)
    path = ROOT / "bench" / "data" / "corpus_svg" / corpus / f"{stem}.svg"
    if not path.exists():
        return dict.fromkeys(("turning", *design.GATE_COUNTS), 0)
    svg = path.read_text(encoding="utf-8")
    prof = svgeval.artist_design(path, px)
    return {"turning": turning(svg) * (canvas_side(svg) or 0.0),
            **{k: prof[k] for k in design.GATE_COUNTS}}


def with_gaps(rows: dict, tier: str) -> dict:
    """Add each row's distances from the artist's file (module documentation), in place, and
    return the rows. A count that a row does not hold has no distance."""
    px = side_of(tier)
    for k, r in rows.items():
        a = artist(k, px)
        r["turning_gap"] = abs(r["turning"] * px - a["turning"])
        r["ratio_gap"] = abs(math.log(max(r["ratio"], 1e-9)))
        for gap, count in GAP_OF.items():
            if count in r:
                r[gap] = design.count_gap(r[count], a[count])
    return rows
