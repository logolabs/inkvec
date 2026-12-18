"""The regression gate: score the 246-icon screen set under eight conditions, and fail when a
change cannot show it is not worse than the recorded baseline.

    python bench/ci_gate.py --exe target/release/inkvec [--workers N]
    python bench/ci_gate.py --exe ... --conditions quality-512ss,fast-512ss   # a subset
    python bench/ci_gate.py --exe ... --write-baseline        # record this build (a decision)
    python bench/ci_gate.py --exe ... --bypass-gate "Strong justification approved by user"
    python bench/ci_gate.py --exe ... --report-json out/gate.json --artifact-dir out/gate
    python bench/ci_gate.py --exe ... --time-ref main/inkvec  # gate trace time against main

Conditions
----------
Each condition is a tracer mode and an intake tier of the same 246 icons (`CONDITIONS`):

    quality-128ss   quality-512ss   quality-512ssop   quality-web
    fast-128ss      fast-512ss      fast-512ssop      fast-web

`128ss` / `512ss` are the committed 8x-supersampled rasters at 128 and 512 px; `512ssop` is
the 512 px raster flattened onto white, an opaque logo on a white page (`svgeval.item_paths`
derives it). `web` is a logo as it usually reaches a tracer: the 512 px raster on white,
resized to 400 px (bicubic) and saved as a JPEG at quality 80 with 4:2:0 chroma, so blur,
ringing, block artefacts and half-resolution colour (`build_web_tier.py`; the JPEG files are
committed). Every condition is judged at 1024 px against the artist's file.

Why eight and not one. The gate used to score Quality at 128 px only, 98 % transparent; users
send 512-2048 px, mostly opaque. On the 0.2.4 boundary-solve rewrite the 128 px gate read
-8.5 % dE00 where 512 px read -0.9 % (indistinguishable from zero), per-icon deltas at 128
and 512 px were uncorrelated (Spearman +0.14), and material-icons went from -47 % at 128 px
to +14 % at 512 px: a regression the old gate could not see (r2-eval, 2026-10-02). 128 px
stays as the continuity row; Fast mode had no fidelity gate at all. The rasters above are
exact renders, noiseless but for 8-bit rounding; the files users send have been resampled
and compressed on the way, and a tracer tuned on exact renders alone can fit that noise
(a ringing edge read as a thin band of its own colour, a JPEG block read as a corner). The
`web` rows gate that case.

Axes and the decision
---------------------
Per condition, five axes are gated against the per-icon baseline of the same condition:

* **dE00**    colour error against the artist's render, family-macro mean, margin `MARGINS`
* **turning_gap** distance from the artist's control-polygon turning: |the trace's turning
              per unit length × the raster's side − the artist's turning per unit length
              × the longer side of its canvas|, family-macro mean (`with_gaps`,
              `inkvec_bench/turning.py`). Scale-free, and zero where the trace turns exactly
              as much as the artist's file
* **ratio_gap** distance from the artist's parameter count, |ln(parameters / the
              artist's)|, family-macro mean: twice and half the artist's count are equally far
* **geom**    geometric match to the artist's file, family-macro mean: the mean distance,
              in input pixels, between the trace's edges and the artist's, read as the area
              where the two files, drawn flat in the artist's colours, disagree, over the
              length of the artist's edges (`inkvec_bench/geomatch.py`). An edge moved by
              `δ` reads `δ`; the artist's own file reads 0
* **time**    the tracer's wall time per icon, family-macro geometric mean (so the change is
              the geometric mean of the per-icon slowdowns); margin 25 % (Quality), 40 %
              (Fast). Gated only with `--time-ref`, against a reference build timed in the
              same run; otherwise reported. See "Trace time" below

and the raw `turning` (plain mean) and `ratio` (family-macro mean), `self_res` and
`geom_far` (the part of `geom` more than an input pixel from any artist edge: missing or
extra features) are reported. Turning and parameters were gated raw until 2026-10-10, lower
counting as better; but the artists' files turn more than the traces of lucide, material-icons
and simple-icons (per canvas side 3.35, 6.71 and 8.73 against 2.65, 4.70 and 6.89 at
512ssop), and noto-emoji on `web` writes fewer numbers than its artists, so a trace moving
toward the artist read as a regression. The gaps are computed from the stored rows, so the
baselines needed no re-trace. For each axis, `bench/gate_stats.py` computes the relative
change of the aggregate with a paired, family-stratified bootstrap interval (Koehn 2004)
and takes a non-inferiority verdict (Lakens 2017) against the effective margin
max(`MARGINS`, minimum detectable effect): the change passes when the one-sided 95 % upper
bound is below it (or nothing changed at all) and fails otherwise. There is no
"inconclusive" verdict: where the 246 icons cannot resolve the requested margin (a broad
edit at 512 px), a change passes as "within-noise" unless its upper bound reaches the
smallest rise the set would detect (Card et al. 2020), and the report marks those passes.

Icons whose SVG bytes match the baseline's (SHA-256) take the baseline's numbers exactly,
so a byte-identical build is "identical" on every axis whatever platform scores it. They are
not even scored: each SVG is hashed as soon as it is traced, and a match skips the renders
(`svgeval.score_one`; `--rescore` scores every icon, to check the scorer). What the artist's
file contributes (its reference render, its side of `geom`, its design profile) is cached in
`bench/data/_cache` by the file's hash; each condition's line says where the CPU went.

Trace time
----------
So that run time cannot grow a lot between versions, the gate also times the tracer, and it
does so by **paired timing**: `--time-ref REF_EXE` names a reference build (CI passes the
pull request's base commit), and after scoring, the reference and the candidate are timed
on the same icons, one process at a time, alternately (`paired_times`): for each icon of a
family-stratified sample (`--time-sample`, default 40, at least two per family;
`time_sample`) both exes trace it `--time-reps` times (default 3), the order flipping from
pass to pass and icon to icon (`ref_first`), each tracer on one thread
(`RAYON_NUM_THREADS=1`), and the fastest pass per exe is kept (load only ever adds time).
`--time-conditions` limits the timing to some of the scored conditions (CI times
quality-512ssop and fast-512ssop, 24 icons, best of 2: all eight at the defaults take about
27 min on a desktop, a quarter of it per Quality condition at 512 px).
The axis is the family-macro geometric mean of candidate / reference, with the paired,
family-stratified bootstrap interval of `gate_stats.compare` ("geo"), judged by
`gate_stats.decide` against `MARGINS["time"]` (25 %) or `FAST_TIME_MARGIN` (40 %) for the
fast-* conditions, where process start-up dominates: it fails when the one-sided 95 % upper
bound of the slowdown reaches the margin (floored at the minimum detectable effect, as on
every axis; with best-of-3 timings that floor sits far below the margin). Wall time and not
CPU time, measured with `perf_counter`, because CPU time of a child process is not measured
on Windows and a slowdown that waits (a lock, a sleep, I/O) burns no CPU. A time gain never
re-baselines (a faster runner is not a better tracer).

Why paired. Both builds see the same machine at the same moment, so machine speed and load
cancel in the ratio, slow drift included. The gate first compared the times of this run
with times recorded in the baseline, scaled by a calibration workload (resvg renders and
CIEDE2000 of three committed artist files, `CALIBRATION_ICONS`; `calibrate`). That did not
cancel load, which varies during a run and slows process start-up and the tracer
differently from resvg: on 2026-12-17 one build read +130 % slower in Fast and +19..40 % in
Quality across sessions, while paired, interleaved timing of the same two exes on 35 icons
read +1.4 % and -9 %.

Without `--time-ref` the time axis is still computed that way (the baseline's `trace_s`,
normalised by its `timing.calibration_s`; `compare_time`) and printed with the verdict
"reported": it never fails the gate. A baseline without trace times (the committed ones
hold none) or recorded with another thread mode reports nothing.

Human statistics
----------------
Every traced icon also gets the design battery (`inkvec_bench/design.py`): statistics of how
the file is drawn (segment kinds, lines and handles on the axes, smooth joins at the extrema,
corner angles, the design grid, repeated values, primitives, layers, ...), each as a
divergence from the artist's file. They are reported, not gated: a table of family-macro
means per condition on the console, every icon's values in `--report-json` (`human`) and in
`--artifact-dir` (`human-<platform>.json`); `bench/human_stats.py` reads them per family,
lists the oddities and compares two builds or flag sets.

Baselines
---------
Per platform, because the tracer's output differs between platforms (Linux and Windows
SVGs differ on 7 of the 12 contract cases that have both hashes): one file per platform tag
under `bench/gate/baselines/<tag>.json` (`linux-x86_64`, `windows-x86_64`, `macos-arm64`),
holding every condition's per-icon numbers and SVG hashes, the scorer version and the
provenance. CI runs on Linux and needs `linux-x86_64.json`; `--artifact-dir` writes this
run's numbers in exactly that format, so a Linux baseline is adopted by committing the file
the CI job uploads.

**Re-baselining is a decision.** `--write-baseline` records the current build. A baseline is
also tightened by itself, locally and never in CI, when a run passes every gated axis and
is *demonstrably* better on at least one (the one-sided upper bound below zero: the
"better" label), which is the Ladder's rule (Blum & Hardt 2015) of moving the recorded best
only on a real gain, never on a 0.01 % wobble. In CI a demonstrable gain is reported as a
stale baseline instead, with the artifact to commit.

Legacy mode. Until a platform file exists, the gate falls back to the 2026-09-19 scalar
baseline `bench/gate/baseline.json` for quality-128ss with the old rule (the set numbers of
dE00, turning and ratio may rise 1 %, 1 % and 5 %, compared as point estimates), scores the
other conditions for information, and writes the would-be platform baseline to
`--artifact-dir`.

A failing gate can only be bypassed if the user agrees and gives a strong justification via
`--bypass-gate "<justification>"`.

The screen set's rasters and truths are committed under bench/data so this runs from a bare
checkout; only generated output (the `_gate` work folder, the cache) is ignored.
"""
from __future__ import annotations

import argparse
import contextlib
import functools
import hashlib
import json
import math
import os
import platform
import re
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))

import gate_stats  # noqa: E402
import human_stats
import svgeval  # noqa: E402

BASELINE = ROOT / "bench" / "gate" / "baseline.json"      # legacy scalar baseline (09-19)
BASELINE_DIR = ROOT / "bench" / "gate" / "baselines"      # per-platform, per-icon baselines
LEGACY_LIMITS = {"de00": 0.01, "turning": 0.01, "ratio": 0.05}
LEGACY_CONDITION = "quality-128ss"
#: Layout of the per-platform baseline files; bumped on an incompatible change.
BASELINE_FORMAT = 2


@dataclass(frozen=True)
class Condition:
    """One way of running the tracer over the screen set."""

    name: str
    tier: str                      # raster tier under corpus_raster (or `<tier>op`)
    args: tuple[str, ...] = ()     # tracer flags


CONDITIONS = (
    Condition("quality-128ss", "128ss"),
    Condition("quality-512ss", "512ss"),
    Condition("quality-512ssop", "512ssop"),
    Condition("quality-web", "web"),
    Condition("fast-128ss", "128ss", ("--mode", "fast")),
    Condition("fast-512ss", "512ss", ("--mode", "fast")),
    Condition("fast-512ssop", "512ssop", ("--mode", "fast")),
    Condition("fast-web", "web", ("--mode", "fast")),
)
BY_NAME = {c.name: c for c in CONDITIONS}

#: How each axis is aggregated over the set (see gate_stats.compare).
AGGREGATE = {"de00": "macro", "turning": "micro", "ratio": "macro", "self_res": "micro",
             "geom": "macro", "geom_far": "macro", "turning_gap": "macro", "ratio_gap": "macro",
             "time": "geo"}
#: The relative rise each gated axis may show at its one-sided 95 % upper bound. Chosen on
#: the replay of the 0.2.4 decisions through this rule (REPORT of agent w2-gate,
#: 2026-10-02): at 2 % every recorded 0.2.4 change passes at every condition, while at 1 %
#: the boundary-solve rewrite, a gain at 128 px and at 1024 px opaque, read "inconclusive"
#: at 512 px (dE00 upper bound +1.37 %, 90 % interval width 5 %). Compared with the old
#: rule (point estimate within 1 %), 2 % at the upper bound is stricter for broad edits
#: (standard error ~1.5 %: the point must be below about -0.4 %) and about 0.5 point looser
#: for narrow ones (standard error ~0.3 %: the point must be below about 1.5 %).
#:
#: The project owner chose the stricter margins on 2026-10-03: dE00 1 % and ratio 3 % (turning
#: stays at 2 %), and asked that the gate never answer "inconclusive": gate_stats.decide
#: floors each margin at the comparison's minimum detectable effect (about 4 % for a broad
#: edit at 512 px), so the strict margin holds wherever the set can test it.
#:
#: Turning and parameters are gated as distances from the artist's file (`turning_gap`,
#: `ratio_gap`, see `with_gaps`), not as raw values, since 2026-10-10: lower is not better
#: where the artist's own file turns more or holds more numbers than the trace (lucide,
#: material-icons and simple-icons traces turn less than their artists do; noto-emoji on
#: `web` writes fewer numbers), and a trace moving toward the artist must not read as a
#: regression. The raw values stay reported. Same margins as the raw axes had.
#:
#: Trace time (`time`, the family-macro geometric mean of the per-icon wall times) is gated
#: since 2026-12-11, when the project owner asked that run time must not grow massively
#: between versions; since 2026-12-18 only by paired timing against `--time-ref` (module
#: docstring, "Trace time"). 25 % is deliberately generous. The owner may tune it.
MARGINS = {"de00": 0.01, "turning_gap": 0.02, "ratio_gap": 0.03, "geom": 0.02, "time": 0.25}
#: Fast traces take ~30 ms per icon, so process start-up dominates their time and whole runs
#: moved by ~25 % on one machine; the owner set 40 % for the fast-* conditions on 2026-12-11.
#: An explicit `--margin time=...` overrides both.
FAST_TIME_MARGIN = 0.40


def time_margin(cond_name: str, margins: dict, overridden: bool) -> float:
    """The time margin for one condition: `FAST_TIME_MARGIN` for fast-*, else `MARGINS`."""
    if not overridden and cond_name.startswith("fast-"):
        return FAST_TIME_MARGIN
    return margins[TIME_AXIS]
GATED_AXES = tuple(MARGINS)
#: The axis that is not a score of the SVG: compared from the current run's rows even when
#: the SVG is byte-identical to the baseline's, and stored apart from the score rows.
TIME_AXIS = "time"
#: The gated axes that score the SVG itself.
SCORE_AXES = tuple(ax for ax in GATED_AXES if ax != TIME_AXIS)
#: The Ladder's step (gate_stats.decide): a "better" verdict, the only one that moves a
#: baseline, needs its one-sided upper bound below -0.1 %. Comparing the Linux and Windows
#: builds of v0.2.4 read "better" on fast-512ss dE00 at -0.00 % (two icons, both a hair
#: lower) without it.
LADDER_STEP = 0.001
REPORTED_AXES = SCORE_AXES + ("turning", "ratio", "self_res", "geom_far")

#: Side of each committed raster tier, in px (every screen raster is square:
#: `tests/test_ci_gate.py` checks it). An opaque tier `<base>op` has its base tier's side.
TIER_PX = {"128ss": 128, "512ss": 512, "web": 400}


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
def artist_turning(key: str) -> float | None:
    """The artist's file's turning per canvas side (`inkvec_bench/turning.py` times
    `canvas_side`) for icon `family/stem`, or None when its file is missing or has no canvas
    size. Read as written: a scale in a `transform` is not applied (none of the screen set's
    files scales a group)."""
    from inkvec_bench.turning import turning
    corpus, stem = key.split("/", 1)
    path = ROOT / "bench" / "data" / "corpus_svg" / corpus / f"{stem}.svg"
    if not path.exists():
        return None
    svg = path.read_text(encoding="utf-8")
    side = canvas_side(svg)
    return turning(svg) * side if side else None


def with_gaps(rows: dict, cond: Condition) -> dict:
    """Add the two distances from the artist's file to each row, in place, and return rows:

    * `turning_gap` = |turning × raster side − the artist's turning per canvas side|, in
      radians of control-polygon turning per canvas side (scale-free; an icon without an
      artist reading measures from 0);
    * `ratio_gap` = |ln(parameters / the artist's)|, so twice and half the artist's count
      are equally far.
    """
    px = TIER_PX[svgeval.base_tier(cond.tier)]
    for k, r in rows.items():
        a = artist_turning(k)
        r["turning_gap"] = abs(r["turning"] * px - (a if a is not None else 0.0))
        r["ratio_gap"] = abs(math.log(max(r["ratio"], 1e-9)))
    return rows


# --------------------------------------------------------------------------- provenance
def command_output(*args: str) -> str | None:
    """Best-effort provenance: a missing local tool must not hide a score."""
    try:
        result = subprocess.run(args, cwd=ROOT, text=True, capture_output=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def provenance(exe: Path) -> dict[str, str]:
    """Identify the exact tracer and source snapshot behind a recorded baseline."""
    return {
        "executable_sha256": hashlib.sha256(exe.read_bytes()).hexdigest(),
        "platform": platform.platform(),
        "rustc": command_output("rustc", "--version") or "unavailable",
        "source_revision": command_output("git", "rev-parse", "HEAD") or "unavailable",
    }


def platform_tag() -> str:
    """`<os>-<arch>` naming the baseline file this machine's output is compared with:
    linux-x86_64, windows-x86_64, macos-arm64, ... (AMD64 and x86_64 are the same arch)."""
    osname = {"win32": "windows", "darwin": "macos"}.get(sys.platform, sys.platform)
    if osname.startswith("linux"):
        osname = "linux"
    arch = platform.machine().lower()
    arch = {"amd64": "x86_64", "x64": "x86_64", "aarch64": "arm64"}.get(arch, arch)
    return f"{osname}-{arch}"


def shown(path: Path) -> str:
    """A path for the console: relative to the repository when it is inside it."""
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def in_ci() -> bool:
    return os.environ.get("CI", "").lower() in ("1", "true") or "GITHUB_ACTIONS" in os.environ


# --------------------------------------------------------------------------- scoring
def score_condition(exe: Path, cond: Condition, items: list[dict], workers: int,
                    base_rows: dict | None = None, pool=None) -> tuple[dict, list[str]]:
    """Trace and score every icon under one condition.

    Returns ({"family/stem": {"corpus", *ROW_AXES, "sha256", "reused", "human", "cpu",
    "time"}}, failures), `time` being the tracer's wall seconds (measured for reused icons
    too). The score cache is off: the gate must measure this build, not remember one.
    An icon whose SVG is byte-identical to `base_rows`' is traced but not scored again: it
    takes the baseline's numbers, which `compare_condition` would substitute anyway.
    """
    svgeval.set_tier(cond.tier)
    work = ROOT / "bench" / "data" / "_gate" / cond.name
    known = {k: (r["sha256"][:SHA_CHARS], {ax: r[ax] for ax in ROW_AXES})
             for k, r in (base_rows or {}).items() if r.get("sha256")}
    t0 = time.time()
    ss = svgeval.score_set(exe, cond.name, items, work, extra_args=cond.args,
                           workers=workers, use_cache=False, known=known, human=True, pool=pool)
    rows = {f"{i.corpus}/{i.stem}": {"corpus": i.corpus, "de00": i.de00, "turning": i.turning,
                                     "ratio": i.ratio, "self_res": i.self_res,
                                     "geom": i.geom, "geom_far": i.geom_far,
                                     "sha256": i.sha256[:SHA_CHARS], "reused": i.reused,
                                     "human": i.human, "cpu": i.cpu, "time": i.seconds}
            for i in ss.images}
    print(f"  {cond.name}: {len(rows)} icons in {time.time() - t0:.0f} s"
          + (f", {len(ss.failures)} failed" if ss.failures else "") + "; " + cpu_line(rows),
          flush=True)
    return rows, ss.failures


def cpu_line(rows: dict) -> str:
    """Where one condition's CPU time went, per icon: the tracer, the gate's signals, the
    design battery; and how many icons were byte-identical to the baseline (not re-scored)."""
    n = max(1, len(rows))
    tot = {k: sum(r.get("cpu", {}).get(k, 0.0) for r in rows.values()) / n
           for k in ("trace", "score", "human")}
    reused = sum(bool(r.get("reused")) for r in rows.values())
    return (f"CPU {sum(tot.values()):.2f} s/icon (trace {tot['trace']:.2f}, scoring "
            f"{tot['score']:.2f}, design battery {tot['human']:.3f}); {reused} byte-identical "
            "to the baseline, not re-scored")


def summarise(rows: dict) -> dict:
    """The set-level numbers of one condition: each axis's aggregate, plus n."""
    fam = {k: r["corpus"] for k, r in rows.items()}
    out = {}
    for ax in REPORTED_AXES:
        vals = {k: r[ax] for k, r in rows.items()}
        c = gate_stats.compare(vals, vals, fam, AGGREGATE[ax])
        out[ax] = c.base
    times = {k: r[TIME_AXIS] for k, r in rows.items() if r.get(TIME_AXIS) is not None}
    if times:
        out[TIME_AXIS] = gate_stats.compare(times, times, fam, AGGREGATE[TIME_AXIS]).base
    out["n"] = len(rows)
    return out


# --------------------------------------------------------------------------- baselines
#: Hex digits of an SVG's SHA-256 kept per icon: 64 bits, so two different SVGs of one icon
#: collide with probability 2^-64, and the baseline stays a third smaller.
SHA_CHARS = 16
#: Significant digits kept per score in a baseline: a relative error of 5e-10, far below
#: anything the gate can resolve, and stable text across platforms' float printing.
DIGITS = 9


#: The scores of a per-icon row in the baseline file, in order; the row ends with the SVG's
#: hash.
ROW_AXES = ("de00", "turning", "ratio", "self_res", "geom", "geom_far")


def pack_rows(rows: dict) -> dict:
    """Per-icon rows as compact lists, [*ROW_AXES, sha256], for the file."""
    rnd = lambda x: float(f"{x:.{DIGITS}g}")  # noqa: E731
    return {k: [rnd(r[ax]) for ax in ROW_AXES] + [r["sha256"][:SHA_CHARS]]
            for k, r in sorted(rows.items())}


def unpack_rows(packed: dict) -> dict:
    return {k: {"corpus": k.split("/", 1)[0], **dict(zip(ROW_AXES, v[:-1])), "sha256": v[-1]}
            for k, v in packed.items()}


#: Significant digits kept per trace time (seconds): 0.1 ms on a 1 s trace, far below the
#: run-to-run noise.
TIME_DIGITS = 4


def pack_times(rows: dict) -> dict:
    """Per-icon tracer wall seconds, {key: seconds}, for the condition's `trace_s` block.
    Kept apart from the score rows: times differ on every run, so a re-baseline would
    otherwise rewrite every row of the file."""
    return {k: float(f"{r[TIME_AXIS]:.{TIME_DIGITS}g}") for k, r in sorted(rows.items())
            if r.get(TIME_AXIS) is not None}


def baseline_document(exe: Path, results: dict, timing: dict | None = None) -> dict:
    """A per-platform baseline: every scored condition's summary and per-icon rows, the
    per-icon trace times and, when given, the calibration they were measured under."""
    conditions = {}
    for name, rows in results.items():
        cond = {"tier": BY_NAME[name].tier, "args": list(BY_NAME[name].args),
                "summary": summarise(rows), "icons": pack_rows(rows)}
        times = pack_times(rows)
        if times and timing:
            cond["trace_s"] = times
        conditions[name] = cond
    doc = {
        "_note": ("Per-icon regression-gate baseline written by bench/ci_gate.py. Recording "
                  "a new one is a decision: say why in the commit that does it."),
        "format": BASELINE_FORMAT,
        "scorer_version": svgeval.SCORER_VERSION,
        "platform": platform_tag(),
        "_provenance": provenance(exe),
    }
    if timing:
        doc["timing"] = timing
    doc["conditions"] = conditions
    return doc


def dumps(doc: dict) -> str:
    """JSON with one line per icon row, so a re-baseline reads as a diff of icons that
    moved rather than a wall of numbers (and the Linux file stays ~150 KB)."""
    rows: dict[str, dict] = {}

    def placeholder(obj):
        if isinstance(obj, dict):
            out = {}
            for k, v in obj.items():
                if k in ("icons", "trace_s") and isinstance(v, dict):
                    tag = f"@@icons{len(rows)}@@"
                    rows[tag] = v
                    out[k] = tag
                else:
                    out[k] = placeholder(v)
            return out
        return obj

    text = json.dumps(placeholder(doc), indent=1)
    for tag, icons in rows.items():
        body = ",\n".join(f"     {json.dumps(k)}: {json.dumps(v)}" for k, v in icons.items())
        text = text.replace(f'"{tag}"', "{\n" + body + "\n    }" if icons else "{}")
    return text + "\n"


def write_json(path: Path, doc: dict) -> None:
    """Write `doc` as JSON with LF line ends on every platform (the repository is LF)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dumps(doc), encoding="utf-8", newline="\n")


# --------------------------------------------------------------------------- comparison
def compare_condition(base_rows: dict, cur_rows: dict, margins: dict) -> dict:
    """Every reported axis of one condition, compared icon by icon.

    Icons whose SVG is byte-identical to the baseline's take the baseline's values, so
    platform-level float noise in the scorer can never turn an unchanged icon into a delta.
    Returns {axis: (Comparison, Verdict)}; self_res is never gated (infinite margin)."""
    fam = {k: r["corpus"] for k, r in base_rows.items()}
    cur = {}
    for k, r in cur_rows.items():
        b = base_rows.get(k)
        same = (b is not None and b["sha256"]
                and b["sha256"][:SHA_CHARS] == r["sha256"][:SHA_CHARS])
        cur[k] = b if same else r
    out = {}
    for ax in REPORTED_AXES:
        c = gate_stats.compare({k: r[ax] for k, r in base_rows.items()},
                               {k: r[ax] for k, r in cur.items()}, fam, AGGREGATE[ax])
        out[ax] = (c, gate_stats.decide(c, margins.get(ax, float("inf")), LADDER_STEP))
    return out


#: The calibration workload's inputs: three committed artist files, rendered and compared,
#: never traced (a slower tracer must not slow its own yardstick). Detailed files, so one pass
#: takes about a second; fixed by name so the workload never changes with the screen set.
CALIBRATION_ICONS = ("noto-emoji/emoji_u1f36a", "twemoji/1f1f8", "openmoji/1F361")
#: Passes per worker; the median is kept.
CALIBRATION_REPS = 3


def calibration_pass() -> float:
    """Wall seconds of one pass of the fixed workload in this process: each calibration file
    rendered twice at 1024 px by resvg (the second with a margin, so the images differ) and
    compared by CIEDE2000 (numpy)."""
    from inkvec_bench import render
    from inkvec_bench.metrics import color
    svgs = [(ROOT / "bench" / "data" / "corpus_svg" / f"{k}.svg").read_text(encoding="utf-8")
            for k in CALIBRATION_ICONS]
    t0 = time.perf_counter()
    for svg in svgs:
        a = render.composite(render.render(svg, 1024, 1024))
        b = render.composite(render.render(svg, 1024, 1024, margin=0.01))
        color.delta_e00(a, b)
    return time.perf_counter() - t0


def calibration_job(_: int = 0) -> float:
    """Median of CALIBRATION_REPS passes (top-level, so a pool worker can run it)."""
    return statistics.median(calibration_pass() for _ in range(CALIBRATION_REPS))


def calibrate(workers: int, pool=None) -> dict:
    """How fast this machine is, under the load the gate puts on it: every pool worker runs
    the calibration at once (so the cores are as busy as while tracing), and the median over
    workers is kept. Without a pool it runs once, in this process. Returns the `timing`
    block of a baseline."""
    per = list(pool.map(calibration_job, range(workers))) if pool is not None else [calibration_job()]
    return {"clock": "wall", "calibration_s": round(statistics.median(per), 4),
            "calibration_per_worker_s": [round(x, 4) for x in per], "workers": workers,
            "tracer_threads": "1" if pool is not None else "all"}


def compare_time(cond_base: dict, base_timing: dict | None, cur_rows: dict, cur_timing: dict,
                 margin: float) -> tuple[tuple | None, str]:
    """The time axis of one condition: (Comparison, Verdict), or None when it cannot be
    gated, and a note for the report. Current wall times are scaled by baseline calibration
    / current calibration (machine speed), then compared icon by icon as a family-macro
    geometric mean. Every icon counts, byte-identical ones included: they were traced."""
    base_t = cond_base.get("trace_s")
    if not base_t or not base_timing or not base_timing.get("calibration_s"):
        return None, "time not gated: the baseline holds no trace times (re-record it to gate time)"
    if base_timing.get("tracer_threads") != cur_timing.get("tracer_threads"):
        return None, (f"time not gated: the baseline ran the tracer on "
                      f"{base_timing.get('tracer_threads')} thread(s), this run on "
                      f"{cur_timing.get('tracer_threads')} (match --workers 1 or > 1)")
    scale = base_timing["calibration_s"] / cur_timing["calibration_s"]
    cur = {k: r[TIME_AXIS] * scale for k, r in cur_rows.items() if r.get(TIME_AXIS) is not None}
    fam = {k: k.split("/", 1)[0] for k in base_t}
    if not set(cur) & set(base_t):
        return None, "time not gated: no icon was timed in both runs"
    c = gate_stats.compare(base_t, cur, fam, AGGREGATE[TIME_AXIS])
    note = (f"time normalised by calibration {base_timing['calibration_s']:.3f} s (baseline) / "
            f"{cur_timing['calibration_s']:.3f} s (now) = x{scale:.3f}")
    if base_timing.get("workers") != cur_timing.get("workers"):
        note += (f"; workers differ ({base_timing.get('workers')} in the baseline, "
                 f"{cur_timing.get('workers')} now)")
    return (c, gate_stats.decide(c, margin, LADDER_STEP)), note


def reported_only(tv: tuple | None, note: str) -> tuple[tuple | None, str]:
    """A cross-session time comparison demoted to information: same Comparison, verdict
    "reported" (never fails), and a note saying how to gate time for real."""
    hint = "reported, not gated: times from another session drift with machine load; pass --time-ref REF_EXE for a paired, gated timing"
    if tv is None:
        return None, f"{note}; {hint}"
    return (tv[0], gate_stats.Verdict("reported", True, float("inf"))), f"{note}; {hint}"


def is_gated(ax: str, v: gate_stats.Verdict) -> bool:
    """Whether a verdict can fail the gate: a gated axis, unless it was only reported."""
    return ax in GATED_AXES and v.label != "reported"


# --------------------------------------------------------------------------- paired time
#: Icons timed per condition with --time-ref (family-stratified), passes per exe and icon
#: (the fastest is kept), and the least number of icons per family in the sample.
TIME_SAMPLE = 40
TIME_REPS = 3
TIME_MIN_PER_FAMILY = 2
#: How many sampled icons may fail to trace (either exe) before the timing is refused.
TIME_MAX_DROPPED = 2


def time_sample(items: list[dict], n: int, seed: int = 0) -> list[dict]:
    """A reproducible, family-stratified sample of about `n` icons for paired timing: each
    family in proportion to its size, but at least `TIME_MIN_PER_FAMILY` icons where it has
    them (a one-icon family would take a full vote in the family-macro mean and add no
    spread to the bootstrap). `n` at or above the set's size returns every icon."""
    import random

    by_fam: dict[str, list[dict]] = {}
    for it in items:
        by_fam.setdefault(it["corpus"], []).append(it)
    if n >= len(items):
        return sorted(items, key=lambda i: (i["corpus"], i["stem"]))
    rng = random.Random(seed)
    out = []
    for fam in sorted(by_fam):
        pool = sorted(by_fam[fam], key=lambda i: i["stem"])
        k = max(min(TIME_MIN_PER_FAMILY, len(pool)), round(len(pool) * n / len(items)))
        out.extend(rng.sample(pool, min(k, len(pool))))
    return sorted(out, key=lambda i: (i["corpus"], i["stem"]))


def ref_first(icon_index: int, rep: int) -> bool:
    """Whether the reference runs first in this pass: alternated by pass and by icon, so
    neither exe systematically runs second (warm file cache, a ramping clock)."""
    return (icon_index + rep) % 2 == 0


def run_timed(exe: Path, src: Path, out: Path, args: tuple[str, ...], env: dict) -> float | None:
    """Wall seconds of one tracer process (`perf_counter`: `time.time` ticks too coarsely on
    Windows for a 30 ms Fast trace), or None when it failed: a process that exits early
    would read as fast."""
    t0 = time.perf_counter()
    try:
        r = subprocess.run([str(exe), str(src), "-o", str(out), "--quiet", *args], env=env,
                           capture_output=True, timeout=svgeval.TRACE_TIMEOUT)
    except subprocess.TimeoutExpired:
        return None
    dt = time.perf_counter() - t0
    return dt if r.returncode == 0 else None


def paired_times(ref: Path, exe: Path, cond: Condition, items: list[dict], reps: int,
                 work: Path) -> tuple[dict, list[str]]:
    """Time the reference and the candidate on the same icons, alternately, in this process
    and one at a time (so both see the same machine at the same moment), each tracer on one
    thread. Per icon and exe the fastest of `reps` passes is kept: load only ever adds time.
    Returns ({key: (ref_s, cand_s)}, failures)."""
    svgeval.set_tier(cond.tier)
    env = dict(os.environ, RAYON_NUM_THREADS="1")
    work.mkdir(parents=True, exist_ok=True)
    out_r, out_c = work / "ref.svg", work / "cand.svg"
    srcs = [(f"{it['corpus']}/{it['stem']}", svgeval.item_paths(it)[0]) for it in items]
    if srcs:  # one discarded run each: load the exes and the first raster from disk
        run_timed(ref, srcs[0][1], out_r, cond.args, env)
        run_timed(exe, srcs[0][1], out_c, cond.args, env)
    times, fails = {}, []
    for i, (key, src) in enumerate(srcs):
        best = {"ref": math.inf, "cand": math.inf}
        ok = True
        for rep in range(reps):
            order = (("ref", ref, out_r), ("cand", exe, out_c))
            for who, path, out in (order if ref_first(i, rep) else order[::-1]):
                dt = run_timed(path, src, out, cond.args, env)
                if dt is None:
                    ok = False
                    fails.append(f"{key}: the {'reference' if who == 'ref' else 'candidate'} failed")
                    break
                best[who] = min(best[who], dt)
            if not ok:
                break
        if ok:
            times[key] = (best["ref"], best["cand"])
    return times, fails


def judge_paired_time(times: dict, margin: float) -> tuple[gate_stats.Comparison, gate_stats.Verdict]:
    """The time axis from paired timings {key: (ref_s, cand_s)}: the family-macro geometric
    mean of candidate / reference with a paired, family-stratified bootstrap
    (`gate_stats.compare`, "geo"), judged by `gate_stats.decide` at `margin`: fails when the
    one-sided 95 % upper bound of the slowdown reaches the margin (floored at the minimum
    detectable effect, as on every axis)."""
    fam = {k: k.split("/", 1)[0] for k in times}
    c = gate_stats.compare({k: t[0] for k, t in times.items()},
                           {k: t[1] for k, t in times.items()}, fam, AGGREGATE[TIME_AXIS])
    return c, gate_stats.decide(c, margin, LADDER_STEP)


def legacy_check(base: dict, now: dict) -> tuple[list[str], list[str], dict]:
    """The 2026-09-19 rule, kept verbatim for the fallback: each axis's set number may rise
    by LEGACY_LIMITS of the baseline; anything 0.01 % better tightens the baseline."""
    failures, gains = [], []
    tightened = dict(base)
    for k, lim in LEGACY_LIMITS.items():
        b, v = base[k], now[k]
        allowed = b * (1 + lim)
        if v > allowed:
            failures.append(f"{k:10s} {b:.5f} -> {v:.5f}  (limit {allowed:.5f}) WORSE (+{(v/b - 1)*100:.2f}%)")
            print(f"  {k:10s} {b:.5f} -> {v:.5f}  (limit {allowed:.5f}) WORSE")
        elif v < b * 0.9999:  # measurably better
            gains.append(f"{k:10s} {b:.5f} -> {v:.5f}  (-{(1 - v/b)*100:.2f}%)")
            tightened[k] = v
            print(f"  {k:10s} {b:.5f} -> {v:.5f}  (limit {allowed:.5f}) ok [BETTER]")
        else:
            print(f"  {k:10s} {b:.5f} -> {v:.5f}  (limit {allowed:.5f}) ok")
    return failures, gains, tightened


# --------------------------------------------------------------------------- report
def fmt_row(cond: str, ax: str, c: gate_stats.Comparison, v: gate_stats.Verdict) -> str:
    """One line of the console report: levels, change, interval, bound against margin,
    MDE, how many icons moved, verdict (upper case when it fails the gate)."""
    gated = is_gated(ax, v)
    margin = f"{v.margin * 100:.0f}%" if gated else "-"
    if gated and v.effective == v.effective and v.effective > v.margin:
        margin = f"{v.effective * 100:.1f}%*"  # floored at the MDE: the set cannot resolve the margin
    return (f"  {cond:16s} {ax:11s} {c.base:9.5f} -> {c.cur:9.5f}  {c.rel * 100:+7.2f}%  "
            f"95% CI [{c.p025 * 100:+6.2f}, {c.p975 * 100:+6.2f}]  upper {c.p95 * 100:+6.2f}% "
            f"vs {margin:>3s}  MDE {c.mde * 100:5.2f}%  "
            f"changed {c.changed:3d} (better {c.better}, worse {c.worse})  "
            f"{v.label.upper() if gated and not v.passed else v.label if gated else 'reported'}")


def markdown_summary(verdicts: dict, legacy: bool, notes: tuple[str, ...] = ()) -> str:
    lines = ["## Regression gate", "",
             "Legacy mode: quality-128ss judged by the 2026-09-19 scalar baseline; the other "
             "conditions are informational." if legacy else
             "Paired, family-stratified bootstrap against the per-icon baseline; non-inferiority "
             "at the one-sided 95 % upper bound.", "",
             "| condition | axis | baseline | now | change | 95 % CI | upper bound | margin | MDE | changed | verdict |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for cond, axes in verdicts.items():
        for ax, (c, v) in axes.items():
            m = f"{v.margin * 100:.0f} %" if ax in GATED_AXES and v.margin != float("inf") else "-"
            if m != "-" and v.effective == v.effective and v.effective > v.margin:
                m = f"{v.effective * 100:.1f} % (floored at the MDE)"
            lines.append(f"| {cond} | {ax} | {c.base:.5f} | {c.cur:.5f} | {c.rel * 100:+.2f} % | "
                         f"[{c.p025 * 100:+.2f}, {c.p975 * 100:+.2f}] % | {c.p95 * 100:+.2f} % | {m} | "
                         f"{c.mde * 100:.2f} % | {c.changed} | {v.label} |")
    if notes:
        lines += ["", "Trace time (`time`, seconds, geometric mean):", ""] + [f"- {n}" for n in notes]
    return "\n".join(lines) + "\n"


def levels_markdown(doc: dict, failures: list[str]) -> str:
    """Legacy mode's job summary: each condition's set numbers, no comparison."""
    lines = ["## Regression gate (legacy mode)", "",
             f"No per-icon baseline for this platform: {LEGACY_CONDITION} was judged by the "
             "2026-09-19 scalar baseline, the rest are levels only. Commit the uploaded "
             "`gate-baseline` artifact as `bench/gate/baselines/<platform>.json` to switch to "
             "the paired non-inferiority rule.", "",
             "| condition | " + " | ".join(REPORTED_AXES) + " | n |",
             "|---|" + "---|" * (len(REPORTED_AXES) + 1)]
    for name, c in doc["conditions"].items():
        s = c["summary"]
        lines.append(f"| {name} | " + " | ".join(f"{s[ax]:.5f}" for ax in REPORTED_AXES) + f" | {s['n']} |")
    if failures:
        lines += ["", "Failures:", ""] + [f"- {f}" for f in failures]
    return "\n".join(lines) + "\n"


def verdict_json(verdicts: dict) -> dict:
    return {cond: {ax: {**c.__dict__, "mde": c.mde, "verdict": v.label, "passed": v.passed,
                        "margin": v.margin if v.margin != float("inf") else None,
                        "effective_margin": v.effective if v.effective == v.effective and v.effective != float("inf") else None}
                   for ax, (c, v) in axes.items()} for cond, axes in verdicts.items()}


# --------------------------------------------------------------------------- main
def parse_margins(specs: list[str]) -> dict:
    margins = dict(MARGINS)
    for s in specs:
        ax, _, val = s.partition("=")
        if ax not in MARGINS or not val:
            raise SystemExit(f"--margin takes AXIS=FRACTION with AXIS one of {', '.join(MARGINS)}")
        margins[ax] = float(val)
    return margins


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exe", required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    ap.add_argument("--conditions", default="",
                    help=f"comma-separated subset of: {', '.join(BY_NAME)} (default: all)")
    ap.add_argument("--baseline-file", type=Path, default=None,
                    help="per-icon baseline to compare with / write (default: "
                         "bench/gate/baselines/<platform>.json)")
    ap.add_argument("--write-baseline", "--update", action="store_true",
                    help="record this build as the baseline (a decision; say why in the commit)")
    ap.add_argument("--no-tighten", action="store_true",
                    help="never rewrite a baseline on a gain (CI never does)")
    ap.add_argument("--margin", action="append", default=[], metavar="AXIS=FRACTION",
                    help="override a gated axis's margin, e.g. de00=0.01 (for analysis)")
    ap.add_argument("--report-json", type=Path, default=None, help="write the full comparison here")
    ap.add_argument("--artifact-dir", type=Path, default=None,
                    help="write this run as a ready-to-commit baseline <dir>/<platform>.json")
    ap.add_argument("--sample", type=float, default=None, metavar="FRACTION",
                    help="score a family-stratified sample of the set (a quick local read, "
                         "never a verdict to merge on; cannot write a baseline)")
    ap.add_argument("--bypass-gate", type=str, default=None, metavar="JUSTIFICATION",
                    help="Bypass a failing gate if the user agreed and gives a strong justification")
    ap.add_argument("--rescore", action="store_true",
                    help="score every icon, also those byte-identical to the baseline's (their "
                         "verdict is the same either way; this checks the scorer itself)")
    ap.add_argument("--time-ref", type=Path, default=None, metavar="REF_EXE",
                    help="gate trace time by paired timing against this reference build (e.g. "
                         "main): both exes alternated on the same icons in this run. Without "
                         "it, time is reported against the baseline's times but not gated")
    ap.add_argument("--time-sample", type=int, default=TIME_SAMPLE, metavar="N",
                    help=f"icons timed per condition with --time-ref, family-stratified "
                         f"(default {TIME_SAMPLE})")
    ap.add_argument("--time-reps", type=int, default=TIME_REPS, metavar="N",
                    help=f"passes per exe and icon with --time-ref, fastest kept (default {TIME_REPS})")
    ap.add_argument("--time-conditions", default="",
                    help="with --time-ref, time only these of the scored conditions "
                         "(comma-separated; default: all); the others report time only")
    a = ap.parse_args()
    if a.sample is not None and a.write_baseline:
        ap.error("--sample cannot write a baseline: a baseline holds the whole set")
    if a.time_ref is not None and not a.time_ref.exists():
        ap.error(f"--time-ref: no such file {a.time_ref}")
    if a.time_sample < 1 or a.time_reps < 1:
        ap.error("--time-sample and --time-reps must be at least 1")

    if a.bypass_gate is not None and len(a.bypass_gate.strip()) < 10:
        print("ERROR: --bypass-gate requires a substantial justification (at least 10 characters) "
              "explaining user approval.", file=sys.stderr)
        return 1
    margins = parse_margins(a.margin)
    time_overridden = any(m.split("=", 1)[0].strip() == TIME_AXIS for m in a.margin)
    names = [s.strip() for s in a.conditions.split(",") if s.strip()] or list(BY_NAME)
    unknown = [n for n in names if n not in BY_NAME]
    if unknown:
        print(f"ERROR: unknown condition(s) {', '.join(unknown)}; known: {', '.join(BY_NAME)}",
              file=sys.stderr)
        return 2
    time_names = [s.strip() for s in a.time_conditions.split(",") if s.strip()] or names
    if set(time_names) - set(names):
        print(f"ERROR: --time-conditions {', '.join(sorted(set(time_names) - set(names)))} "
              "not among the scored conditions", file=sys.stderr)
        return 2

    # DISTS is not an axis of the gate (it is blind to boundary placement by design, which
    # is most of what this engine changes; r2-eval P4), so do not load torch and a VGG for it.
    os.environ.setdefault("INKVEC_SKIP_DISTS", "1")
    exe = Path(a.exe).resolve()
    tag = platform_tag()
    bfile = a.baseline_file or BASELINE_DIR / f"{tag}.json"
    base_doc = None
    if bfile.exists() and not a.write_baseline:
        base_doc = json.loads(bfile.read_text(encoding="utf-8"))
        if base_doc.get("format") != BASELINE_FORMAT or base_doc.get("scorer_version") != svgeval.SCORER_VERSION:
            print(f"FAIL: {bfile.name} was written by baseline format {base_doc.get('format')} / "
                  f"scorer version {base_doc.get('scorer_version')}; this gate is format "
                  f"{BASELINE_FORMAT} / scorer {svgeval.SCORER_VERSION}. Its numbers are not "
                  "comparable: re-record it with --write-baseline (a decision).")
            return 1
    legacy = base_doc is None and not a.write_baseline

    items = svgeval.load_sets()["screen"]
    if a.sample is not None:
        items = svgeval.sample(items, a.sample)
    print(f"gate: {len(items)} icons x {len(names)} conditions, platform {tag}, "
          + ("writing a baseline" if a.write_baseline else
             f"baseline {shown(bfile)}"
             if base_doc else f"legacy mode ({shown(BASELINE)})"), flush=True)
    results, failures = {}, []
    with contextlib.ExitStack() as stack:
        pool = stack.enter_context(svgeval.scoring_pool(a.workers)) if a.workers > 1 else None
        timing = calibrate(a.workers, pool)
        print(f"  calibration: {timing['calibration_s']:.3f} s per pass (median of "
              f"{len(timing['calibration_per_worker_s'])} worker(s), tracer on "
              f"{timing['tracer_threads']} thread(s))", flush=True)
        for name in names:
            cond_base = (base_doc or {}).get("conditions", {}).get(name)
            base_rows = unpack_rows(cond_base["icons"]) if cond_base and not a.rescore else None
            rows, fails = score_condition(exe, BY_NAME[name], items, a.workers, base_rows, pool)
            results[name] = with_gaps(rows, BY_NAME[name])
            if len(rows) < len(items) - 2:
                failures.append(f"{name}: only {len(rows)} of {len(items)} icons scored "
                                f"({'; '.join(fails[:3])})")

    # Paired timing, after the pool has closed so nothing else runs beside it.
    paired: dict[str, tuple[tuple | None, str]] = {}
    if a.time_ref is not None and not a.write_baseline:
        ref = a.time_ref.resolve()
        sample = time_sample(items, a.time_sample)
        print(f"paired timing against {shown(ref)}: {len(sample)} icons per condition, "
              f"best of {a.time_reps}, alternated, tracer on 1 thread", flush=True)
        for name in time_names:
            t0 = time.time()
            times, pf = paired_times(ref, exe, BY_NAME[name], sample, a.time_reps,
                                     ROOT / "bench" / "data" / "_gate" / "_time" / name)
            margin = time_margin(name, margins, time_overridden)
            if len(pf) > TIME_MAX_DROPPED:
                failures.append(f"{name}: paired timing, {len(pf)} icons failed "
                                f"({'; '.join(pf[:3])})")
            tv = judge_paired_time(times, margin) if times else None
            sr, sc = (sum(t[0] for t in times.values()), sum(t[1] for t in times.values()))
            note = (f"paired against the reference on {len(times)} icons, best of "
                    f"{a.time_reps}: reference {sr:.2f} s, candidate {sc:.2f} s in total"
                    + (f", {len(pf)} dropped" if pf else "") if times else
                    "paired timing: no icon traced by both builds")
            paired[name] = (tv, note)
            print(f"  {name}: {time.time() - t0:.0f} s"
                  + (f", ratio x{1 + tv[0].rel:.3f} (95% CI x{1 + tv[0].p025:.3f}..x{1 + tv[0].p975:.3f})"
                     if tv else ""), flush=True)

    doc = baseline_document(exe, results, timing)
    human = human_stats.document(results)
    if a.artifact_dir:
        write_json(a.artifact_dir / f"{tag}.json", doc)
        print(f"wrote this run as {a.artifact_dir / (tag + '.json')}")
        (a.artifact_dir / f"human-{tag}.json").write_text(json.dumps(human), encoding="utf-8",
                                                           newline="\n")
    human_stats.print_summary(human)
    if failures:
        print("\nregression gate FAILED: icons failed to trace or score\n")
        for f in failures:
            print(f"  {f}")
        return 1
    if a.write_baseline:
        write_json(bfile, doc)
        print(f"wrote {bfile}")
        return 0

    verdicts: dict = {}
    time_notes: list[str] = []
    gate_fail: list[str] = []
    legacy_tightened = None
    if legacy:
        print(f"\nno per-icon baseline at {shown(bfile)}: "
              f"legacy rule on {LEGACY_CONDITION}, the rest informational")
        for name, rows in results.items():
            s = doc["conditions"][name]["summary"]
            print(f"  {name:16s} " + "  ".join(f"{ax} {s[ax]:.5f}" for ax in REPORTED_AXES))
        if LEGACY_CONDITION in results and a.sample is not None:
            print(f"\n(--sample: the legacy rule compares whole-set numbers, so it is not applied)")
        elif LEGACY_CONDITION in results:
            if not BASELINE.exists():
                print("no baseline; run with --write-baseline")
                return 1
            base = json.loads(BASELINE.read_text(encoding="utf-8"))
            now = doc["conditions"][LEGACY_CONDITION]["summary"]
            print(f"\n{LEGACY_CONDITION} against {shown(BASELINE)}:")
            fails, gains, tightened = legacy_check(base, now)
            gate_fail += fails
            if gains and not fails:
                tightened.update(n=now["n"], self_res=now["self_res"], _provenance=provenance(exe))
                tightened.pop("_bypass_justification", None)
                legacy_tightened = (tightened, gains)
        for name, (tv, note) in paired.items():
            time_notes.append(f"{name}: {note}")
            if tv is not None:
                verdicts.setdefault(name, {})[TIME_AXIS] = tv
                print(fmt_row(name, TIME_AXIS, *tv))
                if not tv[1].passed:
                    gate_fail.append(f"{name} {TIME_AXIS}: {tv[1].label} "
                                     f"(paired change {tv[0].rel * 100:+.2f}%, upper bound "
                                     f"{tv[0].p95 * 100:+.2f}%)")
    else:
        print()
        for name, rows in results.items():
            cond_base = base_doc["conditions"].get(name)
            if cond_base is None:
                print(f"  {name}: not in the baseline, informational only")
                if name in paired and paired[name][0] is not None:
                    verdicts[name] = {TIME_AXIS: paired[name][0]}
                    time_notes.append(f"{name}: {paired[name][1]}")
                    print(fmt_row(name, TIME_AXIS, *paired[name][0]))
                    if not paired[name][0][1].passed:
                        gate_fail.append(f"{name} {TIME_AXIS}: {paired[name][0][1].label} "
                                         f"(paired change {paired[name][0][0].rel * 100:+.2f}%)")
                continue
            base_rows = with_gaps(unpack_rows(cond_base["icons"]), BY_NAME[name])
            missing = sorted(set(base_rows) - set(rows))
            if len(missing) > 2 and a.sample is None:
                gate_fail.append(f"{name}: {len(missing)} baseline icons were not scored")
            verdicts[name] = compare_condition(base_rows, rows, margins)
            if name in paired:
                tv, note = paired[name]
            else:
                tv, note = reported_only(*compare_time(
                    cond_base, base_doc.get("timing"), rows, timing,
                    time_margin(name, margins, time_overridden)))
            time_notes.append(f"{name}: {note}")
            if tv is not None:
                verdicts[name][TIME_AXIS] = tv
            print(f"  {name:16s} {TIME_AXIS:11s} {note}")
            for ax, (c, v) in verdicts[name].items():
                print(fmt_row(name, ax, c, v))
                if is_gated(ax, v) and not v.passed:
                    gate_fail.append(f"{name} {ax}: {v.label} (change {c.rel * 100:+.2f}%, "
                                     f"upper bound {c.p95 * 100:+.2f}% vs effective margin "
                                     f"{max(v.margin, c.mde) * 100:.2f}% (requested {v.margin * 100:.0f}%), "
                                     f"MDE {c.mde * 100:.2f}%)")

    if a.report_json:
        write_json(a.report_json, {"platform": tag, "legacy": legacy, "failures": gate_fail,
                                   "timing": {"now": timing,
                                              "baseline": (base_doc or {}).get("timing"),
                                              "notes": time_notes},
                                   "summaries": {n: d["summary"] for n, d in doc["conditions"].items()},
                                   "verdicts": verdict_json(verdicts),
                                   "per_icon": {n: {k: {ax: r.get(ax) for ax in REPORTED_AXES + (TIME_AXIS,)}
                                                 for k, r in sorted(rows.items())}
                                             for n, rows in results.items()},
                                   "human": human})
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as fh:
            fh.write(markdown_summary(verdicts, legacy, tuple(time_notes)) if verdicts
                     else levels_markdown(doc, gate_fail))

    if gate_fail:
        if a.bypass_gate:
            print("\n======================================================================")
            print("  *** QUALITY GATE BYPASSED BY USER AGREEMENT ***")
            print(f"  Justification: {a.bypass_gate.strip()}")
            print("======================================================================")
            for f in gate_fail:
                print(f"  bypassed failure: {f}")
            return 0
        print("\nregression gate FAILED:\n")
        for f in gate_fail:
            print(f"  {f}")
        print("\nA change must show it is not worse: its upper bound must stay below the margin or, "
              f"where {len(items)} icons cannot\nresolve the margin, below the minimum detectable "
              "effect. This can only be\nbypassed if the user explicitly agrees and provides strong justification:")
        print('  python bench/ci_gate.py --exe ... --bypass-gate "<strong justification approved by user>"')
        return 1

    if legacy:
        if legacy_tightened and not a.no_tighten and not in_ci() and a.sample is None:
            tightened, gains = legacy_tightened
            # Written exactly as the 09-19 gate wrote it, so the legacy file's diff stays small.
            BASELINE.write_text(json.dumps(tightened, indent=2), encoding="utf-8")
            print("\nlegacy ratchet passed, baseline auto-tightened to match:")
            for g in gains:
                print(f"  better  {g}")
        else:
            print("\nregression gate PASSED (legacy rule)")
        return 0

    # A faster time is never a reason to re-baseline: a faster runner is not a better tracer.
    better = [f"{n} {ax}" for n, axes in verdicts.items() for ax, (_, v) in axes.items()
              if ax in SCORE_AXES and v.label == "better"]
    if better:
        msg = ("demonstrable gain on " + ", ".join(better) + ": the baseline is stale. "
               "Commit this run's numbers (the --artifact-dir file) so the gain cannot be given back.")
        if (in_ci() or a.no_tighten or a.baseline_file is not None or a.sample is not None
                or set(results) != set(base_doc["conditions"])):
            print(f"\n::warning title=regression gate::{msg}" if in_ci() else f"\nnote: {msg}")
        else:
            write_json(bfile, doc)
            print(f"\n{msg}\nbaseline tightened: wrote {bfile} (commit it with the change)")
    print("\nregression gate PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
