"""The regression gate: score the 246-icon screen set under ten conditions, and fail when a
change cannot show it is not worse than the recorded baseline.

    python bench/ci_gate.py --exe target/release/inkvec [--workers N]
    python bench/ci_gate.py --exe ... --conditions quality-512ss,fast-512ss   # a subset
    python bench/ci_gate.py --exe ... --against main/inkvec --sample 0.25     # while working
    python bench/ci_gate.py --exe ... --time-ref main/inkvec  # gate trace time against main
    python bench/ci_gate.py --exe ... --write-baseline        # record this build (a decision)
    python bench/ci_gate.py --exe ... --write-baseline --conditions quality-noise  # only its rows
    python bench/ci_gate.py --exe ... --bypass-gate "Strong justification approved by user"
    python bench/ci_gate.py --exe ... --report-json out/gate.json --artifact-dir out/gate

Conditions
----------
Each condition is a tracer mode and an intake tier of the same 246 icons (`CONDITIONS`):

    quality-128ss   quality-512ss   quality-512ssop   quality-web   quality-noise
    fast-128ss      fast-512ss      fast-512ssop      fast-web      fast-noise

`128ss` / `512ss` are the committed 8x-supersampled rasters at 128 and 512 px; `512ssop` is
the 512 px raster flattened onto white, an opaque logo on a white page (`svgeval.item_paths`
derives it). `web` is a logo as it usually reaches a tracer: the 512 px raster on white,
resized to 400 px (bicubic) and saved as a JPEG at quality 80 with 4:2:0 chroma, so blur,
ringing, block artefacts and half-resolution colour (`build_web_tier.py`; the JPEG files are
committed). `noise` is the opaque logo with noise of 8 grey levels on every pixel (`512ssn8`,
`svgeval.add_noise`), as in a scan, a photograph or a frame of a video saved as a PNG: it is made on
first use, and the same on every machine. Every condition is judged at 1024 px against the
artist's file.

Why ten and not one. The gate used to score Quality at 128 px only, 98 % transparent; users
send 512-2048 px, mostly opaque. On the 0.2.4 boundary-solve rewrite the 128 px gate read
-8.5 % dE00 where 512 px read -0.9 % (indistinguishable from zero), per-icon deltas at 128
and 512 px were uncorrelated (Spearman +0.14), and material-icons went from -47 % at 128 px
to +14 % at 512 px: a regression the old gate could not see (r2-eval, 2026-10-02). 128 px
stays as the continuity row; Fast mode had no fidelity gate at all. The rasters above are
exact renders, noiseless but for 8-bit rounding; the files users send have been resampled
and compressed on the way, and a tracer tuned on exact renders alone can fit that noise
(a ringing edge read as a thin band of its own colour, a JPEG block read as a corner). The
`web` rows gate that case. The `noise` rows gate the other half of it. Until 2026-12-30 only a
file's type said whether its pixels could be trusted, so every speck of a noisy PNG was drawn: a
logo of one colour came back as 7,210 shapes or not at all, and no condition had such a picture.

What blocks a change
--------------------
1. **The set's numbers** (`gate_axes.AXES`: what each measures, its margin, and what is only
   shown). For each axis `gate_stats.py` computes the relative change against the per-icon
   baseline of the same condition with a paired, family-stratified bootstrap interval (Koehn
   2004) and takes a non-inferiority verdict (Lakens 2017) against the effective margin
   max(margin, minimum detectable effect): the change passes when the one-sided 95 % upper
   bound is below it (or nothing changed at all) and fails otherwise. There is no
   "inconclusive" verdict: where the 246 icons cannot resolve the requested margin (a broad
   edit at 512 px), a change passes as "within-noise" unless its upper bound reaches the
   smallest rise the set would detect (Card et al. 2020), and the report marks those passes.
   A rise too small to matter (`Axis.slack`) never blocks.
2. **One spoilt picture** (`spoilt`). A mean over 246 icons does not feel one of them come
   apart, so an icon whose colour error rises past `SPOILT_FROM` and to `SPOILT_TIMES` its
   baseline fails the gate by itself.
3. **One cluttered file** (`cluttered`): more than twice the gradients the artist used and two
   more, or as many shapes too many, where the baseline had far fewer. The set's numbers
   hold such a file down to one 246th too. Shapes, not elements: twenty holes are twenty
   shapes whether one path cuts them out or twenty rectangles are drawn on top.
4. **One shredded picture** (`shredded`): `SHRED_TIMES` as much outline that the artist did not
   draw as the baseline has, and `SHRED_FROM` more. Shading copied from the pixels with patches of flat colour does this, and
   nobody would draw it so, however close the colours are.
5. **An icon that no longer traces**, or whose trace cannot be read.
6. **Time**, of the set and of each family (below), when a reference build is given.

What an average hides is reported beside it: the icons that got worse, the families that did
beyond doubt, the slowest icons and the largest memory, and what the files are made of next to
the artist's (`gate_report.py`).

An axis that the platform's baseline holds no value for (`unrecorded`: it was recorded before
the axis existed) is not judged until the baseline is recorded again, and neither is a condition
that it does not hold.

What is not measured twice
--------------------------
The scorer is a pure function of the SVG, the artist's file and the raster. An icon whose SVG
has the bytes the baseline scored takes the baseline's numbers, so a byte-identical build is
"identical" on every axis whatever platform scores it; one whose SVG was scored in an earlier
run on this machine takes the numbers found then (`svgeval.SeenScores`, kept under a hash of
the scorer's own sources, so an edited scorer starts afresh). `--rescore` scores every icon.
What the artist's file contributes is kept too. Each condition's line says where the CPU went.

Trace time
----------
So that run time cannot grow a lot between versions, `--time-ref REF_EXE` names a reference
build (CI passes the pull request's base commit) and every icon is then traced by both builds,
one straight after the other in the same worker, the reference first on every second icon
(`svgeval.score_set`). What is compared is CPU time (`inkvec_bench/runner.py`; wall time on
Windows, which does not say), each tracer on one thread, as the family-macro geometric mean of
the per-icon ratios. It fails past `time`'s margin, 25 %, or `FAST_TIME_MARGIN`, 40 %, for the
fast-* conditions, where process start-up dominates; and past twice that in any one family:
gradients are drawn by one family of seven, and a stage that made that family half as slow
again moved the set by 14 % (2026-12-25). `--time-conditions` limits it to some conditions. A
time gain never re-baselines: a faster runner is not a better tracer.

One build timed against itself this way, four at a time on four cores, reads x0.989 with a
95 % interval of [0.974, 1.005], and no family more than 4 % off. The gate used to time 25
icons one process at a time in a stage of its own; that took longer than timing all 246 while
they are scored, and held four or five of the icons with gradients.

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
the CI job uploads. `--against EXE` scores that build instead of reading a baseline: the
quick comparison while working, on any platform, and never a verdict to merge on.

**Re-baselining is a decision.** `--write-baseline` records the current build; with
`--conditions` it records only those, and what the file holds of the others stays. A baseline is
also tightened by itself, locally and never in CI, when a run passes every gated axis and
is *demonstrably* better on at least one (the one-sided upper bound below zero: the
"better" label), which is the Ladder's rule (Blum & Hardt 2015) of moving the recorded best
only on a real gain, never on a 0.01 % wobble. In CI a demonstrable gain is reported as a
stale baseline instead, with the artifact to commit.

Every run CI makes on `main` is also kept, one record per commit, and drawn: `history.py`.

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
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))

import gate_report  # noqa: E402
import gate_stats  # noqa: E402
import human_stats
import svgeval  # noqa: E402
from gate_axes import AXES, ROW_AXES, TIME_AXIS, artist, side_of, with_gaps  # noqa: E402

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
    Condition("quality-noise", "512ssn8"),
    Condition("fast-128ss", "128ss", ("--mode", "fast")),
    Condition("fast-512ss", "512ss", ("--mode", "fast")),
    Condition("fast-512ssop", "512ssop", ("--mode", "fast")),
    Condition("fast-web", "web", ("--mode", "fast")),
    Condition("fast-noise", "512ssn8", ("--mode", "fast")),
)
BY_NAME = {c.name: c for c in CONDITIONS}

TIERS = {c.name: c.tier for c in CONDITIONS}

#: The relative rise each axis that blocks may show (`gate_axes.AXES`).
MARGINS = {a.name: a.margin for a in AXES if a.margin is not None}
#: Fast traces take ~30 ms per icon, so process start-up dominates their time and whole runs
#: moved by ~25 % on one machine; the owner set 40 % for the fast-* conditions on 2026-12-11.
#: An explicit `--margin time=...` overrides both.
FAST_TIME_MARGIN = 0.40
#: One family of icons may slow by this many times what the set may.
FAMILY_TIME = 2
#: The Ladder's step (gate_stats.decide): a "better" verdict, the only one that moves a
#: baseline, needs its one-sided upper bound below -0.1 %. Comparing the Linux and Windows
#: builds of v0.2.4 read "better" on fast-512ss dE00 at -0.00 % (two icons, both a hair
#: lower) without it.
LADDER_STEP = 0.001
#: One icon is spoilt when its colour error reaches this many times its baseline's ...
SPOILT_TIMES = 2.0
#: ... and has risen by at least this much. Of the icons of seven builds only the one known to
#: have come apart reached both (`emoji_u1f93c_1f3fe_200d_2640`, x4.05 and +0.22); next came
#: x2.51 with +0.08, and x1.59 with +0.16 (2026-12-25).
SPOILT_FROM = 0.1
#: What a cluttered file has too many of, ...
CLUTTER = {"gradients": "gradients", "subpaths": "shapes"}
#: ... which is more than this many times the artist's count and this many more, ...
CLUTTER_TIMES, CLUTTER_MORE = 2, 2
#: ... and this many times the baseline's. Of a build that drew the noise of small JPEGs it named
#: 11 files by their gradients and 3 by their shapes, 5 become 34 where the artist has 4; of
#: seven others at most 4, all by their gradients and most of them strips too (2026-12-25).
CLUTTER_GROWTH = 1.5
#: One picture is shredded when it has this many times as much outline that the artist did not draw
#: as its baseline, ...
SHRED_TIMES = 2.0
#: ... and this much more, in sides of the picture: about that of one circle a sixteenth of it
#: across. Of six builds' pictures those that came apart to the eye rose by x2.2 and x4.5; one that
#: rose by x1.5 looked better, its shading soft and the rest in crumbs (`emoji_u1f6c0_1f3ff` as a
#: JPEG, 2026-12-29).
SHRED_FROM = 0.2


def time_margin(cond_name: str, margins: dict, overridden: bool) -> float:
    """The time margin for one condition: `FAST_TIME_MARGIN` for fast-*, else `MARGINS`."""
    if not overridden and cond_name.startswith("fast-"):
        return FAST_TIME_MARGIN
    return margins[TIME_AXIS]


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
                    base_rows: dict | None = None, pool=None, ref: Path | None = None,
                    rescore: bool = False) -> tuple[dict, list[str]]:
    """Trace and score every icon under one condition.

    Returns ({"family/stem": {"corpus", *ROW_AXES, its distances from the artist's file,
    "sha256", "reused", "human", "cpu", "time", "time_ref", "peak_mb"}}, failures), `time` being
    the tracer's seconds and `time_ref` the reference build's, when `ref` names one. Every icon
    is traced; one whose SVG was scored before, by `base_rows` or by an earlier run
    (`svgeval.SeenScores`), takes the numbers it had then, unless `rescore`.
    """
    svgeval.set_tier(cond.tier)
    svgeval.derive(items, workers)
    work = ROOT / "bench" / "data" / "_gate" / cond.name
    seen = svgeval.SeenScores(ROW_AXES, items)
    known = {} if rescore else seen.known
    if not rescore:
        for k, r in (base_rows or {}).items():
            if r.get("sha256") and all(r.get(ax) is not None for ax in ROW_AXES):
                known.setdefault(k, {})[r["sha256"][:SHA_CHARS]] = {ax: r[ax] for ax in ROW_AXES}
    t0 = time.time()
    ss = svgeval.score_set(exe, cond.name, items, work, extra_args=cond.args, workers=workers,
                           use_cache=False, known=known, human=True, pool=pool, ref=ref)
    if not rescore:
        seen.add(ss.images)
    rows = {f"{i.corpus}/{i.stem}": {"corpus": i.corpus, **{ax: getattr(i, ax) for ax in ROW_AXES},
                                     "sha256": i.sha256[:SHA_CHARS], "reused": i.reused,
                                     "human": i.human, "cpu": i.cpu, TIME_AXIS: i.time,
                                     "time_ref": i.time_ref, "peak_mb": i.peak_mb}
            for i in ss.images}
    print(f"  {cond.name}: {len(rows)} icons in {time.time() - t0:.0f} s"
          + (f", {len(ss.failures)} failed" if ss.failures else "") + "; " + cpu_line(rows),
          flush=True)
    return with_gaps(rows, cond.tier), ss.failures


def cpu_line(rows: dict) -> str:
    """Where one condition's CPU time went, per icon: the tracer, the gate's signals, the
    design battery; and how many icons had bytes scored before (not re-scored)."""
    n = max(1, len(rows))
    tot = {k: sum(r.get("cpu", {}).get(k, 0.0) for r in rows.values()) / n
           for k in ("trace", "score", "human")}
    reused = sum(bool(r.get("reused")) for r in rows.values())
    return (f"CPU {sum(tot.values()):.2f} s/icon (trace {tot['trace']:.2f}, scoring "
            f"{tot['score']:.2f}, design battery {tot['human']:.3f}); {reused} scored before, "
            "not re-scored")


def measured(rows: dict, axis: str) -> bool:
    """Whether every icon has a value on an axis: a baseline recorded before the axis has none
    (`unrecorded`)."""
    return bool(rows) and all(r.get(axis) is not None for r in rows.values())


def summarise(rows: dict) -> dict:
    """The set-level numbers of one condition: each axis's aggregate, plus n."""
    fam = {k: r["corpus"] for k, r in rows.items()}
    out = {}
    for ax in AXES:
        if measured(rows, ax.name):
            vals = {k: r[ax.name] for k, r in rows.items()}
            out[ax.name] = gate_stats.compare(vals, vals, fam, ax.aggregate).base
    out["n"] = len(rows)
    return out


# --------------------------------------------------------------------------- baselines
SHA_CHARS = svgeval.SHA_CHARS
#: Significant digits kept per score in a baseline: a relative error of 5e-10, far below
#: anything the gate can resolve, and stable text across platforms' float printing.
DIGITS = 9


def pack_rows(rows: dict) -> dict:
    """Per-icon rows as compact lists, [*ROW_AXES, sha256], for the file."""
    def short(x):
        return x if x is None or isinstance(x, int) else float(f"{x:.{DIGITS}g}")
    return {k: [short(r[ax]) for ax in ROW_AXES] + [r["sha256"][:SHA_CHARS]]
            for k, r in sorted(rows.items())}


def unpack_rows(packed: dict) -> dict:
    return {k: {"corpus": k.split("/", 1)[0], **dict(zip(ROW_AXES, v[:-1])), "sha256": v[-1]}
            for k, v in packed.items()}


def baseline_document(exe: Path, results: dict) -> dict:
    """A per-platform baseline: every scored condition's summary and per-icon rows."""
    return {
        "_note": ("Per-icon regression-gate baseline written by bench/ci_gate.py. Recording "
                  "a new one is a decision: say why in the commit that does it."),
        "format": BASELINE_FORMAT,
        "scorer_version": svgeval.SCORER_VERSION,
        "platform": platform_tag(),
        "_provenance": provenance(exe),
        "conditions": {name: {"tier": BY_NAME[name].tier, "args": list(BY_NAME[name].args),
                              "summary": summarise(rows), "icons": pack_rows(rows)}
                       for name, rows in results.items()},
    }


def joined(old: dict | None, new: dict) -> dict:
    """The baseline with the conditions of `new` in it, and those of `old` that `new` was not run
    on. The build that recorded a condition is named beside it where the two are not one."""
    if old is None or set(new["conditions"]) >= set(old["conditions"]):
        return new
    mine = {name: {**c, "_provenance": new["_provenance"]} for name, c in new["conditions"].items()}
    both = old["conditions"] | mine
    return old | {"conditions": {name: both[name] for name in BY_NAME if name in both}}


def dumps(doc: dict) -> str:
    """JSON with one line per icon row, so a re-baseline reads as a diff of icons that
    moved rather than a wall of numbers (and the Linux file stays ~150 KB)."""
    rows: dict[str, dict] = {}

    def placeholder(obj):
        if isinstance(obj, dict):
            out = {}
            for k, v in obj.items():
                if k == "icons" and isinstance(v, dict):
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
def unrecorded(base_rows: dict) -> list[str]:
    """The axes that some icon of a baseline has no value for: it was recorded before them."""
    return [ax for ax in ROW_AXES if any(r.get(ax) is None for r in base_rows.values())]


def compare_condition(base_rows: dict, cur_rows: dict, margins: dict) -> dict:
    """Every axis of one condition but time, compared icon by icon.

    Icons whose SVG is byte-identical to the baseline's take the baseline's values, so
    platform-level float noise in the scorer can never turn an unchanged icon into a delta.
    An axis without a value for every icon of both is left out (`measured`).
    Returns {axis: (Comparison, Verdict)}; an axis that is only shown has an infinite margin."""
    fam = {k: r["corpus"] for k, r in base_rows.items()}
    cur = {}
    for k, r in cur_rows.items():
        b = base_rows.get(k)
        same = (b is not None and b["sha256"]
                and b["sha256"][:SHA_CHARS] == r["sha256"][:SHA_CHARS])
        cur[k] = b if same else r
    out = {}
    for ax in AXES:
        if ax.name == TIME_AXIS or not (measured(base_rows, ax.name) and measured(cur, ax.name)):
            continue
        c = gate_stats.compare({k: r[ax.name] for k, r in base_rows.items()},
                               {k: r[ax.name] for k, r in cur.items()}, fam, ax.aggregate)
        margin = margins.get(ax.name, math.inf)
        if c.base > 0:
            margin = max(margin, ax.slack / c.base)
        out[ax.name] = (c, gate_stats.decide(c, margin, LADDER_STEP))
    return out


def spoilt(base_rows: dict, cur_rows: dict) -> list[str]:
    """The icons that came apart: colour error `SPOILT_TIMES` the baseline's, and higher by
    `SPOILT_FROM` at least."""
    return [f"{k} {base_rows[k]['de00']:.3f} -> {r['de00']:.3f}" for k, r in sorted(cur_rows.items())
            if k in base_rows and r["de00"] >= max(SPOILT_TIMES * base_rows[k]["de00"],
                                                   base_rows[k]["de00"] + SPOILT_FROM)]


def cluttered(base_rows: dict, cur_rows: dict, tier: str) -> list[str]:
    """The files that filled up: more of what `CLUTTER` names than `CLUTTER_TIMES` the artist's
    and `CLUTTER_MORE`, and than `CLUTTER_GROWTH` times what the baseline has."""
    px, out = side_of(tier), []
    for k, r in sorted(cur_rows.items()):
        theirs, before = artist(k, px), base_rows.get(k, {})
        out += [f"{k}: {before[c]} -> {r[c]} {name}, the artist's {theirs[c]}"
                for c, name in CLUTTER.items() if c in before
                and r[c] > max(CLUTTER_TIMES * theirs[c] + CLUTTER_MORE, CLUTTER_GROWTH * before[c])]
    return out


def shredded(base_rows: dict, cur_rows: dict) -> list[str]:
    """The pictures cut into patches: `SHRED_TIMES` as much outline that the artist did not draw as
    the baseline has, and `SHRED_FROM` more at least. A baseline recorded before `invented` says nothing of it."""
    return [f"{k} {base_rows[k]['invented']:.2f} -> {r['invented']:.2f} sides of the picture"
            for k, r in sorted(cur_rows.items())
            if k in base_rows and base_rows[k].get("invented") is not None
            and r["invented"] >= max(SHRED_TIMES * base_rows[k]["invented"],
                                     base_rows[k]["invented"] + SHRED_FROM)]


def compare_time(rows: dict, margin: float) -> tuple[dict | None, list[str]]:
    """The time axis of one condition whose icons were traced by both builds: (Comparison,
    Verdict) of the set, or None when none was, and the families that slowed by more than
    `FAMILY_TIME` times the margin."""
    pairs = {k: (r["time_ref"], r[TIME_AXIS]) for k, r in rows.items() if r.get("time_ref")}
    if not pairs:
        return None, []
    fam = {k: rows[k]["corpus"] for k in pairs}

    def judge(keys: list[str], allowed: float) -> tuple[gate_stats.Comparison, gate_stats.Verdict]:
        c = gate_stats.compare({k: pairs[k][0] for k in keys}, {k: pairs[k][1] for k in keys}, fam,
                               "geo")
        return c, gate_stats.decide(c, allowed, LADDER_STEP)

    slow = []
    for family in sorted(set(fam.values())):
        c, v = judge([k for k in pairs if fam[k] == family], FAMILY_TIME * margin)
        if not v.passed:
            slow.append(f"{family} {c.rel * 100:+.0f}%, upper bound {c.p95 * 100:+.0f}%")
    return judge(list(pairs), margin), slow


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
def levels(doc: dict) -> gate_report.Table:
    """Each condition's set numbers, with nothing to compare them to."""
    axes = [a.name for a in AXES if a.name != TIME_AXIS]
    rows = [[name, *(f"{c['summary'][ax]:.5f}" if ax in c["summary"] else "-" for ax in axes)]
            for name, c in doc["conditions"].items()]
    return ["condition", *axes], rows


def levels_markdown(doc: dict, failures: list[str]) -> str:
    """Legacy mode's job summary: each condition's set numbers, no comparison."""
    lines = ["## Regression gate (legacy mode)", "",
             f"No per-icon baseline for this platform: {LEGACY_CONDITION} was judged by the "
             "2026-09-19 scalar baseline, the rest are levels only. Commit the uploaded "
             "`gate-baseline` artifact as `bench/gate/baselines/<platform>.json` to switch to "
             "the paired non-inferiority rule.", "",
             gate_report.markdown(levels(doc))]
    if failures:
        lines += ["", "Failures:", ""] + [f"- {f}" for f in failures]
    return "\n".join(lines) + "\n"


def verdict_json(verdicts: dict) -> dict:
    def finite(x: float) -> float | None:
        return x if math.isfinite(x) else None

    return {cond: {ax: {**c.__dict__, "mde": c.mde, "verdict": v.label, "passed": v.passed,
                        "margin": finite(v.margin), "effective_margin": finite(v.effective)}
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


def names_of(ap: argparse.ArgumentParser, flag: str, given: str, known: list[str]) -> list[str]:
    """The conditions a comma-separated flag names, all of `known` when it is empty."""
    names = [s.strip() for s in given.split(",") if s.strip()]
    if odd := sorted(set(names) - set(known)):
        ap.error(f"{flag}: {', '.join(odd)} not among {', '.join(known)}")
    return names or list(known)


def arguments() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exe", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    ap.add_argument("--conditions", default="",
                    help=f"comma-separated subset of: {', '.join(BY_NAME)} (default: all)")
    ap.add_argument("--sample", type=float, default=None, metavar="FRACTION",
                    help="score a family-stratified sample of the set (a quick local read, "
                         "never a verdict to merge on; cannot write a baseline)")
    ap.add_argument("--against", type=Path, default=None, metavar="EXE",
                    help="compare with this build, scored now, instead of the recorded baseline")
    ap.add_argument("--baseline-file", type=Path, default=None,
                    help="per-icon baseline to compare with / write (default: "
                         "bench/gate/baselines/<platform>.json)")
    ap.add_argument("--write-baseline", "--update", action="store_true",
                    help="record this build as the baseline (a decision; say why in the commit)")
    ap.add_argument("--no-tighten", action="store_true",
                    help="never rewrite a baseline on a gain (CI never does)")
    ap.add_argument("--margin", action="append", default=[], metavar="AXIS=FRACTION",
                    help="override the margin of an axis that blocks, e.g. de00=0.01 (for analysis)")
    ap.add_argument("--report-json", type=Path, default=None, help="write the full comparison here")
    ap.add_argument("--artifact-dir", type=Path, default=None,
                    help="write this run as a ready-to-commit baseline <dir>/<platform>.json")
    ap.add_argument("--bypass-gate", type=str, default=None, metavar="JUSTIFICATION",
                    help="Bypass a failing gate if the user agreed and gives a strong justification")
    ap.add_argument("--rescore", action="store_true",
                    help="score every icon, also those whose SVG was scored before (their "
                         "verdict is the same either way; this checks the scorer itself)")
    ap.add_argument("--time-ref", type=Path, default=None, metavar="REF_EXE",
                    help="gate trace time against this build (e.g. main): both trace every icon")
    ap.add_argument("--time-conditions", default="",
                    help="with --time-ref, time only these of the scored conditions "
                         "(comma-separated; default: all)")
    a = ap.parse_args()
    for flag, exe in (("--time-ref", a.time_ref), ("--against", a.against)):
        if exe is not None and not exe.exists():
            ap.error(f"{flag}: no such file {exe}")
    if a.write_baseline and (a.sample is not None or a.against is not None):
        ap.error("--write-baseline takes neither --sample nor --against: a baseline holds the "
                 "whole set of one build")
    if a.bypass_gate is not None and len(a.bypass_gate.strip()) < 10:
        ap.error("--bypass-gate requires a substantial justification (at least 10 characters) "
                 "explaining user approval")
    a.conditions = names_of(ap, "--conditions", a.conditions, list(BY_NAME))
    a.time_conditions = (names_of(ap, "--time-conditions", a.time_conditions, a.conditions)
                         if a.time_ref else [])
    return a


def read_baseline(path: Path) -> dict | None:
    """The recorded baseline, or None when there is none; stops on one that is not comparable."""
    if not path.exists():
        return None
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("format") != BASELINE_FORMAT or doc.get("scorer_version") != svgeval.SCORER_VERSION:
        raise SystemExit(f"FAIL: {path.name} was written by baseline format {doc.get('format')} / "
                         f"scorer version {doc.get('scorer_version')}; this gate is format "
                         f"{BASELINE_FORMAT} / scorer {svgeval.SCORER_VERSION}. Its numbers are not "
                         "comparable: re-record it with --write-baseline (a decision).")
    return doc


def judge(name: str, base_rows: dict | None, rows: dict, a: argparse.Namespace,
          margins: dict) -> tuple[dict, list[str], list[str]]:
    """One condition: ({axis: (Comparison, Verdict)}, why it fails, what an average hides)."""
    overridden = any(m.split("=", 1)[0].strip() == TIME_AXIS for m in a.margin)
    allowed = time_margin(name, margins, overridden)
    verdicts, fails, notes = {}, [], []
    if base_rows is not None:
        verdicts = compare_condition(base_rows, rows, margins)
        fails += [f"{name}, one picture spoilt: {s}" for s in spoilt(base_rows, rows)]
        fails += [f"{name}, one picture shredded: {s}" for s in shredded(base_rows, rows)]
        fails += [f"{name}, one file cluttered: {s}"
                  for s in cluttered(base_rows, rows, BY_NAME[name].tier)]
        judged = [ax for ax in verdicts if ax in MARGINS]
        if families := gate_report.worst_families(base_rows, rows, judged):
            notes.append("worse in one family: " + ", ".join(families))
        if icons := gate_report.worst_icons(base_rows, rows):
            notes.append("colour error rose most on " + ", ".join(icons))
        if missing := unrecorded(base_rows):
            notes.append(f"{', '.join(missing)} not judged: this platform's baseline was recorded "
                         "before them (--write-baseline records them)")
    else:
        notes.append("not judged: this platform's baseline does not hold it (--write-baseline "
                     f"--conditions {name} records it)")
    timed, slow = compare_time(rows, allowed)
    if timed is not None:
        verdicts[TIME_AXIS] = timed
        fails += [f"{name} time, one family: {s} (allowed {FAMILY_TIME * allowed * 100:.0f}%)"
                  for s in slow]
    for ax, (c, v) in verdicts.items():
        if not v.passed:
            fails.append(f"{name} {ax}: {v.label} (change {c.rel * 100:+.2f}%, upper bound "
                         f"{c.p95 * 100:+.2f}% vs effective margin {v.effective * 100:.2f}% "
                         f"(requested {v.margin * 100:.0f}%), MDE {c.mde * 100:.2f}%)")
    notes.append(gate_report.cost(rows))
    return verdicts, fails, notes


def finish(a: argparse.Namespace, fails: list[str], n_icons: int) -> int | None:
    """Print a failure and say how the run ends; None when nothing failed."""
    if not fails:
        return None
    if a.bypass_gate:
        print("\n======================================================================")
        print("  *** QUALITY GATE BYPASSED BY USER AGREEMENT ***")
        print(f"  Justification: {a.bypass_gate.strip()}")
        print("======================================================================")
        for f in fails:
            print(f"  bypassed failure: {f}")
        return 0
    print("\nregression gate FAILED:\n")
    for f in fails:
        print(f"  {f}")
    print("\nA change must show it is not worse: its upper bound must stay below the margin or, "
          f"where {n_icons} icons cannot\nresolve the margin, below the minimum detectable "
          "effect. This can only be\nbypassed if the user explicitly agrees and provides strong "
          "justification:")
    print('  python bench/ci_gate.py --exe ... --bypass-gate "<strong justification approved by user>"')
    return 1


def legacy_gate(a: argparse.Namespace, exe: Path, doc: dict, fails: list[str]) -> int:
    """The 2026-09-19 rule, for a platform without a per-icon baseline."""
    print(f"\nlegacy rule on {LEGACY_CONDITION}, the rest informational")
    print(gate_report.text(levels(doc)))
    tightened = None
    if a.sample is not None:
        print("\n(--sample: the legacy rule compares whole-set numbers, so it is not applied)")
    elif LEGACY_CONDITION in doc["conditions"]:
        if not BASELINE.exists():
            print("no baseline; run with --write-baseline")
            return 1
        base = json.loads(BASELINE.read_text(encoding="utf-8"))
        now = doc["conditions"][LEGACY_CONDITION]["summary"]
        print(f"\n{LEGACY_CONDITION} against {shown(BASELINE)}:")
        worse, gains, tightened = legacy_check(base, now)
        fails = fails + worse
    if (code := finish(a, fails, len(doc["conditions"]))) is not None:
        return code
    if tightened and gains and not a.no_tighten and not in_ci():
        tightened.update(n=now["n"], self_res=now["self_res"], _provenance=provenance(exe))
        tightened.pop("_bypass_justification", None)
        # Written exactly as the 09-19 gate wrote it, so the legacy file's diff stays small.
        BASELINE.write_text(json.dumps(tightened, indent=2), encoding="utf-8")
        print("\nlegacy ratchet passed, baseline auto-tightened to match:")
        for g in gains:
            print(f"  better  {g}")
    else:
        print("\nregression gate PASSED (legacy rule)")
    return 0


def main() -> int:
    a = arguments()
    margins = parse_margins(a.margin)
    # DISTS is not an axis of the gate (it is blind to boundary placement by design, which
    # is most of what this engine changes; r2-eval P4), so do not load torch and a VGG for it.
    os.environ.setdefault("INKVEC_SKIP_DISTS", "1")
    exe = a.exe.resolve()
    ref = a.time_ref.resolve() if a.time_ref else None
    tag = platform_tag()
    bfile = a.baseline_file or BASELINE_DIR / f"{tag}.json"
    base_doc = None if a.write_baseline or a.against else read_baseline(bfile)
    legacy = base_doc is None and not a.write_baseline and a.against is None
    items = svgeval.load_sets()["screen"]
    if a.sample is not None:
        items = svgeval.sample(items, a.sample)
    what = ("writing a baseline" if a.write_baseline else f"against {shown(a.against)}" if a.against
            else f"baseline {shown(bfile)}" if base_doc else f"legacy mode ({shown(BASELINE)})")
    print(f"gate: {len(items)} icons x {len(a.conditions)} conditions, platform {tag}, {what}",
          flush=True)
    if ref and ref.read_bytes() == exe.read_bytes():
        print("::warning title=regression gate::" * in_ci() + "the build to judge and the reference "
              f"{shown(ref)} are the same file: time will read as equal, and unless nothing in the "
              "tracer changed, one of them is not the build it should be", flush=True)

    results, bases, fails = {}, {}, []
    with contextlib.ExitStack() as stack:
        pool = stack.enter_context(svgeval.scoring_pool(a.workers)) if a.workers > 1 else None
        for name in a.conditions:
            cond = BY_NAME[name]
            if a.against:
                bases[name], _ = score_condition(a.against.resolve(), cond, items, a.workers,
                                                 pool=pool, rescore=a.rescore)
            elif base_doc and name in base_doc["conditions"]:
                bases[name] = with_gaps(unpack_rows(base_doc["conditions"][name]["icons"]), cond.tier)
            results[name], bad = score_condition(
                exe, cond, items, a.workers, bases.get(name), pool,
                ref if name in a.time_conditions else None, a.rescore)
            fails += [f"{name}: not traced or not scored: {b}" for b in bad]

    doc = baseline_document(exe, results)
    human = human_stats.document(results)
    if a.artifact_dir:
        write_json(a.artifact_dir / f"{tag}.json", doc)
        print(f"wrote this run as {a.artifact_dir / (tag + '.json')}")
        (a.artifact_dir / f"human-{tag}.json").write_text(json.dumps(human), encoding="utf-8",
                                                           newline="\n")
    if a.write_baseline:
        if (code := finish(a, fails, len(items))) is not None:
            return code
        whole = set(results) == set(BY_NAME)
        write_json(bfile, doc if whole else joined(read_baseline(bfile), doc))
        print(f"wrote {bfile}")
        return 0

    verdicts, notes = {}, {}
    for name, rows in results.items():
        verdicts[name], worse, notes[name] = judge(name, bases.get(name), rows, a, margins)
        fails += worse
    if a.report_json:
        shown_axes = [ax.name for ax in AXES] + ["time_ref", "peak_mb"]
        write_json(a.report_json, {
            "platform": tag, "legacy": legacy, "failures": fails, "notes": notes,
            "time_ref": ref.name if ref else None,
            "summaries": {n: d["summary"] for n, d in doc["conditions"].items()},
            "verdicts": verdict_json(verdicts),
            "per_icon": {n: {k: {ax: r.get(ax) for ax in shown_axes} for k, r in sorted(rows.items())}
                         for n, rows in results.items()},
            "human": human})
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as fh:
            fh.write(levels_markdown(doc, fails) if legacy
                     else gate_report.summary(verdicts, results, TIERS, fails, notes))

    human_stats.print_summary(human)
    print()
    for name, axes in verdicts.items():
        for ax, (c, v) in axes.items():
            print(gate_report.detail(name, ax, c, v))
    print("\n" + gate_report.text(gate_report.sizes(results, TIERS)))
    if any(verdicts.values()):
        print("\n" + gate_report.text(gate_report.overview(verdicts)) + "\n")
    for name, said in notes.items():
        print(f"  {name}: " + "\n    ".join(said))
    if legacy:
        return legacy_gate(a, exe, doc, fails)
    if (code := finish(a, fails, len(items))) is not None:
        return code

    better = [f"{n} {ax}" for n, axes in verdicts.items() for ax, (_, v) in axes.items()
              if ax in MARGINS and ax != TIME_AXIS and v.label == "better"]
    if better and base_doc:
        msg = ("demonstrable gain on " + ", ".join(better) + ": the baseline is stale. "
               "Commit this run's numbers (the --artifact-dir file) so the gain cannot be given back.")
        if (in_ci() or a.no_tighten or a.baseline_file is not None or a.sample is not None
                or not set(results) >= set(base_doc["conditions"])):
            print(f"\n::warning title=regression gate::{msg}" if in_ci() else f"\nnote: {msg}")
        else:
            write_json(bfile, doc)
            print(f"\n{msg}\nbaseline tightened: wrote {bfile} (commit it with the change)")
    print("\nregression gate PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
