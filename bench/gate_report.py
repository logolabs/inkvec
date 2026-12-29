"""How the regression gate shows what it found: tables for the console and the job summary.

First one line per condition with every axis that can block a change, then what the files are made
of beside the artist's, then what an average hides (single icons, families, the slowest), and
last every number there is.
"""
from __future__ import annotations

import math

import gate_stats
from gate_axes import AXES, BY_AXIS, TIME_AXIS, artist, side_of
from inkvec_bench import design

#: One axis, one condition: the comparison and what was decided from it.
Judged = tuple[gate_stats.Comparison, gate_stats.Verdict]
#: A table: its column heads, and its rows of cells.
Table = tuple[list[str], list[list[str]]]

HEADS = {"de00": "colour", "geom": "edges", "ratio_gap": "coords",
         "gradient_gap": "gradients", "colour_gap": "colours", "steps": "steps",
         "holes": "holes", "flaws": "flaws", "direction": "smooth", "invented": "invented",
         "jagged": "jagged", TIME_AXIS: "time"}
#: Icons named for a rise, per condition, and the slowest ones.
WORST_ICONS, SLOWEST = 4, 3


def text(table: Table) -> str:
    """A table for the console, first column to the left and the others to the right."""
    head, rows = table
    wide = [max(len(r[i]) for r in [head, *rows]) for i in range(len(head))]
    return "\n".join("  " + "  ".join(c.ljust(w) if i == 0 else c.rjust(w)
                                      for i, (c, w) in enumerate(zip(r, wide))) for r in [head, *rows])


def markdown(table: Table) -> str:
    head, rows = table
    return "\n".join(["| " + " | ".join(head) + " |", "|---" * len(head) + "|",
                      *("| " + " | ".join(r) + " |" for r in rows)])


def blocks(v: gate_stats.Verdict) -> bool:
    """Whether the axis can fail the gate at all."""
    return math.isfinite(v.margin)


def overview(verdicts: dict[str, dict[str, Judged]]) -> Table:
    """The change of every axis that blocks, per condition: `better` and `WORSE` where the set
    shows it, `=` where no icon moved, a bare number where the change is not told from none."""
    axes = [a.name for a in AXES if a.margin is not None
            and any(a.name in v for v in verdicts.values())]

    def cell(judged: Judged | None) -> str:
        if judged is None:
            return "-"
        c, v = judged
        if v.label == "identical":
            return "="
        mark = {"better": " better", "worse": " WORSE"}.get(v.label, "")
        return f"{c.rel * 100:+.1f}%{mark}" if math.isfinite(c.rel) else f"from 0{mark}"

    return (["change", *(HEADS.get(a, a) for a in axes)],
            [[cond, *(cell(judged.get(a)) for a in axes)] for cond, judged in verdicts.items()])


def sizes(results: dict[str, dict], tiers: dict[str, str]) -> Table:
    """What the files hold in all: ours / the artist's."""
    counts = {c: "shapes" if c == "subpaths" else c for c in design.GATE_COUNTS if c != "bytes"}
    rows = []
    for cond, icons in results.items():
        theirs = [artist(k, side_of(tiers[cond])) for k in icons]
        cells = [f"{sum(r[c] for r in icons.values()):,} / {sum(a[c] for a in theirs):,}"
                 for c in counts]
        ours_kb, theirs_kb = (sum(x["bytes"] for x in files) / 1000
                              for files in (icons.values(), theirs))
        over = math.exp(sum(math.log(max(r["ratio"], 1e-9)) for r in icons.values()) / len(icons))
        rows.append([cond, *cells, f"x{over:.2f}", f"{ours_kb:,.0f} / {theirs_kb:,.0f}"])
    return ["ours / the artist's", *counts.values(), "coordinates", "kB"], rows


def worst_icons(base: dict, cur: dict, axis: str = "de00", most: int = WORST_ICONS) -> list[str]:
    """The icons whose value rose most, and by how much."""
    rose = sorted(((cur[k][axis] - base[k][axis], k) for k in cur if k in base), reverse=True)
    return [f"{k} {base[k][axis]:.3f} -> {cur[k][axis]:.3f}" for d, k in rose[:most]
            if d > gate_stats.TIE]


def worst_families(base: dict, cur: dict, names: list[str]) -> list[str]:
    """The families that got worse beyond doubt on the axes `names`, which the mean over
    families can hide; the surest first."""
    found = []
    for name in names:
        axis = BY_AXIS[name]
        for family in sorted({r["corpus"] for r in base.values()}):
            keys = [k for k, r in cur.items() if k in base and r["corpus"] == family]
            if len(keys) < 2:
                continue
            c = gate_stats.compare({k: base[k][name] for k in keys}, {k: cur[k][name] for k in keys},
                                   dict.fromkeys(keys, family), axis.aggregate)
            if math.isfinite(c.rel) and c.p05 > axis.margin and c.cur - c.base > axis.slack:
                found.append((c.p05, f"{family} {HEADS[name]} {c.rel * 100:+.0f}%"))
    return [said for _, said in sorted(found, reverse=True)]


def cost(icons: dict) -> str:
    """Where the time and the memory of one condition went."""
    took = sorted(((r[TIME_AXIS], k) for k, r in icons.items()), reverse=True)
    line = (f"{sum(t for t, _ in took) / len(took):.2f} s/icon, slowest "
            + ", ".join(f"{k} {t:.1f} s" for t, k in took[:SLOWEST]))
    peaks = [(r["peak_mb"], k) for k, r in icons.items() if r.get("peak_mb")]
    if peaks:
        mb, k = max(peaks)
        line += f"; most memory {mb:.0f} MB ({k})"
    return line


def margin_of(v: gate_stats.Verdict, digits: str = "%") -> str:
    """The margin applied, marked where it is wider than the one asked for."""
    if not blocks(v):
        return "-"
    return f"{v.effective * 100:.1f}{digits}*" if v.effective > v.margin else f"{v.margin * 100:.0f}{digits}"


def detail(cond: str, name: str, c: gate_stats.Comparison, v: gate_stats.Verdict) -> str:
    """One line of the console report: levels, change, interval, bound against margin,
    MDE, how many icons moved, verdict (upper case when it fails the gate)."""
    return (f"  {cond:16s} {name:12s} {c.base:9.5f} -> {c.cur:9.5f}  {c.rel * 100:+7.2f}%  "
            f"95% CI [{c.p025 * 100:+6.2f}, {c.p975 * 100:+6.2f}]  upper {c.p95 * 100:+6.2f}% "
            f"vs {margin_of(v):>3s}  MDE {c.mde * 100:5.2f}%  "
            f"changed {c.changed:3d} (better {c.better}, worse {c.worse})  "
            f"{v.label.upper() if not v.passed else v.label if blocks(v) else 'shown'}")


def details(verdicts: dict[str, dict[str, Judged]]) -> Table:
    """Every number of every axis, for the job summary."""
    rows = [[cond, name, f"{c.base:.5f}", f"{c.cur:.5f}", f"{c.rel * 100:+.2f} %",
             f"[{c.p025 * 100:+.2f}, {c.p975 * 100:+.2f}] %", f"{c.p95 * 100:+.2f} %",
             margin_of(v, " %"), f"{c.mde * 100:.2f} %", str(c.changed),
             v.label if blocks(v) else "shown"]
            for cond, axes in verdicts.items() for name, (c, v) in axes.items()]
    return (["condition", "axis", "baseline", "now", "change", "95 % CI", "upper bound", "margin",
             "MDE", "changed", "verdict"], rows)


def summary(verdicts: dict, results: dict, tiers: dict, failures: list[str],
            notes: dict[str, list[str]]) -> str:
    """The job summary, in markdown."""
    lines = ["## Regression gate: " + ("**failed**" if failures else "passed"), ""]
    lines += [f"- {f}" for f in failures] + [""] * bool(failures)
    if verdicts:
        lines += ["Change against the baseline. Lower is better, and 0 is the artist's own file. "
                  "`better` and `WORSE` stand where the icons show it beyond doubt.", "",
                  markdown(overview(verdicts)), ""]
    if results:
        lines += [markdown(sizes(results, tiers)), ""]
    lines += [f"- **{cond}**: " + "; ".join(said) for cond, said in notes.items() if said]
    if verdicts:
        lines += ["", "<details><summary>Every number</summary>", "",
                  "; ".join(f"`{a.name}` {a.what}" for a in AXES) + ".", "",
                  markdown(details(verdicts)), "", "</details>"]
    return "\n".join(lines) + "\n"
