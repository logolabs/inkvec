"""What every commit of `main` and every release measured, kept and drawn.

    python bench/history.py record --gate gate --commit v0.3.6 --file docs/history/releases.jsonl
    python bench/history.py sync --file history.jsonl      # CI: the runs of main not kept yet
    python bench/history.py page --out history.html        # the page in one file, data and all

The regression gate says whether one change is worse than the baseline by more than it may be. It
does not say where ten changes that each passed have led. So each run of the gate on `main`
leaves one record: every measure of `gate_axes.AXES`, per condition and per family of icons.

Where it is kept
----------------
`.github/workflows/gate-history.yml` runs `sync` after every CI run on `main` and after every
release tag, and commits `history.jsonl` to a branch of its own, `gate-history`, so that the
numbers are in the repository and `main` is not full of them. `docs/history/releases.jsonl`
holds what was there before: every release, built from its tag and scored on one machine by the
scorer of 2026-12-25 (`record`). `docs/history/index.html`, on the documentation site, reads
both when it is opened, so nothing has to be built or deployed for it to be current.

A record
--------
One JSON object per line, oldest first:

    commit, date, title, pr, release     what landed; `release` is its tag, if it has one
    scorer                               `svgeval.SCORER_VERSION`
    passed, run                          the gate's verdict, and the CI run it came from; a release
                                         that was measured later (`record`) has neither
    families                             {family: icons}, in the order of every list below
    artist                               {count: totals}, what the artists' files hold
    against                              the commit that its time was measured against
    conditions                           {condition: {measure: one number per family}}

A measure's number is the family's mean, and the set's number the mean of those (as the gate's);
the counts of `design.GATE_COUNTS` are totals. `time` is the ratio to the build of `against`,
and `time_set` that ratio over the set with the ends of its 95 % interval. `seconds` and
`peak_mb`, on the machine that ran it, are the mean time per icon and the largest memory.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import re
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs" / "history" / "index.html"
RELEASES = ROOT / "docs" / "history" / "releases.jsonl"
#: The platform whose runs are kept: the one CI's gate runs on.
PLATFORM = "linux-x86_64"
#: The oldest scorer whose numbers read as today's (`svgeval.SCORER_VERSION`): 3 changed how
#: turning is read, and since then measures were only added.
OLDEST_SCORER = 3
#: Significant digits kept of a number.
DIGITS = 4
#: Where the page's own data stands in it.
SLOT = re.compile(r'(<script type="application/jsonl" id="data">\n).*?(</script>)', re.S)


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True, capture_output=True,
                          text=True, encoding="utf-8").stdout


# --------------------------------------------------------------------------- one record
def landed(commit: str) -> dict:
    """What a commit of main brought: a pull request's merge has its title in the body."""
    sha, date, subject, body = git("log", "-1", "--format=%H%x00%cI%x00%s%x00%b", commit).split("\0")
    merge = re.match(r"Merge pull request #(\d+) ", subject)
    said = [line.strip() for line in body.splitlines() if line.strip()]
    number = merge or re.search(r"\(#(\d+)\)$", subject)
    return {"commit": sha, "date": date, "title": said[0] if merge and said else subject,
            "pr": int(number.group(1)) if number else None}


def releases() -> dict[str, str]:
    """{commit: tag} of every release tag."""
    lines = git("for-each-ref", "refs/tags/v*",
                "--format=%(refname:short) %(objectname) %(*objectname)").splitlines()
    return {parts[-1]: parts[0] for parts in map(str.split, lines)}


def short(x: float) -> float:
    return float(f"{x:.{DIGITS}g}")


def condition_record(rows: dict, families: list[str], times: dict | None, judged: dict | None) -> dict:
    """The numbers of one condition: `rows` with their gaps, per family."""
    from gate_axes import AXES, TIME_AXIS
    from inkvec_bench.design import GATE_COUNTS
    split = [[k for k, r in rows.items() if r["corpus"] == f] for f in families]
    out = {}
    for ax in AXES:
        if ax.margin is not None or ax.name in ("turning_gap", "stop_gap", "element_gap", "byte_gap", "geom_far"):
            if ax.name != TIME_AXIS and all(r.get(ax.name) is not None for r in rows.values()):
                out[ax.name] = [short(sum(rows[k][ax.name] for k in keys) / len(keys))
                                for keys in split]
    for count in GATE_COUNTS:
        if all(count in r for r in rows.values()):
            out[count] = [sum(rows[k][count] for k in keys) for keys in split]
    # Every version has written the coordinates as a ratio to the artist's.
    out["coordinates"] = [short(math.exp(sum(math.log(max(rows[k]["ratio"], 1e-9)) for k in keys)
                                         / len(keys))) for keys in split]
    if times:
        timed = [t for t in times.values() if t.get("time")]
        if timed:
            out["seconds"] = short(sum(t["time"] for t in timed) / len(timed))
        if peaks := [t["peak_mb"] for t in times.values() if t.get("peak_mb")]:
            out["peak_mb"] = short(max(peaks))
        if judged and all(times[k].get("time_ref") for k in rows):
            out["time"] = [short(math.exp(sum(math.log(times[k]["time"] / times[k]["time_ref"])
                                              for k in keys) / len(keys))) for keys in split]
            out["time_set"] = [short(1 + judged[x]) for x in ("rel", "p025", "p975")]
    return out


def record(baseline: dict, report: dict, about: dict) -> dict:
    """The record of one gate run, from the two files it writes: `<platform>.json` and
    `report.json`. `about` is what is known of the commit (`landed`)."""
    from ci_gate import unpack_rows
    from gate_axes import artist, side_of, with_gaps
    from inkvec_bench.design import GATE_COUNTS
    families, theirs, conditions = {}, {}, {}
    for name, c in baseline["conditions"].items():
        rows = with_gaps(unpack_rows(c["icons"]), c["tier"])
        if not families:
            for r in rows.values():
                families[r["corpus"]] = families.get(r["corpus"], 0) + 1
            families = dict(sorted(families.items()))
            theirs = {count: [sum(artist(k, side_of(c["tier"]))[count] for k, r in rows.items()
                                  if r["corpus"] == f) for f in families] for count in GATE_COUNTS}
        conditions[name] = condition_record(rows, list(families),
                                            (report.get("per_icon") or {}).get(name),
                                            (report.get("verdicts") or {}).get(name, {}).get("time"))
    return about | {"scorer": baseline["scorer_version"], "passed": not report.get("failures"),
                    "families": families, "artist": theirs, "against": report.get("time_ref"),
                    "conditions": conditions}


# --------------------------------------------------------------------------- the file
def read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def write(path: Path, records: list[dict]) -> None:
    """Oldest first, one of each commit, each with the release it became."""
    tags = releases()
    kept = {r["commit"]: r | {"release": tags.get(r["commit"])} for r in records}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, separators=(",", ":"), ensure_ascii=False) + "\n"
                            for r in sorted(kept.values(), key=lambda r: (r["date"], r["commit"]))),
                    encoding="utf-8", newline="\n")


# --------------------------------------------------------------------------- CI's runs of main
def api(path: str) -> bytes:
    """GitHub's answer; the token is `gh`'s own."""
    return subprocess.run(["gh", "api", path], check=True, capture_output=True).stdout


def stored_runs(repo: str, branch: str) -> list[dict]:
    """The gate's results of every CI run on `branch` that GitHub still holds, newest first.
    A run of a fork's branch of the same name is not among them."""
    found, page = [], 1
    while True:
        got = json.loads(api(f"repos/{repo}/actions/artifacts?name=gate-baseline&per_page=100"
                             f"&page={page}"))["artifacts"]
        found += [a for a in got if not a["expired"]
                  and a["workflow_run"]["head_branch"] == branch
                  and a["workflow_run"]["head_repository_id"] == a["workflow_run"]["repository_id"]]
        if len(got) < 100:
            return found
        page += 1


def results_of(repo: str, artifact: dict) -> tuple[dict, dict] | None:
    """The two files of one stored run, or None when it holds none for this platform."""
    held = zipfile.ZipFile(io.BytesIO(api(f"repos/{repo}/actions/artifacts/{artifact['id']}/zip")))
    names = held.namelist()
    if f"{PLATFORM}.json" not in names:
        return None
    return (json.loads(held.read(f"{PLATFORM}.json")),
            json.loads(held.read("report.json")) if "report.json" in names else {})


def sync(path: Path, repo: str, branch: str) -> int:
    """Add a record for every commit of `branch` whose gate run is stored and not kept yet, and
    name the releases. Returns how many were added."""
    records = read(path)
    known = {r["commit"] for r in records + read(RELEASES)}
    commits = set(git("rev-list", "--first-parent", f"origin/{branch}").split())
    added = 0
    for artifact in stored_runs(repo, branch):
        run = artifact["workflow_run"]
        if run["head_sha"] in known or run["head_sha"] not in commits:
            continue
        found = results_of(repo, artifact)
        if found is None or found[0].get("scorer_version", 0) < OLDEST_SCORER:
            continue
        known.add(run["head_sha"])
        records.append(record(*found, landed(run["head_sha"])) | {"run": run["id"]})
        added += 1
        print(f"  {run['head_sha'][:8]} {records[-1]['title']}")
    write(path, records)
    return added


# --------------------------------------------------------------------------- the page
def page(records: list[dict]) -> str:
    """The page with its data inside, for a place that cannot fetch it."""
    html = PAGE.read_text(encoding="utf-8")
    data = "".join(json.dumps(r, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/") + "\n"
                   for r in records)
    filled, n = SLOT.subn(lambda m: m[1] + data + m[2], html)
    if n != 1:
        raise SystemExit(f"{PAGE} has no place for the data")
    return filled


def main() -> int:
    sys.path.insert(0, str(ROOT / "bench"))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    does = ap.add_subparsers(dest="does", required=True)
    r = does.add_parser("record", help="add one gate run")
    r.add_argument("--gate", type=Path, required=True, help="the run's --artifact-dir, with its "
                                                            "--report-json in it as report.json")
    r.add_argument("--commit", required=True, help="the commit or tag that was measured")
    r.add_argument("--file", type=Path, required=True)
    s = does.add_parser("sync", help="add every run of main that GitHub holds")
    s.add_argument("--file", type=Path, required=True)
    s.add_argument("--repo", default="logolabs/inkvec")
    s.add_argument("--branch", default="main")
    p = does.add_parser("page", help="write the page with the data inside")
    p.add_argument("--file", type=Path, default=RELEASES)
    p.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.does == "record":
        baseline, report = (json.loads((a.gate / name).read_text(encoding="utf-8"))
                            for name in (f"{PLATFORM}.json", "report.json"))
        measured = record(baseline, report, landed(a.commit))
        del measured["passed"]      # today's gate and baseline say nothing about that commit
        write(a.file, [k for k in read(a.file) if k["commit"] != measured["commit"]] + [measured])
    elif a.does == "sync":
        print(f"{sync(a.file, a.repo, a.branch)} added, {len(read(a.file))} kept")
    else:
        a.out.write_text(page(read(a.file)), encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
