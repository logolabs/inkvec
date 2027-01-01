"""The gate's history: what a run's record holds, which runs are kept, and that the page knows
every measure. No tracer, no network, no repository."""
from __future__ import annotations

import io
import json
import re
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ci_gate  # noqa: E402
import gate_axes  # noqa: E402
import history  # noqa: E402
from test_ci_gate import rows  # noqa: E402

THEIRS = {"turning": 0.0, "gradients": 1, "colours": 2, "stops": 3, "elements": 4, "bytes": 1000,
          "subpaths": 5}


def run(scale: float = 1.0, axes: int | None = None, scorer: int = 5) -> tuple[dict, dict]:
    """What a gate run on two conditions leaves: a baseline document and a report. `axes` cuts
    the rows to the first few scores, as an older gate wrote them."""
    packed = ci_gate.pack_rows(rows(scale))
    if axes is not None:
        packed = {k: v[:axes] + v[-1:] for k, v in packed.items()}
    times = {k: {"time": 0.5, "time_ref": 0.4 if k.startswith("noto") else 0.5, "peak_mb": 20.0 + n}
             for n, k in enumerate(packed)}
    baseline = {"scorer_version": scorer, "conditions": {
        "quality-512ss": {"tier": "512ss", "icons": packed},
        "fast-128ss": {"tier": "128ss", "icons": packed}}}
    return baseline, {"failures": [], "time_ref": "a" * 40, "per_icon": {"quality-512ss": times},
                      "verdicts": {"quality-512ss": {"time": {"rel": 0.118, "p025": 0.11, "p975": 0.13}}}}


class RecordTests(unittest.TestCase):
    def record(self, *args, **kw) -> dict:
        with patch.object(gate_axes, "artist", return_value=THEIRS):
            return history.record(*run(*args, **kw), {"commit": "c" * 40})

    def test_a_measure_is_its_families_means_and_a_count_their_total(self):
        r = self.record()
        self.assertEqual(r["families"], {"lucide": 12, "noto-emoji": 12})
        c = r["conditions"]["quality-512ss"]
        mine = rows()
        for i, family in enumerate(r["families"]):
            icons = [x for x in mine.values() if x["corpus"] == family]
            self.assertAlmostEqual(c["de00"][i], sum(x["de00"] for x in icons) / 12, places=4)
            self.assertEqual(c["gradients"][i], sum(x["gradients"] for x in icons))
        # The set's number is the mean of its families': the gate's own.
        self.assertAlmostEqual(sum(c["de00"]) / 2, ci_gate.summarise(mine)["de00"], places=4)
        self.assertEqual(r["artist"]["bytes"], [12000, 12000])
        self.assertTrue(r["passed"])

    def test_time_is_the_ratio_to_the_build_it_was_timed_against(self):
        r = self.record()
        c = r["conditions"]["quality-512ss"]
        self.assertEqual(r["against"], "a" * 40)
        self.assertEqual(c["time"], [1.0, 1.25])
        self.assertEqual(c["time_set"], [1.118, 1.11, 1.13])
        self.assertEqual((c["seconds"], c["peak_mb"]), (0.5, 43.0))
        self.assertNotIn("time", r["conditions"]["fast-128ss"])

    def test_a_run_from_before_a_measure_lacks_only_that(self):
        c = self.record(axes=gate_axes.ROW_AXES.index("steps"))["conditions"]["quality-512ss"]
        self.assertEqual({"steps", "holes", "gradient_gap", "gradients"} & set(c), set())
        self.assertLessEqual({"de00", "geom", "turning_gap", "ratio_gap", "coordinates"}, set(c))


class SyncTests(unittest.TestCase):
    MAIN = [n * 40 for n in "123456"]

    def api(self, path: str) -> bytes:
        if "/zip" not in path:
            return json.dumps({"artifacts": self.stored if path.endswith("&page=1") else []}).encode()
        number = int(re.search(r"artifacts/(\d+)/zip", path)[1])
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w") as z:
            baseline, report = self.runs[number]
            z.writestr("linux-x86_64.json", json.dumps(baseline))
            z.writestr("report.json", json.dumps(report))
        return out.getvalue()

    def store(self, commit: str, branch: str = "main", fork: bool = False, expired: bool = False,
              **kw) -> None:
        number = len(self.stored)
        self.runs[number] = run(**kw)
        self.stored.append({"id": number, "expired": expired, "workflow_run": {
            "id": 900 + number, "head_sha": commit, "head_branch": branch, "repository_id": 7,
            "head_repository_id": 8 if fork else 7}})

    def setUp(self):
        self.stored, self.runs = [], {}
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.file = Path(tmp.name) / "history.jsonl"
        for what in (patch.object(history, "api", self.api),
                     patch.object(history, "RELEASES", Path(tmp.name) / "none.jsonl"),
                     patch.object(history, "git", return_value="\n".join(self.MAIN)),
                     patch.object(history, "releases", return_value={self.MAIN[1]: "v9.9.9"}),
                     patch.object(history, "landed", side_effect=lambda sha: {
                         "commit": sha, "date": f"2026-12-0{sha[0]}", "title": "t", "pr": 1}),
                     patch("sys.stdout", io.StringIO())):
            what.start()
            self.addCleanup(what.stop)

    def sync(self) -> int:
        return history.sync(self.file, "o/r", "main")

    def test_every_run_of_main_is_kept_once_and_in_order(self):
        for commit in self.MAIN[2::-1]:
            self.store(commit)
        self.store(self.MAIN[2], scale=3)              # the same commit, run again earlier
        self.assertEqual(self.sync(), 3)
        kept = history.read(self.file)
        self.assertEqual([r["commit"] for r in kept], self.MAIN[:3])
        self.assertEqual([r["release"] for r in kept], [None, "v9.9.9", None])
        self.assertEqual(kept[2]["run"], 900)
        self.assertEqual(self.sync(), 0)
        self.store(self.MAIN[3])
        self.assertEqual(self.sync(), 1)
        self.assertEqual(history.read(self.file)[:3], kept)

    def test_no_other_run_is(self):
        self.store(self.MAIN[0], fork=True)            # a fork's branch called main
        self.store(self.MAIN[1], branch="feat/x")
        self.store(self.MAIN[2], expired=True)
        self.store(self.MAIN[3], scorer=2)             # its numbers do not read as today's
        self.store("f" * 40)                           # not a commit of main
        self.assertEqual(self.sync(), 0)


class LandedTests(unittest.TestCase):
    def test_what_a_commit_brought(self):
        for log, title, pr in (
                ("Merge pull request #75 from o/release\0\nRelease 0.3.6\n\nmore\n", "Release 0.3.6", 75),
                ("fit: closer (#12)\0body\n", "fit: closer (#12)", 12), ("a plain one\0", "a plain one", None)):
            with patch.object(history, "git", return_value="sha\0date\0" + log):
                self.assertEqual(history.landed("x"), {"commit": "sha", "date": "date", "title": title, "pr": pr})


class PageTests(unittest.TestCase):
    def test_the_data_goes_inside_and_cannot_close_its_place(self):
        filled = history.page([{"title": "</script><b>"}])
        self.assertNotIn("</script><b>", filled)
        inside = re.search(r'id="data">\n(.*?)</script>', filled, re.S)[1]
        self.assertEqual(json.loads(inside.replace("<\\/", "</")), {"title": "</script><b>"})

    def test_the_page_names_every_measure_and_says_which_block(self):
        said = dict(re.findall(r"\{id: '(\w+)', box: '(\w+)'", history.PAGE.read_text(encoding="utf-8")))
        blocks = {a.name for a in gate_axes.AXES if a.margin is not None and a.name != "time"}
        self.assertEqual({name for name, box in said.items() if box == "blocks"}, blocks)
        self.assertLessEqual(set(gate_axes.GAP_OF.values()) | {"time", "peak_mb"}, set(said))

    def test_the_page_names_every_input(self):
        page = history.PAGE.read_text(encoding="utf-8")
        for c in ci_gate.CONDITIONS:
            self.assertIn(f"'{c.name}': '", page)


if __name__ == "__main__":
    unittest.main()
