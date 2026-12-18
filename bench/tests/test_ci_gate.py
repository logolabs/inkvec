"""The regression gate's control flow, with tracing replaced by synthetic scores: legacy
mode, writing a baseline, the paired verdicts, and the rule that a byte-identical icon
keeps the baseline's numbers. numpy only; no Rust build, no renders."""
from __future__ import annotations

import hashlib
import io
import json
import re
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ci_gate  # noqa: E402

ITEMS = [{"corpus": f, "stem": f"s{i}"} for f in ("lucide", "noto-emoji") for i in range(12)]


def rows(scale: float = 1.0, changed: tuple[str, ...] | None = None, slow: float = 1.0) -> dict:
    """Synthetic per-icon scores; icons in `changed` (default: all) get scaled values and a
    different SVG hash. Every icon's trace time is multiplied by `slow`."""
    out = {}
    for n, it in enumerate(ITEMS):
        k = f"{it['corpus']}/{it['stem']}"
        hit = changed is None or k in changed
        s = scale if hit else 1.0
        digest = hashlib.sha256(f"{k}-{s if hit else 1.0}".encode()).hexdigest()
        out[k] = {"corpus": it["corpus"], "de00": 0.1 * (1 + n % 5) * s, "turning": 0.04 * s,
                  "ratio": 1.2 * s, "self_res": 0.003, "geom": 0.02 * s, "geom_far": 0.001 * s,
                  "sha256": digest, "time": (0.5 + 0.25 * (n % 4)) * slow}
    return out


def timing(calibration_s: float = 1.0, threads: str = "1") -> dict:
    """A `calibrate` result: this machine's calibration pass took `calibration_s`."""
    return {"clock": "wall", "calibration_s": calibration_s,
            "calibration_per_worker_s": [calibration_s], "workers": 4, "tracer_threads": threads}


class Run:
    """ci_gate.main() with `score_condition` answering from `scores[condition]`."""

    def __init__(self, tmp: Path, scores: dict):
        self.tmp, self.scores = tmp, scores
        self.timing = timing()
        self.exe = tmp / "inkvec.exe"
        self.exe.write_bytes(b"fake")
        self.ref = tmp / "ref.exe"
        self.ref.write_bytes(b"fake")
        #: Paired timing's answer per condition: {key: (ref_s, cand_s)} and failures.
        self.slowdown = 1.0
        self.paired_calls = 0

    def paired(self, ref, exe, cond, items, reps, work):
        self.paired_calls += 1
        return {f"{it['corpus']}/{it['stem']}": (0.5 + 0.01 * n, (0.5 + 0.01 * n) * self.slowdown
                                                 * (1.02 if n % 2 else 0.99))
                for n, it in enumerate(items)}, []

    def __call__(self, *args: str) -> tuple[int, str]:
        buf = io.StringIO()
        fake = lambda exe, cond, items, workers, *a, **k: (self.scores[cond.name], [])  # noqa: E731
        with patch.object(ci_gate, "score_condition", side_effect=fake), \
                patch.object(ci_gate, "paired_times", side_effect=self.paired), \
                patch.object(ci_gate.svgeval, "load_sets", return_value={"screen": ITEMS}), \
                patch.object(ci_gate, "BASELINE", self.tmp / "legacy.json"), \
                patch.object(ci_gate, "BASELINE_DIR", self.tmp / "baselines"), \
                patch.object(ci_gate, "command_output", return_value=None), \
                patch.object(ci_gate, "calibrate", side_effect=lambda *a, **k: dict(self.timing)), \
                patch.dict(ci_gate.os.environ, {"CI": "", "GITHUB_STEP_SUMMARY": ""}), \
                patch.object(sys, "argv", ["ci_gate.py", "--exe", str(self.exe), *args]), \
                redirect_stdout(buf):
            ci_gate.os.environ.pop("GITHUB_ACTIONS", None)
            code = ci_gate.main()
        return code, buf.getvalue()


class GateFlowTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def baseline_path(self) -> Path:
        return self.tmp / "baselines" / f"{ci_gate.platform_tag()}.json"

    def test_platform_tag_shape(self):
        self.assertRegex(ci_gate.platform_tag(), r"^(linux|windows|macos|[a-z0-9]+)-[a-z0-9_]+$")
        self.assertNotIn("amd64", ci_gate.platform_tag())

    def test_pack_round_trip(self):
        r = rows()
        back = ci_gate.unpack_rows(json.loads(ci_gate.dumps({"icons": ci_gate.pack_rows(r)}))["icons"])
        self.assertEqual(set(back), set(r))
        for k in r:
            self.assertEqual(back[k]["corpus"], r[k]["corpus"])
            self.assertEqual(back[k]["sha256"], r[k]["sha256"][:ci_gate.SHA_CHARS])
            for ax in ci_gate.ROW_AXES:
                self.assertAlmostEqual(back[k][ax], r[k][ax], delta=abs(r[k][ax]) * 1e-8)

    def test_gaps_measure_distance_from_the_artist(self):
        cond = ci_gate.BY_NAME["quality-512ssop"]
        with patch.object(ci_gate, "artist_turning", return_value=10.0):
            near = ci_gate.with_gaps({"f/a": {"turning": 9.0 / 512, "ratio": 0.5}}, cond)["f/a"]
            far = ci_gate.with_gaps({"f/a": {"turning": 4.0 / 512, "ratio": 2.0}}, cond)["f/a"]
        self.assertAlmostEqual(near["turning_gap"], 1.0)
        self.assertAlmostEqual(far["turning_gap"], 6.0)
        # Half and twice the artist's parameters are equally far.
        self.assertAlmostEqual(near["ratio_gap"], far["ratio_gap"])

    def test_turning_toward_the_artist_is_not_a_regression(self):
        # A build whose traces turn MORE, but toward an artist who turns more still, passes;
        # the raw `turning` axis would have failed it.
        base = rows()
        cur = rows(1.0)
        for r in cur.values():
            r["turning"] *= 1.3
            r["sha256"] = "f" * 64
        with patch.object(ci_gate, "artist_turning", return_value=0.08 * 512):
            v = ci_gate.compare_condition(
                ci_gate.with_gaps(base, ci_gate.BY_NAME["quality-512ss"]),
                ci_gate.with_gaps(cur, ci_gate.BY_NAME["quality-512ss"]), ci_gate.MARGINS)
        self.assertTrue(v["turning_gap"][1].passed)
        self.assertGreater(v["turning"][0].rel, 0.25)  # raw turning rose 30 %
        self.assertNotIn("turning", ci_gate.GATED_AXES)

    def test_tier_sides_match_the_committed_rasters(self):
        from PIL import Image
        data = ci_gate.ROOT / "bench" / "data" / "corpus_raster"
        for tier, side in ci_gate.TIER_PX.items():
            ext = "jpg" if tier == "web" else "png"
            some = next(data.glob(f"lucide/{tier}/*.{ext}"), None)
            if some is None:
                self.skipTest("screen rasters not present")
            self.assertEqual(Image.open(some).size, (side, side), tier)

    def test_canvas_side_reads_the_longer_viewbox_side(self):
        self.assertEqual(ci_gate.canvas_side('<svg viewBox="0 0 24 36" width="10">'), 36.0)
        self.assertEqual(ci_gate.canvas_side('<svg width="128" height="64">'), 128.0)
        self.assertIsNone(ci_gate.canvas_side("<svg>"))

    def test_write_then_identical_build_passes(self):
        run = Run(self.tmp, {c.name: rows() for c in ci_gate.CONDITIONS})
        code, out = run("--write-baseline")
        self.assertEqual(code, 0, out)
        doc = json.loads(self.baseline_path().read_text(encoding="utf-8"))
        self.assertEqual(set(doc["conditions"]), {c.name for c in ci_gate.CONDITIONS})
        self.assertEqual(doc["scorer_version"], ci_gate.svgeval.SCORER_VERSION)
        code, out = run()
        self.assertEqual(code, 0, out)
        # Every gated axis of every condition reads "identical"; the others "reported".
        # Time is not gated without --time-ref.
        self.assertEqual(len(re.findall(r"\bidentical\b", out)),
                         len(ci_gate.SCORE_AXES) * len(ci_gate.CONDITIONS))

    def test_regression_fails_and_bypass_needs_a_reason(self):
        run = Run(self.tmp, {c.name: rows() for c in ci_gate.CONDITIONS})
        run("--write-baseline")
        run.scores["fast-512ss"] = rows(1.10)
        code, out = run()
        self.assertEqual(code, 1)
        self.assertIn("fast-512ss de00: worse", out)
        self.assertNotIn("quality-128ss de00: worse", out)
        self.assertEqual(run("--bypass-gate", "short")[0], 1)
        self.assertEqual(run("--bypass-gate", "user approved: intended trade-off")[0], 0)

    def test_byte_identical_icons_keep_the_baseline_numbers(self):
        run = Run(self.tmp, {c.name: rows() for c in ci_gate.CONDITIONS})
        run("--write-baseline")
        noisy = rows()
        for r in noisy.values():
            r["de00"] += 1e-9          # scorer float noise, same SVG bytes
        run.scores["quality-512ss"] = noisy
        code, out = run("--conditions", "quality-512ss")
        self.assertEqual(code, 0, out)
        self.assertRegex(out, r"quality-512ss\s+de00 .* identical")

    def test_gain_tightens_locally_but_never_with_no_tighten(self):
        run = Run(self.tmp, {c.name: rows() for c in ci_gate.CONDITIONS})
        run("--write-baseline")
        before = self.baseline_path().read_bytes()
        run.scores = {c.name: rows(0.9) for c in ci_gate.CONDITIONS}
        code, out = run("--no-tighten")
        self.assertEqual(code, 0, out)
        self.assertEqual(self.baseline_path().read_bytes(), before)
        code, out = run()
        self.assertEqual(code, 0, out)
        self.assertNotEqual(self.baseline_path().read_bytes(), before)

    def test_legacy_mode_uses_the_scalar_baseline(self):
        (self.tmp / "legacy.json").write_text(json.dumps(
            {"de00": 0.3, "turning": 0.04, "ratio": 1.2, "self_res": 0.003, "n": 24}), encoding="utf-8")
        run = Run(self.tmp, {c.name: rows() for c in ci_gate.CONDITIONS})
        code, out = run("--no-tighten", "--artifact-dir", str(self.tmp / "art"))
        self.assertEqual(code, 0, out)
        self.assertIn("legacy rule", out)
        self.assertTrue((self.tmp / "art" / f"{ci_gate.platform_tag()}.json").exists())
        run.scores["quality-128ss"] = rows(1.02)       # +2 % > the legacy 1 %
        code, out = run("--no-tighten")
        self.assertEqual(code, 1)
        self.assertIn("WORSE", out)

    def test_cross_session_slowdown_is_reported_not_gated(self):
        # Same SVG bytes, every trace 50 % slower than the baseline's recorded times: without
        # --time-ref that is machine drift as much as the build, so it is only reported.
        run = Run(self.tmp, {c.name: rows() for c in ci_gate.CONDITIONS})
        run("--write-baseline")
        run.scores["quality-512ss"] = rows(slow=1.5)
        code, out = run("--conditions", "quality-512ss")
        self.assertEqual(code, 0, out)
        self.assertRegex(out, r"quality-512ss\s+time .* reported")
        self.assertIn("--time-ref", out)
        self.assertEqual(run.paired_calls, 0)

    def test_paired_slower_tracer_fails_time_alone(self):
        run = Run(self.tmp, {c.name: rows() for c in ci_gate.CONDITIONS})
        run("--write-baseline")
        run.slowdown = 1.5
        code, out = run("--conditions", "quality-512ss", "--time-ref", str(run.ref))
        self.assertEqual(code, 1, out)
        self.assertIn("quality-512ss time: worse", out)
        self.assertRegex(out, r"quality-512ss\s+de00 .* identical")
        self.assertNotIn("de00: worse", out)

    def test_paired_equal_builds_pass_whatever_the_recorded_times(self):
        # The baseline's times say the run is 3x slower (a loaded machine); the paired
        # reference, timed in the same run, says the builds are equal: pass.
        run = Run(self.tmp, {c.name: rows() for c in ci_gate.CONDITIONS})
        run("--write-baseline")
        run.scores["quality-512ss"] = rows(slow=3.0)
        code, out = run("--conditions", "quality-512ss", "--time-ref", str(run.ref))
        self.assertEqual(code, 0, out)
        self.assertRegex(out, r"quality-512ss\s+time .* (non-inferior|within-noise)")
        self.assertIn("paired against the reference", out)

    def test_paired_fast_slowdown_within_the_fast_margin_passes(self):
        run = Run(self.tmp, {c.name: rows() for c in ci_gate.CONDITIONS})
        run("--write-baseline")
        run.slowdown = 1.30   # past the Quality margin (25 %), inside Fast's (40 %)
        code, out = run("--conditions", "quality-512ss,fast-512ss", "--time-ref", str(run.ref))
        self.assertEqual(code, 1, out)
        self.assertIn("quality-512ss time: worse", out)
        self.assertNotIn("fast-512ss time: worse", out)

    def test_time_conditions_limit_the_paired_timing(self):
        run = Run(self.tmp, {c.name: rows() for c in ci_gate.CONDITIONS})
        run("--write-baseline")
        run.slowdown = 1.5
        code, out = run("--conditions", "quality-512ss,fast-512ss", "--time-ref", str(run.ref),
                        "--time-conditions", "fast-512ss")
        self.assertEqual(code, 1, out)
        self.assertEqual(run.paired_calls, 1)
        self.assertIn("fast-512ss time: worse", out)
        self.assertRegex(out, r"quality-512ss\s+time .*--time-ref")
        code, _ = run("--conditions", "quality-512ss", "--time-ref", str(run.ref),
                      "--time-conditions", "fast-512ss")
        self.assertEqual(code, 2)

    def test_time_gain_never_tightens_the_baseline(self):
        run = Run(self.tmp, {c.name: rows() for c in ci_gate.CONDITIONS})
        run("--write-baseline")
        before = self.baseline_path().read_bytes()
        run.slowdown = 0.5
        code, out = run("--time-ref", str(run.ref))
        self.assertEqual(code, 0, out)
        self.assertRegex(out, r"time .* better")
        self.assertEqual(self.baseline_path().read_bytes(), before)

    def test_missing_time_ref_is_an_error(self):
        run = Run(self.tmp, {c.name: rows() for c in ci_gate.CONDITIONS})
        with self.assertRaises(SystemExit):
            with patch("sys.stderr", io.StringIO()):
                run("--time-ref", str(self.tmp / "nope.exe"))

    def test_baseline_without_times_is_not_gated_on_time(self):
        run = Run(self.tmp, {c.name: rows() for c in ci_gate.CONDITIONS})
        run("--write-baseline")
        doc = json.loads(self.baseline_path().read_text(encoding="utf-8"))
        doc.pop("timing")
        for c in doc["conditions"].values():
            c.pop("trace_s")
        self.baseline_path().write_text(json.dumps(doc), encoding="utf-8")
        run.scores["quality-512ss"] = rows(slow=3.0)
        code, out = run("--conditions", "quality-512ss")
        self.assertEqual(code, 0, out)
        self.assertIn("time not gated: the baseline holds no trace times", out)

    def test_thread_mode_mismatch_is_not_gated_on_time(self):
        run = Run(self.tmp, {c.name: rows() for c in ci_gate.CONDITIONS})
        run("--write-baseline")
        run.scores["quality-512ss"] = rows(slow=3.0)
        run.timing = timing(threads="all")
        code, out = run("--conditions", "quality-512ss")
        self.assertEqual(code, 0, out)
        self.assertIn("time not gated", out)

    def test_baseline_stores_times_apart_from_the_score_rows(self):
        run = Run(self.tmp, {c.name: rows() for c in ci_gate.CONDITIONS})
        run("--write-baseline")
        doc = json.loads(self.baseline_path().read_text(encoding="utf-8"))
        self.assertEqual(doc["timing"]["calibration_s"], 1.0)
        cond = doc["conditions"]["quality-512ss"]
        self.assertEqual(set(cond["trace_s"]), set(cond["icons"]))
        self.assertEqual(len(next(iter(cond["icons"].values()))), len(ci_gate.ROW_AXES) + 1)

    def test_stale_scorer_version_refuses_to_compare(self):
        run = Run(self.tmp, {c.name: rows() for c in ci_gate.CONDITIONS})
        run("--write-baseline")
        doc = json.loads(self.baseline_path().read_text(encoding="utf-8"))
        doc["scorer_version"] = -1
        self.baseline_path().write_text(json.dumps(doc), encoding="utf-8")
        code, out = run()
        self.assertEqual(code, 1)
        self.assertIn("not comparable", out)



class PairedTimeTests(unittest.TestCase):
    """The pure parts of --time-ref: sample, order, verdict. No tracer."""

    def test_fast_conditions_get_the_wider_time_margin(self):
        m = dict(ci_gate.MARGINS)
        self.assertEqual(ci_gate.time_margin("fast-128ss", m, overridden=False), ci_gate.FAST_TIME_MARGIN)
        self.assertEqual(ci_gate.time_margin("quality-512ss", m, overridden=False), m["time"])
        m["time"] = 0.1
        self.assertEqual(ci_gate.time_margin("fast-web", m, overridden=True), 0.1)

    def screen_like(self):
        sizes = {"noto-emoji": 43, "twemoji": 43, "lucide": 40, "material-icons": 40,
                 "simple-icons": 40, "openmoji": 35, "synthetic": 5}
        return [{"corpus": f, "stem": f"s{i:02d}"} for f, n in sizes.items() for i in range(n)]

    def test_sample_is_stratified_reproducible_and_keeps_small_families(self):
        items = self.screen_like()
        s = ci_gate.time_sample(items, 40)
        self.assertEqual(s, ci_gate.time_sample(list(reversed(items)), 40))
        fams = {}
        for it in s:
            fams[it["corpus"]] = fams.get(it["corpus"], 0) + 1
        self.assertEqual(set(fams), {it["corpus"] for it in items})
        self.assertEqual(fams["synthetic"], ci_gate.TIME_MIN_PER_FAMILY)
        self.assertTrue(38 <= len(s) <= 46, len(s))
        self.assertEqual(len(ci_gate.time_sample(items, 10_000)), len(items))

    def test_order_alternates_by_pass_and_icon(self):
        self.assertEqual([ci_gate.ref_first(0, r) for r in range(3)], [True, False, True])
        self.assertEqual([ci_gate.ref_first(1, r) for r in range(3)], [False, True, False])
        firsts = sum(ci_gate.ref_first(i, r) for i in range(40) for r in range(3))
        self.assertEqual(firsts, 60)

    def paired(self, factor, jitter=0.03):
        return {f"{f}/s{i}": (0.2 + 0.05 * i, (0.2 + 0.05 * i) * factor * (1 + jitter * ((i % 3) - 1)))
                for f in ("lucide", "twemoji", "openmoji") for i in range(12)}

    def test_equal_builds_pass_and_ratio_is_near_one(self):
        c, v = ci_gate.judge_paired_time(self.paired(1.0), 0.25)
        self.assertTrue(v.passed, v)
        self.assertAlmostEqual(1 + c.rel, 1.0, delta=0.02)
        self.assertLess(c.p025, 0.0)
        self.assertGreater(c.p975, 0.0)

    def test_slowdown_past_the_margin_fails(self):
        c, v = ci_gate.judge_paired_time(self.paired(1.5), 0.25)
        self.assertFalse(v.passed)
        self.assertEqual(v.label, "worse")
        self.assertAlmostEqual(1 + c.rel, 1.5, delta=0.05)

    def test_slowdown_under_the_margin_passes(self):
        c, v = ci_gate.judge_paired_time(self.paired(1.10), 0.25)
        self.assertTrue(v.passed)
        self.assertEqual(v.label, "non-inferior")

    def test_reported_only_never_fails(self):
        c, v = ci_gate.judge_paired_time(self.paired(3.0), 0.25)
        tv, note = ci_gate.reported_only((c, v), "time normalised")
        self.assertEqual(tv[1].label, "reported")
        self.assertTrue(tv[1].passed)
        self.assertFalse(ci_gate.is_gated("time", tv[1]))
        self.assertTrue(ci_gate.is_gated("time", v))
        self.assertIn("--time-ref", note)
        self.assertIsNone(ci_gate.reported_only(None, "x")[0])


if __name__ == "__main__":
    unittest.main()
