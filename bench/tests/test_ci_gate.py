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

    def __call__(self, *args: str) -> tuple[int, str]:
        buf = io.StringIO()
        fake = lambda exe, cond, items, workers, *a, **k: (self.scores[cond.name], [])  # noqa: E731
        with patch.object(ci_gate, "score_condition", side_effect=fake), \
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
        self.assertEqual(len(re.findall(r"\bidentical\b", out)),
                         len(ci_gate.GATED_AXES) * len(ci_gate.CONDITIONS))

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

    def test_slower_tracer_fails_time_alone(self):
        # Same SVG bytes (so every score axis is identical), every trace 50 % slower.
        run = Run(self.tmp, {c.name: rows() for c in ci_gate.CONDITIONS})
        run("--write-baseline")
        run.scores["quality-512ss"] = rows(slow=1.5)
        code, out = run("--conditions", "quality-512ss")
        self.assertEqual(code, 1, out)
        self.assertIn("quality-512ss time: worse", out)
        self.assertRegex(out, r"quality-512ss\s+de00 .* identical")
        self.assertNotIn("de00: worse", out)

    def test_slower_machine_is_normalised_by_the_calibration(self):
        run = Run(self.tmp, {c.name: rows() for c in ci_gate.CONDITIONS})
        run("--write-baseline")
        run.scores["quality-512ss"] = rows(slow=1.5)
        run.timing = timing(1.5)       # the calibration slowed as much: the machine, not the build
        code, out = run("--conditions", "quality-512ss")
        self.assertEqual(code, 0, out)
        self.assertRegex(out, r"quality-512ss\s+time .* identical")

    def test_small_time_noise_passes(self):
        run = Run(self.tmp, {c.name: rows() for c in ci_gate.CONDITIONS})
        run("--write-baseline")
        noisy = rows()
        for n, r in enumerate(noisy.values()):
            r["time"] *= 1.1 if n % 2 else 0.95
        run.scores["quality-512ss"] = noisy
        code, out = run("--conditions", "quality-512ss")
        self.assertEqual(code, 0, out)

    def test_time_gain_never_tightens_the_baseline(self):
        run = Run(self.tmp, {c.name: rows() for c in ci_gate.CONDITIONS})
        run("--write-baseline")
        before = self.baseline_path().read_bytes()
        run.scores = {c.name: rows(slow=0.5) for c in ci_gate.CONDITIONS}
        code, out = run()
        self.assertEqual(code, 0, out)
        self.assertRegex(out, r"time .* better")
        self.assertEqual(self.baseline_path().read_bytes(), before)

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


if __name__ == "__main__":
    unittest.main()


def test_fast_conditions_get_the_wider_time_margin():
    m = dict(ci_gate.MARGINS)
    assert ci_gate.time_margin("fast-128ss", m, overridden=False) == ci_gate.FAST_TIME_MARGIN
    assert ci_gate.time_margin("quality-512ss", m, overridden=False) == m["time"]
    m["time"] = 0.1
    assert ci_gate.time_margin("fast-web", m, overridden=True) == 0.1
