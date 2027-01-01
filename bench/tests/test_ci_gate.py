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
import gate_axes  # noqa: E402
import gate_report  # noqa: E402

ITEMS = [{"corpus": f, "stem": f"s{i}"} for f in ("lucide", "noto-emoji") for i in range(12)]


def rows(scale: float = 1.0, changed: tuple[str, ...] | None = None) -> dict:
    """Synthetic per-icon scores; icons in `changed` (default: all) get scaled values and a
    different SVG hash."""
    out = {}
    for n, it in enumerate(ITEMS):
        k = f"{it['corpus']}/{it['stem']}"
        hit = changed is None or k in changed
        s = scale if hit else 1.0
        digest = hashlib.sha256(f"{k}-{s if hit else 1.0}".encode()).hexdigest()
        out[k] = {"corpus": it["corpus"], "de00": 0.1 * (1 + n % 5) * s, "turning": 0.04 * s,
                  "ratio": 1.2 * s, "self_res": 0.003, "geom": 0.02 * s, "geom_far": 0.001 * s,
                  "steps": 0.4 * s, "holes": 0.1 * s, "colour_gap": 0.2 * s, "gradients": n % 3,
                  "colours": 4, "stops": 2 * (n % 3), "elements": 9, "bytes": 4000 + 100 * n,
                  "subpaths": 12, "flaws": 2.0 * s, "direction": 0.4 * s, "invented": 0.05 * s, "jagged": 0.01 * s,
                  "sha256": digest, "time": 0.5 + 0.25 * (n % 4), "time_ref": None,
                  "peak_mb": 20.0 + n}
    return out


class Run:
    """ci_gate.main() with `score_condition` answering from `scores[condition]`."""

    def __init__(self, tmp: Path, scores: dict | None = None):
        self.tmp = tmp
        self.scores = scores or {c.name: rows() for c in ci_gate.CONDITIONS}
        self.exe = tmp / "inkvec.exe"
        self.exe.write_bytes(b"new")
        self.ref = tmp / "ref.exe"
        self.ref.write_bytes(b"old")
        #: How much slower than the reference the build is, by family.
        self.slowdown = {"lucide": 1.0, "noto-emoji": 1.0}
        #: What failed to trace, and the conditions each build was asked to be timed on.
        self.failed: list[str] = []
        self.timed: list[str] = []

    def score(self, exe, cond, items, workers, base_rows=None, pool=None, ref=None, rescore=False):
        out = {k: dict(r) for k, r in self.scores[cond.name].items()}
        if exe == self.ref.resolve():
            out = rows()
        if ref is not None:
            self.timed.append(cond.name)
            for n, r in enumerate(out.values()):
                r["time_ref"] = r["time"] / self.slowdown[r["corpus"]] * (1.02 if n % 2 else 0.98)
        return ci_gate.with_gaps(out, cond.tier), self.failed

    def __call__(self, *args: str) -> tuple[int, str]:
        buf = io.StringIO()
        with patch.object(ci_gate, "score_condition", side_effect=self.score), \
                patch.object(ci_gate.svgeval, "load_sets", return_value={"screen": ITEMS}), \
                patch.object(ci_gate, "BASELINE", self.tmp / "legacy.json"), \
                patch.object(ci_gate, "BASELINE_DIR", self.tmp / "baselines"), \
                patch.object(ci_gate, "command_output", return_value=None), \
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

    def compared(self, base: dict, cur: dict, tier: str = "512ss") -> dict:
        return ci_gate.compare_condition(ci_gate.with_gaps(base, tier), ci_gate.with_gaps(cur, tier),
                                         ci_gate.MARGINS)

    def test_an_axis_the_baseline_does_not_hold_is_not_judged(self):
        held = ci_gate.ROW_AXES[:ci_gate.ROW_AXES.index("steps")]     # a baseline of before 2026-12-25
        old = {k: v[:len(held)] + v[-1:] for k, v in ci_gate.pack_rows(rows()).items()}
        base = ci_gate.unpack_rows(old)
        self.assertEqual(ci_gate.unrecorded(base), list(ci_gate.ROW_AXES[len(held):]))
        self.assertEqual({r["sha256"] for r in base.values()},
                         {r["sha256"][:ci_gate.SHA_CHARS] for r in rows().values()})
        v = self.compared(base, rows(1.5))
        self.assertFalse(v["de00"][1].passed)
        for ax in ("steps", "holes", "gradient_gap", "colour_gap", "flaws", "direction"):
            self.assertNotIn(ax, v)
        self.assertEqual(ci_gate.unrecorded(rows()), [])

    def test_an_axis_the_baseline_has_no_value_for_is_left_out_and_named(self):
        # `holes` of an opaque picture, in a baseline of before 2026-12-26.
        base, cur = rows(), rows(1.5)
        for r in base.values():
            r["holes"] = None
        v = self.compared(base, cur, "512ssop")
        self.assertNotIn("holes", v)
        self.assertIn("steps", v)
        self.assertNotIn("holes", ci_gate.summarise(base))
        self.assertEqual(ci_gate.unrecorded(base), ["holes"])

    def test_gaps_measure_distance_from_the_artist(self):
        theirs = {"turning": 10.0, "gradients": 4, "colours": 6, "stops": 8, "elements": 5,
                  "bytes": 1000, "subpaths": 7}
        def gaps(turning, ratio, gradients):
            with patch.object(gate_axes, "artist", return_value=theirs):
                return ci_gate.with_gaps({"f/a": {"turning": turning / 512, "ratio": ratio,
                                                  "gradients": gradients}}, "512ssop")["f/a"]
        near, far = gaps(9.0, 0.5, 2), gaps(4.0, 2.0, 8)
        self.assertAlmostEqual(near["turning_gap"], 1.0)
        self.assertAlmostEqual(far["turning_gap"], 6.0)
        # Half and twice the artist's numbers are equally far, and so are half and twice its
        # gradients; none at all is farther, and the artist's own count is no distance.
        self.assertAlmostEqual(near["ratio_gap"], far["ratio_gap"])
        self.assertAlmostEqual(near["gradient_gap"], far["gradient_gap"])
        self.assertGreater(gaps(9.0, 1.0, 0)["gradient_gap"], near["gradient_gap"])
        self.assertEqual(gaps(9.0, 1.0, 4)["gradient_gap"], 0.0)
        self.assertNotIn("stop_gap", near)      # a count the row does not hold

    def test_more_gradients_than_the_artist_drew_block(self):
        base, cur = rows(), rows()
        for r in cur.values():
            r["gradients"] = 3 * r["gradients"] + 1
            r["sha256"] = "f" * 64
        v = self.compared(base, cur)
        self.assertEqual([ax for ax, (_, d) in v.items() if not d.passed], ["gradient_gap"])

    def test_turning_toward_the_artist_is_not_a_regression(self):
        # A build whose traces turn MORE, but toward an artist who turns more still, passes;
        # the raw `turning` axis would have failed it.
        base = rows()
        cur = rows(1.0)
        for r in cur.values():
            r["turning"] *= 1.3
            r["sha256"] = "f" * 64
        theirs = dict(gate_axes.artist("f/a", 512), turning=0.08 * 512)
        with patch.object(gate_axes, "artist", return_value=theirs):
            v = self.compared(base, cur)
        self.assertTrue(v["turning_gap"][1].passed)
        self.assertGreater(v["turning"][0].rel, 0.25)  # raw turning rose 30 %
        self.assertNotIn("turning", ci_gate.MARGINS)

    def test_smoothness_is_judged_on_the_outlines_that_can_be_seen(self):
        # Twice as far from the artist's total turning is shown and does not block; outlines that
        # can be seen and run further off the artist's do.
        for ax, blocks in (("turning_gap", False), ("direction", True)):
            base, cur = rows(), rows()
            for r in cur.values():
                r["direction" if blocks else "turning"] *= 2.0
                r["sha256"] = "f" * 64
            v = self.compared(base, cur)
            self.assertGreater(v[ax][0].rel, 0.5)
            self.assertEqual([a for a, (_, d) in v.items() if not d.passed], [ax] if blocks else [])

    def test_a_large_share_of_nearly_nothing_does_not_block(self):
        axis = gate_axes.Axis("steps", "macro", 0.05, "", slack=0.1)
        with patch.object(ci_gate, "AXES", (axis,)):
            for before, after, passes in ((0.01, 0.05, True), (1.0, 1.05, True), (1.0, 1.4, False)):
                base, cur = rows(), rows(1.5)
                for side, value in ((base, before), (cur, after)):
                    for r in side.values():
                        r["steps"] = value
                self.assertEqual(self.compared(base, cur)["steps"][1].passed, passes, (before, after))

    def test_one_gradient_the_artist_did_not_draw_blocks(self):
        keys = [f"{f}/s{i}" for f in ("lucide", "material-icons", "noto-emoji", "openmoji",
                                      "simple-icons", "synthetic", "twemoji") for i in range(35)]
        def icons(false: int) -> dict:
            return {k: rows()["lucide/s0"] | {"corpus": k.split("/")[0], "gradients": int(n < false),
                                              "sha256": f"{n < false}".ljust(64, "0")}
                    for n, k in enumerate(keys)}
        theirs = dict(gate_axes.artist("f/a", 512), gradients=0)
        with patch.object(gate_axes, "artist", return_value=theirs):
            for before, after, passes in ((0, 1, False), (3, 3, True), (3, 4, False), (4, 3, True)):
                v = self.compared(icons(before), icons(after))["gradient_gap"][1]
                self.assertEqual(v.passed, passes, (before, after))

    def test_tier_sides_match_the_committed_rasters(self):
        from PIL import Image
        data = ci_gate.ROOT / "bench" / "data" / "corpus_raster"
        for tier, side in gate_axes.TIER_PX.items():
            ext = "jpg" if tier == "web" else "png"
            some = next(data.glob(f"lucide/{tier}/*.{ext}"), None)
            if some is None:
                self.skipTest("screen rasters not present")
            with Image.open(some) as im:
                self.assertEqual(im.size, (side, side), tier)

    def test_canvas_side_reads_the_longer_viewbox_side(self):
        self.assertEqual(gate_axes.canvas_side('<svg viewBox="0 0 24 36" width="10">'), 36.0)
        self.assertEqual(gate_axes.canvas_side('<svg width="128" height="64">'), 128.0)
        self.assertIsNone(gate_axes.canvas_side("<svg>"))

    def test_write_then_identical_build_passes(self):
        run = Run(self.tmp)
        code, out = run("--write-baseline")
        self.assertEqual(code, 0, out)
        doc = json.loads(self.baseline_path().read_text(encoding="utf-8"))
        self.assertEqual(set(doc["conditions"]), {c.name for c in ci_gate.CONDITIONS})
        self.assertEqual(doc["scorer_version"], ci_gate.svgeval.SCORER_VERSION)
        code, out = run()
        self.assertEqual(code, 0, out)
        # Every axis that blocks reads "identical" in every condition; the others are shown.
        # Time is not judged without --time-ref.
        self.assertEqual(len(re.findall(r"\bidentical\b", out)),
                         (len(ci_gate.MARGINS) - 1) * len(ci_gate.CONDITIONS))
        self.assertNotIn("WORSE", out)

    def test_recording_some_conditions_keeps_the_others(self):
        run = Run(self.tmp)
        self.assertEqual(run("--write-baseline")[0], 0)
        path = self.baseline_path()
        whole = json.loads(path.read_text(encoding="utf-8"))
        old = dict(whole, conditions={n: c for n, c in whole["conditions"].items()
                                      if not n.endswith("noise")})
        path.write_text(json.dumps(old), encoding="utf-8")
        # What the baseline does not hold is said to be so, and cannot fail.
        run.scores["quality-noise"] = rows(3.0)
        code, out = run("--no-tighten")
        self.assertEqual(code, 0, out)
        self.assertIn("quality-noise: not judged", out)
        # Recorded alone, it leaves every other row as it was, and is judged from then on.
        self.assertEqual(run("--write-baseline", "--conditions", "quality-noise")[0], 0)
        new = json.loads(path.read_text(encoding="utf-8"))
        self.assertIn("_provenance", new["conditions"].pop("quality-noise"))
        self.assertEqual(new, old)
        run.scores["quality-noise"] = rows(4.0)
        code, out = run()
        self.assertEqual(code, 1, out)
        self.assertIn("quality-noise de00: worse", out)

    def test_regression_fails_and_bypass_needs_a_reason(self):
        run = Run(self.tmp)
        run("--write-baseline")
        run.scores["fast-512ss"] = rows(1.10)
        code, out = run()
        self.assertEqual(code, 1)
        self.assertIn("fast-512ss de00: worse", out)
        self.assertNotIn("quality-128ss de00: worse", out)
        with self.assertRaises(SystemExit), patch("sys.stderr", io.StringIO()):
            run("--bypass-gate", "short")
        self.assertEqual(run("--bypass-gate", "user approved: intended trade-off")[0], 0)

    def test_one_spoilt_picture_fails_whatever_the_mean_says(self):
        run = Run(self.tmp)
        run("--write-baseline")
        k = next(iter(rows()))
        spoilt = rows(ci_gate.SPOILT_TIMES + 1.5, changed=(k,))
        for r in spoilt.values():                 # the rest got better by as much
            r["de00"] *= 1.0 if r["corpus"] == k.split("/")[0] and r is spoilt[k] else 0.7
            r["sha256"] = "e" * 64
        run.scores["quality-512ss"] = spoilt
        code, out = run("--no-tighten")
        self.assertEqual(code, 1)
        self.assertIn(f"quality-512ss, one picture spoilt: {k}", out)
        self.assertNotIn("quality-512ss de00: worse", out)
        # A picture that was nearly perfect may treble and still be nearly perfect.
        tiny, tripled = rows(), rows()
        tiny[k]["de00"], tripled[k]["de00"] = 0.002, 0.02
        self.assertEqual(ci_gate.spoilt(tiny, tripled), [])

    def test_one_cluttered_file_fails_whatever_the_mean_says(self):
        theirs = {"turning": 10.0, "gradients": 0, "colours": 4, "stops": 0, "elements": 2,
                  "bytes": 1000, "subpaths": 4}
        def named(before: dict, after: dict) -> list[str]:
            with patch.object(ci_gate, "artist", return_value=theirs):
                return ci_gate.cluttered({"f/a": before}, {"f/a": after}, "web")
        self.assertEqual(named({"gradients": 0, "subpaths": 5}, {"gradients": 0, "subpaths": 30}),
                         ["f/a: 5 -> 30 shapes, the artist's 4"])
        self.assertEqual(named({"gradients": 0, "subpaths": 5}, {"gradients": 8, "subpaths": 5}),
                         ["f/a: 0 -> 8 gradients, the artist's 0"])
        # A few more than the artist's, or hardly more than before: the set's numbers judge those.
        for before, after in (((0, 5), (2, 10)), ((30, 60), (40, 80))):
            pair = [dict(zip(("gradients", "subpaths"), n)) for n in (before, after)]
            self.assertEqual(named(*pair), [])
        # A baseline from before the counts names nothing.
        self.assertEqual(named({}, {"gradients": 8, "subpaths": 30}), [])

        run = Run(self.tmp)
        run("--write-baseline")
        k = next(iter(rows()))
        full = rows()
        full[k] = full[k] | {"subpaths": 4000, "sha256": "e" * 64}
        run.scores["quality-512ss"] = full
        code, out = run("--no-tighten")
        self.assertEqual(code, 1)
        self.assertIn(f"quality-512ss, one file cluttered: {k}: 12 -> 4000 shapes", out)

    def test_one_shredded_picture_fails_whatever_the_mean_says(self):
        before, after = rows(), rows()
        k = next(iter(before))
        after[k]["invented"] = before[k]["invented"] + ci_gate.SHRED_FROM - 0.01
        self.assertEqual(ci_gate.shredded(before, after), [])
        after[k]["invented"] += 0.02
        self.assertEqual([s.split()[0] for s in ci_gate.shredded(before, after)], [k])
        # Twice as much is needed too.
        before[k]["invented"], after[k]["invented"] = 0.5, 0.95
        self.assertEqual(ci_gate.shredded(before, after), [])
        before[k]["invented"], after[k]["invented"] = 0.05, 0.26
        # A baseline from before the measure names nothing.
        del before[k]["invented"]
        self.assertEqual(ci_gate.shredded(before, after), [])

        run = Run(self.tmp)
        run("--write-baseline")
        after[k]["sha256"] = "e" * 64
        run.scores["quality-512ss"] = after
        code, out = run("--no-tighten")
        self.assertEqual(code, 1)
        self.assertIn(f"quality-512ss, one picture shredded: {k} 0.05 -> 0.26", out)

    def test_an_icon_that_no_longer_traces_fails(self):
        run = Run(self.tmp)
        run("--write-baseline")
        run.failed = ["s3: exit 101: panicked"]
        code, out = run("--conditions", "fast-web")
        self.assertEqual(code, 1)
        self.assertIn("fast-web: not traced or not scored: s3: exit 101", out)

    def test_against_another_build_needs_no_baseline(self):
        run = Run(self.tmp)
        self.assertEqual(run("--against", str(run.ref), "--conditions", "quality-web")[0], 0)
        run.scores["quality-web"] = rows(1.2)
        code, out = run("--against", str(run.ref), "--conditions", "quality-web")
        self.assertEqual(code, 1)
        self.assertIn("quality-web geom: worse", out)
        self.assertFalse(self.baseline_path().exists())

    def test_byte_identical_icons_keep_the_baseline_numbers(self):
        run = Run(self.tmp)
        run("--write-baseline")
        noisy = rows()
        for r in noisy.values():
            r["de00"] += 1e-9          # scorer float noise, same SVG bytes
        run.scores["quality-512ss"] = noisy
        code, out = run("--conditions", "quality-512ss")
        self.assertEqual(code, 0, out)
        self.assertRegex(out, r"quality-512ss\s+de00 .* identical")

    def test_gain_tightens_locally_but_never_with_no_tighten(self):
        run = Run(self.tmp)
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
        run = Run(self.tmp)
        code, out = run("--no-tighten", "--artifact-dir", str(self.tmp / "art"))
        self.assertEqual(code, 0, out)
        self.assertIn("legacy rule", out)
        self.assertTrue((self.tmp / "art" / f"{ci_gate.platform_tag()}.json").exists())
        run.scores["quality-128ss"] = rows(1.02)       # +2 % > the legacy 1 %
        code, out = run("--no-tighten")
        self.assertEqual(code, 1)
        self.assertIn("WORSE", out)

    def test_without_a_reference_time_is_told_and_not_judged(self):
        run = Run(self.tmp)
        run("--write-baseline")
        code, out = run("--conditions", "quality-512ss")
        self.assertEqual((code, run.timed), (0, []))
        self.assertIn("s/icon, slowest", out)
        self.assertIn("most memory 43 MB", out)
        self.assertNotRegex(out, r"quality-512ss\s+time")

    def test_a_slower_tracer_fails_on_time_alone(self):
        run = Run(self.tmp)
        run("--write-baseline")
        run.slowdown = dict.fromkeys(run.slowdown, 1.4)
        code, out = run("--conditions", "quality-512ss", "--time-ref", str(run.ref))
        self.assertEqual(code, 1, out)
        self.assertIn("quality-512ss time: worse", out)
        self.assertRegex(out, r"quality-512ss\s+de00 .* identical")
        self.assertNotIn("de00: worse", out)
        self.assertNotIn("one family", out)           # each within twice the margin
        run.slowdown = dict.fromkeys(run.slowdown, 1.0)
        self.assertEqual(run("--conditions", "quality-512ss", "--time-ref", str(run.ref))[0], 0)

    def test_one_family_that_slows_fails_though_the_set_does_not(self):
        run = Run(self.tmp)
        run("--write-baseline")
        run.slowdown = {"lucide": 0.8, "noto-emoji": 1.7}       # the set: x1.17
        code, out = run("--conditions", "quality-512ss", "--time-ref", str(run.ref))
        self.assertEqual(code, 1, out)
        self.assertIn("quality-512ss time, one family: noto-emoji +70%", out)
        self.assertNotIn("quality-512ss time: worse", out)

    def test_fast_has_the_wider_time_margin(self):
        run = Run(self.tmp)
        run("--write-baseline")
        run.slowdown = dict.fromkeys(run.slowdown, 1.30)   # past Quality's 25 %, inside Fast's 40 %
        code, out = run("--conditions", "quality-512ss,fast-512ss", "--time-ref", str(run.ref))
        self.assertEqual(code, 1, out)
        self.assertIn("quality-512ss time: worse", out)
        self.assertNotIn("fast-512ss time: worse", out)

    def test_time_conditions_limit_the_timing(self):
        run = Run(self.tmp)
        run("--write-baseline")
        run.slowdown = dict.fromkeys(run.slowdown, 1.5)
        code, out = run("--conditions", "quality-512ss,fast-512ss", "--time-ref", str(run.ref),
                        "--time-conditions", "fast-512ss")
        self.assertEqual(code, 1, out)
        self.assertEqual(run.timed, ["fast-512ss"])
        self.assertIn("fast-512ss time: worse", out)
        with self.assertRaises(SystemExit), patch("sys.stderr", io.StringIO()):
            run("--conditions", "quality-512ss", "--time-ref", str(run.ref),
                "--time-conditions", "fast-512ss")

    def test_time_gain_never_tightens_the_baseline(self):
        run = Run(self.tmp)
        run("--write-baseline")
        before = self.baseline_path().read_bytes()
        run.slowdown = dict.fromkeys(run.slowdown, 0.5)
        code, out = run("--time-ref", str(run.ref))
        self.assertEqual(code, 0, out)
        self.assertRegex(out, r"time .* better")
        self.assertEqual(self.baseline_path().read_bytes(), before)

    def test_missing_builds_are_an_error(self):
        run = Run(self.tmp)
        for flag in ("--time-ref", "--against"):
            with self.assertRaises(SystemExit), patch("sys.stderr", io.StringIO()):
                run(flag, str(self.tmp / "nope.exe"))

    def test_a_build_timed_against_itself_is_pointed_out(self):
        # CI built the pull request's base into the candidate's folder, cargo took the one for
        # the other, and for a week the gate judged the base and timed it against itself.
        run = Run(self.tmp)
        run("--write-baseline")
        self.assertNotIn("are the same file", run("--time-ref", str(run.ref))[1])
        run.ref.write_bytes(run.exe.read_bytes())
        self.assertIn("are the same file", run("--time-ref", str(run.ref))[1])

    def test_a_baseline_row_is_every_score_and_the_hash(self):
        run = Run(self.tmp)
        run("--write-baseline")
        doc = json.loads(self.baseline_path().read_text(encoding="utf-8"))
        for row in doc["conditions"]["quality-512ss"]["icons"].values():
            self.assertEqual(len(row), len(ci_gate.ROW_AXES) + 1)

    def test_stale_scorer_version_refuses_to_compare(self):
        run = Run(self.tmp)
        run("--write-baseline")
        doc = json.loads(self.baseline_path().read_text(encoding="utf-8"))
        doc["scorer_version"] = -1
        self.baseline_path().write_text(json.dumps(doc), encoding="utf-8")
        with self.assertRaises(SystemExit) as stop:
            run()
        self.assertIn("not comparable", str(stop.exception))

    def test_margin_override_holds_for_every_condition(self):
        m = dict(ci_gate.MARGINS)
        self.assertEqual(ci_gate.time_margin("fast-128ss", m, overridden=False), ci_gate.FAST_TIME_MARGIN)
        self.assertEqual(ci_gate.time_margin("quality-512ss", m, overridden=False), m["time"])
        m["time"] = 0.1
        self.assertEqual(ci_gate.time_margin("fast-web", m, overridden=True), 0.1)


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.base = ci_gate.with_gaps(rows(), "512ss")

    def test_the_overview_says_what_moved_and_how_surely(self):
        cur = ci_gate.with_gaps(rows(1.5), "512ss")
        for k, r in cur.items():
            r["geom"] = self.base[k]["geom"] * 0.5
        verdicts = {"quality-512ss": ci_gate.compare_condition(self.base, cur, ci_gate.MARGINS)}
        head, (line,) = gate_report.overview(verdicts)
        told = dict(zip(head, line))
        self.assertEqual(told["colour"], "+50.0% WORSE")
        self.assertEqual(told["edges"], "-50.0% better")
        self.assertEqual(told["gradients"], "=")
        self.assertNotIn("time", head)
        same = {"quality-512ss": ci_gate.compare_condition(self.base, self.base, ci_gate.MARGINS)}
        self.assertEqual(set(gate_report.overview(same)[1][0][1:]), {"="})

    def test_a_family_that_got_worse_is_named_though_the_mean_did_not(self):
        cur = ci_gate.with_gaps(rows(), "512ss")
        for r in cur.values():
            r["geom"] *= 1.4 if r["corpus"] == "lucide" else 0.5
        self.assertEqual(gate_report.worst_families(self.base, cur, ["geom", "de00"]),
                         ["lucide edges +40%"])

    def test_the_icons_that_rose_most_come_first(self):
        cur = ci_gate.with_gaps(rows(), "512ss")
        cur["lucide/s3"]["de00"] += 0.2
        cur["noto-emoji/s1"]["de00"] += 0.3
        cur["lucide/s5"]["de00"] -= 0.05
        named = gate_report.worst_icons(self.base, cur)
        self.assertEqual([n.split()[0] for n in named], ["noto-emoji/s1", "lucide/s3"])

    def test_sizes_are_set_beside_the_artists(self):
        with patch.object(gate_report, "artist", return_value={"gradients": 1, "colours": 2, "stops": 3,
                                                               "elements": 4, "bytes": 1000,
                                                               "subpaths": 5}):
            head, (line,) = gate_report.sizes({"fast-web": self.base}, ci_gate.TIERS)
        told = dict(zip(head, line))
        self.assertEqual(told["gradients"], "24 / 24")
        self.assertEqual(told["colours"], "96 / 48")
        self.assertEqual(told["coordinates"], "x1.20")
        self.assertEqual(told["kB"], "124 / 24")

    def test_the_job_summary_holds_a_failure_first_and_every_number_last(self):
        cur = ci_gate.with_gaps(rows(1.5), "512ss")
        verdicts = {"quality-512ss": ci_gate.compare_condition(self.base, cur, ci_gate.MARGINS)}
        said = gate_report.summary(verdicts, {"quality-512ss": cur}, ci_gate.TIERS, ["it broke"],
                                   {"quality-512ss": ["a note"]})
        self.assertLess(said.index("**failed**"), said.index("it broke"))
        self.assertLess(said.index("it broke"), said.index("+50.0% WORSE"))
        self.assertLess(said.index("a note"), said.index("<details>"))
        self.assertIn("| quality-512ss | geom_far |", said)


if __name__ == "__main__":
    unittest.main()
