# Outline completer: integration notes

Redraws the hidden part of a covered shape's outline, so that a layered SVG keeps whole shapes
under the shapes that lie over them. Research code in this folder; nothing under `crates/` uses
it yet. Numbers and pictures: see the research notes of 2026-11-17 and the demo page.

## What ships

| Piece | File | Size |
|---|---|---|
| The model, one forward pass | `outline_completer/outline_completer.onnx` | 2.4 MB (0.54M parameters, float32); `outline_completer_fp16.onnx` is 1.3 MB and scores the same |
| Chooser between the rules and the model (sidecar pipeline only) | `outline_completer/chooser.json` | a few KB |
| Input building, reference | `outline_ship.py` (`features`, `room`) | about 60 lines of numpy |
| Rules and curve fitting, reference | `outline_clean.py` | about 450 lines of numpy |

No picture is read, no GPU is used, nothing is sampled. One shape costs about 5 ms for the
model on one CPU core; the reference cleaner is slower (tens of ms in Python) and is plain geometry.

## The contract

**In, per covered shape** (one closed loop; a shape seen as several pieces is first chained into
one loop, `outline1d_queries.chained_query`):

- `xy` [1024, 2]: the loop, evenly spaced along its length, in picture pixels. On a hidden
  stretch the points follow the cover's edge between the two junctions (or a straight line when
  the stretch joins two pieces).
- `flag` [1024]: 1 on a hidden stretch. A point is hidden when it lies within 0.75 px of a
  region that is over this shape.
- `t` [1024]: fraction along its hidden stretch (0 elsewhere).
- `chord` [1024, 2]: the straight line between the stretch's two junctions at fraction `t`
  (equal to `xy` elsewhere).
- `cover`: 48 x 48 bits, 1 where a region over this shape lies, in a square window centred on
  the loop's box and twice its size (`outline1d.cover_grid`).

**Model input** `points` float32 [1, 15, 1024], built by `outline_ship.features`: position and
direction in the loop's own frame (box scaled to -1..1), `flag`, `t`, `chord - position`, log of
the loop's length, how far the cover reaches either side of the outline (two ray casts on the
grid) with a known-flag, and three zeros.

**Model output** `offsets` float32 [1, 2, 1024]: `chord + offsets` at hidden points is the
redrawn outline, in the same frame.

**Out, after `outline_clean.clean_loop`:** per hidden stretch a short run of cubic Bezier curves
from junction to junction, and `outline_clean.loop_path` writes the whole loop as SVG path data.

## What the cleaner does, in order

1. **Ellipse.** The whole visible edge lies on one ellipse (least-squares conic, 0.45 px RMS):
   the hidden stretch is the rest of it. Taken outright when over half the ellipse shows,
   otherwise only if the model agrees to 4 % of the shape's size.
2. **Repeat.** The edge running into the cover and the edge coming out of it both match the
   edge either side of a stretch that shows elsewhere on the same outline (bending signature,
   then one rigid fit, turned or mirrored, to 1.2 % of the size): that stretch is copied in. It
   must lie under the cover.
3. **Corner.** Two straight edges run into the cover and would meet under it, and the model's
   answer agrees to 3 % of the stretch: they are continued to the corner.
4. **The model's answer,** pinned to its two junctions, de-jittered, split at corners, fitted
   with cubics (Schneider). If that takes more than six curves or zigzags, it is redrawn more
   loosely in three steps, then as one curve, then as one smooth join.

## The one rule that keeps the picture unchanged

The completed layer is `visible region ∪ (completed loop ∩ cover)`. Whatever the completer
draws outside the cover is cut away, so a layer never shows where it did not show before. The
sidecar pipeline (`amodal_inkvec.py`) does this and checks it by repainting the layers.

## What Inkvec has to supply

- Each region's outline and fill.
- Which regions lie over it. Today this comes from the order model (Depth Anything V2 Small
  fine-tune, right on 93 % of touching pairs). A T-junction rule alone is not enough (calls 53 %
  of pairs, right on 88 %; `order_rule_check.py`).

## Porting to Rust

- `outline_ship.py` is written to be read line by line: `frame`, `room`, `features`, one ONNX
  call, then `clean_loop`.
- The ONNX file has fixed position tables and standard operators (MatMul, Softmax, LayerNorm,
  Gelu, Reshape); it loads in ONNX Runtime and should load in Burn the way the restorer does.
- `outline_export_onnx.py <checkpoint> <out.onnx>` rebuilds the file and checks it against
  torch (largest difference about 1e-6).

## How to check a build

```
python outline_suite.py build suite.npz                      # 85 plain-shape scenes
python outline_suite.py build letters.npz --set letters      # capital letters under the same covers
python outline_ship.py outline_completer/outline_completer.onnx suite.npz answers.npz
python outline_suite.py score suite.npz answers.npz          # expect 0.987 overall
```

## Known limits

- **Real logos** (`outline_logo_test.py`, 662 covered shapes of 196 logos from a public CC0 collection, true shapes and order): 0.795 overlap, 0.676 with no completion, 0.745 with a straight line; 0.908 / 0.896 / 0.773 / 0.645 at 5-10 / 10-25 / 25-50 / 50-70 % hidden. Under 10 % hidden, doing nothing is better (0.928). About one shape in ten is made worse; the typical failure is a thin band stacked along its cover's edge that comes back as a blob. A best-of choice between no completion, straight line and the model would reach 0.822.
- **Lettering is weaker than plain shapes:** capital letters under plain covers score 0.908 (plain shapes 0.987). A letter whose top is under a bar is not recovered (0.78); the model does not know the alphabet. Runs with lettering in the training data (`glyph_scenes.py`) were started on 2026-11-17 and are not evaluated yet.
- **Counters.** A cover that crosses a letter's counter is handled as one outer loop. `outline1d_queries.loops_of` (`--loops`) makes one loop per outline and helps on synthetic letters (0.907 to 0.924) but hurts real traced drawings (0.725 to 0.702), so it is off by default.
- **More than half hidden:** the answer is a plain, clean shape, not the artist's (overlap 0.62 at 50 to 75 % hidden, 0.36 above).
- **Regions that differ from the artist's shapes** (merged or split by the trace) start the completion from the wrong shape; that costs about 6 points and a completer cannot repair it.
- **Order** must come from elsewhere (see above).
- The reference cleaner is Python and unoptimised (tens of ms per shape).
