# inkvec

Inkvec reads a PNG, JPEG, WebP, GIF, BMP or TIFF and writes an SVG whose geometry is decided by
the evidence in the pixels: boundaries where the anti-aliasing says they are, a `<circle>` where
there is a circle, real gradients for smooth ramps, and a coordinate count chosen by minimum
description length.

This crate is the stable library API: the whole pipeline behind the `inkvec` command line
(crate `inkvec-cli`), behind two functions and one options struct. The C library and the
Python package are built on it.

```toml
[dependencies]
inkvec = "0.1"
```

```rust
let png = std::fs::read("logo.png")?;

let mut opts = inkvec::Options::default();   // the command line's defaults
opts.colors = 16;
opts.no_background = true;

let traced = inkvec::trace(&png, &opts)?;
std::fs::write("logo.svg", &traced.svg)?;
println!("{}x{}", traced.width, traced.height);

// Raw straight-RGBA8 pixels, row-major: byte-identical to tracing the same pixels as a PNG.
let traced = inkvec::trace_rgba(&pixels, width, height, &opts)?;
```

`Options` is `#[non_exhaustive]`: start from `Options::default()` and assign fields, or parse a
JSON object with `Options::from_json`. Errors are `inkvec::Error`: `InvalidImage`,
`InvalidOptions` (unknown field, wrong type, out of range) and `Internal` (the pipeline failed or
panicked; panics never escape).

## Options

<!-- inkvec:options:begin -->
| Option | Type | Default | Range | Meaning |
|---|---|---|---|---|
| `precision` | number | `0.1` | > 0 | How far the drawing may stray from the measured edges for the sake of fewer coordinates, in pixels. At the default, 0.1, as far as the measurements themselves are in doubt; 0.05 follows them twice as closely with more coordinates, 0.2 half as closely with fewer. It does not set the digits written; coordinates are always written at 2 decimals. |
| `min_area` | number | `2.0` | > 0 | Discard features smaller than this area, in square pixels. |
| `colors` | integer | `64` | >= 1 and <= 4096 | Maximum palette size. |
| `merge` | number | `0.035` | >= 0 | OKLab distance below which two colours are treated as one ink. |
| `max_dim` | integer | `2048` | - | Inputs larger than this on their longer side, in pixels, are traced at this size and the SVG is written at the original size. Trace time grows with the pixel count. 0 means no cap. |
| `time_budget` | number | `0.0` | >= 0 | Advisory wall-clock budget, in seconds; 0 means none. Gradient-band merging stops at 60% of it and the boundary solve gets 25%; the output is still a correct trace, with more fills or a less polished outline. A nonzero budget makes the output depend on machine speed and load, so it is no longer reproducible. |
| `margin` | number | `0.0` | >= 0 | Transparent margin around the output, as a fraction of the larger side. The viewBox grows; the geometry does not move. |
| `no_background` | bool | `false` | - | Knock the background out: the face that covers the whole canvas is not painted, so the artwork sits on transparency. |
| `monochrome` | bool | `false` | - | Black artwork only: every colour that is not the background is painted pure black, and the background, with every hole it shows through such as the counters of letters, is white -- or transparent with no_background, which gives black artwork on transparency with real holes. The edges are the colour trace's own, so a light colour on white (yellow) is kept and no pale fringe is left around the black. The background is the colour covering most of the image border, or transparency when the border is transparent; on white-on-black art the white is the artwork and comes back black. Off by default. |
| `minify` | bool | `false` | - | No ids or groups, no trailing zeros. Same geometry, typically about a tenth smaller. |
| `editability` | bool | `false` | - | Spend parameters on structure an artist can edit: joins between curves made G1-smooth, handles snapped to the axes and to 45 degrees, handles of one curve made equal in length, nodes that nearly share a coordinate made to share it, and rings that are their own mirror image locked into exact mirrors. Every change is guarded to the fit's own tolerance -- 3 sigma of the source point plus half a pixel, or 1.5 px for a mirror lock -- so the picture stays within a fraction of a pixel of the default trace; the price measured on 25 icons is about 0.04 dE00. Off by default. |
| `native_alpha` | bool | `true` | - | Trace transparency natively: each ink is a colour and an opacity, and the transparent ground is an ink of its own, instead of the image being composited onto a matte first. Holes stay holes, white artwork on a transparent ground traces, glows and shadows stay translucent, and a fade is one gradient of colour and opacity. An opaque input traces the same either way. On by default, as on the command line (where the environment variable INKVEC_NATIVE_ALPHA=0 turns the default off); false composites onto a matte first, as releases up to 0.1.3 did. |
| `cutout` | bool | `false` | - | With native_alpha off, carry the input's transparency into the SVG: a face the source drew transparent becomes a hole, one drawn at a single opacity keeps it as fill-opacity, and white artwork on a transparent ground survives. Changes nothing for an opaque input, and nothing with native_alpha on (the default), which already carries the transparency out. |
| `content_units` | bool | `false` | - | Scale the fit tolerances with the raster, so a large, simple drawing gets the parameter count of a small one. Trades fidelity for parsimony: small squares can come back as circles and thin rings broken. |
| `harmonize` | bool | `true` | - | Shape harmonization (on by default): marks that repeat across the drawing are redrawn from one consensus geometry per cluster, which saves parameters. A mark takes the consensus only where that stays within 0.1 px of the boundary traced for it and costs fewer parameters; a face another face is drawn against, and a fitted circle or rounded rectangle, is never moved. Set it to false to skip the pass. |
| `harmonize_threshold` | number | `0.92` | >= 0 and <= 1 | Shape-equivalence threshold for harmonization: the outline similarity (IoU after affine normalisation) above which two marks count as the same shape. |
| `mode` | string | `"quality"` | - | Which engine traces the image. "quality" (the default) is the full engine: the best fidelity and the fewest parameters, at about half a second for a 512 px logo. "fast" is a Potrace-class fit on the same palette, planar map and emitter, with a one-pass gradient check in place of gradient recovery: several times faster (tens of milliseconds at 512 px), a little less faithful, with somewhat more parameters. Options that only steer quality stages (precision, content_units, harmonize, harmonize_threshold, time_budget) are ignored in fast mode. "balanced" (opt-in) is fast plus eight iterations of quality's boundary solve and a fit with tolerances a quarter finer: in between the two in fidelity and time, on rasters up to 1024 px on the longer side; a larger raster is traced exactly as in fast mode. It ignores the same options as fast. |
| `hypotheses` | bool | `false` | - | Also trace three structural alternatives -- blend absorption off, a matte instead of native alpha, and a merge distance of 0.020 -- and keep the trace whose render explains the input in the fewest nats (its squared error at the input's resolution against the best one's, plus a price per parameter). Quality colour mode only; up to four traces, about 3.6 times the trace time at 512 px. Measured on the 246-icon screen set: 6 % closer to the artist's file at 128 px, 1 % at 512 px (9 % on the hardest tenth). Off by default. |
| `detect_strokes` | bool | `true` | - | Detect the faces of the colour trace that were drawn as strokes -- a centreline and one width, with round or butt caps and round or miter joins -- and write each as a stroked path (fill none, one stroke-width) where that describes the face's measured boundary in fewer numbers than its filled outline, at a fit as good within the measurement noise. Line icons come back at about the artist's own parameter count, and a ring on a plain page as one stroke over the page rather than two discs. Quality mode only; on by default. |
| `merge_colors` | string | `""` | - | Colour groups: fills to draw as one, so the shapes between them join rather than being recoloured. Empty (the default) changes nothing. Groups are separated by ';' and members by ','; a member is a colour '#rrggbb' as it appears in a trace of the same image, or a gradient written as its stop colours joined by '>'. An optional '=' says what the group becomes: '=#rrggbb' a flat colour, '=@n' its n-th member (1-based; a gradient there is refitted over the whole group); without it, the member covering the most of the image. Example: '#c0392b,#e74c3c;#f00>#00f,#0a0=@1'. A group costs one extra trace. |
<!-- inkvec:options:end -->

The same table, as JSON Schema, is `inkvec::options_schema_json()` and the committed
`bindings/options.schema.json` every language binding is generated from.

### Shape harmonization (on by default)

Marks that repeat across the drawing -- a run of identical tabs, segmented rings, tiled glyphs
-- are matched by affine-normalised outline similarity and redrawn from one consensus geometry
per cluster, which saves parameters. Each mark is held to its own evidence: it takes the
consensus only where that lands within 0.1 px of the boundary traced for it and costs fewer
parameters, and a face another face is drawn against, or a fitted circle or rounded rectangle,
is never moved. On the 246-icon screen set it changes 2 icons, both cheaper and neither worse.
(Releases up to 0.1.3 had no such guard; there it raised mean dE00 from 0.151 to 0.299.) To skip the pass, set `opts.harmonize = false`.

## Guarantees

* **Deterministic**: same input and options, byte-identical SVG, whatever the thread count --
  as long as `time_budget` is 0 (the default) and no `INKVEC_*` research environment variable
  is set. That holds per build target (`inkvec::build_target()`): the platform maths library
  can make another target write the same drawing slightly differently.
* **Thread-safe**: call from any number of threads; the pipeline runs on rayon's global pool.
* **No I/O**: nothing is read, written, spawned or printed.

## Not included

The command line's optional neural pre-passes -- the trained restorer (`--restore`) and the
super-resolution pre-pass (`--sr`) -- need model weights, an ML runtime or an external process,
and are not part of this API.

## Licence

Apache-2.0. <https://github.com/logolabs/inkvec>
