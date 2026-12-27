# LogoLabs.Inkvec

Inkvec turns raster logos, icons and illustrations into compact, accurate SVG. This package
is the .NET binding: P/Invoke over the Rust tracer's C ABI (`inkvec_ffi`), no other
dependency on `net8.0` (on `netstandard2.0` it needs `System.Memory` for `Span<T>`). A PNG,
JPEG, WebP, GIF, BMP or TIFF (or raw RGBA pixels) in, an SVG string out. It runs the same
pipeline as the `inkvec` command line with the same defaults.

- A boundary sits where the anti-aliasing says it is, to a fraction of a pixel.
- A circle is written as `<circle>`, a smooth ramp as a real gradient.
- The number of coordinates is chosen by minimum description length, not a tolerance you
  have to guess.

Project page, method and benchmarks: <https://github.com/logolabs/inkvec>. Try it in the
browser: <https://huggingface.co/spaces/logolabs/inkvec>.

## Install

```sh
dotnet add package LogoLabs.Inkvec
```

Targets `netstandard2.0` (.NET Framework 4.6.1+, Mono, Unity, older .NET) and `net8.0`.
Native libraries ship in the package for `win-x64`, `win-arm64`, `linux-x64`,
`linux-arm64`, `osx-x64` and `osx-arm64`; a `PackageReference` in an SDK-style project picks
the right one for the build automatically.

## Use

```csharp
using LogoLabs.Inkvec;

var traced = Inkvec.TraceFile("logo.png", new InkvecOptions { Colors = 16 });
File.WriteAllText("logo.svg", traced.Svg);
Console.WriteLine($"{traced.Width}x{traced.Height}");
```

```csharp
// Bytes already in memory, a stream, or raw decoded pixels:
var traced = Inkvec.Trace(File.ReadAllBytes("logo.png"));
var traced2 = Inkvec.Trace(File.OpenRead("logo.png"));
var traced3 = Inkvec.TraceRgba(rgbaBytes, width, height, new InkvecOptions { NoBackground = true });
```

Every option is optional; a property left `null` on `InkvecOptions` takes the tracer's own
default (`Inkvec.Defaults`, as JSON). An unknown option, or a value of the wrong type or out
of range, is an `InvalidOptionsException` naming the option -- checked by the tracer itself,
not by this package, so an option added to Inkvec works here as soon as you pass its raw
JSON name (see the `string`-options overloads) even before `InkvecOptions` has been
regenerated for it.

```csharp
Inkvec.Trace(bytes, """{"colors": 16, "no_background": true}"""); // raw JSON, same effect
```

## API

```csharp
namespace LogoLabs.Inkvec;

public static class Inkvec
{
    public static Traced Trace(ReadOnlySpan<byte> image, InkvecOptions? options = null);
    public static Traced Trace(byte[] image, InkvecOptions? options = null);
    public static Traced Trace(ReadOnlySpan<byte> image, string? optionsJson);
    public static Traced Trace(byte[] image, string? optionsJson);
    public static Traced Trace(Stream stream, InkvecOptions? options = null);
    public static Traced TraceFile(string path, InkvecOptions? options = null);

    public static Traced TraceRgba(ReadOnlySpan<byte> rgba, int width, int height, InkvecOptions? options = null);
    public static Traced TraceRgba(byte[] rgba, int width, int height, InkvecOptions? options = null);
    public static Traced TraceRgba(ReadOnlySpan<byte> rgba, int width, int height, string? optionsJson);
    public static Traced TraceRgba(byte[] rgba, int width, int height, string? optionsJson);

    public static string Version { get; }
    public static string BuildTarget { get; }
    public static uint AbiVersion { get; }
    public static string OptionsSchema { get; }
    public static string Defaults { get; }
}

public sealed class Traced
{
    public string Svg { get; }
    public uint Width { get; }
    public uint Height { get; }
}

public abstract class InkvecException : Exception { }
public sealed class InvalidImageException : InkvecException { }
public sealed class InvalidOptionsException : InkvecException { }
public sealed class InkvecInternalException : InkvecException { }
```

- **`Trace`** traces an encoded image. **`TraceRgba`** traces straight (not premultiplied)
  RGBA8 pixels, row-major, `width * height * 4` bytes -- byte-identical to `Trace` on a PNG
  holding the same pixels.
- **`InkvecOptions`** (`InkvecOptions.generated.cs`) is generated from the tracer's own JSON
  Schema; see Options below. Its `ToJson()` is what crosses the C ABI.
- Every failure is an `InkvecException`: `InvalidImageException` (not a decodable image, or
  raw pixels that do not match the size given), `InvalidOptionsException` (an unknown
  option, wrong type or out-of-range value), or `InkvecInternalException` (the tracer
  itself failed; worth a bug report). The message is the native library's own wording.
- Every method may be called from any number of threads at once; there is no `async`
  surface because a trace is CPU-bound, not I/O -- wrap a call in `Task.Run` to keep it off
  a thread you care about.
- `Version`, `BuildTarget`, `AbiVersion`, `OptionsSchema` and `Defaults` read the running
  native library directly, so they can never drift from it.

The output is deterministic: the same input and options give the same bytes on one build
target, as long as `time_budget` is 0 (the default). See docs/BINDINGS.md, "Determinism",
for how that can differ across build targets. The cross-language contract fixtures
(`bindings/contract/` in the repository) pin those bytes; `test/LogoLabs.Inkvec.Tests`
checks every case against them.

## Options

Every option is optional. Names and meanings are the Rust library's (`inkvec::Options`);
`InkvecOptions` and this table are generated from its schema, and the tracer checks every
value -- an unknown name is an error, not a silent no-op.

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

## Limits

- The optional neural pre-passes of the command line -- the trained restorer (`--restore`)
  and the super-resolution pre-pass (`--sr`) -- are not in this package: they need model
  weights and an ML runtime. For heavily compressed input, clean it first or use the
  command line.
- Built for graphic artwork -- logos, icons, illustrations, diagrams. Photographs trace to a
  large number of flat regions.
- On `netstandard2.0`, a classic (non-SDK-style, or SDK-style without a `RuntimeIdentifier`)
  .NET Framework project may not copy the right `runtimes/<rid>/native/` asset to its output
  automatically; if `Inkvec.Version` throws a `DllNotFoundException`, copy the native
  library for your platform from the NuGet package's `runtimes/` folder next to your
  executable, or set `<RuntimeIdentifier>` in your project. `net8.0` SDK-style projects do
  not need this.

## Licence

Apache-2.0. See `LICENSE` and `NOTICE`.
