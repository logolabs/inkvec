# Fabricate

The **Fabricate** tab turns a drawing into files a cutting machine can use: adhesive vinyl in one
colour or several, iron-on (heat-transfer) vinyl, print-then-cut stickers, stencils, pen and
scoring lines, and laser or CNC cuts with DXF and G-code. It works in real sizes, in millimetres or
inches, and checks the job before anything is cut: a gradient that has to become one vinyl, a
sliver too thin to weed, a job that does not fit the mat.

![The Fabricate tab: a unicorn in seven vinyl sheets at its real size, with what it is made of and how big it is on the right](../../studio/public/guide/img/fabricate-vinyl.webp)

Everything is recomputed on each change, in tens of milliseconds for most drawings, so the sheets
on the stage are always the ones that will be saved.

## Bringing a drawing in

- **What you traced** is there when you open the tab. Trace it again, or move a control in
  Vectorize, and the sheets follow.
- **Open…** takes any SVG file, and so does dropping one on the window while this tab is showing.
  **Use my trace** then goes back to the trace.

When a drawing arrives, the tab selects every colour except the page background, and, if there is
more than one, makes a sheet for each.

## What are you making?

The first choice sets everything else to what usually works for it:

| Kind | For | What it sets |
|---|---|---|
| **Vinyl decal** | Cricut, Silhouette, Brother | Filled shapes, one sheet per colour stacked with a 0.8 mm overlap, crosses to line them up, nothing narrower than 0.8 mm |
| **Iron-on** | Heat-transfer vinyl | As vinyl, but every sheet mirrored (it is cut face down), a 0.3 mm overlap (0.25 to 0.38 mm is the press-safe range), nothing narrower than 1 mm |
| **Sticker** | Print, then cut | The artwork with a contour 3 mm outside it |
| **Stencil** | Mylar or card, for paint or etching cream | One stencil per colour, 1.5 mm bridges, a 10 mm frame, nothing narrower than 1.5 mm |
| **Pen or score** | A pen, scoring or foil tool, plotter, or laser engraving lines | Each line drawn once down its middle, 0.4 mm tip, DXF saved too |
| **Laser or CNC** | Wood, acrylic, card | Hairline cuts with each sheet in its own colour, inner shapes cut first, parts grown for a 0.15 mm kerf, nothing narrower than 0.3 mm, DXF saved too |

Glitter, holographic and puff iron-on go on top of a stack only. Change anything you like
afterwards: **Reset** at the top of the card says how many settings you have moved, and puts them
back.

With more than one colour, vinyl, iron-on and laser ask how the colours become sheets:

| Choice | Makes |
|---|---|
| **Stacked** | One sheet per colour. Each reaches under the colours above it, so no gap can open between them. |
| **Side by side** | One sheet per colour, cut exactly and laid edge to edge. Thinner than stacked, but unforgiving to line up. |
| **One colour** | Everything selected, joined into one sheet of one material. |

A stencil asks the same question its own way. **One per colour** makes a stencil for each paint,
all in the same frame with crosses to line them up; **One for all** cuts the whole design out of a
single sheet. Pieces that would fall out, like the middle of an O, are held by thin bridges.

Under that are the numbers that matter for the kind: how far stacked colours overlap, how far a
sticker's cut is from the artwork (0 cuts along its edge, and the print then runs 1.5 mm past the
cut), a stencil's bridges and frame, the pen's tip, the laser's kerf.

## Size

**Width** and **Height** are those of the design itself, whatever page it was drawn on, without
crosses and borders. Type either; the other follows. **mm** and **in** switch every length on the
tab, including the ones in the findings.

**Copies** lays out as many as you need, 5 mm apart, in rows.

Below them, choose what it is cut on: a Cricut mat, a sheet, a laser's bed, or **My own size…**.
The job is laid out on it, turned whichever way holds more, and the tab says so if it does not
fit. **Fill it** makes the design as large as the mat and the number of copies allow. A Cricut
cuts to within a quarter inch of its mat's edge, so its 12 × 12 in mat has 11.5 × 11.5 in to cut.

## Colours

Each colour of the drawing, with its share of the design and a switch to cut it or leave it out.
Notes mark the *page* (the background, left out at first), a *gradient* and a *see-through*
colour. **Colours to cut in** is how many materials you will use. Lower it and the colours that matter
least are cut with the one most like them, which the list shows: first those that are nothing but
slivers, as damage in a JPEG leaves behind, then near twins, such as two blacks. Nothing is left
out, and no gap opens where they were.

**Stacked**, the list is the stack as you will see it, top sheet at the top, and the arrows
move a colour up or down. The largest colour starts at the bottom, which is how a traced logo's
colours stack in nearly every case.

## Fine-tuning

Folded away until you need it. What it shows depends on what you are making.

| Option | For | What it does |
|---|---|---|
| Parts narrower than *x* are too thin to hold | All but pen | The smallest width the material holds. Narrower parts are reported, and drawn in red. |
| Remove the thin parts | All but pen | Leaves those slivers and necks out of the sheets. |
| Crosses to line the sheets up | More than one sheet | The same crosses at the same place on every sheet. |
| Mirror | Vinyl, iron-on, laser | Flips every sheet, for iron-on, which is cut from the back. |
| A weeding border *x* outside | All but pen | A frame around each copy that makes weeding easier; 0 for none. |
| A router bit *x* across | All but pen | Adds a dogbone to every inside corner, so parts cut with a round bit seat square; 0 for none. |
| Lines up to *x* wide are drawn once | Pen | 0 for any width. Wider parts are drawn round their edge. |
| Cuts stay within *x* of the drawing | All | How closely the cuts follow the drawing. Default 0.05 mm. A larger value gives fewer segments. |
| A square to measure | All | A small square (20 mm, or 1 in) below the design. Measure it once it is cut: any other size means the cutter's program rescaled the file on import, which is the most common complaint about cutter files. |

## Files

Also folded. **Cut lines as** *filled shapes* is what Cricut Design Space and Silhouette Studio
expect; they cut around every shape. *Hairlines* is the laser and sign-cutter convention: only a
hairline is a cut, and each sheet keeps its colour so a laser program can give it its own
operation.

**Sizes written in** decides how the saved SVG says how big it is:

| Choice | Read correctly by |
|---|---|
| **Millimetres** | Most programs; exact by the SVG standard. The default. |
| **96 px/in** | Inkscape, LightBurn, Carbide Create, Fusion, and browsers |
| **72 px/in** | Cricut Design Space and Silhouette Studio |

If the program you use imports the file at the wrong size, choose the pixel rate it uses.

**Also a DXF** writes every sheet as a layer of closed polylines in millimetres, curves as true
arcs, for CAD, CNC and laser programs. Pen lines are open polylines.

### G-code

**Also G-code** writes a `.gcode` file for each sheet, since each is its own material, for GRBL
lasers and plotters: curves as G2/G3 arcs, holes and inner parts cut before the part around them,
millimetres, origin at the lower left of the job (marks and borders included). Jog the head to the
lower left of the material and zero it there. The sentence under the switch sets the feed (default
1000 mm/min), the power as GRBL's `S` value (default 1000, GRBL's usual maximum), and the number of
passes. The foot of the rail then says about how long the cutting takes, moves between cuts not
counted.

The file uses GRBL's laser mode (`M4`, power follows speed): turn it on with `$32=1` so the beam is
off between cuts. Test on scrap first: speed and power depend entirely on your machine and material.

## Before you cut

The line above **Save** is the verdict: *Ready to cut*, how many things to look at first, or what
makes the job impossible. Press it for the list. Each finding says which sheets have it and how
much; press a sheet to see it there. Where one change ends the trouble, there is a button for it.

| Finding | What to do |
|---|---|
| **It does not fit** | **Make it *x* wide**, cut fewer copies, or choose a larger mat. |
| **Parts that are too thin** | Make the design larger, or **Remove them**. |
| **Gaps that are too narrow** | The waste in them lifts the design when weeding. Make the design larger, or weed those spots by hand. |
| **Pieces that are easily lost** | Make the design larger, or accept losing them. |
| **Colours too small for a sheet** | **Cut in *N* colours** joins each to the colour most like it. |
| **Gradients become one colour**, **See-through colours become solid** | Choose a material close to the average, or leave the colour out. |
| **Left out of the cut** | The file holds something with no cut line, such as an image. Convert it to shapes first, or trace it. |
| **A great many pieces** | More than 5,000 cut paths in a sheet: Cricut Design Space is reported to refuse such files. Remove the thin parts, or raise the smallest width. |
| **More detail than cutters like** | More than 2,000 path segments in a sheet: cutter software gets slow. Let the cuts stray further from the drawing. |
| **Places the bit cannot enter** | Use a smaller bit, or make the design larger. |

Some findings are information rather than warnings: how many bridges hold a stencil together, how
many inside corners got dogbones, how many lines the pen draws once, and what the square is for.

Under the verdict are the number of sheets and pieces, how far the blade or beam travels, and the
size of the whole job.

## The stage

The strip at the bottom is what there is to look at:

- **Finished**: the piece as it will look, with its width and height, on white, kraft, denim, black
  or any other colour. It starts on the one it is seen best on.
- **Apart**: the sheets pulled apart in the order they go on. Drag to turn them.
- **Each sheet**, on its mat or on a grid of 10 mm or 1 in squares, with every cut line drawn.

Scroll to zoom in, drag to move, double-click to see all of it again. **Problems** draws the parts
that are too thin in red, the gaps that are too narrow in amber, and rings the loose specks.

![The same seven sheets pulled apart, each with its crosses](../../studio/public/guide/img/fabricate-apart.webp)

## Saving

**Save *N* sheets…** asks for a folder and writes:

- one SVG per sheet: `name-1-colour.svg`, `name-2-colour.svg` and so on, bottom sheet first (or
  `name-cut.svg` when there is only one);
- `name-all.svg`, every sheet in one file as separate groups, which cutter software turns into
  layers on import (often the only file you need);
- `name.dxf`, and a `.gcode` beside each sheet, if those switches are on.

**Copy** puts the sheet on screen (or all of them, in one file) on the clipboard, to paste into
Design Space, Silhouette Studio or LightBurn.

The [layered vinyl tutorial](tutorials/vinyl-htv.md) and the [laser tutorial](tutorials/laser.md)
take a drawing through this tab from start to finish.

## Studio Lite

**Download** saves the files where your browser keeps downloads, as one `.zip` when there are
several.
