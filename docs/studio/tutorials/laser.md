# Tutorial: laser cutting, DXF and G-code

This tutorial turns a logo into files for a laser cutter or a CNC router: hairline cut paths in
real millimetres, compensated for the width of the cut, as an SVG for LightBurn, a DXF for CAD and
CAM programs, and G-code for a GRBL machine. About 15 minutes, plus a test cut.

## 1. Trace it, or bring an SVG

Trace the logo in **Vectorize** as usual (see [Getting started](../getting-started.md)), then open
**Fabricate**: your trace is already there. Or open any SVG there with **Open…**.

For cutting, fewer and simpler outlines are better: every outline is a path the head has to
follow. Accept the palette's colour-group suggestions, and consider the *Fewer paths* preset
before you bring the trace over.

## 2. Choose "Laser or CNC"

Under **What are you making?**, press **Laser or CNC**. It sets:

- **Side by side**: one sheet per colour, cut exactly, nothing stacked;
- **Hairlines**: only a hairline is a cut, and each sheet keeps its colour so a laser program can
  give each colour its own operation (LightBurn reads the colours as layers);
- a **kerf** of 0.15 mm, inner shapes cut before the parts around them;
- a smallest width of 0.3 mm, no registration crosses;
- **Also a DXF** on.

![The choices for a laser: what is being made, the kerf, the size and the bed](../../../studio/public/guide/img/fabricate-laser-rail.webp)

To cut one outline from one sheet of material rather than one sheet per colour, choose **One
colour**: everything selected is joined into a single cut.

To *engrave* lines rather than cut shapes (a pen, a scoring tool, or a laser line along the middle
of each stroke), choose **Pen or score** instead: each line is followed once, down its centre.

## 3. Set the size, the bed, and the units the file states

Type the finished **Width** under **Size**, and choose your laser's bed below it, or **My own
size…**. Raise **Copies** to fill a sheet of material with parts. Then open **Files** and set
**Sizes written in**:

- **96 px/in** for LightBurn, Inkscape, Carbide Create and Fusion, which read a bare pixel size at
  96 per inch;
- **Millimetres** for everything else.

The DXF and the G-code are always in millimetres, whatever this says.

For the first cut, open **Fine-tuning** and turn on **A square to measure**: a 20 mm square below
the design.

## 4. Measure and set the kerf

The beam (or the bit) removes a strip of material as wide as the kerf. Without compensation every
part comes out smaller than drawn by that much, and every hole larger. The tab grows each part by half the kerf, so it comes out at the drawn size.

Typical kerfs: a CO₂ laser 0.1 to 0.2 mm, a diode laser 0.15 to 0.3 mm. Yours depends on the
machine, the lens, the focus and the material, so measure it:

1. Cut the square with the kerf set to 0.
2. Measure the square with calipers. The kerf is `20 mm − measured size`.
3. Type it into *The cut burns away* **x** *(kerf)*.

## 5. For a router: dogbones and the bit

A round router bit cannot cut a sharp inside corner, so parts meant to fit into each other will not
seat. Under **Fine-tuning**, type the bit's diameter into *A router bit* **x** *across*: every inside corner gets a
dogbone, a small round relief, so parts seat square. If some holes or gaps are narrower than the
bit, the line above **Save** says so: the bit cannot get into them.

Leave it at 0 for a laser.

## 6. Check before you cut

The line above **Save** says whether the job is ready. Press it for what will cause trouble: a job
larger than the bed, parts narrower than the smallest width, more than 2,000 path segments (slow in
most programs; raise *Cuts stay within* **x** *of the drawing* to lower it), gaps the bit cannot
enter. Press a sheet in the list to see the trouble on it.

## 7. G-code for a GRBL machine

For a diode laser or a pen plotter running GRBL, open **Files**, turn on **Also G-code** and
set the sentence under it: *Cut at* **1000** *mm/min, power S* **1000**, **1** *pass*.

- **Speed and power** depend entirely on your machine and material. Start from the material's
  recommended settings, and test on scrap. `S` is in GRBL's power units; `S1000` is full power with
  GRBL's default `$30=1000`.
- **Passes**: thick material needs several passes at a speed that cuts cleanly.
- The file uses **laser mode**. Set `$32=1` on the controller once, so the beam is off during moves
  between cuts; under laser mode, power follows speed (`M4`), so corners do not burn.
- **Origin**: the lower left of the job, marks and borders included, in millimetres. Jog the head
  to the lower-left corner of the material and zero it there before running the file.
- Curves are written as arcs (`G2`/`G3`), and holes and inner parts are cut before the part around
  them, so a part never shifts before its holes are cut.

Always run the file first with the laser at low power (or off, with a pointer), to check the
position and the size.

## 8. Save

Press **Save *N* sheets…** and choose a folder. You get one SVG per colour, `name-all.svg` with
every colour as its own group, `name.dxf` and, if on, a `.gcode` beside each sheet.

- **LightBurn**: import `name-all.svg` (or the DXF). Each colour arrives as its own layer; set a
  cut operation per layer.
- **CAD and CAM programs** (Fusion, FreeCAD, VCarve, Carbide Create): import `name.dxf`. It is R12
  DXF, the version every program reads, one layer per colour, closed polylines in millimetres,
  curves as true arcs, which CAM turns into `G2`/`G3` moves.
- **GRBL**: send each sheet's `.gcode` with your usual sender, on its own material.

**Studio Lite:** Save downloads the files.

## Engraving lines with "Pen or score"

With **Pen or score**, every line in the drawing is followed once, along its centre, rather than
around both of its edges. *The tip draws* **x** *wide* sets the tip (the finished view shows the
line it will leave). Under **Fine-tuning**, *Lines up to* **x** *wide are drawn once* says which
lines count as lines (0 for any width); wider parts are drawn round their edge. The DXF has lines as
open polylines and outlines as closed ones. G-code works as above.
