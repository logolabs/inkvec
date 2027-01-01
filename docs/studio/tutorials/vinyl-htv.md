# Tutorial: layered vinyl and iron-on

This tutorial takes a colour logo to cut files for a Cricut, Silhouette or Brother machine: one
sheet per colour, stacked so there are no gaps between colours, with marks to line the sheets up.
The same steps make iron-on (heat-transfer vinyl, HTV) for a T-shirt; the differences are in step 4.
About 15 minutes.

## 1. Trace with the cutter in mind

Open the logo in the **Vectorize** tab. Every colour in the drawing will become a sheet of vinyl,
so the palette decides the job:

- **Fewer colours means fewer sheets.** In the palette, accept the suggested colour groups, and set
  **Colours** to the number of vinyl colours you will actually use. See
  [the palette](../palette.md#colour-groups).
- **Vinyl is one flat colour.** A gradient is cut as its average colour. Turn on **Flat fills
  instead of gradients** (Tune, Colour) so the trace makes that choice where you can see it.
- **The background is not a sheet.** Fabricate leaves out the colour that covers the page. If the
  background is a colour you want cut, it can be switched back on later.

Check the trace in the viewer at 4× and 12×: slivers and specks you see here are pieces you will
have to weed.

## 2. Bring it into Fabricate

Switch to the **Fabricate** tab. Your trace is already there, with every colour but the background
selected and one sheet for each, **Stacked**.

(Any SVG works here too: **Open…**, or drop one on the window.)

## 3. Choose what it is, and the size

Under **What are you making?**, press **Vinyl decal**. It sets filled-shape cuts, a 0.8 mm overlap
between layers, crosses to line the sheets up, and a smallest width of 0.8 mm.

![Seven layers of adhesive vinyl at their real size](../../../studio/public/guide/img/fabricate-vinyl.webp)

Under **Size**, type the finished **Width**: 120 mm. The height follows. It is the width of the
design itself, without the crosses. Switch to **in** if you work in inches; every length on the tab
switches with it.

Choose your mat below it. For a set of decals, raise **Copies**: they are laid out in rows, and the
tab says so if they do not fit. **Fill it** makes them as large as the mat allows.

Open **Fine-tuning** and turn on **A square to measure**. It adds a 20 mm square (1 in) below the
design. Measure it after cutting: if it is any other size, the cutter's program rescaled the file
on import.

Open **Files** and set **Sizes written in** for your cutter's software: **72 px/in** for Cricut
Design Space and Silhouette Studio, **Millimetres** otherwise.

## 4. For iron-on: mirror, and a thinner overlap

Press **Iron-on** instead of Vinyl decal. It changes three things:

- **Mirror** is on: HTV is cut from the back, face down on the mat.
- The overlap is **0.3 mm**. Every layer of HTV is another pressing; 0.25 to 0.38 mm is the range
  that stays put without building up a ridge.
- The smallest width is **1 mm**: thin parts of HTV lift in the wash.

Glitter, holographic and puff HTV do not take another layer on top of them: put them at the top of
the stack (next step), or cut them as one colour on their own.

## 5. The colours and their order

![The colour list for iron-on, top sheet first](../../../studio/public/guide/img/fabricate-htv-rail.webp)

**Stacked**, the **Colours** list is the stack as you will see it, **top sheet first**. Each colour
reaches under the colours above it by the overlap, so the bottom one is the largest piece. The
largest colour of the drawing starts at the bottom, which suits most logos. Use the arrows to change
the order, and the switch at the left of a colour to leave it out, for example the colour of the
shirt itself.

Have fewer rolls of vinyl than the drawing has colours? Lower **Colours to cut in**: the colours
that matter least are cut with the one most like them, and nothing is left out.

At the bottom of the stage, **Finished** shows the piece as it will look; give it the colour of the
shirt with the dots above it. **Apart** pulls the sheets apart in the order they go on, and each
sheet has its own picture, with how many pieces it is cut in.

## 6. Fix what will go wrong

The line above **Save** says whether the job is ready. Press it for the list, and press a sheet in
it to see the trouble there: parts too thin to weed in red, waste gaps too narrow to weed in amber,
loose specks ringed. For each:

- **Parts that are too thin** will tear or not stick. Make the design larger, or press **Remove
  them**, which leaves those slivers out of the sheets.
- **Gaps that are too narrow**: the waste in them lifts the design when you weed. Make the design
  larger, or plan to weed those spots by hand.
- **Pieces that are easily lost**, smaller than a few square millimetres, stay behind on the
  transfer tape. Accept it, or go back to Vectorize and raise **Speckle floor** so they are not in
  the drawing.
- **A gradient** or **a see-through colour** is cut at its average colour, at full strength. Choose
  a vinyl close to it.
- **A great many pieces**, over 5,000 in a sheet: Cricut Design Space is reported to refuse such
  files. Remove the thin parts, or raise the smallest width.

Changing the size is usually the real fix: a detailed logo that is full of thin parts at 60 mm has
few of them at 120 mm. The findings update as you type.

## 7. Save and cut

Press **Save *N* sheets…** and choose a folder. For a logo called `mark` you get:

```
mark-1-c1cdd5.svg      bottom sheet
mark-2-60379a.svg
...
mark-all.svg           every sheet in one file, one group per sheet
```

In Cricut Design Space or Silhouette Studio, upload **`mark-all.svg`**: it arrives as one layer per
colour, already registered. The single-sheet files are there for software that wants one file per
cut. **Copy** puts the sheet on screen (or all of them) on the clipboard instead.

Cut the square first and measure it. Then cut each colour, weed, and stack the sheets
bottom first, lining up the registration crosses. For HTV, press each layer briefly and the top
layer fully, following the vinyl's instructions.

**Studio Lite:** Save downloads the files instead of asking for a folder.

## Other things this tab makes

- **One colour**: every selected colour joined into one sheet, for a single-colour decal.
- **Side by side**: colours cut exactly and laid edge to edge instead of stacked. Thinner, but hard
  to line up.
- **Sticker**: the artwork with a contour 3 mm around it, for print-then-cut.
- **Stencil**: the design cut out of a sheet for each colour, with bridges holding the middles of
  letters.

All of them are described in [Fabricate](../fabricate.md).
