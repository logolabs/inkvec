# Changelog

All notable changes to Inkvec are documented in this file. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); this project uses
[Semantic Versioning](https://semver.org/) once it reaches 1.0 (before that, the library
API in particular should be treated as unstable release to release).

## [Unreleased]

## [0.4.0] - 2027-01-01

A new engine for Quality mode, a redesigned Studio, and a Fabricate rebuilt from the cut up.

- **About 80 % fewer visible flaws** than 0.3.6 on the benchmark's 246 icons. Every outline is now drawn from how much of each pixel a shape covers, and the finished drawing is fitted to the picture once more.
- **JPEGs, shading and noise** come back as the artist drew them far more often: fewer invented colours, gradients in place of flat strips, and a Fast mode that keeps its colours on noisy pictures.
- **Studio** gives the result the whole window, with a loupe that shows the pixels and the vector at the same spot.
- **Fabricate** shows the finished piece at its real size, lays out copies on a mat, limits the number of colours to cut, and says in one line whether the job is ready.

Known limits: Quality takes about 20 % longer than 0.3.6 on JPEGs, and more on shaded emoji. Very faint shading in a noisy picture can still come back in flat strips.

### Added

- **Fabricate shows the piece you are making.** It opens on your trace, at its real size with its width and height drawn beside it, on white, kraft, denim, black or any colour. The sheets can be pulled apart in the order they go on and turned with the pointer, and each is shown on its mat.
- **Fabricate: copies on a mat.** Ask for twelve stickers and a 12 inch mat, and they are laid out in rows on it. If they do not fit, it says how large they may be.
- **Fabricate: cut in as many colours as you have vinyl.** Ask for four, and the colours that matter least are cut with the one most like them, first those that are nothing but slivers. The fox from a badly saved JPEG came to ten sheets, half of them specks of damage. One click makes it six, and asked for four it is the four the artist used.
- **Fabricate: one stencil per colour,** all in the same frame with crosses to line them up, so a logo in three colours can be painted in three. One stencil for all of them is still a choice.
- **Fabricate: a G-code file per sheet,** since each sheet is its own material and its own job, with the length of its cuts.
- **Studio: a loupe that shows what you gained.** Point at the drawing and a lens follows, the source's pixels on its left half and the vector at the same spot on its right, about six times closer than the view. A new picture's first drawing is swept in from the left, once (not with reduced motion).
- **The front page shows the new engine beside 0.3.6.** Four pictures with a divider to drag across, and the gallery and the tables hold 0.3.6 as well, on the same 92 rasters. Inkvec has the lowest colour difference on 91 of them; on the 50 brand logos its mean went from 0.033 to 0.015. It writes more numbers there, 0.90 of what the artists wrote where 0.3.6 had 0.68.
- **Studio: a new start.** The welcome has the window to itself, with a small icon and its real trace side by side under the pointer. The samples are redrawn, and a JPEG saved badly twice joins them.

- **An optional small network for very small pictures: `--subpixel-net`.** In a pixel that shows two colours, it says which lies where, such as in the gaps between fingers. It has 35,872 weights (37 kB, built in) and cannot add a colour or a shape: how much of each colour a pixel holds stays what the picture shows. On icons it was not trained on, 3-7 % fewer visible flaws at 48 and 64 px; at 128 px it brings back outlines and adds about as many false ones, so it is off by default.
- **Outlines are drawn from areas, not through points** (Quality, `crates/inkvec-invert`). A pixel says how much of it a shape covers. The curve fitter used to see points made from that, could put a joint only on such a point, and had to be told how far each might be off. The new core reads the areas themselves, each with its own doubt, and looks for the drawing with the least cost: how rarely artists draw such a piece, counted, plus how badly it explains the areas, measured. On the 656 pictures it was judged by, the typical error against the artist's file at 1,024 px fell by about 12 %, 212 drawings came closer and 26 went further away, with fewer coordinates on most sets. What must hold for it is proved in Lean and used as tests (`docs/algorithm/17-areas-to-curves.md`). The point fitter is still here: it draws in Fast mode, wherever there are no areas to read, and everywhere with `INKVEC_AREAS=0`.
- **What a resize or a JPEG did to a picture is taken out before it is traced** (Quality). Scaling a picture down, or saving it as a JPEG, leaves a halo and a haze along every edge, and the tracer drew them. Inkvec now finds out which filter or which codec settings made the picture, traces it quickly, does the same to that trace, and takes the difference it sees out of the picture. Where the quick trace is wrong about a detail, nothing is made up. `--no-undo` traces the picture as it came.
- **The finished drawing is refitted to the pixels** (Quality). Every stage fitted the one before it, and nothing compared the finished curves with the image. Now all of a drawing's numbers move together to where its exact rendering is closest to the pixels: same segments, same joins, same count. A move is kept part by part, only where the picture as written got closer and nothing newly crosses. On the gate's 246 icons: colour error 25 % lower at 128 px (175 icons better, 4 worse) and 10 % lower at 512 px (169 better, 18 worse), outlines 13 % and 7 % closer to the artist's, for 2.0 to 2.6 % more time. On a JPEG it runs once the codec's marks have been taken out, and not on one where that cannot be done. `INKVEC_REFIT=0` turns it off. See `docs/algorithm/16-refit.md`.
- **Then its pieces may change too** (Quality). The refit cannot choose other curves. Now stretches of one to three pieces are fitted again, finer where the drawing misses the image and coarser where it does not, moved to the pixels, and kept only if the picture as written comes closer by more than the numbers and the turning cost. On the gate's 246 icons, against the refit alone: colour error −19.0 % at 128 px (153 icons better, 4 worse) and −10.9 % at 512 px (150 better, 17 worse), with +1.3 % and +0.3 % numbers and outlines closer to the artist's in turning, for 13 to 17 % more time. `INKVEC_PIECES=0` turns it off.

- **Shapes are whole more often, in the paint order that allows it** (Quality). A shape partly under another is drawn whole behind it when that is cheaper. Two things stood in the way: one stretch of outline that nothing could replace refused the whole shape, and of two neighbours the larger was always painted first, which decides which of them gets to be whole. Now such a stretch stays as it was and the others are replaced, and neighbours are exchanged in the paint order while the drawing gets cheaper; the page stays at the bottom. The numbers saved are spent on accuracy. On the gate's 246 icons, against the version before: distance from the artist's smoothness −10 % at 128 px, −11 % at 512 px and −6 % on JPEGs (Noto emoji −17 to −25 %), colour error −5.9 %, −2.5 % and −0.1 %, as many numbers (4.5 % fewer on JPEGs). On opaque 512 px images colour error falls 2.5 % and smoothness does not change measurably. About 2 % more work per trace. `INKVEC_PAINT_ORDER=0` keeps the old order.
- **A colour with a line round it is one shape under a line** (Quality). It came out as a black shape with the colour on top, or as a colour that stopped just inside its line. Now the line is a stroke wherever the picture uses the same pen more than once, and the colour under it reaches the middle of the line, where the artist's own shape ends. A single ring stays two shapes: a disc on a disc has the same pixels. On 120 OpenMoji icons that nothing was tuned on, 124 of 630 partly covered shapes now come back whole, where 75 did; on 120 Twemoji icons 90 of 534 (88), and on 120 Devicon logos 46 of 162, as before.
- **Shading comes back the way the artist made it** (Quality). A fill was one gradient, built by joining whole colour bands. Artists lay several fading highlights over one shape: most of Noto's hair is made so, and the peach. Such a shape came back in flat strips with a step between them, or in several gradients with jagged borders nobody drew. Now it is one shape: its colour or gradient, and over it as many see-through layers as the picture pays for, all solved together and clipped by the one outline (the peach, at 128 px: 7 elements where 0.3.6 wrote 10 with visible steps, and as many coordinates as the artist). Pieces of one gradient, cut in two by an arm or a buckle, share one definition. A steep rim belongs to the shading inside it (the devil's face, `noto-emoji/emoji_u1f608`, had jagged flat strips around it and is one gradient again), but a ramp as short as an edge is an edge and no gradient. Each gradient's colours are solved on all of its pixels, and where it is level they are the artist's exactly. On the 29 gate icons whose files have gradients, with everything on this list against 0.3.6: false steps inside the shading −70 % at 512 px and −64 % at 128 px, colour error −27 % and −36 %, and 246 gradients at 512 px where 0.3.6 wrote 332 and the artists 242. The 217 others get none at 128 and 512 px. The 29 take 5 to 10 % less time as PNGs and 18 % less as JPEGs.
- **A JPEG comes back in the artist's colours** (Quality). A codec moves every colour by a little, and most of all beside an edge, and those shades were taken for inks. Now a colour that lies flat out of the codec's reach is known beyond doubt, the palette takes those first, and a region takes the nearest of them that its best pixels allow. On the gate's 217 flat icons as JPEGs, against 0.3.6: 717 colours instead of 1,064 where the artists used 637, 11 false gradients instead of 66, and 9.6 % less colour error. JPEGs take 10 % less time than with 0.3.6. Rectangles keep their right angles (26 had come back with corners rounded by about a pixel).

### Changed

- **The README's results are the new engine's.** The comparison with Trazor and VTracer is the one of the front page, on 21 pictures at 1024 px, and its pictures and charts are drawn from the same file, `web/showcase.json`, where the numbers used to be typed into the scripts.
- **Studio: nothing covers the result.** The card that opened over every new trace is one line under it, and the engine log stays folded until asked for. The Result half leads with what came out: the engine, the denoiser and Editable take a row each, and the quality report says in words what its number means.
- **Studio on a phone:** two rows of header instead of three, the progress line is a line again (it took most of the screen), and **Tune** opens where it can be seen.
- **Fabricate asks what you are making, and the rest follows.** Vinyl decal, iron-on, sticker, stencil, pen or laser, then the size, then the colours, in the order they are stacked. What is rarely touched is folded away. One line above Save says whether the job is ready; behind it each kind of trouble is listed once, with the sheets that have it and, where one change ends it, a button that makes it.
- **Large pictures are traced faster** (Quality): about 17 % less waiting at 2048 px on four cores, with the same drawings. Centrelines are thinned from a list of the pixels still to look at instead of rescanning the picture, and the checks around them are shared between threads.
- **8,000 lines of engine experiments are gone.** They sat behind a `research` build that no release was ever made with, with 33 environment variables of their own. Every drawing is the same as before, byte for byte. What each one measured, where it was worth knowing, is kept in `docs/algorithm`.
- **`--bezier-cost` and `--corner-angle` now default to 3 and 3 degrees** (they were 6 and 10). They mean the same to a user, more curves and gentler corners, but the new core reads them against counted prices, where these values change nothing. `--tau` is read only with `INKVEC_AREAS=0`.
- **The report has a line for the new core,** `areas`: what the outlines cost as drawn, and the least that any drawing of them could cost.
- **For Rust users:** `ColorOptions` is no longer `Copy`, as it can carry what is known of a JPEG's errors, and it has two new fields, `exact_pixels` and `subpixel`. Both have defaults that change nothing.

### Fixed

- **Fabricate never hangs.** Four of 360 colourful test drawings froze the Layered plan for good. Every step worked on a grid of its own, far finer than a cutter's, so edges that should have met crossed a hair's breadth apart. All of them now share one grid of about a micrometre. 9,558 jobs, every test drawing in every mode, finish in 36 ms at the median.
- **Fabricate's size is the size of what is cut.** The width was that of the page, empty margin and all: a logo asked for at 100 mm came out 82 mm wide.
- **Layered sheets have no loose slivers.** Hairline cracks between traced colours became strips of vinyl to weed: a flat logo drawn in 7 pieces was cut in 15. It is 7 now, and five warnings about gaps that were never there are gone. A right-angled corner no longer counts as too thin.
- **Fabricate cuts what is drawn.** The curves that go to the cutter were checked against the drawing only at its points, so across a long straight edge, which has none between its ends, a curve could bulge unseen. At 100 mm wide, 165 of 360 test drawings had a cut more than 1 mm off, and the tab said nothing. Now a straight edge is written as a line, and a curve is checked along its whole length: the worst of all 360 is 0.07 mm off. SVG, DXF and G-code all had the fault, in 0.3.6 and before.
- **Fewer specks from a JPEG saved badly** (Quality and Fast). Near an edge a JPEG keeps the brightness and shifts the colour, and the shifted bits came back as specks: olive ones on an orange fox. They were only taken for what they are up to a fixed distance, which was measured at quality 80. The file itself says how coarsely its colours are rounded, and the distance now follows that, for pieces too thin to have a middle. On two sets of 32 pictures that were not used to make the rule, saved twice at quality 20 to 65, Quality draws 9 % and 15 % fewer visibly wrong pixels; saved once it makes little difference there. Every JPEG of the gate, all at quality 80, is drawn as before.
- **A JPEG saved again as a PNG is traced as the JPEG it was** (Quality and Fast). The file no longer says so, and every mark of the codec became a shape: a worn 320 px logo took 15.6 s and came back in 138 kB, against 0.7 s and 7 kB as a `.jpg`. The pixels still say it: the codec rounded every 8 by 8 block to steps from a table, and rounding them to the same steps again changes next to nothing. Inkvec now looks for that and reads the steps off. On 40 icons saved at quality 40 to 85 the colour error against the clean originals fell from 1.04 to 0.70 and the visibly wrong area from 6.2 % to 3.1 %, in a quarter of the time: as good as from the `.jpg` itself. None of 1,200 clean pictures was taken for a JPEG. The look costs an opaque 512 px picture 3.5 ms. It cannot see through a later resize.
- **A noisy picture is traced for what it shows, not for its noise.** Only the file type decided whether a picture was damaged, so every speck of a noisy PNG became a shape: a one-colour logo came back as 7,210 of them, and in Quality the later stages were at it for minutes or never done. Now the pixels are asked too: a drawing has flat places, and noise leaves none. That logo is 7 shapes in half a second, and pictures with noise on a part of them are recognised as well. Not one of 3,806 clean pictures is taken for a noisy one. Two searches that grow steeply with the number of shapes also have a limit now, ten times and more above what any of the gate's icons takes. `--lossy off` still traces the pixels as they are.
- **Noise is averaged away before a picture is traced, in Fast and in Quality.** Knowing that a picture was noisy did not help Fast: it finds its colours in places where neighbouring pixels are alike, noise leaves none, and a mosaic of 36 colours came back as one grey square. Now each pixel becomes the average of the pixels near it that look like it, noise included, so edges stay sharp, and what white and black cut off the noise is put back. On the gate's 246 icons with noise of 8 grey levels, colour error falls from 2.58 to 0.09 and visible flaws from 23 to 0.8 an icon in Fast, and from 0.12 to 0.06 and from 5.9 to 0.6 in Quality. Fast takes about 0.04 s longer on such a picture, Quality a quarter less. A picture without noise is traced as before, to the byte. Left as it is with `--lossy off`, `--restore on` and `--sr on`.
- **A narrow band that fades out is one shape on a JPEG** (Quality). It came back in strips with a jagged cut between them, because no pixel can tell a cut through shading from a faint edge. The whole border can: the codec's noise averages out along it, and an edge does not. A border along which the picture shows no step now moves to where it belongs or goes, and a faint shape stays. On 237 emoji as JPEGs that were not used to make the rule, 41 change: visible flaws fall by 0.15 a picture, on 18 and up on 6.
- **Soft shading on a JPEG is one shading** (Quality). A JPEG smears every edge, and the smear was taken for more edges: hair and arms came back in bands with a jagged line between them. The paint is now fitted again until it settles, noise at a rim no longer buys a gradient, and what misses by no more than a codec's noise is left alone. On the gate's 246 icons as JPEGs: false steps inside a shading −27 %, invented shapes −34 %, jagged outline −16 %, visible flaws −1 %. On 180 emoji that were not used to tune it: −24 %, −28 %, −11 % and −6 %. Shaded emoji take about an eighth longer.
- **Mosaics keep their straight tiles** (Quality). A renderer lets a little of the page show in the pixels between shapes that only touch, and that was read as an edge half a pixel off, now here and now there. It is now taken out where the picture proves it, four shapes that meet share one point, and points an outline can do without go. `synthetic/mosaic_grid6`, of 222 numbers in the artist's file, went from 1,262 numbers to 344 at 512 px and from 724 to 426 as a JPEG.
- **Faint shapes on a JPEG stay** (Quality). A shape a dozen levels from its surroundings was taken for the codec's noise and painted over, such as the white frame of the goggles in `noto-emoji/emoji_u1f469_1f3fb_200d_1f52c`. The area is now asked, not each pixel.
- **JPEGs that are hard to read are cleaned twice** (Quality). The codec's marks are found by comparing the picture with a trace of it, and the better the trace, the better they are found. Where a quick trace explains the picture badly, the repaired picture is now traced and compared once more. On the gate's 246 icons as JPEGs, with the changes above: visible flaws 0.74 → 0.57 an icon, false steps 0.49 → 0.37 levels, outlines' direction error 0.33° → 0.31°, colour error −2 %.
- **Less waiting for shaded pictures** (Quality). No gradient is looked for where a smooth surface finds nothing to shade, a gradient's stops are found without solving for every place they could be, borders between shadings are only looked at again where something changed, and the repair of crossing outlines no longer solves the same fit twice. The drawings are the same, number for number.
- **Outlines that meet go on meeting** (Quality). When a line a hair off upright was made upright, the corner at its end moved by a thousandth of a pixel, and the outline on its other side stayed behind. Every later step then held that corner where it was.
- **Repeated shapes reach under their neighbours** (Quality). Shapes that are drawn alike, such as two people's shirts, stopped exactly at the trousers, and at some sizes the page showed as a hairline between the two. Where a shape has a neighbour to reach under it now keeps its own outline.
- **Studio: a malformed message on the Linux desktop bus can no longer cut it off** (`zbus` 5.19.2 and `zvariant` 5.15.2, RUSTSEC-2026-0724, -0740 and -0741).
- **No thin lines between shapes that lie side by side** (Quality). A renderer softens the edge of each shape by itself, so along an edge that two shapes share a little of the page shows. The lower shape reached half a pixel under the upper one to prevent that, which was too little once the drawing was shown smaller than it was traced. It now reaches up to four pixels, as far as the upper one hides it. On emoji traced from JPEGs, the pixels with such a line at 160 px went from 66 an icon to 20.
- **The border between two shadings of a JPEG is smooth** (Quality). Where two shadings nearly agree in colour, every pixel chose between them alone, and the codec's noise gave the border teeth. A border now costs something for its length, so it is straight unless the picture says otherwise.
- **Shapes are no longer dithered** (Quality). A drawing is made of continuous shapes, and in places ours was made of dots that only average to the right colour: speckles in a shaded bubble, dashes along the edges of large pictures, crumbs on JPEGs. A shading that its fill does not quite follow is no longer read as a mixture of two colours, and the least shape grows with the picture. At 512 px `noto-emoji/emoji_u1f6c0_1f3ff` has 75 shapes instead of 120 (the artist's has 45).
- **Fast mode no longer blurs an edge between two close colours.** It joins the colour bands of a shading back into one gradient, and asked only whether the gradient explained the colours on average. An ear melted into the face beside it, and faint lights on a hat vanished. Now two faces join only where the picture has no edge between them. On an opaque page at 512 px, visible flaws fell from 1.06 to 0.67 an icon and the colour error by 10 %. Its gradients no longer hold colours that the shape does not show, or one colour written twice a level apart. JPEGs are drawn as before: a codec makes edges of its own, and there the two cannot be told apart.
- **Soft shadings of a JPEG are no longer cut into jagged strips** (Quality). Before the codec's marks are taken out, the picture is traced quickly, and where that quick trace had cut a shading into flat strips, the strips were drawn into the repaired picture: hands and hair of JPEG emoji came out in jagged pieces, worse than in 0.3.6. A step that the picture itself does not show is now left out. On 62 JPEGs, places that look wrong when enlarged went from 48 to 30.
- **Shading is drawn as shading or not at all** (Quality). Where no gradient followed a soft shading exactly, it was copied with patches: rings in dark hair, strips along a thin bar, shards in soap bubbles. The colours were close, and no one would draw it so. Now a smooth area takes the best gradients that can be found and is not cut up to follow the rest; only a real edge in the picture makes another shape. Bubbles that overlap on a clear page are drawn as the fades they are, and thin shapes get their gradients too. The gate measures it (`invented`: outline where the artist drew none) and fails for it, on average and for one picture. Against 0.3.6 on its 246 icons: −93 % at 512 px, and about three quarters less at 128 px and on JPEGs. Not solved yet: foam in hair, and bubbles under about 30 px.
- **Fewer outlines in teeth** (Quality). A thin see-through shadow beside a dark shape was taken for that shape's soft edge. Its pixels went to the colours around it one by one, and its outline came out jagged, or it was lost. Such a colour is now weighed again once all colours are known. The gate measures teeth and fails for more of them (`jagged`: outline that turns back and forth where the artist's does not). At 128 px there are a quarter fewer than in 0.3.6, at 512 px a third. On JPEGs there are more than in 0.3.6, in shading that release drew flat or lost. Not solved yet: shading a few pixels wide, and gaps thinner than a pixel.
- **Straight borders between close colours in a JPEG** (Quality). A JPEG keeps colour at half size, so its colour errors run on over several pixels and looked like bumps that all of them agree on. They now count for what they are, and borders beside a gradient are straightened too, where only pictures without gradients were.
- **A small shape no longer borrows a colour it does not show** (Quality). Eyebrows and a mouth came out in the grey of a dumbbell's bar.
- **A shape that fades out is not broken into dots** (Quality). A see-through fade was read as a mixture of the inks around it. `noto-emoji/emoji_u1f6c0_1f3ff` at 512 px went from 203 outlines to 139.
- **The line between two halves of one shading is smooth.** Where a shading is written as two gradients their colours nearly agree along the cut, and the pixels' staircase was drawn there.
- **One stroke of a JPEG stays one stroke** (Quality). What is left of the codec's noise on the two sides of a line could make them look anything but parallel, and `lucide/omega` came back in five overlapping pieces. Which strokes there are is now read from sides that are calmed within their own doubt; where they run still comes from the measured points.
- **A shape is no longer scribbled with a thin pen.** Any shape can be covered by a stroke that is thin enough, and a nose had become a W. A stroke must now be as wide as its shape, or as another stroke of the picture.
- **Small round ends and corners are drawn round** (Quality). Pieces of an outline were fitted again only where it had three measured points, so nothing under about 3 px ever changed: the tip of a finger stayed flat and a slightly rounded corner sharp. A round end and a round corner are now proposed as they are, and kept if the picture comes closer by more than they cost.
- **Small, dense logos no longer fall apart** (Quality). Shapes finer than a pixel were looked for only on an image known to come straight from a renderer. On about one small image in six (64 px and less) that cannot be told, and those lost thin rings and lettering to patches of mixed colour, such as brown between black and red. They are now looked for there as well, with a larger least size so that filter marks do not turn into crumbs: 32 % fewer visible flaws on the 48 px icons concerned.
- **The blur between shapes is no longer taken for a colour.** Where thin gaps leave no pixel clear, the blend in them could enter the palette: cream between the fingers of `twemoji/1f57a-1f3fb`. A real ink shows one value again and again and a blend all sorts, so a colour seen only in thin places must now show one value on a tenth of its pixels. That removes 179 false colours on 703 icons, and 2 real ones.
- **An uneven ring is no longer written as an even stroke.** A ring whose inner edge sits a tenth of a pixel off centre became a stroke of one width. The tolerance now follows how well the two outlines are known (`simple-icons/audiobookshelf`).
- **A frame with rounded corners keeps them as a stroke.** A rectangle drawn as a stroke with round joins lost them (`twemoji/1f1ea-1f1f7`).
- **Shapes that share a corner still share it after their pieces change.** When several changes are tried together and one is taken back, its old pieces returned to where the corner had been, though a change next to it had moved that corner. The two outlines then ended up to a pixel apart and the page showed through (a white hairline across the sleeve of `noto-emoji/emoji_u1f64b_1f3fe_200d_2640` at 512 px). They are now put back between where their ends are. 5 of 58 Noto emoji had such a tear, now none.
- **A small gap in a shape on a transparent image is no longer painted over.** Pixels a shape's fill does not explain are cut out as a detail and named after the nearest colour over white, where a half-covered gap looks like a light paint. A detail that is mostly see-through is now the clear ground, and one that is part highlight, part gap is cut in two. `noto-emoji/emoji_u1f52b` at 128 px has 64 % less colour error.
- **No saw-teeth along thin strips** (Quality). Where a strip a pixel or two wide lies between two shapes, in a colour between theirs, each of its pixels asks to be covered by half, and the boundary solve gave them that by going out and in again at every pixel. Such teeth are now replaced by the line down their middle; scallops and bristles that the artist drew stay. At 128 px three of the gate's 246 icons had such an edge, and none has now. Pictures without anti-aliasing gain too: a plain disc of 44 px comes back as four arcs.
- **A solid area is painted solid.** On an image with transparency, a small grey area among black outlines could be taken for their blurred edge and written in a half see-through colour: the pencil's ferrule in `openmoji/1F4DD` at 128 px was solid `#d0cfce` and came back as `#cecdcc` at 52 % opacity. The inside of an area now says whether it is solid, and what colour. `twemoji/1f486-1f3ff` at 128 px has 30 % less colour error.
- **A shape reaches the picture's corner** (Quality). On an opaque image or a JPEG, an outline that follows the picture's edge round a corner could be written as one straight line past it: the veil of `twemoji/1f470-1f3fc-200d-2640-fe0f` ended 5 px short of both lower corners as a JPEG. Where that edge runs is known, so it is now written down instead of fitted.
- **A trace that never ended.** `noto-emoji/emoji_u1f9cf_1f3fc` at 256 px ran for over five minutes; it now takes a second. After the curves are chosen, each node is nudged to where the curves either side fit best, and at a sharp tip they fit better the further past the tip it goes, by ever less: the node was walked thousands of pixels out of the image, a few hundredths at a time. A node now stays within 3 px of the outline, or as close as it began.
- **One piece that cannot move no longer opens a hairline along a whole edge.** Where two faces lie side by side the lower one reaches half a pixel under the upper one. If one piece of the shared edge could not, none of it did, and the page showed through all along. Only that piece is held back now, in every mode. Nor is a long curve refused any more because the upper face was measured by a rough polygon that ran up to 3.7 px inside its own outline. With the change above, 46 % less of the page shows through inside the gate's icons at 512 px in Quality.
- **No hairline of the page round a shape inside its own stroke.** Of two faces side by side the lower one reaches half a pixel under the upper one, over the run of edges they share, and that run was looked for from where it begins. A shape inside its outline shares its whole ring, which begins nowhere, so it ended exactly where the stroke did (`openmoji/1F49B`). It now reaches under all round, and a circle or rectangle grows by half a pixel. On the gate's icons 18 % less page shows through at 512 px and 42 % less on JPEGs, and no icon is worse.
- **No hairline of the page along an ellipse's arc.** Where two faces lie side by side, the lower one reaches a little way under the upper one so that the anti-aliased edge does not show the ground. That did not know elliptical arcs, and one of them left its whole run of edges as it was. They now move like circular ones.
- **No hairline of the page beside a junction.** Where three shapes meet, the shared point stays and the lower outline has to come off it. A long curve did so only at its far end, and a straight edge not at all where its neighbour comes to a point there: on `noto-emoji/emoji_u1f468_1f3ff_200d_1f393` the page showed along 40 px of the hair and all 212 px under the cap. The curve's own control point now takes it out at once, and the straight edge comes off further in. No more points. At 512 px the page shows through 17 % less for it. With everything on this list it shows through 76 % less than in 0.3.6, 77 % less on opaque images and 93 % less on JPEGs.
- **A closed outline is weighed fairly against a whole shape.** The fitted curve of a ring begins wherever its cut was made, but its distance to the measured points was read as if both began at the same place, so most rings scored more than twice their true cost and a circle or rounded rectangle could win over a curve that described the ring better. The points are now read from where the curve begins. The choice changes on 6 of 1,184 images tried (2 at 128 px, 4 at 512 px), and all six come closer to the artist's drawing, by 8 to 71 %.
- **A corner is sharpened the same way wherever its outline begins.** Where two straight pieces meet in a very short one, the short one is dropped and the two run on to their corner. If it came last in the outline, the outline began again at the wrong one of its corners, and of two short ones side by side both went. Either left a wedge open or folded it over, such as a diamond in the net of `twemoji/1f3f8`. Now only the shorter of two neighbours goes, and the outline begins where its last corner is.
- **`--precision` goes the way it says.** In every release a smaller value gave fewer numbers instead of more. Now 0.05 follows the image twice as closely as the default 0.1, and 0.2 half as closely.

### Performance

- **Strokes that cannot win are given up early.** One boundary point in eight is asked first whether the shape can be a stroke at all. The drawings are the same, byte for byte, and looking for strokes in logos takes half the time.
- **Long outlines are searched in a fraction of the time** (Quality). When a curve is run on over one more pixel, everything its other pixels said was added up again. The two are one curve, so what they said can be carried over exactly and only the last pixel added. And of some forty curves that end at a pixel only the best four are kept, so they are now tried most promising first, until none that is left can be among them. The longest outlines take half as long to fit, and small icons 10 to 25 % less in all.
- **Curve fitting no longer finishes sums that cannot matter.** The fitter's search stops at the first run of 8 spans that are all too costly, and to know that, it went on summing the residual of cubics already proven unable to win: 52 % of all points projected, on 30 icons at 512 px. Such a sum is now dropped at once and the question asked again only if the stop depends on it. Paired CPU timing, Quality: 3-7 % less on 35-41 icons at 512 px, 3 % less on 200 at 128 px; Fast unchanged. All 1968 gate traces are byte-identical.
- **Strokes are looked for while the curves are refitted.** The two do not read each other's result, so with more than one thread they run side by side, and the refit's own tables and normal equations are cheaper to build. On four cores, against the refit without this: 8 % less time at 512 px and 5 % at 128 px (12 icons each); on one, 2 % and nothing. Byte-identical on 382 images in Quality, and on 126 each in Fast, Balanced and with `--editability`.
- **Curves that cannot win are no longer searched for.** Replacing a few short pieces with one curve meant trying over 2,000 shapes, and six times in seven none was good enough. A guided descent now finds in a few steps roughly how close any curve could come, and where even that is more than twice too far the search is skipped: a third of all searches, 44 % of their time. 7.5 % fewer instructions per trace at 128 px and 5.1 % at 512 px. Byte-identical on 1,181 images in Quality, and on 126 each in Fast and with `--editability`.
- **Fitting gradients takes a fifth to a third less time.** Every candidate fill searched for its ellipse twice, by two methods, and every union of two regions was tried in both of SVG's ways to blend colours. Now the ellipse is searched for once, and unions are compared in the usual blending, which all 9,047 gradients in the corpus's artwork use. Linear light is tried once, on the gradients that are left, and stays only where the evidence for it is clear. On the gate's 29 icons with gradients that is 24 % less CPU time at 128 px, 23 % at 512 px and 31 % as JPEGs. On 139 other icons with gradients the drawings stay as close to the artists' (colour error +0.4 ± 0.6 % at 128 px, +0.1 ± 0.6 % at 512 px, −0.1 ± 0.3 % as JPEGs), and 16 gradients instead of 123 are marked as blended in linear light, where the artists have none.

### Development

- **The gate sees more, in less time.** Four new measures can block a change: steps inside smooth shading, the page showing through solid parts (on opaque pictures and JPEGs too, where a crack between two shapes shows it), and how far the number of gradients and the colours are from the artist's own file. One icon that comes apart, or fills up with gradients or shapes, blocks by itself. Stops, elements, file size, memory and the slowest icons are shown. Every icon is now timed, and scoring one takes a quarter of the time (a renderer of its own, `bench/raster`, and nothing scored twice). See `bench/README.md`.
- **The gate looks at the drawing enlarged.** Two more measures compare the outlines of the two files drawn at 1,024 px: `flaws` counts the places where a person would see that it is not the same drawing (an outline gone, made up, or running the wrong way), and `direction` says by how many degrees the outlines run off the artist's. A hand whose fingers have melted together changes a few dozen pixels a little, and the colour error hardly moves. Both can block a change. `direction` is now the measure of smoothness, taken on the outlines that can be seen; `turning_gap`, which adds up every outline in the file, also those under another shape, and grows with every detail found, is shown and no longer blocks.
- **`resvg_py` is pinned to 0.5.0**, whose pixels every baseline number was read from. 0.6.0 draws gradients that are mixed in linear light as browsers do, and 0.5.0 does not: worth moving to when the baselines are next recorded.
- **CI's gate measures the pull request.** Since 2026-12-18 it built the base branch second, into the same folder, and then measured that build twice: every pull request without a version bump passed without being looked at. Pushes to `main` were measured correctly.
- **Every commit of `main` and every release is measured and drawn over time**, all measures, by condition and family of icons: [Quality history](https://logolabs.github.io/inkvec/history/).
- **The search has proofs too.** `formal/InkvecTheory` gains `Search.CutOff` (deferring that question never moves the stop and asks each span at most once; and any always-right method can be made to ask about 8 of every 9 spans, so a cheaper worst case needs another stopping rule) and `Search.TakeBack` (the pixel refit's loop always ends, with no new crossing and no part further from its pixels, for any drawing, image and renderer; proving it found two ways the first version could add a crossing, both fixed and tested). The stop rule in the code is checked against the proved statements on all 4^10 short answer streams.

## [0.3.6] - 2026-12-19

### Performance

- **Quality is about 10 % faster again, with byte-identical output** (#73, #74), on top of 0.3.5. Paired timing on 35 icons at 512 px, one thread, each round against the build before it:
- Round 3 (#73), 6.5 % faster, in gradient fitting: the knot search and the piecewise IRLS stop when a round gives back exactly the weights it started from (the next round could only repeat it), and the radial and elliptic centre searches remember every point they have scored. The slowest screen icon (noto emoji_u1f39e) went from 7.57 s to 6.07 s.
- Round 4 (#74), 4.0 % faster on one thread and 2.1 % with all threads, in boundary fitting: the two cuts of a closed loop share their ellipse fits; repeated arm pairs in the cubic fit are skipped; sample and Taubin buffers are reused per thread; the sparse Taubin scatter is summed over its non-zero entries only; the ellipse refinement hoists its rotation; the rounded-rectangle distance skips a square root that is exact; the stroke solve's nearest-piece search keeps box distances on a fixed stack.
- All 1968 gate traces are byte-identical to 0.3.5; every restructured kernel has a bit-for-bit test against the old code.

## [0.3.5] - 2026-12-19

### Performance

- **Quality is about 13 % faster with byte-identical output** (#70, #72); each round below was paired-timed against the build before it.
- Round 1 (#70), 6.6 % faster. The gradient stop search memoises each answer by its knot grid and builds the first round's binned profile once; gradient fitting reuses the colour predictions it already has; the 3- and 4-node knot systems use fixed-size copies of the same elimination; band merging converts the image to linear light once per merge instead of a `powf` per sample; the Levenberg-Marquardt solver behind the circle, ellipse and rounded-rectangle fits judges a trial step on chi² alone and builds the Jacobian only for accepted steps; the rounded-rectangle fit shares distance terms between nudged parameter sets. All 1968 gate traces are byte-identical to 0.3.4. Paired timing on 35 icons at 512 px: Quality 54.03 s to 50.47 s, Fast 1.59 s to 1.56 s. The linear-light copy is built for the whole frame, so memory grows with image size.
- Round 2 (#72), 6.9 % faster: gradient stop fitting returns the predictions it scored with instead of evaluating the model again, and finds its quantiles by selection instead of a full sort; the bounded cubic fit builds its sample plan only once a root is admissible and indexes samples with an integer floor proven equal to the float one; the ribbon solver starts its trial solve from the step it already factored; region dilation unions each window by doubling (van Herk 1992; Gil & Werman 1993) instead of sorting it per line. All 1968 gate traces byte-identical; Quality 50.52 s to 47.03 s on the same 35 icons, Fast unchanged.

## [0.3.4] - 2026-12-18

### Fixed

- **Repeated letters are drawn identically** (#67). Shape harmonization recognised the two r's of a wordmark as copies but refused to share one drawing, because each copy's own fit differed by 0.5-0.7 px; one r came out sharp, the other rounded. Copies are now aligned by translation (ICP, Besl & McKay 1992) and a shared curve is refined against every copy's boundary points (tangent-distance minimisation, Wang, Pottmann & Liu 2006). It is kept only if, for every copy, it costs no more parameters, fits no worse, and stays within 0.1 px of that copy's own worst distance; a copy that shares an edge with another shape may move at most 0.1 px. Quality dE00 is non-inferior on all 8 gate conditions (128ss -0.28 %), Fast is byte-identical, Quality time +1.6 % on the timing sample.

### Development

- **The regression gate times the tracer against a reference build in the same run.** `bench/ci_gate.py --time-ref REF_EXE` times the reference and the candidate alternately on a family-stratified sample (40 icons per condition, best of 3, one thread) and gates the geometric-mean ratio with a paired bootstrap interval against the existing margins (25 % Quality, 40 % Fast). Without `--time-ref`, time against the baseline's recorded times is reported but no longer gated: it measured machine-load drift (+130 % in Fast across sessions where paired timing read +1.4 %). In CI, pull requests build their base commit as the reference and time the opaque 512 px conditions (24 icons, best of 2; `--time-conditions`).

## [0.3.3] - 2026-12-17

### Fixed

- **The denoiser no longer leaves a pale fringe on transparent images** (#62). The restorer network is RGB-only, so every pixel is composited onto white before it runs; the composite was then stored under the input's own alpha, blending every anti-aliased edge onto white a second time. The tracer followed the resulting light ramps as wobbly outlines (reported on a transparent logo in Studio Lite with the denoiser on). Opaque pixels are unchanged; a pixel with any transparency keeps its own colour plus the network's correction, so a network that changes nothing returns the input exactly. Affects the desktop restorer and the browser's ONNX Runtime Web path alike.

### Changed

- **Engine maths no longer depends on the system's `libm`** (#46, by Diego Kluwe de Souza). Transcendentals go through pure-Rust `libm`, Kurbo's curve fitting, root solving and SVG arc conversion are adapted in-tree on the same routines, and `clippy.toml` forbids the host functions in production code. Linux and Windows now write byte-identical SVGs (the contract hashes are the same on both), so a runner image with a new `libm` can no longer change the output. `hypot` takes a correctly rounded square-root path, and the gradient fit reuses fixed buffers and exact sRGB byte decoding: Quality is about 9% faster than 0.3.2 (paired timing, 35 icons at 512 px), Fast unchanged, quality non-inferior on all 8 gate conditions.
- **Faster curve and stroke fitting** (#61, from #41 by Diego Kluwe de Souza): redundant work removed, output byte-identical, gate about 2% faster.

### Dependencies

- resvg/usvg 0.51 and i_overlay 9.3 (#63). resvg 0.51 honours `color-interpolation="linearRGB"` on gradients, which the benchmark renderer and browsers ignore; the engine's internal render and Studio's quality figure strip it first, so traces are byte-identical (`--hypotheses` 738/738). Its new filter engine renders `feGaussianBlur` slightly differently, which affects Studio's rasterisation of SVG inputs that use blur.
- Routine updates (#58): pyo3 0.30, burn 0.22.1, schemars, moxcms, sha2, roxmltree, http, svgtypes. `ort` stays at 2.0.0-rc.13 (#59): rc.14 and later break the Studio macOS link.

## [0.3.2] - 2026-12-13

### Fixed

- **`--strokes` no longer paints the holes of its leftover fill as ink.** The fill that covers what the centrelines miss wrote each traced contour as a filled path of its own, so a hole ring (the counter of an `O`) was painted solid. All leftover contours now go into one path written for the nonzero rule, as `--bilevel` already did. On 492 traces, `--strokes` mean error −0.0045 (26 better, 9 worse, worst +0.00007), `openmoji/1F195` 0.231 → 0.012.
- **Marching squares resolves its saddle case 10 the same way as case 5.** The two saddles were joined in opposite senses, so mirrored inputs traced differently. Only `--bilevel` and the `--strokes` leftover fill use this tracer; the regression gate is byte-identical.
- **A diverged ellipse fit can no longer hang `canonical_angle`.** Its normalisation loops took `|angle|/π` steps, and Levenberg–Marquardt on a near-straight ring had let the angle run off to −5.3e14 rad (about 39 hours of looping; an infinite angle never left the loop). A non-finite angle is now returned unchanged, and one beyond 1e6 rad is first reduced by `%`; every angle seen in practice is normalised bit for bit as before.
- **`--editability` is fast again.** 0.3.1 prices every candidate edit with an exact `χ²` both ways between the curve and the evidence, and both nearest-point searches scanned every piece: an arc enters the point-to-curve term as chords every 0.02 px, so a ring of arcs was thousands of pieces measured against each of its points, twice per candidate edit. `lucide/bug` took 53 s where 0.3.0 took 1.05 s. Both searches now walk bounding boxes over runs of consecutive pieces, nearer first, and skip a run whose box is already further than the best piece found (`inkvec_fit::nearest`, the branch-and-bound search of Friedman, Bentley & Finkel, ACM TOMS 1977). The boxes are grown and the bounds shrunk past rounding, so a skipped piece can never have been the minimum, and the minimum of a set of floats does not depend on the order it is taken in: the output is byte-identical to 0.3.1 (65 screen icons at 512 px opaque, Quality with and without `--editability`, 65/65 each).
  - With `--editability`, on those 65 icons: median 1.15 → 0.43 s, mean 3.14 → 0.51 s, slowest 53.0 → 1.25 s (`lucide/bug`; `twemoji/1f42b` 17.3 → 0.68 s, `lucide/bath` 13.7 → 0.61 s). In a separate run, 0.3.0 took 0.39 s median and 0.47 s mean, this build 0.51 s and 0.60 s. Plain Quality is unchanged (0.34 s median both ways).

### Security

- Lockfile updates for the RustSec advisories open against 0.3.1 (among them rustls 0.23.48, rustls-webpki 0.103.17, tokio 1.54.1, url 2.5.9). Inkvec Studio moves to `zip` 9, which fixes RUSTSEC-2026-0367, -0368, -0429, -0545, -0547 and -0548.

### Development

- **The regression gate also gates trace time.** Each icon's wall time goes into the baseline, compared as a geometric mean against a calibration workload so a faster or slower machine cancels out; a build more than 25 % slower in Quality (40 % in Fast, whose times are dominated by process start) fails. Faster builds never move the baseline. Inactive in CI until the Linux baseline is re-recorded there.
- CI runs on pinned runner images (`ubuntu-24.04`, `macos-15`): `ubuntu-latest` moved to 26.04, whose libm changes the contract hashes, and `macos-14` was retired.
- Clippy's pedantic `too_many_lines`, `too_many_arguments` and `type_complexity` are at zero (the colour front end shared by three entry points lives once, in `inkvec-trace`'s `front_end`), and the quality budget holds them there. Output is byte-identical (1968 of 1968 gate traces).

## [0.3.1] - 2026-10-13

### Changed

- **`--editability` prices every edit by MDL, with bonuses learned from the artists' files.** Each pass used to keep an edit while every sample stayed within `3·σ + slack` of the evidence; each edit passed on its own and hundreds of them added up, so the mode cost +33 % dE00 and +15.6 % geometric distance from the artists' files on the screen set. Now an edit of kind `k` is kept when `½·Δχ² ≤ λ·(numbers saved + credit + b_k)` (`editable/price.rs`): `χ²` both ways between the curve and the evidence by exact distances (the fit's sampled `curves::chi2` has a floor of about two units per point, so 0.1 px moves looked free), `λ` the fit's price of a number, credit one number for a G1 join's implied direction, and `b_k` a bonus learned by inverse optimisation against the artists' files (Maximum Margin Planning; the structured perceptron's update), with the gate's geometric distance and turning held to their margins. Nine kinds were learned and pruned to three: an arc written as cubics cut at its extrema, now one arc at a time (23.9 up to a quarter turn, 40 beyond), a node at an extremum (11.85) and a smooth join (11.2, scaled by the raster's longer side over 512 px, since a smaller raster has less evidence per curve). Node alignment across rings no longer runs (it alone moved turning_gap +3.8 % for no gain), and a stroke's arcs are kept as arcs (that rewrite was the mode's whole parameter-count regression, on lucide). `INKVEC_EDIT_PRICE=off` restores the fixed budget.
  - Against the plain trace, all 246 screen icons: the design battery 8.4–9.3 % closer to how the artists draw at 512 px opaque, 128 px and 512 px transparent; edge placement (geomatch's mismatch within a source pixel of an artist edge) −0.90 %, −0.31 %, −0.83 %; region errors, turning_gap (+0.67 %, −0.10 %, +1.78 %) and ratio_gap (−0.87 %, −6.35 %, −0.12 %) within the gate's margins. A wireframe coded by segment kind and join angle, compared with the artist's by C-RADIOv4 at three zoom levels, is 7.4–8.2 % closer (held-out half).
  - On 228 icons never used to learn the bonuses (128 px): edge placement −0.68 %, area correct +0.01 points, the coded wireframe 6.4 % closer to the artist's (131 icons closer, 30 further).
- **The boundary solve skips a lossy intake that was not restored.** It fitted sub-pixel edges to the codec's ringing and blocking: on the resized quality-80 JPEG tier, with it off, edge placement 0.1785 → 0.1653 px (better in every family, simple-icons −36 %), area correct +0.091 points, dE00 −5.6 %. A restored image (`--restore`) keeps the solve, as does every clean intake (byte-identical). `INKVEC_BOPT_LOSSY=1` runs it as before.

## [0.3.0] - 2026-10-11

### Changed

- **Traces sit closer to the artist's file in every gate condition, and much closer on noisy input.** Against v0.2.7 on the regression gate (scorer 4, 246 icons, all eight conditions, every gated axis better or level):
  - Quality dE00 −12.5 % at 128 px, −12.1 % at 512 px, −15.2 % at 512 px opaque and −10.4 % on the resized quality-80 JPEG tier; geometric distance from the artist's edges −3.3 to −8.1 %; distance from the artist's parameter count −25 to −36 %; parameters per artist parameter 1.47 → 0.91, 1.72 → 1.12, 1.96 → 1.32 and 2.78 → 1.77.
  - Fast dE00 −9.1 to −11.6 % in every condition; on the JPEG tier, distance from the artist's control-polygon turning −66 % and parameters 7.29 → 4.13 per artist parameter.
  - Quality takes about 1.3× v0.2.7's time (stroke detection on by default, faces completed behind their covers), measured on a shared machine; Fast's time is unchanged.
  - Of the gate's human statistics (how a file is drawn: joins, handles, grid, ties, layers; `bench/human_stats.py`), 25 of the 27 measured move closer to the artist's files in Quality at 512 px opaque and 23 on the JPEG tier, by more than 2 %; one and two move further.
- **`--restore auto` is the default in Quality mode.** `Args::restore` is now an `Option`: unset, `Args::restore_mode` resolves it to `auto` in Quality mode when the build can restore (the network compiled in, or `--restore-command`) and to `off` in Fast and balanced and in a build with nothing to restore with, which then traces exactly as `--restore off` does; a given `--restore` always wins. On a clean input `auto` makes no probe without a sign of compression, so the default costs a clean PNG the ringing score alone (about 2.7 ms at 512 px); the gate's builds carry no network and its numbers do not move.
- **Quality mode takes the codec's damage out of its labels on a lossy intake.** The MDL palette founded the codec's tints of an ink as inks of their own (on `openmoji/E056`, three tinted blacks beside black: 674 faces, 41 colours, 250 subpaths where the artist drew four colours), and the halos Fast's pass removes cut Quality's strokes into fragments. On an opaque lossy intake the despeckled labels now go through Fast's halo pass, in a strict form that holds every thin component to the strip rule and the segment test, through its soft merge of thin variants, and through a merge of codec variants of its own: an ink within 8 levels of a heavier one in luma-weighted YCbCr, and within the soft floor, is that ink (`fast/codec.rs`). `quality-web` against the build before (246 icons, the gate's distance axes): dE00 −6.83 %, `turning_gap` −36.57 %, `ratio_gap` −11.89 %, geom −3.73 %; openmoji's colours and subpaths per icon 10.6 and 38.0 → 5.7 and 12.8 (artists: 3.9 and 11.7). A clean intake is byte-identical, and Fast's output is unchanged. A restored image (`--restore`) does not take it: the restorer took the damage out, and on the restored path it read dE00 +0.24 %; `ColorOptions::restored` (set by the CLI's restorer pre-pass) says so.
- **Counters are cut out of their glyph, and square rectangles share their paint's path (all modes).** On an opaque page, the counter of a letter O was a page-coloured element painted over a solid disc, and every rectangle was an element of its own (`material-icons/border_left`: seventeen `<rect>` where the artist has one path). Now:
  - A face in exactly the page's colour that fills a hole of a glyph on the page is dropped and written into the glyph as a hole (`emit/holes.rs`). As under `--no-background`, only a glyph whose children are all page-coloured is cut. A counter or glyph written as a circle, ellipse or rounded rectangle stays painted over, since a hole costs more numbers.
  - A square-cornered rectangle joins the compound path of its same-coloured siblings: three lines are the six numbers of a `<rect>`. So does a rectangle the completion stage produced.
  - The picture is unchanged by construction (`Design/Layers.lean`, `cut_hole`).
  - **Regression gate** (246 icons, all 8 conditions, against the previous build). Every verdict is identical or non-inferior; fast-128ss and fast-512ss are byte-identical.
    - quality-512ssop: dE00 −0.15 %, turning_gap −0.06 %, ratio_gap −0.15 %, geom −0.0001 %.
    - quality-web: −0.0008 %, −0.05 %, −0.10 %, geom unchanged.
    - quality-128ss and quality-512ss: ratio_gap −0.05 % and −0.06 %; the other axes within 2·10⁻⁶ %.
    - Two point estimates are worse, each from one icon: quality-512ss turning_gap +3·10⁻⁷ (`material-icons/qr_code`, a completion corner moved by 0.01 px) and fast-512ssop geom +7.8·10⁻⁷ (`material-icons/admin_panel_settings`, the renderer's coverage of a hole's edge pixels).
  - **Closer to how the artists draw** (`bench/human_stats.py`, 246 icons, divergence from the artist's file). The composite falls 3.1 % on quality-512ssop and 1.9 % on quality-web. On 512ssop: primitives −24.7 %, elements −14.5 %, nested −12.7 %, stacked −10.3 %. material-icons' nested share goes 0 → 0.13 (artist 0.42) and its stacked share 0.47 → 0.28 (artist 0).
  - `INKVEC_CUT_HOLES=0` paints counters over, as before.
- **Nodes at a curve's extrema, where the fit's own objective prefers them (Quality).** Type designers and icon artists put a curve's points where it runs horizontal or vertical, with the handles there on the axis (Adobe, *Type 1 Font Format*, 1990, §4.1 "Points at Extremes" and §4.2 "Tangent Continuity"; font editors check it). The dynamic program can only put a node on a measured point, with the estimated direction, so it never proposed one there. A new pass after the merge (`inkvec_fit::extrema`) offers each smooth run of the fit the same run with its nodes at the extrema and every join smooth: the cheapest chain through the extrema and the old nodes, each node then refined by a compass search and the arms polished on every point. It replaces the run only when the fit's own objective, `½χ² + λ·params`, prefers it, with one parameter credited per anchored node (the direction it no longer writes), and only when it writes exactly as many numbers. Stroke centrelines are left alone (`extrema::without`), so the stroke decision is unchanged.
  - Regression gate, 246 icons (change; icons better / worse). On the tree before the completion stage, against the baseline: quality-512ssop dE00 −0.04 % (23/22), `turning_gap` −0.01 % (40/38), `ratio_gap` −0.01 % (2/0), geom −0.03 % (26/15); quality-128ss dE00 −0.03 % (26/24), `turning_gap` −0.40 % (41/20), `ratio_gap` identical, geom −0.02 % (19/16); quality-web dE00 −0.10 % (56/25), `turning_gap` −0.15 % (63/40), `ratio_gap` −0.00 % (1/0), geom −0.03 % (46/27); quality-512ss dE00 +0.002 % (25/20), `turning_gap` −0.18 % (51/15), `ratio_gap` +0.002 % (0/1), geom −0.02 % (18/20). With the completion stage, against that tree: quality-512ssop dE00 −0.05 % (24/22), `turning_gap` +0.05 % (40/36), `ratio_gap` −0.01 % (2/0), geom −0.03 % (26/15); quality-web dE00 −0.11 % (64/23), `turning_gap` −0.07 % (58/43), `ratio_gap` −0.00 % (1/0), geom −0.05 % (50/23). The rises are one icon each, through later stages: the crossing repair refits an edge next to a re-noded one differently (`noto-emoji/emoji_u1f9d1_1f3fc_200d_1f37c`, two numbers more), and the seam underlap gave up on a run holding one of the new cubics (`noto-emoji/emoji_u1f3c4_1f3fe`; fixed, see *Fixed*). Fast mode is byte-identical.
  - Human battery, quality-512ssop, divergence from the artist's file: `smooth` −3.1 % (51 icons closer, 3 further), `kinked` −6.1 % (19, 1), `handle_axis` −3.3 % (39, 4), `extremum` −1.3 % (33, 27), all with 95 % intervals clear of zero; composite 0.9937.
- **`--editability` writes curves the way drawing tools do.** Every circular arc is written as cubics cut at its x and y extrema, handles on the axes and `4/3·tan(Δ/4)·r` long (Riškus 2006, *Information Technology and Control* 35(4): 2.7e-4 of the radius for a quarter), a stroke's centreline included; no cut within 1 px of an arc's end. Smooth runs are re-noded at their extrema with three parameters credited per node and the count free. Every join that turns by at most 30° is made smooth, next to a line along the line, and joins between two edges at a junction too (`editable/junctions.rs`); a smooth node's two handles snap to an axis together or not at all; two lines meeting within 0.5° become one. A boundary with no junction on it, handed over as an open edge ending where it starts, now has its closing join edited like any other. Every change is held to the mode's guard, as before. Human battery, `--editability` against the default trace, quality-512ssop: composite 0.9185 (it was 0.9925); divergence from the artist `kinked` −44.2 % (92 icons closer, 21 further), `handle_axis` −37.1 %, `handle_length` −30.2 %, `extremum` −25.6 %, `smooth` −22.3 %, `ties` −13.3 %, `kinds` −12.8 %, `collinear` −4.0 % (it was +15.3 %); further: `segment_lengths` +13.3 %, `nodes_per_subpath` +6.4 % and `sweep` +12.0 % (not significant), the price of cutting arcs at quarter turns.
- **On a lossy intake the carve stage leaves the codec's band alone.** A codec's error sits at the edges and its ringing is a rim of residual just inside every region, which `carve_residual_features` cut into extra regions along the edges. On a lossy intake a pixel is now carved only when it lies two pixels or more inside its region (`gradient::carve::CODEC_BAND`). `quality-web` (246 icons, the gate's distance axes): dE00 −0.01 %, `turning_gap` −5.38 %, `ratio_gap` −0.80 %, geom −0.10 %, 18 icons changed; 1 px read dE00 +0.21 % and 3 px geom +0.08 %. A clean intake is byte-identical. `carve_residual_features_with_detail_noise` takes the band as a new last argument.
- **The strip reading's corner test scales with the intake's noise on a soft Quality intake.** A vertex is declined as a corner only beyond `max(SIDE_TOL, 3·√(70 V)/12)`, three standard deviations of the one-sided fourth difference, with `V` from the trace's measured noise over the edge's contrast. The front end's soft-intake decision (wide edges, ringing or a lossy container) now reaches the sub-pixel refinement (`RefineCtx::soft`). Clean intakes keep `SIDE_TOL` and their bytes on all six clean gate conditions, and Fast, which measures no noise, is unchanged too. On `quality-web` 111 icons change and every gated axis improves at its point estimate (dE00 −0.14 %, `turning_gap` −0.02 %, `ratio_gap` −0.03 %, geom −0.03 %; `docs/theory/chain-boundary.md`, "`strip.rs`: a statistical side test on soft intakes").
- **`--restore auto` and `--sr auto` act only on input that shows damage of its own.** Both decided on one signal, the input's residual against its own probe trace where the trace claims to be flat, and that reads smooth shading in clean art as damage: on the gate's clean opaque 512 px tier `--restore auto` restored 7 of 246 icons (all shaded Noto emoji) and read dE00 +4.49 %, geom +13.9 %. A restore now also needs a lossy container or JPEG ringing around the edges (`coverage::ringing_score` above the palette's gate, for a JPEG re-saved as PNG); SR's clean-up also accepts edges wider than a native render's. These are the soft intake's three signals. They are asked first, and the residual (which renders the probe at full size, the costly half: 16.5 ms of CPU on a 31 ms Fast trace at 512 px) only when one of them fires; both are needed, so the order changes no decision. Without one, `--restore auto` makes no probe and traces as `--restore off` does, and in Fast mode the sign is the container alone (the ringing score would add 2.5 ms to a 31 ms trace at 512 px). JPEG input decides as before (`crates/inkvec-cli/src/damage.rs`). A probe `auto` keeps also reports what the plain trace reports, its stage log and lambda; it used to print only the `restore` or `sr` line.
- **Faces are completed behind what is painted over them (Quality).** A face partly hidden by a face or stroke painted after it was written as the crescent it shows: every edge of its cover traced again. It is now written as the cheapest shape in its painter's interval, `V ⊆ E ⊆ V ∪ U` (what it shows; that and what covers it). Within that interval every visible pixel stays as it was. The candidates are a circle, ellipse or rectangle; the face's own rings with each covered run replaced by the corner its owned lines meet at; a chord a margin under the cover; the run offset under the cover; a bulge; a corner cut (a chamfer a blur left, dropped and its lines extended under the cover); or a bridge (one G1 cubic continuing the visible boundary across the run). A completion that would fill the image's frame is never proposed: which face is the page is the emitter's decision. The lower bound reaches half a pixel under the cover, as the seams' underlap did, so a completed face needs no underlap.
  - **Verification.** The interval is proved in Lean (`Design/Layers.lean`, `painter_interval_iff`). A completion is accepted only by a checker generated into `inkvec-verified` (`span_within`, `span_link`; `Gen/Design.lean`, `chain_cover`, `line_cover`), on the solver's certificate of span covers on every scan line, in outward-rounded intervals.
  - **Regression gate** (246 icons, all 8 conditions, against the baseline, `--no-tighten`).
    - quality-128ss: dE00 −0.18 %, turning_gap −8.61 %, ratio_gap −0.12 %, geom −0.07 %.
    - quality-512ss: −0.94 %, −10.77 %, −3.64 %, −0.02 %.
    - quality-512ssop: −1.51 %, −4.34 %, −8.66 %, −0.01 %.
    - quality-web: −0.31 %, −3.84 %, −5.08 %, −0.00 %.
    - Fast output is unchanged.
  - **Canary.** `openmoji` England flag at 512 px goes from 54 to 20 parameters, the artist's count.
  - **Against the artists' hidden geometry** (`bench/theory/amodal_eval.py`, 121 emoji). A completed face's IoU with the artist's full element rises in 60 % of cases and falls in 19 % (median 0.49 → 0.52). The bridge gains most (median 0.59 → 0.75).
  - `INKVEC_COMPLETION=0` switches the stage off; `INKVEC_COMPLETION_DEBUG` reports it.
- **Fast mode gives a JPEG's halos back to the inks they lie between (lossy intake only).** A JPEG stores colour at half resolution, so an edge comes back with a band two or three pixels wide whose chroma has bled across independently of its luma: off the line between the two inks in sRGB (0.08-0.09, twice the blend tolerance), so Fast's palette founded it as an ink and its clean-up kept it, and one ink came back split into variants a few dE00 apart (an outline as #010101, #010009 and #080000). On a lossy intake (`ColorOptions::lossy_intake`) of an opaque image, two passes now run in the clean-up (`fast/faces/halos.rs`):
  - **Halos.** In JPEG's own colour space (BT.601 YCbCr) a thin component (no 5 × 5 window of its own) whose mean colour lies, channel by channel, between two inks around it or 20 % beyond them, is their halo, and each of its pixels goes to the ink it covers more of, read mostly from luma; a thin component of an ink that owns an area elsewhere must also be a strip lying within 0.04 of the line between them, which keeps a real four-pixel rim (`twemoji/1faa3`). Flecks of a halo ink inside a single ink go to it.
  - **Ink variants.** A component with no 5 × 5 interior merges into a neighbouring ink within 5 dE00 (the soft floor Quality's palette uses on the same intakes); one with an interior keeps the clean 1.5.
  - Regression gate, `fast-web` (246 icons): dE00 −11.8 %, turning −50.5 %, parameter ratio −42.8 % (7.22 → 4.13), geom −6.8 %, all demonstrable gains; openmoji's ratio 13.2 → 3.9, twemoji's 8.9 → 3.7. `twemoji/1f1fa`: 4 inks and 215 faces → 2 inks and 3 paths, dE00 0.242 → 0.144. The six clean conditions are byte-identical: neither pass runs on a clean intake, and neither costs anything there.
- **The regression gate is faster, with the same numbers.** Icons whose SVG is byte-identical to the baseline's are traced but no longer scored (their numbers were the baseline's anyway; `--rescore` scores them, to check the scorer). What the artist's file contributes is cached by its hash in `bench/data/_cache` (the artist's side of `geom`: its flat render's palette, labels, edge length and near-edge mask; its design profile), dE00 converts only the sampled pixels where the two renders differ (an equal pixel's CIEDE2000 is exactly 0), the trace's flat render is labelled run by run, no render is saved when DISTS is off, and one process pool serves every condition. CPU per icon on the full set: quality-512ssop 3.99 s before, 2.84 s with a cold cache, 2.15 s warm, 1.43 s when every icon matches the baseline; fast-web 1.75, 1.03, 0.64 and 0.35 s (113 icons changed). The gate's own scoring of a changed 512 px icon fell from 2.58 to 0.72 s; the rest is the tracer. Every number is unchanged: old and new scorers on the same binary gave identical per-icon rows, summaries and verdicts on both conditions, cold and warm. Each condition's line now says where its CPU went (tracer, scoring, design battery) and how many icons were reused.
- **Stroke detection is on by default (Quality).** Faces drawn as a centreline and one width are written as stroked paths wherever that is the shorter description at as good a fit; `--no-detect-strokes` (`detect_strokes: false`) turns it off, and `INKVEC_RIBBONS=0` does for benchmark builds. It had stayed opt-in for its time, which is now 1.16× the trace at 512 px over the screen set (1.23-1.31× on lucide, material-icons, openmoji and simple-icons; the worst icon 0.8 s more). Two changes came with it:
  - **Merges.** After its splits, the stroke solve runs them backwards: every joint of a centreline is offered the line through its outer ends, an arc on either neighbour's circle (both's when they turn alike, or the three points'), and the cubic with the outer tangents; every cubic and arc the line on its chord; a closed path of arcs on one circle that circle. A merge is kept when the face's description length falls, unsolved or after a short solve, and the strokes stay within the decision's fidelity bound (`ribbon/refine/merge.rs`). The fitter's arcs stop at 120°, so an artist's 270° arc came back as three arcs and a short line at each cap; lucide `closed-caption` and `iteration-ccw` now carry exactly the artist's structure. A merged arc near a half turn is written as the half circle on its chord, and the solve refuses arcs within 15° of a half turn otherwise, where rounding the radius would move the drawn arc.
  - **Faces that leave with a stroke.** On an opaque page the inside of a stroked ring is its own face, painted the page's colour over the ring's disc. A face the stroke face alone encloses, painted exactly the colour of what lies beneath, now leaves the document with it and counts in the decision: a ring on white is one stroke over the page, not a black disc under a white one.
  - Regression gate against the stage off (246 icons, all demonstrable gains): dE00 −8.18 % quality-128ss, −8.57 % quality-512ss, −11.35 % quality-512ssop; parameters against the artist's 1.495 → 0.954, 1.728 → 1.168, 1.967 → 1.414; turning −6.1 %, −6.0 %, −5.6 %. Fast mode is unchanged.
  - `fit_face` takes the fidelity bound its merges keep (`chi2_cap`).
- **Sub-pixel boundaries are read from exact column sums (all modes).** A pixel's coverage is the area of the shape inside it, so a column's coverages, summed from a pixel wholly in one face to a pixel wholly in the other, are exactly the boundary's mean height over the column, whatever its slope or curvature; four adjacent column means fix a unique cubic, which is the boundary wherever the boundary is a cubic. Stage 07 now slides each vertex between two flat fills onto that cubic (`planar/strip.rs`) before trying the per-vertex probes, which needed a normal they could only estimate from the lattice and read two-probe brackets at the ½-crossing, a reading biased by up to 3/2 − √2 ≈ 0.086 px even on a straight edge. A corner, a junction or a third colour in a column makes the strip reading decline, and the probes decide as before.
  - Stage-07 points on exactly known shapes (`bench/theory`): 0.073 → 0.011 px mean error on exact-area renders, 0.073 → 0.016 px on 8x8 supersampled ones; p99 0.32 → 0.18–0.19 px.
  - Regression gate (246 icons, against `main`): dE00 −10.96 % fast-128ss, −8.70 % fast-512ss, −9.83 % fast-512ssop, −4.51 % quality-128ss, −1.89 % quality-512ss, −1.36 % quality-512ssop (non-inferior); turning better in Fast and level in Quality; parameters −2.7 % fast-128ss, +1.9 % quality-128ss, within margin elsewhere. `bench/cases` Fast passes `edge_axis` too (28/42); Quality stays 42/42.
  - Time unchanged: whole-process median on 40 corpus icons at 512 px, Fast 22.3 → 22.7 ms, Quality 538 → 529 ms.
  - The theorems behind it are machine-checked (see *Added*); the reading's rational constants are proved exact (`histopolate_cubic`, `strip_reading_exact`).
  - `probe_chord` moved to `planar/chord.rs`, unchanged but for the seam fix below.
  - `crates/inkvec/tests/api.rs` `restored_pixels_are_traced_with_soft_intake` ripples at 12 levels instead of 9: at 9 the plain and the forced trace differed only by a 0.01 px centre error on the forced one, which the column sums no longer make; at 12 forcing soft intake changes the palette, which is what the test is for.

### Fixed

- **The seam underlap no longer gives up on a curve that turns far (all modes).** Whether a moved edge cut into the lower face was asked of the nesting's polygon of that face, four points per curve, whose chords stray from a long curve that turns far by more than the half-pixel reach: 0.55 px at the middle of a cubic turning 74° over 78 px. Where the curve bulged into the lower face, an edge moved the full reach outward still read as cutting into it, the whole run between two junctions went unmoved and the seam showed. The test now reads the lower face's own outline, flattened to within 0.01 px of its curves (`seams.rs`, `fine_ring`). A cubic between two extrema turns up to 90°, so this mattered more once the fit put nodes there (`noto-emoji/emoji_u1f3c4_1f3fe` at quality-512ss: dE00 0.0650, 0.0686 with nodes at extrema and the old test). Regression gate, against the tree with nodes at extrema and the completion stage (change; icons better / worse): quality-512ssop dE00 −1.31 % (43/1), `turning_gap` +0.10 % (28/33), `ratio_gap` +0.02 % (3/7), geom −0.01 % (5/0); quality-web dE00 −0.22 % (50/0), `turning_gap` +0.01 % (30/34), `ratio_gap` +0.02 % (11/11); fast-512ss dE00 −0.46 % (34/0), fast-512ssop −0.49 % (38/1), fast-web −0.11 % (26/2), fast-128ss −0.01 % (4/1), with `ratio_gap` up to +0.01 % and `turning_gap` up to +0.02 % in Fast: the runs that now move gain the underlap's taper vertices.
- **`--editability`'s G1 pass turned the wrong handle.** Since it was written, at each join it turned the incoming cubic's first control point, at that cubic's far end, instead of the one at the join. Within the old 3° window the harm was small; with the window at 30° (above), a join it smoothed kept its kink and the far end gained one (`material-icons/dining`: 0.45 of its joins between curves kinked before the fix, 0 after). Node alignment also moved nodes without their handles, so a handle a pixel long turned by up to 15° for a 0.3 px move and a smooth node became a kink; a moved node now carries its handles.
- **The seam vertex of every closed ring is refined (all modes).** A closed edge stores its first point once, and the lattice normal clamped its neighbours at the ends of the edge, so the seam took a one-sided chord: on a ring whose seam lies on a horizontal run, a horizontal normal on a horizontal boundary, and the vertex stayed on the lattice, 0.30 px off on an exact disc. Quality's boundary solve repaired it; Fast kept it. The chord now wraps round the seam. Within noise on the gate (the corpus's rings mostly start at a junction or a corner).
- **Thin strokes on a transparent ground keep their ink (Quality).** A stroke narrower than about two pixels covers few or no pixels completely, so the palette met its anti-aliasing before its ink, or never met the ink at all:
  - A 1-1.5 px line split across two rows (every pixel translucent) was dropped entirely. Such a colour, at least half opaque and refused only for having no interior, is now read as a hairline of its opaque version.
  - A 2 px diagonal came out as a translucent band around opaque specks, because its 0.83-covered pixels outnumbered its core and were accepted first. After the walk, a translucent ink whose opaque version is also an ink is weighed again as a blend of the two and dropped when it is coverage; a translucent wash with an interior of its own stays.
  - A thin face of an opaque ink whose pixels are all partial coverage of the ground is painted its ink, not the ink diluted towards white, so the boundary solve places its edges by coverage instead of widening it.
  - `bench/cases` `sawtooth_diag` and `ribbon_w1.5` pass. On all 1386 icons of `bench/alpha_eval.py` 90 traces change and every family's mean error is level or lower (dark ground −0.45 % overall; simple-icons −0.79 %, openmoji −0.45 %, noto-emoji −0.23 %, twemoji −0.20 %). Fast output and the speed of both modes are unchanged.
- **A line too thin to cover a pixel keeps both of its edges (all modes).** Where coverage across a boundary rises from the ground and falls back without reaching 1, the edge was read at the profile's 0.5 crossing, which for such a line is its centre line: a 1 px line between two rows came out half as wide. The edges are now the line's centre (the coverage centroid) plus or minus half its width (the coverage integrated along the normal). Regression gate: dE00 −1.6 % (Quality) and −0.6 % (Fast) at 128 px, level at 512 px. `ribbon_w1` passes.
- **Symmetry the drawing does not have is no longer imposed (all modes).** The label map can be symmetric at pixel resolution while the drawing is not, such as four colours meeting 0.27 px off the image centre. Each symmetry is now enforced only when the refined boundary confirms it: the 90th percentile of the paired points' disagreement must be within 3 standard deviations of their measured positions. Genuine mirrors measure 0.3-1.2 and contradicted ones 7.6-20. In Fast this drops four misleading symmetries out of 84 on a 500-trace sample, improving twemoji 1f7eb 4x and a flag 1.8x.
- **Go: integer remainders are right on arm64 (Apple silicon, Linux arm64).** wazero's arm64 compiler (v1.12.0, the latest) defines a remainder's register twice, a division and then a multiply-subtract, and when register pressure spills it in between, the multiply-subtract reads a quotient that was never stored. Any of the module's 346 remainders could come out wrong; in this release's symmetry pass one became an index of 4294337216 into a 256-point boundary and the trace stopped (the 0.2.7 crash the first half-turn attempt hit was the same bug). The build now rewrites every remainder as `a - div(a, b) * b` (`tools/wasm_wazero_fixes.py`, formerly `wasm_float_select.py`), exactly: same results and same traps on 1323 edge cases, both architectures. `TestWazeroRemainder` reports whether wazero still has the bug (a 40-value module where `1000 rem_u 256` returns 1000).

### Added

- **Human statistics: how a trace is drawn, against the artist's file** (`bench/inkvec_bench/design.py`, `bench/human_stats.py`; reported, not gated). A battery of statistics of a file's construction, read on the trace and on the artist's own file, each as a per-icon divergence (zero for a trace drawn as the artist drew it): the segment-kind mix, smooth (G1) joins, nodes at the x/y extrema, cubic handles on the axes, kinked joins (3-30°), the share of corners, right angles and the corner angles, lines on the axes and on the diagonals, collinear nodes, each curve's sweep, handle lengths, symmetric handles, coordinates on the artist's half-unit grid, repeated values, mirror-symmetric nodes, primitives, strokes and repeated stroke widths, elements, subpaths, nodes per subpath, closed subpaths, segment lengths, colours, nested subpaths and shapes stacked over others, and as an artefact signal the share of numbers on the raster's half-pixel grid. 29 statistics are kept of 36 candidates: those correlated beyond |Spearman rho| 0.7 with one kept, over the screen set at quality-512ssop and quality-web, were dropped (`design.DROPPED` says which and why), and none of the kept reaches 0.57 with a gate axis. The gate takes it on every icon it traces (about 10 ms each), prints each statistic's family-macro divergence per condition and writes every icon's values to `--report-json` and `--artifact-dir` (`human-<platform>.json`). `bench/human_stats.py` traces without rendering and prints the per-family picture and the oddities, or compares two builds or flag sets icon by icon with a paired bootstrap per statistic and one composite to tune against (`--exe ... --extra-args "--editability" --base-args ""`). It is the one implementation of what the representation and node-placement work's own `design_stats.py` and `node_stats.py` counted; `bench/theory/human_gap.py` keeps only its per-face match, its turning and parameter gaps being the gate's own axes.
- **A machine-checked theory of inverting box-filter rasterisation** (`formal/InkvecTheory`, Lean 4 + Mathlib, `docs/theory/README.md`): coverage defined as Lebesgue area; the column-sum theorem; the exact null space of the box filter (the layer-cake fibre of a column, and the zigzag as the one invisible deformation of a border-vertex polyline: the boundary solve's "sawtooth"); identifiability of polynomial boundaries from as many columns as coefficients; the cell-mean-to-point correction exact for cubics; the sharp 3/2 − √2 bias of the ½-crossing; minimax lower bounds for tracers that threshold or quantise first (½ px for thresholding); exact inversion of sub-pixel strokes that straddle a border and the bias of the coverage centroid; noise and supersampling versions. No `sorry` and no axiom beyond Lean's three standard ones (`lake build InkvecTheory.Audit`); a `formal` CI workflow checks both. A literature survey of the mathematics behind reversing rasterisation, and what of it had been formalised (nothing), is in the theory page.
- **Checkers generated from the proofs** (`crates/inkvec-verified`, `formal/InkvecTheory/InkvecTheory/Gen/`). The engine's solvers stay free; a result a theorem speaks about is now accepted only by a checker generated from the Lean definition the theorem is about, in exact rationals or outward-rounded intervals, and CI regenerates the checkers and fails on any difference, so the code cannot drift from the proofs (`docs/theory/verification.md` compares six ways of linking them). Soundness is proved once for the expression language (`evalQ_sound`, `evalI_sound`). First kernels: `strip.rs`'s cubic stencil is now generated (bit for bit the formula it replaced; output unchanged), and every vertex the strip reading moves must be proved to lie on the cubic the column sums determine (`stripResidual_on_cubic`) or it goes to the probes.
- **A geometric match to the artist's file in the regression gate** (`geom`, gated at 2 %; `geom_far` reported). Both files are drawn flat at four times the input's size, every pixel takes the nearest of the artist's colours, and the area where they disagree, divided by the length of the artist's edges, is the mean distance between the trace's edges and the artist's, in input pixels (`bench/inkvec_bench/geomatch.py`). An edge moved by `δ` reads `δ` in any colour: a disc grown by 0.1 px reads 0.097 in dark red and in pale grey, where dE00 reads 0.021 and 0.0018 (`bench/theory/geom_calibration.py`). `geom_far` is the part more than an input pixel from any artist edge: missing or extra features. Current build: Quality 0.056 px at 128 px, 0.093 at 512 px, 0.097 at 512 px opaque; Fast 0.15, 0.32, 0.28 (about half of it `geom_far`). The baseline is re-recorded in format 2 (scorer version 4) for this axis; every other number in it is unchanged.
- **The gate judges turning and parameters as distances from the artist's file** (`turning_gap`, `ratio_gap`, replacing the raw `turning` and `ratio` axes, same margins). Lower is not better everywhere: per canvas side the artists' files turn more than the traces of lucide, material-icons and simple-icons (3.35, 6.71 and 8.73 against 2.65, 4.70 and 6.89 at 512 px), and noto-emoji on the noisy tier writes fewer numbers than its artists, so a trace moving toward the artist used to read as a regression. `turning_gap` is |the trace's turning per raster side − the artist's per canvas side|, `ratio_gap` is |ln(parameters / the artist's)|, both family-macro means. They are derived from the stored per-icon rows, so the baselines kept every icon's numbers; only their summaries were recomputed. The raw values stay reported.
- **A noisy condition in the regression gate** (`quality-web`, `fast-web`). The gate's other rasters are exact renders, noiseless but for 8-bit rounding; the `web` tier is each screen icon as logos usually reach a tracer: flattened onto white, resized from 512 to 400 px with bicubic interpolation (blur and overshoot at every edge) and saved as a quality-80 JPEG with 4:2:0 chroma (8×8 block quantisation, colour at half resolution), after the practical degradation model of Zhang et al. (2021, arXiv 2103.14006) fixed at one setting. `bench/build_web_tier.py` writes it; the 246 JPEG files (3.3 MB) are committed so every machine scores the same bytes. The scorer reads a `.jpg` intake and judges a file with no alpha channel over white, as an opaque tier.
- **Naturality, proved** (`formal/InkvecTheory/InkvecTheory/Naturality.lean`): when a merge keeps the true boundary drawable, the merged least-squares fit is at least as close to the truth for every noise realisation (`natural_model_closer`), the gain is exactly the noise in the removed directions (`natural_model_gain`), the merge test reads only that noise (`merge_chi2_increase`), and each parameter keeps one unit of noise variance (`noise_absorbed`: `Σᵢ ‖P bᵢ‖² = dim K`).
- **`bench/theory`**: `attribution.py` (where each icon's dE00 comes from: edge band by smooth, corner and junction, interior flat, shaded, blobs), `params_diag.py` (where the parameters go, against the artist's file) and `naturality_diag.py` (parameters an artist would not write: collinear vertices, straight cubics, co-circular arcs, broken continuations).
- **Noise measured at the edges, per image (Quality, soft or lossy intakes only).** Where the colour path finds an intake soft or lossy (wide edges, ringing, a lossy container), the boundary evidence now measures the intake's noise from its own edges: rounding as the base, replica windows counted once, the rest from the fourth differences of consecutive window sums (winsorised, geometry gated out, per class), the tail as Student-t degrees of freedom, a point-sampling renderer's lattice read from axis-aligned edges. Above three levels of edge noise `ColorTrace::noise` carries the result as `inkvec_core::noise::NoiseModel` for the representation chain; below it, and on every clean intake, it is `NoiseModel::clean()`. Nothing in the pipeline reads it yet, so traced files are byte-identical to the previous build on all eight gate conditions; a clean intake does not even take the measurement. Folding it into each boundary point's `σ` is opt-in (`INKVEC_NOISE_FOLD=1`) until the fitter reads it with a robust loss: with today's fitter it trades fidelity for simplicity on `web` (dE00 +2.8 %, geom +1.7 %, turning −5 %, parameters −1.4 %). On a lossy intake the windows read luma (4:2:0 chroma bleeds), their inks are plateau medians, and they span the observed ramp. The truth's score on the `web` tier falls from `χ²/M` 150 to 3.1 (1.8 under Huber). The evaluator gains the blur forward model (`½ μ₂ A''`, `window_sum_resampled` and two companions proved in `Windows.lean`), Huber's robust cost, stroke bands and per-layer compositing at junctions (A2), and `EdgeScorer`, the dynamic program's window partition by point index (`docs/theory/chain-boundary.md`, "Phase 2, milestone 2").
- **The boundary evidence and its likelihood** (`inkvec_core::likelihood`, `inkvec_trace::evidence`; not yet called by the pipeline, output unchanged): every partial pixel between two flat inks in exactly one column or row window whose unmixed sum is the left face's exact area there (`window_sum_eq_area`, proved), so any candidate curve (lines, Béziers, arcs drawn as usvg converts them) is scored by `χ²` over windows, calibrated at `χ²/M` 0.97 on exact 8-bit renders; per-pixel terms at junctions (with arms in cyclic order and possible continuations) and at corners; corner proposals from the fourth difference. Runs and corner proposals are accepted only by checkers generated from `Gen/Evidence.lean`. `bench/theory/renderer_floor.py` measures what the corpus intake adds beyond quantisation, per family and tier (`docs/theory/chain-boundary.md`, "Phase 2, milestone 1").
- **`bench/theory`**: an exact-area rasteriser (font-rs's accumulation in float64) and the scripts that score boundary readings, and inkvec's stage 07, against exactly known geometry.
- **Half-turn symmetry.** A drawing that is its own 180° rotation about the image centre, and no mirror image, now comes back exactly so (`bench/cases` `mirror_r`, Quality and Fast), through the same pairing, confirmation and averaging as the mirrors.

## [0.2.7] - 2026-10-08

### Fixed

- **Centerline tracing (Line art toggle, `--strokes`) recovers real-world line art and complex drawings (#25).**
  - **Width spread gate accommodates natural line variation.** Stroke measurement previously rejected any stroke whose MAD width spread exceeded `TAU_WIDTH * sigma_meas` (only ~0.21 px), falsely rejecting uniform-looking strokes whose width fluctuates slightly (0.25–0.35 px, ~5–7%) from raster discretization, anti-aliasing phase, and natural artist pen pressure. Added `DEFAULT_MAX_WIDTH_REL_SPREAD` (20%) to `Criteria` and `GRAPH_CRITERIA` so realistic line art strokes are accepted while strictly continuing to reject true tapers (>35%) and filled shapes (>50%).
  - **Multi-branch line art with close junctions is preserved.** The CLI `--strokes` path now uses `GRAPH_CRITERIA` (`min_edge_aspect: 0.5`, `spur_factor: 0.25`), preventing skeleton edges between close junctions from being pruned by the former 3.0 aspect ratio floor.
  - **Stroke balance gate incorporates round cap area.** Round caps now add `(π/4) * width²` to `ink_draw`, matching the geometry SVG actually renders.
  - **Skyline underflow fix.** Fixed debug underflow on small image heights in `ribbon/skyline.rs`.
- **A stroke too thin to reach full opacity keeps its ink on a transparent ground (Quality).** Box filtering leaves a 1.2 px stroke at 0.990 alpha, and the palette asked every ink below 1.0 for an interior it cannot have, so it traced the glyph from its anti-aliased fringe and lost both counters (`bench/cases` `glyph_ring_bar`). From 0.98 up an ink now counts as opaque. On all 1386 icons of `bench/alpha_eval.py`, 18 traces change (11 better, 7 worse) and the means are unchanged.
- **New tests pin what already held:** the fitters and primitive fits are equivariant under quarter turns and mirrors, the boundary solve's gradients match finite differences, and degenerate input (empty, coincident, collinear, non-finite) is handled.
- **The test suites run anywhere.** No test shells out to Python or reads the wall clock, the server's healthcheck tests no longer race on `INKVEC_PORT`, and `cargo doc` builds again (`inkvec-fit`'s internal stages stay internal; their tests moved into the crate).

## [0.2.6] - 2026-10-05

### Changed

- **Quality mode traces much closer to the artist's file.** Against v0.2.4 on the regression gate, Quality dE00 is −16.3 % at 128 px, −13.3 % at 512 px and −7.8 % at 512 px opaque. Parameters fall 1.9–4.2 % at the same time, and curves turn no more. Fast is −1.6 % / −0.2 % / −1.8 % with 1.6–4.3 % fewer parameters. Quality takes 1.17× v0.2.4's time at 512 px and 1.06× at 128 px; Fast's time is unchanged.
- **The boundary solve converges.** It used to stop on the size of a backtracked step, often long before the optimum. It now uses a Moré–Thuente line search and stops on the projected gradient and the relative decrease (Byrd et al. 1995), within 64 iterations.
  - When a step folds two boundaries across each other, only the boundaries in the new crossing are backed off, not the whole solve.
  - Pixels that two boundaries share now count in the fit.
  - Art that touches the image border is padded by 2 px while it is fitted, then cropped. Edges at the border are now fitted like any other; before, they scored up to 20 % worse.
  - On its own, this change measures dE00 −12.2 % at 128 px and −6.2 % at 512 px, and −15.6 % on the held-out icons. Material icons, which regressed at 512 px in 0.2.4, are 4.9 % better. A trace takes about 1.2× as long at 512 px.
- **Gradients are recovered as the artist drew them more often.** Radial gradient centres are searched under a free profile (after Chakraborty et al. 2025), not a straight ramp, with a Levenberg–Marquardt fit. Two regions are not merged across an edge. A gradient the writer would paint flat is refused, and its interior stops are placed together.
  - Of 168 gradient icons, 50 % are now recovered as one gradient (42 % before) and 24 % are painted flat (30 % before).
  - On its own, this change measures dE00 −3.9 % at 512 px.
- **A shape that is its own mirror image comes back symmetric.** An outline that crosses its own symmetry axis is fitted on one side and reflected, when that describes it as cheaply. lucide/beaker's mirror residual goes from 2.1e-4 to 3.3e-5.
- **Upscaled input is undone before tracing.**
  - A nearest-neighbour upscale by any factor of 2 or more, including non-integer factors like 3.5×, is inverted exactly, verified pixel for pixel. Before, only integer factors were. At 3.5×, dE00 falls from 1.21 to 0.35 and parameters from 14× to 1.3× the artist's.
  - Quality mode reduces smoothly resampled input (bicubic or Lanczos, 3× or more) back toward its source size, unless the image has native-sharp edges such as a glow. Bicubic 4× improves 33 %.
  - Clean input is byte-identical. `--no-unblock` and `--no-soft-intake` turn these off.
- **Crossing outlines are repaired locally.** When two fitted curves cross, the fit adds a vertex beside the crossing instead of halving the whole edge's span. Fewer rings stay crossed (14 → 11 on the screen set), and openmoji icons use 4.5 % fewer parameters at 128 px.
- **Fast mode keeps sharper corners where the drawing has them.** Its corner threshold went from 0.25 to 0.1 px: dE00 −1.5 % and parameters −4.3 % at 128 px, at the same speed.
- **`--mode balanced` (opt-in), between Fast and Quality.** Fast's front end, plus the boundary solve capped at 8 iterations and a finer fitter. It closes 62 % of the error gap from Fast to Quality at 128 px and 37 % at 512 px, at Fast's parameter count, in 1.2–1.7× Fast's time (Quality takes about 20×). Above 1024 px it runs as Fast. Studio offers it as a third engine.
- **`--detect-strokes` (opt-in) writes stroke-drawn shapes as a centreline and one stroke width.** Line icons come back near the artist's own parameter count. On the gate: dE00 −9.4 % at 128 px and −6.8 % at 512 px, parameters −20 % to −32 %, for about 1.5× the trace time. It stays opt-in until that time comes down.
- **`--hypotheses` (opt-in) traces three structural alternatives on hard icons and keeps the one with the shortest description** (Rissanen 1978): blend absorption off, a matte instead of native alpha, a tighter merge distance. dE00 is −6.0 % at 128 px for 3.6× the time.
- **Quality mode's palette matches the artist's more often.** On the regression gate, dE00 is −2.0 % at 128 px and −1.4 % at 512 px. The 512 px opaque condition and Fast mode are unchanged.
  - **One ink stays one colour on upscaled input.** A resampling filter's overshoot rim around a shape was admitted as a second, slightly brighter ink. Such an ink now needs an interior of its own. On the gold crest sample, three golds and notched dots become one gold and 14 clean circles, and the file is 64 % smaller.
  - **Flat fills of one ink are written as one colour.** A flat face within 0.5 dE00 of its ink's best-evidenced face takes that face's colour. On upscaled input, duplicate fills fall by half.
  - **A rare colour is kept when the image needs it.** A rare candidate becomes an ink when enough of its pixels cannot be explained as a mix of the inks around it, after Aksoy et al. 2017. Before, admission depended on the colour's share of the whole image.

### Fixed

- **The regression gate's turning axis measures what it says.** It read every `x,y` pair in a path as a point. An arc's radii and flags became points, and most traces write arcs: 215 of the 246 screen-set traces. One polyline also ran through every subpath, and `<rect>` and `<circle>` were not read at all.
  - Paths are now read command by command, arcs as the cubics they stand for, each subpath on its own, primitives included (scorer version 3).
  - The v0.2.4 baselines were re-recorded with it on both platforms. dE00 and ratio are unchanged.

## [0.2.5] - 2026-10-03

### Changed

- **The regression gate measures where users are, and can fail again.** Its baseline had gone stale enough to pass a 13 % regression.
  - **Conditions:** the gate scores the 246-icon screen set in six conditions: Quality and Fast, each at 128 px, 512 px with transparency, and 512 px opaque.
  - **Baselines:** per-platform baselines from v0.2.4.
  - **Verdict:** each change gets a paired bootstrap interval (Koehn 2004) and a non-inferiority test (Lakens 2017). Margins are dE00 1 %, turning 2 % and parameter ratio 3 %.
  - **No "inconclusive":** where the set cannot resolve a margin, the margin is floored at the smallest change it can detect (Card et al. 2020), and such a pass is reported as "within-noise".
  - **New floors in CI:** coverage and mutation floors, and the 42 hard cases as a ratchet.
  - **Scoring fixes:** the reference-render cache now scores the same warm or cold. `gt_diff.py` no longer ignores inherited strokes.
- **Quality mode fits curves faster, with the same output.**
  - The curve-merge search screens candidates on a provable bound (Bei & Gray 1985) and samples from cached partial sums.
  - The image frame's dynamic program is skipped when the rectangle provably wins.
  - Each boundary's primitive search runs beside its dynamic program.
  - Curve fitting takes 0.60× the time at 128 px and 0.80× at 512 px. Studio Lite's whole trace takes 0.79×.
- **Studio Lite is faster and runs on every core.**
  - A bounded thread-caching allocator (after TCMalloc and Hoard) removes the global lock that made the threaded build slower than one core on gradient icons. Traces take 0.52–0.75× the time, with identical output.
  - The compiled WebAssembly is cached by the browser: a repeat visit's first trace goes from about 2 s to 1 s.
  - The thread pool starts after the app is shown: cold boot 2.6 → 1.4 s.
  - On the Space, the Studio opens in its own tab, where it can use every core; a dropped file follows in the URL fragment.
  - A large image shows a Fast draft first: the first drawing at 2048 px takes 0.5–0.7 s instead of 3–22 s.
- **Rings are wound by their nesting depth, and SVGs no longer need `fill-rule`.** Files render the same in tools that ignore the rule (85 rendered wrong before) and are 3.3 % smaller. Where two same-colour rings overlap by a sliver, 9 icons now paint that sliver, which matches the artist in 6 of the 9.
- **`--minify` keeps arcs.** The screen set shrinks from 541 KB to 478 KB, pixel-identical; SVGO now finds 1.1 % more to remove, not 12.6 %.
- **A gradient is drawn flat only when every stop is imperceptible**, not just the two ends. At 512 px, 7 icons are better and none worse.

### Fixed

- **`--layers`:**
  - It turned some hair near-black.
  - It painted layers front to back. On its own test case dE00 was 2.90; it is 0.05 now.
- **Studio accessibility:**
  - 0 axe violations in every checked state, light and dark (24–90 before);
  - the export sheet and other panels are real modal dialogs;
  - keyboard pan and a keyboard wipe slider;
  - a usable phone layout;
  - a bad first file shows an error instead of nothing.
- **Studio:**
  - The status line names the engine that drew the result; a Fast draft was labelled Quality.
  - "Open in its own tab" brings the open image along.
  - The phone tip no longer covers Export.
  - A photo shot sideways is shown at its upright size, and previewed as the tracer reads it.
- **A lone small shape on a clear canvas is drawn.** A 50 px² disc on a transparent 128 px canvas came out as an empty SVG; two guards each discarded it. The palette's rarity floor now lets the first visible ink through. The intake no longer reads a near-empty image as 8× oversampled: the round trip must also keep the image's detail.
- **Fast mode no longer collapses a run that turns back on itself.** A piece that U-turned left the curve optimiser with no valid path, and the whole run became one cubic: a radial gradient at 512 px scored dE00 10.6, and now scores 0.06. A ring is never merged into a single cubic.
- **Light paint features are not drawn invisible.** The carve stage could name a light feature after the clear ground's ink and draw it at opacity 0; it now takes the nearest visible ink.
- **`--sr auto` without an upscaler traces directly** and says so, as `--restore auto` does; `--sr on` still fails.
- **Input the tracer used to refuse, crash on or draw wrong.** On the regression gate every output is byte-identical.
  - **Photos taken sideways** are traced upright: the EXIF orientation is applied. A rotated phone JPEG's dE00 was 2.9–17.6; now 0.03–0.44, the same as the untagged file.
  - **Embedded ICC profiles** are converted to sRGB. Gamma-1.8 PNGs average dE00 0.85 → 0.12. Files tagged with an ordinary sRGB profile are unchanged.
  - **A file with the wrong extension** (a JPEG named `.png`) is decoded by its signature.
  - **A zero-wide image** is refused with a decode error instead of a panic.
  - **Large images:** with `--max-dim`, decodes may use up to 1.25 GiB, so a 12000 px RGBA image is traced instead of refused.
- **Pathological images finish, in bounded memory.**
  - The boundary solve is skipped when its tables would pass a memory budget. A 512 px pixel checker peaked at 557 MB; it now peaks at 35 MB. A 512 px stripe pattern crashed; it now traces.
  - The gradient merge has a deterministic work cap and checks `--time-budget` inside each wave. Eight photographs that ran past 10 minutes now finish in 39–78 CPU seconds.
  - Past 65,535 faces, the smallest regions are merged into a neighbour; before, they were all folded into one face.

## [0.2.4] - 2026-10-01

### Changed

- **Fast mode is several times faster, with the same output.** It went through the same process as Quality mode: each hot spot was measured, described precisely, matched to published work, and rewritten. The papers are cited in the code, with labels saying whether the code implements a paper's method, was inspired by it, or is our own. On large images the wall time of a whole CLI run fell 3.6× to 4.2×:

  | Input | Engine time | Whole CLI run |
  | --- | --- | --- |
  | 7 opaque images at 2048 px | 161 → 31 ms | 245 → 69 ms |
  | 3 transparent images at 2048 px | 157 → 26 ms | 355 → 85 ms |
  | 51 images at 512 px | 17.1 → 6.6 ms | 42 → 26 ms |
  | 246 icons at 128 px | 4.3 → 2.5 ms | unchanged (process start dominates) |

  - **Region clean-up** (slivers, rims, same-ink merge, specks, faces) now works on row runs instead of pixels, and writes the face ids once. At 2048 px it went from 76 to 4 ms. Methods: Lemaitre & Lacassagne 2020; Wu, Otoo & Suzuki 2009; Salembier & Serra 1995.
  - **The palette** builds its histogram in parallel over row runs. This is exact because sums of 8-bit values are exact in 64-bit floats. It also keeps state only for occupied bins (Podlozhnyuk 2007; Henriksen et al. 2020; Briggs & Torczon 1993). At 2048 px it went from 45 to 6 ms.
  - **Intake** reads the file once and widens 8-bit samples through a table, in parallel. Matting runs in place. The check for pixel-upscaled images now tests only the factors that divide the gcd of the positions where pixels change.
  - **Transparent images** skip alpha-ramp fits that provably cannot succeed, and fit the rest in one pass. At 2048 px the transparency pass went from 95 to 13 ms.
  - **Shared with Quality mode:** the planar map is built from row runs, with a radix-sorted incidence table (He, Chao & Suzuki 2008). Sub-pixel refinement runs in parallel per vertex (Blelloch et al. 2012).
  - **The fitter** skips polygon sides that cannot win (Morin & Marsten 1976) and scans exact straight runs in closed form. Long edges scan in parallel. At 2048 px it went from 26 to 5 ms.
  - **Output:** unchanged byte for byte in both modes on 1,051 traces, covering JPEG, WebP, 16-bit, upscaled and oversized inputs and the cutout, monochrome and no-background modes. The one intended change is the image frame, below.
- **Fast mode writes the image frame as a rectangle.** It used to end in a small curve that cut off one corner. This saves 6 parameters on every opaque image with a background. dE00 is unchanged or better: 0.3641 → 0.3640 on the screen set, 0.3632 on held-out icons.
- **Quality mode is much faster, with the same output.** Each hot spot was measured, matched to a published method, and rewritten so that it reproduces today's SVG byte for byte. The papers are cited in the code.
  - **Palette and labels:** worked out once per distinct colour instead of once per pixel (Celebi 2011; Swain & Ballard 1991). Each candidate's claimed pixels are computed once (Korn & Muthukrishnan 2000). Connected components use run-based union-find (Wu, Otoo & Suzuki 2009). The palette is 12× faster on the 246-icon screen set.
  - **Curve fitting:** the unread χ² of the ellipse candidate is gone. The curve merge stops scoring a candidate once it cannot win (Bei & Gray 1985), and never re-tries a run it has already turned down (Garland & Heckbert 1997). The fitting stage is 47 % faster on the screen set.
  - **Curve-fitting DP:**
    - A candidate curve is skipped once a provable lower bound shows it cannot win (Morin & Marsten 1976).
    - A curve's error stops being summed once the outcome is settled (Rakthanmanon et al. 2012).
    - The table is filled endpoint by endpoint, trying the likely winner first.
    - The DP's CPU is about halved on the screen set, and cut to 0.43× on the 2048 px globe.
  - **Gradient fills:** one set of predictions is shared by all three scores. The small solves run on the stack, and unions no longer copy their members.
  - **Overall:** the whole trace is about 1.8× faster on the screen set. On the 2048 px globe it went from 1.29 s to 0.84 s.
- **Quality mode traces closer to the source.** The boundary solve now compares the SVG with the image over a narrow band of pixels round every boundary, not only the pixels a boundary cuts.
  - Each pixel's coverage is exact box coverage, accumulated row by row, so the score no longer jumps when a boundary leaves a pixel. The narrow band follows Chan & Vese 2001 and Adalsteinsson & Sethian 1995; the row accumulation follows font-rs and Manson & Schaefer 2011.
  - The solver is L-BFGS with a backtracking line search, run separately on each independent part of the boundary (Liu & Nocedal 1989; Nocedal & Wright 2006; Lewis & Overton 2013).
  - The fold guard counts crossings as a spatial join (Dittrich & Seeger 2000).
  - **Screen set:** mean dE00 0.1557 → 0.1425, better on 155 icons and worse on 82; the worst tenth 0.5009 → 0.4665.
  - **Held-out set:** mean dE00 0.1476 → 0.1366, better on 105 and worse on 45; the worst tenth 0.4601 → 0.4224.
  - DISTS improves on both sets. Path counts barely move: 1.488 → 1.503 × the artist's on the screen set, and 1.475 → 1.471 on the held-out set.
  - It is faster too. On 80 screen-set icons the solve went from 28.7 to 7.9 ms, and the whole trace from 162 to 131 ms. On the seven 2048 px images the solve went from 320 to 227 ms.
  - Fast mode's output is unchanged.
- **Gradient stops are placed on the 3-decimal grid the SVG writes them to.** Samples are binned once, and every offset is priced exactly from running sums (Hudson 1966; Bai & Perron 2003; Chakraborty et al. 2025). The band merge on a gradient emoji went from 721 to 507 ms. Mean dE00 is slightly better: 0.15635 → 0.15572 on the screen set, 0.14802 → 0.14761 on held-out icons. Only gradient icons change.
- **The code explains itself.**
  - About 900 functions across the engine, the bindings and the Studio gained or improved their doc comments: they say what they compute. The mathematical ones give the formula with every symbol defined, the units, why the method was chosen, and the edge cases.
  - Every source file opens with where it sits in the pipeline.
  - `inkvec-trace`'s crate docs list the Quality pipeline stage by stage, and `native.rs` has a table of the functions it mirrors for transparent images.
  - Wrong or stale comments were corrected where they had drifted onto the wrong item or described the opposite sign.
- **Long functions split into named stages.**
  - The SVG writer (`emit_color`, 1,011 lines) and the colour finish (`finish_color`, 639 lines) are now documented stages with small context structs, as are the gradient band merge, the sub-pixel refinement, the palette, smooth-join snapping and about 40 others.
  - Functions over 100 lines: 38 → 8. The longest file: 1,722 → 1,693 lines.
  - The module cycle in `inkvec-cli` is gone.
- **Output is unchanged, byte for byte.** Checked in Quality and Fast on the 246-icon screen set, in monochrome, editable, minify and line-art modes, and on 582 minify and fabrication cases.
- **Library code no longer prints or panics on the way.** Debug output goes through one gated channel. Unwraps in `inkvec-fit` and most of `inkvec-trace` became real handling or a stated reason.

### Added

- **Studio tests.**
  - 118 unit tests (Vitest), run in CI.
  - The trace bookkeeping is now a pure module (`lib/traceflow.ts`) whose every race is tested: crossing start replies, results arriving before their start reply, Cancel undone by a queued trace, stale generations.
  - `main.ts` and `rail.ts` are split into smaller modules.
- **42 engine tests** for the upscaler, denoiser, WASM and server code, which had the least coverage.
- **`tools/prepush.py`**, the no-build CI checks in about a minute, and `tools/install_hooks.py` to run it before every push. See CONTRIBUTING.md.

### Fixed

- **Studio:** the tenth preset's tooltip names its shortcut, Ctrl+0.

## [0.2.3] - 2026-09-28

### Added

- **Black & white and black-on-transparent output** (`--monochrome`, option `monochrome`;
  issue #24). The finished colour trace is redrawn in two tones: the artwork as one black
  even-odd path, the background white -- or, with `--no-background`, fully transparent, so
  the counters of letters are real holes. The edges are the colour trace's own, so there is
  no pale anti-aliasing fringe and a light colour on white (yellow) is kept. The background
  is the colour covering most of the image border (or transparency); a shape takes the
  opposite tone of what it sits on unless it is the same colour, so white-on-black art comes
  back as black letters and lettering on a coloured panel is knocked out of a black panel.
  Works in both engines. `--bilevel` (tone by lightness) is unchanged and takes precedence.
- **Studio: One colour and its presets.** A "One colour (black)" switch under Colour, and two
  presets and wizard tiles: *One-colour logo* (black artwork on white) and *Black, no
  background* (black artwork on transparency). The older two-tone mode is renamed to say what
  it does, *Two tones by lightness* / the *Two-tone scan* preset, so the two are not confused.
  Cmd/Ctrl+1 to 9 and 0 pick the ten presets.
- **Studio: paste an image with Ctrl+V** (Cmd+V) in the desktop app, as Studio Lite already
  could: a screenshot or a browser's "Copy image" opens without saving it first.
- **Studio: dark artwork on a transparent background is previewed on a light checkerboard**, as
  the Minify tab already did, so black-on-transparent output is visible on the dark stage.
  Only the preview changes; the SVG stays black on true transparency.
- **Studio: the colour difference ignores a background removed on purpose.** With Transparent
  background on, pixels the SVG leaves fully clear are left out of the dE00 numbers and the
  difference map; the removed ground used to read as a mean dE00 above 30 (a black signature
  on white scored 31.9).
- **Studio: live progress while a trace runs.** The elapsed time counts up ten times a second
  from the moment a trace is asked for, and the stage the engine is running shows the moment
  it starts, with its own running time and, for the long loops, how far through it is
  (boundaries fitted, boundary-solve iterations, gradient merge rounds, palette candidates,
  ring-repair rounds). An engine log in the bottom right of the stage lists every stage with
  its start time and duration and what the engine noted on the way (inks found, gradient
  fills, faces and boundaries, the solve's energy); it collapses to one line and keeps the
  last trace's log once it has landed. Both the desktop app and Studio Lite.
- **Engine: `inkvec_core::progress`,** a per-trace progress and cancellation seam: stages
  report when they begin as well as when they end, the long loops count through their work,
  and a cancelled trace unwinds at its next report. With nothing installed (the command line,
  the library, every binding) the output is byte-identical and each report is a thread-local
  read.

### Fixed

- **Studio: a new trace stops the old one.** Changing a setting, a preset, the engine or the
  image, or pressing Cancel, used to leave the abandoned trace running to its end, holding
  the only trace slot, so the trace wanted next waited behind it: up to the whole length of a
  long Quality trace. The old trace now stops at the engine's next report (median 0.66 s on a
  1672 px poster in Quality under load, against a median 47 s wait before; Fast about 10 ms).
  A trace already making the very drawing asked for (a small image's draft before its final,
  a Minify or Margin change) is let finish and then served from the cache. In Studio Lite a
  superseded trace is stopped by replacing the engine worker once it has run as long as a
  restart takes, and at once on Cancel or a new image.
- **Studio: batch Cancel and wizard previews stop the trace in flight**, not only the next.
- **Studio: races around the trace in flight.** Cancel no longer comes back 800 ms later as
  the queued full trace; a trace finished so fast (a cache hit) that its result arrived
  before the reply to the command that started it no longer leaves the Studio tracing for
  ever; two starts whose replies cross can no longer put the older one in charge; a snapped
  repaint of an older result no longer ends the trace running after it; opening an image
  mid-trace no longer leaves the old trace's state behind.

## [0.2.2] - 2026-09-27

### Changed

- **Fast mode is as fast as VTracer, with far fewer points.** A 1672×941 poster traces in
  0.21 s (it took 2.4 s; VTracer 0.27 s) with 8,798 coordinates instead of 47,548 (VTracer
  26,306), and closer to the image (dE00 0.989 -> 0.905); a serif "G" that took 677 anchors
  takes 29. Anti-aliased rims around small text merge into the inks on either side, inks the
  eye cannot tell apart merge, and the speckle floor grows with the image, so outlines are no
  longer cut into short pieces. Over 13 images Fast is 0.81x VTracer's time at 1024 px and
  0.86x at full size, and writes fewer coordinates than VTracer on every test set.
- **Writing the SVG is much faster in both modes**: working out which face lies inside which
  measured every ring again for each pair of faces; each is now measured once (1.6 s -> 6 ms
  on that poster). The output is unchanged, byte for byte.
- **Studio: the Tune tab shows what the chosen engine reads.** In Fast, the eight controls
  only Quality uses (precision, time limit, fewer paths, repair crossing rings, curve cost,
  smooth-join angle, match repeated shapes, match threshold) are hidden, and one line says
  how many more Quality has. They come back under Black & white or Line art, which take the
  same route in either engine. Hidden controls keep their values and presets still set them.
  Which control each engine reads was measured by tracing both engines at different values,
  and is held in one place with a test against the engine's own list. The Custom wizard
  follows the same rule.

### Fixed

- **Fast mode no longer paints black text in another ink's colour.** The grey edge pixels of
  dark text on a light ground are nearer a saturated colour used elsewhere (a red, say) than
  they are to black or to the ground, so they were labelled with it; and text too thin to have
  any flat pixels never got a black ink of its own. A pixel now takes an ink it could be made
  of, and a thin colour becomes an ink when enough of its pixels touch their own colour and it
  is not a mix of two others. On 50 brand logos the invented-colour pixels go from 5,799 to 0
  and mean dE00 from 0.128 to 0.108; Fast's mean dE00 on the 246-icon screen set goes from
  0.375 to 0.364. Quality mode is unchanged, byte for byte.
- **Studio: Reset on the Detail group** no longer switches the engine back to Quality.

## [0.2.1] - 2026-09-27

### Added

- **Studio: Quality or Fast**, one choice beside the Denoiser in the Result rail, in the
  desktop app and in the browser. Quality is the tracer as before and stays the default;
  Fast traces each shape in one pass, for previews, batches and very large images. The
  choice is remembered with the other trace controls, and in Fast the Tune controls that
  steer only Quality's stages say so.

### Fixed

- **Inkvec Studio for Apple-silicon Macs** is in this release. 0.2.0 shipped without its
  `.dmg` and `.app`: the build script expanded an empty argument list, which the macOS
  runners' bash 3.2 treats as an error, and the release carried on without that row. The
  Intel Mac app, and the command line on every platform, were not affected.
- **The Studio's third-party notices** come out the same on every machine that writes them;
  build scripts and proc macros, which cargo resolves for the build machine, are listed once
  for all platforms and marked as build tools.
- **Continuous integration** is green again: the PHP and Studio tests know the `mode`
  option, the bundled guide is checked with the Markdown and Pygments it was built with,
  and the Studio's Rust is formatted.

## [0.2.0] - 2026-09-26

### Added

- **Fast mode (`--mode fast` / `mode: "fast"`)**: A Potrace-speed mode that skips subpixel refinement,
  boundary optimization, and iterative MDL segment fitting while sharing the planar map, color palette,
  and native transparency handling. Ideal for real-time preview and throughput-critical pipelines.
- **Fitting and gradient evaluation optimizations**:
  - `Cubic::dist2_lanes`: Projects four sample points onto cubic Bézier segments in parallel.
  - `FillEval`: Hoists invariant color-stop linear conversions and ellipse rotations out of inner pixel loops.
  - Parallel knot grid candidate evaluation in `fit_mid_stops` via Rayon.
- **Comprehensive test harness & CI policy**:
  - 25 unit tests pinning CIEDE2000 against Sharma's 34 published reference pairs.
  - 13 unit tests covering boundary solve subpixel refinement.
  - 20 unit tests covering linear, radial, and elliptical gradient fits.
  - 33 unit tests for native alpha palette, resolving edge blend slivers and stop composition.
  - `deny.toml` policy asserting clean license compliance with MPL exceptions.
  - `cargo-machete` automated dependency audit integrated into the quality ratchet.
- **Colour groups** (`--merge-colors`, and `merge_colors` in `inkvec::Options`, so every
  binding and the HTTP service have it from the generated schema): draw several fills as
  one, so the shapes between them join instead of staying separate faces with a traced
  boundary between them. `'#c0392b,#e74c3c;#2c3e50,#34495e'` merges each `;`-separated
  group into its most-used member, `=#hex` into a named colour, `=@n` into the n-th
  member; a gradient is its stops joined by `>`, and a group whose target is a gradient
  becomes one gradient of that kind fitted to each merged region's own pixels. Colours
  are matched to the nearest fill of a first trace, so a colour picked off the output
  works; the merged image is traced again, so a run with groups costs one extra trace
  and a run without them is unchanged (246/246 gate icons byte-identical). The code
  generators learned string options for it (Python, TypeScript, Go, Swift, PHP, C#,
  Java, OpenAPI), and the server passes string query parameters through instead of
  dropping them.
- **`--uncertainty <file>`** (and `--uncertainty-k`, default 2): also write where each
  traced boundary could be, as an SVG that overlays the trace -- every edge a band k
  sigma either side, sigma measured from the pixels, mean and max sigma as data
  attributes. Colour path only; the trace itself is unchanged. On a clean 128-px emoji
  the median edge sigma is 0.09 px; the same image as JPEG q20 reads 0.50 px.
- **`inkvec-fab`**, a new crate, and **Studio's Fabricate tab**: prepare any SVG for a
  cutter, in millimetres. Modes: one colour, layered vinyl (each colour runs under the
  ones above by the bleed, with registration marks), inlay, print-then-cut sticker
  (offset contour, print bleed), stencil (islands bridged), and Lines (pen, scoring
  blade or laser line: each line drawn once along its centre, strokes in the file used
  as drawn, filled shapes through the tracer's centreline analysis with a per-region fit
  check). Kerf compensation, mirror for heat-transfer vinyl, weed border, thin-part
  removal, a size-check square, file units in mm or pixels at 96 or 72 per inch.
  Preflight draws what will go wrong (parts and gaps narrower than the minimum feature,
  specks, gradients and translucency, node counts) before it goes wrong. Output: an SVG
  per sheet and a combined file (contours refitted as lines and cubics), DXF R12 with
  curves as true arcs (biarcs written as polyline bulges), GRBL G-code with G2/G3 arcs
  (laser mode, power, speed, passes, holes first), and dogbone reliefs at inside corners
  for a router bit, with a warning where the bit cannot reach.
- **Studio: colour groups in the palette**. The palette shows flat and gradient inks
  (gradient inks with the same stops count once, and each ink's share is measured from
  a render, not credited to the nearest flat colour). Drag an ink onto another to group
  them, onto a group to join it, out to leave; without a pointer, tick inks and press
  Merge. A group becomes its most-used member, a chosen member (a gradient member is
  extended over the group) or a custom colour, and re-traces like any control.
  Suggestions are proposed from each full trace (complete-linkage clustering at dE00
  2.0; gradients compared by their stops) and never applied until accepted. Groups
  belong to the open image: presets, saved preferences and batch never carry them.
  Hovering or focusing an ink, group or member singles its fills out in the vector pane.
- **Studio: Certainty view** beside Fill, Wireframe, Anchors and Handles: the engine's
  confidence bands over the trace, coloured sure (under 0.1 px), soft (under 0.3 px)
  and unsure, with a legend.
- **Studio: Auto or Custom on every image opened**. The automatic trace starts as
  before, and a card over the stage offers to keep it or customise; Custom walks
  through what the image is (live previews of each preset), clean-up (for lossy or
  noisy input), colours (the colour-groups palette), detail and shape, side by side
  with Auto's trace. "Auto chose" explains what Auto used and offers one-click
  alternatives. Settings has "When an image is opened": Ask, Auto only, or Custom.
- **Studio: rebuild a messy SVG by re-tracing it**. Vectorize opens an SVG, and the
  Minify tab has "Rebuild it clean by re-tracing": the SVG is rendered at 1024 px with
  exact edge coverage and traced as any other source. On 20 emoji run through VTracer
  0.6 the rebuild has 40% fewer nodes and 25% fewer paths, and is as close to the
  artist's file or closer (mean dE00 1.393 -> 1.356).
- **Studio: a "Trace transparency" switch** (Colour group), on by default as before; off
  composites onto a matte first.

- **Inkvec Studio Lite**: the Studio's whole interface in a browser tab, for the Hugging Face
  Space. The backend's platform-independent half is now a shared core (`studio/core`) that the
  desktop app wraps in Tauri and the browser wraps in a Web Worker as WebAssembly
  (`studio/wasm`, threaded where the page is cross-origin isolated); the frontend switches
  transport at build time and keeps every command and event. Vectorize (drafts, the wizard,
  palette and colour groups, export as downloads), Minify, Fabricate and the denoiser (ONNX
  Runtime Web) work; batch, the command-line install, the context menu and the update check
  are desktop-only and hidden. Full screen and "Open in its own tab" in the top bar.
  `npm run build:web` in `studio/` builds the site; `scripts/deploy-space.py` uploads it.
  In Hugging Face's frame a thin rule separates it from their header; "Inkvec home" returns
  to the front page and "Desktop app" points to the releases. It has a loading screen of its
  own, one bar driven by the engine's real download and start (it opens in about 1 s instead
  of about 3 s). The denoiser's model and ONNX Runtime Web download in the background from
  the moment the page loads, into Cache Storage (not with the browser's Save-Data on); a
  trace that wants the denoiser sooner shows the download's progress and traces again when
  it is ready.
- **Studio: choices are remembered**, in the desktop app and in the browser: the trace
  controls, the preset, the tab and rail tab, the viewer's modes, export, Minify and
  Fabricate choices, and the desktop window's size and place. Each value is read on its own,
  so one bad value no longer resets the whole file; Reset keeps saved presets.
- **The Space's front page**: what Inkvec is, what is new, and a before-and-after gallery
  of 92 cases in one scrolling panel (50 brand logos, the benchmark's 21 cases, 21 more
  icons and emoji, chosen by a fixed seed rather than by result), with fill, wireframe,
  anchor and handle views, a wipe and an A/B flick against VTracer 1.0 and Trazor, and the
  results tables. `tools/showcase_data.py` rebuilds it with any engine build. The Studio
  (desktop and Lite) has the same gallery as its **Showcase** screen. Third-party logos are
  shown for comparison only; see NOTICE.

### Changed

- **The engine no longer takes settings from the environment.** The crates read 127
  distinct `INKVEC_*` names, 115 of them in the engine and command line, through four
  copy-pasted helpers with three meanings of `0`. Now: 47 were tuned constants nobody set
  and are named constants next to their use; 35 switch experiments and are read only by a
  binary built with `--features research` (the decode stage, saddle merging, the structural
  simplifier, axis and G1 snapping, the free cubic, junction wedges, lossy re-labelling and
  the `ink_ideas` rules, with their knobs); 33 stay -- diagnostics that never change the SVG,
  and the A/B switches the changelog or a benchmark script uses (`INKVEC_BOPT=0`,
  `INKVEC_NO_CARVE`, `INKVEC_NO_ABSORB`, `INKVEC_NO_TAPER`, `INKVEC_GRAD_REGIONS=0`,
  `INKVEC_UNDERLAP`, `INKVEC_NATIVE_ALPHA=0`, `INKVEC_EMIT_DECIMALS`,
  `INKVEC_HARMONIZE_TOL`); 12 are deployment or test settings (server port, model paths,
  contract re-record) and are unchanged. Every one left is read through `inkvec_core::env`,
  once per process, and a switch is off when unset, empty or `0` -- so `INKVEC_NO_CARVE=0`
  now leaves carving on, where it used to switch it off. `JDBG` and `TAPERDBG` are
  `INKVEC_JDBG` and `INKVEC_TAPERDBG`. The full table is `docs/internal/env-vars.md`, and
  `bench/quality.py` fails if a new `std::env::var` appears outside the helper. Default output
  is byte-identical (1,290/1,290 traces across 6 suites), and the release `inkvec` binary is 5.44 MB (-202 KB / -3.6% vs 0.2.0).
- Library API behind the `research` feature now: `inkvec_trace::decode`,
  `inkvec_trace::merge_saddle_faces` / `SADDLE_SIGMAS`, `ColorTrace::decode`,
  `inkvec_fit::merge::{snap_axis_aligned, snap_smooth_joins, PARAMS_AXIS_LINE,
  PARAMS_SMOOTH_CUBIC}` and everything in `inkvec_fit::structural` except `eval_segment`.
  `inkvec_fit::cost::CostModel::STANDARD` is new.
- **Gradients are recovered per region**. A gradient the artist drew across several
  shapes is fitted to each connected region's own pixels, instead of being painted flat
  or bent into one field: on the noto emoji set the share of gradient areas painted flat
  falls from 56% to 30%, mean dE00 0.3596 -> 0.3397 and DISTS 0.0652 -> 0.0576. Every
  other family is byte-identical. Gradient-heavy emoji trace about 1.3x slower.
  `INKVEC_GRAD_REGIONS=0` switches it off for comparison.
- **Side-by-side fills no longer show a seam**. Two fills that share an edge, painted
  next to each other over a third colour, each cover half of the edge pixel, and
  composited in turn they let a quarter of the ground through: a pale hairline along
  every such edge (pie slices, emoji shading). The face painted first now reaches half
  a pixel under the opaque face painted over it, tapering to the junctions and only
  where the upper face is thick enough to hide it. Seam pixels on the screen set fall
  65%; the gate's dE00 improves 2.6% for 1% more bytes. Traces change on purpose
  (`bindings/contract/cases.json` re-recorded); `INKVEC_UNDERLAP=0` switches it off for
  comparison. Along an edge that mixes lines and arcs the arc's ends now move with the
  underlap too (they were pinned, so the reach shrank to nothing beside every arc): the
  hairlines between gradient faces go (one emoji's hair 1723 -> 1048 seam pixels, worst
  0.281 -> 0.076), and seam pixels over the screen set fall a further 15%.
- **The clear ground does not count towards the colour cap**. Traced natively, a
  transparent image's clear ground is an ink of its own, and `--colors 4` left three for
  the artwork. On 10 transparent emoji at `--colors 4` mean dE00 goes 0.457 -> 0.186,
  better than compositing onto a matte (0.230). Nothing changes below the cap
  (246/246 gate icons byte-identical).
- **Faster, with identical output** (each change checked by SHA-256 of the traced SVGs,
  at several thread counts, against the build before it):
  - the multimodel curve fit fills its dynamic program in parallel blocks, replayed in
    order: on 16 large images `fit_dp` 16.2 -> 10.8 s and the ring repair 14.5 -> 5.1 s;
  - the palette reads only the pixels it samples and reads its settings once per
    palette (7.3 -> 2.2 s over the same images), and the boundary solve clears and scans
    only the cells it filled (5.3 -> 3.3 s);
  - Studio measures the quality report in parallel and outside the trace slot, decodes
    each source once, and traces a small image's draft once instead of twice; toggling
    Minify or Margin no longer re-measures the drawing (and Margin no longer moves the
    report's numbers). The main window appears about 0.4 s sooner;
  - Studio's viewer redraws once per result, builds overlays only when they are shown,
    paints anchors on a canvas, and fetches the certainty bands on demand: a result on a
    325 KB drawing is applied in about 25 ms instead of 0.6-1.1 s, and a zoom step
    with anchors on in about 25 ms instead of about 270 ms.
- **`--restore auto` with no restorer to run** (a build without the network, or weights
  that are not on disk) traces directly and says why in the report lines, instead of
  failing the run. `--restore on` still fails without one.
- **The desktop app is now called Inkvec Studio**; "Lite" names only the browser build. Its
  bundle identifier and settings folder (`inkvec-studio`) are unchanged, so preferences carry
  over. On Windows the `.exe` installer removes an existing "Inkvec Studio Lite" (the per-user
  `.exe` install silently, an old `.msi` through msiexec) before installing, asks first if
  it is open, and keeps the right-click entry and the `inkvec` command if they were on. The
  `.msi` installer does not: after it, remove the old one from Settings, Apps.

### Fixed

- **Studio**: opening a file from the system's context menu, or launching the app a
  second time with a file, now opens that file.
- **Studio**: the wireframe stays one pixel wide at every zoom (it was as wide as the
  zoom factor).
- **Studio**: brand-colour snaps belong to the image, so the export (SVG, minified SVG,
  PNGs, favicons, `palette.json`, the asset pack) and every re-trace keep them; pasting a
  brand palette snaps every colour, not only the first.
- **Studio**: exported PNGs keep the drawing's proportions (they were square); favicons and
  the `.ico` stay square with the drawing centred on transparent padding.
- **Studio**: a pasted `rgb(r, g, b)` or `rgba(...)` is one colour, not three pieces.
- **Studio**: a batch row set to the Editable preset traces as Editable.
- **Studio**: Reset settings keeps saved presets, and says so.
- **Studio**: the notices cover the browser build, ONNX Runtime Web included.
- **Bench**: an SVG whose root width and height disagree with its viewBox renders at a
  uniform scale; a non-square logo was squeezed (round dots became ellipses), which is
  what made some halftone logos look badly traced in comparisons.

## [0.1.7] - 2026-09-25

A fix release: minifying anything the 0.1.6 tracer wrote was broken.

### Added

- **`svgmin` in the WebAssembly build**: the SVG minifier reachable from a browser.
  `svgmin(svg, lossless, tolerance_px, judge, corner_degrees, decimals, document)` returns
  `{ svg, report }`; `lossless` picks `inkvec_svgmin::compact` (no segment moved, the picture
  out is the picture in) over `minify` (each path refitted within the tolerance), and the
  report carries `bytesBefore`/`bytesAfter` measured in UTF-8 bytes. Invalid input throws an
  `Error` with `code = "invalid_svg"`. The committed `web/pkg/` needs a rebuild to expose it.

### Changed

- Dependencies: kurbo 0.13, resvg 0.48, sha2 0.11, roxmltree 0.21, tower-http 0.7,
  svgtypes 0.16.
- **Releases are drafts**. A tag push builds every archive and installer into a draft
  GitHub release that a maintainer reviews and publishes; nothing in CI publishes it.
  The two workflows that attach files to the same release (the C libraries, the Swift
  XCFramework) keep it a draft as well -- without that, the action they use publishes
  any draft it finds for the tag once its upload is done.
- **Version copies are checked**. `tools/check_versions.py` fails CI when any file that
  holds its own copy of the version (the npm package and its lock, the Maven POM, the
  OpenAPI document, both wasm-pack packages, Inkvec Studio's manifests, both Cargo.lock
  files, the sibling requirements in `[workspace.dependencies]`) disagrees with Cargo.toml,
  and the release job refuses a tag that names another version. 0.1.6 went out with the
  npm package and the POM still at 0.1.5; they are at 0.1.7 now.

### Removed

- `INKVEC_PARAMS_CUBIC` and `INKVEC_G1_BREAK`: use `--bezier-cost` and `--corner-angle`.
- `INKVEC_CONTENT_SCALE`, `INKVEC_LAYERS`: use `--content-units`, `--layers`.
- `INKVEC_MATTE`, `INKVEC_BOPT_ITERS`, `INKVEC_BOPT_MS`, `INKVEC_NOISE_SIGMAS`,
  `INKVEC_SAME_INK_DE00`, `INKVEC_SIGMA_SCALE`, `INKVEC_WOBBLE_PENALTY` and the other tuning
  overrides listed as class (a) in `docs/internal/env-vars.md`.

### Fixed

- The boundary solve's gridline walk (`boundary_opt::crossings`) stepped `m += 1.0` until it
  passed the segment's far end, which never happens when a coordinate is infinite or so large
  that adding one leaves it unchanged: a trace could hang instead of failing. Such a segment now
  contributes no crossings; a test with a deadline covers infinite, NaN and 1e20 coordinates.
- Fixed native alpha palette bugs (`blend_pairs` index underflow, `bin()` coordinates, `Fade` composition,
  and `fade_chi2` threshold) identified during mutation testing.
- Fixed release draft notes overwriting in `.github/workflows/release.yml`.
- Fixed rustdoc links under `-Dwarnings`, Java POM XML comment syntax, and PHP typed-options test coverage.
- **Minifying Inkvec's own output** (`inkvec-svgmin`, Studio's Minify tab, the `.min.svg`
  export copy, the WebAssembly `svgmin`). Since 0.1.6 every trace
  carries a header inside `<svg>` whose `<metadata>` block has an `rdf:about=""`
  attribute. The document pass removed the `<metadata>` element whole *and* scheduled the
  removal of that empty attribute inside it; edits are byte ranges applied back to front,
  so the inner one shifted the text the outer one then cut, and the cut ran into the next
  element. The first path lost the start of its tag: the file was not XML any more, or a
  shape was gone. On the 246 regression-gate traces, every one was broken before and none
  is after. Nothing inside an element that is removed whole is edited now, and when two
  edits overlap only the enclosing one is applied.
- **`inkvec-restore`** builds against sha2 0.11 (the weights digest is hex-encoded by
  hand; the string is the same).

## [0.1.6] - 2026-09-22

### Added

- Non-minified output carries a generator comment and a Dublin Core `<metadata>` block
  (creator and source, both pointing at `logolabs.org` and the GitHub repository), both
  placed inside the `<svg>` root immediately after it opens. Invisible to every renderer;
  the document still starts with the literal bytes `<svg` and gains no XML declaration,
  since an SVG document is XML on its own and content placed before the root is the part
  most likely to be lost if someone copies out just the `<svg>...</svg>` element. `--minify`
  strips both, as it does everything else that carries no geometry.

- **`--bezier-cost` and `--corner-angle`**, and a per-trace cost model in `inkvec-fit`
  (`inkvec_fit::cost`): what one Bézier segment costs the MDL objective (default 6
  parameters; a line costs 2) and the turn at a join that is charged as a full corner
  (default 10 degrees). Lowering the first draws more curves and fewer straight segments;
  raising the second keeps gentler bends smooth. On the bundled logos a price of 3 with a
  45-degree angle gives 82 curves instead of 48 on the crest, about 20 % more bytes and about
  6 % less pixel error; the effect depends on the artwork. Until now these were process-wide
  and could only be set with `INKVEC_PARAMS_CUBIC` and `INKVEC_G1_BREAK`, which still work as
  the defaults. Output with neither option is byte-identical to before. They are options of
  the command line and of Inkvec Studio (Tune, Shape: *Curve cost*, *Smooth-join angle*) and
  are **not yet** fields of `inkvec::Options`, so the bindings do not have them.
- **`editability`**, an option on the tracer (`--editability` on the command line, and a
  field of `inkvec::Options`, so every binding has it from the generated schema): post-fit
  passes that spend a little accuracy on structure an artist can edit — G1-smooth joins,
  handles snapped to the axes and to 45°, nodes that nearly share a coordinate made to
  share it, and rings that are their own mirror image locked into exact mirrors. Each
  change is guarded to the fit's own tolerance. Off by default.
- **`inkvec_svgmin::structure`**, and `structure_json` in the WebAssembly build: how
  editable an SVG is, as three ratios — handles on an axis, smooth joins, nodes sharing a
  coordinate — measured from the file alone, so a drawing somebody drew and a drawing a
  machine wrote are counted by the same rule. Hand-drawn files sit at about 34%, 89% and
  86% (median of 1,544 artist SVGs; `cargo run -p inkvec-svgmin --example structure`).
- **The Space** has an *Editable structure* switch, and its stats count the three ratios.
- **Studio**: an *Editable structure* control, an *Editable* preset (`Ctrl+8`), and an
  Editability card in the report that shows the three ratios beside where hand-drawn files
  sit.
- **Studio**: a splash window covers the ~1-2 s startup instead of a blank frame, and the
  denoiser is now compiled into every build by default (previously an opt-in feature), so
  "Clean up damage" and the Photo-or-scan preset work without a separate download on first
  run. The one target that cannot have it built in, `x86_64-apple-darwin`, opts out.
- **Studio**: at most one trace runs at a time — a control moved while a trace is in flight
  now queues rather than racing it — and a Minify or Margin change reuses the last drawing
  instead of re-tracing, since neither can change the geometry.

### Changed

- **Studio's rail** is two halves, Result and Tune, with a pinned readout of the colour
  difference, the coordinates and the file size and what the last control moved each by.
  The advanced controls no longer slide over the stage at narrow widths, groups fold and
  say how many of their controls have moved off the preset, and the preset tray is a row of
  chips. Empty Minify and Batch tabs are an invitation instead of an empty table, the
  overlay legend shows only while an overlay is on, and a view nobody has zoomed follows the
  window when it is resized.
- **Studio** shows the size a trace actually ran at, not the Trace size setting: the
  setting is a cap, so a 622 px image was labelled "Tracing at 2048 px" even though the
  engine never traces above the source's own size.
- The WebAssembly `trace` and `prepare` take the options as one JSON object, the same one
  `trace_json` takes, instead of twelve positional arguments. An option added to
  `inkvec::Options` now reaches the Space by the page sending its key.
- **`estimate_noise`** reads the tenth percentile of the pixel Laplacian instead of the
  median, with the matching correction factor. The median assumes edges are rare, which
  fails on edge-dense art: a 622x480 line drawing whose strokes are a few pixels wide
  measured 53 display levels of "noise" where the trace's own flat interiors say 0.57, and
  every downstream tolerance divides by that estimate. Reported by an artist tracing dense
  line art and tracked down from their file. Byte-identical on every icon in the 246-icon
  screen set at 128, 512 and 1024 px (the estimate already sat on its floor); on JPEG and
  added-grain input, and on the reported file, only better (0.1582 to 0.1122 mean absolute
  error on that file).

### Fixed

- **Studio**: tooltips no longer stay on screen. The rail is rebuilt whenever a control or a
  trace changes, and a tooltip whose label was removed while it was hovered or focused never
  heard the pointer leave; clicking a label also focused it and showed the tooltip again.
  There is now one tooltip at a time, a click or Esc dismisses it, and it goes the moment its
  label is no longer under the pointer or the keyboard focus.
- **Studio**: moving a control with the keyboard dropped focus after the first key press,
  because the control was rebuilt under it, and a trace's progress rebuilt the controls
  several times a second, which could cancel a drag on the next slider.
- **Release CI**: the one Studio row with no bundled denoiser (Intel macOS, the target
  ONNX Runtime has no package for) passed `--no-default-features` straight to the Tauri
  CLI, which rejects it -- that flag is cargo's, and needs `--` in front of it to reach
  cargo at all. Every tagged release back to 0.1.5 built that row this way and failed it
  silently as a result. Also: one platform's build failing no longer withholds every
  other platform's archives from the release -- `build` and `studio` each carry on past
  a failing row now, and the publish step ships whatever exists instead of requiring
  every file type to be present.

## [0.1.5] - 2026-09-21

### Added

- **Inkvec Studio Lite** (`studio/`): a desktop app for Windows, macOS and Linux, built
  on Tauri v2 over this repository's own engine. It turns a raster logo into an SVG and
  minimises SVGs you already have, and it measures what it did rather than asserting it:
  the quality report's colour difference is CIEDE2000 between the raster the tracer saw
  and a render of the SVG it wrote, not an estimate. A "what this trace could not
  recover" panel states, from measurements, what tracing lost — lettering that came back
  as outlines, a lossy source, strokes baked into fills, a continuous ramp, features
  below the speckle floor — and says so plainly when nothing was. Everything runs on the
  user's own machine: the only outbound requests the binary can make are the update
  check and the optional denoiser download, and both say exactly what they send.

  Three tabs (Vectorize, Minify SVG, Batch), a split comparison viewer with wipe, A/B and
  a pixel-grid detail mode, eighteen advanced controls taking their tooltip copy verbatim
  from the engine's own option documentation, brand-colour snapping, an export sheet with
  measured byte counts and a designed asset-pack README, and a share card rendered in the
  app. Dark and light themes at full token parity. Built and packaged on all three
  platforms by the new `studio` workflow, and released as `.deb`/`.rpm`/`.AppImage`,
  `.dmg` and NSIS `.exe`/`.msi` alongside the command-line archives.

  The preset tray takes saved presets as well as the seven built-ins, the palette copies
  itself out as CSS custom properties, and detail mode carries a callout naming the worst
  corner it measured and offering to go there. The app draws the Inkvec mark, mono,
  generated from `web/logo.svg` so the two cannot drift.

  The installers carry the `inkvec` command-line tool with them, and Settings can put it
  on `PATH` and add a *Vectorize with Inkvec Studio* entry to the image right-click menu
  — each row naming the exact path it wrote, with a Remove that takes it back out. On
  Windows the uninstaller removes both.

  `studio/src-tauri` is a cargo workspace of its own, excluded from the root one, so
  `cargo build --workspace` keeps working without a webview SDK.

- **`inkvec_trace::with_stage_sink`**: a thread-local hook that reports each pipeline
  stage boundary as it is passed, as a name and the milliseconds it took. `Stopwatch::mark`
  feeds it. Additive, a no-op when nothing is installed, and restores the previous sink on
  panic. It exists because a trace takes about a second and an embedder's only other
  options for that second are a bare spinner or a fabricated sequence of stages; the
  stage names are documented as explicitly unstable.

- **Documentation site** (`tools/build_site.py`): the repo's docs rendered to static HTML
  in the LogoLabs design system and published to GitHub Pages
  (logolabs.github.io/inkvec) by the new `docs` workflow — the 14-stage algorithm series
  plus its plain-language diagram edition, the pipeline explanation with rendered
  equations, design, bindings, limitations, results, changelog and project documents.

- **`inkvec-svgmin`** (`crates/inkvec-svgmin`): rewrite an existing SVG's paths as the
  fewest segments that draw the same picture, by the tracer's own minimum-description-length
  objective. Corners in the source are hard breaks and survive exactly; the tolerance is
  stated at a viewing size (`--tolerance 0.1 --judge 1024`); only `d` attributes change and a
  path that would not get smaller is left byte for byte. Whole subpaths that are circles,
  ellipses or rectangles are written as those elements, and the `d` text itself is
  minimised: relative or absolute per command, whichever is shorter, repeated letters and
  needless separators and leading zeros dropped, `H`/`V`/`S` where they say the same thing,
  and each number at the fewest decimals the tolerance allows. Everything that is not path
  data is shortened too — colours, numeric attributes, presentation attributes restating
  what is already inherited, `style="fill:…"` as an attribute, attributes shared by every
  child of a group moved onto the group, unreferenced ids, empty groups, comments,
  `<metadata>`, whitespace — by rules re-implemented from [SVGO](https://github.com/svg/svgo)
  (MIT; see NOTICE), with `--no-document` to turn them off. `<title>`, and any `<desc>`
  somebody wrote, are never removed. On 40 corpus artist files: 23.9% of the numbers and
  23.5% of the bytes removed at a mean dE00 of 0.0077 against the original (worst 0.036).
  On the tracer's own output the geometry gives up 5.8% — its emitter is already
  description-length minimal — but the bytes give up 22.1%. On a nine-file spread it beats
  SVGO's defaults on bytes, 33.5% to 29.7%, and running both beats either.
- **`--minify` re-encodes the path data** through that writer, taking about 9.6% off a
  trace with nothing rounded and no pixel changed. `inkvec-svgmin --bytes-only` is the
  same rewrite as a standalone tool, and `--decimals` there is how precision is spent for
  bytes on purpose (two decimals takes 18% instead of 9.6%, and moves pixels). Tens of
  milliseconds for a small icon, under a second for a curve-dense logo, 6.5 s for the
  corpus's heaviest file (213 KB, 8,608 segments).

- **The denoiser in the browser** (`web/denoise.js`, `web/worker.js`, `crates/inkvec-wasm`).
  The `--restore` pre-pass now runs on the Space, off by default and with the same three
  modes (`off`, `auto`, `on`). The page loads the same `restorer.onnx` from
  `Logolabs/inkvec-denoiser-001`, verified against the same SHA-256 the CLI checks, into
  ONNX Runtime Web (pinned 1.30.0): **WebGPU** where the browser has it, ONNX Runtime's
  WebAssembly kernels where it does not, and the result line says which ran. Measured
  against native ONNX Runtime on a 512-px JPEG, the WebAssembly kernels agree to 4.2e-7 —
  after the 8-bit quantisation the tracer reads, one channel of one pixel in 786,432 differs
  by one level.

  Nothing around the network is reimplemented in JavaScript. `inkvec-restore` gains
  `network_input` / `network_output` (the compositing, the pad to a multiple of 16, the crop,
  the quantisation and the extreme-snapping its in-process backends already did, now callable
  by a backend this crate cannot reach), and `crates/inkvec-wasm` exposes them, plus
  `inkvec_restore::decide` for the `auto` decision, on an `Intake` object the page holds
  across the round trip. `inkvec_cli::trace_image_sized` is split into `intake` and
  `trace_prepared` at exactly the seam the restorer sits in, so the browser denoises the
  raster the tracer will see — after `--max-dim`, after the unblock — rather than one the
  pipeline would go on to resample; ONNX Runtime Web's session is asynchronous where the
  pipeline is not, which is why it cannot be a `Restore` backend like the others.
  `inkvec::trace_rgba_restored` is the facade's version of the trace that follows, with soft
  intake forced as `--restore` forces it. The page also shows the denoised raster next to the
  input, and reports the residual when `auto` decides not to denoise.

  A browser whose only WebGPU adapter is a software one (SwiftShader, lavapipe) is treated as
  having no GPU: measured in a headless Chromium, a 512-px pass the WebAssembly kernels
  finished in about eight seconds had still not returned ten minutes into the software
  adapter.

  While a run is going the page shows its steps rather than one spinner: the weights, the
  denoiser pass and the trace, each with its own track and its own elapsed time, and `auto`'s
  opening trace named as the check it is. The weights are counted in bytes; the network pass
  and the trace report nothing until they are done, so their tracks sweep rather than
  inventing a percentage.
- **Language-binding foundation** (`docs/BINDINGS.md`). The `inkvec` crate is a small stable
  library API (`trace`, `trace_rgba`, `Options`, `Traced`, `Error`); `inkvec-ffi` is a C
  library (`inkvec_ffi`) with a cbindgen header, `include/inkvec.h`; `inkvec-py` is the `inkvec`
  Python package (PyO3, abi3 wheels for 3.9+). Options live once, in `inkvec::Options`, whose
  JSON Schema (`bindings/options.schema.json`) the bindings take their options through and
  their typed stubs are generated from; `bindings/contract/` holds the cases every binding must
  reproduce. Nothing is published yet.
- **npm package `@logolabs/inkvec`** (`packages/npm`). The WebAssembly build for JavaScript
  and TypeScript: one ES module entry for browsers, Node.js, Deno and Bun, and a threaded
  build at `@logolabs/inkvec/threads` (cross-origin isolated pages in a Web Worker, or Node.js
  `worker_threads`). `trace`, `traceRGBA` (canvas `ImageData`), `defaults`, `optionsSchema`;
  options go to the facade as JSON and their TypeScript types are generated from the schema.
  `crates/inkvec-wasm` gains `trace_json` / `trace_rgba_json` on the facade; the positional
  `trace` the web demo calls is unchanged. Not published yet.
- **Java package `com.logolabs:inkvec`** (`packages/java`). A JNA binding over `inkvec-ffi`'s
  C ABI, Java 8+: `Inkvec.trace`, `Inkvec.traceRgba`, `defaults`, `optionsSchema`; a generated,
  immutable `InkvecOptions` builder plus a raw-JSON-options overload on every method, and
  `InkvecException` subclasses per error kind. Options are generated from the schema by
  `bindings/codegen/java.py`. Placeholder group id `com.logolabs`; not published yet.
- **NuGet package `LogoLabs.Inkvec`** (`packages/dotnet`). The .NET binding: P/Invoke over
  `inkvec_ffi`, `netstandard2.0` (.NET Framework 4.6.1+, Unity) and `net8.0`
  (`LibraryImport` source generation there, `DllImport` on `netstandard2.0`). `Inkvec.Trace`,
  `TraceRgba`, `TraceFile`; options are the generated `InkvecOptions` (nullable properties,
  `null` meaning the tracer's own default) or a raw JSON string; errors are
  `InvalidImageException`, `InvalidOptionsException` and `InkvecInternalException`. Native
  libraries for `win-x64`, `win-arm64`, `linux-x64`, `linux-arm64`, `osx-x64` and
  `osx-arm64` ship under `runtimes/`. Not published yet.
- **Swift package** (`packages/swift`). `Inkvec.trace` (image data, a file URL, a `CGImage`,
  `UIImage` or `NSImage`), `Inkvec.traceRGBA`, raw-JSON variants of both, `defaults`,
  `optionsSchema`, `version`, `buildTarget`; errors are `InkvecError`. `InkvecOptions` is
  generated from the options schema (`bindings/codegen/swift.py`). Apple platforms get the C
  library as a static XCFramework (`packages/swift/scripts/build-xcframework.sh`) through a
  mirror repository, `logolabs/inkvec-swift`, that `.github/workflows/swift.yml` updates on a
  release tag when the repository opts in; Linux links `libinkvec_ffi` as a system library.
  The contract passes on x86_64 Linux; the macOS and iOS builds have not run yet. Not
  published yet.
- **Composer package `logolabs/inkvec`** (`packages/php`). The PHP binding: the C ABI called
  in-process through ext-FFI, PHP 8.1+. `Inkvec::trace`, `traceFile`, `traceRgba`,
  `defaults`, `optionsSchema`, `version`, `buildTarget`; options are the generated `Options`
  (camelCase properties, `null` meaning the tracer's own default, `bindings/codegen/php.py`),
  an array keyed by the tracer's own names, or raw JSON; errors are `InvalidImageException`,
  `InvalidOptionsException`, `InternalException` and `LibraryException`. A PHP string goes to
  the tracer as it is, with no copy into an FFI buffer; the library is found through
  `Inkvec::useLibrary()`, `INKVEC_LIBRARY`, the package's `lib/` (filled by
  `vendor/bin/inkvec-fetch-library` from the C release archives), a sibling
  `target/release/`, or the system loader, and is refused unless its C ABI version matches.
  `Inkvec::preload()` registers it from an `opcache.preload` script, which is what makes a
  trace possible in a PHP-FPM request (`ffi.enable=preload`) and shares one open library
  across a pool. `tests/HeaderTest.php` holds the FFI declarations to `include/inkvec.h`.
  Released through a mirror repository by `.github/workflows/php.yml`; not published yet.
- **Docker HTTP service** (`crates/inkvec-server`, `services/docker/Dockerfile`). `POST
  /trace` traces raw image bytes or a `multipart/form-data` `image` part to `image/svg+xml`;
  options come from a `?options=` query parameter, an `X-Inkvec-Options` header, generic query
  parameters typed against the schema, or a multipart `options` part, all handed to
  `inkvec::Options::from_json` unchanged -- no option is named in the service. `GET
  /options/schema`, `/options/defaults`, `/healthz`, `/version`, and a generated OpenAPI 3.1
  document at `/openapi.json` (`bindings/codegen/openapi.py`). Traces run on a blocking pool
  behind a concurrency limit (`INKVEC_MAX_CONCURRENCY`, `503 busy` past it) and a body-size
  cap (`INKVEC_MAX_BODY_BYTES`, `413`); the image is `rust:1.98-bookworm` building a
  distroless, non-root runtime. Not published or pushed anywhere by this repository.
- **Go module `github.com/logolabs/inkvec-go`** (`packages/go`). Pure Go, no cgo: the C ABI
  compiled to `wasm32-wasip1` (`tools/build_go_wasm.sh`), embedded and run by wazero, one
  module instance per concurrent call. `Trace`, `TraceRGBA`, `TraceJSON` (options passed
  through untouched), `Defaults`, `OptionsSchema`, errors matching `ErrInvalidImage`,
  `ErrInvalidOptions`, `ErrInternal`; the `Options` struct is generated from the schema
  (`bindings/codegen/golang.py`). `inkvec-ffi` gains `inkvec_alloc` / `inkvec_dealloc` on WASI
  only (not in the header), and `inkvec::build_target()` names that build `wasm32-wasip1`
  instead of `wasm32-unknown`, which it shared with the browser build although its output
  differs. Released through a mirror repository by `.github/workflows/go.yml`; not published
  yet.

### Fixed

- **`--margin` on reduced input.** The margin was silently dropped whenever the SVG was
  presented at a larger size than it was traced at (`--max-dim` capped the input, or an exact
  pixel-block upscale was undone). The presented size now grows with the viewBox.

- **The release itself.** The first 0.1.5 tag run published no command-line archives and no
  installers: `bundle.category` in `tauri.conf.json` was `"Graphics"`, which is not one of
  the names Tauri's bundler accepts, so every Studio job on every platform built the app and
  then failed on `invalid category` — and the publish job waits on all of them. It is
  `"GraphicsAndDesign"` now. The Linux Studio jobs failed earlier still, in the link: ONNX
  Runtime's prebuilt needs glibc 2.38 and GCC 13's libstdc++, which Ubuntu 22.04 does not
  have, so those rows build on 24.04. The AppImage needed one more thing nobody had
  reached yet: `xdg-utils`, without which the bundler stops after writing the AppDir.

- **The release notes claimed a signature the builds do not have.** Nothing here is
  code-signed on any platform — no certificate is configured — but the notes said the
  Windows installer was signed by LogoLabs SRL. They now say it is unsigned, and give the
  first-run steps for Windows SmartScreen and macOS Gatekeeper next to the checksums that
  do establish provenance.

- **The npm publish.** `npm publish dist-npm/*.tgz` failed on the 0.1.5 tag with a git
  authentication error: npm reads a bare `dir/file.tgz` as the GitHub shorthand
  `owner/repo` and went looking for `ssh://git@github.com/dist-npm/<file>.tgz.git`. The path
  now starts with `./`, and the step checks that exactly one tarball was packed before
  publishing it.

- **The Java package is built from this repository, not from Maven Central.** The
  publish-to-Central job is gone: it could never have run, because `java.yml` is triggered
  by `workflow_run` and a `workflow_run` event's `github.ref` is the default branch even
  when the run it followed was a tag, so its `refs/tags/v` guard was false every time.
  Publishing would also need a verified namespace the placeholder group id `com.logolabs`
  does not have. `packages/java/README.md` and `docs/BINDINGS.md` now give the two commands
  that build the jar instead of a dependency block for an artifact that does not exist.
  The test job no longer looks for a hard-coded `inkvec-0.1.4.jar`, which every version
  bump turned into a path that is not there.

- **The Windows `.msi` could not be built at all**, and packaging the app in CI is what
  found it. Tauri's WiX generator ignores the name a resource is mapped to and installs it
  under its source file name, so `docs/THIRD_PARTY.md` and the app's own `THIRD_PARTY.md`
  became one target file installed by two components — WiX rejects that (ICE30) and the
  MSI never linked, while the `.deb` and `.rpm` carried both files correctly. The app's
  copy is now `studio/STUDIO_THIRD_PARTY.md` at the source, so no rename is needed and no
  platform has to honour one. On Windows this also means the About screen's second notices
  document is installed at all, which it would not have been.

- **`shopt -s globstar` fails outright on the macOS runners**, whose bash is 3.2. It was in
  the release workflow's "Collect the installers" step, so a tagged macOS row would have
  built the app, built the `.dmg`, and then thrown the job away on a shell option. Both
  workflows list bundles with `find` now.

- **The AppImage runtime is fetched before bundling**, with retries, and handed to
  linuxdeploy through `LDAI_RUNTIME_FILE`. The plugin otherwise downloads it mid-bundle,
  where a 504 — one happened — fails the row and, on a tag, costs a re-tag.

- **Studio CI packages the app instead of only compiling it.** `--no-bundle` is what let
  the category bug reach a tag: packaging was the one step no CI run had ever executed, on
  any platform. The `studio` workflow now builds the same bundle formats the release does
  — `deb`/`rpm`/`AppImage`, `app`/`dmg`, `nsis`/`msi` — and fails if a bundler produces
  nothing, so the next installer that will not build says so on the pull request.

- **Which system each download runs on**, measured rather than assumed. A new
  `.github/scripts/abi_floor.py` reads each built binary — the versioned symbols it imports
  on Linux (weak references reported but not counted, since the loader may leave them null),
  the minimum macOS in its Mach-O load commands — and fails the build if it asks for more
  than the floor that row declares. The command-line archives keep the glibc 2.17 floor they
  had; the macOS archives now pin their deployment target (10.12 Intel, 11.0 Apple silicon)
  instead of inheriting whatever rustc's default happens to be that release. The restorer
  flavour's own higher floor is stated in the archive's `RESTORER.txt` and in the README's
  download table, next to the plain archive that runs on far older systems.

## [0.1.4] - 2026-09-20

### Changed

- **Transparency is traced natively, by default.** An ink is a colour and an opacity and the
  transparent ground is an ink, instead of the image being composited onto white first:
  holes stay holes, white artwork on a transparent ground traces, translucent panels keep
  `fill-opacity`, and a glow or fade is one gradient of `stop-color` and `stop-opacity`.
  Opaque input traces byte-for-byte as before. `--no-native-alpha` (or
  `INKVEC_NATIVE_ALPHA=0`) restores the old path. Dark-ground pixel error on the screen set
  0.063 -> 0.0017.
- **`--cutout`** only matters with `--no-native-alpha` now.
- **Shape harmonization is held to the traced boundary.** A repeated shape takes the
  cluster's consensus geometry only where that stays within 0.1 px of where its own pixels
  put it and costs fewer parameters. A face that another face is drawn against — one punched
  out of the faces below it, or one with a translucent face in its hole — is never moved,
  so harmonizing can no longer open a gap onto a transparent ground; nor is a fitted circle
  or rounded rectangle. Screen set with the default flags: mean dE00 0.299 -> 0.148 (native
  transparency and this together), no icon above dE00 1.0, and the alpha-channel error of
  harmonized icons back to the unharmonized level (22 better, 0 worse).

### Fixed

- **Holes and outlines of fitted primitives.** A hole written as two half-circle arcs had its
  ends and radius rounded separately and bulged by up to 0.76 px; a face with a hole drew its
  own outline from the traced ring rather than its primitive. A ring with one hole of uniform
  width is written as one stroked shape.
- **The same input gives the same SVG on every machine.** Without `--time-budget`, the
  boundary solve still stopped on a fixed 1200 ms wall clock (and the opt-in decode stage on
  600 ms), so a slower CPU, a loaded CI runner or WebAssembly could write different bytes for
  the same image. Only a caller's time budget runs a clock now; otherwise the solve stops on
  its iteration count. No output changes on the 246-icon screen set or on 1024 px rasters;
  two of eight complex 2048 px emoji change, for at most 1.4 s more time.
- **Nested holes.** A hole inside another hole of the same face is no longer written twice
  (even-odd filled it back in).
- **White artwork on a transparent ground** under `--no-native-alpha` no longer traces to a
  white rectangle.

## [0.1.3] - 2026-09-18

### Fixed

- **Release archives.** Keep the default Intel-macOS archive in the release matrix while
  omitting its unsupported optional ONNX-Runtime restorer variant, which previously
  prevented the full multi-platform release from publishing.

## [0.1.2] - 2026-09-18

### Fixed

- **Published benchmark provenance.** Replace unreproducible pre-release figures and
  visuals with measurements tied to the pinned 0.1.1 release executable; regenerate the
  README assets and distributions from the recorded 21-case data.
- **Large-input intake.** Preserve exact-area resampling when the decode cap applies,
  avoiding a filter mismatch with the corpus's supersampled raster convention.

## [0.1.1] - 2026-09-18

### Fixed

- **Release verification.** Pin CI and release builds to Rust 1.98.0 so formatting,
  lint and benchmark measurements do not change when the rolling stable channel advances.
  The quality baseline now records the reproducible release build rather than an
  unrecoverable pre-release snapshot.
- **Release packaging.** Use GitHub's supported `macos-15-intel` runner for the Intel
  macOS archive.
- **Documentation checks.** Escape SVG element names in Rust documentation and refresh
  the generated third-party component notice.

## [0.1.0] - 2026-09-15

Initial public release.

### Added

- **Tracer core.** Reads PNG, JPEG, WebP, GIF, BMP and TIFF and writes SVG geometry
  positioned by the evidence in the pixels rather than a fixed tolerance: colour and
  bilevel (two-tone) artwork, stroked line art (`--strokes`, emitted as centerline
  strokes only when the drawing is genuinely stroked), and primitives (`<circle>`,
  ellipses, rounded rectangles) recognised and written directly instead of as curves.
- **Gradients.** Linear and radial fills are fitted where the evidence supports them,
  with bands that were originally one gradient merged back together.
- **Curve fitting** by dynamic programming over lines, cubics, arcs and whole primitives,
  and a planar map that shares boundaries between faces so an edge moves once for both
  sides.
- **CLI flag families**: `--restore <auto|on|off>` (trained-network cleanup before
  tracing), `--sr <auto|on|off>` (super-resolution pre-pass), `--lossy <auto|on|off>`
  (noise-aware intake), `--max-dim`, `--time-budget`, `--no-background`, `--minify`,
  among others — see `inkvec --help`.
- **Browser demo.** `crates/inkvec-wasm` compiles the same pipeline to WebAssembly; the
  static page in `web/` runs it entirely client-side, with a threaded build
  (`web/pkg-threads`) for faster tracing where cross-origin isolation is available.
- **Optional trained restorer** (`--restore`, feature `restore-model`): a small network
  run through ONNX Runtime that removes JPEG/WebP/AI-decoder damage before tracing.
  Alternate pure-Rust backends are available through Burn (`restore-burn` on CPU,
  `restore-wgpu` on GPU). The network weights (`restorer.onnx`) are not bundled with
  Inkvec; see the CLI's `--restore-weights` / `INKVEC_RESTORE_ONNX`.
- **SR pre-pass** (`--sr`) via the packaged Python tool (`tools/inkvec_sr`), or any
  external command through `--sr-command`, as a complementary way to clean up the same
  class of damaged input.

### Known limitations

- `--time-budget` is advisory: it does not bound how long tracing takes on noise-like
  input, only on well-behaved artwork.
- Decoding allocates the full raster before `--max-dim` is applied, so a very large image
  can use significant memory even though the trace itself runs at the capped size.
- The library API (the `inkvec-*` crates used as libraries, as opposed to the `inkvec`
  binary's CLI surface) is not yet stable and may change before 1.0.
