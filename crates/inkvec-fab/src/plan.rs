//! From visible colours to files: the order in which a job is made.
//!
//! Called by [`crate::prepare`] with the artwork's visible colour regions (from
//! [`crate::regions`]). [`plan`] places the design at its real size ([`sheets::Design`]), builds
//! each mode's sheets ([`sheets::build`]), checks and prepares them for the machine
//! ([`for_machine`]), lays out the copies and adds the marks ([`marks`]), and writes the files.
//! Lines are drawn rather than cut out, and made by [`plan_lines`].

use crate::corners;
use crate::dxf::{self, CamSheet};
use crate::gcode;
use crate::geom::{self, Region};
use crate::lines;
use crate::marks::{self, Layout};
use crate::options::{Check, CutStyle, Layer, Level, Mode, Options, Plan};
use crate::preflight;
use crate::regions::{hex, ColourRegion};
use crate::sheets::{self, Design, Joined, Sheet};
use crate::write;
use inkvec_core::math::DetMath;

/// Print bleed of a sticker cut along the artwork's own edge: its outer colours run this far
/// past the cut, so a cut a little off the line shows colour, not paper.
const PRINT_BLEED_MM: f64 = 1.5;

/// LightBurn's first layer colours (00 to 05), exactly as its palette has them: a laser
/// program maps an imported colour to a layer only on an exact match.
const LIGHTBURN: [&str; 6] = [
    "#000000", "#0000ff", "#ff0000", "#00e000", "#d0d000", "#ff8000",
];

/// Colour of everything the preflight points at on the stage.
const PROBLEM_HEX: &str = "#e5484d";
/// Colour of the narrow waste gaps, told apart from thin parts.
const GAP_HEX: &str = "#f5a524";

/// Blank edge of every document, so a cut on its border is drawn whole.
const PAD_MM: f64 = 1.0;

/// The page every document of one plan is drawn on: the bounds of the whole job.
struct Page([f64; 4]);

impl Page {
    /// Width and height of the job.
    fn size(&self) -> [f64; 2] {
        [self.0[2] - self.0[0], self.0[3] - self.0[1]]
    }

    /// `body` as an SVG document of this page.
    fn document(&self, body: &str) -> String {
        let [w, h] = self.size();
        write::document(
            [w + 2.0 * PAD_MM, h + 2.0 * PAD_MM],
            [self.0[0] - PAD_MM, self.0[1] - PAD_MM],
            body,
        )
    }

    /// The cut paths in the machine's frame, whose origin is the job's lower left corner.
    fn cam(
        &self,
        sheets: &[(String, &Region)],
        lines: &[Vec<Vec<geom::Pt>>],
        o: &Options,
    ) -> Vec<CamSheet> {
        dxf::cam_sheets(sheets, lines, o.tolerance_mm, [self.0[0], self.0[3]])
    }
}

/// Build the files `o` asks for from the artwork's visible colours.
///
/// `unsupported` is what the loader could not read.
pub fn plan(colours: &[ColourRegion], unsupported: &[String], o: &Options) -> Plan {
    let set = sheets::chosen(colours, o);
    let mut design = Design::new(&set, o);
    let joined = design.join_colours(o);
    let mut checks = preflight::colour_checks(&design.colours, unsupported);
    checks.extend(preflight::sliver_checks(&joined, o));
    if o.mode == Mode::Lines {
        return plan_lines(&design, joined, checks, o);
    }
    let mut sheets = sheets::build(&design, o, &mut checks);
    for_machine(&mut sheets, o, &mut checks);
    let whole = [0.0, 0.0, design.size[0], design.size[1]];
    let bounds = |sheets: &[Sheet]| {
        sheets
            .iter()
            .filter_map(|s| geom::bounds(&s.cut))
            .fold(whole, geom::join_bounds)
    };
    // Each sheet's own extent, before anything all of them share.
    let extents: Vec<[f64; 2]> = sheets
        .iter()
        .map(|s| geom::bounds(&s.cut).map_or([0.0, 0.0], |b| [b[2] - b[0], b[3] - b[1]]))
        .collect();
    let border = marks::weed_border(bounds(&sheets), o.weed_border_mm);
    for s in &mut sheets {
        s.cut.extend(border.iter().cloned());
    }
    let cell = bounds(&sheets);
    // A stencil has its crosses cut in its own frame, everything else beside the job.
    let aligned = o.registration && sheets.len() > 1;
    let registration = aligned && o.mode != Mode::Stencil;
    if aligned && o.mode == Mode::Stencil {
        if let Some(crosses) = marks::crosses_within(design.size, o.stencil_margin_mm) {
            for s in &mut sheets {
                s.cut = geom::difference(&s.cut, &crosses);
            }
        }
    }
    let layout = Layout::new(
        [cell[2] - cell[0], cell[3] - cell[1]],
        design.size,
        registration,
        o,
        &mut checks,
    );
    let art = artwork(&design, &sheets, &layout, o);
    let everywhere = problems(&checks, None, &layout, o);
    let on_sheet: Vec<String> = sheets
        .iter()
        .map(|s| problems(&checks, Some(&s.name), &layout, o))
        .collect();
    for s in &mut sheets {
        s.cut = layout.tile(&s.cut);
    }
    let shared = marks::shared(bounds(&sheets), registration, o, &mut checks);
    for s in &mut sheets {
        s.cut.extend(shared.iter().cloned());
    }
    let [x0, y0, x1, y1] = bounds(&sheets);
    let bleed = print_bleed(o);
    let page = Page([x0 - bleed, y0 - bleed, x1 + bleed, y1 + bleed]);

    let named: Vec<(String, &Region)> = sheets.iter().map(|s| (s.name.clone(), &s.cut)).collect();
    let cam = page.cam(&named, &[], o);
    let mut combined = String::new();
    let layers = sheets
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let hairline = o.cut_style == CutStyle::Hairline;
            let (d, nodes) = write::region_d_ordered(&s.cut, o.tolerance_mm, hairline);
            let paths = s.cut.iter().map(Vec::len).sum();
            checks.extend(preflight::node_checks(&s.name, paths, nodes));
            let (alone, among) = drawings(s, i, &d, &art, o);
            combined.push_str(&group("sheet", i, &s.name, &among));
            Layer {
                svg: page.document(&alone),
                problems_svg: page.document(&on_sheet[i]),
                gcode: gcode::write(&cam[i..=i], &gcode_settings(o)),
                parts: s.cut.len() - shared.len() - border.len() * layout.places().count(),
                area_mm2: geom::area(&s.cut),
                cut_mm: geom::perimeter(&s.cut) * f64::from(o.gcode_passes.max(1)),
                material_mm: [0, 1].map(|k| extents[i][k] + layout.spread()[k]),
                nodes,
                name: s.name.clone(),
                hex: s.hex.clone(),
            }
        })
        .collect();
    Plan {
        layers,
        preview_svg: art.page.document(&art.finished),
        problems_svg: page.document(&everywhere),
        combined_svg: page.document(&combined),
        dxf: dxf::write(&cam),
        size_mm: page.size(),
        design_mm: design.size,
        mat_mm: layout.mat_mm,
        largest_mm: layout.largest_mm,
        joined: joined.pairs,
        cuttable: joined.cuttable,
        checks,
    }
}

/// Sheet `i`, whose cut paths are `d`, as it is drawn in a file of its own and as it is drawn
/// among the others.
fn drawings(s: &Sheet, i: usize, d: &str, art: &Artwork, o: &Options) -> (String, String) {
    match (o.mode, o.cut_style) {
        // The printable artwork goes under its contour, as print-and-cut expects.
        (Mode::Sticker, _) => {
            let both = format!("{}{}", art.print, write::hairline(d));
            (both.clone(), both)
        }
        (_, CutStyle::Filled) => {
            let filled = write::filled(d, &s.file_hex);
            (filled.clone(), filled)
        }
        // In a laser program colour is the operation: one per sheet.
        (_, CutStyle::Hairline) => (
            write::hairline(d),
            write::hairline_in(d, LIGHTBURN[i % LIGHTBURN.len()]),
        ),
    }
}

/// A sheet as a group of its own: what Cricut Design Space and Silhouette Studio split into
/// layers on import.
fn group(kind: &str, i: usize, name: &str, body: &str) -> String {
    let id: String = name.chars().filter(char::is_ascii_alphanumeric).collect();
    format!("<g id=\"{kind}-{}-{id}\">{body}</g>", i + 1)
}

/// The G-code settings `o` asks for.
fn gcode_settings(o: &Options) -> gcode::Settings {
    gcode::Settings {
        feed_mm_min: o.gcode_feed_mm_min,
        power: o.gcode_power,
        passes: o.gcode_passes,
    }
}

/// Check each sheet and prepare it for the machine, in place: thin parts removed when
/// [`Options::remove_thin`]; grown by half the kerf so the cut lands on the drawn edge; and
/// dogbones cut for a router bit of radius [`Options::dogbone_mm`], with a warning where waste
/// is narrower than the bit.
fn for_machine(sheets: &mut [Sheet], o: &Options, checks: &mut Vec<Check>) {
    let mut dogbones = 0;
    for s in sheets {
        checks.extend(preflight::sheet_checks(s, o));
        if o.remove_thin {
            s.cut = geom::opening(&s.cut, o.min_feature_mm);
        }
        if o.kerf_mm > 0.0 {
            s.cut = geom::offset(&s.cut, o.kerf_mm / 2.0);
        }
        if o.dogbone_mm > 0.0 {
            let (relieved, n) = corners::dogbones(&s.cut, o.dogbone_mm);
            s.cut = relieved;
            dogbones += n;
            // Waste narrower than the bit is somewhere it cannot go at all.
            let bit = 2.0 * o.dogbone_mm;
            let tight = geom::opening(
                &geom::difference(&geom::closing(&s.cut, bit), &s.cut),
                o.tolerance_mm,
            );
            let area = geom::area(&tight);
            if area > 0.01 * bit * bit {
                checks.push(Check {
                    sheet: Some(s.name.clone()),
                    why: format!("Narrower than the {bit:.2} mm bit, which cannot enter them."),
                    at: tight,
                    ..Check::new(
                        Level::Warn,
                        "bitTooBig",
                        format!("{area:.1} mm² of holes and gaps"),
                    )
                });
            }
        }
    }
    if dogbones > 0 {
        checks.push(Check::new(
            Level::Info,
            "dogbones",
            format!(
                "{dogbones} inside corner(s) relieved for a {:.2} mm bit, so parts cut with it seat square.",
                2.0 * o.dogbone_mm
            ),
        ));
    }
}

/// What the finished pieces look like.
struct Artwork {
    /// The page that holds every copy, and nothing else: marks and borders are off it.
    page: Page,
    /// Every copy, without marks or borders.
    finished: String,
    /// A sticker's printable face.
    print: String,
}

/// How far the print of a sheet reaches past its cuts.
fn print_bleed(o: &Options) -> f64 {
    if o.mode == Mode::Sticker && o.sticker_margin_mm <= 0.0 {
        PRINT_BLEED_MM
    } else {
        0.0
    }
}

/// The page around every copy of a piece with the bounds `b`.
fn page_of(b: [f64; 4], layout: &Layout) -> Page {
    let copies = layout.tile(&geom::rect(b[0], b[1], b[2], b[3]));
    Page(geom::bounds(&copies).unwrap_or(b))
}

/// Draw the finished piece: a sticker's print on its white paper, and for everything else what
/// is seen of each sheet, bottom first.
fn artwork(d: &Design, sheets: &[Sheet], layout: &Layout, o: &Options) -> Artwork {
    let whole = [0.0, 0.0, d.size[0], d.size[1]];
    let draw = |r: &Region, colour: &str| {
        write::filled(&write::region_d(&layout.tile(r), o.tolerance_mm).0, colour)
    };
    if let (Mode::Sticker, Some(contour)) = (o.mode, sheets.first()) {
        let face: String = d
            .colours
            .iter()
            .map(|c| draw(&c.region, &hex(c.rgb)))
            .collect();
        // Past the cut goes more of what is at the cut: the paper, when there is a border of
        // it, and otherwise the colours, each spread under the artwork that hides the rest.
        let spread: String = d
            .colours
            .iter()
            .filter(|_| print_bleed(o) > 0.0)
            .map(|c| draw(&geom::offset(&c.region, print_bleed(o)), &hex(c.rgb)))
            .collect();
        let paper = draw(&contour.cut, "#ffffff");
        return Artwork {
            page: page_of(geom::bounds(&contour.cut).unwrap_or(whole), layout),
            finished: paper + &face,
            print: spread + &face,
        };
    }
    // A layered sheet is drawn with its bleed: the colours above hide it here as they will on
    // the finished piece, and no hairline of ground shows between them.
    let finished = sheets
        .iter()
        .map(|s| match o.mode {
            Mode::Stencil => draw(&s.seen, &s.hex),
            _ => draw(&s.cut, &s.hex),
        })
        .collect();
    Artwork {
        page: page_of(whole, layout),
        finished,
        print: String::new(),
    }
}

/// Every finding that has a place, drawn where it is: thin parts filled in red, waste gaps
/// in amber, specks ringed. Drawn from the findings themselves, so the list and the drawing
/// cannot disagree.
///
/// `sheet` picks the findings about one sheet; without it they are all drawn.
fn problems(checks: &[Check], sheet: Option<&str>, layout: &Layout, o: &Options) -> String {
    let mut body = String::new();
    let of_sheet = |c: &&Check| sheet.is_none() || c.sheet.as_deref() == sheet;
    for c in checks.iter().filter(of_sheet) {
        if c.code == "specks" {
            for s in layout.tile(&c.at) {
                let Some(b) = geom::bounds(&vec![s]) else {
                    continue;
                };
                let (cx, cy) = ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0);
                let rad = ((b[2] - b[0]).det_hypot(b[3] - b[1]) / 2.0 + 1.0).max(1.5);
                body.push_str(&format!(
                    "<circle cx=\"{cx:.3}\" cy=\"{cy:.3}\" r=\"{rad:.3}\" fill=\"none\" stroke=\"{PROBLEM_HEX}\" stroke-width=\"0.35\"/>"
                ));
            }
        } else if !c.at.is_empty() {
            let colour = if c.code == "thin" {
                PROBLEM_HEX
            } else {
                GAP_HEX
            };
            let (d, _) = write::region_d(&layout.tile(&c.at), o.tolerance_mm.min(0.02));
            body.push_str(&write::filled(&d, colour));
        }
    }
    body
}

/// [`Mode::Lines`]: per colour, the line-shaped parts as single strokes along their
/// centre and everything else round its outline, all in the pen's width, lines ordered to
/// shorten pen-up travel. The preview draws each line at the width the drawing gave it.
fn plan_lines(design: &Design, joined: Joined, mut checks: Vec<Check>, o: &Options) -> Plan {
    let layout = Layout::new(design.size, design.size, false, o, &mut checks);
    let last = layout.spread();
    let all = [0.0, 0.0, last[0] + design.size[0], last[1] + design.size[1]];
    let shared = marks::shared(all, false, o, &mut checks);
    let page = Page(geom::bounds(&shared).map_or(all, |b| geom::join_bounds(all, b)));
    let mut layers = Vec::new();
    let (mut preview, mut combined) = (String::new(), String::new());
    let (mut total, mut from_file) = (0, 0);
    let mut sheets: Vec<(String, Region)> = Vec::new();
    let mut paths: Vec<Vec<Vec<geom::Pt>>> = Vec::new();
    for (i, c) in design.colours.iter().enumerate() {
        let (found, kept, own) =
            lines::colour_lines(&c.region, &c.strokes, o.max_line_mm, o.tolerance_mm);
        let found = lines::order(found);
        total += found.len();
        from_file += own;
        let colour = hex(c.rgb);
        let parts = layout.tile(&kept);
        let (outline, mut nodes) = write::region_d(&parts, o.tolerance_mm);
        let mut shown = write::filled(&outline, &colour);
        let mut outlines = parts;
        outlines.extend(shared.iter().cloned());
        let (d, _) = write::region_d(&outlines, o.tolerance_mm);
        let mut body = if d.is_empty() {
            String::new()
        } else {
            write::pen(&d, &colour, o.pen_mm)
        };
        let mut drawn = Vec::new();
        for [x, y] in layout.places() {
            for l in &found {
                let p: Vec<geom::Pt> = lines::simplify(&l.path, o.tolerance_mm)
                    .iter()
                    .map(|q| [q[0] + x, q[1] + y])
                    .collect();
                nodes += p.len().saturating_sub(1);
                let d = write::open_d(&p, l.closed);
                body.push_str(&write::pen(&d, &colour, o.pen_mm));
                shown.push_str(&write::pen(&d, &colour, l.width_mm));
                drawn.push(p);
            }
        }
        preview.push_str(&shown);
        combined.push_str(&group("pen", i, &colour, &body));
        let along: f64 = drawn
            .iter()
            .flat_map(|p| p.windows(2))
            .map(|e| (e[1][0] - e[0][0]).det_hypot(e[1][1] - e[0][1]))
            .sum();
        layers.push(Layer {
            svg: page.document(&body),
            problems_svg: page.document(""),
            gcode: String::new(),
            nodes,
            parts: (kept.len() + found.len()) * layout.places().count(),
            area_mm2: geom::area(&outlines),
            cut_mm: (geom::perimeter(&outlines) + along) * f64::from(o.gcode_passes.max(1)),
            material_mm: geom::bounds(&c.region).map_or([0.0, 0.0], |b| {
                let [x, y] = layout.spread();
                [b[2] - b[0] + x, b[3] - b[1] + y]
            }),
            name: colour.clone(),
            hex: colour.clone(),
        });
        sheets.push((colour, outlines));
        paths.push(drawn);
    }
    if total > 0 {
        let source = match (from_file, total - from_file) {
            (_, 0) => "all of them the file's own strokes".to_string(),
            (0, _) => "all of them found in filled shapes".to_string(),
            (f, t) => format!("{f} from the file's strokes, {t} found in filled shapes"),
        };
        checks.push(Check::new(
            Level::Info,
            "lines",
            format!("{total} line(s) are drawn once along their centre instead of round both edges ({source})."),
        ));
    }
    let named: Vec<(String, &Region)> = sheets.iter().map(|(n, r)| (n.clone(), r)).collect();
    let cam = page.cam(&named, &paths, o);
    for (i, l) in layers.iter_mut().enumerate() {
        l.gcode = gcode::write(&cam[i..=i], &gcode_settings(o));
    }
    Plan {
        layers,
        preview_svg: Page(all).document(&preview),
        problems_svg: page.document(""),
        combined_svg: page.document(&combined),
        dxf: dxf::write(&cam),
        size_mm: page.size(),
        design_mm: design.size,
        mat_mm: layout.mat_mm,
        largest_mm: layout.largest_mm,
        joined: joined.pairs,
        cuttable: joined.cuttable,
        checks,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn colour(rgb: [u8; 3], r: Region) -> ColourRegion {
        ColourRegion {
            rgb,
            area_mm2: geom::area(&r),
            region: r,
            gradient: false,
            translucent: false,
            background: false,
            strokes: Vec::new(),
        }
    }

    #[test]
    fn kerf_grows_the_outline_and_shrinks_the_hole() {
        let ring = geom::difference(
            &geom::rect(0.0, 0.0, 20.0, 20.0),
            &geom::rect(5.0, 5.0, 15.0, 15.0),
        );
        let o = Options {
            width_mm: 20.0,
            kerf_mm: 0.4,
            ..Options::default()
        };
        let p = plan(&[colour([0, 0, 0], ring)], &[], &o);
        // Outer 20.4 wide (rounded corners), hole 9.6 wide: area grows by about the
        // perimeter times 0.2 on each side.
        let grown = p.layers[0].area_mm2;
        assert!(
            grown > 300.0 + 0.2 * 80.0 - 1.0 && grown < 300.0 + 0.2 * 120.0 + 1.0,
            "{grown}"
        );
    }

    #[test]
    fn copies_and_marks_are_on_every_sheet_and_not_counted_as_pieces() {
        let cs = [
            colour([255, 0, 0], geom::rect(0.0, 0.0, 30.0, 60.0)),
            colour([0, 0, 255], geom::rect(30.0, 0.0, 60.0, 60.0)),
        ];
        let o = Options {
            mode: Mode::Layered,
            width_mm: 60.0,
            copies: 4,
            weed_border_mm: 2.0,
            mat_mm: Some([304.8, 304.8]),
            ..Options::default()
        };
        let p = plan(&cs, &[], &o);
        assert_eq!(p.layers.iter().map(|l| l.parts).collect::<Vec<_>>(), [4, 4]);
        // Four cells of 65.6 mm in a row with 5 mm between, and 9 mm of marks each side.
        assert!(
            (p.size_mm[0] - (4.0 * 65.6 + 3.0 * 5.0 + 18.0)).abs() < 0.01,
            "{:?}",
            p.size_mm
        );
        assert_eq!(p.design_mm, [60.0, 60.0]);
        // The blue half, the last sheet, has its own half of each cell, four times over.
        let of_blue = p.layers[1].material_mm;
        assert!(
            (of_blue[0] - (30.0 + 3.0 * 70.6)).abs() < 0.01 && (of_blue[1] - 60.0).abs() < 0.01,
            "{of_blue:?}"
        );
        assert!(!p.checks.iter().any(|c| c.code == "tooBig"));
        // Each sheet is its own job, with the machine's origin at the corner of it.
        for l in &p.layers {
            let xs: Vec<f64> = l
                .gcode
                .split_whitespace()
                .filter_map(|w| w.strip_prefix('X')?.parse().ok())
                .collect();
            let on_the_job = -o.tolerance_mm..=p.size_mm[0] + o.tolerance_mm;
            assert!(!xs.is_empty() && xs.iter().all(|x| on_the_job.contains(x)));
        }
    }

    #[test]
    fn a_finding_is_drawn_where_it_is() {
        // A body with a tail too thin to weed.
        let r = geom::union(
            &geom::rect(0.0, 0.0, 10.0, 10.0),
            &geom::rect(10.0, 4.8, 20.0, 5.2),
        );
        let o = Options {
            width_mm: 20.0,
            ..Options::default()
        };
        let p = plan(&[colour([0, 0, 0], r)], &[], &o);
        let thin = p
            .checks
            .iter()
            .find(|c| c.code == "thin")
            .expect("the tail");
        let b = geom::bounds(&thin.at).unwrap();
        assert!(b[0] > 9.0 && b[2] > 19.9, "{b:?}");
        assert!(p.problems_svg.contains(PROBLEM_HEX));
        // Of several copies one is looked at, and the finding says so.
        let set = plan(
            &[colour([0, 0, 0], geom::rect(0.0, 0.0, 20.0, 0.3))],
            &[],
            &Options { copies: 3, ..o },
        );
        assert!(set
            .checks
            .iter()
            .any(|c| c.message.ends_with(", on each copy")));
    }
}
