//! What a caller asks for, and what comes back. Serialised in camelCase for the Studio.

use serde::{Deserialize, Serialize};

/// What is being made.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum Mode {
    /// One sheet of one vinyl: everything chosen, joined, cut as one layer.
    #[default]
    SingleColour,
    /// One sheet per colour, stacked: each lower layer runs under the ones above by
    /// the bleed, so the stack has no gaps where the colours meet.
    Layered,
    /// Side by side, no stacking: each colour cut exactly to its visible shape, to be
    /// laid edge to edge (inlay). Thinner result, unforgiving alignment.
    Inlay,
    /// A die-cut sticker: the artwork plus one contour around it, offset by the margin.
    Sticker,
    /// A stencil: a sheet with the artwork cut out, every loose counter held by a bridge.
    Stencil,
    /// For a pen, a scoring blade or a laser line: every line-shaped part drawn once along
    /// its centre, everything else round its outline.
    Lines,
}

/// How a saved file states its size.
///
/// A millimetre size is exact in the SVG specification, but the commonest complaint about
/// cutter files is that they import at the wrong size: programs that read a bare pixel
/// size turn it into inches at their own rate, 72 per inch in Cricut Design Space and
/// Silhouette Studio, 96 in Inkscape, LightBurn and browsers. A file whose size is written
/// in the pixels its program expects imports at the size it was drawn.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum FileUnits {
    /// `width="100mm"`: exact for every reader that follows the specification.
    #[default]
    Mm,
    /// Bare pixels at 96 per inch (the CSS pixel).
    Px96,
    /// Bare pixels at 72 per inch.
    Px72,
}

impl FileUnits {
    /// Pixels per inch, when the size is written in pixels.
    pub fn px_per_inch(self) -> Option<f64> {
        match self {
            FileUnits::Mm => None,
            FileUnits::Px96 => Some(96.0),
            FileUnits::Px72 => Some(72.0),
        }
    }
}

/// How a cut line is drawn in the output file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum CutStyle {
    /// Filled shapes in the layer's colour: what Cricut Design Space and Silhouette
    /// Studio expect, and they cut the outline of every shape.
    #[default]
    Filled,
    /// Unfilled red hairlines (0.025 mm): the laser and sign-cutter convention, where
    /// only a hairline stroke is a cut.
    Hairline,
}

impl Options {
    /// Area under which a piece is easily lost: that of a square twice as wide as the
    /// narrowest part that holds.
    pub(crate) fn speck_mm2(&self) -> f64 {
        4.0 * self.min_feature_mm * self.min_feature_mm
    }

    /// True when every colour is cut from a material of its own.
    pub(crate) fn sheet_per_colour(&self) -> bool {
        match self.mode {
            Mode::Layered | Mode::Inlay | Mode::Lines => true,
            Mode::Stencil => self.stencil_per_colour,
            Mode::SingleColour | Mode::Sticker => false,
        }
    }
}

/// A fabrication request. Lengths in millimetres.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Options {
    /// What is being made.
    pub mode: Mode,
    /// Width of the finished design: of what is cut, whatever page it was drawn on.
    pub width_mm: f64,
    /// How many to cut, laid out in rows.
    pub copies: u32,
    /// Width and height of the cutting mat or the machine's bed, either way round; `None`
    /// when it does not matter.
    pub mat_mm: Option<[f64; 2]>,
    /// Colours (`#rrggbb`) to cut. Empty: every colour except the background.
    pub include: Vec<String>,
    /// Layer order for [`Mode::Layered`], bottom first. Empty: by area, largest at the
    /// bottom, which is how the colours of a traced logo stack in nearly every case.
    pub order: Vec<String>,
    /// Most colours to cut, where each is a sheet of its own; 0 for all of them. Those that
    /// matter least are joined to the colour most like them.
    pub max_colours: usize,
    /// How far a lower layer runs under the layers above it.
    pub bleed_mm: f64,
    /// Narrowest part that can be weeded and will stay stuck.
    pub min_feature_mm: f64,
    /// Drop parts and necks narrower than `min_feature_mm` from the output.
    pub remove_thin: bool,
    /// Sticker contour distance from the artwork.
    pub sticker_margin_mm: f64,
    /// Width of a stencil's bridges.
    pub bridge_mm: f64,
    /// Width of the stencil sheet's frame around the artwork.
    pub stencil_margin_mm: f64,
    /// One stencil for each colour, rather than one for all of them together.
    pub stencil_per_colour: bool,
    /// Widest part [`Mode::Lines`] draws as a single line rather than an outline; 0 takes
    /// every part the analysis reads as a drawn line, whatever its width.
    pub max_line_mm: f64,
    /// Width of the pen or tool line in [`Mode::Lines`] output.
    pub pen_mm: f64,
    /// Registration marks on every layer, outside the artwork.
    pub registration: bool,
    /// A weeding border this far outside the artwork; zero for none.
    pub weed_border_mm: f64,
    /// Mirror everything: heat-transfer vinyl is cut from the back.
    pub mirror: bool,
    /// How cut lines are drawn.
    pub cut_style: CutStyle,
    /// Radius of a router bit: every inside corner gets a dogbone of it, so parts cut with
    /// that bit seat in each other; 0 for none.
    pub dogbone_mm: f64,
    /// G-code cutting speed, millimetres per minute.
    pub gcode_feed_mm_min: f64,
    /// G-code power, in the controller's S units.
    pub gcode_power: f64,
    /// Times the G-code cuts each path.
    pub gcode_passes: u32,
    /// Side of a square cut outside the design on every sheet, to measure after cutting
    /// and so catch a program that changed the size on import; 0 for none.
    pub size_check_mm: f64,
    /// How the saved files state their size.
    pub file_units: FileUnits,
    /// Width of material the cut itself removes (a laser's kerf, a knife's does not
    /// count). Every kept piece grows by half of it, which is the inside/outside rule:
    /// outlines move out, holes move in, so the parts come out the drawn size.
    pub kerf_mm: f64,
    /// Largest distance a cut may stray from the artwork's own curves.
    pub tolerance_mm: f64,
    /// Colours closer than this (CIE76) are one vinyl.
    pub merge_delta_e: f64,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            mode: Mode::SingleColour,
            width_mm: 100.0,
            copies: 1,
            mat_mm: None,
            include: Vec::new(),
            order: Vec::new(),
            max_colours: 0,
            bleed_mm: 0.8,
            min_feature_mm: 0.8,
            remove_thin: false,
            sticker_margin_mm: 3.0,
            bridge_mm: 1.5,
            stencil_margin_mm: 10.0,
            stencil_per_colour: true,
            max_line_mm: 0.0,
            pen_mm: 0.4,
            registration: true,
            weed_border_mm: 0.0,
            mirror: false,
            cut_style: CutStyle::Filled,
            dogbone_mm: 0.0,
            gcode_feed_mm_min: 1000.0,
            gcode_power: 1000.0,
            gcode_passes: 1,
            size_check_mm: 0.0,
            file_units: FileUnits::Mm,
            kerf_mm: 0.0,
            tolerance_mm: 0.05,
            merge_delta_e: 3.0,
        }
    }
}

/// One colour found in the artwork.
#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ColourInfo {
    /// `#rrggbb`.
    pub hex: String,
    /// Share of the canvas it covers.
    pub coverage: f64,
    /// True when it is the page rather than the artwork.
    pub background: bool,
    /// True when some of it was a gradient.
    pub gradient: bool,
    /// True when some of it was translucent.
    pub translucent: bool,
}

/// What is in a file, before anything is asked of it.
#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Analysis {
    /// Canvas size in the SVG's own units.
    pub size_px: [f64; 2],
    /// Height over width.
    pub aspect: f64,
    /// Colours, largest first.
    pub colours: Vec<ColourInfo>,
    /// Painted items.
    pub items: usize,
    /// Path segments as written.
    pub nodes: usize,
    /// Content that cannot be cut at all.
    pub unsupported: Vec<String>,
}

/// How serious a finding is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum Level {
    /// Worth knowing.
    Info,
    /// Will probably cause trouble.
    Warn,
    /// Will not work as it stands.
    Error,
}

/// One preflight finding.
#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Check {
    /// How serious.
    pub level: Level,
    /// A stable identifier, for the interface to key on.
    pub code: &'static str,
    /// The sheet it is about, by name; `None` when it is about the job.
    pub sheet: Option<String>,
    /// What was found: of a sheet or a colour, which and how much; of the job, in sentences.
    pub message: String,
    /// What makes it matter, the same for every finding of its kind; empty when the message
    /// says it.
    pub why: String,
    /// Where it is, on the first copy. Drawn in [`Plan::problems_svg`].
    #[serde(skip)]
    pub at: crate::geom::Region,
}

impl Check {
    /// A finding about the job as a whole.
    pub fn new(level: Level, code: &'static str, message: String) -> Self {
        Self {
            level,
            code,
            sheet: None,
            message,
            why: String::new(),
            at: Vec::new(),
        }
    }
}

/// One sheet to cut.
#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Layer {
    /// Name, for the file and the list.
    pub name: String,
    /// Colour, `#rrggbb`.
    pub hex: String,
    /// The file to cut, sized in millimetres.
    pub svg: String,
    /// What the preflight found on it, drawn to lay over it, as [`Plan::problems_svg`].
    pub problems_svg: String,
    /// It as GRBL G-code, lines and arcs, for lasers and plotters: each sheet is its own
    /// material, so its own job.
    pub gcode: String,
    /// Path segments in it.
    pub nodes: usize,
    /// Separate pieces, marks and borders not counted.
    pub parts: usize,
    /// How far the tool travels while cutting, every pass counted.
    pub cut_mm: f64,
    /// Material area, square millimetres.
    pub area_mm2: f64,
    /// The extent of the sheet's own artwork, every copy of it, width and height in
    /// millimetres, without the registration marks and border every sheet shares.
    pub material_mm: [f64; 2],
}

/// The result of a request.
#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Plan {
    /// The sheets, bottom first.
    pub layers: Vec<Layer>,
    /// The finished piece, every copy of it, for looking at: no marks, no borders. Its page is
    /// as large as the copies; all of a plan's documents share one frame, whose origin is the
    /// first copy's upper left corner.
    pub preview_svg: String,
    /// The preflight's problems where they are, drawn to lay over the preview: parts too
    /// thin to weed filled, specks ringed. Empty of shapes when there are none.
    pub problems_svg: String,
    /// Every sheet in one file, one group per colour, for cutter software that splits a
    /// file into layers itself.
    pub combined_svg: String,
    /// Every sheet in one DXF, a layer each, for CAD and CAM programs.
    pub dxf: String,
    /// The whole job, millimetres: every copy, with marks and borders.
    pub size_mm: [f64; 2],
    /// One finished design.
    pub design_mm: [f64; 2],
    /// [`Options::mat_mm`], turned the way the job fits it.
    pub mat_mm: Option<[f64; 2]>,
    /// The widest design that fits the mat with this many copies.
    pub largest_mm: Option<f64>,
    /// The colours joined to another by [`Options::max_colours`], each with the one it is cut
    /// with.
    pub joined: Vec<[String; 2]>,
    /// How many of the colours asked for have a piece that can be cut and kept.
    pub cuttable: usize,
    /// The preflight.
    pub checks: Vec<Check>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_studio_camel_case_request_reads_back_and_fills_the_rest() {
        // The Studio sends camelCase and may leave fields out; the engine's defaults fill them.
        let o: Options = serde_json::from_str(
            r##"{"mode":"stencil","widthMm":120,"bridgeMm":2,"cutStyle":"hairline","kerfMm":0.15}"##,
        )
        .unwrap();
        assert_eq!(o.mode, Mode::Stencil);
        assert_eq!(o.cut_style, CutStyle::Hairline);
        assert_eq!((o.width_mm, o.bridge_mm, o.kerf_mm), (120.0, 2.0, 0.15));
        assert_eq!(o.min_feature_mm, Options::default().min_feature_mm);
    }
}
