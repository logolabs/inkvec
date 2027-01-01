//! What will go wrong on the machine, said before it does.
//!
//! Every check is about a physical failure someone has had: a gradient cut as one flat
//! colour, a sliver too thin to weed, a speck that lifts with the transfer tape, a file
//! the cutter's software refuses. The findings are measurements, in millimetres, not
//! badges: the same honesty the Studio's quality report is built on.
//!
//! Called from [`crate::plan`]: colour findings once, layer findings per sheet, and node
//! findings per written sheet. Thin parts and narrow gaps are found by morphology: the
//! opening at the minimum feature width removes exactly the parts narrower than it, and the
//! closing fills exactly the gaps narrower than it, so the difference with the sheet is the
//! problem area.

use crate::geom::{self, Region, Shape};
use crate::options::{Check, CutStyle, Level, Mode, Options};
use crate::regions::{hex, ColourRegion};
use crate::sheets::{Joined, Sheet};
use inkvec_core::math::DetMath;

/// Cricut Design Space reports a file with more paths than this as too large. Cricut has
/// not published its limits; this is the only one attributed to it (research, 2026-09-24),
/// so the finding says "reported", not "will".
pub const DESIGN_SPACE_MAX_PATHS: usize = 5_000;
/// Above this many segments in one sheet, cutter software becomes slow to edit.
pub const COMFORTABLE_NODES: usize = 2_000;

/// Findings about the colours that are cut, before any layer is built.
pub fn colour_checks(chosen: &[ColourRegion], unsupported: &[String]) -> Vec<Check> {
    let mut out = Vec::new();
    for u in unsupported {
        out.push(Check::new(
            Level::Error,
            "unsupported",
            format!("The file contains {u}, which has no cut line and is left out."),
        ));
    }
    if chosen.is_empty() {
        out.push(Check::new(
            Level::Error,
            "empty",
            "No colour is selected, so there is nothing to cut.".into(),
        ));
    }
    for c in chosen {
        let of_colour = |code, why: &str| Check {
            why: why.into(),
            ..Check::new(Level::Warn, code, hex(c.rgb))
        };
        if c.gradient {
            out.push(of_colour(
                "gradient",
                "A sheet is one colour, so each is cut as its average.",
            ));
        }
        if c.translucent {
            out.push(of_colour(
                "translucent",
                "A sheet is opaque, so each is cut at full strength.",
            ));
        }
    }
    out
}

/// `n` of something, in words.
fn several(n: usize, one: &str) -> String {
    format!("{n} {one}{}", if n == 1 { "" } else { "s" })
}

/// What goes wrong with a part or a gap that is too narrow, which depends on what is cut.
struct Narrow {
    part: &'static str,
    gap: &'static str,
}

/// The words for the material `o` cuts.
fn narrow(o: &Options) -> Narrow {
    match (o.mode, o.cut_style) {
        (Mode::Stencil, _) => Narrow {
            part: "may tear or lift",
            gap: "paint may not get through",
        },
        (_, CutStyle::Hairline) => Narrow {
            part: "may break or burn away",
            gap: "the edges beside them may char or break",
        },
        (_, CutStyle::Filled) => Narrow {
            part: "may tear or not stay stuck",
            gap: "the waste in them lifts the design when weeding",
        },
    }
}

/// A finding for each colour that is a sheet of its own and has no part wide enough to cut.
pub fn sliver_checks(joined: &Joined, o: &Options) -> Vec<Check> {
    let of = |name: &String| Check {
        sheet: Some(name.clone()),
        why: format!(
            "Every piece of them is narrower than {} mm or smaller than {:.1} mm².",
            o.min_feature_mm,
            o.speck_mm2()
        ),
        ..Check::new(Level::Warn, "slivers", String::new())
    };
    joined.slivers.iter().map(of).collect()
}

/// Findings about one sheet, each with its place. Parts and specks are judged on what is
/// handled: of a layered sheet what is seen, since its bleed lies under the colours above and
/// nobody weeds it; otherwise all of what is cut.
pub fn sheet_checks(s: &Sheet, o: &Options) -> Vec<Check> {
    let w = o.min_feature_mm;
    let judged = match o.mode {
        Mode::Layered => &s.seen,
        _ => &s.cut,
    };
    let total = geom::area(judged);
    if total <= 0.0 {
        return Vec::new();
    }
    // One copy is looked at: they are all alike.
    let each = if o.copies > 1 { ", on each copy" } else { "" };
    let finding = |code, message: String, why, at| Check {
        sheet: Some(s.name.clone()),
        why,
        at,
        ..Check::new(Level::Warn, code, message + each)
    };
    // Morphology also rounds every corner, and a corner is not a narrow part: a part is
    // longer than it is wide. And what is thinner than the cut is exact is not there at all.
    let part = |s: &Shape| {
        let length =
            geom::bounds(&vec![s.clone()]).map_or(0.0, |b| (b[2] - b[0]).det_hypot(b[3] - b[1]));
        length > 1.5 * w && geom::shape_area(s) > o.tolerance_mm * length
    };
    let worth = |r: Region| -> Option<(Region, f64)> {
        let r: Region = r.into_iter().filter(part).collect();
        let a = geom::area(&r);
        (a > (0.002 * total).max(0.05)).then_some((r, a))
    };
    let words = narrow(o);
    let mut out = Vec::new();
    if !o.remove_thin {
        // Whatever the morphological opening at the minimum feature removes.
        if let Some((at, a)) = worth(geom::difference(judged, &geom::opening(judged, w))) {
            out.push(finding(
                "thin",
                format!("{}, {a:.1} mm² in all", several(at.len(), "place")),
                format!("Narrower than {w} mm: they {}.", words.part),
                at,
            ));
        }
    }
    // Waste between two cuts closer than the minimum feature: what the closing fills in.
    if let Some((at, a)) = worth(geom::difference(&geom::closing(&s.cut, w), &s.cut)) {
        out.push(finding(
            "gaps",
            format!("{}, {a:.1} mm² in all", several(at.len(), "place")),
            format!("Narrower than {w} mm: {}.", words.gap),
            at,
        ));
    }
    // Pieces too small to weed or to stay on the transfer tape.
    let speck = o.speck_mm2();
    let at: Region = judged
        .iter()
        .filter(|s| geom::shape_area(s) < speck)
        .cloned()
        .collect();
    if !at.is_empty() {
        out.push(finding(
            "specks",
            several(at.len(), "piece"),
            format!("Smaller than {speck:.1} mm²."),
            at,
        ));
    }
    out
}

/// Findings about the size of what was written: `paths` closed contours in `nodes` segments.
pub fn node_checks(name: &str, paths: usize, nodes: usize) -> Vec<Check> {
    let finding = |level, code, message, why| Check {
        sheet: Some(name.to_string()),
        why,
        ..Check::new(level, code, message)
    };
    let mut out = Vec::new();
    if paths > DESIGN_SPACE_MAX_PATHS {
        out.push(finding(
            Level::Error,
            "paths",
            several(paths, "cut path"),
            format!("Cricut Design Space is reported to refuse files with more than {DESIGN_SPACE_MAX_PATHS}."),
        ));
    }
    if nodes > COMFORTABLE_NODES {
        out.push(finding(
            Level::Warn,
            "nodes",
            several(nodes, "path segment"),
            "Cutter software gets slow to edit files this detailed. Letting the cuts stray further from the drawing lowers it.".into(),
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_colour_checks() {
        let unsupported = vec!["clipPath".to_string()];
        let checks = colour_checks(&[], &unsupported);
        assert_eq!(checks.len(), 2);
        assert_eq!(checks[0].code, "unsupported");
        assert_eq!(checks[1].code, "empty");

        let cr1 = ColourRegion {
            rgb: [255, 0, 0],
            region: Region::new(),
            area_mm2: 100.0,
            gradient: true,
            translucent: true,
            background: false,
            strokes: vec![],
        };
        let checks2 = colour_checks(&[cr1], &[]);
        assert_eq!(checks2.len(), 2);
        assert_eq!(checks2[0].code, "gradient");
        assert_eq!(checks2[1].code, "translucent");
    }

    #[test]
    fn test_node_checks() {
        let checks = node_checks("test", DESIGN_SPACE_MAX_PATHS + 10, COMFORTABLE_NODES + 10);
        assert_eq!(checks.len(), 2);
        assert_eq!(checks[0].code, "paths");
        assert_eq!(checks[1].code, "nodes");

        let ok_checks = node_checks("test", 10, 100);
        assert!(ok_checks.is_empty());
    }

    fn sheet(cut: Region) -> Sheet {
        Sheet {
            name: "sheet".into(),
            hex: "#000000".into(),
            file_hex: "#000000".into(),
            seen: cut.clone(),
            cut,
        }
    }

    #[test]
    fn a_neck_is_thin_and_what_is_finer_than_the_cut_is_not_there() {
        let o = Options::default();
        let block = geom::rect(0.0, 0.0, 20.0, 20.0);
        let with = |bar: Region| sheet(geom::union(&block, &bar));
        let found = sheet_checks(&with(geom::rect(20.0, 5.0, 30.0, 5.4)), &o);
        assert_eq!(found.len(), 1);
        assert_eq!((found[0].code, found[0].at.len()), ("thin", 1));
        let hair = with(geom::rect(20.0, 5.0, 30.0, 5.02));
        assert!(sheet_checks(&hair, &o).is_empty());
    }

    #[test]
    fn a_sound_sheet_has_no_findings_and_a_speck_is_found() {
        let o = |w| Options {
            min_feature_mm: w,
            ..Options::default()
        };
        assert!(sheet_checks(&sheet(Region::new()), &o(1.0)).is_empty());
        let sound = sheet(geom::rect(0.0, 0.0, 10.0, 10.0));
        assert!(
            sheet_checks(&sound, &o(0.5)).is_empty(),
            "corners are not thin"
        );
        let tiny = sheet(geom::rect(0.0, 0.0, 0.1, 0.1));
        let found = sheet_checks(&tiny, &o(2.0));
        let speck = found.iter().find(|c| c.code == "specks").expect("a speck");
        assert_eq!(speck.message, "1 piece");
        assert_eq!(speck.at.len(), 1);
        assert_eq!(speck.sheet.as_deref(), Some("sheet"));
    }
}
