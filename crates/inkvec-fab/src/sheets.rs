//! The sheets of each mode, before the machine and the page have their say.
//!
//! A [`Design`] is the chosen colours at the size asked for, with its corner at the origin.
//! [`build`] turns it into [`Sheet`]s, one per piece of material.

use crate::geom::{self, Region};
use crate::options::{Check, Level, Mode, Options};
use crate::regions::{delta_e, hex, ColourRegion};
use crate::stencil;

/// How far inside the colour above a bleed stops, so it cannot peek out past it.
const BLEED_HIDE_MM: f64 = 0.2;

/// Shapes closer than twice this touch: no one can cut a strip between them.
const WELD_MM: f64 = 0.05;

/// Colour a stencil sheet is cut from: the blue-grey of Mylar.
const STENCIL_HEX: &str = "#5f7489";

/// `#rrggbb` (the `#` optional, surrounding space ignored) as bytes; `None` for any other
/// form, including the three-digit one.
fn parse_hex(s: &str) -> Option<[u8; 3]> {
    let s = s.trim().trim_start_matches('#');
    if s.len() != 6 {
        return None;
    }
    let b = |i: usize| u8::from_str_radix(s.get(i..i + 2)?, 16).ok();
    Some([b(0)?, b(2)?, b(4)?])
}

/// The colours to cut, in the order asked for (bottom first).
///
/// Every non-background colour unless [`Options::include`] names some; a named colour picks
/// the visible colour nearest to it in CIEDE2000, if one is within
/// `max(merge_delta_e, 0.5)`. Adjacent duplicates are dropped, and [`Options::order`] then
/// sorts the set (colours it does not name go last, in their original order).
pub fn chosen<'a>(colours: &'a [ColourRegion], o: &Options) -> Vec<&'a ColourRegion> {
    let pick = |names: &[String]| -> Vec<&'a ColourRegion> {
        names
            .iter()
            .filter_map(|s| parse_hex(s))
            .filter_map(|rgb| {
                colours
                    .iter()
                    .min_by(|a, b| delta_e(a.rgb, rgb).total_cmp(&delta_e(b.rgb, rgb)))
                    .filter(|c| delta_e(c.rgb, rgb) <= o.merge_delta_e.max(0.5))
            })
            .collect()
    };
    let mut set: Vec<&ColourRegion> = if o.include.is_empty() {
        colours.iter().filter(|c| !c.background).collect()
    } else {
        pick(&o.include)
    };
    set.dedup_by(|a, b| a.rgb == b.rgb);
    if !o.order.is_empty() {
        let order = pick(&o.order);
        set.sort_by_key(|c| {
            order
                .iter()
                .position(|x| x.rgb == c.rgb)
                .unwrap_or(usize::MAX)
        });
    }
    set
}

/// The bounds of what is to be cut, as drawn: `None` when nothing is chosen.
pub fn extent(set: &[&ColourRegion]) -> Option<[f64; 4]> {
    set.iter()
        .filter_map(|c| geom::bounds(&c.region))
        .reduce(geom::join_bounds)
}

/// What [`Design::join_colours`] did.
#[derive(Default)]
pub struct Joined {
    /// Each colour that was joined, with the one it is now cut with.
    pub pairs: Vec<[String; 2]>,
    /// How many of the colours asked for have a piece that can be cut and kept.
    pub cuttable: usize,
    /// The colours left that have none.
    pub slivers: Vec<String>,
}

/// The colours to cut, at the size asked for.
pub struct Design {
    /// Bottom first.
    pub colours: Vec<ColourRegion>,
    /// Width and height; the top-left corner is the origin.
    pub size: [f64; 2],
}

impl Design {
    /// `set` scaled so that what is cut, not the page it was drawn on, is
    /// [`Options::width_mm`] wide, moved to the origin, and mirrored if it is to be cut from
    /// the back.
    pub fn new(set: &[&ColourRegion], o: &Options) -> Self {
        let Some(b) = extent(set).filter(|b| b[2] > b[0]) else {
            return Self {
                colours: Vec::new(),
                size: [o.width_mm, o.width_mm],
            };
        };
        let s = o.width_mm / (b[2] - b[0]);
        let place = |p: geom::Pt| {
            let x = (p[0] - b[0]) * s;
            [if o.mirror { o.width_mm - x } else { x }, (p[1] - b[1]) * s]
        };
        let colours = set
            .iter()
            .map(|c| {
                let mut c = (*c).clone();
                c.region = geom::map(&c.region, place, o.mirror);
                c.area_mm2 *= s * s;
                for l in &mut c.strokes {
                    l.path.iter_mut().for_each(|p| *p = place(*p));
                    l.width_mm *= s;
                }
                c
            })
            .collect();
        Self {
            colours,
            size: [o.width_mm, (b[3] - b[1]) * s],
        }
    }

    /// Join colours until at most [`Options::max_colours`] are left, where each is a sheet of
    /// its own.
    ///
    /// What a join costs is how far it moves the colour of what can be cut: the squared
    /// CIEDE2000 between the two times `a·b / (a + b)` of their areas (Ward's criterion), an
    /// area counting only in pieces the material holds, neither too narrow nor too small. A
    /// colour that is nothing but slivers and specks so costs nothing and goes first, to the colour most like it. The larger of
    /// two gives the joined one its colour and its place in the stack.
    pub fn join_colours(&mut self, o: &Options) -> Joined {
        let mut out = Joined::default();
        if !o.sheet_per_colour() {
            return out;
        }
        // A pen draws a line of any width.
        let holds = |c: &ColourRegion| match o.mode {
            Mode::Lines => geom::area(&c.region),
            _ => geom::opening(&c.region, o.min_feature_mm)
                .iter()
                .map(geom::shape_area)
                .filter(|a| *a >= o.speck_mm2())
                .sum(),
        };
        let mut wide: Vec<f64> = self.colours.iter().map(holds).collect();
        out.cuttable = wide.iter().filter(|w| **w > 0.0).count();
        let most = if o.max_colours == 0 {
            usize::MAX
        } else {
            o.max_colours
        };
        while self.colours.len() > most {
            let cost = |i: usize, j: usize| {
                let apart = delta_e(self.colours[i].rgb, self.colours[j].rgb);
                let (a, b) = (wide[i], wide[j]);
                let moved = if a.min(b) > 0.0 { a * b / (a + b) } else { 0.0 };
                (moved * apart * apart, apart)
            };
            let pairs = (0..self.colours.len()).flat_map(|j| (0..j).map(move |i| (i, j)));
            let Some((i, j)) = pairs.min_by(|&(a, b), &(c, d)| {
                let (p, q) = (cost(a, b), cost(c, d));
                p.0.total_cmp(&q.0).then(p.1.total_cmp(&q.1))
            }) else {
                break;
            };
            let size = |k: usize| (wide[k], self.colours[k].area_mm2);
            let (into, from) = if size(i) >= size(j) { (i, j) } else { (j, i) };
            let gone = self.colours.remove(from);
            let weight = wide.remove(from);
            let into = into - usize::from(from < into);
            wide[into] += weight;
            let to = &mut self.colours[into];
            to.region = geom::union(&to.region, &gone.region);
            to.area_mm2 += gone.area_mm2;
            to.strokes.extend(gone.strokes);
            let (from, to) = (hex(gone.rgb), hex(to.rgb));
            for pair in &mut out.pairs {
                if pair[1] == from {
                    pair[1].clone_from(&to);
                }
            }
            out.pairs.push([from, to]);
        }
        out.slivers = (self.colours.iter().zip(&wide))
            .filter(|(_, w)| **w <= 0.0)
            .map(|(c, _)| hex(c.rgb))
            .collect();
        out
    }

    /// All of it, joined.
    pub fn outline(&self) -> Region {
        geom::union_all(self.colours.iter().map(|c| &c.region))
    }
}

/// One piece of material.
pub struct Sheet {
    /// Name, for the file and the list.
    pub name: String,
    /// The colour it gives the finished piece.
    pub hex: String,
    /// The colour its file is drawn in.
    pub file_hex: String,
    /// What is cut.
    pub cut: Region,
    /// What of it is seen once the piece is finished: a layered sheet without its bleed, the
    /// openings of a stencil.
    pub seen: Region,
}

impl Sheet {
    /// A sheet of one colour, seen whole.
    fn plain(name: &str, hex: String, cut: Region) -> Self {
        Self {
            name: name.into(),
            file_hex: hex.clone(),
            hex,
            seen: cut.clone(),
            cut,
        }
    }
}

/// The base sheets of `d` for [`Options::mode`], bottom first. [`Mode::Lines`] has none: its
/// drawings are made by [`crate::plan`].
pub fn build(d: &Design, o: &Options, checks: &mut Vec<Check>) -> Vec<Sheet> {
    if d.colours.is_empty() {
        return Vec::new();
    }
    match o.mode {
        Mode::Lines => Vec::new(),
        Mode::SingleColour => vec![Sheet::plain("Cut", joined_hex(d), d.outline())],
        Mode::Inlay => d
            .colours
            .iter()
            .map(|c| Sheet::plain(&hex(c.rgb), hex(c.rgb), c.region.clone()))
            .collect(),
        Mode::Layered => layered(d, o),
        Mode::Stencil => stencils(d, o, checks),
        Mode::Sticker => {
            // Grow by the margin, then close the small notches a contour knife cannot
            // follow, and drop holes: a sticker is one piece.
            let grown = geom::offset(&d.outline(), o.sticker_margin_mm);
            let smooth = geom::closing(&grown, 2.0 * o.sticker_margin_mm);
            vec![Sheet::plain(
                "Contour",
                "#000000".into(),
                geom::fill_holes(&smooth),
            )]
        }
    }
}

/// The colour of everything joined: its own when there is one, black when there are more.
fn joined_hex(d: &Design) -> String {
    match &d.colours[..] {
        [one] => hex(one.rgb),
        _ => "#000000".into(),
    }
}

/// One sheet per colour, each running [`Options::bleed_mm`] under the colours above it.
///
/// A sheet grows inside the one shape it makes together with every colour above it, stopping
/// [`BLEED_HIDE_MM`] short of that shape's edge so it cannot peek out. Where the two meet
/// there is no edge, so the bleed stays joined to the sheet it belongs to. A hole the colours above cover completely
/// is filled: a filled sheet has nothing to weed and nothing to line up there.
fn layered(d: &Design, o: &Options) -> Vec<Sheet> {
    (0..d.colours.len())
        .map(|k| {
            let own = &d.colours[k].region;
            let above = geom::union_all(d.colours[k + 1..].iter().map(|c| &c.region));
            // Grown a little before it is shrunk, which closes the cracks between shapes
            // that were traced to touch.
            let together = geom::offset(&geom::union(own, &above), WELD_MM);
            let hidden = geom::offset(&together, -(WELD_MM + BLEED_HIDE_MM));
            let under = geom::intersection(&geom::offset(own, o.bleed_mm), &hidden);
            let colour = hex(d.colours[k].rgb);
            Sheet {
                name: colour.clone(),
                file_hex: colour.clone(),
                hex: colour,
                cut: geom::union_all([own, &under, &covered_holes(own, &above)]),
                seen: own.clone(),
            }
        })
        .collect()
}

/// The holes of `own` that `above` covers (to within a hundredth of their area).
fn covered_holes(own: &Region, above: &Region) -> Region {
    geom::difference(&geom::fill_holes(own), own)
        .into_iter()
        .filter(|h| {
            let hole = vec![h.clone()];
            geom::area(&geom::difference(&hole, above)) <= 0.01 * geom::shape_area(h)
        })
        .collect()
}

/// The artwork cut out of a framed sheet, its loose pieces bridged ([`stencil::stencil`]).
///
/// One stencil per colour when [`Options::stencil_per_colour`], painted bottom first: each
/// opening reaches under the colours painted after it, as a layered sheet does, and all the
/// sheets have the same frame.
fn stencils(d: &Design, o: &Options, checks: &mut Vec<Check>) -> Vec<Sheet> {
    let paints = if o.stencil_per_colour && d.colours.len() > 1 {
        layered(d, o)
    } else {
        vec![Sheet::plain("Stencil", joined_hex(d), d.outline())]
    };
    let m = o.stencil_margin_mm;
    let frame = geom::rect(-m, -m, d.size[0] + m, d.size[1] + m);
    let mut bridges = 0;
    let sheets = paints
        .into_iter()
        .map(|p| {
            let (sheet, n) = stencil::stencil(&p.cut, &frame, o.bridge_mm);
            bridges += n.len();
            let seen = geom::difference(&frame, &sheet);
            Sheet {
                cut: sheet,
                seen,
                file_hex: STENCIL_HEX.into(),
                ..p
            }
        })
        .collect();
    if bridges > 0 {
        checks.push(Check::new(
            Level::Info,
            "bridges",
            format!(
                "Loose pieces that would fall out of the stencil are held by {bridges} bridge(s), {} mm wide; large ones by two.",
                o.bridge_mm
            ),
        ));
    }
    sheets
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

    /// A 60 mm square in two halves, red left and blue right, blue on top.
    fn halves() -> Vec<ColourRegion> {
        vec![
            colour([255, 0, 0], geom::rect(0.0, 0.0, 30.0, 60.0)),
            colour([0, 0, 255], geom::rect(30.0, 0.0, 60.0, 60.0)),
        ]
    }

    fn design(cs: &[ColourRegion], o: &Options) -> Design {
        Design::new(&chosen(cs, o), o)
    }

    #[test]
    fn joining_takes_slivers_first_then_what_is_most_alike() {
        let mut slivers = geom::rect(40.0, 0.0, 40.2, 20.0);
        slivers.extend(geom::rect(45.0, 0.0, 45.1, 0.1));
        let set = [
            colour([240, 110, 40], geom::rect(0.0, 0.0, 30.0, 20.0)),
            colour([30, 30, 30], geom::rect(30.0, 0.0, 40.0, 20.0)),
            colour([40, 30, 20], geom::rect(50.0, 0.0, 53.0, 3.0)),
            // Far from every other colour, and nowhere wide enough to cut.
            colour([40, 200, 90], slivers),
        ];
        let all: Vec<&ColourRegion> = set.iter().collect();
        let join = |max_colours| {
            let o = Options {
                mode: Mode::Layered,
                width_mm: 53.0,
                max_colours,
                ..Options::default()
            };
            let mut d = Design::new(&all, &o);
            let area = geom::area(&d.outline());
            let j = d.join_colours(&o);
            assert!(
                (geom::area(&d.outline()) - area).abs() < 0.01,
                "nothing is left out"
            );
            (d.colours.iter().map(|c| hex(c.rgb)).collect::<Vec<_>>(), j)
        };
        let (kept, j) = join(0);
        assert_eq!((kept.len(), j.pairs.len(), j.cuttable), (4, 0, 3));
        assert_eq!(j.slivers, ["#28c85a"]);
        let (kept, j) = join(3);
        assert_eq!(kept, ["#f06e28", "#1e1e1e", "#281e14"]);
        assert!(j.slivers.is_empty() && j.pairs[0][0] == "#28c85a");
        // The two near blacks, and the orange stays itself however few are asked for.
        let (kept, _) = join(2);
        assert_eq!(kept, ["#f06e28", "#1e1e1e"]);
        let (kept, j) = join(1);
        assert_eq!(kept, ["#f06e28"]);
        assert!(j.pairs.iter().all(|p| p[1] == "#f06e28"), "{:?}", j.pairs);
    }

    #[test]
    fn a_hole_the_colour_above_covers_is_filled() {
        // A 20 mm square with a 4 mm hole, and a 6 mm square on top covering it.
        let base = geom::difference(
            &geom::rect(0.0, 0.0, 20.0, 20.0),
            &geom::rect(8.0, 8.0, 12.0, 12.0),
        );
        let top = geom::rect(7.0, 7.0, 13.0, 13.0);
        let filled = covered_holes(&base, &top);
        assert!((geom::area(&filled) - 16.0).abs() < 1e-6);
        // Not covered: nothing is filled.
        assert!(covered_holes(&base, &geom::rect(30.0, 30.0, 31.0, 31.0)).is_empty());
    }

    #[test]
    fn the_background_is_left_out_and_the_order_is_kept() {
        let mut page = colour([255, 255, 255], geom::rect(0.0, 0.0, 50.0, 50.0));
        page.background = true;
        let cs = vec![
            page,
            colour([255, 0, 0], geom::rect(5.0, 5.0, 20.0, 20.0)),
            colour([0, 0, 255], geom::rect(25.0, 25.0, 30.0, 30.0)),
        ];
        let o = Options {
            order: vec!["#0000ff".into(), "#ff0000".into()],
            ..Options::default()
        };
        let set = chosen(&cs, &o);
        assert_eq!(
            set.iter().map(|c| c.rgb).collect::<Vec<_>>(),
            vec![[0, 0, 255], [255, 0, 0]]
        );
    }

    #[test]
    fn a_bleed_is_part_of_its_sheet_and_does_not_peek_out() {
        let o = Options {
            mode: Mode::Layered,
            width_mm: 60.0,
            bleed_mm: 0.8,
            ..Options::default()
        };
        let sheets = build(&design(&halves(), &o), &o, &mut Vec::new());
        let red = &sheets[0].cut;
        assert_eq!(red.len(), 1, "one piece, with no strip beside it");
        let b = geom::bounds(red).unwrap();
        assert!((b[2] - 30.8).abs() < 0.01, "reaches 0.8 under: {b:?}");
        // At the top and bottom edges the blue ends at nothing, and the bleed stops short.
        let edge = geom::intersection(red, &geom::rect(30.01, 0.0, 31.0, 0.19));
        assert!(geom::area(&edge) < 1e-6);
        assert_eq!(
            geom::area(&sheets[1].cut),
            1800.0,
            "the top sheet is as drawn"
        );
    }

    #[test]
    fn a_bleed_crosses_the_crack_between_shapes_traced_to_touch() {
        let mut cs = halves();
        cs[1].region = geom::rect(30.01, 0.0, 60.0, 60.0);
        let o = Options {
            mode: Mode::Layered,
            width_mm: 60.0,
            ..Options::default()
        };
        let sheets = build(&design(&cs, &o), &o, &mut Vec::new());
        assert_eq!(sheets[0].cut.len(), 1);
    }

    #[test]
    fn the_width_asked_for_is_the_artworks_not_the_pages() {
        // 20 mm of artwork somewhere on a larger page.
        let cs = vec![colour([0, 0, 0], geom::rect(70.0, 40.0, 90.0, 50.0))];
        let o = Options {
            width_mm: 80.0,
            ..Options::default()
        };
        let d = design(&cs, &o);
        assert_eq!(d.size, [80.0, 40.0]);
        assert_eq!(geom::bounds(&d.outline()), Some([0.0, 0.0, 80.0, 40.0]));
    }

    #[test]
    fn a_stencil_per_colour_shares_one_frame() {
        let o = Options {
            mode: Mode::Stencil,
            width_mm: 60.0,
            ..Options::default()
        };
        let sheets = build(&design(&halves(), &o), &o, &mut Vec::new());
        assert_eq!(sheets.len(), 2);
        for s in &sheets {
            assert_eq!(geom::bounds(&s.cut), Some([-10.0, -10.0, 70.0, 70.0]));
        }
        // The red opening runs under the blue, and each opening is its own half.
        assert!(geom::area(&sheets[0].seen) > 1800.0 + 30.0);
        assert!((geom::area(&sheets[1].seen) - 1800.0).abs() < 1.0);
        let one = Options {
            stencil_per_colour: false,
            ..o
        };
        assert_eq!(
            build(&design(&halves(), &one), &one, &mut Vec::new()).len(),
            1
        );
    }

    #[test]
    fn a_mirrored_design_keeps_its_place_and_its_holes() {
        let ring = geom::difference(
            &geom::rect(0.0, 0.0, 20.0, 20.0),
            &geom::rect(2.0, 5.0, 6.0, 15.0),
        );
        let o = Options {
            width_mm: 20.0,
            mirror: true,
            ..Options::default()
        };
        let d = design(&[colour([0, 0, 0], ring)], &o);
        let r = d.outline();
        assert!((geom::area(&r) - 360.0).abs() < 1e-6);
        assert!(
            !geom::contains(&r, [16.0, 10.0]),
            "the hole is now at the right"
        );
        assert!(geom::contains(&r, [4.0, 10.0]));
    }
}
