//! SVG parsing, geometry refitting and byte-only compaction under the host math audit.

use inkvec_svgmin::{compact, minify, Options};

const SVG: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" width="96" height="80">
  <path transform="rotate(8 40 40) skewX(12)" fill="#244080"
    d="M 9 42 C 6 17 25 7 42 13 A 25 18 15 0 1 74 39 Q 65 72 46 69 Z"/>
</svg>"##;

#[test]
fn minify_transformed_mixed_path() {
    let (result, report) = minify(SVG, &Options::default()).expect("valid SVG");
    assert_eq!(report.paths, 1);
    assert!(report.segments_before >= 3);
    assert!(result.contains("<svg") && result.contains("</svg>"));
}

#[test]
fn compact_transformed_mixed_path() {
    let (result, report) = compact(SVG, &Options::default()).expect("valid SVG");
    assert_eq!(report.paths, 1);
    assert!(result.contains("<path"));
}
