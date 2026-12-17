//! Facade entry points exercised by tools/check_host_math.py.

use inkvec::{trace, trace_rgba, Options, Traced};

// Integer-only fixture generation keeps host math in the test fixture out of the audit.
fn image() -> Vec<u8> {
    let mut pixels = Vec::new();
    for y in -32_i32..32 {
        for x in -32_i32..32 {
            let radius2 = 2 * x * x + y * y;
            let rgba = match radius2 {
                0..=160 => [0, 0, 0, 0],
                161..=500 => [40 + (x + 32) as u8 * 3, 90, 180, 255],
                501..=575 => [25, 65, 110, 128],
                _ if (x - 18).abs() <= 1 && (-20..=24).contains(&y) => [140, 45, 70, 255],
                _ => [0, 0, 0, 0],
            };
            pixels.extend(rgba);
        }
    }
    pixels
}

fn trace_pixels(mode: &str, editing: bool) {
    let mut options = Options::default();
    options.mode = mode.to_owned();
    options.native_alpha = true;
    options.editability = editing;
    options.detect_strokes = true;
    options.minify = editing;
    let result = trace_rgba(&image(), 64, 64, &options).expect("valid RGBA image");
    check_geometry(result, (64, 64));
}

fn check_geometry(result: Traced, dimensions: (u32, u32)) {
    assert_eq!((result.width, result.height), dimensions);
    assert!(
        ["<path", "<ellipse", "<circle", "<rect"]
            .iter()
            .any(|tag| result.svg.contains(tag)),
        "expected traced geometry"
    );
}

#[test]
fn quality() {
    trace_pixels("quality", false);
}

#[test]
fn quality_editable_minified() {
    trace_pixels("quality", true);
}

#[test]
fn balanced() {
    trace_pixels("balanced", false);
}

#[test]
fn fast() {
    trace_pixels("fast", false);
}

#[test]
fn quality_encoded_lossy() {
    let jpeg = include_bytes!("../../../bench/data/corpus_raster/lucide/web/app-window-mac.jpg");
    let result = trace(jpeg, &Options::default()).expect("valid JPEG image");
    check_geometry(result, (400, 400));
}
