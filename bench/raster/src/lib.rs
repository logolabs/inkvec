//! Draws an SVG for the regression gate, straight into the caller's memory.
//!
//! The gate's renderer, `resvg_py`, hands every picture over as a PNG, which Python unpacks at
//! once, and is built for size. Packing and unpacking took most of the time of scoring an icon.
//! This is the same `resvg`, built for speed, without the PNG: the same pixels, since every
//! number of the recorded baselines was read from them (`bench/tests/test_raster.py`).
//!
//! `bench/inkvec_bench/render.py` loads it if it has been built, and uses `resvg_py` if not:
//!
//! ```text
//! cargo build --release --manifest-path bench/raster/Cargo.toml
//! ```

use resvg::tiny_skia::{IntSize, Pixmap, Transform};
use resvg::usvg::{Options, Size, Tree};

/// Draw the SVG text `svg` at `w × h`, or `None` if it cannot be drawn at that size exactly.
/// The options are those `resvg_py.svg_to_bytes` sets.
fn draw(svg: &str, w: u32, h: u32) -> Option<Pixmap> {
    let options = Options {
        dpi: 0.0,
        font_size: 16.0,
        default_size: Size::from_wh(w as f32, h as f32)?,
        ..Options::default()
    };
    let tree = Tree::from_str(svg.trim(), &options).ok()?;
    let own = tree.size().to_int_size();
    let size = own.scale_to(IntSize::from_wh(w, h)?);
    if (size.width(), size.height()) != (w, h) {
        return None;
    }
    let mut picture = Pixmap::new(w, h)?;
    let (from, to) = (own.to_size(), size.to_size());
    let scale = Transform::from_scale(to.width() / from.width(), to.height() / from.height());
    resvg::render(&tree, scale, &mut picture.as_mut());
    Some(picture)
}

/// Draw the UTF-8 SVG of `len` bytes at `svg` into the `4 w h` bytes at `out`: red, green, blue
/// and alpha of each pixel, row by row, the colours not multiplied by the alpha. Returns 1, or
/// 0 if it cannot be drawn, when `out` is left as it was.
///
/// # Safety
///
/// `svg` must be readable for `len` bytes and `out` writable for `4 w h`, and nothing else may
/// use either during the call.
#[no_mangle]
pub unsafe extern "C" fn inkvec_raster(
    svg: *const u8,
    len: usize,
    w: u32,
    h: u32,
    out: *mut u8,
) -> i32 {
    if svg.is_null() || out.is_null() {
        return 0;
    }
    let svg = std::slice::from_raw_parts(svg, len);
    // A panic must not cross into the caller.
    let drawn = std::panic::catch_unwind(|| draw(std::str::from_utf8(svg).ok()?, w, h));
    let Ok(Some(picture)) = drawn else {
        return 0;
    };
    let out = std::slice::from_raw_parts_mut(out, 4 * w as usize * h as usize);
    for (to, from) in out.chunks_exact_mut(4).zip(picture.pixels()) {
        // What the PNG would hold.
        let c = from.demultiply();
        to.copy_from_slice(&[c.red(), c.green(), c.blue(), c.alpha()]);
    }
    1
}
