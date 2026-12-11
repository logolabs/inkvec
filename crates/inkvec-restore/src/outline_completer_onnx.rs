//! ONNX Runtime execution backend for the 1D amodal outline completer (`outline_completer.onnx`,
//! 2.4 MB / `outline_completer_fp16.onnx`, 1.3 MB, ~2–5 ms CPU per covered shape).
//!
//! Exact Rust port of `tools/zipdepth_order/outline_ship.py` (`frame`, `room`, `features`,
//! `redraw`). Every redrawn outline proposed by this model is strictly checked by
//! `inkvec_cli::layers::check::certify_completion` (`V ⊆ E ⊆ V ∪ U`), so the model can
//! never alter any visible pixel.

use std::error::Error;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::TensorRef;

/// Fixed outline sample count expected by `outline_completer.onnx`.
pub const OUTLINE_LEN: usize = 1024;
/// Input feature channel count (`[1, 15, 1024]`).
pub const FEATURE_DIM: usize = 15;
/// Cover occupancy grid resolution (`48 x 48`).
pub const COVER_GRID: usize = 48;
/// Number of ray-cast steps along each normal direction for `room`.
const ROOM_STEPS: usize = 16;
/// Step size in units of the loop's half-extent for `room`.
const ROOM_STEP: f64 = 0.1;

/// Locate the default `outline_completer` ONNX export when no explicit path is passed:
/// `INKVEC_AMODAL_ONNX`, then beside the executable, then `crates/inkvec-restore/models/`,
/// then `tools/zipdepth_order/outline_completer/`.
pub fn default_onnx_path() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("INKVEC_AMODAL_ONNX") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    let names = ["outline_completer.onnx", "outline_completer_fp16.onnx"];
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for name in names {
                let beside = dir.join(name);
                if beside.is_file() {
                    return Some(beside);
                }
            }
        }
    }
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    for rel in ["models", "../../tools/zipdepth_order/outline_completer"] {
        for name in names {
            let p = manifest.join(rel).join(name);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

/// Frame `(cx, cy, half)` of a closed 2D loop: box centre and half of the larger side.
pub fn loop_frame(xy: &[[f64; 2]]) -> ([f64; 2], f64) {
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &[x, y] in xy {
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
    }
    let c = [0.5 * (min_x + max_x), 0.5 * (min_y + max_y)];
    let half = (0.5 * (max_x - min_x).max(max_y - min_y)).max(1e-3);
    (c, half)
}

/// Build the exact `[15, OUTLINE_LEN]` feature tensor and scaled chord guess `[[f64; 2]; OUTLINE_LEN]`
/// matching `outline_ship.py::features` + `room`.
pub fn build_features(
    xy: &[[f64; 2]; OUTLINE_LEN],
    flag: &[bool; OUTLINE_LEN],
    t_frac: &[f32; OUTLINE_LEN],
    chord: &[[f64; 2]; OUTLINE_LEN],
    cover_grid: &[bool; COVER_GRID * COVER_GRID],
) -> (Vec<f32>, Vec<[f64; 2]>, [f64; 2], f64) {
    let (centre, half) = loop_frame(xy);
    let window = 2.0 * half;
    let mut p = vec![[0.0f64; 2]; OUTLINE_LEN];
    let mut guess = vec![[0.0f64; 2]; OUTLINE_LEN];
    for i in 0..OUTLINE_LEN {
        p[i] = [(xy[i][0] - centre[0]) / half, (xy[i][1] - centre[1]) / half];
        guess[i] = [
            (chord[i][0] - centre[0]) / half,
            (chord[i][1] - centre[1]) / half,
        ];
    }

    let mut total_len = 0.0f64;
    for i in 0..OUTLINE_LEN {
        let nxt = (i + 1) % OUTLINE_LEN;
        let dx = p[nxt][0] - p[i][0];
        let dy = p[nxt][1] - p[i][1];
        total_len += dx.hypot(dy);
    }
    let log_len = (total_len.max(1e-9).ln() / 3.0) as f32;

    let mut feats = vec![0.0f32; FEATURE_DIM * OUTLINE_LEN];
    for i in 0..OUTLINE_LEN {
        let prev = (i + OUTLINE_LEN - 1) % OUTLINE_LEN;
        let next = (i + 1) % OUTLINE_LEN;
        let ax = p[next][0] - p[prev][0];
        let ay = p[next][1] - p[prev][1];
        let an = ax.hypot(ay).max(1e-6);
        let dir_x = ax / an;
        let dir_y = ay / an;

        // Room along +normal and -normal in the 48x48 cover grid.
        let mut r0 = 0.0f32;
        let mut r1 = 0.0f32;
        let r2 = if flag[i] { 1.0f32 } else { 0.0f32 };
        if flag[i] {
            let nx = dir_y;
            let ny = -dir_x;
            for (col, sign) in [(0usize, 1.0f64), (1usize, -1.0f64)] {
                let mut run = 0usize;
                for s in 1..=ROOM_STEPS {
                    let reach = s as f64 * ROOM_STEP * half;
                    let sx = xy[i][0] + sign * nx * reach;
                    let sy = xy[i][1] + sign * ny * reach;
                    let gx = ((((sx - centre[0]) / window + 1.0) * 0.5) * COVER_GRID as f64).floor()
                        as isize;
                    let gy = ((((sy - centre[1]) / window + 1.0) * 0.5) * COVER_GRID as f64).floor()
                        as isize;
                    if gx >= 0
                        && gx < COVER_GRID as isize
                        && gy >= 0
                        && gy < COVER_GRID as isize
                        && cover_grid[gy as usize * COVER_GRID + gx as usize]
                    {
                        run += 1;
                    } else {
                        break;
                    }
                }
                let val = (run as f64 * ROOM_STEP) as f32;
                if col == 0 {
                    r0 = val;
                } else {
                    r1 = val;
                }
            }
        }

        // Layout: [15, N] row-major (channel c, point i -> c * OUTLINE_LEN + i).
        feats[i] = p[i][0] as f32;
        feats[OUTLINE_LEN + i] = p[i][1] as f32;
        feats[2 * OUTLINE_LEN + i] = dir_x as f32;
        feats[3 * OUTLINE_LEN + i] = dir_y as f32;
        feats[4 * OUTLINE_LEN + i] = if flag[i] { 1.0 } else { 0.0 };
        feats[5 * OUTLINE_LEN + i] = t_frac[i];
        feats[6 * OUTLINE_LEN + i] = (guess[i][0] - p[i][0]) as f32;
        feats[7 * OUTLINE_LEN + i] = (guess[i][1] - p[i][1]) as f32;
        feats[8 * OUTLINE_LEN + i] = log_len;
        feats[9 * OUTLINE_LEN + i] = r0;
        feats[10 * OUTLINE_LEN + i] = r1;
        feats[11 * OUTLINE_LEN + i] = r2;
        // Channels 12..15 remain zero, matching outline_ship.py.
    }

    (feats, guess, centre, half)
}

/// `outline_completer.onnx` executed via ONNX Runtime on the CPU.
pub struct OnnxOutlineCompleter {
    session: Mutex<Session>,
}

impl std::fmt::Debug for OnnxOutlineCompleter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OnnxOutlineCompleter")
            .finish_non_exhaustive()
    }
}

impl OnnxOutlineCompleter {
    /// Load `outline_completer.onnx` (or fp16 export) into an optimised CPU ONNX Runtime session.
    pub fn load(onnx: &Path) -> Result<Self, Box<dyn Error>> {
        if !onnx.is_file() {
            return Err(format!("outline completer ONNX file not found: {}", onnx.display()).into());
        }
        let mut builder = Session::builder()
            .map_err(|e| e.to_string())?
            .with_optimization_level(GraphOptimizationLevel::All)
            .map_err(|e| e.to_string())?
            .with_intra_threads(1)
            .map_err(|e| e.to_string())?;
        let session = builder
            .commit_from_file(onnx)
            .map_err(|e| format!("loading {}: {e}", onnx.display()))?;
        Ok(Self {
            session: Mutex::new(session),
        })
    }

    /// Predict redrawn `[OUTLINE_LEN]` points in picture pixels (hidden points updated, visible
    /// points kept exact).
    pub fn redraw_loop(
        &self,
        xy: &[[f64; 2]; OUTLINE_LEN],
        flag: &[bool; OUTLINE_LEN],
        t_frac: &[f32; OUTLINE_LEN],
        chord: &[[f64; 2]; OUTLINE_LEN],
        cover_grid: &[bool; COVER_GRID * COVER_GRID],
    ) -> Result<Vec<[f64; 2]>, Box<dyn Error>> {
        let (feats, guess, centre, half) = build_features(xy, flag, t_frac, chord, cover_grid);
        let input = TensorRef::from_array_view(([1usize, FEATURE_DIM, OUTLINE_LEN], feats.as_slice()))
            .map_err(|e| e.to_string())?;
        let mut session = self
            .session
            .lock()
            .map_err(|_| "outline completer session lock poisoned")?;
        let outputs = session
            .run(ort::inputs!["points" => input])
            .map_err(|e| format!("outline completer inference: {e}"))?;
        let (_, offsets) = outputs["offsets"]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("reading outline completer offsets: {e}"))?;
        if offsets.len() < 2 * OUTLINE_LEN {
            return Err(format!(
                "outline completer output has {} floats, expected {}",
                offsets.len(),
                2 * OUTLINE_LEN
            )
            .into());
        }
        let mut out = Vec::with_capacity(OUTLINE_LEN);
        for i in 0..OUTLINE_LEN {
            if flag[i] {
                let ox = offsets[i] as f64;
                let oy = offsets[OUTLINE_LEN + i] as f64;
                out.push([
                    (guess[i][0] + ox) * half + centre[0],
                    (guess[i][1] + oy) * half + centre[1],
                ]);
            } else {
                out.push(xy[i]);
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_features_produces_finite_tensor_of_exact_shape() {
        let mut xy = [[0.0f64; 2]; OUTLINE_LEN];
        let mut flag = [false; OUTLINE_LEN];
        let mut t_frac = [0.0f32; OUTLINE_LEN];
        let mut chord = [[0.0f64; 2]; OUTLINE_LEN];
        for i in 0..OUTLINE_LEN {
            let a = 2.0 * std::f64::consts::PI * (i as f64) / (OUTLINE_LEN as f64);
            xy[i] = [256.0 + 100.0 * a.cos(), 256.0 + 100.0 * a.sin()];
            chord[i] = xy[i];
            if (100..200).contains(&i) {
                flag[i] = true;
                t_frac[i] = (i - 100) as f32 / 100.0;
            }
        }
        let grid = [false; COVER_GRID * COVER_GRID];
        let (feats, guess, c, half) = build_features(&xy, &flag, &t_frac, &chord, &grid);
        assert_eq!(feats.len(), FEATURE_DIM * OUTLINE_LEN);
        assert_eq!(guess.len(), OUTLINE_LEN);
        assert!((c[0] - 256.0).abs() < 1.0 && (half - 100.0).abs() < 1.0);
        assert!(feats.iter().all(|v| v.is_finite()));
    }
}
