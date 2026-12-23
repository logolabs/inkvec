//! `--node-placer`: a trained network proposes where a boundary's nodes go.
//!
//! After the dynamic program has fitted a boundary, the network is shown its measured points
//! and asked for nodes; `inkvec_fit::node_placer` draws the curve through them and keeps it
//! only if it passes a set of checks against the fit. Off by default, Quality mode's colour
//! trace only, and only in a build with ONNX Runtime (feature `restore-model`). The weights
//! are a separate file.
//!
//! The flag never fails quietly: a build without the runtime, or weights that are missing or
//! do not load, stop the trace with an error before it starts; a mode that has no use for
//! the flag warns; and a boundary the network fails on keeps its fit and is reported.

use crate::args::Args;
use crate::diag;
use inkvec_core::Polyline;
use inkvec_fit::node_placer::{has_curves, Options, Reject};
use inkvec_fit::{FitConfig, FittedPath};
use inkvec_trace::planar::PlanarMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

#[cfg(feature = "restore-model")]
use inkvec_restore::node_placer_onnx::OnnxNodePlacer as Network;

/// Never built: without ONNX Runtime there is no network to load.
#[cfg(not(feature = "restore-model"))]
#[derive(Debug)]
enum Network {}

/// The network and its settings, with a tally of what became of each boundary.
pub(crate) struct Placer {
    network: std::sync::Arc<Network>,
    opts: Options,
    tally: Tally,
}

/// What became of the boundaries of one trace.
#[derive(Default)]
struct Tally {
    /// Not shown to the network: mirrored, on the image frame, too short, or all lines.
    skipped: AtomicUsize,
    /// Proposals made.
    proposed: AtomicUsize,
    /// Proposals that replaced the fit.
    accepted: AtomicUsize,
    /// Refusals, by [`Reject::ALL`]'s order.
    refused: [AtomicUsize; Reject::ALL.len()],
    /// Boundaries the network failed on, and what it said the first time.
    failed: AtomicUsize,
    error: Mutex<Option<String>>,
}

fn bump(n: &AtomicUsize) {
    n.fetch_add(1, Ordering::Relaxed);
}

/// Why a trace with these settings never reaches the placer, if it does not.
fn unused(args: &Args) -> Option<String> {
    if args.bilevel {
        Some("--bilevel".into())
    } else if args.mode.fast_engine() {
        Some(format!("--mode {}", args.mode.name()))
    } else {
        None
    }
}

/// Check, before a trace starts, that the placer it asks for can run. Loads the weights,
/// which stay loaded for [`load`].
pub(crate) fn check(args: &Args) -> Result<(), String> {
    if !args.node_placer {
        return Ok(());
    }
    if let Some(why) = unused(args) {
        warn_unused(args, &why);
        return Ok(());
    }
    load(args).map(|_| ())
}

/// Say that the placer was asked for but `why` leaves nothing for it to do.
pub(crate) fn warn_unused(args: &Args, why: &str) {
    if args.node_placer {
        diag::warn(|| format!("warning: --node-placer has no effect with {why}"));
    }
}

/// The placer a colour trace with these settings uses: `None` when it asks for none.
pub(crate) fn load(args: &Args) -> Result<Option<Placer>, String> {
    if !args.node_placer || unused(args).is_some() {
        return Ok(None);
    }
    let opts = match inkvec_core::env::text("INKVEC_NODE_PLACER_CFG") {
        Some(list) => Options::parse(list).map_err(|e| format!("INKVEC_NODE_PLACER_CFG: {e}"))?,
        None => Options::default(),
    };
    Ok(Some(Placer {
        network: network(args)?,
        opts,
        tally: Tally::default(),
    }))
}

#[cfg(not(feature = "restore-model"))]
fn network(_: &Args) -> Result<std::sync::Arc<Network>, String> {
    Err(
        "--node-placer: this binary was built without ONNX Runtime; rebuild with \
         `--features restore-model`"
            .into(),
    )
}

/// Where the weights are when `--node-placer-weights` does not say:
/// `INKVEC_NODE_PLACER_ONNX`, which must then exist, or the file beside the program or in a
/// `models/` folder there.
#[cfg(feature = "restore-model")]
fn default_weights() -> Result<std::path::PathBuf, String> {
    use inkvec_restore::node_placer_onnx::FILE;
    if let Some(p) = inkvec_core::env::path("INKVEC_NODE_PLACER_ONNX") {
        return Ok(p);
    }
    let dir = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(std::path::Path::to_path_buf))
        .unwrap_or_default();
    [dir.join(FILE), dir.join("models").join(FILE)]
        .into_iter()
        .find(|p| p.is_file())
        .ok_or_else(|| {
            format!(
                "--node-placer: no weights: give --node-placer-weights <file>, set \
                 INKVEC_NODE_PLACER_ONNX, or put {FILE} beside the program ({})",
                dir.display()
            )
        })
}

/// The network named by the settings, loaded once per process and path.
#[cfg(feature = "restore-model")]
fn network(args: &Args) -> Result<std::sync::Arc<Network>, String> {
    use std::path::PathBuf;
    use std::sync::Arc;
    static LOADED: Mutex<Option<(PathBuf, Arc<Network>)>> = Mutex::new(None);

    let path = match &args.node_placer_weights {
        Some(p) => p.clone(),
        None => default_weights()?,
    };
    let mut loaded = LOADED
        .lock()
        .map_err(|_| "--node-placer: loading panicked".to_string())?;
    if let Some((_, network)) = loaded.as_ref().filter(|(p, _)| *p == path) {
        return Ok(Arc::clone(network));
    }
    let network = Network::load(&path, rayon::current_num_threads())
        .map(Arc::new)
        .map_err(|e| format!("--node-placer: {e}"))?;
    *loaded = Some((path, Arc::clone(&network)));
    Ok(network)
}

impl Placer {
    /// The network's path for `poly` if it may replace `fit`, else `fit`. `mirrored` says
    /// the boundary is its own mirror image (the fit is then symmetric, a proposal would
    /// not be).
    pub(crate) fn improve(
        &self,
        poly: &Polyline,
        fit: FittedPath,
        cfg: &FitConfig,
        mirrored: bool,
        map: &PlanarMap,
    ) -> FittedPath {
        let (w, h) = (map.width, map.height);
        let wanted = !mirrored
            && poly.points.len() >= self.opts.min_points
            && has_curves(&fit)
            && !touches_frame(poly, w, h);
        if !wanted {
            bump(&self.tally.skipped);
            return fit;
        }
        match self.ask(poly, &fit, cfg, w.max(h) as f64) {
            Ok(Some(path)) => path,
            Ok(None) => fit,
            Err(e) => {
                bump(&self.tally.failed);
                if let Ok(mut first) = self.tally.error.lock() {
                    first.get_or_insert(e);
                }
                fit
            }
        }
    }

    #[cfg(not(feature = "restore-model"))]
    fn ask(
        &self,
        _: &Polyline,
        _: &FittedPath,
        _: &FitConfig,
        _: f64,
    ) -> Result<Option<FittedPath>, String> {
        match *self.network {}
    }

    /// Run the network on `poly` and check its proposal: the path when it is accepted.
    #[cfg(feature = "restore-model")]
    fn ask(
        &self,
        poly: &Polyline,
        fit: &FittedPath,
        cfg: &FitConfig,
        extent: f64,
    ) -> Result<Option<FittedPath>, String> {
        use inkvec_fit::node_placer::{propose, Contour};
        let Some(contour) = Contour::new(poly, extent) else {
            bump(&self.tally.skipped);
            return Ok(None);
        };
        let window = contour.window();
        let s = self.network.predict(&window.features())?;
        let labels = window
            .read(&s.node, &s.segment, &s.tangent)
            .ok_or("the network's output has the wrong size")?;
        bump(&self.tally.proposed);
        match propose(poly, &contour, &labels, fit, cfg, &self.opts) {
            Ok(path) => {
                bump(&self.tally.accepted);
                Ok(Some(path))
            }
            Err(why) => {
                if let Some(k) = Reject::ALL.iter().position(|r| *r == why) {
                    bump(&self.tally.refused[k]);
                }
                Ok(None)
            }
        }
    }

    /// The stage line, and a warning when the network failed on any boundary.
    pub(crate) fn report(&self, quiet: bool) {
        let failed = self.tally.failed.load(Ordering::Relaxed);
        if failed > 0 {
            let error = self.tally.error.lock().ok().and_then(|e| e.clone());
            diag::warn(|| {
                format!(
                    "warning: --node-placer failed on {failed} boundaries, which keep their \
                     fit: {}",
                    error.unwrap_or_default()
                )
            });
        }
        diag::stage(quiet, || self.tally.line());
    }
}

impl Tally {
    /// `node-placer   accepted 3/40 boundaries (7.5%), 12 not offered; refused: ...`.
    fn line(&self) -> String {
        let n = |a: &AtomicUsize| a.load(Ordering::Relaxed);
        let (accepted, proposed) = (n(&self.accepted), n(&self.proposed));
        let share = 100.0 * accepted as f64 / proposed.max(1) as f64;
        let refused: Vec<String> = Reject::ALL
            .iter()
            .zip(&self.refused)
            .filter(|(_, count)| n(count) > 0)
            .map(|(why, count)| format!("{} {}", why.name(), n(count)))
            .collect();
        let mut line = format!(
            "  node-placer   accepted {accepted}/{proposed} boundaries ({share:.1}%), {} not \
             offered",
            n(&self.skipped)
        );
        if !refused.is_empty() {
            line.push_str(&format!("; refused: {}", refused.join(", ")));
        }
        line
    }
}

/// Whether any point of `poly` lies on the edge of a `w` x `h` image. The frame cuts such a
/// boundary where the picture ends, not where an artist put a node.
fn touches_frame(poly: &Polyline, w: usize, h: usize) -> bool {
    let on = |v: f64, side: usize| (v + 0.5).abs() < 0.05 || (v - (side as f64 - 0.5)).abs() < 0.05;
    poly.points.iter().any(|p| on(p.x, w) || on(p.y, h))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::args::TraceMode;
    use inkvec_core::Point;

    #[test]
    fn without_the_flag_nothing_is_loaded() {
        assert!(check(&Args::default()).is_ok());
        assert!(matches!(load(&Args::default()), Ok(None)));
    }

    #[test]
    fn a_placer_that_cannot_run_is_an_error() {
        let args = Args {
            node_placer: true,
            node_placer_weights: Some("no-such-dir/node_placer_v2.onnx".into()),
            ..Args::default()
        };
        let e = check(&args).expect_err("no weights, or no runtime");
        assert!(e.contains("--node-placer"), "{e}");
        let want = if cfg!(feature = "restore-model") {
            "no-such-dir"
        } else {
            "restore-model"
        };
        assert!(e.contains(want), "{e}");
    }

    #[test]
    fn modes_without_a_dynamic_program_ignore_it() {
        for mode in [TraceMode::Fast, TraceMode::Balanced] {
            let args = Args {
                node_placer: true,
                mode,
                ..Args::default()
            };
            assert!(check(&args).is_ok());
            assert!(matches!(load(&args), Ok(None)));
            assert!(crate::fast_ignored(&args).contains(&"--node-placer"));
        }
    }

    #[test]
    fn the_stage_line_counts_acceptances_and_refusals() {
        let t = Tally::default();
        for _ in 0..4 {
            bump(&t.proposed);
        }
        bump(&t.accepted);
        bump(&t.skipped);
        for _ in 0..3 {
            bump(&t.refused[6]);
        }
        assert_eq!(
            t.line(),
            "  node-placer   accepted 1/4 boundaries (25.0%), 1 not offered; refused: chi2 3"
        );
    }

    #[test]
    fn a_boundary_on_the_image_edge_is_recognised() {
        let line = |y: f64| {
            let points = (0..9).map(|i| Point::new(f64::from(i) + 3.0, y)).collect();
            Polyline::with_uniform_sigma(points, 0.1, false)
        };
        assert!(touches_frame(&line(-0.5), 64, 32));
        assert!(touches_frame(&line(31.5), 64, 32));
        assert!(!touches_frame(&line(63.5), 64, 128));
    }
}
