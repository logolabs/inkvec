//! The node placer network through ONNX Runtime, on the CPU.
//!
//! Not a restorer; it lives in this crate because this is where ONNX Runtime is linked. The
//! caller builds the input and reads the output (`inkvec_fit::node_placer`).

use std::error::Error;
use std::path::Path;
use std::sync::Mutex;

use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::TensorRef;

/// File name of the network's export.
pub const FILE: &str = "node_placer_v2.onnx";
/// Numbers per contour point in the input.
const GEOM_DIM: usize = 36;
/// Size of the style input. Zeros are the network's plain style.
const STYLE_DIM: usize = 32;

/// The network's output for one contour of `n` points.
#[derive(Debug, Clone)]
pub struct Scores {
    /// `n` x 4: no node, corner, smooth, symmetric.
    pub node: Vec<f32>,
    /// `n` x 3: line, cubic, arc.
    pub segment: Vec<f32>,
    /// `n` x 4: cosine and sine of the arriving, then of the leaving direction.
    pub tangent: Vec<f32>,
}

/// The network in an ONNX Runtime session.
pub struct OnnxNodePlacer {
    // `Session::run` takes `&mut self`; boundaries are fitted on several threads.
    session: Mutex<Session>,
}

impl std::fmt::Debug for OnnxNodePlacer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OnnxNodePlacer").finish_non_exhaustive()
    }
}

impl OnnxNodePlacer {
    /// Load the export at `onnx` into a CPU session that uses up to `threads` threads.
    pub fn load(onnx: &Path, threads: usize) -> Result<Self, Box<dyn Error>> {
        if !onnx.is_file() {
            return Err(format!("node placer weights not found: {}", onnx.display()).into());
        }
        let mut builder = Session::builder()
            .map_err(|e| e.to_string())?
            .with_optimization_level(GraphOptimizationLevel::All)
            .map_err(|e| e.to_string())?
            .with_intra_threads(threads.max(1))
            .map_err(|e| e.to_string())?;
        let session = builder
            .commit_from_file(onnx)
            .map_err(|e| format!("loading {}: {e}", onnx.display()))?;
        for name in ["geom", "valid", "z_style"] {
            if !session.inputs().iter().any(|i| i.name() == name) {
                return Err(format!(
                    "{} is not a node placer: it has no input {name:?}",
                    onnx.display()
                )
                .into());
            }
        }
        Ok(Self {
            session: Mutex::new(session),
        })
    }

    /// The scores of one contour, from its input features ([`GEOM_DIM`] per point). One
    /// contour runs at a time; concurrent callers take turns.
    pub fn predict(&self, features: &[f32]) -> Result<Scores, String> {
        let n = features.len() / GEOM_DIM;
        if n == 0 || features.len() != n * GEOM_DIM {
            return Err(format!(
                "{} features is not {GEOM_DIM} a point",
                features.len()
            ));
        }
        let (valid, style) = (vec![1.0f32; n], [0.0f32; STYLE_DIM]);
        let text = |e: ort::Error| e.to_string();
        let geom = TensorRef::from_array_view(([1, n, GEOM_DIM], features)).map_err(text)?;
        let valid = TensorRef::from_array_view(([1, n], valid.as_slice())).map_err(text)?;
        let style = TensorRef::from_array_view(([1, STYLE_DIM], style.as_slice())).map_err(text)?;
        let mut session = self
            .session
            .lock()
            .map_err(|_| "a node placer run panicked".to_string())?;
        let out = session
            .run(ort::inputs!["geom" => geom, "valid" => valid, "z_style" => style])
            .map_err(text)?;
        let read = |name: &str| -> Result<Vec<f32>, String> {
            let value = out.get(name).ok_or_else(|| format!("no output {name:?}"))?;
            Ok(value.try_extract_tensor::<f32>().map_err(text)?.1.to_vec())
        };
        Ok(Scores {
            node: read("lab_logits")?,
            segment: read("segk_logits")?,
            tangent: read("tangent_out")?,
        })
    }
}
