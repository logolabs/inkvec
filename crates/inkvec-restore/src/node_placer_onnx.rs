//! ONNX Runtime execution backend for `node_placer_v2.onnx` (~16 MB, 8–26 ms CPU/contour).

use std::error::Error;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::TensorRef;

const GEOM_DIM: usize = 36;
const STYLE_DIM: usize = 32;

/// Raw output buffers returned by `node_placer_v2.onnx` for one contour of length `seq_len`.
#[derive(Debug, Clone)]
pub struct NodePlacerRaw {
    /// Sequence length `L`.
    pub seq_len: usize,
    /// `[L, 4]` node class logits (`none / corner / smooth / symmetric`).
    pub lab_logits: Vec<f32>,
    /// `[L, 3]` segment kind logits (`line / cubic / arc`).
    pub segk_logits: Vec<f32>,
    /// `[L, 4]` relative tangent vectors `(cos_tin, sin_tin, cos_tout, sin_tout)`.
    pub tangent_out: Vec<f32>,
    /// `[L, 2]` handle length ratios `(h_in, h_out)`.
    pub handles_out: Vec<f32>,
}

/// Locate the default `node_placer_v2.onnx` export if no explicit path was given:
/// `INKVEC_NODE_PLACER_ONNX`, then beside the executable, then `crates/inkvec-restore/models/`.
pub fn default_onnx_path() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("INKVEC_NODE_PLACER_ONNX") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let beside = dir.join("node_placer_v2.onnx");
            if beside.is_file() {
                return Some(beside);
            }
        }
    }
    let dev = Path::new(env!("CARGO_MANIFEST_DIR")).join("models/node_placer_v2.onnx");
    dev.is_file().then_some(dev)
}

/// `node_placer_v2` executed via ONNX Runtime on the CPU.
pub struct OnnxNodePlacer {
    session: Mutex<Session>,
}

impl std::fmt::Debug for OnnxNodePlacer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OnnxNodePlacer").finish_non_exhaustive()
    }
}

impl OnnxNodePlacer {
    /// Load `node_placer_v2.onnx` into an optimised CPU ONNX Runtime session.
    pub fn load(onnx: &Path) -> Result<Self, Box<dyn Error>> {
        if !onnx.is_file() {
            return Err(format!("node placer ONNX file not found: {}", onnx.display()).into());
        }
        let mut builder = Session::builder()
            .map_err(|e| e.to_string())?
            .with_optimization_level(GraphOptimizationLevel::All)
            .map_err(|e| e.to_string())?;
        let session = builder
            .commit_from_file(onnx)
            .map_err(|e| format!("loading {}: {e}", onnx.display()))?;
        Ok(Self {
            session: Mutex::new(session),
        })
    }

    /// Run one contour (`geom: [1, L, 36]`, `valid: [1, L]`, `z_style: [1, 32]`).
    pub fn predict(
        &self,
        geom: &[f32],
        valid: &[f32],
        z_style: Option<&[f32; STYLE_DIM]>,
    ) -> Result<NodePlacerRaw, Box<dyn Error>> {
        let seq_len = valid.len();
        if geom.len() != seq_len * GEOM_DIM {
            return Err(format!(
                "node placer geom length {} does not match seq_len {seq_len} * {GEOM_DIM}",
                geom.len()
            )
            .into());
        }
        let zero_style = [0f32; STYLE_DIM];
        let style = z_style.unwrap_or(&zero_style);

        let t_geom = TensorRef::from_array_view(([1usize, seq_len, GEOM_DIM], geom))
            .map_err(|e| e.to_string())?;
        let t_valid = TensorRef::from_array_view(([1usize, seq_len], valid))
            .map_err(|e| e.to_string())?;
        let t_style = TensorRef::from_array_view(([1usize, STYLE_DIM], style.as_slice()))
            .map_err(|e| e.to_string())?;

        let mut session = self
            .session
            .lock()
            .map_err(|_| "node placer session lock poisoned")?;
        let outputs = session
            .run(ort::inputs!["geom" => t_geom, "valid" => t_valid, "z_style" => t_style])
            .map_err(|e| format!("node placer inference: {e}"))?;

        let (_, lab) = outputs["lab_logits"]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("reading lab_logits: {e}"))?;
        let (_, segk) = outputs["segk_logits"]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("reading segk_logits: {e}"))?;
        let (_, tan) = outputs["tangent_out"]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("reading tangent_out: {e}"))?;
        let (_, hnd) = outputs["handles_out"]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("reading handles_out: {e}"))?;

        Ok(NodePlacerRaw {
            seq_len,
            lab_logits: lab.to_vec(),
            segk_logits: segk.to_vec(),
            tangent_out: tan.to_vec(),
            handles_out: hnd.to_vec(),
        })
    }
}
