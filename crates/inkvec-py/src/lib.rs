//! The native half of the `inkvec` Python package (`inkvec._inkvec`).
//!
//! Deliberately knows nothing about individual options. Python passes its keyword arguments
//! as one JSON object, and `inkvec::Options::from_json` parses and validates them against the
//! same schema the stub file (`python/inkvec/__init__.pyi`) is generated from. Adding an
//! option to Inkvec therefore changes nothing here.
//!
//! Everything is behind the `python` feature, which maturin enables; a plain
//! `cargo build --workspace` compiles this crate empty and needs no Python.
//!
//! The public Python API (`python/inkvec/__init__.py`) wraps these underscore-prefixed
//! functions: it turns keyword arguments into the JSON object, and re-exports the `Traced`
//! result class and the exception classes. The trace itself runs with the GIL released
//! (`py.detach`), so other Python threads keep running during a long trace. Errors map one to
//! one onto the facade's kinds: `InvalidImageError`, `InvalidOptionsError`, `InternalError`,
//! all subclasses of `InkvecError`.

#[cfg(feature = "python")]
mod module {
    use pyo3::create_exception;
    use pyo3::exceptions::PyException;
    use pyo3::prelude::*;

    create_exception!(
        _inkvec,
        InkvecError,
        PyException,
        "Base class of every error Inkvec raises."
    );
    create_exception!(
        _inkvec,
        InvalidImageError,
        InkvecError,
        "The input is not a decodable image, or raw pixels do not match the size given."
    );
    create_exception!(
        _inkvec,
        InvalidOptionsError,
        InkvecError,
        "An option is unknown, of the wrong type, or out of range."
    );
    create_exception!(
        _inkvec,
        InternalError,
        InkvecError,
        "The tracer failed. Not the caller's fault; worth a bug report."
    );

    /// A finished trace: the SVG document and the input's size in pixels.
    #[pyclass(frozen, module = "inkvec")]
    pub(crate) struct Traced {
        /// The SVG document.
        #[pyo3(get)]
        svg: String,
        /// Width of the input image, in pixels.
        #[pyo3(get)]
        width: u32,
        /// Height of the input image, in pixels.
        #[pyo3(get)]
        height: u32,
    }

    #[pymethods]
    impl Traced {
        fn __str__(&self) -> &str {
            &self.svg
        }

        fn __repr__(&self) -> String {
            format!(
                "<inkvec.Traced {}x{}, {} bytes of SVG>",
                self.width,
                self.height,
                self.svg.len()
            )
        }

        /// Rich display in Jupyter and IPython.
        fn _repr_svg_(&self) -> &str {
            &self.svg
        }
    }

    impl From<inkvec::Traced> for Traced {
        fn from(t: inkvec::Traced) -> Self {
            Self {
                svg: t.svg,
                width: t.width,
                height: t.height,
            }
        }
    }

    /// The Python exception for an Inkvec error.
    fn to_py(e: inkvec::Error) -> PyErr {
        let msg = e.message().to_string();
        match e {
            inkvec::Error::InvalidImage(_) => InvalidImageError::new_err(msg),
            inkvec::Error::InvalidOptions(_) => InvalidOptionsError::new_err(msg),
            _ => InternalError::new_err(msg),
        }
    }

    /// Trace encoded image bytes; `options_json` is a JSON object of options.
    #[pyfunction]
    fn _trace(py: Python<'_>, data: &[u8], options_json: &str) -> PyResult<Traced> {
        let opts = inkvec::Options::from_json(options_json).map_err(to_py)?;
        // The trace takes seconds on a large logo; other Python threads keep running.
        py.detach(|| inkvec::trace(data, &opts))
            .map(Traced::from)
            .map_err(to_py)
    }

    /// Trace raw straight-RGBA8 pixels; `options_json` is a JSON object of options.
    #[pyfunction]
    fn _trace_rgba(
        py: Python<'_>,
        data: &[u8],
        width: u32,
        height: u32,
        options_json: &str,
    ) -> PyResult<Traced> {
        let opts = inkvec::Options::from_json(options_json).map_err(to_py)?;
        py.detach(|| inkvec::trace_rgba(data, width, height, &opts))
            .map(Traced::from)
            .map_err(to_py)
    }

    /// The JSON Schema of the options, as text.
    #[pyfunction]
    fn _options_schema_json() -> &'static str {
        inkvec::options_schema_json()
    }

    /// Every option at its default, as a JSON object.
    #[pyfunction]
    fn _default_options_json() -> String {
        inkvec::Options::default().to_json()
    }

    /// The target the native library was compiled for.
    #[pyfunction]
    fn _build_target() -> &'static str {
        inkvec::build_target()
    }

    fn parse_engine_and_device(
        engine: Option<&str>,
        device: Option<&str>,
    ) -> PyResult<(inkvec_sr::detect::SvgEngine, inkvec_sr::detect::VelloDevice)> {
        let eng = match engine {
            Some(s) => s
                .parse::<inkvec_sr::detect::SvgEngine>()
                .map_err(InvalidOptionsError::new_err)?,
            None => inkvec_sr::detect::default_engine(),
        };
        let dev = match device {
            Some(s) => s
                .parse::<inkvec_sr::detect::VelloDevice>()
                .map_err(InvalidOptionsError::new_err)?,
            None => inkvec_sr::detect::default_vello_device(),
        };
        Ok((eng, dev))
    }

    /// Rasterise an SVG document to raw straight-RGBA8 bytes (`width * height * 4` bytes).
    #[pyfunction]
    #[pyo3(signature = (svg, width, height, engine=None, device=None, crisp=false, bg=None))]
    fn _render_svg_rgba<'py>(
        py: Python<'py>,
        svg: &str,
        width: u32,
        height: u32,
        engine: Option<&str>,
        device: Option<&str>,
        crisp: bool,
        bg: Option<(u8, u8, u8, u8)>,
    ) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
        let (eng, dev) = parse_engine_and_device(engine, device)?;
        let bg_arr = bg.map(|(r, g, b, a)| [r, g, b, a]);
        let bytes = py
            .detach(|| {
                inkvec_sr::detect::render_svg_rgba8(
                    svg,
                    width as usize,
                    height as usize,
                    eng,
                    dev,
                    crisp,
                    bg_arr,
                )
            })
            .map_err(|e| InvalidImageError::new_err(e.to_string()))?;
        Ok(pyo3::types::PyBytes::new(py, &bytes))
    }

    /// Rasterise an SVG document at `ss`x supersampling and box-downsample on GPU (with CPU
    /// fallback) to raw straight-RGBA8 bytes (`width * height * 4` bytes).
    #[pyfunction]
    #[pyo3(signature = (svg, width, height, ss=8, engine=None, device=None, crisp=false, bg=None))]
    #[allow(clippy::too_many_arguments)]
    fn _render_svg_aa<'py>(
        py: Python<'py>,
        svg: &str,
        width: u32,
        height: u32,
        ss: u32,
        engine: Option<&str>,
        device: Option<&str>,
        crisp: bool,
        bg: Option<(u8, u8, u8, u8)>,
    ) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
        let (eng, dev) = parse_engine_and_device(engine, device)?;
        let bg_arr = bg.map(|(r, g, b, a)| [r, g, b, a]);
        let bytes = py
            .detach(|| {
                inkvec_sr::detect::render_svg_aa_rgba8(
                    svg,
                    width as usize,
                    height as usize,
                    ss as usize,
                    eng,
                    dev,
                    crisp,
                    bg_arr,
                )
            })
            .map_err(|e| InvalidImageError::new_err(e.to_string()))?;
        Ok(pyo3::types::PyBytes::new(py, &bytes))
    }

    /// Rasterise an SVG document to encoded PNG bytes.
    #[pyfunction]
    #[pyo3(signature = (svg, width, height, engine=None, device=None, crisp=false, bg=None))]
    fn _render_svg_png<'py>(
        py: Python<'py>,
        svg: &str,
        width: u32,
        height: u32,
        engine: Option<&str>,
        device: Option<&str>,
        crisp: bool,
        bg: Option<(u8, u8, u8, u8)>,
    ) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
        let (eng, dev) = parse_engine_and_device(engine, device)?;
        let bg_arr = bg.map(|(r, g, b, a)| [r, g, b, a]);
        let png = py
            .detach(|| -> Result<Vec<u8>, String> {
                let rgba = inkvec_sr::detect::render_svg_rgba8(
                    svg,
                    width as usize,
                    height as usize,
                    eng,
                    dev,
                    crisp,
                    bg_arr,
                )
                .map_err(|e| e.to_string())?;
                let mut out = Vec::new();
                let encoder = image::codecs::png::PngEncoder::new(&mut out);
                image::ImageEncoder::write_image(
                    encoder,
                    &rgba,
                    width,
                    height,
                    image::ExtendedColorType::Rgba8,
                )
                .map_err(|e| e.to_string())?;
                Ok(out)
            })
            .map_err(InvalidImageError::new_err)?;
        Ok(pyo3::types::PyBytes::new(py, &png))
    }

    /// Return the active SVG rendering backend name (`"vello-gpu"`, `"vello-cpu"`, or `"legacy-resvg"`).
    #[pyfunction]
    fn _svg_engine_info() -> &'static str {
        inkvec_sr::detect::active_backend_name()
    }

    /// Configure the default SVG rendering engine (`"vello"` or `"legacy"`) and device (`"gpu"` or `"cpu"`).
    #[pyfunction]
    #[pyo3(signature = (engine=None, device=None))]
    fn _set_svg_engine(engine: Option<&str>, device: Option<&str>) -> PyResult<()> {
        let eng = match engine {
            Some(s) => Some(
                s.parse::<inkvec_sr::detect::SvgEngine>()
                    .map_err(InvalidOptionsError::new_err)?,
            ),
            None => None,
        };
        let dev = match device {
            Some(s) => Some(
                s.parse::<inkvec_sr::detect::VelloDevice>()
                    .map_err(InvalidOptionsError::new_err)?,
            ),
            None => None,
        };
        inkvec_sr::detect::set_default_engine(eng);
        inkvec_sr::detect::set_default_vello_device(dev);
        Ok(())
    }

    /// The native module.
    #[pymodule]
    fn _inkvec(m: &Bound<'_, PyModule>) -> PyResult<()> {
        let py = m.py();
        m.add("__version__", inkvec::version())?;
        m.add_class::<Traced>()?;
        m.add_function(wrap_pyfunction!(_trace, m)?)?;
        m.add_function(wrap_pyfunction!(_trace_rgba, m)?)?;
        m.add_function(wrap_pyfunction!(_options_schema_json, m)?)?;
        m.add_function(wrap_pyfunction!(_default_options_json, m)?)?;
        m.add_function(wrap_pyfunction!(_build_target, m)?)?;
        m.add_function(wrap_pyfunction!(_render_svg_rgba, m)?)?;
        m.add_function(wrap_pyfunction!(_render_svg_aa, m)?)?;
        m.add_function(wrap_pyfunction!(_render_svg_png, m)?)?;
        m.add_function(wrap_pyfunction!(_svg_engine_info, m)?)?;
        m.add_function(wrap_pyfunction!(_set_svg_engine, m)?)?;
        m.add("InkvecError", py.get_type::<InkvecError>())?;
        m.add("InvalidImageError", py.get_type::<InvalidImageError>())?;
        m.add("InvalidOptionsError", py.get_type::<InvalidOptionsError>())?;
        m.add("InternalError", py.get_type::<InternalError>())?;
        Ok(())
    }
}
