//! `--report-input`: what the trained input detector thinks of the file, printed and nothing
//! more.
//!
//! The detector (`inkvec_restore::intake_gate`, `SpecPhaseIntakeNet v2`) scores the decoded
//! input as clean or as carrying JPEG-style compression, AI-decoder (VAE) texture, blur,
//! ringing or dithering. Here it only reports: one JSON line on stderr, after decoding and
//! before tracing. Nothing in it reaches the tracer, so the SVG is byte for byte the one the
//! same command writes without the flag. An earlier integration that let the scores switch
//! `--lossy` and `--restore` made the regression gate's `quality-web` row worse, which is why
//! this one is read-only.
//!
//! A detector that cannot run (a build without the `input-report` feature, missing weights,
//! an ONNX Runtime error) prints a JSON line with an `error` field instead, and the trace goes
//! ahead with the same exit code: a report is never a reason to fail the conversion.
//!
//! The ten model outputs are independent sigmoids, not a distribution over classes, so they
//! are printed as they come and do not sum to one. `clean`, `jpeg`, `ai` and `blur` are the
//! model's `clean_prob`, `codec_strength` (JPEG, WebP, AVIF), `vae_strength` and
//! `blur_strength`. They are printed for inspection, not as a diagnosis: only the verdict,
//! clean or degraded, has been measured to be right (see `verdict`).

use std::path::Path;

use inkvec_restore::intake_gate::IntakeScores;

use crate::args::Args;

/// The weights' file name, beside the binary or in the source checkout.
#[cfg(any(feature = "input-report", test))]
const WEIGHTS_FILE: &str = "intake_gate_v2.onnx";

/// Where the detector's weights are read from: `--report-input-weights`, then
/// `INKVEC_INTAKE_GATE_ONNX`, then `intake_gate_v2.onnx` beside the executable or in a
/// `models/` folder beside it, then `crates/inkvec-restore/models/` in the source checkout.
/// The restorer's order (`inkvec_restore::default_onnx`) without its Hugging Face download:
/// a report should not fetch 14 MB on its own initiative.
#[cfg(any(feature = "input-report", test))]
pub(crate) fn weights_path(explicit: Option<&Path>) -> Option<std::path::PathBuf> {
    if let Some(p) = explicit {
        return Some(p.to_path_buf());
    }
    if let Some(p) = inkvec_core::env::path("INKVEC_INTAKE_GATE_ONNX") {
        return Some(p);
    }
    if let Some(dir) = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(Path::to_path_buf))
    {
        for candidate in [
            dir.join(WEIGHTS_FILE),
            dir.join("models").join(WEIGHTS_FILE),
        ] {
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    let dev = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../inkvec-restore/models")
        .join(WEIGHTS_FILE);
    dev.is_file().then_some(dev)
}

/// A JSON string literal: quotes, backslashes and control characters escaped.
fn json_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// The verdict word: `clean` or `degraded`, from `clean_prob` at the model card's threshold.
///
/// Deliberately not the strongest artefact's name. Clean against not-clean is what has been
/// measured (0 of 738 clean gate inputs called degraded, 246 of 246 web JPEGs caught), but
/// the artefact scores do not name the damage reliably: on the gate's web tier, all JPEG q80,
/// `ai` (the VAE score) is the largest on 159 of 246 and `jpeg` on only 35.
fn verdict(s: &IntakeScores) -> &'static str {
    if s.is_clean() {
        "clean"
    } else {
        "degraded"
    }
}

/// The report line for a scored input. Probabilities to four decimals, times to one.
pub(crate) fn format_report(input: &Path, s: &IntakeScores, load_ms: f64, infer_ms: f64) -> String {
    format!(
        "{{\"input_report\":{{\"file\":{},\"verdict\":\"{}\",\
         \"clean\":{:.4},\"jpeg\":{:.4},\"ai\":{:.4},\"blur\":{:.4},\
         \"ringing\":{:.4},\"dither\":{:.4},\"severity\":{:.4},\
         \"lossy_need\":{:.4},\"restore_need\":{:.4},\"sr_need\":{:.4},\
         \"load_ms\":{:.1},\"infer_ms\":{:.1}}}}}",
        json_string(&input.display().to_string()),
        verdict(s),
        s.clean_prob,
        s.codec_strength,
        s.vae_strength,
        s.blur_strength,
        s.ringing_strength,
        s.dither_strength,
        s.severity,
        s.lossy_need,
        s.restore_need,
        s.sr_need,
        load_ms,
        infer_ms,
    )
}

/// The report line when the detector could not run.
pub(crate) fn format_error(input: &Path, message: &str) -> String {
    format!(
        "{{\"input_report\":{{\"file\":{},\"error\":{}}}}}",
        json_string(&input.display().to_string()),
        json_string(message)
    )
}

/// Score `img` and print the report line on stderr. Never fails and never touches `img`.
pub(crate) fn report(img: &inkvec_trace::Rgba, args: &Args) {
    let line = match score(img, args) {
        Ok((s, load_ms, infer_ms)) => format_report(&args.input, &s, load_ms, infer_ms),
        Err(e) => format_error(&args.input, &e.to_string()),
    };
    eprintln!("{line}");
}

/// Load the detector and score `img`: the scores, load time and inference time in ms.
#[cfg(feature = "input-report")]
fn score(
    img: &inkvec_trace::Rgba,
    args: &Args,
) -> Result<(IntakeScores, f64, f64), Box<dyn std::error::Error>> {
    let path = weights_path(args.report_input_weights.as_deref()).ok_or(
        "no intake_gate_v2.onnx found; pass --report-input-weights or set \
         INKVEC_INTAKE_GATE_ONNX",
    )?;
    let t = inkvec_core::clock::Instant::now();
    let gate = inkvec_restore::intake_gate::OnnxIntakeGate::load(&path)?;
    let load_ms = t.elapsed().as_secs_f64() * 1e3;
    let t = inkvec_core::clock::Instant::now();
    let s = gate.score_rgba(img)?;
    Ok((s, load_ms, t.elapsed().as_secs_f64() * 1e3))
}

/// Without the feature there is no runtime to score with; say so in the report line.
#[cfg(not(feature = "input-report"))]
fn score(
    _img: &inkvec_trace::Rgba,
    _args: &Args,
) -> Result<(IntakeScores, f64, f64), Box<dyn std::error::Error>> {
    Err(
        "this binary was built without the `input-report` feature; rebuild with \
         `--features input-report`"
            .into(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scores(raw: [f32; 10]) -> IntakeScores {
        IntakeScores::from_slice(&raw).expect("ten values")
    }

    #[test]
    fn a_report_is_one_json_line_with_the_four_classes_and_the_raw_scores() {
        let s = scores([0.65, 0.82, 0.74, 0.01, 0.12, 0.93, 0.08, 0.04, 0.02, 0.02]);
        let line = format_report(Path::new("logo.png"), &s, 210.04, 95.26);
        assert_eq!(
            line,
            "{\"input_report\":{\"file\":\"logo.png\",\"verdict\":\"degraded\",\
             \"clean\":0.0200,\"jpeg\":0.9300,\"ai\":0.0800,\"blur\":0.0400,\
             \"ringing\":0.1200,\"dither\":0.0200,\"severity\":0.6500,\
             \"lossy_need\":0.8200,\"restore_need\":0.7400,\"sr_need\":0.0100,\
             \"load_ms\":210.0,\"infer_ms\":95.3}}"
        );
        assert!(!line.contains('\n'));
    }

    #[test]
    fn the_verdict_is_clean_from_the_threshold_up_and_degraded_below_it() {
        // Clean even when every artefact and need score is high: only clean_prob decides.
        let clean = scores([0.01, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.5]);
        assert_eq!(verdict(&clean), "clean");
        let ai = scores([0.6, 0.8, 0.7, 0.0, 0.1, 0.1, 0.88, 0.04, 0.02, 0.02]);
        assert_eq!(verdict(&ai), "degraded");
        let blur = scores([0.6, 0.1, 0.1, 0.0, 0.1, 0.1, 0.1, 0.7, 0.02, 0.4999]);
        assert_eq!(verdict(&blur), "degraded");
    }

    #[test]
    fn paths_and_errors_are_escaped() {
        let line = format_error(Path::new("C:\\in \"x\".png"), "bad\nthing");
        assert_eq!(
            line,
            "{\"input_report\":{\"file\":\"C:\\\\in \\\"x\\\".png\",\"error\":\"bad\\nthing\"}}"
        );
        assert_eq!(json_string("\u{1}"), "\"\\u0001\"");
    }

    #[test]
    fn explicit_weights_win() {
        assert_eq!(
            weights_path(Some(Path::new("w.onnx"))),
            Some(std::path::PathBuf::from("w.onnx"))
        );
    }
}
