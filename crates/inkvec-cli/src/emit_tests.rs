use super::*;

#[test]
fn test_emit_bilevel() {
    let p1 = vec![
        Point::new(0.0, 0.0),
        Point::new(10.0, 0.0),
        Point::new(10.0, 10.0),
        Point::new(0.0, 10.0),
    ];
    let p_short = vec![Point::new(0.0, 0.0), Point::new(1.0, 1.0)];
    let svg = emit_bilevel(&[p1.clone(), p_short], 20, 20, 0.1, true);
    assert!(svg.contains("<svg"));
    assert!(svg.contains("<rect"));
    assert!(svg.contains("<path"));

    let svg_no_paper = emit_bilevel(&[p1], 20, 20, 0.1, false);
    assert!(!svg_no_paper.contains("<rect"));
}

#[test]
fn test_face_fill_and_opacity() {
    let pal = inkvec_trace::Palette {
        colors: vec![],
        rgb: vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        weight: vec![0.5, 0.5],
        alpha: vec![1.0, 1.0],
    };
    let doc = ColorDoc {
        order: &[],
        fitted: &[],
        prims: &[],
        fill_fits: &[],
        pal: &pal,
        face_color: &[0, 1],
        clear: &[],
        opacity: &[],
        alpha_ramps: &[Some(AlphaRamp {
            p0: Point::new(0.0, 0.0),
            p1: Point::new(10.0, 10.0),
            a0: 0.2,
            a1: 0.8,
            color: [0.5, 0.5, 0.5],
        })],
        fades: &[
            None,
            Some((
                gradient::FillModel::Flat([0.5, 0.5, 0.5]),
                gradient::FillModel::Flat([0.2, 0.4, 0.6]),
            )),
        ],
        layers: None,
        matte: [1.0, 1.0, 1.0],
        ribbons: &Default::default(),
        w: 10,
        h: 10,
        evidence: None,
    };
    let mut text = String::new();
    let mut defs = Defs {
        text: &mut text,
        known: HashMap::new(),
    };
    assert_eq!(
        face_fill(&doc, 0, 1.0, Some([1.0, 1.0, 1.0]), &mut defs),
        "#ffffff"
    );
    let ramp_fill = face_fill(&doc, 0, 1.0, None, &mut defs);
    assert_eq!(ramp_fill, "url(#a0)");
    assert!(defs.text.contains("<linearGradient id=\"a0\""));

    let fade_fill = face_fill(&doc, 1, 1.0, None, &mut defs);
    assert!(fade_fill.starts_with('#') || fade_fill.starts_with("url("));

    assert_eq!(opacity_attr(&doc, 0, 0.5), " fill-opacity=\"0.500\"");
    assert_eq!(opacity_attr(&doc, 0, 1.0), "");
}

#[test]
fn test_write_ribbons_and_color_doc() {
    let mut ribbons = crate::ribbons::Ribbons::default();
    ribbons
        .elements
        .insert(0, "<path id=\"ribbon-0\" d=\"M0,0L1,1\"/>".to_string());
    let pal = inkvec_trace::Palette {
        colors: vec![],
        rgb: vec![],
        weight: vec![],
        alpha: vec![],
    };
    let doc = ColorDoc {
        order: &[],
        fitted: &[],
        prims: &[],
        fill_fits: &[],
        pal: &pal,
        face_color: &[],
        clear: &[],
        opacity: &[],
        alpha_ramps: &[],
        fades: &[],
        layers: None,
        matte: [1.0, 1.0, 1.0],
        ribbons: &ribbons,
        w: 10,
        h: 10,
        evidence: None,
    };
    let doc2 = ColorDoc {
        ribbons: &ribbons,
        ..doc
    };
    assert_eq!(doc2.w, 10);
    let mut body = String::new();
    let mut painted = Vec::new();
    write_ribbons(&doc, &mut body, &mut painted);
    assert!(body.contains("ribbon-0"));
    assert_eq!(painted, vec![(0, 0)]);
}

#[test]
fn test_emit_color_single_face() {
    use inkvec_fit::curves::Segment;
    let ring = vec![(0, false)];
    let rings = vec![ring];
    let order = vec![rings];
    let fitted = vec![FittedPath {
        start: Point::new(0.0, 0.0),
        segments: vec![
            Segment::Line(Point::new(10.0, 0.0)),
            Segment::Line(Point::new(10.0, 10.0)),
            Segment::Line(Point::new(0.0, 10.0)),
            Segment::Line(Point::new(0.0, 0.0)),
        ],
        closed: true,
    }];
    let prims = vec![None];
    let pal = inkvec_trace::Palette {
        colors: vec![],
        rgb: vec![[1.0, 0.0, 0.0]],
        weight: vec![1.0],
        alpha: vec![1.0],
    };
    let doc = ColorDoc {
        order: &order,
        fitted: &fitted,
        prims: &prims,
        fill_fits: &[],
        pal: &pal,
        face_color: &[0],
        clear: &[false],
        opacity: &[1.0],
        alpha_ramps: &[None],
        fades: &[None],
        layers: None,
        matte: [1.0, 1.0, 1.0],
        ribbons: &Default::default(),
        w: 20,
        h: 20,
        evidence: None,
    };
    let opts = EmitOptions {
        precision: 0.1,
        native: true,
        harmonize: true,
        harmonize_threshold: 0.05,
        use_symbols: false,
        layers: false,
        underlap: crate::seams::UNDERLAP,
        cutout: false,
        no_background: false,
    };
    let svg = emit_color(&doc, &opts);
    assert!(svg.contains("<svg"));
    assert!(svg.contains("<path"));
}

#[test]
fn test_annulus_strokes_coverage() {
    use inkvec_core::Point;
    use inkvec_fit::primitives::{PrimitiveFit, PrimitiveKind};
    let order = vec![vec![vec![(0, false)]], vec![vec![(1, false)]]];
    let fitted = vec![];
    let prims = vec![
        Some(PrimitiveFit {
            kind: PrimitiveKind::Circle {
                c: Point::new(10.0, 10.0),
                r: 8.0,
            },
            chi2: 0.0,
            params: 3.0,
        }),
        Some(PrimitiveFit {
            kind: PrimitiveKind::Circle {
                c: Point::new(10.0, 10.0),
                r: 4.0,
            },
            chi2: 0.0,
            params: 3.0,
        }),
    ];
    let pal = inkvec_trace::Palette {
        colors: vec![],
        rgb: vec![[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        weight: vec![1.0, 1.0],
        alpha: vec![1.0, 1.0],
    };
    let doc = ColorDoc {
        order: &order,
        fitted: &fitted,
        prims: &prims,
        fill_fits: &[],
        pal: &pal,
        face_color: &[0, 1],
        clear: &[false, false],
        opacity: &[1.0, 1.0],
        alpha_ramps: &[None, None],
        fades: &[None, None],
        layers: None,
        matte: [1.0, 1.0, 1.0],
        ribbons: &Default::default(),
        w: 20,
        h: 20,
        evidence: None,
    };
    let drawn = vec![vec![0], vec![0]];
    let stack = Stacking {
        dropped: vec![false, true],
        holes: vec![vec![1], vec![]],
        thin: vec![1.0, 1.0],
    };
    let paint = Paint {
        glazes: vec![],
        fills: vec!["#ff0000".to_string(), "#000000".to_string()],
        opac: vec!["".to_string(), "".to_string()],
        base_of: vec![None, None],
    };
    let harmonized = harmonize::Harmonized::default();
    let res = annulus_strokes(&doc, &drawn, &stack, &paint, &harmonized, 2);
    assert_eq!(res.len(), 1);
    assert!(res.contains_key(&0));
    assert!(res[&0].contains("<circle"));
}

#[test]
fn test_emit_color_with_layers() {
    use inkvec_core::Point;
    use inkvec_fit::curves::Segment;
    let order = vec![vec![vec![(0, false)]]];
    let fitted = vec![FittedPath {
        start: Point::new(0.0, 0.0),
        segments: vec![
            Segment::Line(Point::new(10.0, 0.0)),
            Segment::Line(Point::new(10.0, 10.0)),
            Segment::Line(Point::new(0.0, 10.0)),
            Segment::Line(Point::new(0.0, 0.0)),
        ],
        closed: true,
    }];
    let prims = vec![None];
    let pal = inkvec_trace::Palette {
        colors: vec![],
        rgb: vec![[1.0, 0.0, 0.0]],
        weight: vec![1.0],
        alpha: vec![1.0],
    };
    let layer_shapes = vec![vec![vec![(0, false)]]];
    let analysis = inkvec_trace::alpha::AlphaAnalysis {
        layers: vec![inkvec_trace::alpha::Layer {
            color: [0.0, 0.0, 1.0],
            alpha: 0.5,
            faces: vec![0],
            residual: 0.0,
        }],
        opaque_faces: vec![],
        base_rgb: vec![[1.0, 0.0, 0.0]],
    };
    let doc = ColorDoc {
        order: &order,
        fitted: &fitted,
        prims: &prims,
        fill_fits: &[],
        pal: &pal,
        face_color: &[0],
        clear: &[false],
        opacity: &[1.0],
        alpha_ramps: &[None],
        fades: &[None],
        layers: Some((&analysis, &layer_shapes)),
        matte: [1.0, 1.0, 1.0],
        ribbons: &Default::default(),
        w: 20,
        h: 20,
        evidence: None,
    };
    let opts = EmitOptions {
        precision: 0.1,
        native: true,
        harmonize: true,
        harmonize_threshold: 0.05,
        use_symbols: false,
        layers: false,
        underlap: crate::seams::UNDERLAP,
        cutout: false,
        no_background: false,
    };
    let svg = emit_color(&doc, &opts);
    assert!(svg.contains("<svg"));
    assert!(svg.contains("id=\"layer-0\""));
}

#[test]
fn test_face_ids() {
    let order = vec![vec![vec![(0, false)]], vec![vec![(0, false)]]];
    let fitted = vec![];
    let prims = vec![None];
    let pal = inkvec_trace::Palette {
        colors: vec![],
        rgb: vec![[1.0, 0.0, 0.0]],
        weight: vec![1.0],
        alpha: vec![1.0],
    };
    let doc = ColorDoc {
        order: &order,
        fitted: &fitted,
        prims: &prims,
        fill_fits: &[],
        pal: &pal,
        face_color: &[0, 0],
        clear: &[false, false],
        opacity: &[1.0, 1.0],
        alpha_ramps: &[None, None],
        fades: &[None, None],
        layers: None,
        matte: [1.0, 1.0, 1.0],
        ribbons: &Default::default(),
        w: 20,
        h: 20,
        evidence: None,
    };
    let ids = face_ids(&doc);
    assert_eq!(ids.len(), 2);
}

#[test]
fn test_surviving_parent() {
    let parent = vec![None, Some(0), Some(1)];
    let dropped = vec![false, true, false];
    assert_eq!(surviving_parent(&parent, &dropped, 2), Some(0));
}

/// A fill with see-through layers is one clipped group: the outline once, in the clip, and a
/// sheet of colour per layer. Drawn once per layer instead, the outline's soft edge adds up.
#[test]
fn a_glazed_face_is_one_outline_with_a_sheet_per_layer() {
    use inkvec_fit::curves::Segment;
    let corners = [(10.0, 2.0), (10.0, 10.0), (2.0, 10.0), (2.0, 2.0)];
    let fitted = [FittedPath {
        start: Point::new(2.0, 2.0),
        segments: corners
            .map(|(x, y)| Segment::Line(Point::new(x, y)))
            .to_vec(),
        closed: true,
    }];
    let pal = inkvec_trace::Palette {
        colors: vec![],
        rgb: vec![[1.0, 0.0, 0.0]],
        weight: vec![1.0],
        alpha: vec![1.0],
    };
    let layer = |x: f64, highlight: bool| gradient::Glaze {
        c: (x, 6.0),
        r: 4.0,
        aspect: 1.0,
        angle: 0.0,
        color: [1.0, 1.0, 0.0],
        from: 0.5,
        highlight,
    };
    let fill = gradient::FillFit {
        model: gradient::FillModel::Glazed {
            base: Box::new(gradient::FillModel::Flat([1.0, 0.0, 0.0])),
            glazes: vec![layer(4.0, true), layer(7.0, false)],
        },
        chi2: 0.0,
        params: 21.0,
        cost: 0.0,
    };
    let doc = ColorDoc {
        order: &[vec![vec![(0, false)]]],
        fitted: &fitted,
        prims: &[None],
        fill_fits: &[fill],
        pal: &pal,
        face_color: &[0],
        clear: &[false],
        opacity: &[0.5],
        alpha_ramps: &[None],
        fades: &[None],
        layers: None,
        matte: [1.0, 1.0, 1.0],
        ribbons: &Default::default(),
        w: 12,
        h: 12,
        evidence: None,
    };
    let opts = EmitOptions {
        precision: 0.1,
        native: true,
        harmonize: true,
        harmonize_threshold: 0.05,
        use_symbols: false,
        layers: false,
        underlap: crate::seams::UNDERLAP,
        cutout: false,
        no_background: true,
    };
    let svg = emit_color(&doc, &opts);
    let count = |what: &str| svg.matches(what).count();
    assert_eq!(
        (count("<clipPath"), count("<path"), count("<rect")),
        (1, 1, 3),
        "{svg}"
    );
    assert_eq!(count("<radialGradient"), 2);
    let clip = &svg[svg.find("<clipPath").unwrap()..svg.find("</clipPath>").unwrap()];
    assert!(clip.contains(" d=\"") && !clip.contains("fill"), "{clip}");
    // The opacity is the group's: on each sheet it would let the lower ones through.
    let group = &svg[svg.find("<g id=").unwrap()..];
    let group = &group[..group.find('>').unwrap()];
    assert!(group.contains(" opacity=\"0.5"), "{group}");
    assert_eq!(count("fill-opacity"), 0);
    // The sheets reach past the page and are painted in order.
    let fills: Vec<usize> = [
        "fill=\"#ff0000\"",
        "fill=\"url(#g0-1)\"",
        "fill=\"url(#g0-2)\"",
    ]
    .map(|f| svg.find(f).unwrap())
    .to_vec();
    assert!(fills.is_sorted() && count("<rect x=\"-1.5\" y=\"-1.5\" width=\"14\"") == 3);
}

/// Faces cut from one shape by what lies over it have one fill. It is defined once.
#[test]
fn faces_with_the_same_gradient_share_its_definition() {
    let ramp = |c1: [f32; 3]| gradient::FillModel::Linear {
        p0: (0.0, 0.0),
        p1: (8.0, 0.0),
        c0: [1.0, 0.0, 0.0],
        c1,
        interp: gradient::Interp::Srgb,
        mids: vec![],
    };
    let mut text = String::new();
    let mut defs = Defs {
        text: &mut text,
        known: HashMap::new(),
    };
    let (red, blue) = (ramp([0.5, 0.0, 0.0]), ramp([0.0, 0.0, 1.0]));
    let flat = gradient::FillModel::Flat([0.0, 1.0, 0.0]);
    let fills = [&red, &blue, &flat, &red].map(|m| {
        let id = format!("g{}", defs.known.len());
        defs.fill(id, |id| gradient::fill_to_svg(m, id))
    });
    assert_eq!(fills, ["url(#g0)", "url(#g1)", "#00ff00", "url(#g0)"]);
    assert_eq!(text.matches("<linearGradient").count(), 2, "{text}");
}
