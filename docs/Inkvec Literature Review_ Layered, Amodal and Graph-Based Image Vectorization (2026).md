# Literature Review for Inkvec: Raster-to-Vector, Hybrid Tracing, Graph Node Fitting, Layer Decomposition, Amodal Completion, Curve-Fitting Math, and Generative Graph Models (2026 edition)

For a logo, clipart and anime vectorizer that is moving toward text-to-vector, the strongest current recipe is a hybrid: **decompose and complete in raster space first (VLM/diffusion layer peeling with amodal completion), then fit each complete layer with a fast classical or differentiable tracer.** The 2025–2026 papers that lead on editability (LayerPeeler, AmodalSVG, SemLayer, LayerTracer) all follow this pattern, and several use an off-the-shelf tracer such as VTracer for the last step.\[1\]\[2\] End-to-end SVG LLMs (StarVector, OmniSVG) give good icon fidelity but have trouble with long sequences and complex images.\[3\]\[4\] Pure DiffVG optimization (LIVE, O&R) gives high fidelity but fragmented, slow, hard-to-edit layers.

## TL;DR
- **Vectorization's state of the art has split into three families.** (a) Classical tracers (Potrace, VTracer) are fast and clean on flat art. (b) Differentiable-rendering optimizers (DiffVG → LIVE → O&R → SGLIVE, SuperSVG) have high fidelity but are slow or fragmented. (c) Learned SVG generators (StarVector, OmniSVG, LayerTracer, VectorArk) are semantic and fast, but weak on complex images. For Inkvec, the most useful work is layer-wise and amodal: LayerPeeler (SIGGRAPH Asia 2025), AmodalSVG (2026) and SemLayer (CVPR 2026). Each reconstructs occluded shapes before tracing.
- **For node placement, the two dominant patterns are "predict vertices/keypoints, then connect with a learned graph matcher" (PolyWorld, HiSup, L-CNN/HAWP) and "deform a fixed-topology contour with a GCN" (Curve-GCN).** Both carry directly over to corner/junction detection that feeds a Bézier fitter. On CrowdAI buildings, AP rose from 63.3 (PolyWorld) through 78.7 (PolyBuilding) and 79.4 (HiSup) to 81.5 for GCP (arXiv 2505.01385, Table I) and 83.6 for RoIPoly (ISPRS JPRS 2025, "a 4.2 AP gain compared to … HiSup").
- **The anime dataset plan is now well-supported in the literature.** See-through (2026) decomposes anime characters into up to 23 inpainted, depth-ordered layers using supervision bootstrapped from Live2D models. Qwen-Image-Layered (Dec 2025) gives open-weight RGBA decomposition. pix2gestalt, Progressive Mixed-Context Diffusion and SAMEO give amodal completion and masks. On the generative side, graph diffusion (DiGress) and mixed discrete/continuous coordinate diffusion (HouseDiffusion) are the best templates for "SVG as a graph" generation.

---

## 1. Raster-to-vector (image vectorization)

### Classical / algorithmic
- **Potrace: a polygon-based tracing algorithm.** Peter Selinger, 2003, technical report. https://potrace.sourceforge.net/potrace.pdf
  - **Method:** works on bitmaps only. It decomposes the bitmap into boundary paths, finds the optimal polygon (minimum segment count subject to straightness and a penalty), converts vertices to corners or smooth Bézier curves using an "alphamax" threshold, then optionally optimizes curves by merging segments within a tolerance.
  - **Strengths:** deterministic, very compact output, the gold standard for binary logos and glyphs.
  - **Limitations:** binary only (color needs layering or stacking); no semantics; no occlusion handling.
  - **Benchmarks:** SuperSVG uses it as a baseline, and it loses to learned methods on photographic inputs.\[5\]
- **VTracer.** Vision Cortex, 2020–, open-source Rust. https://github.com/visioncortex/vtracer
  - **Method:** hierarchical color clustering, then per-cluster path tracing, then spline fitting. Supports "stacked" mode (shapes overlap, which is good for editing) and "cutout" mode.
  - **Benchmarks:** no peer-reviewed paper. OmniSVG (NeurIPS 2025) uses it as a baseline, and LayerTracer uses it as its per-layer vectorizer while noting plans to replace it with a single-layer solution.\[1\]\[6\]
  - **Relevance:** the natural backend for Inkvec.
- **Adobe Image Trace-style methods** (commercial; no paper). The closest academic descriptions are threshold/cluster + boundary tracing + curve fitting, i.e. the Potrace/Schneider pipeline. LayerPeeler's comparisons describe Illustrator outputs as producing "incomplete or fragmented shapes".\[7\]
- **Image Vectorization with Depth: convexified shape layers with depth ordering.** Law & Kang, 2024/2025. https://arxiv.org/abs/2409.06648
  - **Method:** segments regions, infers a global depth order from pairwise energies, then **inpaints each shape layer under its occluders with Euler's-elastica curvature minimization** before tracing.\[8\]\[9\]
  - **Why it matters:** a rule-based amodal vectorizer, cheap and deterministic.
  - **Limitation:** geometric inpainting can be semantically implausible, as LayerPeeler notes.\[8\]

### Differentiable-rendering optimization
- **DiffVG: Differentiable Vector Graphics Rasterization for Editing and Learning.** Li, Lukáč, Gharbi, Ragan-Kelley, SIGGRAPH Asia 2020. https://people.csail.mit.edu/tzumao/diffvg/
  - **Method:** analytic anti-aliasing plus prefiltering/Monte-Carlo edge sampling, giving gradients of a raster loss with respect to Bézier control points, colors and gradients.
  - **Role:** the foundation of nearly every optimization method below. Vanilla vectorization from random paths gives poor topology.
- **LIVE: Towards Layer-wise Image Vectorization.** Ma et al., CVPR 2022 (oral). https://arxiv.org/abs/2206.04655
  - **Method:** progressively adds Bézier paths (circle initialization at the largest-error component). Uses an Unsigned-Distance-guided Focal (UDF) loss and a self-intersection (Xing) loss.\[10\]
  - **Results:** much better than DiffVG at low path counts, with deterministic layer order.\[10\]
  - **Limitations:** very slow; SuperSVG reports roughly 6 GPU-hours per image at 500 paths. Shapes fragment on complex images.\[8\]\[11\]
- **Optimize & Reduce (O&R): A Top-Down Approach for Image Vectorization.** Hirschorn, Jevnisek, Avidan, AAAI 2024. https://arxiv.org/abs/2312.11334, project page https://ajevnisek.github.io/optimize-and-reduce/
  - **Method:** DBSCAN color-cluster initialization, optimize all shapes at once with DiffVG, then *reduce* by an importance score (the loss increase when a shape is removed). Adds a geometric loss penalizing self/cross-intersections. Optional CLIP loss for abstraction.\[12\]\[13\]\[14\]
  - **Results:** a 5-dataset benchmark from emoji to natural-like images. Better reconstruction and perception than LIVE for a fixed shape budget. The authors state their algorithm "is ×10 faster than the state-of-the-art optimization-based method", and on emojis call it "almost two orders of magnitude faster than LIVE", which "takes about 30 minutes on average to vectorize a 64 shape image" (RTX A5000).
  - **Relevance:** the "reduce" idea maps directly onto Inkvec path budgeting.
- **SGLIVE: Segmentation-guided Layer-wise Image Vectorization with Gradient Fills.** Zhou, Zhang, Wang, ECCV 2024. https://arxiv.org/abs/2408.15741
  - **Method:** gradient-aware segmentation (a Laplacian on secondary gradients) decides which pixels drive each path. Segmentation-guided initialization and a weighted loss optimize **radial gradient fills** inside the LIVE framework.\[15\]\[16\]
  - **Results:** more compact and editable outputs with gradients.
  - **Limitations:** two-stop radial gradients only; inherits LIVE's runtime.\[16\]
- **SuperSVG: Superpixel-based Scalable Vector Graphics Synthesis.** Hu, Yi, Qian, Zhang, Rosin, Lai, CVPR 2024. https://openaccess.thecvf.com/content/CVPR2024/html/Hu_SuperSVG_Superpixel-based_Scalable_Vector_Graphics_Synthesis_CVPR_2024_paper.html
  - **Method:** superpixel decomposition, then a feed-forward coarse model per superpixel, then a refinement model with a dynamic-path-warping loss.\[17\]\[18\]
  - **Results:** at 4,000 paths, SuperSVG-F reaches **MSE 0.0014, PSNR 29.96, LPIPS 0.2496, SSIM 0.9028**, best among LIVE, DiffVG, Adobe, Potrace and Im2Vec.\[5\]
  - **Speed:** a secondary summary reports about 1 s for SuperSVG-B versus about 140 s for DiffVG at 4,000 paths.\[5\]
  - **Limitation:** many small paths per superpixel, so editability is poor for logos.

### Learned SVG generation / "vectorization as code"
- **DeepSVG.** Carlier et al., NeurIPS 2020. https://arxiv.org/abs/2007.11301
  - **Method:** a hierarchical transformer VAE over SVG commands (path-level and command-level).
  - **Results:** good latent interpolation/animation on icons.
  - **Limitation:** icons only, no raster encoder for real images.
- **Im2Vec: Synthesizing Vector Graphics without Vector Supervision.** Reddy et al., CVPR 2021. https://arxiv.org/abs/2102.02798
  - **Method:** an RNN of closed Bézier paths trained only with a raster loss via a differentiable rasterizer.
  - **Limitation:** weak on complex inputs (used as a baseline by SuperSVG).
- **StarVector: Generating Scalable Vector Graphics Code from Images and Text.** Rodriguez et al., CVPR 2025. https://arxiv.org/abs/2312.11556
  - **Method:** an image encoder plus a code LLM (StarCoder) that emits SVG code. Introduces SVG-Stack and the SVG-Bench benchmark.\[19\]\[20\]
  - **Results:** the 8B model scores roughly DINO 0.98, SSIM 0.95 on SVG-Fonts/Icons. The authors argue MSE is misaligned with SVG quality; LIVE wins on MSE on diagrams but StarVector wins on DINO/LPIPS/SSIM.\[21\]
  - **Limitations:** long token sequences, failure on complex images.\[3\]\[4\]
- **OmniSVG: A Unified Scalable Vector Graphics Generation Model.** Yang et al., NeurIPS 2025. https://arxiv.org/abs/2504.06263, project page https://omnisvg.github.io/
  - **Method:** a Qwen-VL backbone with discretized coordinate/command tokens. Also introduces MMSVG-2M.
  - **Image-to-SVG results:** **DINO 0.993, SSIM 0.950, LPIPS 0.050, MSE 0.006**, versus StarVector-8B at 0.895 / 0.881 / 0.231 / 0.059.\[19\]
  - **Limitation:** the authors state it is "only bounded by vector style image prompt and fails on natural images".\[6\]
- **VectorArk: Learning Practical Image Vectorization with Rounded Polygon Representation.** 2026 preprint. https://arxiv.org/abs/2605.24398
  - **Method:** replaces the Bézier command vocabulary with a line–arc "rounded polygon" representation, which gives shorter sequences and less error accumulation.\[3\]
  - **Results:** 3–4 s per SVG on an A100, versus 8–16 s for StarVector and 4–6 s for OmniSVG.\[22\]
  - **Relevance:** a strong hint that **representation choice matters more than model size** for logo-style art. Recent, not yet peer-reviewed.
- **LayerTracer: Cognitive-Aligned Layered SVG Synthesis via Diffusion Transformer.** Song et al., ICCV 2025. https://arxiv.org/abs/2502.01105
  - **Method:** a DiT trained on a new dataset of designers' sequential layer construction. It generates a grid of rasterized "construction blueprints", then does layer-wise vectorization with path de-duplication. An image-conditioned variant supports layered vectorization.\[23\]\[24\]
  - **Results:** beats DiffVG/LIVE/O&R on MSE, runtime and layer count, and beats SVGDreamer/VectorFusion on CLIP score and path count.\[24\]
  - **Limitation:** grid resolution limits detail; uses VTracer per layer.\[1\]
- **LayerPeeler: Autoregressive Peeling for Layer-wise Image Vectorization.** Wu, Su, Liao, SIGGRAPH Asia 2025. https://arxiv.org/abs/2505.23740, project page https://layerpeeler.github.io/
  - **Method:**
    - A VLM builds a **layer graph** of occlusion relations and captions the top, non-occluded layers.\[8\]\[25\]\[26\]
    - A fine-tuned diffusion editor removes those layers and fills what is beneath (with localized attention control).\[8\]
    - Each removed layer is traced with an off-the-shelf vectorizer.\[2\]
  - **Results on 250 test icons:** path semantics 0.0242, path irregularity 25.41, **MSE 0.0011, LPIPS 0.0083**, best overall.\[7\]
  - **Results on 20 complex stickers (about 46 paths each):** MSE 0.0026 versus LIVE 0.0074 and IVD 0.0083.\[27\]\[28\]
  - **Cost:** about 26 s (VLM) + 15 s (diffusion) + 4.7 s (tracing) per peel.\[2\]
  - **Failure rate:** across 318 peels, 8 top-layer detection errors and 19 diffusion errors.\[28\]
  - **Relevance:** the closest published blueprint for Inkvec's layered mode.
- **AmodalSVG: Amodal Image Vectorization via Semantic Layer Peeling.** Hu, Xue, Liang, Qi, Li, Wang, Xu, Yu, 2026 preprint. https://arxiv.org/abs/2604.10940. Detailed in §5.

### Text-to-vector (score distillation and LLM hybrids)
- **VectorFusion.** Jain, Xie, Abbeel, CVPR 2023. https://arxiv.org/abs/2211.11018
  - **Method:** score-distillation sampling (SDS) from a pixel diffusion model through DiffVG. Initialized by sampling a raster image and vectorizing it with LIVE.
  - **Limitations:** cluttered overlapping paths; slow.
- **SVGDreamer.** Xing et al., CVPR 2024. https://arxiv.org/abs/2312.16476
  - **Method:** semantic-driven object/background decomposition plus Vectorized Particle-based Score Distillation (VPSD), for better diversity and color than SDS.
  - **Limitation:** still optimization-heavy, with tangled paths.
- **Chat2SVG.** Wu, Su, Liao, CVPR 2025. https://arxiv.org/abs/2411.16602
  - **Method:** an LLM writes an SVG template from primitives. Then a dual-stage diffusion-guided refinement: latent path optimization, then point refinement.\[29\]
  - **Results:** better visual fidelity, path regularity and semantic alignment than prior text-to-SVG; natural-language editing.\[29\]
- **Text-to-Vector Generation with Neural Path Representation.** Zhang et al., SIGGRAPH 2024. https://arxiv.org/abs/2405.10317
  - **Method:** learns a neural path latent space, then VSD optimization plus layer-wise refinement. Simplifies paths by dropping those with opacity < 0.05 or area < 10 px and merging same-color overlaps.\[30\]

**Benchmarks and metrics in this area.** Fidelity is measured by MSE/PSNR/SSIM/LPIPS and DINO score (StarVector argues DINO is better aligned than MSE). Compactness is measured by path count, token count or run time. Structure is measured by path semantics, path irregularity and layer count (LayerPeeler), and by user studies. Datasets include SVG-Stack/SVG-Bench (StarVector), MMSVG-2M (OmniSVG), O&R's 5-dataset suite, SArena and SVGenius (used by VectorArk). There is **no standard editability benchmark**. Inkvec should report path count and node count alongside SSIM/LPIPS.

---

## 2. Hybrid neural + classical vectorization

- **Depixelizing Pixel Art.** Kopf & Lischinski, SIGGRAPH 2011. https://johanneskopf.de/publications/pixelart/
  - **Method:** builds a similarity graph of pixels, resolves 8-connectivity ambiguities with heuristics (curves, sparse pixels, islands), reshapes cells into a Voronoi-like graph, then fits and optimizes B-splines.
  - **Relevance:** a classical precursor of "graph over pixels + curve fitting". Useful for tiny logos and favicons.
- **Vectorization of Line Drawings via PolyVector Fields.** Bessmeltsev & Solomon, ACM TOG 2019. https://dl.acm.org/doi/10.1145/3202661 (arXiv 1801.01922)
  - **Method:** a frame field (PolyVector field) aligned with strokes. Traces streamlines through junctions where two directions coexist, then extracts topology and fits curves.
  - **Results:** robust junction handling on clean drawings.
  - **Limitations:** ambiguity near endpoints and sharp corners.
- **Keypoint-Driven Line Drawing Vectorization via PolyVector Flow.** Puhachov, Neveu, Chien, Bessmeltsev, SIGGRAPH Asia 2021. Code: https://github.com/ivanpuhachov/line-drawing-vectorization-polyvector-flow
  - **Method:** a CNN predicts keypoints (endpoints, junctions, sharp corners). A PolyVector flow resolves orientation near keypoints, then the system extracts topology and fits geometry.\[31\]\[32\]
  - **Relevance:** the canonical hybrid recipe of neural keypoints feeding classical curve extraction. Its improved topology also helps other topology-driven vectorizers.\[31\]
- **Deep Vectorization of Technical Drawings.** Egiazarian et al., ECCV 2020. https://arxiv.org/abs/2003.05471
  - **Method:** cleaning CNN, then a transformer that predicts line/Bézier primitives per patch, then optimization-based refinement and merging.
  - **Limitations:** patch seams; drawings only.
- **Deep Sketch Vectorization via Implicit Surface Extraction.** Yan, Li, Aneja, Fisher, Simo-Serra, Gingold, SIGGRAPH 2024 (TOG 43(4)). https://cragl.cs.gmu.edu/sketchvector/
  - **Method:** a network predicts unsigned distance fields plus **keypoint and under-sampling maps**. Dual contouring extracts a graph, which is refined automatically at keypoints. The keypoint maps are editable interactively.\[33\]\[34\]
  - **Results:** fast and accurate on clean, complex-topology line art (e.g. anime line art).\[33\]
- **Neural initialization + DiffVG refinement.** SGLIVE (segmentation-guided init), O&R (DBSCAN init), SuperSVG (feed-forward coarse model + refinement), and LayerTracer/LayerPeeler (neural decomposition + classical tracer per layer). Together these are the current "hybrid" mainstream for color art.
- **Learned simplification and building polygonization** (cross-domain; see §3). Frame Field Learning and HiSup produce a segmentation plus auxiliary fields, then classical polygonization and Douglas–Peucker simplification. PolyWorld uses DP or active contours as baselines.

**Takeaway for Inkvec:** the most transferable pattern is a small CNN predicting corners/junctions (keypoints) and a segmentation. The existing tracer then uses those keypoints as **forced breakpoints** for Schneider/Potrace-style fitting, followed by an optional short DiffVG polish with an O&R-style reduce step.

---

## 3. Graph neural networks for node and vertex fitting on images

| Paper | Venue | Node placement mechanism | Headline result |
|---|---|---|---|
| Polygon-RNN++ (Acuna, Ling, Kar, Fidler) https://arxiv.org/abs/1803.09693 | CVPR 2018 | RNN emits vertices sequentially; **GGNN upsamples and refines** vertex positions; RL fine-tuning on IoU | Cityscapes mIoU 67.17 (71.38 with beam search); "10% absolute… improvement in mean IoU" over Polygon-RNN; interactive mode needs **50% fewer clicks**\[35\]\[36\] |
| Curve-GCN (Ling, Gao, Kar, Chen, Fidler) https://arxiv.org/abs/1903.06874 | CVPR 2019 | Fixed number of control points initialized on a circle; **GCN predicts offsets iteratively**; polygon or spline; differentiable rendering loss | Spline-GCN 72.09 mIoU (MLoss); **29.3 ms automatic and 2.6 ms interactive, 10× and 100× faster than Polygon-RNN++**\[36\] |
| PolyMapper (Li, Wegner, Lucchi) https://arxiv.org/abs/1812.01497 | ICCV 2019 | CNN + RNN sequential vertices for buildings and roads | Abstract reports no numbers; reported as good on city datasets\[37\] |
| PolyWorld (Zorzi et al.) https://arxiv.org/abs/2111.15491 | CVPR 2022 | Vertex heatmap → top-k vertices → **attentional GNN computes a permutation/connection matrix** (optimal-transport style) + offset refinement | CrowdAI **AP 63.3, AP50 88.6, IoU 91.3, C-IoU 88.2, MTA 32.9°**, N-ratio 0.93 (4.2M vertices predicted vs 4.4M ground truth vs FFL 5.1M)\[38\]\[39\] |
| HiSup (Xu, Xu, Xue, Xia) https://arxiv.org/abs/2208.00609 | ISPRS JPRS 2023 | Hierarchical supervision: masks + **attraction field maps** of line segments + convex/concave vertex maps; polygonize by snapping boundaries to vertices\[40\]\[41\] | CrowdAI **AP 79.4, AP50 92.7, IoU 94.3, C-IoU 89.6**\[39\]\[42\] |
| Successors: PolyBuilding https://arxiv.org/abs/2211.01589, GCP https://arxiv.org/abs/2505.01385, RoIPoly (ISPRS 2025) | 2022–2025 | Transformer vertex queries; collinearity-aware simplification | GCP AP 81.5; RoIPoly AP 83.6 (+4.2 over HiSup)\[43\]\[44\] |
| RoadTracer (Bastani et al.) https://arxiv.org/abs/1802.03680 | CVPR 2018 | Iterative graph growing, with a CNN deciding the next step direction | "at a 5% error rate… captures 45% more junctions" than segmentation\[45\] |
| Sat2Graph (He et al.) https://arxiv.org/abs/2007.09547 | ECCV 2020 | **Graph-tensor encoding**: each pixel predicts vertex probability + edge vectors, decoded to a graph | City-Scale TOPO F1 76.26, APLS 63.14 (RoadTracer 66.16 / 57.29)\[46\] |
| RNGDet (Xu et al.) https://arxiv.org/abs/2202.07824 | IEEE TGRS 2022 | DETR-style transformer predicts next vertices during imitation-learned graph growth | "2-5% improvement on almost all metrics" over prior SOTA\[47\] |
| L-CNN (Zhou, Qi, Ma) https://arxiv.org/abs/1905.03246 | ICCV 2019 | Junction heatmaps → line proposals → LoI pooling verification | ShanghaiTech **sAP10 62.9** (vs AFM 24.4)\[48\] |
| HAWP (Xue et al.) https://arxiv.org/abs/2003.01663 | CVPR 2020 | Holistic attraction field → line proposals + junction-snapping verification | msAP +2.8 over L-CNN; **29.5 FPS**\[49\] |
| PolyFormer (Liu et al.) https://arxiv.org/abs/2302.07387 | CVPR 2023 | Seq2seq transformer regressing **floating-point vertex coordinates** for referring segmentation | RefCOCO val **76.94 mIoU**, +2.48 over prior SOTA\[50\] |

**How nodes are placed (synthesis).** There are three paradigms:
1. **Sequential emission** (Polygon-RNN, PolyFormer, RoadTracer, RNGDet). Flexible vertex count; error accumulates.
2. **Fixed-topology deformation** (Curve-GCN, which uses snakes plus a GCN). Fast and differentiable, but the vertex count is fixed.
3. **Detect-then-connect** (PolyWorld, HiSup, L-CNN, HAWP, Sat2Graph). A heatmap of candidate nodes, then learned adjacency.

For logos, paradigm 3 matches classical tracing best. Detect corners and tangent-discontinuities, connect along boundaries, fit curves between them. HiSup's attraction fields and the frame fields of FFL/Bessmeltsev are the best mid-level supervision. Curve-GCN's differentiable-rendering loss is the bridge to DiffVG.

---

## 4. 2.1D sketches, layered images and multi-layer decomposition

### Foundations
- **The 2.1-D Sketch.** Nitzberg & Mumford, ICCV 1990. IEEE Xplore DOI 10.1109/ICCV.1990.139511
  - **Method:** represents an image as overlapping regions with a partial depth order, where occluded contours are completed with minimal-curvature (elastica) continuations. A variational segmentation-with-depth functional.
  - **Relevance:** the theoretical ancestor of every amodal vectorizer.
- **Layered Depth Images.** Shade, Gortler, He, Szeliski, SIGGRAPH 1998. DOI 10.1145/280814.280882. Stores multiple depth samples per pixel along each ray for image-based rendering. Conceptually "pixels with occluded content".
- **Representing Moving Images with Layers.** Wang & Adelson, IEEE TIP 1994. Classic motion-layer decomposition.

### Color/paint-based layer decomposition (no semantics)
- **Decomposing Images into Layers via RGB-space Geometry.** Tan, Lien, Gingold, ACM TOG 2016 (preprint on the GMU CRAGL site).
  - **Method:** the convex hull of pixel colors in RGB is simplified to a small palette. Per-pixel opacity is then solved so the image is a stack of single-color layers in order (Porter–Duff "over").
  - **Relevance:** ideal for flat illustrations, because each layer approximates a paint color. Fast follow-ups by Tan et al. (2018, RGBXY convex hull) run in real time.
- **Layer decomposition for digital paintings / Photo2ClipArt / linear-gradient layers.** Cited by LayerD as vectorization-adjacent: "Image vectorization and editing via linear gradient layer decomposition" and "Photo2clipart: image abstraction and vectorization using layered linear gradients".\[51\] Both decompose into stacks of linear-gradient-filled layers, which map directly onto SVG `linearGradient` fills.

### Generative and semantic layer decomposition (2023–2026)
- **Text2Layer.** Zhang et al., 2023. https://arxiv.org/abs/2307.09781 Generates two-layer (foreground/background) composites with a layer autoencoder. The dataset is not public.\[52\]
- **LayerDiffuse: Transparent Image Layer Diffusion using Latent Transparency.** Zhang & Agrawala, SIGGRAPH 2024. https://arxiv.org/abs/2402.17113 Encodes alpha as a "latent transparency" offset in the SD latent space, enabling native RGBA and multi-layer generation. Widely used as an RGBA data source.
- **MuLAn: A Multi Layer Annotated Dataset.** Tudosiu et al., CVPR 2024. https://arxiv.org/abs/2404.02790
  - **Contents:** over 44K RGBA multi-layer decompositions and over 100K instance images (COCO + LAION), built by a training-free detection → segmentation → inpainting pipeline.\[53\]\[54\]
  - **Limitations:** quality not guaranteed; no shadows or effects.\[55\]\[56\]
- **LayerDecomp: Generative Image Layer Decomposition with Visual Effects.** Yang et al., CVPR 2025. https://openaccess.thecvf.com/content/CVPR2025/papers/Yang_Generative_Image_Layer_Decomposition_with_Visual_Effects_CVPR_2025_paper.pdf A DiT fine-tuned to output a clean background plus a transparent foreground that keeps its shadows and reflections.\[56\]
- **LayerD: Decomposing Raster Graphic Designs into Layers.** 2025. https://arxiv.org/abs/2509.25134
  - **Method:** iteratively extracts the top unoccluded layer, completes the background, and applies refinement tailored to flat graphic material.\[51\]
  - **Evaluation:** proposes a "layer edit" metric because ground-truth layering is ambiguous.\[51\]
  - **Relevance:** directly relevant to logos; the authors flag vectorization as future work.\[51\]
- **Qwen-Image-Layered: Towards Inherent Editability via Layer Decomposition.** Yin et al., Dec 2025. https://arxiv.org/abs/2512.15603, code https://github.com/QwenLM/Qwen-Image-Layered
  - **Method:** an RGBA-VAE (a shared latent for RGB and RGBA) plus VLD-MMDiT with Layer3D RoPE for a **variable number of layers (up to 20)**. Supports recursive re-decomposition. Open weights in diffusers.\[57\]\[58\]\[59\]
  - **Limitations:** text-to-multi-RGBA is weak in the released weights. AmodalSVG reports it "often entangles multiple semantics and produces empty layers". UniWorld-Design (2026) reports cutting its per-layer RGB L1 by 37% and blank layers by 63%.\[57\]\[60\]\[61\]
- **Workflow-Aware Structured Layer Decomposition for Illustration Production.** 2026. https://arxiv.org/abs/2603.14925 Builds on the Qwen-Image-Layered RGBA-VAE\[58\] to decompose illustrations along production workflow lines (line art, flat color, shading). Relevant for anime cels.
- **See-through: Single-image Layer Decomposition for Anime Characters.** Lin, Li, Qin, Chan, Jin, Liu, Choy, Liu, 2026 (ACM; secondary sources report SIGGRAPH 2026, conditionally accepted). https://arxiv.org/abs/2602.03749
  - **Method:** an SDXL-based diffusion decomposer outputs **19 semantic body-part RGBA layers, each fully inpainted (amodal)**. A fine-tuned Marigold-style pseudo-depth model gives fragment-level drawing order and resolves interleaving hair strands. Exports PSD with up to 23 layers.\[62\]\[63\]
  - **Training data:** bootstrapped from **commercial Live2D models**, which supply pixel-perfect hidden geometry.\[64\]
  - **Relevance:** the single most relevant paper for the anime dataset plan. It shows that Live2D rigs are a scalable source of amodal ground truth.

---

## 5. Amodal completion (raster and vector)

### Raster amodal segmentation and completion
- **Amodal Instance Segmentation.** Li & Malik, ECCV 2016. https://arxiv.org/abs/1604.08202 The first amodal instance segmentation, trained by synthetically overlaying objects on instances.
- **Semantic Amodal Segmentation (COCOA).** Zhu, Tian, Metaxas, Dollár, CVPR 2017. https://arxiv.org/abs/1509.01329 Human-annotated amodal masks plus depth order on COCO images.
- **KINS: Amodal Instance Segmentation with KINS Dataset.** Qi, Jiang, Liu, Shen, Jia, CVPR 2019. An amodal driving dataset built on KITTI.
- **PCNet: Self-Supervised Scene De-occlusion.** Zhan et al., CVPR 2020. https://arxiv.org/abs/2004.02788 Recovers pairwise order, amodal masks and content by self-supervision. The strongest pre-diffusion baseline.
- **pix2gestalt: Amodal Segmentation by Synthesizing Wholes.** Ozguroglu et al., CVPR 2024. https://arxiv.org/abs/2401.14398
  - **Method:** fine-tunes a latent diffusion model on synthetic occluded/whole pairs and is point-prompted.\[65\]
  - **Results on Amodal COCO (zero-shot):** **82.87 mIoU** versus supervised PCNet-Sup 82.53, SAM 67.21 and SD-XL inpainting 76.52.\[66\]
  - **Relevance:** works on art, because it can draw on its prior for things that "break natural priors".\[65\]
- **Amodal Completion via Progressive Mixed Context Diffusion.** Xu, Zhang, Shi, CVPR 2024 (Highlight). https://openaccess.thecvf.com/content/CVPR2024/papers/Xu_Amodal_Completion_via_Progressive_Mixed_Context_Diffusion_CVPR_2024_paper.pdf, code https://github.com/k8xu/amodal
  - **Method:** training-free. Iterative occluder detection and inpainting, plus "mixed context" sampling that avoids regenerating the occluder (co-occurrence bias). A counterfactual rule judges completeness.\[67\]\[68\]\[69\]
  - **Results:** mixed-context sampling raises successful completions by +18%.\[70\]
- **SAMEO: Segment Anything, Even Occluded.** Tai et al., CVPR 2025. https://openaccess.thecvf.com/content/CVPR2025/papers/Tai_Segment_Anything_Even_Occluded_CVPR_2025_paper.pdf
  - **Method:** adapts EfficientSAM as a plug-in amodal mask decoder for any detector. Releases **Amodal-LVIS (300K synthetic images)** with dual labeling, which prevents the over-prediction bias seen when training only on occluded instances.\[71\]\[72\]\[73\]
  - **Results:** strong zero-shot results on COCOA-cls and D2SA.\[72\]
- **Related 2025 work:** "Tuning-Free Amodal Segmentation via the Occlusion-Free Bias of Inpainting Models" (https://arxiv.org/abs/2503.18947); \[74\] Open-World Amodal Appearance Completion (CVPR 2025);\[75\] Generative Omnimatte (CVPR 2025) for video layers with occlusion completion.\[74\]\[76\]

### Amodal / occlusion-aware vectorization
- **AmodalSVG.** 2026. https://arxiv.org/abs/2604.10940
  - **Method:**
    - Defines the task of **amodal image vectorization**.\[77\]
    - Semantic Layer Peeling: VLM depth reasoning, then grounded segmentation, then **hybrid inpainting (LaMa + VLM-guided FLUX)** to complete each layer.\[78\]
    - Adaptive Layered Vectorization: an error-budget-driven primitive count with occlusion-aware pruning and importance-driven addition.\[60\]
  - **Results:** better fidelity than prior methods, and object-level edits (move, recolor, remove) in the vector domain.\[60\]
  - **Limitation:** code not yet released; preprint.\[60\]
- **SemLayer: Semantic-aware Generative Segmentation and Layer Construction for Abstract Icons.** Xu et al., CVPR 2026. https://openaccess.thecvf.com/content/CVPR2026/papers/Xu_SemLayer_Semantic-aware_Generative_Segmentation_and_Layer_Construction_for_Abstract_Icons_CVPR_2026_paper.pdf
  - **Method:** segmentation reformulated as **generative colorization**: a diffusion model re-renders the icon so each semantic part gets a distinct color. A CLIP-conditioned diffusion model then completes each part's occluded geometry, trained on the synthetic SemLayer-Completion set. Parts are then assembled with inferred occlusion order.\[79\]\[80\]
  - **Results:** best completion at **85.2 mIoU**.\[79\]
  - **Relevance:** the closest match to logo/icon amodal vectorization.
- **LayerPeeler** (§1) and **Image Vectorization with Depth** (§1). LayerPeeler uses diffusion-based peeling; Image Vectorization with Depth uses elastica inpainting. Together they span the semantic and geometric ends of the design space.

---

## 6. Mathematical foundations of tracing

- **Curve-Fitting with Piecewise Parametric Cubics.** Plass & Stone, SIGGRAPH 1983. DOI 10.1145/800059.801156 Least-squares cubic fitting with parameter iteration, plus **dynamic programming for optimal knot placement**. The theoretical basis for optimal segmentation.
- **An Algorithm for Automatically Fitting Digitized Curves.** Philip J. Schneider, Graphics Gems I, 1990.
  - **Method:** chord-length parameterization, least-squares fit of a cubic with fixed end tangents, **Newton–Raphson reparameterization**, and recursive split at the max-error point. Corners are detected beforehand.
  - **Relevance:** the de-facto curve fitter in most tracers, including VTracer-style pipelines. It is greedy, not optimal.
- **Potrace** (Selinger 2003). Rigorous within its model:
  - The optimal polygon is found by **dynamic programming over "straight" subpaths**, minimizing segment count and then a penalty.
  - Corner versus curve is decided by the alphamax parameter.
  - Curve optimization merges segments under an explicit tolerance.
- **Ramer (1972) and Douglas–Peucker (1973).** Recursive max-deviation polygon simplification, O(n log n) expected and O(n²) worst case. It guarantees a Hausdorff error ≤ ε but not a minimal vertex count. **Imai & Iri (1986)** give optimal min-vertex polygonal approximation under ε via shortest path in a feasibility graph. Use these for error-bound guarantees.
- **From Spiral to Spline: Optimal Techniques in Interactive Curve Design.** Raph Levien, PhD thesis, UC Berkeley 2009 (EECS-2009-162). Surveys and proves properties of Euler spirals (clothoids), the Spiro spline (G² curvature-continuous) and extensionality/roundness. Basis for "beautiful" logo curves.
- **Euler Spiral for Shape Completion.** Kimia, Frankel, Popescu, IJCV 2003. Argues the Euler spiral is the natural completion curve for occluded contours. Directly relevant to **geometric amodal completion** of vector boundaries.
- **Diffusion Curves.** Orzan et al., SIGGRAPH 2008. Colors are defined on both sides of curves and diffused by a Poisson/Laplace solve. A compact vector representation for smooth shading (anime gradients). Vectorization works by edge detection plus color sampling.
- **Gradient meshes.** Sun et al., "Image Vectorization using Optimized Gradient Meshes", SIGGRAPH 2007. Fits Ferguson-patch meshes by energy minimization; later topology-preserving variants followed.
- **Medial axis / skeletons.** Blum, "A transformation for extracting new descriptors of shape", 1967. Underlies centerline tracing of strokes (line-art mode) and stroke-width estimation.
- **Mumford–Shah functional.** Mumford & Shah, CPAM 1989: piecewise-smooth approximation plus a boundary-length penalty. Its piecewise-constant limit (Chan–Vese 2001) is precisely "flat-color vectorization as optimization".
- **Snakes: Active Contour Models.** Kass, Witkin, Terzopoulos, IJCV 1988. Energy-minimizing splines with internal (elasticity/rigidity) plus image forces. Curve-GCN and FFL's ACM polygonization are learned descendants.
- **Error bounds.** The formal guarantees available are: DP/Imai–Iri (Hausdorff ε); Potrace's straightness and optimal-polygon optimality (within its discrete model); Plass–Stone DP optimal knot placement (for a fixed error measure). None of the learned methods have guarantees. A **post-hoc error-bounded fitting pass** is therefore a meaningful differentiator for Inkvec.

---

## 7. Generative graph neural networks and geometric/vector generative models

### General graph generation
- **GraphRNN.** You et al., ICML 2018. https://arxiv.org/abs/1802.08773 Autoregressive node-then-edge generation under BFS ordering. Scales to about 2K nodes; order-dependent.
- **GraphVAE.** Simonovsky & Komodakis, 2018. https://arxiv.org/abs/1802.03480 One-shot adjacency/feature generation with graph-matching loss. Small graphs only (≤ 38 nodes).
- **MolGAN.** De Cao & Kipf, 2018. https://arxiv.org/abs/1805.11973 GAN plus RL reward for molecules; suffers mode collapse.
- **GRAN.** Liao et al., NeurIPS 2019. https://arxiv.org/abs/1910.00760 Block-wise autoregressive generation with GNN attention and a mixture of Bernoulli edges. A good quality/speed trade-off.
- **EDP-GNN.** Niu et al., AISTATS 2020. https://arxiv.org/abs/2003.00638 Score-based, permutation-invariant adjacency generation.
- **GDSS.** Jo, Lee, Hwang, ICML 2022. https://arxiv.org/abs/2202.02514 A system of SDEs jointly over node features and adjacency.
- **DiGress.** Vignac et al., ICLR 2023. https://arxiv.org/abs/2209.14734
  - **Method:** **discrete** denoising diffusion over node/edge categories with marginal-preserving noise, a graph transformer denoiser, auxiliary spectral/cycle features, and guidance on graph-level properties.\[81\]
  - **Results:** on 64-node planar graphs, **75% of DiGress samples are valid, unique and novel, versus 25% for SPECTRE and 0% for GRAN and GraphRNN** (Table 1); first one-shot model to scale to GuacaMol (1.3M molecules).
  - **Limitations:** many steps, and it relies on extra features.\[82\]
  - **Planar-graph relevance:** the planar results matter directly for vector art, since logos are planar arrangements.

### Generative models over geometric graphs and vector structures
- **PolyGen.** Nash et al., ICML 2020. https://arxiv.org/abs/2002.10880 Autoregressive vertex transformer followed by a pointer-network face model. The template for "nodes first, then connectivity".
- **DeepSVG** (see §1). Hierarchical SVG VAE.
- **IconShop.** Wu et al., SIGGRAPH Asia 2023. https://arxiv.org/abs/2304.14400 Autoregressive transformer over tokenized SVG for text-to-icon; OmniSVG builds on its parameterization.
- **SketchGraphs.** Seff et al., 2020. https://arxiv.org/abs/2007.08506 15M CAD sketches as **geometric constraint graphs** (primitives as nodes, constraints such as coincident, tangent and parallel as edges), with autoregressive graph generation baselines.
- **Vitruvion.** Seff et al., ICLR 2022. https://arxiv.org/abs/2109.14124 Transformers generate primitives, then constraints (via pointers). Can be conditioned on raster images for **constraint-aware sketch inference from images**.
- **SkexGen.** Xu et al., ICML 2022. https://arxiv.org/abs/2207.04632 Disentangled codebooks for topology versus geometry in CAD sketch/extrude sequences.
- **House-GAN.** Nauata et al., ECCV 2020. https://arxiv.org/abs/2003.06988 A relational GAN with **graph-conditioned Conv-MPN** that generates room masks from a bubble diagram.
- **HouseDiffusion.** Shabani, Hosseini, Furukawa, CVPR 2023. https://arxiv.org/abs/2211.13287
  - **Method:** a transformer diffusion over **room/door corner coordinates**, with graph-constrained attention masks. It denoises both continuous noise and discrete (binary-encoded) final coordinates, which yields exact parallelism, orthogonality and shared corners. The discrete head activates for t < 32 of 1,000 steps.\[83\]\[84\]
  - **Results:** large gains over House-GAN++ on RPLAN; handles non-Manhattan layouts and exact corner counts.\[83\]

### How these apply to vector graphics as graphs
A logo can be represented as a **planar graph**. Nodes are anchor points or junctions, with attributes for position, corner/smooth type and tangent handles. Edges are Bézier segments, with attributes for curvature handles and stroke. Faces are fills, with attributes for color/gradient and z-order. Alternatively, it can be a **constraint graph** in the SketchGraphs style (tangent, symmetric, concentric).

From this:
- DiGress-style discrete diffusion can generate topology.
- HouseDiffusion-style mixed continuous/discrete coordinate denoising can snap anchors to exact alignments, which is critical for logos.
- PolyGen/Vitruvion-style two-stage generation (geometry, then connectivity/constraints) separates layout from detail.

This sidesteps the long-token problem of SVG-as-text LLMs that VectorArk identifies.

---

## Synthesis: promising directions combining these areas

1. **Detect-then-connect node fitting + classical fitting + differentiable polish.** Train a PolyWorld/HiSup-style head on rendered SVGs, where ground-truth anchors are free. It predicts corner/junction heatmaps, attraction fields and soft adjacency. Then:
   - feed the detected nodes as breakpoints into Inkvec's Schneider/Potrace-style fitter;
   - run a short DiffVG refinement with O&R's importance-based path reduction.

   This keeps VTracer's speed and determinism while fixing its weakest point, corner placement. It needs no LLM.
2. **Layered/amodal vectorization as Inkvec's "layers" mode.** Adopt the LayerPeeler/AmodalSVG/SemLayer pattern:
   - VLM or segmenter for occlusion order;
   - diffusion completion (Qwen-Image-Layered, pix2gestalt or Progressive Mixed-Context) to produce complete RGBA layers;
   - per-layer tracing;
   - geometric fallbacks: Euler-spiral/elastica contour completion (Kimia; Image Vectorization with Depth) when the generative fill is unreliable or too slow.

   Report path count, layer count, and LayerPeeler's path-semantics and irregularity metrics.
3. **Anime dataset pipeline.** Bootstrap amodal ground truth from Live2D/PSD rigs, as See-through does. Augment with synthetic overlaps (the SAMEO Amodal-LVIS / SemLayer-Completion recipe, using dual labels to avoid over-completion). Use Qwen-Image-Layered or See-through as a pseudo-labeler, with human review. Store each layer as RGBA plus its vectorized SVG, which builds a paired raster/layer/vector corpus that hardly exists today.
4. **Graph-generative text-to-vector.** Instead of (or alongside) SVG-token LLMs, generate a planar anchor graph with mixed discrete/continuous diffusion (HouseDiffusion + DiGress), conditioned on text. Supervise with a DiffVG render loss and SDS/VSD from a raster prior (VectorFusion/SVGDreamer), or distill from LayerTracer-style layered blueprints. VectorArk's evidence that a compact rounded-polygon vocabulary beats raw Bézier tokens supports this choice of a compact geometric representation for logos.
5. **Guarantees as a product feature.** Wrap any neural output in an error-bounded pass:
   - Imai–Iri or Potrace optimal polygon, then Plass–Stone/Schneider fitting with a Hausdorff tolerance;
   - Levien/Spiro-style G² smoothing for "designer-quality" curves.

   Learned vectorizers offer no such guarantees.

## Caveats
- Several 2026 items are preprints or not yet peer-reviewed: AmodalSVG, VectorArk, UniWorld-Design, and the Workflow-Aware decomposition paper. See-through's SIGGRAPH 2026 status comes from secondary sources. Treat their numbers as provisional.
- Metrics are not comparable across papers. Datasets (icons vs ImageNet vs stickers), path budgets and resolutions differ. StarVector shows MSE can rank methods opposite to perceptual metrics.
- Some figures come from secondary summaries rather than the papers' own tables: SuperSVG's runtimes, LayerPeeler's 617K-triplet dataset size, and RNGDet's and HAWP's exact sAP. Verify them against the PDFs before citing externally.
- Adobe Image Trace and VTracer have no peer-reviewed descriptions; claims about them come from comparisons in other papers.

## Sources

1. [(PDF) LayerTracer: Cognitive-Aligned Layered SVG Synthesis via Diffusion Transformer](https://www.researchgate.net/publication/388657987_LayerTracer_Cognitive-Aligned_Layered_SVG_Synthesis_via_Diffusion_Transformer)
2. [LayerPeeler: Autoregressive Peeling for Layer-wise Image Vectorization](https://arxiv.org/html/2505.23740)
3. [VectorArk: Learning Practical Image Vectorization with Rounded Polygon Representation](https://arxiv.org/html/2605.24398)
4. [(PDF) OmniSVG: A Unified Scalable Vector Graphics Generation Model](https://www.researchgate.net/publication/390601951_OmniSVG_A_Unified_Scalable_Vector_Graphics_Generation_Model)
5. [SuperSVG: Superpixel-Based Scalable Vector Graphics Synthesis \[Quick Review\]](https://liner.com/review/supersvg-superpixelbased-scalable-vector-graphics-synthesis)
6. [OmniSVG: A Unified Scalable Vector Graphics Generation Model](https://arxiv.org/html/2504.06263v3)
7. [LayerPeeler: Autoregressive Peeling for Layer-wise Image Vectorization](https://dl.acm.org/doi/10.1145/3757377.3763964)
8. [LayerPeeler: Autoregressive Peeling for Layer-wise Image Vectorization](https://arxiv.org/pdf/2505.23740)
9. [Image Vectorization with Depth: convexified shape layers with depth ordering](https://arxiv.org/pdf/2409.06648)
10. [Towards Layer-wise Image Vectorization](https://arxiv.org/pdf/2206.04655)
11. [(PDF) SuperSVG: Superpixel-based Scalable Vector Graphics Synthesis](https://www.researchgate.net/publication/381471089_SuperSVG_Superpixel-based_Scalable_Vector_Graphics_Synthesis)
12. [Optimize and Reduce: A Top-Down Approach for Image Vectorization](https://arxiv.org/pdf/2312.11334)
13. [Optimize & Reduce: A Top-Down Approach for Image Vectorization \[Quick Review\]](https://liner.com/review/optimize-reduce-topdown-approach-for-image-vectorization)
14. [Optimize & Reduce: A Top-Down Approach for Image Vectorization — Lacuna](https://lacuna.tiptreesystems.com/work/optimize-reduce-a-top-down-approach-for-image-vectorization/wrk_01e8aa06fc59fb8e699afc7a6596dbef)
15. [Segmentation-guided Layer-wise Image Vectorization with Gradient Fills](https://arxiv.org/pdf/2408.15741)
16. [Segmentation-Guided Layer-Wise Image Vectorization with Gradient Fills — Lacuna](https://lacuna.tiptreesystems.com/work/segmentation-guided-layer-wise-image-vectorization-with-gradient-fills/wrk_b1ff7c024ae5608bcc19eda171878df6)
17. [SuperSVG - CVPR 2024 Open Access Repository](https://openaccess.thecvf.com/content/CVPR2024/html/Hu_SuperSVG_Superpixel-based_Scalable_Vector_Graphics_Synthesis_CVPR_2024_paper.html)
18. [Figure 11 from SuperSVG: Superpixel-Based Scalable Vector Graphics Synthesis](https://www.semanticscholar.org/paper/SuperSVG:-Superpixel-Based-Scalable-Vector-Graphics-Hu-Yi/b88488a48b6ce66729f628024dc51f415f1c3960/figure/14)
19. [OmniSVG: A Unified Scalable Vector Graphics Generation Model Yiying Yang1,2∗](https://papers.nips.cc/paper_files/paper/2025/file/a510f05a574d4203ef3952973672fe2f-Paper-Conference.pdf)
20. [OmniSVG: A Unified Scalable Vector Graphics Generation Model](https://omnisvg.github.io/)
21. [StarVector: Generating Scalable Vector Graphics Code from Images and Text](https://arxiv.org/pdf/2312.11556)
22. [VectorArk: Learning Practical Image Vectorization with Rounded Polygon Representation](https://arxiv.org/html/2605.24398v1)
23. [LayerTracer: Cognitive-Aligned Layered SVG Synthesis via Diffusion Transformer](https://mlanthology.org/iccv/2025/song2025iccv-layertracer/)
24. [LayerTracer: Cognitive-Aligned Layered SVG Synthesis via Diffusion Transformer — Lacuna](https://lacuna.tiptreesystems.com/work/layertracer-cognitive-aligned-layered-svg-synthesis-via-diffusion-transformer/wrk_f1813eb226f595461e43d1d96d432842)
25. [\[2505.23740\] LayerPeeler: Autoregressive Peeling for Layer-wise Image Vectorization](https://arxiv.org/abs/2505.23740)
26. [\[Literature Review\] LayerPeeler: Autoregressive Peeling for Layer-wise Image Vectorization](https://www.themoonlight.io/en/review/layerpeeler-autoregressive-peeling-for-layer-wise-image-vectorization)
27. [LayerPeeler: Autoregressive Peeling for Layer-wise Image Vectorization](https://layerpeeler.github.io/)
28. [LayerPeeler: Autoregressive Peeling for Layer-wise Image Vectorization](https://dl.acm.org/doi/full/10.1145/3757377.3763964)
29. [Chat2SVG: Vector Graphics Generation with Large Language Models and](https://openaccess.thecvf.com/content/CVPR2025/papers/Wu_Chat2SVG_Vector_Graphics_Generation_with_Large_Language_Models_and_Image_CVPR_2025_paper.pdf)
30. [Text-to-Vector Generation with Neural Path Representation](https://arxiv.org/pdf/2405.10317)
31. [Keypoint-Driven Line Drawing Vectorization via PolyVector Flow](https://www.researchgate.net/publication/356953610_Keypoint-driven_line_drawing_vectorization_via_PolyVector_flow)
32. [GitHub - ivanpuhachov/line-drawing-vectorization-polyvector-flow: Code for "Keypoint-Driven Line Drawing Vectorization via PolyVector Flow" · GitHub](https://github.com/ivanpuhachov/line-drawing-vectorization-polyvector-flow)
33. [Deep Sketch Vectorization via Implicit Surface Extraction](https://cragl.cs.gmu.edu/sketchvector/)
34. [Deep Sketch Vectorization via Implicit Surface Extraction](<https://cragl.cs.gmu.edu/sketchvector/Deep%20Sketch%20Vectorization%20via%20Implicit%20Surface%20Extraction%20(Chuan%20Yan,%20Yong%20Li,%20Deepali%20Aneja,%20Matthew%20Fisher,%20Edgar%20Simo-Serra,%20Yotam%20Gingold%202024%20SIGGRAPH).pdf>)
35. [Efficient Interactive Annotation of Segmentation Datasets with Polygon-RNN++](https://arxiv.org/abs/1803.09693)
36. <https://arxiv.org/pdf/1903.06874>
37. [Topological Map Extraction from Overhead Images](https://arxiv.org/abs/1812.01497)
38. [PolyWorld: Polygonal Building Extraction with Graph Neural Networks in Satellite Images](https://arxiv.org/pdf/2111.15491)
39. [Global Collinearity-aware Polygonizer for Polygonal Building Mapping in Remote Sensing](https://arxiv.org/html/2505.01385v1)
40. [HiSup: Accurate polygonal mapping of buildings in satellite imagery with hierarchical supervision - ScienceDirect](https://www.sciencedirect.com/science/article/pii/S0924271623000667)
41. [Closing the geometry gap in building footprint extraction: our first look at HiSup - Spyrosoft](https://spyro-soft.com/blog/geospatial/closing-the-geometry-gap-in-building-footprint-extraction-our-first-look-at-hisup)
42. [RoIPoly: Vectorized building outline extraction using vertex and logit embeddings - ScienceDirect](https://www.sciencedirect.com/science/article/pii/S0924271625001364)
43. [Global Collinearity-aware Polygonizer for Polygonal Building Mapping in Remote Sensing](https://arxiv.org/pdf/2505.01385)
44. [HiSup: Accurate polygonal mapping of buildings in satellite imagery with hierarchical supervision](https://www.researchgate.net/publication/369707202_HiSup_Accurate_polygonal_mapping_of_buildings_in_satellite_imagery_with_hierarchical_supervision)
45. [RoadTracer: Automatic Extraction of Road Networks from Aerial Images](https://arxiv.org/abs/1802.03680)
46. <https://arxiv.org/pdf/2007.09547v1>
47. <https://arxiv.org/pdf/2202.07824v2>
48. <https://arxiv.org/pdf/1905.03246v3>
49. <https://arxiv.org/pdf/2003.01663v1>
50. <https://arxiv.org/pdf/2302.07387v2>
51. [LayerD: Decomposing Raster Graphic Designs into Layers](https://arxiv.org/pdf/2509.25134)
52. [A Unified and Controllable Framework for Layered Image Generation with Visual Effects](https://arxiv.org/html/2601.15507)
53. [mulan-dataset/v1.0 · Datasets at Hugging Face](https://huggingface.co/datasets/mulan-dataset/v1.0)
54. [MULAN: A Multi Layer Annotated Dataset for Controllable Text-to-Image Generation](https://arxiv.org/pdf/2404.02790)
55. [From Inpainting to Layer Decomposition: Repurposing Generative Inpainting Models for Image Layer Decomposition](https://arxiv.org/pdf/2511.20996)
56. [Generative Image Layer Decomposition with Visual Effects](https://openaccess.thecvf.com/content/CVPR2025/papers/Yang_Generative_Image_Layer_Decomposition_with_Visual_Effects_CVPR_2025_paper.pdf)
57. [UniWorld-Design: From Pixel Generation to Layer-Native Design](https://arxiv.org/pdf/2608.03971)
58. [Workflow-Aware Structured Layer Decomposition for Illustration Production](https://arxiv.org/pdf/2603.14925)
59. [Qwen-Image-Layered: Towards Inherent Editability via Layer Decomposition](https://hyper.ai/en/papers/2512.15603)
60. [AmodalSVG: Amodal Image Vectorization via Semantic Layer Peeling](https://arxiv.org/html/2604.10940)
61. [GitHub - QwenLM/Qwen-Image-Layered: Qwen-Image-Layered: Layered Decomposition for Inherent Editablity · GitHub](https://github.com/QwenLM/Qwen-Image-Layered)
62. [see-through-anime-layer-decomposition](https://lobehub.com/skills/aradotso-trending-skills-see-through-anime-layer-decomposition)
63. [See-through: Single-image Layer Decomposition for Anime Characters](https://www.alphaxiv.org/abs/2602.03749)
64. [\[2602.03749\] See-through: Single-image Layer Decomposition for Anime Characters](https://arxiv.org/abs/2602.03749)
65. [\[2401.14398\] pix2gestalt: Amodal Segmentation by Synthesizing Wholes](https://arxiv.org/abs/2401.14398)
66. [\[Quick Review\] pix2gestalt: Amodal Segmentation by Synthesizing Wholes](https://liner.com/review/pix2gestalt-amodal-segmentation-by-synthesizing-wholes)
67. [GitHub - k8xu/amodal: Official code for "Amodal Completion via Progressive Mixed Context Diffusion" \[CVPR 2024 Highlight\] · GitHub](https://github.com/k8xu/amodal)
68. [CVPR Poster Amodal Completion via Progressive Mixed Context Diffusion](https://cvpr.thecvf.com/virtual/2024/poster/31293)
69. [Amodal Completion via Progressive Mixed Context Diffusion](https://openaccess.thecvf.com/content/CVPR2024/supplemental/Xu_Amodal_Completion_via_CVPR_2024_supplemental.pdf)
70. [Amodal Completion via Progressive Mixed Context Diffusion Katherine Xu1](https://openaccess.thecvf.com/content/CVPR2024/papers/Xu_Amodal_Completion_via_Progressive_Mixed_Context_Diffusion_CVPR_2024_paper.pdf)
71. [Segment Anything, Even Occluded Wei-En Tai1∗ Yu-Lin Shih1∗ Cheng Sun2](https://openaccess.thecvf.com/content/CVPR2025/papers/Tai_Segment_Anything_Even_Occluded_CVPR_2025_paper.pdf)
72. [Segment Anything, Even Occluded](https://weient.github.io/sameo.github.io/)
73. [\[Paper Note\] Segment Anything, Even Occluded](https://en.papernotes.org/CVPR2025/autonomous_driving/segment_anything_even_occluded/)
74. [Tuning-Free Amodal Segmentation via the Occlusion-Free Bias of Inpainting Models](https://arxiv.org/pdf/2503.18947)
75. [GitHub - saraao/amodal: \[CVPR 2025\] Open-World Amodal Appearance Completion · GitHub](https://github.com/saraao/amodal)
76. [Generative Omnimatte: Learning to Decompose Video into Layers Yao-Chih Lee1,2,∗](https://openaccess.thecvf.com/content/CVPR2025/papers/Lee_Generative_Omnimatte_Learning_to_Decompose_Video_into_Layers_CVPR_2025_paper.pdf)
77. [(PDF) AmodalSVG: Amodal Image Vectorization via Semantic Layer Peeling](https://www.researchgate.net/publication/403790357_AmodalSVG_Amodal_Image_Vectorization_via_Semantic_Layer_Peeling)
78. [AmodalSVG: Amodal Image Vectorization via Semantic Layer Peeling — Lacuna](https://lacuna.tiptreesystems.com/work/amodalsvg-amodal-image-vectorization-via-semantic-layer)
79. [SemLayer: Semantic-aware Generative Segmentation and Layer Construction](https://openaccess.thecvf.com/content/CVPR2026/papers/Xu_SemLayer_Semantic-aware_Generative_Segmentation_and_Layer_Construction_for_Abstract_Icons_CVPR_2026_paper.pdf)
80. [SemLayer: Semantic-aware Generative Segmentation and Layer Construction for Abstract Icons](https://www.alphaxiv.org/abs/2603.24039)
81. [(PDF) DiGress: Discrete Denoising diffusion for graph generation](https://www.researchgate.net/publication/364027406_DiGress_Discrete_Denoising_diffusion_for_graph_generation)
82. [Pard: Permutation-Invariant Autoregressive Diffusion for Graph Generation](https://arxiv.org/pdf/2402.03687)
83. [\[2211.13287\] HouseDiffusion: Vector Floorplan Generation via a Diffusion Model with Discrete and Continuous Denoising](https://arxiv.org/abs/2211.13287)
84. [HouseDiffusion: Vector Floorplan Generation via a Diffusion Model](https://arxiv.org/pdf/2211.13287)

## Inkvec experiment notes

[14–15 November 2026: layer-ordering and peel experiments, including the 100-example gallery](inkvec-peeling-research-notes.md).
