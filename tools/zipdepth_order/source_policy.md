# Source Data, Provenance, and Licensing Policy (`zipdepth_order`)

**Project:** LogoLabs / Inkvec Layer Ordering (`Illustrator's Depth -> ZipDepth`)  
**Date:** 13 November 2026  
**Cluster:** EuroHPC Arrhenius (`ehpc-aif-2026pg01-907-gpu`, 4× NVIDIA GH200 120GB per node)

---

## 1. Repository & Checkpoint Provenance

| Component | Repository / Path | Revision / Commit | Checkpoint File | SHA-256 Hash | License |
|---|---|---|---|---|---|
| **Teacher (`Illustrator's Depth`)** | `https://github.com/nissmar/illustrators_depth.git` | `d73b30c7def04666094cce46f6de12dc5f306adb` | `id_model.ckpt` | `bfe4bb6ff6709943c26c5eefeb3b5c892d14fe0c0be7bcf45481e225bc728fbd` | **Adobe Research License** (Non-commercial research only) |
| **Teacher Backbone (`ml-depth-pro`)** | `https://github.com/apple/ml-depth-pro.git` | `9efe5c1def37a26c5367a71df664b18e1306c708` | *(embedded in `id_model.ckpt`)* | *(embedded in `id_model.ckpt`)* | Apple Sample Code License |
| **Student (`ZipDepth` GPU)** | `https://github.com/fabiotosi92/ZipDepth.git` | `91f3fd21e131641f51e8035736d1958350180e3a` (`v1.0` / `eccv2026`) | `zipdepth_base.pth` | `a55910bb0b99c8c5e641cb9206e810b269690ad94e8a2ef08c827c4679391a65` | **MIT License** |
| **Student (`ZipDepth` Mobile/NPU)** | `https://github.com/fabiotosi92/ZipDepth.git` | `91f3fd21e131641f51e8035736d1958350180e3a` (`v1.0` / `eccv2026`) | `zipdepth_base_npu.pth` | `627c04fda584133ead4310074884a4a037061b4c01ba86e73e492ea30fab570d` | **MIT License** |
| **SVG Renderer** | `CairoSVG` 2.9.1 / `cairocffi` 1.7.1 + `lxml` 6.1.3 | `render_labels.py v1.0.0` | N/A | N/A | LGPL-3.0 / BSD |

---

## 2. Route Separation Policy (Teacher-Distilled vs. Teacher-Free)

1. **Teacher-Free Route (`Run A: svg_only`)**:
   - Uses **only** independently implemented SVG rendering (`render_labels.py`) and partial-order graph extraction (`build_order_graph.py`) on licensed SVG datasets.
   - Initializes from `ZipDepth` (MIT License) or random weights.
   - **Never** loads `id_model.ckpt`, `teacher_score` caches, or any code from `external/illustrators_depth`.
   - Suitable for downstream commercial evaluation subject to source SVG dataset and student weight provenance.

2. **Teacher-Distilled Route (`Run B: teacher_only`, `Run C: hybrid`, `Run D: hybrid_nogate`)**:
   - Uses cached float predictions generated offline by frozen `IllustratorsDepthModel` (`cache_teacher.py`).
   - Strictly governed by the **Adobe Research License** (non-commercial research and academic benchmarking only). Do not deploy Run B/C/D checkpoints in commercial products without explicit commercial authorization from Adobe.

---

## 3. SVG Corpus Inventory on EuroHPC Arrhenius

All datasets reside in `/nobackup/proj/disk/ehpc-aif-2026pg01-907/shared/`:

| Dataset | Filtered Multi-Element (`kept`) | Filtered Single/Null (`null`) | Raw Parquet Total | Domain |
|---|---:|---:|---:|---|
| `svg-stack` | 1,055,136 | 223,817 | 2,283,873 | General vector icons, logos, badges, illustrations |
| `svg-diagrams` | 162,359 | 9,037 | 182,618 | Technical diagrams, flowcharts, layered schematics |
| `svg-icons` | 81,314 | 8,062 | 89,376 | UI and vector icons |
| `svg-emoji` | 9,349 | 680 | 10,043 | Multi-layer color emojis (Noto, Twemoji, OpenMoji) |
| `FIGR-SVG` | — | 35,892 | 1,331,707 | Monochromatic logo/icon silhouettes |
| `corpus_svg` (Target Bench) | 1,591 | — | 1,591 | Curated benchmark across 8 families (`noto-emoji`, `twemoji`, `fluent-emoji`, `openmoji`, `material-icons`, `lucide`, `simple-icons`, `synthetic`) |
| **Total SVGs** | **1,309,749** | **277,488** | **3,899,210** | Full SVG corpus |
| `webdataset/shards` | 112,000 (RGBA 1024px) | — | 112,000 | Raster logo screenshots (unlabeled raster domain) |

---

## 4. Leakage-Safe Family Grouping and Split Assignment

To prevent data leakage across recolorings, template variants, duplicates, and peeled intermediate states:

1. **Canonical `family_id` Derivation**:
   - Filename stems are stripped of variant suffixes, numeric size suffixes, skin-tone/color modifiers (e.g., `_1f3fb`..`_1f3ff`), and peel-depth suffixes.
   - Structural geometry hash (`structural_hash`) is computed over normalized tag sequence and quantized bounding coordinates ignoring `fill`/`stroke` color values, so recolored duplicates map to the same `family_id`.
2. **Deterministic Hash Split by `family_id`**:
   - `SHA256(family_id) mod 100`:
     - `0..79` → `train` (80%)
     - `80..89` → `val` (10%)
     - `90..99` → `test` (10%)
   - All render variants (`render_seed = 0..3`) and all peeled states (`peel_depth = 1..P`) of a source SVG inherit its `family_id` and `split`.
   - A frozen target-domain evaluation set of `>= 500` multi-layer SVGs (`test_target500`) is locked before training and never used for hyperparameter tuning.
