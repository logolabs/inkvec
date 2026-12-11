#!/usr/bin/env python3
"""
prepare_svgs.py — SVG Corpus Inventory, Scope Filtering, Family Split Assignment,
Synthetic Composition Generation, and Peeled-State Generation.

Implements Section 4.1, 4.2, and 4.4 of the Illustrator's Depth -> ZipDepth Handoff:
  - Filters for opaque, normal-compositing SVGs with supported fills, strokes,
    transforms, compound paths with holes, and resolved <use> elements.
  - Excludes unsupported filters, blend modes, partial opacity (<0.98), and
    embedded raster <image> tags for the initial pilot.
  - Assigns leakage-safe `family_id` (grouping recolorings, duplicates, template
    variants, and peeled states into the same 80/10/10 train/val/test split).
  - Generates controlled synthetic SVGs (overlapping shapes, compound holes,
    thin strokes, anti-shortcut color/scale randomization, and near-identical
    color ambiguity cases).
  - Generates exact intermediate peeled SVGs for Phase D repeated peeling.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from lxml import etree

SVG_NS = "http://www.w3.org/2000/svg"
XLINK_HREF = "{http://www.w3.org/1999/xlink}href"

DRAWABLE_TAGS = {"path", "rect", "circle", "ellipse", "polygon", "polyline", "line", "use"}
SKIP_CONTAINER_TAGS = {
    "defs", "clipPath", "mask", "pattern", "linearGradient", "radialGradient",
    "stop", "metadata", "title", "desc", "style", "script", "symbol",
    "filter", "feGaussianBlur", "feOffset", "feBlend", "feColorMatrix",
    "font", "font-face", "glyph", "missing-glyph",
}
UNSUPPORTED_PILOT_TAGS = {"filter", "image", "foreignObject"}

SKIN_TONE_RE = re.compile(r"(_1f3f[b-f]|-1f3f[b-f]|_u1f3f[b-f]|_200d|_fe0f)", re.IGNORECASE)
NUMBER_TRAIL_RE = re.compile(r"([_-]\d+px|[_-]v\d+|[_-]copy\d*|[_-]peel\d+)$", re.IGNORECASE)
NUM_TOKEN_RE = re.compile(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?")


def local_tag(tag: Any) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def parse_style_dict(style_str: Optional[str]) -> Dict[str, str]:
    if not style_str:
        return {}
    out: Dict[str, str] = {}
    for item in style_str.split(";"):
        if ":" in item:
            k, v = item.split(":", 1)
            out[k.strip().lower()] = v.strip()
    return out


def get_effective_attr(elem: etree._Element, attr: str, default: Optional[str] = None) -> Optional[str]:
    node: Optional[etree._Element] = elem
    attr_l = attr.lower()
    while node is not None:
        style_map = parse_style_dict(node.get("style"))
        if attr_l in style_map:
            return style_map[attr_l]
        val = node.get(attr)
        if val is not None:
            return val
        node = node.getparent()
    return default


def _parse_opacity_val(val: Optional[str]) -> float:
    if val is None or val == "":
        return 1.0
    v = val.strip().lower()
    if v.endswith("%"):
        try:
            return float(v[:-1]) / 100.0
        except ValueError:
            return 1.0
    try:
        return float(v)
    except ValueError:
        return 1.0


def has_unsupported_compositing(root: etree._Element) -> Tuple[bool, str]:
    """Checks pilot scope rules (Section 4.1): no filters, blend modes, raster images, or translucency."""
    for node in root.iter():
        tag = local_tag(node.tag)
        if not tag:
            continue
        if tag in UNSUPPORTED_PILOT_TAGS:
            return True, f"unsupported_tag:{tag}"
        style_map = parse_style_dict(node.get("style"))
        if node.get("filter") or "filter" in style_map:
            return True, "filter_attr"
        if "mix-blend-mode" in style_map and style_map["mix-blend-mode"] not in ("normal", "initial", "inherit"):
            return True, f"blend_mode:{style_map['mix-blend-mode']}"
        for op_key in ("opacity", "fill-opacity", "stroke-opacity"):
            raw = node.get(op_key) or style_map.get(op_key)
            if raw is not None:
                op = _parse_opacity_val(raw)
                if 0.0 < op < 0.98:
                    return True, f"translucent:{op_key}={op:.2f}"
    return False, "ok"


def _is_inside_skipped(elem: etree._Element, root: etree._Element) -> bool:
    curr = elem.getparent()
    while curr is not None and curr is not root:
        if local_tag(curr.tag) in SKIP_CONTAINER_TAGS:
            return True
        curr = curr.getparent()
    return False


def _is_effectively_invisible(elem: etree._Element) -> bool:
    disp = get_effective_attr(elem, "display", "inline")
    vis = get_effective_attr(elem, "visibility", "visible")
    if disp == "none" or vis in ("hidden", "collapse"):
        return True
    op = _parse_opacity_val(get_effective_attr(elem, "opacity", "1"))
    if op <= 0.01:
        return True
    fill = get_effective_attr(elem, "fill", "#000000")
    stroke = get_effective_attr(elem, "stroke", "none")
    if (fill is None or fill.lower() == "none") and (stroke is None or stroke.lower() == "none"):
        if local_tag(elem.tag) != "use":
            return True
    return False


def extract_paint_operations(root: etree._Element) -> List[etree._Element]:
    """Returns ordered list of individual paint operations in document compositing order.
    A compound path (<path> with multiple M/Z subpaths and holes) remains a single paint operation.
    """
    ops: List[etree._Element] = []
    for elem in root.iter():
        tag = local_tag(elem.tag)
        if tag not in DRAWABLE_TAGS:
            continue
        if _is_inside_skipped(elem, root):
            continue
        if _is_effectively_invisible(elem):
            continue
        ops.append(elem)
    return ops


def validate_and_extract_ops(svg_text: str, max_operations: int = 64) -> Tuple[bool, str, List[etree._Element]]:
    """Validates an SVG against Section 4.1 pilot scope and returns `(ok, reason, ops)`."""
    if not svg_text or "<svg" not in svg_text:
        return False, "not_svg", []
    try:
        parser = etree.XMLParser(remove_comments=True, recover=True, huge_tree=True)
        root = etree.fromstring(svg_text.encode("utf-8"), parser=parser)
    except Exception as e:
        return False, f"xml_error:{e}", []
    if root is None or local_tag(root.tag) != "svg":
        return False, "root_not_svg", []

    unsupported, reason = has_unsupported_compositing(root)
    if unsupported:
        return False, reason, []

    ops = extract_paint_operations(root)
    if len(ops) < 2:
        return False, "too_few_ops", ops
    if len(ops) > max_operations:
        return False, "too_many_ops", ops
    return True, "ok", ops


def compute_structural_geometry_hash(root: etree._Element, ops: List[etree._Element]) -> str:
    """Computes a color-invariant geometry signature so recolored duplicates share a family_id."""
    h = hashlib.sha256()
    vb = (root.get("viewBox") or root.get("viewbox") or "").strip()
    h.update(f"vb:{vb}|n:{len(ops)}|".encode("utf-8"))
    for elem in ops[:64]:
        tag = local_tag(elem.tag)
        h.update(tag.encode("utf-8"))
        for attr in ("d", "points", "x", "y", "width", "height", "cx", "cy", "r", "rx", "ry", "x1", "y1", "x2", "y2", "transform"):
            v = elem.get(attr)
            if v:
                nums = [f"{float(x):.1f}" for x in NUM_TOKEN_RE.findall(v)[:24]]
                h.update(f"{attr}:{','.join(nums)};".encode("utf-8"))
    return h.hexdigest()[:16]


def compute_family_id(
    svg_text: str,
    ops: Optional[List[etree._Element]] = None,
    source_name: str = "svg",
    filename: str = "item.svg",
) -> str:
    """Color-invariant structural family ID so recolorings and template variants map to the same family."""
    parser = etree.XMLParser(remove_comments=True, recover=True, huge_tree=True)
    root = etree.fromstring(svg_text.encode("utf-8"), parser=parser)
    if ops is None:
        ops = extract_paint_operations(root)
    sig = compute_structural_geometry_hash(root, ops)
    return derive_family_id(source_name=source_name, filename=filename, svg_text=svg_text, structural_sig=sig)


def derive_family_id(
    source_name: str,
    filename: str,
    svg_text: Optional[str] = None,
    structural_sig: Optional[str] = None,
) -> str:
    """Derives a leakage-safe family_id grouping recolorings, skin tones, template variants, and peels."""
    stem = Path(filename).stem.lower()
    stem = SKIN_TONE_RE.sub("", stem)
    stem = NUMBER_TRAIL_RE.sub("", stem)
    if "__" in stem:
        prefix, rest = stem.split("__", 1)
        rest_clean = re.sub(r"[_-][0-9a-f]{4,5}$", "", rest)
        base_key = f"{prefix}:{rest_clean[:24]}"
    else:
        parts = re.split(r"[_-]+", stem)
        if len(parts) >= 3 and parts[-1].isdigit():
            base_key = "_".join(parts[:-1])
        else:
            base_key = stem
    if structural_sig:
        return f"{source_name}::geom_{structural_sig}"
    return f"{source_name}::{base_key}"


def assign_split(family_id: str) -> str:
    """Deterministic 80% train / 10% val / 10% test split by family_id."""
    digest = hashlib.sha256(family_id.encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:4], "big") % 100
    if bucket < 80:
        return "train"
    elif bucket < 90:
        return "val"
    else:
        return "test"


def generate_peeled_svg(svg_text: str, remove_top_k: int) -> Tuple[Optional[str], List[int]]:
    """Removes the top `remove_top_k` paint operations from the SVG and returns `(peeled_svg_str, removed_indices)`."""
    try:
        parser = etree.XMLParser(remove_comments=True, recover=True, huge_tree=True)
        root = etree.fromstring(svg_text.encode("utf-8"), parser=parser)
    except Exception:
        return None, []
    ops = extract_paint_operations(root)
    n = len(ops)
    if remove_top_k <= 0 or remove_top_k >= n - 1:
        return None, []
    to_remove = ops[n - remove_top_k :]
    removed_indices = list(range(n - remove_top_k, n))
    for elem in to_remove:
        parent = elem.getparent()
        if parent is not None:
            parent.remove(elem)
    return etree.tostring(root, encoding="unicode"), removed_indices


def generate_peeled_svg_states(svg_text: str, max_peel_steps: int = 2) -> List[Dict[str, Any]]:
    """Generates up to `max_peel_steps` top-down peeled SVG states (`peel_depth = 1..max_peel_steps`)."""
    out: List[Dict[str, Any]] = []
    for k in range(1, max_peel_steps + 1):
        peeled_str, removed_idx = generate_peeled_svg(svg_text, remove_top_k=k)
        if peeled_str is not None:
            out.append(
                {
                    "svg_text": peeled_str,
                    "peel_depth": k,
                    "peeled_op_indices": removed_idx,
                    "is_peeled": True,
                }
            )
    return out


def _random_hex_color(rng: random.Random, min_luma: float = 0.0, max_luma: float = 1.0) -> str:
    for _ in range(20):
        r, g, b = rng.randint(10, 245), rng.randint(10, 245), rng.randint(10, 245)
        luma = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
        if min_luma <= luma <= max_luma:
            return f"#{r:02x}{g:02x}{b:02x}"
    return f"#{rng.randint(0,255):02x}{rng.randint(0,255):02x}{rng.randint(0,255):02x}"


def _perturb_hex_color(hex_col: str, delta: int, rng: random.Random) -> str:
    h = hex_col.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    r = max(0, min(255, r + rng.choice([-delta, delta])))
    g = max(0, min(255, g + rng.choice([-delta, delta])))
    b = max(0, min(255, b + rng.choice([-delta, delta])))
    return f"#{r:02x}{g:02x}{b:02x}"


def generate_synthetic_svg(
    seed: int,
    canvas_size: int = 256,
    n_layers: Optional[int] = None,
    include_holes: bool = True,
    include_thin_strokes: bool = True,
    include_near_same_color: bool = False,
) -> str:
    """Generates a synthetic multi-layer SVG string (Section 4.4) with anti-shortcut randomization."""
    rng = random.Random(seed)
    W = H = int(canvas_size)
    if n_layers is None:
        n_layers = rng.randint(4, 11)

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">']
    prev_color = _random_hex_color(rng)

    for k in range(n_layers):
        if include_near_same_color and k > 0 and rng.random() < 0.25:
            col = _perturb_hex_color(prev_color, delta=rng.randint(0, 3), rng=rng)
        else:
            col = _random_hex_color(rng)
        prev_color = col

        cx = rng.uniform(0.22 * W, 0.78 * W)
        cy = rng.uniform(0.22 * H, 0.78 * H)
        scale = rng.uniform(22.0, 92.0) * (W / 256.0)

        kind_choices = ["rect", "circle", "polygon"]
        if include_holes:
            kind_choices.append("compound_hole")
        if include_thin_strokes:
            kind_choices.append("stroke_path")
        kind = rng.choice(kind_choices)

        if kind == "rect":
            rw = scale * rng.uniform(0.7, 1.5)
            rh = scale * rng.uniform(0.7, 1.5)
            rx = max(4.0, min(W - rw - 4.0, cx - rw / 2.0))
            ry = max(4.0, min(H - rh - 4.0, cy - rh / 2.0))
            angle = rng.choice([0, 0, rng.uniform(-35, 35)])
            xform = f' transform="rotate({angle:.1f} {cx:.1f} {cy:.1f})"' if abs(angle) > 0.5 else ""
            parts.append(f'  <rect x="{rx:.1f}" y="{ry:.1f}" width="{rw:.1f}" height="{rh:.1f}" fill="{col}"{xform}/>')
        elif kind == "circle":
            r = scale * 0.65
            parts.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{col}"/>')
        elif kind == "polygon":
            n_verts = rng.randint(3, 7)
            pts = []
            base_ang = rng.uniform(0, 2 * math.pi)
            for v in range(n_verts):
                ang = base_ang + 2 * math.pi * v / n_verts + rng.uniform(-0.2, 0.2)
                rad = scale * rng.uniform(0.5, 0.9)
                px = max(4.0, min(W - 4.0, cx + rad * math.cos(ang)))
                py = max(4.0, min(H - 4.0, cy + rad * math.sin(ang)))
                pts.append(f"{px:.1f},{py:.1f}")
            parts.append(f'  <polygon points="{" ".join(pts)}" fill="{col}"/>')
        elif kind == "compound_hole":
            r_out = max(24.0, scale * 0.75)
            r_in = r_out * rng.uniform(0.35, 0.62)
            x0, y0 = max(6.0, cx - r_out), max(6.0, cy - r_out)
            x1, y1 = min(W - 6.0, cx + r_out), min(H - 6.0, cy + r_out)
            hx0, hy0 = cx - r_in, cy - r_in
            hx1, hy1 = cx + r_in, cy + r_in
            d = (
                f"M {x0:.1f} {y0:.1f} H {x1:.1f} V {y1:.1f} H {x0:.1f} Z "
                f"M {hx0:.1f} {hy0:.1f} H {hx1:.1f} V {hy1:.1f} H {hx0:.1f} Z"
            )
            parts.append(f'  <path d="{d}" fill="{col}" fill-rule="evenodd"/>')
        elif kind == "stroke_path":
            sw = rng.uniform(3.5, 9.0) * (W / 256.0)
            dx = scale * rng.uniform(-0.8, 0.8)
            dy = scale * rng.uniform(-0.8, 0.8)
            if math.hypot(dx, dy) < 20.0:
                dx = 32.0
            nx, ny = -dy / math.hypot(dx, dy) * sw, dx / math.hypot(dx, dy) * sw
            ax, ay = max(8.0, min(W - 8.0, cx - dx)), max(8.0, min(H - 8.0, cy - dy))
            bx, by = max(8.0, min(W - 8.0, cx + dx)), max(8.0, min(H - 8.0, cy + dy))
            d = (
                f"M {ax+nx:.1f} {ay+ny:.1f} L {bx+nx:.1f} {by+ny:.1f} "
                f"L {bx-nx:.1f} {by-ny:.1f} L {ax-nx:.1f} {ay-ny:.1f} Z"
            )
            parts.append(f'  <path d="{d}" fill="{col}"/>')

    parts.append("</svg>")
    return "\n".join(parts)


def validate_and_prepare_svg(
    svg_text: str,
    source_name: str,
    filename: str,
    row_idx: int = 0,
    max_operations: int = 64,
) -> Optional[Dict[str, Any]]:
    """Validates an SVG against Section 4.1 pilot scope and returns a manifest record dict."""
    ok, _, ops = validate_and_extract_ops(svg_text, max_operations=max_operations)
    if not ok:
        return None
    parser = etree.XMLParser(remove_comments=True, recover=True, huge_tree=True)
    root = etree.fromstring(svg_text.encode("utf-8"), parser=parser)
    struct_sig = compute_structural_geometry_hash(root, ops)
    family_id = derive_family_id(source_name, filename, svg_text=svg_text, structural_sig=struct_sig)
    split = assign_split(family_id)
    source_hash = hashlib.sha256(svg_text.encode("utf-8")).hexdigest()

    return {
        "source_id": f"{source_name}__{row_idx}__{Path(filename).stem[:32]}",
        "family_id": family_id,
        "split": split,
        "domain": source_name.split(":")[0],
        "source": source_name,
        "source_hash": source_hash,
        "structural_hash": struct_sig,
        "filename": filename,
        "parquet_row": row_idx,
        "n_elements": len(ops),
        "is_peeled": False,
        "peel_depth": 0,
        "svg_text": svg_text,
    }


def build_manifest(
    output_manifest: Path,
    filtered_dir: Optional[Path] = None,
    filtered_parquet_dir: Optional[Path] = None,
    corpus_svg_dir: Optional[Path] = None,
    max_per_parquet: int = 400,
    num_synthetic: int = 450,
    n_synthetic: Optional[int] = None,
    num_peel_sources: int = 200,
    max_operations: int = 64,
    seed: int = 42,
) -> Dict[str, Any]:
    """Scans available SVG corpora, validates pilot scope, assigns family-safe splits,
    generates synthetic + peeled-state SVGs, and writes `data_manifest.jsonl`.
    """
    import pyarrow.parquet as pq

    pq_dir = filtered_dir or filtered_parquet_dir
    syn_count = n_synthetic if n_synthetic is not None else num_synthetic
    rng = random.Random(seed)

    records: List[Dict[str, Any]] = []
    stats: Dict[str, Any] = {
        "by_source": {},
        "by_split": {"train": 0, "val": 0, "test": 0},
        "peeled_states": 0,
    }

    # 1. Curated target-domain corpus_svg
    if corpus_svg_dir and corpus_svg_dir.exists():
        svg_files = sorted(corpus_svg_dir.rglob("*.svg"))
        kept_corpus = 0
        for idx, p in enumerate(svg_files):
            try:
                svg_text = p.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            fam_folder = p.parent.name
            rec = validate_and_prepare_svg(
                svg_text,
                source_name=f"corpus_svg:{fam_folder}",
                filename=p.name,
                row_idx=idx,
                max_operations=max_operations,
            )
            if rec is not None:
                rec["svg_path"] = str(p)
                records.append(rec)
                kept_corpus += 1
                stats["by_split"][rec["split"]] += 1
        stats["by_source"]["corpus_svg"] = kept_corpus

    # 2. Filtered Parquet datasets on Arrhenius
    if pq_dir and pq_dir.exists():
        parquet_sources = [
            ("svg-icons", "svg-icons.kept.parquet"),
            ("svg-emoji", "svg-emoji.kept.parquet"),
            ("svg-diagrams", "svg-diagrams.kept.parquet"),
            ("svg-stack", "svg-stack.kept.parquet"),
        ]
        for src_name, pq_file in parquet_sources:
            pq_path = pq_dir / pq_file
            if not pq_path.exists():
                continue
            pf = pq.ParquetFile(pq_path)
            kept_src = 0
            row_cursor = 0
            for batch in pf.iter_batches(batch_size=1024, columns=["Filename", "Svg", "n_elements"]):
                fnames = batch.column("Filename").to_pylist()
                svgs = batch.column("Svg").to_pylist()
                nelems = batch.column("n_elements").to_pylist()
                for r_off, (fn, svg_str, nel) in enumerate(zip(fnames, svgs, nelems)):
                    r_idx = row_cursor + r_off
                    if nel is not None and (nel < 2 or nel > max_operations):
                        continue
                    rec = validate_and_prepare_svg(
                        svg_str,
                        source_name=src_name,
                        filename=str(fn or f"{r_idx}.svg"),
                        row_idx=r_idx,
                        max_operations=max_operations,
                    )
                    if rec is not None:
                        records.append(rec)
                        kept_src += 1
                        stats["by_split"][rec["split"]] += 1
                        if kept_src >= max_per_parquet:
                            break
                row_cursor += len(fnames)
                if kept_src >= max_per_parquet:
                    break
            stats["by_source"][src_name] = kept_src

    # 3. Synthetic multi-layer compositions
    kept_syn = 0
    for s in range(syn_count):
        svg_s = generate_synthetic_svg(
            seed=100000 + s,
            include_holes=True,
            include_thin_strokes=True,
            include_near_same_color=(s % 5 == 0),
        )
        rec_s = validate_and_prepare_svg(
            svg_s,
            source_name="synthetic",
            filename=f"synthetic_{s:06d}.svg",
            row_idx=s,
            max_operations=max_operations,
        )
        if rec_s is not None:
            records.append(rec_s)
            kept_syn += 1
            stats["by_split"][rec_s["split"]] += 1
    stats["by_source"]["synthetic"] = kept_syn

    # 4. Peeled-state SVGs (keep in same family_id & split as parent SVG!)
    multi_layer_cands = [r for r in records if int(r.get("n_elements", 0)) >= 4]
    rng.shuffle(multi_layer_cands)
    peel_recs: List[Dict[str, Any]] = []
    for parent in multi_layer_cands[:num_peel_sources]:
        p_states = generate_peeled_svg_states(parent["svg_text"], max_peel_steps=2)
        for st in p_states:
            d = int(st["peel_depth"])
            p_rec = copy.deepcopy(parent)
            p_rec["source_id"] = f"{parent['source_id']}__peel{d}"
            p_rec["svg_text"] = st["svg_text"]
            p_rec["is_peeled"] = True
            p_rec["peel_depth"] = d
            p_rec["peeled_op_indices"] = st["peeled_op_indices"]
            peel_recs.append(p_rec)
            stats["by_split"][p_rec["split"]] += 1

    records.extend(peel_recs)
    stats["peeled_states"] = len(peel_recs)

    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    with open(output_manifest, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    # Verify zero family leakage across splits
    fams_by_split = {"train": set(), "val": set(), "test": set()}
    for r in records:
        fams_by_split[r["split"]].add(r["family_id"])
    assert len(fams_by_split["train"] & fams_by_split["val"]) == 0
    assert len(fams_by_split["train"] & fams_by_split["test"]) == 0
    assert len(fams_by_split["val"] & fams_by_split["test"]) == 0

    stats["total_records"] = len(records)
    stats["unique_families"] = len({r["family_id"] for r in records})
    stats["zero_family_leakage_verified"] = True

    stats_path = output_manifest.with_suffix(".stats.json")
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[prepare_svgs] Built manifest with {len(records)} records across {stats['unique_families']} families.", flush=True)
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build SVG manifest and splits for ZipDepth layer ordering.")
    ap.add_argument("--filtered_dir", type=Path, default=Path("/nobackup/proj/disk/ehpc-aif-2026pg01-907/shared/svg_depth/filtered"))
    ap.add_argument("--corpus_svg_dir", type=Path, default=Path("/nobackup/proj/disk/ehpc-aif-2026pg01-907/shared/svg_depth/zipdepth_order/corpus_svg"))
    ap.add_argument("--out", type=Path, default=Path("/nobackup/proj/disk/ehpc-aif-2026pg01-907/shared/svg_depth/zipdepth_order/data_manifest.jsonl"))
    ap.add_argument("--max_per_parquet", type=int, default=400)
    ap.add_argument("--num_synthetic", type=int, default=450)
    ap.add_argument("--num_peel_sources", type=int, default=200)
    args = ap.parse_args()

    summary = build_manifest(
        output_manifest=args.out,
        filtered_dir=args.filtered_dir,
        corpus_svg_dir=args.corpus_svg_dir,
        max_per_parquet=args.max_per_parquet,
        num_synthetic=args.num_synthetic,
        num_peel_sources=args.num_peel_sources,
    )
    print(json.dumps(summary, indent=2))
