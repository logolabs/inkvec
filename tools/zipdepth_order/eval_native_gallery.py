"""Compare untiled 1024px ZipDepth with native Adobe inputs on held-out SVGs."""

import argparse
from html import escape
import json
from pathlib import Path
import time

from lxml import etree
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from cache_teacher import FrozenIllustratorsDepthTeacher, verify_teacher_alignment_and_sign
from eval_adobe_vs_student import _load_student
from evaluate_order import evaluate_model_on_loader
from render_labels import VARIED_BACKGROUNDS, _render_svg_bytes_rgb, compute_letterbox_transform
from svg_order_dataset import SVGOrderDataset, collate_order_batch
from vello_zerodisk import build_zero_disk_samples_from_records, reset_vello_cuda_renderer
from wandb_logger import ExperimentLogger


def native_rgb(svg, size, device):
    root = etree.fromstring(svg.encode("utf-8"))
    transform = compute_letterbox_transform(root, size)
    w, h = transform.content_w, transform.content_h
    x, y = transform.pad_left, transform.pad_top
    root.set("width", str(w))
    root.set("height", str(h))
    root.set("viewBox", f"{transform.vb_x} {transform.vb_y} {transform.vb_w} {transform.vb_h}")
    bg = VARIED_BACKGROUNDS[0]
    rgb = _render_svg_bytes_rgb(etree.tostring(root), w, h, bg_rgb=bg)
    if rgb.shape != (h, w, 3):
        raise RuntimeError(f"Unexpected raster size {rgb.shape}, expected {(h, w, 3)}")
    canvas = np.empty((size, size, 3), dtype=np.uint8)
    canvas[:] = bg
    canvas[y:y + h, x:x + w] = rgb
    return torch.from_numpy(canvas).to(device).permute(2, 0, 1)[None].float() / 255


def save_panel(path, values, mask=None):
    if mask is None:
        im = Image.fromarray(values)
    else:
        out = np.full(mask.shape, 24, dtype=np.uint8)
        mask = mask & np.isfinite(values)
        if mask.any():
            lo, hi = np.percentile(values[mask], [2, 98])
            out[mask] = 48 + 207 * np.clip((values[mask] - lo) / max(hi - lo, 1e-6), 0, 1)
        im = Image.fromarray(out)
    im.resize((256, 256), Image.Resampling.BILINEAR).save(path)


class CachedScores(torch.nn.Module):
    def __init__(self, maps):
        super().__init__()
        self.maps = iter(maps)

    def forward(self, rgb, normalize_input=True):
        return next(self.maps).to(rgb.device)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "adobe-root", "adobe-ckpt", "student-ckpt", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--count", type=int, default=100)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    records = []
    for line in args.manifest.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record["split"] == "test" and not record.get("is_peeled"):
            records.append(record)
    np.random.default_rng(42).shuffle(records)
    device = torch.device("cuda")
    args.output.mkdir(parents=True, exist_ok=True)
    logger = ExperimentLogger("adobe_native_vs_zipdepth_1024", args.output, {
        key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
    })
    adobe = FrozenIllustratorsDepthTeacher(args.adobe_root, args.adobe_ckpt, device=device, use_bf16=True)
    sign, aligned, _ = verify_teacher_alignment_and_sign(adobe.forward_raw, target_size=384)
    if not aligned:
        raise RuntimeError("Adobe failed depth direction calibration")
    adobe.sign_multiplier = sign
    student = _load_student(args.student_ckpt, device, fuse=True)
    maps = {name: [] for name in ("zipdepth_384", "zipdepth_1024", "adobe_1536")}
    times = {name: [] for name in maps}
    samples, rows, seen = [], [], set()
    for rec in records:
        family = rec["family_id"]
        if family in seen:
            continue
        items = build_zero_disk_samples_from_records([rec], split="test", device=device)
        if not items or not items[0]["observable_edges"].numel():
            continue
        item = items[0]
        rgb384 = native_rgb(rec["svg_text"], 384, device)
        rgb1024 = native_rgb(rec["svg_text"], 1024, device)
        rgb1536 = native_rgb(rec["svg_text"], 1536, device)
        for name, rgb in zip(maps, (rgb384, rgb1024, rgb1536)):
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if name == "adobe_1536":
                    score = adobe.forward_raw(rgb, (384, 384)).unsqueeze(1)
                else:
                    score = student(rgb, normalize_input=True).float()
                    if name == "zipdepth_1024":
                        score = torch.nn.functional.interpolate(
                            score, size=(384, 384), mode="bilinear", align_corners=False
                        )
            torch.cuda.synchronize(device)
            times[name].append((time.perf_counter() - t0) * 1000)
            maps[name].append(score.cpu())
        number = len(samples) + 1
        rgb = (rgb1536[0].permute(1, 2, 0) * 255).round().byte().cpu().numpy()
        owner = item["owner_id"].numpy()
        valid = item["valid_mask_bool"].numpy() & (owner >= 0)
        panels = [("input", rgb, None), ("truth", owner, valid)]
        panels.extend((name, scores[-1].float().numpy()[0, 0], valid) for name, scores in maps.items())
        cells = []
        for name, values, mask in panels:
            filename = f"{number:03d}_{name}.png"
            save_panel(args.output / filename, values, mask)
            cells.append(f'<td><img loading="lazy" width="224" height="224" src="{filename}" alt="{name}"></td>')
        label = f"{number}. {rec.get('domain', '')} / {rec['source_id']}"
        rows.append(f'<tr><th colspan="5">{escape(label)}</th></tr><tr>{"".join(cells)}</tr>')
        samples.append(item)
        seen.add(family)
        if number % 10 == 0:
            print(f"[Gallery] {number}/{args.count}", flush=True)
            torch.cuda.synchronize(device)
            reset_vello_cuda_renderer()
        if number == args.count:
            break
    if len(samples) != args.count:
        raise RuntimeError(f"Rendered {len(samples)} eligible families, expected {args.count}")
    loader = DataLoader(SVGOrderDataset(samples, split="test"), batch_size=1, collate_fn=collate_order_batch)
    report = {"samples": len(samples), "source_ids": [sample["source_id"] for sample in samples], "models": {}}
    for name, scores in maps.items():
        metrics = evaluate_model_on_loader(CachedScores(scores), loader, device=device)
        report["models"][name] = {
            **{key: value for key, value in metrics.items() if not key.startswith("_")},
            "batch1_latency_ms_mean": float(np.mean(times[name][5:] or times[name])),
        }
        print(f"[Results] {name} edge={metrics['eligible_edge_acc']:.4f} "
              f"peel={metrics['valid_next_peel_acc']:.4f}", flush=True)
    (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (args.output / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Native-resolution layer order</title>'
        '<style>body{font:15px system-ui;background:#161b22;color:#eee}th{text-align:left}'
        'thead{position:sticky;top:0;background:#161b22}td{padding:3px}</style>'
        '<h1>Native-resolution layer order</h1><p>Brighter means nearer. Each panel uses its own scale.'
        ' Predictions are scored against the same 384px ownership labels.</p>'
        '<table><thead><tr><th>Input</th><th>True order</th><th>ZipDepth 384</th>'
        '<th>ZipDepth 1024 untiled</th><th>Adobe 1536 native</th></tr></thead><tbody>'
        + "".join(rows) + '</tbody></table>', encoding="utf-8"
    )
    logger.finish({"native_resolution": report})
    print(f"[DONE] {args.output}", flush=True)


if __name__ == "__main__":
    main()
