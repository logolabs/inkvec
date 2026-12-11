"""Fine-tune ZipDepth to segment the next SVG paint operation to peel."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from vello_zerodisk import build_zero_disk_samples_from_records, reset_vello_cuda_renderer
from wandb_logger import ExperimentLogger
from zipdepth_order import ZipDepthOrderStudent


def top_mask_loss(logits, target, valid):
    logits = logits.float()
    valid = valid.float()
    target = target.float()
    dims = (1, 2)
    p = logits.sigmoid() * valid
    overlap = (p * target).sum(dims)
    dice = 1 - ((2 * overlap + 1) / (p.sum(dims) + target.sum(dims) + 1)).mean()
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    return (bce * valid).sum() / valid.sum().clamp_min(1) + dice


def top_mask_contrast(logits, target, valid, margin=4.0):
    """Separate the weakest top-layer pixels from the strongest competing pixels."""
    logits = logits.float().flatten(1)
    positive = (target & valid).flatten(1)
    negative = (~target & valid).flatten(1)

    # Cap the number of hard examples so background area cannot dominate a thin layer.
    k = min(128, logits.shape[1])
    weak_top = (-logits).masked_fill(~positive, -torch.inf).topk(k, dim=1).values
    strong_rest = logits.masked_fill(~negative, -torch.inf).topk(k, dim=1).values
    active = weak_top.isfinite() & strong_rest.isfinite()
    penalty = F.softplus(torch.where(active, weak_top + strong_rest + margin, 0.0))
    return (penalty * active).sum() / active.sum().clamp_min(1)


def make_samples(records, split, steps, device):
    samples = []
    for start in range(0, len(records), 128):
        samples.extend(build_zero_disk_samples_from_records(
            records[start:start + 128], split=split, device=device, top_mask_steps=steps,
        ))
        reset_vello_cuda_renderer()
    if not samples:
        raise RuntimeError(f"No peel masks rendered for {split}")
    print(f"[{split}] {len(samples)} peel masks from {len(records)} SVGs", flush=True)
    return samples


def predict(model, batch, device):
    rgb = batch["rgb"].to(device).permute(0, 3, 1, 2).float().div_(255)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model(rgb, normalize_input=True)[:, 0]


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    by_depth = {}
    for batch in loader:
        predicted = predict(model, batch, device) >= 0
        target = batch["mask"].to(device)
        predicted &= batch["valid"].to(device)
        iou = (predicted & target).sum((1, 2)) / (predicted | target).sum((1, 2)).clamp_min(1)
        for depth, score in zip(batch["peel_depth"].tolist(), iou.tolist()):
            by_depth.setdefault(depth, []).append(score)
    return {
        "mask_iou": float(np.mean([score for scores in by_depth.values() for score in scores])),
        **{f"mask_iou_peel_{depth}": float(np.mean(scores)) for depth, scores in sorted(by_depth.items())},
        **{f"sample_count_peel_{depth}": len(scores) for depth, scores in sorted(by_depth.items())},
    }


@torch.inference_mode()
def save_preview(model, samples, device, path):
    batch = {
        key: torch.stack([sample[key] for sample in samples])
        for key in ("rgb", "mask")
    }
    predicted = (predict(model, batch, device) >= 0).cpu()
    tile = 160
    sheet = Image.new("RGB", (3 * tile, 20 + len(samples) * tile), "#18212b")
    draw = ImageDraw.Draw(sheet)
    for col, label in enumerate(("Remaining image", "True next layer", "Predicted layer")):
        draw.text((col * tile + 4, 4), label, fill="white")
    for row, sample in enumerate(samples):
        panels = (sample["rgb"], sample["mask"].byte() * 255, predicted[row].byte() * 255)
        for col, panel in enumerate(panels):
            sheet.paste(Image.fromarray(panel.numpy()).resize((tile, tile)), (col * tile, 20 + row * tile))
    sheet.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--steps", type=int, default=4, help="Maximum supervised states per SVG")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--contrast-weight", type=float, default=0.0)
    parser.add_argument("--contrast-margin", type=float, default=4.0)
    args = parser.parse_args()
    if min(args.epochs, args.steps, args.batch_size) < 1:
        parser.error("epochs, steps and batch size must be positive")
    if not np.isfinite([args.contrast_weight, args.contrast_margin]).all() or min(
        args.contrast_weight, args.contrast_margin
    ) < 0:
        parser.error("contrast weight and margin must be finite and nonnegative")
    torch.manual_seed(42)
    device = torch.device("cuda")
    splits = {split: [] for split in ("train", "val", "test")}
    with args.manifest.open(encoding="utf-8") as manifest:
        for line in manifest:
            rec = json.loads(line)
            if rec["split"] in splits and not rec.get("is_peeled"):
                splits[rec["split"]].append(rec)
    heldout = {r["family_id"] for split in ("val", "test") for r in splits[split]}
    if not heldout or any(r["family_id"] in heldout for r in splits["train"]):
        raise RuntimeError("Missing held-out families or train/held-out overlap")
    args.output.mkdir(parents=True, exist_ok=True)
    logger = ExperimentLogger("zipdepth_top_peel", args.output, config=vars(args) | {
        "manifest": str(args.manifest), "checkpoint": str(args.checkpoint), "output": str(args.output),
    })
    train = make_samples(splits["train"], "train", args.steps, device)
    val = make_samples(splits["val"], "val", args.steps, device)
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val, batch_size=args.batch_size)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = ZipDepthOrderStudent(upsample_unfold=checkpoint["upsample_unfold"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)

    step = 0
    best = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = torch.zeros((), device=device)
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = predict(model, batch, device)
            target = batch["mask"].to(device)
            valid = batch["valid"].to(device)
            loss = top_mask_loss(logits, target, valid)
            if args.contrast_weight:
                loss = loss + args.contrast_weight * top_mask_contrast(
                    logits, target, valid, margin=args.contrast_margin
                )
            loss.backward()
            optimizer.step()
            losses += loss.detach()
            step += 1
        metrics = evaluate(model, val_loader, device)
        metrics["train_loss"] = losses.item() / len(train_loader)
        print(f"[Epoch {epoch}/{args.epochs}] {metrics}", flush=True)
        if metrics["mask_iou"] > best:
            best = metrics["mask_iou"]
            torch.save({
                "model_state_dict": model.state_dict(),
                "upsample_unfold": checkpoint["upsample_unfold"],
                "task": "visible_next_peel_mask",
                "logit_threshold": 0.0,
                "epoch": epoch,
            }, args.output / "best_top_peel.pt")
        preview = args.output / f"epoch_{epoch:02d}.png"
        save_preview(model, val[:min(4, len(val))], device, preview)
        logger.log_metrics(metrics, step=step, epoch=epoch, event="epoch", image_path=preview)

    model.load_state_dict(torch.load(args.output / "best_top_peel.pt", weights_only=True)["model_state_dict"])
    test = make_samples(splits["test"], "test", args.steps, device)
    metrics = evaluate(model, DataLoader(test, batch_size=args.batch_size), device)
    (args.output / "test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    logger.finish({"test": metrics})
    print(f"[Test] {metrics}", flush=True)


if __name__ == "__main__":
    main()
