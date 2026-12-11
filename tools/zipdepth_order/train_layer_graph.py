"""Train and measure the InkVec Graph Transformer pilot on cached scene batches."""

import argparse
import json
import math
import random
import time
from collections import OrderedDict
from pathlib import Path

import torch
from torch._dynamo.exc import BackendCompilerFailed
from torch._inductor import exc as inductor_errors

from layer_graph_model import (
    CONTOUR_DILATIONS, GRAPH_PRESETS, REGION_FEATURES, SPAN_FEATURES, LayerGraphTransformer,
    junction_rule, layer_graph_loss_terms,
)
from layer_flat_model import FLAT_PRESETS, build_model, flat_training_flops, reverse_spans
from layer_graph_noise import perturb
from wandb_logger import ExperimentLogger


COMPILER_ERRORS = (BackendCompilerFailed,) + tuple(
    error for name in ("InductorError",) if (error := getattr(inductor_errors, name, None))
)


class GraphExecution:
    def __init__(self, model, compile_model):
        self.model = model
        self.compiled = compile_model
        self.forward = torch.compile(model, dynamic=True) if self.compiled else model

    def run(self, operation, clear_grads=None):
        try:
            return operation(self.forward)
        except COMPILER_ERRORS as error:
            if not self.compiled:
                raise
            print(f"[compiler] Retrying in eager mode after {type(error).__name__}: {error}",
                  flush=True)
            self.compiled = False
            self.forward = self.model
            if clear_grads is not None:
                clear_grads()
            return operation(self.forward)


class CachedGraphs:
    def __init__(self, directory):
        self.directory = directory
        self.manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        self.cache = OrderedDict()
        self.drop_map = False
        self.drop_radio = False

    def batches(self, split, seed):
        shards = [shard for shard in self.manifest["shards"] if shard["split"] == split]
        rng = random.Random(seed)
        rng.shuffle(shards)
        for shard in shards:
            name = shard["file"]
            if name not in self.cache:
                self.cache[name] = torch.load(self.directory / name, map_location="cpu",
                                              mmap=True, weights_only=True)
                if len(self.cache) > 4:
                    self.cache.popitem(last=False)
            self.cache.move_to_end(name)
            tensors = self.cache[name]
            slots = list(enumerate(shard["counts"]))
            rng.shuffle(slots)
            for i, count in slots:
                # A short batch is stored padded to the full batch size; drop its empty slots.
                yield {key: value[i][:count] for key, value in tensors.items()
                       if not (self.drop_map and key.startswith("map_"))
                       and not (self.drop_radio and key.startswith("radio_"))}, count


def stages(batches, device):
    if device.type == "cpu":
        yield from batches
        return
    copy_stream = torch.cuda.Stream(device=device)
    stream = torch.cuda.current_stream(device=device)
    pending = None
    for cpu, count in batches:
        with torch.cuda.stream(copy_stream):
            gpu = {key: value.pin_memory().to(device, non_blocking=True) for key, value in cpu.items()}
            ready = copy_stream.record_event()
        if pending is not None:
            batch, n, event = pending
            stream.wait_event(event)
            for value in batch.values():
                value.record_stream(stream)
            yield batch, n
        pending = gpu, count, ready
    if pending is not None:
        batch, n, event = pending
        stream.wait_event(event)
        for value in batch.values():
            value.record_stream(stream)
        yield batch, n


def estimated_training_flops(batch, settings):
    """Estimate forward+backward dense arithmetic. Counts padding and ignores optimizer work."""
    b, rings, samples, _ = batch["xy"].shape
    n, e = batch["region"].shape[1], batch["span"].shape[1]
    c, w, t = settings["contour_width"], settings["width"], samples // 4
    stem_width = settings.get("contour_conv_width", c)

    def attention(tokens, width):
        return 24 * tokens * width**2 + 4 * tokens**2 * width

    stem = 2 * rings * ((samples // 2) * 2 * stem_width * 7 + t * stem_width**2 * 5)
    if "contour_conv_width" in settings:
        conv_weights = len(CONTOUR_DILATIONS) * (7 * stem_width + 8 * stem_width**2)
        stem += 2 * rings * t * (conv_weights + stem_width * c)
    contour = rings * settings["contour_layers"] * attention(t, c)
    graph = settings["graph_layers"] * (attention(n, w) + (12 * e + 2 * n) * w**2)
    heads = 2 * (rings * c * w + 12 * n * w + SPAN_FEATURES * e * w + n * w * 32
                 + n**2 * 32 + e * (3 * w**2 + 3 * w))
    return 3 * b * (stem + contour + graph + heads)


def counts_for(group, relation, batch):
    same, truth = batch["same"], batch["span_class"]
    paired = group >= 0
    predicted = relation.argmax(dim=-1)
    occluded = (truth == 0) | (truth == 1)
    return torch.stack((
        ((same == 1) & paired).sum(), ((same == 0) & paired).sum(),
        ((same == 1) & ~paired).sum(), ((same == 0) & ~paired).sum(),
        ((truth >= 0) & (truth == predicted)).sum(), (truth >= 0).sum(),
        ((truth == 2) & (predicted != 2)).sum(), (truth == 2).sum(),
        (occluded & (predicted == truth)).sum(), occluded.sum(),
        (occluded & (predicted == 2)).sum(), ((truth >= 0) & (predicted != 2)).sum(),
    ))


COUNTS = 12


def metrics(counts):
    (tp, fp, fn, tn, correct, spans, false_cuts, touching, right_way, occluded, missed_cuts,
     cuts) = counts.tolist()

    def ratio(a, b):
        return a / b if b else None

    return {"group_precision": ratio(tp, tp + fp), "group_recall": ratio(tp, tp + fn),
            "group_false_merge_rate": ratio(fp, fp + tn), "span_accuracy": ratio(correct, spans),
            # Of the boundaries where two shapes only touch, the share the model would cut.
            "false_cut_rate": ratio(false_cuts, touching), "touching_spans": touching,
            # Of the boundaries the model would cut, the share that are truly touching.
            "cut_error_rate": ratio(false_cuts, cuts),
            "occlusion_direction_accuracy": ratio(right_way, occluded),
            "occlusion_called_touching": ratio(missed_cuts, occluded),
            "positive_pairs": tp + fn, "labeled_spans": spans}


def rule_counts(batch):
    """How the junction rule does on a batch: occlusions right, decided, all; touching cut, all."""
    truth, said = batch["span_class"], junction_rule(batch["span"].float())
    occluded = (truth == 0) | (truth == 1)
    return torch.stack((
        (occluded & (said == truth)).sum(), (occluded & (said != 2)).sum(), occluded.sum(),
        ((truth == 2) & (said != 2)).sum(), (truth == 2).sum(),
    ))


def same_fill_scores(batch):
    """The rule to beat: two painted regions with exactly the same fill are one object."""
    rgba = batch["region"][..., :4]
    equal = (rgba[:, :, None] == rgba[:, None, :]).all(dim=-1) & (rgba[..., 3] > 0)[:, :, None]
    return equal.float()


def grouping_average_precision(logits, labels):
    valid = labels >= 0
    scores = logits[valid]
    labels = labels[valid]
    positives = int(labels.sum())
    if not positives:
        return None
    order = scores.argsort(descending=True, stable=True)
    scores, labels = scores[order], labels[order]
    true_positives = labels.cumsum(0)
    # Evaluate tied scores at a common threshold.
    end = torch.cat((scores[:-1] != scores[1:], torch.ones(1, dtype=torch.bool, device=scores.device)))
    recall = true_positives[end] / positives
    precision = true_positives[end] / (end.nonzero().flatten() + 1)
    return float((torch.diff(recall, prepend=recall.new_zeros(1)) * precision).sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--preset", choices=tuple(GRAPH_PRESETS), default="pilot")
    parser.add_argument("--arch", choices=("graph", "flat", "radio", "radio-transformer"), default="graph",
                        help="graph: outline encoder plus scene graph transformer; flat: one "
                             "transformer over region, span and boundary-piece tokens")
    parser.add_argument("--reverse", type=float, default=0,
                        help="Share of spans walked the other way at each training step")
    parser.add_argument("--cover-fact", action="store_true",
                        help="Flat model: tell the grouping what the span answers say about a "
                             "common shape in front of two regions")
    parser.add_argument("--no-pieces", action="store_true",
                        help="Flat model: read regions and spans only, no outline pieces")
    parser.add_argument("--blank-radio", action="store_true",
                        help="RADIO models: train and validate with the picture's features zeroed "
                             "(the masks stay). The same model without the picture; score it with "
                             "eval_layer_graph_native.py --blank-radio")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--steps", type=int, help="Limit train batches per epoch for a smoke test")
    parser.add_argument("--progress-every", type=int, default=0,
                        help="Log every N train steps, or zero for epoch logging only")
    parser.add_argument("--width", type=int)
    parser.add_argument("--contour-width", type=int)
    parser.add_argument("--contour-layers", type=int)
    parser.add_argument("--graph-layers", type=int)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--max-hours", type=float, default=0,
                        help="Stop after the epoch that passes this many hours, and decay the "
                             "learning rate by a cosine over that time; zero keeps it constant")
    parser.add_argument("--val-batches", type=int, default=0,
                        help="Validation batches per epoch, zero for the whole split")
    parser.add_argument("--grad-clip", type=float, default=0)
    parser.add_argument("--refined-heads", action="store_true",
                        help="Center embeddings within each scene and symmetrize span direction")
    parser.add_argument("--touching-weight", type=float, default=1)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--no-map", action="store_true",
                        help="Train and validate without the 2D page map, to measure what it adds")
    parser.add_argument("--noise", type=float, default=0,
                        help="Strength of the input noise in training; 1 is the size of the "
                             "differences measured between SVG graphs and Inkvec graphs")
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--peak-tflops", type=float, help="Dense BF16 peak for this GPU, if known")
    args = parser.parse_args()
    if args.epochs < 1 or (args.steps is not None and args.steps < 1) or args.progress_every < 0:
        parser.error("Supply positive epoch and step counts and a nonnegative logging interval")
    if args.lr <= 0 or args.warmup_steps < 0 or args.grad_clip < 0 or args.touching_weight <= 0:
        parser.error("Supply positive learning rate and class weight and nonnegative warmup and clip")
    device = torch.device(args.device)
    gpu = device.type == "cuda"
    if gpu and not torch.cuda.is_bf16_supported():
        parser.error("CUDA pilot requires BF16 support")
    # No cudnn benchmark: every batch has its own ring count, and each new shape would be
    # timed afresh.
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    data = CachedGraphs(args.cache)
    data.drop_map = args.no_map
    uses_radio = args.arch in ("radio", "radio-transformer")
    data.drop_radio = not uses_radio
    if args.blank_radio and not uses_radio:
        parser.error("--blank-radio needs a RADIO model")

    def pictured(batch):
        """The batch as the model is to see it: with the picture's features, or with them
        zeroed exactly as eval_layer_graph_native.py --blank-radio zeroes them."""
        if not args.blank_radio:
            return batch
        return {**batch, "radio_patches": torch.zeros_like(batch["radio_patches"]),
                "radio_span": torch.zeros_like(batch["radio_span"])}
    if min(data.manifest["split_counts"].get(split, 0) for split in ("train", "val")) < 1:
        parser.error("The cache needs both train and validation scenes")
    if (data.manifest.get("span_features"), data.manifest.get("region_features")) != (
            SPAN_FEATURES, REGION_FEATURES):
        parser.error("This cache predates the current region and span layout; rebuild it with "
                     "prepare_layer_graphs.py")
    if args.arch in ("flat", "radio", "radio-transformer"):
        if not data.manifest.get("piece_points"):
            parser.error("This cache has no boundary pieces; rebuild it with prepare_layer_graphs.py")
        config = {**FLAT_PRESETS[args.preset], "arch": args.arch}
        if args.width is not None:
            config["width"] = args.width
        if args.graph_layers is not None:
            config["layers"] = args.graph_layers
        if args.cover_fact:
            config["cover_fact"] = True
        if args.no_pieces:
            config["pieces"] = False
        if uses_radio:
            from layer_radio import RADIO_DIM, RADIO_REVISION

            manifest = data.manifest
            if (manifest.get("radio_schema"), manifest.get("radio_dim"),
                manifest.get("radio_revision")) != (1, RADIO_DIM, RADIO_REVISION):
                parser.error("Build a C-RADIOv4-H feature cache with extract_layer_radio.py")
            if args.noise or args.cover_fact:
                parser.error("RADIO grouping requires unchanged aligned masks and uses masked features only")
            config.update(radio_dim=RADIO_DIM, pieces=False)
            if args.arch == "radio-transformer":
                config = {"arch": args.arch, "radio_dim": RADIO_DIM, "width": args.width or 576,
                          "layers": args.graph_layers or 12}
    else:
        config = GRAPH_PRESETS[args.preset].copy()
        for key in ("width", "contour_width", "contour_layers", "graph_layers"):
            if getattr(args, key) is not None:
                config[key] = getattr(args, key)
        config["samples"] = data.manifest["samples"]
        config["refined_heads"] = args.refined_heads
    model = build_model(config).to(device)
    if args.arch == "radio-transformer":
        from layer_radio_transformer import radio_transformer_training_flops

        step_flops = radio_transformer_training_flops
    else:
        step_flops = flat_training_flops if args.arch in ("flat", "radio") else estimated_training_flops
    span_weights = torch.tensor([1., 1., args.touching_weight], device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, fused=gpu)
    execution = GraphExecution(model, args.compile)
    log_config = {**config, "preset": args.preset,
                  "parameters": sum(parameter.numel() for parameter in model.parameters()),
                  "compile_requested": args.compile, "learning_rate": args.lr,
                  "warmup_steps": args.warmup_steps, "grad_clip": args.grad_clip,
                  "touching_weight": args.touching_weight, "noise": args.noise,
                  "reverse": args.reverse,
                  "varied_builds": bool(data.manifest.get("vary"))}
    if uses_radio:
        log_config["radio_revision"] = data.manifest["radio_revision"]
        log_config["radio_size"] = data.manifest["radio_size"]
    logger = ExperimentLogger(f"inkvec_{args.arch}_{args.preset}", args.output, config=log_config,
                              project="svg-zipdepth-order", enable_wandb=args.wandb)
    global_step = 0
    began = time.perf_counter()
    best_score = -1.0
    for epoch in range(args.epochs):
        model.train()
        if gpu:
            torch.cuda.synchronize()
        start = time.perf_counter()
        n = steps = flops = 0
        total_loss = torch.zeros(2, device=device)
        for batch, count in stages(data.batches("train", epoch), device):
            optimizer.zero_grad(set_to_none=True)
            batch = pictured(perturb(batch, args.noise))
            if args.reverse:
                turn = torch.rand(batch["span_valid"].shape, device=device) < args.reverse
                batch = reverse_spans(batch, turn & batch["span_valid"])

            def forward_backward(forward):
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=gpu):
                    group, relation, _ = forward(batch)
                    losses = layer_graph_loss_terms(group, relation, batch, span_weights)
                losses.sum().backward()
                return losses.detach()

            losses = execution.run(forward_backward, lambda: optimizer.zero_grad(set_to_none=True))
            if args.grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            rate = args.lr * min(1.0, (global_step + 1) / max(1, args.warmup_steps))
            if args.max_hours:
                spent = min(1.0, (time.perf_counter() - began) / 3600 / args.max_hours)
                rate *= 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * spent))
            optimizer.param_groups[0]["lr"] = rate
            optimizer.step()
            total_loss += losses
            n += count
            steps += 1
            global_step += 1
            flops += step_flops(batch, config)
            if args.progress_every and steps % args.progress_every == 0:
                group_loss, span_loss = losses.tolist()
                progress = {"step_loss": group_loss + span_loss, "step_group_loss": group_loss,
                            "step_span_loss": span_loss, "epoch_scenes": n,
                            "learning_rate": optimizer.param_groups[0]["lr"],
                            "hours": (time.perf_counter() - began) / 3600,
                            "training_compiled": execution.compiled}
                logger.log_metrics(progress, step=global_step, epoch=epoch + 1)
                print(f"[{args.preset}] epoch {epoch + 1} step {steps}: {progress}", flush=True)
            if steps == args.steps:
                break
        if gpu:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        group_loss, span_loss = (total_loss / steps).tolist()
        stats = {"epoch": epoch + 1, "train_loss": group_loss + span_loss,
                 "train_group_loss": group_loss, "train_span_loss": span_loss,
                 "train_scenes": n, "train_seconds": elapsed, "scenes_per_second": n / elapsed,
                 "estimated_dense_tflops": flops / elapsed / 1e12,
                 "training_compiled": execution.compiled}
        if gpu and epoch > 0 and args.peak_tflops:
            stats["estimated_mfu_including_padding"] = stats["estimated_dense_tflops"] / args.peak_tflops

        model.eval()
        totals = torch.zeros(COUNTS, dtype=torch.int64, device=device)
        val_group, val_pairs, val_rule = [], [], []
        val_touch, val_touching = [], []
        side_right = torch.zeros((), dtype=torch.int64, device=device)
        rule = torch.zeros(5, dtype=torch.int64, device=device)
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=gpu):
            for index, (batch, _) in enumerate(stages(data.batches("val", 0), device)):
                if args.val_batches and index == args.val_batches:
                    break
                batch = pictured(batch)
                group, relation, _ = execution.run(lambda forward: forward(batch))
                totals += counts_for(group, relation, batch)
                val_group.append(group.float().flatten())
                val_pairs.append(batch["same"].flatten())
                val_rule.append(same_fill_scores(batch).flatten())
                rule += rule_counts(batch)
                # Two scores that do not hang on where "touching" wins the vote.
                truth = batch["span_class"]
                chance = relation.float().softmax(dim=-1)
                side_right += ((chance[..., :2].argmax(dim=-1) == truth) & (truth >= 0) & (truth < 2)).sum()
                val_touch.append(chance[..., 2].flatten())
                val_touching.append(torch.where(truth >= 0, (truth == 2).long(), truth).flatten())
        stats.update(metrics(totals.cpu()))
        occluded = int(totals[9])
        stats["side_accuracy_touching_ignored"] = int(side_right) / occluded if occluded else None
        stats["touching_average_precision"] = grouping_average_precision(
            torch.cat(val_touch), torch.cat(val_touching))
        stats["group_average_precision"] = grouping_average_precision(
            torch.cat(val_group), torch.cat(val_pairs)
        )
        stats["same_fill_rule_average_precision"] = grouping_average_precision(
            torch.cat(val_rule), torch.cat(val_pairs)
        )
        right, decided, occluded, cut, touching = rule.tolist()
        # The junction rule on the same spans: the score the model has to beat.
        stats["junction_rule_direction_accuracy"] = right / occluded if occluded else None
        stats["junction_rule_decides"] = decided / occluded if occluded else None
        stats["junction_rule_accuracy_when_it_decides"] = right / decided if decided else None
        stats["junction_rule_false_cut_rate"] = cut / touching if touching else None
        stats["hours"] = (time.perf_counter() - began) / 3600
        state = {"config": config, "model": model.state_dict(), "epoch": epoch + 1, "stats": stats}
        if uses_radio:
            state["radio_size"] = data.manifest["radio_size"]
            state["blank_radio"] = args.blank_radio
        torch.save(state, args.output / "last.pt")
        score = stats["group_average_precision"] or 0.0
        if score > best_score:
            best_score = score
            torch.save(state, args.output / "best.pt")
        if args.wandb:
            logger.log_metrics({key: value for key, value in stats.items() if value is not None},
                               step=global_step, epoch=epoch + 1, event="val")
        else:
            logger.log_jsonl("val", stats)
        print(json.dumps(stats), flush=True)
        if args.max_hours and stats["hours"] >= args.max_hours:
            break
    torch.save(state, args.output / "graph-model.pt")
    logger.finish(summary=stats)


if __name__ == "__main__":
    main()
