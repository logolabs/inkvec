"""Encode each cached raster once and store only its region and span features."""

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from layer_radio import RADIO_DIM, RADIO_PATCH, RADIO_REPO, RADIO_REVISION, RadioEncoder, attach_radio


@dataclass
class ShardInFlight:
    filename: str
    tensors: dict
    kept: dict
    remaining: int


@torch.inference_mode()
def encode_cache(source, output, encoder, device, batch_size, consume=False):
    index = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    size = index.get("radio_size", 0)
    if not size or not index.get("map_size"):
        raise ValueError("Build the input cache with --radio-size and region maps")
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Use an empty feature cache directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    start, encoded = time.perf_counter(), 0
    needed = ("map_ids", "map_weights", "region", "span", "span_valid")
    queue, queued, encoder_calls = [], 0, 0
    is_cuda = torch.device(device).type == "cuda"
    encoder_events, cpu_encoder_seconds = [], 0.0

    def encode_queued():
        nonlocal encoded, queued, encoder_calls, cpu_encoder_seconds
        # Encoder batches stay full even when their drawings use different graph bucket sizes.
        images = torch.cat([item.tensors["radio_rgb"][slot, sl] for item, slot, sl in queue])
        images = images.to(device)
        if is_cuda:
            before, after = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            before.record()
        else:
            t0 = time.perf_counter()
        features = encoder(images)
        if is_cuda:
            after.record()
            encoder_events.append((before, after))
        else:
            cpu_encoder_seconds += time.perf_counter() - t0
        encoder_calls += 1
        offset = 0
        for item, slot, sl in queue:
            n = sl.stop - sl.start
            batch = {key: item.tensors[key][slot, sl].to(device) for key in needed}
            fields = attach_radio(batch, features[offset:offset + n], size)
            for key in ("radio_patches", "radio_coverage", "radio_span"):
                item.kept[key][slot, sl] = fields[key].to(device="cpu", dtype=torch.float16)
            offset += n
            item.remaining -= n
            if not item.remaining:
                torch.save(item.kept, output / item.filename)
                if consume:
                    # The picture shard is no longer needed: free its space for the features.
                    item.tensors = item.kept = None
                    (source / item.filename).unlink()
        encoded += queued
        if encoded % (batch_size * 16) == 0:
            print(f"[RADIO] {encoded} drawings, {encoded / (time.perf_counter() - start):.2f}/s",
                  flush=True)
        queue.clear()
        queued = 0

    for shard in index["shards"]:
        tensors = torch.load(source / shard["file"], weights_only=True, mmap=True, map_location="cpu")
        padded = max(shard["counts"])
        kept = {key: value[:, :padded].clone() for key, value in tensors.items()
                if not key.startswith("map_") and key != "radio_rgb"}
        slots, _, regions = tensors["region"].shape[:3]
        spans = tensors["span"].shape[2]
        patches = (size // RADIO_PATCH) ** 2
        kept["radio_patches"] = torch.zeros(slots, padded, patches, RADIO_DIM, dtype=torch.float16)
        kept["radio_coverage"] = torch.zeros(slots, padded, regions, patches, dtype=torch.float16)
        kept["radio_span"] = torch.zeros(slots, padded, spans, 3, RADIO_DIM, dtype=torch.float16)
        item = ShardInFlight(shard["file"], tensors, kept, sum(shard["counts"]))
        for slot, count in enumerate(shard["counts"]):
            begin = 0
            while begin < count:
                end = min(begin + batch_size - queued, count)
                queue.append((item, slot, slice(begin, end)))
                queued += end - begin
                begin = end
                if queued == batch_size:
                    encode_queued()
    if queue:
        encode_queued()
    elapsed = time.perf_counter() - start
    if is_cuda:
        torch.cuda.synchronize(device)
    encoder_seconds = (sum(a.elapsed_time(b) for a, b in encoder_events) / 1000
                       if is_cuda else cpu_encoder_seconds)
    stats = dict(drawings=encoded, encoder_calls=encoder_calls, encode_batch_size=batch_size,
                 mean_encode_batch=encoded / max(1, encoder_calls),
                 cache_drawings_per_second=encoded / elapsed, encoder_seconds=encoder_seconds,
                 encoder_drawings_per_second=encoded / encoder_seconds if encoder_seconds else None)
    print(f"[RADIO] {json.dumps(stats)}", flush=True)
    index.update(radio_dim=RADIO_DIM, radio_repo=RADIO_REPO, radio_revision=RADIO_REVISION,
                 radio_schema=1, radio_extraction=stats)
    (output / "manifest.json").write_text(json.dumps(index, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument("--consume", action="store_true",
                        help="Delete each picture shard of the source cache once its features are "
                             "written, so both caches never sit on the disk in full")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    encoder = RadioEncoder(args.device, local_only=args.local_only)
    encode_cache(args.source, args.output, encoder, args.device, args.batch_size, args.consume)


if __name__ == "__main__":
    main()
