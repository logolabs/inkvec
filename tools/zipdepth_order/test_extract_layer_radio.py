import json
import tempfile
import unittest
from pathlib import Path

import torch

from extract_layer_radio import encode_cache
from layer_graph_model import SPAN_FEATURES
from layer_radio import RADIO_DIM


class ExtractRadioTests(unittest.TestCase):
    def test_full_encoder_batches_cross_shards_and_keep_scene_alignment(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root / "raw", root / "features"
            source.mkdir()
            shards = []
            for i, counts in enumerate(([1, 2], [1, 1])):
                name = f"part-{i}.pt"
                # Values identify each image. Padding slots must never reach the encoder.
                rgb = torch.tensor([[1, 99], [2, 3]]) if i == 0 else torch.tensor([[4, 99], [5, 99]])
                torch.save({
                    "radio_rgb": rgb[..., None, None, None].expand(2, 2, 3, 16, 16).to(torch.uint8),
                    "map_ids": torch.zeros(2, 2, 1, 1, 1, dtype=torch.long),
                    "map_weights": torch.full((2, 2, 1, 1, 1), 255, dtype=torch.uint8),
                    "region": torch.zeros(2, 2, 1, 4),
                    "span": torch.zeros(2, 2, 1, SPAN_FEATURES),
                    "span_valid": torch.ones(2, 2, 1, dtype=torch.bool),
                }, source / name)
                shards.append({"file": name, "counts": counts})
            (source / "manifest.json").write_text(json.dumps({
                "shards": shards, "radio_size": 16, "map_size": 1
            }), encoding="utf-8")
            calls = []

            def fake_encoder(rgb):
                keys = rgb[:, 0, 0, 0].float()
                calls.append(keys.tolist())
                return keys[:, None, None, None].expand(-1, 1, 1, RADIO_DIM)

            encode_cache(source, output, fake_encoder, "cpu", 4)
            self.assertEqual(calls, [[1, 2, 3, 4], [5]])
            for shard, expected in zip(shards, ([1, 2, 3], [4, 5])):
                encoded = torch.load(output / shard["file"], weights_only=True)
                values = [value for slot, count in enumerate(shard["counts"])
                          for value in encoded["radio_patches"][slot, :count, 0, 0].tolist()]
                self.assertEqual(values, expected)
