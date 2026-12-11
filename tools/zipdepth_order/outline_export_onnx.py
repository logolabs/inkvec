"""The one-pass outline model as an ONNX file, for use outside Python (ONNX Runtime, or Burn in Rust).

    python outline_export_onnx.py <checkpoint.pt> <out.onnx> [--fp16]

Input  `points`  float32 [batch, 15, 1024]: per outline point, in this order
         0-1   position, scaled so the visible loop's box is -1..1 on its longer side
         2-3   direction of travel (unit vector, from the neighbours either side)
         4     1 on a hidden stretch, 0 on the shape's own edge
         5     fraction along the hidden stretch (0 on the own edge)
         6-7   straight line between the two junctions minus position (0 on the own edge)
         8     log(loop length) / 3
         9-10  how far the cover reaches either side of the outline, in the same unit
         11    1 where that reach is known
         12-14 zero (unused by a one-pass model)
Output `offsets` float32 [batch, 2, 1024]: add to the straight line at hidden points (ignore
elsewhere) to get the redrawn outline, in the input's scaled frame.

`outline_ship.py` is the reference for building the input and reading the output without torch.
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import torch

import train_outline_flow as F


class Ship(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, points):
        return self.net(points)[1]


def load(checkpoint):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    made = saved["args"]
    assert saved.get("noise", 1) == 0 and not made.get("picture"), "only a one-pass model without a vision tower is shipped"
    net = F.FlowNet(width=made["width"], middle=made["middle"], outer=made["outer"], layers=made["layers"],
                    heads=made["heads"], channels=F.CHANNELS + (F.ROOM if made.get("room") else 0))
    net.load_state_dict({k.removeprefix("module.").removeprefix("_orig_mod."): v for k, v in saved["average"].items()})
    del net.embed                                          # the fingerprint head is not used
    return Ship(net.eval()), made, saved


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint")
    parser.add_argument("out")
    parser.add_argument("--fp16", action="store_true", help="store the weights as 16-bit floats (half the file)")
    args = parser.parse_args()
    ship, made, saved = load(args.checkpoint)
    channels = ship.net.stem.in_features // ship.net.patch
    x = torch.randn(2, channels, 1024)
    x[:, -3:] = 0
    with torch.no_grad():
        want = ship(x)
    # The position tables are worked out here and frozen into the file: the exporter cannot
    # trace how they are built, and for 1,024 points they never change.
    net = ship.net
    tables = {int(key[1]): value for key, value in net.turns.items()}
    net.turn = lambda length, width, device: tables[int(width)]
    torch.onnx.export(ship, x, args.out, input_names=["points"], output_names=["offsets"], opset_version=17,
                      dynamic_axes={"points": {0: "batch"}, "offsets": {0: "batch"}}, dynamo=False)
    if args.fp16:
        import onnx
        from onnxconverter_common import float16

        full = onnx.load(args.out)
        inner = {node.name for node in full.graph.node if node.op_type == "Cast"}
        half = float16.convert_float_to_float16(full, keep_io_types=True)
        for node in half.graph.node:                       # casts that were in the graph must now cast to 16-bit too
            if node.op_type == "Cast" and node.name in inner:
                for attribute in node.attribute:
                    if attribute.name == "to" and attribute.i == onnx.TensorProto.FLOAT:
                        attribute.i = onnx.TensorProto.FLOAT16
        onnx.save(half, args.out)
    parameters = sum(p.numel() for p in ship.parameters())
    print(f"[ONNX] {parameters / 1e6:.2f}M parameters, step {saved.get('step')} -> {args.out} ({os.path.getsize(args.out) / 1e6:.2f} MB)")
    try:
        import time

        import onnxruntime as ort

        session = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
        got = session.run(None, {"points": x.numpy()})[0]
        one = x[:1].numpy()
        started = time.perf_counter()
        for _ in range(20):
            session.run(None, {"points": one})
        print(f"[ONNX] ONNX Runtime on CPU: largest difference from torch {float(np.abs(got - want.numpy()).max()):.2e}, "
              f"{(time.perf_counter() - started) / 20 * 1000:.1f} ms per outline")
    except ImportError:
        print("[ONNX] onnxruntime is not installed here; the file was not run")


if __name__ == "__main__":
    main()
