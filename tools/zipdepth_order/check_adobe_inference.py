"""Compare the gallery wrapper with the upstream Illustrator's Depth forward."""

import argparse
import ast
import copy
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torchvision import transforms

from cache_teacher import FrozenIllustratorsDepthTeacher
from eval_native_gallery import native_rgb


def upstream_function(path, name, class_name=None):
    # These methods are independent of Lightning, plotting, and dataset loaders.
    tree = ast.parse(path.read_text(encoding="utf-8"))
    nodes = tree.body
    if class_name:
        nodes = next(node.body for node in nodes if isinstance(node, ast.ClassDef) and node.name == class_name)
    node = next(node for node in nodes if isinstance(node, ast.FunctionDef) and node.name == name)
    namespace = {"torch": torch, "transforms": transforms}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[name]


def compare(reference, output):
    diff = (reference.float() - output.float()).abs()
    return {
        "max_abs": diff.max().item(),
        "mean_abs": diff.mean().item(),
        "close": torch.allclose(reference.float(), output.float(), atol=1e-5, rtol=1e-5),
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "checkpoint", "manifest", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    device = torch.device("cuda")
    wrapper = FrozenIllustratorsDepthTeacher(args.root, args.checkpoint, device=device, use_bf16=False)
    from depth_pro.depth_pro import DEFAULT_MONODEPTH_CONFIG_DICT, create_model_and_transforms

    cfg = copy.deepcopy(DEFAULT_MONODEPTH_CONFIG_DICT)
    cfg.checkpoint_uri = None
    cfg.use_fov_head = False
    reference, _ = create_model_and_transforms(config=cfg)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = {}
    unused = []
    for key, value in checkpoint["state_dict"].items():
        key = key.removeprefix("model.")
        if key.split(".")[0] in ("encoder", "decoder", "head"):
            state[key] = value
        else:
            unused.append(key)
    reference.load_state_dict(state, strict=True)
    del checkpoint, state
    reference.to(device).eval()
    ref_state = reference.state_dict()
    wrapper_state = wrapper.model.state_dict()
    same_weights = ref_state.keys() == wrapper_state.keys() and all(
        torch.equal(value, wrapper_state[key]) for key, value in ref_state.items()
    )
    assert same_weights, "Wrapper and upstream parameter tensors differ"
    official_forward = upstream_function(
        args.root / "src/model/illustrators_depth_model.py", "forward", "IllustratorsDepthModel"
    )
    official_transform = upstream_function(args.root / "src/data/dataset.py", "custom_transforms")()
    records = []
    for line in args.manifest.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if rec["split"] == "test" and not rec.get("is_peeled"):
            records.append(rec)
    indices = np.random.default_rng(42).choice(len(records), size=6, replace=False)
    inputs = [
        (rec["source_id"], native_rgb(rec["svg_text"], 1536, device))
        for rec in (records[int(i)] for i in indices)
    ]
    for path in sorted((args.root / "data").glob("example_image*.png")):
        with Image.open(path) as im:
            normal = official_transform(im.convert("RGB"))
        inputs.append((path.name, ((normal + 1) / 2).unsqueeze(0).to(device)))

    rows = []
    for name, rgb in inputs:
        raster = rgb[0].permute(1, 2, 0).mul(255).round().byte().cpu().numpy()
        normalized = official_transform(Image.fromarray(raster)).unsqueeze(0).to(device)
        wrapper_input = (rgb - 0.5) / 0.5
        assert torch.allclose(normalized, wrapper_input, atol=2e-7, rtol=0)
        upstream_fp32 = official_forward(reference, normalized)[:, 0]
        wrapper.use_bf16 = False
        wrapped_fp32 = wrapper.forward_raw(rgb, (1536, 1536))
        # In BF16, upstream also applies the reciprocal in BF16. The gallery
        # casts inverse depth to FP32 before the reciprocal and downsampling.
        with torch.autocast("cuda", dtype=torch.bfloat16):
            upstream_bf16 = official_forward(reference, normalized)[:, 0]
        wrapper.use_bf16 = True
        wrapped_bf16 = wrapper.forward_raw(rgb, (1536, 1536))
        rows.append({
            "input": name,
            "normalized_input_max_abs": (normalized - wrapper_input).abs().max().item(),
            "fp32": compare(upstream_fp32, wrapped_fp32),
            "fp32_on_identical_tensor": compare(official_forward(reference, wrapper_input)[:, 0], wrapped_fp32),
            "bf16": compare(upstream_bf16, wrapped_bf16),
            "gallery_bf16_vs_upstream_fp32": compare(upstream_fp32, wrapped_bf16),
        })
        print(json.dumps(rows[-1]), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "identical_weights": same_weights, "unused_checkpoint_keys": unused, "inputs": rows
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
