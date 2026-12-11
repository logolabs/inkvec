"""Answers of the flow-matching outline model for real queries.

    python outline_flow_predict.py <checkpoint> <queries.npz> <like.npz> <out_prefix> [--samples 8] [--steps 8]

For every query of `outline1d_queries.py` this writes, in the picture's pixels:
    <out_prefix>_one.npz      the one-pass answer (the average of what is plausible)
    <out_prefix>_sample.npz   one sample after `--steps` Euler steps
    <out_prefix>_mean.npz     the mean of `--samples` samples
    <out_prefix>_all.npz      every sample, [Q, samples, 1024, 2], for a picker
Each of the first three is a copy of `like.npz` (the one-pass outline model's answers for the
same queries, which carries the fingerprint look-up) with `completed` replaced, so it plugs into
`amodal_candidates.py --outline` unchanged. The moving-average weights are used, as in training's
own scores.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

import train_outline1d as T
import train_outline_flow as F


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint")
    parser.add_argument("queries")
    parser.add_argument("like")
    parser.add_argument("out_prefix")
    parser.add_argument("--export", default="", help="the export the queries were made from (its pictures), for a model with a vision tower")
    parser.add_argument("--data_dir", default="", help="the outline arrays the model trained on (for a model that reads a library)")
    parser.add_argument("--answer", default="judge", help="for a model with several answers: 'judge' or an answer's number")
    parser.add_argument("--scene_file", default="", help="the queries' neighbours (scene_queries.py), for a model that reads them")
    parser.add_argument("--no_scene", action="store_true", help="show the model no neighbours")
    parser.add_argument("--flip", action="store_true", help="tell the model the wrong order (above and below swapped)")
    parser.add_argument("--blank", action="store_true", help="show the model no candidates (what reading them is worth)")
    parser.add_argument("--twins", default="", help="int16 [K, 1024, 2] true whole outlines to add to the library")
    parser.add_argument("--embedder", default="", help="embedder checkpoint, if not the one the model trained with")
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--steps", type=int, default=8)
    args = parser.parse_args()
    device = torch.device("cuda")
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    made = saved["args"]
    if made.get("scene"):
        import outline_scene
    if made.get("many") or made.get("judge"):
        import outline_many
    model = (outline_many.JudgeNet if made.get("judge") else outline_many.ManyNet if made.get("many") else outline_scene.SceneNet if made.get("scene") else F.FlowNet)(width=made["width"], middle=made["middle"], outer=made["outer"], layers=made["layers"],
                      heads=made["heads"], channels=F.CHANNELS + (F.ROOM if made.get("room") else 0) + (F.PICTURE if made.get("picture") else 0)
                      + (40 if made.get("retrieve") else 0),
                      picture=F.PICTURE if made.get("picture") else 0).to(device)
    if made.get("half_norm"):
        F.half_norms(model)
    model.load_state_dict({k.removeprefix("module.").removeprefix("_orig_mod."): v for k, v in saved["average"].items()})
    model.eval()

    queries = np.load(args.queries)
    like = None if args.like == "-" else dict(np.load(args.like))       # "-": only the samples file
    assert like is None or list(like["key"]) == list(queries["key"]), "the answers to copy are for other queries"
    xy, flag, t, chord = (torch.from_numpy(queries[k]).to(device) for k in ("xy", "flag", "t", "chord"))
    grids = torch.from_numpy(queries["cover"]).to(device) if made.get("room") else None
    library = None
    if made.get("retrieve"):
        # The same library the model trained with: the same outlines of the training set, by the same seed.
        import outline_retrieve

        every = np.load(f"{args.data_dir}/train_rings.npy", mmap_mode="r")
        size = min(made.get("library", 500000), len(every))
        ids = torch.randperm(len(every), generator=torch.Generator().manual_seed(0))[:size].sort().values.numpy()
        rings = torch.from_numpy(np.ascontiguousarray(every[ids])).to(device)
        if args.twins:                                         # true whole outlines of the test shapes, added to the library
            extra = torch.from_numpy(np.load(args.twins).astype(np.int16)).to(device)
            rings = torch.cat([rings, extra])
            print(f"[FLOW PREDICT] {len(extra)} true outlines added to the library", flush=True)
        library = outline_retrieve.Library(rings, args.embedder or made["retrieve"], device, size=len(rings))
        print(f"[FLOW PREDICT] library of {len(rings)} outlines", flush=True)
    generator = torch.Generator(device=device).manual_seed(11)
    pictures = None
    if made.get("picture"):
        table = np.load(args.export)
        size = float(table["size"])
        drawing = [int(str(key).split("|")[0]) for key in queries["key"]]
        cache = {}

        def pictures(rows):                                    # the query's own picture, reduced to the tower's size
            out = []
            for row in rows:
                index = drawing[row]
                if index not in cache:
                    full = F.picture_input(torch.from_numpy(table[f"rgb_{index}"])[None].to(device))
                    cache[index] = torch.nn.functional.adaptive_avg_pool2d(full, T.outline1d.PICTURE)[0]
                out.append(cache[index])
            return torch.stack(out)
    scene = None
    if made.get("scene"):
        scene = np.load(args.scene_file)
        assert list(scene["key"]) == list(queries["key"])
    if made.get("many"):
        model.mode = args.answer
    one, every, alike, fit, votes = [], [], [], [], []
    for start in range(0, len(xy), 256):
        part = slice(start, start + 256)
        low, high = xy[part].amin(1, keepdim=True), xy[part].amax(1, keepdim=True)
        centre = (low + high) / 2
        scale = ((high - low).amax(2, keepdim=True) / 2).clamp_min(1e-3)
        batch = {"xy": xy[part], "flag": flag[part], "t": t[part], "chord": chord[part]}
        if grids is not None:                                  # the room under the cover, as in training
            window = (high - low).amax(2, keepdim=True).clamp_min(1e-3)
            batch["room"] = T.room_of(xy[part], flag[part] > 0.5, T.unpack_grids(grids[part]),
                                      lambda spots: (spots - centre) / window)
        if library is not None:
            batch["cands"] = library.read(batch)
            tags = batch["cands"].reshape(len(batch["cands"]), 10, 4, -1)[:, :, 2:, 0]      # [B, 10, (similarity, miss)]
            alike.append(tags[:, 0, 0].float().cpu().numpy())
            fit.append(tags[:, :, 1].amin(1).float().cpu().numpy())
            if args.blank:
                batch["cands"] = torch.zeros_like(batch["cands"])
        if scene is not None:
            import outline_scene

            near, above, valid = (torch.from_numpy(scene[k][start:start + 256]).to(device) for k in ("near", "above", "valid"))
            if args.flip:
                above = -above
            if args.no_scene:
                valid = torch.zeros_like(valid)
            batch["scene"] = outline_scene.pack(outline_scene.framed(xy[part], near), above, valid)
        base, guess, _ = F.inputs(batch, grids is not None)
        if made.get("judge"):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                seen_votes = model(F.flow_input(base, torch.zeros_like(guess), torch.zeros(len(guess), device=device)))[0]
            votes.append(torch.softmax(seen_votes.float(), 1).cpu().numpy())
        if pictures is not None:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                extra = model.tower(pictures(range(*part.indices(len(xy)))), xy[part] / (size / 2) - 1)
            base = torch.cat([base, extra.float()], dim=1)
        on = (flag[part] > 0.5).float()
        back = lambda offsets: torch.where(on[..., None] > 0.5, (guess + offsets) * scale + centre, xy[part])
        once = saved.get("noise", F.NOISE) == 0                # a one-pass model: one answer, read in one go
        tries = [F.sample(model, base, on, 1 if once else args.steps, generator, saved.get("noise"))
                 for _ in range(1 if once else args.samples)]
        one.append(back(tries[0][1]))
        every.append(torch.stack([back(state) for state, _ in tries], 1))
    one, every = torch.cat(one).cpu().numpy().astype(np.float32), torch.cat(every).cpu().numpy().astype(np.float32)
    Path(args.out_prefix).parent.mkdir(parents=True, exist_ok=True)
    for name, completed in (("one", one), ("sample", every[:, 0]), ("mean", every.mean(1))) if like else ():
        np.savez_compressed(f"{args.out_prefix}_{name}.npz", **{**like, "completed": completed, "step": saved.get("step", -1)})
    more = {"alike": np.concatenate(alike), "fit": np.concatenate(fit)} if alike else {}
    if votes:
        more["votes"] = np.concatenate(votes)
    np.savez_compressed(f"{args.out_prefix}_all.npz", key=queries["key"], samples=every, one=one, **more)
    spread = float(np.median(np.linalg.norm(every - every.mean(1, keepdims=True), axis=3).max(axis=(1, 2))))
    print(f"[FLOW PREDICT] {len(one)} queries, {args.samples} samples of {args.steps} steps, checkpoint of step "
          f"{saved.get('step')}; median largest distance of a sample from the mean {spread:.2f} px -> {args.out_prefix}_*.npz",
          flush=True)


if __name__ == "__main__":
    main()
