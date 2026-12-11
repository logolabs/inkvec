"""Frozen NVIDIA C-RADIOv4-H image features aligned to InkVec geometry."""

import torch
from torch import nn
from torch.nn import functional as F

from layer_graph_model import SPAN_POINTS


RADIO_REPO = "nvidia/C-RADIOv4-H"
RADIO_REVISION = "0057b339059c0b9e1b4ba996f975410ebbfdfcc8"
RADIO_PATCH = 16
RADIO_DIM = 1280
RADIO_SIZE = 512


class RadioEncoder(nn.Module):
    def __init__(self, device, local_only=False, force_bf16=True):
        super().__init__()
        from transformers import AutoModel

        dtype = torch.bfloat16 if torch.device(device).type == "cuda" else torch.float32
        self.encoder = AutoModel.from_pretrained(
            RADIO_REPO, revision=RADIO_REVISION, trust_remote_code=True,
            local_files_only=local_only, torch_dtype=dtype, low_cpu_mem_usage=True,
            use_safetensors=True,
        ).eval().requires_grad_(False).to(device)
        if torch.device(device).type == "cuda" and force_bf16:
            # The pinned HF implementation sets InputConditioner.dtype from its
            # serialized training arguments (float32), independently of weight loading.
            self.encoder.to(dtype=dtype)
            self.encoder.input_conditioner.dtype = dtype

    @torch.inference_mode()
    def forward(self, rgb):
        h, w = rgb.shape[-2:]
        if h % RADIO_PATCH or w % RADIO_PATCH:
            raise ValueError("RADIO input sides must be divisible by 16")
        dtype = next(self.encoder.parameters()).dtype
        output = self.encoder(rgb.to(dtype) / 255)
        _, features = output
        expected = (h // RADIO_PATCH) * (w // RADIO_PATCH)
        if features.shape[1:] != (expected, RADIO_DIM):
            raise ValueError(f"Unexpected RADIO dense feature shape: {features.shape}")
        return features.reshape(rgb.shape[0], h // RADIO_PATCH, w // RADIO_PATCH, RADIO_DIM)


def region_patch_coverage(features, ids, weights, regions):
    """Fractional coverage of each RADIO patch by each silhouette."""
    b, ph, pw, _ = features.shape
    mh, mw, _ = ids.shape[1:]
    y = ((torch.arange(mh, device=ids.device) + 0.5) * ph / mh).long()
    x = ((torch.arange(mw, device=ids.device) + 0.5) * pw / mw).long()
    patch = y[:, None] * pw + x
    index = ids.long() * (ph * pw) + patch[None, ..., None]
    votes = torch.zeros(b, regions * ph * pw, device=ids.device, dtype=torch.float32)
    votes.scatter_add_(1, index.flatten(1), weights.float().flatten(1))
    cells = torch.bincount(patch.flatten(), minlength=ph * pw).clamp_min(1)
    return votes.reshape(b, regions, ph * pw) / (255 * cells)


def span_radio(features, span, valid, size):
    points = span[..., :2 * SPAN_POINTS].float().unflatten(-1, (SPAN_POINTS, 2))
    tangent = (torch.cat((points[..., 1:, :], points[..., -1:, :]), dim=-2)
               - torch.cat((points[..., :1, :], points[..., :-1, :]), dim=-2))
    tangent = F.normalize(tangent, dim=-1)
    left = torch.stack((tangent[..., 1], -tangent[..., 0]), dim=-1)
    bands = points.new_tensor([4, 12, 0, -4, -12]) / size
    grid = points.unsqueeze(-2) + left.unsqueeze(-2) * bands[None, None, None, :, None]
    values = F.grid_sample(features.permute(0, 3, 1, 2).float(),
                           grid.flatten(2, 3) * 2 - 1, padding_mode="border",
                           align_corners=False)
    values = values.unflatten(-1, (SPAN_POINTS, 5)).mean(dim=-2).movedim(1, -1)
    left_values = values[..., :2, :].mean(dim=-2)
    right_values = values[..., 3:, :].mean(dim=-2)
    result = torch.stack((left_values, values[..., 2, :], right_values), dim=-2)
    return (result * valid[..., None, None]).to(features.dtype)


def attach_radio(batch, features, size):
    return {
        **batch,
        "radio_patches": features.flatten(1, 2),
        "radio_coverage": region_patch_coverage(features, batch["map_ids"], batch["map_weights"],
                                               batch["region"].shape[1]),
        "radio_span": span_radio(features, batch["span"], batch["span_valid"], size),
    }
