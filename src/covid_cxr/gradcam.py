"""Grad-CAM: which regions of an image pushed a network towards its answer.

Selvaraju et al., Grad-CAM: visual explanations from deep networks via gradient-based
localization, ICCV 2017. A map like this is a hint, not a proof: it shows where the last feature
maps mattered, at their coarse resolution. The proof that a network ignores the lungs is the
experiment that hides them.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def grad_cam(
    model: nn.Module, layer: nn.Module, inputs: torch.Tensor, *, towards: float = 1.0
) -> np.ndarray:
    """(N, H, W) maps scaled to 0..1 for a batch of network inputs.

    ``towards=1`` explains what raised the output, ``towards=-1`` what lowered it. The 2020
    network's output means "normal", so its evidence for COVID-19 is what lowered it.
    """
    captured: dict[str, torch.Tensor] = {}

    def keep(_module: nn.Module, _inputs: object, output: torch.Tensor) -> None:
        output.retain_grad()
        captured["maps"] = output

    handle = layer.register_forward_hook(keep)
    try:
        model.eval()
        model.zero_grad(set_to_none=True)
        (towards * model(inputs)).sum().backward()
    finally:
        handle.remove()
    maps = captured["maps"]
    assert maps.grad is not None
    weights = maps.grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * maps).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=inputs.shape[-2:], mode="bilinear", align_corners=False)
    cam = cam.squeeze(1)
    cam = cam / cam.amax(dim=(1, 2), keepdim=True).clamp_min(1e-8)
    result: np.ndarray = cam.detach().cpu().numpy()
    return result
