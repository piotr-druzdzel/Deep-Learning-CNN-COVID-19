"""The network of the 2020 notebook, rebuilt in PyTorch, with the weights that were saved then.

The 2020 model was trained with Keras 2.3 and saved as HDF5. Its layers are simple enough to
rebuild exactly, so the old weights can be read with ``h5py`` and no TensorFlow is needed. Two
conventions differ between the frameworks and are handled here: the order of the axes of a
convolution kernel, and the order in which a feature map is flattened.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import torch
from torch import nn

from covid_cxr.images import LEGACY_SIZE

# Keras listed the class folders alphabetically: {'covid': 0, 'normal': 1}. The single output of
# the network is therefore the probability of "normal".
OUTPUT_MEANS = "normal"


class Legacy2020Net(nn.Module):
    """Three convolution blocks and one hidden dense layer, as in the 2020 notebook."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(17 * 17 * 128, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 1),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Logit of the class "normal" for a batch of (3, 150, 150) images scaled to 0..1."""
        maps = self.features(images)
        # Keras flattened (height, width, channels); the dense weights expect that order.
        flat = maps.permute(0, 2, 3, 1).flatten(1)
        logits: torch.Tensor = self.classifier(flat).squeeze(1)
        return logits


def read_keras_weights(path: Path) -> dict[str, np.ndarray]:
    """The kernels and biases of a Keras 2 HDF5 file, by layer name."""
    weights: dict[str, np.ndarray] = {}
    with h5py.File(path, "r") as file:
        group = file["model_weights"]
        for layer in group:
            for name, dataset in group[layer].get(layer, {}).items():
                weights[f"{layer}/{name.split(':')[0]}"] = np.asarray(dataset)
    return weights


def load_legacy_model(path: Path) -> Legacy2020Net:
    """The 2020 network with its 2020 weights, in evaluation mode."""
    weights = read_keras_weights(path)
    model = Legacy2020Net()
    convolutions = [layer for layer in model.features if isinstance(layer, nn.Conv2d)]
    dense = [layer for layer in model.classifier if isinstance(layer, nn.Linear)]
    with torch.no_grad():
        for layer, name in zip(convolutions, ("conv2d", "conv2d_1", "conv2d_2"), strict=True):
            # Keras: (height, width, in, out). PyTorch: (out, in, height, width).
            kernel = torch.from_numpy(weights[f"{name}/kernel"]).permute(3, 2, 0, 1)
            assert layer.bias is not None
            layer.weight.copy_(kernel)
            layer.bias.copy_(torch.from_numpy(weights[f"{name}/bias"]))
        for linear, name in zip(dense, ("dense", "dense_1"), strict=True):
            # Keras: (in, out). PyTorch: (out, in).
            linear.weight.copy_(torch.from_numpy(weights[f"{name}/kernel"]).T)
            linear.bias.copy_(torch.from_numpy(weights[f"{name}/bias"]))
    model.eval()
    return model


@torch.no_grad()
def predict_covid(
    model: Legacy2020Net, images: np.ndarray, device: torch.device, *, batch: int = 256
) -> np.ndarray:
    """Probability of COVID-19 for (N, 150, 150, 3) 8-bit images, as the 2020 model saw them."""
    if images.shape[1:] != (LEGACY_SIZE, LEGACY_SIZE, 3):
        raise ValueError(f"expected (N, 150, 150, 3) images, got {images.shape}")
    model = model.to(device).eval()
    scores = []
    for start in range(0, len(images), batch):
        part = torch.from_numpy(images[start : start + batch]).to(device)
        logits = model(part.permute(0, 3, 1, 2).float() / 255)
        scores.append((1 - torch.sigmoid(logits)).cpu().numpy())
    return np.concatenate(scores) if scores else np.empty(0, dtype=np.float32)
