"""Training and prediction. The images fit in memory, so everything happens on the device."""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from covid_cxr import metrics, models

VIEWS = ("full", "frame", "centre")
FRAME = 0.10  # the frame is the outer tenth of the image on every side


@dataclass(frozen=True)
class TrainConfig:
    architecture: str = "resnet18"
    image_size: int = 224
    epochs: int = 20
    batch_size: int = 32
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    pretrained: bool = True
    augment: bool = True
    view: str = "full"  # what the network is allowed to see, see ``apply_view``
    seed: int = 0

    def __post_init__(self) -> None:
        if self.view not in VIEWS:
            raise ValueError(f"view must be one of {VIEWS}")
        if self.architecture == "cnn2020" and self.image_size != 150:
            raise ValueError("the 2020 network only takes 150 x 150 images")

    def to_json(self) -> dict[str, object]:
        return asdict(self)


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def apply_view(images: torch.Tensor, view: str) -> torch.Tensor:
    """Black out part of every image of a (N, C, H, W) batch.

    "frame" hides the central 80% x 80%, where the lungs are, and leaves only the border:
    shoulders, arms, the edge of the film, text burnt into the corners. A network that still
    separates the classes from this is not reading lungs. "centre" does the opposite.
    """
    if view == "full":
        return images
    height, width = images.shape[-2:]
    top, bottom = round(height * FRAME), round(height * (1 - FRAME))
    left, right = round(width * FRAME), round(width * (1 - FRAME))
    if view == "frame":
        result = images.clone()
        result[..., top:bottom, left:right] = 0
        return result
    if view == "centre":
        result = torch.zeros_like(images)
        result[..., top:bottom, left:right] = images[..., top:bottom, left:right]
        return result
    raise ValueError(f"view must be one of {VIEWS}")


def resize(images: np.ndarray, size: int) -> torch.Tensor:
    """(N, S, S) 8-bit grey images as an 8-bit tensor of the size the network takes."""
    tensor = torch.from_numpy(np.ascontiguousarray(images))
    if tensor.shape[-1] == size:
        return tensor
    parts = [
        F.interpolate(
            chunk.unsqueeze(1).float(), size=(size, size), mode="bilinear", antialias=True
        )
        for chunk in tensor.split(512)
    ]
    return torch.cat(parts).squeeze(1).round().clamp(0, 255).to(torch.uint8)


def augment(images: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Small random rotation, zoom, shift, brightness and contrast, different for every image.

    No mirroring: the heart is on the left, and a mirrored chest is not a chest that occurs.
    """
    count, device = len(images), images.device

    def spread(limit: float) -> torch.Tensor:
        return (torch.rand(count, generator=generator) * 2 - 1) * limit

    angle, zoom = spread(math.radians(7)), 1 + spread(0.10)
    cosine, sine = torch.cos(angle) / zoom, torch.sin(angle) / zoom
    matrix = torch.stack(
        [
            torch.stack([cosine, -sine, spread(0.12)], dim=1),
            torch.stack([sine, cosine, spread(0.12)], dim=1),
        ],
        dim=1,
    ).to(device)
    grid = F.affine_grid(matrix, list(images.shape), align_corners=False)
    moved = F.grid_sample(images, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    contrast = (1 + spread(0.15)).to(device).view(-1, 1, 1, 1)
    brightness = spread(0.08).to(device).view(-1, 1, 1, 1)
    return ((moved - 0.5) * contrast + 0.5 + brightness).clamp(0, 1)


def prepare(
    batch: torch.Tensor, config: TrainConfig, generator: torch.Generator | None = None
) -> torch.Tensor:
    """From 8-bit grey images on the device to the network's input. Augments if given a generator."""
    images = batch.float().div(255).unsqueeze(1)
    if generator is not None and config.augment:
        images = augment(images, generator)
    images = apply_view(images, config.view).expand(-1, 3, -1, -1)
    mean, std = models.input_normalisation(config.architecture)
    mean_tensor = torch.tensor(mean, device=images.device).view(1, 3, 1, 1)
    std_tensor = torch.tensor(std, device=images.device).view(1, 3, 1, 1)
    return (images - mean_tensor) / std_tensor


@torch.no_grad()
def _logits(model: nn.Module, images: torch.Tensor, config: TrainConfig) -> torch.Tensor:
    model.eval()
    return torch.cat([model(prepare(part, config)) for part in images.split(128)])


def fit(
    train_images: np.ndarray,
    train_labels: np.ndarray,
    validation_images: np.ndarray,
    validation_labels: np.ndarray,
    config: TrainConfig,
    device: torch.device,
    *,
    log: Callable[[str], None] | None = None,
) -> tuple[nn.Module, list[dict[str, float]]]:
    """Train on (N, S, S) 8-bit images and 0/1 labels; keep the epoch with the best validation loss.

    The classes are weighted so that the rarer one counts as much as the other.
    """
    torch.manual_seed(config.seed)
    order = np.random.default_rng(config.seed)
    generator = torch.Generator().manual_seed(config.seed)
    model = models.build(config.architecture, pretrained=config.pretrained).to(device)

    images = resize(train_images, config.image_size).to(device)
    labels = torch.from_numpy(train_labels.astype(np.float32)).to(device)
    validation = resize(validation_images, config.image_size).to(device)
    validation_truth = torch.from_numpy(validation_labels.astype(np.float32)).to(device)
    positives = float(labels.sum())
    weight = torch.tensor((len(labels) - positives) / max(positives, 1.0), device=device)

    steps_per_epoch = math.ceil(len(images) / config.batch_size)
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimiser,
        max_lr=config.learning_rate,
        total_steps=config.epochs * steps_per_epoch,
        pct_start=0.15,
    )
    history: list[dict[str, float]] = []
    best_loss, best_state = math.inf, copy.deepcopy(model.state_dict())
    for epoch in range(1, config.epochs + 1):
        model.train()
        shuffled = torch.from_numpy(order.permutation(len(images))).to(device)
        total, seen = 0.0, 0
        for chosen in shuffled.split(config.batch_size):
            if len(chosen) < 2:  # batch normalisation cannot use a single image
                schedule.step()
                continue
            loss = F.binary_cross_entropy_with_logits(
                model(prepare(images[chosen], config, generator)), labels[chosen], pos_weight=weight
            )
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            schedule.step()
            total += loss.item() * len(chosen)
            seen += len(chosen)
        logits = _logits(model, validation, config)
        validation_loss = float(
            F.binary_cross_entropy_with_logits(logits, validation_truth, pos_weight=weight)
        )
        row = {
            "epoch": float(epoch),
            "train_loss": total / max(seen, 1),
            "validation_loss": validation_loss,
            "validation_auc": metrics.auc(validation_labels, torch.sigmoid(logits).cpu().numpy()),
        }
        history.append(row)
        if validation_loss < best_loss:
            best_loss, best_state = validation_loss, copy.deepcopy(model.state_dict())
        if log:
            log(
                f"epoch {epoch:2d}  train loss {row['train_loss']:.3f}  "
                f"validation loss {validation_loss:.3f}  AUC {row['validation_auc']:.3f}"
            )
    model.load_state_dict(best_state)
    model.eval()
    return model, history


def predict(
    model: nn.Module, images: np.ndarray, config: TrainConfig, device: torch.device
) -> np.ndarray:
    """Probability of COVID-19 for (N, S, S) 8-bit images, seen the way the model was trained."""
    if len(images) == 0:
        return np.empty(0, dtype=np.float32)
    tensor = resize(images, config.image_size).to(device)
    scores: np.ndarray = torch.sigmoid(_logits(model.to(device), tensor, config)).cpu().numpy()
    return scores
