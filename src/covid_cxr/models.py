"""The networks: a small CNN trained from scratch, and modern backbones pretrained on ImageNet."""

from __future__ import annotations

import torch
from torch import nn
from torchvision import models as tv

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
ARCHITECTURES = ("small_cnn", "resnet18", "resnet50", "densenet121")


class SmallCNN(nn.Module):
    """Three convolution blocks and one hidden dense layer, trained from scratch.

    It takes 150 x 150 images and has 4.8 million weights, most of them in the dense layer.
    """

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
        """One logit per image, for a batch of (3, 150, 150) images scaled to 0..1."""
        maps = self.features(images)
        # The feature maps are flattened in (height, width, channel) order.
        flat = maps.permute(0, 2, 3, 1).flatten(1)
        logits: torch.Tensor = self.classifier(flat).squeeze(1)
        return logits


def build(architecture: str, *, pretrained: bool = True) -> nn.Module:
    """A network with one output: the logit of COVID-19."""
    if architecture == "small_cnn":
        return SmallCNN()
    if architecture == "resnet18":
        resnet = tv.resnet18(weights=tv.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        resnet.fc = nn.Linear(resnet.fc.in_features, 1)
        return _SingleLogit(resnet)
    if architecture == "resnet50":
        resnet = tv.resnet50(weights=tv.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        resnet.fc = nn.Linear(resnet.fc.in_features, 1)
        return _SingleLogit(resnet)
    if architecture == "densenet121":
        densenet = tv.densenet121(
            weights=tv.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        )
        densenet.classifier = nn.Linear(densenet.classifier.in_features, 1)
        return _SingleLogit(densenet)
    raise ValueError(f"unknown architecture {architecture!r}; choose from {ARCHITECTURES}")


class _SingleLogit(nn.Module):
    """Drops the trailing dimension of a one-output classifier."""

    def __init__(self, network: nn.Module) -> None:
        super().__init__()
        self.network = network

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        logits: torch.Tensor = self.network(images).squeeze(1)
        return logits


def last_convolution(model: nn.Module) -> nn.Module:
    """The layer whose feature maps Grad-CAM reads."""
    if isinstance(model, SmallCNN):
        return model.features[7]  # the last convolution, after its ReLU
    network = model.network if isinstance(model, _SingleLogit) else model
    if isinstance(network, tv.ResNet):
        last_block: nn.Module = network.layer4
        return last_block
    if isinstance(network, tv.DenseNet):
        features: nn.Module = network.features
        return features
    raise TypeError(f"no known feature layer in {type(network).__name__}")


def input_normalisation(architecture: str) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Mean and standard deviation the network expects for inputs scaled to 0..1."""
    if architecture == "small_cnn":
        return (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)  # trained from scratch on pixels divided by 255
    return IMAGENET_MEAN, IMAGENET_STD
