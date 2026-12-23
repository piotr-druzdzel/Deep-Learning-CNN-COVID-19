"""The networks: the 2020 architecture, and modern backbones pretrained on ImageNet."""

from __future__ import annotations

import torch
from torch import nn
from torchvision import models as tv

from covid_cxr.legacy import Legacy2020Net

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
ARCHITECTURES = ("cnn2020", "resnet18", "resnet50", "densenet121")


def build(architecture: str, *, pretrained: bool = True) -> nn.Module:
    """A network with one output: the logit of COVID-19."""
    if architecture == "cnn2020":
        return Legacy2020Net()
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
    if isinstance(model, Legacy2020Net):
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
    if architecture == "cnn2020":
        return (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)  # the 2020 notebook only divided by 255
    return IMAGENET_MEAN, IMAGENET_STD
