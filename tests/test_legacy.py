from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from numpy.lib.stride_tricks import sliding_window_view

from covid_cxr import legacy

WEIGHTS_2020 = Path(__file__).parents[1] / "legacy" / "2020" / "CNN_Model_21-Jun-2020_1619.h5"
SHAPES = {
    "conv2d": (3, 3, 3, 32),
    "conv2d_1": (3, 3, 32, 64),
    "conv2d_2": (3, 3, 64, 128),
    "dense": (17 * 17 * 128, 128),
    "dense_1": (128, 1),
}


def write_keras_file(path: Path, seed: int = 0) -> dict[str, np.ndarray]:
    """A file laid out like the one Keras 2.3 saved in 2020, with random weights."""
    rng = np.random.default_rng(seed)
    weights = {}
    with h5py.File(path, "w") as file:
        group = file.create_group("model_weights")
        for layer, shape in SHAPES.items():
            scale = 1 / np.sqrt(np.prod(shape[:-1]))
            kernel = rng.normal(0, scale, shape).astype(np.float32)
            bias = rng.normal(0, 0.1, shape[-1]).astype(np.float32)
            inner = group.create_group(layer).create_group(layer)
            inner.create_dataset("kernel:0", data=kernel)
            inner.create_dataset("bias:0", data=bias)
            weights[f"{layer}/kernel"], weights[f"{layer}/bias"] = kernel, bias
        group.create_group("max_pooling2d")  # layers without weights are in the file too
    return weights


def keras_forward(weights: dict[str, np.ndarray], image: np.ndarray) -> float:
    """The network as Keras computed it, written out in NumPy: channels last, valid padding."""
    maps = image.astype(np.float64)  # (height, width, channels)
    for layer in ("conv2d", "conv2d_1", "conv2d_2"):
        windows = sliding_window_view(maps, (3, 3), axis=(0, 1))  # (h, w, channels, 3, 3)
        maps = np.einsum("hwcij,ijco->hwo", windows, weights[f"{layer}/kernel"])
        maps = np.maximum(maps + weights[f"{layer}/bias"], 0)
        height, width = maps.shape[0] // 2, maps.shape[1] // 2
        maps = maps[: height * 2, : width * 2].reshape(height, 2, width, 2, -1).max(axis=(1, 3))
    hidden = np.maximum(maps.reshape(-1) @ weights["dense/kernel"] + weights["dense/bias"], 0)
    return float((hidden @ weights["dense_1/kernel"] + weights["dense_1/bias"])[0])


def test_the_port_computes_what_keras_computed(tmp_path: Path) -> None:
    weights = write_keras_file(tmp_path / "model.h5")
    model = legacy.load_legacy_model(tmp_path / "model.h5")
    images = np.random.default_rng(1).random((3, 150, 150, 3)).astype(np.float32)

    with torch.no_grad():
        ours = model(torch.from_numpy(images).permute(0, 3, 1, 2)).numpy()

    theirs = [keras_forward(weights, image) for image in images]
    assert ours == pytest.approx(theirs, abs=1e-4)


def test_the_output_is_turned_into_the_probability_of_covid(tmp_path: Path) -> None:
    write_keras_file(tmp_path / "model.h5")
    model = legacy.load_legacy_model(tmp_path / "model.h5")
    images = (np.random.default_rng(2).random((5, 150, 150, 3)) * 255).astype(np.uint8)

    covid = legacy.predict_covid(model, images, torch.device("cpu"), batch=2)

    with torch.no_grad():
        normal = torch.sigmoid(model(torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255))
    assert covid == pytest.approx(1 - normal.numpy(), abs=1e-6)


def test_images_of_another_size_are_refused(tmp_path: Path) -> None:
    write_keras_file(tmp_path / "model.h5")
    model = legacy.load_legacy_model(tmp_path / "model.h5")

    with pytest.raises(ValueError, match="150"):
        legacy.predict_covid(model, np.zeros((1, 224, 224, 3), np.uint8), torch.device("cpu"))


def test_the_weights_saved_in_june_2020_still_load_and_answer_as_they_did() -> None:
    model = legacy.load_legacy_model(WEIGHTS_2020)
    grey = torch.full((1, 3, 150, 150), 128 / 255)
    ramp = torch.linspace(0, 255, 150).to(torch.uint8).float().div(255).expand(1, 3, 150, 150)

    with torch.no_grad():
        answers = [model(grey).item(), model(ramp).item()]

    assert sum(parameter.numel() for parameter in model.parameters()) == 4_828_481
    # Reference values from this port; the port itself was checked against Keras 3.16.
    assert answers == pytest.approx([-2.52570, -4.43660], abs=1e-3)


def test_the_2020_network_is_sure_that_a_black_image_is_covid() -> None:
    model = legacy.load_legacy_model(WEIGHTS_2020)

    score = legacy.predict_covid(model, np.zeros((1, 150, 150, 3), np.uint8), torch.device("cpu"))

    assert score[0] > 0.999
