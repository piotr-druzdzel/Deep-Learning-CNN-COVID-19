from __future__ import annotations

import numpy as np
import pytest
import torch

from covid_cxr import metrics, models, train


def test_the_frame_view_hides_the_middle_and_keeps_the_border() -> None:
    images = torch.ones(2, 1, 100, 100)

    frame = train.apply_view(images, "frame")
    centre = train.apply_view(images, "centre")

    assert frame[:, :, 10:90, 10:90].sum() == 0
    assert frame.sum() == 2 * (100 * 100 - 80 * 80)
    assert centre.sum() == 2 * 80 * 80
    assert torch.equal(frame + centre, images)  # together they are the whole image
    assert train.apply_view(images, "full") is images
    assert images.sum() == 2 * 100 * 100  # the input is left alone


def test_an_unknown_view_is_rejected() -> None:
    with pytest.raises(ValueError):
        train.TrainConfig(view="lungs")
    with pytest.raises(ValueError):
        train.apply_view(torch.ones(1, 1, 8, 8), "lungs")


def test_the_small_cnn_only_takes_150_pixel_images() -> None:
    with pytest.raises(ValueError, match="150"):
        train.TrainConfig(architecture="small_cnn", image_size=224)


def test_resizing_keeps_the_type_and_the_range() -> None:
    images = (np.random.default_rng(0).random((5, 64, 64)) * 255).astype(np.uint8)

    resized = train.resize(images, 32)

    assert resized.shape == (5, 32, 32)
    assert resized.dtype == torch.uint8
    assert train.resize(images, 64).shape == (5, 64, 64)


def test_augmentation_is_reproducible_and_stays_in_range() -> None:
    images = torch.rand(8, 1, 64, 64)

    first = train.augment(images, torch.Generator().manual_seed(0))
    again = train.augment(images, torch.Generator().manual_seed(0))
    other = train.augment(images, torch.Generator().manual_seed(1))

    assert torch.equal(first, again)
    assert not torch.equal(first, other)
    assert first.shape == images.shape
    assert first.min() >= 0 and first.max() <= 1


def test_prepare_gives_the_network_three_normalised_channels() -> None:
    batch = torch.full((2, 32, 32), 255, dtype=torch.uint8)
    config = train.TrainConfig(architecture="resnet18", image_size=32, pretrained=False)

    inputs = train.prepare(batch, config)

    assert inputs.shape == (2, 3, 32, 32)
    expected = [
        (1 - mean) / std
        for mean, std in zip(models.IMAGENET_MEAN, models.IMAGENET_STD, strict=True)
    ]
    assert inputs[0, :, 0, 0].tolist() == pytest.approx(expected, abs=1e-5)


def blobs(count: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Images with a bright square in the middle (class 1) or without one (class 0)."""
    rng = np.random.default_rng(seed)
    labels = np.arange(count) % 2
    images = rng.integers(0, 60, (count, 150, 150)).astype(np.uint8)
    images[labels == 1, 50:100, 50:100] += 150
    return images, labels


def test_training_learns_a_simple_difference_and_keeps_the_best_epoch() -> None:
    config = train.TrainConfig(
        architecture="small_cnn",
        image_size=150,
        epochs=3,
        learning_rate=1e-3,
        pretrained=False,
        seed=0,
    )
    device = torch.device("cpu")
    logged: list[str] = []

    model, history = train.fit(*blobs(64, 0), *blobs(32, 1), config, device, log=logged.append)
    test_images, test_labels = blobs(40, 2)
    scores = train.predict(model, test_images, config, device)

    assert len(history) == len(logged) == 3
    assert metrics.auc(test_labels, scores) > 0.95
    assert not model.training
    assert train.predict(model, test_images[:0], config, device).shape == (0,)


def test_a_network_trained_on_the_border_cannot_see_the_middle() -> None:
    """The control works: with the middle hidden, a difference in the middle is invisible."""
    config = train.TrainConfig(
        architecture="small_cnn",
        image_size=150,
        epochs=3,
        learning_rate=1e-3,
        pretrained=False,
        view="frame",
    )
    device = torch.device("cpu")

    model, _ = train.fit(*blobs(64, 0), *blobs(32, 1), config, device)
    test_images, test_labels = blobs(60, 2)

    assert metrics.auc(test_labels, train.predict(model, test_images, config, device)) < 0.75


@pytest.mark.parametrize("architecture", ["resnet18", "densenet121", "small_cnn"])
def test_every_architecture_gives_one_number_per_image(architecture: str) -> None:
    model = models.build(architecture, pretrained=False).eval()
    size = 150 if architecture == "small_cnn" else 64

    with torch.no_grad():
        output = model(torch.zeros(2, 3, size, size))

    assert output.shape == (2,)
    assert isinstance(models.last_convolution(model), torch.nn.Module)


def test_an_unknown_architecture_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown architecture"):
        models.build("vgg")
