from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from covid_cxr import images


def encoded(image: Image.Image, kind: str = "PNG", **options: object) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, kind, **options)
    return buffer.getvalue()


def chest(seed: int = 0, size: int = 300) -> np.ndarray:
    """A smooth random picture, enough like an X-ray for hashing tests."""
    rng = np.random.default_rng(seed)
    coarse = Image.fromarray((rng.random((12, 12)) * 255).astype(np.uint8))
    return np.asarray(coarse.resize((size, size), Image.Resampling.BICUBIC), dtype=np.uint8)


def test_a_16_bit_image_keeps_its_contrast() -> None:
    ramp = np.linspace(1000, 3000, 200 * 200).reshape(200, 200).astype(np.uint16)

    image = images.decode(encoded(Image.fromarray(ramp)))

    pixels = np.asarray(image)
    assert image.mode == "L"
    assert (pixels.min(), pixels.max()) == (0, 255)  # Pillow alone would clip everything to 255


def test_a_flat_16_bit_image_does_not_divide_by_zero() -> None:
    flat = np.full((50, 50), 1234, dtype=np.uint16)

    assert np.asarray(images.decode(encoded(Image.fromarray(flat)))).max() == 0


@pytest.mark.parametrize("mode", ["RGBA", "P", "LA", "RGB", "L"])
def test_every_stored_format_ends_up_as_grey_or_rgb(mode: str) -> None:
    image = Image.fromarray(chest()).convert(mode)

    decoded = images.decode(encoded(image))

    assert decoded.mode in {"L", "RGB"}
    assert images.grey_square(decoded, 64).shape == (64, 64)
    assert images.legacy_input(decoded).shape == (150, 150, 3)


def test_the_2020_input_is_resized_without_blending_pixels() -> None:
    checker = (np.indices((600, 600)).sum(axis=0) % 2 * 255).astype(np.uint8)

    legacy = images.legacy_input(Image.fromarray(checker))

    assert set(np.unique(legacy)) <= {0, 255}  # nearest neighbour invents no grey


def test_a_resaved_copy_has_nearly_the_same_hash() -> None:
    original = chest(seed=1, size=400)
    smaller = Image.fromarray(original).resize((250, 250), Image.Resampling.BILINEAR)
    copy = images.decode(encoded(smaller, "JPEG", quality=80))

    hashes = [
        images.difference_hash(images.grey_square(Image.fromarray(original), 256)),
        images.difference_hash(images.grey_square(copy, 256)),
        images.difference_hash(images.grey_square(Image.fromarray(chest(seed=2)), 256)),
    ]
    distances = images.hash_distances(hashes)

    assert len(hashes[0]) == 64
    assert distances[0, 1] <= 6
    assert distances[0, 2] > 40
    assert (distances == distances.T).all()
    assert (np.diag(distances) == 0).all()
