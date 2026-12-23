"""From a file in whatever format the source used to the arrays the networks read."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image

LEGACY_SIZE = 150


def decode(data: bytes) -> Image.Image:
    """Open an image and bring it down to 8 bits per channel, whatever it was stored as.

    X-rays come as 8-bit JPEG, as 16-bit PNG, with a palette or with an alpha channel. Pillow
    would clip a 16-bit image when asked for 8 bits, which turns it white, so those are rescaled
    from their own darkest and brightest pixel first.
    """
    image = Image.open(io.BytesIO(data))
    image.load()
    if image.mode in {"I", "F"} or image.mode.startswith("I;16"):
        pixels = np.asarray(image, dtype=np.float64)
        low, high = float(pixels.min()), float(pixels.max())
        scaled = (pixels - low) / (high - low) * 255 if high > low else np.zeros_like(pixels)
        return Image.fromarray(scaled.round().astype(np.uint8), mode="L")
    if image.mode in {"P", "PA", "RGBA", "LA", "CMYK", "1"}:
        return image.convert("L" if image.mode in {"LA", "1"} else "RGB")
    return image


def grey_square(image: Image.Image, size: int) -> np.ndarray:
    """The whole image as ``size`` x ``size`` grey levels (the aspect ratio is not kept)."""
    resized = image.convert("L").resize((size, size), Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.uint8)


def legacy_input(image: Image.Image) -> np.ndarray:
    """What the 2020 notebook fed its network: 150 x 150 RGB, nearest-neighbour resizing.

    This is what Keras' ``flow_from_directory(target_size=(150, 150))`` did by default. The
    division by 255 happens later, on the device.
    """
    resized = image.convert("RGB").resize((LEGACY_SIZE, LEGACY_SIZE), Image.Resampling.NEAREST)
    return np.asarray(resized, dtype=np.uint8)


def difference_hash(grey: np.ndarray) -> str:
    """A 256-bit perceptual hash, as 64 hex digits.

    The same picture saved at another size or quality gets (nearly) the same hash, which is how
    one X-ray that reached two collections by different routes is found. Each bit says whether a
    cell of a 16 x 16 grid is brighter than its left neighbour.
    """
    small = Image.fromarray(grey).resize((17, 16), Image.Resampling.BILINEAR)
    pixels = np.asarray(small, dtype=np.int16)
    bits = pixels[:, 1:] > pixels[:, :-1]
    return np.packbits(bits).tobytes().hex()


def hash_distances(hashes: list[str]) -> np.ndarray:
    """Number of differing bits between every pair of hashes, as an (N, N) array."""
    packed = np.frombuffer(bytes.fromhex("".join(hashes)), dtype=np.uint8).reshape(len(hashes), -1)
    bits = np.unpackbits(packed, axis=1).astype(np.float32)
    ones = bits.sum(axis=1)
    distances: np.ndarray = ones[:, None] + ones[None, :] - 2 * (bits @ bits.T)
    return distances.round().astype(np.int16)
