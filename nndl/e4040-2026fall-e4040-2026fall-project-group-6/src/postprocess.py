"""Decode one Cornell crop's GR-ConvNet predictions."""

import numpy as np
from skimage.feature import peak_local_max
from skimage.filters import gaussian


def _image_map(values):
    image = np.asarray(values, dtype=float)
    if image.ndim == 3 and image.shape[-1] == 1:
        image = image[..., 0]
    if image.ndim != 2 or not image.size or not np.isfinite(image).all():
        raise ValueError("Expected a finite, nonempty (H, W) or (H, W, 1) map.")
    return image


def decode_maps(quality, cos, sin, width):
    quality, cos, sin, width = map(_image_map, (quality, cos, sin, width))
    if not quality.shape == cos.shape == sin.shape == width.shape:
        raise ValueError("All prediction maps must have the same shape.")

    angle = np.arctan2(sin, cos) / 2
    return (
        gaussian(quality, sigma=2, preserve_range=True),
        gaussian(angle, sigma=2, preserve_range=True),
        gaussian(width * 112, sigma=1, preserve_range=True),
    )


def best_grasp(quality, angle, opening):
    peaks = peak_local_max(quality, min_distance=20, threshold_abs=0.2, num_peaks=1)
    if not peaks.size:
        return None

    row, col = peaks[0]
    width = opening[row, col]
    if width <= 0:
        return None

    theta = angle[row, col]
    along = width / 2 * np.array([np.cos(theta), -np.sin(theta)])
    across = width / 4 * np.array([np.sin(theta), np.cos(theta)])
    center = np.array([col, row])
    return np.array([
        center - along - across,
        center + along - across,
        center + along + across,
        center - along + across,
    ])
