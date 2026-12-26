"""Deterministic, on-the-fly RGB augmentation support for Assignment 2."""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np


class ImageGenerator(object):
    """Own validated data, deterministic shuffling, and safe policy plumbing."""

    def __init__(self, images: np.ndarray, labels: np.ndarray, seed: int = 4040):
        checked_images = self._validate_images(images)
        checked_labels = np.asarray(labels)
        if checked_labels.ndim != 1:
            raise ValueError("labels must be a one-dimensional integer array")
        if checked_labels.dtype.kind not in "iu":
            raise ValueError("labels must use an integer dtype")
        if checked_images.shape[0] != checked_labels.shape[0]:
            raise ValueError("images and labels must contain the same number of samples")
        if checked_images.shape[0] == 0:
            raise ValueError("ImageGenerator requires at least one sample")

        self.x = checked_images.copy()
        self.y = checked_labels.astype(np.int64, copy=True)
        self.N = int(self.x.shape[0])
        self.height = int(self.x.shape[1])
        self.width = int(self.x.shape[2])
        self.channels = int(self.x.shape[3])
        self.seed = int(seed)
        self._rng = np.random.RandomState(self.seed)

    @staticmethod
    def _validate_images(images: np.ndarray) -> np.ndarray:
        array = np.asarray(images)
        if array.ndim != 4 or array.shape[-1] != 3:
            raise ValueError("images must have NHWC shape (N, H, W, 3)")
        if array.dtype != np.float32:
            raise ValueError("images must use float32")
        if not np.isfinite(array).all():
            raise ValueError("images must contain only finite values")
        if array.size and (float(array.min()) < 0.0 or float(array.max()) > 1.0):
            raise ValueError("images must be normalized to the range [0, 1]")
        return array

    @classmethod
    def _validate_transform(cls, before: np.ndarray, after: np.ndarray) -> np.ndarray:
        checked = cls._validate_images(after)
        if checked.shape != before.shape:
            raise ValueError("augmentation must preserve NHWC shape and channels")
        return checked

    def show(
        self,
        images: np.ndarray,
        labels: Optional[np.ndarray] = None,
        class_names: Optional[Sequence[str]] = None,
        limit: int = 16,
    ):
        """Display up to *limit* RGB images and return the Matplotlib figure."""

        checked = self._validate_images(images)
        count = min(int(limit), checked.shape[0])
        if count < 1:
            raise ValueError("show requires at least one image")
        if labels is not None and len(labels) < count:
            raise ValueError("labels must cover every displayed image")
        columns = min(4, count)
        rows = int(np.ceil(count / float(columns)))
        figure, axes = plt.subplots(rows, columns, figsize=(3 * columns, 3 * rows))
        axes_array = np.asarray(axes).reshape(-1)
        for index, axis in enumerate(axes_array):
            axis.axis("off")
            if index >= count:
                continue
            axis.imshow(checked[index])
            if labels is not None:
                label = int(labels[index])
                title = class_names[label] if class_names is not None else str(label)
                axis.set_title(title)
        figure.tight_layout()
        return figure

    def rotate90(self, images: np.ndarray, k: int = 1) -> np.ndarray:
        """Instructor demo: rotate square images by a multiple of 90 degrees."""

        checked = self._validate_images(images)
        if checked.shape[1] != checked.shape[2]:
            raise ValueError("quarter-turn rotation requires square images")
        if not isinstance(k, (int, np.integer)):
            raise ValueError("k must be an integer number of quarter turns")
        rotated = np.rot90(checked, k=int(k), axes=(1, 2)).copy()
        return self._validate_transform(checked, rotated)

    def flip(self, images: np.ndarray, mode: str) -> np.ndarray:
        """Student TODO: implement h, v, and hv flips without changing shape."""

        #######################################################################
        # TODO: Return a float32 NHWC copy flipped horizontally ("h"),       #
        # vertically ("v"), or in both directions ("hv").                  #
        #######################################################################
        # raise NotImplementedError
        checked = self._validate_images(images)

        if mode == "h":
            flipped = np.flip(checked, axis=2).copy()
        elif mode == "v":
            flipped = np.flip(checked, axis=1).copy()
        elif mode == "hv":
            flipped = np.flip(checked, axis=(1, 2)).copy()
        else:
            raise ValueError("mode must be 'h', 'v', or 'hv'")

        return self._validate_transform(checked, flipped)

    def brightness(self, images: np.ndarray, factor: float) -> np.ndarray:
        """Student TODO: scale brightness and clip the result to [0, 1]."""

        #######################################################################
        # TODO: Multiply a copy by factor, clip to [0, 1], and preserve       #
        # float32 dtype, NHWC shape, and all three channels.                  #
        #######################################################################
        # raise NotImplementedError
        checked = self._validate_images(images)

        brightened = checked.copy() * np.float32(factor)
        brightened = np.clip(brightened, 0.0, 1.0).astype(np.float32)

        return self._validate_transform(checked, brightened)

    @staticmethod
    def _probability(policy: Dict[str, object], key: str, default: float) -> float:
        value = float(policy.get(key, default))
        if value < 0.0 or value > 1.0:
            raise ValueError("{} must be between 0 and 1".format(key))
        return value

    def apply_policy(self, images: np.ndarray, policy: Dict[str, object]) -> np.ndarray:
        """Compose validated student transforms on a batch copy."""

        checked = self._validate_images(images)
        if not isinstance(policy, dict):
            raise ValueError("policy must be a dictionary")
        allowed = {
            "flip_mode",
            "flip_probability",
            "brightness_factor",
            "brightness_probability",
        }
        unknown = sorted(set(policy).difference(allowed))
        if unknown:
            raise ValueError("unknown policy key(s): {}".format(", ".join(unknown)))

        result = checked.copy()
        if "flip_mode" in policy:
            mode = str(policy["flip_mode"])
            if mode not in ("h", "v", "hv"):
                raise ValueError("flip_mode must be h, v, or hv")
            probability = self._probability(policy, "flip_probability", 1.0)
            mask = self._rng.rand(result.shape[0]) < probability
            if mask.any():
                transformed = self.flip(result[mask].copy(), mode)
                result[mask] = self._validate_transform(result[mask], transformed)

        if "brightness_factor" in policy:
            factor = float(policy["brightness_factor"])
            if factor < 0.8 or factor > 1.2:
                raise ValueError("brightness_factor must be mild: between 0.8 and 1.2")
            probability = self._probability(policy, "brightness_probability", 1.0)
            mask = self._rng.rand(result.shape[0]) < probability
            if mask.any():
                transformed = self.brightness(result[mask].copy(), factor)
                result[mask] = self._validate_transform(result[mask], transformed)

        return self._validate_transform(checked, result)

    def next_batch_gen(
        self,
        batch_size: int,
        shuffle: bool = True,
        policy: Optional[Dict[str, object]] = None,
    ):
        """Yield every sample once per epoch, including a smaller final batch."""

        if not isinstance(batch_size, (int, np.integer)) or int(batch_size) <= 0:
            raise ValueError("batch_size must be a positive integer")
        batch_size = int(batch_size)
        indices = np.arange(self.N)
        if shuffle:
            self._rng.shuffle(indices)

        while True:
            for start in range(0, self.N, batch_size):
                batch_indices = indices[start : start + batch_size]
                batch_images = self.x[batch_indices].copy()
                batch_labels = self.y[batch_indices].copy()
                if policy is not None:
                    batch_images = self.apply_policy(batch_images, policy)
                yield batch_images, batch_labels
            if shuffle:
                self._rng.shuffle(indices)
