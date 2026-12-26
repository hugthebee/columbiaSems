import unittest
from unittest.mock import Mock, patch

import numpy as np
import tensorflow as tf

from src import augment
from src.data import make_eval_items, make_train_dataset, make_training_example


class LightingTests(unittest.TestCase):
    def setUp(self):
        size = 32
        values = np.tile(np.linspace(100, 150, size, dtype=np.uint8), (size, 1))
        rgb = np.repeat(values[..., None], 3, axis=-1)
        depth = np.linspace(-0.5, 0.5, size**2, dtype=np.float32).reshape(size, size)
        rectangle = np.array([[[12, 8], [12, 24], [20, 24], [20, 8]]], dtype=np.float32)
        self.cache = {
            "ids": ["0100", "0101"], "size": size,
            "rgb": np.stack([rgb, rgb]), "depth": np.stack([depth, depth]),
            "rects": [rectangle, rectangle],
        }

    def batch(self, lighting):
        dataset = make_train_dataset(
            self.cache, ["0100", "0101"], "rgbd", batch_size=2,
            geometric=False, lighting=lighting, seed=7, shuffle=False, repeat=False,
        )
        options = tf.data.Options()
        options.threading.private_threadpool_size = 1
        return next(iter(dataset.with_options(options)))

    def test_brightness_survives_centering_in_evaluation(self):
        def items(condition=None, modality="rgbd"):
            return make_eval_items(self.cache, ["0100"], modality, lighting_condition=condition)[0]

        clean = items()
        for condition, shift in augment.BRIGHTNESS_SHIFTS.items():
            with self.subTest(condition=condition):
                perturbed = items(condition)
                np.testing.assert_allclose(perturbed["x"][..., 1:] - clean["x"][..., 1:], shift, atol=1e-6)
                np.testing.assert_array_equal(perturbed["x"][..., 0], clean["x"][..., 0])
                np.testing.assert_array_equal(perturbed["rects"][0].points, clean["rects"][0].points)
                np.testing.assert_array_equal(items(condition, "rgb")["x"], perturbed["x"][..., 1:])

    def test_train_brightness_uses_pre_transform_mean_in_both_loaders(self):
        clean, clean_targets = self.batch(False)
        with patch.object(augment, "random_lighting_tf", lambda rgb, seed: rgb + 0.15):
            bright, targets = self.batch(True)
        np.testing.assert_allclose(bright[..., 1:] - clean[..., 1:], 0.15, atol=1e-6)
        np.testing.assert_array_equal(bright[..., 0], clean[..., 0])
        for name in targets:
            np.testing.assert_array_equal(targets[name], clean_targets[name])

        clean, clean_targets = make_training_example(
            self.cache, 0, "rgbd", np.random.default_rng(7), geometric=False,
        )
        with patch.object(augment, "random_lighting", lambda rgb, rng: rgb + 0.15):
            bright, targets = make_training_example(
                self.cache, 0, "rgbd", np.random.default_rng(7), geometric=False, lighting=True,
            )
        np.testing.assert_allclose(bright[..., 1:] - clean[..., 1:], 0.15, atol=1e-6)
        np.testing.assert_array_equal(bright[..., 0], clean[..., 0])
        for name in targets:
            np.testing.assert_array_equal(targets[name], clean_targets[name])

    def test_stateless_training_preserves_depth_and_labels(self):
        clean, clean_targets = self.batch(False)
        lit, targets = self.batch(True)
        repeat, _ = self.batch(True)
        np.testing.assert_array_equal(lit, repeat)
        self.assertFalse(np.array_equal(lit[..., 1:], clean[..., 1:]))
        np.testing.assert_array_equal(lit[..., 0], clean[..., 0])
        for name in targets:
            np.testing.assert_array_equal(targets[name], clean_targets[name])

    def test_fixed_shadow_matches_across_order_and_modalities(self):
        kwargs = {"lighting_condition": "shadow", "lighting_seed": 23}
        first, second = make_eval_items(self.cache, ["0100", "0101"], "rgbd", **kwargs)
        second_rgb, first_rgb = make_eval_items(self.cache, ["0101", "0100"], "rgb", **kwargs)
        depth, = make_eval_items(self.cache, ["0100"], "depth", **kwargs)
        np.testing.assert_array_equal(first["x"][..., 1:], first_rgb["x"])
        np.testing.assert_array_equal(second["x"][..., 1:], second_rgb["x"])
        np.testing.assert_array_equal(depth["x"][..., 0], self.cache["depth"][0])
        np.testing.assert_array_equal(first["rects"][0].points, self.cache["rects"][0][0])
        self.assertFalse(np.array_equal(first_rgb["x"], second_rgb["x"]))
        clean, = make_eval_items(self.cache, ["0100"], "rgb")
        multiplier = (first_rgb["x"] + self.cache["rgb"][0].mean() / 255) / (self.cache["rgb"][0] / 255)
        self.assertGreater(np.count_nonzero((multiplier > 0.51) & (multiplier < 0.99)), 0)
        self.assertLess(first_rgb["x"].mean(), clean["x"].mean())

    def test_numpy_training_transforms_are_reproducible_and_clipped(self):
        rgb = self.cache["rgb"][0].astype(np.float32) / 255
        first = augment.random_lighting(rgb, np.random.default_rng(3))
        repeat = augment.random_lighting(rgb, np.random.default_rng(3))
        np.testing.assert_array_equal(first, repeat)
        self.assertFalse(np.array_equal(first, rgb))
        self.assertEqual(first.dtype, np.float32)
        self.assertTrue(np.all((0 <= first) & (first <= 1)))

    def test_contrast_scales_distance_from_mean(self):
        rgb = self.cache["rgb"][0].astype(np.float32) / 255
        rng = Mock()
        rng.random.side_effect = [0.9, 0.1, 0.9]
        rng.uniform.return_value = 1.4
        result = augment.random_lighting(rgb, rng)
        np.testing.assert_allclose(result - result.mean(), 1.4 * (rgb - rgb.mean()), atol=1e-6)
