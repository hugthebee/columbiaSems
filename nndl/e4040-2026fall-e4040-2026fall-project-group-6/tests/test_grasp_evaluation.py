"""Synthetic tests for decoding and top-1 Cornell rectangle scoring."""

import math
import unittest

import numpy as np

from src.metrics import grasp_matches, rectangle_iou
from src.postprocess import best_grasp, decode_maps


def rectangle(angle=0, center=(80, 80), opening=40, height=20):
    corners = np.array([
        [-opening / 2, -height / 2],
        [opening / 2, -height / 2],
        [opening / 2, height / 2],
        [-opening / 2, height / 2],
    ])
    cos, sin = math.cos(angle), math.sin(angle)
    return corners @ np.array([[cos, -sin], [sin, cos]]) + center


class PostprocessTests(unittest.TestCase):
    def setUp(self):
        rows, cols = np.indices((224, 224))
        self.quality = np.exp(-((rows - 70)**2 + (cols - 100)**2) / 32)
        self.quality += 0.6 * np.exp(-((rows - 120)**2 + (cols - 155)**2) / 32)
        self.cos = np.full_like(self.quality, 0.5)
        self.sin = np.full_like(self.quality, math.sqrt(3) / 2)
        self.width = np.full_like(self.quality, 0.5)

    def test_top_peak_angle_width_and_corner_order(self):
        maps = decode_maps(self.quality[..., None], self.cos, self.sin, self.width)
        self.assertAlmostEqual(maps[1][70, 100], math.pi / 6)
        self.assertAlmostEqual(maps[2][70, 100], 56)
        expected = rectangle(math.pi / 6, center=(100, 70), opening=56, height=28)
        np.testing.assert_allclose(best_grasp(*maps), expected)

    def test_no_grasp_for_low_quality_or_nonpositive_opening(self):
        for quality, width in (
            (np.zeros_like(self.quality), self.width),
            (self.quality, np.zeros_like(self.width)),
        ):
            self.assertIsNone(best_grasp(*decode_maps(quality, self.cos, self.sin, width)))

    def test_mismatched_maps_rejected(self):
        with self.assertRaises(ValueError):
            decode_maps(self.quality, self.cos[:-1], self.sin, self.width)


class RectangleMetricTests(unittest.TestCase):
    def test_identical_disjoint_and_partial_overlap(self):
        target = rectangle()
        self.assertEqual(rectangle_iou(target, target), 1)
        self.assertEqual(rectangle_iou(rectangle(center=(160, 80)), target), 0)
        self.assertAlmostEqual(rectangle_iou(rectangle(center=(100, 80)), target), 21 / 61)

    def test_exact_iou_threshold(self):
        target = rectangle(center=(3.5, 0.5), opening=7, height=1)
        prediction = rectangle(center=(0.5, 0.5), opening=1, height=1)
        self.assertEqual(rectangle_iou(prediction, target), 0.25)
        self.assertFalse(grasp_matches(prediction, [target]))

    def test_exact_angle_threshold_and_wraparound(self):
        target = rectangle()
        self.assertFalse(grasp_matches(rectangle(math.pi / 6), [target]))
        self.assertTrue(grasp_matches(rectangle(math.radians(29)), [target]))
        self.assertTrue(grasp_matches(
            rectangle(math.radians(89)), [rectangle(math.radians(-89))]
        ))

    def test_same_target_must_meet_both_thresholds(self):
        prediction = rectangle()
        wrong_angle = rectangle(math.pi / 2)
        wrong_location = rectangle(center=(160, 80))
        self.assertGreater(rectangle_iou(prediction, wrong_angle), 0.25)
        self.assertFalse(grasp_matches(prediction, [wrong_angle, wrong_location]))
        self.assertTrue(grasp_matches(prediction, [wrong_angle, wrong_location, prediction]))
        self.assertFalse(grasp_matches(prediction, []))
        self.assertFalse(grasp_matches(None, [prediction]))
