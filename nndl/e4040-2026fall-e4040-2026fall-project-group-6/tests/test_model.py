"""Run the M2 smoke checks with python -m unittest discover -s tests."""

import math
import unittest

import tensorflow as tf
from tensorflow import keras

from src.model import HEADS, build_grconvnet, compile_grconvnet


class ModelSmokeTests(unittest.TestCase):
    def test_modalities_and_parameter_counts(self):
        for channels, expected_parameters in ((1, 1893124), (3, 1898308), (4, 1900900)):
            with self.subTest(channels=channels):
                model = build_grconvnet(channels)
                outputs = model(tf.zeros((1, 224, 224, channels)), training=False)
                self.assertEqual(set(outputs), set(HEADS))
                for value in outputs.values():
                    self.assertEqual(tuple(value.shape), (1, 224, 224, 1))
                    self.assertTrue(bool(tf.reduce_all(tf.math.is_finite(value))))
                self.assertEqual(
                    sum(math.prod(weight.shape) for weight in model.trainable_weights),
                    expected_parameters,
                )

    def test_decoder_alignment(self):
        model = build_grconvnet()
        # A stride-two, 4x4 kernel at input (10, 12) starts at
        # (20 - padding, 24 - padding) in PyTorch output coordinates.
        for stage, input_size, channels, padding, output_size in (
            (1, 56, 128, 1, 113),
            (2, 113, 64, 2, 225),
        ):
            with self.subTest(stage=stage):
                convolution = model.get_layer(f"decoder_conv{stage}")
                crop = model.get_layer(f"decoder_crop{stage}")
                kernel, bias = convolution.get_weights()
                convolution.set_weights([tf.ones_like(kernel), tf.zeros_like(bias)])
                impulse = tf.scatter_nd([[0, 10, 12, 0]], [1.0], (1, input_size, input_size, channels))
                output = crop(convolution(impulse))
                self.assertEqual(tuple(output.shape[1:3]), (output_size, output_size))
                expected = [
                    [row, col]
                    for row in range(20 - padding, 24 - padding)
                    for col in range(24 - padding, 28 - padding)
                ]
                self.assertEqual(tf.where(output[0, :, :, 0] > 0).numpy().tolist(), expected)

    def test_one_training_step(self):
        keras.utils.set_random_seed(0)
        model = build_grconvnet()
        compile_grconvnet(model)
        inputs = tf.random.uniform((1, 224, 224, 4))
        targets = {name: tf.zeros((1, 224, 224, 1)) for name in HEADS}
        targets["cos"] = tf.ones_like(targets["cos"])
        kernel = model.get_layer("cos").kernel
        before = tf.identity(kernel)

        result = model.train_on_batch(inputs, targets, return_dict=True)

        self.assertTrue(math.isfinite(result["loss"]))
        self.assertEqual(int(model.optimizer.iterations.numpy()), 1)
        self.assertTrue(bool(tf.reduce_any(before != kernel)))
