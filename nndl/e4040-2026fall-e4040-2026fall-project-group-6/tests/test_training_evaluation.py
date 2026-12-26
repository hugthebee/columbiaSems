import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import tensorflow as tf
from tensorflow import keras

from src.evaluate import cornell_examples, evaluate, evaluate_checkpoint
from src.grasp import GraspRect
from src.model import HEADS
from src.train import train


def synthetic_model(channels):
    inputs = keras.Input((64, 64, channels))
    outputs = {}
    for index, name in enumerate(HEADS):
        kernel = np.eye(channels, dtype=np.float32)[:, index].reshape(1, 1, channels, 1)
        outputs[name] = keras.layers.Conv2D(
            1, 1, name=name, kernel_initializer=keras.initializers.Constant(kernel)
        )(inputs)
    return keras.Model(inputs, outputs)


class TrainingEvaluationTests(unittest.TestCase):
    def test_cornell_adapter_preserves_corner_order(self):
        xy = np.array([[12, 30], [40, 28], [42, 42], [14, 44]])
        image = np.zeros((64, 64, 4), dtype=np.float32)
        items = [{"id": "0100", "x": image, "rects": [GraspRect(xy[:, ::-1])]}]
        [(image_id, adapted_image, rectangles)] = cornell_examples(items)
        self.assertEqual(image_id, "0100")
        self.assertIs(adapted_image, image)
        np.testing.assert_array_equal(rectangles[0], xy)

    def test_validation_metrics_and_best_checkpoint_round_trip(self):
        rows, cols = np.indices((64, 64))
        peak = np.exp(-((rows - 32)**2 + (cols - 32)**2) / 32)
        ones = np.ones_like(peak)
        image = np.stack((peak, ones, np.zeros_like(peak), ones / 2), axis=-1).astype(np.float32)
        blank = image.copy()
        blank[..., 0] = 0
        rectangle = np.array([[4, 18], [60, 18], [60, 46], [4, 46]])
        validation = [("hit", image, [rectangle]), ("miss", blank, [rectangle])]

        targets = {name: image[None, ..., index:index + 1] for index, name in enumerate(HEADS)}
        targets["width"] = targets["width"] * 0.9
        dataset = tf.data.Dataset.from_tensors((image[None, ...], targets))
        options = tf.data.Options()
        options.threading.private_threadpool_size = 1
        dataset = dataset.with_options(options)

        with TemporaryDirectory() as temporary:
            output = Path(temporary) / "run"
            checkpoint = train(
                dataset, validation, output, epochs=2, seed=7,
                model_builder=synthetic_model, verbose=0,
            )
            best = json.loads((output / "best.json").read_text())
            epochs = [json.loads(line) for line in (output / "epochs.jsonl").read_text().splitlines()]
            restored = evaluate_checkpoint(checkpoint, validation)
            restored_training_model = keras.models.load_model(checkpoint)

            self.assertEqual([row["optimizer_steps"] for row in epochs], [1, 2])
            self.assertTrue(all(np.isfinite(row["loss"]) for row in epochs))
            self.assertEqual(best["epoch"], 1)
            self.assertEqual(int(restored_training_model.optimizer.iterations.numpy()), 1)
            self.assertEqual(restored["accuracy"], best["val_grasp_accuracy"])
            self.assertEqual((restored["correct"], restored["total"]), (1, 2))
            self.assertEqual([record["image_id"] for record in restored["records"]], ["hit", "miss"])
            self.assertIsNotNone(restored["records"][0]["prediction"])
            self.assertIsNone(restored["records"][1]["prediction"])

    def test_empty_evaluation_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "at least one"):
            evaluate(None, [])
