"""Instructor-owned Task 4 training loop with an optional augmentation policy."""

from __future__ import annotations

import numpy as np
import tensorflow as tf

from utils.image_generator import ImageGenerator
from utils.neuralnets.cnn.model_LeNet import LeNet


class MyLeNet_trainer(object):
    def __init__(
        self,
        X_train,
        y_train,
        X_val,
        y_val,
        output_size,
        epochs=8,
        batch_size=256,
        lr=1e-3,
        policy=None,
        seed=4040,
        image_generator_cls=ImageGenerator,
    ):
        self.X_train = np.asarray(X_train, dtype=np.float32).copy()
        self.y_train = np.asarray(y_train, dtype=np.int64).copy()
        self.X_val = np.asarray(X_val, dtype=np.float32).copy()
        self.y_val = np.asarray(y_val, dtype=np.int64).copy()
        self.output_size = int(output_size)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.policy = policy
        self.seed = int(seed)
        self.image_generator_cls = image_generator_cls
        if self.output_size <= 1:
            raise ValueError("output_size must be at least 2")
        if self.epochs <= 0 or self.batch_size <= 0:
            raise ValueError("epochs and batch_size must be positive")

        # Validate both splits with the same public invariant owner.
        image_generator_cls(self.X_train, self.y_train, seed=self.seed)
        image_generator_cls(self.X_val, self.y_val, seed=self.seed)

    def init_model(self):
        self.model = LeNet(
            input_shape=tuple(self.X_train.shape[1:]), output_size=self.output_size
        )

    def init_loss(self):
        self.loss_function = tf.keras.losses.SparseCategoricalCrossentropy(
            from_logits=False
        )
        self.train_loss = tf.keras.metrics.Mean(name="train_loss")
        self.train_accuracy = tf.keras.metrics.SparseCategoricalAccuracy(
            name="train_accuracy"
        )
        self.test_loss = tf.keras.metrics.Mean(name="validation_loss")
        self.test_accuracy = tf.keras.metrics.SparseCategoricalAccuracy(
            name="validation_accuracy"
        )

    def init_optimizer(self):
        self.optimizer = tf.keras.optimizers.Adam(learning_rate=self.lr)

    def batch_train_data(self, shuffle=True):
        train_data = self.image_generator_cls(
            self.X_train, self.y_train, seed=self.seed
        )
        self.train_data_next_batch = train_data.next_batch_gen(
            self.batch_size, shuffle=shuffle, policy=self.policy
        )
        self.n_batches = int(np.ceil(train_data.N / float(self.batch_size)))

    def train_step(self, images, labels, training=True):
        with tf.GradientTape() as tape:
            predictions = self.model(images, training=training)
            loss = self.loss_function(labels, predictions)
        gradients = tape.gradient(loss, self.model.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.model.trainable_variables))
        self.train_loss.update_state(
            loss, sample_weight=tf.cast(tf.shape(labels)[0], loss.dtype)
        )
        self.train_accuracy(labels, predictions)

    def test_step(self, images, labels, training=False):
        predictions = self.model(images, training=training)
        loss = self.loss_function(labels, predictions)
        self.test_loss.update_state(
            loss, sample_weight=tf.cast(tf.shape(labels)[0], loss.dtype)
        )
        self.test_accuracy(labels, predictions)

    def train_epoch(self, epoch):
        del epoch
        self.train_loss.reset_state()
        self.train_accuracy.reset_state()
        self.test_loss.reset_state()
        self.test_accuracy.reset_state()
        for _ in range(self.n_batches):
            images, labels = next(self.train_data_next_batch)
            self.train_step(images, labels)
        self.test_step(self.X_val, self.y_val)
        return {
            "loss": float(self.train_loss.result().numpy()),
            "accuracy": float(self.train_accuracy.result().numpy()),
            "val_loss": float(self.test_loss.result().numpy()),
            "val_accuracy": float(self.test_accuracy.result().numpy()),
        }

    def run(self):
        tf.keras.utils.set_random_seed(self.seed)
        self.init_model()
        self.init_loss()
        self.init_optimizer()
        self.batch_train_data()
        history = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []}
        for epoch in range(self.epochs):
            metrics = self.train_epoch(epoch)
            for key, value in metrics.items():
                history[key].append(value)
            print(
                "Epoch {}/{} - loss: {:.4f} - accuracy: {:.4f} - "
                "val_loss: {:.4f} - val_accuracy: {:.4f}".format(
                    epoch + 1,
                    self.epochs,
                    metrics["loss"],
                    metrics["accuracy"],
                    metrics["val_loss"],
                    metrics["val_accuracy"],
                )
            )
        return history
