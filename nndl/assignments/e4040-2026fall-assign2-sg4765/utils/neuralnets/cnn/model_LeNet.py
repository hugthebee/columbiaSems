"""Small LeNet-style model used by Assignment 2 Task 4."""

from tensorflow.keras import Model
from tensorflow.keras.layers import AveragePooling2D, Conv2D, Dense, Flatten


class LeNet(Model):
    """A compact RGB classifier with an explicit output class count."""

    def __init__(self, input_shape, output_size):
        if len(tuple(input_shape)) != 3:
            raise ValueError("input_shape must be (height, width, channels)")
        if int(output_size) <= 1:
            raise ValueError("output_size must be at least 2")
        super(LeNet, self).__init__()
        self.output_size = int(output_size)
        self.conv_layer_1 = Conv2D(
            filters=6,
            kernel_size=(5, 5),
            strides=(1, 1),
            activation="tanh",
            input_shape=tuple(input_shape),
            padding="same",
        )
        self.avgpool_layer_1 = AveragePooling2D(
            pool_size=(2, 2), strides=(2, 2), padding="valid"
        )
        self.flatten_layer = Flatten()
        self.fc_layer_1 = Dense(120, activation="tanh")
        self.fc_layer_2 = Dense(self.output_size, activation="softmax")

    def call(self, inputs, training=False):
        del training
        values = self.conv_layer_1(inputs)
        values = self.avgpool_layer_1(values)
        values = self.flatten_layer(values)
        values = self.fc_layer_1(values)
        return self.fc_layer_2(values)
