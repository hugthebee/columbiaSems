from tensorflow import keras
from tensorflow.keras import layers

HEADS = ("quality", "cos", "sin", "width")

def build_grconvnet(input_channels=4, dropout_rate=0.1):
    if input_channels not in (1, 3, 4):
        raise ValueError("Expected 1 (depth), 3 (RGB), or 4 (depth + RGB) channels.")

    inputs = keras.Input((224, 224, input_channels), name="image")
    features = inputs
    for index, (filters, kernel, stride) in enumerate(
        ((32, 9, 1), (64, 4, 2), (128, 4, 2)), start=1
    ):
        features = layers.Conv2D(
            filters, kernel, strides=stride, padding="same", name=f"encoder_conv{index}"
        )(features)
        features = layers.ReLU()(layers.BatchNormalization(
            momentum=0.9, epsilon=1e-5, name=f"encoder_bn{index}"
        )(features))

    for index in range(1, 6):
        prefix = f"residual{index}"
        residual = layers.Conv2D(128, 3, padding="same", name=f"{prefix}_conv1")(features)
        residual = layers.BatchNormalization(
            momentum=0.9, epsilon=1e-5, name=f"{prefix}_bn1"
        )(residual)
        residual = layers.ReLU()(residual)
        residual = layers.Conv2D(128, 3, padding="same", name=f"{prefix}_conv2")(residual)
        residual = layers.BatchNormalization(
            momentum=0.9, epsilon=1e-5, name=f"{prefix}_bn2"
        )(residual)
        features = layers.Add(name=f"{prefix}_add")([features, residual])

    for index, (filters, crop) in enumerate(((64, (1, 0)), (32, (2, 1))), start=1):
        features = layers.Conv2DTranspose(
            filters, 4, strides=2, padding="valid", name=f"decoder_conv{index}"
        )(features)
        features = layers.Cropping2D((crop, crop), name=f"decoder_crop{index}")(features)
        features = layers.BatchNormalization(
            momentum=0.9, epsilon=1e-5, name=f"decoder_bn{index}"
        )(features)
        features = layers.ReLU()(features)

    features = layers.Conv2DTranspose(32, 9, padding="same", name="decoder_conv3")(features)
    outputs = {}
    for name in HEADS:
        head_input = layers.Dropout(dropout_rate, name=f"{name}_dropout")(features)
        outputs[name] = layers.Conv2D(1, 2, padding="valid", name=name)(head_input)
    return keras.Model(inputs, outputs, name="grconvnet")


def compile_grconvnet(model, learning_rate=1e-3):
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate, epsilon=1e-8),
        loss={name: keras.losses.Huber(delta=1.0) for name in HEADS},
    )
