import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2, ResNet50
from src.augmentation import get_augmentation_model

IMG_SHAPE = (224, 224, 3)


def build_baseline_cnn(num_classes=15, input_shape=IMG_SHAPE):
    """
    Lightweight baseline CNN for benchmarking against transfer learning.
    Expects input images normalized to [0, 1].
    """
    augmentation = get_augmentation_model()

    inputs = layers.Input(shape=input_shape)
    x = augmentation(inputs)

    x = layers.Conv2D(32, (3, 3), activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Conv2D(64, (3, 3), activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Conv2D(128, (3, 3), activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs, name="baseline_cnn")
    return model


def build_transfer_model(
    num_classes=15,
    input_shape=IMG_SHAPE,
    backbone="mobilenetv2",
    fine_tune=False,
    fine_tune_at=100,
):
    """
    Transfer learning model using MobileNetV2 (default, lightweight) or ResNet50.
    Expects input images normalized to [0, 1].
    """
    augmentation = get_augmentation_model()

    inputs = layers.Input(shape=input_shape)
    x = augmentation(inputs)

    if backbone.lower() == "mobilenetv2":
        # Convert [0, 1] -> [-1, 1] for MobileNetV2
        x = layers.Rescaling(scale=2.0, offset=-1.0)(x)
        base_model = MobileNetV2(
            input_shape=input_shape,
            include_top=False,
            weights="imagenet",
        )
    elif backbone.lower() == "resnet50":
        # Convert [0, 1] -> [0, 255] then apply ResNet50 Caffe preprocessing
        x = layers.Rescaling(scale=255.0)(x)
        x = tf.keras.applications.resnet50.preprocess_input(x)
        base_model = ResNet50(
            input_shape=input_shape,
            include_top=False,
            weights="imagenet",
        )
    else:
        raise ValueError(f"Unsupported backbone: {backbone}")

    # Freeze base model initially
    base_model.trainable = fine_tune
    if fine_tune:
        for layer in base_model.layers[:fine_tune_at]:
            layer.trainable = False

    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs, name=f"plant_disease_{backbone.lower()}")
    return model


if __name__ == "__main__":
    model = build_transfer_model(num_classes=15, backbone="mobilenetv2")
    model.summary()
    print("\nModel built successfully!")