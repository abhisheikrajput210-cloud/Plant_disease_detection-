
import tensorflow as tf
from tensorflow.keras import layers


def get_augmentation_model():

    augmentation = tf.keras.Sequential([

        # Random rotation
        layers.RandomRotation(
            factor=0.15
        ),

        # Horizontal flipping
        layers.RandomFlip(
            mode="horizontal"
        ),

        # Vertical flipping
        layers.RandomFlip(
            mode="vertical"
        ),

        # Random zoom
        layers.RandomZoom(
            height_factor=0.15,
            width_factor=0.15
        ),

        # Random brightness
        layers.RandomBrightness(
            factor=0.15,
            value_range=(0, 1)
        )

    ], name="data_augmentation")

    return augmentation


if __name__ == "__main__":

    augmentation = get_augmentation_model()

    dummy_image = tf.random.uniform(
        shape=(1, 224, 224, 3),
        minval=0,
        maxval=1
    )

    augmented_image = augmentation(
        dummy_image,
        training=True
    )

    print("Original shape:", dummy_image.shape)
    print("Augmented shape:", augmented_image.shape)
    print("Augmentation pipeline working successfully!")
