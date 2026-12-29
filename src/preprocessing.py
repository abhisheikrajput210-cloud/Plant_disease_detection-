
import numpy as np
from PIL import Image

# Image configuration
IMAGE_SIZE = (224, 224)


def preprocess_image(image_path):
    """
    Load and preprocess a plant leaf image.

    Steps:
    1. Load image
    2. Convert to RGB
    3. Resize to 224x224
    4. Normalize pixel values between 0 and 1
    5. Return processed image
    """

    # Load image
    image = Image.open(image_path)

    # Convert image into RGB format
    image = image.convert("RGB")

    # Resize image
    image = image.resize(IMAGE_SIZE)

    # Convert image into NumPy array
    image_array = np.array(image, dtype=np.float32)

    # Normalize pixel values
    image_array = image_array / 255.0

    return image_array


def preprocess_for_prediction(image_path):
    """
    Prepare image for model prediction.
    Adds batch dimension.
    """

    image_array = preprocess_image(image_path)

    # Add batch dimension
    image_array = np.expand_dims(image_array, axis=0)

    return image_array
