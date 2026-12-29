from pathlib import Path
import cv2
import numpy as np
import tensorflow as tf
from PIL import Image

from src.preprocessing import preprocess_for_prediction

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
GRADCAM_DIR = BASE_DIR / "outputs" / "gradcam"
GRADCAM_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODELS_DIR / "plant_disease_mobilenetv2.keras"
BACKBONE_LAYER_NAME = "mobilenetv2_1.00_224"


def make_gradcam_heatmap(
    img_array: np.ndarray,
    model: tf.keras.Model,
    pred_index: int | None = None,
) -> np.ndarray:
    """
    Generate a Grad-CAM heatmap for a preprocessed image batch of shape (1, 224, 224, 3)
    with pixel values in [0, 1].
    """
    img_tensor = tf.convert_to_tensor(img_array, dtype=tf.float32)

    backbone_idx = None
    for idx, layer in enumerate(model.layers):
        if layer.name == BACKBONE_LAYER_NAME:
            backbone_idx = idx
            break

    if backbone_idx is None:
        raise ValueError(f"Backbone layer '{BACKBONE_LAYER_NAME}' not found in model.")

    pre_layers = model.layers[1:backbone_idx]
    backbone = model.layers[backbone_idx]
    head_layers = model.layers[backbone_idx + 1 :]

    x = img_tensor
    for layer in pre_layers:
        x = layer(x, training=False)

    with tf.GradientTape() as tape:
        conv_outputs = backbone(x, training=False)
        tape.watch(conv_outputs)

        preds = conv_outputs
        for layer in head_layers:
            preds = layer(preds, training=False)

        if pred_index is None:
            pred_index = int(tf.argmax(preds[0]))
        class_channel = preds[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    heatmap = conv_outputs[0] @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)

    return heatmap.numpy()


def overlay_gradcam(
    original_img: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.4,
) -> np.ndarray:
    """
    Overlay a Grad-CAM heatmap onto an RGB uint8 image.
    Returns an RGB uint8 image.
    """
    h, w = original_img.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (w, h))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)

    heatmap_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    superimposed = cv2.addWeighted(original_img, 1.0 - alpha, heatmap_rgb, alpha, 0)
    return superimposed


def generate_gradcam_for_image(
    image_path: str | Path,
    model: tf.keras.Model,
    pred_index: int | None = None,
    save_path: str | Path | None = None,
) -> np.ndarray:
    """
    End-to-end helper: loads image, computes Grad-CAM, overlays heatmap,
    optionally saves to disk, and returns the RGB overlay array.
    """
    img_array = preprocess_for_prediction(image_path)
    heatmap = make_gradcam_heatmap(img_array, model, pred_index=pred_index)

    orig = Image.open(image_path).convert("RGB").resize((224, 224))
    orig_np = np.array(orig, dtype=np.uint8)

    overlay = overlay_gradcam(orig_np, heatmap, alpha=0.4)

    if save_path is not None:
        Image.fromarray(overlay).save(save_path)

    return overlay


if __name__ == "__main__":
    test_dir = BASE_DIR / "dataset" / "test"
    sample_img = next(test_dir.rglob("*.jpg"), None) or next(test_dir.rglob("*.JPG"), None)

    if sample_img is None:
        raise FileNotFoundError(f"No sample image found under {test_dir}")

    print(f"Loading model from {MODEL_PATH}...")
    model = tf.keras.models.load_model(MODEL_PATH)

    out_path = GRADCAM_DIR / "sample_gradcam.png"
    generate_gradcam_for_image(sample_img, model, save_path=out_path)
    print(f"Sample image: {sample_img.name}")
    print(f"Grad-CAM saved to: {out_path}")