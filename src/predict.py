import json
import time
from pathlib import Path
import numpy as np
import tensorflow as tf
from PIL import Image

from src.gradcam import make_gradcam_heatmap, overlay_gradcam
from src.preprocessing import IMAGE_SIZE

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "plant_disease_mobilenetv2.keras"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.json"

RECOMMENDATIONS = {
    "Pepper__bell___Bacterial_spot": (
        "Remove heavily infected leaves, avoid overhead watering, and apply a "
        "copper-based bactericide. Use certified disease-free seeds next season."
    ),
    "Pepper__bell___healthy": (
        "Plant appears healthy. Maintain consistent watering, balanced fertilization, "
        "and regular scouting for pests."
    ),
    "Potato___Early_blight": (
        "Apply a protectant fungicide (e.g., chlorothalonil or mancozeb), remove "
        "infected lower foliage, and rotate crops away from solanaceous plants."
    ),
    "Potato___healthy": (
        "Plant appears healthy. Keep soil well-drained, hill tubers properly, and "
        "monitor foliage weekly during humid weather."
    ),
    "Potato___Late_blight": (
        "Act immediately: remove and destroy infected foliage and apply a targeted "
        "oomycete fungicide (e.g., metalaxyl or cymoxanil). Avoid wet foliage overnight."
    ),
    "Tomato_Bacterial_spot": (
        "Prune affected leaves with sanitized tools, avoid working with wet plants, "
        "and apply a copper-based bactericide with mancozeb."
    ),
    "Tomato_Early_blight": (
        "Remove infected lower leaves, mulch around the base to prevent soil splash, "
        "and apply fungicides such as chlorothalonil, azoxystrobin, or copper."
    ),
    "Tomato_healthy": (
        "Plant appears healthy. Ensure good airflow, water at the base, and continue "
        "routine nutrient and pest monitoring."
    ),
    "Tomato_Late_blight": (
        "Remove and bag infected plant material immediately (do not compost) and "
        "apply a recommended late-blight fungicide such as chlorothalonil or copper."
    ),
    "Tomato_Leaf_Mold": (
        "Reduce humidity and improve air circulation around plants. Water at the soil "
        "level and apply a fungicide if spread continues."
    ),
    "Tomato_Septoria_leaf_spot": (
        "Strip infected lower leaves, disinfect garden tools, mulch the soil surface, "
        "and apply a fungicide (chlorothalonil or copper-based) on a 7-10 day schedule."
    ),
    "Tomato_Spider_mites_Two_spotted_spider_mite": (
        "Rinse the undersides of leaves with a firm water spray and apply insecticidal "
        "soap, neem oil, or a targeted miticide. Avoid dusty, drought-stressed conditions."
    ),
    "Tomato__Target_Spot": (
        "Improve canopy airflow, avoid overhead irrigation, remove affected foliage, "
        "and apply a broad-spectrum fungicide (e.g., chlorothalonil or azoxystrobin)."
    ),
    "Tomato__Tomato_mosaic_virus": (
        "No chemical cure exists. Remove and destroy infected plants to prevent spread, "
        "wash hands and tools thoroughly, and plant resistant varieties next season."
    ),
    "Tomato__Tomato_YellowLeaf__Curl_Virus": (
        "Control whitefly vectors using yellow sticky traps, neem oil, or insecticidal "
        "soap. Remove severely infected plants and use virus-resistant cultivars."
    ),
}


def format_class_name(raw_name: str) -> str:
    """Convert raw PlantVillage folder names into readable labels."""
    return (
        raw_name.replace("___", " - ")
        .replace("__", " - ")
        .replace("_", " ")
        .strip()
    )


def load_artifacts():
    """Load and return the trained Keras model and class names list."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}")
    if not CLASS_NAMES_PATH.exists():
        raise FileNotFoundError(f"Class names not found at {CLASS_NAMES_PATH}")

    model = tf.keras.models.load_model(MODEL_PATH)
    with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
        class_names = json.load(f)

    return model, class_names


def _prepare_pil_image(image_input: str | Path | Image.Image):
    if isinstance(image_input, Image.Image):
        pil_img = image_input.convert("RGB").resize(IMAGE_SIZE)
    else:
        pil_img = Image.open(image_input).convert("RGB").resize(IMAGE_SIZE)

    orig_np = np.array(pil_img, dtype=np.uint8)
    img_array = orig_np.astype(np.float32) / 255.0
    img_batch = np.expand_dims(img_array, axis=0)
    return orig_np, img_batch


def predict_disease(
    image_input: str | Path | Image.Image,
    model: tf.keras.Model,
    class_names: list[str],
    include_gradcam: bool = True,
) -> dict:
    """
    Run disease prediction on a leaf image (file path or PIL Image).
    Returns prediction metadata, top-3 probabilities, latency, and optional Grad-CAM overlay.
    """
    start_time = time.perf_counter()

    orig_np, img_batch = _prepare_pil_image(image_input)
    probs = model.predict(img_batch, verbose=0)[0]

    pred_idx = int(np.argmax(probs))
    raw_label = class_names[pred_idx]
    confidence = float(probs[pred_idx])

    top3_indices = np.argsort(probs)[::-1][:3]
    top3 = [
        {
            "raw_label": class_names[i],
            "label": format_class_name(class_names[i]),
            "confidence": float(probs[i]),
        }
        for i in top3_indices
    ]

    gradcam_overlay = None
    if include_gradcam:
        heatmap = make_gradcam_heatmap(img_batch, model, pred_index=pred_idx)
        gradcam_overlay = overlay_gradcam(orig_np, heatmap, alpha=0.4)

    latency_ms = (time.perf_counter() - start_time) * 1000.0

    return {
        "raw_label": raw_label,
        "label": format_class_name(raw_label),
        "confidence": confidence,
        "is_healthy": "healthy" in raw_label.lower(),
        "recommendation": RECOMMENDATIONS.get(
            raw_label,
            "Consult a local agricultural extension officer for targeted treatment.",
        ),
        "top3": top3,
        "latency_ms": latency_ms,
        "gradcam_overlay": gradcam_overlay,
    }


if __name__ == "__main__":
    test_dir = BASE_DIR / "dataset" / "test"
    sample_img = next(test_dir.rglob("*.jpg"), None) or next(test_dir.rglob("*.JPG"), None)

    if sample_img is None:
        raise FileNotFoundError(f"No sample image found under {test_dir}")

    model, class_names = load_artifacts()
    result = predict_disease(sample_img, model, class_names, include_gradcam=True)

    print(f"Image:          {sample_img.name}")
    print(f"Predicted:      {result['label']}")
    print(f"Confidence:     {result['confidence'] * 100:.2f}%")
    print(f"Latency:        {result['latency_ms']:.1f} ms")
    print(f"Recommendation: {result['recommendation']}")