import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from tensorflow.keras import layers

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
TEST_DIR = BASE_DIR / "dataset" / "test"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"

MODEL_PATH = MODELS_DIR / "plant_disease_mobilenetv2.keras"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.json"

OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32


def load_test_dataset():
    test_ds = tf.keras.utils.image_dataset_from_directory(
        TEST_DIR,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=False,
    )

    normalization_layer = layers.Rescaling(1.0 / 255.0)
    test_ds = test_ds.map(
        lambda x, y: (normalization_layer(x), y),
        num_parallel_calls=tf.data.AUTOTUNE,
    ).prefetch(tf.data.AUTOTUNE)

    return test_ds


def save_confusion_matrix(cm, class_names, save_path: Path):
    plt.figure(figsize=(14, 12))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title("Confusion Matrix (Test Set)", fontsize=14)
    plt.colorbar(fraction=0.046, pad=0.04)

    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=90, fontsize=9)
    plt.yticks(tick_marks, class_names, fontsize=9)

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j] > 0:
                plt.text(
                    j,
                    i,
                    f"{cm[i, j]}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if cm[i, j] > thresh else "black",
                )

    plt.ylabel("True Label", fontsize=11)
    plt.xlabel("Predicted Label", fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def evaluate():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}")

    with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
        class_names = json.load(f)

    print(f"Loading model from {MODEL_PATH}...")
    model = tf.keras.models.load_model(MODEL_PATH)

    test_ds = load_test_dataset()

    print("Running predictions on test set...")
    y_true = np.concatenate([y.numpy() for _, y in test_ds], axis=0)
    y_probs = model.predict(test_ds, verbose=1)
    y_pred = np.argmax(y_probs, axis=1)

    acc = accuracy_score(y_true, y_pred)
    prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    prec_m, rec_m, f1_m, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )

    report = classification_report(
        y_true, y_pred, target_names=class_names, digits=4, zero_division=0
    )

    summary = (
        f"Test Accuracy:           {acc:.4f} ({acc * 100:.2f}%)\n"
        f"Weighted Precision:      {prec_w:.4f}\n"
        f"Weighted Recall:         {rec_w:.4f}\n"
        f"Weighted F1-Score:       {f1_w:.4f}\n"
        f"Macro Precision:         {prec_m:.4f}\n"
        f"Macro Recall:            {rec_m:.4f}\n"
        f"Macro F1-Score:          {f1_m:.4f}\n\n"
        f"Classification Report:\n{report}"
    )

    print("\n" + summary)

    report_path = OUTPUTS_DIR / "classification_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(summary)

    cm = confusion_matrix(y_true, y_pred)
    cm_path = OUTPUTS_DIR / "confusion_matrix.png"
    save_confusion_matrix(cm, class_names, cm_path)

    print(f"Saved classification report to: {report_path}")
    print(f"Saved confusion matrix to: {cm_path}")


if __name__ == "__main__":
    evaluate()