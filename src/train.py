import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras import callbacks, layers, optimizers

from src.model import build_transfer_model

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
TRAIN_DIR = BASE_DIR / "dataset" / "train"
VAL_DIR = BASE_DIR / "dataset" / "validation"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# Hyperparameters
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
INITIAL_EPOCHS = 10
FINE_TUNE_EPOCHS = 5
FINE_TUNE_AT = 100
SEED = 42


def get_datasets():
    train_ds = tf.keras.utils.image_dataset_from_directory(
        TRAIN_DIR,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=True,
        seed=SEED,
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        VAL_DIR,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=False,
    )

    class_names = train_ds.class_names

    # Normalize [0, 255] -> [0, 1] to match preprocessing.py and model.py
    normalization_layer = layers.Rescaling(1.0 / 255.0)
    AUTOTUNE = tf.data.AUTOTUNE

    train_ds = train_ds.map(
        lambda x, y: (normalization_layer(x), y),
        num_parallel_calls=AUTOTUNE,
    ).prefetch(AUTOTUNE)

    val_ds = val_ds.map(
        lambda x, y: (normalization_layer(x), y),
        num_parallel_calls=AUTOTUNE,
    ).prefetch(AUTOTUNE)

    return train_ds, val_ds, class_names


def compute_class_weights(train_dir: Path, class_names: list[str]) -> dict[int, float]:
    counts = []
    for cls in class_names:
        cls_dir = train_dir / cls
        count = sum(1 for f in cls_dir.iterdir() if f.is_file())
        counts.append(count)

    total = sum(counts)
    num_classes = len(class_names)
    class_weights = {
        idx: total / (num_classes * count) for idx, count in enumerate(counts)
    }
    return class_weights


def save_training_plot(history_1, history_2, save_path: Path):
    acc = history_1.history["accuracy"] + history_2.history["accuracy"]
    val_acc = history_1.history["val_accuracy"] + history_2.history["val_accuracy"]
    loss = history_1.history["loss"] + history_2.history["loss"]
    val_loss = history_1.history["val_loss"] + history_2.history["val_loss"]

    epochs_range = range(1, len(acc) + 1)
    fine_tune_start = len(history_1.history["accuracy"])

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label="Train Accuracy")
    plt.plot(epochs_range, val_acc, label="Val Accuracy")
    plt.axvline(x=fine_tune_start, color="gray", linestyle="--", label="Fine-Tuning Start")
    plt.title("Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label="Train Loss")
    plt.plot(epochs_range, val_loss, label="Val Loss")
    plt.axvline(x=fine_tune_start, color="gray", linestyle="--", label="Fine-Tuning Start")
    plt.title("Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def train():
    train_ds, val_ds, class_names = get_datasets()
    num_classes = len(class_names)

    # Save class names for inference & evaluation
    class_names_path = MODELS_DIR / "class_names.json"
    with open(class_names_path, "w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)
    print(f"Saved {num_classes} class names to {class_names_path}")

    class_weights = compute_class_weights(TRAIN_DIR, class_names)

    model = build_transfer_model(
        num_classes=num_classes,
        backbone="mobilenetv2",
        fine_tune=False,
    )

    model_path = MODELS_DIR / "plant_disease_mobilenetv2.keras"

    cb_list = [
        callbacks.ModelCheckpoint(
            filepath=str(model_path),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
            verbose=1,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.3,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    # --- Phase 1: Train classification head ---
    print("\n--- Phase 1: Training Classification Head ---")
    model.compile(
        optimizer=optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    history_1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=INITIAL_EPOCHS,
        class_weight=class_weights,
        callbacks=cb_list,
    )

    # --- Phase 2: Fine-tune top layers of MobileNetV2 ---
    print("\n--- Phase 2: Fine-Tuning MobileNetV2 ---")
    base_model = model.get_layer("mobilenetv2_1.00_224")
    base_model.trainable = True
    for layer in base_model.layers[:FINE_TUNE_AT]:
        layer.trainable = False

    model.compile(
        optimizer=optimizers.Adam(learning_rate=1e-5),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    history_2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=FINE_TUNE_EPOCHS,
        class_weight=class_weights,
        callbacks=cb_list,
    )

    plot_path = OUTPUTS_DIR / "training_history.png"
    save_training_plot(history_1, history_2, plot_path)

    print(f"\nTraining complete! Best model saved to: {model_path}")
    print(f"Training curves saved to: {plot_path}")


if __name__ == "__main__":
    train()