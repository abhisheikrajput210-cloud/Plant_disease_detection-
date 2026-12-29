
import random
import shutil
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset paths
SOURCE_DIR = BASE_DIR / "raw_dataset" / "PlantVillage"
DEST_DIR = BASE_DIR / "dataset"

# Split configuration
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

SEED = 42

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

random.seed(SEED)


def split_dataset():

    if not SOURCE_DIR.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {SOURCE_DIR}"
        )

    # Prevent overwriting existing data
    for split in ["train", "validation", "test"]:
        split_path = DEST_DIR / split

        if split_path.exists() and any(split_path.iterdir()):
            raise RuntimeError(
                f"{split_path} is not empty. "
                "Stop to prevent overwriting."
            )

    class_folders = [
        folder for folder in SOURCE_DIR.iterdir()
        if folder.is_dir()
    ]

    if not class_folders:
        raise RuntimeError("No class folders found.")

    total_images = 0

    print(f"Found {len(class_folders)} classes.\n")

    for class_folder in class_folders:

        images = [
            file for file in class_folder.iterdir()
            if file.is_file()
            and file.suffix.lower() in IMAGE_EXTENSIONS
        ]

        random.shuffle(images)

        count = len(images)

        if count < 3:
            raise RuntimeError(
                f"Not enough images in {class_folder.name}"
            )

        train_count = int(count * TRAIN_RATIO)
        val_count = int(count * VAL_RATIO)

        train_images = images[:train_count]
        val_images = images[
            train_count:train_count + val_count
        ]
        test_images = images[train_count + val_count:]

        splits = {
            "train": train_images,
            "validation": val_images,
            "test": test_images
        }

        for split_name, split_images in splits.items():

            target_folder = (
                DEST_DIR / split_name / class_folder.name
            )

            target_folder.mkdir(
                parents=True,
                exist_ok=True
            )

            for image in split_images:
                shutil.copy2(
                    image,
                    target_folder / image.name
                )

        total_images += count

        print(
            f"{class_folder.name}: "
            f"Total={count}, "
            f"Train={len(train_images)}, "
            f"Val={len(val_images)}, "
            f"Test={len(test_images)}"
        )

    print("\nDataset splitting completed!")
    print(f"Total images processed: {total_images}")
    print(f"Classes processed: {len(class_folders)}")


if __name__ == "__main__":
    split_dataset()
