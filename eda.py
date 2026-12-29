import os
from collections import Counter
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# Paths
BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
EDA_DIR = BASE_DIR / "eda"
EDA_DIR.mkdir(parents=True, exist_ok=True)

SPLITS = ["train", "validation", "test"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
PIXEL_SAMPLE_PER_CLASS = 60  # 60 x 15 = 900 sampled images for fast pixel/texture EDA

plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.25

FEATURE_COLS = [
    "r_mean",
    "g_mean",
    "b_mean",
    "brightness",
    "contrast",
    "exg",
    "hue_deg",
    "sat_mean",
    "sharpness",
    "edge_density",
    "size_kb",
]

FEATURE_LABELS = [
    "Red Mean",
    "Green Mean",
    "Blue Mean",
    "Brightness",
    "Contrast",
    "ExG Index",
    "Hue (deg)",
    "Saturation",
    "Sharpness",
    "Edge Density",
    "File Size (KB)",
]


def short_label(name: str) -> str:
    return (
        name.replace("Tomato_Spider_mites_Two_spotted_spider_mite", "Tomato Spider Mites")
        .replace("Tomato__Tomato_YellowLeaf__Curl_Virus", "Tomato YellowLeaf Curl")
        .replace("Tomato__Tomato_mosaic_virus", "Tomato Mosaic Virus")
        .replace("Pepper__bell___", "Pepper ")
        .replace("Potato___", "Potato ")
        .replace("Tomato__", "Tomato ")
        .replace("Tomato_", "Tomato ")
        .replace("_", " ")
        .strip()
    )


def save_horizontal_boxplot(
    df: pd.DataFrame,
    col: str,
    title: str,
    xlabel: str,
    filename: str,
    color: str = "#66BB6A",
):
    order = df.groupby("label")[col].median().sort_values().index
    data = [df[df["label"] == lbl][col].values for lbl in order]

    plt.figure(figsize=(11, 7))
    bp = plt.boxplot(data, vert=False, tick_labels=order, patch_artist=True)
    for patch in bp["boxes"]:
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.tight_layout()
    plt.savefig(EDA_DIR / filename, dpi=150)
    plt.close()


def collect_data():
    count_rows = []
    pixel_rows = []
    resolutions = Counter()
    modes = Counter()
    extensions = Counter()
    corrupted = []
    mean_images = {}

    for split in SPLITS:
        split_dir = DATASET_DIR / split
        for class_dir in sorted(d for d in split_dir.iterdir() if d.is_dir()):
            class_name = class_dir.name
            label = short_label(class_name)
            crop = class_name.split("_")[0]
            status = "Healthy" if "healthy" in class_name.lower() else "Diseased"

            images = sorted(
                f for f in class_dir.iterdir()
                if f.is_file() and f.suffix.lower() in IMAGE_EXTS
            )

            count_rows.append({
                "split": split,
                "class_name": class_name,
                "label": label,
                "crop": crop,
                "status": status,
                "count": len(images),
            })

            if split != "train":
                continue

            sampled = images[:PIXEL_SAMPLE_PER_CLASS]
            acc_img = np.zeros((128, 128, 3), dtype=np.float64)
            valid_count = 0

            for img_path in sampled:
                extensions[img_path.suffix.lower()] += 1
                size_kb = img_path.stat().st_size / 1024.0
                try:
                    with Image.open(img_path) as raw_img:
                        resolutions[f"{raw_img.size[0]}x{raw_img.size[1]}"] += 1
                        modes[raw_img.mode] += 1
                        img = raw_img.convert("RGB").resize((128, 128))
                        arr = np.array(img, dtype=np.float32)
                except Exception:
                    corrupted.append(str(img_path))
                    continue

                acc_img += arr
                valid_count += 1

                r_mean = float(arr[:, :, 0].mean())
                g_mean = float(arr[:, :, 1].mean())
                b_mean = float(arr[:, :, 2].mean())
                exg = 2.0 * g_mean - r_mean - b_mean

                arr_u8 = arr.astype(np.uint8)
                gray = cv2.cvtColor(arr_u8, cv2.COLOR_RGB2GRAY)
                brightness = float(gray.mean())
                contrast = float(gray.std())
                sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                edges = cv2.Canny(gray, 100, 200)
                edge_density = float((edges > 0).mean() * 100.0)

                hsv = cv2.cvtColor(arr_u8, cv2.COLOR_RGB2HSV)
                hue_deg = float(hsv[:, :, 0].mean() * 2.0)  # OpenCV hue [0,179] -> [0,358] deg
                sat_mean = float(hsv[:, :, 1].mean())

                pixel_rows.append({
                    "class_name": class_name,
                    "label": label,
                    "crop": crop,
                    "status": status,
                    "r_mean": r_mean,
                    "g_mean": g_mean,
                    "b_mean": b_mean,
                    "brightness": brightness,
                    "contrast": contrast,
                    "exg": exg,
                    "hue_deg": hue_deg,
                    "sat_mean": sat_mean,
                    "sharpness": sharpness,
                    "edge_density": edge_density,
                    "size_kb": size_kb,
                })

            if valid_count > 0:
                mean_images[label] = np.clip(acc_img / valid_count, 0, 255).astype(np.uint8)

    return (
        pd.DataFrame(count_rows),
        pd.DataFrame(pixel_rows),
        mean_images,
        resolutions,
        modes,
        extensions,
        corrupted,
    )


def plot_augmentation_preview():
    from src.augmentation import get_augmentation_model
    import tensorflow as tf

    aug_model = get_augmentation_model()
    train_dir = DATASET_DIR / "train"
    sample_dir = sorted(d for d in train_dir.iterdir() if d.is_dir() and "healthy" not in d.name.lower())[0]
    sample_path = sorted(f for f in sample_dir.iterdir() if f.suffix.lower() in IMAGE_EXTS)[0]

    orig_img = Image.open(sample_path).convert("RGB").resize((224, 224))
    orig_arr = np.array(orig_img, dtype=np.float32) / 255.0
    batch = tf.convert_to_tensor(np.expand_dims(orig_arr, axis=0), dtype=tf.float32)

    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    axes = axes.flatten()

    axes[0].imshow(orig_arr)
    axes[0].set_title(f"Original\n({short_label(sample_dir.name)})", fontsize=9)
    axes[0].axis("off")

    for i in range(1, 8):
        aug_img = aug_model(batch, training=True)[0].numpy()
        axes[i].imshow(np.clip(aug_img, 0.0, 1.0))
        axes[i].set_title(f"Augmented #{i}", fontsize=9)
        axes[i].axis("off")

    plt.suptitle("15. Live Data Augmentation Pipeline Preview (src/augmentation.py)", fontsize=13)
    plt.tight_layout()
    plt.savefig(EDA_DIR / "15_augmentation_preview.png", dpi=150)
    plt.close()


def run_all_eda():
    print("Scanning dataset and computing features (sampled 60 train images/class)...")
    (
        df_counts,
        df_pixels,
        mean_images,
        resolutions,
        modes,
        extensions,
        corrupted,
    ) = collect_data()

    # 01. Class Distribution Stacked by Split
    pivot = df_counts.pivot(index="label", columns="split", values="count")[SPLITS]
    totals = pivot.sum(axis=1).sort_values()
    pivot = pivot.loc[totals.index]

    ax = pivot.plot(
        kind="barh",
        stacked=True,
        figsize=(12, 7.5),
        color=["#1B5E20", "#66BB6A", "#C8E6C9"],
    )
    for idx, total in enumerate(totals.values):
        ax.text(total + 30, idx, f"{total:,}", va="center", fontsize=8)
    plt.title("01. Class Distribution Across Train / Validation / Test Splits")
    plt.xlabel("Number of Images")
    plt.ylabel("")
    plt.legend(title="Split")
    plt.tight_layout()
    plt.savefig(EDA_DIR / "01_class_distribution_stacked_split.png", dpi=150)
    plt.close()

    # 02. Crop & Health Breakdown (2-Panel)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    crop_totals = df_counts.groupby("crop")["count"].sum().sort_values(ascending=False)
    bars = axes[0].bar(crop_totals.index, crop_totals.values, color=["#D32F2F", "#388E3C", "#F57C00"])
    for bar, val in zip(bars, crop_totals.values):
        pct = val / crop_totals.sum() * 100
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 200, f"{val:,}\n({pct:.1f}%)", ha="center", fontsize=8)
    axes[0].set_title("Total Images per Crop")
    axes[0].set_ylabel("Image Count")

    crop_status = df_counts.pivot_table(index="crop", columns="status", values="count", aggfunc="sum")
    crop_status.plot(kind="bar", ax=axes[1], color=["#C62828", "#2E7D32"])
    axes[1].set_title("Healthy vs. Diseased per Crop")
    axes[1].set_ylabel("Image Count")
    axes[1].tick_params(axis="x", rotation=0)
    plt.suptitle("02. Crop and Health Status Breakdown", fontsize=13)
    plt.tight_layout()
    plt.savefig(EDA_DIR / "02_crop_and_health_breakdown.png", dpi=150)
    plt.close()

    # 03. Computed Inverse Class Weights (Train Set)
    train_counts = df_counts[df_counts["split"] == "train"].set_index("label")["count"]
    weights = (train_counts.sum() / (len(train_counts) * train_counts)).sort_values()
    plt.figure(figsize=(11, 7))
    bars = plt.barh(weights.index, weights.values, color="#1565C0")
    plt.axvline(1.0, color="#C62828", linestyle="--", label="Balanced Weight (1.0)")
    for bar, val in zip(bars, weights.values):
        plt.text(val + 0.08, bar.get_y() + bar.get_height() / 2, f"{val:.2f}x", va="center", fontsize=8)
    plt.title("03. Inverse Class Weights for Loss Balancing (Train Set)")
    plt.xlabel("Computed Class Weight")
    plt.legend()
    plt.tight_layout()
    plt.savefig(EDA_DIR / "03_class_imbalance_weights.png", dpi=150)
    plt.close()

    # 04. 15-Class Sample Leaf Gallery (3x5)
    train_dir = DATASET_DIR / "train"
    class_dirs = sorted(d for d in train_dir.iterdir() if d.is_dir())
    fig, axes = plt.subplots(3, 5, figsize=(16, 10))
    for ax, cdir in zip(axes.flatten(), class_dirs):
        sample_img = sorted(f for f in cdir.iterdir() if f.suffix.lower() in IMAGE_EXTS)[0]
        ax.imshow(Image.open(sample_img).convert("RGB"))
        ax.set_title(short_label(cdir.name), fontsize=8)
        ax.axis("off")
    plt.suptitle("04. Representative Leaf Sample per Class", fontsize=14)
    plt.tight_layout()
    plt.savefig(EDA_DIR / "04_sample_images_grid.png", dpi=150)
    plt.close()

    # 05. Average (Mean) Leaf Template per Class (3x5)
    fig, axes = plt.subplots(3, 5, figsize=(16, 10))
    for ax, lbl in zip(axes.flatten(), sorted(mean_images.keys())):
        ax.imshow(mean_images[lbl])
        ax.set_title(lbl, fontsize=8)
        ax.axis("off")
    plt.suptitle("05. Mean Leaf Image per Class (Framing & Background Check)", fontsize=14)
    plt.tight_layout()
    plt.savefig(EDA_DIR / "05_average_leaf_per_class.png", dpi=150)
    plt.close()

    # 06. Image Metadata & File Size Distribution (2-Panel)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7), gridspec_kw={"width_ratios": [1, 2.4]})
    res_items = resolutions.most_common(6)
    res_keys = [k for k, _ in res_items]
    res_vals = [v for _, v in res_items]
    bars = ax1.barh(res_keys, res_vals, color="#455A64")
    for bar, val in zip(bars, res_vals):
        ax1.text(val + 5, bar.get_y() + bar.get_height() / 2, str(val), va="center", fontsize=9)
    ax1.set_title(f"Sampled Resolutions\nModes: {dict(modes)} | Ext: {dict(extensions)}", fontsize=10)
    ax1.set_xlabel("Sampled Image Count")

    order_sz = df_pixels.groupby("label")["size_kb"].median().sort_values().index
    data_sz = [df_pixels[df_pixels["label"] == lbl]["size_kb"].values for lbl in order_sz]
    bp = ax2.boxplot(data_sz, vert=False, tick_labels=order_sz, patch_artist=True)
    for patch in bp["boxes"]:
        patch.set_facecolor("#5C6BC0")
        patch.set_alpha(0.75)
    ax2.set_title("JPEG File Size Distribution (KB) by Class", fontsize=11)
    ax2.set_xlabel("File Size (KB)")
    plt.suptitle("06. Image Metadata & File Size Audit (Sampled Train Split)", fontsize=13)
    plt.tight_layout()
    plt.savefig(EDA_DIR / "06_metadata_and_file_size.png", dpi=150)
    plt.close()

    # 07. Brightness vs. Contrast Scatter
    plt.figure(figsize=(9, 6))
    for status, col, marker in [("Diseased", "#C62828", "o"), ("Healthy", "#2E7D32", "^")]:
        sub = df_pixels[df_pixels["status"] == status]
        plt.scatter(sub["brightness"], sub["contrast"], c=col, marker=marker, alpha=0.5, s=26, label=status)
    plt.title("07. Image Brightness vs. Contrast (Healthy vs. Diseased)")
    plt.xlabel("Mean Grayscale Brightness (0-255)")
    plt.ylabel("Contrast (Pixel Std Dev)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(EDA_DIR / "07_brightness_vs_contrast.png", dpi=150)
    plt.close()

    # 08. RGB Channel Histograms (Healthy vs. Diseased)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, col_name, title, col in zip(
        axes,
        ["r_mean", "g_mean", "b_mean"],
        ["Red Channel", "Green Channel", "Blue Channel"],
        ["#E53935", "#43A047", "#1E88E5"],
    ):
        ax.hist(df_pixels[df_pixels["status"] == "Healthy"][col_name], bins=20, alpha=0.6, label="Healthy", color="#1B5E20", density=True)
        ax.hist(df_pixels[df_pixels["status"] == "Diseased"][col_name], bins=20, alpha=0.5, label="Diseased", color=col, density=True)
        ax.set_title(title)
        ax.set_xlabel("Mean Pixel Intensity (0-255)")
        ax.set_ylabel("Density")
        ax.legend()
    plt.suptitle("08. RGB Channel Distributions: Healthy vs. Diseased", fontsize=13)
    plt.tight_layout()
    plt.savefig(EDA_DIR / "08_rgb_channel_histograms.png", dpi=150)
    plt.close()

    # 09. Excess Green Index (2G - R - B)
    save_horizontal_boxplot(
        df_pixels,
        "exg",
        "09. Excess Green Index (2G - R - B) by Class",
        "Excess Green Score (Higher = Greener Leaf)",
        "09_excess_green_index.png",
        color="#2E7D32",
    )

    # 10. HSV Hue vs. Saturation Scatter
    plt.figure(figsize=(9, 6))
    for status, col, marker in [("Diseased", "#D84315", "o"), ("Healthy", "#2E7D32", "^")]:
        sub = df_pixels[df_pixels["status"] == status]
        plt.scatter(sub["hue_deg"], sub["sat_mean"], c=col, marker=marker, alpha=0.5, s=26, label=status)
    plt.title("10. HSV Color-Space Projection: Hue vs. Saturation")
    plt.xlabel("Mean Hue (degrees, 0-360)")
    plt.ylabel("Mean Saturation (0-255)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(EDA_DIR / "10_hsv_hue_saturation_scatter.png", dpi=150)
    plt.close()

    # 11. Image Sharpness / Blur (Variance of Laplacian)
    save_horizontal_boxplot(
        df_pixels,
        "sharpness",
        "11. Image Sharpness / Focus Audit (Laplacian Variance)",
        "Variance of Laplacian (Lower = Blurrier)",
        "11_sharpness_laplacian.png",
        color="#0288D1",
    )

    # 12. Edge Density / Lesion Complexity (Canny)
    save_horizontal_boxplot(
        df_pixels,
        "edge_density",
        "12. Edge Density & Lesion Texture Complexity (Canny Edges)",
        "Edge Pixels (% of Image)",
        "12_edge_density_canny.png",
        color="#F57C00",
    )

    # 13. Image Feature Correlation Heatmap
    corr = df_pixels[FEATURE_COLS].corr().values
    plt.figure(figsize=(10.5, 8.5))
    im = plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    plt.colorbar(im, fraction=0.046, pad=0.04)
    ticks = np.arange(len(FEATURE_LABELS))
    plt.xticks(ticks, FEATURE_LABELS, rotation=45, ha="right", fontsize=9)
    plt.yticks(ticks, FEATURE_LABELS, fontsize=9)
    for i in range(corr.shape[0]):
        for j in range(corr.shape[1]):
            val = corr[i, j]
            plt.text(
                j,
                i,
                f"{val:.2f}",
                ha="center",
                va="center",
                fontsize=7.5,
                color="white" if abs(val) > 0.6 else "black",
            )
    plt.grid(False)
    plt.title("13. Pearson Correlation Heatmap of Extracted Image Features")
    plt.tight_layout()
    plt.savefig(EDA_DIR / "13_feature_correlation_heatmap.png", dpi=150)
    plt.close()

    # 14. 2D PCA Feature-Space Projection (Crop vs. Health Status)
    scaled = StandardScaler().fit_transform(df_pixels[FEATURE_COLS].values)
    pca = PCA(n_components=2, random_state=42)
    pcs = pca.fit_transform(scaled)
    ev1, ev2 = pca.explained_variance_ratio_ * 100

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for crop, col in [("Tomato", "#D32F2F"), ("Pepper", "#388E3C"), ("Potato", "#F57C00")]:
        mask = df_pixels["crop"].values == crop
        axes[0].scatter(pcs[mask, 0], pcs[mask, 1], c=col, alpha=0.5, s=22, label=crop)
    axes[0].set_title("PCA Colored by Crop")
    axes[0].set_xlabel(f"PC1 ({ev1:.1f}% variance)")
    axes[0].set_ylabel(f"PC2 ({ev2:.1f}% variance)")
    axes[0].legend()

    for status, col in [("Diseased", "#C62828"), ("Healthy", "#2E7D32")]:
        mask = df_pixels["status"].values == status
        axes[1].scatter(pcs[mask, 0], pcs[mask, 1], c=col, alpha=0.5, s=22, label=status)
    axes[1].set_title("PCA Colored by Health Status")
    axes[1].set_xlabel(f"PC1 ({ev1:.1f}% variance)")
    axes[1].set_ylabel(f"PC2 ({ev2:.1f}% variance)")
    axes[1].legend()

    plt.suptitle("14. 2D PCA Projection of Handcrafted Image Features", fontsize=13)
    plt.tight_layout()
    plt.savefig(EDA_DIR / "14_pca_feature_space.png", dpi=150)
    plt.close()

    # 15. Live Augmentation Preview Grid
    print("Generating augmentation preview (loading TensorFlow)...")
    plot_augmentation_preview()

    # Save tabular & text summaries
    df_counts.to_csv(EDA_DIR / "dataset_counts.csv", index=False)
    df_pixels.to_csv(EDA_DIR / "sampled_image_features.csv", index=False)

    imbalance_ratio = totals.max() / totals.min()
    summary = "\n".join([
        f"Total Images:        {df_counts['count'].sum():,}",
        f"Total Classes:       {df_counts['class_name'].nunique()}",
        f"Largest Class:       {totals.idxmax()} ({totals.max():,} images)",
        f"Smallest Class:      {totals.idxmin()} ({totals.min():,} images)",
        f"Imbalance Ratio:     {imbalance_ratio:.2f}x",
        f"Sampled for Pixels:  {len(df_pixels)} images ({PIXEL_SAMPLE_PER_CLASS}/class from train)",
        f"Sampled Resolutions: {dict(resolutions)}",
        f"Color Modes:         {dict(modes)}",
        f"File Extensions:     {dict(extensions)}",
        f"Corrupted Sampled:   {len(corrupted)}",
        f"PCA Variance (2D):   {ev1 + ev2:.2f}% ({ev1:.2f}% + {ev2:.2f}%)",
    ])
    (EDA_DIR / "eda_summary.txt").write_text(summary, encoding="utf-8")

    print("\n" + summary)
    print(f"\nDone! All 15 EDA projections and CSV/text summaries saved to: {EDA_DIR}")


if __name__ == "__main__":
    run_all_eda()