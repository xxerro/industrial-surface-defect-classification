from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split


# Automatically resolve project root whether script is inside 'src/' or project root
SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent if SCRIPT_DIR.name == "src" else SCRIPT_DIR

RAW_DIR = BASE_DIR / "data" / "raw"
SPLITS_CSV = BASE_DIR / "data" / "splits.csv"
FIGURES_DIR = BASE_DIR / "outputs" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def read_gray_image(path: Path) -> np.ndarray:
    """Safely read a grayscale image on Windows (handles non-ASCII paths)."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Failed to read image: {path}")
    return img


def find_split_dirs(raw_dir: Path) -> dict[str, Path]:
    """Automatically locate Train and Test directories containing Label/Labels.txt."""
    found = {}
    for labels_file in raw_dir.rglob("Labels.txt"):
        # Expected structure: .../Train/Label/Labels.txt or .../Test/Label/Labels.txt
        split_dir = labels_file.parent.parent
        name_lower = split_dir.name.lower()
        if name_lower in ("train", "test"):
            found[name_lower] = split_dir

    if "train" not in found or "test" not in found:
        raise FileNotFoundError(
            f"Could not find Train and Test folders with Label/Labels.txt inside: {raw_dir}"
        )
    return found


def iter_dagm_labels(split_dir: Path):
    """Yield item ID, binary label, image path, and mask filename."""
    label_dir = split_dir / "Label"
    labels_txt = label_dir / "Labels.txt"

    with open(labels_txt, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    # First line in DAGM 2007 Labels.txt is a single header number (e.g., '1')
    data_lines = lines[1:] if lines and len(lines[0].split()) == 1 else lines

    for line in data_lines:
        parts = line.split()
        if len(parts) < 5:
            continue

        item_id = parts[0]
        label = int(parts[1])  # 0 = Non-defective, 1 = Defective
        img_filename = parts[2]
        mask_filename = parts[4]

        img_path = split_dir / img_filename
        if not img_path.exists():
            raise FileNotFoundError(f"Missing image file: {img_path}")

        yield item_id, label, img_path, mask_filename


def parse_labels_file(split_dir: Path, original_split: str) -> list[dict]:
    """Parse DAGM 2007 Labels.txt and verify image integrity."""
    label_dir = split_dir / "Label"
    records = []
    for item_id, label, img_path, mask_filename in iter_dagm_labels(split_dir):
        img = read_gray_image(img_path)
        h, w = img.shape[:2]

        mask_path = ""
        if label == 1 and mask_filename != "0":
            candidate_mask = label_dir / mask_filename
            if candidate_mask.exists():
                mask_path = str(candidate_mask.relative_to(BASE_DIR))

        records.append(
            {
                "image_id": f"{original_split}_{item_id}",
                "original_split": original_split,
                "label": label,
                "class_name": "defective" if label == 1 else "non_defective",
                "image_path": str(img_path.relative_to(BASE_DIR)),
                "mask_path": mask_path,
                "height": h,
                "width": w,
                "dtype": str(img.dtype),
            }
        )

    return records


def save_sample_figure(df: pd.DataFrame, out_path: Path) -> None:
    """Save a visual comparison grid of non-defective vs. defective surfaces."""
    non_def = df[df["label"] == 0].sample(n=4, random_state=42)
    defective = df[df["label"] == 1].sample(n=4, random_state=42)

    fig, axes = plt.subplots(2, 4, figsize=(13, 6.5))
    fig.suptitle(
        "DAGM 2007 (Class 1) - Sample Surfaces: Non-Defective vs. Defective",
        fontsize=13,
        fontweight="bold",
    )

    # Row 1: Non-defective samples
    for ax, (_, row) in zip(axes[0], non_def.iterrows()):
        img = read_gray_image(BASE_DIR / row["image_path"])
        ax.imshow(img, cmap="gray")
        ax.set_title(f"Non-Defective ({row['image_id']})", fontsize=9, color="#1f6f3d")
        ax.axis("off")

    # Row 2: Defective samples with red defect contour overlaid from mask
    for ax, (_, row) in zip(axes[1], defective.iterrows()):
        img = read_gray_image(BASE_DIR / row["image_path"])
        rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        if row["mask_path"]:
            mask = read_gray_image(BASE_DIR / row["mask_path"])
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(rgb, contours, -1, (255, 50, 50), 2)
        ax.imshow(rgb)
        ax.set_title(f"Defective ({row['image_id']})", fontsize=9, color="#b22222")
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    print(f"Project root: {BASE_DIR}")
    print(f"Searching for DAGM 2007 Class 1 inside: {RAW_DIR}")

    split_dirs = find_split_dirs(RAW_DIR)
    print(f"Found Train dir: {split_dirs['train']}")
    print(f"Found Test  dir: {split_dirs['test']}")

    train_records = parse_labels_file(split_dirs["train"], "train")
    test_records = parse_labels_file(split_dirs["test"], "test")

    df_train_full = pd.DataFrame(train_records)
    df_test = pd.DataFrame(test_records)
    df_test["split"] = "test"

    # Stratified 80/20 split of original training set into train and validation sets
    train_idx, val_idx = train_test_split(
        df_train_full.index,
        test_size=0.20,
        stratify=df_train_full["label"],
        random_state=42,
    )
    df_train_full["split"] = "train"
    df_train_full.loc[val_idx, "split"] = "val"

    df_all = pd.concat([df_train_full, df_test], ignore_index=True)

    # Save master split table
    df_all.to_csv(SPLITS_CSV, index=False)

    # Save sample visualization for report/presentation
    sample_fig_path = FIGURES_DIR / "01_dataset_samples.png"
    save_sample_figure(df_all, sample_fig_path)

    # Print dataset audit summary
    print("\n" + "=" * 55)
    print("Dataset Audit Summary")
    print("=" * 55)
    print(f"Total images : {len(df_all)}")
    print(f"Image shapes : {df_all[['height', 'width']].drop_duplicates().values.tolist()}")
    print(f"Pixel dtype  : {df_all['dtype'].unique().tolist()}")
    print("\nClass distribution per split:")
    summary = pd.crosstab(df_all["split"], df_all["class_name"], margins=True)
    print(summary)
    print("=" * 55)
    print(f"\nSaved split CSV    : {SPLITS_CSV}")
    print(f"Saved sample figure: {sample_fig_path}")


if __name__ == "__main__":
    main()
