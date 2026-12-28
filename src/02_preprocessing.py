from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# Resolve project paths
SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent if SCRIPT_DIR.name == "src" else SCRIPT_DIR
SPLITS_CSV = BASE_DIR / "data" / "splits.csv"
FIGURES_DIR = BASE_DIR / "outputs" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def read_gray_image(path: Path) -> np.ndarray:
    """Safely read an 8-bit grayscale image on Windows."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Failed to read image: {path}")
    return img


def apply_median_denoise(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Apply order-statistics median filter (Ch03/Ch05) to suppress noise while preserving edges."""
    return cv2.medianBlur(img, ksize)


def apply_histogram_equalization(img: np.ndarray) -> np.ndarray:
    """Apply global histogram equalization (Ch03) to spread gray-level intensities."""
    return cv2.equalizeHist(img)


def apply_clahe(
    img: np.ndarray, clip_limit: float = 2.0, tile_grid_size: tuple[int, int] = (8, 8)
) -> np.ndarray:
    """Apply Contrast Limited Adaptive Histogram Equalization (local contrast enhancement)."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(img)


def apply_high_boost(img: np.ndarray, sigma: float = 1.5, boost_k: float = 0.6) -> np.ndarray:
    """Apply unsharp masking / high-boost filtering (Ch03): g = f + k * (f - blur(f))."""
    img_f = img.astype(np.float32)
    blurred = cv2.GaussianBlur(img_f, (0, 0), sigmaX=sigma)
    mask = img_f - blurred
    sharpened = img_f + boost_k * mask
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def preprocess_image(img: np.ndarray, mode: str = "enhanced") -> np.ndarray:
    """
    Unified preprocessing entry point used across feature extraction and inference.

    Supported modes:
        - 'raw': Original 8-bit grayscale image (baseline).
        - 'median': 3x3 median filter only.
        - 'hist_eq': Global histogram equalization.
        - 'clahe': Local contrast enhancement via CLAHE.
        - 'high_boost': High-boost sharpening filter.
        - 'enhanced': Combined spatial pipeline (Median -> CLAHE -> High-Boost).
    """
    if mode == "raw":
        return img.copy()
    if mode == "median":
        return apply_median_denoise(img, ksize=3)
    if mode == "hist_eq":
        return apply_histogram_equalization(img)
    if mode == "clahe":
        return apply_clahe(img, clip_limit=2.0, tile_grid_size=(8, 8))
    if mode == "high_boost":
        return apply_high_boost(img, sigma=1.5, boost_k=0.6)
    if mode == "enhanced":
        step1 = apply_median_denoise(img, ksize=3)
        step2 = apply_clahe(step1, clip_limit=2.0, tile_grid_size=(8, 8))
        step3 = apply_high_boost(step2, sigma=1.5, boost_k=0.5)
        return step3
    raise ValueError(f"Unsupported preprocessing mode: {mode}")


def compute_sobel_magnitude(img: np.ndarray) -> np.ndarray:
    """Compute Sobel gradient magnitude (Ch03) for edge visualization."""
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    return cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def compute_fft_log_spectrum(img: np.ndarray) -> np.ndarray:
    """Compute centered 2D DFT log-magnitude spectrum (Ch04)."""
    img_f = img.astype(np.float32) - np.mean(img)
    f = np.fft.fft2(img_f)
    fshift = np.fft.fftshift(f)
    magnitude = np.log1p(np.abs(fshift))
    return cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def save_preprocessing_comparison(defective_row: pd.Series, out_path: Path) -> None:
    """Generate a 2x6 visual comparison of enhancement methods and their intensity histograms."""
    img = read_gray_image(BASE_DIR / defective_row["image_path"])
    mask = read_gray_image(BASE_DIR / defective_row["mask_path"]) if defective_row["mask_path"] else None

    modes = [
        ("raw", "1. Raw Original"),
        ("median", "2. Median Filter (3x3)"),
        ("hist_eq", "3. Hist. Equalization"),
        ("clahe", "4. CLAHE (Local)"),
        ("high_boost", "5. High-Boost Sharp."),
        ("enhanced", "6. Combined Pipeline"),
    ]

    fig, axes = plt.subplots(2, len(modes), figsize=(18, 6.2))
    fig.suptitle(
        f"Spatial Preprocessing & Enhancement Comparison - Defective Sample ({defective_row['image_id']})",
        fontsize=13,
        fontweight="bold",
    )

    for col, (mode_key, title) in enumerate(modes):
        processed = preprocess_image(img, mode=mode_key)

        # Top row: processed image (highlight defect contour only on raw image for reference)
        if mode_key == "raw" and mask is not None:
            vis = cv2.cvtColor(processed, cv2.COLOR_GRAY2RGB)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, contours, -1, (255, 50, 50), 2)
            axes[0, col].imshow(vis)
        else:
            axes[0, col].imshow(processed, cmap="gray")

        axes[0, col].set_title(title, fontsize=10, fontweight="bold")
        axes[0, col].axis("off")

        # Bottom row: normalized intensity histogram
        axes[1, col].hist(processed.ravel(), bins=64, range=(0, 256), color="#2c5282", alpha=0.85)
        axes[1, col].set_xlim(0, 255)
        axes[1, col].set_xlabel("Intensity", fontsize=8)
        if col == 0:
            axes[1, col].set_ylabel("Pixel Count", fontsize=8)
        axes[1, col].tick_params(labelsize=7)
        axes[1, col].grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_domain_response_comparison(
    normal_row: pd.Series, defective_row: pd.Series, out_path: Path
) -> None:
    """Compare spatial, edge (Sobel), and frequency (FFT) responses for normal vs. defective surfaces."""
    samples = [
        ("Non-Defective", normal_row, "#1f6f3d"),
        ("Defective", defective_row, "#b22222"),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(15, 7.2))
    fig.suptitle(
        "Visual Domain Analysis: Non-Defective vs. Defective Surface",
        fontsize=13,
        fontweight="bold",
    )

    col_titles = [
        "Raw Grayscale",
        "Enhanced Pipeline (Ch03/Ch05)",
        "Sobel Gradient Edges (Ch03)",
        "2D FFT Log Spectrum (Ch04)",
    ]

    for row_idx, (label_text, row, color) in enumerate(samples):
        raw_img = read_gray_image(BASE_DIR / row["image_path"])
        enh_img = preprocess_image(raw_img, mode="enhanced")
        sobel_img = compute_sobel_magnitude(enh_img)
        fft_img = compute_fft_log_spectrum(enh_img)

        panels = [raw_img, enh_img, sobel_img, fft_img]
        for col_idx, panel in enumerate(panels):
            axes[row_idx, col_idx].imshow(panel, cmap="gray")
            if row_idx == 0:
                axes[row_idx, col_idx].set_title(col_titles[col_idx], fontsize=10, fontweight="bold")
            if col_idx == 0:
                axes[row_idx, col_idx].set_ylabel(
                    f"{label_text}\n({row['image_id']})",
                    fontsize=10,
                    fontweight="bold",
                    color=color,
                )
            axes[row_idx, col_idx].set_xticks([])
            axes[row_idx, col_idx].set_yticks([])

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    if not SPLITS_CSV.exists():
        raise FileNotFoundError(f"Split file not found: {SPLITS_CSV}. Run 01_prepare_data.py first.")

    df = pd.read_csv(SPLITS_CSV)
    train_df = df[df["split"] == "train"]

    normal_sample = train_df[train_df["label"] == 0].iloc[0]
    defective_sample = train_df[train_df["label"] == 1].iloc[0]

    fig1_path = FIGURES_DIR / "02_preprocessing_comparison.png"
    fig2_path = FIGURES_DIR / "02_domain_response_comparison.png"

    save_preprocessing_comparison(defective_sample, fig1_path)
    save_domain_response_comparison(normal_sample, defective_sample, fig2_path)

    # Print quick numerical contrast check (std & mean gradient) before vs. after enhancement
    raw_def = read_gray_image(BASE_DIR / defective_sample["image_path"])
    enh_def = preprocess_image(raw_def, mode="enhanced")

    print("=" * 60)
    print("Preprocessing Verification Summary")
    print("=" * 60)
    print(f"Sample checked        : {defective_sample['image_id']} (Defective)")
    print(f"Raw intensity (mean/std)     : {raw_def.mean():.2f} / {raw_def.std():.2f}")
    print(f"Enhanced intensity (mean/std): {enh_def.mean():.2f} / {enh_def.std():.2f}")
    print(f"Saved figure 1        : {fig1_path}")
    print(f"Saved figure 2        : {fig2_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
