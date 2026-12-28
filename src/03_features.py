import importlib
import sys
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from sklearn.metrics import roc_auc_score


# Resolve project paths
SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent if SCRIPT_DIR.name == "src" else SCRIPT_DIR
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

prep = importlib.import_module("02_preprocessing")

SPLITS_CSV = BASE_DIR / "data" / "splits.csv"
FEATURES_DIR = BASE_DIR / "outputs" / "features"
FIGURES_DIR = BASE_DIR / "outputs" / "figures"
FEATURES_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

EPS = 1e-8


def build_gabor_bank() -> dict[str, list[np.ndarray]]:
    """Precompute multi-scale, multi-orientation Gabor kernels for texture disruption detection."""
    bank: dict[str, list[np.ndarray]] = {"s1": [], "s2": []}
    orientations = [0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0]
    scale_params = {
        "s1": {"ksize": (15, 15), "sigma": 2.5, "lambd": 6.0, "gamma": 0.5},
        "s2": {"ksize": (21, 21), "sigma": 4.5, "lambd": 12.0, "gamma": 0.5},
    }
    for scale_key, params in scale_params.items():
        for theta in orientations:
            kernel = cv2.getGaborKernel(
                params["ksize"],
                sigma=params["sigma"],
                theta=theta,
                lambd=params["lambd"],
                gamma=params["gamma"],
                psi=0.0,
                ktype=cv2.CV_32F,
            )
            # Zero-mean normalize kernel so uniform areas give zero response
            kernel -= kernel.mean()
            norm = np.linalg.norm(kernel)
            if norm > EPS:
                kernel /= norm
            bank[scale_key].append(kernel)
    return bank


GABOR_BANK = build_gabor_bank()


def split_into_grid_patches(arr: np.ndarray, grid: int = 8) -> np.ndarray:
    """Split a 2D array into grid x grid non-overlapping patches of shape (N, ph, pw)."""
    h, w = arr.shape[:2]
    ph, pw = h // grid, w // grid
    cropped = arr[: ph * grid, : pw * grid]
    return cropped.reshape(grid, ph, grid, pw).transpose(0, 2, 1, 3).reshape(-1, ph, pw)


def robust_bidirectional_z(vals: np.ndarray, clip_val: float = 30.0) -> tuple[float, float]:
    """
    Compute robust positive (max_z) and negative (min_z) outlier scores relative to image median.
    Captures both sharp/bright spikes and blurred/dark drops on textured surfaces.
    """
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    scale = 1.4826 * mad if mad > 1e-6 else float(np.std(vals))
    scale = max(scale, 1e-6)
    max_z = float(np.clip((np.max(vals) - med) / scale, 0.0, clip_val))
    min_z = float(np.clip((med - np.min(vals)) / scale, 0.0, clip_val))
    return max_z, min_z


def compute_kurtosis(arr: np.ndarray) -> float:
    """Compute excess kurtosis safely with clipping to avoid extreme values."""
    flat = arr.astype(np.float32).ravel()
    std = float(np.std(flat))
    if std < 1e-6:
        return 0.0
    z = (flat - float(np.mean(flat))) / std
    return float(np.clip(np.mean(z ** 4) - 3.0, -10.0, 100.0))


def extract_intensity_spatial_features(img: np.ndarray) -> dict[str, float]:
    """Extract 22 global, multi-scale patch, DoG, and morphological background-removal features (Ch03)."""
    img_f = img.astype(np.float32)
    pixels = img_f.ravel()
    mean_val = float(np.mean(pixels))
    std_val = float(np.std(pixels))

    centered = pixels - mean_val
    skew_val = float(np.mean((centered / (std_val + EPS)) ** 3))
    kurt_val = compute_kurtosis(img_f)

    # Normalized histogram entropy
    hist, _ = np.histogram(img, bins=256, range=(0, 256))
    prob = hist.astype(np.float64) / (hist.sum() + EPS)
    nonzero_p = prob[prob > 0]
    entropy_val = float(-np.sum(nonzero_p * np.log2(nonzero_p)))

    p25, p75 = np.percentile(pixels, [25, 75])
    iqr_val = float(p75 - p25)

    # Multi-scale bidirectional patch intensity anomaly (8x8 and 16x16 grids)
    p8 = split_into_grid_patches(img_f, grid=8)
    p8_mean_maxz, p8_mean_minz = robust_bidirectional_z(p8.mean(axis=(1, 2)))
    p8_std_maxz, p8_std_minz = robust_bidirectional_z(p8.std(axis=(1, 2)))

    p16 = split_into_grid_patches(img_f, grid=16)
    p16_mean_maxz, p16_mean_minz = robust_bidirectional_z(p16.mean(axis=(1, 2)))
    p16_std_maxz, p16_std_minz = robust_bidirectional_z(p16.std(axis=(1, 2)))

    # Difference of Gaussians (DoG) band-pass spatial filter to suppress uniform background
    g_small = cv2.GaussianBlur(img_f, (0, 0), sigmaX=2.0)
    g_large = cv2.GaussianBlur(img_f, (0, 0), sigmaX=8.0)
    dog_abs = np.abs(g_small - g_large)
    dog_p16 = split_into_grid_patches(dog_abs, grid=16).mean(axis=(1, 2))
    dog_p16_maxz, _ = robust_bidirectional_z(dog_p16)

    # Morphological Top-Hat (bright localized defects) and Black-Hat (dark localized defects)
    morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    tophat = cv2.morphologyEx(img, cv2.MORPH_TOPHAT, morph_kernel).astype(np.float32)
    blackhat = cv2.morphologyEx(img, cv2.MORPH_BLACKHAT, morph_kernel).astype(np.float32)

    return {
        "int_mean": mean_val,
        "int_std": std_val,
        "int_skew": skew_val,
        "int_kurtosis": kurt_val,
        "int_entropy": entropy_val,
        "int_iqr": iqr_val,
        "int_p8_mean_maxz": p8_mean_maxz,
        "int_p8_mean_minz": p8_mean_minz,
        "int_p8_std_maxz": p8_std_maxz,
        "int_p8_std_minz": p8_std_minz,
        "int_p16_mean_maxz": p16_mean_maxz,
        "int_p16_mean_minz": p16_mean_minz,
        "int_p16_std_maxz": p16_std_maxz,
        "int_p16_std_minz": p16_std_minz,
        "dog_abs_p99": float(np.percentile(dog_abs, 99)),
        "dog_abs_max": float(np.max(dog_abs)),
        "dog_kurtosis": compute_kurtosis(dog_abs),
        "dog_p16_energy_maxz": dog_p16_maxz,
        "morph_tophat_p99": float(np.percentile(tophat, 99)),
        "morph_tophat_max": float(np.max(tophat)),
        "morph_blackhat_p99": float(np.percentile(blackhat, 99)),
        "morph_blackhat_max": float(np.max(blackhat)),
    }


def extract_edge_features(img: np.ndarray) -> dict[str, float]:
    """Extract 14 global and bidirectional local edge/derivative features (Ch03)."""
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    sobel_mag = cv2.magnitude(gx, gy)

    lap = cv2.Laplacian(img, cv2.CV_32F, ksize=3)
    lap_abs = np.abs(lap)

    med = float(np.median(img))
    canny = cv2.Canny(img, int(max(0, 0.66 * med)), int(min(255, 1.33 * med)))
    canny_bin = (canny > 0).astype(np.float32)

    # Bidirectional Sobel anomaly at 8x8 and 16x16 grids
    s8_means = split_into_grid_patches(sobel_mag, grid=8).mean(axis=(1, 2))
    s8_maxz, s8_minz = robust_bidirectional_z(s8_means)

    s16_means = split_into_grid_patches(sobel_mag, grid=16).mean(axis=(1, 2))
    s16_maxz, s16_minz = robust_bidirectional_z(s16_means)

    # Bidirectional Laplacian variance anomaly at 16x16 grid
    l16_vars = split_into_grid_patches(lap, grid=16).var(axis=(1, 2))
    l16_maxz, l16_minz = robust_bidirectional_z(l16_vars)

    # Local Canny density anomaly at 16x16 grid
    c16_means = split_into_grid_patches(canny_bin, grid=16).mean(axis=(1, 2))
    c16_maxz, _ = robust_bidirectional_z(c16_means)

    return {
        "edge_sobel_mean": float(np.mean(sobel_mag)),
        "edge_sobel_std": float(np.std(sobel_mag)),
        "edge_sobel_p99": float(np.percentile(sobel_mag, 99)),
        "edge_sobel_max": float(np.max(sobel_mag)),
        "edge_p8_sobel_maxz": s8_maxz,
        "edge_p8_sobel_minz": s8_minz,
        "edge_p16_sobel_maxz": s16_maxz,
        "edge_p16_sobel_minz": s16_minz,
        "edge_lap_std": float(np.std(lap)),
        "edge_lap_p99": float(np.percentile(lap_abs, 99)),
        "edge_p16_lapvar_maxz": l16_maxz,
        "edge_p16_lapvar_minz": l16_minz,
        "edge_canny_density": float(np.mean(canny_bin)),
        "edge_p16_canny_maxz": c16_maxz,
    }


def extract_texture_features(img: np.ndarray) -> dict[str, float]:
    """Extract 18 texture features: GLCM, self-referencing local LBP anomaly, and Gabor filter bank."""
    feats: dict[str, float] = {}

    # 1. GLCM global descriptors (4 features)
    quantized = (img // 8).astype(np.uint8)
    angles = [0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0]
    glcm = graycomatrix(
        quantized, distances=[1, 3], angles=angles, levels=32, symmetric=True, normed=True
    )
    for prop in ("contrast", "homogeneity", "energy", "correlation"):
        feats[f"tex_glcm_{prop}"] = float(graycoprops(glcm, prop).mean())

    # 2. Uniform LBP global entropy + local patch histogram anomaly (4 features)
    lbp = local_binary_pattern(img, P=8, R=1, method="uniform").astype(np.uint8)
    global_hist, _ = np.histogram(lbp.ravel(), bins=10, range=(0, 10))
    global_prob = global_hist.astype(np.float64) / (global_hist.sum() + EPS)
    p_pos = global_prob[global_prob > 0]
    feats["tex_lbp_entropy"] = float(-np.sum(p_pos * np.log2(p_pos)))

    # Compare each 8x8 patch's LBP histogram against the image's own median LBP histogram
    lbp_patches = split_into_grid_patches(lbp, grid=8)
    patch_hists = np.zeros((lbp_patches.shape[0], 10), dtype=np.float32)
    for i in range(lbp_patches.shape[0]):
        h_i = np.bincount(lbp_patches[i].ravel(), minlength=10)[:10].astype(np.float32)
        patch_hists[i] = h_i / (h_i.sum() + EPS)

    median_hist = np.median(patch_hists, axis=0, keepdims=True)
    l1_dists = np.sum(np.abs(patch_hists - median_hist), axis=1)
    lbp_dist_maxz, _ = robust_bidirectional_z(l1_dists)
    feats["tex_lbp_patch_dist_max"] = float(np.max(l1_dists))
    feats["tex_lbp_patch_dist_p95"] = float(np.percentile(l1_dists, 95))
    feats["tex_lbp_patch_dist_maxz"] = lbp_dist_maxz

    # 3. Multi-scale Gabor Filter Bank local energy anomalies (10 features)
    img_f = img.astype(np.float32)
    all_maxz = []
    all_minz = []
    for scale_key in ("s1", "s2"):
        scale_means = []
        scale_stds = []
        scale_maxz = []
        scale_minz = []
        for kernel in GABOR_BANK[scale_key]:
            resp = np.abs(cv2.filter2D(img_f, cv2.CV_32F, kernel))
            scale_means.append(float(np.mean(resp)))
            scale_stds.append(float(np.std(resp)))
            p16_e = split_into_grid_patches(resp, grid=16).mean(axis=(1, 2))
            mz, nz = robust_bidirectional_z(p16_e)
            scale_maxz.append(mz)
            scale_minz.append(nz)

        feats[f"tex_gabor_{scale_key}_mean"] = float(np.mean(scale_means))
        feats[f"tex_gabor_{scale_key}_std"] = float(np.mean(scale_stds))
        feats[f"tex_gabor_{scale_key}_maxz_max"] = float(np.max(scale_maxz))
        feats[f"tex_gabor_{scale_key}_minz_max"] = float(np.max(scale_minz))
        all_maxz.extend(scale_maxz)
        all_minz.extend(scale_minz)

    feats["tex_gabor_any_maxz"] = float(np.max(all_maxz))
    feats["tex_gabor_any_minz"] = float(np.max(all_minz))
    return feats


def compute_spectral_residual_map(img: np.ndarray, size: int) -> np.ndarray:
    """
    Compute 2D FFT Spectral Residual saliency map (Ch04: magnitude + phase processing).
    Suppresses repetitive background frequencies so localized surface anomalies stand out.
    """
    small = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    fshift = np.fft.fftshift(np.fft.fft2(small))
    log_amp = np.log(np.abs(fshift) + EPS)
    phase = np.angle(fshift)

    # Subtract local average log-amplitude to retain only anomalous spectral residual
    avg_log_amp = cv2.blur(log_amp.astype(np.float32), (3, 3))
    residual = log_amp - avg_log_amp

    # Inverse 2D FFT combining residual amplitude with original phase
    reconstructed = np.fft.ifft2(np.fft.ifftshift(np.exp(residual + 1j * phase)))
    saliency = (np.abs(reconstructed) ** 2).astype(np.float32)
    saliency = cv2.GaussianBlur(saliency, (9, 9), sigmaX=2.5)

    # Crop thin border to remove circular FFT edge artifacts
    margin = max(4, size // 32)
    return saliency[margin:-margin, margin:-margin]


def extract_frequency_features(img: np.ndarray) -> dict[str, float]:
    """Extract 16 frequency-domain features: 2D DFT energy bands + multi-scale Spectral Residual (Ch04)."""
    img_f = img.astype(np.float32) - float(np.mean(img))
    h, w = img_f.shape

    fshift = np.fft.fftshift(np.fft.fft2(img_f))
    power = np.abs(fshift) ** 2

    cy, cx = h // 2, w // 2
    y_idx, x_idx = np.ogrid[:h, :w]
    dist = np.sqrt((y_idx - cy) ** 2 + (x_idx - cx) ** 2)
    r_norm = dist / (np.sqrt(cy ** 2 + cx ** 2) + EPS)

    non_dc = dist > 0
    total_power = float(np.sum(power[non_dc])) + EPS

    e_low = float(np.sum(power[(r_norm > 0.0) & (r_norm <= 0.20)])) / total_power
    e_mid = float(np.sum(power[(r_norm > 0.20) & (r_norm <= 0.55)])) / total_power
    e_high = float(np.sum(power[r_norm > 0.55])) / total_power
    high_low_ratio = float(e_high / (e_low + EPS))

    p_norm = power[non_dc] / total_power
    p_pos = p_norm[p_norm > 0]
    spec_entropy = float(-np.sum(p_pos * np.log2(p_pos)))

    dy = np.abs(y_idx - cy)
    dx = np.abs(x_idx - cx)
    horiz_e = float(np.sum(power[(dy <= dx) & non_dc]))
    vert_e = float(np.sum(power[(dx < dy) & non_dc]))
    dir_anisotropy = float(abs(horiz_e - vert_e) / (horiz_e + vert_e + EPS))

    # Bidirectional 16x16 patch high-frequency anomaly
    patches = split_into_grid_patches(img.astype(np.float32), grid=16)
    patches = patches - patches.mean(axis=(1, 2), keepdims=True)
    p_power = np.abs(np.fft.fftshift(np.fft.fft2(patches, axes=(-2, -1)), axes=(-2, -1))) ** 2
    ph, pw = patches.shape[1], patches.shape[2]
    pcy, pcx = ph // 2, pw // 2
    py, px = np.ogrid[:ph, :pw]
    pr_norm = np.sqrt((py - pcy) ** 2 + (px - pcx) ** 2) / (np.sqrt(pcy ** 2 + pcx ** 2) + EPS)
    hf_mask = pr_norm > 0.35
    patch_hf = p_power[:, hf_mask].sum(axis=1) / (p_power.sum(axis=(1, 2)) + EPS)
    p16_hf_maxz, p16_hf_minz = robust_bidirectional_z(patch_hf)

    feats: dict[str, float] = {
        "freq_energy_low": e_low,
        "freq_energy_mid": e_mid,
        "freq_energy_high": e_high,
        "freq_high_low_ratio": high_low_ratio,
        "freq_spectral_entropy": spec_entropy,
        "freq_dir_anisotropy": dir_anisotropy,
        "freq_p16_hf_maxz": p16_hf_maxz,
        "freq_p16_hf_minz": p16_hf_minz,
    }

    # Multi-scale Spectral Residual saliency descriptors (Ch04)
    for size in (128, 256):
        sal = compute_spectral_residual_map(img, size=size)
        sal_maxz, _ = robust_bidirectional_z(sal.ravel())
        feats[f"freq_sr{size}_max"] = float(np.max(sal))
        feats[f"freq_sr{size}_p99"] = float(np.percentile(sal, 99))
        feats[f"freq_sr{size}_maxz"] = sal_maxz
        feats[f"freq_sr{size}_kurtosis"] = compute_kurtosis(sal)

    return feats


def extract_all_features(img: np.ndarray) -> dict[str, float]:
    """Combine all 70 handcrafted features into a single flat dictionary."""
    feats: dict[str, float] = {}
    feats.update(extract_intensity_spatial_features(img))
    feats.update(extract_edge_features(img))
    feats.update(extract_texture_features(img))
    feats.update(extract_frequency_features(img))
    return feats


def run_extraction_for_mode(df: pd.DataFrame, mode: str) -> pd.DataFrame:
    """Extract features for all images under a given preprocessing mode ('raw' or 'enhanced')."""
    t0 = time.time()
    rows = []
    total = len(df)

    print(f"\nExtracting v2 features for mode='{mode}' ({total} images)...")
    for idx, row in enumerate(df.itertuples(index=False), start=1):
        img = prep.read_gray_image(BASE_DIR / row.image_path)
        processed = prep.preprocess_image(img, mode=mode)
        feat_dict = extract_all_features(processed)

        record = {
            "image_id": row.image_id,
            "split": row.split,
            "label": int(row.label),
            "class_name": row.class_name,
        }
        record.update(feat_dict)
        rows.append(record)

        if idx % 200 == 0 or idx == total:
            elapsed = time.time() - t0
            print(f"  [{idx:4d}/{total}] processed in {elapsed:.1f}s")

    feat_df = pd.DataFrame(rows)

    meta_cols = ["image_id", "split", "label", "class_name"]
    feature_cols = [c for c in feat_df.columns if c not in meta_cols]
    values = feat_df[feature_cols].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite values detected in extracted features for mode='{mode}'!")

    out_csv = FEATURES_DIR / f"features_{mode}.csv"
    feat_df.to_csv(out_csv, index=False)
    print(f"Saved {len(feature_cols)} features to: {out_csv}")
    return feat_df


def save_separability_plot(feat_df: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    """Rank features by univariate ROC-AUC on the TRAIN split only and plot top 8 distributions."""
    train_df = feat_df[feat_df["split"] == "train"]
    meta_cols = {"image_id", "split", "label", "class_name"}
    feature_cols = [c for c in feat_df.columns if c not in meta_cols]
    y_train = train_df["label"].to_numpy()

    scores = []
    for col in feature_cols:
        auc = roc_auc_score(y_train, train_df[col].to_numpy())
        sep_auc = max(auc, 1.0 - auc)
        scores.append({"feature": col, "train_auc": sep_auc})

    rank_df = pd.DataFrame(scores).sort_values("train_auc", ascending=False).reset_index(drop=True)
    top8 = rank_df.head(8)

    fig, axes = plt.subplots(2, 4, figsize=(16, 7.2))
    fig.suptitle(
        "Top 8 Most Discriminative Handcrafted Features (Train Split Only - Enhanced v2)",
        fontsize=13,
        fontweight="bold",
    )

    non_def = train_df[train_df["label"] == 0]
    defective = train_df[train_df["label"] == 1]

    for ax, row in zip(axes.ravel(), top8.itertuples(index=False)):
        col = row.feature
        ax.hist(non_def[col], bins=25, density=True, alpha=0.6, color="#1f6f3d", label="Non-Defective")
        ax.hist(defective[col], bins=25, density=True, alpha=0.6, color="#b22222", label="Defective")
        ax.set_title(f"{col}\n(Train AUC = {row.train_auc:.3f})", fontsize=9.5, fontweight="bold")
        ax.grid(alpha=0.25)
        ax.tick_params(labelsize=8)

    axes[0, 0].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return rank_df


def main() -> None:
    if not SPLITS_CSV.exists():
        raise FileNotFoundError(f"Split file not found: {SPLITS_CSV}. Run 01_prepare_data.py first.")

    df = pd.read_csv(SPLITS_CSV)
    df_raw = run_extraction_for_mode(df, mode="raw")
    df_enh = run_extraction_for_mode(df, mode="enhanced")

    fig_path = FIGURES_DIR / "03_feature_separability.png"
    rank_df = save_separability_plot(df_enh, fig_path)

    meta_cols = ["image_id", "split", "label", "class_name"]
    n_features = len([c for c in df_enh.columns if c not in meta_cols])

    print("\n" + "=" * 60)
    print("Feature Extraction v2 Summary")
    print("=" * 60)
    print(f"Total handcrafted features : {n_features} (Target range: 8-100)")
    print(f"Raw dataset shape          : {df_raw.shape}")
    print(f"Enhanced dataset shape     : {df_enh.shape}")
    print("\nTop 10 features by univariate Train ROC-AUC (Enhanced v2):")
    print(rank_df.head(10).to_string(index=False))
    print(f"\nSaved separability plot    : {fig_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
