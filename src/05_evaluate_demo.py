import argparse
import importlib
import sys
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


# Resolve project paths and allow importing sibling modules
SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent if SCRIPT_DIR.name == "src" else SCRIPT_DIR
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

prep = importlib.import_module("02_preprocessing")
feat_mod = importlib.import_module("03_features")
train_mod = importlib.import_module("04_train_mlp")

SPLITS_CSV = BASE_DIR / "data" / "splits.csv"
FEATURES_DIR = BASE_DIR / "outputs" / "features"
MODELS_DIR = BASE_DIR / "outputs" / "models"
FIGURES_DIR = BASE_DIR / "outputs" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def load_best_checkpoint(ckpt_path: Path = MODELS_DIR / "best_mlp.pt") -> tuple[dict, torch.nn.Module]:
    """Load saved best MLP checkpoint and reconstruct the model in evaluation mode."""
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}. Run 04_train_mlp.py first.")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = train_mod.SurfaceDefectMLP(
        input_dim=ckpt["input_dim"],
        hidden_dims=ckpt["hidden_dims"],
        dropout=ckpt["dropout"],
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return ckpt, model


def scale_features(X: np.ndarray, ckpt: dict) -> np.ndarray:
    """Apply saved training StandardScaler parameters safely."""
    mean = np.array(ckpt["scaler_mean"], dtype=np.float32)
    scale = np.array(ckpt["scaler_scale"], dtype=np.float32)
    scale = np.where(scale == 0.0, 1.0, scale)
    return (X.astype(np.float32) - mean) / scale


def predict_probs(model: torch.nn.Module, X_scaled: np.ndarray) -> np.ndarray:
    """Run forward pass and return defect probabilities."""
    with torch.no_grad():
        tensor_x = torch.tensor(X_scaled, dtype=torch.float32)
        return model(tensor_x).numpy()


def extract_checkpoint_features(processed: np.ndarray, ckpt: dict) -> np.ndarray:
    """Extract image features in the exact order expected by the checkpoint."""
    features = feat_mod.extract_all_features(processed)
    return np.array([features[name] for name in ckpt["feature_cols"]], dtype=np.float32)


def map_feature_category(feature_name: str) -> str:
    """Map each handcrafted feature name to its course domain category."""
    if feature_name.startswith(("int_", "dog_", "morph_")):
        return "Intensity & Spatial (Ch03)"
    if feature_name.startswith("edge_"):
        return "Edges & Derivatives (Ch03)"
    if feature_name.startswith("tex_"):
        return "Texture (GLCM/LBP/Gabor)"
    if feature_name.startswith("freq_"):
        return "Frequency Domain (Ch04)"
    return "Other"


def save_confusion_and_roc(
    y_true: np.ndarray,
    probs: np.ndarray,
    preds: np.ndarray,
    exp_name: str,
    out_path: Path,
) -> None:
    """Plot side-by-side Confusion Matrix and ROC Curve for the test set."""
    cm = confusion_matrix(y_true, preds)
    fpr, tpr, _ = roc_curve(y_true, probs)
    auc_val = roc_auc_score(y_true, probs)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))
    fig.suptitle(f"Final Test Evaluation - {exp_name} (n={len(y_true)})", fontsize=13, fontweight="bold")

    # Left: Confusion Matrix
    im = axes[0].imshow(cm, interpolation="nearest", cmap="Blues")
    axes[0].set_title("Confusion Matrix (Test Set)", fontsize=11, fontweight="bold")
    class_labels = ["Non-Defective (0)", "Defective (1)"]
    axes[0].set_xticks([0, 1])
    axes[0].set_yticks([0, 1])
    axes[0].set_xticklabels(class_labels, fontsize=9.5)
    axes[0].set_yticklabels(class_labels, fontsize=9.5)
    axes[0].set_xlabel("Predicted Label", fontsize=10)
    axes[0].set_ylabel("True Label", fontsize=10)

    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            pct = 100.0 * cm[i, j] / max(cm[i].sum(), 1)
            axes[0].text(
                j,
                i,
                f"{cm[i, j]}\n({pct:.1f}%)",
                ha="center",
                va="center",
                fontsize=12,
                fontweight="bold",
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

    # Right: ROC Curve
    axes[1].plot(fpr, tpr, color="#1f6f3d", linewidth=2.5, label=f"MLP ROC (AUC = {auc_val:.4f})")
    axes[1].plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1.2, label="Random Baseline")
    axes[1].set_title("Receiver Operating Characteristic (ROC) Curve", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("False Positive Rate (FPR)", fontsize=10)
    axes[1].set_ylabel("True Positive Rate (TPR / Recall)", fontsize=10)
    axes[1].set_xlim(-0.02, 1.02)
    axes[1].set_ylim(-0.02, 1.05)
    axes[1].legend(loc="lower right", fontsize=9.5)
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def compute_permutation_importance(
    model: torch.nn.Module,
    X_scaled: np.ndarray,
    y_true: np.ndarray,
    feature_cols: list[str],
    threshold: float,
    n_repeats: int = 25,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute individual and category-level permutation feature importance on the test set."""
    rng = np.random.default_rng(seed)
    base_probs = predict_probs(model, X_scaled)
    base_f1 = f1_score(y_true, (base_probs >= threshold).astype(int), zero_division=0)
    base_auc = roc_auc_score(y_true, base_probs)

    # 1. Individual feature permutation importance
    feat_rows = []
    for col_idx, col_name in enumerate(feature_cols):
        f1_drops = []
        auc_drops = []
        for _ in range(n_repeats):
            X_perm = X_scaled.copy()
            X_perm[:, col_idx] = rng.permutation(X_perm[:, col_idx])
            perm_probs = predict_probs(model, X_perm)
            perm_f1 = f1_score(y_true, (perm_probs >= threshold).astype(int), zero_division=0)
            perm_auc = roc_auc_score(y_true, perm_probs)
            f1_drops.append(base_f1 - perm_f1)
            auc_drops.append(base_auc - perm_auc)

        feat_rows.append(
            {
                "feature": col_name,
                "category": map_feature_category(col_name),
                "f1_drop_mean": float(np.mean(f1_drops)),
                "f1_drop_std": float(np.std(f1_drops)),
                "auc_drop_mean": float(np.mean(auc_drops)),
                "auc_drop_std": float(np.std(auc_drops)),
            }
        )

    feat_imp_df = (
        pd.DataFrame(feat_rows)
        .sort_values(["f1_drop_mean", "auc_drop_mean"], ascending=False)
        .reset_index(drop=True)
    )

    # 2. Grouped feature-family permutation importance (shuffling an entire family together)
    categories = sorted(set(map_feature_category(c) for c in feature_cols))
    cat_rows = []
    for cat in categories:
        cat_indices = [i for i, c in enumerate(feature_cols) if map_feature_category(c) == cat]
        f1_drops = []
        auc_drops = []
        for _ in range(n_repeats):
            X_perm = X_scaled.copy()
            perm_order = rng.permutation(len(X_scaled))
            X_perm[:, cat_indices] = X_perm[perm_order][:, cat_indices]
            perm_probs = predict_probs(model, X_perm)
            f1_drops.append(base_f1 - f1_score(y_true, (perm_probs >= threshold).astype(int), zero_division=0))
            auc_drops.append(base_auc - roc_auc_score(y_true, perm_probs))

        cat_rows.append(
            {
                "category": cat,
                "num_features": len(cat_indices),
                "f1_drop_mean": float(np.mean(f1_drops)),
                "f1_drop_std": float(np.std(f1_drops)),
                "auc_drop_mean": float(np.mean(auc_drops)),
            }
        )

    cat_imp_df = (
        pd.DataFrame(cat_rows)
        .sort_values("f1_drop_mean", ascending=False)
        .reset_index(drop=True)
    )
    return feat_imp_df, cat_imp_df


def save_feature_importance_figure(
    feat_imp_df: pd.DataFrame, cat_imp_df: pd.DataFrame, out_path: Path
) -> None:
    """Plot top 15 individual features and grouped domain category importance."""
    top15 = feat_imp_df.head(15).iloc[::-1]
    cat_plot = cat_imp_df.iloc[::-1]

    cat_colors = {
        "Intensity & Spatial (Ch03)": "#3182ce",
        "Edges & Derivatives (Ch03)": "#dd6b20",
        "Texture (GLCM/LBP/Gabor)": "#38a169",
        "Frequency Domain (Ch04)": "#805ad5",
    }

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), gridspec_kw={"width_ratios": [1.45, 1.0]})
    fig.suptitle("Permutation Feature Importance Analysis (Test Set)", fontsize=13, fontweight="bold")

    # Left: Top 15 individual features
    bar_colors = [cat_colors.get(c, "#4a5568") for c in top15["category"]]
    axes[0].barh(
        top15["feature"],
        top15["f1_drop_mean"],
        xerr=top15["f1_drop_std"],
        color=bar_colors,
        alpha=0.9,
        capsize=3,
    )
    axes[0].set_title("Top 15 Individual Handcrafted Features", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Mean F1-Score Drop When Shuffled")
    axes[0].grid(axis="x", alpha=0.25)
    axes[0].tick_params(labelsize=8.5)

    # Right: Feature family importance
    fam_colors = [cat_colors.get(c, "#4a5568") for c in cat_plot["category"]]
    bars = axes[1].barh(
        [f"{r.category}\n({r.num_features} feats)" for r in cat_plot.itertuples()],
        cat_plot["f1_drop_mean"],
        xerr=cat_plot["f1_drop_std"],
        color=fam_colors,
        alpha=0.9,
        capsize=4,
    )
    axes[1].set_title("Feature Category Importance (Group Shuffled)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Mean F1-Score Drop When Entire Group Shuffled")
    axes[1].grid(axis="x", alpha=0.25)
    axes[1].tick_params(labelsize=9)
    axes[1].bar_label(bars, fmt="%.3f", padding=4, fontsize=9)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_error_analysis_figure(
    test_meta: pd.DataFrame, probs: np.ndarray, preds: np.ndarray, out_path: Path
) -> None:
    """Visualize all misclassified test samples with ground-truth defect contours."""
    df_err = test_meta.copy()
    df_err["prob"] = probs
    df_err["pred"] = preds
    misclassified = df_err[df_err["label"] != df_err["pred"]].reset_index(drop=True)

    if len(misclassified) == 0:
        print("Zero misclassified test samples! Skipping error analysis figure.")
        return

    n_show = min(len(misclassified), 6)
    fig, axes = plt.subplots(1, n_show, figsize=(4.8 * n_show, 4.8))
    if n_show == 1:
        axes = [axes]

    fig.suptitle(
        f"Error Analysis: Misclassified Test Samples ({len(misclassified)} out of {len(df_err)})",
        fontsize=12.5,
        fontweight="bold",
    )

    for ax, row in zip(axes, misclassified.head(n_show).itertuples(index=False)):
        img = prep.read_gray_image(BASE_DIR / row.image_path)
        vis = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        if isinstance(row.mask_path, str) and row.mask_path:
            mask = prep.read_gray_image(BASE_DIR / row.mask_path)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, contours, -1, (255, 50, 50), 2)

        err_type = "False Negative (Missed Defect)" if row.label == 1 else "False Positive (False Alarm)"
        ax.imshow(vis)
        ax.set_title(
            f"{row.image_id} | {err_type}\nTrue={row.label}, Pred={row.pred}, P(defect)={row.prob:.3f}",
            fontsize=9.5,
            color="#b22222",
            fontweight="bold",
        )
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_demo_showcase(
    test_meta: pd.DataFrame, probs: np.ndarray, preds: np.ndarray, out_path: Path
) -> None:
    """Save a 2x3 presentation-ready showcase of correct test predictions (normal & defective)."""
    df_eval = test_meta.copy()
    df_eval["prob"] = probs
    df_eval["pred"] = preds

    normal_ok = df_eval[(df_eval["label"] == 0) & (df_eval["pred"] == 0)].sample(n=3, random_state=7)
    defect_ok = df_eval[(df_eval["label"] == 1) & (df_eval["pred"] == 1)].sample(n=3, random_state=7)

    fig, axes = plt.subplots(2, 3, figsize=(13, 8.2))
    fig.suptitle("MLP Surface Inspection Demo Showcase (Unseen Test Images)", fontsize=13, fontweight="bold")

    # Row 1: Correctly identified Non-Defective surfaces
    for ax, row in zip(axes[0], normal_ok.itertuples(index=False)):
        img = prep.read_gray_image(BASE_DIR / row.image_path)
        ax.imshow(img, cmap="gray")
        ax.set_title(
            f"{row.image_id} -> NON-DEFECTIVE\nP(defect) = {row.prob*100:.1f}% | Ground Truth: OK",
            fontsize=9.5,
            color="#1f6f3d",
            fontweight="bold",
        )
        ax.axis("off")

    # Row 2: Correctly identified Defective surfaces (green contour shows true defect location)
    for ax, row in zip(axes[1], defect_ok.itertuples(index=False)):
        img = prep.read_gray_image(BASE_DIR / row.image_path)
        vis = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        if isinstance(row.mask_path, str) and row.mask_path:
            mask = prep.read_gray_image(BASE_DIR / row.mask_path)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, contours, -1, (255, 60, 60), 2)
        ax.imshow(vis)
        ax.set_title(
            f"{row.image_id} -> DEFECTIVE\nP(defect) = {row.prob*100:.1f}% | Ground Truth: DEFECT",
            fontsize=9.5,
            color="#b22222",
            fontweight="bold",
        )
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def run_live_single_image_demo(image_path_str: str, show_window: bool = True) -> None:
    """Run live end-to-end inspection on a single input image for presentation demo."""
    t0 = time.time()
    ckpt, model = load_best_checkpoint()
    threshold = float(ckpt.get("threshold", 0.5))

    img_path = Path(image_path_str)
    if not img_path.is_absolute():
        candidate = BASE_DIR / img_path
        if candidate.exists():
            img_path = candidate
    if not img_path.exists():
        raise FileNotFoundError(f"Input image not found: {img_path}")

    raw_img = prep.read_gray_image(img_path)
    processed = prep.preprocess_image(raw_img, mode=ckpt["mode"])
    feature_cols = ckpt["feature_cols"]
    x_vec = extract_checkpoint_features(processed, ckpt)[None, :]
    x_scaled = scale_features(x_vec, ckpt)

    prob = float(predict_probs(model, x_scaled)[0])
    is_defective = prob >= threshold
    verdict = "DEFECTIVE" if is_defective else "NON-DEFECTIVE"
    elapsed_ms = (time.time() - t0) * 1000.0

    # Identify top 5 strongest standardized feature deviations for this image
    abs_z = np.abs(x_scaled[0])
    top5_idx = np.argsort(abs_z)[::-1][:5]

    print("\n" + "=" * 65)
    print("LIVE INDUSTRIAL SURFACE INSPECTION DEMO")
    print("=" * 65)
    print(f"Input Image      : {img_path.name}")
    print(f"Model Used       : {ckpt['experiment_name']} (mode={ckpt['mode']})")
    print(f"Decision         : {verdict}")
    print(f"Defect Prob      : {prob * 100:.2f}% (Threshold = {threshold * 100:.0f}%)")
    print(f"Inference Time   : {elapsed_ms:.1f} ms")
    print("\nTop 5 Anomalous Handcrafted Features (Standardized Z-Score):")
    for idx in top5_idx:
        print(f"  - {feature_cols[idx]:25s} : raw={x_vec[0, idx]:8.3f} | z={x_scaled[0, idx]:+6.2f}")
    print("=" * 65)

    # Create a clean diagnostic card for live presentation
    sobel_vis = prep.compute_sobel_magnitude(processed)
    fft_vis = prep.compute_fft_log_spectrum(processed)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5))
    title_color = "#b22222" if is_defective else "#1f6f3d"
    fig.suptitle(
        f"Live Inspection Result: {verdict} (Defect Probability: {prob*100:.2f}%) - {img_path.name}",
        fontsize=12.5,
        fontweight="bold",
        color=title_color,
    )

    axes[0].imshow(processed, cmap="gray")
    axes[0].set_title(f"Input Surface ({ckpt['mode']})", fontsize=10, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(sobel_vis, cmap="gray")
    axes[1].set_title("Sobel Edge Magnitude (Ch03)", fontsize=10, fontweight="bold")
    axes[1].axis("off")

    axes[2].imshow(fft_vis, cmap="gray")
    axes[2].set_title("2D FFT Log Spectrum (Ch04)", fontsize=10, fontweight="bold")
    axes[2].axis("off")

    out_demo_fig = FIGURES_DIR / f"demo_result_{img_path.stem}.png"
    plt.tight_layout()
    plt.savefig(out_demo_fig, dpi=180, bbox_inches="tight")
    print(f"Saved diagnostic card : {out_demo_fig}")

    if show_window:
        plt.show()
    plt.close(fig)


def run_full_evaluation() -> None:
    """Run full test-set evaluation, permutation feature importance, error analysis, and demo showcase."""
    ckpt, model = load_best_checkpoint()
    threshold = float(ckpt.get("threshold", 0.5))
    mode = ckpt["mode"]
    feature_cols = ckpt["feature_cols"]

    feat_csv = FEATURES_DIR / f"features_{mode}.csv"
    df_feat = pd.read_csv(feat_csv)
    df_splits = pd.read_csv(SPLITS_CSV)

    test_feat = df_feat[df_feat["split"] == "test"].reset_index(drop=True)
    test_meta = df_splits[df_splits["split"] == "test"].reset_index(drop=True)

    # Verify exact row alignment between features and metadata
    assert (test_feat["image_id"].values == test_meta["image_id"].values).all(), "Test split misalignment!"

    X_test_raw = test_feat[feature_cols].to_numpy(dtype=np.float32)
    X_test_scaled = scale_features(X_test_raw, ckpt)
    y_test = test_feat["label"].to_numpy(dtype=int)

    probs = predict_probs(model, X_test_scaled)
    preds = (probs >= threshold).astype(int)

    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds, zero_division=0)
    rec = recall_score(y_test, preds, zero_division=0)
    f1 = f1_score(y_test, preds, zero_division=0)
    auc = roc_auc_score(y_test, probs)
    tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()

    print("=" * 70)
    print(f"FINAL TEST SET EVALUATION REPORT ({ckpt['experiment_name']})")
    print("=" * 70)
    print(f"Preprocessing Mode : {mode}")
    print(f"Architecture       : {ckpt['input_dim']} -> {ckpt['hidden_dims']} -> 1 (Sigmoid)")
    print(f"Optimizer          : {ckpt['optimizer']}")
    print(f"Decision Threshold : {threshold:.2f}")
    print("-" * 70)
    print(f"Accuracy  : {acc:.4f} ({acc*100:.2f}%)")
    print(f"Precision : {prec:.4f} ({prec*100:.2f}%)")
    print(f"Recall    : {rec:.4f} ({rec*100:.2f}%)")
    print(f"F1-Score  : {f1:.4f}")
    print(f"ROC-AUC   : {auc:.4f}")
    print(f"Counts    : TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    print("\nDetailed Classification Report:")
    print(classification_report(y_test, preds, target_names=["Non-Defective", "Defective"], digits=4))

    # 1. Confusion Matrix & ROC Curve
    cm_roc_path = FIGURES_DIR / "05_confusion_roc.png"
    save_confusion_and_roc(y_test, probs, preds, ckpt["experiment_name"], cm_roc_path)

    # 2. Permutation Feature Importance
    print("Computing permutation feature importance (25 repeats)...")
    feat_imp_df, cat_imp_df = compute_permutation_importance(
        model, X_test_scaled, y_test, feature_cols, threshold, n_repeats=25
    )
    feat_imp_csv = BASE_DIR / "outputs" / "feature_importance.csv"
    feat_imp_df.to_csv(feat_imp_csv, index=False)

    imp_fig_path = FIGURES_DIR / "05_feature_importance.png"
    save_feature_importance_figure(feat_imp_df, cat_imp_df, imp_fig_path)

    print("\nTop 10 Most Important Features (Permutation F1 Drop):")
    print(feat_imp_df[["feature", "category", "f1_drop_mean", "auc_drop_mean"]].head(10).to_string(index=False))

    print("\nFeature Category Importance (Group Shuffled):")
    print(cat_imp_df.to_string(index=False))

    # 3. Error Analysis
    err_fig_path = FIGURES_DIR / "05_error_analysis.png"
    save_error_analysis_figure(test_meta, probs, preds, err_fig_path)

    # 4. Presentation Demo Showcase
    demo_fig_path = FIGURES_DIR / "05_demo_showcase.png"
    save_demo_showcase(test_meta, probs, preds, demo_fig_path)

    print("\n" + "=" * 70)
    print("Saved Evaluation Artifacts:")
    print(f"  - Confusion Matrix & ROC : {cm_roc_path}")
    print(f"  - Feature Importance Plot: {imp_fig_path}")
    print(f"  - Feature Importance CSV : {feat_imp_csv}")
    print(f"  - Error Analysis Plot    : {err_fig_path}")
    print(f"  - Demo Showcase Plot     : {demo_fig_path}")
    print("=" * 70)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate best MLP model and run live surface inspection demo.")
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Optional path to a single image to run live demo prediction.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save live demo card without popping up a matplotlib window.",
    )
    args = parser.parse_args()

    if args.image:
        run_live_single_image_demo(args.image, show_window=not args.no_show)
    else:
        run_full_evaluation()


if __name__ == "__main__":
    main()
