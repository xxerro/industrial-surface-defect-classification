import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


# Resolve project paths
SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent if SCRIPT_DIR.name == "src" else SCRIPT_DIR
FEATURES_DIR = BASE_DIR / "outputs" / "features"
MODELS_DIR = BASE_DIR / "outputs" / "models"
FIGURES_DIR = BASE_DIR / "outputs" / "figures"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

META_COLS = ["image_id", "split", "label", "class_name"]
SEED = 42


def set_seed(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class SurfaceDefectMLP(nn.Module):
    """
    Traditional feed-forward Multilayer Perceptron (MLP) for binary surface defect classification.
    Architecture: Input -> [1-3 Hidden FC layers with ReLU + Dropout] -> Single Sigmoid output neuron.
    """

    def __init__(self, input_dim: int, hidden_dims: list[int], dropout: float = 0.25) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev_dim = input_dim

        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev_dim = h_dim

        # Single output neuron with Sigmoid activation for binary classification
        layers.append(nn.Linear(prev_dim, 1))
        layers.append(nn.Sigmoid())
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(-1)


def load_feature_splits(mode: str) -> dict:
    """Load extracted features CSV and fit StandardScaler strictly on the training split."""
    csv_path = FEATURES_DIR / f"features_{mode}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Feature file not found: {csv_path}. Run 03_features.py first.")

    df = pd.read_csv(csv_path)
    feature_cols = [c for c in df.columns if c not in META_COLS]

    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]
    test_df = df[df["split"] == "test"]

    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_df[feature_cols].to_numpy(dtype=np.float32))
    X_val = scaler.transform(val_df[feature_cols].to_numpy(dtype=np.float32))
    X_test = scaler.transform(test_df[feature_cols].to_numpy(dtype=np.float32))

    y_train = train_df["label"].to_numpy(dtype=np.float32)
    y_val = val_df["label"].to_numpy(dtype=np.float32)
    y_test = test_df["label"].to_numpy(dtype=np.float32)

    return {
        "feature_cols": feature_cols,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
    }


def compute_weighted_bce(
    probs: torch.Tensor, targets: torch.Tensor, pos_weight: float
) -> torch.Tensor:
    """Compute class-weighted Binary Cross-Entropy loss to counter class imbalance."""
    bce_none = nn.functional.binary_cross_entropy(
        torch.clamp(probs, 1e-7, 1.0 - 1e-7), targets, reduction="none"
    )
    weights = torch.where(targets == 1.0, pos_weight, 1.0)
    return (bce_none * weights).mean()


def evaluate_predictions(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict:
    """Compute standard binary classification metrics."""
    preds = (probs >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, preds)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probs)),
    }


def run_experiment(config: dict, data: dict, epochs: int = 120, patience: int = 25) -> dict:
    """Train and evaluate a single MLP experiment configuration with early stopping."""
    set_seed(SEED)

    X_train_t = torch.tensor(data["X_train"], dtype=torch.float32)
    y_train_t = torch.tensor(data["y_train"], dtype=torch.float32)
    X_val_t = torch.tensor(data["X_val"], dtype=torch.float32)
    y_val_t = torch.tensor(data["y_val"], dtype=torch.float32)

    # Positive class weight = (# non-defective) / (# defective) computed on training split only
    n_pos = float(np.sum(data["y_train"] == 1))
    n_neg = float(np.sum(data["y_train"] == 0))
    pos_weight = n_neg / max(n_pos, 1.0)

    train_loader = DataLoader(
        TensorDataset(X_train_t, y_train_t),
        batch_size=config["batch_size"],
        shuffle=True,
    )

    model = SurfaceDefectMLP(
        input_dim=len(data["feature_cols"]),
        hidden_dims=config["hidden_dims"],
        dropout=config["dropout"],
    )

    if config["optimizer"] == "Adam":
        optimizer = torch.optim.Adam(
            model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"]
        )
    elif config["optimizer"] == "SGD":
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=config["lr"],
            momentum=0.9,
            weight_decay=config["weight_decay"],
        )
    else:
        raise ValueError(f"Unsupported optimizer: {config['optimizer']}")

    history = {"train_loss": [], "val_loss": [], "val_auc": [], "val_f1": []}
    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        model.train()
        batch_losses = []
        for xb, yb in train_loader:
            optimizer.zero_grad()
            probs = model(xb)
            loss = compute_weighted_bce(probs, yb, pos_weight)
            loss.backward()
            optimizer.step()
            batch_losses.append(loss.item())

        train_loss = float(np.mean(batch_losses))

        # Validation step
        model.eval()
        with torch.no_grad():
            val_probs_t = model(X_val_t)
            val_loss = float(compute_weighted_bce(val_probs_t, y_val_t, pos_weight).item())
            val_metrics = evaluate_predictions(data["y_val"], val_probs_t.numpy())

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_auc"].append(val_metrics["roc_auc"])
        history["val_f1"].append(val_metrics["f1"])

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    # Restore best weights from validation early stopping
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_probs = model(X_val_t).numpy()

    val_final = evaluate_predictions(data["y_val"], val_probs)
    test_final = None
    if "X_test" in data:
        with torch.no_grad():
            test_probs = model(torch.tensor(data["X_test"], dtype=torch.float32)).numpy()
        test_final = evaluate_predictions(data["y_test"], test_probs)

    return {
        "name": config["name"],
        "mode": config["mode"],
        "hidden_dims": config["hidden_dims"],
        "optimizer": config["optimizer"],
        "lr": config["lr"],
        "dropout": config["dropout"],
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "val_metrics": val_final,
        "test_metrics": test_final,
        "history": history,
        "state_dict": best_state,
    }


def save_training_curves(best_run: dict, out_path: Path) -> None:
    """Plot training/validation loss and validation ROC-AUC/F1 curves for the best model."""
    hist = best_run["history"]
    epochs_axis = range(1, len(hist["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    fig.suptitle(
        f"Training Dynamics - Best Model: {best_run['name']} (Stopped @ Best Epoch {best_run['best_epoch']})",
        fontsize=12.5,
        fontweight="bold",
    )

    # Panel 1: Weighted BCE Loss
    axes[0].plot(epochs_axis, hist["train_loss"], label="Train Loss", color="#2b6cb0", linewidth=2)
    axes[0].plot(epochs_axis, hist["val_loss"], label="Validation Loss", color="#c53030", linewidth=2)
    axes[0].axvline(best_run["best_epoch"], color="gray", linestyle="--", alpha=0.7, label="Best Epoch")
    axes[0].set_title("Weighted Binary Cross-Entropy Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    # Panel 2: Validation ROC-AUC & F1
    axes[1].plot(epochs_axis, hist["val_auc"], label="Val ROC-AUC", color="#2f855a", linewidth=2)
    axes[1].plot(epochs_axis, hist["val_f1"], label="Val F1-Score", color="#b7791f", linewidth=2)
    axes[1].axvline(best_run["best_epoch"], color="gray", linestyle="--", alpha=0.7, label="Best Epoch")
    axes[1].set_title("Validation Performance Across Epochs")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_comparison_chart(summary_df: pd.DataFrame, out_path: Path) -> None:
    """Save a grouped bar chart comparing Test Accuracy, F1-Score, and ROC-AUC across experiments."""
    labels = summary_df["experiment"].tolist()
    x = np.arange(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(13, 5.2))
    ax.bar(x - width, summary_df["test_accuracy"], width, label="Test Accuracy", color="#3182ce")
    ax.bar(x, summary_df["test_f1"], width, label="Test F1-Score", color="#dd6b20")
    ax.bar(x + width, summary_df["test_roc_auc"], width, label="Test ROC-AUC", color="#38a169")

    ax.set_title("MLP Experiments Comparison (Test Set Performance)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.08)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=9)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=8, padding=2)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    datasets = {
        "raw": load_feature_splits("raw"),
        "enhanced": load_feature_splits("enhanced"),
    }

    experiments = [
        {
            "name": "Exp1_Raw_MLP2_Adam",
            "mode": "raw",
            "hidden_dims": [64, 32],
            "optimizer": "Adam",
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "dropout": 0.25,
            "batch_size": 32,
        },
        {
            "name": "Exp2_Enh_MLP2_Adam",
            "mode": "enhanced",
            "hidden_dims": [64, 32],
            "optimizer": "Adam",
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "dropout": 0.25,
            "batch_size": 32,
        },
        {
            "name": "Exp3_Enh_MLP1_Adam",
            "mode": "enhanced",
            "hidden_dims": [64],
            "optimizer": "Adam",
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "dropout": 0.20,
            "batch_size": 32,
        },
        {
            "name": "Exp4_Enh_MLP3_Adam",
            "mode": "enhanced",
            "hidden_dims": [128, 64, 32],
            "optimizer": "Adam",
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "dropout": 0.30,
            "batch_size": 32,
        },
        {
            "name": "Exp5_Enh_MLP2_SGD",
            "mode": "enhanced",
            "hidden_dims": [64, 32],
            "optimizer": "SGD",
            "lr": 1e-2,
            "weight_decay": 1e-4,
            "dropout": 0.25,
            "batch_size": 32,
        },
        {
            "name": "Exp6_Raw_MLP2_SGD",
            "mode": "raw",
            "hidden_dims": [64, 32],
            "optimizer": "SGD",
            "lr": 1e-2,
            "weight_decay": 1e-4,
            "dropout": 0.25,
            "batch_size": 32,
        },
    ]

    runs = []
    summary_rows = []
    print("Running 6 MLP experiments (Raw vs Enhanced, Depth 1-3, Adam vs SGD)...\n")

    for cfg in experiments:
        res = run_experiment(cfg, datasets[cfg["mode"]])
        runs.append(res)
        vm = res["val_metrics"]
        tm = res["test_metrics"]

        summary_rows.append(
            {
                "experiment": res["name"],
                "mode": res["mode"],
                "architecture": str(res["hidden_dims"]),
                "optimizer": res["optimizer"],
                "best_epoch": res["best_epoch"],
                "val_f1": round(vm["f1"], 4),
                "val_roc_auc": round(vm["roc_auc"], 4),
                "test_accuracy": round(tm["accuracy"], 4),
                "test_precision": round(tm["precision"], 4),
                "test_recall": round(tm["recall"], 4),
                "test_f1": round(tm["f1"], 4),
                "test_roc_auc": round(tm["roc_auc"], 4),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    results_csv = BASE_DIR / "outputs" / "experiment_results.csv"
    summary_df.to_csv(results_csv, index=False)

    # Select best model strictly by Validation ROC-AUC (no test set leakage)
    best_run = max(runs, key=lambda r: r["val_metrics"]["roc_auc"])
    best_data = datasets[best_run["mode"]]

    checkpoint = {
        "experiment_name": best_run["name"],
        "mode": best_run["mode"],
        "input_dim": len(best_data["feature_cols"]),
        "hidden_dims": best_run["hidden_dims"],
        "dropout": best_run["dropout"],
        "optimizer": best_run["optimizer"],
        "feature_cols": best_data["feature_cols"],
        "scaler_mean": best_data["scaler_mean"],
        "scaler_scale": best_data["scaler_scale"],
        "state_dict": best_run["state_dict"],
    }
    best_model_path = MODELS_DIR / "best_mlp.pt"
    torch.save(checkpoint, best_model_path)

    # Generate report figures
    curves_path = FIGURES_DIR / "04_training_curves.png"
    comp_path = FIGURES_DIR / "04_experiments_comparison.png"
    save_training_curves(best_run, curves_path)
    save_comparison_chart(summary_df, comp_path)

    print("=" * 95)
    print("MLP Experiments Comparison Table")
    print("=" * 95)
    print(summary_df.to_string(index=False))
    print("=" * 95)
    print(
        f"\nSelected Best Model (by Val ROC-AUC): {best_run['name']} "
        f"| Val AUC={best_run['val_metrics']['roc_auc']:.4f} "
        f"| Test F1={best_run['test_metrics']['f1']:.4f} "
        f"| Test AUC={best_run['test_metrics']['roc_auc']:.4f}"
    )
    print(f"Saved model checkpoint : {best_model_path}")
    print(f"Saved results CSV      : {results_csv}")
    print(f"Saved training curves  : {curves_path}")
    print(f"Saved comparison chart : {comp_path}")


if __name__ == "__main__":
    main()
