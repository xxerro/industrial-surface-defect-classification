"""Train a binary MLP on official DAGM training splits."""

import argparse
import importlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


cross = importlib.import_module("06_evaluate_cross_class")
evaluation = cross.evaluation
training = cross.training
BASE_DIR = evaluation.BASE_DIR

CONFIG = {
    "name": "Pooled_Class1_Class2_Class3_Raw_MLP2_Adam",
    "mode": "raw",
    "hidden_dims": [64, 32],
    "optimizer": "Adam",
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "dropout": 0.25,
    "batch_size": 32,
}


def feature_path(directory: Path, class_number: int, split: str) -> Path:
    return directory / f"Class{class_number}_{split.lower()}.csv"


def extract_split(args: argparse.Namespace) -> None:
    checkpoint, _ = evaluation.load_best_checkpoint()
    if checkpoint["mode"] != CONFIG["mode"]:
        raise ValueError("The Class1 reference checkpoint must use raw image features.")
    cv2.setNumThreads(1)
    directory = cross.find_official_split(args.data_root / f"Class{args.dagm_class}", args.split)
    samples = list(cross.data_prep.iter_dagm_labels(directory))
    columns = ["image_id", "label", *checkpoint["feature_cols"]]

    def extract(sample):
        item_id, label, path, _ = sample
        image = evaluation.prep.read_gray_image(path)
        processed = evaluation.prep.preprocess_image(image, mode=CONFIG["mode"])
        return [item_id, label, *evaluation.extract_checkpoint_features(processed, checkpoint)]

    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for index, row in enumerate(pool.map(extract, samples), start=1):
            rows.append(row)
            if index % 100 == 0:
                print(f"Class{args.dagm_class} {args.split}: {index}/{len(samples)}", flush=True)

    frame = pd.DataFrame(rows, columns=columns)
    if set(frame["label"]) != {0, 1} or frame["image_id"].duplicated().any():
        raise ValueError(f"Expected unique IDs and both binary labels in {directory}.")
    if not np.isfinite(frame[checkpoint["feature_cols"]].to_numpy()).all():
        raise ValueError(f"Non-finite features in {directory}.")
    path = feature_path(args.feature_dir, args.dagm_class, args.split)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    print(f"Saved {len(frame)} images to {path}")


def fit_and_compare(args: argparse.Namespace) -> None:
    baseline, reference_model = evaluation.load_best_checkpoint()
    config = CONFIG
    reference_name = "Class1-only"
    model_filename = "pooled_mlp.pt"
    results_filename = "pooled_model_comparison.csv"
    if args.through_class == 5:
        baseline, reference_model = evaluation.load_best_checkpoint(evaluation.MODELS_DIR / "pooled_mlp.pt")
        config = {**CONFIG, "name": "Pooled_Class1_to_Class5_Raw_MLP2_Adam"}
        reference_name = "Pooled Class1-3"
        model_filename = "pooled_class1_to_5_mlp.pt"
        results_filename = "pooled_class1_to_5_comparison.csv"
    external_classes = range(2, args.through_class + 1)
    columns = baseline["feature_cols"]
    class1 = pd.read_csv(args.class1_features)
    train_parts = [class1.loc[class1["split"].eq("train")]]
    val_parts = [class1.loc[class1["split"].eq("val")]]
    for number in external_classes:
        official_train = pd.read_csv(feature_path(args.feature_dir, number, "Train"))
        train, val = train_test_split(
            official_train, test_size=0.20, stratify=official_train["label"], random_state=training.SEED
        )
        train_parts.append(train)
        val_parts.append(val)

    train = pd.concat(train_parts, ignore_index=True)
    val = pd.concat(val_parts, ignore_index=True)
    scaler = StandardScaler()
    data = {
        "feature_cols": columns,
        "X_train": scaler.fit_transform(train[columns].to_numpy(dtype=np.float32)),
        "X_val": scaler.transform(val[columns].to_numpy(dtype=np.float32)),
        "y_train": train["label"].to_numpy(dtype=np.float32),
        "y_val": val["label"].to_numpy(dtype=np.float32),
    }
    print(f"Fitting on {len(train)} training images with {len(val)} validation images.", flush=True)
    run = training.run_experiment(config, data)
    checkpoint = {
        "experiment_name": run["name"],
        "mode": run["mode"],
        "input_dim": len(columns),
        "hidden_dims": run["hidden_dims"],
        "dropout": run["dropout"],
        "optimizer": run["optimizer"],
        "feature_cols": columns,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "state_dict": run["state_dict"],
        "threshold": float(baseline.get("threshold", 0.5)),
        "best_epoch": run["best_epoch"],
        "training_domains": [f"Class{number}" for number in range(1, args.through_class + 1)],
        "training_count": len(train),
        "validation_count": len(val),
    }
    pooled_model = training.SurfaceDefectMLP(len(columns), run["hidden_dims"], run["dropout"])
    pooled_model.load_state_dict(run["state_dict"])
    pooled_model.eval()

    # Load external test features only after model fitting and epoch selection have finished.
    test_sets = [class1.loc[class1["split"].eq("test")]]
    test_sets.extend(pd.read_csv(feature_path(args.feature_dir, number, "Test")) for number in external_classes)
    rows = []
    for number, frame in enumerate(test_sets, start=1):
        labels = frame["label"].to_numpy(dtype=int)
        features = frame[columns].to_numpy(dtype=np.float32)
        for name, ckpt, model in (
            (reference_name, baseline, reference_model),
            (f"Pooled Class1-{args.through_class}", checkpoint, pooled_model),
        ):
            rows.append({
                "dagm_class": f"Class{number}",
                "training_data": name,
                **cross.score_features(labels, features, ckpt, model),
            })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_dir = args.output_dir / "models"
    model_dir.mkdir(exist_ok=True)
    torch.save(checkpoint, model_dir / model_filename)
    results = pd.DataFrame(rows)
    results.to_csv(args.output_dir / results_filename, index=False, float_format="%.6f")
    print(f"Selected epoch {run['best_epoch']} by validation loss.")
    print(results.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    extract = commands.add_parser("extract", help="Extract raw features for one external split.")
    extract.add_argument("--class", dest="dagm_class", type=int, choices=range(2, 6), required=True)
    extract.add_argument("--split", choices=("Train", "Test"), required=True)
    extract.add_argument("--data-root", type=Path, default=BASE_DIR / "data" / "external")
    extract.add_argument("--workers", type=int, choices=range(1, 17), default=4)
    extract.set_defaults(run=extract_split)
    fit = commands.add_parser("fit", help="Train the pooled MLP and score both checkpoints.")
    fit.add_argument("--through-class", type=int, choices=(3, 5), default=3)
    fit.add_argument("--class1-features", type=Path, default=evaluation.FEATURES_DIR / "features_raw.csv")
    fit.add_argument("--output-dir", type=Path, default=BASE_DIR / "outputs")
    fit.set_defaults(run=fit_and_compare)
    for command in (extract, fit):
        command.add_argument("--feature-dir", type=Path, default=BASE_DIR / "outputs" / "pooled_features")
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
