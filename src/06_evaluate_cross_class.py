"""Evaluate the frozen Class1 model on official DAGM test splits."""

import argparse
import importlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix


data_prep = importlib.import_module("01_prepare_data")
training = importlib.import_module("04_train_mlp")
evaluation = importlib.import_module("05_evaluate_demo")


def find_official_split(class_dir: Path, split: str) -> Path:
    matches = [
        path.parent.parent
        for path in class_dir.rglob("Labels.txt")
        if path.parent.name == "Label" and path.parent.parent.name == split
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one {split}/Label/Labels.txt under {class_dir}, found {len(matches)}."
        )
    return matches[0]


def find_test_dir(class_dir: Path) -> Path:
    return find_official_split(class_dir, "Test")


def evaluate_class(test_dir: Path, checkpoint: dict, model) -> dict:
    samples = list(data_prep.iter_dagm_labels(test_dir))
    labels = np.array([label for _, label, _, _ in samples])
    if set(labels) != {0, 1}:
        raise ValueError(f"Expected both binary labels in {test_dir}.")

    features = []
    for _, _, image_path, _ in samples:
        image = evaluation.prep.read_gray_image(image_path)
        processed = evaluation.prep.preprocess_image(image, mode=checkpoint["mode"])
        features.append(evaluation.extract_checkpoint_features(processed, checkpoint))

    return score_features(labels, np.stack(features), checkpoint, model)


def score_features(labels: np.ndarray, features: np.ndarray, checkpoint: dict, model) -> dict:
    scaled = evaluation.scale_features(features, checkpoint)
    if not np.isfinite(scaled).all():
        raise ValueError("Non-finite features in the evaluated split.")
    scores = evaluation.predict_probs(model, scaled)
    threshold = float(checkpoint.get("threshold", 0.5))
    metrics = training.evaluate_predictions(labels, scores, threshold)
    tn, fp, fn, tp = confusion_matrix(labels, scores >= threshold, labels=[0, 1]).ravel()
    return {
        "experiment": checkpoint["experiment_name"],
        "mode": checkpoint["mode"],
        "threshold": threshold,
        "n_images": len(labels),
        "n_defective": int(labels.sum()),
        **metrics,
        "average_precision": average_precision_score(labels, scores),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classes", type=int, nargs="+", choices=range(2, 11), required=True)
    parser.add_argument("--data-root", type=Path, default=evaluation.BASE_DIR / "data" / "external")
    parser.add_argument(
        "--output", type=Path, default=evaluation.BASE_DIR / "outputs" / "cross_class_results.csv"
    )
    args = parser.parse_args()
    test_dirs = {
        f"Class{number}": find_test_dir(args.data_root / f"Class{number}")
        for number in dict.fromkeys(args.classes)
    }
    checkpoint, model = evaluation.load_best_checkpoint()
    rows = []
    for name, test_dir in test_dirs.items():
        print(f"Evaluating {name} official Test split", flush=True)
        rows.append({"dagm_class": name, **evaluate_class(test_dir, checkpoint, model)})

    results = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False, float_format="%.6f")
    print(results.to_string(index=False))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
