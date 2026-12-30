"""Select a global threshold using Class4 validation and evaluate five held-out test sets."""

import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

pooled = importlib.import_module("07_train_pooled_mlp")
cross = pooled.cross
evaluation = pooled.evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-dir", type=Path, default=pooled.BASE_DIR / "outputs" / "pooled_features")
    parser.add_argument("--class1-features", type=Path, default=evaluation.FEATURES_DIR / "features_raw.csv")
    parser.add_argument("--output-dir", type=Path, default=pooled.BASE_DIR / "outputs")
    args = parser.parse_args()

    checkpoint, model = evaluation.load_best_checkpoint(evaluation.MODELS_DIR / "pooled_class1_to_5_mlp.pt")
    columns = checkpoint["feature_cols"]

    def predict(frame: pd.DataFrame) -> np.ndarray:
        matrix = frame[columns].to_numpy(dtype=np.float32)
        return evaluation.predict_probs(model, evaluation.scale_features(matrix, checkpoint))

    # Match the original fitting run's Class4 validation indices.
    train = pd.read_csv(pooled.feature_path(args.feature_dir, 4, "Train"))
    _, val = train_test_split(train, test_size=0.20, stratify=train["label"], random_state=pooled.training.SEED)
    labels = val["label"].to_numpy()
    scores = predict(val)
    baseline = 0.50
    negatives = scores[labels == 0]
    baseline_fp = int(np.count_nonzero(negatives >= baseline))
    budget = baseline_fp // 2
    # Move just above the score that would exceed the budget, using the model score dtype.
    threshold = baseline
    if baseline_fp > budget:
        cutoff = np.sort(negatives)[-(budget + 1)]
        threshold = float(np.nextafter(cutoff, scores.dtype.type(np.inf)))

    thresholds = {"baseline": baseline, "tuned": threshold}
    selection = {
        "rule": "Smallest threshold at or above 0.50 that at least halves Class4 validation false positives",
        "validation_false_positive_budget": budget,
        "validation": {
            name: cross.score_predictions(labels, scores, checkpoint, value)
            for name, value in thresholds.items()
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "class4_threshold_selection.json").write_text(
        json.dumps(selection, indent=2, default=lambda value: value.item()) + "\n", encoding="utf-8"
    )

    # Threshold selection is complete before accessing any test rows.
    class1 = pd.read_csv(args.class1_features)
    test = [class1.loc[class1["split"].eq("test")]]
    test.extend(pd.read_csv(pooled.feature_path(args.feature_dir, n, "Test")) for n in range(2, 6))
    rows = []
    for number, frame in enumerate(test, start=1):
        labels = frame["label"].to_numpy()
        scores = predict(frame)
        for name, threshold in thresholds.items():
            rows.append({
                "dagm_class": f"Class{number}",
                "operating_point": name,
                **cross.score_predictions(labels, scores, checkpoint, threshold),
            })
    results = pd.DataFrame(rows)
    results.to_csv(args.output_dir / "class4_threshold_comparison.csv", index=False)
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
