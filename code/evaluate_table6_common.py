import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from complete_experiments import DATA, REPORT, SEED
from model_constructors import scores
from sklearn.model_selection import train_test_split


MODELS = (
    "BiLSTM-Att", "MH-NEC", "Opcode MLP", "ByteEye (GAT)", "Bimodal HAN", "BestSPADE",
)


def evaluate_common_test(predictions, test_labels):
    if not predictions.index.is_unique or not predictions.index.isin(test_labels.index).all():
        raise ValueError("Prediction IDs must be unique and belong to the original test set.")
    if "label" in predictions:
        expected = test_labels.loc[predictions.index]
        if not predictions["label"].eq(expected).all():
            raise ValueError("Input labels disagree with the released test labels.")
    missing_models = set(MODELS) - set(predictions.columns)
    if missing_models:
        raise ValueError("Missing prediction columns: " + ", ".join(sorted(missing_models)))
    all_scores = predictions.loc[:, MODELS].apply(pd.to_numeric, errors="raise")
    available = all_scores.to_numpy().ravel()
    available = available[~np.isnan(available)]
    if not np.isfinite(available).all() or not ((available >= 0) & (available <= 1)).all():
        raise ValueError("Available predictions must be probabilities in [0, 1].")
    common = all_scores.dropna()
    labels = test_labels.loc[common.index]
    if len(common) != 483 or int(labels.sum()) != 51:
        raise ValueError("Table 6 requires the common subset of 483 contracts with 51 positives.")
    return pd.DataFrame([
        {"model": name, **scores(labels, common[name].to_numpy())} for name in MODELS
    ])


def main():
    parser = argparse.ArgumentParser(description="Evaluate the six models in Table 6 on their common test subset.")
    parser.add_argument(
        "--input", type=Path, required=True,
        help="CSV with id and one probability column per model. Leave unavailable predictions blank.",
    )
    parser.add_argument("--output", type=Path, default=REPORT / "table6.csv")
    args = parser.parse_args()
    labels = pd.read_csv(DATA / "dataset_features.csv", usecols=["id", "label"], index_col="id")["label"]
    _, test_ids = train_test_split(labels.index, test_size=0.2, random_state=SEED, stratify=labels)
    predictions = pd.read_csv(args.input, index_col="id")
    result = evaluate_common_test(predictions, labels.loc[test_ids])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(result.to_string(index=False, float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    main()

