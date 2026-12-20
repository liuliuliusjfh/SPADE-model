import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from complete_experiments import CONFIG, DATA, OUT, REPORT
from spade_model import fit_stack, probabilities


PERMUTATIONS = 5000
SEED = 42


def load_partitions(raw, prepared):
    expected_train, expected_test = train_test_split(
        np.arange(len(raw)), test_size=0.2, random_state=SEED, stratify=raw.label,
    )
    partitions = [pd.read_csv(prepared / f"{part}.csv", index_col="id") for part in ("train", "test")]
    for frame, expected in zip(partitions, (expected_train, expected_test), strict=True):
        pd.testing.assert_index_equal(frame.index, raw.index[np.sort(expected)])
        pd.testing.assert_series_equal(frame.label, raw.loc[frame.index, "label"])
    return partitions


def assess_within_masks(labels, scores, missing):
    masks = missing.to_numpy(dtype=np.int64) @ (1 << np.arange(missing.shape[1], dtype=np.int64))
    assert missing.shape[1] == 44
    rng = np.random.default_rng(SEED)
    permuted_counts = np.zeros(PERMUTATIONS)
    correct = 0.0
    comparisons = 0
    groups = []

    for mask, positions in pd.Series(masks).groupby(masks).indices.items():
        group_labels = labels[positions]
        positives = int(group_labels.sum())
        negatives = len(positions) - positives
        pairs = positives * negatives
        groups.append({"missing_mask": int(mask), "positive": positives, "negative": negatives, "pairs": pairs})
        if pairs == 0:
            continue

        ranks = rankdata(scores[positions])
        baseline = positives * (positives + 1) / 2
        correct += roc_auc_score(group_labels, scores[positions]) * pairs
        shuffled = rng.permuted(np.broadcast_to(ranks, (PERMUTATIONS, len(positions))), axis=1)
        permuted_counts += shuffled[:, group_labels].sum(axis=1) - baseline
        comparisons += pairs

    observed = correct / comparisons
    return observed, permuted_counts / comparisons, pd.DataFrame(groups)


def availability_by_label(missing, labels, dictionary):
    source_columns = dictionary.index[dictionary["特征类别"].str.startswith("源码")]
    log_columns = dictionary.index[dictionary["特征类别"].str.startswith("部署后行为")]
    source_block = missing.columns.intersection(source_columns)
    log_block = missing.columns.intersection(log_columns)
    assert len(source_block) == 12 and len(log_block) == 2
    states = pd.DataFrame({
        "all_selected_source_fields_missing": missing[source_block].all(axis=1),
        "any_selected_log_field_missing": missing[log_block].any(axis=1),
        "any_selected_field_missing": missing.any(axis=1),
    })
    rows = []
    for label, group in states.groupby(labels):
        for condition in states:
            rows.append({
                "label": int(label), "field_availability": condition, "contracts": len(group),
                "missing_contracts": int(group[condition].sum()), "missing_rate": group[condition].mean(),
            })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Reproduce the data availability evaluation in Table G.2.",
        epilog="Create the prepared results with the released 01_preprocess.py and 02_feature_selection.py first.",
    )
    parser.add_argument("--prepared-results", type=Path, default=OUT)
    parser.add_argument("--output", type=Path, default=REPORT / "table_g2")
    parser.add_argument("--threads", type=int, default=16)
    args = parser.parse_args()

    raw = pd.read_csv(DATA / "dataset_features.csv", index_col="id")
    dictionary = pd.read_csv(DATA / "feature_dictionary.csv", index_col="特征名")
    config = json.loads((CONFIG / "bestspade.json").read_text(encoding="utf-8"))
    features = config["features"]
    assert raw.index.is_unique and (len(raw), raw.label.sum()) == (2980, 370)
    assert config["seed"] == SEED and len(features) == len(set(features)) == 44
    train, test = load_partitions(raw, args.prepared_results)
    raw_selected = raw[features]
    missing = raw_selected.isna()
    train_observed = raw_selected.loc[train.index[~missing.loc[train.index].any(axis=1)]]
    test_observed = raw_selected.loc[test.index[~missing.loc[test.index].any(axis=1)]]
    for observed, prepared in ((train_observed, train), (test_observed, test)):
        assert np.isfinite(observed.to_numpy()).all()
        np.testing.assert_allclose(observed, prepared.loc[observed.index, features], rtol=1e-12, atol=1e-10)
    print(
        f"Original split: {len(train)} training / {len(test)} test contracts. "
        f"All 44 values observed: {len(train_observed)} training / {len(test_observed)} test contracts.",
        flush=True,
    )

    def fit(values, outcome):
        return fit_stack(
            values.to_numpy(), outcome.to_numpy(), config["sampler"], config["base_learners"],
            config["meta_learner"], config["base_params"], config["meta_params"],
        )

    with threadpool_limits(limits=args.threads):
        print("Fitting BestSPADE with the released preprocessing and configuration.", flush=True)
        original = fit(train[features], train.label)
        p = probabilities(original, test[features].to_numpy())
        print("Refitting on contracts with complete inputs, using the same configuration.", flush=True)
        clean = fit(train_observed, train.loc[train_observed.index, "label"])
        p_clean = probabilities(clean, test_observed.to_numpy())

    clean_labels = test.loc[test_observed.index, "label"]
    complete_input_auc = roc_auc_score(clean_labels, p_clean)
    within_auc, permuted_auc, _ = assess_within_masks(
        test.label.to_numpy(dtype=bool), p, missing.loc[test.index],
    )
    record_availability = availability_by_label(missing, raw.label, dictionary)
    result = pd.DataFrame([
        {"setting": "Within-group evaluation using original predictions", "roc_auc": within_auc},
        {"setting": "Within-group evaluation after 5,000 score permutations",
         "roc_auc": permuted_auc.mean()},
        {"setting": "Refit and evaluation on samples with complete feature values",
         "roc_auc": complete_input_auc},
    ])
    args.output.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output / "table_G2.csv", index=False, encoding="utf-8-sig")
    record_availability.to_csv(args.output / "availability_by_label.csv", index=False, encoding="utf-8-sig")
    print(result.to_string(index=False, float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    main()
