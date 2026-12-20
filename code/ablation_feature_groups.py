import argparse
from io import StringIO
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_selection import RFE
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from complete_experiments import CONFIG, DATA, REPORT, SEED, model_builders
from model_constructors import scores
from spade_model import fit_stack, probabilities


INPUT_GROUPS = (
    ("Source code and ABI", ("源码", "ABI"), 104),
    ("+ Creation transaction features", ("源码", "ABI", "创建交易"), 287),
    ("+ Runtime bytecode features", ("源码", "ABI", "创建交易", "运行时字节码"), 457),
    ("+ Seven-day post-deployment on-chain features",
     ("源码", "ABI", "创建交易", "运行时字节码", "部署后行为"), 482),
)


def impute(train, test):
    missing_rates = train.isna().mean()
    retained = missing_rates.index[missing_rates <= 0.30]
    medians = train.loc[:, retained[missing_rates.loc[retained] < 0.05]].median()
    train = train.loc[:, retained].fillna(medians)
    test = test.loc[:, retained].fillna(medians)
    train_values = train.to_numpy(dtype=float)
    test_values = test.to_numpy(dtype=float)
    positions = {name: index for index, name in enumerate(retained)}
    ordered = sorted((name for name in retained if missing_rates[name] >= 0.05), key=missing_rates.__getitem__)
    for name in ordered:
        column = positions[name]
        observed = np.isfinite(train_values[:, column])
        if observed.all():
            continue
        missing_test = ~np.isfinite(test_values[:, column])
        predictors = np.delete(train_values, column, axis=1)
        regressor = HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20,
            l2_regularization=1, early_stopping=True, validation_fraction=0.15,
            n_iter_no_change=15, random_state=SEED,
        )
        regressor.fit(predictors[observed], train_values[observed, column])
        train_values[~observed, column] = regressor.predict(predictors[~observed])
        if missing_test.any():
            test_predictors = np.delete(test_values, column, axis=1)
            test_values[missing_test, column] = regressor.predict(test_predictors[missing_test])
    if not np.isfinite(train_values).all() or not np.isfinite(test_values).all():
        raise ValueError("Imputation left non-finite feature values.")
    return pd.DataFrame(train_values, columns=retained), pd.DataFrame(test_values, columns=retained)


def remove_redundancy(train, labels):
    columns = [
        name for name in train
        if train[name].nunique() > 1 and train[name].value_counts().iloc[0] / len(train) <= 0.95
    ]
    values = train[columns].to_numpy()
    label_correlation = np.array([abs(np.corrcoef(column, labels)[0, 1]) for column in values.T])
    distinct_counts = [train[name].nunique() for name in columns]
    correlation = np.abs(np.corrcoef(values, rowvar=False))
    left, right = np.triu_indices(len(columns), k=1)
    pairs = sorted(
        ((a, b) for a, b in zip(left, right) if correlation[a, b] > 0.95),
        key=lambda pair: -correlation[pair],
    )
    retained = set(range(len(columns)))
    for a, b in pairs:
        if a not in retained or b not in retained:
            continue
        if abs(label_correlation[a] - label_correlation[b]) > 1e-9:
            loser = a if label_correlation[a] < label_correlation[b] else b
        else:
            loser = a if (distinct_counts[a], columns[a]) < (distinct_counts[b], columns[b]) else b
        retained.remove(loser)
    return [name for index, name in enumerate(columns) if index in retained]


def use_csv_precision(frame):
    return pd.read_csv(StringIO(frame.to_csv(index=False)))


def evaluate_group(train, test, candidates, config, imputation_threads):
    with threadpool_limits(limits=imputation_threads, user_api="openmp"):
        train_features, test_features = impute(train[candidates], test[candidates])
    train_features = use_csv_precision(train_features)
    test_features = use_csv_precision(test_features)
    labels = train["label"].to_numpy()
    retained = remove_redundancy(train_features, labels)
    train_values = use_csv_precision(train_features[retained]).to_numpy()
    test_values = use_csv_precision(test_features[retained]).to_numpy()
    selector = RFE(model_builders()[0], n_features_to_select=1, step=0.05).fit(train_values, labels)
    selected_indices = np.argsort(selector.ranking_)[:len(config["features"])]
    model = fit_stack(
        train_values[:, selected_indices], labels, config["sampler"], config["base_learners"],
        config["meta_learner"], config["base_params"], config["meta_params"],
    )
    prediction = probabilities(model, test_values[:, selected_indices])
    selected_features = [retained[index] for index in selected_indices]
    return selected_features, scores(test["label"], prediction)


def main():
    parser = argparse.ArgumentParser(description="Reproduce the four input configurations in Table 8.")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--imputation-threads", type=int, default=4)
    parser.add_argument("--output", default=REPORT / "table8.csv", type=Path)
    args = parser.parse_args()
    if min(args.threads, args.imputation_threads) < 1:
        parser.error("Thread counts must be positive")

    raw = pd.read_csv(DATA / "dataset_features.csv", index_col="id")
    dictionary = pd.read_csv(DATA / "feature_dictionary.csv", index_col="特征名")
    config = json.loads((CONFIG / "bestspade.json").read_text(encoding="utf-8"))
    if config["seed"] != SEED or len(config["features"]) != 44 or config["sampler"] != "ROS":
        raise ValueError("The experiment requires the released BestSPADE configuration.")
    raw_columns = raw.columns.drop("label")
    if not raw.index.is_unique or set(dictionary.index) != set(raw_columns):
        raise ValueError("The input data and feature dictionary do not match.")
    train_ids, test_ids = train_test_split(
        raw.index.to_numpy(), test_size=0.2, random_state=SEED, stratify=raw["label"],
    )
    train, test = raw.loc[np.sort(train_ids)], raw.loc[np.sort(test_ids)]
    feature_groups = dictionary.loc[raw_columns, "特征类别"]
    rows = []
    with threadpool_limits(limits=args.threads):
        for name, prefixes, expected_count in INPUT_GROUPS:
            candidates = feature_groups.index[feature_groups.str.startswith(prefixes)].tolist()
            if len(candidates) != expected_count:
                raise ValueError(f"{name} requires {expected_count} candidate features.")
            print(f"Evaluating {name}", flush=True)
            selected, metrics = evaluate_group(train, test, candidates, config, args.imputation_threads)
            if len(selected) != 44 or (expected_count == 482 and selected != config["features"]):
                raise ValueError(f"{name} does not match the released feature selection.")
            rows.append({"input_group": name, "candidate_features": len(candidates),
                         "selected_features": len(selected), **metrics})
    result = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(result.to_string(index=False, float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    main()

