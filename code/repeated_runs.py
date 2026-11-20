from pathlib import Path
import argparse
import hashlib
import json
import time
import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import RobustScaler
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier
from complete_experiments import REPORT, load_data
from run_spade import read_config, read_baseline_settings
from export_table_e3 import ALL_MODELS, E3_MODELS, export_table_e3

MODELS = ALL_MODELS
BASES = MODELS[1:]
SEEDS = tuple(range(42, 52))

def make_model(name, overrides, seed, jobs):
    shared = dict(random_state=seed, n_jobs=jobs)
    if name == "XGBoost":
        return XGBClassifier(eval_metric="logloss", verbosity=0, tree_method="hist", **shared, **overrides)
    if name == "Random Forest":
        return RandomForestClassifier(**shared, **overrides)
    if name == "Extra Trees":
        return ExtraTreesClassifier(**shared, **overrides)
    raise ValueError(name)

def fit_base_group(x, y, z, names, parameters, seed, jobs):
    
    continuous = np.array([len(np.unique(column)) > 30 for column in x.T])
    a, b = x.copy(), z.copy()
    if continuous.any():
        scaler = RobustScaler().fit(a[:, continuous])
        a[:, continuous] = scaler.transform(a[:, continuous])
        b[:, continuous] = scaler.transform(b[:, continuous])
    a, labels = RandomOverSampler(random_state=seed).fit_resample(a, y)
    predictions = []
    for name in names:
        model = make_model(name, parameters.get(name, {}), seed, jobs)
        model.fit(a, labels)
        predictions.append(model.predict_proba(b)[:, 1])
    return np.column_stack(predictions)

def stack_probability(x, y, z, configuration, seed, jobs):
    oof = np.full((len(y), 3), np.nan)
    for fit, valid in StratifiedKFold(5, shuffle=True, random_state=seed).split(x, y):
        oof[valid] = fit_base_group(x[fit], y[fit], x[valid], BASES,
                                   configuration["base_params"], seed, jobs)
    assert np.isfinite(oof).all()
    meta = LinearDiscriminantAnalysis(**configuration["meta_params"]).fit(oof, y)
    bases = fit_base_group(x, y, z, BASES, configuration["base_params"], seed, jobs)
    return meta.predict_proba(bases)[:, 1]

def metric_row(actual, probability):
    predicted = probability >= .5
    return dict(accuracy=float(accuracy_score(actual, predicted)),
                precision=float(precision_score(actual, predicted, zero_division=0)),
                recall=float(recall_score(actual, predicted, zero_division=0)),
                f1=float(f1_score(actual, predicted, zero_division=0)),
                roc_auc=float(roc_auc_score(actual, probability)))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=-1)
    parser.add_argument("--threads", type=int, default=16)
    args = parser.parse_args()
    cfg, baselines = read_config(), read_baseline_settings()
    train, _, *_, selected = load_data()
    features = cfg["features"]
    if features != selected:
        raise ValueError("Repeated evaluation must use the exact final-model feature order")
    x, y = train[features].to_numpy(dtype=float), train.label.to_numpy(dtype=int)
    baseline_params = {name: baselines[name]["params"] for name in BASES}
    output = REPORT / "repeated_cv_current44"
    output.mkdir(parents=True, exist_ok=True)
    manifest = dict(protocol="final44_RobustScaler_RandomOverSampler_nested5_v1",
        features=features, base_params=cfg["base_params"], meta_params=cfg["meta_params"],
        baseline_params=baseline_params, seeds=list(SEEDS), outer_folds=5, inner_folds=5,
        n_train=len(y), train_ids=train.index.tolist(),
        input_sha256=hashlib.sha256(x.tobytes() + y.tobytes()).hexdigest(),
        jobs=args.jobs, threads=args.threads)
    checkpoint = output / "fold_metrics.csv"
    manifest_path = output / "configuration.json"
    if checkpoint.exists() and not manifest_path.exists():
        raise ValueError("Existing checkpoint has no matching input/configuration manifest; choose a fresh results directory")
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if old != manifest:
            raise ValueError("Existing repeated-CV results use different data or settings; choose a fresh results directory")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    stored = pd.read_csv(checkpoint) if checkpoint.exists() else pd.DataFrame()
    if len(stored):
        counts = stored.groupby(["seed", "fold"]).model.agg(["nunique", "size"])
        if not (counts["nunique"].eq(4).all() and counts["size"].eq(4).all()):
            raise ValueError("Incomplete model records in the existing checkpoint")
    done = set(stored[["seed", "fold"]].itertuples(index=False, name=None)) if len(stored) else set()
    with threadpool_limits(limits=args.threads):
        for seed in SEEDS:
            for fold, (fit, valid) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(x, y), 1):
                if (seed, fold) in done:
                    continue
                start = time.perf_counter()
                stack = stack_probability(x[fit], y[fit], x[valid], cfg, seed, args.jobs)
                peers = fit_base_group(x[fit], y[fit], x[valid], BASES, baseline_params, seed, args.jobs)
                predictions = {"BestSPADE": stack, **dict(zip(BASES, peers.T))}
                rows = [dict(seed=seed, fold=fold, model=name, **metric_row(y[valid], probability))
                        for name, probability in predictions.items()]
                stored = pd.concat([stored, pd.DataFrame(rows)], ignore_index=True)
                temp = checkpoint.with_suffix(".tmp.csv")
                stored.to_csv(temp, index=False)
                temp.replace(checkpoint)
                pd.DataFrame(predictions, index=train.index[valid]).assign(label=y[valid]).to_csv(
                    output / f"predictions_seed_{seed}_fold_{fold}.csv")
                done.add((seed, fold))
                print(f"{len(done)}/50 outer folds; seed {seed}, fold {fold}; {time.perf_counter()-start:.1f}s", flush=True)
    if len(stored) != 200:
        raise ValueError("Expected 200 model-fold results")
    counts = stored.groupby(["seed", "model"]).size()
    if not counts.eq(5).all():
        raise ValueError("Expected five folds per seed and model")
    means = stored.groupby(["seed", "model"]).f1.mean().unstack("model").loc[:, MODELS]
    means.to_csv(output / "repeated_f1_10seeds.csv", float_format="%.12f")
    _, all_display = export_table_e3(output / "repeated_f1_10seeds.csv", output,
                                   models=ALL_MODELS, prefix="repeated_models")
    export_table_e3(output / "repeated_f1_10seeds.csv", output, models=E3_MODELS)
    print(all_display.to_string(index=False), flush=True)

if __name__ == "__main__":
    main()
