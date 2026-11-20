import argparse
import json
import joblib
import numpy as np
import pandas as pd
from scipy.special import logit
from threadpoolctl import threadpool_limits
from complete_experiments import CONFIG, RUN, REPORT, SEED, ScaledModels, load_data
from model_constructors import DEFAULT_BASES
from selection_sampling_grid import SAMPLER_FACTORIES, rank
from spade_model import base_entry, fit_stack, make_base, probabilities, scores, tune, validation_sets, write_json

BASES = ("XGBoost", "Random Forest", "Extra Trees")
COMPARISON_MODELS = BASES + ("AdaBoost", "Decision Tree", "LightGBM", "RBF-SVM")

def read_config():
    candidate = RUN / "configuration.json"
    source = candidate if candidate.is_file() else CONFIG / "bestspade.json"
    cfg = json.loads(source.read_text(encoding="utf-8"))
    frozen = json.loads((CONFIG / "bestspade.json").read_text(encoding="utf-8"))
    selected = json.loads((CONFIG / "features.json").read_text(encoding="utf-8"))
    if cfg.get("features") != frozen["features"] or cfg["features"] != selected["features"]:
        raise ValueError("Active model configuration does not use the manuscript's final 44 ordered features")
    if cfg.get("base_learners") != list(BASES) or cfg.get("meta_learner") != "LDA" or cfg.get("sampler") != "ROS":
        raise ValueError("Active model configuration does not match the current SPADE structure")
    if cfg.get("seed") != SEED or len(cfg["features"]) != 44:
        raise ValueError("Active model seed or input dimension does not match the manuscript")
    return cfg

def read_baseline_settings():
    active = RUN / "baseline_settings.json"
    source = active if active.is_file() else CONFIG / "baselines.json"
    settings = json.loads(source.read_text(encoding="utf-8"))
    if set(settings) != set(BASES) or any("params" not in settings[n] for n in BASES):
        raise ValueError("Baseline configuration must contain exactly the three current component models")
    return settings

def fit_and_evaluate():
    RUN.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    cfg = read_config()
    train, test, *_ = load_data()
    columns = cfg["features"]
    x, z = train[columns].to_numpy(), test[columns].to_numpy()
    y, labels = train.label.to_numpy(), test.label.to_numpy()
    sampler = SAMPLER_FACTORIES["ROS"]
    fitted = fit_stack(x, y, sampler, BASES, "LDA", cfg["base_params"], cfg["meta_params"])
    default = fit_stack(x, y, sampler, BASES, "LDA", {}, None)
    predictions = {"SPADE tuned": probabilities(fitted, z),
                   "SPADE default": probabilities(default, z)}
    settings = read_baseline_settings()
    for name in BASES:
        learner = ScaledModels(sampler, [make_base(name, settings[name]["params"])]).fit(x, y)
        predictions[name] = learner.predict(z)[:, 0]
    table = pd.DataFrame([dict(model=n, **scores(labels, p)) for n, p in predictions.items()])
    frame = pd.DataFrame(predictions, index=test.index).assign(label=labels)
    frame["SPADE log-odds"] = logit(np.clip(frame["SPADE tuned"], 1e-12, 1 - 1e-12))
    for directory in (RUN, REPORT):
        frame.to_csv(directory / "holdout_predictions.csv")
        table.to_csv(directory / "comparison.csv", index=False)
    fitted[0].sample = "ROS"
    joblib.dump(fitted, RUN / "fitted_stack.joblib")
    write_json(RUN / "configuration.json", cfg)
    print(table.to_string(index=False), flush=True)

def default_comparison():
    REPORT.mkdir(parents=True, exist_ok=True)
    train, *_ = load_data()
    rows, prediction_rows = [], []
    sampler = SAMPLER_FACTORIES["ROS"]
    for fold, x, y, z, labels, val in validation_sets(train, "RFE", 44):
        p = probabilities(fit_stack(x, y, sampler, BASES, "LDA", {}, None), z)
        peers = ScaledModels(sampler, [make_base(n) for n in COMPARISON_MODELS]).fit(x, y)
        predictions = {"SPADE": p, **dict(zip(COMPARISON_MODELS, peers.predict(z).T))}
        rows.extend(dict(fold=fold, model=n, **scores(labels, v)) for n, v in predictions.items())
        prediction_rows.append(pd.DataFrame(predictions).assign(fold=fold, label=labels, index=val))
        print(f"Default comparison: {fold}/5 folds", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(REPORT / "comparison_cv_metrics.csv", index=False)
    frame.groupby("model").mean(numeric_only=True).to_csv(REPORT / "comparison_cv_means.csv")
    pd.concat(prediction_rows).to_csv(REPORT / "comparison_cv_predictions.csv", index=False)

def optimize(trials=300):
    
    RUN.mkdir(parents=True, exist_ok=True)
    train, *_ = load_data()
    sampler = SAMPLER_FACTORIES["ROS"]
    splits = validation_sets(train, "RFE", 44)
    bank_dir = RUN / "default_predictions"
    bank_dir.mkdir(exist_ok=True)
    for fold, x, y, z, *_ in splits:
        path = bank_dir / f"fold_{fold}.npz"
        if path.is_file():
            continue
        oof = np.full((len(y), len(DEFAULT_BASES)), np.nan)
        pred = np.full((len(z), len(DEFAULT_BASES)), np.nan)
        for name in BASES:
            j = DEFAULT_BASES.index(name)
            oof[:, j], pred[:, j] = base_entry(x, y, z, sampler, name)
        np.savez_compressed(path, oof=oof, pred=pred)
    best, _ = tune(splits, sampler, BASES, "LDA", RUN, trials,
                   default_directory=RUN, distinct=True, reuse_base_cache=None)
    cfg = json.loads((CONFIG / "bestspade.json").read_text(encoding="utf-8"))
    cfg.update(base_params=best.user_attrs["base_params"], meta_params=best.user_attrs["meta_params"],
               trial_count=trials)
    write_json(RUN / "configuration.json", cfg)

def ablation():
    REPORT.mkdir(parents=True, exist_ok=True)
    cfg = read_config()
    train, test, _, _, dictionary, columns = load_data()
    groups = dictionary.loc[columns, "特征类别"]
    source = groups.str.startswith(("源码", "ABI"))
    behavior = groups.str.startswith("部署后行为")
    assert (len(columns), source.sum(), behavior.sum()) == (44, 13, 2)
    plan = {"Source + ABI": groups.index[source].tolist(),
            "Bytecode + on-chain": groups.index[~source].tolist(),
            "Without post-deployment activity": groups.index[~behavior].tolist(),
            "Final feature set": columns}
    results, predictions = [], pd.DataFrame(index=test.index).assign(label=test.label)
    for name, features in plan.items():
        fitted = fit_stack(train[features].to_numpy(), train.label.to_numpy(), SAMPLER_FACTORIES["ROS"],
                           BASES, "LDA", cfg["base_params"], cfg["meta_params"])
        probability = probabilities(fitted, test[features].to_numpy())
        predictions[name] = probability
        results.append(dict(view=name, selected=len(features), **scores(test.label.to_numpy(), probability)))
        print(results[-1], flush=True)
    pd.DataFrame(results).to_csv(REPORT / "fixed_feature_ablation.csv", index=False)
    predictions.to_csv(REPORT / "fixed_feature_ablation_predictions.csv")
    write_json(REPORT / "fixed_feature_ablation_columns.json", plan)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "default-cv", "tune", "ablation"))
    parser.add_argument("--trials", type=int, default=300)
    parser.add_argument("--threads", type=int, default=16,
                        help="Original model refit used 16 threads")
    args = parser.parse_args()
    with threadpool_limits(limits=args.threads):
        if args.stage == "fit":
            fit_and_evaluate()
        elif args.stage == "default-cv":
            default_comparison()
        elif args.stage == "tune":
            optimize(args.trials)
        else:
            ablation()

if __name__ == "__main__":
    main()
