import argparse, hashlib, json
import numpy as np
import pandas as pd
import optuna
from complete_experiments import OUT, SEED, ScaledModels, load_data, RUN
from selection_sampling_grid import SAMPLER_FACTORIES
from spade_model import ORIGINAL_DEFAULTS, SEARCH, make_base, scores, validation_sets, write_json
ROS = SAMPLER_FACTORIES["ROS"]
STUDY = RUN
def merged_space(name):
    return {key: list(dict.fromkeys([*values, ORIGINAL_DEFAULTS[name][key]]))
            for key, values in SEARCH[name].items()}

def validation_f1(name, params, splits, *, shared_cache=True):
    key = hashlib.sha256((name + json.dumps(params, sort_keys=True)).encode()).hexdigest()
    cache = STUDY / "base_cache" / f"{key}.npz"
    if shared_cache and cache.is_file():
        with np.load(cache, allow_pickle=False) as rows:
            return [scores(yv, rows[f"1_{j}"])["f1"] for j, (_, _, _, _, yv, _) in enumerate(splits)]
    result = []
    for _, x, y, z, labels, _ in splits:
        model = ScaledModels(ROS, [make_base(name, params)]).fit(x, y)
        result.append(scores(labels, model.predict(z)[:, 0])["f1"])
    return result

def tune_baseline(name, splits, directory, budget, *, shared_cache=True):
    directory.mkdir(exist_ok=True, parents=True)
    space = merged_space(name)
    database = f"sqlite:///{(directory / 'baseline_tuning.sqlite3').as_posix()}"
    storage = optuna.storages.RDBStorage(url=database)
    try:
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED),
                                    storage=storage, study_name=name, load_if_exists=True)
        if not study.trials:
            study.enqueue_trial(ORIGINAL_DEFAULTS[name])
        done = {tuple(t.params.get(key) for key in space) for t in study.get_trials(states=[optuna.trial.TrialState.COMPLETE])}
        rng = np.random.default_rng(SEED + len(done))

        def objective(trial):
            params = {key: trial.suggest_categorical(key, values) for key, values in space.items()}
            sig = tuple(params.values())
            if sig in done:
                raise optuna.TrialPruned("Repeated configuration")
            overrides = {key: val for key, val in params.items() if val != ORIGINAL_DEFAULTS[name][key]}
            values = validation_f1(name, overrides, splits, shared_cache=shared_cache)
            trial.set_user_attr("fold_f1", values)
            trial.set_user_attr("overrides", overrides)
            done.add(sig)
            return float(np.mean(values))

        print(f"{name}: {len(done)}/{budget} loaded", flush=True)
        repeats = 0
        while len(done) < budget:
            if repeats >= 12:
                choice = {key: vals[int(rng.integers(len(vals)))] for key, vals in space.items()}
                if tuple(choice.values()) in done:
                    continue
                study.enqueue_trial(choice)
            before = len(done)
            study.optimize(objective, n_trials=1)
            repeats = repeats + 1 if len(done) == before else 0
            if not repeats and (len(done) == 1 or len(done) % 10 == 0 or len(done) == budget):
                print(f"{name}: {len(done)}/{budget}; best CV F1={study.best_value:.4f}", flush=True)
                study.trials_dataframe().to_csv(directory / f"{name}_trials.csv", index=False)
        assert len(study.get_trials(states=[optuna.trial.TrialState.COMPLETE])) == budget
        return dict(params=study.best_trial.user_attrs["overrides"], cv_f1=study.best_value,
                    default_cv_f1=study.trials[0].value, trial_count=budget)
    finally:
        storage.remove_session()
        storage.engine.dispose()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trials", type=int, default=300)
    a = p.parse_args()
    train, *_ = load_data()
    splits = validation_sets(train, "RFE", 44)
    settings = {name: tune_baseline(name, splits, RUN, a.trials, shared_cache=False)
                for name in ("XGBoost", "Random Forest", "Extra Trees")}
    write_json(RUN / "baseline_settings.json", settings)

if __name__ == "__main__":
    main()
