from functools import lru_cache
import hashlib, json
import numpy as np
import optuna
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from model_constructors import DEFAULT_BASES, base_models, scores
from complete_experiments import OUT, SEED, N_JOBS, ScaledModels, folds, load_data, RUN, REPORT
from selection_sampling_grid import rank
SEARCH = {'XGBoost': {'n_estimators': [100, 150, 250, 350], 'learning_rate': [0.02, 0.05, 0.1, 0.2], 'max_depth': [3, 5, 6, 8], 'subsample': [0.7, 0.85, 1.0], 'colsample_bytree': [0.7, 0.85, 1.0], 'min_child_weight': [1, 3, 5]}, 'Random Forest': {'n_estimators': [100, 150, 200, 250], 'max_depth': [None, 8, 12, 16, 22], 'max_features': ['sqrt', 'log2', 0.3, 0.5], 'min_samples_leaf': [1, 2, 3, 4]}, 'Extra Trees': {'n_estimators': [100, 150, 200, 250], 'max_depth': [None, 8, 12, 16, 22], 'max_features': ['sqrt', 'log2', 0.3, 0.5], 'min_samples_leaf': [1, 2, 3, 4]}}
ORIGINAL_DEFAULTS = {'XGBoost': {'n_estimators': 100, 'learning_rate': 0.3, 'max_depth': 6, 'subsample': 1.0, 'colsample_bytree': 1.0, 'min_child_weight': 1}, 'Random Forest': {'n_estimators': 100, 'max_depth': None, 'max_features': 'sqrt', 'min_samples_leaf': 1}, 'Extra Trees': {'n_estimators': 100, 'max_depth': None, 'max_features': 'sqrt', 'min_samples_leaf': 1}}
META_DEFAULT = {"LDA": {"solver": "svd"}}
META_SEARCH = {"LDA": {"solver": ["svd", "lsqr"]}}
TRIALS = 300

def make_base(name, settings=None):
    model = base_models()[DEFAULT_BASES.index(name)]
    if settings:
        model.set_params(**settings)
    return model

def make_meta(name="LDA", settings=None):
    if name != "LDA":
        raise ValueError("The manuscript fixes LDA as its meta-learner")
    return LinearDiscriminantAnalysis(**(META_DEFAULT[name] if settings is None else settings))
def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

def base_entry(x, y, z, sampler, name, settings=None):
    
    oof = np.full(len(y), np.nan)
    for fit, valid in folds().split(x, y):
        base = ScaledModels(sampler, [make_base(name, settings)]).fit(x[fit], y[fit])
        oof[valid] = base.predict(x[valid])[:, 0]
    full = ScaledModels(sampler, [make_base(name, settings)]).fit(x, y)
    predictions = full.predict(z)[:, 0]
    assert np.isfinite(oof).all() and np.isfinite(predictions).all()
    return oof, predictions

def fit_stack(x, y, sampler, bases, meta, base_settings, meta_settings):
    oof = np.full((len(y), len(bases)), np.nan)
    for fit, valid in folds().split(x, y):
        model = ScaledModels(sampler, [make_base(n, base_settings.get(n)) for n in bases])
        oof[valid] = model.fit(x[fit], y[fit]).predict(x[valid])
    assert np.isfinite(oof).all()
    fitted = ScaledModels(sampler, [make_base(n, base_settings.get(n)) for n in bases]).fit(x, y)
    return fitted, make_meta(meta, meta_settings).fit(oof, y)

def probabilities(model, x):
    base, meta = model
    return meta.predict_proba(base.predict(x))[:, 1]

def validation_sets(frame, method, k):
    x, y = frame.drop(columns="label").to_numpy(), frame.label.to_numpy()
    splits = []
    for i, (fit, val) in enumerate(folds().split(x, y), 1):
        columns = rank(x[fit], y[fit])[method][:k]
        splits.append((i, x[fit][:, columns], y[fit], x[val][:, columns], y[val], val))
    return splits

def tune(splits, sampler, bases, meta, directory, trial_count, *, default_directory=None,
         distinct=False, reuse_base_cache=None):
    path = directory / "base_cache"
    path.mkdir(exist_ok=True)
    default_directory = directory if default_directory is None else default_directory
    completed_settings = set()
    search_space = {
        name: {key: list(dict.fromkeys([*opts, ORIGINAL_DEFAULTS[name][key]]))
               for key, opts in SEARCH[name].items()}
        for name in bases
    } if distinct else {}

    @lru_cache(maxsize=256)
    def cached(name, serialized):
        if serialized == "{}":
            j = DEFAULT_BASES.index(name)
            results = []
            for fold_id, *_ in splits:
                with np.load(default_directory / "default_predictions" / f"fold_{fold_id}.npz", allow_pickle=False) as saved:
                    results.append((saved["oof"][:, j], saved["pred"][:, j]))
            return results
        key = hashlib.sha256((name + serialized).encode()).hexdigest()
        bank = path / f"{key}.npz"
        sources = reuse_base_cache if isinstance(reuse_base_cache, tuple) else (reuse_base_cache,)
        if not bank.is_file():
            for directory_path in sources:
                if directory_path is not None and (directory_path / bank.name).is_file():
                    bank = directory_path / bank.name
                    break
        if not bank.exists():
            settings = json.loads(serialized)
            result = [base_entry(x, y, z, sampler, name, settings) for _, x, y, z, _, _ in splits]
            temporary = bank.with_suffix(".tmp.npz")
            np.savez_compressed(temporary, **{f"{axis}_{i}": row[axis]
                                              for i, row in enumerate(result) for axis in (0, 1)})
            temporary.replace(bank)
        with np.load(bank, allow_pickle=False) as entries:
            return [(entries[f"0_{i}"], entries[f"1_{i}"]) for i in range(len(splits))]

    def objective(trial):
        parameters = {}
        for name in bases:
            if distinct:
                chosen = {key: trial.suggest_categorical(f"{name}::{key}", options)
                          for key, options in search_space[name].items()}
                parameters[name] = {key: value for key, value in chosen.items()
                                    if value != ORIGINAL_DEFAULTS[name][key]}
            else:
                use_default = trial.suggest_categorical(f"{name}::default", [True, False])
                parameters[name] = {} if use_default else {
                    key: trial.suggest_categorical(f"{name}::{key}", options) for key, options in SEARCH[name].items()
                }
        meta_parameters = {key: trial.suggest_categorical(f"meta::{key}", options)
                           for key, options in META_SEARCH[meta].items()}
        signature = json.dumps(trial.params, sort_keys=True)
        if distinct and signature in completed_settings:
            raise optuna.TrialPruned("Repeated configuration")
        bank = [cached(name, json.dumps(parameters[name], sort_keys=True)) for name in bases]
        fold_scores = []
        for i, (_, _, yt, _, yv, _) in enumerate(splits):
            pred = make_meta(meta, meta_parameters).fit(
                np.column_stack([entry[i][0] for entry in bank]), yt,
            ).predict_proba(np.column_stack([entry[i][1] for entry in bank]))[:, 1]
            fold_scores.append(scores(yv, pred)["f1"])
        trial.set_user_attr("base_params", parameters)
        trial.set_user_attr("meta_params", meta_parameters)
        trial.set_user_attr("fold_f1", fold_scores)
        completed_settings.add(signature)
        return float(np.mean(fold_scores))

    url = f"sqlite:///{(directory / 'structure_tuning.sqlite3').as_posix()}"
    storage = optuna.storages.RDBStorage(url=url)
    try:
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED),
                                    storage=storage, study_name="fixed_spade_structure", load_if_exists=True)
        if not study.trials:
            defaults = ({f"{name}::{key}": value for name in bases
                         for key, value in ORIGINAL_DEFAULTS[name].items()} if distinct else
                        {f"{name}::default": True for name in bases})
            defaults.update({f"meta::{key}": value for key, value in META_DEFAULT[meta].items()})
            study.enqueue_trial(defaults)
        complete = study.get_trials(states=[optuna.trial.TrialState.COMPLETE])
        if distinct:
            completed_settings.update(json.dumps(trial.params, sort_keys=True) for trial in complete)
            print(f"Loaded {len(completed_settings)}/{trial_count} completed configurations", flush=True)
            rng = np.random.default_rng(SEED + len(complete))
            repeated = 0
            while len(completed_settings) < trial_count:
                if repeated >= 12:
                    choice = {f"{name}::{key}": options[int(rng.integers(len(options)))]
                              for name in bases for key, options in search_space[name].items()}
                    choice.update({f"meta::{key}": options[int(rng.integers(len(options)))]
                                   for key, options in META_SEARCH[meta].items()})
                    if json.dumps(choice, sort_keys=True) in completed_settings:
                        continue
                    study.enqueue_trial(choice)
                before = len(completed_settings)
                study.optimize(objective, n_trials=1)
                repeated = repeated + 1 if len(completed_settings) == before else 0
                if not repeated and (len(completed_settings) == 1 or len(completed_settings) % 5 == 0
                                     or len(completed_settings) == trial_count):
                    print(f"Completed {len(completed_settings)}/{trial_count} unique configurations, "
                          f"best CV F1={study.best_value:.4f}", flush=True)
                    study.trials_dataframe().to_csv(directory / "tuning_trials.csv", index=False)
        else:
            study.optimize(objective, n_trials=trial_count - len(complete))
        assert len(study.get_trials(states=[optuna.trial.TrialState.COMPLETE])) == trial_count
        study.trials_dataframe().to_csv(directory / "tuning_trials.csv", index=False)
        return study.best_trial, study.trials[0].value
    finally:
        storage.remove_session()
        storage.engine.dispose()
