import argparse

from imblearn.combine import SMOTEENN
from imblearn.under_sampling import EditedNearestNeighbours, TomekLinks
import numpy as np
import pandas as pd
from sklearn.feature_selection import RFE, mutual_info_classif

from complete_experiments import OUT, SAMPLERS as DEFAULT_SAMPLERS, SEED, folds, load_partition, model_builders
from sampling_evaluator import predict, scores, stack

COUNTS = range(20, 47)
METHODS = ("RFE", "MI", "VT")
N_JOBS = -1
SAMPLER_FACTORIES = {
    "ROS": DEFAULT_SAMPLERS["ROS"],
    "SMOTE": DEFAULT_SAMPLERS["SMOTE"],
    "Tomek": lambda: TomekLinks(n_jobs=N_JOBS),
    "ENN": lambda: EditedNearestNeighbours(n_jobs=N_JOBS),
    "SMOTE+ENN": lambda: SMOTEENN(
        random_state=SEED, n_jobs=N_JOBS,
        enn=EditedNearestNeighbours(sampling_strategy="all", n_jobs=N_JOBS),
    ),
}
SAMPLERS = tuple(SAMPLER_FACTORIES)
OUTPUT = OUT / "selection_sampling_k20_46_five_samplers"
METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc"]
KEY = ["fold", "method", "sampler", "k"]
TOTAL_EVALUATIONS = 5 * len(METHODS) * len(SAMPLERS) * len(COUNTS)

def rank(x, y):
    estimator = model_builders()[0].set_params(n_jobs=N_JOBS)
    rfe = RFE(estimator, n_features_to_select=1, step=.05).fit(x, y)
    return {
        "RFE": np.argsort(rfe.ranking_),
        "MI": np.argsort(mutual_info_classif(x, y, random_state=SEED, n_jobs=N_JOBS))[::-1],
        "VT": np.argsort(np.var(x, axis=0))[::-1],
    }

def evaluate(fold, method, sampler, k, indices, train, valid, x, y):
    columns = indices[:k]
    model = stack(x[train][:, columns], y[train], SAMPLER_FACTORIES[sampler], n_jobs=N_JOBS)
    return dict(fold=fold, method=method, sampler=sampler, k=k,
                **scores(y[valid], predict(model, x[valid][:, columns])))

def summarize(frame):
    groups = frame.groupby(["method", "sampler", "k"])
    assert groups.fold.nunique().eq(5).all()
    means = groups[METRICS].mean().reset_index()
    best = means.sort_values(["f1", "k"], ascending=[False, True]).drop_duplicates(["method", "sampler"])
    assert len(means) == len(METHODS) * len(SAMPLERS) * len(COUNTS)
    assert len(best) == len(METHODS) * len(SAMPLERS)
    return means, best

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    args = parser.parse_args()
    train, _ = load_partition()
    assert len(train) == 2384 and train.label.sum() == 296 and train.shape[1] == 419
    assert train.index.is_unique and np.isfinite(train.to_numpy()).all()
    splits = list(enumerate(folds().split(train, train.label), 1))
    methods = METHODS
    counts = COUNTS
    samplers = SAMPLERS
    total = len(splits) * len(methods) * len(samplers) * len(counts)
    x = train.drop(columns="label").to_numpy()
    y = train.label.to_numpy()
    OUTPUT.mkdir(exist_ok=True)
    checkpoint = OUTPUT / "fold_metrics.csv"
    previous = pd.read_csv(checkpoint) if checkpoint.is_file() else pd.DataFrame()
    done = set(previous[KEY].itertuples(index=False, name=None)) if len(previous) else set()

    print(f"Starting with {len(done)}/{total} saved evaluations; seed={SEED}, n_jobs={N_JOBS}", flush=True)
    completed = len(done)
    for i, (fit, val) in splits:
        jobs = [(method, sampler, k) for method in methods for sampler in samplers for k in counts
                if (i, method, sampler, k) not in done]
        if not jobs:
            continue
        ranks = rank(x[fit], y[fit])
        print(f"Fold {i} ranked", flush=True)
        for method, sampler, k in jobs:
            row = evaluate(i, method, sampler, k, ranks[method], fit, val, x, y)
            pd.DataFrame([row])[KEY + METRICS].to_csv(
                checkpoint, mode="a", header=not checkpoint.is_file(), index=False,
            )
            completed += 1
            if completed == 1 or completed % 15 == 0 or completed == total:
                print(f"{completed}/{total} evaluations saved", flush=True)

    frame = pd.read_csv(checkpoint)
    assert len(frame) == total and not frame.duplicated(KEY).any()
    assert frame[METRICS].apply(lambda s: s.between(0, 1)).all().all()

    means, best = summarize(frame)
    means.to_csv(OUTPUT / "grid_means.csv", index=False)
    best.to_csv(OUTPUT / "best_by_combination.csv", index=False)
    print(best.round(4).to_string(index=False), flush=True)

if __name__ == "__main__":
    main()
