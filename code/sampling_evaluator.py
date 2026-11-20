import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.svm import SVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from complete_experiments import SEED, ScaledModels, folds
from model_constructors import scores

def raw_bases(parameters=None, *, n_jobs=-1):
    if parameters is not None:
        raise ValueError("The selection/sampling comparison uses its fixed evaluator")
    return [HistGradientBoostingClassifier(random_state=SEED),
            RandomForestClassifier(n_jobs=n_jobs, random_state=SEED),
            SVC(probability=True, random_state=SEED)]
def stack(x, y, sampler, parameters=None, *, n_jobs=1):
    oof = np.full((len(y), 3), np.nan)
    for train, val in folds().split(x, y):
        fit = ScaledModels(sampler, raw_bases(parameters, n_jobs=n_jobs)).fit(x[train], y[train])
        oof[val] = fit.predict(x[val])
    assert np.isfinite(oof).all()
    solver = "svd" if parameters is None else parameters["selected_lda_solver"]
    meta = LinearDiscriminantAnalysis(solver=solver).fit(oof, y)
    base = ScaledModels(sampler, raw_bases(parameters, n_jobs=n_jobs)).fit(x, y)
    return base, meta

def predict(model, x):
    base, meta = model
    return meta.predict_proba(base.predict(x))[:, 1]
