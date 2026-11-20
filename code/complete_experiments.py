from pathlib import Path
import os, json, warnings
import numpy as np
import pandas as pd
import xgboost
from imblearn.combine import SMOTEENN
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.under_sampling import EditedNearestNeighbours, TomekLinks
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import RobustScaler
SEED = 42
K = 44
HERE = Path(__file__).resolve().parents[1]
SOURCE = HERE
DATA = Path(os.environ.get("SPADE_DATA_DIR", str(HERE / "data")))
OUT = Path(os.environ.get("SPADE_RESULTS_DIR", str(HERE / "results")))
CONFIG = HERE / "configs"
N_JOBS = int(os.environ.get("SPADE_N_JOBS", "-1"))
RUN = OUT / "final_spade"
REPORT = RUN / "manuscript_results"
SAMPLERS = {
    "ROS": lambda: RandomOverSampler(random_state=SEED),
    "SMOTE": lambda: SMOTE(random_state=SEED),
    "Tomek": lambda: TomekLinks(n_jobs=N_JOBS),
    "ENN": lambda: EditedNearestNeighbours(n_jobs=N_JOBS),
    "SMOTE+ENN": lambda: SMOTEENN(random_state=SEED, n_jobs=N_JOBS,
        enn=EditedNearestNeighbours(sampling_strategy="all", n_jobs=N_JOBS)),
}
warnings.filterwarnings("ignore", message="X does not have valid feature names")

def model_builders(parameters=None):
    if parameters is not None:
        raise ValueError("The ranking estimator uses the default XGBoost configuration")
    return [xgboost.XGBClassifier(n_jobs=N_JOBS, random_state=SEED,
        eval_metric="logloss", verbosity=0, tree_method="hist")]

class ScaledModels:
    def __init__(self, sample, models):
        self.sample = sample
        self.models = models

    def fit(self, x, y):
        self.cont = np.array([len(np.unique(c)) > 30 for c in x.T])
        self.scaler = RobustScaler().fit(x[:, self.cont]) if self.cont.any() else None
        x_fit = self.transform(x)
        sampler_factory = self.sample if callable(self.sample) else SAMPLERS[self.sample]
        sampler = sampler_factory()
        if sampler is not None:
            x_fit, y = sampler.fit_resample(x_fit, y)
        for model in self.models:
            model.fit(x_fit, y)
        return self

    def transform(self, x):
        result = x.copy()
        if self.scaler is not None:
            result[:, self.cont] = self.scaler.transform(x[:, self.cont])
        return result

    def predict(self, x):
        a = self.transform(x)
        return np.column_stack([model.predict_proba(a)[:, 1] for model in self.models])

def folds():
    return StratifiedKFold(5, shuffle=True, random_state=SEED)

def load_partition():
    generated = OUT
    if all((generated / f"{part}.csv").is_file() for part in ("train", "test")):
        return tuple(pd.read_csv(generated / f"{part}.csv", index_col="id") for part in ("train", "test"))
    data = pd.read_csv(DATA / "processed/main_split.csv", index_col="id")
    return tuple(data.loc[data.split.eq(part)].drop(columns="split") for part in ("train", "test"))

def load_data():
    train, test = load_partition()
    raw = pd.read_csv(DATA / "dataset_features.csv").set_index("id", verify_integrity=True)
    dictionary = pd.read_csv(DATA / "feature_dictionary.csv").set_index("特征名", verify_integrity=True)
    columns = json.loads((CONFIG / "features.json").read_text(encoding="utf-8"))["features"]
    model_columns = json.loads((CONFIG / "bestspade.json").read_text(encoding="utf-8"))["features"]
    if columns != model_columns:
        raise ValueError("Feature selection and final-model configurations disagree")
    assert len(raw) == 2980 and raw.label.sum() == 370
    assert len(train) == 2384 and len(test) == 596
    assert not train.index.intersection(test.index).size
    assert train.index.union(test.index).equals(raw.index.sort_values())
    assert train.label.equals(raw.label.reindex(train.index))
    assert test.label.equals(raw.label.reindex(test.index))
    assert train.columns.equals(test.columns)
    assert len(columns) == 44 and set(columns) <= set(train.columns) - {"label"}
    assert np.isfinite(train.to_numpy()).all() and np.isfinite(test.to_numpy()).all()
    return train, test, raw, None, dictionary, columns
