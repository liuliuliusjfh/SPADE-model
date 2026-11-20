import numpy as np
import lightgbm
import xgboost
from sklearn.ensemble import AdaBoostClassifier, ExtraTreesClassifier, RandomForestClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from complete_experiments import SEED, N_JOBS
DEFAULT_BASES = ("XGBoost", "Random Forest", "Extra Trees", "LightGBM", "AdaBoost", "Decision Tree", "RBF-SVM")

def base_models(parameters=None, *, three_only=True):
    if parameters is not None:
        raise ValueError("Use explicit per-model settings")
    return [
        xgboost.XGBClassifier(n_jobs=N_JOBS, random_state=SEED, eval_metric="logloss", verbosity=0, tree_method="hist"),
        RandomForestClassifier(n_jobs=N_JOBS, random_state=SEED),
        ExtraTreesClassifier(n_jobs=N_JOBS, random_state=SEED),
        lightgbm.LGBMClassifier(n_jobs=N_JOBS, random_state=SEED, verbosity=-1),
        AdaBoostClassifier(random_state=SEED), DecisionTreeClassifier(random_state=SEED),
        SVC(probability=True, random_state=SEED),
    ]
def scores(y, p):
    label = p >= 0.5
    return dict(accuracy=accuracy_score(y, label), precision=precision_score(y, label, zero_division=0),
                recall=recall_score(y, label, zero_division=0), f1=f1_score(y, label, zero_division=0),
                roc_auc=roc_auc_score(y, p))
