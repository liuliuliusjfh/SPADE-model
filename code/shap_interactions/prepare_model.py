from pathlib import Path
import sys
import json
import joblib
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.model_selection import StratifiedShuffleSplit

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from complete_experiments import OUT, RUN, REPORT, SEED, load_data
from spade_model import probabilities

def main():
    here = OUT / "shap_interactions_final"
    here.mkdir(parents=True, exist_ok=True)
    train, test, *_, columns = load_data()
    fitted = joblib.load(RUN / "fitted_stack.joblib")
    saved = pd.read_csv(REPORT / "holdout_predictions.csv", index_col="id").reindex(test.index)
    p = probabilities(fitted, test[columns].to_numpy())
    np.testing.assert_allclose(p, saved["SPADE tuned"], atol=1e-12, rtol=0)
    odds = logit(np.clip(p, 1e-12, 1 - 1e-12))
    _, bg = next(StratifiedShuffleSplit(1, test_size=36, random_state=SEED).split(train[columns], train.label))
    fitted[0].sample = "ROS"
    joblib.dump(fitted, here / "verified_bestspade.joblib")
    np.savez_compressed(here / "explanation_data.npz", train=train[columns].to_numpy(),
        test=test[columns].to_numpy(), background=train[columns].to_numpy()[bg],
        ids=test.index.to_numpy(dtype=str), bg_ids=train.index.to_numpy(dtype=str)[bg],
        features=np.asarray(columns), probability=p, log_odds=odds)
    (here / "model_verification.json").write_text(json.dumps({"n_train": len(train), "n_test": len(test),
        "n_features": len(columns), "background": 36, "seed": SEED,
        "max_prediction_error": float(np.max(abs(p - saved["SPADE tuned"].to_numpy())))}, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
