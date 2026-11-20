import json
import joblib
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.model_selection import StratifiedShuffleSplit
from complete_experiments import SEED, load_data, RUN, REPORT
from spade_model import probabilities, write_json
class ExplainableModel:
    def __init__(self, fitted):
        self.fitted = fitted

    def log_odds(self, x):
        
        odds = np.empty(len(x))
        for i in range(0, len(x), 4096):
            p = probabilities(self.fitted, x[i:i + 4096])
            odds[i:i + len(p)] = logit(np.clip(p, 1e-12, 1 - 1e-12))
        return odds
def explanations(train, test, columns, *, report=None, fitted=None):
    import shap

    report = REPORT if report is None else report
    if fitted is None:
        fitted = joblib.load(RUN / "fitted_stack.joblib")
    model = ExplainableModel(fitted)
    x, z = train[columns].to_numpy(), test[columns].to_numpy()
    truth = test.label.to_numpy()
    predicted = pd.read_csv(report / "holdout_predictions.csv", index_col="id").loc[test.index]
    threshold = predicted["SPADE tuned"].to_numpy()
    np.testing.assert_allclose(probabilities(fitted, z), threshold, rtol=0, atol=1e-12)
    odds = model.log_odds(z)
    predicted["SPADE log-odds"] = odds
    predicted.to_csv(report / "holdout_predictions.csv")

    _, bg = next(StratifiedShuffleSplit(1, test_size=36, random_state=SEED).split(x, train.label))
    if (report / "shap_summary.json").is_file():
        saved = pd.read_csv(report / "shap_values.csv", index_col="id")
        summary = json.loads((report / "shap_summary.json").read_text(encoding="utf-8"))
        assert saved.index.equals(test.index) and list(saved.columns) == columns
        np.testing.assert_allclose(saved.sum(axis=1) + summary["cases"][0]["baseline"], odds, rtol=0, atol=1e-6)
    else:
        explainer = shap.PermutationExplainer(model.log_odds, x[bg], feature_names=columns, seed=SEED)
        results = []
        for start in range(0, len(z), 16):
            results.append(explainer(z[start:start + 16], max_evals=8 * (2 * len(columns) + 1),
                                     batch_size=256, silent=True))
            if len(results) % 4 == 0 or start + 16 >= len(z):
                print(f"SHAP: {min(start + 16, len(z))}/{len(z)} holdout samples", flush=True)
        values = np.concatenate([result.values for result in results])
        baseline = np.concatenate([result.base_values for result in results])
        np.testing.assert_allclose(baseline, baseline[0], atol=1e-8, rtol=0)
        np.testing.assert_allclose(values.sum(axis=1) + baseline, odds, atol=1e-6, rtol=0)
        pd.DataFrame(values, columns=columns, index=test.index).to_csv(report / "shap_values.csv")
        importance = pd.Series(abs(values).mean(axis=0), index=columns, name="mean_abs_shap")
        importance.sort_values(ascending=False).to_csv(report / "shap_importance.csv")
        cases = []
        for label in (1, 0):
            eligible = np.flatnonzero((truth == label) & ((threshold >= .5) == label))
            if not eligible.size:
                eligible = np.flatnonzero(truth == label)
            i = eligible[np.abs(threshold[eligible] - np.median(threshold[eligible])).argmin()]
            cases.append(dict(id=test.index[i], label=label, probability=float(threshold[i]),
                              log_odds=float(odds[i]), baseline=float(baseline[i]),
                              top=[dict(feature=columns[j], contribution=float(values[i, j]),
                                        value=float(z[i, j])) for j in np.argsort(-abs(values[i]))[:3]]))
        summary = dict(n=len(z), background=len(bg), cases=cases)
        write_json(report / "shap_summary.json", summary)

    return summary

def main():
    import combined_figures as charts
    train, test, _, _, _, columns = load_data()
    fitted = joblib.load(RUN / "fitted_stack.joblib")
    explanations(train, test, columns, report=REPORT, fitted=fitted)
    charts.OUT, charts.FIG = REPORT, REPORT / "figures"
    charts.FIG.mkdir(exist_ok=True, parents=True)
    charts.shap_waterfall_figure(*charts.load_shap_explanation(test))

if __name__ == "__main__":
    main()
