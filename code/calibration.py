import json
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import brier_score_loss
from complete_experiments import REPORT

def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    predictions = pd.read_csv(REPORT / "holdout_predictions.csv", index_col="id")
    fig, ax = plt.subplots(figsize=(6, 4.8), layout="constrained")
    brier = {}
    for key, label in (("SPADE default", "SPADE"), ("SPADE tuned", "BestSPADE")):
        probability = predictions[key]
        bins = pd.qcut(probability, 10, duplicates="drop")
        reliability = predictions.assign(probability=probability).groupby(bins, observed=True)[["probability", "label"]].mean()
        brier[label] = float(brier_score_loss(predictions.label, probability))
        ax.plot(reliability.probability, reliability.label, marker="o", label=label)
    ax.plot([0, 1], [0, 1], linestyle="--", color=".6")
    ax.set(xlabel="Mean predicted probability", ylabel="Observed positive fraction", xlim=(0, 1), ylim=(0, 1))
    ax.legend()
    figures = REPORT / "figures"
    figures.mkdir(exist_ok=True)
    fig.savefig(figures / "Figure_F1_Calibration.png", dpi=350, bbox_inches="tight")
    plt.close(fig)
    (REPORT / "calibration.json").write_text(json.dumps(brier, indent=2), encoding="utf-8")
    print(brier)

if __name__ == "__main__":
    main()
