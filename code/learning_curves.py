import argparse
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from complete_experiments import CONFIG, REPORT, SEED, ScaledModels, load_data
from selection_sampling_grid import SAMPLER_FACTORIES
from spade_model import fit_stack, make_base, probabilities, validation_sets
from run_spade import read_config, read_baseline_settings
import combined_figures as charts

NAMES = ("SPADE", "XGBoost", "Random Forest", "AdaBoost", "RBF-SVM", "Decision Tree")
FRACTIONS = (.10, .28, .46, .64, .82, 1.)

def compute():
    cfg = read_config()
    baseline = read_baseline_settings()
    params = [baseline[n]["params"] if n in baseline else {} for n in NAMES[1:]]
    train, *_ = load_data()
    sampler = SAMPLER_FACTORIES["ROS"]
    rows = []
    for fold, x, y, valid, labels, _ in validation_sets(train, "RFE", 44):
        for fraction in FRACTIONS:
            subset = np.arange(len(y))
            if fraction < 1:
                subset, _ = next(StratifiedShuffleSplit(1, train_size=fraction, random_state=SEED).split(x, y))
            xt, yt = x[subset], y[subset]
            stack = fit_stack(xt, yt, sampler, cfg["base_learners"], "LDA", cfg["base_params"], cfg["meta_params"])
            peers = ScaledModels(sampler, [make_base(n, p) for n, p in zip(NAMES[1:], params)]).fit(xt, yt)
            fit_prob = (probabilities(stack, xt), *peers.predict(xt).T)
            val_prob = (probabilities(stack, valid), *peers.predict(valid).T)
            rows.extend(dict(model=n, fold=fold, fraction=fraction, n=len(yt),
                train_auc=roc_auc_score(yt, p), validation_auc=roc_auc_score(labels, q))
                for n, p, q in zip(NAMES, fit_prob, val_prob))
        print(f"Learning curves: {fold}/5 folds", flush=True)
    data = pd.DataFrame(rows)
    REPORT.mkdir(parents=True, exist_ok=True)
    data.to_csv(REPORT / "figure_5_learning_curve_candidates.csv", index=False)
    return data

def draw(data):
    
    plt.rcParams.update({"text.color": "black", "axes.labelcolor": "black",
        "axes.edgecolor": "black", "xtick.color": "black", "ytick.color": "black"})
    fig, panels = plt.subplots(2, 3, figsize=(13.7142857143, 7.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=.078, right=.982, bottom=.105, top=.885, hspace=.29, wspace=.24)
    axes = panels.ravel()
    minimum = 1.
    for ax, letter, name in zip(axes, "abcdef", NAMES):
        groups = data.loc[data.model.eq(name)].groupby("fraction")[["n", "train_auc", "validation_auc"]]
        avg, spread = groups.mean(), groups.std()
        if avg.empty:
            raise ValueError(f"Missing learning-curve observations for {name}")
        x = avg.n.round().astype(int)
        for column, label, color, marker in (("train_auc", "Training", "#d62e36", "o"),
                                              ("validation_auc", "Cross-validation", "#25843f", "s")):
            lower = avg[column] - spread[column]
            minimum = min(minimum, lower.min())
            ax.plot(x, avg[column], color=color, marker=marker, ms=4, label=label)
            ax.fill_between(x, lower.clip(0, 1), (avg[column] + spread[column]).clip(0, 1), color=color, alpha=.16)
        ax.grid(True, color="#eeeeee", linewidth=.6)
        ax.set_title(letter, loc="left", fontsize=20, fontweight="bold", pad=11)
    axes[0].set_ylim(max(0., np.floor(minimum * 20) / 20), 1.012)
    axes[0].set_xticks([200, 600, 1000, 1400, 1800])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.53, .985),
               ncol=2, fontsize=13, frameon=False)
    for i, ax in enumerate(axes):
        ax.tick_params(labelbottom=i >= 3, labelleft=True)
    fig.supxlabel("Training set size", y=.012, fontsize=14)
    fig.supylabel("ROC-AUC", x=.014, fontsize=14)
    charts.FIG = REPORT / "figures"
    charts.FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(charts.FIG / "Figure_05_Learning_Curves.png", dpi=350)
    plt.close(fig)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compute", action="store_true")
    a = p.parse_args()
    draw(compute() if a.compute else pd.read_csv(REPORT / "figure_5_learning_curve_candidates.csv"))
