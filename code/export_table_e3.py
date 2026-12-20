from pathlib import Path
import argparse
import json

ALL_MODELS = ("BestSPADE", "XGBoost", "Random Forest", "Extra Trees")
E3_MODELS = ALL_MODELS

def export_table_e3(source, output_dir, *, models=E3_MODELS, prefix="table_E3"):
    import numpy as np
    import pandas as pd
    from scipy.stats import t, ttest_rel
    source, output_dir = Path(source), Path(output_dir)
    if source.suffix.lower() == ".json":
        frame = pd.DataFrame.from_dict(json.loads(source.read_text(encoding="utf-8-sig")), orient="index")
    else:
        frame = pd.read_csv(source)
    models = tuple(models)
    if len(models) != len(set(models)) or not models or models[0] != "BestSPADE":
        raise ValueError("Specify unique model names starting with BestSPADE")
    if Path(prefix).name != prefix:
        raise ValueError("Output prefix must be a filename component")
    missing = set(models) - set(frame.columns)
    if missing:
        raise ValueError("Missing Table E.3 models: " + ", ".join(sorted(missing)))
    selected = frame.loc[:, models].apply(pd.to_numeric, errors="raise")
    if len(selected) != 10 or selected.isna().any().any():
        raise ValueError("Table E.3 requires ten complete seed-level F1 values per displayed model.")
    best = selected["BestSPADE"].to_numpy()
    rows, formatted = [], []
    for name in models:
        values = selected[name].to_numpy()
        mean, std = float(values.mean()), float(values.std(ddof=1))
        lo, hi = t.interval(.95, len(values)-1, loc=mean, scale=std/np.sqrt(len(values)))
        difference = None if name == "BestSPADE" else float((best-values).mean())
        p = None if name == "BestSPADE" else float(ttest_rel(best, values).pvalue)
        rows.append(dict(model=name, mean=mean, std=std, ci_low=float(lo), ci_high=float(hi),
                         f1_difference=difference, p=p, n_seeds=len(values)))
        formatted.append(dict(Model=name, F1=f"{mean:.4f} ± {std:.4f}",
            CI=f"[{lo:.4f}, {hi:.4f}]",
            F1_difference="—" if difference is None else f"{difference:+.4f}",
            p="—"))

    tests = sorted(
        (index for index, row in enumerate(rows) if row["p"] is not None),
        key=lambda index: rows[index]["p"],
    )
    running = 0.0
    rows[0]["adjusted_p"] = None
    for rank, index in enumerate(tests):
        running = min(1.0, max(running, (len(tests) - rank) * rows[index]["p"]))
        rows[index]["adjusted_p"] = running
        formatted[index]["p"] = "<0.001" if running < 0.001 else f"{running:.4f}"

    output_dir.mkdir(parents=True, exist_ok=True)
    numeric = pd.DataFrame(rows)
    display = pd.DataFrame(formatted)
    numeric.to_csv(output_dir/f"{prefix}_summary.csv", index=False, encoding="utf-8-sig")
    display.to_csv(output_dir/f"{prefix}_display.csv", index=False, encoding="utf-8-sig")
    tex = [r"Model & F1 (mean $\pm$ standard deviation) & 95\% CI & F1 difference & Adjusted p \\"]
    for row in formatted:
        cells = [row["Model"], row["F1"].replace("±",r"$\pm$"), row["CI"], row["F1_difference"], row["p"]]
        tex.append(" & ".join(x.replace("—","---") for x in cells)+r" \\")
    (output_dir/f"{prefix}_rows.tex").write_text("\n".join(tex)+"\n", encoding="utf-8")
    (output_dir/f"{prefix}_models.json").write_text(json.dumps(dict(
        displayed_models=list(models), source=source.name, original_results_modified=False),
        indent=2), encoding="utf-8")
    return numeric, display

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    _, display = export_table_e3(args.input, args.output_dir)
    print(display.to_string(index=False))

if __name__ == "__main__":
    main()
