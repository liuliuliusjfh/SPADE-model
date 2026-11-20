import pandas as pd
import combined_figures as charts
from complete_experiments import REPORT, load_data
from selection_sampling_grid import OUTPUT as GRID, SAMPLERS

def main():
    train, _, raw, _, _, columns = load_data()
    charts.OUT, charts.FIG = REPORT, REPORT / "figures"
    charts.FIG.mkdir(parents=True, exist_ok=True)
    charts.preprocessing_figure(train, raw, columns, method="RFE")
    charts.selection_and_comparison(sampling_methods=list(SAMPLERS), label_bars=True,
        best_by_combination=pd.read_csv(GRID / "best_by_combination.csv"))
    aliases = {"figure_3_preprocessing_density_examples_lettered.png": "Figure_02_Data_Preprocessing.png",
               "figure_4_selection_sampling_five_metrics_lettered.png": "Figure_03_Feature_Selection_and_Sampling.png",
               "figure_5_model_comparison_five_metrics_lettered.png": "Figure_04_Model_Performance.png"}
    for old, new in aliases.items():
        source = charts.FIG / old
        if source.exists():
            (charts.FIG / new).write_bytes(source.read_bytes())

if __name__ == "__main__":
    main()
