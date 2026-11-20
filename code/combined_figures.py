import json

import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from matplotlib.colors import Normalize

from matplotlib.ticker import MaxNLocator

import numpy as np

import pandas as pd

from scipy.stats import gaussian_kde

from sklearn.metrics import precision_recall_curve, roc_curve

from sklearn.preprocessing import RobustScaler

from threadpoolctl import threadpool_limits

import shap

from complete_experiments import OUT, SAMPLERS, SOURCE, load_data

FIG = OUT / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11.5,
    "text.color": "#202a34", "axes.labelcolor": "#202a34",
    "axes.edgecolor": "#8e9aa6", "axes.linewidth": .75,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#d7dfe6", "grid.alpha": .62, "grid.linewidth": .6,
    "axes.axisbelow": True, "savefig.facecolor": "white",
    "xtick.color": "#354452", "ytick.color": "#354452",
    "figure.constrained_layout.w_pad": .13, "figure.constrained_layout.h_pad": .12,
})

warnings.filterwarnings("ignore", message="Tight layout not applied")

COLORS = ["#bd3a4b", "#2c648c", "#338675", "#755594", "#aa712c", "#566879"]

BAR_COLORS = ["#263e55", "#48657c", "#68869b", "#a53649", "#a8b8c5", "#c8d4de"]

NAMES = ["SPADE", "XGBoost", "Random Forest", "Extra Trees", "Decision Tree"]

COMPARISON_STYLES = [
    ("#bc162f", "-", 2.8),
    ("#2c648c", "--", 1.75),
    ("#338675", "-.", 1.65),
    ("#715488", ":", 1.8),
    ("#3a7282", (0, (1, 2)), 1.7),
    ("#aa712c", (0, (5, 2, 1, 2)), 1.7),
]

METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc"]

LABELS = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]

SHORT = {
    "post_d_SHL": "Creation SHL share",
    "post_d_ORIGIN": "Creation ORIGIN share",
    "ac_origin_reference_count": "tx.origin references",
    "ac_sender_condition_count": "Sender conditions",
    "rt_snapshot_d_LOG1": "Runtime LOG1 share",
    "rt_snapshot_d_PUSH5": "Runtime PUSH5 share",
    "rt_snapshot_d_DUP15": "Runtime DUP15 share",
    "post_d_PUSH30": "Creation PUSH30 share",
    "post_d_RETURN": "Creation RETURN share",
    "rt_snapshot_d_EXP": "Runtime EXP share",
    "rt_snapshot_d_DUP1": "Runtime DUP1 share",
    "External_Func": "External functions",
    "post_d_SWAP3": "Creation SWAP3 share",
    "post_Log_count": "Creation LOG count",
    "post_d_CALLVALUE": "Creation CALLVALUE share",
    "ac_ownership_name_entry_without_guard_marker_count": "Ownership entries without guard markers",
    "ac_asset_name_entry_without_guard_marker_count": "Asset entries without guard markers",
    "emitted_distinct_event_signatures": "Distinct event signatures",
}

def label(feature):
    return SHORT.get(feature, feature)

def panel(ax, letter, pad=8):
    ax.set_title(letter, loc="left", fontsize=13,
                 fontweight="semibold", pad=pad)

def save(name, fig):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}_lettered.png", dpi=450, bbox_inches="tight", pad_inches=.06)
    plt.close(fig)

def preprocessing_figure(tr, raw, cols, *, method="RFE"):
    from matplotlib.colors import ListedColormap

    box_features = ["Lines", "abi_avg_InputsOutputs", "rt_snapshot_d_ORIGIN",
                    "rt_snapshot_d_LOG1", "rt_snapshot_d_CODESIZE", "rt_snapshot_d_DUP1"]
    density_features = ["post_noOfUniqueOpcodes", "abi_avg_InputsOutputs", "post_d_AND",
                        "abi_avg_FunctionNameLength", "rt_snapshot_d_ISZERO", "rt_snapshot_d_DUP1"]
    figure_features = sorted(set(box_features + density_features))
    filled = pd.read_csv(OUT.parent.parent / "prepared/train.csv", usecols=["id", *figure_features])
    filled = filled.set_index("id").loc[tr.index]
    raw_train = raw.loc[tr.index].drop(columns="label")
    missing_mask = raw_train.isna()
    missing_rate = missing_mask.mean()
    candidates = missing_rate[missing_rate.between(.001,.30)].sort_values(ascending=False, kind="stable")
    
    representatives = missing_mask[candidates.index].T.drop_duplicates().index[:12]
    fig = plt.figure(figsize=(13.6, 9.4), layout="constrained")
    outer = fig.add_gridspec(2,1,height_ratios=[.97,1.40])
    upper = outer[0].subgridspec(1,3,width_ratios=[1.02,1.06,1.43],wspace=.14)
    lower = outer[1].subgridspec(2,3,wspace=.12,hspace=.02)
    missing_panel = fig.add_subplot(upper[0])
    missing_panel.axis("off")
    panel(missing_panel,"a")
    a = missing_panel.inset_axes([.07,.08,.77,.66])
    completeness = missing_panel.inset_axes([.89,.08,.09,.66], sharey=a)
    b = fig.add_subplot(upper[1])

    present = ~missing_mask[representatives]
    gray = "#404040"
    a.imshow(present, aspect="auto", cmap=ListedColormap(["white", gray]), vmin=0, vmax=1,
             interpolation="nearest")
    for x in range(1,len(representatives)):
        a.axvline(x-.5,color="white",lw=.6)
    a.set_xticks(np.arange(len(representatives)), representatives, rotation=60, ha="left", fontsize=6.8)
    a.xaxis.tick_top()
    a.set_yticks([0,len(tr)-1],["1",f"{len(tr):,}"], fontsize=8)
    a.tick_params(axis="both",length=0,pad=2)

    count = present.sum(axis=1)
    completeness.plot(count, np.arange(len(tr)), color=gray, lw=.45)
    completeness.set_xlim(count.min()-.5,count.max()+.5)
    completeness.set_xticks([count.min(),count.max()])
    completeness.tick_params(axis="both",length=0,labelleft=False,labelsize=7,pad=2)
    for ax in (a, completeness):
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)

    selected = cols[:15]
    corr = tr[selected].corr().to_numpy()
    corr[np.triu_indices(len(selected),k=1)] = np.nan
    hm = b.imshow(corr,aspect="auto",cmap="RdBu_r",vmin=-1,vmax=1)
    b.set(xlabel=f"Feature rank ({method})",ylabel=f"Feature rank ({method})",
          xticks=[0,4,9,14],xticklabels=[1,5,10,15],yticks=[0,4,9,14],yticklabels=[1,5,10,15])
    b.tick_params(labelsize=8)
    b.grid(False)
    cb = fig.colorbar(hm,ax=b,fraction=.061,pad=.025,ticks=[-1,0,1])
    cb.ax.tick_params(labelsize=8)
    panel(b,"b")

    boxes = upper[2].subgridspec(2,3,wspace=.10,hspace=.13)
    for i,key in enumerate(box_features):
        ax = fig.add_subplot(boxes[i//3,i%3])
        draw = filled[key].to_numpy()
        ax.boxplot(draw,widths=.34,patch_artist=True,whis=1.5,
                   boxprops=dict(facecolor="#c4d8e9",edgecolor="#46647c"),
                   medianprops=dict(color="#2d4960",linewidth=1.3),
                   capprops=dict(color="#61788b"),whiskerprops=dict(color="#61788b"),
                   flierprops=dict(marker="o",markersize=1.7,markeredgewidth=0,
                                   markerfacecolor="#668eaf",alpha=.32))
        ax.set_xticks([])
        ax.set_ylim(top=np.quantile(draw,.995)*1.035)
        ax.yaxis.set_major_locator(MaxNLocator(3))
        ax.tick_params(axis="y",labelsize=7)
        ax.set_xlabel(key.replace("rt_snapshot_", "rt_").replace("abi_avg_", "abi_"),
                      fontsize=7.8,labelpad=2)
        if i==0:
            ax.text(-.30,1.19,"c",transform=ax.transAxes,fontsize=13,
                    fontweight="semibold",ha="left")

    for i,key in enumerate(density_features):
        ax = fig.add_subplot(lower[i//3,i%3])
        upper_x = filled[key].quantile(.99)
        xx = np.linspace(0,upper_x,200)
        for cls,color in enumerate(["#537eb2","#bb5360"]):
            values = filled.loc[tr.label.eq(cls),key].to_numpy()
            if np.unique(values).size > 1:
                kernel = gaussian_kde(values)
                kde = kernel(xx) + kernel(-xx)  
                ax.plot(xx,kde,color=color,lw=1.35,label=f"Class {cls}")
                ax.fill_between(xx,kde,color=color,alpha=.23)
        ax.set_xlim(0,upper_x)
        ax.set_ylim(bottom=0)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.tick_params(labelsize=8.3)
        ax.set_xlabel(key,fontsize=9)
        if i%3==0:
            ax.set_ylabel("Density",fontsize=9)
        if i==0:
            panel(ax,"d")
            ax.legend(loc="upper right",fontsize=8,frameon=True,edgecolor="#e0e4e9")
    save("figure_3_preprocessing_density_examples",fig)

def setup_curves(ax, d, m, pr=False):
    grid = np.linspace(0, 1, 200)
    validation_folds = list(d.groupby("fold"))
    for i, (name, (color, style, width)) in enumerate(zip(NAMES, COMPARISON_STYLES)):
        curves = []
        for _, fold in validation_folds:
            if pr:
                precision, recall, _ = precision_recall_curve(fold.label, fold[name])
                curves.append(np.interp(grid, recall[::-1], precision[::-1]))
            else:
                fpr, tpr, _ = roc_curve(fold.label, fold[name])
                curves.append(np.interp(grid, fpr, tpr))
        mean = np.mean(curves, axis=0)
        if not pr:
            mean[0], mean[-1] = 0, 1
        caption = name if pr else f"{name} (AUC={m.loc[name, 'roc_auc']:.4f})"
        ax.plot(grid, mean, color=color, label=caption, lw=width,
                linestyle=style, zorder=5 if i==0 else 3)
    if pr:
        ax.axhline(d.label.mean(), ls="--", lw=.9, color=".5")
        ax.set(xlabel="Recall", ylabel="Precision")
    else:
        ax.plot([0,1],[0,1],ls="--",lw=.9,color=".5")
        ax.set(xlabel="False positive rate", ylabel="True positive rate")
    ax.set(xlim=(0,1.01), ylim=(0,1.03))
    ax.legend(loc="lower left" if pr else "lower right", fontsize=9,
              frameon=True, framealpha=.96, edgecolor=".9")

def selection_and_comparison(*, sampling_methods=None, selection_only=False,
                             selection_name="figure_4_selection_sampling_five_metrics",
                             best_by_combination=None, label_bars=False):
    if best_by_combination is None:
        cv = pd.read_csv(OUT / "sampling_cv.csv", keep_default_na=False)
        cv = cv.groupby(["method", "sampler"])[METRICS].mean()
    else:
        cv = best_by_combination.set_index(["method", "sampler"], verify_integrity=True)
    sampling = sampling_methods or [name for name in SAMPLERS if name in cv.index.get_level_values("sampler")]
    ticks = [name.replace("+", "\n+") for name in sampling]
    cv = cv.loc[cv.index.get_level_values("sampler").isin(sampling)]
    d = pd.read_csv(OUT / "comparison_cv_predictions.csv")
    m = pd.read_csv(OUT / "comparison_cv_metrics.csv").groupby("model").mean(numeric_only=True)
    fig, axes = plt.subplots(2,2,figsize=(12.5,8.2),layout="constrained")
    setup_curves(axes[0,0], d, m)
    panel(axes[0,0], "a")
    baseline = min(.665, max(0, np.floor(cv[METRICS].min().min() * 20) / 20 - .02))
    for ax, letter, method in zip(axes.flat[1:], "bcd", ["MI", "VT", "RFE"]):
        data = cv.loc[method].loc[sampling]
        x = np.arange(len(sampling))
        for i, (key, desc) in enumerate(zip(METRICS, LABELS)):
            bars = ax.bar(x+(i-2)*.148, data[key]-baseline, .14, bottom=baseline,
                          label=desc, color=BAR_COLORS[i])
            if label_bars:
                ax.bar_label(bars, labels=[f"{value:.4f}" for value in data[key]],
                             padding=2, rotation=90, fontsize=8)
        ax.set(ylim=(baseline, 1.025 if label_bars else 1.005), ylabel="Five-fold mean")
        ax.set_xticks(x,ticks,fontsize=9)
        ax.legend(loc="lower center" if label_bars else "upper center", fontsize=8.5,
                  ncol=3, bbox_to_anchor=(.51, 1.00), frameon=False,
                  columnspacing=.9, handlelength=1.4)
        panel(ax,letter)
    save(selection_name,fig)
    if selection_only:
        return

    fig = plt.figure(figsize=(12.4,5),layout="constrained")
    a = fig.add_subplot(121, projection="polar")
    b = fig.add_subplot(122)
    theta = np.linspace(0,2*np.pi,len(METRICS),endpoint=False)
    closed = np.r_[theta,theta[0]]
    for i, (name, (color, style, width)) in enumerate(zip(NAMES, COMPARISON_STYLES)):
        values = m.loc[name,METRICS].to_numpy(float)
        a.plot(closed,np.r_[values,values[0]],color=color,label=name,lw=width,linestyle=style,
               marker="o" if i==0 else None, markersize=3.4, zorder=5 if i==0 else 3)
        if i==0:
            a.fill(closed,np.r_[values,values[0]],color=color,alpha=.07)
    a.set_xticks(theta,LABELS,fontsize=9.5)
    a.tick_params(axis="x", pad=5)
    a.set_ylim(0,1)
    a.set_yticks([.25,.5,.75,1])
    a.legend(loc="upper center",bbox_to_anchor=(.5,-.09),ncol=3,fontsize=8.5,frameon=False)
    panel(a,"a",pad=12)
    setup_curves(b,d,m,pr=True)
    panel(b,"b")
    save("figure_5_model_comparison_five_metrics",fig)

def load_shap_explanation(te):
    from manuscript_feature_names import manuscript_name
    values = pd.read_csv(OUT / "shap_values.csv", index_col="id")
    summary = json.loads((OUT / "shap_summary.json").read_text(encoding="utf-8"))
    assert values.index.equals(te.index) and summary["n"] == len(te)
    keys = values.columns.tolist()
    raw = te.loc[values.index,keys].to_numpy()
    baseline = summary["cases"][0]["baseline"]
    log_odds = pd.read_csv(OUT / "holdout_predictions.csv", index_col="id").loc[values.index,"SPADE log-odds"]
    np.testing.assert_allclose(values.sum(axis=1)+baseline, log_odds, atol=1e-6)
    v = shap.Explanation(values=values.to_numpy(), base_values=np.full(len(values),baseline),
                         data=raw, feature_names=[manuscript_name(k) for k in keys])
    return v, values, summary

def shap_figures(te, fd, *, waterfalls=True, interaction_data=None):
    from manuscript_feature_names import manuscript_name
    v, values, summary = load_shap_explanation(te)
    keys = values.columns.tolist()
    ranks = values.abs().mean().sort_values(ascending=False)
    wrap_at = {
        "ac_ownership_name_entry_without_guard_marker_count": "_without",
        "ac_asset_name_entry_without_guard_marker_count": "_without",
        "emitted_distinct_event_signatures": "_event",
    }
    fig = plt.figure(figsize=(15,10.35))
    src = [k for k in ranks.index if fd.loc[k,"特征类别"].startswith(("源码","ABI"))]
    chain = [k for k in ranks.index if k not in src]
    for bounds,letter,columns,limit in [
        ([.140,.065,.159,.900],"a",list(ranks.index),20),
        ([.475,.701,.155,.264],"b",src[:7],7),
        ([.799,.701,.155,.264],"c",chain[:7],7),
    ]:
        ax = fig.add_axes(bounds)
        plt.sca(ax)
        if not columns:
            ax.text(.5, .5, "No selected features", transform=ax.transAxes, ha="center", va="center")
            ax.axis("off")
            continue
        ix = [keys.index(k) for k in columns]
        shap.plots.beeswarm(v[:,ix], max_display=limit, plot_size=None,
                           show=False, s=8, color_bar=False)
        ax.set_xlabel("SHAP value (log-odds)",fontsize=10)
        ticks = [tick.get_text() for tick in ax.get_yticklabels()]
        ax.set_yticks(ax.get_yticks(),
                      [name.replace(wrap_at[name], "\n" + wrap_at[name], 1)
                       if name in wrap_at else name for name in ticks])
        ax.grid(False)
        ax.tick_params(axis="x",labelsize=8.5,colors="#252525")
        ax.tick_params(axis="y",labelsize=8.1,colors="#252525")
        feature_colors = plt.cm.ScalarMappable(norm=Normalize(0,1), cmap=shap.plots.colors.red_blue)
        x,y,w,h = bounds
        bar = fig.colorbar(feature_colors,cax=fig.add_axes([x+w+.009,y,.006,h]),ticks=[0,1])
        bar.ax.set_yticklabels(["Low","High"],fontsize=8)
        bar.ax.tick_params(length=0)
        bar.outline.set_visible(False)
    if interaction_data is None:
        raise ValueError("Supply KernelSHAP-IQ interaction values")
    _, interactions, scatter = interaction_data
    for i, result in enumerate(interactions):
        bounds = [.402+.324*(i%2), .388-.323*(i//2), .221, .246]
        ax = fig.add_axes(bounds)
        rows = scatter[scatter["rank"].eq(result["rank"])]
        assert rows.id.is_unique and set(rows.id) == set(te.index)
        assert rows["a"].eq(result["a"]).all() and rows["b"].eq(result["b"]).all()
        x,y,w,h = bounds
        cax = fig.add_axes([x+w+.009,y,.006,h])
        plot_pair = result
        if result["swap_axes"]:
            rows = rows.rename(columns={"a_value": "b_value", "b_value": "a_value"})
            plot_pair = dict(result, a=result["b"], b=result["a"])
        plot_interaction_scatter(fig,ax,cax,rows,plot_pair,manuscript_name)
    for letter,x,y in [
        ("a",.009,.963), ("b",.340,.963), ("c",.664,.963),
        ("d",.340,.638), ("e",.664,.638), ("f",.340,.315), ("g",.664,.315),
    ]:
        fig.text(x,y,letter,fontsize=25,fontweight="bold",color="#141414",va="top")
    save("figure_7_interaction_original_layout",fig)

    if waterfalls:
        shap_waterfall_figure(v, values, summary)

def shap_waterfall_figure(v, values, summary):
    from matplotlib.patches import FancyArrow

    fig = plt.figure(figsize=(14.8, 6))
    for panel_index, (case, letter) in enumerate(zip(summary["cases"], "ab")):
        exp = v[values.index.get_loc(case["id"])]
        order = np.argsort(-np.abs(exp.values))
        top = order[:7]
        changes = np.r_[exp.values[top], exp.values[order[7:]].sum()]
        names = []
        for idx in top:
            name = exp.feature_names[idx]
            if len(name) > 32 and "_" in name:
                split = min((i for i, char in enumerate(name) if char == "_"),
                            key=lambda i: abs(len(name) / 2 - i))
                name = name[:split+1] + "\n" + name[split+1:]
            names.append(f"{exp.data[idx]:.3g} = {name}")
        names.append(f"{len(order)-len(top)} other features")
        base = float(exp.base_values)
        endpoints = np.r_[base, base + np.cumsum(changes[::-1])]
        np.testing.assert_allclose(endpoints[-1], case["log_odds"], atol=1e-6)
        span = np.ptp(endpoints)
        xpad = .13 * span
        ax = fig.add_axes([panel_index*.5+.213, .134, .265, .76])
        ax.set_xlim(endpoints.min()-xpad,endpoints.max()+xpad)
        ax.set_ylim(-.62, len(changes)-.38)
        ax.set_yticks(np.arange(len(changes)), names[::-1], fontsize=12)
        ax.tick_params(axis="x", labelsize=11)
        ax.tick_params(axis="y", length=0, pad=7)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="y", linestyle=":", linewidth=.65)
        ax.grid(axis="x", visible=False)
        ax.axvline(base, color="#a3a8ae", linewidth=.7, linestyle=":")
        ax.axvline(endpoints[-1], color="#a3a8ae", linewidth=.7, linestyle=":")
        for row, (start, end) in enumerate(zip(endpoints[:-1], endpoints[1:])):
            shift = end-start
            color = "#ff0051" if shift >= 0 else "#008bfb"
            if row+1 < len(changes):
                ax.plot([end,end],[row+.26,row+.74],color="#a3a8ae",linestyle=":",linewidth=.75)
            if shift != 0:
                ax.add_patch(FancyArrow(start,row,shift,0,width=.52,head_width=.52,
                                        head_length=min(abs(shift)*.36,span*.026),
                                        length_includes_head=True,color=color,linewidth=0))
            inside = abs(shift) >= .17*span
            x = (start+end)/2 if inside else end + np.sign(shift)*span*.016
            ha = "center" if inside else ("left" if shift>=0 else "right")
            ax.text(x,row,f"{shift:+.2f}",va="center",ha=ha,fontsize=11,
                    color="white" if inside else color)
        x_axis = ax.get_xaxis_transform()
        ax.text(base,-.13,f"$E[f(X)]$ = {base:.3f}",transform=x_axis,ha="center",va="top",fontsize=11)
        final = endpoints[-1]
        ax.text(final,1.02,f"$f(x)$ = {final:.3f}",transform=x_axis,ha="center",va="bottom",fontsize=11)
        fig.text(panel_index*.50+.018,.95,letter,fontsize=24,fontweight="bold",va="top")
    save("figure_8_shap_waterfalls", fig)

def plot_interaction_scatter(fig, ax, cax, rows, result, feature_name):
    from matplotlib.colors import SymLogNorm, TwoSlopeNorm

    a,b = result["a"],result["b"]
    def units(key, values):
        name = feature_name(key)
        if key == "post_cumulativeGasUsed":
            return values / 1e6, name + " (million)"
        if "_d_" in key:
            return values * 100, name + " (%)"
        return values,name
    x,xlabel = units(a,rows.a_value.to_numpy())
    color,color_label = units(b,rows.b_value.to_numpy())
    lo, center, hi = np.quantile(color,[0,.5,1])
    gas = b == "post_cumulativeGasUsed"
    share = "_d_" in b
    if gas or share:
        norm = SymLogNorm(1 if gas else .05,vmin=lo,vmax=hi)
    else:
        norm = TwoSlopeNorm(vmin=lo,vcenter=center,vmax=hi) if lo < center < hi else Normalize(lo,hi)
    
    order = np.argsort(np.abs(rows.interaction.to_numpy()))
    ax.grid(False)
    ax.axhline(0,color="#a2a2a2",lw=.55,ls="--",zorder=1)
    dots = ax.scatter(x[order],rows.interaction.to_numpy()[order],c=color[order],s=10,
                      cmap=shap.plots.colors.red_blue,norm=norm,alpha=.86,
                      linewidths=0,zorder=2)
    ax.set_xlabel(xlabel,fontsize=9)
    ax.set_ylabel("SHAP interaction value (log-odds)",fontsize=8.6)
    if a == "post_cumulativeGasUsed":
        ax.set_xscale("symlog", linthresh=1)
        ticks = [v for v in (0, 1, 3, 10, 30, 100) if v <= x.max()]
        ax.set_xticks(ticks, [str(v) for v in ticks])
    elif a == "rt_snapshot_d_PUSH5":
        ax.set_xscale("symlog", linthresh=.035)
        ticks = [v for v in (0, .03, .1, .3, 1) if v <= x.max()]
        ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
    elif a == "External_Func" and x.max() >= 100:
        ax.set_xscale("symlog", linthresh=5)
        ticks = [v for v in (0, 5, 15, 50, 150, 300) if v <= x.max()]
        ax.set_xticks(ticks, [str(v) for v in ticks])
    else:
        ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.tick_params(labelsize=8.5,colors="#252525")
    cb = fig.colorbar(dots,cax=cax)
    if gas or share:
        ticks = [0,1,3,10,30,100] if gas else [0,.05,.2,1,5]
        cb.set_ticks([v for v in ticks if lo <= v <= hi], labels=[f"{v:g}" for v in ticks if lo <= v <= hi])
        cb.ax.minorticks_off()
    else:
        cb.ax.yaxis.set_major_locator(MaxNLocator(4))
    cb.ax.tick_params(labelsize=8,length=2)
    cb.set_label(color_label,fontsize=8.5)
    cb.outline.set_visible(False)
