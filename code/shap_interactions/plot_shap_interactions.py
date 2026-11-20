from pathlib import Path
import sys,json,itertools,shutil
import numpy as np,pandas as pd
CODE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(CODE))
from complete_experiments import OUT
HERE=OUT/"shap_interactions_final"
HERE.mkdir(exist_ok=True,parents=True)
SOURCE=CODE
sys.path.insert(0,str(SOURCE))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize,SymLogNorm
import shap
import combined_figures as charts
from complete_experiments import load_data
from manuscript_feature_names import manuscript_name
REPORT=HERE.parent/"final_spade/manuscript_results"
FIG=HERE/"figures";FIG.mkdir(exist_ok=True)

def rows_for(a,b,d,values):
    cols=d["features"].tolist();i,j=cols.index(a),cols.index(b)
    k=list(map(tuple,d["pairs"])).index(tuple(sorted((i,j))))
    return pd.DataFrame({"id":d["ids"],"rank":k+1,"a":a,"b":b,"a_value":values[:,i],"b_value":values[:,j],"interaction":d["shap_pair"][:,k]})
def plot_pair(fig,ax,cax,rows,pair,name=manuscript_name):
    original_plot(fig,ax,cax,rows,pair,name)
    ax.set_ylabel("SHAP interaction value (log-odds)",fontsize=8.5)
    
    assert len(rows)==596 and rows.id.nunique()==596
def grid_plot(pairs,d,x,name,cols=2,size=(12,9),letters="abcdefghijklmnopqrstuvwxyz"):
    nrows=int(np.ceil(len(pairs)/cols))
    fig=plt.figure(figsize=size)
    gs=fig.add_gridspec(nrows,cols,left=.09,right=.94,bottom=.09,top=.97,hspace=.43,wspace=.55)
    for n,pair in enumerate(pairs):
        ax=fig.add_subplot(gs[n//cols,n%cols]);pos=ax.get_position()
        cax=fig.add_axes([pos.x1+.012,pos.y0,.012,pos.height])
        rows=rows_for(pair["a"],pair["b"],d,x)
        plot_pair(fig,ax,cax,rows,pair)
        ax.text(-.20,1.04,letters[n],transform=ax.transAxes,fontweight="bold",fontsize=20)
    fig.savefig(FIG/(name+".png"),dpi=350,bbox_inches="tight",pad_inches=.12)
    fig.savefig(FIG/(name+".pdf"),bbox_inches="tight",pad_inches=.12)
    plt.close(fig)
def main():
    global original_plot
    d=np.load(HERE/"shap_interactions_b8192_s42.npz",allow_pickle=False)
    data=np.load(HERE/"explanation_data.npz",allow_pickle=False)
    x=data["test"];names=d["features"].tolist()
    assert d["shap_pair"].shape==(596,946) and np.isfinite(d["shap_pair"]).all()
    ranking=pd.read_csv(HERE/"ranking_b8192_s42.csv")
    eligible=ranking[~ranking.a.eq("post_d_SHL")&~ranking.b.eq("post_d_SHL")].copy()
    eligible.to_csv(HERE/"ranking_without_creation_SHL.csv",index=False)
    pairs=[];counts={}
    for r in eligible.itertuples():
        if len(pairs)==4:break
        if max(counts.get(r.a,0),counts.get(r.b,0))>=2:continue
        
        a,b=r.a,r.b
        if np.unique(x[:,names.index(a)]).size < np.unique(x[:,names.index(b)]).size:a,b=b,a
        pairs.append(dict(a=a,b=b,mean_abs_shap_interaction=r.mean_abs_shap_interaction,swap_axes=False))
        for name in [r.a,r.b]:counts[name]=counts.get(name,0)+1
    assert len(pairs)==4
    (HERE/"selected_pairs.json").write_text(json.dumps(pairs,indent=2),encoding="utf-8")
    original_plot=charts.plot_interaction_scatter
    grid_plot(pairs,d,x,"SHAP_interactions_top4")
    
    charts.OUT=REPORT;charts.FIG=FIG
    charts.plot_interaction_scatter=plot_pair
    full=[];all_rows=[]
    for k,p in enumerate(pairs,1):
        q=dict(p,rank=k);full.append(q)
        rows=rows_for(p["a"],p["b"],d,x);rows["rank"]=k;all_rows.append(rows)
    points=pd.concat(all_rows,ignore_index=True)
    points.to_csv(HERE/"selected_pair_points_all_596.csv",index=False)
    _,test,_,_,dictionary,_=load_data()
    np.random.seed(42)
    charts.shap_figures(test,dictionary,waterfalls=False,interaction_data=({},full,points))
    generated=FIG/"figure_7_interaction_original_layout_lettered.png"
    generated.replace(FIG/"Figure_06_SHAP_Analysis.png")
    for name in ["SHAP_interactions_top4","Figure_06_SHAP_Analysis"]:
        from PIL import Image
        p=FIG/(name+".png")
        with Image.open(p) as im:
            im.thumbnail((1800,1800));im.save(FIG/(name+"_preview.png"))
    metadata={"n_test":596,"n_features":44,"pairs_computed":946,"background":36,"budget_per_sample":8192,
      "algorithm":"shapiq 1.8.0 KernelSHAPIQ, SII max_order=2","SHAP_pair_value":"SII / 2","output_scale":"log-odds",
      "original_model_predictions_verified":True,"excluded_from_display":["post_d_SHL"],
      "selection":"descending mean absolute SHAP interaction, each feature in at most two panels",
      "all_samples_shown_in_each_panel":True,"is_approximate":True}
    (HERE/"analysis_metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    print(json.dumps(pairs,indent=2),flush=True)
if __name__=="__main__":main()
