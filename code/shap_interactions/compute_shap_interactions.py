from pathlib import Path
import os,sys,time,json,argparse,itertools
import numpy as np,pandas as pd,joblib
from scipy.special import logit
from threadpoolctl import threadpool_limits
CODE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(CODE))
from complete_experiments import OUT
HERE=OUT/"shap_interactions_final"
HERE.mkdir(exist_ok=True,parents=True)
SOURCE=CODE
sys.path.insert(0,str(SOURCE))
import shapiq

class Predictor:
    def __init__(self,model):
        self.base,self.meta=model
        for m in self.base.models:m.set_params(n_jobs=1)
    def __call__(self,x):
        out=[]
        for start in range(0,len(x),16384):
            p=self.meta.predict_proba(self.base.predict(x[start:start+16384]))[:,1]
            out.append(logit(np.clip(p,1e-12,1-1e-12)))
        return np.concatenate(out)
def worker_init():
    global MODEL,DATA,EXPLAINER,PAIRS,LIMIT
    LIMIT=threadpool_limits(limits=1)
    DATA=np.load(HERE/"explanation_data.npz",allow_pickle=False)
    MODEL=Predictor(joblib.load(HERE/"verified_bestspade.joblib"))
    np.testing.assert_allclose(MODEL(DATA["test"]),DATA["log_odds"],atol=1e-6,rtol=0)
    PAIRS=list(itertools.combinations(range(44),2))
    EXPLAINER=shapiq.TabularExplainer(MODEL,DATA["background"],index="SII",max_order=2,
               approximator="regression",random_state=42,sample_size=None)
def calculate(index,budget,seed=42):
    path=HERE/f"values_b{budget}_s{seed}";path.mkdir(exist_ok=True)
    f=path/f"{index:04d}.npz"
    if f.exists():
        v=np.load(f);return index,float(v["seconds"]),True
    start=time.perf_counter()
    ans=EXPLAINER.explain(DATA["test"][index],budget=budget,random_state=seed+index)
    pair=np.array([ans[p] for p in PAIRS])
    first=np.array([ans[(i,)] for i in range(44)])
    assert np.isfinite(pair).all() and np.isfinite(first).all()
    np.savez_compressed(f,pair_sii=pair,first_shap=first,baseline=ans.baseline_value,seconds=time.perf_counter()-start)
    return index,time.perf_counter()-start,False
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--budget",type=int,default=8192)
    ap.add_argument("--workers",type=int,default=12);ap.add_argument("--seed",type=int,default=42)
    a=ap.parse_args()
    from concurrent.futures import ProcessPoolExecutor,as_completed
    directory=HERE/f"values_b{a.budget}_s{a.seed}";directory.mkdir(exist_ok=True)
    todo=[i for i in range(596) if not (directory/f"{i:04d}.npz").exists()]
    start=time.perf_counter();initial=596-len(todo)
    print(f"Starting {len(todo)} samples, already {initial}, budget {a.budget}, workers {a.workers}",flush=True)
    with ProcessPoolExecutor(max_workers=a.workers,initializer=worker_init) as pool:
        futures=[pool.submit(calculate,i,a.budget,a.seed) for i in todo]
        for done,future in enumerate(as_completed(futures),1):
            i,seconds,cached=future.result()
            if done%8==0 or done==len(todo):
                n=initial+done;elapsed=time.perf_counter()-start
                progress={"completed":n,"total":596,"budget":a.budget,"seed":a.seed,"elapsed_seconds":elapsed,"eta_seconds":elapsed/done*(len(todo)-done)}
                (HERE/"progress.json").write_text(json.dumps(progress,indent=2),encoding="utf-8")
                print(f"{n}/596 | {elapsed:.0f}s | remaining {progress['eta_seconds']:.0f}s",flush=True)
    d=np.load(HERE/"explanation_data.npz",allow_pickle=False)
    pairs=list(itertools.combinations(range(44),2))
    values=[];first=[];baselines=[]
    for i in range(596):
        v=np.load(directory/f"{i:04d}.npz")
        values.append(v["pair_sii"]);first.append(v["first_shap"]);baselines.append(v["baseline"])
    values=np.asarray(values);first=np.asarray(first)

    np.savez_compressed(HERE/f"shap_interactions_b{a.budget}_s{a.seed}.npz",sii=values,shap_pair=values/2,first_shap=first,
                        baseline=np.asarray(baselines),pairs=np.array(pairs),ids=d["ids"],features=d["features"])
    rows=[{"i":i,"j":j,"a":d["features"][i],"b":d["features"][j],"mean_abs_shap_interaction":float(np.mean(abs(values[:,k]/2))),
           "mean_shap_interaction":float(np.mean(values[:,k]/2)),"n":596} for k,(i,j) in enumerate(pairs)]
    ranking=pd.DataFrame(rows).sort_values("mean_abs_shap_interaction",ascending=False)
    ranking.to_csv(HERE/f"ranking_b{a.budget}_s{a.seed}.csv",index=False)
    print(ranking.head(12).to_string(index=False),flush=True)
if __name__=="__main__":main()
