import os
from complete_experiments import DATA, OUT as RESULT_ROOT
import numpy as np
import pandas as pd

THR_DOM = 0.95
THR_CORR = 0.95
SRC_DIR = str(RESULT_ROOT / "prepared")
RES = str(RESULT_ROOT)

os.makedirs(RES, exist_ok=True)

def main():
    tr = pd.read_csv(f"{SRC_DIR}/train.csv")
    te = pd.read_csv(f"{SRC_DIR}/test.csv")
    feats = [c for c in tr.columns if c not in ("id", "label")]
    n = len(tr)

    keep = list(feats)
    n_zero = n_dom = 0

    for c in feats:
        vc = tr[c].value_counts(dropna=False)
        share = float(vc.iloc[0]) / n
        if int(tr[c].nunique()) <= 1:
            keep.remove(c)
            n_zero += 1
        elif share > THR_DOM:
            keep.remove(c)
            n_dom += 1
    print(f"零方差 {n_zero} 列 | 单值占比>{THR_DOM:.0%} {n_dom} 列 | 剩余 {len(keep)}", flush=True)

    y = tr["label"].to_numpy(dtype=np.float64)
    X = tr[keep].to_numpy(dtype=np.float64)
    corr_label = {c: abs(np.corrcoef(X[:, i], y)[0, 1]) if X[:, i].std() > 0 else 0.0
                  for i, c in enumerate(keep)}
    nuniq = {c: int(tr[c].nunique()) for c in keep}

    C = np.nan_to_num(np.abs(np.corrcoef(X, rowvar=False)), nan=0.0)
    np.fill_diagonal(C, 0.0)
    iu, ju = np.triu_indices_from(C, k=1)
    sel = C[iu, ju] > THR_CORR
    pairs = sorted(zip(iu[sel], ju[sel], C[iu[sel], ju[sel]]), key=lambda t: -t[2])

    alive = set(keep)
    n_corr = 0
    for i, j, r in pairs:
        a, b = keep[i], keep[j]
        if a not in alive or b not in alive:
            continue
        if abs(corr_label[a] - corr_label[b]) > 1e-9:
            loser = a if corr_label[a] < corr_label[b] else b
        else:
            loser = a if (nuniq[a], a) < (nuniq[b], b) else b
        alive.remove(loser)
        n_corr += 1
    print(f"高相关对(|r|>{THR_CORR}) 删除 {n_corr} 列", flush=True)

    final = [c for c in feats if c in alive]
    tr[["id", "label"] + final].to_csv(f"{RES}/train.csv", index=False)
    te[["id", "label"] + final].to_csv(f"{RES}/test.csv", index=False)

    Cm = np.nan_to_num(np.abs(np.corrcoef(tr[final].to_numpy(dtype=float), rowvar=False)), nan=0.0)
    np.fill_diagonal(Cm, 0.0)
    print(f"完成：{len(feats)} → {len(final)} 特征；校验 最大单一值占比 "
          f"{max(float(tr[c].value_counts().iloc[0]) / n for c in final):.4f}，最大 |r| {Cm.max():.4f}", flush=True)

if __name__ == "__main__":
    main()
