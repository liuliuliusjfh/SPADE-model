import os
from complete_experiments import DATA, OUT as RESULT_ROOT
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split

SEED = 42
TEST_SIZE = 0.20
SRC = str(DATA / "dataset_features.csv")
OUT = str(RESULT_ROOT / "prepared")

os.makedirs(OUT, exist_ok=True)

def log(msg):
    print(msg, flush=True)

def main():
    df = pd.read_csv(SRC)
    if {"tx_block_number", "post_blocknumber"} & set(df.columns.str.lower()):
        raise ValueError("Use the feature dataset with deployment block height removed")
    feats = [c for c in df.columns if c not in ("id", "label")]
    log(f"载入 {df.shape[0]} 行 × {len(feats)} 特征，正例 {int(df['label'].sum())}")

    idx_tr, idx_te = train_test_split(
        np.arange(len(df)), test_size=TEST_SIZE, random_state=SEED, stratify=df["label"].values)
    train = df.iloc[np.sort(idx_tr)].reset_index(drop=True)
    test = df.iloc[np.sort(idx_te)].reset_index(drop=True)
    log(f"训练集 {len(train)}（正例 {int(train.label.sum())}）| "
        f"测试集 {len(test)}（正例 {int(test.label.sum())}）")

    miss_tr = train[feats].isna().mean()

    drop_cols = [c for c in feats if miss_tr[c] > 0.30]
    hgbr_cols = [c for c in feats if 0.05 <= miss_tr[c] <= 0.30]
    median_cols = [c for c in feats if miss_tr[c] < 0.05]
    log(f"删除(>30%) {len(drop_cols)} 列 | HGBR(5%~30%) {len(hgbr_cols)} 列 | "
        f"中位数(<5%) {len(median_cols)} 列")

    keep_cols = [c for c in feats if c not in set(drop_cols)]

    med = train[median_cols].median()
    for c in median_cols:
        train[c] = train[c].fillna(med[c])
        test[c] = test[c].fillna(med[c])

    Xtr = train[keep_cols].to_numpy(dtype=np.float64)
    Xte = test[keep_cols].to_numpy(dtype=np.float64)
    pos = {c: i for i, c in enumerate(keep_cols)}
    order = sorted(hgbr_cols, key=lambda c: miss_tr[c])
    log(f"HGBR 填充 {len(order)} 列 ...")
    for k, c in enumerate(order, 1):
        j = pos[c]
        y_tr = Xtr[:, j]
        obs = ~np.isnan(y_tr)
        mask_tr = ~obs
        mask_te = np.isnan(Xte[:, j])
        if mask_tr.sum() == 0:
            continue
        Xp_tr = np.delete(Xtr, j, axis=1)
        Xp_te = np.delete(Xte, j, axis=1)
        m = HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20,
            l2_regularization=1.0, early_stopping=True, validation_fraction=0.15,
            n_iter_no_change=15, random_state=SEED)
        m.fit(Xp_tr[obs], y_tr[obs])
        if mask_tr.any():
            Xtr[mask_tr, j] = m.predict(Xp_tr[mask_tr])
        if mask_te.any():
            Xte[mask_te, j] = m.predict(Xp_te[mask_te])
        if k % 20 == 0 or k == len(order):
            log(f"  {k}/{len(order)}")

    for c in keep_cols:
        train[c] = Xtr[:, pos[c]]
        test[c] = Xte[:, pos[c]]

    train[["id", "label"] + keep_cols].to_csv(f"{OUT}/train.csv", index=False)
    test[["id", "label"] + keep_cols].to_csv(f"{OUT}/test.csv", index=False)

    log(f"完成：保留 {len(keep_cols)} 特征，残留缺失 "
        f"{int(train[keep_cols].isna().sum().sum())}/{int(test[keep_cols].isna().sum().sum())}")

if __name__ == "__main__":
    main()
