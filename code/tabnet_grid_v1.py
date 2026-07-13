# -*- coding: utf-8 -*-
"""
TabNet hyperparameter grid search.

Evaluates every combination in the grid below with 5-fold CV and writes the
mean RMSE per combination to results/tabnet_grid_results.csv. The winning
combination is the one hard-coded in tabnet_v5.py.

Warning: 162 combinations x 5 folds = 810 model fits. This runs for hours.
"""

# ==============================================
# Import
# ==============================================

from itertools import product
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import KFold

import torch
from pytorch_tabnet.tab_model import TabNetRegressor
from torch.optim.lr_scheduler import ReduceLROnPlateau

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

# ==============================================
# Data load
# ==============================================

train = pd.read_csv(DATA_DIR / "TRAIN_DATA.csv", encoding="cp949")
test = pd.read_csv(DATA_DIR / "TEST_DATA.csv", encoding="cp949")

# ==============================================
# Pre-processing
# ==============================================

train = train.dropna(axis=0)

# Month, taken from the YYYYMM integer
train["DATA_M"] = train["DATA_YM"] % 100
test["DATA_M"] = test["DATA_YM"] % 100

# Cast identifier columns from int to object so they are treated as categorical
for col in ["DATA_YM", "AREA_ID", "DIST_CD", "DATA_M"]:
    train[col] = train[col].astype("object")
    test[col] = test[col].astype("object")

category_features = ["DATA_YM", "AREA_ID", "AREA_NM", "DIST_CD", "DIST_NM", "DATA_M"]

# Keep one LabelEncoder per categorical feature so train/test share the mapping
encoders = {}
for feature in category_features:
    encoders[feature] = LabelEncoder()
    train[feature] = encoders[feature].fit_transform(train[feature])
    test[feature] = encoders[feature].transform(test[feature])

# Categorical column positions (cat_idxs) and cardinalities (cat_dims) for TabNet
features = [col for col in train.columns if col != "TOTAL_ELEC"]
cat_idxs = [features.index(col) for col in category_features]
cat_dims = [train[col].max() + 1 for col in category_features]

X = train[features]
y = train["TOTAL_ELEC"]

# ==============================================
# Grid search over K-Fold CV
# ==============================================

N_FOLDS = 5
kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=42)

param_grid = {
    "n_d_n_a": [8, 16, 24],  # n_d and n_a are tied to the same value
    "n_steps": [3, 4, 5],
    "lambda_sparse": [1e-3, 1e-4, 1e-5],
    "gamma": [1.0, 1.3, 1.5],
    "mask_type": ["sparsemax", "entmax"],
}
param_names = list(param_grid.keys())
param_combinations = list(product(*param_grid.values()))

grid_results = []

for idx, combo in enumerate(param_combinations):
    params = dict(zip(param_names, combo))
    print(f"\nGrid {idx + 1}/{len(param_combinations)} -> {params}")

    rmse_scores = []

    for fold, (train_idx, valid_idx) in enumerate(kf.split(X)):
        print(f"  Fold {fold + 1}/{N_FOLDS}")

        X_train = X.iloc[train_idx].values
        y_train = y.iloc[train_idx].values.reshape(-1, 1)
        X_valid = X.iloc[valid_idx].values
        y_valid = y.iloc[valid_idx].values.reshape(-1, 1)

        model = TabNetRegressor(
            n_d=params["n_d_n_a"],
            n_a=params["n_d_n_a"],
            n_steps=params["n_steps"],
            lambda_sparse=params["lambda_sparse"],
            gamma=params["gamma"],
            mask_type=params["mask_type"],
            cat_idxs=cat_idxs,
            cat_dims=cat_dims,
            seed=42,
            verbose=0,
            optimizer_fn=torch.optim.AdamW,
            scheduler_fn=ReduceLROnPlateau,
            scheduler_params={
                "mode": "min",
                "factor": 0.5,
                "patience": 10,
                "min_lr": 1e-5,
                "verbose": False,
            },
        )

        model.fit(
            X_train=X_train,
            y_train=y_train,
            eval_set=[(X_valid, y_valid)],
            eval_metric=["rmse"],
            max_epochs=200,
            patience=20,
            batch_size=2048,
            virtual_batch_size=256,
        )

        y_pred = model.predict(X_valid)
        rmse_scores.append(np.sqrt(mean_squared_error(y_valid, y_pred)))

    avg_rmse = np.mean(rmse_scores)
    print(f"Grid {idx + 1} mean RMSE: {avg_rmse:.4f}")

    grid_results.append({**params, "avg_rmse": avg_rmse})

# ==============================================
# Results
# ==============================================

grid_df = pd.DataFrame(grid_results)
best_row = grid_df.loc[grid_df["avg_rmse"].idxmin()]

print("\nBest parameter combination:")
print(best_row)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
out_path = RESULTS_DIR / "tabnet_grid_results.csv"
grid_df.to_csv(out_path, index=False, encoding="utf-8-sig")
print(f"Saved grid results: {out_path}")
