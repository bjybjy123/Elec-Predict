# -*- coding: utf-8 -*-
"""
TabNet v4 - entmax masking and larger batches.

Same as v3, plus:
  - mask_type='entmax' instead of the default sparsemax
  - batch_size 2048 / virtual_batch_size 256 during fine-tuning
"""

# ==============================================
# Import
# ==============================================

from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import KFold

import torch
from pytorch_tabnet.pretraining import TabNetPretrainer
from pytorch_tabnet.tab_model import TabNetRegressor
from torch.optim.lr_scheduler import ReduceLROnPlateau

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SUB_DIR = ROOT / "sub"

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

# ==============================================
# K-Fold model training
# ==============================================

X = train[features]
y = train["TOTAL_ELEC"]

N_FOLDS = 5
kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=42)

models = []
cv_scores = []

rmse_list = []
mse_list = []
mae_list = []
r2_list = []

for fold, (train_idx, valid_idx) in enumerate(kf.split(X)):
    print(f"\nFold {fold + 1}/{N_FOLDS}")

    X_train = X.iloc[train_idx].values
    y_train = y.iloc[train_idx].values.reshape(-1, 1)

    X_valid = X.iloc[valid_idx].values
    y_valid = y.iloc[valid_idx].values.reshape(-1, 1)

    print("Pretraining...")
    pretrainer = TabNetPretrainer(
        cat_idxs=cat_idxs,
        cat_dims=cat_dims,
        seed=42,
        verbose=0,
    )

    pretrainer.fit(
        X_train=X_train,
        max_epochs=100,
        batch_size=512,
        virtual_batch_size=64,
    )

    print("Fine-tuning...")
    model = TabNetRegressor(
        cat_idxs=cat_idxs,
        cat_dims=cat_dims,
        seed=42,
        verbose=0,
        optimizer_fn=torch.optim.AdamW,
        scheduler_fn=ReduceLROnPlateau,
        mask_type="entmax",
        scheduler_params={
            "mode": "min",
            "factor": 0.5,
            "patience": 10,
            "min_lr": 1e-5,
            "verbose": True,
        },
    )

    model.fit(
        X_train=X_train,
        y_train=y_train,
        eval_set=[(X_valid, y_valid)],
        from_unsupervised=pretrainer,
        eval_metric=["rmse"],
        max_epochs=100,
        patience=20,
        batch_size=2048,
        virtual_batch_size=256,
    )

    y_pred = model.predict(X_valid)

    mse = mean_squared_error(y_valid, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_valid, y_pred)
    r2 = r2_score(y_valid, y_pred)

    print(f"Fold {fold + 1} metrics:")
    print(f"   RMSE: {rmse:.4f}")
    print(f"   MSE : {mse:.4f}")
    print(f"   MAE : {mae:.4f}")
    print(f"   R^2 : {r2:.4f}")

    rmse_list.append(rmse)
    mse_list.append(mse)
    mae_list.append(mae)
    r2_list.append(r2)
    models.append(model)
    cv_scores.append(model.best_cost)

# ==============================================
# Cross-validation summary
# ==============================================

print("\nMean metrics across folds:")
print(f"Mean RMSE: {np.mean(rmse_list):.4f}")
print(f"Mean MSE : {np.mean(mse_list):.4f}")
print(f"Mean MAE : {np.mean(mae_list):.4f}")
print(f"Mean R^2 : {np.mean(r2_list):.4f}")

print("\nAll folds trained.")

# ==============================================
# Test prediction (fold ensemble average)
# ==============================================

print("\nPredicting on test data...")

X_test = test[features].values
test_preds = np.zeros((test.shape[0], len(models)))

for i, model in enumerate(models):
    test_preds[:, i] = model.predict(X_test).reshape(-1)

test_pred_mean = np.mean(test_preds, axis=1)

SUB_DIR.mkdir(parents=True, exist_ok=True)
out_path = SUB_DIR / "tabnet_v4_sub.csv"
pd.Series(test_pred_mean, name="y_pred").to_csv(
    out_path, index=False, encoding="utf-8-sig"
)
print(f"Saved test predictions: {out_path}")
