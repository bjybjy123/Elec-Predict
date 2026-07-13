# Elec_Predict

Predicting monthly electricity consumption of Korean commercial districts with
[TabNet](https://arxiv.org/abs/1908.07442).

Given the building stock and facility mix of a commercial district (how many
buildings, how many retail / medical / lodging / sports facilities, and so on)
together with its gas consumption, the model predicts `TOTAL_ELEC` — that
district's electricity consumption for the month.

## Repository layout

```
code/       training scripts (v1 -> v5, plus the grid search)
data/       input CSVs — not tracked, see "Data" below
info/       dataset documentation (PDF, Korean)
sub/        test predictions, written by the scripts
results/    grid search results, written by the grid script
```

## Data

The CSVs are not committed. Place them under `data/` before running anything:

| File | Required | Description |
| --- | --- | --- |
| `TRAIN_DATA.csv` | yes | Training set, cp949-encoded, includes `TOTAL_ELEC` |
| `TEST_DATA.csv` | yes | Test set, cp949-encoded, no target column |
| `train_utf8.csv`, `test_utf8.csv` | no | UTF-8 re-encodings of the two files above, identical content |
| `EXTERNAL.csv`, `TRAIN_EXTERNAL.csv` | no | Supplementary districts; `TRAIN_EXTERNAL` is `TRAIN_DATA` plus `EXTERNAL` |
| `table_TRAIN_FM.csv`, `train.csv`, `test.csv` | no | Derived feature tables produced by the SAS side of the project |

Only `TRAIN_DATA.csv` and `TEST_DATA.csv` are read by the scripts in `code/`.

Both files cover 2022-07 through 2024-10 and are a random row-wise holdout, so
the same districts and months appear in both. Training has 26,099 rows across
1,166 districts; test has 6,525 rows.

### Schema

| Column | Meaning |
| --- | --- |
| `DATA_YM` | Year and month, `YYYYMM` |
| `AREA_ID`, `AREA_NM` | Commercial district code and name |
| `DIST_CD`, `DIST_NM` | Administrative district code and name |
| `TOTAL_BIDG` | Number of buildings |
| `FAC_NEIGH_1`, `FAC_NEIGH_2` | Class 1 / class 2 neighbourhood living facilities |
| `FAC_CULT_MTG` | Cultural and assembly facilities |
| `FAC_RELG` | Religious facilities |
| `FAC_RETAIL` | Retail facilities |
| `FAC_MEDI` | Medical facilities |
| `FAC_YOSE` | Child and elderly welfare facilities |
| `FAC_TRAIN` | Training facilities |
| `FAC_SPORT` | Sports facilities |
| `FAC_STAY` | Lodging facilities |
| `FAC_LEISURE` | Leisure and entertainment facilities |
| `TOTAL_GAS`, `CMRC_GAS` | Total / commercial gas consumption |
| `TOTAL_ELEC` | **Target** — total electricity consumption |

Field definitions are documented in `info/데이터 소개.pdf`, and the
supplementary districts in `info/외부데이터_설명.pdf`.

## Setup

```bash
pip install -r requirements.txt
```

A CUDA-capable GPU is optional; `pytorch-tabnet` falls back to CPU.

## Running

Each script is standalone and resolves `data/` relative to its own location, so
it can be run from anywhere:

```bash
python code/tabnet_v5.py
```

Every script trains 5-fold cross validation and prints per-fold and mean RMSE,
MSE, MAE and R². From v2 onwards the fold models are also ensembled by averaging
to predict the test set, written to `sub/tabnet_v<N>_sub.csv`.

## Model progression

The scripts are the experiment history, in order. Each one builds on the
previous, changing one thing at a time.

| Script | Change from previous |
| --- | --- |
| `tabnet_v1.py` | Baseline. Unsupervised pretraining, then fine-tuning with default TabNet hyperparameters. Cross validation only. |
| `tabnet_v2.py` | Adds `DATA_M` (month) as a categorical feature, and test prediction. |
| `tabnet_v3.py` | Adds a `ReduceLROnPlateau` scheduler; raises early-stopping patience to 20. |
| `tabnet_v4.py` | Switches masking to `entmax`; raises batch size to 2048. |
| `tabnet_grid_v1.py` | Grid search over `n_d`/`n_a`, `n_steps`, `lambda_sparse`, `gamma` and `mask_type` — 162 combinations, 5 folds each. |
| `tabnet_v5.py` | Final model: the grid's best combination (`n_d=n_a=24`, `n_steps=5`, `lambda_sparse=1e-5`, `gamma=1.0`, `entmax`), trained without pretraining. |

## Results

Mean over 5-fold cross validation, `random_state=42`. Lower RMSE/MSE/MAE is
better, higher R² is better.

| Script | RMSE | MSE | MAE | R² | Runtime |
| --- | ---: | ---: | ---: | ---: | ---: |
| `tabnet_v1.py` | 416.92 | 174,284 | 232.36 | 0.9586 | 47m03s |
| `tabnet_v2.py` | 403.82 | 165,561 | 216.23 | 0.9603 | 16m25s |
| `tabnet_v3.py` | 380.23 | 149,124 | 195.54 | 0.9641 | 35m21s |
| `tabnet_v4.py` | 341.13 | 119,596 | 179.76 | 0.9712 | 48m40s |
| **`tabnet_v5.py`** | **273.64** | **76,184** | **125.75** | **0.9817** | 21m33s |

Every step improved on the one before it, and the tuned v5 cuts baseline RMSE by
34%. For scale, the training target `TOTAL_ELEC` has a mean of about 1,460, so
v5's mean absolute error of 125.75 is roughly 9% of the average consumption.

Measured on an RTX 4060 (torch 2.5.1+cu121, pytorch-tabnet 4.1.0, Python 3.9).
Runtimes are wall clock for the whole 5-fold script; they do not track model
quality, because early stopping ends each fold at a different epoch. v5 is fast
despite a larger network because it skips the 100-epoch pretraining stage.

v5's test predictions average 1,468 against a training target mean of 1,460, and
contain no negative values.

Note that v2 and v3 produce bit-for-bit identical results on folds 2 and 4. The
two scripts build the same feature matrix — `'01'..'12'` and `1..12` label-encode
to the same 0–11 — so the only difference is the scheduler, and on those folds
`ReduceLROnPlateau` never fired before early stopping.

### Reproducing the grid search

`tabnet_v5.py` has the winning combination hard-coded, so the grid only needs
rerunning if the data changes. It is expensive: 162 combinations × 5 folds = 810
model fits. At the ~258 s per fit measured for v5 on an RTX 4060, that is roughly
**58 hours**.

## Notes

All categorical columns are label-encoded with a `LabelEncoder` kept per column,
fitted on train and reused on test, so the two share a mapping. This means a
category present only in the test set would raise at `transform` time; it does
not occur with the current split.
