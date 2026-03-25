# Predicting Patient Deterioration in the ER

A Kaggle competition project that builds a machine learning model to predict two key vital signs (y_1 and y_2) for emergency room patients **5 minutes into the future** — giving medical staff advance warning before a patient's condition deteriorates.

**Final result: MAE 4.18590 — 9th place**

---

## The Problem

Every minute in an ER, patients are monitored with sensors tracking blood pressure, heart rate, oxygen saturation, and other vitals. The challenge: can we predict where those readings will be in 5 minutes, before a crisis actually happens?

This competition provided anonymized time-series data from ER patients — one row per minute per patient — and asked us to predict two health indicators (y_1 and y_2) measured 5 minutes after the observation window.

Evaluation metric: **Mean Absolute Error (MAE)** — lower is better.

---

## Dataset

| File | Description |
|------|-------------|
| `train_competition_2026.csv` | Training data with targets y_1 and y_2 |
| `test_no_outcome.csv` | Test data without targets |
| `sample_submission.csv` | Submission format |

**Key columns:**
- `obs` — observation window ID
- `sub_id` — patient ID
- `t_0` through `t_4` — five vital signs (likely: systolic BP, SpO2, diastolic BP, MAP, heart rate)
- `num_0`, `num_1`, `num_2` — static patient attributes (age, weight, etc.)
- `cat_0` through `cat_4` — categorical patient attributes
- `y_1`, `y_2` — target vital signs 5 minutes later

> Data files are not included in this repo due to competition terms. Download from the competition page.

---

## Results

| Version | MAE | Key Change |
|---------|-----|------------|
| v3 (baseline) | 4.19000 | XGB + LGB + CatBoost + small NN |
| v4 | 4.27000 | Rebuilt from scratch — worse |
| v5c | 4.19900 | Bi-LSTM NN + fixed epoch bug |
| v6 | 4.23811 | Target encoding on sub_id — hurt |
| v7 | 4.21231 | Raw lag features — hurt |
| **v8 (best)** | **4.18590** | **Optuna hyperparameter tuning** |
| v9 | 4.18726 | Tuned blend weights — neutral |
| v10 | 4.18595 | More CatBoost tuning — neutral |
| v11 | 4.18726 | AdaBoost added — hurt |

**Leaderboard position: 9th out of all competing teams**

---

## Model Architecture

The final model (v8) is an equal-weight ensemble of three gradient boosting models:

```
XGBoost  ──┐
LightGBM ──┼──► average ──► prediction
CatBoost ──┘
```

All three models were tuned using **Optuna** (130 trials total across 3 models) with 3-fold GroupKFold cross-validation, splitting by `sub_id` to prevent patient-level data leakage.

### Best Hyperparameters (from Optuna)

**XGBoost:**
```python
n_estimators=1865, learning_rate=0.0096, max_depth=3,
subsample=0.562, colsample_bytree=0.667, min_child_weight=14,
reg_alpha=0.00094, reg_lambda=0.00112
```

**LightGBM:**
```python
n_estimators=2860, learning_rate=0.0067, max_depth=5,
num_leaves=74, subsample=0.561, colsample_bytree=0.617,
min_child_samples=46, reg_alpha=5.41, reg_lambda=2.50
```

**CatBoost:**
```python
iterations=2542, learning_rate=0.0153, depth=3,
subsample=0.697, l2_leaf_reg=0.0001, min_data_in_leaf=4
```

---

## Feature Engineering

63 features extracted per observation window:

**Per vital sign (t_0 through t_4):**
- Last value, mean, std, last-5-minute mean
- Coefficient of variation (std / mean)
- Short-term slope (last 3 minutes)
- Long-term slope (full window)
- Momentum (short slope vs long slope)
- Percentage change, relative speed

**Patient baseline features:**
- Each patient's mean vitals across their full hospital stay
- Deviation of current reading from personal baseline (%)

**Medical interaction features:**
- Shock index proxy (t_0 / t_4) — mirrors real clinical early warning tool
- Vitals divergence (difference in slopes between t_0 and t_2)

---

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Place data files in the project root
```
train_competition_2026.csv
test_no_outcome.csv
```

### 3. Run the best model
```bash
python models/submission_v8.py
```
Outputs `submission_v8.csv` — ready to submit.

### 4. (Optional) Run the full Optuna tuning from scratch
```bash
python models/submission_v8.py  # ~2 hours runtime
```

---

## Project Structure

```
kaggle-er-deterioration/
│
├── README.md
├── requirements.txt
├── data/
│   └── .gitkeep
├── notebooks/
│   └── EDA.ipynb
├── models/
│   ├── submission_v3.py       # baseline ensemble
│   ├── submission_v8.py       # best model (Optuna tuned)
│   └── submission_v11.py      # AdaBoost experiment
└── blog/
    └── kaggle_blog.docx
```

---

## Key Learnings

1. **Feature engineering beat model complexity** — 63 hand-crafted features outperformed raw lag features and neural networks
2. **Hyperparameter tuning was the only thing that helped in checkpoint 3** — Optuna found that shallow trees (depth 3) with high regularization generalized best
3. **Ensembles reduce variance** — XGB + LGB + CatBoost each made different errors; averaging them beat any single model
4. **More features ≠ better model** — every feature addition attempt in checkpoint 3 hurt or was neutral
5. **The top teams (~MAE 2.9) were likely using Transformers** — the gap from 3rd (3.82) to 1st (2.86) suggests a qualitatively different architecture

---

## What We Would Do Differently

- Try a **Transformer model** on raw sequences from the start — the top teams' scores suggest this is the right architecture for this data
- Invest more Optuna trials in **CatBoost** early — it was the strongest model but got the fewest tuning trials
- Explore **per-patient z-score normalization** before feature extraction

---

## Tech Stack

- Python 3.13
- XGBoost, LightGBM, CatBoost
- Optuna (hyperparameter tuning)
- TensorFlow / Keras (neural network experiments)
- scikit-learn, pandas, numpy
- scipy (blend weight optimization)

---

*MSDS 600 — March 2026*
