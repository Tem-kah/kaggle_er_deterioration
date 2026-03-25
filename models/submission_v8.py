import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ==========================================
# 1. HELPERS — exact v3
# ==========================================

def clean_vitals(df_raw):
    v = ['t_0', 't_1', 't_2', 't_3', 't_4']
    df_raw[v] = df_raw[v].replace(0, np.nan)
    df_raw[v] = df_raw.groupby('obs')[v].ffill().bfill()
    df_raw[v] = df_raw[v].fillna(df_raw[v].mean())
    return df_raw

def extract_features(group):
    obs_id = group.name
    f = {
        'obs':        obs_id,
        'sub_id':     group['sub_id'].iloc[0],
        'hour':       pd.to_datetime(group['time'].iloc[-1]).hour,
        'window_len': len(group)
    }
    f['patient_baseline_t0'] = group['subject_t0_avg'].iloc[0]
    f['patient_baseline_t2'] = group['subject_t2_avg'].iloc[0]
    f['patient_baseline_t4'] = group['subject_t4_avg'].iloc[0]

    for i in range(5):
        s = group[f't_{i}']
        last, first, mean = s.iloc[-1], s.iloc[0], s.mean()
        f[f't_{i}_last']        = last
        f[f't_{i}_mean']        = mean
        f[f't_{i}_std']         = s.std()
        f[f't_{i}_last_5_mean'] = s.iloc[-5:].mean() if len(s) >= 5 else mean
        f[f't_{i}_cv']          = s.std() / (mean + 1e-6)
        f[f't_{i}_pct_change']  = (last - first) / (first + 1e-6)
        f[f't_{i}_rel_speed']   = last - mean
        slope_l = last - first
        slope_s = last - s.iloc[-3] if len(s) > 3 else slope_l
        f[f't_{i}_slope_short'] = slope_s
        f[f't_{i}_momentum']    = slope_s - (slope_l / (max(len(s), 1) / 3))

    f['shock_index_proxy'] = f['t_0_last'] / (f['t_4_last'] + 1e-6)
    f['vitals_diff']       = f['t_0_slope_short'] - f['t_2_slope_short']
    f['t0_dev_pct']        = (f['t_0_last'] - f['patient_baseline_t0']) / (f['patient_baseline_t0'] + 1e-6)
    f['t2_dev_pct']        = (f['t_2_last'] - f['patient_baseline_t2']) / (f['patient_baseline_t2'] + 1e-6)
    f['t4_dev_pct']        = (f['t_4_last'] - f['patient_baseline_t4']) / (f['patient_baseline_t4'] + 1e-6)

    for c in ['num_0', 'num_1', 'num_2', 'cat_0', 'cat_1', 'cat_2', 'cat_3', 'cat_4']:
        if c in group.columns:
            f[c] = group[c].iloc[0]

    if 'y_1' in group.columns:
        f['y_1'] = group['y_1'].iloc[0]
        f['y_2'] = group['y_2'].iloc[0]

    return pd.Series(f)

# ==========================================
# 2. DATA PROCESSING
# ==========================================
print("Loading data...")
train_raw = pd.read_csv('train_competition_2026.csv')
train_cleaned = clean_vitals(train_raw)

sub_cols = ['t_0', 't_2', 't_4']
train_baselines = train_cleaned.groupby('sub_id')[sub_cols].transform('mean')
train_cleaned['subject_t0_avg'] = train_baselines['t_0']
train_cleaned['subject_t2_avg'] = train_baselines['t_2']
train_cleaned['subject_t4_avg'] = train_baselines['t_4']

train_feat = train_cleaned.groupby('obs').apply(extract_features)
train_feat.index = range(len(train_feat))
train_feat = train_feat.sort_values('obs').reset_index(drop=True)

f_cols = [c for c in train_feat.columns if c not in ['y_1', 'y_2', 'obs', 'sub_id']]
X = train_feat[f_cols]
y1 = train_feat['y_1']
y2 = train_feat['y_2']
groups = train_feat['sub_id']

print(f"Features: {len(f_cols)}, Observations: {len(X)}")

# ==========================================
# 3. OPTUNA TUNING
#    3-fold GroupKFold — fast but honest
#    Tune XGB, LGB, CatBoost separately
#    Tune on combined (y1+y2)/2 MAE
# ==========================================
gkf = GroupKFold(n_splits=3)

def cv_mae(model_fn, params):
    maes = []
    for tr_idx, val_idx in gkf.split(X, y1, groups):
        Xtr, Xval = X.iloc[tr_idx], X.iloc[val_idx]
        m1 = model_fn(params)
        m2 = model_fn(params)
        if hasattr(m1, 'fit'):
            m1.fit(Xtr, y1.iloc[tr_idx])
            m2.fit(Xtr, y2.iloc[tr_idx])
        p1 = m1.predict(Xval)
        p2 = m2.predict(Xval)
        mae = (mean_absolute_error(y1.iloc[val_idx], p1) +
               mean_absolute_error(y2.iloc[val_idx], p2)) / 2
        maes.append(mae)
    return np.mean(maes)

# --- XGBoost ---
print("\nTuning XGBoost (50 trials)...")
def xgb_objective(trial):
    params = {
        'n_estimators':     trial.suggest_int('n_estimators', 500, 3000),
        'learning_rate':    trial.suggest_float('learning_rate', 0.005, 0.05, log=True),
        'max_depth':        trial.suggest_int('max_depth', 3, 8),
        'subsample':        trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.4, 1.0),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 20),
        'reg_alpha':        trial.suggest_float('reg_alpha', 1e-4, 10.0, log=True),
        'reg_lambda':       trial.suggest_float('reg_lambda', 1e-4, 10.0, log=True),
        'objective': 'reg:absoluteerror',
        'tree_method': 'hist',
        'random_state': 42,
        'verbosity': 0
    }
    return cv_mae(lambda p: XGBRegressor(**p), params)

xgb_study = optuna.create_study(direction='minimize')
xgb_study.optimize(xgb_objective, n_trials=50, show_progress_bar=True)
best_xgb = xgb_study.best_params
best_xgb.update({'objective': 'reg:absoluteerror', 'tree_method': 'hist',
                 'random_state': 42, 'verbosity': 0})
print(f"  Best XGB MAE: {xgb_study.best_value:.4f}")
print(f"  Best XGB params: {xgb_study.best_params}")

# --- LightGBM ---
print("\nTuning LightGBM (50 trials)...")
def lgb_objective(trial):
    params = {
        'n_estimators':     trial.suggest_int('n_estimators', 500, 3000),
        'learning_rate':    trial.suggest_float('learning_rate', 0.005, 0.05, log=True),
        'max_depth':        trial.suggest_int('max_depth', 3, 8),
        'num_leaves':       trial.suggest_int('num_leaves', 15, 127),
        'subsample':        trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.4, 1.0),
        'min_child_samples':trial.suggest_int('min_child_samples', 5, 50),
        'reg_alpha':        trial.suggest_float('reg_alpha', 1e-4, 10.0, log=True),
        'reg_lambda':       trial.suggest_float('reg_lambda', 1e-4, 10.0, log=True),
        'objective': 'regression_l1',
        'random_state': 42,
        'verbose': -1
    }
    return cv_mae(lambda p: LGBMRegressor(**p), params)

lgb_study = optuna.create_study(direction='minimize')
lgb_study.optimize(lgb_objective, n_trials=50, show_progress_bar=True)
best_lgb = lgb_study.best_params
best_lgb.update({'objective': 'regression_l1', 'random_state': 42, 'verbose': -1})
print(f"  Best LGB MAE: {lgb_study.best_value:.4f}")
print(f"  Best LGB params: {lgb_study.best_params}")

# --- CatBoost ---
print("\nTuning CatBoost (30 trials — slower)...")
def cat_objective(trial):
    params = {
        'iterations':   trial.suggest_int('iterations', 500, 3000),
        'learning_rate':trial.suggest_float('learning_rate', 0.005, 0.05, log=True),
        'depth':        trial.suggest_int('depth', 3, 8),
        'subsample':    trial.suggest_float('subsample', 0.5, 1.0),
        'l2_leaf_reg':  trial.suggest_float('l2_leaf_reg', 1e-4, 10.0, log=True),
        'min_data_in_leaf': trial.suggest_int('min_data_in_leaf', 1, 30),
        'loss_function': 'MAE',
        'random_seed': 42,
        'verbose': 0
    }
    return cv_mae(lambda p: CatBoostRegressor(**p), params)

cat_study = optuna.create_study(direction='minimize')
cat_study.optimize(cat_objective, n_trials=30, show_progress_bar=True)
best_cat = cat_study.best_params
best_cat.update({'loss_function': 'MAE', 'random_seed': 42, 'verbose': 0})
print(f"  Best CAT MAE: {cat_study.best_value:.4f}")
print(f"  Best CAT params: {cat_study.best_params}")

# ==========================================
# 4. TRAIN FINAL MODELS ON 100% DATA
# ==========================================
print("\nTraining final models on full data...")
m1_xgb = XGBRegressor(**best_xgb).fit(X, y1)
m2_xgb = XGBRegressor(**best_xgb).fit(X, y2)
m1_lgb = LGBMRegressor(**best_lgb).fit(X, y1)
m2_lgb = LGBMRegressor(**best_lgb).fit(X, y2)
m1_cat = CatBoostRegressor(**best_cat).fit(X, y1)
m2_cat = CatBoostRegressor(**best_cat).fit(X, y2)

# ==========================================
# 5. PROCESS TEST & PREDICT
# ==========================================
print("Processing test data...")
test_raw = pd.read_csv('test_no_outcome.csv')
test_cleaned = clean_vitals(test_raw)
test_baselines = test_cleaned.groupby('sub_id')[sub_cols].transform('mean')
test_cleaned['subject_t0_avg'] = test_baselines['t_0']
test_cleaned['subject_t2_avg'] = test_baselines['t_2']
test_cleaned['subject_t4_avg'] = test_baselines['t_4']

test_feat = test_cleaned.groupby('obs').apply(extract_features)
test_feat.index = range(len(test_feat))
test_feat = test_feat.sort_values('obs').reset_index(drop=True)

p1 = (m1_xgb.predict(test_feat[f_cols]) +
      m1_lgb.predict(test_feat[f_cols]) +
      m1_cat.predict(test_feat[f_cols])) / 3
p2 = (m2_xgb.predict(test_feat[f_cols]) +
      m2_lgb.predict(test_feat[f_cols]) +
      m2_cat.predict(test_feat[f_cols])) / 3

submission = pd.DataFrame({
    'obs': test_feat['obs'].astype(int),
    'y_1': np.clip(p1, y1.min(), y1.max()),
    'y_2': np.clip(p2, y2.min(), y2.max())
})
submission.to_csv('submission_v8.csv', index=False)
print(f"\nDone! submission_v8.csv saved.")
print(f"y_1: mean={p1.mean():.3f}  std={p1.std():.3f}")
print(f"y_2: mean={p2.mean():.3f}  std={p2.std():.3f}")

# Print best params for reference
print("\n=== BEST PARAMS (save these) ===")
print(f"XGB: {xgb_study.best_params}")
print(f"LGB: {lgb_study.best_params}")
print(f"CAT: {cat_study.best_params}")
