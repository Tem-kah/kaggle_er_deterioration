import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error
from sklearn.ensemble import AdaBoostRegressor
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
from scipy.optimize import minimize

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
# 2. BEST PARAMS FROM v8
# ==========================================
best_xgb = {
    'n_estimators': 1865, 'learning_rate': 0.00961074791846134,
    'max_depth': 3, 'subsample': 0.5622545824986473,
    'colsample_bytree': 0.6668431835429685, 'min_child_weight': 14,
    'reg_alpha': 0.0009361122538420789, 'reg_lambda': 0.0011172409204309678,
    'objective': 'reg:absoluteerror', 'tree_method': 'hist',
    'random_state': 42, 'verbosity': 0
}
best_lgb = {
    'n_estimators': 2860, 'learning_rate': 0.006692210542229638,
    'max_depth': 5, 'num_leaves': 74, 'subsample': 0.5613513061859494,
    'colsample_bytree': 0.6172587540804246, 'min_child_samples': 46,
    'reg_alpha': 5.412359179961935, 'reg_lambda': 2.5003399838213625,
    'objective': 'regression_l1', 'random_state': 42, 'verbose': -1
}
best_cat = {
    'iterations': 2542, 'learning_rate': 0.01534159796188629,
    'depth': 3, 'subsample': 0.6971244842695367,
    'l2_leaf_reg': 0.00010009065102174427, 'min_data_in_leaf': 4,
    'loss_function': 'MAE', 'random_seed': 42, 'verbose': 0
}

# AdaBoost with depth-5 trees — strong enough base learner to be competitive
# loss='linear' is best for regression with MAE objective
ada_params = {
    'estimator': DecisionTreeRegressor(max_depth=5),
    'n_estimators': 300,
    'learning_rate': 0.05,
    'loss': 'linear',
    'random_state': 42
}

# ==========================================
# 3. DATA PROCESSING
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
X  = train_feat[f_cols]
y1 = train_feat['y_1']
y2 = train_feat['y_2']
groups = train_feat['sub_id']

# ==========================================
# 4. OOF PREDICTIONS — 5-fold GroupKFold
#    Generates out-of-fold predictions for
#    all 4 models so we can tune blend weights
# ==========================================
print("Generating OOF predictions (5-fold GroupKFold)...")
gkf = GroupKFold(n_splits=5)

oof_xgb_y1 = np.zeros(len(X)); oof_xgb_y2 = np.zeros(len(X))
oof_lgb_y1 = np.zeros(len(X)); oof_lgb_y2 = np.zeros(len(X))
oof_cat_y1 = np.zeros(len(X)); oof_cat_y2 = np.zeros(len(X))
oof_ada_y1 = np.zeros(len(X)); oof_ada_y2 = np.zeros(len(X))

for fold, (tr_idx, val_idx) in enumerate(gkf.split(X, y1, groups)):
    print(f"  Fold {fold+1}/5...")
    Xtr, Xval = X.iloc[tr_idx], X.iloc[val_idx]
    y1tr, y1val = y1.iloc[tr_idx], y1.iloc[val_idx]
    y2tr, y2val = y2.iloc[tr_idx], y2.iloc[val_idx]

    m1x = XGBRegressor(**best_xgb).fit(Xtr, y1tr)
    m2x = XGBRegressor(**best_xgb).fit(Xtr, y2tr)
    m1l = LGBMRegressor(**best_lgb).fit(Xtr, y1tr)
    m2l = LGBMRegressor(**best_lgb).fit(Xtr, y2tr)
    m1c = CatBoostRegressor(**best_cat).fit(Xtr, y1tr)
    m2c = CatBoostRegressor(**best_cat).fit(Xtr, y2tr)
    m1a = AdaBoostRegressor(**ada_params).fit(Xtr, y1tr)
    m2a = AdaBoostRegressor(**ada_params).fit(Xtr, y2tr)

    oof_xgb_y1[val_idx] = m1x.predict(Xval)
    oof_xgb_y2[val_idx] = m2x.predict(Xval)
    oof_lgb_y1[val_idx] = m1l.predict(Xval)
    oof_lgb_y2[val_idx] = m2l.predict(Xval)
    oof_cat_y1[val_idx] = m1c.predict(Xval)
    oof_cat_y2[val_idx] = m2c.predict(Xval)
    oof_ada_y1[val_idx] = m1a.predict(Xval)
    oof_ada_y2[val_idx] = m2a.predict(Xval)

    # Per-fold MAE for each model
    for name, p1, p2 in [('XGB', oof_xgb_y1[val_idx], oof_xgb_y2[val_idx]),
                          ('LGB', oof_lgb_y1[val_idx], oof_lgb_y2[val_idx]),
                          ('CAT', oof_cat_y1[val_idx], oof_cat_y2[val_idx]),
                          ('ADA', oof_ada_y1[val_idx], oof_ada_y2[val_idx])]:
        m = (mean_absolute_error(y1val, p1) + mean_absolute_error(y2val, p2)) / 2
        print(f"    {name}: {m:.4f}")

# Full OOF MAE per model
print("\nFull OOF MAE per model:")
for name, p1, p2 in [('XGB', oof_xgb_y1, oof_xgb_y2),
                      ('LGB', oof_lgb_y1, oof_lgb_y2),
                      ('CAT', oof_cat_y1, oof_cat_y2),
                      ('ADA', oof_ada_y1, oof_ada_y2)]:
    m = (mean_absolute_error(y1, p1) + mean_absolute_error(y2, p2)) / 2
    print(f"  {name}: {m:.4f}")

equal_mae = (mean_absolute_error(y1, (oof_xgb_y1+oof_lgb_y1+oof_cat_y1+oof_ada_y1)/4) +
             mean_absolute_error(y2, (oof_xgb_y2+oof_lgb_y2+oof_cat_y2+oof_ada_y2)/4)) / 2
print(f"  Equal-weight (4 models): {equal_mae:.4f}")

# ==========================================
# 5. OPTIMIZE BLEND WEIGHTS
#    Let the data decide how much AdaBoost
#    contributes — if weight ~0, it adds nothing
# ==========================================
print("\nOptimizing blend weights...")

def blend_loss(w):
    wx, wl, wc, wa = np.abs(w)
    total = wx + wl + wc + wa
    if total < 1e-9: return 999.0
    wx, wl, wc, wa = wx/total, wl/total, wc/total, wa/total
    b1 = wx*oof_xgb_y1 + wl*oof_lgb_y1 + wc*oof_cat_y1 + wa*oof_ada_y1
    b2 = wx*oof_xgb_y2 + wl*oof_lgb_y2 + wc*oof_cat_y2 + wa*oof_ada_y2
    return (mean_absolute_error(y1, b1) + mean_absolute_error(y2, b2)) / 2

# Multiple starting points to avoid local minima
starts = [
    [0.25, 0.25, 0.25, 0.25],  # equal
    [0.40, 0.20, 0.35, 0.05],  # CAT/XGB heavy, low ADA
    [0.33, 0.33, 0.33, 0.01],  # near-zero ADA
    [0.30, 0.20, 0.40, 0.10],  # CAT dominant
    [0.25, 0.25, 0.40, 0.10],  # slight CAT bias
]
best_result = None
for start in starts:
    res = minimize(blend_loss, start, method='Nelder-Mead',
                   options={'maxiter': 10000, 'xatol': 1e-6})
    if best_result is None or res.fun < best_result.fun:
        best_result = res

raw = np.abs(best_result.x)
w_xgb, w_lgb, w_cat, w_ada = raw / raw.sum()
print(f"Optimal weights: XGB={w_xgb:.3f}  LGB={w_lgb:.3f}  CAT={w_cat:.3f}  ADA={w_ada:.3f}")

b1 = w_xgb*oof_xgb_y1 + w_lgb*oof_lgb_y1 + w_cat*oof_cat_y1 + w_ada*oof_ada_y1
b2 = w_xgb*oof_xgb_y2 + w_lgb*oof_lgb_y2 + w_cat*oof_cat_y2 + w_ada*oof_ada_y2
tuned_mae = (mean_absolute_error(y1, b1) + mean_absolute_error(y2, b2)) / 2
print(f"OOF MAE tuned weights: {tuned_mae:.4f}")
print(f"OOF MAE equal weights: {equal_mae:.4f}")

if w_ada < 0.02:
    print("  ⚠ AdaBoost weight < 2% — it is adding essentially nothing to this ensemble.")
else:
    print(f"  ✓ AdaBoost is contributing meaningfully ({w_ada:.1%} weight).")

# ==========================================
# 6. RETRAIN ON FULL DATA
# ==========================================
print("\nTraining final models on full data...")
f1_xgb = XGBRegressor(**best_xgb).fit(X, y1)
f2_xgb = XGBRegressor(**best_xgb).fit(X, y2)
f1_lgb = LGBMRegressor(**best_lgb).fit(X, y1)
f2_lgb = LGBMRegressor(**best_lgb).fit(X, y2)
f1_cat = CatBoostRegressor(**best_cat).fit(X, y1)
f2_cat = CatBoostRegressor(**best_cat).fit(X, y2)
f1_ada = AdaBoostRegressor(**ada_params).fit(X, y1)
f2_ada = AdaBoostRegressor(**ada_params).fit(X, y2)

# ==========================================
# 7. PREDICT & SUBMIT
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

p1 = (w_xgb*f1_xgb.predict(test_feat[f_cols]) +
      w_lgb*f1_lgb.predict(test_feat[f_cols]) +
      w_cat*f1_cat.predict(test_feat[f_cols]) +
      w_ada*f1_ada.predict(test_feat[f_cols]))
p2 = (w_xgb*f2_xgb.predict(test_feat[f_cols]) +
      w_lgb*f2_lgb.predict(test_feat[f_cols]) +
      w_cat*f2_cat.predict(test_feat[f_cols]) +
      w_ada*f2_ada.predict(test_feat[f_cols]))

submission = pd.DataFrame({
    'obs': test_feat['obs'].astype(int),
    'y_1': np.clip(p1, y1.min(), y1.max()),
    'y_2': np.clip(p2, y2.min(), y2.max())
})
submission.to_csv('submission_v11.csv', index=False)
print(f"\nDone! submission_v11.csv saved.")
print(f"Final weights: XGB={w_xgb:.3f} LGB={w_lgb:.3f} CAT={w_cat:.3f} ADA={w_ada:.3f}")
print(f"y_1: mean={p1.mean():.3f}  std={p1.std():.3f}")
print(f"y_2: mean={p2.mean():.3f}  std={p2.std():.3f}")
