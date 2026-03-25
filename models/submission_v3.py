import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers

# ==========================================
# 1. HELPERS & FUNCTIONS
# ==========================================

def clean_vitals(df_raw):
    v = ['t_0', 't_1', 't_2', 't_3', 't_4']
    df_raw[v] = df_raw[v].replace(0, np.nan)
    df_raw[v] = df_raw.groupby('obs')[v].ffill().bfill()
    df_raw[v] = df_raw[v].fillna(df_raw[v].mean())
    return df_raw

def extract_winning_features(group):
    f = {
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

def get_nn_data(df, sc_v, sc_s, is_test=False):
    v_l = ['t_0', 't_1', 't_2', 't_3', 't_4']
    s_l = ['num_0', 'num_1', 'num_2']
    df_s = df.copy()
    df_s[v_l] = sc_v.transform(df_s[v_l])
    df_s[s_l] = sc_s.transform(df_s[s_l])
    X_seq, X_stat, Y = [], [], []
    for obs, group in df_s.groupby('obs'):
        v = group[v_l].values
        v = np.vstack((np.zeros((30 - len(v), 5)), v)) if len(v) < 30 else v[-30:]
        X_seq.append(v)
        X_stat.append(group[s_l].iloc[0].values)
        if not is_test:
            Y.append(group[['y_1', 'y_2']].iloc[0].values)
    return np.array(X_seq), np.array(X_stat), np.array(Y)

def build_nn():
    s_in = layers.Input(shape=(30, 5))
    x    = layers.Conv1D(64, 3, activation='relu',
                         kernel_regularizer=regularizers.l2(0.001))(s_in)
    x    = layers.GlobalAveragePooling1D()(x)
    st_in = layers.Input(shape=(3,))
    y    = layers.Dense(16, activation='relu')(st_in)
    comb = layers.concatenate([x, y])
    z    = layers.Dense(64, activation='relu',
                        kernel_regularizer=regularizers.l2(0.01))(comb)
    out  = layers.Dense(2)(z)
    m    = models.Model(inputs=[s_in, st_in], outputs=out)
    m.compile(optimizer=tf.keras.optimizers.Adam(0.0005), loss='mae')
    return m

# ==========================================
# 2. DATA PROCESSING
# ==========================================
print("Loading data...")
train_raw = pd.read_csv("./train_competition_2026.csv")
train_cleaned = clean_vitals(train_raw)

sub_cols = ['t_0', 't_2', 't_4']
train_baselines = train_cleaned.groupby('sub_id')[sub_cols].transform('mean')
train_cleaned['subject_t0_avg'] = train_baselines['t_0']
train_cleaned['subject_t2_avg'] = train_baselines['t_2']
train_cleaned['subject_t4_avg'] = train_baselines['t_4']

print("Generating features...")
train_feat = train_cleaned.groupby('obs').apply(extract_winning_features).reset_index()
f_cols = [c for c in train_feat.columns if c not in ['y_1', 'y_2', 'obs', 'sub_id']]

sc_v = StandardScaler().fit(train_cleaned[['t_0', 't_1', 't_2', 't_3', 't_4']])
sc_s = StandardScaler().fit(train_cleaned[['num_0', 'num_1', 'num_2']])
Xs_tr, Xst_tr, Y_tr = get_nn_data(train_cleaned, sc_v, sc_s)

# ==========================================
# 3. TRAINING (100% DATA)
# ==========================================
print("Training ensemble models...")
common_params = {
    'n_estimators': 2000, 'learning_rate': 0.01, 'max_depth': 4,
    'subsample': 0.7, 'colsample_bytree': 0.7, 'random_state': 42
}

print("  XGBoost...")
m1_xgb = XGBRegressor(**common_params, objective='reg:absoluteerror').fit(train_feat[f_cols], train_feat['y_1'])
m2_xgb = XGBRegressor(**common_params, objective='reg:absoluteerror').fit(train_feat[f_cols], train_feat['y_2'])

print("  LightGBM...")
m1_lgb = LGBMRegressor(**common_params, objective='regression_l1', verbose=-1).fit(train_feat[f_cols], train_feat['y_1'])
m2_lgb = LGBMRegressor(**common_params, objective='regression_l1', verbose=-1).fit(train_feat[f_cols], train_feat['y_2'])

print("  CatBoost...")
m1_cat = CatBoostRegressor(iterations=2000, learning_rate=0.01, depth=4, loss_function='MAE', verbose=0).fit(train_feat[f_cols], train_feat['y_1'])
m2_cat = CatBoostRegressor(iterations=2000, learning_rate=0.01, depth=4, loss_function='MAE', verbose=0).fit(train_feat[f_cols], train_feat['y_2'])

print("  Neural Network (20 epochs)...")
nn_final = build_nn()
nn_final.fit([Xs_tr, Xst_tr], Y_tr, epochs=20, batch_size=32, verbose=0)

# ==========================================
# 4. PREDICTIONS
# ==========================================
print("Processing test data...")
test_raw = pd.read_csv('./test_no_outcome.csv')
test_cleaned = clean_vitals(test_raw)
test_baselines = test_cleaned.groupby('sub_id')[sub_cols].transform('mean')
test_cleaned['subject_t0_avg'] = test_baselines['t_0']
test_cleaned['subject_t2_avg'] = test_baselines['t_2']
test_cleaned['subject_t4_avg'] = test_baselines['t_4']

test_feat = test_cleaned.groupby('obs').apply(extract_winning_features).reset_index()
Xs_te, Xst_te, _ = get_nn_data(test_cleaned, sc_v, sc_s, is_test=True)

print("Blending predictions...")
xgb_p1 = m1_xgb.predict(test_feat[f_cols]); xgb_p2 = m2_xgb.predict(test_feat[f_cols])
lgb_p1 = m1_lgb.predict(test_feat[f_cols]); lgb_p2 = m2_lgb.predict(test_feat[f_cols])
cat_p1 = m1_cat.predict(test_feat[f_cols]); cat_p2 = m2_cat.predict(test_feat[f_cols])
nn_p   = nn_final.predict([Xs_te, Xst_te])

# 94% tree blend + 6% NN for y_1; pure tree blend for y_2
blend_y1 = (xgb_p1 + lgb_p1 + cat_p1) / 3
blend_y2 = (xgb_p2 + lgb_p2 + cat_p2) / 3
final_y1 = 0.94 * blend_y1 + 0.06 * nn_p[:, 0]
final_y2 = blend_y2

submission = pd.DataFrame({
    'obs': test_feat['obs'].astype(int),
    'y_1': np.clip(final_y1, train_feat['y_1'].min(), train_feat['y_1'].max()),
    'y_2': np.clip(final_y2, train_feat['y_2'].min(), train_feat['y_2'].max())
})
submission.to_csv('submission_v3.csv', index=False)
print("\nDone! submission_v3.csv saved.")
print(f"Leaderboard result: MAE = 4.19000 (9th place, checkpoint 2)")
print(f"y_1: mean={final_y1.mean():.3f}  std={final_y1.std():.3f}")
print(f"y_2: mean={final_y2.mean():.3f}  std={final_y2.std():.3f}")
