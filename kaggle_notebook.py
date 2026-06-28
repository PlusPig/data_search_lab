#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ICR v6 - Calibrated Prior Blending
基于 CV 自动搜索最优先验混合比例 + 温度
"""

import numpy as np
import pandas as pd
import os, warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
import lightgbm as lgb

RANDOM_SEED = 42
N_FOLDS = 10

print("=" * 60)
print("ICR v6 - Optimal Prior Blending")
print("=" * 60)

# ========== 1. Load ==========
print("[1] Loading...")
DATA_DIR = None
for root, dirs, files in os.walk("/kaggle/input"):
    if 'train.csv' in files:
        DATA_DIR = root
        break
if DATA_DIR is None:
    raise FileNotFoundError("Add dataset first!")

train = pd.read_csv(f"{DATA_DIR}/train.csv")
test = pd.read_csv(f"{DATA_DIR}/test.csv")
greeks = pd.read_csv(f"{DATA_DIR}/greeks.csv")
print(f"  Train: {train.shape}, Test: {test.shape}")

# ========== 2. Preprocess ==========
print("[2] Preprocessing...")
for c in ['Beta', 'Gamma', 'Delta']:
    greeks[c] = greeks[c].astype('category').cat.codes
greeks['Eps_unk'] = (greeks['Epsilon'] == 'Unknown').astype(int)
g_date = pd.to_datetime(greeks['Epsilon'].replace('Unknown', None), dayfirst=True)
g_date = g_date.fillna(g_date.median())
greeks['Eps_days'] = (g_date - pd.Timestamp('2019-01-01')).dt.days

g_cols = ['Beta', 'Gamma', 'Delta', 'Eps_days', 'Eps_unk']
train = train.merge(greeks[['Id'] + g_cols], on='Id', how='left')
test = test.merge(greeks[['Id'] + g_cols], on='Id', how='left')

target = 'Class'
feat_cols = [c for c in train.columns if c not in [target, 'Id']]
cat_cols = train[feat_cols].select_dtypes(include=['object']).columns.tolist()
num_cols = [c for c in feat_cols if c not in cat_cols]

for c in cat_cols:
    le = LabelEncoder()
    le.fit(pd.concat([train[c].astype(str), test[c].astype(str)]))
    train[c] = le.transform(train[c].astype(str))
    test[c] = le.transform(test[c].astype(str))

imp = SimpleImputer(strategy='median')
train[num_cols] = imp.fit_transform(train[num_cols])
test[num_cols] = imp.transform(test[num_cols])

scaler = StandardScaler()
X_raw = scaler.fit_transform(train[num_cols + cat_cols].values.astype(np.float32))
X_test_raw = scaler.transform(test[num_cols + cat_cols].values.astype(np.float32))
y = train[target].values.astype(np.int32)

# Temporal feature selection
eps = greeks['Eps_days'].values
med_eps = np.median(eps[eps > 0])
early, late = eps <= med_eps, eps > med_eps
stable = []
for i in range(X_raw.shape[1]):
    if early.sum() > 30 and late.sum() > 30:
        c_e = np.abs(np.corrcoef(X_raw[early, i], y[early])[0, 1])
        c_l = np.abs(np.corrcoef(X_raw[late, i], y[late])[0, 1])
        if c_e > 0.01 and c_l > 0.01:
            stable.append(i)
if len(stable) < 5:
    tmp = lgb.LGBMClassifier(n_estimators=80, max_depth=2, random_state=RANDOM_SEED, verbosity=-1)
    tmp.fit(X_raw, y)
    stable = np.argsort(tmp.feature_importances_)[::-1][:12].tolist()

X = X_raw[:, stable]
X_test = X_test_raw[:, stable]
X = X + np.random.RandomState(RANDOM_SEED).normal(0, 0.05, X.shape).astype(np.float32)
print(f"  Features: {len(stable)}")

# ========== 3. Metric ==========
def bll(y_true, y_pred):
    yp = np.clip(y_pred, 1e-15, 1 - 1e-15)
    n0, n1 = np.sum(y_true == 0), np.sum(y_true == 1)
    return (-np.sum((1 - y_true) * np.log(1 - yp)) / n0 - np.sum(y_true * np.log(yp)) / n1) / 2

skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)

# ========== 4. Train ==========
print("[3] Training...")
models = {
    'LGB': lgb.LGBMClassifier(
        n_estimators=50, max_depth=2, learning_rate=0.03,
        subsample=0.5, colsample_bytree=0.4,
        reg_alpha=30.0, reg_lambda=100.0,
        min_child_samples=60, num_leaves=5,
        min_gain_to_split=3.0,
        scale_pos_weight=5.0, random_state=RANDOM_SEED,
        verbosity=-1, force_col_wise=True
    ),
    'LR': LogisticRegression(
        C=0.005, penalty='l2', solver='liblinear',
        class_weight='balanced', random_state=RANDOM_SEED
    ),
}

oof_all, test_all, scores = {}, {}, {}
for name, mdl in models.items():
    oof = np.zeros(len(y))
    tp = np.zeros(len(X_test))
    for tr, vl in skf.split(X, y):
        m = mdl.__class__(**mdl.get_params())
        if 'LGB' in name:
            m.fit(X[tr], y[tr], eval_set=[(X[vl], y[vl])],
                  callbacks=[lgb.early_stopping(15), lgb.log_evaluation(0)])
        else:
            m.fit(X[tr], y[tr])
        oof[vl] = m.predict_proba(X[vl])[:, 1]
        tp += m.predict_proba(X_test)[:, 1] / N_FOLDS
    oof_all[name] = oof
    test_all[name] = tp
    scores[name] = bll(y, oof)
    print(f"  {name}: BLL={scores[name]:.4f}, range=[{oof.min():.3f}, {oof.max():.3f}]")

# ========== 5. Optimize T + Alpha on CV ==========
print("[4] Optimizing calibration...")
from scipy.optimize import minimize

# Ensemble OOF
eo = np.mean(list(oof_all.values()), axis=0)
et = np.mean(list(test_all.values()), axis=0)

def objective(params):
    T, alpha = params[0], params[1]
    # Temperature scale
    p = np.clip(eo, 1e-15, 1 - 1e-15)
    logits = np.log(p / (1 - p))
    scaled = 1 / (1 + np.exp(-logits / max(T, 0.1)))
    # Prior blend
    blended = (1 - alpha) * scaled + alpha * 0.175
    blended = np.clip(blended, 0.01, 0.99)
    return bll(y, blended)

res = minimize(objective, [2.0, 0.3], bounds=[(0.5, 10.0), (0.0, 0.8)], method='L-BFGS-B')
T_opt, alpha_opt = res.x
print(f"  Optimal: T={T_opt:.3f}, alpha={alpha_opt:.3f}")
print(f"  CV BLL: {objective([T_opt, alpha_opt]):.4f}")

# Apply to test
p = np.clip(et, 1e-15, 1 - 1e-15)
logits = np.log(p / (1 - p))
scaled = 1 / (1 + np.exp(-logits / max(T_opt, 0.1)))
final_pred = (1 - alpha_opt) * scaled + alpha_opt * 0.175
final_pred = np.clip(final_pred, 0.01, 0.99)

print(f"  Final pred: mean={final_pred.mean():.4f}, range=[{final_pred.min():.4f}, {final_pred.max():.4f}]")

# Also try: what score would constant prediction give?
for const_p in [0.1, 0.175, 0.2, 0.3, 0.4, 0.5]:
    print(f"  Constant p={const_p:.3f} → BLL={bll(y, np.full(len(y), const_p)):.4f}")

# ========== 6. Submit ==========
print("\n[5] Saving...")
submission = pd.DataFrame({
    'Id': test['Id'],
    'class_0': 1 - final_pred,
    'class_1': final_pred,
})
submission.to_csv('/kaggle/working/submission.csv', index=False)
print(submission.to_string())
print(f"\n  mean={final_pred.mean():.4f}, std={final_pred.std():.4f}")
print("  DONE!")
