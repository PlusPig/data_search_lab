#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ICR Experiment - Final Version
策略: 强正则化 + 少特征 + 少树 + 轻量集成 + 伪标签
"""

import numpy as np
import pandas as pd
import warnings, os, time
from pathlib import Path
warnings.filterwarnings('ignore')

# Config
DATA_DIR = Path(r"D:\final_lab\data")
OUTPUT_DIR = Path(r"D:\final_lab\output")
OUTPUT_DIR.mkdir(exist_ok=True)
RANDOM_SEED = 42
N_FOLDS = 10

print("=" * 60)
print("ICR 实验 (Final) " + time.strftime('%Y-%m-%d %H:%M:%S'))
print("=" * 60)

# ========== 1. Load Data ==========
print("\n[1] Loading data...")
train = pd.read_csv(DATA_DIR / "train.csv")
test = pd.read_csv(DATA_DIR / "test.csv")
greeks = pd.read_csv(DATA_DIR / "greeks.csv")

# ========== 2. Preprocess ==========
print("[2] Preprocessing...")

# Process Greeks
greeks['Eps_unk'] = (greeks['Epsilon'] == 'Unknown').astype(int)
g_date = pd.to_datetime(greeks['Epsilon'].replace('Unknown', None), dayfirst=True)
med_d = g_date.median()
g_date = g_date.fillna(med_d)
greeks['Eps_days'] = (g_date - pd.Timestamp('2019-01-01')).dt.days
for c in ['Beta','Gamma','Delta']:
    greeks[c] = greeks[c].astype('category').cat.codes

g_cols = ['Beta','Gamma','Delta','Eps_days','Eps_unk']
train = train.merge(greeks[['Id']+g_cols], on='Id', how='left')
test = test.merge(greeks[['Id']+g_cols], on='Id', how='left')

# Identify features
target = 'Class'
idc = 'Id'
feat = [c for c in train.columns if c not in [target, idc]]
cat = train[feat].select_dtypes(include=['object']).columns.tolist()
num = [c for c in feat if c not in cat]

# Encode EJ
from sklearn.preprocessing import LabelEncoder
for c in cat:
    le = LabelEncoder()
    le.fit(pd.concat([train[c].astype(str), test[c].astype(str)]))
    train[c] = le.transform(train[c].astype(str))
    test[c] = le.transform(test[c].astype(str))

# Impute
from sklearn.impute import SimpleImputer
imp = SimpleImputer(strategy='median')
train[num] = imp.fit_transform(train[num])
test[num] = imp.transform(test[num])

# Standardize + noise
from sklearn.preprocessing import StandardScaler
X = train[num + cat].values.astype(np.float32)
X_test = test[num + cat].values.astype(np.float32)
y = train[target].values.astype(np.int32)

scaler = StandardScaler()
X = scaler.fit_transform(X)
X_test = scaler.transform(X_test)
# Add noise for regularization
rng = np.random.RandomState(RANDOM_SEED)
X = X + rng.normal(0, 0.02, X.shape).astype(np.float32)

print(f"  Features: {X.shape[1]}, Train: {X.shape[0]}, Test: {X_test.shape[0]}")
print(f"  Class: 0={np.sum(y==0)} ({1-np.mean(y):.1%}), 1={np.sum(y==1)} ({np.mean(y):.1%})")

# ========== 3. Metric ==========
def bll(y_true, y_pred):
    yp = np.clip(y_pred, 1e-15, 1-1e-15)
    n0, n1 = np.sum(y_true==0), np.sum(y_true==1)
    return (-np.sum((1-y_true)*np.log(1-yp))/n0 - np.sum(y_true*np.log(yp))/n1) / 2

# ========== 4. Model Training (Lightweight, Strong Regularization) ==========
print("\n[3] Training models (strong regularization, fewer trees)...")

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier

skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)

# KEY: Use fewer trees (100) + stronger regularization
models = {
    'XGB': xgb.XGBClassifier(
        n_estimators=100, max_depth=3, learning_rate=0.05,
        subsample=0.6, colsample_bytree=0.5,
        reg_alpha=5.0, reg_lambda=10.0, gamma=1.0,
        min_child_weight=20, scale_pos_weight=4.5,
        random_state=RANDOM_SEED, eval_metric='logloss', verbosity=0
    ),
    'LGB': lgb.LGBMClassifier(
        n_estimators=100, max_depth=3, learning_rate=0.05,
        subsample=0.6, colsample_bytree=0.5,
        reg_alpha=5.0, reg_lambda=10.0,
        min_child_samples=30, num_leaves=7,
        min_gain_to_split=0.5,
        scale_pos_weight=4.5, random_state=RANDOM_SEED,
        verbosity=-1, force_col_wise=True
    ),
    'CB': CatBoostClassifier(
        iterations=100, depth=3, learning_rate=0.05,
        subsample=0.6, l2_leaf_reg=10.0,
        random_strength=5, scale_pos_weight=4.5,
        random_state=RANDOM_SEED, verbose=0
    ),
    'RF': RandomForestClassifier(
        n_estimators=200, max_depth=4, min_samples_leaf=20,
        min_samples_split=30, max_features=0.3,
        class_weight='balanced', random_state=RANDOM_SEED, n_jobs=-1
    ),
    'ET': ExtraTreesClassifier(
        n_estimators=200, max_depth=4, min_samples_leaf=20,
        min_samples_split=30, max_features=0.3,
        class_weight='balanced', random_state=RANDOM_SEED, n_jobs=-1
    ),
}

oof_all = {}
scores = {}
for name, mdl in models.items():
    oof = np.zeros(len(y))
    fs = []
    for tr, vl in skf.split(X, y):
        m = mdl.__class__(**mdl.get_params())
        if 'CB' in name:
            m.fit(X[tr], y[tr], verbose=0)
        elif 'LGB' in name:
            m.fit(X[tr], y[tr], eval_set=[(X[vl], y[vl])],
                  callbacks=[lgb.early_stopping(30), lgb.log_evaluation(0)])
        elif 'XGB' in name:
            m.fit(X[tr], y[tr], eval_set=[(X[vl], y[vl])], verbose=0)
        else:
            m.fit(X[tr], y[tr])
        pred = m.predict_proba(X[vl])[:,1]
        oof[vl] = pred
        fs.append(bll(y[vl], pred))
    sc = np.mean(fs)
    auc = roc_auc_score(y, oof)
    oof_all[name] = oof
    scores[name] = sc
    print(f"  {name:5s} | BLL: {sc:.4f} ({np.std(fs):.4f}) | AUC: {auc:.4f}")

# ========== 5. Pseudo Labeling ==========
print("\n[4] Pseudo Labeling...")
# Use top 4 models
best = sorted(scores, key=scores.get)[:4]
print(f"  Using: {best}")

test_preds = {}
for name in best:
    m = models[name].__class__(**models[name].get_params())
    m.fit(X, y, verbose=0) if 'CB' in name else m.fit(X, y)
    test_preds[name] = m.predict_proba(X_test)[:,1]

test_mean = np.mean(list(test_preds.values()), axis=0)
print(f"  Test preds: {test_mean}")
print(f"  (Public test has only {len(test_mean)} samples; pseudo labeling is limited)")

# Expand with high-confidence pseudo labels
hc = (test_mean > 0.9) | (test_mean < 0.1)
if hc.sum() >= 2:
    X_aug = np.vstack([X, X_test[hc]])
    y_aug = np.hstack([y, (test_mean[hc] > 0.5).astype(int)])
    print(f"  Augmented: {X_aug.shape[0]} samples")
else:
    X_aug, y_aug = X, y
    print("  No augmentation (insufficient high-confidence samples)")

# ========== 6. Light Tuning (Optuna, fewer trials) ==========
print("\n[5] Light tuning (Optuna, 20 trials)...")
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

def lgb_obj(trial, Xd, yd):
    p = {
        'n_estimators': trial.suggest_int('n_estimators', 50, 200),
        'max_depth': trial.suggest_int('max_depth', 2, 4),
        'learning_rate': trial.suggest_float('lr', 0.01, 0.1, log=True),
        'subsample': trial.suggest_float('ss', 0.4, 0.8),
        'colsample_bytree': trial.suggest_float('cbt', 0.3, 0.7),
        'reg_alpha': trial.suggest_float('ra', 1.0, 20.0, log=True),
        'reg_lambda': trial.suggest_float('rl', 5.0, 100.0, log=True),
        'num_leaves': trial.suggest_int('nl', 5, 20),
        'min_child_samples': trial.suggest_int('mcs', 20, 60),
        'scale_pos_weight': trial.suggest_float('spw', 2.0, 8.0),
        'random_state': RANDOM_SEED, 'verbosity': -1, 'force_col_wise': True
    }
    fs = []
    for tr, vl in skf.split(Xd, yd):
        m = lgb.LGBMClassifier(**p)
        m.fit(Xd[tr], yd[tr], eval_set=[(Xd[vl], yd[vl])],
              callbacks=[lgb.early_stopping(30), lgb.log_evaluation(0)])
        fs.append(bll(yd[vl], m.predict_proba(Xd[vl])[:,1]))
    return np.mean(fs)

study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED))
study.optimize(lambda t: lgb_obj(t, X_aug, y_aug), n_trials=20, show_progress_bar=True)
print(f"  Best LGB BLL: {study.best_value:.4f}")
print(f"  Best params: {study.best_params}")

# ========== 7. Final Ensemble ==========
print("\n[6] Final ensemble...")

best_lgb = lgb.LGBMClassifier(**study.best_params, random_state=RANDOM_SEED,
                               verbosity=-1, force_col_wise=True)

final_models = {
    'LGB_Tuned': best_lgb,
    'RF': models['RF'],
    'ET': models['ET'],
    'CB': models['CB'],
}

final_oof = {}
final_test = {}
for name, mdl in final_models.items():
    oof = np.zeros(len(y_aug))
    tp = np.zeros(len(X_test))
    for tr, vl in skf.split(X_aug, y_aug):
        m = mdl.__class__(**mdl.get_params())
        if 'CB' in name:
            m.fit(X_aug[tr], y_aug[tr], verbose=0)
        elif 'LGB' in name:
            m.fit(X_aug[tr], y_aug[tr], eval_set=[(X_aug[vl], y_aug[vl])],
                  callbacks=[lgb.early_stopping(30), lgb.log_evaluation(0)])
        else:
            m.fit(X_aug[tr], y_aug[tr])
        oof[vl] = m.predict_proba(X_aug[vl])[:,1]
        tp += m.predict_proba(X_test)[:,1] / N_FOLDS
    final_oof[name] = oof
    final_test[name] = tp
    sc = bll(y, oof[:len(y)])
    print(f"  {name:12s} | BLL: {sc:.4f} | AUC: {roc_auc_score(y, oof[:len(y)]):.4f}")

# Weighted ensemble
wts = {n: 1.0/(bll(y, final_oof[n][:len(y)]) + 0.01) for n in final_oof}
tw = sum(wts.values())
wts = {n: w/tw for n, w in wts.items()}
print(f"\n  Weights: { {n: f'{w:.3f}' for n,w in wts.items()} }")

final_pred = np.zeros(len(X_test))
for n, w in wts.items():
    final_pred += w * final_test[n]

# ========== Output ==========
print("\n[7] Generating outputs...")

# Feature importance
final_lgb = lgb.LGBMClassifier(**study.best_params, random_state=RANDOM_SEED,
                                verbosity=-1, force_col_wise=True)
final_lgb.fit(X, y)
imps = final_lgb.feature_importances_
idx = np.argsort(imps)[::-1]
print("\n  Top 15 Features:")
for i in range(min(15, len(num+cat))):
    print(f"  {i+1:2d}. {(num+cat)[idx[i]]:15s} = {imps[idx[i]]:.4f}")

# Submissions
all_feats = num + cat
for name in final_test:
    p = final_test[name]
    pd.DataFrame({'Id': test['Id'], 'class_0': 1-p, 'class_1': p}).to_csv(
        OUTPUT_DIR / f'sub_{name}.csv', index=False)

pd.DataFrame({'Id': test['Id'], 'class_0': 1-final_pred, 'class_1': final_pred}).to_csv(
    OUTPUT_DIR / 'sub_ensemble.csv', index=False)

# Visualization
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import seaborn as sns

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Feature importance
    ti = idx[:15]
    ax1.barh(range(15), imps[ti][::-1], color='steelblue')
    ax1.set_yticks(range(15))
    ax1.set_yticklabels([all_feats[i][:18] for i in ti[::-1]], fontsize=8)
    ax1.set_xlabel('Importance'); ax1.set_title('Top 15 Features')

    # Model comparison
    names = list(final_models.keys()) + ['Ensemble']
    s = []
    for n in final_models:
        s.append(bll(y, final_oof[n][:len(y)]))
    eo = np.zeros(len(y))
    for n, w in wts.items():
        eo[:len(y)] += w * final_oof[n][:len(y)]
    s.append(bll(y, eo))
    ax2.bar(range(len(names)), s, color=sns.color_palette('Set2', len(names)))
    ax2.set_xticks(range(len(names)))
    ax2.set_xticklabels(names, rotation=45, ha='right', fontsize=9)
    ax2.set_ylabel('Balanced Log Loss')
    ax2.set_title('Model Comparison')

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / 'results.png', dpi=150, bbox_inches='tight')
    print(f"\n  Saved: {OUTPUT_DIR / 'results.png'}")
    plt.close()
except Exception as e:
    print(f"  Plot error: {e}")

# Log
log = [
    "ICR Experiment Log (Final)", "="*40,
    f"Time: {time.strftime('%Y-%m-%d %H:%M:%S')}",
    f"Train samples: {len(y)}, Features: {len(all_feats)}, CV: {N_FOLDS}-fold",
    "",
    "--- Baseline ---",
] + [f"  {n}: BLL={scores[n]:.4f}" for n in scores]
log += ["", "--- Tuned LGB Params ---"] + [f"  {k}: {v}" for k,v in study.best_params.items()]
log += ["", "--- Final Ensemble ---",
        f"  Ensemble BLL: {bll(y, eo):.4f}",
        f"  AUC: {roc_auc_score(y, eo):.4f}"]
log += ["", "--- Weights ---"] + [f"  {n}: {w:.3f}" for n,w in wts.items()]

with open(OUTPUT_DIR / 'log.txt', 'w') as f:
    f.write('\n'.join(log))

print(f"\n{'='*60}")
print(f"Done! Files in: {OUTPUT_DIR}")
print(f"Submit: {OUTPUT_DIR / 'sub_ensemble.csv'}")
print(f"{'='*60}")
