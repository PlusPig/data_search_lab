#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ICR - Identifying Age-Related Conditions
Kaggle Competition: https://www.kaggle.com/competitions/icr-identify-age-related-conditions
实验完整流程: 数据预处理 → 特征工程 → 模型训练 → 伪标签 → 调参 → 集成 → 提交
"""

import numpy as np
import pandas as pd
import warnings
import os
import time
import gc
from pathlib import Path

warnings.filterwarnings('ignore')

# ============================================================
# 0. 配置
# ============================================================
DATA_DIR = Path(r"D:\final_lab\data")
OUTPUT_DIR = Path(r"D:\final_lab\output")
OUTPUT_DIR.mkdir(exist_ok=True)

RANDOM_SEED = 42
N_FOLDS = 10
N_TRIALS_OPTUNA = 50
np.random.seed(RANDOM_SEED)

print("=" * 70)
print("ICR 实验开始")
print(f"时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 70)

# ============================================================
# 1. 数据加载
# ============================================================
print("\n[1/8] 数据加载...")

train = pd.read_csv(DATA_DIR / "train.csv")
test = pd.read_csv(DATA_DIR / "test.csv")
greeks = pd.read_csv(DATA_DIR / "greeks.csv")
sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv")

print(f"  Train: {train.shape}")
print(f"  Test (public): {test.shape}")
print(f"  Greeks: {greeks.shape}")

# ============================================================
# 2. 数据预处理 & 特征工程
# ============================================================
print("\n[2/8] 数据预处理 & 特征工程...")

# --- 2a. 合并 greeks 数据 ---
# Alpha 完美对应 Class，不用作特征（避免泄漏）
# Beta, Gamma, Delta, Epsilon 可作为特征
# 处理 Epsilon: 有 "Unknown" 值，创建标记 + 天数特征
greeks['Epsilon_unknown'] = (greeks['Epsilon'] == 'Unknown').astype(int)
greeks['Epsilon_parsed'] = pd.to_datetime(greeks['Epsilon'].replace('Unknown', None), dayfirst=True)
ref_date = pd.Timestamp('2019-01-01')
# 对于 Unknown 的日期，用训练集中位数填充
median_date = greeks.loc[greeks['Epsilon_unknown'] == 0, 'Epsilon_parsed'].median()
greeks.loc[greeks['Epsilon_unknown'] == 1, 'Epsilon_parsed'] = median_date
greeks['Epsilon_days'] = (greeks['Epsilon_parsed'] - ref_date).dt.days
greeks.drop('Epsilon_parsed', axis=1, inplace=True)

# 编码类别特征
for col in ['Beta', 'Gamma', 'Delta']:
    greeks[col] = greeks[col].astype('category').cat.codes

train = train.merge(greeks[['Id', 'Beta', 'Gamma', 'Delta', 'Epsilon_days', 'Epsilon_unknown']], on='Id', how='left')
test = test.merge(greeks[['Id', 'Beta', 'Gamma', 'Delta', 'Epsilon_days', 'Epsilon_unknown']], on='Id', how='left')

# --- 2b. 识别特征列 ---
target_col = 'Class'
id_col = 'Id'
feature_cols = [c for c in train.columns if c not in [target_col, id_col]]

# 找出 EJ 列（字符串类型）
cat_cols = train[feature_cols].select_dtypes(include=['object']).columns.tolist()
num_cols = [c for c in feature_cols if c not in cat_cols]

print(f"  数值特征: {len(num_cols)}")
print(f"  类别特征: {len(cat_cols)} -> {cat_cols}")
print(f"  总特征数: {len(feature_cols)}")

# --- 2c. 处理 EJ 类别特征 ---
# 使用 Label Encoding
from sklearn.preprocessing import LabelEncoder

for col in cat_cols:
    le = LabelEncoder()
    # 合并 train 和 test 的类别进行编码
    all_vals = pd.concat([train[col].astype(str), test[col].astype(str)], axis=0)
    le.fit(all_vals)
    train[col] = le.transform(train[col].astype(str))
    test[col] = le.transform(test[col].astype(str))

# --- 2d. 处理缺失值 ---
# 使用中位数填充数值特征
from sklearn.impute import SimpleImputer

imputer = SimpleImputer(strategy='median')
train[num_cols] = imputer.fit_transform(train[num_cols])
test[num_cols] = imputer.transform(test[num_cols])

# --- 2e. 特征工程: 交互特征 ---
# 使用统计量（偏度、峰度等）创建新特征
print("  创建交互特征...")

# 基于训练数据计算特征交互
train_feat = train[num_cols].copy()
test_feat = test[num_cols].copy()

# 1) 统计特征
for df_feat, df_orig in [(train_feat, train), (test_feat, test)]:
    feat_arr = df_orig[num_cols].values
    df_feat['feat_mean'] = np.mean(feat_arr, axis=1)
    df_feat['feat_std'] = np.std(feat_arr, axis=1)
    df_feat['feat_skew'] = pd.DataFrame(feat_arr).skew(axis=1).values
    df_feat['feat_kurt'] = pd.DataFrame(feat_arr).kurtosis(axis=1).values
    df_feat['feat_min'] = np.min(feat_arr, axis=1)
    df_feat['feat_max'] = np.max(feat_arr, axis=1)
    df_feat['feat_range'] = df_feat['feat_max'] - df_feat['feat_min']
    df_feat['feat_nzero'] = np.count_nonzero(feat_arr, axis=1)

# 2) 基于相关系数创建 Top 特征的交互
# 计算与 target 的相关性
corr_with_target = train[num_cols].apply(lambda x: np.corrcoef(x, train[target_col])[0, 1])
corr_with_target = corr_with_target.abs().sort_values(ascending=False)
top_features = corr_with_target.head(15).index.tolist()
print(f"  Top 15 相关特征: {top_features[:5]}...")

# 创建 top 特征的两两交互（乘法 + 除法）
for i, f1 in enumerate(top_features[:10]):
    for f2 in top_features[i+1:10]:
        train_feat[f'{f1}_x_{f2}'] = train[f1].values * train[f2].values
        test_feat[f'{f1}_x_{f2}'] = test[f1].values * test[f2].values

# 3) 多项式特征 (degree=2, 仅对 top 特征)
from sklearn.preprocessing import PolynomialFeatures
poly = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
top_feat_train = train[top_features[:10]].values
top_feat_test = test[top_features[:10]].values
poly_names = [f'poly_{i}' for i in range(55)]  # C(10,2) + 10 = 55
poly_train = pd.DataFrame(poly.fit_transform(top_feat_train), index=train.index)
poly_test = pd.DataFrame(poly.transform(top_feat_test), index=test.index)
# 只保留交互项（去掉原始特征，因为已经有了）
poly_cols_to_add = poly_train.columns[10:]  # 最后45个是交互项
poly_train.columns = [f'poly_{i}' for i in range(poly_train.shape[1])]
poly_test.columns = [f'poly_{i}' for i in range(poly_test.shape[1])]

# 合并: 原始特征 + 统计特征 + 交互特征 + 多项式特征
# 注意: train_feat 已经包含了 num_cols 的副本, 我们需要去重
stats_cols = ['feat_mean', 'feat_std', 'feat_skew', 'feat_kurt', 'feat_min', 'feat_max', 'feat_range', 'feat_nzero']
interact_cols = [c for c in train_feat.columns if '_x_' in c]
poly_interact_cols = [f'poly_{i}' for i in range(10, poly_train.shape[1])]

train_feat_final = pd.concat([
    train[num_cols + cat_cols],  # 原始特征
    train_feat[stats_cols + interact_cols],  # 统计 + 交互
    poly_train.iloc[:, 10:].set_axis(poly_interact_cols, axis=1),  # 多项式交互
], axis=1)
test_feat_final = pd.concat([
    test[num_cols + cat_cols],
    test_feat[stats_cols + interact_cols],
    poly_test.iloc[:, 10:].set_axis(poly_interact_cols, axis=1),
], axis=1)

# --- 2f. 特征选择: 移除低方差和高相关特征 ---
print(f"  特征选择前: {train_feat_final.shape[1]}")

# 移除方差极低的特征
from sklearn.feature_selection import VarianceThreshold
selector = VarianceThreshold(threshold=0.0001)
train_feat_arr = selector.fit_transform(train_feat_final)
test_feat_arr = selector.transform(test_feat_final)
selected_idx = selector.get_support()
selected_cols = train_feat_final.columns[selected_idx].tolist()
print(f"  低方差过滤后: {len(selected_cols)}")

# 移除高度相关的特征 (>0.98)
corr_matrix = pd.DataFrame(train_feat_arr, columns=selected_cols).corr().abs()
upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
to_drop = [col for col in upper_tri.columns if any(upper_tri[col] > 0.98)]
final_cols = [c for c in selected_cols if c not in to_drop]
print(f"  去相关后: {len(final_cols)}")

train_feat = pd.DataFrame(train_feat_arr, columns=selected_cols)[final_cols]
test_feat = pd.DataFrame(test_feat_arr, columns=selected_cols)[final_cols]

X = train_feat.values.astype(np.float32)
y = train[target_col].values
X_test = test_feat.values.astype(np.float32)

print(f"\n  最终训练集: X={X.shape}, y={y.shape}")
print(f"  类别分布: 0={np.sum(y==0)} ({np.mean(y==0):.1%}), 1={np.sum(y==1)} ({np.mean(y==1):.1%})")

# ============================================================
# 3. 定义评估指标
# ============================================================
print("\n[3/8] 定义评估指标 (Balanced Log Loss)...")

def balanced_log_loss(y_true, y_pred):
    """Balanced Log Loss - 竞赛官方指标"""
    y_pred = np.clip(y_pred, 1e-15, 1 - 1e-15)
    n0 = np.sum(y_true == 0)
    n1 = np.sum(y_true == 1)
    loss0 = -np.sum((1 - y_true) * np.log(1 - y_pred)) / n0
    loss1 = -np.sum(y_true * np.log(y_pred)) / n1
    return (loss0 + loss1) / 2

def log_loss_score(y_true, y_pred):
    """Standard log loss for comparison"""
    from sklearn.metrics import log_loss
    return log_loss(y_true, np.column_stack([1-y_pred, y_pred]))

# ============================================================
# 4. Baseline 模型训练 (10-Fold CV)
# ============================================================
print("\n[4/8] Baseline 模型训练 (10-Fold CV)...")

from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier

skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)

def cv_evaluate(model, name, X_data, y_data):
    """执行 10-Fold CV 并返回 OOF 预测和分数"""
    oof_preds = np.zeros(len(y_data))
    fold_scores = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X_data, y_data)):
        X_tr, X_val = X_data[train_idx], X_data[val_idx]
        y_tr, y_val = y_data[train_idx], y_data[val_idx]

        if name == 'CatBoost':
            m = model.__class__(**model.get_params())
            m.fit(X_tr, y_tr, verbose=0)
        elif name in ['XGBoost', 'LightGBM']:
            m = model.__class__(**model.get_params())
            if name == 'XGBoost':
                m.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=0)
            else:
                m.fit(X_tr, y_tr, eval_set=[(X_val, y_val)],
                      callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)])
        else:
            m = model.__class__(**model.get_params())
            m.fit(X_tr, y_tr)

        y_pred = m.predict_proba(X_val)[:, 1]
        oof_preds[val_idx] = y_pred
        fold_scores.append(balanced_log_loss(y_val, y_pred))

    avg_score = np.mean(fold_scores)
    auc = roc_auc_score(y_data, oof_preds)
    print(f"  {name:20s} | BLL: {avg_score:.6f} (±{np.std(fold_scores):.6f}) | AUC: {auc:.6f}")
    return oof_preds, avg_score

# Baseline 模型定义
baseline_models = {
    'XGBoost': xgb.XGBClassifier(
        n_estimators=500, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0,
        scale_pos_weight=4.5, random_state=RANDOM_SEED,
        eval_metric='logloss', use_label_encoder=False
    ),
    'LightGBM': lgb.LGBMClassifier(
        n_estimators=500, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0,
        scale_pos_weight=4.5, random_state=RANDOM_SEED,
        verbosity=-1
    ),
    'CatBoost': CatBoostClassifier(
        iterations=500, depth=4, learning_rate=0.05,
        subsample=0.8, l2_leaf_reg=3.0,
        scale_pos_weight=4.5, random_state=RANDOM_SEED,
        verbose=0
    ),
    'RandomForest': RandomForestClassifier(
        n_estimators=500, max_depth=8, min_samples_leaf=5,
        class_weight='balanced', random_state=RANDOM_SEED, n_jobs=-1
    ),
    'ExtraTrees': ExtraTreesClassifier(
        n_estimators=500, max_depth=8, min_samples_leaf=5,
        class_weight='balanced', random_state=RANDOM_SEED, n_jobs=-1
    ),
}

oof_results = {}
for name, model in baseline_models.items():
    oof, score = cv_evaluate(model, name, X, y)
    oof_results[name] = {'oof': oof, 'score': score}

# ============================================================
# 5. Pseudo Labeling
# ============================================================
print("\n[5/8] Pseudo Labeling 伪标签迭代...")

# 使用所有模型对测试集预测
test_preds = {}
for name, model in baseline_models.items():
    model.fit(X, y, verbose=0) if name == 'CatBoost' else model.fit(X, y)
    test_preds[name] = model.predict_proba(X_test)[:, 1]

# 取所有模型预测的均值
test_mean_pred = np.mean(list(test_preds.values()), axis=0)

# 高置信度阈值选择
high_conf_mask = (test_mean_pred > 0.95) | (test_mean_pred < 0.05)
pseudo_labels = (test_mean_pred > 0.5).astype(int)

print(f"  高置信度样本: {high_conf_mask.sum()} / {len(test_mean_pred)}")
print(f"  伪标签分布: 0={np.sum(pseudo_labels==0)}, 1={np.sum(pseudo_labels==1)}")

# 注意: 公开测试集只有5条，实际隐藏测试集有 ~400 条
# 这里在仅有的5条上进行伪标签演示（实际效果需通过 Kaggle 提交验证）
train_with_pl = {
    'original': (X, y),
}
# 将伪标签样本加入训练集
if high_conf_mask.sum() >= 2:
    X_pseudo = X_test[high_conf_mask]
    y_pseudo = pseudo_labels[high_conf_mask]
    X_aug = np.vstack([X, X_pseudo])
    y_aug = np.hstack([y, y_pseudo])
    train_with_pl['augmented'] = (X_aug, y_aug)
    print(f"  扩充后训练集: {X_aug.shape[0]} 样本")
else:
    print("  警告: 公开测试集太小，伪标签效果有限。实际效果需在隐藏测试集上验证。")
    train_with_pl['augmented'] = (X, y)

# ============================================================
# 6. 超参数调优 (Optuna)
# ============================================================
print("\n[6/8] 超参数调优 (Optuna)...")

import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

def objective_xgb(trial, X_data, y_data):
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 200, 800),
        'max_depth': trial.suggest_int('max_depth', 2, 6),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.15, log=True),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-4, 10.0, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-4, 10.0, log=True),
        'scale_pos_weight': trial.suggest_float('scale_pos_weight', 2.0, 8.0),
        'random_state': RANDOM_SEED,
        'eval_metric': 'logloss',
        'use_label_encoder': False,
        'verbosity': 0,
    }
    scores = []
    for fold, (tr_idx, val_idx) in enumerate(skf.split(X_data, y_data)):
        m = xgb.XGBClassifier(**params)
        m.fit(X_data[tr_idx], y_data[tr_idx], eval_set=[(X_data[val_idx], y_data[val_idx])], verbose=0)
        pred = m.predict_proba(X_data[val_idx])[:, 1]
        scores.append(balanced_log_loss(y_data[val_idx], pred))
    return np.mean(scores)

def objective_lgb(trial, X_data, y_data):
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 200, 800),
        'max_depth': trial.suggest_int('max_depth', 2, 6),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.15, log=True),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-4, 10.0, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-4, 10.0, log=True),
        'num_leaves': trial.suggest_int('num_leaves', 7, 63),
        'min_child_samples': trial.suggest_int('min_child_samples', 5, 30),
        'scale_pos_weight': trial.suggest_float('scale_pos_weight', 2.0, 8.0),
        'random_state': RANDOM_SEED,
        'verbosity': -1,
        'force_col_wise': True,
    }
    scores = []
    for fold, (tr_idx, val_idx) in enumerate(skf.split(X_data, y_data)):
        m = lgb.LGBMClassifier(**params)
        m.fit(X_data[tr_idx], y_data[tr_idx],
              eval_set=[(X_data[val_idx], y_data[val_idx])],
              callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)])
        pred = m.predict_proba(X_data[val_idx])[:, 1]
        scores.append(balanced_log_loss(y_data[val_idx], pred))
    return np.mean(scores)

print("  调优 XGBoost...")
study_xgb = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED))
study_xgb.optimize(lambda trial: objective_xgb(trial, X, y), n_trials=N_TRIALS_OPTUNA, show_progress_bar=True)
print(f"  XGBoost 最优 BLL: {study_xgb.best_value:.6f}")
print(f"  XGBoost 最优参数: {study_xgb.best_params}")

print("  调优 LightGBM...")
study_lgb = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED))
study_lgb.optimize(lambda trial: objective_lgb(trial, X, y), n_trials=N_TRIALS_OPTUNA, show_progress_bar=True)
print(f"  LightGBM 最优 BLL: {study_lgb.best_value:.6f}")
print(f"  LightGBM 最优参数: {study_lgb.best_params}")

# ============================================================
# 7. 优化后模型训练 & 集成
# ============================================================
print("\n[7/8] 优化后模型训练 & 集成...")

# 优化后的模型
opt_xgb = xgb.XGBClassifier(
    **study_xgb.best_params,
    random_state=RANDOM_SEED, eval_metric='logloss',
    use_label_encoder=False, verbosity=0
)
opt_lgb = lgb.LGBMClassifier(
    **study_lgb.best_params,
    random_state=RANDOM_SEED, verbosity=-1, force_col_wise=True
)

# CatBoost 保持固定参数（Optuna 调参太慢）
opt_cb = CatBoostClassifier(
    iterations=500, depth=4, learning_rate=0.04,
    subsample=0.8, l2_leaf_reg=3.0,
    scale_pos_weight=4.0, random_state=RANDOM_SEED, verbose=0
)

rf = RandomForestClassifier(
    n_estimators=500, max_depth=6, min_samples_leaf=3,
    class_weight='balanced', random_state=RANDOM_SEED, n_jobs=-1
)

# --- 带伪标签的训练 ---
X_aug, y_aug = train_with_pl['augmented']
print(f"  使用 {'扩充后' if X_aug.shape[0] > X.shape[0] else '原始'} 训练集: {X_aug.shape[0]} 样本")

opt_models = {
    'XGBoost_Opt': opt_xgb,
    'LightGBM_Opt': opt_lgb,
    'CatBoost_Opt': opt_cb,
    'RandomForest': rf,
}

final_oof = {}
final_test_preds = {}

for name, model in opt_models.items():
    print(f"  训练 {name}...")
    oof_preds = np.zeros(len(y_aug))
    test_pred = np.zeros(len(X_test))

    for fold, (tr_idx, val_idx) in enumerate(skf.split(X_aug, y_aug)):
        X_tr, X_val = X_aug[tr_idx], X_aug[val_idx]
        y_tr, y_val = y_aug[tr_idx], y_aug[val_idx]

        if 'CatBoost' in name:
            m = model.__class__(**model.get_params())
            m.fit(X_tr, y_tr, verbose=0)
        elif 'LightGBM' in name:
            m = model.__class__(**model.get_params())
            m.fit(X_tr, y_tr, eval_set=[(X_val, y_val)],
                  callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)])
        elif 'XGBoost' in name:
            m = model.__class__(**model.get_params())
            m.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=0)
        else:
            m = model.__class__(**model.get_params())
            m.fit(X_tr, y_tr)

        pred = m.predict_proba(X_val)[:, 1]
        oof_preds[val_idx] = pred
        test_pred += m.predict_proba(X_test)[:, 1] / N_FOLDS

    score = balanced_log_loss(y_aug, oof_preds)
    auc = roc_auc_score(y_aug, oof_preds)
    print(f"    BLL: {score:.6f} | AUC: {auc:.6f}")
    final_oof[name] = oof_preds
    final_test_preds[name] = test_pred

# --- 集成策略 ---
# 1) 简单平均
ensemble_avg = np.mean(list(final_test_preds.values()), axis=0)

# 2) 加权平均（根据 CV 得分加权）
weights = {}
for name in final_test_preds:
    preds = final_oof[name]
    score = balanced_log_loss(y, preds[:len(y)])  # 只用原始训练集的 OOF
    weight = 1.0 / (score + 1e-6)
    weights[name] = weight

total_w = sum(weights.values())
ensemble_weighted = np.zeros(len(X_test))
for name, w in weights.items():
    ensemble_weighted += (w / total_w) * final_test_preds[name]

print(f"\n  集成权重: { {k: f'{v/total_w:.3f}' for k, v in weights.items()} }")

# ============================================================
# 8. 特征重要性分析与可视化
# ============================================================
print("\n[8/8] 特征重要性分析...")

# 训练最终 LightGBM 模型（带特征名）
final_lgb = lgb.LGBMClassifier(**study_lgb.best_params, random_state=RANDOM_SEED, verbosity=-1)
final_lgb.fit(X, y)
importances = final_lgb.feature_importances_
indices = np.argsort(importances)[::-1]

print("\n  Top 20 重要特征:")
for i in range(min(20, len(final_cols))):
    idx = indices[i]
    feat_name = final_cols[idx]
    print(f"  {i+1:2d}. {feat_name:30s} = {importances[idx]:.4f}")

# 可视化
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import seaborn as sns

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    # 1) Top 20 特征重要性
    ax = axes[0, 0]
    top_n = 20
    top_idx = indices[:top_n]
    ax.barh(range(top_n), importances[top_idx][::-1])
    ax.set_yticks(range(top_n))
    ax.set_yticklabels([final_cols[i][:20] for i in top_idx[::-1]], fontsize=8)
    ax.set_xlabel('Importance')
    ax.set_title('Top 20 Feature Importances (LightGBM)')

    # 2) 模型 CV 对比
    ax = axes[0, 1]
    model_names = list(oof_results.keys())
    model_scores = [v['score'] for v in oof_results.values()]
    bars = ax.bar(range(len(model_names)), model_scores, color=sns.color_palette('Set2'))
    ax.set_xticks(range(len(model_names)))
    ax.set_xticklabels(model_names, rotation=45, ha='right')
    ax.set_ylabel('Balanced Log Loss (CV)')
    ax.set_title('Baseline Model Comparison (10-Fold CV)')
    for bar, score in zip(bars, model_scores):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                f'{score:.4f}', ha='center', fontsize=9)

    # 3) 优化模型对比
    ax = axes[1, 0]
    opt_names = list(final_test_preds.keys()) + ['Ensemble_Avg', 'Ensemble_Wtd']
    opt_scores = []
    for name in final_test_preds:
        if name in final_oof:
            opt_scores.append(balanced_log_loss(y, final_oof[name][:len(y)]))
        else:
            opt_scores.append(0)
    # Ensemble scores on original training oof
    # Use simple models to calculate ensemble CV
    ens_avg_oof = np.mean([final_oof[n] for n in final_oof], axis=0)
    ens_wtd_oof = np.zeros(len(y))
    tw = sum(weights.values())
    for n, w in weights.items():
        ens_wtd_oof[:len(y)] += (w/tw) * final_oof[n][:len(y)]
    opt_scores.append(balanced_log_loss(y, ens_avg_oof[:len(y)]))
    opt_scores.append(balanced_log_loss(y, ens_wtd_oof[:len(y)]))

    bars = ax.bar(range(len(opt_names)), opt_scores, color=sns.color_palette('Set3'))
    ax.set_xticks(range(len(opt_names)))
    ax.set_xticklabels(opt_names, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel('Balanced Log Loss (CV)')
    ax.set_title('Optimized Model Comparison')
    for bar, score in zip(bars, opt_scores):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                f'{score:.4f}', ha='center', fontsize=9)

    # 4) 类别分布
    ax = axes[1, 1]
    ax.pie([np.sum(y==0), np.sum(y==1)], labels=['Class 0 (Healthy)', 'Class 1 (Condition)'],
           autopct='%1.1f%%', colors=['#66b3ff', '#ff6666'], startangle=90)
    ax.set_title(f'Class Distribution (n={len(y)})')

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / 'model_analysis.png', dpi=150, bbox_inches='tight')
    print(f"  图表已保存至: {OUTPUT_DIR / 'model_analysis.png'}")
    plt.close()

except Exception as e:
    print(f"  可视化错误（不影响主流程）: {e}")

# ============================================================
# 9. 生成提交文件
# ============================================================
print("\n生成提交文件...")

# 最终使用加权集成预测
final_pred = ensemble_weighted

# 格式化为提交格式
submissions = {}
for strategy_name, preds in [
    ('ensemble_weighted', ensemble_weighted),
    ('ensemble_avg', ensemble_avg),
]:
    # 同时也保存各模型预测
    sub_df = pd.DataFrame({
        'Id': test['Id'],
        'class_0': 1 - preds,
        'class_1': preds,
    })
    sub_path = OUTPUT_DIR / f'submission_{strategy_name}.csv'
    sub_df.to_csv(sub_path, index=False)
    print(f"  {sub_path} 已保存")

# 也保存各单模型提交
for name, preds in final_test_preds.items():
    sub_df = pd.DataFrame({
        'Id': test['Id'],
        'class_0': 1 - preds,
        'class_1': preds,
    })
    sub_path = OUTPUT_DIR / f'submission_{name.replace(" ", "_")}.csv'
    sub_df.to_csv(sub_path, index=False)

# 保存实验日志
log_lines = [
    "=" * 60,
    "ICR 实验日志",
    "=" * 60,
    f"时间: {time.strftime('%Y-%m-%d %H:%M:%S')}",
    f"训练样本: {len(y)}",
    f"特征数: {len(final_cols)}",
    f"Cross Validation: {N_FOLDS}-Fold Stratified",
    f"Optuna Trials: {N_TRIALS_OPTUNA}",
    "",
    "--- Baseline 结果 ---",
]
for name, result in oof_results.items():
    log_lines.append(f"  {name}: BLL={result['score']:.6f}")

log_lines.append("")
log_lines.append("--- Optimized 结果 ---")
for name in final_oof:
    score = balanced_log_loss(y, final_oof[name][:len(y)])
    log_lines.append(f"  {name}: BLL={score:.6f}")

log_lines.append("")
log_lines.append(f"--- Ensemble ---")
log_lines.append(f"  加权平均: BLL={balanced_log_loss(y, ens_wtd_oof[:len(y)]):.6f}")
log_lines.append(f"  简单平均: BLL={balanced_log_loss(y, ens_avg_oof[:len(y)]):.6f}")

log_lines.append("")
log_lines.append("--- 最优参数 ---")
log_lines.append(f"  XGBoost: {study_xgb.best_params}")
log_lines.append(f"  LightGBM: {study_lgb.best_params}")

log_lines.append("")
log_lines.append("--- 集成权重 ---")
for name, w in weights.items():
    log_lines.append(f"  {name}: {w/total_w:.4f}")

with open(OUTPUT_DIR / 'experiment_log.txt', 'w') as f:
    f.write('\n'.join(log_lines))

print(f"\n  实验日志已保存至: {OUTPUT_DIR / 'experiment_log.txt'}")

# ============================================================
# 完成
# ============================================================
print("\n" + "=" * 70)
print("实验完成!")
print(f"结束时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
print(f"输出目录: {OUTPUT_DIR}")
print(f"提交文件: {OUTPUT_DIR / 'submission_ensemble_weighted.csv'}")
print("\n推荐提交文件 (按优先级):")
print(f"  1. submission_ensemble_weighted.csv  (加权集成)")
print(f"  2. submission_ensemble_avg.csv       (简单集成)")
print(f"  3. submission_XGBoost_Opt.csv        (单模型最优)")
print("=" * 70)
