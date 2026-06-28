#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ICR - Identifying Age-Related Conditions (Fixed Version)
策略: 简洁特征 + 强正则化 + 多模型集成 + Pseudo Labeling
"""

import numpy as np
import pandas as pd
import warnings
import os
import time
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
N_TRIALS_OPTUNA = 40

print("=" * 60)
print("ICR 实验 (修正版) 开始")
print(f"时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 60)

# ============================================================
# 1. 数据加载
# ============================================================
print("\n[1/7] 数据加载...")
train = pd.read_csv(DATA_DIR / "train.csv")
test = pd.read_csv(DATA_DIR / "test.csv")
greeks = pd.read_csv(DATA_DIR / "greeks.csv")
sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv")

print(f"  Train: {train.shape}, Test: {test.shape}")

# ============================================================
# 2. 数据预处理 (只使用基础特征, 不过度工程化)
# ============================================================
print("\n[2/7] 数据预处理...")

# --- 处理 greeks ---
greeks['Epsilon_unknown'] = (greeks['Epsilon'] == 'Unknown').astype(int)
greeks['Epsilon_parsed'] = pd.to_datetime(greeks['Epsilon'].replace('Unknown', None), dayfirst=True)
ref_date = pd.Timestamp('2019-01-01')
median_date = greeks.loc[greeks['Epsilon_unknown'] == 0, 'Epsilon_parsed'].median()
greeks.loc[greeks['Epsilon_unknown'] == 1, 'Epsilon_parsed'] = median_date
greeks['Epsilon_days'] = (greeks['Epsilon_parsed'] - ref_date).dt.days

for col in ['Beta', 'Gamma', 'Delta']:
    greeks[col] = greeks[col].astype('category').cat.codes

greeks_feat = ['Beta', 'Gamma', 'Delta', 'Epsilon_days', 'Epsilon_unknown']
train = train.merge(greeks[['Id'] + greeks_feat], on='Id', how='left')
test = test.merge(greeks[['Id'] + greeks_feat], on='Id', how='left')

# --- 提取特征 ---
target_col = 'Class'
id_col = 'Id'
feature_cols = [c for c in train.columns if c not in [target_col, id_col]]

# 处理 EJ (类别特征)
cat_cols = train[feature_cols].select_dtypes(include=['object']).columns.tolist()
num_cols = [c for c in feature_cols if c not in cat_cols]

from sklearn.preprocessing import LabelEncoder
for col in cat_cols:
    le = LabelEncoder()
    all_vals = pd.concat([train[col].astype(str), test[col].astype(str)], axis=0)
    le.fit(all_vals)
    train[col] = le.transform(train[col].astype(str))
    test[col] = le.transform(test[col].astype(str))

# --- 缺失值填充 ---
from sklearn.impute import SimpleImputer
imputer = SimpleImputer(strategy='median')
train[num_cols] = imputer.fit_transform(train[num_cols])
test[num_cols] = imputer.transform(test[num_cols])

# --- 关键: 只使用原始特征, 不做交互/多项式 ---
# 理由: 617样本, 匿名特征, 过度特征工程会导致严重过拟合
feature_cols = num_cols + cat_cols
X = train[feature_cols].values.astype(np.float32)
y = train[target_col].values.astype(np.int32)
X_test = test[feature_cols].values.astype(np.float32)

# 标准化 + 添加轻微噪声 (防止过拟合)
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X = scaler.fit_transform(X)
X_test = scaler.transform(X_test)
noise_level = 0.01
X = X + np.random.RandomState(RANDOM_SEED).normal(0, noise_level, X.shape).astype(np.float32)

print(f"  特征数: {len(feature_cols)}")
print(f"  训练集: X={X.shape}, y={y.shape}")
print(f"  类别分布: 0={np.sum(y==0)} ({(1-np.mean(y)):.1%}), 1={np.sum(y==1)} ({np.mean(y):.1%})")

# ============================================================
# 3. 评估指标
# ============================================================
print("\n[3/7] 评估指标定义...")

def balanced_log_loss(y_true, y_pred):
    y_pred = np.clip(y_pred, 1e-15, 1 - 1e-15)
    n0 = np.sum(y_true == 0)
    n1 = np.sum(y_true == 1)
    loss0 = -np.sum((1 - y_true) * np.log(1 - y_pred)) / n0
    loss1 = -np.sum(y_true * np.log(y_pred)) / n1
    return (loss0 + loss1) / 2

# ============================================================
# 4. 交叉验证
# ============================================================
print("\n[4/7] 模型训练 (10-Fold CV, 强正则化)...")

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier

skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)

def cv_eval(model, name, X_d, y_d, early_stop=False):
    """10-Fold CV with strong regularization"""
    oof = np.zeros(len(y_d))
    folds = []
    for fold, (tr, vl) in enumerate(skf.split(X_d, y_d)):
        Xt, Xv = X_d[tr], X_d[vl]
        yt, yv = y_d[tr], y_d[vl]

        if 'CatBoost' in name:
            m = model.__class__(**model.get_params())
            m.fit(Xt, yt, verbose=0)
        elif 'LightGBM' in name:
            m = model.__class__(**model.get_params())
            if early_stop:
                m.fit(Xt, yt, eval_set=[(Xv, yv)],
                      callbacks=[lgb.early_stopping(100), lgb.log_evaluation(0)])
            else:
                m.fit(Xt, yt)
        elif 'XGBoost' in name:
            m = model.__class__(**model.get_params())
            if early_stop:
                m.fit(Xt, yt, eval_set=[(Xv, yv)], verbose=0)
            else:
                m.fit(Xt, yt, verbose=0)
        else:
            m = model.__class__(**model.get_params())
            m.fit(Xt, yt)

        pred = m.predict_proba(Xv)[:, 1]
        oof[vl] = pred
        folds.append(balanced_log_loss(yv, pred))

    avg = np.mean(folds)
    auc = roc_auc_score(y_d, oof)
    print(f"  {name:20s} | BLL: {avg:.4f} ({np.std(folds):.4f}) | AUC: {auc:.4f}")
    return oof, avg

# 强正则化模型
models = {
    'XGBoost': xgb.XGBClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.05,
        subsample=0.7, colsample_bytree=0.7,
        reg_alpha=1.0, reg_lambda=5.0, gamma=0.5,
        min_child_weight=10,
        scale_pos_weight=4.5, random_state=RANDOM_SEED,
        eval_metric='logloss', verbosity=0
    ),
    'LightGBM': lgb.LGBMClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.05,
        subsample=0.7, colsample_bytree=0.7,
        reg_alpha=1.0, reg_lambda=5.0,
        min_child_samples=20, min_child_weight=5.0,
        num_leaves=15,
        scale_pos_weight=4.5, random_state=RANDOM_SEED,
        verbosity=-1, force_col_wise=True
    ),
    'CatBoost': CatBoostClassifier(
        iterations=200, depth=3, learning_rate=0.05,
        subsample=0.7, l2_leaf_reg=5.0,
        scale_pos_weight=4.5, random_state=RANDOM_SEED, verbose=0
    ),
    'RandomForest': RandomForestClassifier(
        n_estimators=300, max_depth=5, min_samples_leaf=10,
        min_samples_split=20, max_features=0.5,
        class_weight='balanced', random_state=RANDOM_SEED, n_jobs=-1
    ),
    'ExtraTrees': ExtraTreesClassifier(
        n_estimators=300, max_depth=5, min_samples_leaf=10,
        min_samples_split=20, max_features=0.5,
        class_weight='balanced', random_state=RANDOM_SEED, n_jobs=-1
    ),
}

results = {}
for name, mdl in models.items():
    results[name] = {}
    results[name]['oof'], results[name]['score'] = cv_eval(mdl, name, X, y, early_stop=(name in ['XGBoost', 'LightGBM']))

# ============================================================
# 5. Pseudo Labeling
# ============================================================
print("\n[5/7] Pseudo Labeling...")

# 使用 OOF 预测的质量来选择模型
# 选择表现最好的 3 个模型
sorted_models = sorted(results.items(), key=lambda x: x[1]['score'])
top_models = [name for name, _ in sorted_models[:3]]
print(f"  用于伪标签的模型: {top_models}")

# 重新训练这些模型获取测试集预测
test_preds = {}
for name in top_models:
    mdl = models[name]
    m = mdl.__class__(**mdl.get_params())
    if 'CatBoost' in name:
        m.fit(X, y, verbose=0)
    else:
        m.fit(X, y)
    test_preds[name] = m.predict_proba(X_test)[:, 1]

test_mean = np.mean(list(test_preds.values()), axis=0)
print(f"  测试集预测均值: {test_mean}")
print(f"  注意: 公开测试集仅 {len(test_mean)} 条，伪标签效果有限。")

# 使用高置信度预测扩充训练集
high_conf = (test_mean > 0.9) | (test_mean < 0.1)
X_aug = np.vstack([X, X_test[high_conf]]) if high_conf.sum() >= 2 else X
y_aug = np.hstack([y, (test_mean[high_conf] > 0.5).astype(int)]) if high_conf.sum() >= 2 else y
print(f"  扩充后训练集: {X_aug.shape[0]} 样本")

# ============================================================
# 6. 超参数调优 (Optuna, 只在最优模型上调)
# ============================================================
print("\n[6/7] 超参数调优 (Optuna)...")

import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

# 选择调优目标: 优先 LightGBM（快），其次 XGBoost，跳过 CatBoost（太慢）
candidates = [m for m in ['LightGBM', 'XGBoost'] if m in results]
best_model_name = min(candidates, key=lambda m: results[m]['score'])
print(f"  对最优模型 {best_model_name} 调优 (跳过 CatBoost 因其调优太慢)...")

def objective(trial, X_d, y_d, tuner_name):
    if tuner_name == 'XGBoost':
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 100, 500),
            'max_depth': trial.suggest_int('max_depth', 2, 4),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
            'subsample': trial.suggest_float('subsample', 0.5, 0.9),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.3, 0.8),
            'reg_alpha': trial.suggest_float('reg_alpha', 0.1, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1.0, 50.0, log=True),
            'gamma': trial.suggest_float('gamma', 0.01, 2.0, log=True),
            'min_child_weight': trial.suggest_int('min_child_weight', 5, 30),
            'scale_pos_weight': trial.suggest_float('scale_pos_weight', 2.0, 8.0),
            'random_state': RANDOM_SEED, 'eval_metric': 'logloss',
            'verbosity': 0
        }
    else:
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 100, 500),
            'max_depth': trial.suggest_int('max_depth', 2, 4),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
            'subsample': trial.suggest_float('subsample', 0.5, 0.9),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.3, 0.8),
            'reg_alpha': trial.suggest_float('reg_alpha', 0.1, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1.0, 50.0, log=True),
            'num_leaves': trial.suggest_int('num_leaves', 7, 31),
            'min_child_samples': trial.suggest_int('min_child_samples', 10, 50),
            'scale_pos_weight': trial.suggest_float('scale_pos_weight', 2.0, 8.0),
            'random_state': RANDOM_SEED, 'verbosity': -1, 'force_col_wise': True
        }

    scores = []
    for tr, vl in skf.split(X_d, y_d):
        if tuner_name == 'XGBoost':
            m = xgb.XGBClassifier(**params)
            m.fit(X_d[tr], y_d[tr], eval_set=[(X_d[vl], y_d[vl])], verbose=0)
        else:
            m = lgb.LGBMClassifier(**params)
            m.fit(X_d[tr], y_d[tr], eval_set=[(X_d[vl], y_d[vl])],
                  callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)])
        pred = m.predict_proba(X_d[vl])[:, 1]
        scores.append(balanced_log_loss(y_d[vl], pred))
    return np.mean(scores)

study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED))
study.optimize(lambda t: objective(t, X_aug, y_aug, best_model_name), n_trials=N_TRIALS_OPTUNA, show_progress_bar=True)
print(f"  最优 BLL: {study.best_value:.4f}")
print(f"  最优参数: {study.best_params}")

# ============================================================
# 7. 最终集成 & 提交
# ============================================================
print("\n[7/7] 最终集成...")

# 使用调优后的模型
if best_model_name == 'XGBoost':
    best_model = xgb.XGBClassifier(**study.best_params, random_state=RANDOM_SEED,
                                    eval_metric='logloss', verbosity=0)
else:
    best_model = lgb.LGBMClassifier(**study.best_params, random_state=RANDOM_SEED,
                                     verbosity=-1, force_col_wise=True)

# 重新训练所有模型（用调优参数 + 伪标签数据）
final_models = {
    'Best_Tuned': best_model,
}
# 保留原始的 RandomForest 作为集成的一员（它最不容易过拟合）
final_models['RandomForest'] = models['RandomForest']
final_models['CatBoost'] = models['CatBoost']
final_models['ExtraTrees'] = models['ExtraTrees']

final_oof = {}
final_test = {}

for name, mdl in final_models.items():
    oof = np.zeros(len(y))
    tpred = np.zeros(len(X_test))
    for tr, vl in skf.split(X_aug, y_aug):
        Xt, Xv = X_aug[tr], X_aug[vl]
        yt, yv = y_aug[tr], y_aug[vl]

        m = mdl.__class__(**mdl.get_params())
        if 'CatBoost' in name:
            m.fit(Xt, yt, verbose=0)
        elif 'LightGBM' in name:
            m.fit(Xt, yt, eval_set=[(Xv, yv)],
                  callbacks=[lgb.early_stopping(100), lgb.log_evaluation(0)])
        elif 'XGBoost' in name:
            m.fit(Xt, yt, eval_set=[(Xv, yv)], verbose=0)
        else:
            m.fit(Xt, yt)

        oof[vl] = m.predict_proba(Xv)[:, 1]
        tpred += m.predict_proba(X_test)[:, 1] / N_FOLDS

    final_oof[name] = oof
    final_test[name] = tpred

    # 只用原始训练集计算 CV 分数
    bll = balanced_log_loss(y, oof[:len(y)])
    auc = roc_auc_score(y, oof[:len(y)])
    print(f"  {name:20s} | BLL: {bll:.4f} | AUC: {auc:.4f}")

# 加权集成
weights = {}
for name in final_oof:
    w = 1.0 / (balanced_log_loss(y, final_oof[name][:len(y)]) + 0.001)
    weights[name] = w

tw = sum(weights.values())
final_pred = np.zeros(len(X_test))
for name, w in weights.items():
    final_pred += (w / tw) * final_test[name]

print(f"\n  集成权重:")
for name, w in weights.items():
    print(f"    {name}: {w/tw:.3f}")

# --- 特征重要性 ---
print("\n--- Top 20 特征重要性 ---")
final_lgb = lgb.LGBMClassifier(**study.best_params, random_state=RANDOM_SEED,
                                verbosity=-1, force_col_wise=True)
final_lgb.fit(X, y)
imps = final_lgb.feature_importances_
idx = np.argsort(imps)[::-1]
for i in range(min(20, len(feature_cols))):
    print(f"  {i+1:2d}. {feature_cols[idx[i]]:20s} = {imps[idx[i]]:.4f}")

# --- 生成提交文件 ---
print("\n生成提交文件...")
for name in final_test:
    pred = final_test[name]
    sub = pd.DataFrame({'Id': test['Id'], 'class_0': 1-pred, 'class_1': pred})
    sub.to_csv(OUTPUT_DIR / f'submission_{name}.csv', index=False)

# 加权集成
sub = pd.DataFrame({'Id': test['Id'], 'class_0': 1-final_pred, 'class_1': final_pred})
sub.to_csv(OUTPUT_DIR / 'submission_ensemble.csv', index=False)

# --- 可视化 ---
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import seaborn as sns

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 特征重要性
    ax = axes[0]
    top_n = 15
    ti = idx[:top_n]
    ax.barh(range(top_n), imps[ti][::-1], color='steelblue')
    ax.set_yticks(range(top_n))
    ax.set_yticklabels([feature_cols[i][:20] for i in ti[::-1]], fontsize=8)
    ax.set_xlabel('Importance')
    ax.set_title('Top 15 Feature Importances')

    # 模型对比
    ax = axes[1]
    names = list(final_test.keys()) + ['Ensemble']
    scores_list = []
    for n in final_test:
        scores_list.append(balanced_log_loss(y, final_oof[n][:len(y)]))
    ens_oof = np.zeros(len(y))
    for n, w in weights.items():
        ens_oof[:len(y)] += (w/tw) * final_oof[n][:len(y)]
    scores_list.append(balanced_log_loss(y, ens_oof[:len(y)]))
    colors = sns.color_palette('Set2', len(names))
    ax.bar(range(len(names)), scores_list, color=colors)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha='right', fontsize=9)
    ax.set_ylabel('Balanced Log Loss')
    ax.set_title('Model Comparison (10-Fold CV)')

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / 'results.png', dpi=150, bbox_inches='tight')
    print(f"  图表已保存: {OUTPUT_DIR / 'results.png'}")
    plt.close()
except Exception as e:
    print(f"  可视化错误: {e}")

# --- 日志 ---
log = [
    f"ICR 实验日志 (修正版)", "="*40,
    f"时间: {time.strftime('%Y-%m-%d %H:%M:%S')}",
    f"训练样本: {len(y)}",
    f"特征数: {len(feature_cols)}",
    f"CV: {N_FOLDS}-Fold",
    "",
    "--- Baseline ---",
]
for n in results:
    log.append(f"  {n}: BLL={results[n]['score']:.4f}")

log.append("")
log.append("--- Optimized ---")
for n in final_test:
    bll = balanced_log_loss(y, final_oof[n][:len(y)])
    log.append(f"  {n}: BLL={bll:.4f}")

log.append("")
log.append("--- 集成 ---")
log.append(f"  Ensemble BLL: {balanced_log_loss(y, ens_oof[:len(y)]):.4f}")
log.append("")
log.append(f"--- 最优参数 ({best_model_name}) ---")
for k, v in study.best_params.items():
    log.append(f"  {k}: {v}")

with open(OUTPUT_DIR / 'experiment_log.txt', 'w') as f:
    f.write('\n'.join(log))

print(f"\n{'='*60}")
print("实验完成!")
print(f"提交文件: {OUTPUT_DIR / 'submission_ensemble.csv'}")
print(f"日志文件: {OUTPUT_DIR / 'experiment_log.txt'}")
print(f"图表文件: {OUTPUT_DIR / 'results.png'}")
print(f"{'='*60}")
