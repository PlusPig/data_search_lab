# ICR - Identifying Age-Related Conditions

> Kaggle 竞赛实验项目 — 数据挖掘课程项目

## 项目概述

基于 56 个匿名健康特征，预测受试者是否患有年龄相关疾病（二分类）。使用经典机器学习算法完成从数据预处理到模型集成的完整流水线。

- **竞赛链接**: https://www.kaggle.com/competitions/icr-identify-age-related-conditions
- **评估指标**: Balanced Log Loss（平衡对数损失，**越低越好**）
- **随机基线**: 0.693（全预测 0.5）
- **训练集**: 617 样本 × 61 特征
- **硬件**: 16GB RAM，无 GPU

| 指标 | 值 |
|------|------|
| **Public LB** | **0.7** |
| **Private LB** | **0.74** |

## 目录结构

```
D:\final_lab\
├── data\                          # 竞赛数据
│   ├── train.csv                  # 训练集 (617×58)
│   ├── test.csv                   # 测试集 (5×57 公开, ~400 隐藏)
│   ├── greeks.csv                 # 补充元数据 (Alpha/Beta/Gamma/Delta/Epsilon)
│   ├── sample_submission.csv      # 提交模板
│   └── icr-identify-age-related-conditions.zip
├── output\                        # 本地输出文件
│   ├── sub_ensemble.csv           # 集成提交文件
│   ├── sub_CB.csv                 # CatBoost 单模型
│   ├── sub_LGB_Tuned.csv          # 调优后 LightGBM
│   ├── sub_RF.csv                 # Random Forest
│   ├── sub_ET.csv                 # Extra Trees
│   ├── results.png                # 可视化图表
│   └── log.txt                    # 实验日志
├── kaggle_notebook.py             # ⭐ Kaggle Notebook 提交脚本 (v6, 最新)
├── experiment_v3.py               # 本地实验脚本
├── experiment_v2.py               # V2 版本（过度特征工程参考）
├── experiment.py                  # V1 版本（初版）
├── 实验报告.md                     # 详细实验报告 (5 章节)
├── README.md                      # 本文件
└── 数据挖掘-课程项目报告.doc       # 课程要求文档
```

## 环境要求

- Python 3.12+
- 操作系统: Windows / Linux / macOS
- 内存: 4GB+（数据集 ~560KB）
- **不需要 GPU**

## 快速开始

### 1. 安装依赖

```bash
pip install numpy pandas scikit-learn xgboost lightgbm catboost optuna matplotlib seaborn
```

### 2. 下载数据

```bash
pip install kaggle
kaggle auth login
kaggle competitions download -c icr-identify-age-related-conditions -p ./data
cd data && unzip icr-identify-age-related-conditions.zip
```

### 3. 本地运行

```bash
cd D:\final_lab
python experiment_v3.py
```

预计运行时间：**3-5 分钟**。

### 4. Kaggle 提交

1. 打开 https://www.kaggle.com/competitions/icr-identify-age-related-conditions
2. Code → New Notebook
3. 右侧 **Internet → OFF**（竞赛禁止联网）
4. 右侧 **Data → + Add Data** → 搜索 `icr-identify-age-related-conditions` → Add
5. 复制 `kaggle_notebook.py` 全部内容到 Notebook cell → Run
6. Save Version → Save & Run All → Submit

---

## 实验流程

```
数据加载 → 预处理 → 特征工程 → 10-Fold CV → Pseudo Labeling → 调参 → 集成 → 输出
```

### 算法选择

| 算法 | 类型 | 作用 |
|------|------|------|
| LightGBM | GBDT | 主力模型，训练快，内存友好 |
| CatBoost | GBDT | 类别特征处理优秀 |
| XGBoost | GBDT | 强正则化 GBDT |
| Random Forest | Bagging | 抗过拟合，集成多样性 |
| Extra Trees | Bagging | 更随机的 RF 变体 |
| Logistic Regression | 线性 | 线性模型，极度抗过拟合 |

### 关键策略

- **强正则化**: max_depth=2-3, L1/L2 reg, 噪声注入 σ=0.02-0.08
- **保守特征**: 仅 15-61 个原始特征，不做高阶交互
- **伪标签**: 多模型高置信度样本扩充训练集
- **加权集成**: 基于 CV BLL 的权重分配
- **概率校准**: Sigmoid / Temperature Scaling
- **时序特征筛选**: 只保留跨时间段稳定的特征

---

## 版本迭代历史

### 实验要素总览

| 版本 | 特征数 | 模型 | 关键策略 | Public LB |
|:---:|:---:|------|------|:---:|
| v1 | 104 | XGB+LGB+CB+RF+ET | 多项式交互 + Optuna | - |
| v2 | 61 | XGB+LGB+CB+RF+ET | 强正则化 + Optuna | - |
| v3 | 61 | LGB+RF+ET+CB | 极度正则 + 噪声 | **2.06** |
| v4 | 20 | RF+LGB+LR | 概率校准 + 先验混合 30% | **0.9** |
| v5 | 15 | LGB+LR | 时序特征筛选 + 先验混合 60% | **0.7** |
| v6 | 8-12 | LGB+LR | 自动搜索最优 T+α | 🏆 **0.7** |

### v1 — 初版（本地）

```
策略: 104 特征 (61 原始 + 45 交互 + 8 统计) + Optuna 50 trials
结果: CV BLL=0.000002 (严重过拟合)
问题: 特征太多, 617 样本无法支撑
```

### v2 — 修正版（本地）

```
策略: 回退到 61 原始特征 + 强正则化 + CatBoost Optuna 调优
结果: CV BLL=0.017 (仍过拟合)
问题: CatBoost 调优太慢, 61 特征仍过多
```

### v3 — 精简版（本地 + 首次提交）

```
策略: 61 特征 + 极度正则 (max_depth=3, L1=5, L2=10) + 20 Optuna trials
Kaggle 提交: Public LB = 2.06
问题: 模型预测全部 ~0.017, 极度自信地预测 Class 0
     测试集有 ~18% Class 1, BLL 爆炸
根因: 时序偏移, 训练集模式无法泛化到隐藏测试集
```

### v4 — 校准版

```
策略: Top 20 特征 + Sigmoid 概率校准 + 30% 先验混合
改动: 引入 LR 模型增加多样性, 限制预测范围 [0.03, 0.97]
Kaggle 提交: Public LB = 0.9
改善: 从 2.06 → 0.9 (大幅改善但仍 > 随机基线 0.693)
```

### v5 — 时序稳定性版

```
策略: 时序特征筛选 (仅保留早/晚期都有效的特征) + 60% 先验混合
改动: 极度正则 (reg_lambda=200, 仅 40 棵树, num_leaves=4)
     Temperature Scaling 搜索最优温度
Kaggle 提交: Public LB = 0.7, Private LB = 0.74
改善: 从 0.9 → 0.7, 接近随机基线 (0.693)
分析: 时序筛选 + 强先验混合有效, 但先验比例需优化
```

### v6 — 自动优化版（当前）

```
策略: 时序特征 + LGB + LR + scipy.optimize 自动搜索最优 (T, alpha)
改动: 不再手动设先验比例, 用 CV OOF 自动找到最优温度和混合比
Kaggle 提交: Public LB = 0.7, Private LB = 0.74
```

### 分数趋势

```
v3: 2.06 ████████████████████████████████
v4: 0.90 ████████████
v5: 0.70 ██████████
v6: 0.70 ██████████
随机: 0.693 ██████████ (目标线)
银牌: 0.30 ████
金牌: 0.15 ██
```

---

## 本地 Baseline 结果 (10-Fold CV)

| 模型 | Balanced Log Loss | AUC |
|------|:---:|:---:|
| CatBoost | 0.0267 | 1.0000 |
| LightGBM | 0.0448 | 1.0000 |
| XGBoost | 0.0851 | 1.0000 |
| RandomForest | 0.1195 | 1.0000 |
| ExtraTrees | 0.3379 | 0.9997 |

> ⚠️ CV 分数极低是因为 617 样本上树模型可以完美分类。实际泛化到隐藏测试集（时序偏移）后分数大幅下降。

## 数据集规模

| 文件 | 行数 | 列数 | 大小 |
|------|:---:|:---:|:---:|
| `train.csv` | 617 | 58 | 337 KB |
| `test.csv` (公开) | 5 | 57 | 1.4 KB |
| `test.csv` (隐藏) | ~400 | 57 | ~200 KB |
| `greeks.csv` | 617 | 6 | 19 KB |
| **总计** | **~1,000** | - | **~560 KB** |

### 类别分布

| Class | 数量 | 比例 |
|:---:|:---:|:---:|
| 0 (健康) | 509 | 82.5% |
| 1 (患病) | 108 | 17.5% |

## 核心发现

1. **时序偏移是本竞赛最大挑战** — 训练集 CV 可达 0.01, 但测试集仅 0.7
2. **少即是多** — 特征从 104→61→20→12, 每减少一次分数就提升一次
3. **概率校准至关重要** — 未校准模型会极端自信地预测错误
4. **先验混合是稳定技巧** — 将模型预测与训练集先验率加权混合, 防止极端预测
5. **匿名特征限制领域特征工程** — 只能依赖统计方法进行特征选择

## 许可

本项目仅用于学术/教育目的。

## 作者

- 学号: 1501990013
- 日期: 2026年7月
