# SecFlow Lab — Run Report

- Generated: **2026-08-06 13:03 UTC**
- Dataset: **sample**
- Samples used: **280**
- Attack ratio (label=1): **42.86%**
- Best model by F1: **logreg**

## Why these metrics

- **Recall**：漏报攻击的代价通常更高，安全场景优先关注。
- **Precision**：误报会消耗分析师时间，需要与召回权衡。
- **F1**：综合精确率与召回，作为默认选型指标。
- **Accuracy**：类别不平衡时可能虚高，只作参考。

## Model comparison

| model | accuracy | precision | recall | f1 |
| --- | --- | --- | --- | --- |
| logreg | 1.0 | 1.0 | 1.0 | 1.0 |
| decision_tree | 0.9821 | 0.96 | 1.0 | 0.9796 |
| random_forest | 1.0 | 1.0 | 1.0 | 1.0 |
| mlp | 1.0 | 1.0 | 1.0 | 1.0 |

## Model notes

- **logreg**: 线性基线；可解释权重大小，适合快速对照。
- **decision_tree**: 决策树：阈值规则清晰，便于讲清「为何判异常」。
- **random_forest**: 随机森林：多树投票，通常比单树更稳，抗噪声更好。
- **mlp**: 多层感知机：捕捉非线性；需关注过拟合与训练轮次。

## Confusion matrices

See `reports/figures/cm_*.png` for each model.

## Limitations (honest)

- 公开基准集 ≠ 真实生产流量；上线前需域适配与持续标注。
- 本仓库是**教学/预研级工作台**，不是商用 IDS。
- 特征为 NSL-KDD 经典字段；现代加密流量需另做特征工程。

## Reproducibility

```bash
python -m secflow train --dataset sample
python -m secflow report
```
