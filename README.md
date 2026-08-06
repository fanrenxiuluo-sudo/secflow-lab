# SecFlow Lab

面向 **网络工程 / 安全运营** 场景的流量异常检测工作台：  
**数据接入 → 特征处理 → 多模型训练对比 → 指标报告 → 可疑样本解释（含 LLM Prompt 模板）**。

> 教学与预研级工具，不是商用 IDS。适合课程实验、毕设预研、小型 SOC 预筛流程验证。

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![Built with Claude Code](https://img.shields.io/badge/Built%20with-Claude%20Code-purple.svg)](docs/claude-code-workflow.md)

## 为什么有用

| 角色 | 能立刻拿来做什么 |
|------|------------------|
| 网安/网工学生 | 复现 NSL-KDD 实验，对比树模型与神经网络，写实验报告 |
| 安全分析实习生 | 理解精确率/召回权衡，用解释模块练习告警研判话术 |
| AI 工程向同学 | 展示「用 Claude Code 从 0 搭可复现 ML pipeline」的完整证据链 |

## 架构

```
                    ┌─────────────┐
   CSV / NSL-KDD ──►│   ingest    │
                    └──────┬──────┘
                           ▼
                    ┌─────────────┐
                    │  features   │  OneHot + Scale + split
                    └──────┬──────┘
                           ▼
                    ┌─────────────┐
                    │    train    │  LogReg / DT / RF / MLP
                    └──────┬──────┘
                           ▼
              ┌────────────┴────────────┐
              ▼                         ▼
       ┌─────────────┐           ┌─────────────┐
       │  evaluate   │           │   explain   │
       │  metrics+CM │           │ prompt 模板 │
       └──────┬──────┘           └─────────────┘
              ▼
       ┌─────────────┐
       │   report    │  run_report.md + metrics.json
       └─────────────┘
```

## 快速开始

```bash
# 1) 创建环境
python -m venv .venv

# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
pip install -e .

# 2) 一键训练（自带 sample 数据，无需下载）
python -m secflow train --dataset sample

# 3) 查看报告
python -m secflow report

# 4) 导出异常样本解释 Prompt（可丢给 ChatGPT / Claude 做研判话术）
python -m secflow explain --top 3
```

> 仓库已附带一次 `sample` 跑分结果（`reports/`），克隆后也可直接打开查看。

输出：

- `reports/run_report.md` — 指标对比与说明  
- `reports/metrics.json` — 机器可读结果  
- `reports/figures/cm_*.png` — 混淆矩阵  
- `reports/explanations.json` — 含 LLM Prompt  
- `models/latest.joblib` — 模型产物  

### 使用完整 NSL-KDD（可选）

1. 下载 `KDDTrain+.txt` / `KDDTest+.txt`（UNB NSL-KDD 或社区镜像）  
2. 放到 `data/raw/`  
3. 运行：

```bash
python -m secflow train --dataset nsl_kdd --max-rows 20000
```

`--max-rows` 默认 20000，保证笔记本也能跑完；设为 `0` 使用全量。

## 模型与指标（你会在报告里看到）

| 模型 | 想证明什么 |
|------|------------|
| Logistic Regression | 线性基线，可解释权重 |
| Decision Tree | 规则型划分，好讲清决策路径 |
| Random Forest | 集成方法，通常更稳 |
| MLP (64,32) | 简单神经网络，理解非线性与过拟合 |

安全场景请重点看 **Recall / Precision / F1**，不要只看 Accuracy。

## Built with Claude Code

本项目从 0 使用 **Claude Code** 完成：

- 需求拆解与模块边界（pipeline 而非单文件脚本）  
- 实现 train/evaluate/report/explain 全流程  
- 本地运行排错与文档沉淀  

详见：[docs/claude-code-workflow.md](docs/claude-code-workflow.md)

典型迭代方式：

```
问题描述 → Claude Code 改代码 → python -m secflow train → 看 metrics/报错 → 再迭代
```

## 项目结构

```
secflow-lab/
├── src/secflow/          # 核心包
│   ├── cli.py            # CLI 入口
│   ├── ingest.py         # 数据加载与标签映射
│   ├── features.py       # 预处理与划分
│   ├── train.py          # 模型池
│   ├── evaluate.py       # 指标与混淆矩阵
│   ├── report.py         # Markdown / JSON 报告
│   └── explain.py        # 特征贡献 + LLM Prompt
├── data/sample/          # 内置小样本（可提交）
├── data/raw/             # 全量数据（不进 git）
├── reports/              # 运行产物
├── docs/                 # 工作流说明
├── tests/                # 单元测试
└── requirements.txt
```

## 测试

```bash
pip install -r requirements.txt
pytest -q
```

## 局限（诚实写清）

- 公开基准集不能直接代表你的生产流量  
- 加密流量、现代协议需要重新做特征工程  
- 解释模块是启发式贡献，不是完整 SHAP 产品化方案  

## License

MIT

## Author

Built as a Claude Code internship portfolio project by **蔡昊廷** (Xi'an University of Finance and Economics · Network Engineering).
