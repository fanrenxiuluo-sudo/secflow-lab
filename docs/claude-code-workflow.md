# Claude Code Workflow — SecFlow Lab

本仓库从 0 到可运行 MVP，由 **Claude Code** 驱动完成（需求分析 → 模块拆分 → 实现 → 本地跑通 → 文档）。

## 典型 workflow（可照抄到日常开发）

1. **给问题，不给半成品糊弄**  
   例：「做一个可复现的流量异常检测 pipeline，要能对比树模型与 MLP，输出报告。」
2. **让 Claude Code 先拆模块**  
   `ingest → features → train → evaluate → report → explain`，而不是一个巨型脚本。
3. **本地立刻跑**  
   `python -m secflow train --dataset sample`，看报错再迭代（缺依赖、形状不匹配、类别不平衡等）。
4. **针对失败点继续改**  
   例：混淆矩阵目录不存在 → 补 `mkdir`；样本缺失 → 加 `make-sample`。
5. **沉淀文档**  
   README 写清场景、指标含义、局限；避免「只能我自己跑得起来」。

## 本项目中的关键决策（人 + Claude Code 共同拍板）

| 决策 | 原因 |
|------|------|
| 默认 `sample` 数据 | 克隆即可跑，CI/HR 演示零门槛 |
| 支持 `nsl_kdd` 全量路径 | 需要真实基准时再放 `data/raw/` |
| 模型：LogReg / DT / RF / MLP | 覆盖线性、树、集成、神经网络，方便讲原理 |
| 主指标用 F1，并强调 Recall | 安全场景漏报成本通常更高 |
| `class_weight=balanced` | NSL-KDD 类不平衡常见，避免全预测多数类 |
| explain 输出 **prompt 模板** | 证明会调 prompt，且不强制绑定付费 API |

## 你在面试里可以这样说

> 我不是只让 AI 吐一段代码，而是用 Claude Code 做完整闭环：拆模块、跑实验、对失败用例改代码、写报告和解释 prompt。仓库里的 commit 与 `docs/claude-code-workflow.md` 就是这个过程的证据。

## 建议的截图（投递加分）

1. 终端：`python -m secflow train --dataset sample` 跑完的 metrics 表  
2. Claude Code 会话：你让它修某个具体报错的一屏  
3. `reports/figures/cm_random_forest.png` 混淆矩阵  
