"""Train multiple classical ML models for anomaly detection comparison."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

from secflow.features import SplitData


@dataclass
class TrainedModels:
    models: dict[str, Any]
    notes: dict[str, str]


def build_model_zoo(random_state: int = 42) -> dict[str, Any]:
    """
    Small, explainable model set:
    - LogisticRegression: linear baseline
    - DecisionTree: rule-like splits (easy to explain)
    - RandomForest: stronger tabular ensemble
    - MLP: simple neural net (JD: understand NN basics)
    """
    return {
        "logreg": LogisticRegression(
            max_iter=500,
            class_weight="balanced",
            random_state=random_state,
        ),
        "decision_tree": DecisionTreeClassifier(
            max_depth=12,
            class_weight="balanced",
            random_state=random_state,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=16,
            n_jobs=-1,
            class_weight="balanced_subsample",
            random_state=random_state,
        ),
        "mlp": MLPClassifier(
            hidden_layer_sizes=(64, 32),
            max_iter=40,
            early_stopping=True,
            random_state=random_state,
        ),
    }


MODEL_NOTES = {
    "logreg": "线性基线；可解释权重大小，适合快速对照。",
    "decision_tree": "决策树：阈值规则清晰，便于讲清「为何判异常」。",
    "random_forest": "随机森林：多树投票，通常比单树更稳，抗噪声更好。",
    "mlp": "多层感知机：捕捉非线性；需关注过拟合与训练轮次。",
}


def train_all(split: SplitData, random_state: int = 42) -> TrainedModels:
    zoo = build_model_zoo(random_state=random_state)
    fitted: dict[str, Any] = {}
    for name, model in zoo.items():
        model.fit(split.X_train, split.y_train)
        fitted[name] = model
    return TrainedModels(models=fitted, notes=MODEL_NOTES)
