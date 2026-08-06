"""Feature preprocessing: one-hot categoricals + scaled numerics."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from secflow.config import CATEGORICAL, DEFAULT_RANDOM_STATE, DEFAULT_TEST_SIZE, TARGET


@dataclass
class SplitData:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    feature_names: list[str]
    preprocessor: ColumnTransformer


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    cat_cols = [c for c in CATEGORICAL if c in X.columns]
    num_cols = [c for c in X.columns if c not in cat_cols]
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cat_cols,
            ),
        ]
    )


def feature_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    drop = [TARGET, "y"]
    X = df.drop(columns=[c for c in drop if c in df.columns])
    y = df["y"]
    return X, y


def make_split(
    df: pd.DataFrame,
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
    max_train_rows: int = 0,
) -> SplitData:
    X, y = feature_matrix(df)
    if max_train_rows and len(X) > max_train_rows:
        X, _, y, _ = train_test_split(
            X,
            y,
            train_size=max_train_rows,
            stratify=y if y.nunique() > 1 else None,
            random_state=random_state,
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y if y.nunique() > 1 else None,
        random_state=random_state,
    )

    pre = build_preprocessor(X_train)
    X_train_t = pre.fit_transform(X_train)
    X_test_t = pre.transform(X_test)

    try:
        names = list(pre.get_feature_names_out())
    except Exception:
        names = [f"f{i}" for i in range(X_train_t.shape[1])]

    X_train_df = pd.DataFrame(X_train_t, columns=names, index=X_train.index)
    X_test_df = pd.DataFrame(X_test_t, columns=names, index=X_test.index)

    return SplitData(
        X_train=X_train_df,
        X_test=X_test_df,
        y_train=y_train.reset_index(drop=True),
        y_test=y_test.reset_index(drop=True),
        feature_names=names,
        preprocessor=pre,
    )
