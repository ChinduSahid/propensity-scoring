"""The modelling pipeline.

Everything that learns from data lives inside a single scikit-learn
``Pipeline``. That is not tidiness - it is the only reliable way to stop
preprocessing leaking. An imputer fitted on the full dataset before splitting
has already seen the test set's mean, and the resulting score is optimistic by
an amount nobody can measure after the fact.

Two design choices worth stating.

**Missingness is a feature.** ``company_size`` is absent far more often for
self-serve signups, and that absence predicts conversion. The imputer therefore
adds an indicator column rather than silently filling the gap and discarding
the signal.

**Rare categories are grouped.** A country seen four times in training gets its
own one-hot column that the model can only overfit. ``min_frequency`` folds
them into an "infrequent" bucket, and ``handle_unknown="infrequent_if_exist"``
sends genuinely new values there at inference time instead of raising.

The gradient booster is scikit-learn's ``HistGradientBoostingClassifier``. It is
the same histogram-based algorithm as LightGBM and XGBoost's ``hist`` mode, and
using it keeps the dependency list to numpy and scikit-learn.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import Dataset

RANDOM_STATE = 20260827


def build_preprocessor(data: Dataset, *, scale: bool = False) -> ColumnTransformer:
    """Numeric and categorical handling, fitted only ever inside a pipeline."""
    n_numeric = len(data.numeric_names)
    numeric_idx = list(range(n_numeric))
    categorical_idx = list(range(n_numeric, n_numeric + len(data.categorical_names)))

    numeric_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        # Trees do not care about scale; linear models do.
        numeric_steps.append(("scale", StandardScaler()))

    return ColumnTransformer(
        [
            ("numeric", Pipeline(numeric_steps), numeric_idx),
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=0.01,
                    sparse_output=False,
                ),
                categorical_idx,
            ),
        ],
        remainder="drop",
    )


def build_model(data: Dataset, *, kind: str = "gradient_boosting") -> Pipeline:
    """Assemble a full preprocessing plus estimator pipeline."""
    if kind == "gradient_boosting":
        estimator = HistGradientBoostingClassifier(
            max_iter=400,
            learning_rate=0.05,
            max_leaf_nodes=16,
            min_samples_leaf=60,
            l2_regularization=2.0,
            early_stopping=True,
            validation_fraction=0.15,
            random_state=RANDOM_STATE,
        )
        scale = False
    elif kind == "logistic":
        # The baseline that matters. If the booster cannot beat a regularised
        # linear model, the extra complexity is not buying anything.
        estimator = LogisticRegression(max_iter=2000, C=1.0, random_state=RANDOM_STATE)
        scale = True
    else:
        raise ValueError(f"unknown model {kind!r}; expected 'gradient_boosting' or 'logistic'")

    return Pipeline(
        [("preprocess", build_preprocessor(data, scale=scale)), ("estimator", estimator)]
    )


@dataclass(frozen=True, slots=True)
class TrainedModel:
    """A fitted pipeline and the scores it produced on held-out data."""

    pipeline: Pipeline
    kind: str
    train_size: int
    test_size: int
    y_test: np.ndarray
    probabilities: np.ndarray

    @property
    def base_rate(self) -> float:
        return float(self.y_test.mean())


def train(
    train_data: Dataset,
    test_data: Dataset,
    *,
    kind: str = "gradient_boosting",
) -> TrainedModel:
    """Fit on the training period and score the holdout period."""
    pipeline = build_model(train_data, kind=kind)
    pipeline.fit(train_data.X, train_data.y)
    probabilities = pipeline.predict_proba(test_data.X)[:, 1]

    return TrainedModel(
        pipeline=pipeline,
        kind=kind,
        train_size=train_data.n_samples,
        test_size=test_data.n_samples,
        y_test=test_data.y,
        probabilities=probabilities,
    )
