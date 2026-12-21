"""The two downturn classifiers and their walk-forward (out-of-sample) evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42


def _logistic(C: float) -> LogisticRegression:
    """Logistic regression with regularisation strength 1/C.

    scikit-learn 1.10 renamed the setting from C to alpha = 1/C (same model); older
    versions only accept C. Using whichever the installed version supports keeps the
    results identical and avoids a deprecation warning.
    """
    try:
        return LogisticRegression(alpha=1 / C, max_iter=2000)
    except TypeError:
        return LogisticRegression(C=C, max_iter=2000)


def make_models(tree_depth: int = 3, min_leaf: int = 8, C: float = 0.5) -> dict:
    """Fresh, unfitted models.

    - Logistic regression on standardised features, with L2 regularisation (C) because
      positive months are few and several features are correlated.
    - A shallow decision tree: depth and minimum leaf size are kept small so that
      each rule is supported by several months of data.

    No class re-weighting: the predicted numbers stay interpretable as probabilities,
    which the risk thresholds rely on.
    """
    return {
        "logit": make_pipeline(StandardScaler(), _logistic(C)),
        "tree": DecisionTreeClassifier(max_depth=tree_depth, min_samples_leaf=min_leaf, random_state=SEED),
    }


def walk_forward(X: pd.DataFrame, y: pd.Series, first_prediction: str, horizon: int = 3,
                 model_kwargs: dict | None = None) -> pd.DataFrame:
    """Out-of-sample probabilities, refitting both models every month on past data only.

    At month t, a training example s is usable only if its label is already known,
    i.e. its 3-month window ended by t: s <= t - horizon. Dropping the most recent
    months this way ("purging") prevents overlapping labels from leaking the future.
    """
    model_kwargs = model_kwargs or {}
    rows = []
    for t in X.loc[first_prediction:].index:
        cutoff = t - pd.offsets.MonthEnd(horizon)
        train = X.loc[:cutoff].join(y.rename("y")).dropna()
        if train["y"].nunique() < 2:
            continue   # cannot fit a classifier without both outcomes
        row = {"date": t, "y": y.get(t, np.nan), "train_months": len(train), "train_positives": int(train["y"].sum())}
        for name, model in make_models(**model_kwargs).items():
            model.fit(train.drop(columns="y"), train["y"])
            row[f"p_{name}"] = float(model.predict_proba(X.loc[[t]])[0, 1])
        row["p_base_rate"] = train["y"].mean()   # naive forecast: the historical frequency
        rows.append(row)
    return pd.DataFrame(rows).set_index("date")


def fit_final(X: pd.DataFrame, y: pd.Series, **model_kwargs) -> dict:
    """Fit both models on all labelled months (used for the simulations and the dashboard)."""
    data = X.join(y.rename("y")).dropna()
    models = make_models(**model_kwargs)
    for model in models.values():
        model.fit(data.drop(columns="y"), data["y"])
    return models
