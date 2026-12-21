"""Market features and the downturn target used by the two classification models.

All features are computed from monthly returns only, so exactly the same code runs
on the historical data (notebooks 04 and 06) and on thousands of simulated paths
(notebook 07 and the dashboard). Every feature at month t uses returns up to and
including month t, never later ones.

Origin (Requirements 5.2 and 6.6): written by Claude (Anthropic, Claude Opus 5.5),
asked to produce path-vectorised feature engineering for the downturn classifiers.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

ASSETS = ["foreign_equity", "swiss_equity", "chf_bonds", "real_estate", "gold", "cash"]

FEATURES = {
    "eq_mom_3": "foreign equities, return over the last 3 months",
    "eq_mom_12": "foreign equities, return over the last 12 months",
    "eq_vol_6": "foreign equities, annualised volatility of the last 6 monthly returns",
    "eq_drawdown_12": "foreign equities, fall from the highest level of the last 12 months",
    "ch_mom_3": "Swiss equities, return over the last 3 months",
    "bond_mom_3": "CHF bonds, return over the last 3 months",
    "gold_mom_3": "gold, return over the last 3 months",
    "eq_bond_corr_12": "correlation of foreign equities and CHF bonds over the last 12 months",
}
LOOKBACK = 12   # months of history needed before the first complete feature row


def _trailing_return(r: np.ndarray, w: int) -> np.ndarray:
    """Compound return over the last w months (inclusive), along the last axis."""
    log_level = np.concatenate([np.zeros(r.shape[:-1] + (1,)), np.cumsum(np.log1p(r), axis=-1)], axis=-1)
    out = np.full(r.shape, np.nan)
    out[..., w - 1:] = np.expm1(log_level[..., w:] - log_level[..., :-w])
    return out


def _place(values: np.ndarray, T: int, w: int) -> np.ndarray:
    """Put a sliding-window result (length T-w+1) at positions w-1..T-1, NaN before."""
    out = np.full(values.shape[:-1] + (T,), np.nan)
    out[..., w - 1:] = values
    return out


def features_array(R: np.ndarray) -> np.ndarray:
    """Compute all features for one or many return paths.

    R: array (..., T, n_assets) of monthly returns, assets in the order of ASSETS.
    Returns (..., T, n_features), NaN where fewer than LOOKBACK months are available.
    """
    R = np.asarray(R, dtype=float)
    T = R.shape[-2]
    eq, ch, bd, gd = (R[..., ASSETS.index(a)] for a in ["foreign_equity", "swiss_equity", "chf_bonds", "gold"])

    vol6 = _place(sliding_window_view(eq, 6, axis=-1).std(axis=-1, ddof=1) * np.sqrt(12), T, 6)

    log_level = np.cumsum(np.log1p(eq), axis=-1)
    peak = sliding_window_view(log_level, 12, axis=-1).max(axis=-1)
    drawdown = _place(np.expm1(log_level[..., 11:] - peak), T, 12)

    a = sliding_window_view(eq, 12, axis=-1)
    b = sliding_window_view(bd, 12, axis=-1)
    a = a - a.mean(axis=-1, keepdims=True)
    b = b - b.mean(axis=-1, keepdims=True)
    denom = np.sqrt((a**2).sum(axis=-1) * (b**2).sum(axis=-1))
    corr = _place(np.divide((a * b).sum(axis=-1), denom, out=np.zeros_like(denom), where=denom > 0), T, 12)

    cols = [
        _trailing_return(eq, 3), _trailing_return(eq, 12), vol6, drawdown,
        _trailing_return(ch, 3), _trailing_return(bd, 3), _trailing_return(gd, 3), corr,
    ]
    return np.stack(cols, axis=-1)


def build_features(returns: pd.DataFrame) -> pd.DataFrame:
    """Feature table for a historical return table (columns must include ASSETS)."""
    X = features_array(returns[ASSETS].to_numpy())
    return pd.DataFrame(X, index=returns.index, columns=list(FEATURES))


def forward_return(r: pd.Series, horizon: int = 3) -> pd.Series:
    """Compound return over the next `horizon` months (t+1 ... t+horizon), NaN at the end."""
    level = np.log1p(r).cumsum()
    return np.expm1(level.shift(-horizon) - level)


def downturn_target(r: pd.Series, horizon: int = 3, threshold: float = -0.10) -> pd.Series:
    """1 if the next `horizon` months lose more than |threshold|, 0 otherwise, NaN when unknown."""
    fwd = forward_return(r, horizon)
    return (fwd < threshold).astype(float).where(fwd.notna())
