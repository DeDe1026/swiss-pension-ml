"""Allocation engine: legal constraints, risk-level portfolios and equal risk contribution.

Each risk level has a volatility target, a multiple of the benchmark's volatility.
For each level, the optimiser finds the portfolio closest to the Swiss pension-sector
benchmark that has that volatility and respects the Art. 55 BVV 2 limits. This is
constrained optimisation, not machine learning."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

ASSETS = ["foreign_equity", "swiss_equity", "chf_bonds", "real_estate", "gold", "cash", "residual"]
LEVELS = ["calm", "normal", "high", "very high"]

# Art. 55 BVV 2, as a share of total assets: the dashboard can tighten these, never loosen them
LEGAL_MAX = {"equities": 0.50, "real_estate": 0.30, "alternatives": 0.15, "fx_unhedged": 0.30}


@dataclass
class Constraints:
    equities: float = LEGAL_MAX["equities"]          # Swiss + foreign equities
    real_estate: float = LEGAL_MAX["real_estate"]
    alternatives: float = LEGAL_MAX["alternatives"]  # gold + residual (infrastructure, alternatives)
    fx_unhedged: float = LEGAL_MAX["fx_unhedged"]    # foreign equities + half the residual (see note)
    min_cash: float = 0.01                           # liquidity reserve
    residual: float = 0.09                           # fixed weight of the residual category

    def validate(self) -> None:
        for name, legal in LEGAL_MAX.items():
            if getattr(self, name) > legal + 1e-12:
                raise ValueError(f"{name} limit {getattr(self, name):.0%} exceeds the legal maximum {legal:.0%}")
        if self.residual > self.alternatives:
            raise ValueError("the residual weight alone exceeds the alternatives limit")

    as_dict = asdict


# Note on fx_unhedged: returns are unhedged in CHF. Foreign equities are foreign-currency
# exposure; the residual's return proxy is half foreign equities, so half of it counts too.
# Gold is classified as an alternative investment (Art. 53 BVV 2), not as a currency.


def annual_cov(returns: pd.DataFrame) -> pd.DataFrame:
    """Covariance of monthly returns, annualised, with Ledoit-Wolf shrinkage of the correlations.

    Shrinkage pulls the estimated correlations towards a simpler structure, which makes
    them more stable when there are few months per asset (Ledoit and Wolf, 2004).
    It is applied to standardised returns, so each asset keeps its own measured
    volatility: shrinking raw returns would pull the variance of cash (almost zero)
    towards the average variance of all assets and make cash look risky.
    """
    R = returns[ASSETS].dropna()
    vol = R.std(ddof=1).to_numpy()
    Z = ((R - R.mean()) / vol).to_numpy()
    corr = LedoitWolf().fit(Z).covariance_
    d = np.sqrt(np.diag(corr))
    corr = corr / np.outer(d, d)
    return pd.DataFrame(corr * np.outer(vol, vol) * 12, index=ASSETS, columns=ASSETS)


def portfolio_vol(w, cov) -> float:
    w = np.asarray(w, dtype=float)
    return float(np.sqrt(w @ np.asarray(cov) @ w))


def _linear_constraints(c: Constraints) -> list[dict]:
    i = {a: k for k, a in enumerate(ASSETS)}
    return [
        {"type": "eq", "fun": lambda w: w.sum() - 1},
        {"type": "ineq", "fun": lambda w: c.equities - w[i["foreign_equity"]] - w[i["swiss_equity"]]},
        {"type": "ineq", "fun": lambda w: c.alternatives - w[i["gold"]] - w[i["residual"]]},
        {"type": "ineq", "fun": lambda w: c.fx_unhedged - w[i["foreign_equity"]] - 0.5 * w[i["residual"]]},
    ]


def _bounds(c: Constraints) -> list[tuple]:
    b = {a: (0.0, 1.0) for a in ASSETS}
    b["real_estate"] = (0.0, c.real_estate)
    b["cash"] = (c.min_cash, 1.0)
    b["residual"] = (c.residual, c.residual)
    return [b[a] for a in ASSETS]


def check_weights(w, c: Constraints, tol: float = 1e-6) -> dict:
    """Which limits a weight vector respects (True) or breaks (False)."""
    w = pd.Series(np.asarray(w, dtype=float), index=ASSETS)
    return {
        "sums to 100%": abs(w.sum() - 1) < tol,
        "no short positions": (w >= -tol).all(),
        "equities": w["foreign_equity"] + w["swiss_equity"] <= c.equities + tol,
        "real estate": w["real_estate"] <= c.real_estate + tol,
        "alternatives": w["gold"] + w["residual"] <= c.alternatives + tol,
        "unhedged currency": w["foreign_equity"] + 0.5 * w["residual"] <= c.fx_unhedged + tol,
        "minimum cash": w["cash"] >= c.min_cash - tol,
    }


def project_to_constraints(w_target, c: Constraints) -> np.ndarray:
    """Closest legal portfolio to a given weight vector (used for the benchmark if it breaks a limit)."""
    w0 = np.asarray(w_target, dtype=float)
    res = minimize(lambda w: ((w - w0) ** 2).sum(), np.clip(w0, 0, None) / max(w0.sum(), 1e-12),
                   bounds=_bounds(c), constraints=_linear_constraints(c), method="SLSQP",
                   options={"ftol": 1e-12, "maxiter": 500})
    return res.x


def _extreme_vol(cov, c: Constraints, w_start, sign: int) -> float:
    """Lowest (sign=+1) or highest (sign=-1) volatility reachable within the constraints."""
    covm = np.asarray(cov)
    res = minimize(lambda w: sign * (w @ covm @ w), w_start, bounds=_bounds(c),
                   constraints=_linear_constraints(c), method="SLSQP", options={"ftol": 1e-14, "maxiter": 500})
    return portfolio_vol(res.x, covm)


def feasible_vol_range(cov, w_bench, c: Constraints) -> tuple[float, float]:
    """Lowest and highest portfolio volatility reachable within the constraints."""
    wb = project_to_constraints(w_bench, c)
    return _extreme_vol(cov, c, wb, +1), _extreme_vol(cov, c, wb, -1)


def target_portfolio(target_vol: float, cov, w_bench, c: Constraints,
                     feasible_range: tuple[float, float] | None = None) -> dict:
    """Portfolio closest to the benchmark with the given volatility, within the constraints.

    If the target lies outside the range the constraints allow, it is capped at the
    nearest reachable volatility and the result is flagged. Pass feasible_range when
    calling repeatedly with the same inputs, to avoid recomputing it.
    """
    covm = np.asarray(cov)
    wb = project_to_constraints(w_bench, c)
    lo, hi = feasible_range or feasible_vol_range(covm, wb, c)
    vol = float(np.clip(target_vol, lo, hi))
    cons = _linear_constraints(c) + [{"type": "eq", "fun": lambda w: np.sqrt(w @ covm @ w) - vol}]
    res = minimize(lambda w: ((w - wb) ** 2).sum(), wb, bounds=_bounds(c), constraints=cons,
                   method="SLSQP", options={"ftol": 1e-12, "maxiter": 1000})
    return {"weights": res.x, "target_vol": target_vol, "achieved_vol": portfolio_vol(res.x, covm),
            "capped": not np.isclose(vol, target_vol, atol=1e-6), "feasible_range": (lo, hi),
            "converged": bool(res.success)}


def regime_portfolios(multipliers: dict, cov, w_bench, c: Constraints) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One portfolio per risk level. Returns (weights: level x asset, info: level x diagnostics)."""
    c.validate()
    wb = project_to_constraints(w_bench, c)
    bench_vol = portfolio_vol(wb, cov)
    weights, info = {}, {}
    for level in LEVELS:
        out = target_portfolio(multipliers[level] * bench_vol, cov, wb, c)
        weights[level] = out["weights"]
        info[level] = {"multiplier": multipliers[level], "target_vol": out["target_vol"],
                       "achieved_vol": out["achieved_vol"], "capped": out["capped"], "converged": out["converged"]}
    return pd.DataFrame(weights, index=ASSETS).T, pd.DataFrame(info).T


def erc_portfolio(cov, c: Constraints) -> np.ndarray:
    """Equal risk contribution among the risky assets, as close as the constraints allow.

    Cash is held at its minimum (its volatility is near zero, so ERC would put almost
    everything in it) and the residual at its fixed weight. The five risky assets each
    aim to contribute the same share of portfolio variance.
    """
    covm = np.asarray(cov)
    risky = [ASSETS.index(a) for a in ["foreign_equity", "swiss_equity", "chf_bonds", "real_estate", "gold"]]

    def objective(w):
        rc = w * (covm @ w)                     # each asset's contribution to variance
        target = rc[risky].sum() / len(risky)
        return 1e4 * ((rc[risky] - target) ** 2).sum()

    bounds = _bounds(c)
    bounds[ASSETS.index("cash")] = (c.min_cash, c.min_cash)
    vols = np.sqrt(np.diag(covm))
    w0 = np.zeros(len(ASSETS))
    w0[risky] = (1 / vols[risky]) / (1 / vols[risky]).sum() * (1 - c.min_cash - c.residual)
    w0[ASSETS.index("cash")], w0[ASSETS.index("residual")] = c.min_cash, c.residual
    res = minimize(objective, w0, bounds=bounds, constraints=_linear_constraints(c), method="SLSQP",
                   options={"ftol": 1e-14, "maxiter": 2000})
    return res.x


def risk_contributions(w, cov) -> pd.Series:
    """Share of portfolio variance coming from each asset (sums to 1)."""
    w = np.asarray(w, dtype=float)
    rc = w * (np.asarray(cov) @ w)
    return pd.Series(rc / rc.sum(), index=ASSETS)


def risk_level(prob, thresholds=(0.10, 0.30, 0.50)) -> np.ndarray:
    """Map downturn probabilities to risk-level indices 0..3 (calm, normal, high, very high)."""
    t = np.asarray(thresholds, dtype=float)
    if not np.all(np.diff(t) > 0):
        raise ValueError("thresholds must be strictly increasing")
    return np.searchsorted(t, np.asarray(prob, dtype=float), side="right")
