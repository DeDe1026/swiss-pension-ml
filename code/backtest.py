"""Historical backtest engine: yearly inputs, strategy weights, trading with costs, metrics.

Timing: the weights chosen at the end of month t (using information up to t) are
held during month t+1. The covariance matrix and the benchmark are updated once a
year, in January, from data available at the end of the previous year."""

from __future__ import annotations

import numpy as np
import pandas as pd

import allocation as al

GRID = np.round(np.arange(0.40, 1.4001, 0.025), 3)   # volatility multipliers precomputed each year
LEVELS = al.LEVELS


def yearly_inputs(returns: pd.DataFrame, bench_monthly: pd.DataFrame, years, window: int = 60,
                  grid: np.ndarray = GRID, limits: dict | None = None) -> dict:
    """For each year: covariance (previous `window` months), benchmark, constraints,
    the portfolio for every multiplier on the grid, and the ERC portfolio.

    limits: optional tighter limits (equities, real_estate, alternatives, fx_unhedged,
    min_cash); the residual weight always follows that year's benchmark."""
    out = {}
    for year in years:
        hist = returns.loc[: f"{year - 1}-12-31"].tail(window)
        cov = al.annual_cov(hist)
        wb = bench_monthly.loc[f"{year}-01-01": f"{year}-12-31", al.ASSETS].iloc[0].to_numpy()
        cons = al.Constraints(**(limits or {}), residual=float(wb[al.ASSETS.index("residual")]))
        wb = al.project_to_constraints(wb, cons)
        rng = al.feasible_vol_range(cov, wb, cons)
        bench_vol = al.portfolio_vol(wb, cov)
        weights = np.array([al.target_portfolio(m * bench_vol, cov, wb, cons, rng)["weights"] for m in grid])
        out[year] = {"cov": cov, "bench": wb, "cons": cons, "bench_vol": bench_vol, "range": rng,
                     "grid_weights": weights, "erc": al.erc_portfolio(cov, cons)}
    return out


def interpolate_weights(grid_weights: np.ndarray, m: np.ndarray, grid: np.ndarray = GRID) -> np.ndarray:
    """Weights for multipliers m (one per month) by linear interpolation between grid points.

    A mix of two legal portfolios is legal too, since every limit is linear.
    grid_weights: (months, grid points, assets). Returns (months, assets).
    """
    m = np.clip(np.asarray(m, dtype=float), grid[0], grid[-1])
    pos = (m - grid[0]) / (grid[1] - grid[0])
    i = np.minimum(np.floor(pos).astype(int), len(grid) - 2)
    frac = (pos - i)[:, None]
    rows = np.arange(len(m))
    return (1 - frac) * grid_weights[rows, i] + frac * grid_weights[rows, i + 1]


class Backtest:
    """Holds the aligned data for one backtest period and runs strategies on it."""

    def __init__(self, returns: pd.DataFrame, inputs: dict, start: str, end: str):
        r = returns.loc[start:end, al.ASSETS]
        self.months = r.index                                  # months in which weights are held
        self.R = r.to_numpy()
        self.cash = returns.loc[self.months, "cash"].to_numpy()
        self.decision = self.months - pd.offsets.MonthEnd(1)   # when each month's weights were chosen
        years = self.months.year
        self.grid_weights = np.stack([inputs[y]["grid_weights"] for y in years])
        self.bench = np.stack([inputs[y]["bench"] for y in years])
        self.erc = np.stack([inputs[y]["erc"] for y in years])

    def ml_target_weights(self, probs: pd.Series, multipliers: dict | pd.DataFrame,
                          thresholds=(0.10, 0.30, 0.50)) -> tuple[np.ndarray, np.ndarray]:
        """Target weights from downturn probabilities.

        multipliers: one dict for the whole period, or a DataFrame (year x level) whose
        row for each year is used (walk-forward tuning).
        """
        p = probs.reindex(self.decision).to_numpy()
        if np.isnan(p).any():
            raise ValueError("missing probabilities for some decision months")
        level = al.risk_level(p, thresholds)
        if isinstance(multipliers, pd.DataFrame):
            table = multipliers.loc[self.months.year, LEVELS].to_numpy()
            m = table[np.arange(len(level)), level]
        else:
            m = np.array([multipliers[LEVELS[k]] for k in level])
        return interpolate_weights(self.grid_weights, m), level

    def run(self, target: np.ndarray, cost: float = 0.001, max_turnover: float = 0.25, mask=None) -> dict:
        """Hold the portfolio month by month, trading towards the target each month.

        - Weights drift with returns between rebalancing dates.
        - At most `max_turnover` (sum of absolute weight changes) is traded per month.
        - Trading costs `cost` per unit of turnover (0.001 = 0.10%) reduce the return.
        mask: optional boolean array selecting a sub-period (used by the tuning).
        """
        R, tgt = self.R, target
        if mask is not None:
            R, tgt = R[mask], target[mask]
        n = len(R)
        held = np.empty_like(tgt)
        rets, turnover = np.empty(n), np.empty(n)
        w = tgt[0].copy()
        for t in range(n):
            delta = tgt[t] - w
            turn = np.abs(delta).sum()
            if turn > max_turnover:
                delta *= max_turnover / turn
                turn = max_turnover
            w = w + delta if t > 0 else tgt[0].copy()
            turn = turn if t > 0 else 0.0
            held[t] = w
            rets[t] = w @ R[t] - cost * turn
            turnover[t] = turn
            w = w * (1 + R[t])
            w = w / w.sum()
        return {"returns": rets, "turnover": turnover, "weights": held}


def sharpe(returns: np.ndarray, cash: np.ndarray) -> float:
    """Annualised Sharpe ratio of monthly returns over the cash return."""
    excess = returns - cash
    sd = returns.std(ddof=1)
    return float(excess.mean() / sd * np.sqrt(12)) if sd > 0 else np.nan


def multipliers_from_x(x) -> dict:
    """Map the 4 tuning variables to ordered multipliers: very high <= high <= normal <= calm.

    x[0] is the very-high multiplier, x[1..3] the steps up to high, normal and calm.
    Steps are non-negative, so a riskier forecast never leads to a riskier portfolio.
    """
    a, b, c, d = x
    return {"very high": a, "high": a + b, "normal": a + b + c, "calm": a + b + c + d}


BO_BOUNDS = [(0.40, 1.00), (0.0, 0.25), (0.0, 0.25), (0.0, 0.25)]


def fund_metrics(returns: np.ndarray, cash_weights: np.ndarray, flows: pd.DataFrame, assets0: float,
                 cash_horizon: int = 12, surplus_cap: float | None = 1.20) -> dict:
    """Funding and liquidity outcomes of portfolio returns applied to the pension fund.

    returns, cash_weights: (months,) or (paths, months). Returns one value per path.
    - final / minimum funding ratio, share of months below 100%
    - member uplift: how much higher members' claims and benefits end up thanks to
      surplus distributions (see pension.simulate_assets)
    - liquidity: in months when the fund pays out more than it receives, the share of
      months in which its cash holding did not cover `cash_horizon` months of that net
      outflow, so it would have to sell other investments to keep paying benefits
    """
    import pension as pf

    R = np.atleast_2d(returns)
    W = np.atleast_2d(cash_weights)
    sim = pf.simulate_assets(R, flows, assets0, surplus_cap)
    fr = sim["funding_ratio"]
    # payouts in month k use the distribution level reached at the end of month k-1
    level_after = sim["liabilities"] / flows["liabilities"].to_numpy()[: R.shape[1]]
    scale = np.concatenate([np.ones((R.shape[0], 1)), level_after[:, :-1]], axis=1)
    payouts = (flows["pensions"] + flows["lump_sums"]).to_numpy()[: R.shape[1]]
    cf = flows["contributions"].to_numpy()[: R.shape[1]] - payouts * scale
    outflow = cf < 0
    assets_before = np.concatenate([np.full((R.shape[0], 1), assets0), sim["assets"][:, :-1]], axis=1)
    cash_short = (W * assets_before < -cf * cash_horizon) & outflow
    n_out = outflow.sum(axis=1)
    share_short = np.where(n_out > 0, cash_short.sum(axis=1) / np.maximum(n_out, 1), 0.0)
    return {
        "final_funding_ratio": fr[:, -1],
        "min_funding_ratio": fr.min(axis=1),
        "months_underfunded": (fr < 1).mean(axis=1),
        "cash_shortfall_share": share_short,
        "ruined": sim["ruin_month"] > 0,
        "member_uplift": sim["member_uplift"],
    }
