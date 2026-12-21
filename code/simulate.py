"""Long-horizon simulations: bootstrap paths, apply every strategy, measure the fund.

Shared by notebook 07 and the Streamlit dashboard, so both always give the same
numbers for the same settings (Requirement 4.9).

Bootstrap: whole months are resampled, with all asset classes together, so the
correlations between assets within a month are kept. With block length 1 the
months are drawn independently (i.i.d.); with longer blocks, runs of consecutive
months are kept together, which preserves calm and turbulent periods and the
patterns the forecasting models rely on."""

from __future__ import annotations

import numpy as np
import pandas as pd

import allocation as al
import backtest as bt
import features as f
import pension as pf

BURN_IN = f.LOOKBACK   # months simulated before the horizon so that features exist from the start


def bootstrap_paths(history: np.ndarray, n_paths: int, n_months: int, block: int,
                    rng: np.random.Generator) -> np.ndarray:
    """Circular block bootstrap of monthly return rows.

    history: (months, assets). Each path is built from blocks of `block` consecutive
    historical months starting at random points (wrapping around the end).
    Returns (n_paths, n_months, assets).
    """
    H = len(history)
    n_blocks = -(-n_months // block)
    starts = rng.integers(0, H, size=(n_paths, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % H
    idx = idx.reshape(n_paths, -1)[:, :n_months]
    return history[idx]


def grid_portfolios(cov, w_bench, cons: al.Constraints, grid: np.ndarray = bt.GRID) -> np.ndarray:
    """Legal portfolio for every multiplier on the grid (grid points x assets)."""
    wb = al.project_to_constraints(w_bench, cons)
    rng = al.feasible_vol_range(cov, wb, cons)
    vol = al.portfolio_vol(wb, cov)
    return np.array([al.target_portfolio(m * vol, cov, wb, cons, rng)["weights"] for m in grid])


def weights_from_multipliers(grid_w: np.ndarray, m: np.ndarray, grid: np.ndarray = bt.GRID) -> np.ndarray:
    """Interpolate grid portfolios at multipliers m of any shape; returns m.shape + (assets,)."""
    m = np.clip(m, grid[0], grid[-1])
    pos = (m - grid[0]) / (grid[1] - grid[0])
    i = np.minimum(np.floor(pos).astype(int), len(grid) - 2)
    frac = (pos - i)[..., None]
    return (1 - frac) * grid_w[i] + frac * grid_w[i + 1]


def predict_paths(model, R: np.ndarray) -> np.ndarray:
    """Downturn probability at every month of every path; NaN before the features exist."""
    X = f.features_array(R[..., [al.ASSETS.index(a) for a in f.ASSETS]])
    n, T, k = X.shape
    flat = X.reshape(-1, k)
    ok = ~np.isnan(flat).any(axis=1)
    p = np.full(len(flat), np.nan)
    p[ok] = model.predict_proba(pd.DataFrame(flat[ok], columns=list(f.FEATURES)))[:, 1]
    return p.reshape(n, T)


def run_paths(target: np.ndarray, R: np.ndarray, cost: float = 0.001, max_turnover: float = 0.25) -> dict:
    """Trade towards target weights on every path at once (same rules as the backtest).

    target: (paths, months, assets) or (assets,) for a fixed allocation.
    """
    n, T, K = R.shape
    tgt = np.broadcast_to(target, (n, T, K)) if np.ndim(target) == 1 else target
    cash = al.ASSETS.index("cash")
    rets, cash_w = np.empty((n, T)), np.empty((n, T))
    w = np.array(tgt[:, 0], dtype=float)
    for t in range(T):
        turn = np.zeros(n)
        if t > 0:
            delta = tgt[:, t] - w
            turn = np.abs(delta).sum(axis=1)
            scale = np.minimum(1.0, max_turnover / np.maximum(turn, 1e-12))
            w = w + delta * scale[:, None]
            turn = turn * scale
        rets[:, t] = (w * R[:, t]).sum(axis=1) - cost * turn
        cash_w[:, t] = w[:, cash]
        w = w * (1 + R[:, t])
        w = w / w.sum(axis=1, keepdims=True)
    return {"returns": rets, "cash_weight": cash_w}


def path_stats(rets: np.ndarray, cash_rets: np.ndarray) -> dict:
    """Per-path annualised return, volatility, Sharpe ratio and maximum drawdown."""
    T = rets.shape[1]
    sd = rets.std(axis=1, ddof=1)
    wealth = np.cumprod(1 + rets, axis=1)
    return {
        "ann_return": wealth[:, -1] ** (12 / T) - 1,
        "ann_volatility": sd * np.sqrt(12),
        "sharpe": (rets - cash_rets).mean(axis=1) / sd * np.sqrt(12),
        "max_drawdown": (wealth / np.maximum.accumulate(wealth, axis=1) - 1).min(axis=1),
    }


def summarise(stats: dict, fund: dict, fr_paths: np.ndarray) -> dict:
    """One row of results: medians across paths plus tail and probability measures."""
    return {
        "median ann_return": np.median(stats["ann_return"]),
        "median ann_volatility": np.median(stats["ann_volatility"]),
        "median sharpe": np.median(stats["sharpe"]),
        "median max_drawdown": np.median(stats["max_drawdown"]),
        "median final funding": np.median(fund["final_funding_ratio"]),
        "5% worst final funding": np.percentile(fund["final_funding_ratio"], 5),
        "P(final funding < 100%)": (fund["final_funding_ratio"] < 1).mean(),
        "P(ever below 100%)": (fund["min_funding_ratio"] < 1).mean(),
        "P(ever below 80%)": (fr_paths.min(axis=1) < 0.8).mean(),
        "P(assets run out)": fund["ruined"].mean(),
        "median member uplift": np.median(fund["member_uplift"]),
        "cash shortfall share": fund["cash_shortfall_share"].mean(),
    }


def simulate(history: pd.DataFrame, models: dict, multipliers: dict, thresholds, cov, w_bench,
             cons: al.Constraints, w_erc: np.ndarray, fund: pf.FundParams, n_paths: int = 2000,
             years: int = 40, block: int = 12, cost: float = 0.001, max_turnover: float = 0.25,
             control_multiplier: float | None = None, seed: int = 42, keep_paths: bool = False,
             surplus_cap: float | None = 1.20) -> dict:
    """Run every strategy on the same bootstrapped paths and summarise the results.

    models: {"logit_6m": fitted model, ...}; multipliers: {same keys: {level: value}}.
    Returns a summary table (strategy x measure), funding-ratio percentiles over time
    and, if keep_paths, the raw per-path results.
    """
    rng = np.random.default_rng(seed)
    T = years * 12
    R_all = bootstrap_paths(history[al.ASSETS].to_numpy(), n_paths, BURN_IN + T, block, rng)
    R = R_all[:, BURN_IN:]
    cash_rets = R[..., al.ASSETS.index("cash")]
    flows = pf.monthly_flows(pf.project(fund, years=years), months=T)
    grid_w = grid_portfolios(cov, w_bench, cons)

    targets = {"benchmark": al.project_to_constraints(w_bench, cons), "ERC": np.asarray(w_erc)}
    if control_multiplier is not None:
        targets["control: no forecast, always calm"] = weights_from_multipliers(grid_w, np.array(control_multiplier))
    levels_used = {}
    for name, model in models.items():
        p = predict_paths(model, R_all)[:, BURN_IN - 1: BURN_IN + T - 1]   # decided at the end of the previous month
        level = al.risk_level(p, thresholds)
        m = np.array([multipliers[name][lv] for lv in al.LEVELS])[level]
        targets[name] = weights_from_multipliers(grid_w, m)
        levels_used[name] = np.bincount(level.ravel(), minlength=4) / level.size

    rows, fr_pct, raw = {}, {}, {}
    for name, target in targets.items():
        run = run_paths(target, R, cost, max_turnover)
        stats = path_stats(run["returns"], cash_rets)
        fm = bt.fund_metrics(run["returns"], run["cash_weight"], flows, fund.assets0, surplus_cap=surplus_cap)
        fr = pf.simulate_assets(run["returns"], flows, fund.assets0, surplus_cap)["funding_ratio"]
        rows[name] = summarise(stats, fm, fr)
        fr_pct[name] = np.percentile(fr, [5, 25, 50, 75, 95], axis=0)
        if keep_paths:
            raw[name] = {"stats": stats, "fund": fm, "funding_ratio": fr}
    return {"summary": pd.DataFrame(rows).T, "funding_percentiles": fr_pct,
            "levels": pd.DataFrame(levels_used, index=al.LEVELS).T, "raw": raw}
