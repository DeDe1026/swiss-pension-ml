"""Bayesian optimisation with a Gaussian-process surrogate and expected improvement.

Used to tune the four volatility multipliers: each evaluation of the objective is a
full backtest, so a method that needs few evaluations is preferred. The Gaussian
process models the objective from the points tried so far; expected improvement
picks the next point, balancing promising regions against unexplored ones."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel


def expected_improvement(mu: np.ndarray, sd: np.ndarray, best: float, xi: float = 0.01) -> np.ndarray:
    """How much each candidate is expected to beat the best value so far (for maximisation).

    High where the predicted mean is high (exploitation) or where the GP is uncertain
    (exploration). xi is a small margin that favours exploration slightly.
    """
    sd = np.maximum(sd, 1e-12)
    z = (mu - best - xi) / sd
    return (mu - best - xi) * norm.cdf(z) + sd * norm.pdf(z)


def bayes_opt(objective, bounds, n_init: int = 8, n_iter: int = 22, n_candidates: int = 2000,
              seed: int = 42) -> dict:
    """Maximise `objective` over a box.

    bounds: list of (low, high) per dimension.
    1. Evaluate n_init random points.
    2. Repeat n_iter times: fit a GP to all results, score n_candidates random points
       by expected improvement, evaluate the best one.
    Returns the best point, its value and the full history.
    """
    rng = np.random.default_rng(seed)
    lo, hi = np.array(bounds, dtype=float).T
    X = rng.uniform(lo, hi, size=(n_init, len(lo)))
    y = np.array([objective(x) for x in X])

    kernel = ConstantKernel(1.0) * Matern(length_scale=(hi - lo) / 3, length_scale_bounds=(1e-2, 1e2), nu=2.5) \
        + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-8, 1e-1))
    for _ in range(n_iter):
        gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=2, random_state=seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            gp.fit((X - lo) / (hi - lo), y)
        cand = rng.uniform(lo, hi, size=(n_candidates, len(lo)))
        mu, sd = gp.predict((cand - lo) / (hi - lo), return_std=True)
        x_next = cand[np.argmax(expected_improvement(mu, sd, y.max()))]
        X = np.vstack([X, x_next])
        y = np.append(y, objective(x_next))

    history = pd.DataFrame(X, columns=[f"x{i}" for i in range(X.shape[1])])
    history["value"] = y
    history["best_so_far"] = np.maximum.accumulate(y)
    best = int(np.argmax(y))
    return {"x": X[best], "value": float(y[best]), "history": history}
