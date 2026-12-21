"""Pension-fund model: calibration on OAK BV data, 40-year projection, simulation of assets.

The fund has two groups of members, active members and pensioners, rather than
age cohorts: OAK BV and the FSO publish no age distribution of the insured, so a
cohort model would rest on invented ages. Every rate below is estimated from the
2014-2025 OAK BV aggregates, except the pensioners' exit rate (deaths), which is
an explicit assumption.

Used by notebooks 03, 06 and 07 and by the Streamlit app (Requirement 4.9)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class FundParams:
    """Starting values (year 0) and annual growth rates of the simulated fund."""

    start_year: int
    actives0: float                 # number of active members
    pensioners0: float              # number of pensioners
    contrib_per_active0: float      # regulatory contributions, CHF per active member per year
    pension_per_pensioner0: float   # pension paid, CHF per pensioner per year
    liab_per_active0: float         # pension capital of active members, CHF per member
    liab_per_pensioner0: float      # pension capital of pensioners, CHF per pensioner
    tech_prov_ratio: float          # technical provisions as a share of pension capital
    lump_sum_per_retiree0: float    # lump-sum capital paid per new retiree, CHF
    funding_ratio0: float           # assets / liabilities at the start
    growth_actives: float           # per year
    growth_contrib: float           # per active member, per year
    growth_pension: float           # per pensioner, per year
    growth_liab_active: float       # per active member, per year
    growth_liab_pensioner: float    # per pensioner, per year
    retirement_rate: float          # new pensioners per active member per year
    pensioner_exit_rate: float      # share of pensioners leaving each year (deaths): assumption

    @property
    def liabilities0(self) -> float:
        capital = self.actives0 * self.liab_per_active0 + self.pensioners0 * self.liab_per_pensioner0
        return capital * (1 + self.tech_prov_ratio)

    @property
    def assets0(self) -> float:
        return self.funding_ratio0 * self.liabilities0

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: Path) -> "FundParams":
        return cls(**json.loads(Path(path).read_text()))


def cagr(series: pd.Series) -> float:
    """Compound annual growth rate between the first and last value of a yearly series."""
    s = series.dropna().sort_index()
    years = s.index[-1] - s.index[0]
    return float((s.iloc[-1] / s.iloc[0]) ** (1 / years) - 1)


def calibrate(oak_base: pd.DataFrame, oak_ratios: pd.DataFrame, fso: pd.DataFrame | None,
              n_actives: float = 10_000, pensioner_exit_rate: float = 1 / 21) -> tuple[FundParams, pd.DataFrame]:
    """Estimate FundParams from OAK sheet 2 (base data), sheet 3 (ratios) and the FSO key figures.

    The fund is the whole Swiss sector scaled down to n_actives active members.
    Returns the parameters and a table explaining where each one comes from.
    """
    A = oak_base.loc["Anzahl aktive Versicherte"]
    P = oak_base.loc["Anzahl Rentner"]
    contrib = oak_base.loc["Reglementarische Beiträge"] * 1e6
    pensions = oak_base.loc["Rentensumme"] * 1e6
    cap_act = oak_base.loc["Vorsorgekapital aktive Versicherte"] * 1e6
    cap_pen = oak_base.loc["Vorsorgekapital Rentner"] * 1e6
    tech = oak_base.loc["Technische Rückstellungen"] * 1e6
    last = int(A.dropna().index.max())
    scale = n_actives / A[last]

    # New pensioners per active member: P[t+1] = (1 - m) P[t] + r A[t]  =>  r = (P[t+1] - (1 - m) P[t]) / A[t]
    m = pensioner_exit_rate
    r = ((P.shift(-1) - (1 - m) * P) / A).dropna()

    # Lump sums: FSO total benefits (pensions + capital) minus OAK pension payments, same years.
    # They are paid when members retire, so they are expressed per new retiree.
    if fso is not None and "Leistungen" in fso.columns:
        benefits = fso["Leistungen"] * 1e6
        common = benefits.index.intersection(pensions.index)
        lump_ratio = float((benefits[common] / pensions[common] - 1).mean())
        lump_years = f"{min(common)}-{max(common)}"
    else:
        lump_ratio, lump_years = np.nan, "FSO file missing"
    retirements_last = r.mean() * A[last]
    lump_per_retiree = lump_ratio * pensions[last] / retirements_last

    params = FundParams(
        start_year=last + 1,
        actives0=n_actives,
        pensioners0=P[last] * scale,
        contrib_per_active0=contrib[last] / A[last],
        pension_per_pensioner0=pensions[last] / P[last],
        liab_per_active0=cap_act[last] / A[last],
        liab_per_pensioner0=cap_pen[last] / P[last],
        tech_prov_ratio=tech[last] / (cap_act[last] + cap_pen[last]),
        lump_sum_per_retiree0=lump_per_retiree,
        funding_ratio0=float(oak_ratios.loc["ø Deckungsgrad mit einheitlichen Grundlagen", last]),
        growth_actives=cagr(A),
        growth_contrib=cagr(contrib / A),
        growth_pension=cagr(pensions / P),
        growth_liab_active=cagr(cap_act / A),
        growth_liab_pensioner=cagr(cap_pen / P),
        retirement_rate=float(r.mean()),
        pensioner_exit_rate=m,
    )

    first = int(A.dropna().index.min())
    span = f"OAK {first}-{last}"
    source = pd.DataFrame([
        ("actives0", "chosen size of the fund", "-"),
        ("pensioners0", f"OAK {last} pensioner/active ratio x actives0", f"OAK {last}"),
        ("contrib_per_active0", "regulatory contributions / active members", f"OAK {last}"),
        ("pension_per_pensioner0", "pension payments / pensioners", f"OAK {last}"),
        ("liab_per_active0", "pension capital of actives / active members", f"OAK {last}"),
        ("liab_per_pensioner0", "pension capital of pensioners / pensioners", f"OAK {last}"),
        ("tech_prov_ratio", "technical provisions / pension capital", f"OAK {last}"),
        ("lump_sum_per_retiree0", "(FSO total benefits / OAK pensions - 1) x pensions / new retirees", f"FSO {lump_years}, OAK {last}"),
        ("funding_ratio0", "average funding ratio on uniform bases", f"OAK {last}"),
        ("growth_actives", "growth of active members", span),
        ("growth_contrib", "growth of contributions per active member", span),
        ("growth_pension", "growth of pension per pensioner", span),
        ("growth_liab_active", "growth of capital per active member", span),
        ("growth_liab_pensioner", "growth of capital per pensioner", span),
        ("retirement_rate", "(P[t+1] - (1-m) P[t]) / A[t], averaged", span),
        ("pensioner_exit_rate", "ASSUMPTION: about 21 years of pension on average", "-"),
    ], columns=["parameter", "definition", "source"])
    source["value"] = [getattr(params, p) for p in source["parameter"]]
    return params, source


def override(params: FundParams, start_capital: float | None = None,
             contrib_month: float | None = None, pension_month: float | None = None) -> FundParams:
    """Return a copy of the fund with user-chosen starting levels (used by the dashboard).

    Contributions and pensions are total CHF amounts per month in the first year;
    their growth over time keeps the calibrated shape. Pensioners' liabilities
    scale with pensions, so the funding ratio stays consistent.
    """
    p = replace(params)
    if contrib_month is not None:
        p.contrib_per_active0 = contrib_month * 12 / p.actives0
    if pension_month is not None:
        factor = pension_month * 12 / (p.pensioners0 * p.pension_per_pensioner0)
        p.pension_per_pensioner0 *= factor
        p.liab_per_pensioner0 *= factor
    if start_capital is not None:
        p.funding_ratio0 = start_capital / p.liabilities0
    return p


def project(params: FundParams, years: int = 40) -> pd.DataFrame:
    """Annual projection of members, cash flows and liabilities (CHF), independent of markets."""
    t = np.arange(years + 1)
    A = params.actives0 * (1 + params.growth_actives) ** t
    P = np.empty(years + 1)
    P[0] = params.pensioners0
    for k in range(years):
        P[k + 1] = P[k] * (1 - params.pensioner_exit_rate) + params.retirement_rate * A[k]

    contrib = A * params.contrib_per_active0 * (1 + params.growth_contrib) ** t
    pensions = P * params.pension_per_pensioner0 * (1 + params.growth_pension) ** t
    retirements = params.retirement_rate * A
    lump = retirements * params.lump_sum_per_retiree0 * (1 + params.growth_liab_active) ** t
    liab = (A * params.liab_per_active0 * (1 + params.growth_liab_active) ** t
            + P * params.liab_per_pensioner0 * (1 + params.growth_liab_pensioner) ** t) * (1 + params.tech_prov_ratio)
    return pd.DataFrame({
        "year": params.start_year + t,
        "actives": A, "pensioners": P, "retirements": retirements,
        "contributions": contrib, "pensions": pensions, "lump_sums": lump,
        "net_cash_flow": contrib - pensions - lump,
        "liabilities": liab,
    }).set_index("year")


def monthly_flows(projection: pd.DataFrame, months: int | None = None) -> pd.DataFrame:
    """Spread each year's flows evenly over its 12 months; liabilities grow smoothly within the year.

    Row k is month k+1 of the simulation. Flows happen at the end of the month.
    """
    yearly = projection.iloc[:-1]
    n = len(yearly) * 12 if months is None else months
    year_idx = np.minimum(np.arange(n) // 12, len(yearly) - 1)
    out = pd.DataFrame({c: yearly[c].to_numpy()[year_idx] / 12
                        for c in ["contributions", "pensions", "lump_sums", "net_cash_flow"]})
    liab = projection["liabilities"].to_numpy()
    frac = (np.arange(n) % 12 + 1) / 12
    start, end = liab[year_idx], liab[np.minimum(year_idx + 1, len(liab) - 1)]
    out["liabilities"] = start * (end / start) ** frac
    out.index = pd.RangeIndex(1, n + 1, name="month")
    return out


def simulate_assets(portfolio_returns: np.ndarray, flows: pd.DataFrame, assets0: float,
                    surplus_cap: float | None = 1.20, distribute_share: float = 0.5) -> dict:
    """Roll the fund's assets forward month by month.

    portfolio_returns: (months,) for one path or (paths, months) for many.
    Each month: assets grow with the portfolio return, then the net cash flow is added.
    A fund whose assets fall to zero stays at zero (it can no longer pay benefits).

    Surplus distribution: a Swiss fund that holds more than its target reserve passes
    part of the excess on to members (higher interest on savings, higher pensions).
    Once a year (December), if the funding ratio exceeds `surplus_cap`, a share
    `distribute_share` of the excess is credited to members: liabilities rise, and
    pensions and lump sums paid from then on rise in the same proportion. `member_uplift` measures the total increase (0.25 = members' claims
    and benefits 25% higher than without distributions). None switches this off.

    Returns assets, liabilities and funding ratio (paths, months), the month each path
    ran out of money (or -1), and the final member uplift per path.
    """
    R = np.atleast_2d(np.asarray(portfolio_returns, dtype=float))
    n_paths, n_months = R.shape
    contrib = flows["contributions"].to_numpy()[:n_months]
    payouts = (flows["pensions"] + flows["lump_sums"]).to_numpy()[:n_months]
    liab = flows["liabilities"].to_numpy()[:n_months]

    assets = np.empty((n_paths, n_months))
    liabilities = np.empty((n_paths, n_months))
    a = np.full(n_paths, float(assets0))
    scale = np.ones(n_paths)            # cumulative distributions to members
    ruin = np.full(n_paths, -1)
    for k in range(n_months):
        a = np.maximum(a * (1 + R[:, k]) + contrib[k] - payouts[k] * scale, 0.0)
        if surplus_cap is not None and (k + 1) % 12 == 0:
            fr = a / (liab[k] * scale)
            over = fr > surplus_cap
            new_fr = fr[over] - distribute_share * (fr[over] - surplus_cap)
            scale[over] *= fr[over] / new_fr
        newly_ruined = (a == 0) & (ruin < 0)
        ruin[newly_ruined] = k + 1
        assets[:, k] = a
        liabilities[:, k] = liab[k] * scale
    return {"assets": assets, "liabilities": liabilities, "funding_ratio": assets / liabilities,
            "ruin_month": ruin, "member_uplift": scale - 1}
