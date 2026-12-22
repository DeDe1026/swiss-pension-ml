"""Interactive dashboard: simulate the pension fund under your own settings.

Run from the repository folder, after notebooks 01-07:
    streamlit run app/app.py

It reuses the project's own modules (simulate.py, allocation.py, backtest.py, ...),
so with the base-case settings it reproduces the numbers of notebook 07."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import allocation as al  # noqa: E402
import backtest as bt  # noqa: E402
import bo  # noqa: E402
import pension as pf  # noqa: E402
import simulate as sim  # noqa: E402

P = ROOT / "data" / "processed"
MODEL_LABELS = {"logit": "logistic regression", "tree": "decision tree"}
CONTROL = "control: no forecast, always calm"

st.set_page_config(page_title="Swiss pension fund: ML allocation", layout="wide")


# ---------------------------------------------------------------- data -------
@st.cache_data
def load_data():
    history = pd.read_csv(P / "model_returns.csv", index_col="date", parse_dates=["date"])
    bench_monthly = pd.read_csv(P / "benchmark_weights_monthly.csv", index_col="date", parse_dates=["date"])
    config = json.loads((P / "allocation_config.json").read_text())
    tuned = json.loads((P / "tuned_multipliers_final.json").read_text())
    return history, bench_monthly, config, tuned


@st.cache_resource
def load_model(name: str, target: str):
    return joblib.load(P / "models" / f"{name}_{target}.joblib")


@st.cache_data
def load_fund(scenario: str) -> dict:
    return pf.FundParams.load(P / f"fund_params_{scenario}.json").__dict__


try:
    history, bench_monthly, config, tuned = load_data()
except FileNotFoundError as exc:
    st.error(f"Missing project output: {exc.filename}. Run notebooks 01 to 07 first.")
    st.stop()

DEFAULTS = config["default_multipliers"]
LEGAL = al.LEGAL_MAX
RESIDUAL = config["constraints"]["residual"]


# ---------------------------------------------------------------- state ------
def base_case() -> dict:
    fund = pf.FundParams(**load_fund("mature"))
    return {
        "scenario": "mature", "start_capital": fund.assets0 / 1e6,
        "contrib_month": fund.actives0 * fund.contrib_per_active0 / 12 / 1e6,
        "pension_month": fund.pensioners0 * fund.pension_per_pensioner0 / 12 / 1e6,
        "method": "block bootstrap", "block": 12, "compare_iid": False, "paths": 1000, "years": 40,
        "models": ["logit", "tree"], "target": "6m",
        "t1": 0.10, "t2": 0.30, "t3": 0.50, "use_tuned": True,
        "m_calm": DEFAULTS["calm"], "m_normal": DEFAULTS["normal"], "m_high": DEFAULTS["high"], "m_very high": DEFAULTS["very high"],
        "equities": LEGAL["equities"], "real_estate": LEGAL["real_estate"], "alternatives": LEGAL["alternatives"],
        "fx_unhedged": LEGAL["fx_unhedged"], "min_cash": config["constraints"]["min_cash"],
        "cost_bps": 10, "max_turnover": 0.25, "surplus_cap": 1.20,
    }


def reset():
    for k, v in base_case().items():
        st.session_state[k] = v
    st.session_state.pop("retuned", None)
    st.session_state.pop("results", None)


if "scenario" not in st.session_state:
    reset()
if st.session_state.pop("switch_to_tuned", False):   # set by the re-tune button, applied before the widgets exist
    st.session_state["use_tuned"] = True


def scenario_changed():
    fund = pf.FundParams(**load_fund(st.session_state["scenario"]))
    st.session_state["start_capital"] = fund.assets0 / 1e6
    st.session_state["contrib_month"] = fund.actives0 * fund.contrib_per_active0 / 12 / 1e6
    st.session_state["pension_month"] = fund.pensioners0 * fund.pension_per_pensioner0 / 12 / 1e6


# ---------------------------------------------------------------- sidebar ----
sb = st.sidebar
sb.button("Reset to base case", on_click=reset, width="stretch")

sb.header("Pension fund")
sb.radio("Starting point", ["base", "mature"], key="scenario", on_change=scenario_changed, horizontal=True,
         help="Calibrated on OAK BV / FSO data. Mature: more pensioners, shrinking workforce.")
sb.number_input("Starting capital (CHF million)", min_value=10.0, step=50.0, key="start_capital")
sb.number_input("Contributions received per month (CHF million)", min_value=0.0, step=0.5, key="contrib_month")
sb.number_input("Pensions paid per month (CHF million)", min_value=0.0, step=0.5, key="pension_month")
sb.slider("Surplus distributed above funding ratio", 1.05, 1.50, step=0.05, key="surplus_cap",
          help="Once a year, half of the excess above this level goes to members.")

sb.header("Simulation")
sb.radio("Resampling", ["block bootstrap", "i.i.d. bootstrap"], key="method")
sb.slider("Block length (months)", 2, 36, key="block", disabled=st.session_state["method"] != "block bootstrap")
sb.checkbox("Also run the other resampling method and compare", key="compare_iid")
sb.slider("Number of paths", 200, 2000, step=100, key="paths")
sb.slider("Horizon (years)", 5, 40, key="years")

sb.header("Forecasting model")
sb.multiselect("Models", list(MODEL_LABELS), format_func=MODEL_LABELS.get, key="models")
sb.radio("Downturn target", ["3m", "6m"], key="target", horizontal=True,
         format_func=lambda t: {"3m": "3 months (planned)", "6m": "6 months"}[t])

sb.header("Risk thresholds")
sb.caption("Downturn probability separating calm | normal | high | very high")
sb.slider("calm / normal", 0.01, 0.98, step=0.01, key="t1")
sb.slider("normal / high", 0.02, 0.99, step=0.01, key="t2")
sb.slider("high / very high", 0.03, 1.00, step=0.01, key="t3")

sb.header("Volatility targets")
sb.caption("Multiple of the benchmark's volatility for each risk level. Weights are then chosen by the optimiser.")
sb.checkbox("Use the multipliers tuned by Bayesian optimisation", key="use_tuned")
for lv in al.LEVELS:
    sb.slider(lv, 0.40, 1.40, step=0.025, key=f"m_{lv}", disabled=st.session_state["use_tuned"])
retune = sb.button("Re-tune multipliers for these settings", width="stretch",
                   help="Bayesian optimisation on the 2010-2026 backtest with the current limits and thresholds (about 20 s per model).")

sb.header("Investment limits (Art. 55 BVV 2)")
sb.caption("You can tighten the legal limits, not exceed them.")
sb.slider("Equities, max", 0.0, LEGAL["equities"], step=0.01, key="equities")
sb.slider("Real estate, max", 0.0, LEGAL["real_estate"], step=0.01, key="real_estate")
sb.slider("Alternatives incl. gold, max", float(np.ceil(RESIDUAL * 100) / 100), LEGAL["alternatives"], step=0.01, key="alternatives")
sb.slider("Unhedged foreign currency, max", 0.05, LEGAL["fx_unhedged"], step=0.01, key="fx_unhedged")
sb.slider("Minimum cash", 0.0, 0.20, step=0.005, key="min_cash")
sb.slider("Trading cost (basis points of amount traded)", 0, 50, key="cost_bps")
sb.slider("Maximum turnover per month", 0.05, 1.00, step=0.05, key="max_turnover")

run = sb.button("Run simulation", type="primary", width="stretch")

# ---------------------------------------------------------------- checks -----
S = st.session_state
st.title("Swiss pension fund: machine-learning asset allocation")
st.caption("Explore the 40-year simulations of the project under your own assumptions. "
           "Reset restores the base case reported in the paper.")

problems = []
thresholds = (S["t1"], S["t2"], S["t3"])
if not (S["t1"] < S["t2"] < S["t3"]):
    problems.append("Risk thresholds must increase: calm/normal < normal/high < high/very high.")
manual = {lv: S[f"m_{lv}"] for lv in al.LEVELS}
if not S["use_tuned"] and not (manual["calm"] >= manual["normal"] >= manual["high"] >= manual["very high"]):
    problems.append("Volatility multipliers must not increase with risk: calm ≥ normal ≥ high ≥ very high.")
if not S["models"]:
    problems.append("Choose at least one model.")
limits = {k: S[k] for k in ["equities", "real_estate", "alternatives", "fx_unhedged", "min_cash"]}
cons = al.Constraints(**limits, residual=RESIDUAL)
try:
    cons.validate()
except ValueError as exc:
    problems.append(str(exc))
for p in problems:
    st.error(p)
st.session_state.setdefault("retuned", {})


# ---------------------------------------------------------------- re-tune ----
@st.cache_data(show_spinner=False)
def retune_multipliers(model: str, target: str, limits_items: tuple, thresholds: tuple, cost: float, max_turnover: float) -> dict:
    lim = dict(limits_items)
    years = range(2010, history.index[-1].year + 1)
    inputs = bt.yearly_inputs(history, bench_monthly, years, limits=lim)
    B = bt.Backtest(history, inputs, "2010-02-28", history.index[-1])
    probs = pd.read_csv(P / f"ml_oos_probabilities_{target}.csv", index_col="date", parse_dates=["date"])[f"p_{model}"]

    def objective(x):
        w, _ = B.ml_target_weights(probs, bt.multipliers_from_x(x), thresholds)
        return bt.sharpe(B.run(w, cost, max_turnover)["returns"], B.cash)

    return {k: float(v) for k, v in bt.multipliers_from_x(bo.bayes_opt(objective, bt.BO_BOUNDS)["x"]).items()}


if retune and not problems:
    S["retuned"] = {}
    for m in S["models"]:
        with st.spinner(f"Tuning the multipliers for the {MODEL_LABELS[m]} (Bayesian optimisation)..."):
            S["retuned"][m] = retune_multipliers(m, S["target"], tuple(sorted(limits.items())), thresholds,
                                                 S["cost_bps"] / 1e4, S["max_turnover"])
    S["switch_to_tuned"] = True
    S["retune_message"] = "Multipliers re-tuned for the current settings; they are used in the next run."
    st.rerun()

if "retune_message" in S:
    st.success(S.pop("retune_message"))


def multipliers_for(model: str) -> dict:
    if not S["use_tuned"]:
        return manual
    if S.get("retuned", {}).get(model):
        return S["retuned"][model]
    return tuned[f"{model}_{S['target']}"]


# ---------------------------------------------------------------- run --------
def simulate_once(block: int) -> dict:
    fund = pf.override(pf.FundParams(**load_fund(S["scenario"])), start_capital=S["start_capital"] * 1e6,
                       contrib_month=S["contrib_month"] * 1e6, pension_month=S["pension_month"] * 1e6)
    models = {MODEL_LABELS[m]: load_model(m, S["target"]) for m in S["models"]}
    mult = {MODEL_LABELS[m]: multipliers_for(m) for m in S["models"]}
    cov = al.annual_cov(history)
    w_bench = np.array([config["benchmark_weights"][a] for a in al.ASSETS])
    return sim.simulate(history, models, mult, thresholds, cov, w_bench, cons, al.erc_portfolio(cov, cons), fund,
                        n_paths=S["paths"], years=S["years"], block=block, cost=S["cost_bps"] / 1e4,
                        max_turnover=S["max_turnover"], control_multiplier=DEFAULTS["calm"],
                        surplus_cap=S["surplus_cap"], seed=42)


if run and not problems:
    main_block = S["block"] if S["method"] == "block bootstrap" else 1
    with st.spinner("Simulating..."):
        results = {S["method"]: simulate_once(main_block)}
        if S["compare_iid"]:
            other = "i.i.d. bootstrap" if S["method"] == "block bootstrap" else "block bootstrap"
            results[other] = simulate_once(1 if other == "i.i.d. bootstrap" else S["block"])
    S["results"] = {"runs": results, "main": S["method"], "years": S["years"], "paths": S["paths"],
                    "multipliers": {MODEL_LABELS[m]: multipliers_for(m) for m in S["models"]}}

# ---------------------------------------------------------------- output -----
cov_now = al.annual_cov(history)
w_bench_now = np.array([config["benchmark_weights"][a] for a in al.ASSETS])
if not problems:
    with st.expander("Portfolio for each risk level with the current limits (weights are a result, not an input)"):
        rows, notes = {}, []
        mult_show = multipliers_for(S["models"][0]) if S["models"] else DEFAULTS
        w_tab, info = al.regime_portfolios(mult_show, cov_now, w_bench_now, cons)
        st.dataframe(w_tab.style.format("{:.1%}"), width="stretch")
        capped = info.index[info["capped"].astype(bool)].tolist()
        if capped:
            st.warning(f"Volatility target not reachable within the limits for: {', '.join(capped)}. "
                       "The closest legal portfolio is used.")

if "results" not in S:
    st.info("Choose your settings in the sidebar and press **Run simulation**.")
    st.stop()

res = S["results"]
main = res["runs"][res["main"]]
summary = main["summary"]
st.subheader(f"Results: {res['paths']} paths × {res['years']} years, {res['main']}")

pct_cols = [c for c in summary.columns if c != "median sharpe"]
st.dataframe(summary.style.format({c: "{:.1%}" for c in pct_cols} | {"median sharpe": "{:.2f}"}), width="stretch")

col1, col2 = st.columns(2)
with col1:
    fig, ax = plt.subplots(figsize=(6, 4))
    years_axis = np.arange(1, res["years"] * 12 + 1) / 12
    for name, p in main["funding_percentiles"].items():
        if name == CONTROL:
            continue
        line, = ax.plot(years_axis, p[2], label=name)
        ax.fill_between(years_axis, p[0], p[4], color=line.get_color(), alpha=0.08)
    ax.axhline(1, color="black", linewidth=0.8)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("years")
    ax.set_title("Funding ratio: median and 5–95% band")
    ax.legend(fontsize=7)
    st.pyplot(fig)
with col2:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(summary["P(final funding < 100%)"], summary["median member uplift"])
    for name, row in summary.iterrows():
        ax.annotate(name.replace("control: ", ""), (row["P(final funding < 100%)"], row["median member uplift"]), fontsize=7)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("probability of ending underfunded (risk)")
    ax.set_ylabel("median member uplift (benefit)")
    ax.set_title("Risk for the fund vs. benefit for members")
    st.pyplot(fig)

st.markdown("**Share of months in each risk level**")
st.dataframe(main["levels"].style.format("{:.0%}"), width="stretch")

if len(res["runs"]) > 1:
    st.subheader("Block vs. i.i.d. resampling")
    st.caption("Median Sharpe ratio minus the no-forecast control. If the edge is similar under both methods, "
               "it does not come from patterns over time.")
    comp = pd.DataFrame({method: r["summary"]["median sharpe"] - r["summary"].loc[CONTROL, "median sharpe"]
                         for method, r in res["runs"].items()}).drop(index=CONTROL)
    st.dataframe(comp.style.format("{:+.3f}"), width="stretch")

st.markdown("**Volatility multipliers used**")
st.dataframe(pd.DataFrame(res["multipliers"]).T[al.LEVELS].style.format("{:.3f}"), width="stretch")
