"""Shared helper functions for the Swiss pension-fund ML project.

Every function used by more than one notebook lives here (Requirement 4.9)."""

from __future__ import annotations

import io
import time
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------


def project_root(start: Path | None = None) -> Path:
    """Return the repository root: the first parent folder containing requirements.txt.

    This avoids absolute paths, so the code runs on any machine (shipping guidelines).
    """
    here = (start or Path.cwd()).resolve()
    for folder in [here, *here.parents]:
        if (folder / "requirements.txt").exists():
            return folder
    raise FileNotFoundError(
        "Could not find the project root (no requirements.txt above "
        f"{here}). Start Jupyter from inside the repository."
    )


ROOT = project_root()
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "figures"


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


# ---------------------------------------------------------------------------
# Yahoo Finance
# ---------------------------------------------------------------------------


def safe_filename(ticker: str) -> str:
    """Turn a ticker such as '^SSMI' or 'CHF=X' into a file-system-safe name."""
    return (
        ticker.replace("^", "IDX_")
        .replace("=", "_")
        .replace("/", "_")
        .replace(".", "_")
    )


def fetch_yahoo(ticker: str, refresh: bool = False, pause: float = 0.5) -> pd.DataFrame | None:
    """Download the full daily history of one ticker from Yahoo Finance, with a local cache.

    Prices are dividend- and split-adjusted (auto_adjust=True), so for a
    distributing ETF the 'Close' column approximates a total-return series
    (net of the fund's fees).

    The raw file is saved to data/raw/yahoo/<ticker>.csv. If that file already
    exists and refresh is False, it is read back instead of downloading again,
    so re-running the notebook gives identical numbers.

    Returns None if Yahoo has no data for the ticker.
    """
    out_dir = ensure_dir(DATA_RAW / "yahoo")
    path = out_dir / f"{safe_filename(ticker)}.csv"

    if path.exists() and not refresh:
        return pd.read_csv(path, index_col="date", parse_dates=["date"])

    import yfinance as yf  # imported here so the module loads even without yfinance

    try:
        df = yf.Ticker(ticker).history(period="max", auto_adjust=True, actions=True)
    except Exception as exc:  # network errors, unknown tickers, Yahoo changes
        print(f"  {ticker}: download failed ({type(exc).__name__}: {exc})")
        return None
    finally:
        time.sleep(pause)  # be polite to Yahoo's servers

    if df is None or df.empty or "Close" not in df.columns:
        print(f"  {ticker}: no data returned")
        return None

    idx = pd.to_datetime(df.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)  # keep the exchange's local calendar date
    df.index = idx.normalize()
    df.index.name = "date"

    keep = [c for c in ["Close", "Volume", "Dividends"] if c in df.columns]
    df = df[keep].sort_index()
    df = df[~df.index.duplicated(keep="last")]
    df.to_csv(path)
    return df


# ---------------------------------------------------------------------------
# Swiss National Bank data portal
# ---------------------------------------------------------------------------

SNB_URL = "https://data.snb.ch/api/cube/{cube}/data/csv/en"


def fetch_snb_cube(cube: str, refresh: bool = False, timeout: int = 60) -> Path:
    """Download one SNB data-portal cube as CSV and save the raw text to data/raw/snb/.

    The raw file is kept unchanged so that the cleaning steps are visible in code.
    """
    out_dir = ensure_dir(DATA_RAW / "snb")
    path = out_dir / f"{cube}.csv"
    if path.exists() and not refresh:
        return path

    import requests

    response = requests.get(SNB_URL.format(cube=cube), timeout=timeout)
    response.raise_for_status()
    path.write_bytes(response.content)
    return path


def read_snb_cube(path: Path) -> pd.DataFrame:
    """Parse a raw SNB cube CSV into a tidy long table.

    The file starts with a few metadata lines (CubeId, PublishingDate), then a
    blank line, then a semicolon-separated table whose header begins with
    "Date". Dimension columns are named D0, D1, ...; the last column is Value.
    Monthly dates 'YYYY-MM' are converted to month-end timestamps.
    """
    text = Path(path).read_text(encoding="utf-8-sig")
    lines = text.splitlines()
    try:
        start = next(i for i, line in enumerate(lines) if line.strip('"').startswith("Date"))
    except StopIteration as exc:
        raise ValueError(f"{path}: no 'Date' header found; is this an SNB cube CSV?") from exc

    df = pd.read_csv(io.StringIO("\n".join(lines[start:])), sep=";", dtype=str)
    df["Value"] = pd.to_numeric(df["Value"], errors="coerce")

    raw_dates = df["Date"].astype(str)
    if raw_dates.str.fullmatch(r"\d{4}-\d{2}").all():
        df["Date"] = pd.to_datetime(raw_dates, format="%Y-%m") + pd.offsets.MonthEnd(0)
    else:
        df["Date"] = pd.to_datetime(raw_dates)
    return df


def snb_series(df: pd.DataFrame, **dims: str) -> pd.Series:
    """Select one series from a tidy SNB cube, e.g. snb_series(df, D0='10J').

    Returns a date-indexed Series without missing values.
    """
    mask = pd.Series(True, index=df.index)
    for column, value in dims.items():
        mask &= df[column] == value
    name = "_".join(dims.values())
    out = df.loc[mask].set_index("Date")["Value"].dropna().sort_index()
    out.name = name
    return out


def snb_publishing_date(path: Path) -> str:
    """Return the 'PublishingDate' stamp in the header of a raw SNB file (for the paper)."""
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines()[:5]:
        if line.startswith('"PublishingDate"'):
            return line.split(";")[1].strip('"')
    return "unknown"


# ---------------------------------------------------------------------------
# Data-quality checks
# ---------------------------------------------------------------------------


def coverage(series: pd.Series, name: str | None = None) -> dict:
    """Summarise how much usable history one price or rate series has.

    - first / last date and length in years
    - number of observations
    - largest gap between two consecutive observations (calendar days)
    - share of observations identical to the previous one (stale prices),
      which flags illiquid or forward-filled series
    """
    s = series.dropna().sort_index()
    if s.empty:
        return {"series": name or series.name, "first": None, "last": None, "years": 0.0,
                "n_obs": 0, "max_gap_days": None, "stale_share": None}
    gaps = s.index.to_series().diff().dt.days
    return {
        "series": name or series.name,
        "first": s.index[0].date(),
        "last": s.index[-1].date(),
        "years": round((s.index[-1] - s.index[0]).days / 365.25, 1),
        "n_obs": int(s.size),
        "max_gap_days": int(gaps.max()) if s.size > 1 else 0,
        "stale_share": round(float((s.diff() == 0).mean()), 3),
    }


def check_manual_files(spec: list[dict]) -> pd.DataFrame:
    """Check which manually downloaded files are present in data/raw/manual/.

    Each entry of spec needs 'file', 'source' and 'url'.
    """
    manual_dir = ensure_dir(DATA_RAW / "manual")
    rows = []
    for item in spec:
        present = (manual_dir / item["file"]).exists()
        rows.append({**item, "present": present})
    return pd.DataFrame(rows)


def set_seed(seed: int = 42) -> np.random.Generator:
    """Fix the random seed for reproducible results and return a NumPy generator."""
    import random

    random.seed(seed)
    np.random.seed(seed)
    return np.random.default_rng(seed)


# ---------------------------------------------------------------------------
# Monthly returns and performance statistics (notebook 02 onwards)
# ---------------------------------------------------------------------------


def load_yahoo_close(ticker: str) -> pd.Series:
    """Read the saved daily adjusted close of one ticker (run notebook 01 first)."""
    path = DATA_RAW / "yahoo" / f"{safe_filename(ticker)}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run 01_get_data.ipynb first.")
    s = pd.read_csv(path, index_col="date", parse_dates=["date"])["Close"]
    s.name = ticker
    return s.dropna()


def month_end(series: pd.Series) -> pd.Series:
    """Last available observation of each calendar month, indexed at the month end.

    Months without any observation stay missing rather than being filled.
    """
    out = series.dropna().resample("ME").last()
    out.name = series.name
    return out


def to_returns(prices: pd.Series) -> pd.Series:
    """Simple period returns from a price series (first value is dropped)."""
    return prices.pct_change(fill_method=None).dropna()


def splice(primary: pd.Series, backfill: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Use primary wherever it exists and backfill only for earlier months.

    Returns the spliced return series and a same-index Series of source labels.
    """
    first = primary.dropna().index.min()
    early = backfill.loc[backfill.index < first].dropna()
    out = pd.concat([early, primary.dropna()]).sort_index()
    source = pd.Series(
        np.where(out.index < first, str(backfill.name), str(primary.name)), index=out.index
    )
    out.name = primary.name
    return out, source


def max_drawdown(returns: pd.Series) -> float:
    """Largest peak-to-trough fall of the cumulative wealth path (a negative number)."""
    wealth = (1 + returns).cumprod()
    return float((wealth / wealth.cummax() - 1).min())


def annual_stats(returns: pd.DataFrame, rf: pd.Series | None = None, periods: int = 12) -> pd.DataFrame:
    """Annualised performance table for monthly returns, one row per column.

    Sharpe ratio uses the excess return over rf (the cash return) when given.
    """
    rows = {}
    for name, r in returns.items():
        r = r.dropna()
        ann_ret = (1 + r).prod() ** (periods / len(r)) - 1
        ann_vol = r.std() * np.sqrt(periods)
        excess = r - rf.reindex(r.index).fillna(0) if rf is not None else r
        sharpe = excess.mean() / r.std() * np.sqrt(periods) if r.std() > 0 else np.nan
        rows[name] = {
            "ann_return": ann_ret,
            "ann_volatility": ann_vol,
            "sharpe": sharpe,
            "max_drawdown": max_drawdown(r),
            "worst_month": r.min(),
            "skewness": r.skew(),
            "months": len(r),
        }
    return pd.DataFrame(rows).T


def fix_price_jumps(prices: pd.Series, max_move: float = 0.4) -> tuple[pd.Series, pd.DataFrame]:
    """Remove one-day price jumps that can only be data errors (unadjusted splits, scale changes).

    A daily move below -max_move or above +max_move / (1 - max_move) (e.g. -40% / +67%) is
    impossible for the diversified ETFs and large companies used here, so it is treated
    as an error: all earlier prices are rescaled so that the jump becomes a 0% day.
    The true return of that single day is lost, which is negligible at monthly frequency.

    Returns the corrected prices and a table of the corrections made.
    """
    p = prices.dropna().astype(float).copy()
    ratio = p / p.shift(1)
    bad = ratio[(ratio < 1 - max_move) | (ratio > 1 / (1 - max_move))]
    fixes = []
    for date, r in bad.items():
        p.loc[p.index < date] *= r
        fixes.append({"series": prices.name, "date": date.date(), "jump": r - 1})
    return p, pd.DataFrame(fixes, columns=["series", "date", "jump"])


# ---------------------------------------------------------------------------
# OAK BV and FSO pension statistics (notebook 03)
# ---------------------------------------------------------------------------

OAK_FILE = "oak_datenauswertung_2025.xlsx"
FSO_FILE = "fso_pension_fund_statistics.csv"
_OAK_FIRST_BLOCK = ("alle Vorsorgeeinrichtungen", "toutes les institutions de prévoyance")


def read_oak_block(sheet: str, path: Path | None = None) -> pd.DataFrame:
    """Read the 'all pension institutions' block of one sheet of the OAK BV data file.

    Every sheet has the survey years in row 3 and one line per item below the
    block title. Depending on the sheet, the value sits in the year's column or
    up to four columns to its right (the columns in between hold counts), so the
    first number found in that window is taken.

    Returns a table with one row per item and one column per year (sorted).
    """
    import openpyxl

    path = path or DATA_RAW / "manual" / OAK_FILE
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows = list(wb[sheet].iter_rows(values_only=True))
    wb.close()

    year_cols = {j: int(v) for j, v in enumerate(rows[2]) if isinstance(v, (int, float))}
    start = next(i for i, r in enumerate(rows) if r and r[0] in _OAK_FIRST_BLOCK)

    data = {}
    for r in rows[start + 1:]:
        label = r[0] if r else None
        if not isinstance(label, str):
            continue
        has_numbers = any(isinstance(v, (int, float)) and not isinstance(v, bool) for v in r[1:])
        # The block ends at its Total line, at the next block title (a label without
        # numbers) or when an item repeats (start of the next group of institutions)
        if label.startswith("Total") or label in data or (data and not has_numbers):
            break
        if not has_numbers:
            continue
        values = {}
        for j, year in year_cols.items():
            window = [v for v in r[j:j + 5] if isinstance(v, (int, float))]
            values[year] = float(window[0]) if window else np.nan
        data[label] = values
        if len(data) > 40:
            break
    return pd.DataFrame(data).T.sort_index(axis=1)


def read_fso_key_figures(path: Path | None = None) -> pd.DataFrame:
    """Read the FSO key figures CSV (YEAR;UNIT;LABEL_DE;...;VALUE) into a year x item table."""
    path = path or DATA_RAW / "manual" / FSO_FILE
    df = pd.read_csv(path, sep=";", encoding="utf-8-sig")
    return df.pivot_table(index="YEAR", columns="LABEL_DE", values="VALUE", aggfunc="first")
