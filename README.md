# Machine Learning for Dynamic Asset Allocation in Swiss Occupational Pension Funds

This project simulates a representative Swiss occupational pension fund, calibrated to OAK BV and Federal Statistical Office statistics. It tests whether logistic-regression and decision-tree signals of equity-market stress improve the fund's investment performance, funding ratio and liquidity, compared with conventional allocation strategies.

## Method in brief

Each month:

1. **Forecast (the only machine-learning step).** A logistic regression or a decision tree estimates the probability that MSCI World (in CHF) falls by more than 10% over the next three months (the planned target) or, as a second case chosen after the first proved unpredictable, over the next six months.
2. **Risk level.** Three thresholds turn the probability into one of four levels: calm, normal, high or very high.
3. **Volatility target.** Each level has a multiplier of the benchmark's volatility. The four multipliers are tuned by Bayesian optimisation (a Gaussian-process surrogate with expected improvement), maximising the Sharpe ratio; funding ratio and liquidity are kept as independent evaluation measures. Inside the walk-forward backtest they are re-tuned each year on past data only, and a final tuning on the full history provides the values used in the simulations.
4. **Allocation (constrained optimisation, not machine learning).** The optimiser picks the portfolio closest to the Swiss pension-sector benchmark (OAK BV allocation) that hits the volatility target and respects the Art. 55 BVV 2 limits, minimum cash, turnover limits and transaction costs. The residual investment category keeps a fixed weight.

Four strategies are compared on identical market paths and pension cash flows:

|Strategy|How the weights are set|
|-|-|
|Benchmark|Static Swiss pension-sector allocation, rebalanced periodically|
|Equal risk contribution|Each asset contributes equally to portfolio risk, within the legal limits; no machine learning|
|Logistic regression|Steps 1–4 above, with the logistic-regression forecast|
|Decision tree|Steps 1–4 above, with the decision-tree forecast|

The pension fund passes half of any surplus above a 120% funding ratio on to its members once a year; *member uplift* measures how much richer members end up. A control portfolio (always the calm level, no forecast) is also reported, to separate the effect of the forecasts from the effect of holding more risk on average.

*Work in progress: the sections marked (to do) are filled in as the stages are built.*

## Install

```bash
pip install -r requirements.txt
```

With Anaconda, use a separate environment:

```bash
conda create -n swiss-pension python=3.12
conda activate swiss-pension
pip install -r requirements.txt
jupyter lab
```

Developed with Python 3.12 in an Anaconda environment on a personal computer. The code needs no resources beyond the workspace provided for the course (Requirement 4.24).

## Run, in this order

Start JupyterLab from the repository folder. Then open each notebook in `code/` and choose **Kernel → Restart Kernel and Run All Cells**.

|Step|Notebook|What it does|Running time|
|-|-|-|-|
|1|`code/01\_get\_data.ipynb`|Downloads market data (Yahoo Finance) and SNB rates; checks the manually downloaded files|\~2 min first run, seconds afterwards|
|2|`code/02\_clean.ipynb`|Monthly CHF total returns 2004–2026 with documented back-fills and price-error corrections|seconds|
|3|`code/03\_pension\_fund.ipynb`|Sector benchmark allocation (OAK BV) and its validation; pension fund calibrated on OAK BV and FSO data, base and mature scenarios|seconds|
|4|`code/04\_machine\_learning.ipynb`|Logistic regression and decision tree: walk-forward out-of-sample evaluation, target sensitivity, final models|under 1 min|
|5|`code/05\_allocation\_engine.ipynb`|Legal limits, one portfolio per risk level (volatility targets), equal risk contribution|seconds|
|6|`code/06\_backtesting.ipynb`|Historical backtest 2010–2026 of all strategies, walk-forward Bayesian optimisation of the multipliers, pension-fund outcomes|3–5 min|
|7|`code/07\_simulations.ipynb`|40-year simulations of all strategies on 2,000 shared paths: block bootstrap, i.i.d. comparison, block-length sensitivity|1–2 min|
|8|`code/08\_results.ipynb`|Final tables (also as LaTeX in `tables/`), tests against the no-forecast control, headline numbers|seconds|

**Dashboard (optional).** After notebooks 01–07, run from the repository folder:

```bash
streamlit run app/app.py
```

It opens in the browser and reuses the project's own modules, so its base case reproduces notebook 07. In the sidebar you can change the fund (starting capital, monthly contributions and pensions), the resampling method (block or i.i.d.) and block length, the number of paths and the horizon, the model and target, the risk thresholds, the volatility multipliers (or re-tune them by Bayesian optimisation for your settings), and the investment limits (tighter than Art. 55 BVV 2, never looser). *Reset to base case* restores the paper's settings. It is not needed to reproduce the paper.

Shared functions are in `code/helpers.py`. Everything runs in the provided workspace; no other computing resource is needed.

## Repository layout

```
paper.pdf               research paper (to do)
README.md               this file
requirements.txt        Python packages
code/                   one notebook per stage, plus the shared modules (helpers, pension,
                        features, ml, allocation, backtest, bo, simulate)
app/app.py              Streamlit dashboard
tables/                 LaTeX tables for the paper, written by notebook 08
data/raw/               downloaded data, unchanged
data/raw/manual/        files downloaded by hand (see below)
data/processed/         outputs of the cleaning stage
figures/                every figure in the paper, produced by the notebooks
```

## Data sources and licences

|Source|Content|In the repository?|
|-|-|-|
|Yahoo Finance, via `yfinance`|Daily adjusted prices of ETFs, listed real-estate funds and companies, gold and FX rates. CHF government and corporate bonds are combined into one asset class.|No: the files are re-downloaded by `01\_get\_data.ipynb`. Yahoo's terms do not clearly allow redistribution (Requirement 4.15).|
|Swiss National Bank data portal (data.snb.ch)|Confederation bond yields, money-market rates (SARON, used for the cash return), exchange rates|Yes, `data/raw/snb/`. Free use with the source named.|
|OAK BV, annual survey of the financial situation of pension institutions|Aggregate asset allocation of Swiss pension funds|Yes, `data/raw/manual/`. Official statistics.|
|Federal Statistical Office, pension fund statistics|Members, pensioners, contributions, benefits|Yes, `data/raw/manual/`. Official statistics.|

### Files to download by hand

Save these into `data/raw/manual/` under exactly these names:

* `oak\_datenauswertung\_2025.xlsx`: from https://www.oak-bv.admin.ch/en/topics/annual-financial-surveys, the data analysis of the latest report (*Datenauswertung zum Bericht*).
* `fso\_pension\_fund\_statistics.csv`: the CSV resource of the opendata.swiss dataset *Kennzahlen der Pensionskassenstatistik* (https://opendata.swiss/en/dataset/kennzahlen-der-pensionskassenstatistik), direct link https://dam-api.bfs.admin.ch/hub/api/dam/assets/36340366/master.
* `pictet\_lpp\_indices.xlsx` (optional): from https://am.pictet.com/ch/en/lpp-indices.

## Declaration of tools

See the appendix of the paper. In short: ChatGPT (OpenAI) helped refine the research design. Claude (Anthropic) wrote the structure of the code in `code/` and helped with debugging and handling data errors. 

