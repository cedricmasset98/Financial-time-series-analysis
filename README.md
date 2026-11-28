# Financial Time Series Analysis

Interactive analysis of financial time series (prices, returns, distributions, normality
tests, autocorrelation, rolling moments, correlations).

The current app is `Streamlit Analysis.py`, which reads the Excel files of this folder.
It is being replaced by a static web page fed by the private `market-data` repository.
Until the new site is live, the Streamlit app and the Excel files stay as they are.

## New data pipeline (work in progress)

| File | Role |
|---|---|
| `assets.yml` | Asset dictionary: one entry per selectable asset (source in market-data, series, currency, caveats). Adding an asset = adding an entry. |
| `scripts/build_data.py` | Reads market-data, applies the dictionary (start date, split corrections), runs data-quality checks and writes one compact file per asset to `build/`. |
| `scripts/compare_legacy.py` | Compares each Excel file with its replacement and writes `docs/legacy-comparison.md`. |
| `site/` | The page: `index.html`, `css/style.css`, `js/app.js` (interface, charts), `js/stats.js` (all statistics, no dependency), `js/data.js` (data loading). |
| `scripts/build_site.py` | Assembles `site/`, the data, the chart library (Plotly) and the formula renderer (MathJax 3) in `build/site`; both libraries come from npm and are served by the site itself. |
| `tests/test_stats.py` | Checks every function of `stats.js` against numpy / scipy / pandas / statsmodels. |
| `tests/check_site.py` | Opens the assembled site in a headless browser and goes through every tab. |

```bash
pip install -r scripts/requirements.txt
MARKET_DATA_DIR=../market-data python3 scripts/build_data.py
MARKET_DATA_DIR=../market-data python3 scripts/compare_legacy.py
python3 scripts/build_site.py
python3 -m http.server -d build/site 8000     # preview at http://localhost:8000
python3 tests/test_stats.py && python3 tests/check_site.py
```

### Changes compared with the Streamlit app

- Kolmogorov-Smirnov with estimated mean and s.d. replaced by Lilliefors (correct p-values);
  Shapiro-Wilk (unreliable above 5,000 observations) replaced by Anderson-Darling.
- Student-t "fixed mean and s.d.": the scale is now s·√((ν−2)/ν), so that the fitted law has
  the sample standard deviation (the app fixed scale = s, which made the curve too wide).
- Kurtosis labelled as excess kurtosis; rolling windows counted in periods of the chosen
  frequency (the app said "days" whatever the frequency).
- Cumulative returns start at 1 on a common date; PR / TR and currency are shown for each series.
- Working-paper layout: four numbered sections (Prices, Distribution, Time dependence, Long
  horizon), numbered figures and tables with notes, a summary of key figures, period presets,
  an "About the data" page and a print style for handouts. Fonts: STIX Two Text (serif) and
  Inter (controls), served by the site. Chart colours: blue observed, red / orange fitted
  models, grey references.
- Financial safeguards: autocorrelation bands and portmanteau test robust to heteroskedasticity,
  log price shown as a random walk with drift (forecast cone estimated on past data only,
  variance ratio of Lo and MacKinlay) instead of a fitted trend with fixed bands,
  standard-error band on the rolling mean, number of non-overlapping windows for rolling
  returns, normality tests on EWMA-standardised returns as an option, daily annualisation with
  the observed number of returns per year, VaR / CVaR reported as losses, small-sample warning.
- Formulas are typeset with MathJax (LaTeX fonts) in the notes, the tables and the charts:
  write `\( … \)` in HTML and `M("…")` (rendered as `$…$` by Plotly) in chart labels.
- Added: ACF of squared and absolute returns, Ljung-Box tests, annualised statistics, a CHF
  switch for every asset, links that reopen a given view.
- Stationarity (section 3.1): augmented Dickey-Fuller (lag by AIC, MacKinnon p-values) and KPSS
  (automatic bandwidth) on the log level and on returns, with a joint reading of the two tests;
  both match statsmodels `adfuller` and `kpss` to the lag and to 1e-7.

US prices (VT, EEM, BRK-B) come from the `eodhd-us` release of market-data; the build
downloads the shards it needs with `gh`, which must have read access to market-data.

## Publication

`.github/workflows/deploy.yml` builds the site, encrypts it and publishes it on GitHub Pages
(cedricmasset.ch/financial-time-series-analysis): at every push to `main` that touches the
site, every Monday, and on demand (Actions → Deploy site → Run workflow). It needs two
repository secrets: `MARKET_DATA_TOKEN` (read-only on market-data) and `SITE_CODE` (the
access code). To change the code: update `SITE_CODE`, then run the workflow; every browser
that remembered the old code is asked for the new one.

Only encrypted files are published (AES-256-GCM, key derived from the code with
PBKDF2-SHA256, 600,000 iterations); the workflow stops if a file in clear is found. The code
is not case-sensitive and extra spaces are ignored. Anyone with the code can read the data,
so treat it like a course password and change it each semester.

`build/` is ignored by git: it holds licensed raw prices (EODHD), which must never be
published in clear. The site will serve them encrypted, readable only with the access code.
