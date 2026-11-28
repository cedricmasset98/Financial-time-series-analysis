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

```bash
pip install -r scripts/requirements.txt
MARKET_DATA_DIR=../market-data python3 scripts/build_data.py
MARKET_DATA_DIR=../market-data python3 scripts/compare_legacy.py
```

US prices (VT, EEM, BRK-B) come from the `eodhd-us` release of market-data; the build
downloads the shards it needs with `gh`, which must have read access to market-data.

`build/` is ignored by git: it holds licensed raw prices (EODHD), which must never be
published in clear. The site will serve them encrypted, readable only with the access code.
