#!/usr/bin/env python3
"""
Compare the legacy Excel files of this repository with the series built from market-data.

    python3 scripts/build_data.py          # first
    MARKET_DATA_DIR=../market-data python3 scripts/compare_legacy.py

Writes docs/legacy-comparison.md. Only derived statistics are reported (coverage,
return correlations, annualised returns), never prices, so the report can be committed.

Correlations are computed on weekly log returns (Friday to Friday): daily returns of
series that close at different times (SIX at 17:30, New York at 22:00 Zurich time) or
come from different vendors are noisy even when the underlying series is the same.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build" / "data"
MD = Path(os.environ.get("MARKET_DATA_DIR", ROOT.parent / "market-data"))

# Excel file → (asset id, series, conversion, comment)
#   conversion: None, "x usdchf" (asset × USD/CHF) or "/ eurusd" (asset ÷ EUR/USD)
LEGACY = [
    ("SPI [TR] [CHF].xlsx", "spi", "tr", None,
     "EODHD starts in May 1993 (SXGE). SSHI, the other SPI code at EODHD, starts in March 1990 "
     "but has slightly noisier dates; the 1987–1993 history exists only in the Excel file."),
    ("SMI [PI-PR] [CHF].xlsx", "smi", "price", None, ""),
    ("SMI [TR] [CHF].xlsx", "smi-tr", "tr", None,
     "EODHD has almost no quotes in 2004, 2006 and 2008, so the new series starts in 2009."),
    ("SP500.xlsx", "sp500", "price", None,
     "EODHD starts in 1980; the Excel file goes back to 1927. A longer monthly history "
     "(since 1871) is available in market-data from Robert Shiller's data."),
    ("SP500 [TR] [USD].xlsx", "sp500-tr", "tr", None, ""),
    ("SP500 CHF (unhedged).xlsx", "sp500", "price", "x usdchf",
     "Price index (no dividends) converted to CHF: replaced by S&P 500 with the CHF switch."),
    ("Jow Dones.xlsx", "dow", "price", None, ""),
    ("NASDAQ Composite [PI-PR] [USD].xlsx", "nasdaq", "price", None,
     "EODHD starts in 1980; the Excel file goes back to 1971."),
    ("DAX [TR] [EUR].xlsx", "dax", "tr", None, ""),
    ("CAC40 [PI-PR] [EUR].xlsx", "cac40", "price", None, ""),
    ("VT [Adj Close] [USD].xlsx", "vt", "tr", None, ""),
    ("VT [Adj Close] [CHF].xlsx", "vt", "tr", "x usdchf",
     "Replaced by VT with the CHF switch. Same annual return; the lower daily correlation "
     "comes from exchange rates taken at different times of day."),
    ("VT [Close] [USD].xlsx", "vt", "price", None, "Replaced by VT with the Price switch."),
    ("VT [Close] [CHF].xlsx", "vt", "price", "x usdchf",
     "Replaced by VT with the Price and CHF switches."),
    ("iShares MSCI Emerging Markets ETF USD adj Close.xlsx", "eem", "tr", None,
     "The +25.6 % day of 28 Oct 2008 flagged by the quality checks is genuine (Hang Seng +14 % "
     "the same day). Two 3-for-1 splits (2005, 2008) are corrected in the price series."),
    ("iShares Core MSCI World UCITS ETF [ACC] [USD].xlsx", "swda", "tr", "/ eurusd",
     "The Excel file is labelled USD but is in EUR (Xetra listing): it matches SWDA ÷ EUR/USD. "
     "SWDA trades thinly on SIX before 2015, so the new series starts in 2015."),
    ("iShares Core S&P 500 UCITS ETF (acc) CHF (unhedged).xlsx", "csspx", "tr", "x usdchf",
     "Replaced by CSSPX with the CHF switch."),
    ("iShares S&P 500 CHF Hedged UCITS ETF (acc).xlsx", "iusc", "tr", None, ""),
    ("Berkshire Hathaway Inc. (BRK-B) Adj Close USD.xlsx", "brk-b", "tr", None, ""),
    ("Gold USD.xlsx", "gold", "price", None,
     "Daily correlation is lower: the Excel file probably holds COMEX futures (Yahoo GC=F), "
     "market-data holds the spot price."),
]


def decode(asset_id: str) -> pd.DataFrame:
    rec = json.loads((BUILD / f"{asset_id}.json").read_text())
    dates = pd.Timestamp(rec["t0"]) + pd.to_timedelta(np.cumsum(rec["dt"]), unit="D")
    return pd.DataFrame({k: rec[k] for k in ("tr", "price") if k in rec}, index=dates)


def excel(name: str) -> pd.Series:
    df = pd.read_excel(ROOT / name, engine="openpyxl")
    df["Date"] = pd.to_datetime(df["Date"], format="%d.%m.%Y", errors="coerce")
    s = df.dropna(subset=["Date"]).set_index("Date")["Close"].sort_index()
    return s[~s.index.duplicated(keep="last")]


def eurusd() -> pd.Series:
    d = pd.read_csv(MD / "data/eodhd/FOREX/eod/EURUSD.FOREX.csv.gz", parse_dates=["date"])
    return d.set_index("date")["close"]


def weekly(s: pd.Series) -> pd.Series:
    return np.log(s.resample("W-FRI").last()).diff()


def ann(s: pd.Series) -> float:
    s = s.dropna()
    years = (s.index[-1] - s.index[0]).days / 365.25
    return (s.iloc[-1] / s.iloc[0]) ** (1 / years) - 1


def main() -> None:
    usdchf = decode("usdchf")["price"]
    eu = eurusd()
    rows, notes = [], []
    for name, aid, key, conv, comment in LEGACY:
        old = excel(name)
        new = decode(aid)[key]
        if conv == "x usdchf":
            new = (new * usdchf.reindex(new.index, method="ffill")).dropna()
        elif conv == "/ eurusd":
            new = (new / eu.reindex(new.index, method="ffill")).dropna()
        j = pd.concat([old, new], axis=1, keys=["old", "new"], sort=True).dropna()
        w = pd.concat([weekly(old), weekly(new)], axis=1, keys=["old", "new"], sort=True).dropna()
        d = np.log(j).diff().dropna()
        lost = max(0.0, (new.index[0] - old.index[0]).days / 365.25)
        gained = max(0.0, (old.index[0] - new.index[0]).days / 365.25)
        rows.append({
            "Excel file": name.removesuffix(".xlsx"),
            "Market Data": f"`{aid}` {key}" + (f" {conv}" if conv else ""),
            "Excel period": f"{old.index[0]:%Y-%m} → {old.index[-1]:%Y-%m}",
            "New period": f"{new.index[0]:%Y-%m} → {new.index[-1]:%Y-%m}",
            "History": (f"−{lost:.1f} y" if lost >= 0.5 else "") + (f"+{gained:.1f} y" if gained >= 0.5 else "") or "=",
            "Overlap (days)": len(j),
            "Corr. weekly": f"{w.old.corr(w.new):.3f}",
            "Corr. daily": f"{d.old.corr(d.new):.3f}",
            "Ann. return Excel / new": f"{ann(j.old):.2%} / {ann(j.new):.2%}",
        })
        if comment:
            notes.append(f"- **{name.removesuffix('.xlsx')}**: {comment}")

    table = pd.DataFrame(rows)
    md = ["# Legacy Excel files vs Market Data", "",
          "Generated by `scripts/compare_legacy.py`. Statistics only, no prices.", "",
          "*History*: years of data lost (−) or gained (+) at the start of the series compared",
          "with the Excel file. *Corr. weekly / daily*: correlation of weekly / daily log",
          "returns on the common period. *Ann. return*: annualised return of each series on",
          "the common period (identical when the two files hold the same series).", "",
          table.to_markdown(index=False, disable_numparse=True), "", "## Notes", "", *notes, ""]
    out = ROOT / "docs" / "legacy-comparison.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(md), encoding="utf-8")
    print(table.to_string(index=False))
    print(f"\n→ {out}")


if __name__ == "__main__":
    main()
