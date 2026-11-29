#!/usr/bin/env python3
"""
Build the data files of the static site from the private market-data repository.

    MARKET_DATA_DIR=../market-data python3 scripts/build_data.py

Inputs
  assets.yml                     the asset dictionary
  $MARKET_DATA_DIR               a checkout of cedricmasset98/market-data
  $US_DIR (default build/us)     release eodhd-us shards; missing shards are downloaded
                                 with `gh` (needs read access to market-data)

Outputs (in build/, ignored by git — they contain licensed raw prices)
  build/data/<id>.json           one file per asset
  build/catalogue.json           what the asset selector shows (no prices)
  build/quality.json             data-quality checks, also printed as a table

Per-asset file format (compact, decoded by the site):
  {"id": "spi", "t0": "1993-05-21",           first date
   "dt": [0, 3, 1, 1, ...],                    day gaps between observations (first = 0)
   "tr": [1234.5, ...], "price": [...]}        one array per series in assets.yml
Values are rounded to 7 significant digits.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "build"
MD = Path(os.environ.get("MARKET_DATA_DIR", ROOT.parent / "market-data"))
US_DIR = Path(os.environ.get("US_DIR", OUT / "us"))
US_REPO = "cedricmasset98/market-data"
US_TAG = "eodhd-us"
US_SHARD = 1000  # tickers per shard, same as market-data/scripts/us.py

VALID_FIELDS = {"close", "adjusted_close"}
OPTIONAL = {"note", "start", "splits", "converts", "unit", "divide_by"}
VALID_KINDS = {"TR", "PR", "FX", "SPOT"}


# --------------------------------------------------------------------------- sources

def load_eodhd(ref: str) -> pd.DataFrame:
    job, code = ref.split("/", 1)
    path = MD / "data" / "eodhd" / job / "eod" / f"{code}.{job}.csv.gz"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found (source eodhd:{ref})")
    return pd.read_csv(path, parse_dates=["date"])


def _us_shard_name(dataset: str, code: str) -> str:
    """Shards hold the selected symbols sorted by Code, US_SHARD per file."""
    sym = pd.read_csv(MD / "data" / "eodhd" / "US" / f"{dataset}_symbols.csv",
                      dtype=str, keep_default_na=False)
    codes = sorted(sym["Code"])
    if code not in codes:
        raise KeyError(f"{code} is not in {dataset}_symbols.csv")
    return f"{dataset}_daily_{codes.index(code) // US_SHARD:03d}.parquet"


def _download_us(name: str) -> Path:
    US_DIR.mkdir(parents=True, exist_ok=True)
    dest = US_DIR / name
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    print(f"  downloading {name} from release {US_TAG} …", flush=True)
    # REST API (works with a fine-grained token that has Contents: read on market-data)
    assets = json.loads(subprocess.run(
        ["gh", "api", f"repos/{US_REPO}/releases/tags/{US_TAG}", "--jq", ".assets"],
        check=True, capture_output=True, text=True).stdout)
    asset_id = next(a["id"] for a in assets if a["name"] == name)
    with open(dest, "wb") as fh:
        subprocess.run(["gh", "api", "-H", "Accept: application/octet-stream",
                        f"repos/{US_REPO}/releases/assets/{asset_id}"], check=True, stdout=fh)
    return dest


def load_eodhd_us(ref: str) -> pd.DataFrame:
    dataset, code = ref.split("/", 1)
    path = _download_us(_us_shard_name(dataset, code))
    df = pd.read_parquet(path, filters=[("ticker", "==", code)])
    if df.empty:
        raise ValueError(f"{code} not found in {path.name}")
    return df.drop(columns="ticker")


LOADERS = {"eodhd": load_eodhd, "eodhd-us": load_eodhd_us}


def load(source: str) -> pd.DataFrame:
    kind, ref = source.split(":", 1)
    if kind not in LOADERS:
        raise ValueError(f"unknown source type '{kind}' in '{source}'")
    df = LOADERS[kind](ref)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    return df.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)


def load_entry(entry: dict) -> pd.DataFrame:
    """Load an asset; with 'divide_by', each field is divided by the same field of a second
    source on the dates both have (a cross rate such as JPY/CHF = USD/CHF ÷ USD/JPY)."""
    df = load(entry["source"])
    if "divide_by" not in entry:
        return df
    other = load(entry["divide_by"])
    fields = sorted(set(entry["series"].values()))
    m = df[["date", *fields]].merge(other[["date", *fields]], on="date", suffixes=("", "_den"))
    for f in fields:
        m[f] = m[f] / m[f"{f}_den"]
    return m[["date", *fields]]


# --------------------------------------------------------------------------- checks

def check(asset: dict, df: pd.DataFrame) -> dict:
    """Data-quality indicators for one asset (no price is reported)."""
    out = {"id": asset["id"], "obs": int(len(df)),
           "start": df["date"].min().date().isoformat(),
           "end": df["date"].max().date().isoformat()}
    gaps = df["date"].diff().dt.days
    out["max_gap_days"] = int(gaps.max()) if len(df) > 1 else 0
    out["gaps_over_7d"] = int((gaps > 7).sum())
    # calendar years (first and last excluded) with too few observations for daily data
    per_year = df["date"].dt.year.value_counts().sort_index().iloc[1:-1]
    out["thin_years"] = [int(y) for y, n in per_year.items() if n < 200]
    for key, col in asset["series"].items():
        s = df[col]
        out[f"{key}_non_positive"] = int((s <= 0).sum())
        out[f"{key}_missing"] = int(s.isna().sum())
        # long runs of identical values = stale quotes
        same = (s.diff() == 0).astype(int)
        runs = same.groupby((same == 0).cumsum()).sum()
        out[f"{key}_max_flat_run"] = int(runs.max()) if len(runs) else 0
        # daily moves beyond ±25 % on a broad index or fund are almost always data errors
        # (unadjusted splits, missing stretches); a crash day like 19 Oct 1987 is about −20 %
        out[f"{key}_moves_over_25pct"] = int((s.pct_change().abs() > 0.25).sum())
    warn = []
    if out["thin_years"]:
        warn.append(f"thin years {out['thin_years']}")
    if out["gaps_over_7d"]:
        warn.append(f"{out['gaps_over_7d']} gaps > 7 days (max {out['max_gap_days']})")
    for key in asset["series"]:
        if out[f"{key}_non_positive"]:
            warn.append(f"{key}: {out[f'{key}_non_positive']} non-positive values (dropped)")
        if out[f"{key}_moves_over_25pct"]:
            warn.append(f"{key}: {out[f'{key}_moves_over_25pct']} daily moves > 25 %")
        if out[f"{key}_max_flat_run"] >= 5:
            warn.append(f"{key}: {out[f'{key}_max_flat_run']} identical values in a row")
    out["warnings"] = warn
    return out


def validate(entry: dict) -> None:
    for key in ("id", "name", "group", "source", "series", "currency", "kind"):
        if key not in entry:
            raise ValueError(f"asset {entry.get('id', '?')}: missing '{key}'")
    if entry["kind"] not in VALID_KINDS:
        raise ValueError(f"asset {entry['id']}: kind must be one of {sorted(VALID_KINDS)}")
    if not set(entry["series"]) <= {"tr", "price"} or not entry["series"]:
        raise ValueError(f"asset {entry['id']}: series keys must be 'tr' and/or 'price'")
    unknown = set(entry) - {"id", "name", "group", "source", "series", "currency", "kind"} - OPTIONAL
    if unknown:
        raise ValueError(f"asset {entry['id']}: unknown keys {sorted(unknown)}")
    if not set(entry["series"].values()) <= VALID_FIELDS:
        raise ValueError(f"asset {entry['id']}: series fields must be in {sorted(VALID_FIELDS)}")


# --------------------------------------------------------------------------- export

def sig(x: np.ndarray, digits: int = 7) -> list:
    """Round to significant digits (keeps files small without losing precision)."""
    out = []
    for v in x:
        if not np.isfinite(v):
            out.append(None)
        else:
            out.append(float(f"{v:.{digits}g}"))
    return out


def prepare(asset: dict, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Apply the optional 'start' and 'splits' settings of assets.yml."""
    if "start" in asset:
        df = df[df["date"] >= pd.Timestamp(asset["start"])].reset_index(drop=True)
    splits = asset.get("splits") or {}
    if splits:
        # EODHD 'close' is not split-adjusted: divide earlier prices by the later split factors
        col = asset["series"].get("price")
        if col is None:
            raise ValueError(f"asset {asset['id']}: 'splits' needs a price series")
        df = df.copy()
        factor = np.ones(len(df))
        for day, ratio in splits.items():
            factor[(df["date"] < pd.Timestamp(day)).to_numpy()] *= float(ratio)
        df[f"{col}__split_adjusted"] = df[col].to_numpy(dtype=float) / factor
        asset = {**asset, "series": {**asset["series"], "price": f"{col}__split_adjusted"}}
    return df, asset


def export(asset: dict, df: pd.DataFrame) -> dict:
    cols = list(dict.fromkeys(asset["series"].values()))
    df = df[["date", *cols]].copy()
    # a non-positive or missing price cannot enter a return: drop the row
    ok = np.ones(len(df), bool)
    for c in cols:
        ok &= df[c].notna().to_numpy() & (df[c] > 0).to_numpy()
    df = df[ok].reset_index(drop=True)
    days = (df["date"] - df["date"].iloc[0]).dt.days.to_numpy()
    rec = {"id": asset["id"], "t0": df["date"].iloc[0].date().isoformat(),
           "dt": np.diff(days, prepend=0).astype(int).tolist()}
    for key, col in asset["series"].items():
        rec[key] = sig(df[col].to_numpy(dtype=float))
    return rec


def unit_of(asset: dict) -> str:
    """What the level of the series measures: an index in points, an exchange rate, a price."""
    if "unit" in asset:
        return asset["unit"]
    if asset["source"].startswith("eodhd:INDX/"):
        return "index"
    if asset["kind"] == "FX":
        return "rate"
    return "price"


def catalogue_entry(asset: dict, rec: dict, q: dict) -> dict:
    keys = ("id", "name", "group", "currency", "kind", "note", "converts")
    out = {k: asset[k] for k in keys if k in asset}
    out["unit"] = unit_of(asset)
    out.update(series=list(asset["series"]), start=q["start"], end=q["end"], obs=len(rec["dt"]))
    return out


def main() -> int:
    if not (MD / "data").is_dir():
        print(f"market-data not found at {MD}. Set MARKET_DATA_DIR.", file=sys.stderr)
        return 2
    cfg = yaml.safe_load((ROOT / "assets.yml").read_text(encoding="utf-8"))
    entries = [*cfg["assets"], *cfg.get("fx", [])]
    ids = [e["id"] for e in entries]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate ids in assets.yml")
    fx_ccy = {e["converts"] for e in cfg.get("fx", [])}
    for e in entries:
        validate(e)
        if e["currency"] not in fx_ccy | {"CHF"}:
            print(f"  note: {e['id']} is in {e['currency']}, no CHF conversion available")

    (OUT / "data").mkdir(parents=True, exist_ok=True)
    catalogue, quality = [], []
    for e in entries:
        df, e = prepare(e, load_entry(e))
        q = check(e, df)
        rec = export(e, df)
        (OUT / "data" / f"{e['id']}.json").write_text(
            json.dumps(rec, separators=(",", ":")), encoding="utf-8")
        catalogue.append(catalogue_entry(e, rec, q))
        quality.append(q)

    (OUT / "catalogue.json").write_text(json.dumps(
        {"assets": catalogue,
         "fx": {e["converts"]: e["id"] for e in cfg.get("fx", [])}},
        indent=1, ensure_ascii=False), encoding="utf-8")
    (OUT / "quality.json").write_text(json.dumps(quality, indent=1), encoding="utf-8")

    width = max(len(i) for i in ids)
    print(f"\n{'asset':<{width}}  {'start':<10}  {'end':<10}  {'obs':>6}  warnings")
    for q in quality:
        print(f"{q['id']:<{width}}  {q['start']}  {q['end']}  {q['obs']:>6}  "
              f"{'; '.join(q['warnings']) or '—'}")
    size = sum(f.stat().st_size for f in (OUT / "data").glob("*.json"))
    print(f"\n{len(entries)} files, {size / 1e6:.1f} MB uncompressed → {OUT / 'data'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
