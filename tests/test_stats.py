#!/usr/bin/env python3
"""
Check site/js/stats.js against numpy / scipy / pandas / statsmodels.

    python3 scripts/build_data.py         # the test runs on real series from build/
    python3 tests/test_stats.py

Runs the JavaScript functions with node on the same inputs and compares the results.
Exits with status 1 if any check fails.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, lilliefors
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build" / "data"

HARNESS = r"""
import * as S from "./stats.mjs";
import { readFileSync } from "node:fs";
const cases = JSON.parse(readFileSync(process.argv[2], "utf8"));
const out = {};
const unitRoot = (r) => ({ adf_c: S.adf(r, "c"), adf_ct: S.adf(r, "ct"), kpss_c: S.kpss(r, "c"), kpss_ct: S.kpss(r, "ct") });
for (const [name, x] of Object.entries(cases)) {
  const r = Float64Array.from(x);
  if (name.startsWith("lvl_")) { out[name] = { ur: unitRoot(r) }; continue; }
  const sf = S.studentFit(r), sx = S.studentFitFixed(r);
  const rm = S.rollingMoments(r, 60);
  const half = Math.floor(r.length / 2);
  const rc = S.rollingCorr(r.slice(0, half), r.slice(half, 2 * half), 60);
  const qq = S.qq(r), vc = S.varCvar(r, 0.05);
  const grid = S.linspace(S.min(r), S.max(r), 50);
  out[name] = {
    mean: S.mean(r), std: S.std(r), median: S.median(r), skew: S.skewness(r), kurt: S.kurtosis(r),
    var5: vc.var, cvar5: vc.cvar, q01: S.quantile(r, 0.01),
    acf: S.acf(r, 10), pacf: S.pacf(r, 10), lb: S.ljungBox(r, 10), lb2: S.ljungBox(r.map(v => v * v), 10),
    jb: S.jarqueBera(r), lf: S.lilliefors(r), ad: S.andersonDarling(r),
    tfit: sf, tfixed: sx, kde: S.kde(r, grid), grid,
    qq_slope: qq.slope, qq_first: qq.theoretical[0],
    rm_mean: Array.from(rm.mean.slice(-5)), rm_sd: Array.from(rm.sd.slice(-5)),
    rm_skew: Array.from(rm.skew.slice(-5)), rm_kurt: Array.from(rm.kurt.slice(-5)),
    rc: Array.from(rc.slice(-5)),
    acfr: S.acfRobust(r, 5), lbr: S.ljungBoxRobust(r, 5),
    ewma: Array.from(S.ewmaVol(r, 0.94, 30).slice(-5)),
    et: (() => { const xs = Float64Array.from(r, (_, i) => i * 1.4), ys = Float64Array.from(r, (v, i) => Math.log(100) + 0.0003 * i + 0.3 * v); const e = S.expandingTrend(xs, ys, 60);
      return { fit: [e.fit[59], e.fit[200], e.fit[r.length - 1]], sd: [e.sd[59], e.sd[200], e.sd[r.length - 1]] }; })(),
    ppf: [0.001, 0.025, 0.5, 0.9, 0.999999].map(S.normPpf),
    cdf: [-8, -3, 0, 1.5].map(v => S.normCdf(v)),
    lgamma: [0.3, 1.5, 7.2, 150].map(S.lgamma),
    chi2: [[3, 2], [25, 10], [80, 10]].map(([a, k]) => S.chi2Sf(a, k)),
    ur: unitRoot(r),
    mkp: [-20, -5, -3.1, -2, -1.61, -1, 0.5, 3].flatMap((v) => [S.mackinnonP(v, "c"), S.mackinnonP(v, "ct")]),
  };
}
console.log(JSON.stringify(out));
"""


def series(asset_id: str, key: str) -> pd.Series:
    rec = json.loads((BUILD / f"{asset_id}.json").read_text())
    idx = pd.Timestamp(rec["t0"]) + pd.to_timedelta(np.cumsum(rec["dt"]), unit="D")
    return pd.Series(rec[key], index=idx)


def run_js(cases: dict) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        shutil.copy(ROOT / "site" / "js" / "stats.js", tmp / "stats.mjs")
        (tmp / "run.mjs").write_text(HARNESS)
        (tmp / "cases.json").write_text(json.dumps(cases))
        res = subprocess.run(["node", tmp / "run.mjs", tmp / "cases.json"],
                             check=True, capture_output=True, text=True)
        return json.loads(res.stdout)


FAIL: list[str] = []


def close(label, js, py, rtol=1e-6, atol=1e-12):
    js, py = np.asarray(js, float), np.asarray(py, float)
    ok = np.allclose(js, py, rtol=rtol, atol=atol, equal_nan=True)
    if not ok:
        FAIL.append(f"{label}: js={js} py={py}")
    return ok


def main() -> int:
    raw = {
        "spi_daily": series("spi", "tr").pct_change().dropna(),
        "vt_weekly_log": np.log(series("vt", "tr").resample("W").last()).diff().dropna(),
        "gold_monthly": series("gold", "price").resample("ME").last().pct_change().dropna(),
    }
    levels = {
        "lvl_spi_daily": np.log(series("spi", "tr")),
        "lvl_vt_weekly": np.log(series("vt", "tr").resample("W").last()),
        "lvl_gold_monthly": np.log(series("gold", "price").resample("ME").last()),
        "lvl_smi_yearly": np.log(series("smi", "price").resample("YE").last()),
        "lvl_usdchf_monthly": np.log(series("usdchf", "price").resample("ME").last()),
    }
    cases = {k: v.to_numpy().tolist() for k, v in {**raw, **levels}.items()}
    js = run_js(cases)

    for name, s in raw.items():
        x = s.to_numpy()
        j = js[name]
        p = f"[{name}]"
        close(f"{p} mean", j["mean"], x.mean())
        close(f"{p} std", j["std"], x.std(ddof=1))
        close(f"{p} median", j["median"], np.median(x))
        close(f"{p} skew", j["skew"], stats.skew(x))
        close(f"{p} kurt", j["kurt"], stats.kurtosis(x))
        close(f"{p} var5", j["var5"], np.quantile(x, 0.05))
        close(f"{p} cvar5", j["cvar5"], x[x <= np.quantile(x, 0.05)].mean())
        close(f"{p} q01", j["q01"], np.quantile(x, 0.01))
        close(f"{p} acf", j["acf"], acf(x, nlags=10, fft=False), rtol=1e-8, atol=1e-10)
        close(f"{p} pacf", j["pacf"], pacf(x, nlags=10, method="ywm"), rtol=1e-7, atol=1e-9)
        lb = acorr_ljungbox(x, lags=[10])
        close(f"{p} ljung-box Q", j["lb"]["stat"], lb["lb_stat"].iloc[0])
        close(f"{p} ljung-box p", j["lb"]["p"], lb["lb_pvalue"].iloc[0], rtol=1e-5, atol=1e-12)
        lb2 = acorr_ljungbox(x ** 2, lags=[10])
        close(f"{p} ljung-box r² Q", j["lb2"]["stat"], lb2["lb_stat"].iloc[0])
        jb = stats.jarque_bera(x)
        close(f"{p} JB stat", j["jb"]["stat"], jb.statistic)
        close(f"{p} JB p", j["jb"]["p"], jb.pvalue, atol=1e-300)
        d, pv = lilliefors(x, dist="norm", pvalmethod="approx")
        close(f"{p} Lilliefors D", j["lf"]["stat"], d, rtol=1e-6)
        if pv < 0.1:  # both use the Dallal-Wilkinson formula below 0.10
            close(f"{p} Lilliefors p", j["lf"]["p"], pv, rtol=1e-3, atol=1e-6)
        close(f"{p} Anderson-Darling A²", j["ad"]["stat"], stats.anderson(x, "norm").statistic, rtol=1e-5)
        # Student-t MLE: the JS optimum must be at least as good as scipy's
        df_, loc_, sc_ = stats.t.fit(x)
        ll_py = stats.t.logpdf(x, df_, loc_, sc_).sum()
        if j["tfit"]["loglik"] < ll_py - 1e-4 * abs(ll_py):
            FAIL.append(f"{p} t-fit loglik js={j['tfit']['loglik']} < scipy={ll_py}")
        close(f"{p} t-fit df", j["tfit"]["df"], df_, rtol=2e-2)
        close(f"{p} t-fit scale", j["tfit"]["scale"], sc_, rtol=1e-2)
        # fixed mean/sd: compare with a fine grid search in Python
        m, s = x.mean(), x.std(ddof=1)
        nus = np.exp(np.linspace(np.log(2.02), np.log(400), 4000))
        lls = [stats.t.logpdf(x, n, m, s * np.sqrt((n - 2) / n)).sum() for n in nus]
        close(f"{p} t-fixed df", j["tfixed"]["df"], nus[int(np.argmax(lls))], rtol=1e-2)
        close(f"{p} t-fixed sd", j["tfixed"]["scale"] * np.sqrt(j["tfixed"]["df"] / (j["tfixed"]["df"] - 2)), s)
        close(f"{p} KDE", j["kde"], stats.gaussian_kde(x)(j["grid"]), rtol=1e-6)
        n = len(x)
        theo = stats.norm.ppf(np.arange(1, n + 1) / (n + 1))
        close(f"{p} QQ first quantile", j["qq_first"], theo[0], rtol=2e-9)
        close(f"{p} QQ slope", j["qq_slope"], stats.linregress(theo, np.sort(x)).slope, rtol=1e-6)
        r = pd.Series(x)
        close(f"{p} rolling mean", j["rm_mean"], r.rolling(60).mean().iloc[-5:], rtol=1e-7)
        close(f"{p} rolling sd", j["rm_sd"], r.rolling(60).std().iloc[-5:], rtol=1e-6)
        close(f"{p} rolling skew", j["rm_skew"], r.rolling(60).apply(stats.skew, raw=True).iloc[-5:], rtol=1e-5)
        close(f"{p} rolling kurt", j["rm_kurt"], r.rolling(60).apply(stats.kurtosis, raw=True).iloc[-5:], rtol=1e-5)
        half = n // 2
        a, b = pd.Series(x[:half]), pd.Series(x[half:2 * half])
        close(f"{p} rolling corr", j["rc"], a.rolling(60).corr(b).iloc[-5:], rtol=1e-6)

    for name, ser in raw.items():
        x = ser.to_numpy(); j = js[name]; p = f"[{name}]"
        d = x - x.mean(); s2 = (d ** 2).sum()
        se = [np.sqrt((d[k:] ** 2 * d[:-k] ** 2).sum()) / s2 for k in range(1, 6)]
        rho = acf(x, nlags=5, fft=False)[1:]
        close(f"{p} robust ACF se", j["acfr"]["se"][1:], se, rtol=1e-9)
        q = float(((rho / np.array(se)) ** 2).sum())
        close(f"{p} robust portmanteau Q*", j["lbr"]["stat"], q, rtol=1e-8)
        close(f"{p} robust portmanteau p", j["lbr"]["p"], stats.chi2.sf(q, 5), rtol=1e-6, atol=1e-300)
        s2e = (x[:30] ** 2).mean(); sig = []
        for v in x:
            sig.append(np.sqrt(s2e)); s2e = 0.94 * s2e + 0.06 * v * v
        close(f"{p} EWMA volatility", j["ewma"], sig[-5:], rtol=1e-9)
        xs = np.arange(len(x)) * 1.4; ys = np.log(100) + 0.0003 * np.arange(len(x)) + 0.3 * x
        for idx, t in enumerate([59, 200, len(x) - 1]):
            b1, b0 = np.polyfit(xs[:t + 1], ys[:t + 1], 1)
            res = ys[:t + 1] - (b0 + b1 * xs[:t + 1])
            close(f"{p} expanding trend fit t={t}", j["et"]["fit"][idx], b0 + b1 * xs[t], rtol=1e-9)
            close(f"{p} expanding trend sd t={t}", j["et"]["sd"][idx], res.std(ddof=2), rtol=1e-6)

    # unit-root (ADF) and stationarity (KPSS) tests, on returns and on log levels
    n_ur = 0
    for name, ser in {**raw, **levels}.items():
        x = ser.to_numpy(); u = js[name]["ur"]; p = f"[{name}]"
        for reg in ("c", "ct"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)   # adfuller's future result object
                st, pv, lag, nobs, crit, _ = adfuller(x, regression=reg, autolag="AIC")
            a = u[f"adf_{reg}"]
            if a["lags"] != lag:
                FAIL.append(f"{p} ADF {reg} lag js={a['lags']} py={lag}")
            close(f"{p} ADF {reg} stat", a["stat"], st, rtol=1e-7)
            close(f"{p} ADF {reg} p", a["p"], pv, rtol=1e-5, atol=1e-12)
            close(f"{p} ADF {reg} nobs", a["nobs"], nobs)
            close(f"{p} ADF {reg} 5% critical value", a["crit"]["5"], crit["5%"], rtol=1e-12)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")   # InterpolationWarning when p is outside the table
                ks, kp, kl, kc = kpss(x, regression=reg, nlags="auto")
            k = u[f"kpss_{reg}"]
            if k["lags"] != kl:
                FAIL.append(f"{p} KPSS {reg} lag js={k['lags']} py={kl}")
            close(f"{p} KPSS {reg} stat", k["stat"], ks, rtol=1e-8)
            close(f"{p} KPSS {reg} p", k["p"], kp, rtol=1e-10)
            n_ur += 7
    from statsmodels.tsa.adfvalues import mackinnonp
    close("MacKinnon p-values", js["spi_daily"]["mkp"],
          [mackinnonp(v, regression=r, N=1) for v in [-20, -5, -3.1, -2, -1.61, -1, 0.5, 3] for r in ("c", "ct")], rtol=1e-5, atol=1e-12)

    j = js["spi_daily"]
    close("normPpf", j["ppf"], stats.norm.ppf([0.001, 0.025, 0.5, 0.9, 0.999999]), rtol=2e-9, atol=1e-12)
    close("normCdf", j["cdf"], stats.norm.cdf([-8, -3, 0, 1.5]), rtol=2e-7)
    from scipy.special import gammaln
    close("lgamma", j["lgamma"], gammaln([0.3, 1.5, 7.2, 150]), rtol=1e-12)
    close("chi2 sf", j["chi2"], [stats.chi2.sf(a, k) for a, k in [(3, 2), (25, 10), (80, 10)]], rtol=1e-9)

    total = sum(1 for _ in raw) * 42 + 5 + n_ur
    if FAIL:
        print("FAILED:\n  " + "\n  ".join(FAIL))
        return 1
    print(f"All checks passed (~{total} comparisons on {', '.join(raw)}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
