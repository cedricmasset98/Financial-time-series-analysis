// Statistics library of the Financial Time Series Analysis site.
//
// Pure functions on plain arrays of numbers, no dependency. Conventions follow the
// Python tools used before (numpy / scipy / pandas / statsmodels) unless a comment says
// otherwise; tests/test_stats.py checks every function against them.
//
//   skewness, kurtosis   population (biased) moments, as scipy.stats.skew / kurtosis;
//                        kurtosis is EXCESS kurtosis (normal = 0)
//   std                  sample standard deviation (ddof = 1), as pandas
//   quantile             linear interpolation, as numpy / pandas

// ------------------------------------------------------------------ basic moments

export function mean(x) {
  let s = 0;
  for (let i = 0; i < x.length; i++) s += x[i];
  return s / x.length;
}

export function variance(x, ddof = 1) {
  const m = mean(x);
  let s = 0;
  for (let i = 0; i < x.length; i++) s += (x[i] - m) ** 2;
  return s / (x.length - ddof);
}

export const std = (x, ddof = 1) => Math.sqrt(variance(x, ddof));

function centralMoments(x) {
  const n = x.length, m = mean(x);
  let m2 = 0, m3 = 0, m4 = 0;
  for (let i = 0; i < n; i++) {
    const d = x[i] - m, d2 = d * d;
    m2 += d2; m3 += d2 * d; m4 += d2 * d2;
  }
  return { m, m2: m2 / n, m3: m3 / n, m4: m4 / n };
}

export function skewness(x) {
  const { m2, m3 } = centralMoments(x);
  return m3 / m2 ** 1.5;
}

export function kurtosis(x) {
  const { m2, m4 } = centralMoments(x);
  return m4 / (m2 * m2) - 3;
}

export function sorted(x) {
  return Float64Array.from(x).sort();
}

export function quantile(x, p, isSorted = false) {
  const s = isSorted ? x : sorted(x);
  const h = (s.length - 1) * p, lo = Math.floor(h), hi = Math.ceil(h);
  return s[lo] + (h - lo) * (s[hi] - s[lo]);
}

export const median = (x) => quantile(x, 0.5);

export function min(x) { let v = Infinity; for (const a of x) if (a < v) v = a; return v; }
export function max(x) { let v = -Infinity; for (const a of x) if (a > v) v = a; return v; }

// ------------------------------------------------------------------ prices and returns

export function returns(prices, type = "simple") {
  const r = new Float64Array(prices.length - 1);
  for (let i = 1; i < prices.length; i++) {
    r[i - 1] = type === "log" ? Math.log(prices[i] / prices[i - 1]) : prices[i] / prices[i - 1] - 1;
  }
  return r;
}

export function drawdown(prices) {
  const dd = new Float64Array(prices.length);
  let peak = -Infinity;
  for (let i = 0; i < prices.length; i++) {
    if (prices[i] > peak) peak = prices[i];
    dd[i] = prices[i] / peak - 1;
  }
  return dd;
}

export const maxDrawdown = (prices) => min(drawdown(prices));

// Historical VaR and CVaR at level alpha (left tail, returned as negative returns).
export function varCvar(r, alpha = 0.05) {
  const s = sorted(r);
  const v = quantile(s, alpha, true);
  let sum = 0, n = 0;
  for (const a of s) { if (a <= v) { sum += a; n++; } else break; }
  return { var: v, cvar: sum / n };
}

// Ordinary least squares y = a + b x.
export function linreg(x, y) {
  const mx = mean(x), my = mean(y);
  let sxy = 0, sxx = 0;
  for (let i = 0; i < x.length; i++) {
    sxy += (x[i] - mx) * (y[i] - my);
    sxx += (x[i] - mx) ** 2;
  }
  const slope = sxy / sxx;
  return { slope, intercept: my - slope * mx };
}

// ------------------------------------------------------------------ special functions

// Complementary error function, Chebyshev fit (Numerical Recipes "erfcc"):
// relative error < 1.2e-7 everywhere, including far in the tails.
export function erfc(x) {
  const z = Math.abs(x), t = 1 / (1 + 0.5 * z);
  const r = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 +
    t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 +
    t * (-0.82215223 + t * 0.17087277)))))))));
  return x >= 0 ? r : 2 - r;
}

export const normPdf = (x, m = 0, s = 1) => Math.exp(-0.5 * ((x - m) / s) ** 2) / (s * Math.sqrt(2 * Math.PI));
export const normCdf = (x, m = 0, s = 1) => 0.5 * erfc(-(x - m) / (s * Math.SQRT2));

// Inverse normal CDF: Acklam's rational approximation (relative error < 1.2e-9). No Halley
// refinement: it would inherit the 1e-7 error of erfc above.
export function normPpf(p) {
  if (p <= 0) return -Infinity;
  if (p >= 1) return Infinity;
  const a = [-3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2, 1.38357751867269e2, -3.066479806614716e1, 2.506628277459239];
  const b = [-5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2, 6.680131188771972e1, -1.328068155288572e1];
  const c = [-7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783];
  const d = [7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996, 3.754408661907416];
  const pl = 0.02425;
  let x;
  if (p < pl) {
    const q = Math.sqrt(-2 * Math.log(p));
    x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  } else if (p <= 1 - pl) {
    const q = p - 0.5, r = q * q;
    x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
  } else {
    const q = Math.sqrt(-2 * Math.log(1 - p));
    x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  }
  return x;
}

// log Γ(x), Lanczos approximation (g = 7, 9 terms), accurate to ~1e-15 for x > 0.
const LANCZOS = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313,
  -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
export function lgamma(x) {
  if (x < 0.5) return Math.log(Math.PI / Math.abs(Math.sin(Math.PI * x))) - lgamma(1 - x);
  x -= 1;
  let a = LANCZOS[0];
  const t = x + 7.5;
  for (let i = 1; i < 9; i++) a += LANCZOS[i] / (x + i);
  return 0.5 * Math.log(2 * Math.PI) + (x + 0.5) * Math.log(t) - t + Math.log(a);
}

// Regularised upper incomplete gamma Q(a, x) (Numerical Recipes gammq).
export function gammaQ(a, x) {
  if (x <= 0) return 1;
  const gln = lgamma(a);
  if (x < a + 1) {
    let ap = a, sum = 1 / a, del = sum;
    for (let n = 0; n < 1000; n++) {
      ap += 1; del *= x / ap; sum += del;
      if (Math.abs(del) < Math.abs(sum) * 1e-15) break;
    }
    return 1 - sum * Math.exp(-x + a * Math.log(x) - gln);
  }
  let b = x + 1 - a, c = 1 / 1e-300, d = 1 / b, h = d;
  for (let i = 1; i < 1000; i++) {
    const an = -i * (i - a);
    b += 2;
    d = an * d + b; if (Math.abs(d) < 1e-300) d = 1e-300;
    c = b + an / c; if (Math.abs(c) < 1e-300) c = 1e-300;
    d = 1 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) < 1e-15) break;
  }
  return Math.exp(-x + a * Math.log(x) - gln) * h;
}

export const chi2Sf = (x, k) => gammaQ(k / 2, x / 2);

// ------------------------------------------------------------------ autocorrelation

// Sample autocorrelation, as statsmodels acf (denominator n, mean removed).
export function acf(x, nlags) {
  const n = x.length, m = mean(x);
  let c0 = 0;
  for (let i = 0; i < n; i++) c0 += (x[i] - m) ** 2;
  const out = [1];
  for (let k = 1; k <= nlags; k++) {
    let ck = 0;
    for (let i = 0; i + k < n; i++) ck += (x[i] - m) * (x[i + k] - m);
    out.push(ck / c0);
  }
  return out;
}

// Partial autocorrelation by Durbin-Levinson on the acf, as statsmodels pacf(method="ywm").
export function pacf(x, nlags) {
  const r = acf(x, nlags);
  const out = [1];
  let phi = [];
  let v = 1;
  for (let k = 1; k <= nlags; k++) {
    let num = r[k];
    for (let j = 1; j < k; j++) num -= phi[j - 1] * r[k - j];
    const a = num / v;
    const next = [];
    for (let j = 1; j < k; j++) next.push(phi[j - 1] - a * phi[k - j - 1]);
    next.push(a);
    phi = next;
    v *= 1 - a * a;
    out.push(a);
  }
  return out;
}

// Ljung-Box Q statistic up to lag h, as statsmodels acorr_ljungbox.
export function ljungBox(x, h) {
  const n = x.length, r = acf(x, h);
  let q = 0;
  for (let k = 1; k <= h; k++) q += r[k] * r[k] / (n - k);
  q *= n * (n + 2);
  return { stat: q, p: chi2Sf(q, h), lags: h };
}

// ------------------------------------------------------------------ normality tests

// Jarque-Bera, as scipy.stats.jarque_bera (biased skewness and excess kurtosis).
export function jarqueBera(x) {
  const n = x.length, s = skewness(x), k = kurtosis(x);
  const stat = n / 6 * (s * s + k * k / 4);
  return { stat, p: Math.exp(-stat / 2) };
}

// Lilliefors test: Kolmogorov-Smirnov against a normal law whose mean and standard
// deviation are estimated from the sample. Statistic as statsmodels lilliefors;
// p-value as R nortest::lillie.test (Dallal-Wilkinson approximation, Stephens'
// modified statistic above 0.10).
export function lilliefors(x) {
  const n = x.length, m = mean(x), s = std(x), z = sorted(x);
  let dp = 0, dm = 0;
  for (let i = 0; i < n; i++) {
    const f = normCdf((z[i] - m) / s);
    dp = Math.max(dp, (i + 1) / n - f);
    dm = Math.max(dm, f - i / n);
  }
  const D = Math.max(dp, dm);
  const [Kd, nd] = n <= 100 ? [D, n] : [D * (n / 100) ** 0.49, 100];
  let p = Math.exp(-7.01256 * Kd * Kd * (nd + 2.78019) + 2.99587 * Kd * Math.sqrt(nd + 2.78019)
    - 0.122119 + 0.974598 / Math.sqrt(nd) + 1.67997 / nd);
  if (p > 0.1) {
    const K = (Math.sqrt(n) - 0.01 + 0.85 / Math.sqrt(n)) * D;
    if (K <= 0.302) p = 1;
    else if (K <= 0.5) p = 2.76773 - 19.828315 * K + 80.709644 * K ** 2 - 138.55152 * K ** 3 + 81.218052 * K ** 4;
    else if (K <= 0.9) p = -4.901232 + 40.662806 * K - 97.490286 * K ** 2 + 94.029866 * K ** 3 - 32.355711 * K ** 4;
    else if (K <= 1.31) p = 6.198765 - 19.558097 * K + 23.186922 * K ** 2 - 12.234627 * K ** 3 + 2.423045 * K ** 4;
    else p = 0;
  }
  // position of the largest gap, for the chart
  let iMax = 0, best = -1;
  for (let i = 0; i < n; i++) {
    const f = normCdf((z[i] - m) / s);
    const g = Math.max(Math.abs((i + 1) / n - f), Math.abs(f - i / n));
    if (g > best) { best = g; iMax = i; }
  }
  return { stat: D, p: Math.min(1, Math.max(0, p)), at: z[iMax], mean: m, sd: s };
}

// Anderson-Darling test for normality with estimated parameters. Statistic as
// scipy.stats.anderson; p-value as R nortest::ad.test (D'Agostino & Stephens 1986).
export function andersonDarling(x) {
  const n = x.length, m = mean(x), s = std(x), z = sorted(x);
  const logcdf = (v) => Math.log(normCdf(v));
  let h = 0;
  for (let i = 0; i < n; i++) {
    const a = (z[i] - m) / s, b = (z[n - 1 - i] - m) / s;
    h += (2 * (i + 1) - 1) * (logcdf(a) + logcdf(-b));
  }
  const A = -n - h / n;
  const AA = A * (1 + 0.75 / n + 2.25 / (n * n));
  let p;
  if (AA < 0.2) p = 1 - Math.exp(-13.436 + 101.14 * AA - 223.73 * AA * AA);
  else if (AA < 0.34) p = 1 - Math.exp(-8.318 + 42.796 * AA - 59.938 * AA * AA);
  else if (AA < 0.6) p = Math.exp(0.9177 - 4.279 * AA - 1.38 * AA * AA);
  else if (AA < 10) p = Math.exp(1.2937 - 5.709 * AA + 0.0186 * AA * AA);
  else p = 3.7e-24;
  return { stat: A, p };
}

// Normal QQ plot: plotting positions i / (n + 1), as the previous app.
export function qq(x) {
  const z = sorted(x), n = z.length, theo = new Float64Array(n);
  for (let i = 0; i < n; i++) theo[i] = normPpf((i + 1) / (n + 1));
  return { theoretical: theo, sample: z, ...linreg(theo, z) };
}

// ------------------------------------------------------------------ distributions

export function studentLogpdf(x, nu, loc, scale) {
  const z = (x - loc) / scale;
  return lgamma((nu + 1) / 2) - lgamma(nu / 2) - 0.5 * Math.log(nu * Math.PI) - Math.log(scale)
    - (nu + 1) / 2 * Math.log1p(z * z / nu);
}

export const studentPdf = (x, nu, loc, scale) => Math.exp(studentLogpdf(x, nu, loc, scale));

export function studentLoglik(x, nu, loc, scale) {
  const c = lgamma((nu + 1) / 2) - lgamma(nu / 2) - 0.5 * Math.log(nu * Math.PI) - Math.log(scale);
  const e = (nu + 1) / 2;
  let s = 0;
  for (let i = 0; i < x.length; i++) {
    const z = (x[i] - loc) / scale;
    s -= e * Math.log1p(z * z / nu);
  }
  return s + x.length * c;
}

export function normalLoglik(x, m, s) {
  let q = 0;
  for (let i = 0; i < x.length; i++) q += ((x[i] - m) / s) ** 2;
  return -x.length * (Math.log(s) + 0.5 * Math.log(2 * Math.PI)) - 0.5 * q;
}

// Nelder-Mead minimiser (adaptive coefficients, Gao & Han 2012).
export function nelderMead(f, x0, { step = 0.1, maxIter = 4000, tol = 1e-10 } = {}) {
  const n = x0.length;
  const al = 1, ga = 1 + 2 / n, rh = 0.75 - 1 / (2 * n), si = 1 - 1 / n;
  let pts = [x0.slice()];
  for (let i = 0; i < n; i++) {
    const p = x0.slice();
    p[i] = p[i] !== 0 ? p[i] * (1 + step) : step;
    pts.push(p);
  }
  let vals = pts.map(f);
  for (let it = 0; it < maxIter; it++) {
    const idx = vals.map((v, i) => i).sort((a, b) => vals[a] - vals[b]);
    pts = idx.map((i) => pts[i]); vals = idx.map((i) => vals[i]);
    if (Math.abs(vals[n] - vals[0]) <= tol * (Math.abs(vals[0]) + 1e-12)) break;
    const c = new Array(n).fill(0);
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) c[j] += pts[i][j] / n;
    const at = (t) => c.map((cj, j) => cj + t * (pts[n][j] - cj));
    const xr = at(-al), fr = f(xr);
    if (fr < vals[0]) {
      const xe = at(-al * ga), fe = f(xe);
      if (fe < fr) { pts[n] = xe; vals[n] = fe; } else { pts[n] = xr; vals[n] = fr; }
    } else if (fr < vals[n - 1]) {
      pts[n] = xr; vals[n] = fr;
    } else {
      const outside = fr < vals[n];
      const xc = at(outside ? -al * rh : rh), fc = f(xc);
      if (fc <= (outside ? fr : vals[n])) { pts[n] = xc; vals[n] = fc; }
      else {
        for (let i = 1; i <= n; i++) {
          pts[i] = pts[i].map((v, j) => pts[0][j] + si * (v - pts[0][j]));
          vals[i] = f(pts[i]);
        }
      }
    }
  }
  return { x: pts[0], fx: vals[0] };
}

// Student-t maximum likelihood on (degrees of freedom, location, scale), as scipy.stats.t.fit.
export function studentFit(x) {
  const k = kurtosis(x);
  const nu0 = k > 0.1 ? Math.min(100, 4 + 6 / k) : 30;
  const s0 = std(x) * Math.sqrt(Math.max(0.05, (nu0 - 2) / nu0));
  const sc = std(x);
  // parameters: log nu, loc / sd, log(scale / sd) — scaled for a well-conditioned search
  const negll = ([lnu, l, ls]) => -studentLoglik(x, Math.exp(lnu), l * sc, Math.exp(ls) * sc);
  let best = nelderMead(negll, [Math.log(nu0), median(x) / sc, Math.log(s0 / sc)]);
  best = nelderMead(negll, best.x, { step: 0.02 }); // restart from the optimum to polish it
  const [lnu, l, ls] = best.x;
  return { df: Math.exp(lnu), loc: l * sc, scale: Math.exp(ls) * sc, loglik: -best.fx };
}

// Student-t with mean and standard deviation fixed at their sample values; only the
// degrees of freedom are estimated. For a Student-t, Var = scale² ν / (ν − 2), so the
// scale that matches the sample standard deviation σ is σ √((ν − 2) / ν), with ν > 2.
// (The previous app fixed scale = σ, which makes the curve too wide.)
export function studentFitFixed(x) {
  const m = mean(x), s = std(x);
  const ll = (nu) => studentLoglik(x, nu, m, s * Math.sqrt((nu - 2) / nu));
  // golden-section search on log(ν − 2)
  let a = Math.log(0.01), b = Math.log(500);
  const g = (Math.sqrt(5) - 1) / 2;
  let c = b - g * (b - a), d = a + g * (b - a);
  let fc = -ll(2 + Math.exp(c)), fd = -ll(2 + Math.exp(d));
  for (let i = 0; i < 200 && b - a > 1e-9; i++) {
    if (fc < fd) { b = d; d = c; fd = fc; c = b - g * (b - a); fc = -ll(2 + Math.exp(c)); }
    else { a = c; c = d; fc = fd; d = a + g * (b - a); fd = -ll(2 + Math.exp(d)); }
  }
  const nu = 2 + Math.exp((a + b) / 2);
  return { df: nu, loc: m, scale: s * Math.sqrt((nu - 2) / nu), sd: s, loglik: ll(nu) };
}

// Gaussian kernel density with Scott's bandwidth, as scipy.stats.gaussian_kde.
export function kde(x, grid) {
  const n = x.length, h = std(x) * n ** (-1 / 5);
  const c = 1 / (n * h * Math.sqrt(2 * Math.PI));
  return grid.map((g) => {
    let s = 0;
    for (let i = 0; i < n; i++) { const u = (g - x[i]) / h; s += Math.exp(-0.5 * u * u); }
    return s * c;
  });
}

export function linspace(a, b, n) {
  return Array.from({ length: n }, (_, i) => a + (b - a) * i / (n - 1));
}

// ------------------------------------------------------------------ rolling windows

// Rolling mean, sd (ddof 1), skewness and excess kurtosis (biased, as scipy) over w
// observations; NaN until the window is full. Computed from running power sums of the
// deviations from the global mean, which keeps the sums well-conditioned for returns.
export function rollingMoments(x, w) {
  const n = x.length, g = mean(x);
  const out = { mean: new Float64Array(n).fill(NaN), sd: new Float64Array(n).fill(NaN),
    skew: new Float64Array(n).fill(NaN), kurt: new Float64Array(n).fill(NaN) };
  let s1 = 0, s2 = 0, s3 = 0, s4 = 0;
  for (let i = 0; i < n; i++) {
    const d = x[i] - g;
    s1 += d; s2 += d * d; s3 += d * d * d; s4 += d * d * d * d;
    if (i >= w) {
      const e = x[i - w] - g;
      s1 -= e; s2 -= e * e; s3 -= e * e * e; s4 -= e * e * e * e;
    }
    if (i >= w - 1) {
      const m = s1 / w;
      const m2 = s2 / w - m * m;
      const m3 = s3 / w - 3 * m * s2 / w + 2 * m ** 3;
      const m4 = s4 / w - 4 * m * s3 / w + 6 * m * m * s2 / w - 3 * m ** 4;
      out.mean[i] = m + g;
      out.sd[i] = Math.sqrt(Math.max(0, m2) * w / (w - 1));
      out.skew[i] = m3 / m2 ** 1.5;
      out.kurt[i] = m4 / (m2 * m2) - 3;
    }
  }
  return out;
}

// Rolling Pearson correlation over w observations, as pandas rolling(w).corr.
export function rollingCorr(x, y, w) {
  const n = x.length, gx = mean(x), gy = mean(y), out = new Float64Array(n).fill(NaN);
  let sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0;
  for (let i = 0; i < n; i++) {
    const a = x[i] - gx, b = y[i] - gy;
    sx += a; sy += b; sxx += a * a; syy += b * b; sxy += a * b;
    if (i >= w) {
      const c = x[i - w] - gx, d = y[i - w] - gy;
      sx -= c; sy -= d; sxx -= c * c; syy -= d * d; sxy -= c * d;
    }
    if (i >= w - 1) {
      const cov = sxy - sx * sy / w, vx = sxx - sx * sx / w, vy = syy - sy * sy / w;
      out[i] = cov / Math.sqrt(vx * vy);
    }
  }
  return out;
}

export function corr(x, y) {
  const mx = mean(x), my = mean(y);
  let sxy = 0, sxx = 0, syy = 0;
  for (let i = 0; i < x.length; i++) {
    const a = x[i] - mx, b = y[i] - my;
    sxy += a * b; sxx += a * a; syy += b * b;
  }
  return sxy / Math.sqrt(sxx * syy);
}

// ------------------------------------------------------------------ heteroskedasticity

// Sample autocorrelations with standard errors robust to heteroskedasticity: under H0 (no
// autocorrelation, but possibly volatility clustering), se(ρ̂_k) = √(Σ d_t² d_{t−k}²) / Σ d_t²
// with d = x − x̄. Under iid returns this reduces to about 1/√n.
export function acfRobust(x, nlags) {
  const n = x.length, m = mean(x), d = Float64Array.from(x, (v) => v - m);
  let s2 = 0;
  for (let i = 0; i < n; i++) s2 += d[i] * d[i];
  const se = [0];
  for (let k = 1; k <= nlags; k++) {
    let q = 0;
    for (let t = k; t < n; t++) q += d[t] * d[t] * d[t - k] * d[t - k];
    se.push(Math.sqrt(q) / s2);
  }
  return { rho: acf(x, nlags), se };
}

// Portmanteau test robust to heteroskedasticity: Q* = Σ_{k≤h} (ρ̂_k / se_k)² ~ χ²_h
// (Lobato, Nankervis and Savin 2001, without the cross-lag terms).
export function ljungBoxRobust(x, h) {
  const { rho, se } = acfRobust(x, h);
  let q = 0;
  for (let k = 1; k <= h; k++) q += (rho[k] / se[k]) ** 2;
  return { stat: q, p: chi2Sf(q, h), lags: h };
}

// EWMA volatility (RiskMetrics): σ²_t = λ σ²_{t−1} + (1 − λ) x²_{t−1}, i.e. σ_t uses data up to
// t − 1 only. Started with the mean of the first `init` squared returns.
export function ewmaVol(x, lambda = 0.94, init = 30) {
  const n = x.length, m0 = Math.min(init, n), out = new Float64Array(n);
  let s2 = 0;
  for (let i = 0; i < m0; i++) s2 += x[i] * x[i];
  s2 /= m0;
  for (let t = 0; t < n; t++) {
    out[t] = Math.sqrt(s2);
    s2 = lambda * s2 + (1 - lambda) * x[t] * x[t];
  }
  return out;
}

// Variance ratio of Lo and MacKinlay (1988) on log prices lp, for each horizon h (in periods):
//   VR(h) = σ²_c(h) / σ²_a, with σ²_a the variance of one-period changes and σ²_c(h) the variance of
//   overlapping h-period changes, both bias-corrected:
//   σ²_c(h) = Σ_{t≥h} (lp_t − lp_{t−h} − h μ̂)² / m,  m = h (n − h + 1)(1 − h/n),  n one-period changes.
// Under a random walk VR(h) = 1 at every horizon; mean reversion gives VR < 1, momentum VR > 1.
// se is the standard error of VR(h) robust to heteroskedasticity, √(θ*(h)/n):
//   θ*(h) = Σ_{j=1}^{h−1} [2(h − j)/h]² δ̂_j,  δ̂_j = n Σ_t d_t² d_{t−j}² / (Σ_t d_t²)²,  d_t = Δlp_t − μ̂.
// Matches arch.unitroot.VarianceRatio(lp, h, trend="c", debiased=True, robust=True, overlap=True).
export function varianceRatio(lp, hs) {
  const n = lp.length - 1;
  const d = new Float64Array(n);
  for (let t = 0; t < n; t++) d[t] = lp[t + 1] - lp[t];
  const mu = (lp[n] - lp[0]) / n;
  let ss = 0;
  for (let t = 0; t < n; t++) { d[t] -= mu; ss += d[t] * d[t]; }
  const s2a = ss / (n - 1), hmax = Math.max(...hs);
  const delta = new Float64Array(hmax), d2 = d.map((v) => v * v);
  for (let j = 1; j < hmax; j++) {
    let a = 0;
    for (let t = j; t < n; t++) a += d2[t] * d2[t - j];
    delta[j] = n * a / (ss * ss);
  }
  return hs.filter((h) => h >= 1 && h < n).map((h) => {
    let a = 0;
    for (let t = h; t <= n; t++) { const e = lp[t] - lp[t - h] - h * mu; a += e * e; }
    const m = h * (n - h + 1) * (1 - h / n);
    let theta = 0;
    for (let j = 1; j < h; j++) theta += (2 * (h - j) / h) ** 2 * delta[j];
    return { h, vr: a / m / s2a, se: Math.sqrt(theta / n) };
  });
}

// ------------------------------------------------------------------ unit-root and stationarity tests

// Cross-products X'X, X'y, y'y of a design given as columns.
function crossProducts(cols, y) {
  const k = cols.length, n = y.length, G = Array.from({ length: k }, () => new Float64Array(k)), h = new Float64Array(k);
  for (let a = 0; a < k; a++) {
    const ca = cols[a];
    for (let b = 0; b <= a; b++) {
      const cb = cols[b];
      let s = 0;
      for (let i = 0; i < n; i++) s += ca[i] * cb[i];
      G[a][b] = G[b][a] = s;
    }
    let s = 0;
    for (let i = 0; i < n; i++) s += ca[i] * y[i];
    h[a] = s;
  }
  let yy = 0;
  for (let i = 0; i < n; i++) yy += y[i] * y[i];
  return { G, h, yy };
}

// Cholesky factor of the leading k×k block of G (null if not positive definite).
function cholesky(G, k) {
  const L = Array.from({ length: k }, () => new Float64Array(k));
  for (let i = 0; i < k; i++) {
    for (let j = 0; j <= i; j++) {
      let s = G[i][j];
      for (let m = 0; m < j; m++) s -= L[i][m] * L[j][m];
      if (i === j) { if (!(s > 0)) return null; L[i][i] = Math.sqrt(s); } else L[i][j] = s / L[j][j];
    }
  }
  return L;
}

function cholSolve(L, b) {
  const k = L.length, z = new Float64Array(k), x = new Float64Array(k);
  for (let i = 0; i < k; i++) { let s = b[i]; for (let m = 0; m < i; m++) s -= L[i][m] * z[m]; z[i] = s / L[i][i]; }
  for (let i = k - 1; i >= 0; i--) { let s = z[i]; for (let m = i + 1; m < k; m++) s -= L[m][i] * x[m]; x[i] = s / L[i][i]; }
  return x;
}

// MacKinnon (1994, 2010) response surfaces for the ADF test with one variable, as statsmodels
// (adfvalues.py): p-value = Φ(polynomial in the statistic), critical value = polynomial in 1/n.
const MACKINNON = {
  c: { max: 2.74, min: -18.83, star: -1.61, small: [2.1659, 1.4412, 0.038269], large: [1.7339, 0.93202, -0.12745, -0.010368],
    crit: [[-3.43035, -6.5393, -16.786, -79.433], [-2.86154, -2.8903, -4.234, -40.04], [-2.56677, -1.5384, -2.809, 0]] },
  ct: { max: 0.7, min: -16.18, star: -2.89, small: [3.2512, 1.6047, 0.049588], large: [2.5261, 0.61654, -0.37956, -0.060285],
    crit: [[-3.95877, -9.0531, -28.428, -134.155], [-3.41049, -4.3904, -9.036, -45.374], [-3.12705, -2.5856, -3.925, -22.38]] },
};
const poly = (c, x) => c.reduceRight((acc, a) => acc * x + a, 0);   // c[0] + c[1] x + c[2] x² + …

export function mackinnonP(stat, regression = "c") {
  const m = MACKINNON[regression];
  if (stat > m.max) return 1;
  if (stat < m.min) return 0;
  return normCdf(poly(stat <= m.star ? m.small : m.large, stat));
}

export function mackinnonCrit(regression, nobs) {
  return MACKINNON[regression].crit.map((c) => poly(c, 1 / nobs));
}

// Augmented Dickey-Fuller test, as statsmodels adfuller(x, regression, autolag="AIC"):
//   Δx_t = α (+ β t) + γ x_{t−1} + Σ_{j=1..p} δ_j Δx_{t−j} + ε_t,   H0: γ = 0 (unit root).
// The lag p minimises the AIC over 0 … maxlag = ⌈12 (n/100)^{1/4}⌉ on a common sample, then the
// regression is re-estimated with p lags on all the observations available. The statistic is the
// t-ratio of γ; p-value and critical values from MacKinnon. regression: "c" or "ct".
export function adf(x, regression = "c", maxlag = null) {
  const n0 = x.length, ntrend = regression === "ct" ? 2 : 1;
  if (maxlag == null) maxlag = Math.min(Math.floor(n0 / 2) - ntrend - 1, Math.ceil(12 * Math.pow(n0 / 100, 0.25)));
  if (!(maxlag >= 0) || n0 < 10) return null;
  const dx = new Float64Array(n0 - 1);
  for (let i = 0; i < n0 - 1; i++) dx[i] = x[i + 1] - x[i];
  // Design on rows j = L … n0−2 of dx, with P lagged differences. The trend is scaled and the level
  // centred: with a constant in the regression this changes neither the residuals nor the t-ratio
  // of γ, and it keeps the normal equations well conditioned.
  const design = (L, P) => {
    const nobs = n0 - 1 - L, cols = [], y = dx.subarray(L);
    cols.push(new Float64Array(nobs).fill(1));
    if (ntrend === 2) cols.push(Float64Array.from({ length: nobs }, (_, i) => (i + 1) / nobs - 0.5));
    let mu = 0;
    for (let i = 0; i < nobs; i++) mu += x[L + i];
    mu /= nobs;
    cols.push(Float64Array.from({ length: nobs }, (_, i) => x[L + i] - mu));
    for (let k = 1; k <= P; k++) cols.push(dx.slice(L - k, L - k + nobs));
    return { cols, y, nobs };
  };
  // lag selection: nested models, one set of cross-products
  const full = design(maxlag, maxlag), cp = crossProducts(full.cols, full.y);
  let best = 0, bestIC = Infinity;
  for (let p = 0; p <= maxlag; p++) {
    const k = ntrend + 1 + p, L = cholesky(cp.G, k);
    if (!L) break;
    const b = cholSolve(L, cp.h.subarray(0, k));
    let ssr = cp.yy;
    for (let a = 0; a < k; a++) ssr -= b[a] * cp.h[a];
    const ic = full.nobs * Math.log(ssr / full.nobs) + 2 * k;
    if (ic < bestIC) { bestIC = ic; best = p; }
  }
  // final regression with the chosen lag
  const d = design(best, best), k = d.cols.length, c2 = crossProducts(d.cols, d.y), L = cholesky(c2.G, k);
  if (!L) return null;
  const b = cholSolve(L, c2.h);
  let ssr = 0;
  for (let i = 0; i < d.nobs; i++) {
    let e = d.y[i];
    for (let a = 0; a < k; a++) e -= b[a] * d.cols[a][i];
    ssr += e * e;
  }
  const g = ntrend, unit = new Float64Array(k); unit[g] = 1;
  const vg = cholSolve(L, unit)[g] * ssr / (d.nobs - k);
  const stat = b[g] / Math.sqrt(vg);
  const crit = mackinnonCrit(regression, d.nobs);
  return { stat, p: mackinnonP(stat, regression), lags: best, nobs: d.nobs, crit: { 1: crit[0], 5: crit[1], 10: crit[2] }, regression };
}

// KPSS test, as statsmodels kpss(x, regression, nlags="auto"):
//   x_t = (β t +) r_t + u_t, r_t random walk,   H0: var of the random-walk innovations = 0 (stationary).
// η = Σ S_t² / (n² s²), S_t partial sums of the residuals of x on a constant (and a trend),
// s² Newey-West long-run variance with the Bartlett kernel and the lag of Hobijn, Franses and
// Ooms (1998). The p-value is interpolated in the table of Kwiatkowski et al. (1992), so it is
// bounded to [0.01, 0.10]: `bound` says when the true value lies beyond.
export function kpss(x, regression = "c") {
  const n = x.length;
  if (n < 10) return null;
  const e = new Float64Array(n);
  if (regression === "ct") {
    const t = Float64Array.from({ length: n }, (_, i) => i + 1), { slope, intercept } = linreg(t, x);
    for (let i = 0; i < n; i++) e[i] = x[i] - intercept - slope * t[i];
  } else {
    const m = mean(x);
    for (let i = 0; i < n; i++) e[i] = x[i] - m;
  }
  const gamma = (i) => { let s = 0; for (let t = i; t < n; t++) s += e[t] * e[t - i]; return s; };
  // automatic bandwidth (Hobijn et al., 1998)
  const covlags = Math.floor(Math.pow(n, 2 / 9));
  let s0 = gamma(0) / n, s1 = 0;
  for (let i = 1; i <= covlags; i++) { const g = gamma(i) / (n / 2); s0 += g; s1 += i * g; }
  const sh = s1 / s0;
  const lags = Math.min(n - 1, Math.max(0, Math.floor(1.1447 * Math.pow(sh * sh, 1 / 3) * Math.pow(n, 1 / 3))));
  let lrv = gamma(0);
  for (let i = 1; i <= lags; i++) lrv += 2 * gamma(i) * (1 - i / (lags + 1));
  lrv /= n;
  let S = 0, eta = 0;
  for (let i = 0; i < n; i++) { S += e[i]; eta += S * S; }
  const stat = eta / (n * n) / lrv;
  const crit = regression === "ct" ? [0.119, 0.146, 0.176, 0.216] : [0.347, 0.463, 0.574, 0.739], pv = [0.10, 0.05, 0.025, 0.01];
  let p, bound = "";
  if (stat <= crit[0]) { p = pv[0]; if (stat < crit[0]) bound = ">"; }
  else if (stat >= crit[3]) { p = pv[3]; if (stat > crit[3]) bound = "<"; }
  else {
    let j = 0; while (stat > crit[j + 1]) j++;
    p = pv[j] + (pv[j + 1] - pv[j]) * (stat - crit[j]) / (crit[j + 1] - crit[j]);
  }
  return { stat, p, bound, lags, nobs: n, crit: { 10: crit[0], 5: crit[1], 2.5: crit[2], 1: crit[3] }, regression };
}
