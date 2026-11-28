// Financial Time Series Analysis — page logic.
// All calculations run in the browser (js/stats.js); charts use Plotly (vendor/).

import * as S from "./stats.js";
import { init, unlock, unlockFromStorage, forget, loadCatalogue, loadAsset, normalise } from "./data.js";
import { runBruteForce } from "./bruteforce.js";

const DAY = 86400000;
const PPY = { D: 252, W: 52, M: 12, Y: 1 };
const UNIT = { D: "days", W: "weeks", M: "months", Y: "years" };
const FREQ = { D: "daily", W: "weekly", M: "monthly", Y: "yearly" };
const WIN_DEFAULT = { D: 252, W: 52, M: 36, Y: 10 };
const CORR_WIN_DEFAULT = { D: 126, W: 52, M: 36, Y: 10 };
const MAX_PICK = 8;

// Colour rule of the site: blue = observed, red / orange = fitted models, grey = references.
// Multi-asset charts use the categorical palette (fixed order, colour follows the asset).
const SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"];
const BLUE = "#257de0", BLUE_DARK = "#1757ac", MODEL = "#c8302f", MODEL2 = "#e07b00", REF = "#8a8a8a", GREY = "#9a9a9a";
const INK = "#191919", INK2 = "#5e5e5e", GRID = "#e7e7e7", AXIS = "#c2c2c2";

// The analyses, grouped in numbered sections like an article.
const SECTIONS = [
  { name: "Prices", tabs: [["price", "Price and drawdown"], ["trend", "Random walk"]] },
  { name: "Distribution", tabs: [["returns", "Returns"], ["normality", "Normality"], ["stats", "Statistics"]] },
  { name: "Time dependence", tabs: [["stationarity", "Stationarity"], ["acf", "Autocorrelation"], ["moments", "Rolling moments"], ["corr", "Correlation"]] },
  { name: "Long horizon", tabs: [["compare", "Cumulative return"], ["rolling", "Rolling return"]] },
];
const ORDER = SECTIONS.flatMap((sec, i) => sec.tabs.map(([id, label], j) => ({ id, label, sec: i, num: `${i + 1}.${j + 1}` })));
const TAB = Object.fromEntries(ORDER.map((t) => [t.id, t]));
const FIG_NUM = {}, TAB_NUM = { "t-about": "A.1" };   // figure / table numbers, filled at start
const PRESETS = [
  ["Full", () => ["", ""]],
  ["Last 5 years", (end) => [iso(Date.parse(end) - 5 * 365.25 * DAY), ""]],
  ["Dot-com 2000–03", () => ["2000-01-01", "2003-12-31"]],
  ["Crisis 2007–09", () => ["2007-06-01", "2009-12-31"]],
  ["Covid 2020", () => ["2019-10-01", "2021-06-30"]],
];

const $ = (id) => document.getElementById(id);
let cat;                       // catalogue
let state;                     // current view, mirrored in the URL
const slots = new Map();       // asset id → colour slot in the comparison charts

// ===================================================================== state & URL

const DEFAULTS = {
  asset: "spi", series: "tr", ccy: "local", from: "", to: "", freq: "D", ret: "simple",
  tab: "price", log: false, orig: "", ewma: false, nlags: 20, mwin: 0, horizon: 1, cmp: [], cor: [], ca: "", cb: "", cw: 0,
};

function readURL() {
  const q = new URLSearchParams(location.search), s = { ...DEFAULTS };
  for (const k of Object.keys(DEFAULTS)) {
    if (!q.has(k)) continue;
    const v = q.get(k), d = DEFAULTS[k];
    s[k] = Array.isArray(d) ? v.split(",").filter((id) => cat.byId[id])
      : typeof d === "number" ? Number(v) || d : typeof d === "boolean" ? v === "1" : v;
  }
  if (!cat.byId[s.asset]) s.asset = cat.byId.spi ? "spi" : cat.assets[0].id;
  if (!PPY[s.freq]) s.freq = "D";
  return s;
}

function writeURL() {
  const q = new URLSearchParams();
  for (const [k, d] of Object.entries(DEFAULTS)) {
    const v = state[k];
    if (Array.isArray(d) ? v.length : v !== d && v !== "") {
      q.set(k, Array.isArray(v) ? v.join(",") : typeof v === "boolean" ? (v ? "1" : "0") : v);
    }
  }
  const qs = q.toString();
  history.replaceState(null, "", qs ? `?${qs}` : location.pathname);
}

function set(patch) {
  Object.assign(state, patch);
  writeURL();
  syncControls();
  render();
}

// ===================================================================== series pipeline

const pickKey = (meta) =>
  state.series === "price" && meta.series.includes("price") ? "price"
    : meta.series.includes("tr") ? "tr" : "price";

// value in CHF = value × rate, with the last rate known on or before each date (≤ 7 days old)
function convert(t, v, ft, fv) {
  const ot = [], ov = [];
  let j = 0;
  for (let i = 0; i < t.length; i++) {
    while (j + 1 < ft.length && ft[j + 1] <= t[i]) j++;
    if (ft[j] <= t[i] && t[i] - ft[j] <= 7 * DAY) { ot.push(t[i]); ov.push(v[i] * fv[j]); }
  }
  return [Float64Array.from(ot), Float64Array.from(ov)];
}

function periodKey(ms, freq) {
  const d = Math.floor(ms / DAY);
  if (freq === "D") return d;
  if (freq === "W") return Math.floor((d + 3) / 7); // weeks Monday → Sunday (1 Jan 1970 was a Thursday)
  const dt = new Date(ms);
  return freq === "M" ? dt.getUTCFullYear() * 12 + dt.getUTCMonth() : dt.getUTCFullYear();
}

// last observation of each period; k = period key (used to align assets)
function resample(t, v, freq) {
  const ot = [], ov = [], ok = [];
  for (let i = 0; i < t.length; i++) {
    const k = periodKey(t[i], freq);
    if (ok.length && ok[ok.length - 1] === k) { ot[ot.length - 1] = t[i]; ov[ov.length - 1] = v[i]; }
    else { ot.push(t[i]); ov.push(v[i]); ok.push(k); }
  }
  return { t: ot, v: Float64Array.from(ov), k: ok };
}

async function seriesFor(id) {
  const meta = cat.byId[id], a = await loadAsset(id), key = pickKey(meta);
  let t = a.t, v = a[key], ccy = meta.currency, warn = "";
  if (state.ccy === "CHF" && meta.currency !== "CHF") {
    const fxId = cat.fx[meta.currency];
    if (fxId) {
      const f = await loadAsset(fxId);
      [t, v] = convert(t, v, f.t, f.price);
      ccy = "CHF";
    } else warn = `No ${meta.currency}/CHF rate available: shown in ${meta.currency}.`;
  }
  const lo = state.from ? Date.parse(state.from + "T00:00:00Z") : -Infinity;
  const hi = state.to ? Date.parse(state.to + "T00:00:00Z") : Infinity;
  let i0 = 0, i1 = t.length;
  while (i0 < t.length && t[i0] < lo) i0++;
  while (i1 > i0 && t[i1 - 1] > hi) i1--;
  const r = resample(t.subarray(i0, i1), v.subarray(i0, i1), state.freq);
  return { id, meta, key, ccy, warn, ...r };
}

// Periods per year used to annualise. Weekly, monthly, yearly: 52, 12, 1. Daily: the number of
// returns per calendar year actually observed (about 252 for stock markets, more for gold and
// currencies, which also quote on days when exchanges are closed).
function ppyOf(s) {
  if (state.freq !== "D") return PPY[state.freq];
  const years = (s.t[s.t.length - 1] - s.t[0]) / (365.25 * DAY);
  return years > 0.5 ? (s.t.length - 1) / years : PPY.D;
}

// What the level of a series is: index points are not an amount of money, even for an index
// computed in CHF; an index converted to CHF is still a number of points, multiplied by a rate.
function levelLabel(s) {
  const u = s.meta.unit, conv = s.ccy !== s.meta.currency;
  if (u === "index") return conv ? `Index points × ${s.meta.currency}/CHF` : `Index level (points, ${s.meta.currency} index)`;
  if (u === "rate") return `${s.meta.currency} per ${s.meta.converts ?? "unit"}`;
  if (s.meta.kind === "SPOT") return `${s.ccy} per troy ounce`;
  if (s.key === "tr" && s.meta.series.includes("price")) return `Adjusted price, dividends reinvested (${s.ccy})`;
  return `Price (${s.ccy})`;
}

// lower-case the first letter of a label inside a sentence, but not of an acronym (CHF, USD)
const lcFirst = (t) => (/^[A-Z][a-z]/.test(t) ? t[0].toLowerCase() + t.slice(1) : t);

// Currency of the series as it should be read in a sentence
function ccyText(s) {
  const conv = s.ccy !== s.meta.currency;
  if (s.meta.unit === "index") return conv ? `${s.meta.currency} index converted to CHF` : `${s.ccy} index`;
  if (s.meta.unit === "rate") return `${s.meta.currency} per ${s.meta.converts ?? "unit"}`;
  return conv ? `converted to ${s.ccy}` : `in ${s.ccy}`;
}

function withReturns(s) {
  const r = s.v.length > 1 ? S.returns(s.v, state.ret) : new Float64Array(0);
  return { ...s, r, rt: s.t.slice(1), rk: s.k.slice(1) };
}

// returns of several assets on their common periods
function align(list) {
  const maps = list.map((s) => new Map(s.rk.map((k, i) => [k, i])));
  const keys = list[0].rk.filter((k) => maps.every((m) => m.has(k)));
  return {
    keys,
    t: keys.map((k) => list[0].rt[maps[0].get(k)]),
    r: list.map((s, j) => Float64Array.from(keys, (k) => s.r[maps[j].get(k)])),
  };
}

// ===================================================================== formatting

const fmtDate = (ms) => new Date(ms).toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });
const iso = (ms) => new Date(ms).toISOString().slice(0, 10);
const fmtMonth = (ms) => new Date(ms).toLocaleDateString("en-GB", { month: "short", year: "numeric", timeZone: "UTC" });
const minus = (t) => t.replace(/^-/, "−");   // typographic minus sign
const pct = (x, d = 2) => (Number.isFinite(x) ? `${minus((x * 100).toFixed(d))} %` : "—");
const num = (x, d = 4) => (Number.isFinite(x) ? minus(x.toFixed(d)) : "—");
const pval = (p) => (!Number.isFinite(p) ? "—" : p < 1e-4 ? "< 0.0001" : p.toFixed(4));
const int = (n) => n.toLocaleString("en-GB");
const shortName = (meta) => meta.id.toUpperCase();
const seriesLabel = (s) => (s.meta.unit === "rate" ? "exchange rate" : s.key === "tr" ? "total return" : "price");
// Formulas: M() for chart axis titles and annotations (Plotly renders $…$ with MathJax), H() for
// HTML text. Never M() in a legend entry: Plotly sizes the legend after MathJax has drawn it and
// then shifts the axes without redrawing the traces, which misplaces bars and lines. Legends use
// Plotly's own markup instead (<i>, <sub>, <sup>).
const M = (tex) => `$${tex}$`;
const H = (tex) => `\\(${tex}\\)`;
const texPct = (x, d = 2) => `${(x * 100).toFixed(d)}\\,\\%`;
const htmlNum = (x, d = 3) => {
  const [m, e] = x.toExponential(d - 1).split("e");
  return Math.abs(x) >= 1e-2 || x === 0 ? minus(x.toFixed(d)) : `${minus(m)}×10<sup>${minus(String(Number(e)))}</sup>`;
};
const esc = (x) => String(x).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

// Replace an element's HTML and typeset the formulas it contains.
function setHTML(id, html) {
  const el = $(id), MJ = window.MathJax;
  if (MJ?.typesetClear) MJ.typesetClear([el]);
  el.innerHTML = html.replace("%NUM%", TAB_NUM[id] ?? "");
  if (MJ?.typesetPromise) MJ.typesetPromise([el]).catch((e) => console.error(e));
}

// align: optional string, one letter per column ("l" left, "r" right); numbers stay right-aligned
function table(caption, head, rows, align = "") {
  const cls = (i) => (align[i] === "l" ? ' class="l"' : "");
  const th = head.map((h, i) => `<th scope="col"${cls(i)}>${h}</th>`).join("");
  const body = rows.map((r) => `<tr>${r.map((c, i) => (i ? `<td${cls(i)}>${c}</td>` : `<th scope="row">${c}</th>`)).join("")}</tr>`).join("");
  return `<table class="data"><caption><b>Table %NUM%</b> — ${caption}</caption><thead><tr>${th}</tr></thead><tbody>${body}</tbody></table>`;
}

// ===================================================================== charts

const FONT = { family: "Inter, system-ui, -apple-system, Segoe UI, Roboto, Arial, sans-serif", size: 12.5, color: INK };
const SERIF = "STIX Two Text, Iowan Old Style, Palatino, Georgia, serif";
const CONFIG = { responsive: true, displaylogo: false, modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d"] };

// Phones: charts are rebuilt for a narrow column (panels stacked, no tool bar, fewer ticks).
const NARROW = window.matchMedia("(max-width: 640px)");
const narrow = () => NARROW.matches;

function axis(extra = {}) {
  return { gridcolor: GRID, linecolor: AXIS, zeroline: false, ticks: "outside", tickcolor: AXIS, automargin: true, ...extra };
}

// The title becomes the HTML caption of the figure ("Figure 2.1 — …"), not a Plotly title.
function layout(title, extra = {}) {
  const out = {
    _caption: title,
    font: FONT, paper_bgcolor: "#fff", plot_bgcolor: "#fff",
    margin: narrow() ? { l: 50, r: 8, t: 12, b: 48 } : { l: 64, r: 20, t: 16, b: 56 },
    hovermode: "x unified", hoverlabel: { bgcolor: "#fff", bordercolor: AXIS, font: { color: INK } },
    // legend above the plot, under the caption: it never meets an axis title or the tick labels
    legend: { orientation: "h", x: 0, xanchor: "left", y: 1.02, yanchor: "bottom", font: { color: INK2, size: narrow() ? 11 : 12 } },
    xaxis: axis({ type: "date" }), yaxis: axis(),
    ...extra,
  };
  return out;
}

const hline = (y, color = AXIS, dash = "solid", xref = "paper", yref = "y") =>
  ({ type: "line", xref, yref, x0: 0, x1: 1, y0: y, y1: y, line: { color, width: 1, dash } });
const vline = (x, color = AXIS, dash = "dash") =>
  ({ type: "line", xref: "x", yref: "paper", x0: x, x1: x, y0: 0, y1: 1, line: { color, width: 1.5, dash } });

function caption(id, html) {
  const cap = $(`cap-${id}`);
  if (cap) setHTML(cap.id, `<b>Figure ${FIG_NUM[id] ?? ""}</b>${html ? ` — ${html}` : ""}`);
}

function plot(id, traces, lay) {
  caption(id, lay._caption);
  // a few charts need more room on a phone: give Plotly the height itself, not only the container
  $(id).style.height = lay._height ? `${lay._height}px` : "";
  if (lay._height) lay.height = lay._height;
  delete lay._caption; delete lay._height;
  Plotly.react($(id), traces, lay, { ...CONFIG, displayModeBar: narrow() ? false : "hover" });
}

function clear(id, message) {
  caption(id, "");
  Plotly.purge($(id));
  $(id).innerHTML = message ? `<p class="note">${message}</p>` : "";
}

// ===================================================================== tabs

const TABS = {
  async price(s) {
    const y = Array.from(s.v);
    plot("c-price", [{ x: s.t, y, type: "scatter", mode: "lines", line: { color: BLUE, width: 1.5 }, name: s.meta.name, hovertemplate: "%{y:,.2f}<extra></extra>" }],
      layout(`${s.meta.name} — ${seriesLabel(s)}, ${lcFirst(levelLabel(s))}`, { showlegend: false, yaxis: axis({ type: state.log ? "log" : "linear", title: { text: levelLabel(s) } }) }));
    const dd = S.drawdown(s.v);
    let iMin = 0; for (let i = 1; i < dd.length; i++) if (dd[i] < dd[iMin]) iMin = i;
    plot("c-dd", [{ x: s.t, y: Array.from(dd), type: "scatter", mode: "lines", fill: "tozeroy", line: { color: BLUE, width: 1 }, fillcolor: "rgba(37,125,224,0.2)", name: "Drawdown", hovertemplate: "%{y:.1%}<extra></extra>" }],
      layout(`Drawdown — maximum ${pct(dd[iMin], 1)} (${fmtDate(s.t[iMin])})`, { showlegend: false, yaxis: axis({ tickformat: ".0%", range: [Math.min(dd[iMin] * 1.05, -0.01), 0] }) }));
  },

  async trend(s) {
    // Random walk with drift for the log price: ln P_{t+h} = ln P_t + μ h + (sum of h shocks of s.d. σ).
    // μ and σ are estimated on the data up to the forecast origin only (no look-ahead).
    const lp = Float64Array.from(s.v, Math.log), n = lp.length, ppy = ppyOf(s);
    const minEst = Math.max(10, Math.round(2 * ppy));
    if (n < minEst + 3) {
      clear("c-trend", "Not enough data: the forecast needs at least two years before its origin and a few dates after it.");
      return clear("c-z", "");
    }
    const end = s.t[n - 1], lo = s.t[minEst], hi = s.t[n - 3];
    const asked = state.orig ? Date.parse(state.orig + "T00:00:00Z") : end - 10 * 365.25 * DAY;
    const target = Math.min(Math.max(asked, lo), hi);
    let i0 = minEst; while (i0 < n - 3 && s.t[i0 + 1] <= target) i0++;
    $("orig").min = iso(lo); $("orig").max = iso(hi); $("orig").value = iso(s.t[i0]);
    const N = i0, mu = (lp[i0] - lp[0]) / N;
    let ss = 0; for (let t = 1; t <= i0; t++) ss += (lp[t] - lp[t - 1] - mu) ** 2;
    const sig = Math.sqrt(ss / (N - 1));
    // forecast variance at horizon h: shocks σ² h, plus the error on the estimated drift (σ²/N) h²
    const x = s.t.slice(i0), h = x.map((_, k) => k), centre = h.map((k) => lp[i0] + mu * k);
    const sd = h.map((k) => sig * Math.sqrt(k * (1 + k / N)));
    const outside = h.filter((k) => k > 0 && Math.abs(lp[i0 + k] - centre[k]) > 1.96 * sd[k]).length / (h.length - 1);
    const band = (z, fill, name) => [
      { x, y: centre.map((c, k) => c + z * sd[k]), mode: "lines", line: { width: 0 }, hoverinfo: "skip", showlegend: false },
      { x, y: centre.map((c, k) => c - z * sd[k]), mode: "lines", line: { width: 0 }, fill: "tonexty", fillcolor: fill, name, legendrank: z > 1.5 ? 4 : 3, hoverinfo: "skip" },
    ];
    plot("c-trend", [
      ...band(1.96, "rgba(200,48,47,0.08)", "95 % cone"), ...band(1, "rgba(200,48,47,0.16)", "68 % cone"),
      { x: s.t, y: Array.from(lp), mode: "lines", line: { color: BLUE, width: 1.3 }, name: "ln <i>P<sub>t</sub></i>", legendrank: 1, hovertemplate: "ln P %{y:.3f}<extra></extra>" },
      { x, y: centre, mode: "lines", line: { color: MODEL, width: 2, dash: "dash" }, name: "Expected path: ln <i>P</i><sub>0</sub> + drift × <i>h</i>", legendrank: 2, hovertemplate: "expected %{y:.3f}<extra></extra>" },
    ], layout(`Random walk with drift: forecast from ${fmtDate(x[0])}, estimated on the ${(N / ppy).toFixed(1)} years before (drift ${pct(mu * ppy, 1)} p.a., volatility ${pct(sig * Math.sqrt(ppy), 1)} p.a.). The observed path lies outside the 95 % cone on ${pct(outside, 0)} of the dates`, {
      yaxis: axis({ title: { text: M("\\ln P_t") } }), shapes: [vline(x[0], INK2, "dot")],
      legend: { ...layout("").legend, traceorder: "normal" },
    }));
    // variance ratio: annualised volatility of h-period changes, flat under a random walk
    const hmax = Math.max(2, Math.floor((n - 1) / 5)), hs = [];
    for (let v = 1; v <= hmax; v = Math.max(v + 1, Math.round(v * 1.25))) hs.push(v);
    if (hs[hs.length - 1] !== hmax) hs.push(hmax);
    const vr = S.varianceRatio(lp, hs);
    const d1 = new Float64Array(n - 1); for (let t = 1; t < n; t++) d1[t - 1] = lp[t] - lp[t - 1];
    const vol = S.std(d1) * Math.sqrt(ppy), yrs = vr.map((v) => v.h / ppy);
    const marks = [[1 / 252, "1 d"], [1 / 52, "1 w"], [1 / 12, "1 m"], [0.25, "3 m"], [1, "1 y"], [2, "2 y"], [5, "5 y"], [10, "10 y"], [20, "20 y"]]
      .filter(([v]) => v >= yrs[0] * 0.98 && v <= yrs[yrs.length - 1] * 1.02);
    const ticks = { tickvals: marks.map((m) => m[0]), ticktext: marks.map((m) => m[1]) };
    const bound = (z) => vr.map((v) => vol * Math.sqrt(Math.max(0, 1 + z * 1.96 * v.se)));
    plot("c-z", [
      { x: yrs, y: bound(1), mode: "lines", line: { width: 0 }, hoverinfo: "skip", showlegend: false },
      { x: yrs, y: bound(-1), mode: "lines", line: { width: 0 }, fill: "tonexty", fillcolor: "rgba(138,138,138,0.18)", name: "95 % band under a random walk (robust)", hoverinfo: "skip" },
      { x: [yrs[0], yrs[yrs.length - 1]], y: [vol, vol], mode: "lines", line: { color: MODEL, width: 2, dash: "dash" }, name: "Random walk: same volatility at every horizon", hoverinfo: "skip" },
      { x: yrs, y: vr.map((v) => vol * Math.sqrt(v.vr)), mode: "lines+markers", line: { color: BLUE, width: 1.5 }, marker: { size: 6, color: BLUE }, name: "Observed",
        customdata: vr.map((v) => [v.h, v.vr]), hovertemplate: "%{customdata[0]} periods: %{y:.1%} p.a. (VR %{customdata[1]:.2f})<extra></extra>" },
    ], layout(`Annualised volatility of ${H("h")}-period log changes, ${H("\\hat\\sigma\\sqrt{q\\,\\mathrm{VR}(h)}")} — below the line: mean reversion; above: momentum`, {
      hovermode: "closest", xaxis: axis({ type: "log", title: { text: M("\\text{Horizon } h") }, ...ticks }),
      yaxis: axis({ tickformat: ".0%", rangemode: "tozero", title: { text: "Annualised volatility" } }),
    }));
  },

  async returns(s) {
    const r = s.r, sd = S.std(r), unit = FREQ[state.freq];
    plot("c-ret", [{ x: s.rt, y: Array.from(r), mode: "lines", line: { color: BLUE, width: 1 }, name: "Return", hovertemplate: "%{y:.2%}<extra></extra>" }],
      layout(`${unit[0].toUpperCase() + unit.slice(1)} ${state.ret} returns — ${s.meta.name}`, {
        showlegend: false, yaxis: axis({ tickformat: ".1%" }),
        shapes: [hline(2 * sd, REF, "dash"), hline(-2 * sd, REF, "dash")],
        annotations: [{ xref: "paper", x: 1, y: 2 * sd, text: M("+2s"), showarrow: false, xanchor: "right", yanchor: "bottom", font: { color: INK2, size: 12 } },
          { xref: "paper", x: 1, y: -2 * sd, text: M("-2s"), showarrow: false, xanchor: "right", yanchor: "top", font: { color: INK2, size: 12 } }],
      }));
    const x = Float64Array.from(r, (v) => v * 100);
    const m = S.mean(x), sx = S.std(x), tf = S.studentFit(x), tx = S.studentFitFixed(x);
    const grid = S.linspace(S.min(x), S.max(x), 300);
    const nb = Math.max(20, Math.min(200, Math.ceil(2 * Math.sqrt(x.length))));
    const line = (y, name, color, dash) => ({ x: grid, y, mode: "lines", name, line: { color, width: 2, dash }, hovertemplate: "%{y:.4f}" });
    plot("c-hist", [
      { x: Array.from(x), type: "histogram", histnorm: "probability density", nbinsx: nb, marker: { color: "rgba(37,125,224,0.3)", line: { width: 0 } }, name: "Observed", hovertemplate: "%{y:.4f}" },
      line(S.kde(x, grid), "Kernel density", BLUE_DARK),
      line(grid.map((g) => S.normPdf(g, m, sx)), "Normal", MODEL),
      line(grid.map((g) => S.studentPdf(g, tf.df, tf.loc, tf.scale)), "Student-t (MLE)", MODEL2, "dash"),
      line(grid.map((g) => S.studentPdf(g, tx.df, tx.loc, tx.scale)), "Student-t (fixed mean and s.d.)", "#9a5b00", "dot"),
    ], layout("Distribution of returns (%)", { hovermode: "closest", bargap: 0.02, xaxis: axis({ title: { text: "Return (%)" } }), yaxis: axis({ title: { text: "Density" } }) }));
    setHTML("t-fit", table("Fitted distributions (returns in %)",
      ["Distribution", `Degrees of freedom ${H("\\nu")}`, `Location ${H("m")}`, `Scale ${H("c")}`, `Standard deviation ${H("s")}`, `Log-likelihood ${H("\\ell")}`], [
        ["Normal", H("\\infty"), num(m), num(sx), num(sx), num(S.normalLoglik(x, m, sx), 1)],
        ["Student-t (MLE)", num(tf.df, 3), num(tf.loc), num(tf.scale), tf.df > 2 ? num(tf.scale * Math.sqrt(tf.df / (tf.df - 2))) : H("\\infty\\ (\\nu \\le 2)"), num(tf.loglik, 1)],
        ["Student-t (fixed mean and s.d.)", num(tx.df, 3), num(tx.loc), num(tx.scale), num(tx.sd), num(tx.loglik, 1)],
      ]));
  },

  async stationarity(s) {
    const lp = Float64Array.from(s.v, Math.log), r = s.r;
    const word = s.meta.unit === "rate" ? "rate" : s.meta.unit === "index" ? "level" : "price";
    const DET = { c: "Constant", ct: "Constant and trend" };
    // conclusion in words: bold when the test rejects its null (strong evidence), plain when it does not (weak evidence)
    const adfWord = (rej) => (rej ? '<span class="reject">Stationary</span>' : "Non-stationary");
    const kpssWord = (rej) => (rej ? '<span class="reject">Non-stationary</span>' : "Stationary");
    const pADF = (t) => pval(t.p);
    const pKPSS = (t) => (t.bound === ">" ? "> 0.10" : t.bound === "<" ? "< 0.01" : t.p.toFixed(3));
    const tests = {
      lpC: S.adf(lp, "c"), lpCT: S.adf(lp, "ct"), lkC: S.kpss(lp, "c"), lkCT: S.kpss(lp, "ct"),
      rC: S.adf(r, "c"), rkC: S.kpss(r, "c"),
    };
    const adfRow = (series, t) => (t
      ? [series, `ADF — ${H("H_0")}: unit root`, DET[t.regression], String(t.lags), num(t.stat, 2), num(t.crit[5], 2), pADF(t), adfWord(t.stat < t.crit[5])]
      : [series, `ADF — ${H("H_0")}: unit root`, "—", "—", "—", "—", "—", "Too few observations"]);
    const kpssRow = (series, t) => (t
      ? [series, `KPSS — ${H("H_0")}: stationary`, DET[t.regression], String(t.lags), num(t.stat, 3), num(t.crit[5], 3), pKPSS(t), kpssWord(t.stat > t.crit[5])]
      : [series, `KPSS — ${H("H_0")}: stationary`, "—", "—", "—", "—", "—", "Too few observations"]);
    const LP = `Log&nbsp;${word}&nbsp;${H("\\ln P_t")}`, R = `Returns&nbsp;${H("r_t")}`;
    setHTML("t-st", table(`Unit-root and stationarity tests — ${s.meta.name}, ${FREQ[state.freq]} data, ${fmtDate(s.t[0])} to ${fmtDate(s.t[s.t.length - 1])}`,
      ["Series", "Test", "Deterministic terms", "Lags", "Statistic", "5 % critical value", "p-value", "Conclusion (5&nbsp;%)"], [
        adfRow(LP, tests.lpC), adfRow(LP, tests.lpCT), kpssRow(LP, tests.lkC), kpssRow(LP, tests.lkCT),
        adfRow(R, tests.rC), kpssRow(R, tests.rkC),
      ], "lllrrrrl"));
    // joint reading of ADF and KPSS: trend version for the log level, constant only for returns
    const read = (a, k) => {
      if (!a || !k) return "too few observations to conclude.";
      const ra = a.stat < a.crit[5], rk = k.stat > k.crit[5];
      const eq = (v) => (/^[<>]/.test(v) ? v : `= ${v}`);
      const ps = `(ADF <i>p</i> ${eq(pADF(a))}; KPSS <i>p</i> ${eq(pKPSS(k))})`;
      if (!ra && rk) return `ADF does not reject a unit root and KPSS rejects stationarity ${ps}: the series is integrated of order one, I(1).`;
      if (ra && !rk) return `ADF rejects a unit root and KPSS does not reject stationarity ${ps}: the series is stationary, I(0).`;
      if (ra && rk) return `both tests reject their null hypothesis ${ps}: the evidence conflicts, which often points to a break or to long memory.`;
      return `neither test rejects ${ps}: the sample does not tell a unit root from a persistent stationary series.`;
    };
    setHTML("st-read", `<b>Reading.</b> <i>Log ${word}</i> (with a trend): ${read(tests.lpCT, tests.lkCT)}
      <i>Returns</i> (constant only): ${read(tests.rC, tests.rkC)}
      In the table, <b>bold</b> marks a test that rejects its null hypothesis, which is strong evidence; plain type marks a
      null hypothesis that is not rejected, which is only weak evidence (absence of proof is not proof).`);
    // the classic picture: the ACF of a unit-root series decays very slowly, the ACF of returns is near zero
    const n = r.length, lags = Math.max(1, Math.min(40, Math.floor(n / 4))), ks = Array.from({ length: lags }, (_, i) => i + 1);
    const band = 1.96 / Math.sqrt(n), nw = narrow(), dtick = nw || lags > 20 ? 5 : 1, lagTitle = { text: M("\\text{Lag } k") };
    const bars = (vals, xa, ya) => ({ x: ks, y: Array.from(vals).slice(1), type: "bar", marker: { color: BLUE }, width: 0.5, xaxis: xa, yaxis: ya, showlegend: false, hovertemplate: "lag %{x}: %{y:.3f}<extra></extra>" });
    const bandShapes = (xa, ya) => [band, -band].map((b) => ({ type: "line", xref: `${xa} domain`, yref: ya, x0: 0, x1: 1, y0: b, y1: b, line: { color: REF, width: 1, dash: "dot" } }));
    const lay = layout(`Autocorrelation of the log ${word} and of the returns`, { showlegend: false, hovermode: "closest",
      xaxis: axis({ type: "linear", domain: nw ? [0, 1] : [0, 0.46], title: nw ? undefined : lagTitle, dtick, anchor: "y" }),
      xaxis2: axis({ type: "linear", domain: nw ? [0, 1] : [0.54, 1], title: lagTitle, dtick, anchor: "y2" }),
      yaxis: axis({ title: { text: M("\\text{ACF of } \\ln P_t") }, range: [-0.2, 1.05], zeroline: true, zerolinecolor: AXIS, domain: nw ? [0.56, 1] : [0, 1], anchor: "x" }),
      yaxis2: axis({ title: { text: M("\\text{ACF of } r_t") }, anchor: "x2", zeroline: true, zerolinecolor: AXIS, domain: nw ? [0, 0.44] : [0, 1] }),
      shapes: [...bandShapes("x", "y"), ...bandShapes("x2", "y2")] });
    if (nw) lay._height = 560;
    plot("c-st", [bars(S.acf(lp, lags), "x", "y"), bars(S.acf(r, lags), "x2", "y2")], lay);
  },

  async acf(s) {
    const r = s.r, n = r.length;
    const lags = Math.max(1, Math.min(state.nlags, Math.floor(n / 4)));
    const x = Array.from(r.subarray(0, n - 1)), y = Array.from(r.subarray(1));
    const { slope, intercept } = S.linreg(x, y);
    const xr = [S.min(x), S.max(x)];
    plot("c-scatter", [
      { x, y, mode: "markers", type: n > 4000 ? "scattergl" : "scatter", marker: { color: BLUE, size: 5, opacity: 0.35 }, name: "Returns", hovertemplate: "r<sub>t−1</sub> %{x:.2%}<br>r<sub>t</sub> %{y:.2%}<extra></extra>" },
      { x: xr, y: xr.map((v) => intercept + slope * v), mode: "lines", line: { color: MODEL, width: 2 }, hoverinfo: "skip",
        name: `OLS: <i>r<sub>t</sub></i> = ${htmlNum(intercept)} ${slope < 0 ? "−" : "+"} ${Math.abs(slope).toFixed(3)} <i>r<sub>t−1</sub></i>` },
    ], layout("Return against the previous return", { hovermode: "closest", xaxis: axis({ tickformat: ".1%", title: { text: M("r_{t-1}") } }), yaxis: axis({ tickformat: ".1%", title: { text: M("r_t") } }) }));
    const band = 1.96 / Math.sqrt(n), ks = Array.from({ length: lags }, (_, i) => i + 1);
    const bars = (vals, xa, ya, name) => ({ x: ks, y: vals.slice(1), type: "bar", marker: { color: BLUE }, width: 0.5, xaxis: xa, yaxis: ya, name, hovertemplate: "lag %{x}: %{y:.3f}<extra></extra>" });
    const bandShapes = (xa, ya) => [band, -band].map((b) => ({ type: "line", xref: `${xa} domain`, yref: ya, x0: 0, x1: 1, y0: b, y1: b, line: { color: REF, width: 1, dash: "dot" } }));
    // ACF of returns: bands robust to heteroskedasticity (the iid bands are too narrow when volatility clusters)
    const robust = S.acfRobust(r, lags);
    const robustTraces = [1, -1].map((sg, i) => ({
      x: ks, y: ks.map((k) => sg * 1.96 * robust.se[k]), mode: "lines", line: { color: INK2, width: 1.2, dash: "dash", shape: "hvh" },
      xaxis: "x", yaxis: "y", hoverinfo: "skip", legendgroup: "rob", showlegend: i === 0,
      name: "±1.96 se<sub><i>k</i></sub> (robust to heteroskedasticity)",
    }));
    const iidKey = { x: [null], y: [null], mode: "lines", line: { color: REF, width: 1, dash: "dot" }, name: "±1.96/√<i>n</i> (iid)", hoverinfo: "skip" };
    // two panels side by side on a screen, one above the other on a phone
    const twin = (title, a, b, la, lb, extra = []) => {
      const nw = narrow(), dtick = nw || lags > 20 ? 5 : 1, lagTitle = { text: M("\\text{Lag } k") };
      const lay = layout(title, { showlegend: extra.length > 0, hovermode: "closest",
        xaxis: axis({ type: "linear", domain: nw ? [0, 1] : [0, 0.46], title: nw ? undefined : lagTitle, dtick, anchor: "y" }),
        xaxis2: axis({ type: "linear", domain: nw ? [0, 1] : [0.54, 1], title: lagTitle, dtick, anchor: "y2" }),
        yaxis: axis({ title: { text: la }, zeroline: true, zerolinecolor: AXIS, domain: nw ? [0.56, 1] : [0, 1], anchor: "x" }),
        yaxis2: axis({ title: { text: lb }, anchor: "x2", zeroline: true, zerolinecolor: AXIS, domain: nw ? [0, 0.44] : [0, 1] }),
        shapes: [...bandShapes("x", "y"), ...bandShapes("x2", "y2")] });
      if (nw) lay._height = 560;
      const tr = [{ ...bars(a, "x", "y", la), showlegend: false }, { ...bars(b, "x2", "y2", lb), showlegend: false }, ...extra];
      return [tr, lay];
    };
    plot("c-acf", ...twin("Autocorrelation of returns", S.acf(r, lags), S.pacf(r, lags), M("\\hat\\rho_k\\ \\text{(ACF)}"), M("\\hat\\phi_{kk}\\ \\text{(PACF)}"), [...robustTraces, iidKey]));
    const r2 = r.map((v) => v * v), ar = r.map((v) => Math.abs(v));
    plot("c-acf2", ...twin("Autocorrelation of squared and absolute returns (volatility clustering)", S.acf(r2, lags), S.acf(ar, lags), M("\\text{ACF of } r_t^2"), M("\\text{ACF of } |r_t|")));
    const h1 = Math.min(10, lags), h2 = lags;
    const lbRow = (label, test, x, h) => {
      const t = test === "robust" ? S.ljungBoxRobust(x, h) : S.ljungBox(x, h);
      return [label, test === "robust" ? `Robust ${H("Q^*")}` : `Ljung-Box ${H("Q")}`, String(h), num(t.stat, 2), pval(t.p), t.p < 0.05 ? '<span class="reject">Reject</span>' : "Do not reject"];
    };
    const rows = [];
    for (const h of h2 !== h1 ? [h1, h2] : [h1]) {
      rows.push(lbRow(`Returns ${H("r_t")}`, "lb", r, h), lbRow(`Returns ${H("r_t")}`, "robust", r, h), lbRow(`Squared returns ${H("r_t^2")}`, "lb", r2, h));
    }
    setHTML("t-lb", table(`Tests of no autocorrelation — ${H("H_0: \\rho_1 = \\dots = \\rho_h = 0")}`, ["Series", "Test", H("h"), "Statistic", "p-value", "At 5 %"], rows));
  },

  async moments(s) {
    const w = state.mwin || WIN_DEFAULT[state.freq];
    $("mwin").value = w;
    $("mwin-unit").textContent = `${UNIT[state.freq]}${state.freq === "D" ? " (trading days)" : ""}`;
    if (s.r.length <= w) return clear("c-mom", `Not enough observations for a window of ${w} ${UNIT[state.freq]}: choose a shorter window or a longer period.`);
    const m = S.rollingMoments(s.r, w), ppy = ppyOf(s), x = s.rt.slice(w - 1);
    const tail = (a, f = (v) => v) => Array.from(a.subarray(w - 1), f);
    const tr = (y, xa, ya, fmt) => ({ x, y, xaxis: xa, yaxis: ya, mode: "lines", line: { color: BLUE, width: 1.3 }, hovertemplate: `%{y:${fmt}}<extra></extra>` });
    const titles = ["Mean (annualised) ± 1.96 standard errors", "Volatility (annualised)", "Skewness", "Excess kurtosis"];
    // the mean is estimated with a large error: s.e. of the annualised mean = q·s/√w
    const se = tail(m.sd, (v) => 1.96 * ppy * v / Math.sqrt(w)), mu = tail(m.mean, (v) => v * ppy);
    const seBand = [
      { x, y: mu.map((v, i) => v + se[i]), xaxis: "x", yaxis: "y", mode: "lines", line: { width: 0 }, hoverinfo: "skip" },
      { x, y: mu.map((v, i) => v - se[i]), xaxis: "x", yaxis: "y", mode: "lines", line: { width: 0 }, fill: "tonexty", fillcolor: "rgba(138,138,138,0.22)", hoverinfo: "skip" },
    ];
    // under normality, the sampling error of skewness ≈ √(6/w) and of excess kurtosis ≈ √(24/w)
    const refLine = (y, xa, ya) => ({ type: "line", xref: `${xa} domain`, yref: ya, x0: 0, x1: 1, y0: y, y1: y, line: { color: REF, width: 1, dash: "dot" } });
    const sk = 1.96 * Math.sqrt(6 / w), ku = 1.96 * Math.sqrt(24 / w);
    const ann = titles.map((text, i) => ({ text: `<b>${text}</b>`, showarrow: false, xref: `x${i ? i + 1 : ""} domain`, yref: `y${i ? i + 1 : ""} domain`, x: 0, y: 1.03, yanchor: "bottom", xanchor: "left", font: { family: SERIF, size: narrow() ? 13 : 14 } }));
    const nw = narrow();
    const lay = layout(`Rolling moments over ${w} ${UNIT[state.freq]} — ${s.meta.name}`, {
      showlegend: false, annotations: ann,
      grid: nw ? { rows: 4, columns: 1, pattern: "independent", ygap: 0.2 } : { rows: 2, columns: 2, pattern: "independent", ygap: 0.28, xgap: 0.12 },
      shapes: [refLine(sk, "x3", "y3"), refLine(-sk, "x3", "y3"), refLine(ku, "x4", "y4"), refLine(-ku, "x4", "y4")],
      margin: nw ? { l: 50, r: 8, t: 40, b: 36 } : { l: 64, r: 20, t: 70, b: 48 },
    });
    if (nw) lay._height = 1040;
    ["", "2", "3", "4"].forEach((k, i) => {
      lay[`xaxis${k}`] = axis({ type: "date" });
      lay[`yaxis${k}`] = axis({ tickformat: i < 2 ? ".0%" : ".1f", zeroline: i !== 1, zerolinecolor: AXIS });
    });
    plot("c-mom", [
      ...seBand, tr(mu, "x", "y", ".2%"), tr(tail(m.sd, (v) => v * Math.sqrt(ppy)), "x2", "y2", ".2%"),
      tr(tail(m.skew), "x3", "y3", ".2f"), tr(tail(m.kurt), "x4", "y4", ".2f"),
    ], lay);
  },

  async normality(s) {
    // optionally divide each return by its EWMA volatility forecast (RiskMetrics): this removes
    // most of the volatility clustering, which is a large part of the fat tails of raw returns
    let r = s.r, fmt = ".1%", hfmt = ".2%", unit = "Return", what = "returns";
    if (state.ewma && s.r.length > 60) {
      const lambda = state.freq === "D" ? 0.94 : 0.97, sig = S.ewmaVol(s.r, lambda, 30);
      r = Float64Array.from(s.r.subarray(30), (v, i) => v / sig[i + 30]);
      fmt = ".1f"; hfmt = ".2f"; unit = "Standardised return"; what = `returns divided by their EWMA volatility (λ = ${lambda})`;
    }
    const q = S.qq(r), m = S.mean(r), sd = S.std(r), n = r.length;
    const step = Math.max(1, Math.floor(n / 4000)), idx = [];
    for (let i = 0; i < n; i += step) idx.push(i);
    if (idx[idx.length - 1] !== n - 1) idx.push(n - 1);
    const ends = [q.theoretical[0], q.theoretical[n - 1]];
    plot("c-qq", [
      { x: idx.map((i) => q.theoretical[i]), y: idx.map((i) => q.sample[i]), mode: "markers", marker: { color: BLUE, size: 5, opacity: 0.6 }, name: "Sample quantiles", hovertemplate: `z %{x:.2f}<br>r %{y:${hfmt}}<extra></extra>` },
      { x: ends, y: ends.map((z) => m + sd * z), mode: "lines", line: { color: MODEL, width: 2 }, name: "Normal with the sample mean and s.d.", hoverinfo: "skip" },
    ], layout(`Normal QQ plot of ${what}`, { hovermode: "closest", xaxis: axis({ title: { text: "Normal quantile" } }), yaxis: axis({ title: { text: unit }, tickformat: fmt }) }));
    const lf = S.lilliefors(r), jb = S.jarqueBera(r), ad = S.andersonDarling(r);
    const z = q.sample, grid = S.linspace(z[0], z[n - 1], 600);
    const fAt = S.normCdf(lf.at, m, sd);
    let iAt = 0; while (iAt + 1 < n && z[iAt + 1] <= lf.at) iAt++;
    const e1 = (iAt + 1) / n, e0 = iAt / n, eAt = Math.abs(e1 - fAt) > Math.abs(e0 - fAt) ? e1 : e0;
    plot("c-ks", [
      { x: idx.map((i) => z[i]), y: idx.map((i) => (i + 1) / n), mode: "lines", line: { color: BLUE, width: 2, shape: "hv" }, name: "Empirical distribution function" },
      { x: grid, y: grid.map((g) => S.normCdf(g, m, sd)), mode: "lines", line: { color: MODEL, width: 2, dash: "dash" }, name: "Normal distribution function" },
      { x: [lf.at, lf.at], y: [eAt, fAt], mode: "lines", line: { color: INK, width: 3 }, name: `Largest gap <i>D</i> = ${lf.stat.toFixed(4)}`, hoverinfo: "skip" },
    ], layout(`Empirical and normal distribution functions (Lilliefors) of ${what}`, { hovermode: "closest", xaxis: axis({ tickformat: fmt, title: { text: unit } }), yaxis: axis({ title: { text: "Cumulative probability" } }) }));
    const row = (name, t) => [name, num(t.stat, 4), pval(t.p), t.p < 0.05 ? '<span class="reject">Reject normality</span>' : "Do not reject"];
    setHTML("t-norm", table(`Normality tests of ${what} — ${int(n)} observations`, ["Test", "Statistic", "p-value", "At 5 %"], [
      row("Jarque-Bera", jb), row("Lilliefors (Kolmogorov-Smirnov, estimated parameters)", lf), row(`Anderson-Darling ${H("A^2")}`, ad),
    ]));
  },

  async stats(s) {
    const r = s.r, ppy = ppyOf(s), n = r.length;
    let iMin = 0, iMax = 0;
    for (let i = 1; i < n; i++) { if (r[i] < r[iMin]) iMin = i; if (r[i] > r[iMax]) iMax = i; }
    const dd = S.drawdown(s.v); let iDD = 0; for (let i = 1; i < dd.length; i++) if (dd[i] < dd[iDD]) iDD = i;
    const vc = S.varCvar(r, 0.05), m = S.mean(r), sd = S.std(r);
    const years = (s.t[s.t.length - 1] - s.t[0]) / (365.25 * DAY);
    const cagr = (s.v[s.v.length - 1] / s.v[0]) ** (1 / years) - 1;
    const u = FREQ[state.freq];
    $("ppy-note").textContent = state.freq === "D" ? `${ppy.toFixed(1)} (observed: returns per year of the period)` : String(ppy);
    setHTML("t-stats", table(`${s.meta.name} — ${seriesLabel(s)}, ${ccyText(s)}, ${u} ${state.ret} returns`, ["Statistic", "Value"], [
      ["Observations (returns)", int(n)],
      ["Period", `${fmtDate(s.t[0])} – ${fmtDate(s.t[s.t.length - 1])} (${years.toFixed(1)} years)`],
      [`Mean ${H("\\bar r")} (${u})`, pct(m, 4)], [`Median (${u})`, pct(S.median(r), 4)],
      ["Minimum", `${pct(r[iMin], 2)} (${fmtDate(s.rt[iMin])})`], ["Maximum", `${pct(r[iMax], 2)} (${fmtDate(s.rt[iMax])})`],
      [`Standard deviation ${H("s")} (${u})`, pct(sd, 4)],
      [`Skewness ${H("m_3/m_2^{3/2}")}`, num(S.skewness(r), 4)], [`Excess kurtosis ${H("m_4/m_2^2 - 3")}`, num(S.kurtosis(r), 4)],
      [`VaR 5 % (loss, per ${UNIT[state.freq].slice(0, -1)})`, pct(-vc.var, 4)], [`CVaR 5 % (expected shortfall, loss)`, pct(-vc.cvar, 4)],
      ["Maximum drawdown", `${pct(dd[iDD], 2)} (trough ${fmtDate(s.t[iDD])})`],
      [`Periods per year ${H("q")}`, state.freq === "D" ? ppy.toFixed(1) : String(ppy)],
      [`Annualised mean ${H("q\\,\\bar r")}`, pct(m * ppy, 2)], [`Annualised volatility ${H("\\sqrt{q}\\,s")}`, pct(sd * Math.sqrt(ppy), 2)],
      [`Annualised geometric return ${H("(P_T/P_0)^{1/T} - 1")}`, pct(cagr, 2)],
    ]));
  },

  async compare() {
    const ids = state.cmp.length ? state.cmp : [state.asset];
    picker("pick-compare", ids, (next) => set({ cmp: next }));
    const list = await Promise.all(ids.map(seriesFor));
    const start = Math.max(...list.map((s) => s.t[0] ?? Infinity));
    const traces = [];
    for (const s of list) {
      let i0 = 0; while (i0 < s.t.length && s.t[i0] < start) i0++;
      if (i0 >= s.t.length) continue;
      const base = s.v[i0], x = s.t.slice(i0), y = Array.from(s.v.subarray(i0), (v) => v / base);
      const yrs = (x[x.length - 1] - x[0]) / (365.25 * DAY);
      const g = yrs > 0 ? (y[y.length - 1]) ** (1 / yrs) - 1 : NaN;
      traces.push({ x, y, mode: "lines", line: { color: colour(s.id), width: 2 }, name: `${shortName(s.meta)} · ${s.meta.kind} · ${s.ccy} · ${pct(g, 1)} p.a.`, hovertemplate: `${shortName(s.meta)} %{y:.3f}<extra></extra>` });
    }
    // cumulative returns in different currencies are not the experience of any single investor
    const ccys = [...new Set(list.filter((s) => s.t.length).map((s) => s.ccy))], warn = $("cmp-warn");
    warn.hidden = ccys.length < 2;
    if (ccys.length > 1) {
      warn.innerHTML = `<b>Different currencies.</b> These series are in ${ccys.join(", ")}: each curve is the return of an investor
        in that currency, so the gaps between them mix the markets and the exchange rates.` +
        (state.ccy !== "CHF" ? ` <button type="button" data-ccy="CHF">Convert all to CHF</button>` : "");
    }
    if (!traces.length) return clear("c-cmp", "The selected assets have no period in common.");
    plot("c-cmp", traces, layout(`Growth of 1 from ${fmtDate(start)}`, { yaxis: axis({ type: state.log ? "log" : "linear", title: { text: "Value of 1 invested" } }) }));
  },

  async rolling(s) {
    const h = state.horizon, w = Math.round(h * ppyOf(s));
    if (s.v.length <= w) {
      clear("c-roll", `Not enough data for a ${h}-year horizon: choose a longer period or a shorter horizon.`);
      return clear("c-rollhist");
    }
    const x = s.t.slice(w), rr = Float64Array.from(x, (_, i) => s.v[i + w] / s.v[i] - 1);
    const an = Float64Array.from(rr, (v) => (1 + v) ** (1 / h) - 1);
    const mean = S.mean(rr), med = S.median(rr), pneg = an.filter((v) => v < 0).length / an.length;
    // overlapping windows share most of their data: count the non-overlapping ones,
    // going back from the last date, to show how little independent evidence there is
    const indep = [];
    for (let i = rr.length - 1; i >= 0; i -= w) indep.push(rr[i]);
    const nNeg = indep.filter((v) => v < 0).length;
    plot("c-roll", [{ x, y: Array.from(rr), mode: "lines", line: { color: BLUE, width: 1.5 }, name: `${h}-year return`, hovertemplate: "%{y:.1%}<extra></extra>" }],
      layout(`${h}-year return ending at each date — ${s.meta.name}`, {
        showlegend: false, yaxis: axis({ tickformat: ".0%", zeroline: true, zerolinecolor: AXIS }),
        shapes: [hline(mean, INK2, "solid"), hline(med, REF, "dash")],
        annotations: [{ xref: "paper", x: 1, y: mean, text: `Mean ${pct(mean, 1)}`, showarrow: false, bgcolor: "rgba(255,255,255,0.85)", xanchor: "right", yanchor: mean >= med ? "bottom" : "top", font: { color: INK, size: 12 } },
          { xref: "paper", x: 0, y: med, text: `Median ${pct(med, 1)}`, showarrow: false, bgcolor: "rgba(255,255,255,0.85)", xanchor: "left", yanchor: mean >= med ? "top" : "bottom", font: { color: INK2, size: 12 } }],
      }));
    plot("c-rollhist", [{ x: Array.from(an, (v) => v * 100), type: "histogram", histnorm: "probability density", xbins: { size: h === 1 ? 2 : 1 }, marker: { color: "rgba(37,125,224,0.7)", line: { width: 0 } }, name: "Distribution", hovertemplate: "%{x}: %{y:.4f}<extra></extra>" }],
      layout(`Distribution of annualised ${h}-year returns`, {
        annotations: [{ x: 0, xref: "x", y: 1, yref: "paper", text: M(`\\text{Share of windows with } R < 0: ${texPct(pneg, 0)}`), showarrow: false, xanchor: "right", yanchor: "top", xshift: -6, bgcolor: "rgba(255,255,255,0.9)" },
          { x: 0, xref: "x", y: 0.9, yref: "paper", text: `only ${indep.length} non-overlapping ${h}-year periods, ${nNeg} negative`, showarrow: false, xanchor: "right", yanchor: "top", xshift: -6, bgcolor: "rgba(255,255,255,0.9)", font: { color: INK2, size: 12 } }],
        showlegend: false, hovermode: "closest", bargap: 0.04, xaxis: axis({ title: { text: "Annualised return (%)" } }), yaxis: axis({ title: { text: "Density" } }),
        shapes: [vline(0, REF)],
      }));
  },

  async corr(s) {
    const ids = state.cor.length ? state.cor : [state.asset];
    picker("pick-corr", ids, (next) => set({ cor: next }));
    if (ids.length < 2) clear("c-heat", "Select at least two assets to see the correlation matrix.");
    else {
      const list = (await Promise.all(ids.map(seriesFor))).map(withReturns);
      const a = align(list);
      if (a.keys.length < 3) clear("c-heat", "The selected assets have too few dates in common.");
      else {
        const k = list.length, z = [];
        for (let i = 0; i < k; i++) { z.push([]); for (let j = 0; j < k; j++) z[i].push(i === j ? 1 : S.corr(a.r[i], a.r[j])); }
        const names = list.map((x) => shortName(x.meta));
        plot("c-heat", [{ z, x: names, y: names, type: "heatmap", zmin: -1, zmax: 1,
          colorscale: [[0, "#1757ac"], [0.25, "#84b9f3"], [0.5, "#efefef"], [0.75, "#f4a3a3"], [1, "#c8302f"]],
          text: z.map((row) => row.map((v) => v.toFixed(2))), texttemplate: "%{text}", hovertemplate: "%{y} / %{x}: %{z:.3f}<extra></extra>",
          xgap: 2, ygap: 2, colorbar: { thickness: 12, outlinewidth: 0 } }],
          layout(`Correlation of ${FREQ[state.freq]} returns — ${fmtDate(a.t[0])} to ${fmtDate(a.t[a.t.length - 1])}, ${int(a.keys.length)} observations`, {
            hovermode: "closest", xaxis: axis({ type: "category", ticks: "" }), yaxis: axis({ type: "category", autorange: "reversed", ticks: "" }),
          }));
      }
    }
    // rolling correlation of a pair
    const all = cat.assets;
    for (const id of ["ca", "cb"]) {
      const sel = $(id);
      if (!sel.options.length) sel.innerHTML = optionsHTML(all);
    }
    const ca = state.ca || ids[0] || state.asset, cb = state.cb || ids.find((x) => x !== ca) || (ca === "sp500-tr" ? "spi" : "sp500-tr");
    $("ca").value = ca; $("cb").value = cb;
    const w = state.cw || CORR_WIN_DEFAULT[state.freq];
    $("cw").value = w; $("cw-unit").textContent = UNIT[state.freq];
    if (ca === cb) return clear("c-rc", "Choose two different assets.");
    const pair = (await Promise.all([ca, cb].map(seriesFor))).map(withReturns);
    const a = align(pair);
    if (a.keys.length <= w) return clear("c-rc", `Not enough common observations for a window of ${w} ${UNIT[state.freq]}.`);
    const rc = S.rollingCorr(a.r[0], a.r[1], w), x = a.t.slice(w - 1), y = Array.from(rc.subarray(w - 1));
    const mc = S.mean(y), full = S.corr(a.r[0], a.r[1]);
    plot("c-rc", [{ x, y, mode: "lines", line: { color: BLUE, width: 1.5 }, name: "Rolling correlation", hovertemplate: "%{y:.2f}<extra></extra>" }],
      layout(`${shortName(pair[0].meta)} and ${shortName(pair[1].meta)} — correlation over ${w} ${UNIT[state.freq]} (whole period ${full.toFixed(2)})`, {
        showlegend: false, yaxis: axis({ range: [-1, 1], zeroline: true, zerolinecolor: AXIS }),
        shapes: [hline(mc, REF, "dot")],
        annotations: [{ xref: "paper", x: 1, y: mc, text: `Mean ${mc.toFixed(2)}`, showarrow: false, xanchor: "right", yanchor: "bottom", font: { color: INK2, size: 12 } }],
      }));
  },
};

// stable colour per asset in the multi-asset charts (colour follows the asset, not its rank)
function colour(id) {
  if (!slots.has(id)) {
    const used = new Set(slots.values());
    slots.set(id, SERIES.findIndex((_, i) => !used.has(i)));
  }
  return SERIES[slots.get(id)] ?? GREY;
}

function picker(boxId, chosen, onChange) {
  const box = $(boxId), groups = {};
  for (const a of cat.assets) (groups[a.group] ??= []).push(a);
  for (const id of [...slots.keys()]) if (!chosen.includes(id)) slots.delete(id);
  chosen.forEach(colour);
  box.innerHTML = Object.entries(groups).map(([g, list]) => `<fieldset><legend>${esc(g)}</legend>${list.map((a) => {
    const on = chosen.includes(a.id), full = !on && chosen.length >= MAX_PICK;
    return `<label title="${esc(a.name)}"><input type="checkbox" value="${a.id}" ${on ? "checked" : ""} ${full ? "disabled" : ""}> ${esc(shortName(a))} <span class="asset-note">${esc(a.name)}</span>${boxId === "pick-compare" && on ? `<span class="swatch" style="background:${colour(a.id)}"></span>` : ""}</label>`;
  }).join("")}</fieldset>`).join("");
  box.onchange = (e) => {
    const id = e.target.value;
    onChange(e.target.checked ? [...chosen, id] : chosen.filter((x) => x !== id));
  };
}

// ===================================================================== controls

function optionsHTML(list) {
  const groups = {};
  for (const a of list) (groups[a.group] ??= []).push(a);
  return Object.entries(groups).map(([g, l]) => `<optgroup label="${esc(g)}">${l.map((a) => `<option value="${a.id}">${esc(a.name)}</option>`).join("")}</optgroup>`).join("");
}

function fillAssets(filter = "") {
  const f = filter.trim().toLowerCase();
  const list = cat.assets.filter((a) => !f || `${a.name} ${a.id} ${a.group}`.toLowerCase().includes(f) || a.id === state.asset);
  $("asset").innerHTML = optionsHTML(list);
  $("asset").value = state.asset;
}

function syncControls() {
  const meta = cat.byId[state.asset];
  $("asset").value = state.asset;
  $("asset-meta").innerHTML = `${meta.kind} · ${meta.currency} · ${fmtMonth(Date.parse(meta.start))} – ${fmtMonth(Date.parse(meta.end))}` +
    (meta.note ? `<div class="asset-note">${esc(meta.note)}</div>` : "");
  for (const el of document.querySelectorAll('input[name="series"]')) {
    const ok = meta.series.includes(el.value);
    el.disabled = !ok; el.parentElement.classList.toggle("disabled", !ok);
    el.checked = el.value === pickKey(meta);
  }
  // an asset quoted in CHF has nothing to convert: one option only
  const inChf = meta.currency === "CHF";
  $("ccy-local").textContent = meta.currency;
  for (const el of document.querySelectorAll('input[name="ccy"]')) {
    el.checked = inChf ? el.value === "local" : el.value === state.ccy;
    if (el.value === "CHF") el.parentElement.hidden = inChf;
  }
  $("from").value = state.from; $("to").value = state.to;
  $("from").min = $("to").min = meta.start; $("from").max = $("to").max = meta.end;
  $("freq").value = state.freq; $("ret").value = state.ret;
  $("logscale").checked = $("cmp-log").checked = state.log;
  $("nlags").value = state.nlags; $("horizon").value = String(state.horizon);
  $("ewma").checked = state.ewma;
  for (const p of document.querySelectorAll(".panel")) p.classList.toggle("active", p.dataset.panel === state.tab);
  syncNav();
}

// sections, sub-tabs, period presets and previous / next links
function syncNav() {
  const cur = TAB[state.tab], sec = cur ? cur.sec : -1;
  $("summary").hidden = !cur;
  $("sections").innerHTML = SECTIONS.map((x, i) =>
    `<button type="button" data-sec="${i}" aria-current="${i === sec}"><span class="num">${i + 1}.</span>${x.name}</button>`).join("");
  $("subtabs").hidden = !cur;
  $("subtabs").innerHTML = cur ? ORDER.filter((t) => t.sec === sec).map((t) =>
    `<button type="button" data-tab="${t.id}" aria-current="${t.id === state.tab}">${t.num} ${t.label}</button>`).join("") : "";
  const end = cat.byId[state.asset].end;
  $("presets").innerHTML = PRESETS.map(([label, f], i) => {
    const [a, b] = f(end);
    return `<button type="button" data-preset="${i}" aria-pressed="${a === state.from && b === state.to}">${label}</button>`;
  }).join("");
  const i = ORDER.findIndex((t) => t.id === state.tab), prev = ORDER[i - 1], next = ORDER[i + 1];
  const link = (t, dir) => (t ? `<button type="button" data-tab="${t.id}">${dir < 0 ? "← " : ""}${t.num} ${t.label}${dir > 0 ? " →" : ""}</button>` : "<span></span>");
  $("pager").innerHTML = i < 0 ? link(ORDER[ORDER.length - 1], -1) : link(prev, -1) + link(next, 1);
}

// numbers of figures and tables, section by section, in the order of the page
function numberFigures() {
  SECTIONS.forEach((sec, i) => {
    let f = 0, t = 0;
    for (const [id] of sec.tabs) {
      const panel = document.querySelector(`.panel[data-panel="${id}"]`);
      for (const c of panel.querySelectorAll(".chart")) FIG_NUM[c.id] = `${i + 1}.${++f}`;
      for (const w of panel.querySelectorAll(".table-wrap")) TAB_NUM[w.id] = `${i + 1}.${++t}`;
    }
  });
}

function bind() {
  $("asset-search").addEventListener("input", (e) => fillAssets(e.target.value));
  $("asset").addEventListener("change", (e) => set({ asset: e.target.value }));
  for (const el of document.querySelectorAll('input[name="series"]')) el.addEventListener("change", () => set({ series: el.value }));
  for (const el of document.querySelectorAll('input[name="ccy"]')) el.addEventListener("change", () => set({ ccy: el.value }));
  $("from").addEventListener("change", (e) => set({ from: e.target.value }));
  $("to").addEventListener("change", (e) => set({ to: e.target.value }));
  $("presets").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-preset]");
    if (!b) return;
    const [from, to] = PRESETS[Number(b.dataset.preset)][1](cat.byId[state.asset].end);
    set({ from, to });
  });
  $("sections").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-sec]");
    if (b) set({ tab: SECTIONS[Number(b.dataset.sec)].tabs[0][0] });
  });
  for (const nav of ["subtabs", "pager"]) {
    $(nav).addEventListener("click", (e) => {
      const b = e.target.closest("button[data-tab]");
      if (b) { set({ tab: b.dataset.tab }); if (nav === "pager") window.scrollTo({ top: 0 }); }
    });
  }
  $("about-link").addEventListener("click", () => set({ tab: "about" }));
  $("print-link").addEventListener("click", () => window.print());
  NARROW.addEventListener?.("change", () => render());
  // charts take the width of a printed A4 / Letter page, then return to the screen size
  const sizeCharts = (printing) => {
    for (const el of document.querySelectorAll(".panel.active .chart")) {
      if (el.querySelector(".main-svg")) Plotly.relayout(el, printing ? { width: 680 } : { width: null, autosize: true });
    }
  };
  window.addEventListener("beforeprint", () => sizeCharts(true));
  window.addEventListener("afterprint", () => sizeCharts(false));
  $("freq").addEventListener("change", (e) => set({ freq: e.target.value, mwin: 0, cw: 0 }));
  $("ret").addEventListener("change", (e) => set({ ret: e.target.value }));
  $("logscale").addEventListener("change", (e) => set({ log: e.target.checked }));
  $("orig").addEventListener("change", (e) => set({ orig: e.target.value }));
  $("ewma").addEventListener("change", (e) => set({ ewma: e.target.checked }));
  $("cmp-log").addEventListener("change", (e) => set({ log: e.target.checked }));
  $("cmp-warn").addEventListener("click", (e) => { if (e.target.closest("button[data-ccy]")) set({ ccy: "CHF" }); });
  $("nlags").addEventListener("change", (e) => set({ nlags: Math.max(5, Math.min(60, Number(e.target.value) || 20)) }));
  $("mwin").addEventListener("change", (e) => set({ mwin: Math.max(5, Number(e.target.value) || 0) }));
  $("horizon").addEventListener("change", (e) => set({ horizon: Number(e.target.value) }));
  $("ca").addEventListener("change", (e) => set({ ca: e.target.value }));
  $("cb").addEventListener("change", (e) => set({ cb: e.target.value }));
  $("cw").addEventListener("change", (e) => set({ cw: Math.max(5, Number(e.target.value) || 0) }));
  $("copy-link").addEventListener("click", async () => {
    try { await navigator.clipboard.writeText(location.href); $("copy-link").textContent = "Link copied"; }
    catch { $("copy-link").textContent = location.href; }
    setTimeout(() => ($("copy-link").textContent = "Copy a link to this view"), 2500);
  });
}

// ===================================================================== render

// Header of the main column: the series shown and four key figures, as an article's abstract.
function summary(s) {
  const n = s.r.length;
  const line = `<p class="line"><b>${esc(s.meta.name)}</b> · ${seriesLabel(s)} · ${ccyText(s)} · ${FREQ[state.freq]} ${state.ret} returns` +
    (s.t.length ? ` · ${fmtDate(s.t[0])} – ${fmtDate(s.t[s.t.length - 1])} · ${int(n)} returns` : "") +
    (s.warn ? ` <span class="asset-note">${esc(s.warn)}</span>` : "") +
    (n >= 10 && n < 60 ? ` <span class="asset-note">Only ${n} returns: tests, fitted laws and autocorrelations have little power; prefer a higher frequency or a longer period.</span>` : "") + "</p>";
  if (n < 10) { $("summary").innerHTML = line; return; }
  const years = (s.t[s.t.length - 1] - s.t[0]) / (365.25 * DAY);
  const dd = S.drawdown(s.v); let iDD = 0; for (let i = 1; i < dd.length; i++) if (dd[i] < dd[iDD]) iDD = i;
  const kpi = (k, v, u = "") => `<div class="kpi"><div class="k">${k}</div><div class="v">${v}${u ? ` <span class="u">${u}</span>` : ""}</div></div>`;
  $("summary").innerHTML = line + `<div class="kpis">${[
    kpi("Geometric return", pct((s.v[s.v.length - 1] / s.v[0]) ** (1 / years) - 1, 2), "p.a."),
    kpi("Volatility", pct(S.std(s.r) * Math.sqrt(ppyOf(s)), 2), "p.a."),
    kpi("Maximum drawdown", pct(dd[iDD], 1), fmtMonth(s.t[iDD])),
    kpi(`Excess kurtosis`, num(S.kurtosis(s.r), 2), FREQ[state.freq]),
  ].join("")}</div>`;
}

// "About the data": the catalogue of assets
function about() {
  const src = (a) => (a.id === "usdchf" || a.id === "eurchf" ? "EODHD (FX)" : "EODHD");
  setHTML("t-about", table("Assets available on this page",
    ["Asset", "Group", "Type", "Currency", "First date", "Last date", "Source"],
    cat.assets.map((a) => [`${esc(a.name)}${a.note ? `<br><span class="asset-note">${esc(a.note)}</span>` : ""}`, esc(a.group), a.kind, a.currency,
      fmtDate(Date.parse(a.start)), fmtDate(Date.parse(a.end)), src(a)])));
}

let ticket = 0;
async function render() {
  const mine = ++ticket;
  try {
    const s = withReturns(await seriesFor(state.asset));
    if (mine !== ticket) return;
    const n = s.r.length;
    summary(s);
    if (state.tab === "about") return about();
    if (n < 10 && !["compare", "corr"].includes(state.tab)) {
      for (const el of document.querySelectorAll(`.panel.active .chart`)) clear(el.id, "Too few observations for this period and frequency.");
      for (const el of document.querySelectorAll(`.panel.active .table-wrap, .panel.active .prose[id]`)) el.innerHTML = "";
      return;
    }
    await TABS[state.tab](s);
  } catch (e) {
    console.error(e);
    $("summary").innerHTML = `<p class="line reject">Could not compute this view: ${esc(e.message)}</p>`;
  }
}

function askCode() {
  return new Promise((resolve) => {
    $("loading").hidden = true;
    $("login").hidden = false;
    $("code").focus();
    $("login").addEventListener("submit", async (e) => {
      e.preventDefault();
      const btn = $("login").querySelector("button"), msg = $("login-msg");
      // hidden way in: "bruteforce.exe" opens a fake desktop where the code is entered as a game
      if (normalise($("code").value) === "bruteforce.exe") {
        $("code").value = ""; msg.textContent = ""; $("login").hidden = true;
        const ok = await runBruteForce($("hack"), (code) => unlock(code, $("remember").checked));
        if (ok) { $("loading").hidden = false; resolve(); }
        else { $("login").hidden = false; $("code").focus(); }
        return;
      }
      btn.disabled = true; msg.className = "login-msg"; msg.textContent = "Checking…";
      const ok = await unlock($("code").value, $("remember").checked).catch(() => false);
      btn.disabled = false;
      if (!ok) { msg.className = "login-msg error"; msg.textContent = "Wrong code."; $("code").select(); return; }
      $("login").hidden = true; $("loading").hidden = false; $("code").value = "";
      resolve();
    });
  });
}

async function main() {
  if (typeof Plotly === "undefined") { $("loading").textContent = "The chart library could not be loaded."; return; }
  try {
    if ((await init()) === "encrypted") {
      if (!window.isSecureContext || !crypto.subtle || typeof DecompressionStream === "undefined") {
        $("loading").textContent = "This browser cannot decrypt the data: use a recent version of Chrome, Edge, Firefox or Safari.";
        return;
      }
      if (!(await unlockFromStorage())) await askCode();
      $("lock").hidden = false;
      $("lock").addEventListener("click", () => { forget(); location.reload(); });
    }
    cat = await loadCatalogue();
  } catch (e) {
    $("loading").textContent = `The data could not be loaded (${e.message}).`;
    return;
  }
  if (window.MathJax?.startup?.promise) {
    await window.MathJax.startup.promise;
    await window.MathJax.typesetPromise([...document.querySelectorAll(".note")]);
  }
  state = readURL();
  if (state.tab !== "about" && !TAB[state.tab]) state.tab = "price";
  numberFigures();
  fillAssets();
  bind();
  syncControls();
  $("loading").hidden = true;
  $("app").hidden = false;
  $("sections").hidden = $("about-link").hidden = $("print-link").hidden = false;
  writeURL();
  await render();
}

main();
