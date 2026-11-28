// Data access. Every file goes through readJSON, the only function that will change when
// the data are encrypted (step 3): it will then fetch, decrypt and decompress.

const DAY = 86400000;
const cache = new Map();

export async function readJSON(path) {
  const res = await fetch(path, { cache: "no-cache" });
  if (!res.ok) throw new Error(`${path}: HTTP ${res.status}`);
  return res.json();
}

export async function loadCatalogue() {
  const cat = await readJSON("catalogue.json");
  cat.byId = Object.fromEntries(cat.assets.map((a) => [a.id, a]));
  return cat;
}

// Decoded asset: { t: Float64Array of UTC milliseconds, tr?: Float64Array, price?: Float64Array }
export function loadAsset(id) {
  if (!cache.has(id)) {
    cache.set(id, readJSON(`data/${id}.json`).then((rec) => {
      const n = rec.dt.length, t = new Float64Array(n);
      let ms = Date.parse(rec.t0 + "T00:00:00Z");
      for (let i = 0; i < n; i++) { ms += rec.dt[i] * DAY; t[i] = ms; }
      const out = { id, t };
      for (const k of ["tr", "price"]) if (rec[k]) out[k] = Float64Array.from(rec[k]);
      return out;
    }).catch((e) => { cache.delete(id); throw e; }));
  }
  return cache.get(id);
}
