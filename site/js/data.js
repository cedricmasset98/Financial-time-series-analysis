// Data access.
//
// Published site: the catalogue and every data file are encrypted (AES-256-GCM, key derived
// from the access code with PBKDF2-SHA256, parameters in crypto.json). The page asks for the
// code, derives the key, and decrypts and decompresses each file in the browser.
// Local development (no crypto.json): files are read in clear.

const DAY = 86400000;
const KEY_STORE = "fts-key-v1";
const cache = new Map();
let params = null;   // contents of crypto.json, or null when the data are in clear
let key = null;      // CryptoKey once unlocked

export async function init() {
  const res = await fetch("crypto.json", { cache: "no-cache" });
  params = res.ok ? await res.json() : null;
  if (params && params.cipher === "none") params = null; // local development build
  return params ? "encrypted" : "plain";
}

const hex = (s) => Uint8Array.from(s.match(/../g), (b) => parseInt(b, 16));
const b64 = (u8) => btoa(String.fromCharCode(...u8));
const unb64 = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));
export const normalise = (code) => code.normalize("NFC").trim().toLowerCase().split(/\s+/).join(" ");

async function deriveKey(code) {
  const base = await crypto.subtle.importKey("raw", new TextEncoder().encode(normalise(code)), "PBKDF2", false, ["deriveKey"]);
  return crypto.subtle.deriveKey(
    { name: "PBKDF2", salt: hex(params.salt), iterations: params.iterations, hash: "SHA-256" },
    base, { name: "AES-GCM", length: 256 }, true, ["decrypt"]);
}

async function decrypt(buf, k = key) {
  const u8 = new Uint8Array(buf);
  const plain = await crypto.subtle.decrypt({ name: "AES-GCM", iv: u8.subarray(0, 12) }, k, u8.subarray(12));
  const stream = new Blob([plain]).stream().pipeThrough(new DecompressionStream("gzip"));
  return JSON.parse(await new Response(stream).text());
}

async function fetchBuffer(path) {
  const res = await fetch(path, { cache: "no-cache" });
  if (!res.ok) throw new Error(`${path}: HTTP ${res.status}`);
  return res.arrayBuffer();
}

// A key is accepted only if it decrypts the catalogue (AES-GCM authenticates the data).
async function accept(k) {
  try {
    await decrypt(await fetchBuffer("catalogue.bin"), k);
    key = k;
    return true;
  } catch {
    return false;
  }
}

export async function unlock(code, remember) {
  const k = await deriveKey(code);
  if (!(await accept(k))) return false;
  const raw = b64(new Uint8Array(await crypto.subtle.exportKey("raw", k)));
  try {
    sessionStorage.setItem(KEY_STORE, raw);
    if (remember) localStorage.setItem(KEY_STORE, raw); else localStorage.removeItem(KEY_STORE);
  } catch { /* storage unavailable: the code will be asked again next time */ }
  return true;
}

export async function unlockFromStorage() {
  let raw = null;
  try { raw = sessionStorage.getItem(KEY_STORE) || localStorage.getItem(KEY_STORE); } catch { return false; }
  if (!raw) return false;
  const k = await crypto.subtle.importKey("raw", unb64(raw), "AES-GCM", true, ["decrypt"]);
  if (await accept(k)) return true;
  forget(); // the code has changed since
  return false;
}

export function forget() {
  key = null;
  try { sessionStorage.removeItem(KEY_STORE); localStorage.removeItem(KEY_STORE); } catch { /* nothing to do */ }
}

export async function readJSON(path) {
  if (!params) {
    const res = await fetch(path, { cache: "no-cache" });
    if (!res.ok) throw new Error(`${path}: HTTP ${res.status}`);
    return res.json();
  }
  if (!key) throw new Error("locked");
  return decrypt(await fetchBuffer(path.replace(/\.json$/, ".bin")));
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
