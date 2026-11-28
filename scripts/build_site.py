#!/usr/bin/env python3
"""
Assemble the static site in build/site from site/ and the data built by build_data.py.

    python3 scripts/build_data.py
    python3 scripts/build_site.py              # → build/site, ready to serve
    python3 -m http.server -d build/site 8000  # local preview at http://localhost:8000

With SITE_CODE set (as in the deployment workflow), every data file and the catalogue are
gzip-compressed then encrypted with AES-256-GCM, with a key derived from the access code by
PBKDF2-HMAC-SHA256. The site then holds only .bin files and crypto.json (salt, iterations):
the page asks for the code and decrypts in the browser. Without SITE_CODE the files stay in
clear, for local development only.

The access code is normalised before use (Unicode NFC, lower case, single spaces), so
"Volatilite Saron" and "  volatilite   saron " open the site alike.

The chart library (Plotly, cartesian bundle), the formula renderer (MathJax 3, SVG
output) and the fonts (STIX Two Text, Inter) are fetched from the npm registry at build time and served from the site itself,
so the page calls no third-party server.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"
OUT = BUILD / "site"

# Key derivation. The salt is fixed per site (not per build) so that a browser that
# remembers the key keeps working after the weekly rebuild; it changes only with the code.
ITERATIONS = 600_000
SALT = hashlib.sha256(b"cedricmasset.ch/financial-time-series-analysis/v1").digest()[:16]


def normalise(code: str) -> str:
    return " ".join(unicodedata.normalize("NFC", code).strip().lower().split())


def encrypt_tree(site: Path, code: str) -> int:
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

    if len(normalise(code)) < 8:
        raise SystemExit("SITE_CODE is too short: use a phrase of at least 8 characters (4–5 words is better).")
    key = PBKDF2HMAC(hashes.SHA256(), 32, SALT, ITERATIONS).derive(normalise(code).encode())
    aes = AESGCM(key)
    files = [site / "catalogue.json", *sorted((site / "data").glob("*.json"))]
    for f in files:
        iv = os.urandom(12)
        blob = iv + aes.encrypt(iv, gzip.compress(f.read_bytes(), mtime=0), None)
        f.with_suffix(".bin").write_bytes(blob)
        f.unlink()
    (site / "crypto.json").write_text(json.dumps(
        {"v": 1, "kdf": "PBKDF2-SHA256", "iterations": ITERATIONS, "salt": SALT.hex(), "cipher": "AES-256-GCM"}))
    return len(files)


# third-party libraries served from the site itself: npm package → (file in package, name in vendor/)
VENDOR = {
    "plotly.js-cartesian-dist-min@4.3.1": ("package/plotly-cartesian.min.js", "plotly-cartesian.min.js"),
    "mathjax@3.2.2": ("package/es5/tex-svg.js", "mathjax-tex-svg.js"),
}


# web fonts (SIL Open Font License), from fontsource: package → css files (weights/styles)
FONTS = {
    "@fontsource/stix-two-text@5.3.0": ["400.css", "400-italic.css", "600.css"],
    "@fontsource/inter@5.3.0": ["400.css", "500.css", "600.css"],
}


def vendor_fonts(dest: Path) -> None:
    """Write vendor/fonts/fonts.css and the woff2 files it uses (woff fallbacks dropped)."""
    cache = BUILD / "vendor" / "fonts"
    if not (cache / "fonts.css").exists():
        cache.mkdir(parents=True, exist_ok=True)
        css = []
        for pkg, sheets in FONTS.items():
            with tempfile.TemporaryDirectory() as tmp:
                subprocess.run(["npm", "pack", pkg, "--silent"], cwd=tmp, check=True, capture_output=True)
                with tarfile.open(next(Path(tmp).glob("*.tgz"))) as tar:
                    for sheet in sheets:
                        text = tar.extractfile(f"package/{sheet}").read().decode()
                        text = re.sub(r", url\(\./files/[^)]+\.woff\) format\('woff'\)", "", text)
                        for name in re.findall(r"url\(\./files/([^)]+\.woff2)\)", text):
                            (cache / name).write_bytes(tar.extractfile(f"package/files/{name}").read())
                        css.append(text.replace("./files/", "./"))
        (cache / "fonts.css").write_text("\n".join(css))
    shutil.copytree(cache, dest / "fonts", dirs_exist_ok=True)


def vendor(dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for pkg, (inner, name) in VENDOR.items():
        cache = BUILD / "vendor" / name
        if not cache.exists():
            cache.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory() as tmp:
                subprocess.run(["npm", "pack", pkg, "--silent"], cwd=tmp, check=True, capture_output=True)
                tgz = next(Path(tmp).glob("*.tgz"))
                with tarfile.open(tgz) as tar, tar.extractfile(tar.getmember(inner)) as src, open(cache, "wb") as dst:
                    shutil.copyfileobj(src, dst)
        shutil.copy(cache, dest / name)


def main() -> int:
    if not (BUILD / "catalogue.json").exists():
        print("Run scripts/build_data.py first.", file=sys.stderr)
        return 2
    if OUT.exists():
        shutil.rmtree(OUT)
    shutil.copytree(ROOT / "site", OUT)
    shutil.copytree(BUILD / "data", OUT / "data")
    shutil.copy(BUILD / "catalogue.json", OUT / "catalogue.json")
    vendor(OUT / "vendor")
    vendor_fonts(OUT / "vendor")
    (OUT / ".nojekyll").write_text("")
    code = os.environ.get("SITE_CODE", "")
    if code:
        n = encrypt_tree(OUT, code)
        print(f"{n} files encrypted")
    else:
        (OUT / "crypto.json").write_text(json.dumps({"v": 0, "cipher": "none"}))
        print("SITE_CODE not set: data left in clear (local development only, do not publish)")
    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file())
    print(f"Site assembled in {OUT} ({size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
