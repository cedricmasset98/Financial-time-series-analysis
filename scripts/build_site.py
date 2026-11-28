#!/usr/bin/env python3
"""
Assemble the static site in build/site from site/ and the data built by build_data.py.

    python3 scripts/build_data.py
    python3 scripts/build_site.py              # → build/site, ready to serve
    python3 -m http.server -d build/site 8000  # local preview at http://localhost:8000

The chart library (Plotly, cartesian bundle) is fetched from the npm registry at build
time and served from the site itself, so the page calls no third-party server.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"
OUT = BUILD / "site"
PLOTLY = "plotly.js-cartesian-dist-min@4.3.1"


def vendor_plotly(dest: Path) -> None:
    cache = BUILD / "vendor" / "plotly-cartesian.min.js"
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["npm", "pack", PLOTLY, "--silent"], cwd=tmp, check=True, capture_output=True)
            tgz = next(Path(tmp).glob("*.tgz"))
            with tarfile.open(tgz) as tar:
                member = tar.getmember("package/plotly-cartesian.min.js")
                with tar.extractfile(member) as src, open(cache, "wb") as dst:
                    shutil.copyfileobj(src, dst)
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy(cache, dest / "plotly-cartesian.min.js")


def main() -> int:
    if not (BUILD / "catalogue.json").exists():
        print("Run scripts/build_data.py first.", file=sys.stderr)
        return 2
    if OUT.exists():
        shutil.rmtree(OUT)
    shutil.copytree(ROOT / "site", OUT)
    shutil.copytree(BUILD / "data", OUT / "data")
    shutil.copy(BUILD / "catalogue.json", OUT / "catalogue.json")
    vendor_plotly(OUT / "vendor")
    (OUT / ".nojekyll").write_text("")
    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file())
    print(f"Site assembled in {OUT} ({size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
