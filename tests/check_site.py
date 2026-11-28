#!/usr/bin/env python3
"""
Open the assembled site in a headless browser and go through every tab.

    python3 scripts/build_site.py
    python3 tests/check_site.py [--shots DIR]
    SITE_CODE="..." python3 scripts/build_site.py && SITE_CODE="..." python3 tests/check_site.py

For an encrypted build, the test also checks that no data file is left in clear, that a
wrong code is refused and that the right code opens the page. Fails if the page logs an error, if a chart stays empty, or if a view shows an error
message. With --shots, saves a screenshot of each view.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import http.server
import sys
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "build" / "site"

VIEWS = [
    ("price", "?asset=spi&tab=price"),
    ("price-log-chf", "?asset=sp500-tr&tab=price&ccy=CHF&log=1"),
    ("trend", "?asset=sp500&tab=trend"),
    ("returns", "?asset=spi&tab=returns"),
    ("returns-weekly-log", "?asset=vt&tab=returns&freq=W&ret=log&series=price"),
    ("stationarity", "?asset=spi&tab=stationarity"),
    ("stationarity-fx-m", "?asset=usdchf&tab=stationarity&freq=M"),
    ("stationarity-yearly", "?asset=gold&tab=stationarity&freq=Y"),
    ("acf", "?asset=spi&tab=acf"),
    ("moments", "?asset=spi&tab=moments"),
    ("moments-monthly", "?asset=gold&tab=moments&freq=M"),
    ("normality", "?asset=spi&tab=normality"),
    ("stats", "?asset=brk-b&tab=stats&from=2010-01-01&to=2020-12-31"),
    ("compare", "?asset=spi&tab=compare&cmp=spi,sp500-tr,vt,gold&ccy=CHF"),
    ("compare-mixed-ccy", "?asset=spi&tab=compare&cmp=spi,sp500-tr,dax"),
    ("rolling", "?asset=spi&tab=rolling&horizon=5"),
    ("corr", "?asset=spi&tab=corr&freq=W&cor=spi,smi-tr,sp500-tr,dax,vt,gold"),
    ("eem-price-split", "?asset=eem&tab=price&series=price"),
    ("yearly", "?asset=spi&tab=stats&freq=Y"),
    ("trend-origin", "?asset=sp500&tab=trend&orig=2000-03-24"),
    ("trend-short", "?asset=spi&tab=trend&from=2021-01-01"),
    ("trend-yearly", "?asset=gold&tab=trend&freq=Y"),
    ("normality-ewma", "?asset=spi&tab=normality&ewma=1"),
    ("small-sample", "?asset=spi&tab=returns&freq=Y"),
    ("about", "?tab=about"),
    ("preset-crisis", "?asset=spi&tab=price&from=2007-06-01&to=2009-12-31"),
]


def serve(directory: Path) -> tuple[http.server.ThreadingHTTPServer, int]:
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass
    handler = functools.partial(Quiet, directory=str(directory))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, srv.server_address[1]


def check_bruteforce(browser, port: int, code: str) -> list[str]:
    """The hidden way in: "bruteforce.exe" opens the fake desktop; entering the code in the game opens the site."""
    ctx = browser.new_context(viewport={"width": 1360, "height": 1000})
    pg = ctx.new_page()
    errors: list[str] = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.goto(f"http://127.0.0.1:{port}/")
    pg.wait_for_selector("#login:not([hidden])", timeout=15000)

    def play(word: str) -> None:
        pg.fill("#code", "BruteForce.exe ")
        pg.click("#login button")
        pg.wait_for_selector(".hk-screen", timeout=5000)
        pg.click("[data-a=pc]"); pg.click("[data-a=j]"); pg.click("[data-a=bf]")
        pg.wait_for_selector(".hk-col.active", timeout=5000)
        for ch in word.upper().replace(" ", "_"):
            pg.wait_for_function(
                "c => { const a = document.querySelector('.hk-col.active'); return a && a.dataset.cur === c && +a.dataset.off > -0.2 && +a.dataset.off < 0 }",
                arg=ch, timeout=20000, polling=5)
            pg.keyboard.press("Space")
        pg.keyboard.press("Enter")

    play(code[:-1] + ("A" if code[-1].upper() != "A" else "B"))   # one wrong letter
    pg.wait_for_selector(".hk-denied", timeout=30000)
    pg.click("[data-a=again]")
    pg.click("[data-a=close]"); pg.click(".hk-start")                # back to the access form
    pg.wait_for_selector("#login:not([hidden])", timeout=5000)
    play(code)
    pg.wait_for_selector("#app:not([hidden])", timeout=30000)
    print("  bruteforce.exe       wrong code refused, right code accepted")
    ctx.close()
    return [f"bruteforce.exe: errors {errors}"] if errors else []


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", type=Path)
    args = ap.parse_args()
    srv, port = serve(SITE)
    problems = []
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path="/usr/bin/google-chrome") if Path("/usr/bin/google-chrome").exists() else p.chromium.launch()
        page = browser.new_page(viewport={"width": 1360, "height": 1000})
        errors: list[str] = []
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: errors.append(str(e)))
        if json.loads((SITE / "crypto.json").read_text()).get("cipher", "none") != "none":
            clear = [str(f.relative_to(SITE)) for f in [SITE / "catalogue.json", *(SITE / "data").glob("*.json")] if f.exists()]
            if clear:
                problems.append(f"data in clear in an encrypted build: {clear}")
            code = os.environ.get("SITE_CODE", "")
            page.goto(f"http://127.0.0.1:{port}/")
            page.wait_for_selector("#login:not([hidden])", timeout=15000)
            page.fill("#code", "not the right code at all")
            page.click("#login button")
            page.wait_for_function("() => document.querySelector('#login-msg').textContent.includes('Wrong')", timeout=30000)
            print("  access code          wrong code refused")
            if set(code.upper()) <= set("ABCDEFGHIJKLMNOPQRSTUVWXYZ- "):
                problems.extend(check_bruteforce(browser, port, code))
            page.fill("#code", code.upper() + "  ")  # normalisation: case and spaces do not matter
            page.click("#login button")
            page.wait_for_selector("#app:not([hidden])", timeout=30000)
            print("  access code          right code accepted")
            if args.shots:
                args.shots.mkdir(parents=True, exist_ok=True)
        for name, qs in VIEWS:
            errors.clear()
            page.goto(f"http://127.0.0.1:{port}/{qs}")
            page.wait_for_selector("#app:not([hidden])", timeout=15000)
            page.wait_for_function(
                "() => [...document.querySelectorAll('.panel.active .chart')].every(c => c.querySelector('.main-svg') || c.querySelector('p')) && (!document.querySelector('.panel.active .table-wrap') || document.querySelector('.panel.active .table-wrap table'))",
                timeout=30000)
            page.wait_for_timeout(300)
            summary = page.inner_text("#summary")
            empty = page.eval_on_selector_all(".panel.active .chart", "cs => cs.filter(c => !c.querySelector('.main-svg')).map(c => c.id + ': ' + c.innerText)")
            if errors:
                problems.append(f"{name}: console errors {errors}")
            if "Could not compute" in summary:
                problems.append(f"{name}: {summary}")
            if empty:
                problems.append(f"{name}: charts without plot {empty}")
            if args.shots:
                args.shots.mkdir(parents=True, exist_ok=True)
                page.screenshot(path=str(args.shots / f"{name}.png"), full_page=True)
            print(f"  {name:<20} {'ok' if not (errors or empty) else 'PROBLEM'}  {summary[:110]}")
        # phone width: same views, no error, nothing wider than the screen
        phone = browser.new_page(viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True)
        phone.on("pageerror", lambda e: errors.append(str(e)))
        if page.evaluate("sessionStorage.getItem('fts-key-v1')"):
            phone.goto(f"http://127.0.0.1:{port}/")
            key = page.evaluate("sessionStorage.getItem('fts-key-v1')")
            phone.evaluate("k => sessionStorage.setItem('fts-key-v1', k)", key)
        for name, qs in VIEWS:
            errors.clear()
            phone.goto(f"http://127.0.0.1:{port}/{qs}")
            phone.wait_for_selector("#app:not([hidden])", timeout=15000)
            phone.wait_for_timeout(1200)
            width = phone.evaluate("document.documentElement.scrollWidth")
            if errors:
                problems.append(f"{name} (phone): errors {errors}")
            if width > 392:
                problems.append(f"{name} (phone): page {width}px wide on a 390px screen")
            if args.shots:
                phone.screenshot(path=str(args.shots / f"{name}-phone.png"), full_page=True)
        print(f"  phone width          {'ok' if not any('(phone)' in p for p in problems) else 'PROBLEM'}")
        browser.close()
    srv.shutdown()
    if problems:
        print("\n".join(["", "Problems:", *problems]))
        return 1
    print("All views rendered without errors.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
