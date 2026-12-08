"""Download the public data used in the paper into data/ (about 1.9 GB). Files that already exist are skipped.

  data/tardis_quotes/    Tardis.dev free first-day-of-month files, Binance spot quotes: 30 books x 13 days
  data/event_20251010/   Binance public archive (data.binance.vision), aggTrades of 31 books, 9 and 10 Oct 2025
  data/snap_20251001/    Tardis.dev free file, Binance spot top-25 order-book snapshots of 9 books, 1 Oct 2025

The Binance API snapshot of 6 Dec 2026 (data/binance_api_20261206/) cannot be downloaded again and ships with the
repository. After downloading, every file is checked against data/MANIFEST.sha256.

Usage: python scripts/get_data.py [--workers 8] [--only quotes|event|snapshots]
"""
import argparse
import hashlib
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as cm  # noqa: E402
import event_network as ev  # noqa: E402

SNAP_BOOKS = ["WBETHUSDT", "WBETHETH", "BNSOLUSDT", "BNSOLSOL", "USDEUSDT", "USDEUSDC", "USDCUSDT", "FDUSDUSDT",
              "FDUSDUSDC"]


def jobs(only):
    out = []
    if only in (None, "quotes"):
        for day in cm.DAYS:
            for b, q in cm.PAIRS30:
                out.append((f"https://datasets.tardis.dev/v1/binance/quotes/{day.replace('-', '/')}/{b}{q}.csv.gz",
                            cm.RAWQ / f"{b}{q}-quotes-{day}.csv.gz"))
    if only in (None, "event"):
        for day in ["2025-10-09", "2025-10-10"]:
            for s in ev.BOOKS:
                out.append((f"https://data.binance.vision/data/spot/daily/aggTrades/{s}/{s}-aggTrades-{day}.zip",
                            ev.RAW / f"{s}-aggTrades-{day}.zip"))
    if only in (None, "snapshots"):
        for s in SNAP_BOOKS:
            out.append((f"https://datasets.tardis.dev/v1/binance/book_snapshot_25/2025/10/01/{s}.csv.gz",
                        cm.DATA / "snap_20251001" / f"{s}.csv.gz"))
    return out


def fetch(job):
    url, dest = job
    if dest.exists() and dest.stat().st_size > 0:
        return "skip", dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
            with urllib.request.urlopen(req, timeout=900) as r, open(part, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            part.replace(dest)
            return "ok", dest
        except Exception as exc:                               # noqa: BLE001  (network errors: retry, then report)
            err = exc
            time.sleep(5 * (attempt + 1))
    return f"FAIL ({err})", dest


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def check_manifest():
    man = cm.DATA / "MANIFEST.sha256"
    bad = missing = 0
    for line in man.read_text(encoding="utf-8").splitlines():
        digest, rel = line.split(maxsplit=1)
        p = cm.DATA / rel
        if not p.exists():
            missing += 1
        elif sha256(p) != digest:
            bad += 1
            print("checksum differs:", rel)
    print(f"manifest: {missing} files missing, {bad} files differ from the files used in the paper")
    return bad == 0 and missing == 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", choices=["quotes", "event", "snapshots"])
    a = ap.parse_args()
    todo = jobs(a.only)
    with ThreadPoolExecutor(a.workers) as pool:
        res = list(pool.map(fetch, todo))
    fails = [(s, d) for s, d in res if s.startswith("FAIL")]
    print(f"{len(todo)} files: {sum(s == 'ok' for s, _ in res)} downloaded, {sum(s == 'skip' for s, _ in res)} present, "
          f"{len(fails)} failed")
    for s, d in fails:
        print(" ", s, d.name)
    if a.only is None:
        sys.exit(0 if check_manifest() and not fails else 1)
