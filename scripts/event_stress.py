"""Case study, 10 October 2025: effective depth in calm and crash conditions. Writes results/event_stress.txt.

Effective depth of a book = 1 / Kyle lambda, from 10-second regressions of log-price change on signed dollar volume.
Calm = 9 Oct 2025 (whole day); crash = 10 Oct 2025, 21:00-22:30 UTC.
1) depth haircut per book (calm -> crash);
2) certificates of the pegged assets (dollars to move the mark by 1% against the underlying) at calm and crash depth;
3) genuine market-wide moves pass through: Huber network marks of BTC/ETH/SOL/BNB vs their own USDT books.
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import linprog

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as cm  # noqa: E402
import event_network as ev  # noqa: E402

BK, PP, NN, G, B1 = ev.BOOKS, ev.PAIRS, ev.NODES, ev.G, ev.B1
E, N = len(BK), len(NN)
bq, qq = np.argmax(B1 > 0, 0), np.argmax(B1 < 0, 0)


def kyle_depth(day, lo, hi, step=10):
    D = np.zeros(E)
    for e, s in enumerate(BK):
        df = ev.load(s, day).filter((pl.col("sec") >= lo) & (pl.col("sec") < hi))
        if len(df) < 20:
            D[e] = np.nan
            continue
        df = df.with_columns(((pl.col("sec") - lo) // step).cast(pl.Int64).alias("k"),
                             (pl.col("price") * pl.col("qty") * pl.when(pl.col("sell")).then(-1).otherwise(1)).alias("sv"))
        g = df.group_by("k").agg(pl.col("price").last(), pl.col("sv").sum()).sort("k")
        n = (hi - lo) // step
        p = np.full(n, np.nan)
        v = np.zeros(n)
        p[g["k"].to_numpy()], v[g["k"].to_numpy()] = g["price"].to_numpy(), g["sv"].to_numpy()
        ok = ~np.isnan(p)
        idx = np.where(ok, np.arange(n), 0)
        np.maximum.accumulate(idx, out=idx)
        lp = np.log(p[idx])
        x, dl = v[1:], np.diff(lp)
        lam = np.dot(x - x.mean(), dl - dl.mean()) / max(np.dot(x - x.mean(), x - x.mean()), 1e-30)
        D[e] = 1 / lam if lam > 0 else np.nan
    return D


def usd_quote(Pday):
    u = {"USDT": 1.0, "USDC": 1.0, "FDUSD": 1.0}
    for c in ["BTC", "ETH", "SOL", "BNB"]:
        u[c] = np.exp(np.nanmedian(Pday[:, BK.index(c + "USDT")]))
    return np.array([u[q] for _, q in PP])


def majority_cost(w, kappa, edges):
    ww, kk = w[edges], kappa[edges]
    best = np.inf
    for r in range(1, len(edges) + 1):
        for comb in itertools.combinations(range(len(edges)), r):
            c = list(comb)
            if ww[c].sum() > ww.sum() / 2 * (1 + 1e-9):
                best = min(best, kk[c].sum())
    return best


def cert(i, j, w, kappa, delta=0.01):
    """cheapest weight-majority attack on a cut separating asset i from its underlying j (cuts up to 12 edges)"""
    best, lbnd = np.inf, np.inf
    others = [k for k in range(N) if k not in (i, j)]
    for r in range(len(others) + 1):
        for sub in itertools.combinations(others, r):
            S = np.zeros(N, bool)
            S[i] = True
            S[list(sub)] = True
            cut = np.where(S[bq] != S[qq])[0]
            lbnd = min(lbnd, w[cut].sum())
            if len(cut) <= 12:
                best = min(best, majority_cost(w, kappa, cut))
    return best * delta, delta / 2 * lbnd * np.min(kappa / w)


Pd9, vol9 = ev.grid("2025-10-09", 0, 86400)
uq = usd_quote(Pd9)
D_calm = kyle_depth("2025-10-09", 0, 86400) * 1.0
D_str = kyle_depth("2025-10-10", 21 * 3600, int(22.5 * 3600))
fill = np.nanmin(D_calm[np.isfinite(D_calm)])
D_calm = np.where(np.isfinite(D_calm), D_calm, fill)
D_str = np.where(np.isfinite(D_str), D_str, np.nanmin(D_str[np.isfinite(D_str)]))
w_vol = ev.to_usd(vol9, Pd9)
out = ["10 OCT 2025 UNDER REAL STRESS (effective depth = 1 / Kyle lambda, USD per unit log price)",
       "\n1) measured haircut per book, calm (9 Oct) -> crash (10 Oct 21:00-22:30)"]
peg_books = [s for s in BK if s.startswith(("USDE", "WBETH", "BNSOL"))]
for s in peg_books + ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "USDCUSDT", "FDUSDUSDT", "ETHBTC", "SOLETH"]:
    e = BK.index(s)
    out.append(f"   {s:10s} calm {D_calm[e] / 1e6:10.1f}M  crash {D_str[e] / 1e6:10.2f}M  haircut {1 - D_str[e] / D_calm[e]:6.1%}")
hc = 1 - D_str / D_calm
out.append(f"   all books: median haircut {np.median(hc):.0%}; pegged-asset books median {np.median([hc[BK.index(s)] for s in peg_books]):.0%}")
under = {"USDE": "USDT", "WBETH": "ETH", "BNSOL": "SOL", "USDC": "USDT", "FDUSD": "USDT"}
out.append("\n2) certificate: USD to move a pegged asset's mark by 1% vs its underlying (exact cheapest cut-majority attack;"
           " lower bound in brackets)")
for wname, w in [("weights = calm effective depth", D_calm), ("weights = 9 Oct volume", w_vol)]:
    out.append(f"   {wname}:")
    for a, u in under.items():
        cc, lc = cert(NN.index(a), NN.index(u), w, D_calm)
        cs, ls = cert(NN.index(a), NN.index(u), w, D_str)
        out.append(f"     {a:5s} calm {cc / 1e6:9.3f}M [{lc / 1e6:8.3f}M] | crash {cs / 1e6:9.3f}M [{ls / 1e6:8.3f}M]"
                   f" | overstatement {cc / cs:6.1f}x   ({'DEPEGGED' if a in ('USDE', 'WBETH', 'BNSOL') else 'held'})")

# 3) genuine market-wide move passes through
lo, hi = 21 * 3600, int(22.5 * 3600)
Pe, _ = ev.grid("2025-10-10", lo, hi)
dev = {a: [] for a in ["BTC", "ETH", "SOL", "BNB"]}
own = {a: [] for a in dev}
for t in range(0, hi - lo, 5):
    y = Pe[t]
    ph = ev.fit(y, w_vol, "Huber")
    for a in dev:
        dev[a].append(1e4 * (ph[NN.index(a) - 1] - y[BK.index(a + "USDT")]))
        own[a].append(y[BK.index(a + "USDT")])
out.append("\n3) genuine moves pass through (Huber network mark vs own USDT book, 21:00-22:30, 5-s steps)")
for a in dev:
    mv = np.exp(np.max(own[a]) - np.min(own[a])) - 1
    out.append(f"   {a:4s} own-book range during crash {mv:6.1%}; mark - book: median |dev| {np.median(np.abs(dev[a])):6.1f} bp,"
               f" 99th pct {np.percentile(np.abs(dev[a]), 99):6.1f} bp")
text = "\n".join(out)
(cm.OUT / "event_stress.txt").write_text(text + "\n", encoding="utf-8")
print(text)
