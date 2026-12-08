"""Scale and census on the full Binance spot listing (public API snapshot taken on 6 Dec 2026). Writes results/scale_test.txt.
Weights = 24-hour quote volume in US dollars; prices = last price. Reports the size of the network; the time for one
L1 mark (exact LP), one Huber mark (sparse IRLS) and the min-cut certificates of all assets (max-flow); and a census of
which assets the network can protect at all. Running times depend on the machine.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, coo_matrix, diags, hstack, identity, vstack
from scipy.sparse.csgraph import connected_components, maximum_flow
from scipy.sparse.linalg import spsolve

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as cm  # noqa: E402

RAW = cm.DATA / "binance_api_20261206"
info = json.load(open(RAW / "exinfo.json", encoding="utf-8"))
tick = {t["symbol"]: t for t in json.load(open(RAW / "t24.json", encoding="utf-8"))}
books = []
for s in info["symbols"]:
    if s.get("status") != "TRADING" or not s.get("isSpotTradingAllowed", True):
        continue
    t = tick.get(s["symbol"])
    if t is None or float(t["lastPrice"]) <= 0 or float(t["quoteVolume"]) <= 0:
        continue
    books.append((s["baseAsset"], s["quoteAsset"], float(t["lastPrice"]), float(t["quoteVolume"])))
px = {(b, q): p for b, q, p, _ in books}


def usd(q):
    if q in ("USDT",):
        return 1.0
    if (q, "USDT") in px:
        return px[(q, "USDT")]
    if ("USDT", q) in px:
        return 1 / px[("USDT", q)]
    return np.nan


books = [(b, q, p, v * usd(q)) for b, q, p, v in books if np.isfinite(usd(q))]
assets = sorted({a for b, q, _, _ in books for a in (b, q)})
ix = {a: k for k, a in enumerate(assets)}
E0, N0 = len(books), len(assets)
A = coo_matrix((np.ones(2 * E0), (np.r_[[ix[b] for b, *_ in books], [ix[q] for _, q, *_ in books]],
                                   np.r_[[ix[q] for _, q, *_ in books], [ix[b] for b, *_ in books]])), shape=(N0, N0))
ncomp, lab = connected_components(A, directed=False)
keep_nodes = lab == lab[ix["USDT"]]
assets = [a for a in assets if keep_nodes[ix[a]]]
ix = {a: k for k, a in enumerate(assets)}
books = [x for x in books if x[0] in ix and x[1] in ix]
N, E = len(assets), len(books)
r = ix["USDT"]
w = np.array([v for *_, v in books])
y = np.log([p for _, _, p, _ in books])
rows = np.r_[np.arange(E), np.arange(E)]
cols = np.r_[[ix[b] for b, *_ in books], [ix[q] for _, q, *_ in books]]
B1T = csr_matrix((np.r_[np.ones(E), -np.ones(E)], (rows, cols)), shape=(E, N))
keep = np.ones(N, bool)
keep[r] = False
G = B1T[:, keep]                                                    # E x (N-1), USDT gauge
deg = np.asarray(abs(B1T).sum(0)).ravel()
out = [f"FULL BINANCE SPOT COMPLEX (API snapshot): {N} assets, {E} books (connected to USDT); "
       f"{int((deg == 1).sum())} assets have a single book"]

# --- L1 mark (exact LP)
t0 = time.perf_counter()
n = G.shape[1]
Aub = vstack([hstack([G, -identity(E)]), hstack([-G, -identity(E)])]).tocsr()
res = linprog(np.r_[np.zeros(n), w], A_ub=Aub, b_ub=np.r_[y, -y], bounds=[(None, None)] * n + [(0, None)] * E,
              method="highs")
t_l1 = time.perf_counter() - t0
# --- Huber mark (sparse IRLS, tails = volume, core scale 1 bp)
t0 = time.perf_counter()
Wt = w.copy()
for _ in range(30):
    M = (G.T @ diags(Wt) @ G + diags(np.full(n, 1e-9 * w.max()))).tocsc()
    phi = spsolve(M, G.T @ (Wt * y))
    z = np.abs(y - G @ phi) / 1e-4
    Wt = w * np.where(z <= 1.345, 1.0, 1.345 / np.maximum(z, 1e-12))
t_hub = time.perf_counter() - t0
# --- certificates: min cut of every asset vs USDT (max-flow, integer capacities in $1000)
cap = np.maximum(1, np.round(w / 1e3)).astype(np.int64)
cap = np.minimum(cap, 2 ** 31 - 1).astype(np.int32)
bi = np.array([ix[b] for b, *_ in books])
qi = np.array([ix[q] for _, q, *_ in books])
Gr = csr_matrix((np.r_[cap, cap], (np.r_[bi, qi], np.r_[qi, bi])), shape=(N, N))
t0 = time.perf_counter()
mc = np.zeros(N)
for a in range(N):
    if a != r:
        mc[a] = maximum_flow(Gr, a, r).flow_value * 1e3
t_cut = time.perf_counter() - t0
out.append(f"timing: L1 mark (exact LP) {t_l1 * 1e3:.0f} ms; Huber mark (30 sparse IRLS steps) {t_hub * 1e3:.0f} ms; "
           f"min-cut certificates for all {N - 1} assets {t_cut:.2f} s ({t_cut / (N - 1) * 1e3:.1f} ms each)")
# --- census
star_w = np.zeros(N)
star_max = np.zeros(N)
own = np.full(N, np.nan)
for e, (b, q, _, v) in enumerate(books):
    for a in (ix[b], ix[q]):
        star_w[a] += v
        star_max[a] = max(star_max[a], v)
    if q == "USDT":
        own[ix[b]] = v
idx = np.array([a for a in range(N) if a != r])
single = deg[idx] == 1
dominated = (star_max[idx] > star_w[idx] / 2) & ~single
protected = ~single & ~dominated
mult = (mc[idx] / 2) / own[idx]
out.append(f"census of {len(idx)} assets: single book {single.mean():.0%}; one book holds > half its books' volume "
           f"{dominated.mean():.0%}; network-protectable (no book > half) {protected.mean():.0%}")
vol_share = star_w[idx][protected].sum() / star_w[idx].sum()
out.append(f"   network-protectable assets carry {vol_share:.0%} of all book volume (by asset star volume)")
ok = np.isfinite(mult) & protected
out.append(f"   protection multiplier = (min cut / 2) / own USDT-book volume, protectable assets: median {np.median(mult[ok]):.2f}x, "
           f"90th pct {np.percentile(mult[ok], 90):.2f}x")
top = np.argsort(-star_w[idx])[:15]
out.append("   largest assets: " + ", ".join(f"{assets[idx[k]]}({int(deg[idx[k]])} books, "
                                             f"{'protectable' if protected[k] else 'single' if single[k] else 'dominated'})"
                                             for k in top))
text = "\n".join(out)
(cm.OUT / "scale_test.txt").write_text(text + "\n", encoding="utf-8")
print(text)
