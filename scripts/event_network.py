"""The 31-book Binance network of the 10 October 2025 case study (11 assets), built from public aggTrades files.

Assets: USDT USDC FDUSD BTC ETH SOL BNB XRP USDE WBETH BNSOL. Prices are last trade prices; weights are dollar volumes.
Provides the trade loader, one-second price grids, dollar conversion, the exact L1 mark (linear program), a brute-force
minimum cut, and single-snapshot linear / Huber / L1 marks by iteratively reweighted least squares.
"""
import io
import itertools
import zipfile

import numpy as np
import polars as pl
from scipy.optimize import linprog

from common import DATA

RAW = DATA / "event_20251010"
BOOKS = ["USDEUSDT", "USDEUSDC", "WBETHETH", "WBETHUSDT", "BNSOLSOL", "BNSOLUSDT", "BTCUSDT", "ETHUSDT", "SOLUSDT",
         "BNBUSDT", "XRPUSDT", "USDCUSDT", "FDUSDUSDT", "FDUSDUSDC", "BTCUSDC", "ETHUSDC", "SOLUSDC", "BNBUSDC", "XRPUSDC",
         "BTCFDUSD", "ETHFDUSD", "SOLFDUSD", "BNBFDUSD", "ETHBTC", "SOLBTC", "BNBBTC", "XRPBTC", "BNBETH", "SOLETH",
         "XRPETH", "SOLBNB"]
QUOTES = ["USDT", "USDC", "FDUSD", "BTC", "ETH", "BNB", "SOL"]


def split(s):
    for q in QUOTES:
        if s.endswith(q) and len(s) > len(q):
            return s[: -len(q)], q
    raise ValueError(s)


PAIRS = [split(s) for s in BOOKS]
NODES = ["USDT"] + sorted({a for p in PAIRS for a in p} - {"USDT"})
N, E = len(NODES), len(PAIRS)
B1 = np.zeros((N, E))
for e, (b, q) in enumerate(PAIRS):
    B1[NODES.index(b), e], B1[NODES.index(q), e] = 1.0, -1.0
G = B1[1:].T                                                       # USDT fixed at zero
n = G.shape[1]


def load(sym, day):
    """aggTrades of one book and day; adds seconds since midnight UTC ('sec') and the taker-sell flag ('sell')"""
    z = zipfile.ZipFile(RAW / f"{sym}-aggTrades-{day}.zip")
    df = pl.read_csv(io.BytesIO(z.read(z.namelist()[0])), has_header=False,
                     new_columns=["id", "price", "qty", "f", "l", "ts", "ibm", "best"],
                     schema_overrides={"price": pl.Float64, "qty": pl.Float64})
    unit = 1_000_000 if df["ts"][0] > 1e14 else 1_000
    t0 = int(np.datetime64(day, "s").astype(np.int64))
    return df.with_columns(((pl.col("ts") / unit) - t0).alias("sec"),
                           (pl.col("ibm").cast(pl.Utf8).str.to_lowercase() == "true").alias("sell"))


def l1_mark(y, w):
    """weighted least absolute deviations on the network: min sum w|y - G phi| (exact linear program, HiGHS)"""
    c = np.r_[np.zeros(n), w]
    A = np.block([[G, -np.eye(E)], [-G, -np.eye(E)]])
    b = np.r_[y, -y]
    r = linprog(c, A_ub=A, b_ub=b, bounds=[(None, None)] * n + [(0, None)] * E, method="highs")
    return r.x[:n]


def mincut(i, cap):
    """minimum over asset sets S that contain asset i and not USDT of the weight of the books leaving S (brute force)"""
    others = [k for k in range(1, N) if k != i]
    best, arg = np.inf, None
    for r in range(len(others) + 1):
        for sub in itertools.combinations(others, r):
            S = np.zeros(N, bool)
            S[i] = True
            S[list(sub)] = True
            cut = S[np.argmax(B1 > 0, 0)] != S[np.argmax(B1 < 0, 0)]
            v = cap[cut].sum()
            if v < best:
                best, arg = v, cut.copy()
    return best, arg


def grid(day, lo, hi):
    """last trade price per second in [lo, hi), forward filled (log); and dollar-unit volume per book over the day"""
    T = hi - lo
    P, vol = np.full((T, E), np.nan), np.zeros(E)
    for e, s in enumerate(BOOKS):
        df = load(s, day)
        vol[e] = (df["price"] * df["qty"]).sum()
        d = df.filter((pl.col("sec") >= lo) & (pl.col("sec") < hi)).with_columns((pl.col("sec") - lo).cast(pl.Int64).alias("k"))
        g = d.group_by("k").agg(pl.col("price").last()).sort("k")
        P[g["k"].to_numpy(), e] = g["price"].to_numpy()
    ok = ~np.isnan(P)
    idx = np.where(ok, np.arange(T)[:, None], 0)
    np.maximum.accumulate(idx, axis=0, out=idx)
    P = np.take_along_axis(P, idx, 0)
    first = np.argmax(ok, 0)
    for e in range(E):
        P[:first[e], e] = P[first[e], e]
    return np.log(P), vol


def to_usd(vol, P_day):
    """convert quote-asset volume to US dollars (stablecoins at par, crypto at the day's median USDT price)"""
    usd = {"USDT": 1.0, "USDC": 1.0, "FDUSD": 1.0}
    for c in ["BTC", "ETH", "SOL", "BNB"]:
        usd[c] = np.exp(np.nanmedian(P_day[:, BOOKS.index(c + "USDT")]))
    return np.array([vol[e] * usd[PAIRS[e][1]] for e in range(E)])


def fit(y, w, kind, Gm=G, sig=1e-4, c=1.345, iters=50):
    """single snapshot: linear ('L2') / Huber (residual scale sig) / L1 (IRLS) asset values, USDT fixed at zero"""
    W = w.copy()
    for _ in range(iters if kind != "L2" else 1):
        phi = np.linalg.solve(Gm.T @ (Gm * W[:, None]) + np.eye(Gm.shape[1]) * 1e-18, (Gm * W[:, None]).T @ y)
        if kind == "L2":
            break
        r = np.abs(y - Gm @ phi) / sig
        u = np.where(r <= c, 1.0, c / np.maximum(r, 1e-12)) if kind == "Huber" else 1 / np.maximum(r, 1e-4)
        W = w * u
    return phi
