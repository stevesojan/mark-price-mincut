"""Shared paths, the 30-book test network and one-second quote grids.

The market network has assets as nodes and order books as edges. B1 is the asset x book incidence matrix (+1 for the
base asset, -1 for the quote asset). Arbitrage-free log prices are y = B1^T phi, with phi the log values of the assets
and USDT fixed at zero. Triangles of listed books form the 2-cells of the network (used only to check its topology).
"""
import datetime as dt
from itertools import combinations
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAWQ = DATA / "tardis_quotes"
CACHE = ROOT / "cache"
OUT = ROOT / "results"
PAPER = ROOT / "paper"

# 13 crypto books; the 30-book test network adds USDC, FDUSD and EUR books (built the same way inside each script)
PAIRS = [("BTC", "USDT"), ("ETH", "USDT"), ("BNB", "USDT"), ("SOL", "USDT"), ("XRP", "USDT"),
         ("ETH", "BTC"), ("BNB", "BTC"), ("SOL", "BTC"), ("XRP", "BTC"),
         ("BNB", "ETH"), ("SOL", "ETH"), ("XRP", "ETH"), ("SOL", "BNB")]
_CRYPTO = ["BTC", "ETH", "SOL", "BNB", "XRP"]
PAIRS30 = (PAIRS + [(c, "USDC") for c in _CRYPTO] + [(c, "FDUSD") for c in _CRYPTO] + [("BTC", "EUR"), ("ETH", "EUR")]
           + [("USDC", "USDT"), ("FDUSD", "USDT"), ("FDUSD", "USDC"), ("EUR", "USDT"), ("EUR", "USDC")])
DAYS = ["2025-12-01", "2026-01-01", "2026-02-01", "2026-03-01", "2026-04-01", "2026-05-01", "2026-06-01",
        "2026-07-01", "2026-08-01", "2026-09-01", "2026-10-01", "2026-11-01", "2026-12-01"]


def day_t0(day):
    """start of a UTC day in microseconds"""
    return int(dt.datetime.fromisoformat(day).replace(tzinfo=dt.timezone.utc).timestamp() * 1_000_000)


def _ffill(a):
    """forward fill NaN along axis 0, then back fill the start"""
    ok = ~np.isnan(a)
    idx = np.where(ok, np.arange(len(a))[:, None], 0)
    np.maximum.accumulate(idx, axis=0, out=idx)
    out = np.take_along_axis(a, idx, axis=0)
    first = np.argmax(ok, axis=0)
    for j in range(a.shape[1]):
        out[:first[j], j] = a[first[j], j]
    return out


class Complex:
    """Market network of a list of books: assets (nodes), books (edges) and triangles of listed books."""

    def __init__(self, pairs, numeraire="USDT"):
        self.pairs = list(pairs)
        nodes = sorted({a for p in pairs for a in p}, key=lambda a: (a != numeraire, a))
        self.nodes, self.N, self.E = nodes, len(nodes), len(pairs)
        B1 = np.zeros((self.N, self.E))
        for e, (b, q) in enumerate(pairs):
            B1[nodes.index(b), e], B1[nodes.index(q), e] = 1.0, -1.0
        self.B1 = B1
        edge = {frozenset(p): e for e, p in enumerate(pairs)}
        self.tris = [t for t in combinations(nodes, 3) if all(frozenset(p) in edge for p in combinations(t, 2))]
        B2 = np.zeros((self.E, len(self.tris)))
        for k, (a, b, c) in enumerate(self.tris):
            for u, v in [(a, b), (b, c), (c, a)]:
                e = edge[frozenset((u, v))]
                B2[e, k] = 1.0 if pairs[e] == (u, v) else -1.0
        assert np.abs(B1 @ B2).max() == 0
        self.B2 = B2
        self.betti1 = self.E - np.linalg.matrix_rank(B1) - np.linalg.matrix_rank(B2)
        self.G = B1[1:].T                                   # book x asset map with the numeraire fixed at zero
        self.idx = {p: e for e, p in enumerate(pairs)}

    def proj(self, w):
        """E x E weighted projector on the arbitrage-free (gradient) space; w = book precisions (0 = book unused)"""
        B1 = self.B1
        return B1.T @ np.linalg.pinv((B1 * w) @ B1.T) @ (B1 * w)

    def fit_precisions(self, lm, iters=30, mask=None):
        """maximum-likelihood book noise variances for y = B1^T phi + eps (iid over time), leverage-corrected"""
        mask = np.ones(self.E, bool) if mask is None else mask
        v = np.full(self.E, 1e-8)
        x = lm[::5] - lm[::5].mean(0)
        for _ in range(iters):
            w = np.where(mask, 1 / v, 0.0)
            P = self.proj(w)
            r = x - x @ P.T
            h = np.clip(np.diag(P), 0, 0.99)
            v = np.maximum((r ** 2).mean(0) / (1 - h), 1e-14)
        return np.where(mask, 1 / v, 0.0)


def quote_grid_pairs(day, pairs, step_us=1_000_000):
    """last quote in each step (default one second), forward filled: log bid, log ask, bid size, ask size (T x books).
    Each book-day grid is cached in cache/."""
    CACHE.mkdir(exist_ok=True)
    T = 86_400_000_000 // step_us
    out = [np.empty((T, len(pairs))) for _ in range(4)]
    for e, (b, q) in enumerate(pairs):
        f = CACHE / f"q{step_us}-{b}{q}-{day}.npz"
        if f.exists():
            z = np.load(f)
            cols = [z["lb"], z["la"], z["bs"], z["as_"]]
        else:
            t0 = day_t0(day)
            df = pl.read_csv(RAWQ / f"{b}{q}-quotes-{day}.csv.gz",
                             columns=["timestamp", "bid_price", "ask_price", "bid_amount", "ask_amount"],
                             schema_overrides={"bid_price": pl.Float64, "ask_price": pl.Float64,
                                               "bid_amount": pl.Float64, "ask_amount": pl.Float64}).sort("timestamp")
            df = df.with_columns(((pl.col("timestamp") - t0) // step_us).alias("k")).filter(
                (pl.col("k") >= 0) & (pl.col("k") < T) & (pl.col("bid_price") > 0)
                & (pl.col("ask_price") > pl.col("bid_price")))
            g = df.group_by("k").agg(pl.all().last())
            k = g["k"].to_numpy()
            cols = []
            for c in ["bid_price", "ask_price", "bid_amount", "ask_amount"]:
                a = np.full((T, 1), np.nan)
                a[k, 0] = g[c].to_numpy()
                cols.append(_ffill(a)[:, 0])
            cols[0], cols[1] = np.log(cols[0]), np.log(cols[1])
            np.savez(f, lb=cols[0], la=cols[1], bs=cols[2], as_=cols[3])
        for a, c in zip(out, cols):
            a[:, e] = c
    return out
