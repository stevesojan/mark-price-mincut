"""Network fault bound for depth-weighted Huber marks. Writes results/check_huber_bound.txt.

A glitch of any size in one book e moves asset i's Huber mark by at most theta * |infl_ie| / (1 - h_e),
where infl = least-squares influence (depth weights) and h_e = w_e * R_eff(e) = leverage of book e.
Valid while the glitched book is the only residual beyond theta. Same 6 days / 8 assets / 30 books as huber_tradeoff.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as cm  # noqa: E402
CRYPTO = ["BTC", "ETH", "SOL", "BNB", "XRP"]
STABLE = [("USDC", "USDT"), ("FDUSD", "USDT"), ("FDUSD", "USDC"), ("EUR", "USDT"), ("EUR", "USDC")]
PAIRS = (cm.PAIRS + [(c, "USDC") for c in CRYPTO] + [(c, "FDUSD") for c in CRYPTO] + [("BTC", "EUR"), ("ETH", "EUR")]
         + STABLE)
cx = cm.Complex(PAIRS)
G, B1, N, E = cx.G, cx.B1, cx.N, cx.E
bq, qq = np.argmax(B1 > 0, 0), np.argmax(B1 < 0, 0)


def huber(y, w, theta, iters=400):
    n = G.shape[1]
    W = w / theta
    phi = np.zeros(n)
    for _ in range(iters):
        new = np.linalg.solve(G.T @ (G * W[:, None]) + np.eye(n) * 1e-12 * W.max(), (G * W[:, None]).T @ y)
        r = np.abs(y - G @ new)
        W = w * np.minimum(1 / theta, 1 / np.maximum(r, 1e-14))
        if np.max(np.abs(new - phi)) < 1e-13:
            phi = new
            break
        phi = new
    return phi


import itertools
SETS = []
for r in range(N):
    for sub in itertools.combinations(range(1, N), r):
        S = np.zeros(N, bool); S[list(sub)] = True; SETS.append(S)
CUTS = np.array([S[bq] != S[qq] for S in SETS])
rows = []
for day in cm.DAYS[1::2]:
    lb, la, bs, as_ = cm.quote_grid_pairs(day, PAIRS)
    lm = 0.5 * (lb + la)
    usd = np.stack([np.exp(lm[:, cx.idx[(b, "USDT")]]) if b != "USDT" else np.ones(len(lm)) for b, q in PAIRS], 1)
    kap = np.median(0.5 * (bs + as_) * usd / np.maximum(la - lb, 1e-7), 0)
    y0 = G @ np.linalg.lstsq(G, np.median(lm, 0), rcond=None)[0]
    M = np.linalg.inv(G.T @ (G * kap[:, None]))
    infl = M @ (G * kap[:, None]).T                                   # n x E
    h = kap * np.einsum("ej,jk,ek->e", G, M, G)                      # leverage = w_e R_eff(e)
    for theta in [0.0025, 0.01, 0.02, 0.04]:
        base = huber(y0, kap, theta)
        for e in range(E):
            y1 = y0.copy()
            y1[e] += np.log(0.1)
            ph = huber(y1, kap, theta)
            mv = np.abs(ph - base)
            bound = theta * np.abs(infl[:, e]) / (1 - h[e])
            cw = CUTS @ kap
            minority = bool(np.all(2 * kap[e] < cw[CUTS[:, e]]))     # e is under half of every cut through it
            for k in range(len(mv)):
                rows.append((minority, h[e], mv[k], bound[k]))
    print(day, "done", flush=True)
R = np.array(rows, dtype=float)
mino, hh, mv, bd = R[:, 0] > 0.5, R[:, 1], R[:, 2], R[:, 3]
good = mv <= bd * (1 + 1e-4) + 1e-12
text = ("Network Huber fault bound |move_i| <= theta*|infl_ie|/(1-h_e):\n"
        f"  books under half of every cut through them: holds in {int(good[mino].sum())}/{int(mino.sum())}, "
        f"max move/bound {np.max(mv[mino] / np.maximum(bd[mino], 1e-15)):.4f}\n"
        f"  books that are a majority of some cut: holds in {int(good[~mino].sum())}/{int((~mino).sum())} "
        "(there the mark follows the glitch, as for L1)")
(cm.OUT / "check_huber_bound.txt").write_text(text + "\n", encoding="utf-8")
print(text)
