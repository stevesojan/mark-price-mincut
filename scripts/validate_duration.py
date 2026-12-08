"""Duration-threshold theorem (Laplace state-space mark on the space-time graph). Writes results/validate_duration.txt.

Anchored window: the first step is pinned to the honest value (weight x 1e4), as in an online filter that starts from
the previous estimate. Predicted: the final mark moves iff d * (2 W_att - C_star) > tau_i.
Grid: 2 days x 3 assets x tau in {10, 30} x C x attacked share f in {1, ~0.8} x durations d around the threshold.
Exact linear program.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, hstack, identity, vstack

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as cm  # noqa: E402
CRYPTO = ["BTC", "ETH", "SOL", "BNB", "XRP"]
STABLE = [("USDC", "USDT"), ("FDUSD", "USDT"), ("FDUSD", "USDC"), ("EUR", "USDT"), ("EUR", "USDC")]
PAIRS = (cm.PAIRS + [(c, "USDC") for c in CRYPTO] + [(c, "FDUSD") for c in CRYPTO] + [("BTC", "EUR"), ("ETH", "EUR")]
         + STABLE)
cx = cm.Complex(PAIRS)
G, B1, N, E = cx.G, cx.B1, cx.N, cx.E
bq, qq = np.argmax(B1 > 0, 0), np.argmax(B1 < 0, 0)
Delta = 0.10


def st_l1(Y, w, tau, anchor=1e4):
    T, n, Ee = Y.shape[0], G.shape[1], G.shape[0]
    Gs = coo_matrix(np.kron(np.eye(T), G))
    D = coo_matrix(np.kron(np.diff(np.eye(T), axis=0), np.eye(n)))
    mE, mD = T * Ee, (T - 1) * n
    wt = np.tile(w, T)
    wt[:Ee] *= anchor                                               # t = 0 pinned to the previous (honest) estimate
    cvec = np.r_[np.zeros(T * n), wt, np.tile(tau, T - 1)]
    A = vstack([hstack([Gs, -identity(mE), coo_matrix((mE, mD))]), hstack([-Gs, -identity(mE), coo_matrix((mE, mD))]),
                hstack([D, coo_matrix((mD, mE)), -identity(mD)]), hstack([-D, coo_matrix((mD, mE)), -identity(mD)])]).tocsr()
    b = np.r_[Y.ravel(), -Y.ravel(), np.zeros(2 * mD)]
    r = linprog(cvec, A_ub=A, b_ub=b, bounds=[(None, None)] * (T * n) + [(0, None)] * (mE + mD), method="highs")
    return r.x[:T * n].reshape(T, n)


out, ok, tot = [], 0, 0
for day in ["2026-06-01", "2026-12-01"]:
    lb, la, bs, as_ = cm.quote_grid_pairs(day, PAIRS)
    lm = 0.5 * (lb + la)
    usd = np.array([np.exp(np.median(lm[:, cx.idx[(b, "USDT")]])) if b != "USDT" else 1.0 for b, q in PAIRS])
    w = np.median(0.5 * (bs + as_), 0) * usd
    y0 = G @ np.linalg.lstsq(G, np.median(lm, 0), rcond=None)[0]
    star = {i: (bq == i) | (qq == i) for i in range(1, N)}
    Cs = np.array([0.0] + [w[star[i]].sum() for i in range(1, N)])
    for a in ["ETH", "SOL", "USDC"]:
        i = cx.nodes.index(a)
        se = np.where(star[i])[0]
        sgn = np.where(bq[se] == i, 1.0, -1.0)
        for m in (10, 30):
            tau = m * Cs[1:]
            for f in (1.0, 0.8):
                acc, att = 0.0, []
                for e in se[np.argsort(-w[se])]:
                    if acc >= f * Cs[i] - 1e-12:
                        break
                    att.append(e)
                    acc += w[e]
                Wa = w[att].sum()
                if 2 * Wa <= Cs[i]:
                    continue
                dstar = tau[i - 1] / (2 * Wa - Cs[i])
                res = []
                for d in [int(np.floor(dstar)) - 2, int(np.floor(dstar)) - 1, int(np.floor(dstar)) + 1,
                          int(np.floor(dstar)) + 2, int(np.floor(dstar)) + 6]:
                    if d < 1 or abs(d - dstar) < 1e-6:
                        continue
                    T = d + 3
                    Y = np.tile(y0, (T, 1))
                    for e in att:
                        Y[T - d:, e] += Delta * sgn[list(se).index(e)]
                    ph = st_l1(Y, w, tau)
                    mv = abs(ph[-1, i - 1] - ph[0, i - 1]) > Delta / 2
                    good = mv == (d > dstar)
                    ok += int(good)
                    tot += 1
                    res.append(f"d={d}:{'moves' if mv else 'holds'}{'' if good else ' (MISMATCH)'}")
                out.append(f"  {day} {a:5s} tau={m}C share={Wa / Cs[i]:.2f} d*={dstar:6.2f}s -> " + ", ".join(res))
    print(day, "done", flush=True)
head = [f"DURATION THEOREM (anchored space-time Laplace state-space), exact LP: outcome matches 'moves iff d > d*' in {ok}/{tot}"]
text = "\n".join(head + out)
(cm.OUT / "validate_duration.txt").write_text(text + "\n", encoding="utf-8")
print(text)
