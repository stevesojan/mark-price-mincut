"""Precision in normal times. Writes results/robust_marks.txt.
Marks of 8 assets (in USDT) on the 30-book network, 12 walk-forward days, one-second grid.
Marks: own USDT book mid | L2 network (weighted least squares = Gaussian / Kalman measurement update) |
       Huber network (c = 1.345 standardised residuals) | L1 network (least absolute deviations).
Book noise scales sigma_e from the previous month's day (maximum likelihood). Batched IRLS over all seconds.
Accuracy: MSE (bp^2) of mark_t against the asset's USDT-book mid at t + h (h = 10, 60 s); also the share of seconds
where the network mark differs from the own book by more than one half-spread of that book.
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
G = cx.G
ASSETS = [a for a in cx.nodes if a != "USDT"]


def irls(y, sig, kind, iters=25, c=1.345):
    """batched robust fit of node values (USDT gauge) for every row of y"""
    T, n = len(y), G.shape[1]
    w0 = 1 / sig ** 2
    out = np.empty((T, n))
    for s in range(0, T, 6000):
        yy = y[s:s + 6000]
        W = np.broadcast_to(w0, yy.shape).copy()
        for it in range(iters if kind != "L2" else 1):
            A = np.einsum("te,ei,ej->tij", W, G, G) + np.eye(n) * 1e-20
            b = np.einsum("te,ei,te->ti", W, G, yy)
            phi = np.linalg.solve(A, b[..., None])[..., 0]
            if kind == "L2":
                break
            r = np.abs(yy - phi @ G.T) / sig
            u = np.where(r <= c, 1.0, c / np.maximum(r, 1e-12)) if kind == "Huber" else 1 / np.maximum(r, 1e-3)
            W = w0 * u
        out[s:s + 6000] = phi
    return out


res = {}
prev = None
for i, day in enumerate(cm.DAYS):
    lb, la, _, _ = cm.quote_grid_pairs(day, PAIRS)
    lm = 0.5 * (lb + la)
    if prev is not None:
        sig = np.sqrt(1 / cx.fit_precisions(prev))
        y = lm[::2]                                                  # every 2nd second (speed)
        marks = {k: irls(y, sig, k) for k in ["L2", "Huber", "L1"]}
        for a in ASSETS:
            e = cx.idx[(a, "USDT")]
            own = y[:, e]
            hs = 0.5 * (la[::2, e] - lb[::2, e])
            k = cx.nodes.index(a) - 1
            for h in (10, 60):
                tgt = lm[::2, e][h // 2:]
                n = len(tgt)
                r = res.setdefault((a, h), {})
                r.setdefault("own book", []).append(np.mean((1e4 * (own[:n] - tgt)) ** 2))
                for m, ph in marks.items():
                    r.setdefault(m, []).append(np.mean((1e4 * (ph[:n, k] - tgt)) ** 2))
            for m, ph in marks.items():
                res.setdefault((a, "off"), {}).setdefault(m, []).append(np.mean(np.abs(ph[:, k] - own) > hs))
        print(day, "done", flush=True)
    prev = lm

out = ["PRICE OF ROBUSTNESS: mark accuracy in normal times, 12 walk-forward days, 30-pair complex",
       "MSE (bp^2) of the mark vs the asset's USDT-book mid h seconds later (lower = better); mean over days"]
for h in (10, 60):
    out.append(f"\nh = {h}s      own book        L2     Huber        L1   | Huber/L2  L1/L2   own/L2")
    for a in ASSETS:
        r = res[(a, h)]
        v = {k: np.mean(x) for k, x in r.items()}
        out.append(f"  {a:6s} {v['own book']:10.4f} {v['L2']:9.4f} {v['Huber']:9.4f} {v['L1']:9.4f}   | "
                   f"{v['Huber'] / v['L2']:7.3f} {v['L1'] / v['L2']:6.3f} {v['own book'] / v['L2']:7.3f}")
out.append("\nshare of seconds where the network mark is more than one half-spread away from the own USDT book")
for a in ASSETS:
    r = res[(a, "off")]
    out.append(f"  {a:6s} " + "  ".join(f"{k} {np.mean(x):.3f}" for k, x in r.items()))
text = "\n".join(out)
(cm.OUT / "robust_marks.txt").write_text(text + "\n", encoding="utf-8")
print(text)
