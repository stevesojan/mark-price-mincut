"""Depth-weighted Huber marks: manipulation cost vs fault response over the threshold. Writes results/huber_tradeoff.txt.

Network: 30 books, weights = calm depth density kappa (touch dollars / spread), arbitrage-free honest prices (R = 0).
Huber loss on log-price residual r with threshold theta:  rho(r) = r^2/(2 theta) if |r| <= theta, |r| - theta/2 else.
Marks: depth-weighted linear (least squares), L1, Huber with theta in {0.25%, 1%, 2%, 4%}.
(1) dollars to move each asset's mark by Delta (1% and 5%): linear exact; L1 exact cheapest cut majority;
    Huber = cheapest attack found over three families (single-book pushes, pushes of a whole cut, pushes of a weight
    majority of a cut), i.e. an upper bound, next to the lower bound of the Huber certificate.
(2) fault response: -90% glitch in each of the asset's books with share s < 1/2 of its books' weight; the one-asset
    theorem bounds the Huber response by theta * s / (1 - s).
"""
import itertools
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as cm  # noqa: E402
CRYPTO = ["BTC", "ETH", "SOL", "BNB", "XRP"]
STABLE = [("USDC", "USDT"), ("FDUSD", "USDT"), ("FDUSD", "USDC"), ("EUR", "USDT"), ("EUR", "USDC")]
PAIRS = (cm.PAIRS + [(c, "USDC") for c in CRYPTO] + [(c, "FDUSD") for c in CRYPTO] + [("BTC", "EUR"), ("ETH", "EUR")]
         + STABLE)
cx = cm.Complex(PAIRS)
G, B1, N, E = cx.G, cx.B1, cx.N, cx.E
bq, qq = np.argmax(B1 > 0, 0), np.argmax(B1 < 0, 0)
THETAS = [0.0025, 0.01, 0.02, 0.04]
DELTAS = [0.01, 0.05]
DAYS = cm.DAYS[1::2]                                                  # 6 days: Jan, Mar, May, Jul, Sep, Nov 2026
SETS = []
for r in range(N):
    for sub in itertools.combinations(range(1, N), r):
        S = np.zeros(N, bool)
        S[list(sub)] = True
        SETS.append(S)


def huber(y, w, theta, iters=200, x0=None):
    n = G.shape[1]
    W = w / theta
    phi = np.zeros(n) if x0 is None else x0.copy()
    for k in range(iters):
        phi_new = np.linalg.solve(G.T @ (G * W[:, None]) + np.eye(n) * 1e-12 * W.max(), (G * W[:, None]).T @ y)
        r = np.abs(y - G @ phi_new)
        W = w * np.minimum(1 / theta, 1 / np.maximum(r, 1e-12))
        if np.max(np.abs(phi_new - phi)) < 1e-11:
            phi = phi_new
            break
        phi = phi_new
    return phi


def l1(y, w):
    n = G.shape[1]
    A = np.block([[G, -np.eye(E)], [-G, -np.eye(E)]])
    return linprog(np.r_[np.zeros(n), w], A_ub=A, b_ub=np.r_[y, -y], bounds=[(None, None)] * n + [(0, None)] * E,
                   method="highs").x[:n]


def min_push(fun_shift, delta, xmax=5.0):
    """smallest push size x in (0, xmax] with fun_shift(x) >= delta (bisection; inf if not reachable)"""
    if fun_shift(xmax) < delta:
        return np.inf
    lo, hi = 0.0, xmax
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if fun_shift(mid) >= delta:
            hi = mid
        else:
            lo = mid
    return hi


rows_cost, rows_glitch = [], []
for day in DAYS:
    lb, la, bs, as_ = cm.quote_grid_pairs(day, PAIRS)
    lm = 0.5 * (lb + la)
    spread = np.maximum(la - lb, 1e-7)
    usd = np.stack([np.exp(lm[:, cx.idx[(b, "USDT")]]) if b != "USDT" else np.ones(len(lm)) for b, q in PAIRS], 1)
    kap = np.median(0.5 * (bs + as_) * usd / spread, 0)
    y0 = G @ np.linalg.lstsq(G, np.median(lm, 0), rcond=None)[0]
    phi0 = np.linalg.lstsq(G, y0, rcond=None)[0]
    infl = np.linalg.solve(G.T @ (G * kap[:, None]), (G * kap[:, None]).T)
    for i in range(1, N):
        k = i - 1
        star = np.where((bq == i) | (qq == i))[0]
        sgn_star = np.where(bq[star] == i, 1.0, -1.0)
        Wstar = kap[star].sum()
        cuts = []
        for S in SETS:
            if S[i]:
                ce = np.where(S[bq] != S[qq])[0]
                cuts.append((kap[ce].sum(), ce, np.where(S[bq[ce]], 1.0, -1.0)))
        cuts.sort(key=lambda z: z[0])
        cuts = cuts[:15]
        Cmin = cuts[0][0]
        for delta in DELTAS:
            # linear: exact
            nz = np.abs(infl[k]) > 1e-12
            lin_cost = delta * np.min(kap[nz] / np.abs(infl[k][nz]))
            # L1: exact cheapest cut-majority (consistent data)
            best_l1 = np.inf
            for Wc, ce, sg in cuts:
                ww = kap[ce]
                for rr in range(1, min(len(ce), 12) + 1):
                    for comb in itertools.combinations(range(len(ce)), rr):
                        c = list(comb)
                        if ww[c].sum() > Wc / 2 * (1 + 1e-9):
                            best_l1 = min(best_l1, ww[c].sum() * delta)
            rows_cost.append(dict(day=day, asset=cx.nodes[i], delta=delta, mark="linear (depth)", cost=lin_cost))
            rows_cost.append(dict(day=day, asset=cx.nodes[i], delta=delta, mark="L1 (depth)", cost=best_l1))
            for theta in THETAS:
                shift = lambda d: huber(y0 + d, kap, theta)[k] - phi0[k]
                best, fam = np.inf, ""
                for e in range(E):                                    # single-book pushes
                    s = np.sign(infl[k][e])
                    if s == 0:
                        continue
                    dv = np.zeros(E)
                    dv[e] = s
                    x = min_push(lambda xx: shift(dv * xx), delta)
                    if kap[e] * x < best:
                        best, fam = kap[e] * x, "single book"
                for Wc, ce, sg in cuts[:8]:                           # cut pushes: all edges / cheapest majority
                    dv = np.zeros(E)
                    dv[ce] = sg
                    x = min_push(lambda xx: shift(dv * xx), delta)
                    if Wc * x < best:
                        best, fam = Wc * x, "whole cut"
                    order = ce[np.argsort(-kap[ce])]
                    acc, sel = 0.0, []
                    for e in order:
                        sel.append(e)
                        acc += kap[e]
                        if acc > Wc / 2:
                            break
                    dv = np.zeros(E)
                    dv[sel] = sg[[list(ce).index(e) for e in sel]]
                    x = min_push(lambda xx: shift(dv * xx), delta)
                    if acc * x < best:
                        best, fam = acc * x, "cut majority"
                lower = max(0.0, delta / 2 * Cmin - 1.5 * theta / 2 * kap.sum())
                rows_cost.append(dict(day=day, asset=cx.nodes[i], delta=delta, mark=f"Huber {theta:.2%}", cost=best,
                                      family=fam, lower=lower))
        # fault response: -90% glitch in each star book
        base = {th: huber(y0, kap, th)[k] for th in THETAS}
        lin0 = (infl @ y0)[k]
        for j, e in enumerate(star):
            s = kap[e] / Wstar
            y1 = y0.copy()
            y1[e] += np.log(0.1)
            r = dict(day=day, asset=cx.nodes[i], book=f"{PAIRS[e][0]}/{PAIRS[e][1]}", share=s,
                     linear=np.exp((infl @ y1)[k] - lin0) - 1, l1=np.exp(l1(y1, kap)[k] - phi0[k]) - 1)
            for th in THETAS:
                r[f"huber {th:.2%}"] = np.exp(huber(y1, kap, th)[k] - base[th]) - 1
                r[f"bound {th:.2%}"] = th * s / (1 - s) if s < 0.5 else np.nan
            rows_glitch.append(r)
    print(day, "done", flush=True)

import pandas as pd  # noqa: E402

Cd, Gd = pd.DataFrame(rows_cost), pd.DataFrame(rows_glitch)
Cd.to_pickle(cm.OUT / "huber_cost_rows.pkl")
Gd.to_pickle(cm.OUT / "huber_glitch_rows.pkl")
out = ["DEPTH-WEIGHTED HUBER TRADE-OFF (6 days, 8 assets, 30 books, consistent honest prices)"]
for delta in DELTAS:
    t = Cd[Cd.delta == delta].pivot_table(index=["day", "asset"], columns="mark", values="cost")
    rel = t.div(t["linear (depth)"], axis=0)
    out.append(f"\nCost to move a mark by {delta:.0%}, relative to the depth-weighted linear mark (median [min, max] over asset-days)")
    for m in t.columns:
        out.append(f"   {m:16s} {rel[m].median():6.2f}  [{rel[m].min():5.2f}, {rel[m].max():5.2f}]")
lo = Cd[Cd.mark.str.startswith("Huber")]
out.append(f"   Huber-certificate lower bound <= Huber attack found: {(lo.lower <= lo.cost * (1 + 1e-6)).sum()}/{len(lo)}")
out.append("\nFault response to a -90% glitch in one book with star share s < 1/2 (median and max |move| over book-asset-days)")
g = Gd[Gd.share < 0.5]
for m in ["linear", "l1"] + [f"huber {th:.2%}" for th in THETAS]:
    out.append(f"   {m:12s} median {g[m].abs().median():8.3%}   max {g[m].abs().max():8.3%}")
for th in THETAS:
    ok = (g[f"huber {th:.2%}"].abs() <= g[f"bound {th:.2%}"] * (1 + 1e-3) + 1e-9).mean()
    out.append(f"   Huber {th:.2%}: |move| <= theta*s/(1-s) in {ok:.1%} of cases")
text = "\n".join(out)
(cm.OUT / "huber_tradeoff.txt").write_text(text + "\n", encoding="utf-8")
print(text)
