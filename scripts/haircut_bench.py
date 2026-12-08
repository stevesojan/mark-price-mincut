"""Depth haircuts and benchmark marks. Writes results/haircut_bench.txt and three tables of rows (pickle).

12 Tardis days, 30-book network, one-second grid.
Depth density of book e (Cont-Kukanov-Stoikov depth, dollars per unit log price) = touch depth in dollars / spread (log).
  calm   = median over the day
  stress = median over the day's most volatile 30 minutes (BTC/USDT realised variance)
Haircut = 1 - stress / calm.

Marks of 8 assets (in USDT) compared:
  single book          : the asset's USDT book
  VW mean (1-hop)      : depth-weighted mean of the asset's implied values through each of its books
  weighted median 1-hop: liquidity-weighted median of the same implied values
  L2 network (Kalman)  : least squares on the network with maximum-likelihood precision weights (the Gaussian
                         state-space update; called the precision-weighted network mark in the paper)
  L1 network           : least absolute deviations, weights = calm depth density
  Huber network        : tails weighted by calm depth density, core scale = noise standard deviation
Attack cost to move a mark by 1% (dollars), with the mark's weights fixed from calm data and the attack paid either at
calm or at stressed depth. Linear marks: cheapest single book. Median: cheapest weight majority of implied values.
L1/Huber: cheapest weight majority of some cut (majority-rule lemma; the min-cut certificate gives the lower bound).
Precision: mean squared error of the mark vs the asset's USDT-book mid 10 s / 60 s later.
"""
import itertools
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as cm  # noqa: E402
CRYPTO = ["BTC", "ETH", "SOL", "BNB", "XRP"]
STABLE = [("USDC", "USDT"), ("FDUSD", "USDT"), ("FDUSD", "USDC"), ("EUR", "USDT"), ("EUR", "USDC")]
PAIRS = (cm.PAIRS + [(c, "USDC") for c in CRYPTO] + [(c, "FDUSD") for c in CRYPTO] + [("BTC", "EUR"), ("ETH", "EUR")]
         + STABLE)
cx = cm.Complex(PAIRS)
G, B1, N, E = cx.G, cx.B1, cx.N, cx.E
bq, qq = np.argmax(B1 > 0, 0), np.argmax(B1 < 0, 0)
ASSETS = [a for a in cx.nodes if a != "USDT"]
USDT_BOOK = {a: cx.idx[(a, "USDT")] for a in ASSETS}
DELTA = 0.01
SETS = []
for r in range(N):
    for sub in itertools.combinations(range(1, N), r):
        S = np.zeros(N, bool)
        S[list(sub)] = True
        SETS.append(S)
SETS = np.array(SETS)
CUTS = np.array([S[bq] != S[qq] for S in SETS])


def group(e):
    b, q = PAIRS[e]
    if (b, q) in STABLE:
        return "stable/fiat"
    if q == "USDT":
        return "crypto/USDT"
    if q in ("USDC", "FDUSD", "EUR"):
        return "crypto/other stable"
    return "crypto cross"


def majority_cost(w, kappa, edges):
    """cheapest subset A of edges (cost kappa) with w(A) > w(edges)/2  (0/1 knapsack via MILP)"""
    if len(edges) == 0:
        return np.inf
    ww, kk = w[edges], kappa[edges]
    half = ww.sum() / 2
    if len(edges) <= 14:
        best = np.inf
        for r in range(1, len(edges) + 1):
            for comb in itertools.combinations(range(len(edges)), r):
                c = list(comb)
                if ww[c].sum() > half * (1 + 1e-9):
                    best = min(best, kk[c].sum())
        return best
    res = milp(kk, constraints=LinearConstraint(ww[None, :], lb=half * (1 + 1e-9), ub=np.inf),
               integrality=np.ones(len(edges)), bounds=Bounds(0, 1))
    return res.fun if res.success else np.inf


def star_implied_edges(i):
    """for each book e touching asset i: (e, leg) where leg = the other asset's USDT book (or None if it is USDT)"""
    out = []
    for e in range(E):
        if bq[e] == i or qq[e] == i:
            j = qq[e] if bq[e] == i else bq[e]
            leg = None if cx.nodes[j] == "USDT" else USDT_BOOK[cx.nodes[j]]
            out.append((e, leg, 1.0 if bq[e] == i else -1.0))
    return out


def attack_costs(i, w_calm_net, w_ml, kappa):
    """USD to move asset i's mark by DELTA, for each estimator; weights from calm data, costs = kappa"""
    res = {"single book": kappa[USDT_BOOK[cx.nodes[i]]] * DELTA}
    st = star_implied_edges(i)
    a = np.array([w_calm_net[e] for e, _, _ in st])
    a = a / a.sum()
    # VW mean: implied_i via e = sgn*y_e + y_leg ; derivative wrt y_e = a*sgn, wrt y_leg = a
    sens = np.zeros(E)
    for (e, leg, s), ak in zip(st, a):
        sens[e] += ak * s
        if leg is not None:
            sens[leg] += ak
    nz = np.abs(sens) > 1e-12
    res["VW mean (1-hop)"] = DELTA * np.min(kappa[nz] / np.abs(sens[nz]))
    # weighted median: move implied values carrying > half of the weight; moving implied value k costs
    # min(kappa[e], kappa[leg]) (a leg shared by several implied values is moved once: legs are distinct here)
    cost_k = np.array([min(kappa[e], kappa[leg]) if leg is not None else kappa[e] for e, leg, _ in st])
    best = np.inf
    for r in range(1, len(st) + 1):
        for comb in itertools.combinations(range(len(st)), r):
            c = list(comb)
            if a[c].sum() > 0.5 * (1 + 1e-9):
                best = min(best, cost_k[c].sum())
    res["weighted median (1-hop)"] = best * DELTA
    # L2 network with ML weights: linear influence
    infl = np.linalg.solve(G.T @ (G * w_ml[:, None]), (G * w_ml[:, None]).T)[i - 1]
    nz = np.abs(infl) > 1e-12
    res["L2 network (Kalman)"] = DELTA * np.min(kappa[nz] / np.abs(infl[nz]))
    # L1 / Huber network, weights = calm depth density: cheapest weight-majority of a cut separating i from USDT
    best = np.inf
    for S, cut in zip(SETS, CUTS):
        if S[i]:
            best = min(best, majority_cost(w_calm_net, kappa, np.where(cut)[0]))
    res["L1 / Huber network"] = best * DELTA
    lb_cut = min(w_calm_net[cut].sum() for S, cut in zip(SETS, CUTS) if S[i])
    res["_theorem lower bound"] = DELTA / 2 * lb_cut * np.min(kappa / w_calm_net)
    return res


def batched_fit(y, W0, kind, sig=None, c=1.345, iters=25):
    T, n = len(y), G.shape[1]
    out = np.empty((T, n))
    for s in range(0, T, 6000):
        yy = y[s:s + 6000]
        W = np.broadcast_to(W0, yy.shape).copy()
        for _ in range(iters if kind != "L2" else 1):
            A = np.einsum("te,ei,ej->tij", W, G, G) + np.eye(n) * 1e-20
            b = np.einsum("te,ei,te->ti", W, G, yy)
            phi = np.linalg.solve(A, b[..., None])[..., 0]
            if kind == "L2":
                break
            r = np.abs(yy - phi @ G.T)
            if kind == "L1":
                W = W0 / np.maximum(r, 1e-7)
            else:                                                     # Huber, tails w, core scale sig
                z = r / sig
                W = (W0 / sig) * np.where(z <= c, 1.0, c / np.maximum(z, 1e-12))
        out[s:s + 6000] = phi
    return out


rows_h, rows_c, rows_p = [], [], []
prev = None
for d_i, day in enumerate(cm.DAYS):
    lb, la, bs, as_ = cm.quote_grid_pairs(day, PAIRS)
    lm = 0.5 * (lb + la)
    spread = np.maximum(la - lb, 1e-7)
    usd = np.stack([np.exp(lm[:, USDT_BOOK[b]]) if b != "USDT" else np.ones(len(lm)) for b, q in PAIRS], 1)
    dens = 0.5 * (bs + as_) * usd / spread
    r = np.diff(lm[:, cx.idx[("BTC", "USDT")]]) ** 2
    rv = np.convolve(r, np.ones(1800), "valid")
    t0 = int(np.argmax(rv))
    k_calm = np.median(dens, 0)
    k_str = np.median(dens[t0:t0 + 1800], 0)
    for e in range(E):
        rows_h.append(dict(day=day, book=f"{PAIRS[e][0]}/{PAIRS[e][1]}", group=group(e), calm=k_calm[e], stress=k_str[e]))
    if prev is not None:
        w_ml = cx.fit_precisions(prev)
        for i in range(1, N):
            cc = attack_costs(i, k_calm, w_ml, k_calm)
            cs = attack_costs(i, k_calm, w_ml, k_str)
            cd = attack_costs(i, k_str, w_ml, k_str)                  # stress-designed weights, stressed attack
            for k in cc:
                rows_c.append(dict(day=day, asset=cx.nodes[i], mark=k, calm=cc[k], stress=cs[k],
                                   stress_designed=cd[k]))
        # precision (every 2nd second)
        y = lm[::2]
        sig = np.sqrt(1 / w_ml)
        marks = {"L2 network (Kalman)": batched_fit(y, w_ml, "L2"),
                 "L1 network": batched_fit(y, k_calm, "L1"),
                 "Huber network": batched_fit(y, k_calm, "Huber", sig=sig)}
        for i in range(1, N):
            a = cx.nodes[i]
            e0 = USDT_BOOK[a]
            st = star_implied_edges(i)
            imp = np.stack([s * y[:, e] + (y[:, leg] if leg is not None else 0.0) for e, leg, s in st], 1)
            wts = np.array([k_calm[e] for e, _, _ in st])
            vw = imp @ (wts / wts.sum())
            order = np.argsort(imp, 1)
            cw = np.cumsum(wts[order], 1)
            med = np.take_along_axis(imp, order, 1)[np.arange(len(imp)), np.argmax(cw >= wts.sum() / 2, 1)]
            cand = {"single book": y[:, e0], "VW mean (1-hop)": vw, "weighted median (1-hop)": med}
            cand.update({k: v[:, i - 1] for k, v in marks.items()})
            for h in (10, 60):
                tgt = lm[::2, e0][h // 2:]
                n = len(tgt)
                for k, v in cand.items():
                    rows_p.append(dict(day=day, asset=a, h=h, mark=k, mse=np.mean((1e4 * (v[:n] - tgt)) ** 2)))
        print(day, "done", flush=True)
    prev = lm

import pandas as pd  # noqa: E402

H, Cst, Pr = pd.DataFrame(rows_h), pd.DataFrame(rows_c), pd.DataFrame(rows_p)
for nm, df in [("haircut_rows.pkl", H), ("attackcost_rows.pkl", Cst), ("precision_rows.pkl", Pr)]:
    df.to_pickle(cm.OUT / nm)
out = ["HAIRCUT CHECK + BENCHMARKS (12 walk-forward days, 30 books; depth density = touch USD / spread)"]
H["haircut"] = 1 - H.stress / H.calm
out.append("\n1) Measured haircuts (depth lost in the day's most volatile 30 min): median [10th, 90th pct] by book group")
for g, x in H.groupby("group"):
    out.append(f"   {g:20s} {x.haircut.median():6.0%}  [{x.haircut.quantile(.1):6.0%}, {x.haircut.quantile(.9):6.0%}]")
rho = H.groupby("day").apply(lambda x: np.corrcoef(np.log(x.calm), x.haircut)[0, 1]).mean()
out.append(f"   corr(log calm depth, haircut) averaged over days: {rho:+.2f}  (negative = thin books lose more)")
marks = ["single book", "VW mean (1-hop)", "weighted median (1-hop)", "L2 network (Kalman)", "L1 / Huber network"]
out.append("\n2) Cost (USD, median over 12 days) to move each asset's mark by 1%: calm | stressed attack (weights from calm)")
out.append("   asset   " + " | ".join(f"{m[:22]:>22s}" for m in marks))
for a in ASSETS:
    x = Cst[Cst.asset == a].groupby("mark")[["calm", "stress"]].median()
    out.append(f"   {a:6s}  " + " | ".join(f"{x.loc[m, 'calm'] / 1e6:9.2f}M/{x.loc[m, 'stress'] / 1e6:8.2f}M" for m in marks))
x = Cst.pivot_table(index=["day", "asset"], columns="mark", values="stress")
y_ = Cst.pivot_table(index=["day", "asset"], columns="mark", values="calm")
out.append("   L1/Huber cost / best benchmark cost (median over asset-days): calm "
           f"{np.median(y_['L1 / Huber network'] / y_[marks[:4]].max(1)):.2f}x, stressed {np.median(x['L1 / Huber network'] / x[marks[:4]].max(1)):.2f}x")
out.append("   L1/Huber is the most expensive mark to move in "
           f"{int((y_['L1 / Huber network'] >= y_[marks[:4]].max(1) * 0.999).sum())}/{len(y_)} asset-days (calm), "
           f"{int((x['L1 / Huber network'] >= x[marks[:4]].max(1) * 0.999).sum())}/{len(x)} (stressed)")
ratio = (Cst[Cst.mark == "L1 / Huber network"].stress / Cst[Cst.mark == "L1 / Huber network"].calm)
out.append(f"   published (calm) certificate overstates the stressed cost by: median {1 / ratio.median():.2f}x "
           f"[10th-90th pct {1 / ratio.quantile(.9):.2f}x - {1 / ratio.quantile(.1):.2f}x]")
lbv = Cst[Cst.mark == "_theorem lower bound"].set_index(["day", "asset"])
l1v = Cst[Cst.mark == "L1 / Huber network"].set_index(["day", "asset"])
out.append(f"   Min-cut lower bound <= exact cheapest cut attack in {(lbv.stress <= l1v.stress * (1 + 1e-9)).sum()}/{len(lbv)} "
           f"stressed cases and {(lbv.calm <= l1v.calm * (1 + 1e-9)).sum()}/{len(lbv)} calm cases")
sd = Cst[Cst.mark == "L1 / Huber network"]
out.append(f"   stress-designed weights (re-weighted by stressed depth) vs calm weights, stressed attack: median "
           f"{np.median(sd.stress_designed / sd.stress):.2f}x the cost")
from scipy.stats import spearmanr  # noqa: E402
sp = [spearmanr(g.calm, g.stress).correlation for _, g in Cst[Cst.mark == "L1 / Huber network"].groupby("day")]
out.append(f"   rank stability of assets' certificates, calm vs stressed (Spearman, mean over days): {np.mean(sp):.2f}")
out.append("\n3) Precision in normal times: MSE (bp^2) vs the USDT-book mid h s later, mean over days; ratio to single book")
for h in (10, 60):
    t = Pr[Pr.h == h].groupby(["asset", "mark"]).mse.mean().unstack()
    out.append(f"   h={h}s  " + " | ".join(f"{m[:18]:>18s}" for m in t.columns))
    for a in ASSETS:
        out.append(f"   {a:6s} " + " | ".join(f"{t.loc[a, m] / t.loc[a, 'single book']:18.3f}" for m in t.columns))
text = "\n".join(out)
(cm.OUT / "haircut_bench.txt").write_text(text + "\n", encoding="utf-8")
print(text)
