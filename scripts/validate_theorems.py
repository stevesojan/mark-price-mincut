"""Numerical checks of the theory on real data. Writes results/validate_theorems.txt.

Part 1 (min-cut certificate, Huber certificate, single-book law): 12 Tardis days, 30-book network, weights = median
  displayed touch depth in US dollars.
  a) single-book law: shock each book by -90% at 5 random seconds per day (real, noisy prices); the exact L1 mark of
     asset i moves iff i lies in S* = argmin_S [ w(dS) - 2 w_e 1(e in dS) ]  (S excluding USDT).
  b) bounds: random multi-book attacks with weight 0.95 x [(Delta/2) C_w(i) - R] never move the L1 mark by Delta;
     same for the Huber mark with its certificate (minus 1.5 K, K = (c/2) sum w sigma); structured cut attacks just
     below / above half of the minimum cut fail / succeed.
Part 2 (10 Oct 2025): certificates before the event (9 Oct volume; 1 Oct displayed depth) for pegged collateral
  assets, and the redemption-weight threshold: the L1 mark holds iff the redemption weight K exceeds the weight of the
  crashed books (lambda = K / w(star) > 1 when all books crash).
The duration theorem is checked in validate_duration.py.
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
rng = np.random.default_rng(7)
OUT = []


def l1_lp(G, y, w):
    n, E = G.shape[1], len(y)
    A = np.block([[G, -np.eye(E)], [-G, -np.eye(E)]])
    r = linprog(np.r_[np.zeros(n), w], A_ub=A, b_ub=np.r_[y, -y], bounds=[(None, None)] * n + [(0, None)] * E,
                method="highs")
    return r.x[:n], r.fun


def huber(G, y, w, sig=1e-4, c=1.345, iters=80):
    """minimise sum (w sig / c) rho_c(r / sig): tails = w|r| (IRLS)"""
    W = w.copy()                                                     # IRLS weight = w * psi(z)/z (common 1/(c sig) dropped)
    for _ in range(iters):
        phi = np.linalg.solve(G.T @ (G * W[:, None]) + np.eye(G.shape[1]) * 1e-18, (G * W[:, None]).T @ y)
        z = np.abs(y - G @ phi) / sig
        W = w * np.where(z <= c, 1.0, c / np.maximum(z, 1e-12))
    return phi


def ends(B1):
    return np.argmax(B1 > 0, 0), np.argmax(B1 < 0, 0)


def all_sets(N, root):
    others = [k for k in range(N) if k != root]
    for r_ in range(len(others) + 1):
        for sub in itertools.combinations(others, r_):
            S = np.zeros(N, bool)
            S[list(sub)] = True
            yield S


def cut_mask(S, b, q):
    return S[b] != S[q]


def mincut(B1, w, i, root):
    b, q = ends(B1)
    best = np.inf
    for S in all_sets(B1.shape[0], root):
        if S[i]:
            best = min(best, w[cut_mask(S, b, q)].sum())
    return best


# ============================================================================ Part 1
CRYPTO = ["BTC", "ETH", "SOL", "BNB", "XRP"]
STABLE = [("USDC", "USDT"), ("FDUSD", "USDT"), ("FDUSD", "USDC"), ("EUR", "USDT"), ("EUR", "USDC")]
PAIRS = (cm.PAIRS + [(c, "USDC") for c in CRYPTO] + [(c, "FDUSD") for c in CRYPTO] + [("BTC", "EUR"), ("ETH", "EUR")]
         + STABLE)
cx = cm.Complex(PAIRS)
G, B1, N, E = cx.G, cx.B1, cx.N, cx.E
bq, qq = ends(B1)
SETS = list(all_sets(N, 0))
CUTS = np.array([cut_mask(S, bq, qq) for S in SETS])                 # [set, edge]
SMAT = np.array(SETS)                                                # [set, node]
Delta, sig, c = 0.10, 1e-4, 1.345
agree = total = ties = 0
bound_fail_l1 = bound_fail_hub = bound_n = 0
struct = {"below": [0, 0], "above": [0, 0]}
for day in cm.DAYS[1:]:
    lb, la, bs, as_ = cm.quote_grid_pairs(day, PAIRS)
    lm = 0.5 * (lb + la)
    usd = np.array([np.exp(np.median(lm[:, cx.idx[(b, "USDT")]])) if b != "USDT" else 1.0 for b, q in PAIRS])
    w = np.median(0.5 * (bs + as_), 0) * usd
    w = np.maximum(w, 1e-6 * w.max())
    cutw = CUTS @ w                                                  # weight of every cut
    for t in rng.choice(86400, 5, replace=False):
        y = lm[t]
        phi0, _ = l1_lp(G, y, w)
        for e in range(E):
            y1 = y.copy()
            y1[e] += np.log(0.1)
            phi1, _ = l1_lp(G, y1, w)
            moved = np.abs(phi1 - phi0) > 0.01
            score = cutw - 2 * w[e] * CUTS[:, e]
            order = np.argsort(score)
            if score[order[1]] - score[order[0]] < 1e-9 * w.sum():
                ties += 1
                continue
            pred = SMAT[order[0]][1:]
            agree += int((pred == moved).sum())
            total += len(pred)
    # bound tests on one random second
    y = lm[rng.integers(86400)]
    phi0, R = l1_lp(G, y, w)
    phih0 = huber(G, y, w, sig, c)
    K = (c / 2) * (w * sig).sum()
    for i in range(1, N):
        Ci = mincut(B1, w, i, 0)
        B_l1 = Delta / 2 * Ci - R
        for kind, Bnd in [("l1", B_l1), ("hub", B_l1 - 1.5 * K)]:
            if Bnd <= 0:
                continue
            for _ in range(40):
                k = rng.integers(1, 7)
                es = rng.choice(E, k, replace=False)
                d = np.zeros(E)
                d[es] = rng.normal(size=k)
                d *= 0.95 * Bnd / (w * np.abs(d)).sum()
                if kind == "l1":
                    ph, _ = l1_lp(G, y + d, w)
                    bound_fail_l1 += int(abs(ph[i - 1] - phi0[i - 1]) >= Delta - 1e-9)
                else:
                    ph = huber(G, y + d, w, sig, c)
                    bound_fail_hub += int(abs(ph[i - 1] - phih0[i - 1]) >= Delta - 1e-9)
                bound_n += 1
        # structured: attack the min cut (star or best set) with weight fraction 0.45 / 0.55 of that cut
        scores = np.where(SMAT[:, i], cutw, np.inf)
        S = SMAT[int(np.argmin(scores))]
        ce = np.where(cut_mask(S, bq, qq))[0]
        sgn = np.where(S[bq[ce]], 1.0, -1.0)
        Wc = w[ce].sum()
        for key in ["below", "above"]:
            # heaviest cut edges first: largest attack strictly below half the cut, or smallest one above half
            d, acc = np.zeros(E), 0.0
            for e in ce[np.argsort(-w[ce])]:
                if key == "below" and acc + w[e] >= 0.5 * Wc:
                    continue
                d[e] = Delta * 1.02 * sgn[list(ce).index(e)]
                acc += w[e]
                if key == "above" and acc > 0.5 * Wc:
                    break
            if acc == 0:
                continue
            got = acc / Wc
            ph, _ = l1_lp(G, y + d, w)
            mv = abs(ph[i - 1] - phi0[i - 1]) >= Delta * 0.99
            struct[key][0] += int(mv == (got > 0.5))
            struct[key][1] += 1
    print(day, "done", flush=True)
OUT.append("PART 1  (12 days, 30 books, weights = displayed touch depth in USD, real noisy prices)")
OUT.append(f"  single-book law (exact LP, -90% shock): prediction matches {agree}/{total} asset-level outcomes "
           f"({agree / total:.4%}); near-tie cases skipped: {ties}")
OUT.append(f"  Min-cut bound: random attacks at 95% of the bound that moved an L1 mark by Delta=10%: {bound_fail_l1}")
OUT.append(f"  Huber certificate: same for the Huber mark: {bound_fail_hub}   (total random attacks {bound_n})")
OUT.append(f"  structured cut attacks: outcome matches 'moves iff attacked share of the cut > 1/2' in "
           f"{struct['below'][0]}/{struct['below'][1]} (aimed below half) and {struct['above'][0]}/{struct['above'][1]} (aimed above half)")


# ============================================================================ Part 2
BK, PP, NN = ev.BOOKS, ev.PAIRS, ev.NODES
B1v = ev.B1
bv, qv = ends(B1v)
Pd9, vol9 = ev.grid("2025-10-09", 0, 86400)
wv = ev.to_usd(vol9, Pd9)
OUT.append("\nPART 2  10 Oct 2025")
OUT.append("  a) ex-ante certificate C_w(asset, underlying) = min cut separating a pegged asset from its underlying")
under = {"USDC": "USDT", "FDUSD": "USDT", "USDE": "USDT", "WBETH": "ETH", "BNSOL": "SOL"}
snap = cm.DATA / "snap_20251001"


def snap_depth(sym):
    """median over snapshots of USD bid depth in the 25 visible levels, and per-bp depth x 100 (to 1%)"""
    f = snap / f"{sym}.csv.gz"
    try:
        df = pl.read_csv(f, infer_schema_length=0, truncate_ragged_lines=True, ignore_errors=True)
    except Exception:
        return np.nan, np.nan
    bp = [f"bids[{k}].price" for k in range(25)]
    ba = [f"bids[{k}].amount" for k in range(25)]
    X = df.select([pl.col(c).cast(pl.Float64, strict=False) for c in bp + ba]).drop_nulls().to_numpy()
    P, A = X[:, :25], X[:, 25:]
    vis = (P * A).sum(1)
    span = np.log(P[:, 0] / P[:, -1]) * 1e4
    q = sym[-4:] if sym.endswith(("USDT", "USDC")) else sym[-3:]
    conv = {"USDT": 1.0, "USDC": 1.0, "ETH": np.exp(np.nanmedian(Pd9[:, BK.index("ETHUSDT")])),
            "SOL": np.exp(np.nanmedian(Pd9[:, BK.index("SOLUSDT")]))}.get(q, 1.0)
    return np.median(vis) * conv, np.median(vis / np.maximum(span, 1e-6)) * 100 * conv


for a, u in under.items():
    i, j = NN.index(a), NN.index(u)
    best = np.inf
    for S in all_sets(len(NN), j):
        if S[i]:
            best = min(best, wv[cut_mask(S, bv, qv)].sum())
    stb = [BK[e] for e in range(len(BK)) if bv[e] == i or qv[e] == i]
    dep = {s: snap_depth(s) for s in stb if (snap / f"{s}.csv.gz").exists()}
    vis = sum(v[0] for v in dep.values())
    ext = sum(v[1] for v in dep.values())
    cover = f"{len(dep)}/{len(stb)} books"
    OUT.append(f"     {a:5s} vs {u:4s}: 9 Oct volume cut {best / 1e6:9.1f}M | 1 Oct visible bid depth of its books "
               f"{vis / 1e6:7.2f}M, per-bp x100 {ext / 1e6:8.2f}M ({cover})")
OUT.append("     depegged on 10 Oct: USDE, WBETH, BNSOL; held: USDC, FDUSD")

lo, hi = 21 * 3600, int(22.5 * 3600)
Pe, _ = ev.grid("2025-10-10", lo, hi)
rate = {"WBETH": np.nanmedian(Pd9[:, BK.index("WBETHETH")]), "BNSOL": np.nanmedian(Pd9[:, BK.index("BNSOLSOL")])}
fund = [("WBETH", "ETH", rate["WBETH"]), ("BNSOL", "SOL", rate["BNSOL"]), ("USDE", "USDT", 0.0)]
Gv = ev.G
OUT.append("  b) redemption-weight threshold (exact LP L1 mark, 10-s steps): worst deviation from fundamental / seconds"
           " more than 10% below; prediction: holds iff kappa = K / w(star) > 1 while all the asset's books are down")
for kappa in [0.5, 0.8, 0.95, 1.05, 1.25, 2.0]:
    Gf = np.r_[Gv, np.zeros((3, Gv.shape[1]))]
    wf = np.r_[wv, np.zeros(3)]
    for k, (a, q, _) in enumerate(fund):
        Gf[len(BK) + k, NN.index(a) - 1] = 1.0
        if q != "USDT":
            Gf[len(BK) + k, NN.index(q) - 1] = -1.0
        st = (bv == NN.index(a)) | (qv == NN.index(a))
        wf[len(BK) + k] = kappa * wv[st].sum()
    yc = np.array([r for _, _, r in fund])
    dev = {a: [] for a, _, _ in fund}
    for t in range(0, hi - lo, 10):
        ph, _ = l1_lp(Gf, np.r_[Pe[t], yc], wf)
        for a, q, r in fund:
            fv = r + (Pe[t, BK.index(q + "USDT")] if q != "USDT" else 0.0)
            dev[a].append(ph[NN.index(a) - 1] - fv)
    OUT.append(f"     kappa {kappa:4.2f}: " + " | ".join(
        f"{a} worst {np.exp(min(v)) - 1:+.0%}, {10 * int((np.array(v) < np.log(0.9)).sum())}s" for a, v in dev.items()))
text = "\n".join(OUT)
(cm.OUT / "validate_theorems.txt").write_text(text + "\n", encoding="utf-8")
print(text)
