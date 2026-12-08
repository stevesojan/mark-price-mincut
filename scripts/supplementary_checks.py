"""Further numbers quoted in the paper. Writes results/supplementary_checks.txt.

A. 9 Oct 2025 exact-LP single-book check (ETH, SOL, WBETH, BNSOL): book weight / min-cut weight, mark move.
B. 10 Oct 2025 crash-window dollar volumes; minutes below -10%; unrounded worst deviation at redemption multiple 1.05.
C. Attack-cost table: one-hop weighted mean vs depth-weighted linear network mark (count, largest excess).
D. Huber certificate lower bound: how many of the 384 cases are positive.
E. Identity of the worst linear glitch case (155%).
F. Normal times: largest residual of the depth-weighted linear mark (is Huber at theta = 1% identical to it?).
Needs the outputs of huber_tradeoff.py and haircut_bench.py.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from scipy.optimize import linprog

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as cm  # noqa: E402
import event_network as ev  # noqa: E402
OUT = cm.OUT
lines = []

# ---------------- A
BK, PP, NN, G, B1 = ev.BOOKS, ev.PAIRS, ev.NODES, ev.G, ev.B1
vol = np.zeros(len(BK))
lp = np.zeros(len(BK))
for e, s in enumerate(BK):
    df = ev.load(s, "2025-10-09")
    vol[e] = (df["price"] * df["qty"]).sum()
    lp[e] = np.log(df["price"].median())
usd = {"USDT": 1, "USDC": 1, "FDUSD": 1, **{c: np.exp(lp[BK.index(c + "USDT")]) for c in ["BTC", "ETH", "SOL", "BNB"]}}
w = np.array([vol[e] * usd[PP[e][1]] for e in range(len(BK))])
phi0 = np.linalg.lstsq(G, lp, rcond=None)[0]
y0 = G @ phi0
lines.append("A. 9 Oct 2025, exact-LP L1 mark (volume weights), -90% crash of the asset's USDT book")
for a in ["ETH", "SOL", "WBETH", "BNSOL"]:
    e, k = BK.index(a + "USDT"), NN.index(a) - 1
    y = y0.copy()
    y[e] += np.log(0.1)
    ph = ev.l1_mark(y, w)
    mc, _ = ev.mincut(NN.index(a), w)
    lines.append(f"   {a:6s} book weight / min-cut weight = {w[e] / mc:.4f}; L1 mark move = {np.exp(ph[k] - phi0[k]) - 1:+.6%}")

# ---------------- B
lo, hi = 21 * 3600, int(22.5 * 3600)
eth = ev.load("ETHUSDT", "2025-10-10").filter((pl.col("sec") >= lo) & (pl.col("sec") < hi))["price"].median()
sol = ev.load("SOLUSDT", "2025-10-10").filter((pl.col("sec") >= lo) & (pl.col("sec") < hi))["price"].median()
conv = {"USDT": 1.0, "USDC": 1.0, "ETH": eth, "SOL": sol}
lines.append("\nB. 10 Oct 2025 21:00-22:30 UTC: traded volume in USD")
for s, q in [("USDEUSDT", "USDT"), ("USDEUSDC", "USDC"), ("WBETHUSDT", "USDT"), ("WBETHETH", "ETH"), ("BNSOLUSDT", "USDT"),
             ("BNSOLSOL", "SOL")]:
    df = ev.load(s, "2025-10-10").filter((pl.col("sec") >= lo) & (pl.col("sec") < hi))
    lines.append(f"   {s:10s} ${float((df['price'] * df['qty']).sum()) * conv[q] / 1e6:8.1f}M")
Pd9, vol9 = ev.grid("2025-10-09", 0, 86400)
wv = ev.to_usd(vol9, Pd9)
Pe, _ = ev.grid("2025-10-10", lo, hi)
bq, qq = np.argmax(B1 > 0, 0), np.argmax(B1 < 0, 0)
rate = {"WBETH": np.nanmedian(Pd9[:, BK.index("WBETHETH")]), "BNSOL": np.nanmedian(Pd9[:, BK.index("BNSOLSOL")])}
fund = [("WBETH", "ETH", rate["WBETH"]), ("BNSOL", "SOL", rate["BNSOL"]), ("USDE", "USDT", 0.0)]


def marks_with(lam):
    Gf = np.r_[G, np.zeros((3, G.shape[1]))]
    wf = np.r_[wv, np.zeros(3)]
    for k, (a, q, _) in enumerate(fund):
        Gf[len(BK) + k, NN.index(a) - 1] = 1.0
        if q != "USDT":
            Gf[len(BK) + k, NN.index(q) - 1] = -1.0
        wf[len(BK) + k] = lam * wv[(bq == NN.index(a)) | (qq == NN.index(a))].sum()
    dev = {a: [] for a, _, _ in fund}
    own = {a: [] for a, _, _ in fund}
    for t in range(0, hi - lo, 10):
        y = Pe[t]
        n, Ee = Gf.shape[1], Gf.shape[0]
        A = np.block([[Gf, -np.eye(Ee)], [-Gf, -np.eye(Ee)]])
        yy = np.r_[y, [r for _, _, r in fund]]
        ph = linprog(np.r_[np.zeros(n), wf], A_ub=A, b_ub=np.r_[yy, -yy], bounds=[(None, None)] * n + [(0, None)] * Ee,
                     method="highs").x[:n]
        for a, q, r in fund:
            fv = r + (y[BK.index(q + "USDT")] if q != "USDT" else 0.0)
            dev[a].append(ph[NN.index(a) - 1] - fv)
            own[a].append(y[BK.index(a + "USDT")] - fv)
    return dev, own


dev105, own = marks_with(1.05)
lines.append("   redemption multiple 1.05: worst deviation of the L1 mark from fundamental (unrounded)")
for a in dev105:
    lines.append(f"     {a:6s} worst {np.exp(min(dev105[a])) - 1:+.3%}; own USDT book: minutes more than 10% below fundamental "
                 f"{10 * int((np.array(own[a]) < np.log(0.9)).sum()) / 60:.1f}")

# ---------------- C
hc = pd.read_pickle(OUT / "huber_cost_rows.pkl")
ac = pd.read_pickle(OUT / "attackcost_rows.pkl")
days = sorted(hc.day.unique())
mean = ac[(ac.mark == "VW mean (1-hop)") & ac.day.isin(days)].set_index(["day", "asset"]).calm
lin = hc[(hc.delta == 0.01) & (hc.mark == "linear (depth)")].set_index(["day", "asset"]).cost
r = (mean / lin).dropna()
lines.append(f"\nC. one-hop weighted mean / depth-weighted linear network mark (cost to move 1%): mean costlier in "
             f"{int((r > 1).sum())}/{len(r)} asset-days; max ratio {r.max():.3f} ({r.idxmax()}); by asset median: "
             + ", ".join(f"{a} {v:.3f}" for a, v in r.groupby(level=1).median().items()))

# ---------------- D
hb = hc[hc.mark.str.startswith("Huber")]
lines.append(f"\nD. Huber certificate lower bound positive in {int((hb.lower > 0).sum())}/{len(hb)} cases; "
             f"never above the attack found: {int((hb.lower <= hb.cost * (1 + 1e-6)).sum())}/{len(hb)}")
l1c = hc[(hc.delta == 0.01) & (hc.mark == "L1 (depth)")].set_index(["day", "asset"]).cost

# ---------------- E
g = pd.read_pickle(OUT / "huber_glitch_rows.pkl")
gm = g[g.share < 0.5]
row = gm.loc[gm.linear.abs().idxmax()]
lines.append(f"\nE. worst linear glitch response: {row.linear:+.1%} for asset {row.asset} after a -90% glitch in {row.book} "
             f"(share {row.share:.3f}), day {row.day}")

# ---------------- F
CRYPTO = ["BTC", "ETH", "SOL", "BNB", "XRP"]
STABLE = [("USDC", "USDT"), ("FDUSD", "USDT"), ("FDUSD", "USDC"), ("EUR", "USDT"), ("EUR", "USDC")]
PAIRS = (cm.PAIRS + [(c, "USDC") for c in CRYPTO] + [(c, "FDUSD") for c in CRYPTO] + [("BTC", "EUR"), ("ETH", "EUR")]
         + STABLE)
cx = cm.Complex(PAIRS)
Gc = cx.G
mx = 0.0
q999 = []
for day in cm.DAYS[1:]:
    lb, la, bs, as_ = cm.quote_grid_pairs(day, PAIRS)
    lm = 0.5 * (lb + la)
    us = np.stack([np.exp(lm[:, cx.idx[(b, "USDT")]]) if b != "USDT" else np.ones(len(lm)) for b, q in PAIRS], 1)
    k = np.median(0.5 * (bs + as_) * us / np.maximum(la - lb, 1e-7), 0)
    y = lm[::2]
    phi = np.linalg.solve(Gc.T @ (Gc * k[:, None]), (Gc * k[:, None]).T @ y.T).T
    res = np.abs(y - phi @ Gc.T)
    mx = max(mx, float(res.max()))
    q999.append(float(np.quantile(res.max(1), 0.999)))
lines.append(f"\nF. normal times (12 days, every 2 s): largest residual of the depth-weighted linear mark = {mx:.4%}; "
             f"99.9th pct of the per-second max residual (worst day) = {max(q999):.4%}. Huber at theta = 1% equals the "
             f"linear mark whenever all residuals are below 1%.")
text = "\n".join(lines)
(OUT / "supplementary_checks.txt").write_text(text + "\n", encoding="utf-8")
print(text)
