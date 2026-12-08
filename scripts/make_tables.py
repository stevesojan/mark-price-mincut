"""LaTeX tables of the paper from stored results (writes paper/tables/*.tex)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as cm  # noqa: E402
OUT = cm.OUT
TAB = cm.PAPER / "tables"
TAB.mkdir(parents=True, exist_ok=True)
ASSETS = ["BTC", "ETH", "SOL", "BNB", "XRP", "USDC", "FDUSD", "EUR"]


def m(x):
    """USD to millions with 3 significant digits"""
    v = x / 1e6
    return f"{v:,.0f}" if v >= 100 else (f"{v:.1f}" if v >= 10 else f"{v:.2f}")


# ---------------------------------------------------------------- attack cost (Delta = 1%)
ac = pd.read_pickle(OUT / "attackcost_rows.pkl")
hc = pd.read_pickle(OUT / "huber_cost_rows.pkl")
days = sorted(hc.day.unique())
ac = ac[ac.day.isin(days)]
hc1 = hc[hc.delta == 0.01]
cols = [("single book", ac, "single book"), ("weighted median", ac, "weighted median (1-hop)"),
        ("weighted mean", ac, "VW mean (1-hop)"), ("precision-weighted network", ac, "L2 network (Kalman)"),
        ("depth-weighted linear network", hc1, "linear (depth)"), ("L1 network", hc1, "L1 (depth)"),
        ("Huber network, $\\theta=1\\%$", hc1, "Huber 1.00%")]
lines = [r"\begin{tabular}{l" + "r" * len(cols) + "}", r"\toprule",
         "Asset & " + " & ".join(r"\shortstack{" + c[0].replace(" network", r"\\network").replace("weighted ", r"weighted\\") + "}"
                                 for c in cols) + r" \\", r"\midrule"]
for a in ASSETS:
    vals = []
    for _, df, key in cols:
        col = "calm" if "calm" in df.columns else "cost"
        vals.append(np.median(df[(df.asset == a) & (df.mark == key)][col]))
    lines.append(f"{a} & " + " & ".join(m(v) for v in vals) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
(TAB / "attack_cost.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
# ratios used in the text
piv = {}
for name, df, key in cols:
    col = "calm" if "calm" in df.columns else "cost"
    piv[name] = df[df.mark == key].set_index(["day", "asset"])[col]
P = pd.DataFrame(piv)
r_kal = P["single book"] / P["precision-weighted network"]
print("single/precision-weighted: median", r_kal.median(), "min", r_kal.min(), "max", r_kal.max(),
      "precision-weighted cheaper in", int((r_kal > 1).sum()), "/", len(r_kal))
print("linear(depth)/L1: median", (P.iloc[:, 4] / P["L1 network"]).median(), "min", (P.iloc[:, 4] / P["L1 network"]).min(),
      "max", (P.iloc[:, 4] / P["L1 network"]).max())
print("Huber1/linear: median", (P.iloc[:, 6] / P.iloc[:, 4]).median(), "min", (P.iloc[:, 6] / P.iloc[:, 4]).min())

# ---------------------------------------------------------------- fault response
g = pd.read_pickle(OUT / "huber_glitch_rows.pkl")
gm = g[g.share < 0.5]
rows = [("depth-weighted linear", "linear"), ("L1", "l1")] + [(f"Huber, $\\theta={t}\\%$", f"huber {t:.2f}%") for t in
                                                             [0.25, 1.00, 2.00, 4.00]]
lines = [r"\begin{tabular}{lrr}", r"\toprule", r"Mark & median move & largest move \\", r"\midrule"]
for name, key in rows:
    lines.append(f"{name} & {100 * gm[key].abs().median():.3f}\\% & {100 * gm[key].abs().max():.2f}\\% \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
(TAB / "fault_response.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("fault cases:", len(gm))

# ---------------------------------------------------------------- precision (RMS bp, 60 s), incl. depth-weighted linear
pr = pd.read_pickle(OUT / "precision_rows.pkl")
CRYPTO = ["BTC", "ETH", "SOL", "BNB", "XRP"]
STABLE = [("USDC", "USDT"), ("FDUSD", "USDT"), ("FDUSD", "USDC"), ("EUR", "USDT"), ("EUR", "USDC")]
PAIRS = (cm.PAIRS + [(c, "USDC") for c in CRYPTO] + [(c, "FDUSD") for c in CRYPTO] + [("BTC", "EUR"), ("ETH", "EUR")]
         + STABLE)
cx = cm.Complex(PAIRS)
G = cx.G
extra = []
for day in cm.DAYS[1:]:
    lb, la, bs, as_ = cm.quote_grid_pairs(day, PAIRS)
    lm = 0.5 * (lb + la)
    usd = np.stack([np.exp(lm[:, cx.idx[(b, "USDT")]]) if b != "USDT" else np.ones(len(lm)) for b, q in PAIRS], 1)
    kap = np.median(0.5 * (bs + as_) * usd / np.maximum(la - lb, 1e-7), 0)
    y = lm[::2]
    phi = np.linalg.solve(G.T @ (G * kap[:, None]), (G * kap[:, None]).T @ y.T).T
    for a in ASSETS:
        e0 = cx.idx[(a, "USDT")]
        tgt = lm[::2, e0][30:]
        extra.append(dict(day=day, asset=a, h=60, mark="depth-weighted linear",
                          mse=np.mean((1e4 * (phi[:len(tgt), cx.nodes.index(a) - 1] - tgt)) ** 2)))
pr = pd.concat([pr, pd.DataFrame(extra)])
t = pr[pr.h == 60].groupby(["asset", "mark"]).mse.mean().unstack()
order = [("single book", "single book"), ("weighted median (1-hop)", "weighted median"), ("VW mean (1-hop)", "weighted mean"),
         ("L2 network (Kalman)", "precision-weighted network"), ("depth-weighted linear", "depth-weighted linear network"),
         ("L1 network", "L1 network")]
lines = [r"\begin{tabular}{l" + "r" * len(order) + "}", r"\toprule",
         "Asset & " + " & ".join(r"\shortstack{" + nm.replace(" network", r"\\network").replace("weighted ", r"weighted\\") + "}"
                                 for _, nm in order) + r" \\", r"\midrule"]
for a in ASSETS:
    lines.append(f"{a} & " + " & ".join(f"{np.sqrt(t.loc[a, k]):.2f}" for k, _ in order) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
(TAB / "precision.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(np.sqrt(t[[k for k, _ in order]]).round(3).to_string())
