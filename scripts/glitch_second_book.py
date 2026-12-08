"""-90% glitch in each asset's second-largest book (depth weights), 12 days, mid-day prices: depth-weighted linear mark
vs exact L1 mark. Writes results/glitch_second_book.txt (source of the ETH 38% / USDC 44% figures in the paper).
"""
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
G, E = cx.G, cx.E
bq, qq = np.argmax(cx.B1 > 0, 0), np.argmax(cx.B1 < 0, 0)


def l1(y, w):
    n = G.shape[1]
    A = np.block([[G, -np.eye(E)], [-G, -np.eye(E)]])
    return linprog(np.r_[np.zeros(n), w], A_ub=A, b_ub=np.r_[y, -y], bounds=[(None, None)] * n + [(0, None)] * E,
                   method="highs").x[:n]


res = {a: [] for a in cx.nodes[1:]}
for day in cm.DAYS[1:]:
    lb, la, bs, as_ = cm.quote_grid_pairs(day, PAIRS)
    lm = 0.5 * (lb + la)
    usd = np.stack([np.exp(lm[:, cx.idx[(b, "USDT")]]) if b != "USDT" else np.ones(len(lm)) for b, q in PAIRS], 1)
    k = np.median(0.5 * (bs + as_) * usd / np.maximum(la - lb, 1e-7), 0)
    y = lm[43200]
    lin0 = np.linalg.solve(G.T @ (G * k[:, None]), (G * k[:, None]).T @ y)
    l10 = l1(y, k)
    for i in range(1, cx.N):
        star = np.where((bq == i) | (qq == i))[0]
        e2 = star[np.argsort(-k[star])][1]
        y2 = y.copy()
        y2[e2] += np.log(0.1)
        lin = np.linalg.solve(G.T @ (G * k[:, None]), (G * k[:, None]).T @ y2)
        res[cx.nodes[i]].append((np.exp(lin[i - 1] - lin0[i - 1]) - 1, np.exp(l1(y2, k)[i - 1] - l10[i - 1]) - 1,
                                 k[e2] / k[star].sum()))
lines = ["-90% glitch in each asset's second-largest book (depth weights), median over 12 days"]
for a, v in res.items():
    v = np.array(v)
    lines.append(f"  {a:6s} book share {np.median(v[:, 2]):5.1%} | depth-weighted linear mark moves {np.median(v[:, 0]):+7.2%}"
                 f" | L1 mark moves {np.median(v[:, 1]):+7.3%}")
text = "\n".join(lines)
(cm.OUT / "glitch_second_book.txt").write_text(text + "\n", encoding="utf-8")
print(text)
