"""Figures of the paper (PDF files in paper/figures). Usage: python make_figures.py fig1 fig2 fig3 fig4 fig5"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as cm  # noqa: E402

FIG = cm.PAPER / "figures"
OUT = cm.OUT
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
C_BOOK, C_LIN, C_HUB, C_L1, C_RED = "#7f7f7f", "#d95f02", "#1b9e77", "#4c72b0", "#7570b3"
PDF_META = {"CreationDate": None}   # no time stamp: reruns give identical files


def complex30():
    """the 30-book test network"""
    crypto = ["BTC", "ETH", "SOL", "BNB", "XRP"]
    stable = [("USDC", "USDT"), ("FDUSD", "USDT"), ("FDUSD", "USDC"), ("EUR", "USDT"), ("EUR", "USDC")]
    pairs = (cm.PAIRS + [(c, "USDC") for c in crypto] + [(c, "FDUSD") for c in crypto] + [("BTC", "EUR"), ("ETH", "EUR")]
             + stable)
    return pairs, cm.Complex(pairs)


def fig1():
    """the market complex with depth-weighted books and the min cut of one asset"""
    import itertools
    pairs, cx = complex30()
    lb, la, bs, as_ = cm.quote_grid_pairs("2026-06-01", pairs)
    lm = 0.5 * (lb + la)
    usd = np.stack([np.exp(lm[:, cx.idx[(b, "USDT")]]) if b != "USDT" else np.ones(len(lm)) for b, q in pairs], 1)
    kap = np.median(0.5 * (bs + as_) * usd / np.maximum(la - lb, 1e-7), 0)
    pos = {}
    outer = ["BTC", "ETH", "SOL", "BNB", "XRP"]
    for k, a in enumerate(outer):
        ang = np.pi / 2 + 2 * np.pi * k / 5
        pos[a] = (1.6 * np.cos(ang), 1.6 * np.sin(ang))
    inner = ["USDT", "USDC", "FDUSD", "EUR"]
    for k, a in enumerate(inner):
        ang = np.pi / 4 + 2 * np.pi * k / 4
        pos[a] = (0.55 * np.cos(ang), 0.55 * np.sin(ang))
    bq, qq = np.argmax(cx.B1 > 0, 0), np.argmax(cx.B1 < 0, 0)
    target = cx.nodes.index("EUR")
    best, bestcut = np.inf, None
    for r in range(cx.N):
        for sub in itertools.combinations([k for k in range(1, cx.N) if k != target], r):
            S = np.zeros(cx.N, bool)
            S[target] = True
            S[list(sub)] = True
            cut = S[bq] != S[qq]
            if kap[cut].sum() < best:
                best, bestcut = kap[cut].sum(), cut
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    lw = np.log10(kap)
    lw = 0.4 + 3.2 * (lw - lw.min()) / (lw.max() - lw.min())
    for e, (b, q) in enumerate(pairs):
        (x1, y1), (x2, y2) = pos[b], pos[q]
        ax.plot([x1, x2], [y1, y2], color="#c44e52" if bestcut[e] else "#9a9a9a", lw=lw[e],
                alpha=0.95 if bestcut[e] else 0.55, zorder=1, solid_capstyle="round")
    for a, (x, y) in pos.items():
        ax.scatter([x], [y], s=520, color="white", edgecolor="black", zorder=2, lw=1.0)
        ax.text(x, y, a, ha="center", va="center", fontsize=7.5, zorder=3)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Binance spot complex (30 books); line width = log depth;\nred = cheapest cut separating EUR from USDT",
                 fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG / "fig1_complex.pdf", metadata=PDF_META)
    print("fig1 cut weight share of EUR star:", best)


def st_l1(G, Y, w, tau, anchor=1e4):
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix, hstack, identity, vstack
    T, n, Ee = Y.shape[0], G.shape[1], G.shape[0]
    Gs = coo_matrix(np.kron(np.eye(T), G))
    D = coo_matrix(np.kron(np.diff(np.eye(T), axis=0), np.eye(n)))
    mE, mD = T * Ee, (T - 1) * n
    wt = np.tile(w, T)
    wt[:Ee] *= anchor
    cvec = np.r_[np.zeros(T * n), wt, np.tile(tau, T - 1)]
    A = vstack([hstack([Gs, -identity(mE), coo_matrix((mE, mD))]), hstack([-Gs, -identity(mE), coo_matrix((mE, mD))]),
                hstack([D, coo_matrix((mD, mE)), -identity(mD)]), hstack([-D, coo_matrix((mD, mE)), -identity(mD)])]).tocsr()
    b = np.r_[Y.ravel(), -Y.ravel(), np.zeros(2 * mD)]
    r = linprog(cvec, A_ub=A, b_ub=b, bounds=[(None, None)] * (T * n) + [(0, None)] * (mE + mD), method="highs")
    return r.x[:T * n].reshape(T, n)


def fig3():
    """space-time threshold: final mark shift vs attack duration, anchored Laplace state-space mark"""
    pairs, cx = complex30()
    G, B1 = cx.G, cx.B1
    bq, qq = np.argmax(B1 > 0, 0), np.argmax(B1 < 0, 0)
    lb, la, bs, as_ = cm.quote_grid_pairs("2026-06-01", pairs)
    lm = 0.5 * (lb + la)
    usd = np.stack([np.exp(lm[:, cx.idx[(b, "USDT")]]) if b != "USDT" else np.ones(len(lm)) for b, q in pairs], 1)
    w = np.median(0.5 * (bs + as_) * usd, 0)
    y0 = G @ np.linalg.lstsq(G, np.median(lm, 0), rcond=None)[0]
    i = cx.nodes.index("ETH")
    se = np.where((bq == i) | (qq == i))[0]
    sgn = np.where(bq[se] == i, 1.0, -1.0)
    Cs = np.array([0.0] + [w[(bq == k) | (qq == k)].sum() for k in range(1, cx.N)])
    tau = 10 * Cs[1:]
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    for f, col, lab in [(1.0, C_L1, "whole cut attacked"), (0.8, C_HUB, "about 80% of the cut attacked")]:
        acc, att = 0.0, []
        for e in se[np.argsort(-w[se])]:
            if acc >= f * Cs[i] - 1e-12:
                break
            att.append(e)
            acc += w[e]
        Wa = w[att].sum()
        dstar = tau[i - 1] / (2 * Wa - Cs[i])
        ds = np.arange(1, int(dstar * 1.6) + 2)
        moves = []
        for d in ds:
            T = d + 3
            Y = np.tile(y0, (T, 1))
            for e in att:
                Y[T - d:, e] += 0.10 * sgn[list(se).index(e)]
            ph = st_l1(G, Y, w, tau)
            moves.append(100 * (ph[-1, i - 1] - ph[0, i - 1]))
        ax.plot(ds, moves, "o-", ms=2.5, lw=0.8, drawstyle="steps-post", color=col, label=f"{lab} (share {Wa / Cs[i]:.2f})")
        ax.axvline(dstar, color=col, ls=":", lw=1)
        ax.text(dstar + 0.3, 2 if f == 1.0 else 4, f"$d^*$={dstar:.1f}s", color=col, fontsize=7.5)
    ax.set_xlabel("attack duration $d$ (seconds)")
    ax.set_ylabel("shift of the final mark (%)")
    ax.set_title("ETH, 10% attack, temporal weight $\\tau$ = 10 s of cut weight", fontsize=8.5)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left", bbox_to_anchor=(0.0, 0.92))
    fig.tight_layout()
    fig.savefig(FIG / "fig3_spacetime.pdf", metadata=PDF_META)


def fig4():
    """10 Oct 2025: marks of WBETH, BNSOL, USDE relative to their fundamental value"""
    from scipy.optimize import linprog
    import event_network as ev  # noqa: E402
    BK, NN, G = ev.BOOKS, ev.NODES, ev.G
    Pd9, vol9 = ev.grid("2025-10-09", 0, 86400)
    w = ev.to_usd(vol9, Pd9)
    lo, hi = 21 * 3600, int(22.5 * 3600)
    Pe, _ = ev.grid("2025-10-10", lo, hi)
    rate = {"WBETH": np.nanmedian(Pd9[:, BK.index("WBETHETH")]), "BNSOL": np.nanmedian(Pd9[:, BK.index("BNSOLSOL")])}
    fund = [("WBETH", "ETH", rate["WBETH"]), ("BNSOL", "SOL", rate["BNSOL"]), ("USDE", "USDT", 0.0)]
    bq, qq = np.argmax(ev.B1 > 0, 0), np.argmax(ev.B1 < 0, 0)

    def l1(Gm, y, ww):
        n, Ee = Gm.shape[1], len(y)
        A = np.block([[Gm, -np.eye(Ee)], [-Gm, -np.eye(Ee)]])
        return linprog(np.r_[np.zeros(n), ww], A_ub=A, b_ub=np.r_[y, -y], bounds=[(None, None)] * n + [(0, None)] * Ee,
                       method="highs").x[:n]

    def with_red(kappa):
        Gf = np.r_[G, np.zeros((3, G.shape[1]))]
        wf = np.r_[w, np.zeros(3)]
        for k, (a, q, _) in enumerate(fund):
            Gf[len(BK) + k, NN.index(a) - 1] = 1.0
            if q != "USDT":
                Gf[len(BK) + k, NN.index(q) - 1] = -1.0
            wf[len(BK) + k] = kappa * w[(bq == NN.index(a)) | (qq == NN.index(a))].sum()
        return Gf, wf

    ts = np.arange(0, hi - lo, 10)
    series = {a: {k: [] for k in ["book", "internal", "k095", "k105"]} for a, _, _ in fund}
    G95, w95 = with_red(0.95)
    G105, w105 = with_red(1.05)
    yc = np.array([r for _, _, r in fund])
    for t in ts:
        y = Pe[t]
        p_int, p95, p105 = l1(G, y, w), l1(G95, np.r_[y, yc], w95), l1(G105, np.r_[y, yc], w105)
        for a, q, r in fund:
            fv = r + (y[BK.index(q + "USDT")] if q != "USDT" else 0.0)
            k = NN.index(a) - 1
            series[a]["book"].append(y[BK.index(a + "USDT")] - fv)
            series[a]["internal"].append(p_int[k] - fv)
            series[a]["k095"].append(p95[k] - fv)
            series[a]["k105"].append(p105[k] - fv)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=True)
    tt = (lo + ts) / 3600
    for ax, (a, _, _) in zip(axes, fund):
        s = series[a]
        ax.plot(tt, 100 * (np.exp(s["book"]) - 1), color=C_BOOK, lw=1.0, label="own USDT book")
        ax.plot(tt, 100 * (np.exp(s["internal"]) - 1), color=C_L1, lw=1.0, ls="--", label="L1 network, Binance books only")
        ax.plot(tt, 100 * (np.exp(s["k095"]) - 1), color=C_LIN, lw=0.9, ls=":", label="+ redemption edge, $\\lambda$=0.95")
        ax.plot(tt, 100 * (np.exp(s["k105"]) - 1), color=C_HUB, lw=1.4, label="+ redemption edge, $\\lambda$=1.05")
        ax.set_title(a, fontsize=9)
        ax.set_xlabel("hour (UTC), 10 Oct 2025")
    axes[0].set_ylabel("mark vs fundamental (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=7, loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(FIG / "fig4_oct10.pdf", metadata=PDF_META)


def fig2():
    """fault response vs the faulty book's share of its asset's books (-90% glitch), 6 days x 8 assets"""
    import pandas as pd
    g = pd.read_pickle(OUT / "huber_glitch_rows.pkl")
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    s = g.share.values
    ax.scatter(s, 100 * g.linear.abs(), s=9, color=C_LIN, alpha=0.7, label="depth-weighted linear mark")
    ax.scatter(s, 100 * g["huber 1.00%"].abs(), s=9, marker="s", color=C_HUB, alpha=0.8, label="Huber mark, $\\theta$ = 1%")
    ax.scatter(s, 100 * g.l1.abs(), s=12, marker="x", color=C_L1, alpha=0.9, label="L1 mark")
    ax.axvline(0.5, color="black", lw=0.6, ls=":")
    ax.set_yscale("symlog", linthresh=1.0)
    ax.set_ylim(0, 300)
    ax.set_yticks([0, 1, 10, 100])
    ax.set_yticklabels(["0", "1", "10", "100"])
    ax.set_xlabel("faulty book's share of its asset's book weight")
    ax.set_ylabel("move of the asset's mark (%)")
    ax.set_title("A -90% glitch in one book", fontsize=8.5)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "fig2_glitch.pdf", metadata=PDF_META)


def fig5():
    """the Huber dial: attack cost relative to the depth-weighted linear mark, and the worst glitch response"""
    import pandas as pd
    c = pd.read_pickle(OUT / "huber_cost_rows.pkl")
    g = pd.read_pickle(OUT / "huber_glitch_rows.pkl")
    g = g[g.share < 0.5]
    th = [0.0025, 0.01, 0.02, 0.04]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    for delta, col in [(0.01, C_HUB), (0.05, C_L1)]:
        t = c[c.delta == delta].pivot_table(index=["day", "asset"], columns="mark", values="cost")
        rel = t.div(t["linear (depth)"], axis=0)
        med = [rel[f"Huber {x:.2%}"].median() for x in th]
        lo_ = [rel[f"Huber {x:.2%}"].min() for x in th]
        axes[0].plot([100 * x for x in th], med, "o-", color=col, label=f"move $\\Delta$ = {delta:.0%} (median)")
        axes[0].plot([100 * x for x in th], lo_, ":", color=col, lw=0.9, label=f"move $\\Delta$ = {delta:.0%} (minimum)")
        axes[0].axhline(rel["L1 (depth)"].median(), color=col, lw=0.6, ls="--")
    axes[0].axhline(1.0, color="black", lw=0.6)
    axes[0].set_xscale("log")
    axes[0].set_xticks([0.25, 1, 2, 4])
    axes[0].set_xticklabels(["0.25", "1", "2", "4"])
    axes[0].minorticks_off()
    axes[0].set_xlabel("Huber threshold $\\theta$ (%)")
    axes[0].set_ylabel("attack cost / linear mark")
    axes[0].set_title("(a) cost to move the mark", fontsize=8.5)
    axes[0].legend(frameon=False, fontsize=6.5)
    mx = [100 * g[f"huber {x:.2%}"].abs().max() for x in th]
    md = [100 * g[f"huber {x:.2%}"].abs().median() for x in th]
    axes[1].plot([100 * x for x in th], mx, "o-", color=C_HUB, label="Huber, worst case")
    axes[1].plot([100 * x for x in th], md, "s--", color=C_HUB, ms=3, label="Huber, median")
    axes[1].plot([100 * x for x in th], [100 * x for x in th], color="black", lw=0.6, ls=":", label="$y = \\theta$")
    axes[1].axhline(100 * g.linear.abs().max(), color=C_LIN, lw=0.9, label="linear mark, worst case")
    axes[1].set_xscale("log")
    axes[1].set_xticks([0.25, 1, 2, 4])
    axes[1].set_xticklabels(["0.25", "1", "2", "4"])
    axes[1].minorticks_off()
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Huber threshold $\\theta$ (%)")
    axes[1].set_ylabel("mark move (%)")
    axes[1].set_title("(b) -90% glitch in a minority book", fontsize=8.5)
    axes[1].legend(frameon=False, fontsize=6.5)
    fig.tight_layout()
    fig.savefig(FIG / "fig5_huber_dial.pdf", metadata=PDF_META)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        globals()[name]()
        print(name, "written", flush=True)
