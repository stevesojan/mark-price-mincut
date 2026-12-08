"""Cross-check the key numbers stated in the paper against the stored results.
Prints PASS/FAIL per claim. Sources: results/*.txt, results/*.pkl and the LaTeX source in paper/."""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as cm  # noqa: E402

OUT = cm.OUT
PAPER = cm.PAPER
txt = {p.stem: p.read_text(encoding="utf-8", errors="replace") for p in OUT.glob("*.txt")}
tex = "\n".join(p.read_text(encoding="utf-8") for p in sorted(PAPER.rglob("*.tex")))
res = []


def check(name, ok, detail=""):
    res.append((name, ok, detail))


def intex(s):
    return s in tex


# ---- theory checks (Table 2)
v = txt["validate_theorems"]
check("single-book law 14,400/14,400", "14400/14400" in v and intex("14,400 / 14,400"))
m = re.search(r"Min-cut bound: .*?: (\d+)\n.*?Huber mark: (\d+)\s+\(total random attacks (\d+)\)", v, re.S)
check("random attacks 0 of 6,960", m and m.group(1) == "0" and m.group(2) == "0" and m.group(3) == "6960" and intex("0 moves in 6,960"))
check("structured 192/192", "96/96 (aimed below half) and 96/96 (aimed above half)" in v and intex("192 / 192"))
check("anchored duration 118/118", "118/118" in txt["validate_duration"] and intex("118 / 118"))
check("Huber fault bound 4,224/4,224, ratio 1.0002", "4224/4224" in txt["check_huber_bound"] and "1.0002" in txt["check_huber_bound"]
      and intex("4,224 / 4,224") and intex("1.0002"))
ht = txt["huber_tradeoff"]
check("Huber certificate 384/384", "384/384" in ht and intex("384 / 384"))
hc = pd.read_pickle(OUT / "huber_cost_rows.pkl")
t = hc[hc.delta == 0.01].pivot_table(index=["day", "asset"], columns="mark", values="cost")
mn = min((t[f"Huber {x:.2%}"] / t["linear (depth)"]).min() for x in [0.01, 0.02, 0.04])
check("Huber cost >= linear (theta>=Delta=1%): min 1.000", mn >= 1 - 1e-6 and intex("minimum 1.000"), f"min ratio {mn:.6f}")
check("kappa threshold flips 0.95 -> 1.05", "kappa 0.95: WBETH worst -81%" in v and "kappa 1.05: WBETH worst -1%" in v
      and "BNSOL worst -72%" in v and "USDE worst -34%" in v
      and intex("WBETH to $-81\\%$, BNSOL to $-72\\%$, and USDE to $-34\\%$"))
# ---- benchmark numbers
ac = pd.read_pickle(OUT / "attackcost_rows.pkl")
days = sorted(hc.day.unique())
a6 = ac[ac.day.isin(days)]
P = a6.pivot_table(index=["day", "asset"], columns="mark", values="calm")
r = P["single book"] / P["L2 network (Kalman)"]
check("precision-weighted cheaper in 45 of 48, median ~35", int((r > 1).sum()) == 45 and len(r) == 48 and round(r.median()) == 35
      and intex("45 of 48") and intex("factor of 35"), f"{int((r > 1).sum())}/{len(r)}, median {r.median():.2f}")
lin = t["linear (depth)"]
l1 = t["L1 (depth)"]
q = (lin / l1)
check("linear/L1 median 1.24, range 1.00-1.72", abs(q.median() - 1.24) < 0.005 and abs(q.min() - 1.00) < 0.01 and abs(q.max() - 1.72) < 0.01
      and intex("median 1.24 times") and intex("from 1.00 to 1.72"), f"median {q.median():.3f} min {q.min():.3f} max {q.max():.3f}")
g = pd.read_pickle(OUT / "huber_glitch_rows.pkl")
gm = g[g.share < 0.5]
check("glitch: linear median 2%, max 155%", round(100 * gm.linear.abs().median()) == 2 and round(100 * gm.linear.abs().max()) == 155
      and intex("median of 2\\%") and intex("rise of 155\\%"), f"{100 * gm.linear.abs().median():.2f}%, {100 * gm.linear.abs().max():.1f}%")
check("glitch: L1 never moves", gm.l1.abs().max() < 1e-9)
over = max(gm[f"huber {x:.2f}%"].abs().max() / (x / 100) for x in [0.25, 1.0, 2.0, 4.0])
check("Huber worst glitch <= theta * 1.03", over <= 1.035 and intex("at most 1.03 times"), f"max ratio {over:.4f}")
check("264 minority glitch cases", len(gm) == 264 and intex("264 cases"))
gs = txt["glitch_second_book"]
check("second-book glitch: ETH 38% / USDC 44%", re.search(r"ETH .*linear mark moves -38\.\d+%", gs) is not None
      and re.search(r"USDC .*linear mark moves -44\.\d+%", gs) is not None
      and intex("ETH by 38\\%") and intex("USDC by 44\\%"))
# precision RMS: crypto within 0.02 bp, stables < 1 bp
pr = pd.read_pickle(OUT / "precision_rows.pkl")
tt = np.sqrt(pr[pr.h == 60].groupby(["asset", "mark"]).mse.mean().unstack())
cr = tt.loc[["BTC", "ETH", "SOL", "BNB", "XRP"]]
spread_crypto = float((cr.max(1) - cr.min(1)).max())
check("crypto marks agree within 0.02 bp", spread_crypto <= 0.02 + 1e-9 and intex("within 0.02 basis points"), f"max spread {spread_crypto:.4f}")
st = tt.loc[["USDC", "FDUSD", "EUR"]]
gap = float((st.sub(st["single book"], axis=0)).abs().max().max())
check("stable network marks within 1 bp of own book (RMS)", gap < 1.0, f"max gap {gap:.3f} bp")
rm = txt["robust_marks"]
ratios = [float(x) for x in re.findall(r"\|\s+([01]\.\d{3})\s+[01]\.\d{3}\s+[01]\.\d{3}", rm.split("h = 60s")[0])]
r60 = [float(x) for x in re.findall(r"\|\s+([01]\.\d{3})\s+[01]\.\d{3}\s+[01]\.\d{3}", rm.split("h = 60s")[1].split("share of seconds")[0])]
check("Huber vs L2 (precision weights) within 4% at 60 s", r60 and max(abs(x - 1) for x in r60) <= 0.04 and intex("within 4\\% of least squares at 60 seconds"), f"ratios {r60}")
# stress
hb = txt["haircut_bench"]
check("normal-day haircuts 12/18/19/7%", all(re.search(a + r"\s+" + b + "%", hb) for a, b in [("crypto/USDT", "12"), ("crypto cross", "18"), ("crypto/other stable", "19"), ("stable/fiat", "7")]))
check("certificate overstatement 1.21 [0.95, 2.00], Spearman 0.98", "median 1.21x [10th-90th pct 0.95x - 2.00x]" in hb and "0.98" in hb
      and intex("median of 1.21") and intex("0.95 and 2.00") and intex("0.98"))
es = txt["event_stress"]
for b, h in [("BTCUSDT", "63.2"), ("ETHUSDT", "65.8"), ("SOLUSDT", "77.0"), ("BNBUSDT", "84.5"), ("USDCUSDT", "77.5"), ("FDUSDUSDT", "95.8")]:
    check(f"crash haircut {b} ~{h}%", re.search(b + r".*haircut\s+" + h, es) is not None)
check("genuine moves: median 0.5-0.8 bp, 99th 3-31 bp", all(s in es for s in ["0.6 bp", "0.8 bp", "0.5 bp", "19.5 bp", "31.3 bp", "3.2 bp"]))
# census
sc = txt["scale_test"]
check("census 548 assets 1,359 books, 37/62/1%", all(s in sc for s in ["548 assets, 1359 books", "single book 37%",
                                                                       "half its books' volume 62%", "protectable (no book > half) 1%",
                                                                       "median 1.70x"]))
# running times depend on the machine: the paper reports 39 ms / 29 ms / 0.06 s; here only check they stay below 1 s
tm = re.search(r"exact LP\) (\d+) ms; Huber mark \(30 sparse IRLS steps\) (\d+) ms; .*? assets ([\d.]+) s", sc)
check("census running times below 1 s (paper: 39 ms, 29 ms, 0.06 s)",
      tm is not None and int(tm.group(1)) < 1000 and int(tm.group(2)) < 1000 and float(tm.group(3)) < 1
      and intex("39 ms") and intex("29 ms") and intex("0.06 s"), tm.group(0) if tm else "")
# case study certificates
check("certificates USDE 134 / WBETH 15 / BNSOL 4 / USDC 4,652 / FDUSD 7,036 M (volume)",
      all(s in v for s in ["133.6M", "14.7M", "3.8M", "4651.8M", "7035.6M"]))
check("visible depth 14.55 / 18.06 / 1.17 / >=114.72 / >=34.80 M", all(s in v for s in ["14.55M", "18.06M", "1.17M", "114.72M", "34.80M"]))
jc = txt["supplementary_checks"]
check("Huber certificate positive in 34 of 384", "positive in 34/384" in jc and intex("positive in 34 of the"))
check("one-hop mean at most 10% above linear network (USDC)", "max ratio 1.104" in jc and intex("at most 10\\% more"))
check("lambda 1.05 worst -0.9/-0.2/0.0%", all(x in jc for x in ["WBETH  worst -0.922%", "BNSOL  worst -0.227%", "USDE   worst -0.000%"]) and intex("$-0.9\\%$ for WBETH"))
check("minutes below -10%: USDE 17, WBETH 37, BNSOL 36", all(x in jc for x in ["fundamental 36.8", "fundamental 36.0", "fundamental 17.3"]) and intex("about 17, 37, and 36 minutes"))
check("normal-time max residual 0.28% < theta", "0.2790%" in jc and intex("0.28\\%"))
check("9 Oct exact LP ETH .4773 -> 0, BNSOL .5067 -> -90%", "0.4773; L1 mark move = +0.000000%" in jc and "0.5067; L1 mark move = -90.000000%" in jc and intex("47.7\\%") and intex("50.7\\%"))
check("crash volumes 558/407/188/115.5 M", all(x in jc for x in ["558.4M", "406.9M", "187.9M", "115.5M"]) and intex("\\$115.5 million"))
check("crash haircuts reported only for crypto books (63-85%)", intex("between 63\\% and 85\\%") and "96\\%" not in tex)
check("worst linear glitch is USDC after BTC/USDC", "for asset USDC after a -90% glitch in BTC/USDC" in jc and intex("glitch in BTC/USDC"))
for n, ok, d in res:
    print(("PASS " if ok else "FAIL ") + n + (f"   [{d}]" if d else ""))
print(f"\n{sum(ok for _, ok, _ in res)}/{len(res)} checks pass")
