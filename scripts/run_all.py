"""Run every experiment, then rebuild the tables and figures of the paper and check the numbers it quotes.

Usage:
  python scripts/run_all.py               # everything (needs data/, see get_data.py)
  python scripts/run_all.py --paper-only  # tables, figures and checks from the stored results in results/
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPERIMENTS = [
    ["validate_theorems.py"],        # single-book law, min-cut and Huber certificates, 10 Oct certificates
    ["validate_duration.py"],        # duration theorem (space-time Laplace mark)
    ["haircut_bench.py"],            # depth haircuts, attack-cost benchmarks, precision rows
    ["robust_marks.py"],             # precision of the marks in normal times
    ["huber_tradeoff.py"],           # Huber threshold: attack cost vs glitch response
    ["check_huber_bound.py"],        # network fault bound for Huber marks
    ["glitch_second_book.py"],       # glitch in the second-largest book
    ["event_stress.py"],             # 10 Oct 2025: crash-time depth and pass-through of genuine moves
    ["scale_test.py"],               # full Binance listing: census and running times
    ["supplementary_checks.py"],     # further quoted numbers (needs haircut_bench and huber_tradeoff)
]
PAPER = [
    ["make_tables.py"],
    ["make_figures.py", "fig1", "fig2", "fig3", "fig4", "fig5"],
    ["verify_paper_numbers.py"],
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper-only", action="store_true")
    a = ap.parse_args()
    steps = (PAPER if a.paper_only else EXPERIMENTS + PAPER)
    t_all = time.perf_counter()
    for cmd in steps:
        t0 = time.perf_counter()
        print(f"\n=== {' '.join(cmd)}", flush=True)
        r = subprocess.run([sys.executable, str(HERE / cmd[0]), *cmd[1:]])
        print(f"=== {cmd[0]} finished in {time.perf_counter() - t0:.0f} s (exit code {r.returncode})", flush=True)
        if r.returncode != 0:
            sys.exit(r.returncode)
    print(f"\nall steps finished in {(time.perf_counter() - t_all) / 60:.1f} min")
