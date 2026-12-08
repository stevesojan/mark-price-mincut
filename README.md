# Which order books can move a mark price?

Code and paper source for *Which Order Books Can Move a Mark Price? A Min-Cut Theory of Fault Tolerance and
Manipulation Cost* (QRD 2027 submission).

Exchanges and lending protocols liquidate positions when a mark price crosses a threshold. This repository models an
exchange as a network of assets (nodes) joined by order books (edges) and treats a mark price as an estimator on that
network. It computes:

- **min-cut certificates**: for least-absolute-deviation (L1) marks, a minimum cut decides which sets of books can move
  an asset's mark, and a coarea argument gives a lower bound on the capital needed,
  `sum_e w_e |delta_e| >= (Delta / 2) * C_w(i) - R`;
- **depth-weighted Huber marks**, which keep the manipulation cost of the best linear mark for moves below the
  threshold; in the tests they also cap the effect of a glitch in a minority book at 1.03 times the threshold;
- a **space-time (Laplace state-space) mark**, which forces an attack to last a computable number of seconds;
- certificates for every asset of the Binance spot listing (547 assets, 1,359 books) with one max-flow call each.

All data are public and free. Every table, figure and quoted number of the paper can be rebuilt from the raw files.

## Layout

| Path | Content |
|---|---|
| `scripts/common.py` | paths, the 30-book test network, one-second quote grids (cached in `cache/`) |
| `scripts/event_network.py` | the 31-book network of the 10 October 2025 case study: trade loader, exact L1 mark, minimum cut |
| `scripts/get_data.py` | downloads the raw data into `data/` and checks it against `data/MANIFEST.sha256` |
| `scripts/run_all.py` | runs every experiment, then `make_tables.py`, `make_figures.py` and `verify_paper_numbers.py` |
| `scripts/*.py` (others) | one script per experiment; each writes a text summary to `results/` |
| `data/binance_api_20261206/` | Binance spot listing and 24-hour volumes of 6 Dec 2026 (cannot be downloaded again; trimmed to the fields used) |
| `results/` | experiment outputs (`*.txt` summaries, `*.pkl` tables of rows used by the tables and figures) |
| `paper/` | LaTeX source of the paper (`main.tex`, sections, appendices, `refs.bib`, generated tables and figures) |

## Setup

Python 3.12 with the packages in `requirements.txt`:

```
python -m venv .venv
.venv/bin/pip install -r requirements.txt        # Windows: .venv\Scripts\pip install -r requirements.txt
```

## Data

```
python scripts/get_data.py
```

downloads about 1.9 GB from three free sources and verifies every file:

| Folder | Source | Content |
|---|---|---|
| `data/tardis_quotes/` | [Tardis.dev](https://tardis.dev) free first-day-of-month files | Binance spot best bid/ask and sizes, 30 books, 1st of each month Dec 2025 - Dec 2026 |
| `data/event_20251010/` | [Binance public data](https://data.binance.vision) | aggregated trades of 31 books, 9 and 10 Oct 2025 |
| `data/snap_20251001/` | Tardis.dev free file | top-25 order-book snapshots of 9 books, 1 Oct 2025 |

## Reproduce the paper

```
python scripts/run_all.py
```

runs all experiments (about 10 minutes on a desktop computer), writes `results/`, regenerates `paper/tables/*.tex` and
`paper/figures/*.pdf`, and ends with `verify_paper_numbers.py`, which checks each key number in the paper text against
the results (40 checks).
`python scripts/run_all.py --paper-only` rebuilds only the tables, figures and checks from the stored results.

The experiments are deterministic (fixed random seeds, exact linear programs with HiGHS). Only the running times in the
census differ between machines; the checker accepts any time below one second.

| Paper item | Script(s) | Output |
|---|---|---|
| Figure 1 (test network) | `make_figures.py fig1` | `paper/figures/fig1_complex.pdf` |
| Table 2 (numerical checks of the theory) | `validate_theorems.py`, `validate_duration.py`, `check_huber_bound.py`, `huber_tradeoff.py` | `results/validate_theorems.txt`, `validate_duration.txt`, `check_huber_bound.txt`, `huber_tradeoff.txt` |
| Figure 2 (glitch response) | `huber_tradeoff.py`, `make_figures.py fig2` | `paper/figures/fig2_glitch.pdf` |
| Figure 3 (duration threshold) | `make_figures.py fig3` | `paper/figures/fig3_spacetime.pdf` |
| Table 3 (capital to move a mark) | `haircut_bench.py`, `huber_tradeoff.py`, `make_tables.py` | `paper/tables/attack_cost.tex` |
| Table 4 (fault response) | `huber_tradeoff.py`, `make_tables.py` | `paper/tables/fault_response.tex` |
| Table 5 (precision in normal times) | `haircut_bench.py`, `robust_marks.py`, `make_tables.py` | `paper/tables/precision.tex`, `results/robust_marks.txt` |
| Figure 4 (the Huber threshold as a dial) | `huber_tradeoff.py`, `make_figures.py fig5` | `paper/figures/fig5_huber_dial.pdf` |
| Table 6 (depth under stress) | `haircut_bench.py`, `event_stress.py` | `results/haircut_bench.txt`, `results/event_stress.txt` |
| Table 7 (census of the Binance listing) | `scale_test.py` | `results/scale_test.txt` |
| Table 8 (certificates before 10 Oct 2025) | `validate_theorems.py` (part 2) | `results/validate_theorems.txt` |
| Figure 5 (marks on 10 Oct 2025) | `make_figures.py fig4` | `paper/figures/fig4_oct10.pdf` |
| Other numbers in the text | `glitch_second_book.py`, `supplementary_checks.py` | `results/glitch_second_book.txt`, `results/supplementary_checks.txt` |

Build the paper with any LaTeX distribution (`pdflatex main && bibtex main && pdflatex main && pdflatex main` inside
`paper/`).

## License

MIT (see `LICENSE`). The downloaded data remain under the terms of their providers.
