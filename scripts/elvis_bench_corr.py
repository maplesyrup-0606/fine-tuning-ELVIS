#!/usr/bin/env python3
"""
Per-principle correlation of ELVIS with general benchmarks: Pearson r across models (heat map).

One point per model (base + every fine-tuned variant that has both numbers):
  x = ELVIS accuracy on one principle (one epoch, own-rule or rubric evaluation; summary_clean.json if present)
  y = benchmark accuracy, mean over the --seed-sets runs (T0.7 seeds)
Cell = Pearson r over those models; n = number of models in the cell.
Same loaders as the report (general_bench.seed_data / elvis_data), so the numbers match it.

Usage (on Fir, CPU node, from fine-tuning-ELVIS):
  python scripts/elvis_bench_corr.py --seed-sets t07-cp-s{0..9}                     # own rule, epoch 3
  python scripts/elvis_bench_corr.py --seed-sets t07-cp-s{0..9} --mode rubric
  python scripts/elvis_bench_corr.py --seed-sets t07-cp-s{0..9} --models base continuity-llm ...

Writes results/plots/elvis_bench_corr_<mode>_e<epoch>.png (+ .csv) and prints the matrix.
"""

import argparse
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from eval_progress import MODELS, SETS
from general_bench import DATASETS, PRINCIPLES, elvis_data, seed_data

SHORT = {"MMMU_DEV_VAL": "MMMU", "MMStar": "MMStar", "MMBench_DEV_EN_V11": "MMBench", "AI2D_TEST": "AI2D",
         "SEEDBench2_Fix": "SEED-Bench-2", "MathVista_MINI": "MathVista", "MathVerse_MINI": "MathVerse",
         "ChartQA_TEST": "ChartQA"}


def pearson(xs, ys):
    if len(xs) < 3:
        return None
    try:
        return statistics.correlation(xs, ys)
    except statistics.StatisticsError:   # constant column
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    parser.add_argument("--datasets", nargs="+",
                        default=DATASETS + ["SEEDBench2_Fix", "MathVista_MINI", "MathVerse_MINI", "ChartQA_TEST"])
    parser.add_argument("--seed-sets", nargs="+", required=True, choices=list(SETS))
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    parser.add_argument("--mode", choices=["own", "rubric"], default="own", help="ELVIS evaluation")
    parser.add_argument("--epoch", type=int, default=3)
    parser.add_argument("--results", default="results")
    parser.add_argument("--elvis-rubric", default="results/eval_v3_rubric_on_test_v3")
    parser.add_argument("--elvis-own", default="results/eval_v3_on_test_v3")
    parser.add_argument("--elvis-own-base", default="results/eval_v3_on_test_v3")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    if args.mode == "own":
        args.elvis_rubric = None
    else:
        args.elvis_own = None

    bench = {d["name"]: d["overall"] for d in seed_data(args, "base")["datasets"]}
    elvis = elvis_data(args, args.models)
    if not elvis:
        raise SystemExit("no ELVIS results found")
    level = next((lv for lv in elvis[0]["levels"] if lv["name"] == f"epoch {args.epoch}"), None)
    if level is None:
        raise SystemExit(f"no ELVIS epoch {args.epoch}; have: {[lv['name'] for lv in elvis[0]['levels']]}")
    principle_acc = {g["cat"]: g["acc"] for g in level["groups"]}
    rows = [p for p in PRINCIPLES if p in principle_acc]
    cols = [ds for ds in args.datasets if ds in bench]
    missing = [ds for ds in args.datasets if ds not in bench]
    if missing:
        print(f"  [skip] no seed runs for: {', '.join(missing)}")

    r, n = {}, {}
    for p in rows:
        for ds in cols:
            pairs = [(principle_acc[p][m], bench[ds][m]) for m in args.models
                     if principle_acc[p].get(m) is not None and bench[ds].get(m) is not None]
            n[p, ds] = len(pairs)
            r[p, ds] = pearson([a for a, _ in pairs], [b for _, b in pairs]) if pairs else None

    # Table view (same numbers as the heat map).
    print(f"\nPearson r, ELVIS {args.mode} epoch {args.epoch} vs benchmark seed mean ({len(args.seed_sets)} seeds)")
    print(f"{'':12s}" + "".join(f"{SHORT.get(ds, ds):>14s}" for ds in cols))
    for p in rows:
        print(f"{p:12s}" + "".join(f"{r[p, ds]:+9.2f} n={n[p, ds]:<2d}" if r[p, ds] is not None else f"{'—':>14s}"
                                   for ds in cols))

    out = Path(args.out or f"{args.results}/plots/elvis_bench_corr_{args.mode}_e{args.epoch}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out.with_suffix(".csv"), "w") as f:
        f.write("principle,dataset,r,n\n")
        for p in rows:
            for ds in cols:
                f.write(f"{p},{ds},{'' if r[p, ds] is None else f'{r[p, ds]:.4f}'},{n[p, ds]}\n")

    grid = [[float("nan") if r[p, ds] is None else r[p, ds] for ds in cols] for p in rows]
    fig, ax = plt.subplots(figsize=(1.35 * len(cols) + 2.6, 0.95 * len(rows) + 1.6))
    im = ax.imshow(grid, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(cols)), [SHORT.get(ds, ds) for ds in cols], rotation=30 if len(cols) > 5 else 0,
                  ha="right" if len(cols) > 5 else "center")
    ax.set_yticks(range(len(rows)), [p.capitalize() for p in rows])
    for i, p in enumerate(rows):
        for j, ds in enumerate(cols):
            v = r[p, ds]
            ax.text(j, i, "—" if v is None else f"{v:.2f}", ha="center", va="center", fontsize=11,
                    color="white" if v is not None and abs(v) > 0.55 else "black")
    fig.colorbar(im, ax=ax, label="Pearson r")
    nm = sorted({n[k] for k in n})
    ax.set_title(f"Per-principle correlation of ELVIS ({'own rule' if args.mode == 'own' else 'rubric'}, "
                 f"epoch {args.epoch}) with benchmarks\nPearson r across {'/'.join(map(str, nm))} models, "
                 f"benchmark = mean of {len(args.seed_sets)} seeds", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"\nWrote {out} and {out.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
