#!/usr/bin/env python3
"""
MathVista_MINI: each fine-tuned model vs base, per category, with two noise checks.

Paired test (the greedy --set runs): both models answered the same questions, so only disagreements matter.
  wins    = questions FT got right and base got wrong
  losses  = questions base got right and FT got wrong
  delta   = (wins - losses) / n, in points
  p       = exact McNemar test: are wins vs losses more lopsided than a fair coin would give?  (* = p < 0.05)
Seed noise (--seed-sets, base only): base accuracy per category over sampled runs (t07-cp, seed 0..9) ->
  mean and SD; a delta of at least 2 SD is marked "!" (the criterion used to find the gains on the other benchmarks).

Right/wrong per question comes from general_bench.judged(), i.e. VLMEvalKit's own MathVista post_check.
Levels: Overall, task, context (image type), skills (multi-label: a question counts in each of its skills), source.

Usage (on Fir, from fine-tuning-ELVIS):
  python scripts/mathvista_test.py
  python scripts/mathvista_test.py --seed-sets t07-cp-s{0..9}
  python scripts/mathvista_test.py --levels skills --min-n 50 --csv results/mathvista_test.csv
"""

import argparse
import ast
import math
import statistics

import pandas as pd

from eval_progress import MODELS, SETS, keys_for
from general_bench import judged

DS = "MathVista_MINI"
LEVELS = ["Overall", "task", "context", "skills", "source"]
SHORT = {"continuity-llm": "c-llm", "continuity-both": "c-both", "all-llm": "a-llm", "all-both": "a-both",
         "continuity-vit": "c-vit", "continuity-vit-both": "c-vit-b", "all-vit": "a-vit", "all-vit-both": "a-vit-b"}


def mcnemar_p(wins, losses):
    """Exact two-sided McNemar p-value: binomial test of wins vs losses with p = 0.5."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def groups(d, level):
    """{category: [question index]} for one level; 'skills' is a list per question."""
    if level == "Overall":
        return {"Overall": list(d.index)}
    if level == "skills":
        out = {}
        for i, s in d["skills"].items():
            try:
                skills = ast.literal_eval(s) if str(s).startswith("[") else [s]
            except (ValueError, SyntaxError):
                skills = [s]
            for k in skills:
                out.setdefault(str(k), []).append(i)
        return out
    return {str(c): list(g.index) for c, g in d.groupby(d[level].astype(str))}


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    parser.add_argument("--set", default="t0p-cp", choices=list(SETS), help="greedy run set for the paired test")
    parser.add_argument("--seed-sets", nargs="*", default=[], choices=list(SETS),
                        help="base seed runs for mean/SD, e.g. t07-cp-s{0..9}")
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    parser.add_argument("--levels", nargs="+", default=LEVELS, choices=LEVELS)
    parser.add_argument("--min-n", type=int, default=30, help="hide categories with fewer questions (noise)")
    parser.add_argument("--results", default="results")
    parser.add_argument("--csv", default=None, help="also write every number in long format here")
    args = parser.parse_args()

    runs = {m: judged(k, DS, args.results)[0] for m, k in zip(args.models, keys_for([args.set], args.models))}
    missing = [m for m, r in runs.items() if r is None]
    if "base" not in runs or runs["base"] is None:
        raise SystemExit(f"no judged base run for {DS} in set {args.set}")
    if missing:
        print(f"!! no {DS} run for: {', '.join(missing)}")
    base = runs.pop("base")
    runs = {m: r for m, r in runs.items() if r is not None}

    seeds = {s: judged(k, DS, args.results)[0] for s, k in zip(args.seed_sets, keys_for(args.seed_sets, ["base"]))}
    if args.seed_sets:
        absent = [s for s, r in seeds.items() if r is None]
        seeds = {s: r for s, r in seeds.items() if r is not None}
        print(f"base seed runs found: {len(seeds)}/{len(args.seed_sets)}" + (f" (missing: {', '.join(absent)})" if absent else ""))

    rows = []
    for level in args.levels:
        if level not in ("Overall", "skills") and level not in base:
            continue
        cats = sorted(groups(base, level).items(), key=lambda kv: -len(kv[1]))
        print(f"\n== {level}   cell = delta vs base (wins/losses)  * p<0.05" + ("  ! |delta| >= 2 base seed SD" if seeds else ""))
        head = f"{'category':26s} {'n':>4s} {'base':>5s}" + (f" {'seed':>10s}" if seeds else "")
        print(head + "".join(f" {SHORT.get(m, m):>13s}" for m in runs))
        for cat, idx in cats:
            n = len(idx)
            if n < args.min_n and level != "Overall":
                continue
            b = base["hit"].reindex(idx).fillna(0).astype(int)
            accs = [100 * r["hit"].reindex(idx).fillna(0).mean() for r in seeds.values()]
            mean = statistics.fmean(accs) if accs else None
            sd = statistics.stdev(accs) if len(accs) > 1 else None
            line = f"{cat[:26]:26s} {n:4d} {100 * b.mean():5.1f}"
            if seeds:
                line += f" {mean:5.1f}±{sd:4.1f}" if sd is not None else f" {'-':>10s}"
            for m, r in runs.items():
                f = r["hit"].reindex(idx).fillna(0).astype(int)
                w, l = int(((f == 1) & (b == 0)).sum()), int(((f == 0) & (b == 1)).sum())
                delta, p = 100 * (w - l) / n, mcnemar_p(w, l)
                mark = ("*" if p < 0.05 else " ") + ("!" if sd is not None and abs(delta) >= 2 * sd else " ")
                line += f" {delta:+5.1f} {w:2d}/{l:<2d}{mark}"
                rows.append(dict(level=level, category=cat, n=n, base_acc=100 * b.mean(), seed_mean=mean, seed_sd=sd,
                                 model=m, delta=delta, wins=w, losses=l, p=p))
            print(line)
    if args.csv:
        pd.DataFrame(rows).to_csv(args.csv, index=False)
        print(f"\nwritten: {args.csv}")


if __name__ == "__main__":
    main()
