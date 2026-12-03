#!/usr/bin/env python3
"""
How many answers were cut off by the output-length cap?

The -t0p-cp / -t07-cp run sets cap every answer at 200 tokens (built for letter-only multiple-choice answers).
Benchmarks whose prompt invites reasoning can hit that cap before the final answer; such answers score as wrong.
For each dataset x model this prints the share of answers at the cap (>= --cap - 2 tokens, counted with the
Qwen tokenizer) and the median answer length.

Usage (on Fir, from fine-tuning-ELVIS):
  python scripts/truncation_check.py
  python scripts/truncation_check.py --datasets LogicVista VisuLogic --set t0p-cp
"""

import argparse
from pathlib import Path

import pandas as pd

from eval_progress import MODELS, SETS, keys_for
from general_bench import newest

DATASETS = ["MathVista_MINI", "MathVerse_MINI", "ChartQA_TEST", "LogicVista", "VisuLogic", "MMStar"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--set", default="t0p-cp", choices=list(SETS))
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    parser.add_argument("--cap", type=int, default=200, help="max_new_tokens of the run set")
    parser.add_argument("--tokenizer", default="Qwen/Qwen3-VL-4B-Instruct")
    parser.add_argument("--results", default="results")
    args = parser.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    keys = dict(zip(args.models, keys_for([args.set], args.models)))

    print(f"share of answers at the {args.cap}-token cap (median answer length in tokens)")
    print(f"{'dataset':16s}" + "".join(f" {m[:15]:>15s}" for m in keys))
    for ds in args.datasets:
        line = f"{ds:16s}"
        for m, key in keys.items():
            f = newest(list(Path(args.results).glob(f"*/{key}_{ds}.xlsx")))
            if f is None:
                line += f" {'-':>15s}"
                continue
            preds = [str(p) for p in pd.read_excel(f, usecols=["prediction"])["prediction"]]  # plain str for the tokenizer
            n = [len(ids) for ids in tok(preds, add_special_tokens=False)["input_ids"]]
            cut = sum(x >= args.cap - 2 for x in n) / max(len(n), 1)
            line += f" {100 * cut:6.1f}% ({int(pd.Series(n).median()):3d})"
        print(line)


if __name__ == "__main__":
    main()
