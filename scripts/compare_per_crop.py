"""Pooled model (one model for all crops) against one model per crop.

Runs the pipeline once per crop with --commodities, then compares each crop's
test-year scores with the same crop's scores in an existing pooled run. Both use
the same data, start date and feature sets; only the pooling differs.

Run (about 20 minutes):
  python scripts/compare_per_crop.py --pooled outputs/all_2005
Extra arguments after -- go to every per-crop run, for example:
  python scripts/compare_per_crop.py --pooled outputs/all_2005_news -- --news data/news_articles.csv

Output: outputs/per_crop/comparison.csv and a table in the terminal.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CROPS = ("onion", "potato", "rice", "wheat")
COLS = ["pr_auc", "precision", "recall"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pooled", default="outputs/all_2005", help="Folder of an existing pooled run")
    ap.add_argument("--prices", default="data/prices_all.csv")
    ap.add_argument("--weather", default="data/weather_daily_2004_2025.csv")
    ap.add_argument("--start", default="2005-01-01")
    ap.add_argument("--out", default="outputs/per_crop")
    ap.add_argument("extra", nargs="*", help="Arguments passed to every per-crop run (after --)")
    args = ap.parse_args()

    rows = []
    for crop in CROPS:
        out = Path(args.out) / crop
        cmd = [sys.executable, "-m", "agri_spike", "run", "--prices", args.prices, "--weather", args.weather,
               "--start", args.start, "--commodities", crop, "--quick", "--out", str(out), *args.extra]
        print(f"\n=== {crop}: {' '.join(cmd[1:])}", flush=True)
        done = subprocess.run(cmd, cwd=ROOT)
        if done.returncode != 0 or not (ROOT / out / "per_commodity.csv").exists():
            print(f"{crop}: no results (probably too few spikes at every horizon)")
            continue
        per = pd.read_csv(ROOT / out / "per_commodity.csv").assign(model="per-crop")
        rows.append(per)

    pooled = pd.read_csv(ROOT / args.pooled / "per_commodity.csv").assign(model="pooled")
    both = pd.concat([pooled, *rows], ignore_index=True)
    table = both.pivot_table(index=["commodity", "horizon", "positives"], columns="model", values=COLS)
    table.columns = [f"{metric}_{model}" for metric, model in table.columns]
    table = table.reset_index()
    if {"pr_auc_pooled", "pr_auc_per-crop"} <= set(table.columns):
        table["pr_auc_change"] = table["pr_auc_per-crop"] - table["pr_auc_pooled"]
    Path(ROOT / args.out).mkdir(parents=True, exist_ok=True)
    table.to_csv(ROOT / args.out / "comparison.csv", index=False)
    print("\nPer-crop against pooled (test years; PR-AUC, precision, recall):")
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
