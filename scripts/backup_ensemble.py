"""BACKUP EXPERIMENT: choose on 2023, score once on 2024-2025.

Changes no project file. From one run's predictions.csv:
  1. per horizon, the single feature set with the best 2023 (validation) PR-AUC;
  2. per horizon, the best ensemble (mean of within-split score ranks) of 2 or 3 sets,
     also chosen on 2023 only.
The test years are never used to choose; each choice is scored on them once, with a
90% block-bootstrap interval (8-week blocks, as in the main evaluation).

Run:  python scripts/backup_ensemble.py --run outputs/backup_improve
Output: outputs/backup_ensemble/selection.csv and a table in the terminal.
"""
import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agri_spike.evaluation import bootstrap_ci, pr_auc  # noqa: E402

CANDIDATES = ["persistence", "price_only", "price_weather", "no_agent", "llm_multi", "llm_single",
              "bk_district", "bk_district_news", "bk_llm_rich"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="outputs/backup_improve")
    args = ap.parse_args()
    p = pd.read_csv(ROOT / args.run / "predictions.csv", parse_dates=["week"])
    p = p[p["y"].notna() & p["feature_set"].isin(CANDIDATES)]
    # Rank within each horizon, split and set, so sets on different scales can be averaged.
    p["rank"] = p.groupby(["horizon", "split", "feature_set"])["score"].rank(pct=True)
    wide = p.pivot_table(index=["horizon", "split", "commodity", "week", "y"], columns="feature_set",
                         values="rank").reset_index()
    sets = [s for s in CANDIDATES if s in wide]
    rows = []
    for h, g in wide.groupby("horizon"):
        val, test = g[g["split"] == "validation"], g[g["split"] == "test"]
        options = [(s,) for s in sets] + list(itertools.combinations(sets, 2)) + list(itertools.combinations(sets, 3))
        val_score = {o: pr_auc(val["y"], val[list(o)].mean(axis=1)) for o in options}
        best_single = max([o for o in options if len(o) == 1], key=val_score.get)
        best_any = max(options, key=val_score.get)
        for label, o in (("best single set on 2023", best_single), ("best ensemble on 2023", best_any)):
            s = test[list(o)].mean(axis=1).to_numpy()
            lo, hi = bootstrap_ci(pr_auc, test["week"].to_numpy(), test["y"].to_numpy(), s)
            rows.append({"horizon": h, "choice": label, "sets": " + ".join(o), "val_pr_auc": val_score[o],
                         "test_pr_auc": pr_auc(test["y"], s), "test_lo": lo, "test_hi": hi,
                         "test_spike_weeks": int(test["y"].sum())})
        for ref in ("persistence", "price_weather", "no_agent"):
            s = test[ref].to_numpy()
            lo, hi = bootstrap_ci(pr_auc, test["week"].to_numpy(), test["y"].to_numpy(), s)
            rows.append({"horizon": h, "choice": "reference", "sets": ref, "val_pr_auc": val_score[(ref,)],
                         "test_pr_auc": pr_auc(test["y"], s), "test_lo": lo, "test_hi": hi,
                         "test_spike_weeks": int(test["y"].sum())})
    out = pd.DataFrame(rows)
    dest = ROOT / "outputs/backup_ensemble"
    dest.mkdir(parents=True, exist_ok=True)
    out.to_csv(dest / "selection.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
