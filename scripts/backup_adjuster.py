"""BACKUP EXPERIMENT: the LLM as an adjuster of the classifier's score, not as a feature.

Changes no project file. Reads the no-agent model's scores from an existing run and
the LLM's saved answers, then combines them:

    adjusted = logit(p) + beta * (llm_risk - rule_risk)    on weeks the LLM judged

so the LLM can only move a week up or down from the classifier's view. beta is chosen
on the 2023 validation year only (PR-AUC); the test years 2024-2025 are scored once.

Run:  python scripts/backup_adjuster.py --run outputs/all_2005_llm_sep
Output: outputs/backup_adjuster/adjuster.csv and a table in the terminal.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agri_spike import agents, data_sources as ds, features as ft  # noqa: E402
from agri_spike.config import Config  # noqa: E402
from agri_spike.llm import GEMINI_DEFAULT_MODEL, CachedBackend, OfflineBackend  # noqa: E402

BETAS = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0]


def llm_and_rule_risk(run: Path) -> pd.DataFrame:
    cfg = Config(start=pd.Timestamp("2005-01-01"), llm_max_calls=6000)
    weekly = ds.weekly_prices(ds.load_prices_csv(ROOT / "data/prices_all.csv"), cfg.ffill_limit_weeks)
    weather = ds.weekly_weather(pd.read_csv(ROOT / "data/weather_daily_2004_2025.csv", parse_dates=["date"]))
    news = ds.weekly_news(ds.load_articles_csv(ROOT / "data/news_articles.csv"))
    f = ft.build_features(weekly, weather, news, None, cfg)
    f = f[(f["week"] >= cfg.start) & ~f["long_gap"]].reset_index(drop=True)
    rule = agents.build_agent_features(f)
    backend = CachedBackend(OfflineBackend(), run / "llm_cache", f"gemini:{GEMINI_DEFAULT_MODEL}")
    llm = agents.build_agent_features(f, backend, cfg.llm_max_calls, cfg.seed)
    return pd.DataFrame({"commodity": f["commodity"], "week": f["week"], "rule_risk": rule["agent_risk"],
                         "llm_risk": llm["llm_risk"]})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="outputs/all_2005_llm_sep")
    ap.add_argument("--set", default="no_agent")
    args = ap.parse_args()
    run = ROOT / args.run
    pred = pd.read_csv(run / "predictions.csv", parse_dates=["week"])
    pred = pred[(pred["feature_set"] == args.set) & pred["y"].notna()]
    risk = llm_and_rule_risk(run)
    d = pred.merge(risk, on=["commodity", "week"], how="left")
    p = d["prob"].clip(1e-6, 1 - 1e-6)
    base = np.log(p / (1 - p))
    nudge = (d["llm_risk"] - d["rule_risk"]).fillna(0.0)

    rows = []
    for h, g in d.groupby("horizon"):
        val, test = g["split"] == "validation", g["split"] == "test"
        score = lambda b: base.loc[g.index] + b * nudge.loc[g.index]  # noqa: E731
        val_auc = {b: average_precision_score(g.loc[val, "y"], score(b)[val]) for b in BETAS}
        best = max(val_auc, key=val_auc.get)
        rows.append({"horizon": h, "beta_chosen_on_2023": best,
                     "val_pr_auc_no_llm": val_auc[0.0], "val_pr_auc_adjusted": val_auc[best],
                     "test_pr_auc_no_llm": average_precision_score(g.loc[test, "y"], score(0.0)[test]),
                     "test_pr_auc_adjusted": average_precision_score(g.loc[test, "y"], score(best)[test]),
                     "test_weeks_nudged": int((nudge.loc[g.index][test] != 0).sum()),
                     "test_spike_weeks": int(g.loc[test, "y"].sum())})
    out = pd.DataFrame(rows)
    dest = ROOT / "outputs/backup_adjuster"
    dest.mkdir(parents=True, exist_ok=True)
    out.to_csv(dest / "adjuster.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
