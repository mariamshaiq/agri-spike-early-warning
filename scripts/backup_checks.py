"""BACKUP CHECKS on existing runs. Changes no project file; makes no LLM calls.

1. Did the classifier use the LLM's own column?  Compares llm_multi with no_agent scores.
2. Paired block bootstrap of PR-AUC differences on the test years (same resampled weeks
   for both models), so "A beats B" is judged on the difference, not on two intervals.
3. Mechanism: on test weeks where the LLM discounted at least one claim, did the LLM
   version raise fewer false alarms than the rule-based version?

Run:  python scripts/backup_checks.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agri_spike.evaluation import _block_indices, _week_positions, pr_auc  # noqa: E402


def load(run):
    p = pd.read_csv(ROOT / run / "predictions.csv", parse_dates=["week"])
    return p[p["y"].notna() & (p["split"] == "test")]


def paired(p, a, b, h, n=1000, seed=42):
    x = p[(p.horizon == h) & (p.feature_set == a)].set_index(["commodity", "week"])
    y = p[(p.horizon == h) & (p.feature_set == b)].set_index(["commodity", "week"])
    j = x[["y", "score"]].join(y[["score"]], rsuffix="_b", how="inner").reset_index()
    weeks, yy, sa, sb = j["week"].to_numpy(), j["y"].to_numpy(), j["score"].to_numpy(), j["score_b"].to_numpy()
    pos, rng, diffs = _week_positions(weeks), np.random.default_rng(seed), []
    for _ in range(n):
        idx = _block_indices(pos, rng, 8)
        if yy[idx].sum() > 0:
            diffs.append(pr_auc(yy[idx], sa[idx]) - pr_auc(yy[idx], sb[idx]))
    d = np.array(diffs)
    return pr_auc(yy, sa) - pr_auc(yy, sb), np.percentile(d, 5), np.percentile(d, 95), (d <= 0).mean()


def main():
    sep = load("outputs/all_2005_llm_sep")
    print("== 1. LLM own column vs no agent (test scores)")
    for h in (1, 2, 4):
        a = sep[(sep.horizon == h) & (sep.feature_set == "llm_multi")].set_index(["commodity", "week"])["score"]
        b = sep[(sep.horizon == h) & (sep.feature_set == "no_agent")].set_index(["commodity", "week"])["score"]
        j = pd.concat([a, b], axis=1, join="inner")
        print(f"  {h} wk: max |difference| {np.abs(j.iloc[:, 0] - j.iloc[:, 1]).max():.4f}, "
              f"correlation {j.corr().iloc[0, 1]:.4f}")

    print("== 2. Paired 90% intervals for PR-AUC differences (share of resamples <= 0)")
    bk = load("outputs/backup_improve")
    for run, a, b, h in [(sep, "price_weather", "persistence", 4), (sep, "no_agent", "persistence", 2),
                         (sep, "llm_multi", "no_agent", 4), (sep, "llm_multi", "no_agent", 2),
                         (bk, "bk_district", "price_weather", 4), (bk, "bk_district", "persistence", 4)]:
        d, lo, hi, share = paired(run, a, b, h)
        print(f"  {h} wk {a} - {b}: {d:+.3f} ({lo:+.3f} to {hi:+.3f}), P(<=0) {share:.2f}")

    print("== 3. Mechanism: weeks where the LLM discounted a claim")
    sys.argv = [sys.argv[0]]
    import importlib.util
    spec = importlib.util.spec_from_file_location("bk", ROOT / "scripts" / "backup_improve.py")
    bkm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bkm)
    from agri_spike import agents, data_sources as ds, features as ft
    from agri_spike.config import Config
    from agri_spike.llm import GEMINI_DEFAULT_MODEL, CachedBackend, OfflineBackend
    cfg = Config(start=pd.Timestamp("2005-01-01"))
    w = ds.weekly_prices(ds.load_prices_csv(ROOT / "data/prices_all.csv"), cfg.ffill_limit_weeks)
    we = ds.weekly_weather(pd.read_csv(ROOT / "data/weather_daily_2004_2025.csv", parse_dates=["date"]))
    nw = ds.weekly_news(ds.load_articles_csv(ROOT / "data/news_articles.csv"))
    f = bkm._orig_build_features(w, we, nw, None, cfg)
    f = f[(f.week >= cfg.start) & ~f.long_gap].reset_index(drop=True)
    be = CachedBackend(OfflineBackend(), ROOT / "outputs/all_2005_llm_full/llm_cache", f"gemini:{GEMINI_DEFAULT_MODEL}")
    rich = bkm.build_agent_features_rich(f, be, 6000, cfg.seed)
    disc = rich.loc[rich["llm_n_discounted"] > 0, ["commodity", "week"]].assign(discounted=True)

    rule = load("outputs/all_2005_news2015")
    llm = load("outputs/all_2005_llm_full")
    for h in (2, 4):
        r = rule[(rule.horizon == h) & (rule.feature_set == "multi_agent")][["commodity", "week", "y", "flag", "alert"]]
        l = llm[(llm.horizon == h) & (llm.feature_set == "multi_agent")][["commodity", "week", "flag", "alert"]]
        j = r.merge(l, on=["commodity", "week"], suffixes=("_rule", "_llm")).merge(disc, on=["commodity", "week"], how="left")
        j["discounted"] = j["discounted"].fillna(False).astype(bool)
        for label, g in (("LLM discounted a claim", j[j.discounted]), ("all other test weeks", j[~j.discounted])):
            neg, pos = g[g.y == 0], g[g.y == 1]
            print(f"  {h} wk, {label}: {len(g)} weeks, {int(pos.y.sum())} spikes | false alarms rule {int(neg.flag_rule.sum())}"
                  f" vs LLM {int(neg.flag_llm.sum())} | spikes caught rule {int(pos.flag_rule.sum())} vs LLM {int(pos.flag_llm.sum())}"
                  f" | HIGH/ELEVATED on non-spikes rule {int(neg.alert_rule.isin(['HIGH','ELEVATED']).sum())}"
                  f" vs LLM {int(neg.alert_llm.isin(['HIGH','ELEVATED']).sum())}")


if __name__ == "__main__":
    main()
