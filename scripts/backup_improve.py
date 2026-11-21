"""BACKUP EXPERIMENT: give the agents and the model evidence the All-India features lack.

Changes no project file. It runs the normal pipeline (python -m agri_spike run ...)
with three additions patched in at run time, then writes to its own --out folder:

  1. District prices (data/district_prices.csv, from scripts/backup_fetch_districts.py):
     4-week and 1-week returns in the producing districts, and how far the districts
     have moved ahead of the All-India price. Spikes often start in a producing
     district before the national average moves.
  2. The LLM's own confidence and the number of claims it discounted, read from the
     answers already saved in <out>/llm_cache (use --llm-offline: no new calls).
  3. Extra feature sets that use them, beside every existing set:
       bk_district       price + weather + district features
       bk_district_news  news features + district features
       bk_llm_rich       news features + the LLM's risk, flag, confidence, discounted claims
       bk_all            news features + district features + the rich LLM features

Run (copy the saved answers first so no calls are made):
  python scripts/backup_improve.py --prices data/prices_all.csv --weather data/weather_daily_2004_2025.csv \
      --news data/news_articles.csv --start 2005-01-01 --llm --llm-backend gemini --llm-offline \
      --llm-max-calls 6000 --out outputs/backup_improve
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agri_spike import __main__ as cli  # noqa: E402
from agri_spike import agents, data_sources as ds, features as ft, pipeline  # noqa: E402

DIST = ["dist_ret_4w_max", "dist_ret_4w_mean", "dist_ret_1w_max", "dist_lead_4w", "dist_gap_chg_4w"]
LLM_RICH = ["llm_risk", "llm_flag", "llm_confidence", "llm_n_discounted"]


def district_features(path: Path) -> pd.DataFrame:
    """Causal weekly district signals per crop: only data up to week t is used for week t."""
    d = pd.read_csv(path, parse_dates=["date"])
    d["week"] = ds.week_end(d["date"]).values
    w = d.groupby(["commodity", "district", "week"])["modal_price"].median().reset_index()
    frames = []
    for (crop, name), g in w.groupby(["commodity", "district"]):
        idx = pd.date_range(g["week"].min(), g["week"].max(), freq="W-SUN", name="week")
        g = g.set_index("week").reindex(idx)
        p = g["modal_price"].ffill(limit=2)
        frames.append(pd.DataFrame({"week": idx, "commodity": crop, "district": name,
                                    "d_price": p.to_numpy(), "d_ret_4w": p.pct_change(4, fill_method=None).to_numpy(),
                                    "d_ret_1w": p.pct_change(1, fill_method=None).to_numpy()}))
    return pd.concat(frames, ignore_index=True)


_orig_build_features = ft.build_features


def build_features_with_districts(weekly_price, weather=None, news=None, context=None, cfg=None):
    df = _orig_build_features(weekly_price, weather, news, context, cfg)
    dist = district_features(ROOT / "data" / "district_prices.csv")
    nat = df[["commodity", "week", "price", "ret_4w"]]
    m = dist.merge(nat, on=["commodity", "week"], how="inner").sort_values(["commodity", "district", "week"])
    m["gap"] = np.log(m["d_price"]) - np.log(m["price"])
    m["gap_chg_4w"] = m.groupby(["commodity", "district"])["gap"].diff(4)
    m["lead"] = m["d_ret_4w"] - m["ret_4w"]
    agg = m.groupby(["commodity", "week"]).agg(
        dist_ret_4w_max=("d_ret_4w", "max"), dist_ret_4w_mean=("d_ret_4w", "mean"),
        dist_ret_1w_max=("d_ret_1w", "max"), dist_lead_4w=("lead", "max"),
        dist_gap_chg_4w=("gap_chg_4w", "mean")).reset_index()
    # Extreme district moves (thin markets) are clipped so one outlier cannot dominate.
    for c in DIST:
        agg[c] = agg[c].clip(-1.5, 1.5)
    return df.merge(agg, on=["commodity", "week"], how="left")


_orig_build_agent_features = agents.build_agent_features


class _Recorder:
    """Wraps the cached backend and remembers each multi-agent answer by its prompt."""

    def __init__(self, inner):
        self.inner, self.seen = inner, {}
        for attr in ("hits", "misses", "failures"):
            setattr(self, attr, 0)

    def complete_json(self, system, user, schema):
        result = self.inner.complete_json(system, user, schema)
        if system == agents.MULTI_SYSTEM and result is not None:
            self.seen[user] = result
        self.hits, self.misses, self.failures = self.inner.hits, self.inner.misses, self.inner.failures
        return result


def build_agent_features_rich(df, backend=None, max_calls=200, seed=42):
    rec = _Recorder(backend) if backend is not None else None
    out = _orig_build_agent_features(df, rec, max_calls, seed)
    out["llm_confidence"] = np.nan
    out["llm_n_discounted"] = np.nan
    if rec is not None:
        records = df.to_dict("records")
        for i in np.flatnonzero(out["llm_used"].to_numpy()):
            row = records[i]
            reports = [agents.price_agent(row), agents.weather_agent(row), agents.news_agent(row)]
            ans = rec.seen.get(agents._llm_payload(row, reports, False))
            if ans:
                out.loc[i, "llm_confidence"] = agents._unit(ans.get("confidence"))
                out.loc[i, "llm_n_discounted"] = float(len(ans.get("discounted_claims") or []))
    if backend is not None:  # keep the run's summary line truthful
        backend.hits, backend.misses, backend.failures = rec.inner.hits, rec.inner.misses, rec.inner.failures
    return out


_orig_feature_sets = ft.feature_sets


def feature_sets_with_backup(df):
    sets = _orig_feature_sets(df)
    has_dist = "dist_ret_4w_max" in df and df["dist_ret_4w_max"].notna().any()
    has_llm = "llm_confidence" in df and df["llm_confidence"].notna().any()
    if has_dist and "price_weather" in sets:
        sets["bk_district"] = sets["price_weather"] + DIST
    if has_dist and "no_agent" in sets:
        sets["bk_district_news"] = sets["no_agent"] + DIST
    if has_llm and "no_agent" in sets:
        sets["bk_llm_rich"] = sets["no_agent"] + LLM_RICH
        if has_dist:
            sets["bk_all"] = sets["no_agent"] + DIST + LLM_RICH
    return sets


ft.build_features = build_features_with_districts
agents.build_agent_features = build_agent_features_rich
ft.feature_sets = feature_sets_with_backup
pipeline.feature_sets = feature_sets_with_backup

if __name__ == "__main__":
    sys.argv = [sys.argv[0], "run", *sys.argv[1:]]
    cli.main()
