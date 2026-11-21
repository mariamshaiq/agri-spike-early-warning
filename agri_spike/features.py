"""Feature table and spike labels (Sec 5.2, 5.3, 5.4).

Every feature at week t uses data up to week t only. Forward returns live in
``fwd_<k>`` columns, which are for labels and are in no feature set.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import COMMODITIES, Config
from .data_sources import EVENTS

PRICE_FEATURES = [
    "ret_1w", "ret_2w", "ret_4w", "ret_lag1", "ret_lag2", "ret_lag3", "ret_lag4",
    "price_to_ma4", "price_to_ma12", "vol_4", "vol_12", "ret_4w_z", "vol_4_z",
    "log_coverage",
]
SEASON_FEATURES = ["season_sin", "season_cos"]
WEATHER_FEATURES = ["rain_total", "rain_anom", "rain_anom_4w", "tmean", "tmean_anom",
                    "tmax", "tmax_anom", "rain_anom_4w_z", "tmax_anom_z"]
# Supply reaching markets. Built from log mean daily arrivals and compared with
# the crop's own past, so slow changes in which markets report are absorbed.
ARRIVAL_FEATURES = ["arr_chg_4w", "arr_yoy_4w", "arr_anom", "arr_anom_z"]
NEWS_BASE = ["log_articles", "article_surge", "avg_tone", "tone_z"] + [f"event_{e}" for e in EVENTS]
CONTEXT_FEATURES = ["global_ret_3m", "global_ret_12m"]
AGENT_FEATURES = ["price_stance", "weather_stance", "news_stance", "agent_risk",
                  "agent_disagreement", "agent_n_agree", "agent_corroborated", "agent_uncorroborated"]
SINGLE_AGENT_FEATURES = ["single_risk"]
COMMODITY_DUMMIES = [f"is_{c}" for c in COMMODITIES]


def _topic_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("topic_")]


def causal_z(s: pd.Series, min_periods: int = 26) -> pd.Series:
    """Z-score against the commodity's own past, excluding the current week."""
    past = s.shift(1).expanding(min_periods=min_periods)
    return (s - past.mean()) / past.std().replace(0, np.nan)


def _price_features(g: pd.DataFrame, horizons) -> pd.DataFrame:
    g = g.sort_values("week").copy()
    p = g["price"]
    log_ret = np.log(p).diff()
    g["ret_1w"] = p.pct_change(1, fill_method=None)
    g["ret_2w"] = p.pct_change(2, fill_method=None)
    g["ret_4w"] = p.pct_change(4, fill_method=None)
    for lag in range(1, 5):
        g[f"ret_lag{lag}"] = g["ret_1w"].shift(lag)
    g["price_to_ma4"] = p / p.rolling(4, min_periods=3).mean() - 1
    g["price_to_ma12"] = p / p.rolling(12, min_periods=8).mean() - 1
    g["vol_4"] = log_ret.rolling(4, min_periods=3).std()
    g["vol_12"] = log_ret.rolling(12, min_periods=8).std()
    g["ret_4w_z"] = causal_z(g["ret_4w"])
    g["vol_4_z"] = causal_z(g["vol_4"])
    g["log_coverage"] = np.log1p(g["n_mandis"])
    if "arrivals" in g and g["arrivals"].notna().sum() >= 104:
        la = np.log(g["arrivals"].where(g["arrivals"] > 0))
        recent = la.rolling(4, min_periods=2).mean()
        g["arr_chg_4w"] = recent - recent.shift(4)            # last 4 weeks vs the 4 before
        g["arr_yoy_4w"] = recent - recent.shift(52)           # vs the same 4 weeks a year earlier
        same_week = pd.concat([la.shift(52 * y) for y in (1, 2, 3)], axis=1).mean(axis=1, skipna=True)
        g["arr_anom"] = la - same_week                        # vs the same week in the past 3 years
        g["arr_anom_z"] = causal_z(g["arr_anom"])
    for k in horizons:
        g[f"fwd_{k}"] = p.shift(-k) / p - 1
        g[f"trail_{k}"] = p.pct_change(k, fill_method=None)  # persistence baseline
    return g


def build_features(weekly_price: pd.DataFrame, weather: pd.DataFrame | None = None,
                   news: pd.DataFrame | None = None, context: pd.DataFrame | None = None,
                   cfg: Config | None = None) -> pd.DataFrame:
    """Align all streams on one weekly index per commodity (Sec 5.4)."""
    cfg = cfg or Config()
    df = pd.concat([_price_features(g, cfg.horizons) for _, g in weekly_price.groupby("commodity")],
                   ignore_index=True)
    woy = df["week"].dt.day_of_year / 365.25
    df["season_sin"], df["season_cos"] = np.sin(2 * np.pi * woy), np.cos(2 * np.pi * woy)
    for c in COMMODITIES:
        df[f"is_{c}"] = (df["commodity"] == c).astype(int)

    if weather is not None:
        cols = ["commodity", "week", "rain_total", "rain_anom", "tmean", "tmean_anom", "tmax", "tmax_anom"]
        df = df.merge(weather[cols], on=["commodity", "week"], how="left").sort_values(["commodity", "week"])
        by = df.groupby("commodity")
        df["rain_anom_4w"] = by["rain_anom"].transform(lambda s: s.rolling(4, min_periods=2).sum())
        df["rain_anom_4w_z"] = by["rain_anom_4w"].transform(causal_z)
        df["tmax_anom_z"] = by["tmax_anom"].transform(causal_z)

    if news is not None:
        df = df.merge(news, on=["commodity", "week"], how="left").sort_values(["commodity", "week"])
        # Inside GDELT's window a missing week means no matching articles.
        # Before it, the count is unknown and stays NaN.
        in_window = df["week"] >= news["week"].min()
        count_cols = ["article_count", "n_sources"] + [f"event_{e}" for e in EVENTS] + \
                     [f"event_{e}_sources" for e in EVENTS] + _topic_columns(df)
        for col in count_cols:
            df.loc[in_window & df[col].isna(), col] = 0
        df["log_articles"] = np.log1p(df["article_count"])
        by = df.groupby("commodity")
        trailing = by["article_count"].transform(lambda s: s.shift(1).rolling(12, min_periods=4).mean())
        df["article_surge"] = (df["article_count"] + 1) / (trailing + 1)
        df["tone_z"] = by["avg_tone"].transform(causal_z)
        df["headlines"] = df["headlines"].fillna("")

    if context is not None:
        df = df.merge(context, on=["commodity", "week"], how="left")
        # Onion and potato have no reliable global benchmark (Sec 6).
        no_benchmark = ~df["commodity"].isin(context["commodity"].unique())
        df.loc[no_benchmark, CONTEXT_FEATURES] = 0.0

    return df.sort_values(["commodity", "week"]).reset_index(drop=True)


def feature_sets(df: pd.DataFrame) -> dict[str, list[str]]:
    """Layer ablations of Sec 4.5. Sets whose data stream is absent are left out."""
    base = PRICE_FEATURES + SEASON_FEATURES + COMMODITY_DUMMIES
    # crop_only: the crop indicators alone, so each crop scores its own spike rate.
    # A model must beat this to show it does more than know which crops are volatile.
    sets = {"crop_only": COMMODITY_DUMMIES, "price_only": base}
    current = base
    if "rain_anom" in df:
        current = current + WEATHER_FEATURES
        sets["price_weather"] = current
        # A side branch: arrivals are compared with price + weather only, so the
        # news and agent sets stay comparable with runs made before arrivals existed.
        if "arr_anom" in df and df["arr_anom"].notna().any():
            sets["price_weather_arrivals"] = current + ARRIVAL_FEATURES
    if all(c in df for c in CONTEXT_FEATURES):
        current = current + CONTEXT_FEATURES
    if "article_count" in df:
        news = NEWS_BASE + (["avg_sentiment"] if "avg_sentiment" in df else []) + _topic_columns(df)
        current = current + news
        sets["no_agent"] = current
        if "agent_risk" in df:
            sets["single_agent"] = current + SINGLE_AGENT_FEATURES
            sets["multi_agent"] = current + AGENT_FEATURES
        # The LLM's scores in their own columns, on news features alone: no rule-based agent
        # features beside them, and a flag for the weeks the LLM judged.
        if "llm_risk" in df and df["llm_risk"].notna().any():
            sets["llm_single"] = current + ["llm_single_risk", "llm_flag"]
            sets["llm_multi"] = current + ["llm_risk", "llm_flag"]
    return sets


# ---------------------------------------------------------------- labels ----

def percentile_cutoffs(df: pd.DataFrame, k: int, as_of: pd.Timestamp, pct: float) -> dict[str, float]:
    """Per-commodity return percentile using outcomes known strictly before ``as_of``."""
    known = df[df["week"] + pd.Timedelta(weeks=k) < as_of]
    return known.groupby("commodity")[f"fwd_{k}"].quantile(pct / 100).to_dict()


def spike_labels(df: pd.DataFrame, k: int, rules: dict[str, str] | str, as_of: pd.Timestamp,
                 cfg: Config) -> pd.Series:
    """1 if the forward k-week return meets the commodity's rule, NaN if unknown.

    threshold: return >= +15%; percentile: return in the top 5% of the commodity's
    known history as of ``as_of``; either: the OR of the two (the document's example).
    The document states +15% over 4 weeks; the same +15% is applied to all k.
    """
    cutoffs = percentile_cutoffs(df, k, as_of, cfg.spike_percentile)
    ret = df[f"fwd_{k}"]
    by_threshold = ret >= cfg.spike_threshold
    by_percentile = ret >= df["commodity"].map(cutoffs)
    rule = df["commodity"].map(rules) if isinstance(rules, dict) else pd.Series(rules, index=df.index)
    label = pd.Series(np.nan, index=df.index, dtype=float)
    label[rule == "threshold"] = by_threshold[rule == "threshold"].astype(float)
    label[rule == "percentile"] = by_percentile[rule == "percentile"].astype(float)
    label[rule == "either"] = (by_threshold | by_percentile)[rule == "either"].astype(float)
    label[ret.isna()] = np.nan
    return label


def count_episodes(flags: pd.Series) -> int:
    """Runs of consecutive positive weeks: the number of independent-ish spikes."""
    f = flags.fillna(0).astype(int).to_numpy()
    return int(((f == 1) & (np.r_[0, f[:-1]] == 0)).sum())


def positive_counts(df: pd.DataFrame, cfg: Config, as_of: pd.Timestamp) -> pd.DataFrame:
    """Positive counts per commodity, horizon and rule: required before modelling (Sec 5.3)."""
    rows = []
    for k in cfg.horizons:
        for rule in cfg.sensitivity_rules:
            labels = spike_labels(df, k, rule, as_of, cfg)
            known = df["week"] + pd.Timedelta(weeks=k) < as_of
            for commodity, idx in df[known].groupby("commodity").groups.items():
                y = labels.loc[idx].dropna()
                rows.append({"commodity": commodity, "horizon": k, "rule": rule, "rows": len(y),
                             "positives": int(y.sum()), "positive_rate": float(y.mean()) if len(y) else np.nan,
                             "episodes": count_episodes(y)})
    return pd.DataFrame(rows)


def resolve_rules(counts: pd.DataFrame, requested: str, k: int, cfg: Config) -> tuple[dict[str, str], list[str]]:
    """Fallback of Sec 5.3: requested rule, then percentile, then drop the commodity."""
    rules, notes = {}, []
    sub = counts[counts["horizon"] == k].set_index(["commodity", "rule"])
    for commodity in counts["commodity"].unique():
        for rule in dict.fromkeys([requested, "percentile"]):
            row = sub.loc[(commodity, rule)]
            if row["positives"] >= cfg.min_train_positives and row["episodes"] >= cfg.min_train_episodes:
                rules[commodity] = rule
                break
            notes.append(f"k={k} {commodity}: rule '{rule}' has only {int(row['positives'])} positives "
                         f"in {int(row['episodes'])} episodes")
        if commodity not in rules:
            notes.append(f"k={k} {commodity}: dropped")
    return rules, notes
