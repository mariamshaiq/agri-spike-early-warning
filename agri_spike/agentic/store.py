"""Point-in-time access to the project's local datasets.

Every query takes ``as_of`` (the Sunday that closes week t) and never returns a
row dated after it. This is what makes a backtest of tool-using agents valid:
an agent can look anywhere in the archive, but only into the past.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .. import data_sources as ds
from ..config import POLICY_EVENTS, REGIONS

log = logging.getLogger(__name__)

GRADES = ("LOW", "WATCH", "ELEVATED", "HIGH")
_YEAR_RE = re.compile(r"(?<!\d)(19[5-9]\d|20[0-4]\d)(?!\d)")
# Memorisation ablation (--mask-crops): headlines without the crop's name, English and Hindi.
_CROP_RE = re.compile(r"(?i)\b(onions?|potato(es)?|rice|paddy|basmati|wheat|atta)\b|प्याज|आलू|चावल|धान|गेहूं|गेहूँ")


@dataclass(frozen=True)
class Context:
    """The crop-week an agent is judging."""
    commodity: str
    week: pd.Timestamp       # Sunday that closes week t
    horizon: int = 4


class DataStore:
    """Loads the datasets once; all reads are cut off at the week being judged."""

    def __init__(self, prices: str, weather: str | None = None, news: str | None = None,
                 predictions: str | None = None, district_prices: str | None = None,
                 policy: str | None = None, feature_set: str = "price_weather", rule: str = "either",
                 blind: bool = True, mask_crops: bool = False):
        self.blind, self.mask_crops = blind, mask_crops
        daily = ds.load_prices_csv(prices)
        self.weekly = ds.weekly_prices(daily).sort_values(["commodity", "week"]).reset_index(drop=True)

        self.weather = self._weekly_weather(pd.read_csv(weather, parse_dates=["date"])) if weather else None

        self.news = None
        if news:
            a = ds.load_articles_csv(news)
            a["date"] = pd.to_datetime(a["date"])
            a["title"] = a["title"].fillna("").astype(str)
            self.news = a.sort_values("date").reset_index(drop=True)

        self.predictions = None
        if predictions:
            p = pd.read_csv(predictions, parse_dates=["week"])
            if "rule" in p:
                p = p[p["rule"] == rule]
            if "feature_set" in p:
                if feature_set not in set(p["feature_set"]):
                    raise ValueError(f"{predictions}: no rows for feature set '{feature_set}'. "
                                     f"Found {sorted(p['feature_set'].unique())}")
                p = p[p["feature_set"] == feature_set]
            self.predictions = p.reset_index(drop=True)

        self.districts = self._load_districts(district_prices) if district_prices else None
        self.policy = self._load_policy(policy)

    # ------------------------------------------------------------ loading ----

    @staticmethod
    def _weekly_weather(daily: pd.DataFrame) -> pd.DataFrame:
        d = daily.assign(week=ds.week_end(daily["date"]).values)
        w = d.groupby(["region", "week"], as_index=False).agg(
            rain=("precip", "sum"), tmean=("tmean", "mean"), tmax=("tmax", "max"))
        return w.sort_values(["region", "week"]).reset_index(drop=True)

    @staticmethod
    def _load_districts(path) -> pd.DataFrame | None:
        if not Path(path).exists():
            log.warning("district price file %s not found: get_district_prices will report no data", path)
            return None
        df = pd.read_csv(path, low_memory=False)
        df = df.rename(columns=lambda c: re.sub(r"[^a-z0-9]+", "_", str(c).strip().lower()).strip("_"))
        aliases = {"date": ("date", "t", "arrival_date", "price_date"),
                   "commodity": ("commodity", "cmdty", "commodity_name"),
                   "district": ("district", "district_name", "market", "market_name", "mandi"),
                   "modal_price": ("modal_price", "p_modal", "price", "modal")}
        rename = {}
        for target, names in aliases.items():
            hit = next((n for n in names if n in df.columns), None)
            if hit is None:
                raise ValueError(f"{path}: no column for '{target}'; found {list(df.columns)}")
            rename[hit] = target
        df = df.rename(columns=rename)
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df["commodity"] = df["commodity"].astype(str).str.strip().str.lower()
        df["modal_price"] = pd.to_numeric(df["modal_price"], errors="coerce")
        df = df.dropna(subset=["date", "modal_price"])
        df = df[df["modal_price"] > 0]
        df["week"] = ds.week_end(df["date"]).values
        weekly = df.groupby(["commodity", "district", "week"], as_index=False)["modal_price"].median()
        return weekly.sort_values(["commodity", "district", "week"]).reset_index(drop=True)

    @staticmethod
    def _load_policy(path) -> pd.DataFrame:
        if path and Path(path).exists():
            p = pd.read_csv(path)
        else:
            if path:
                log.warning("policy file %s not found: using the events in config.POLICY_EVENTS", path)
            p = pd.DataFrame(POLICY_EVENTS, columns=["date", "commodity", "action"])
            p["direction"] = "tightening"
            p["source"] = "config.POLICY_EVENTS"
        p["date"] = pd.to_datetime(p["date"])
        for col, default in (("direction", "unknown"), ("source", "")):
            if col not in p:
                p[col] = default
        return p.sort_values("date").reset_index(drop=True)

    # ------------------------------------------------------------ helpers ----

    def when(self, date, ctx: Context) -> str:
        """How a date is shown to the agent: relative weeks when blind, ISO date otherwise."""
        date = pd.Timestamp(date)
        if not self.blind:
            return str(date.date())
        weeks = int(round((ctx.week - ds.week_end([date]).iloc[0]).days / 7))
        return "this week (t)" if weeks == 0 else f"t-{weeks}w"

    def mask(self, text: str) -> str:
        """Withhold calendar years from free text when blind (limits recall of what happened)."""
        text = _YEAR_RE.sub("[year]", text) if self.blind else text
        return _CROP_RE.sub("[crop]", text) if self.mask_crops else text

    def season(self, ctx: Context) -> str:
        return ctx.week.strftime("%B") + (f" {ctx.week.year}" if not self.blind else "")

    # -------------------------------------------------------- point-in-time ----

    def prices(self, ctx: Context) -> pd.DataFrame:
        w = self.weekly
        return w[(w["commodity"] == ctx.commodity) & (w["week"] <= ctx.week)]

    def weather_for(self, region: str, ctx: Context) -> pd.DataFrame:
        if self.weather is None:
            return pd.DataFrame()
        w = self.weather
        return w[(w["region"] == region) & (w["week"] <= ctx.week)]

    def regions(self, commodity: str) -> list[str]:
        return [r.name for r in REGIONS.get(commodity, ())]

    def articles(self, ctx: Context, weeks_back: int, all_crops: bool = False) -> pd.DataFrame:
        if self.news is None:
            return pd.DataFrame()
        a = self.news
        start = ctx.week - pd.Timedelta(weeks=weeks_back) + pd.Timedelta(days=1)
        a = a[(a["date"] <= ctx.week) & (a["date"] >= start)]
        return a if all_crops else a[a["commodity"] == ctx.commodity]

    def classifier_rows(self, ctx: Context) -> pd.DataFrame:
        """Classifier output for weeks up to t. Labels (y) are never returned."""
        if self.predictions is None:
            return pd.DataFrame()
        p = self.predictions
        p = p[(p["commodity"] == ctx.commodity) & (p["horizon"] == ctx.horizon) & (p["week"] <= ctx.week)]
        return p.drop(columns=[c for c in ("y",) if c in p]).sort_values("week")

    def district_rows(self, ctx: Context) -> pd.DataFrame:
        if self.districts is None:
            return pd.DataFrame()
        d = self.districts
        return d[(d["commodity"] == ctx.commodity) & (d["week"] <= ctx.week)]

    def notices(self, ctx: Context, weeks_back: int) -> pd.DataFrame:
        p = self.policy
        start = ctx.week - pd.Timedelta(weeks=weeks_back)
        return p[(p["date"] <= ctx.week) & (p["date"] > start) & (p["commodity"].isin([ctx.commodity, "all"]))]

    # ------------------------------------------------------- evaluation only ----

    def label(self, ctx: Context) -> float:
        """The spike label for week t. For scoring after the run; never shown to agents."""
        if self.predictions is None:
            return np.nan
        p = self.predictions
        hit = p[(p["commodity"] == ctx.commodity) & (p["horizon"] == ctx.horizon) & (p["week"] == ctx.week)]
        return float(hit["y"].iloc[0]) if len(hit) and "y" in hit else np.nan
